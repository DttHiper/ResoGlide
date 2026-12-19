//! Composited, disk-backed timelines. Zero plays denotes infinite playback.
mod decode;
mod encode;
use crate::{Picture, Result, checkpoint, media::bounded, still};
use image::{ImageFormat, RgbaImage};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

const MAX_FRAMES: usize = 600;
const MAX_BYTES: u64 = 512 << 20;
const MAX_DURATION: u64 = 600_000;
const MAX_PIXELS: u64 = 9_000_000;

pub struct Clip {
    file: File,
    pub w: u32,
    pub h: u32,
    pub delays: Vec<u32>,
    pub plays: u32,
    pub gif: bool,
}

pub fn space(path: &Path, bytes: u64) -> Result<()> {
    if fs2::available_space(path)? < bytes + (64 << 20) {
        return Err("Insufficient free disk space for animation".into());
    }
    Ok(())
}

fn limits(w: u32, h: u32, frames: usize) -> Result<u64> {
    let pixels = u64::from(w) * u64::from(h);
    if pixels == 0
        || w.max(h) > 16383
        || pixels > MAX_PIXELS
        || frames == 0
        || frames > MAX_FRAMES
        || pixels * 4 * frames as u64 > MAX_BYTES
    {
        return Err("Animation limit exceeded (9 MP per frame, 600 frames, 512 MiB decoded). Reduce scale or trim the clip".into());
    }
    Ok(pixels * 4 * frames as u64)
}

impl Clip {
    fn new(w: u32, h: u32, gif: bool) -> Result<Self> {
        limits(w, h, 1)?;
        Ok(Self {
            file: tempfile::tempfile()?,
            w,
            h,
            delays: vec![],
            plays: 1,
            gif,
        })
    }
    fn push(&mut self, frame: &RgbaImage, ms: u32) -> Result<()> {
        checkpoint()?;
        limits(self.w, self.h, self.delays.len() + 1)?;
        if frame.dimensions() != (self.w, self.h)
            || self.delays.iter().map(|d| u64::from(*d)).sum::<u64>() + u64::from(ms) > MAX_DURATION
        {
            return Err("Invalid frame size or duration over ten minutes".into());
        }
        space(&std::env::temp_dir(), frame.len() as u64)?;
        self.file.write_all(frame.as_raw())?;
        self.delays.push(ms);
        Ok(())
    }
    pub fn frame(&self, i: usize) -> Result<Picture> {
        if i >= self.delays.len() {
            return Err("Frame outside timeline".into());
        }
        let mut frame = RgbaImage::new(self.w, self.h);
        let mut file = &self.file;
        file.seek(SeekFrom::Start(i as u64 * frame.len() as u64))?;
        file.read_exact(frame.as_mut())?;
        Ok(frame.into())
    }
    pub fn enhance(
        &self,
        model: &Path,
        scale: u32,
        auto: bool,
        report: impl FnMut(u32, u32, &str),
    ) -> Result<(Self, String)> {
        self.enhance_verified(crate::models::load(model, None)?, scale, auto, report)
    }
    pub fn enhance_verified(
        &self,
        model: crate::models::Verified,
        scale: u32,
        auto: bool,
        mut report: impl FnMut(u32, u32, &str),
    ) -> Result<(Self, String)> {
        self.validate_scale(scale)?;
        still::with_engine(
            model,
            auto,
            (self.w, self.h, self.delays.len() as u32),
            &mut report,
            |engine, progress| {
                self.process(
                    engine,
                    scale,
                    crate::Denoise::Off,
                    (self.w * scale, self.h * scale),
                    progress,
                )
            },
        )
    }
    pub fn validate_scale(&self, scale: u32) -> Result<()> {
        if !matches!(scale, 2 | 4) {
            return Err("Choose 2x or 4x".into());
        }
        let (w, h) = crate::resolution::resolve((self.w, self.h), scale, None, None)?;
        space(&std::env::temp_dir(), limits(w, h, self.delays.len())?)?;
        Ok(())
    }
    pub(crate) fn process(
        &self,
        engine: &mut still::Engine,
        scale: u32,
        denoise: crate::Denoise,
        size: crate::resolution::Size,
        progress: &mut dyn FnMut(u32, u32, &str),
    ) -> Result<Self> {
        let (w, h) = (self.w * scale, self.h * scale);
        let mut output = Self::new(size.0, size.1, self.gif)?;
        output.plays = self.plays;
        let mut last = None;
        for (i, ms) in self.delays.iter().enumerate() {
            checkpoint()?;
            let input = self.frame(i)?;
            let mut current = engine
                .frame(
                    &input,
                    scale,
                    denoise,
                    (i as u32, self.delays.len() as u32),
                    progress,
                )?
                .into_rgba8();
            if let Some((prior, enhanced)) = &last {
                stabilize(&input, prior, &mut current, enhanced, scale);
            }
            if size == (w, h) {
                output.push(&current, *ms)?;
            } else {
                output.push(&crate::resolution::rgba(&current, size)?, *ms)?;
            }
            last = Some((input, current));
        }
        Ok(output)
    }
    pub fn save(&self, path: &Path, compact: bool, report: impl FnMut(u32, u32)) -> Result<()> {
        encode::save(self, path, compact, report)
    }
}

// Suppress small fluctuations only in stationary, opaque neighborhoods.
fn stabilize(
    input: &Picture,
    prior: &Picture,
    current: &mut RgbaImage,
    previous: &RgbaImage,
    scale: u32,
) {
    let a = input.as_rgba8().unwrap();
    let b = prior.as_rgba8().unwrap();
    for (x, y, p) in a.enumerate_pixels() {
        if p[3] != 255 || p != b.get_pixel(x, y) {
            continue;
        }
        let stable = (y.saturating_sub(1)..=(y + 1).min(a.height() - 1)).all(|j| {
            (x.saturating_sub(1)..=(x + 1).min(a.width() - 1))
                .all(|i| a.get_pixel(i, j) == b.get_pixel(i, j))
        });
        if !stable {
            continue;
        }
        for j in y * scale..(y + 1) * scale {
            for i in x * scale..(x + 1) * scale {
                let dst = current.get_pixel_mut(i, j);
                let old = previous.get_pixel(i, j);
                if dst[3] == 255 && old[3] == 255 && (0..3).all(|k| dst[k].abs_diff(old[k]) <= 8) {
                    *dst = *old
                }
            }
        }
    }
}

pub enum Input {
    Still(Picture),
    Animation(Clip),
}

impl Input {
    pub fn output_size(
        &self,
        scale: u32,
        axes: (Option<u32>, Option<u32>),
    ) -> Result<crate::resolution::Size> {
        let source = match self {
            Self::Still(i) => (i.width(), i.height()),
            Self::Animation(c) => (c.w, c.h),
        };
        let size = crate::resolution::resolve(source, scale, axes.0, axes.1)?;
        if let Self::Animation(c) = self {
            limits(c.w * scale, c.h * scale, c.delays.len())?;
            space(
                &std::env::temp_dir(),
                limits(size.0, size.1, c.delays.len())?,
            )?;
        }
        Ok(size)
    }
}

pub fn open(path: &Path) -> Result<Input> {
    checkpoint()?;
    decode_input(bounded(path, 64 << 20)?)
}

pub fn identified(path: &Path) -> Result<(Input, [u8; 32])> {
    use sha2::{Digest, Sha256};
    checkpoint()?;
    let data = bounded(path, 64 << 20)?;
    let digest = Sha256::digest(&data).into();
    Ok((decode_input(data)?, digest))
}

fn decode_input(data: Vec<u8>) -> Result<Input> {
    checkpoint()?;
    let format = image::guess_format(&data)?;
    let gif = format == ImageFormat::Gif;
    if format == ImageFormat::WebP
        && (data.len() < 12
            || u32::from_le_bytes(data[4..8].try_into()?) as usize != data.len() - 8)
    {
        return Err("Invalid WebP container length".into());
    }
    if gif
        || (format == ImageFormat::WebP
            && image_webp::WebPDecoder::new(std::io::Cursor::new(&data))?.is_animated())
    {
        let mut clip = None;
        let plays = decode::frames(std::io::Cursor::new(data), gif, |frame, ms| {
            if clip.is_none() {
                clip = Some(Clip::new(frame.width(), frame.height(), gif)?)
            }
            clip.as_mut().unwrap().push(frame, ms)
        })?;
        let mut clip = clip.ok_or("Animation has no frames")?;
        clip.plays = plays;
        Ok(Input::Animation(clip))
    } else {
        let image = still::decode(&data, still::MAX_INPUT)?;
        checkpoint()?;
        Ok(Input::Still(image))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn bounds_and_disk_reserve() {
        assert!(limits(320, 180, 12).is_ok());
        assert!(limits(1920, 1080, 200).is_err());
        assert!(limits(16384, 1, 1).is_err());
        assert!(limits(1, 1, 601).is_err());
        assert!(space(&std::env::temp_dir(), 1u64 << 61).is_err());
    }
    #[test]
    fn intermediate_and_resized_timelines_have_independent_limits() -> Result<()> {
        let mut clip = Clip::new(500, 500, false)?;
        clip.delays = vec![20; 40];
        let input = Input::Animation(clip);
        assert!(input.output_size(2, (Some(2000), None)).is_err());
        assert!(input.output_size(4, (Some(100), None)).is_err());
        Ok(())
    }
    #[test]
    fn stable_regions_reject_small_variations_but_keep_motion() {
        let input = Picture::ImageRgba8(RgbaImage::from_pixel(6, 6, Rgba([120, 30, 10, 255])));
        let mut prior = input.clone().into_rgba8();
        prior.put_pixel(4, 4, Rgba([0; 4]));
        let previous = RgbaImage::from_pixel(12, 12, Rgba([30, 31, 32, 255]));
        let mut current = RgbaImage::from_pixel(12, 12, Rgba([31, 32, 33, 255]));
        current.put_pixel(0, 0, Rgba([155, 55, 33, 255]));
        stabilize(&input, &prior.into(), &mut current, &previous, 2);
        assert_eq!(current.get_pixel(2, 2), previous.get_pixel(2, 2));
        assert_ne!(current.get_pixel(8, 8), previous.get_pixel(8, 8));
        assert_eq!(current.get_pixel(0, 0)[0], 155);
    }
}
