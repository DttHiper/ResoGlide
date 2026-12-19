use super::{Clip, decode, space};
use crate::{Result, checkpoint};
use image::{ImageFormat, RgbaImage};
use std::{
    fs::File,
    io::{BufReader, Seek, SeekFrom, Write},
    path::Path,
};

const FILE_LIMIT: u64 = 256 << 20;

pub fn save(
    clip: &Clip,
    path: &Path,
    compact: bool,
    mut report: impl FnMut(u32, u32),
) -> Result<()> {
    let format = ImageFormat::from_path(path)?;
    let gif = format == ImageFormat::Gif;
    if !gif && format != ImageFormat::WebP {
        return Err("Choose GIF or WebP".into());
    }
    if path.try_exists()? {
        return Err("Choose a new filename".into());
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let raw = u64::from(clip.w) * u64::from(clip.h) * 4 * clip.delays.len() as u64;
    space(parent, raw.min(FILE_LIMIT))?;
    checkpoint()?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    let file = temp.as_file_mut();
    let n = clip.delays.len() as u32;
    let stages = if gif { 3 } else { 2 };
    let mut step = 0;
    let mut tick = || -> Result<()> {
        step += 1;
        report(step, n * stages);
        checkpoint()
    };
    if gif {
        encode_gif(clip, file, compact, &mut tick)?
    } else {
        encode_webp(clip, file, compact, &mut tick)?
    }
    file.sync_all()?;
    if file.metadata()?.len() > FILE_LIMIT {
        return Err("Export exceeds 256 MiB".into());
    }
    file.rewind()?;
    let mut i = 0;
    let plays = decode::frames(BufReader::new(file), gif, |frame, ms| {
        let expected = *clip.delays.get(i).ok_or("Extra output frame")?;
        if frame.dimensions() != (clip.w, clip.h)
            || ms
                != if gif {
                    (expected + 5) / 10 * 10
                } else {
                    expected
                }
        {
            return Err("Animation dimensions or timing mismatch".into());
        }
        let source = clip.frame(i)?.into_rgba8();
        if gif {
            if source
                .pixels()
                .zip(frame.pixels())
                .any(|(a, b)| (a[3] >= 128) != (b[3] >= 128))
            {
                return Err("GIF transparency mismatch".into());
            }
        } else if *frame != source {
            return Err("Lossless WebP verification failed".into());
        }
        i += 1;
        tick()
    })?;
    if i != clip.delays.len() || plays != clip.plays {
        return Err("Animation frame count or loop mismatch".into());
    }
    checkpoint()?;
    temp.persist_noclobber(path)?;
    Ok(())
}

fn bin(p: &[u8; 4]) -> usize {
    (usize::from(p[0] >> 3) << 10) | (usize::from(p[1] >> 3) << 5) | usize::from(p[2] >> 3)
}

// Build one weighted median-cut palette across the timeline. Index zero
// is transparent. Reusing the lookup table avoids per-frame palette drift.
fn palette(
    clip: &Clip,
    colors: usize,
    tick: &mut impl FnMut() -> Result<()>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut hist = vec![[0u64; 4]; 32768];
    for i in 0..clip.delays.len() {
        let frame = clip.frame(i)?;
        for p in frame.as_bytes().as_chunks::<4>().0 {
            if p[3] < 128 {
                continue;
            }
            let row = &mut hist[bin(p)];
            for c in 0..3 {
                row[c] += u64::from(p[c]);
            }
            row[3] += 1;
        }
        tick()?;
    }
    let used: Vec<usize> = (0..hist.len()).filter(|&i| hist[i][3] > 0).collect();
    let mut groups = vec![used];
    while groups.len() < colors - 1 {
        let Some((idx, _)) = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.len() > 1)
            .max_by_key(|(_, g)| g.len())
        else {
            break;
        };
        let g = &mut groups[idx];
        let value = |i: usize, c: usize| hist[i][c] / hist[i][3];
        let axis = (0..3)
            .max_by_key(|&c| {
                let vals = g.iter().map(|&i| value(i, c));
                vals.clone().max().unwrap() - vals.min().unwrap()
            })
            .unwrap();
        g.sort_unstable_by_key(|&i| value(i, axis));
        let half = g.iter().map(|&i| hist[i][3]).sum::<u64>() / 2;
        let mut sum = 0;
        let cut = g
            .iter()
            .position(|&i| {
                sum += hist[i][3];
                sum >= half
            })
            .unwrap()
            + 1;
        let rest = g.split_off(cut.min(g.len() - 1));
        groups.push(rest);
    }
    let mut rgb = vec![0, 0, 0];
    let mut lut = vec![0; 32768];
    for (j, g) in groups.iter().enumerate() {
        let mut sums = [0u64; 4];
        for &i in g {
            lut[i] = (j + 1) as u8;
            for (a, b) in sums.iter_mut().zip(hist[i]) {
                *a += b
            }
        }
        for c in 0..3 {
            rgb.push((sums[c] / sums[3].max(1)) as u8)
        }
    }
    Ok((rgb, lut))
}

fn encode_gif(
    clip: &Clip,
    file: &mut File,
    compact: bool,
    tick: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    let (rgb, lut) = palette(clip, if compact { 64 } else { 256 }, tick)?;
    let (w, h) = (clip.w as u16, clip.h as u16);
    let mut writer = gif::Encoder::new(file, w, h, &rgb)?;
    match clip.plays {
        0 => writer.set_repeat(gif::Repeat::Infinite)?,
        1 => {}
        n => writer.set_repeat(gif::Repeat::Finite((n - 1).try_into()?))?,
    }
    for (i, &ms) in clip.delays.iter().enumerate() {
        let frame = clip.frame(i)?;
        let indices: Vec<u8> = frame
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| if p[3] < 128 { 0 } else { lut[bin(p)] })
            .collect();
        writer.write_frame(&gif::Frame {
            width: w,
            height: h,
            delay: ((ms + 5) / 10).try_into()?,
            transparent: Some(0),
            dispose: gif::DisposalMethod::Background,
            buffer: indices.into(),
            ..Default::default()
        })?;
        if writer.get_ref().metadata()?.len() > FILE_LIMIT {
            return Err("GIF exceeds 256 MiB".into());
        }
        tick()?;
    }
    writer.into_inner()?;
    Ok(())
}

fn u24(w: &mut File, value: u32) -> Result<()> {
    if value > 0xffffff {
        return Err("WebP field overflow".into());
    }
    w.write_all(&value.to_le_bytes()[..3])?;
    Ok(())
}

fn difference(frame: &RgbaImage, prev: &RgbaImage) -> (u32, u32, u32, u32) {
    let (mut left, mut top) = frame.dimensions();
    let (mut right, mut bottom) = (0, 0);
    for (x, y, p) in frame.enumerate_pixels() {
        if p != prev.get_pixel(x, y) {
            left = left.min(x & !1);
            top = top.min(y & !1);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    if right == 0 {
        (0, 0, 1, 1)
    } else {
        (left, top, right - left, bottom - top)
    }
}

// RIFF ANMF embeds the lossless image chunk without its outer RIFF header.
// Replace the rectangle (including transparent pixels) and keep the canvas.
fn encode_webp(
    clip: &Clip,
    file: &mut File,
    compact: bool,
    tick: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    file.write_all(b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\x12\0\0\0")?;
    u24(file, clip.w - 1)?;
    u24(file, clip.h - 1)?;
    file.write_all(b"ANIM\x06\0\0\0\0\0\0\0")?;
    file.write_all(&u16::try_from(clip.plays)?.to_le_bytes())?;
    let mut prev = None;
    for (i, &ms) in clip.delays.iter().enumerate() {
        let frame = clip.frame(i)?.into_rgba8();
        let (x, y, w, h) = prev
            .as_ref()
            .map_or((0, 0, clip.w, clip.h), |p| difference(&frame, p));
        let mut encoded = Vec::new();
        let patch = image::imageops::crop_imm(&frame, x, y, w, h).to_image();
        image_webp::WebPEncoder::new(&mut encoded).encode(
            &patch,
            w,
            h,
            image_webp::ColorType::Rgba8,
        )?;
        let payload = &encoded[12..];
        file.write_all(b"ANMF")?;
        file.write_all(&(16 + payload.len() as u32).to_le_bytes())?;
        for v in [x / 2, y / 2, w - 1, h - 1, ms] {
            u24(file, v)?
        }
        file.write_all(&[2])?;
        file.write_all(payload)?;
        if file.stream_position()? > FILE_LIMIT {
            return Err("WebP exceeds 256 MiB".into());
        }
        if compact {
            prev = Some(frame)
        }
        tick()?;
    }
    let size = file.stream_position()? as u32 - 8;
    file.seek(SeekFrom::Start(4))?;
    file.write_all(&size.to_le_bytes())?;
    Ok(())
}
