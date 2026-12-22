//! SRVGGNetCompact for the two pinned Real-ESRGAN video checkpoints.
//! Recipes copy only tensor byte ranges after the checkpoint hash check.
//! The runtime never parses pickle or opens external tensor files.
use crate::Result;
use sha2::{Digest, Sha256};

pub(super) fn assemble(id: &str, weights: &[u8]) -> Result<Vec<u8>> {
    match id {
        "animevideov3" => assemble_from(
            weights,
            include_bytes!("animevideov3.bin"),
            2_489_678,
            "a58601c12271ce64d239259487b7690a59e90d11812986c9f1b61c8e066672f4",
        ),
        "general-x4v3" => assemble_from(
            weights,
            include_bytes!("general-x4v3.bin"),
            4_860_734,
            "4bca8b4f601f330614b6abcf8eee85f618bd03f1009c4487ef1c90ea7bb610cf",
        ),
        _ => Err("Unknown video model".into()),
    }
}

fn assemble_from(weights: &[u8], mut recipe: &[u8], size: usize, digest: &str) -> Result<Vec<u8>> {
    let mut graph = Vec::with_capacity(size);
    while !recipe.is_empty() {
        crate::checkpoint()?;
        let mut word = || -> Result<usize> {
            Ok(u32::from_le_bytes(
                recipe
                    .split_off(..4)
                    .ok_or("Invalid graph recipe")?
                    .try_into()?,
            ) as usize)
        };
        let prefix = word()?;
        let offset = word()?;
        let length = word()?;
        graph.extend_from_slice(recipe.split_off(..prefix).ok_or("Invalid graph header")?);
        graph.extend_from_slice(
            weights
                .get(offset..offset + length)
                .ok_or("Invalid tensor range")?,
        );
    }
    if graph.len() != size || format!("{:x}", Sha256::digest(&graph)) != digest {
        return Err("SRVGG graph verification failed".into());
    }
    Ok(graph)
}

use crate::{
    checkpoint,
    inference::{U8_TO_F32, precision::Shape},
    tiles::TileScratch,
};
use ort::{session::Session, value::TensorRef};

// Each 3×3 convolution expands the receptive radius by one. Allow another
// two input pixels for the 4× to 2× Lanczos filter, including at tile seams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    width: usize,
    height: usize,
    margin: usize,
}

impl Layout {
    pub fn new(id: &str, (w, h): (u32, u32), full_hd: bool) -> Self {
        let full = full_hd && matches!((w, h), (1920, 1080) | (1080, 1920));
        let limit = if full { 1920 } else { 544 };
        Self {
            width: w.min(limit) as usize,
            height: h.min(limit) as usize,
            margin: if id == "animevideov3" { 20 } else { 36 },
        }
    }

    pub fn shape(self) -> Shape {
        Shape::Video {
            width: self.width,
            height: self.height,
        }
    }

    fn count(self, size: usize, tile: usize) -> usize {
        if size <= tile {
            1
        } else {
            1 + (size - tile).div_ceil(tile - 2 * self.margin)
        }
    }

    pub fn tiles(self, (w, h): (u32, u32)) -> u32 {
        (self.count(w as usize, self.width) * self.count(h as usize, self.height)) as u32
    }

    // Return the input origin and the non-overlapping interval to write.
    // Shift the final window inward so the true outer edge sees zero padding.
    fn axis(self, size: usize, tile: usize, index: usize) -> (usize, usize, usize) {
        if tile == size {
            return (0, 0, size);
        }
        let step = tile - 2 * self.margin;
        let origin = (index * step).min(size - tile);
        let from = if index == 0 {
            0
        } else {
            index * step + self.margin
        };
        let to = if origin + tile == size {
            size
        } else {
            (index + 1) * step + self.margin
        };
        (origin, from, to)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        self,
        session: &mut Session,
        rgb: &[u8],
        dims: (u32, u32),
        scale: u32,
        denoise: crate::Denoise,
        scratch: &mut TileScratch,
        out: &mut Vec<u8>,
        mut report: impl FnMut(u32, u32, &mut Session) -> Result<()>,
    ) -> Result<(u32, u32)> {
        let (w, h) = (dims.0 as usize, dims.1 as usize);
        let (tw, th) = (self.width, self.height);
        if !matches!(scale, 2 | 4)
            || w == 0
            || h == 0
            || w > 16383
            || h > 16383
            || rgb.len() != w * h * 3
            || w * h * scale as usize * scale as usize > crate::still::MAX_OUTPUT as usize
            || tw == 0
            || th == 0
            || tw > w
            || th > h
            || (tw < w && tw <= 2 * self.margin)
            || (th < h && th <= 2 * self.margin)
        {
            return Err("Invalid video frame or tile size".into());
        }
        checkpoint()?;
        let rgb = if denoise == crate::Denoise::Off {
            rgb
        } else {
            denoise.prepare_rgb_slice_into(rgb, dims, &mut scratch.denoised)?;
            &scratch.denoised
        };
        let input = &mut scratch.inference.input_f32;
        let tile = &mut scratch.inference.output_rgb;
        let n = tw * th;
        let s = scale as usize;
        input.resize(n * 3, 0.);
        out.resize(w * h * 3 * s * s, 0);
        let mut done = 0;
        for j in 0..self.count(h, th) {
            let (y0, top, bottom) = self.axis(h, th, j);
            for k in 0..self.count(w, tw) {
                checkpoint()?;
                let (x0, left, right) = self.axis(w, tw, k);
                for r in 0..th {
                    let off = ((y0 + r) * w + x0) * 3;
                    for (x, p) in rgb[off..off + 3 * tw].as_chunks::<3>().0.iter().enumerate() {
                        let pos = r * tw + x;
                        for ch in 0..3 {
                            input[ch * n + pos] = U8_TO_F32[p[ch] as usize];
                        }
                    }
                }
                let tensor = TensorRef::from_array_view(([1, 3, th, tw], input.as_slice()))?;
                let outputs = session.run(ort::inputs![tensor])?;
                let (dims, values) = outputs[0].try_extract_tensor::<f32>()?;
                checkpoint()?;
                let direct = scale == 4 && w == tw && h == th;
                unpack(dims, values, input, tw, th, if direct { out } else { tile })?;
                drop(outputs);
                if !direct {
                    let pixels = if scale == 2 {
                        scratch.lanczos.resize_rgb(
                            tile,
                            (tw * 4) as u32,
                            (th * 4) as u32,
                            (tw * 2) as u32,
                            (th * 2) as u32,
                        )
                    } else {
                        tile.as_slice()
                    };
                    let len = (right - left) * 3 * s;
                    for row in top * s..bottom * s {
                        let src = ((row - y0 * s) * tw + left - x0) * 3 * s;
                        let dst = (row * w + left) * 3 * s;
                        out[dst..dst + len].copy_from_slice(&pixels[src..src + len]);
                    }
                }
                done += 1;
                report(done, self.tiles((w as u32, h as u32)), session)?;
                checkpoint()?;
            }
        }
        Ok((dims.0 * scale, dims.1 * scale))
    }
}

// PixelShuffle in CRD order, followed by the nearest-neighbour residual.
// The accelerator benchmark must compare final RGB, not raw residuals.
pub(crate) fn unpack(
    shape: &[i64],
    features: &[f32],
    input: &[f32],
    w: usize,
    h: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let n = w * h;
    if shape != [1, 48, h as i64, w as i64] || features.len() != 48 * n || input.len() != 3 * n {
        return Err("Unexpected SRVGG output shape".into());
    }
    out.resize(n * 48, 0);
    let mut finite = true;
    for y in 0..h {
        for dy in 0..4 {
            let row = (4 * y + dy) * w * 12;
            for x in 0..w {
                let i = y * w + x;
                for dx in 0..4 {
                    for ch in 0..3 {
                        let v = features[(ch * 16 + dy * 4 + dx) * n + i] + input[ch * n + i];
                        finite &= v.is_finite();
                        out[row + 12 * x + 3 * dx + ch] = (v.clamp(0., 1.) * 255.).round() as u8;
                    }
                }
            }
        }
    }
    if !finite {
        return Err("Non-finite SRVGG output".into());
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_shuffle_and_validation() {
        let mut out = Vec::new();
        let mut values: Vec<_> = (0..48).map(|i| i as f32 / 255.).collect();
        let input = [1. / 255., 0., 1.];
        unpack(&[1, 48, 1, 1], &values, &input, 1, 1, &mut out).unwrap();
        for (i, p) in out.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!(*p, [i as u8 + 1, i as u8 + 16, 255]);
        }
        assert!(unpack(&[1, 3, 4, 4], &values, &input, 1, 1, &mut out).is_err());
        values[41] = f32::NAN;
        assert!(unpack(&[1, 48, 1, 1], &values, &input, 1, 1, &mut out).is_err());
    }

    #[test]
    fn video_tiles_cover_odd_edges_without_gaps() {
        for id in ["animevideov3", "general-x4v3"] {
            for size in [1, 15, 544, 545, 1015, 1016, 1017, 1920, 3857] {
                let l = Layout::new(id, (size, 90), false);
                let mut next = 0;
                for i in 0..l.count(size as usize, l.width) {
                    let (origin, a, b) = l.axis(size as usize, l.width, i);
                    assert_eq!(a, next);
                    assert!(a < b && b <= origin + l.width);
                    assert!(a == 0 || a - origin >= l.margin);
                    assert!(b == size as usize || origin + l.width - b >= l.margin);
                    next = b;
                }
                assert_eq!(next, size as usize);
            }
            assert_eq!(Layout::new(id, (1920, 1080), true).tiles((1920, 1080)), 1);
        }
    }

    #[test]
    fn verified_video_models_and_tile_seams_if_available() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        for (id, env, wrong) in [
            ("animevideov3", "RESOGLIDE_ANIMEVIDEO", "general-x4v3"),
            ("general-x4v3", "RESOGLIDE_GENERAL_VIDEO", "animevideov3"),
        ] {
            let Some(path) = std::env::var_os(env) else {
                continue;
            };
            let path = std::path::Path::new(&path);
            use crate::{models, provider::Config};
            assert!(models::load(path, models::find(wrong)).is_err());
            let model = models::load(path, models::find(id))?;
            crate::still::init_runtime(std::path::Path::new(
                &std::env::var_os("ORT_DYLIB_PATH").unwrap(),
            ))?;
            let dir = tempfile::tempdir()?;
            let mut session =
                crate::inference::build_session(&model.bytes, Config::Cpu, dir.path())?;
            let mut scratch = TileScratch::default();
            let dims = (113, 99);
            let input: Vec<_> = (0..113 * 99 * 3)
                .map(|i| ((i * 13 + i / 17) % 251) as u8)
                .collect();
            let full = Layout::new(id, dims, false);
            let tiled = Layout {
                width: 96,
                height: 92,
                ..full
            };
            let mut render = |l: Layout, scale| {
                let mut out = Vec::new();
                let mut tiles = 0;
                l.run(
                    &mut session,
                    &input,
                    dims,
                    scale,
                    crate::Denoise::Off,
                    &mut scratch,
                    &mut out,
                    |n, total, _| {
                        tiles += 1;
                        assert_eq!((n, total), (tiles, l.tiles(dims)));
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(out.len(), (113 * 99 * 3 * scale * scale) as usize);
                out
            };
            for scale in [2, 4] {
                let a = render(full, scale);
                let b = render(tiled, scale);
                let peak = a.iter().zip(b).map(|(x, y)| x.abs_diff(y)).max().unwrap();
                eprintln!("{id} {scale}x max tile delta {peak}");
                assert!(peak <= 1);
            }
        }
        Ok(())
    }
}
