use crate::{Result, checkpoint, inference::InferenceScratch, media::Image};
use image::{DynamicImage, RgbImage, imageops};

const STEP: u32 = 96;
const OVERLAP: u32 = 12;
const PAD: u32 = 16;
pub(crate) const WINDOW: u32 = STEP + OVERLAP + 2 * PAD;

#[derive(Default)]
struct AxisTaps {
    src: u32,
    dst: u32,
    bounds: Vec<(usize, usize, usize)>, // (src_start, weight_offset, weight_len)
    weights: Vec<f32>,
}

impl AxisTaps {
    fn ensure(&mut self, src: u32, dst: u32) {
        if self.src == src && self.dst == dst && self.bounds.len() == dst as usize {
            return;
        }
        self.src = src;
        self.dst = dst;
        self.bounds.clear();
        self.weights.clear();
        let ratio = src as f64 / dst as f64;
        let filter_scale = ratio.max(1.0);
        let support = 3.0 * filter_scale;
        let max_src = src as isize - 1;
        for i in 0..dst {
            let center = (i as f64 + 0.5) * ratio - 0.5;
            let left = (center - support).ceil().max(0.0) as isize;
            let right = (center + support).floor().min(max_src as f64) as isize;
            let w_off = self.weights.len();
            let mut sum = 0.0f64;
            for j in left..=right {
                let x = (j as f64 - center) / filter_scale;
                let w = lanczos3(x);
                self.weights.push(w as f32);
                sum += w;
            }
            if sum != 0.0 {
                let inv = (1.0 / sum) as f32;
                for w in &mut self.weights[w_off..] {
                    *w *= inv;
                }
            }
            let len = self.weights.len() - w_off;
            self.bounds.push((left as usize, w_off, len));
        }
    }
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

/// Reusable separable Lanczos-3 downscaler for `scale < native_scale` tiles.
/// Caches 1D tap tables and scratch buffers across all tiles and frames.
#[derive(Default)]
pub(crate) struct Lanczos3Scratch {
    x_taps: AxisTaps,
    y_taps: AxisTaps,
    horiz: Vec<f32>,
    out_rgb: Vec<u8>,
}

impl Lanczos3Scratch {
    pub(crate) fn resize_rgb(
        &mut self,
        src: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) -> &[u8] {
        self.x_taps.ensure(src_w, dst_w);
        self.y_taps.ensure(src_h, dst_h);
        let sw = src_w as usize;
        let sh = src_h as usize;
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        self.horiz.resize(sh * dw * 3, 0.0);
        let x_weights = &self.x_taps.weights;
        for y in 0..sh {
            let src_row = &src[y * sw * 3..(y + 1) * sw * 3];
            let dst_row = &mut self.horiz[y * dw * 3..(y + 1) * dw * 3];
            for (x, &(start, w_off, w_len)) in self.x_taps.bounds.iter().enumerate() {
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                let ws = &x_weights[w_off..w_off + w_len];
                let mut p = start * 3;
                for &w in ws {
                    r += src_row[p] as f32 * w;
                    g += src_row[p + 1] as f32 * w;
                    b += src_row[p + 2] as f32 * w;
                    p += 3;
                }
                let q = x * 3;
                dst_row[q] = r;
                dst_row[q + 1] = g;
                dst_row[q + 2] = b;
            }
        }
        self.out_rgb.resize(dh * dw * 3, 0);
        let y_weights = &self.y_taps.weights;
        let h_stride = dw * 3;
        for (y, &(start, w_off, w_len)) in self.y_taps.bounds.iter().enumerate() {
            let dst_row = &mut self.out_rgb[y * h_stride..(y + 1) * h_stride];
            let ws = &y_weights[w_off..w_off + w_len];
            for x in 0..h_stride {
                let mut acc = 0.0f32;
                for (k, &w) in ws.iter().enumerate() {
                    acc += self.horiz[(start + k) * h_stride + x] * w;
                }
                dst_row[x] = acc.clamp(0.0, 255.0).round() as u8;
            }
        }
        &self.out_rgb
    }
}

/// Reusable scratch allocations shared across tiles and frames to minimize
/// repeated heap allocations during animation and streaming video enhancement.
#[derive(Default)]
pub(crate) struct TileScratch {
    pub(crate) denoised: Vec<u8>,
    padded: Vec<u8>,
    tile_rgb: Vec<u8>,
    strip: Vec<u8>,
    pub(crate) lanczos: Lanczos3Scratch,
    pub(crate) inference: InferenceScratch,
}

// Each strip is blended horizontally first. Vertical blending then needs only
// the previous pixels in the destination, even at four-tile intersections.
fn blend(dst: &mut [u8], src: &[u8], offset: u32, span: u32) {
    if offset >= span {
        dst.copy_from_slice(src);
        return;
    }
    let weight = (offset as f32 + 0.5) / span as f32;
    let weight = weight * weight * (3. - 2. * weight);
    for (d, s) in dst.iter_mut().zip(src) {
        *d = (*d as f32 + (*s as f32 - *d as f32) * weight).round() as u8;
    }
}

pub(crate) fn count(n: u32) -> u32 {
    if n <= WINDOW {
        1
    } else {
        // If two trailing windows shift to the same origin, extend the
        // penultimate patch through its outer pad and infer it only once.
        (n - OVERLAP - PAD).div_ceil(STEP)
    }
}

/// Shared RGB8 tiled inference core used by stills, animations and streaming video.
/// Writes the upscaled RGB8 frame (`w * scale` x `h * scale`) into `out_rgb`,
/// reusing buffers in `scratch` across frames without changing pixel math.
#[allow(clippy::too_many_arguments)]
pub(crate) fn process_rgb_into(
    src_rgb: &[u8],
    (w, h): (u32, u32),
    scale: u32,
    native_scale: u32,
    denoise: crate::Denoise,
    scratch: &mut TileScratch,
    out_rgb: &mut Vec<u8>,
    mut infer: impl FnMut(&Image, (u32, u32), u32, u32, &mut InferenceScratch) -> Result<(u32, u32)>,
) -> Result<(u32, u32)> {
    if scale > native_scale {
        return Err("This model only supports 2×".into());
    }
    let expected_in = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or("Invalid input frame size")?;
    if w == 0 || h == 0 || src_rgb.len() != expected_in {
        return Err("Invalid RGB frame buffer".into());
    }
    // Reuse a single tensor shape, shifting edge windows inward so Core ML
    // need not specialize a new graph for every border and corner.
    // x2plus unshuffles pixels in 2x2 groups. Keep tile origins even,
    // extend odd outer edges by one pixel and blend only the original extent.
    checkpoint()?;
    let (base_rgb, base_w, base_h): (&[u8], u32, u32) = if denoise == crate::Denoise::Off {
        (src_rgb, w, h)
    } else {
        denoise.prepare_rgb_slice_into(src_rgb, (w, h), &mut scratch.denoised)?;
        (&scratch.denoised, w, h)
    };

    let (rgb_w, rgb_h, use_padded) = if native_scale == 2 && (w % 2 + h % 2 != 0) {
        let pw = w.next_multiple_of(2);
        let ph = h.next_multiple_of(2);
        scratch.padded.resize((pw as usize) * (ph as usize) * 3, 0);
        let src_stride = base_w as usize * 3;
        let dst_stride = pw as usize * 3;
        for y in 0..ph {
            let sy = y.min(base_h - 1) as usize;
            let dst_row =
                &mut scratch.padded[y as usize * dst_stride..(y as usize + 1) * dst_stride];
            let src_row = &base_rgb[sy * src_stride..(sy + 1) * src_stride];
            dst_row[..src_stride].copy_from_slice(src_row);
            if pw > base_w {
                let last = &src_row[src_stride - 3..src_stride];
                dst_row[src_stride..src_stride + 3].copy_from_slice(last);
            }
        }
        (pw, ph, true)
    } else {
        (base_w, base_h, false)
    };
    let rgb_slice: &[u8] = if use_padded {
        &scratch.padded
    } else {
        base_rgb
    };

    let (tw, th) = (rgb_w.min(WINDOW), rgb_h.min(WINDOW));
    let out_w = w * scale;
    let out_h = h * scale;
    let out_stride = (out_w * 3) as usize;
    out_rgb.resize(out_stride * out_h as usize, 0);

    let total = count(w) * count(h);
    let tile_bytes = (tw * th * 3) as usize;
    scratch.tile_rgb.resize(tile_bytes, 0);
    let mut tile_buf = std::mem::take(&mut scratch.tile_rgb);
    let mut n = 0;

    let res = (|| -> Result<()> {
        for row in 0..count(h) {
            let y = row * STEP;
            let bottom = if row + 1 == count(h) {
                h
            } else {
                (y + STEP + OVERLAP).min(h)
            };
            let strip_h = (bottom - y) * scale;
            let strip_len = out_stride * strip_h as usize;
            scratch.strip.resize(strip_len, 0);
            for col in 0..count(w) {
                checkpoint()?;
                let x = col * STEP;
                let right = if col + 1 == count(w) {
                    w
                } else {
                    (x + STEP + OVERLAP).min(w)
                };
                let left = x.saturating_sub(PAD).min(rgb_w - tw);
                let top = y.saturating_sub(PAD).min(rgb_h - th);
                for (dy, line) in tile_buf.chunks_exact_mut(tw as usize * 3).enumerate() {
                    let start = ((top as usize + dy) * rgb_w as usize + left as usize) * 3;
                    line.copy_from_slice(&rgb_slice[start..start + tw as usize * 3]);
                }
                n += 1;
                let tile = Image {
                    w: tw,
                    h: th,
                    rgb: std::mem::take(&mut tile_buf),
                };
                let inferred = infer(&tile, (left, top), n, total, &mut scratch.inference);
                tile_buf = tile.rgb;
                let (rw, rh) = inferred?;

                let patch_raw: &[u8] = if scale < native_scale {
                    let expected = (rw as usize)
                        .checked_mul(rh as usize)
                        .and_then(|px| px.checked_mul(3))
                        .ok_or("Invalid tile")?;
                    if scratch.inference.output_rgb.len() != expected {
                        return Err("Invalid tile".into());
                    }
                    scratch.lanczos.resize_rgb(
                        scratch.inference.output_rgb.as_slice(),
                        rw,
                        rh,
                        tw * 2,
                        th * 2,
                    )
                } else {
                    scratch.inference.output_rgb.as_slice()
                };
                let span = if x == 0 { 0 } else { OVERLAP * scale };
                let width = ((right - x) * scale * 3) as usize;
                for dy in 0..strip_h {
                    let dst = ((dy * w + x) * scale * 3) as usize;
                    let src = (((dy + (y - top) * scale) * tw + x - left) * scale * 3) as usize;
                    let dst_row = &mut scratch.strip[dst..dst + width];
                    let from = &patch_raw[src..src + width];
                    let split = (span * 3) as usize;
                    for (offset, (a, b)) in dst_row[..split]
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(from[..split].as_chunks::<3>().0)
                        .enumerate()
                    {
                        blend(a, b, offset as u32, span);
                    }
                    dst_row[split..].copy_from_slice(&from[split..]);
                }
            }
            let start = y as usize * scale as usize * out_stride;
            let dest = &mut out_rgb[start..start + strip_len];
            for (dy, (a, b)) in dest
                .chunks_exact_mut(out_stride)
                .zip(scratch.strip[..strip_len].chunks_exact(out_stride))
                .enumerate()
            {
                blend(a, b, dy as u32, if y == 0 { 0 } else { OVERLAP * scale });
            }
        }
        Ok(())
    })();

    scratch.tile_rgb = tile_buf;
    res?;
    checkpoint()?;
    Ok((out_w, out_h))
}

pub fn process(
    input: &DynamicImage,
    scale: u32,
    native_scale: u32,
    denoise: crate::Denoise,
    mut infer: impl FnMut(&Image, u32, u32) -> Result<Image>,
) -> Result<DynamicImage> {
    if scale > native_scale {
        return Err("This model only supports 2×".into());
    }
    let (w, h) = (input.width(), input.height());
    checkpoint()?;
    let prepared;
    let (rgb_slice, effective_denoise) = match (denoise, input.as_rgb8()) {
        (crate::Denoise::Off, Some(rgb)) => (rgb.as_raw().as_slice(), crate::Denoise::Off),
        (_, Some(rgb)) => (rgb.as_raw().as_slice(), denoise),
        _ => {
            prepared = denoise.prepare(input)?;
            (prepared.as_raw().as_slice(), crate::Denoise::Off)
        }
    };
    let mut scratch = TileScratch::default();
    let mut out_rgb = Vec::new();
    let (ow, oh) = process_rgb_into(
        rgb_slice,
        (w, h),
        scale,
        native_scale,
        effective_denoise,
        &mut scratch,
        &mut out_rgb,
        |tile, _, n, total, inf_scratch| {
            let result = infer(tile, n, total)?;
            let dims = (result.w, result.h);
            inf_scratch.output_rgb = result.rgb;
            Ok(dims)
        },
    )?;
    let out = RgbImage::from_raw(ow, oh, out_rgb).ok_or("Invalid upscaled frame")?;
    if input.color().has_alpha() {
        let plane = match input.as_rgba8() {
            Some(rgba) => {
                image::GrayImage::from_fn(w, h, |x, y| image::Luma([rgba.get_pixel(x, y)[3]]))
            }
            None => {
                let other = input.to_luma_alpha8();
                image::GrayImage::from_fn(w, h, |x, y| image::Luma([other.get_pixel(x, y)[1]]))
            }
        };
        let alpha = imageops::resize(&plane, w * scale, h * scale, imageops::FilterType::Triangle);
        let mut rgba = DynamicImage::ImageRgb8(out).into_rgba8();
        for (p, a) in rgba.pixels_mut().zip(alpha.pixels()) {
            p[3] = a[0]
        }
        Ok(DynamicImage::ImageRgba8(rgba))
    } else {
        Ok(DynamicImage::ImageRgb8(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn cached_lanczos3_matches_imageops_closely() {
        let mut scratch = Lanczos3Scratch::default();
        for (sw, sh, dw, dh) in [(560u32, 560u32, 280u32, 280u32), (128, 96, 64, 48)] {
            let mut src = vec![0u8; (sw * sh * 3) as usize];
            for y in 0..sh {
                for x in 0..sw {
                    let i = ((y * sw + x) * 3) as usize;
                    src[i] = ((x * 7 + y * 13) & 0xff) as u8;
                    src[i + 1] = ((x * 3 + y * 19 + 40) & 0xff) as u8;
                    src[i + 2] = (((x * 11) ^ (y * 5)) & 0xff) as u8;
                }
            }
            let view = ImageBuffer::<Rgb<u8>, &[u8]>::from_raw(sw, sh, src.as_slice()).unwrap();
            let reference = imageops::resize(&view, dw, dh, imageops::FilterType::Lanczos3);
            let actual = scratch.resize_rgb(&src, sw, sh, dw, dh);
            assert_eq!(actual.len(), reference.as_raw().len());
            let mut max_diff = 0u8;
            let mut mse = 0.0f64;
            for (&a, &b) in actual.iter().zip(reference.as_raw().iter()) {
                let d = a.abs_diff(b);
                max_diff = max_diff.max(d);
                mse += f64::from(d) * f64::from(d);
            }
            mse /= actual.len() as f64;
            let psnr = if mse == 0.0 {
                f64::INFINITY
            } else {
                10.0 * (255.0 * 255.0 / mse).log10()
            };
            assert!(max_diff <= 1, "expected max_diff <= 1, got {max_diff}");
            assert!(psnr > 55.0, "expected PSNR > 55 dB, got {psnr:.2} dB");
        }
    }
}
