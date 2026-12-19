//! A missing axis follows the original aspect ratio. Two explicit axes allow stretching.
use crate::{Picture, Result, checkpoint, still::MAX_OUTPUT};
use image::{ImageBuffer, Pixel, RgbaImage};

pub type Size = (u32, u32);

pub fn validate((w, h): Size) -> Result<()> {
    if w.min(h) == 0 || w.max(h) > 16383 || u64::from(w) * u64::from(h) > MAX_OUTPUT {
        return Err("output_size:".into());
    }
    Ok(())
}

pub fn resolve((w, h): Size, scale: u32, width: Option<u32>, height: Option<u32>) -> Result<Size> {
    validate((w, h))?;
    if !matches!(scale, 2 | 4) {
        return Err("model_selection:".into());
    }
    let base = (w * scale, h * scale);
    validate(base)?;
    if width
        .into_iter()
        .chain(height)
        .any(|v| !(1..=16383).contains(&v))
    {
        return Err("output_size:".into());
    }
    // Each product is bounded by 16383². Round once against the original.
    let size = match (width, height) {
        (None, None) => base,
        (Some(x), None) => (x, ((x * h + w / 2) / w).max(1)),
        (None, Some(y)) => (((y * w + h / 2) / h).max(1), y),
        (Some(x), Some(y)) => (x, y),
    };
    validate(size)?;
    if size.0 > w * 4 || size.1 > h * 4 {
        return Err("output_size:".into());
    }
    Ok(size)
}

// In units of 1/(2 * dst) source pixels, integrate the destination footprint
// for reduction, or a one-pixel footprint (linear interpolation) for enlargement.
fn weights(index: u32, src: u32, dst: u32) -> impl Iterator<Item = (u32, u64)> {
    let unit = 2 * dst;
    let center = (2 * index + 1) * src;
    let radius = src.max(dst);
    let left = center.saturating_sub(radius);
    let right = (center + radius).min(src * unit);
    (left / unit..right.div_ceil(unit))
        .map(move |i| (i, u64::from(right.min((i + 1) * unit) - left.max(i * unit))))
}

fn sample<P: Pixel<Subpixel = u8>>(
    src: &ImageBuffer<P, Vec<u8>>,
    (w, h): Size,
) -> Result<ImageBuffer<P, Vec<u8>>> {
    checkpoint()?;
    let mut out = ImageBuffer::<P, Vec<u8>>::new(w, h);
    for y in 0..h {
        checkpoint()?;
        for x in 0..w {
            let mut sum = [0u64; 3];
            let mut alpha = 0;
            let mut area = 0;
            for (j, wy) in weights(y, src.height(), h) {
                if j % 64 == 0 {
                    checkpoint()?;
                }
                for (i, wx) in weights(x, src.width(), w) {
                    let p = src.get_pixel(i, j).channels();
                    let weight = wx * wy;
                    let opacity = weight * u64::from(*p.get(3).unwrap_or(&255));
                    area += weight;
                    alpha += opacity;
                    for k in 0..3 {
                        sum[k] += opacity * u64::from(p[k]);
                    }
                }
            }
            let dst = out.get_pixel_mut(x, y).channels_mut();
            for k in 0..3 {
                dst[k] = (sum[k] + alpha / 2).checked_div(alpha).unwrap_or(0) as u8;
            }
            if dst.len() == 4 {
                dst[3] = ((alpha + area / 2) / area) as u8;
            }
        }
    }
    Ok(out)
}

pub(crate) fn rgba(frame: &RgbaImage, size: Size) -> Result<RgbaImage> {
    sample(frame, size)
}

/// Resamples an opaque RGB8 frame into a reusable destination buffer using the
/// exact same area/linear footprint weights as [`resize`].
pub(crate) fn sample_rgb_into(src: &image::RgbImage, size: Size, out: &mut Vec<u8>) -> Result<()> {
    validate((src.width(), src.height()))?;
    validate(size)?;
    let (w, h) = size;
    let byte_len = (w as usize) * (h as usize) * 3;
    out.resize(byte_len, 0);
    if (src.width(), src.height()) == size {
        out.copy_from_slice(src.as_raw());
        return Ok(());
    }
    checkpoint()?;
    let src_raw = src.as_raw();
    let src_stride = src.width() as usize * 3;
    for y in 0..h {
        checkpoint()?;
        let row_out = y as usize * w as usize * 3;
        for x in 0..w {
            let mut sum = [0u64; 3];
            let mut area = 0u64;
            for (j, wy) in weights(y, src.height(), h) {
                if j % 64 == 0 {
                    checkpoint()?;
                }
                let row_in = j as usize * src_stride;
                for (i, wx) in weights(x, src.width(), w) {
                    let off = row_in + i as usize * 3;
                    let weight = wx * wy;
                    area += weight;
                    sum[0] += weight * u64::from(src_raw[off]);
                    sum[1] += weight * u64::from(src_raw[off + 1]);
                    sum[2] += weight * u64::from(src_raw[off + 2]);
                }
            }
            let dst = &mut out[row_out + x as usize * 3..row_out + x as usize * 3 + 3];
            for k in 0..3 {
                dst[k] = (sum[k] + area / 2).checked_div(area).unwrap_or(0) as u8;
            }
        }
    }
    Ok(())
}

pub fn resize(image: Picture, size: Size) -> Result<Picture> {
    validate((image.width(), image.height()))?;
    validate(size)?;
    if (image.width(), image.height()) == size {
        return Ok(image);
    }
    match image {
        Picture::ImageRgb8(rgb) => Ok(Picture::ImageRgb8(sample(&rgb, size)?)),
        Picture::ImageRgba8(rgba) => Ok(Picture::ImageRgba8(sample(&rgba, size)?)),
        _ => Err("Expected RGB8 or RGBA8".into()),
    }
}
