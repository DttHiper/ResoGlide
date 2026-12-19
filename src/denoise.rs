//! Conventional edge-aware filtering in source coordinates, before padding or tiling.
use crate::{Picture, Result, checkpoint};
use image::{GenericImageView, RgbImage};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Denoise {
    Off,
    Moderate,
    Strong,
}

impl TryFrom<u8> for Denoise {
    type Error = &'static str;
    fn try_from(value: u8) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Off),
            1 => Ok(Self::Moderate),
            2 => Ok(Self::Strong),
            _ => Err("invalid_denoise:"),
        }
    }
}

impl Denoise {
    /// Direct RGB8 edge-aware denoising reusing `out` capacity without RGBA
    /// conversion, matching [`Denoise::prepare`] pixel-for-pixel on opaque RGB images.
    pub(crate) fn prepare_rgb_slice_into(
        self,
        src: &[u8],
        (w, h): (u32, u32),
        out: &mut Vec<u8>,
    ) -> Result<()> {
        checkpoint()?;
        let bytes = (w as usize) * (h as usize) * 3;
        if src.len() != bytes {
            return Err("Invalid RGB frame buffer".into());
        }
        out.resize(bytes, 0);
        let range: u32 = match self {
            Self::Off => {
                out.copy_from_slice(src);
                return Ok(());
            }
            Self::Moderate => 20,
            Self::Strong => 36,
        };
        let limit = 3 * range.pow(2);
        let stride = w as usize * 3;
        for y in 0..h {
            checkpoint()?;
            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(h - 1);
            for x in 0..w {
                let x_min = x.saturating_sub(1);
                let x_max = (x + 1).min(w - 1);
                let center_idx = y as usize * stride + x as usize * 3;
                let center = [src[center_idx], src[center_idx + 1], src[center_idx + 2]];
                let mut sum = [0u32; 3];
                let mut total = 0u32;
                for j in y_min..=y_max {
                    let row_off = j as usize * stride;
                    for i in x_min..=x_max {
                        let idx = row_off + i as usize * 3;
                        let p = [src[idx], src[idx + 1], src[idx + 2]];
                        let distance: u32 = (0..3)
                            .map(|k| u32::from(p[k].abs_diff(center[k])).pow(2))
                            .sum();
                        let weight =
                            limit.saturating_sub(distance) * if i == x && j == y { 2 } else { 1 };
                        total += weight;
                        for k in 0..3 {
                            sum[k] += weight * u32::from(p[k]);
                        }
                    }
                }
                let dst = &mut out[center_idx..center_idx + 3];
                for k in 0..3 {
                    dst[k] = ((sum[k] + total / 2) / total) as u8;
                }
            }
        }
        Ok(())
    }

    pub fn prepare(self, input: &Picture) -> Result<RgbImage> {
        checkpoint()?;
        let range: u32 = match self {
            Self::Off => return Ok(input.to_rgb8()),
            Self::Moderate => 20,
            Self::Strong => 36,
        };
        let limit = 3 * range.pow(2);
        let (w, h) = input.dimensions();
        let mut rgb = RgbImage::new(w, h);
        for y in 0..h {
            checkpoint()?;
            for x in 0..w {
                let center = input.get_pixel(x, y);
                let dst = rgb.get_pixel_mut(x, y);
                if center[3] != 255 {
                    dst.0.copy_from_slice(&center.0[..3]);
                    continue;
                }
                let mut sum = [0u32; 3];
                let mut total = 0;
                // Truncated quadratic range weights shared by all channels.
                // The center always contributes, including for one-pixel images.
                for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for i in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let p = input.get_pixel(i, j);
                        if p[3] != 255 {
                            continue;
                        }
                        let distance: u32 = (0..3)
                            .map(|k| u32::from(p[k].abs_diff(center[k])).pow(2))
                            .sum();
                        let weight =
                            limit.saturating_sub(distance) * if i == x && j == y { 2 } else { 1 };
                        total += weight;
                        for k in 0..3 {
                            sum[k] += weight * u32::from(p[k]);
                        }
                    }
                }
                dst.0 = sum.map(|s| ((s + total / 2) / total) as u8);
            }
        }
        Ok(rgb)
    }
}
