use super::{FrameFormat, VideoFrame};
use image::{ImageBuffer, Rgb, RgbImage, codecs::jpeg::JpegEncoder};

// Use at most two adjacent samples per axis, even for large reductions.
// This avoids a full-width floating-point intermediate on every update.
fn sample_pairs(input: u32, output: u32) -> Vec<(u32, u32)> {
    let edge = |i: u32| u64::from(i) * u64::from(input) / u64::from(output);
    (0..output)
        .map(|i| {
            let end = edge(i + 1) - 1;
            let first = (edge(i) + end) / 2;
            (first as u32, (first + 1).min(end) as u32)
        })
        .collect()
}

impl VideoFrame {
    /// A small, best-effort view of a processed RGB frame. Borrow the original
    /// allocation so previewing an 8K frame never clones its full pixel data.
    pub fn preview_jpeg(&self) -> Option<Vec<u8>> {
        let (w, h) = (self.format.width, self.format.height);
        if w == 0 || h == 0 || self.format != FrameFormat::rgb24(w, h) {
            return None;
        }
        let source = ImageBuffer::<Rgb<u8>, _>::from_raw(w, h, self.data.as_slice())?;
        let mut data = Vec::new();
        let mut encoder = JpegEncoder::new_with_quality(&mut data, 85);
        let longest = w.max(h);
        if longest <= 640 {
            encoder.encode_image(&source).ok()?;
        } else {
            let fit = |n: u32| ((u64::from(n) * 640) / u64::from(longest)).max(1) as u32;
            let xs = sample_pairs(w, fit(w));
            let ys = sample_pairs(h, fit(h));
            let view = RgbImage::from_fn(fit(w), fit(h), |x, y| {
                let (l, r) = xs[x as usize];
                let (t, b) = ys[y as usize];
                let pixels = [
                    source.get_pixel(l, t),
                    source.get_pixel(l, b),
                    source.get_pixel(r, t),
                    source.get_pixel(r, b),
                ];
                Rgb(std::array::from_fn(|c| {
                    let sum: u16 = pixels.iter().map(|p| u16::from(p[c])).sum();
                    ((sum + 2) / 4) as u8
                }))
            });
            encoder.encode_image(&view).ok()?;
        }
        Some(data)
    }
}

#[test]
fn preview_keeps_portrait_aspect_and_softens_single_pixel_stripes() {
    use super::{FrameTimestamp, Rational};
    let frame = VideoFrame::new(
        FrameFormat::rgb24(128, 1280),
        FrameTimestamp::from_pts(0, Some(0), Rational { num: 1, den: 24 }, Some(1)),
        [0, 0, 0, 255, 255, 255].repeat(64 * 1280),
    )
    .unwrap();
    let jpeg = frame.preview_jpeg().unwrap();
    let image = image::load_from_memory(&jpeg).unwrap().to_rgb8();
    assert_eq!(image.dimensions(), (64, 640));
    assert!(
        image
            .pixels()
            .all(|p| p.0.iter().all(|v| (124..=132).contains(v)))
    );
}
