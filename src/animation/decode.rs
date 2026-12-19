use super::{MAX_FRAMES, limits};
use crate::{Result, checkpoint};
use image::{Rgba, RgbaImage};
use std::io::{BufRead, Seek};

pub fn frames(
    reader: impl BufRead + Seek,
    gif: bool,
    mut emit: impl FnMut(&RgbaImage, u32) -> Result<()>,
) -> Result<u32> {
    if gif {
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::RGBA);
        options.check_frame_consistency(true);
        options.set_memory_limit(gif::MemoryLimit::Bytes((40 << 20).try_into().unwrap()));
        let mut d = options.read_info(reader)?;
        let (w, h) = (u32::from(d.width()), u32::from(d.height()));
        limits(w, h, 1)?;
        let mut canvas = RgbaImage::new(w, h);
        let mut n = 0;
        while let Some(f) = d.read_next_frame()? {
            checkpoint()?;
            n += 1;
            if n > MAX_FRAMES
                || f.width == 0
                || f.height == 0
                || u32::from(f.left) + u32::from(f.width) > w
                || u32::from(f.top) + u32::from(f.height) > h
            {
                return Err("Invalid GIF frame count or size".into());
            }
            let prior = (f.dispose == gif::DisposalMethod::Previous).then(|| canvas.clone());
            let mut pixels = f.buffer.as_chunks::<4>().0.iter();

            for y in 0..u32::from(f.height) {
                for x in 0..u32::from(f.width) {
                    let dst = canvas.get_pixel_mut(u32::from(f.left) + x, u32::from(f.top) + y);

                    let src = pixels.next().ok_or("Truncated GIF patch")?;
                    if src[3] != 0 {
                        *dst = Rgba(*src)
                    }
                }
            }
            emit(&canvas, u32::from(f.delay) * 10)?;
            if let Some(prev) = prior {
                canvas = prev
            } else if f.dispose == gif::DisposalMethod::Background {
                for y in 0..u32::from(f.height) {
                    for x in 0..u32::from(f.width) {
                        canvas.put_pixel(u32::from(f.left) + x, u32::from(f.top) + y, Rgba([0; 4]))
                    }
                }
            }
        }
        return Ok(match d.repeat() {
            gif::Repeat::Infinite => 0,
            gif::Repeat::Finite(r) => u32::from(r) + 1,
        });
    }
    let mut d = image_webp::WebPDecoder::new(reader)?;
    d.set_memory_limit(128 << 20);
    let (w, h) = d.dimensions();
    if !d.is_animated() {
        return Err("Expected animated WebP".into());
    }
    limits(w, h, d.num_frames() as usize)?;
    let mut bytes = vec![0; d.output_buffer_size().ok_or("Invalid WebP dimensions")?];
    let mut canvas = RgbaImage::new(w, h);
    for _ in 0..d.num_frames() {
        checkpoint()?;
        let ms = d.read_frame(&mut bytes)?;
        if d.has_alpha() {
            canvas.as_mut().copy_from_slice(&bytes)
        } else {
            for (p, c) in canvas.pixels_mut().zip(bytes.as_chunks::<3>().0) {
                *p = Rgba([c[0], c[1], c[2], 255])
            }
        }
        emit(&canvas, ms)?;
    }
    Ok(match d.loop_count() {
        image_webp::LoopCount::Forever => 0,
        image_webp::LoopCount::Times(n) => u32::from(n.get()),
    })
}
