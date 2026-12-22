use crate::{Result, checkpoint};
use png::{BitDepth, ColorType};
use std::{
    fs::File,
    io::{Cursor, Read},
    path::Path,
};

#[derive(Clone)]
pub struct Image {
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
}

pub fn bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let meta = path
        .symlink_metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() > limit {
        return Err(format!(
            "Expected regular file up to {limit} bytes: {}",
            path.display()
        )
        .into());
    }
    let mut data = Vec::with_capacity(usize::try_from(meta.len())?);
    File::open(path)?.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err("File exceeds limit".into());
    }
    Ok(data)
}

pub fn decode(data: &[u8], max: u32) -> Result<Image> {
    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_limits(png::Limits { bytes: 2 << 20 });
    let info = decoder.read_header_info()?;
    let (w, h) = (info.width, info.height);
    if w > max || h > max || info.color_type != ColorType::Rgb || info.bit_depth != BitDepth::Eight
    {
        return Err(format!("Expected RGB8 PNG up to {max}x{max}").into());
    }
    let mut reader = decoder.read_info()?;
    if reader.info().animation_control.is_some() || reader.info().trns.is_some() {
        return Err("Animation and transparency unsupported".into());
    }
    let mut rgb = vec![0; (w * h * 3) as usize];
    reader.next_frame(&mut rgb)?;
    reader.finish()?;
    Ok(Image { w, h, rgb })
}

impl Image {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let mut encoder = png::Encoder::new(&mut data, self.w, self.h);
        encoder.set_color(ColorType::Rgb);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.rgb)?;
        writer.finish()?;
        Ok(data)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        tmp.write_all(&self.encode()?)?;
        tmp.as_file().sync_all()?;
        let decoded = decode(&bounded(tmp.path(), 1 << 20)?, 256)?;
        if (decoded.w, decoded.h) != (self.w, self.h) || decoded.rgb != self.rgb {
            return Err("PNG verification failed".into());
        }
        checkpoint()?;
        tmp.persist_noclobber(path)?;
        Ok(())
    }
}

pub fn fixture() -> Image {
    let mut rgb = Vec::new();
    for y in 0..24 {
        for x in 0..32 {
            rgb.extend(if (x - 16i32).pow(2) + (y - 12i32).pow(2) < 64 {
                [255, 172, 42]
            } else {
                [x as u8 * 7, y as u8 * 10, 140]
            });
        }
    }
    Image { w: 32, h: 24, rgb }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_or_oversized_input() -> Result<()> {
        assert!(decode(b"wrong signature", 64).is_err());
        let png = fixture().encode()?;
        assert!(decode(&png[..png.len() / 2], 64).is_err());
        let wide = Image {
            w: 65,
            h: 1,
            rgb: vec![0; 65 * 3],
        }
        .encode()?;
        assert!(decode(&wide, 64).is_err());
        let file = tempfile::NamedTempFile::new()?;
        file.as_file().set_len((1 << 20) + 1)?;
        assert!(bounded(file.path(), 1 << 20).is_err());
        Ok(())
    }

    #[test]
    fn cancelled_or_colliding_save_leaves_no_temporary_file() -> Result<()> {
        use crate::{CANCEL, Ordering};
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test.png");
        CANCEL.store(true, Ordering::Relaxed);
        let result = fixture().save(&path);
        CANCEL.store(false, Ordering::Relaxed);
        assert!(result.unwrap_err().to_string().contains("Cancelled"));
        assert_eq!(dir.path().read_dir()?.count(), 0);
        std::fs::write(&path, b"existing")?;
        assert!(fixture().save(&path).is_err());
        assert_eq!(std::fs::read(&path)?, b"existing");
        assert_eq!(dir.path().read_dir()?.count(), 1);
        Ok(())
    }
}
