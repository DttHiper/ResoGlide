use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use resoglide_core::{
    Picture, Result,
    animation::{self, Input},
    resolution::{resize, resolve},
    still,
};
use std::{fs, io::Cursor};

#[test]
fn ratio_rounding_and_limits() -> Result<()> {
    assert_eq!(resolve((401, 200), 2, None, Some(100))?, (201, 100));
    assert_eq!(resolve((400, 201), 2, Some(501), None)?, (501, 252));
    assert_eq!(resolve((400, 1), 2, Some(1), None)?, (1, 1));
    assert_eq!(resolve((50, 24), 4, Some(150), Some(70))?, (150, 70));
    assert_eq!(resolve((50, 24), 4, None, None)?, (200, 96));
    for width in [0, 401, 16384, u32::MAX] {
        assert!(resolve((100, 80), 2, Some(width), None).is_err());
    }
    assert!(resolve((1, 1), 8, None, None).is_err());
    assert!(resolve((u32::MAX, 2), 2, None, None).is_err());
    assert!(resolve((4096, 2), 4, Some(100), None).is_err());
    assert!(resolve((2000, 1500), 2, Some(8000), Some(6000)).is_err());
    Ok(())
}

#[test]
fn coverage_ignores_hidden_color_and_preserves_identity() -> Result<()> {
    let input = Picture::ImageRgba8(RgbaImage::from_fn(2, 1, |x, _| {
        if x == 0 {
            Rgba([255, 0, 0, 0])
        } else {
            Rgba([0, 150, 255, 255])
        }
    }));
    assert_eq!(resize(input.clone(), (2, 1))?, input);
    assert_eq!(
        resize(input.clone(), (1, 1))?
            .into_rgba8()
            .get_pixel(0, 0)
            .0,
        [0, 150, 255, 128]
    );
    let enlarged = resize(input, (4, 3))?.into_rgba8();
    assert_eq!(enlarged.get_pixel(1, 0).0, [0, 150, 255, 64]);
    assert_eq!(enlarged.get_pixel(2, 2).0, [0, 150, 255, 191]);
    let rgb = Picture::ImageRgb8(RgbImage::from_pixel(17, 31, Rgb([5, 30, 90])));
    let resized = resize(rgb, (29, 3))?;
    assert!(
        resized
            .as_rgb8()
            .unwrap()
            .pixels()
            .all(|p| p.0 == [5, 30, 90])
    );
    Ok(())
}

#[test]
fn formats_defaults_and_no_clobber() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let img = Picture::ImageRgb8(RgbImage::from_fn(129, 87, |x, y| {
        Rgb([(x * 2) as u8, (x * y) as u8, (y * 3) as u8])
    }));
    for (ext, format) in [
        ("png", ImageFormat::Png),
        ("jpg", ImageFormat::Jpeg),
        ("webp", ImageFormat::WebP),
    ] {
        let mut legacy = Cursor::new(vec![]);
        img.write_to(&mut legacy, format)?;
        let path = tmp.path().join(format!("original.{ext}"));
        still::save_with(&img, &path, 75, 0)?;
        assert_eq!(legacy.into_inner(), fs::read(path)?);
    }
    for c in 0..=2 {
        let path = tmp.path().join(format!("{c}.png"));
        still::save_with(&img, &path, 75, c)?;
        assert_eq!(still::open(&path)?, img);
    }
    let mut jpeg = vec![];
    for q in [50, 95] {
        let path = tmp.path().join(format!("{q}.jpg"));
        still::save_with(&img, &path, q, 0)?;
        assert_eq!(still::open(&path)?.width(), 129);
        jpeg.push(fs::read(path)?);
    }
    assert_ne!(jpeg[0], jpeg[1]);
    let path = tmp.path().join("çıktı.bmp");
    still::save(&img, &path)?;
    let Input::Still(decoded) = animation::open(&path)? else {
        unreachable!()
    };
    assert_eq!(decoded, img);
    let mut bytes = fs::read(&path)?;
    assert!(still::save(&img, &path).is_err());
    assert_eq!(fs::read(&path)?, bytes);
    bytes[28] = 32;
    fs::write(&path, bytes)?;
    assert!(still::open(&path).is_err());
    Ok(())
}

#[test]
fn invalid_options_publish_nothing() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let img = Picture::new_rgba8(21, 19);
    for name in ["a.jpg", "a.bmp", "a.gif"] {
        assert!(still::save(&img, &tmp.path().join(name)).is_err());
    }
    for (q, c) in [(0, 0), (101, 0), (75, 3)] {
        assert!(still::save_with(&img, &tmp.path().join("invalid.png"), q, c).is_err());
    }
    assert_eq!(fs::read_dir(tmp.path())?.count(), 0);
    Ok(())
}
