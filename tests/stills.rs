use image::{DynamicImage, Rgba, RgbaImage};
use resoglide_core::{Result, cancel, reset, still};

fn rgba(w: u32, h: u32) -> DynamicImage {
    RgbaImage::from_fn(w, h, |x, y| {
        Rgba([
            (x % 256) as u8,
            (y % 256) as u8,
            120,
            if x < w / 2 { 0 } else { 255 },
        ])
    })
    .into()
}

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[test]
fn codecs_and_limits() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let input = rgba(321, 179);
    for ext in ["png", "webp", "jpg"] {
        let path = dir.path().join(format!("sınama.{ext}"));
        if ext == "jpg" {
            assert!(still::save(&input, &path).is_err());
            still::save(&DynamicImage::ImageRgb8(input.to_rgb8()), &path)?;
        } else {
            still::save(&input, &path)?;
            assert_eq!(still::open(&path)?.as_bytes(), input.as_bytes());
        }
        assert_eq!(still::open(&path)?.width(), 321);
        assert!(still::save(&input, &path).is_err());
    }
    let bad = dir.path().join("bad.jpg");
    for bytes in [
        b"not an image".as_slice(),
        b"\xff\xd8\xff",
        b"RIFF0000WEBP",
        b"\x89PNG\r\n\x1a\n",
    ] {
        std::fs::write(&bad, bytes)?;
        assert!(still::open(&bad).is_err());
    }
    assert!(still::dimensions(&input, 3).is_err());
    assert!(still::dimensions(&rgba(4096, 1), 4).is_err());
    assert!(still::dimensions(&rgba(2000, 1200), 4).is_err());
    Ok(())
}

fn model() -> std::path::PathBuf {
    std::env::var_os("RESOGLIDE_MODEL").unwrap().into()
}

#[test]
#[ignore = "real model"]
fn tiles_and_cancel() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let input = rgba(193, 167);
    let mut steps = vec![];
    let (out, _) = still::enhance(&input, &model(), 2, false, |n, t, _| steps.push((n, t)))?;
    assert_eq!(steps, [(1, 4), (2, 4), (3, 4), (4, 4)]);
    assert_eq!((out.width(), out.height()), (386, 334));
    let data = out.as_rgba8().unwrap();
    let prior_alpha = image::imageops::resize(
        &input.to_luma_alpha8(),
        386,
        334,
        image::imageops::FilterType::Triangle,
    );
    assert!(
        data.pixels()
            .zip(prior_alpha.pixels())
            .all(|(p, a)| p[3] == a[1])
    );
    assert_eq!(data.get_pixel(0, 0)[3], 0);
    assert_eq!(data.get_pixel(385, 333)[3], 255);
    // Compare both seams and their intersection against a single full-frame run.
    let dir = tempfile::tempdir()?;
    let mut session = resoglide_core::inference::session(
        &resoglide_core::inference::model(&model())?,
        false,
        dir.path(),
    )?;
    let raw = resoglide_core::media::Image {
        w: 193,
        h: 167,
        rgb: input.to_rgb8().into_raw(),
    };
    let whole = resoglide_core::inference::run(&raw, &mut session, 4)?;
    let (tiled, _) = still::enhance(&input, &model(), 4, false, |_, _, _| {})?;
    let mut delta = 0u64;
    let mut channels = 0;
    for (x, y, p) in tiled.to_rgb8().enumerate_pixels() {
        if (384..432).contains(&x) || (384..432).contains(&y) {
            for c in 0..3 {
                delta += u64::from(p[c].abs_diff(whole.rgb[((y * whole.w + x) * 3) as usize + c]));
                channels += 1;
            }
        }
    }
    let mae = delta as f64 / channels as f64;
    eprintln!("Overlap MAE {mae:.4}/255");
    assert!(mae < 2.);
    let mut done = 0;
    let result = still::enhance(&input, &model(), 4, false, |n, _, _| {
        done = n;
        cancel()
    });
    reset();
    assert_eq!(done, 1);
    assert_eq!(result.unwrap_err().to_string(), "Cancelled");
    let (retry, _) = still::enhance(&rgba(12, 9), &model(), 2, false, |_, _, _| {})?;
    let path = dir.path().join("retry.png");
    still::save(&retry, &path)?;
    assert_eq!(still::open(&path)?.width(), 24);
    Ok(())
}

#[test]
fn rejects_animated_png() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("moving.png");
    let mut encoder = png::Encoder::new(std::fs::File::create(&path)?, 1, 1);
    encoder.set_animated(2, 0)?;
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&[10])?;
    writer.write_image_data(&[20])?;
    writer.finish()?;
    assert!(
        still::open(&path)
            .unwrap_err()
            .to_string()
            .contains("Animated")
    );
    Ok(())
}

#[test]
fn duplicate_border_windows_are_counted_once() {
    use resoglide_core::tile_count;
    for width in 1u32..=16383 {
        let expected = if width <= 140 {
            1
        } else {
            let last = (width - 12).div_ceil(96) - 1;
            let previous = (last - 1) * 96;
            last + u32::from(previous.saturating_sub(16) < width - 140)
        };
        assert_eq!(tile_count(width, 1), expected);
        assert_eq!(tile_count(1, width), expected);
    }
    assert_eq!(tile_count(1920, 1080), 220);
    assert_eq!(tile_count(1280, 720), 112);
}

#[test]
#[ignore = "real model"]
fn extended_edge_keeps_last_pixel_and_odd_alpha() -> Result<()> {
    let _guard = SERIAL.lock().unwrap();
    let source = rgba(219, 11);
    let mut steps = vec![];
    let (out, _) = still::enhance(&source, &model(), 4, false, |n, t, _| steps.push((n, t)))?;
    assert_eq!(steps, [(1, 2), (2, 2)]);
    let right = source.crop_imm(79, 0, 140, 11);
    let (reference, _) = still::enhance(&right, &model(), 4, false, |_, _, _| {})?;
    assert_eq!(
        out.crop_imm(204 * 4, 0, 15 * 4, 44),
        reference.crop_imm(125 * 4, 0, 15 * 4, 44)
    );
    Ok(())
}
