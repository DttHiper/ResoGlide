use image::{DynamicImage, Rgba, RgbaImage};
use resoglide_core::{
    Result,
    animation::{self, Input},
    models::{self, CATALOG},
    still,
};
use std::{fs, path::PathBuf};

#[test]
#[ignore = "requires RESOGLIDE_PHOTOS, RESOGLIDE_MODEL and ORT_DYLIB_PATH"]
fn switch_sessions_odd_edges_and_animation() -> Result<()> {
    let photos = PathBuf::from(std::env::var_os("RESOGLIDE_PHOTOS").unwrap());
    let x2 = photos.join("2model.onnx");
    let x4 = photos.join("4model.onnx");
    let anime = PathBuf::from(std::env::var_os("RESOGLIDE_MODEL").unwrap());
    assert!(models::load(&x4, Some(&CATALOG[1])).is_err());
    let image = DynamicImage::ImageRgba8(RgbaImage::from_fn(145, 17, |x, y| {
        Rgba([x as u8, (y * 15) as u8, 42, if x == 0 { 0 } else { 255 }])
    }));
    let mut results = vec![];
    for (model, scale) in [(&x2, 2), (&x4, 4), (&anime, 4), (&x2, 2)] {
        let mut steps = 0;
        let (out, provider) = still::enhance(&image, model, scale, false, |n, total, _| {
            steps = n;
            assert_eq!(total, 2)
        })?;
        assert_eq!(steps, 2);
        assert!(provider.contains("CPUExecutionProvider"));
        assert_eq!((out.width(), out.height()), (145 * scale, 17 * scale));
        let rgba = out.into_rgba8();
        assert_eq!(rgba.get_pixel(0, 0)[3], 0);
        assert_eq!(rgba.get_pixel(145 * scale - 1, 17 * scale - 1)[3], 255);
        results.push(rgba);
    }
    assert_ne!(results[1], results[2]);
    assert_eq!(results[0], results[3]);
    let dir = tempfile::tempdir()?;
    let gif = dir.path().join("sample.gif");
    let mut enc = gif::Encoder::new(fs::File::create(&gif)?, 11, 9, &[0, 0, 0, 220, 90, 70])?;
    enc.set_repeat(gif::Repeat::Finite(2))?;
    for delay in [4, 9] {
        let mut pixels = vec![1; 99];
        pixels[delay as usize] = 0;
        enc.write_frame(&gif::Frame {
            width: 11,
            height: 9,
            delay,
            transparent: Some(0),
            buffer: pixels.into(),
            ..Default::default()
        })?;
    }
    drop(enc.into_inner()?);
    let Input::Animation(clip) = animation::open(&gif)? else {
        panic!()
    };
    let (two, _) = clip.enhance(&x2, 2, false, |_, _, _| {})?;
    let webp = dir.path().join("two.webp");
    two.save(&webp, true, |_, _| {})?;
    let Input::Animation(decoded) = animation::open(&webp)? else {
        panic!()
    };
    assert_eq!((decoded.w, decoded.h), (22, 18));
    let (four, _) = decoded.enhance(&x4, 4, false, |_, _, _| {})?;
    assert_eq!((four.w, four.h, four.plays), (88, 72, 3));
    assert_eq!(four.delays, [40, 90]);
    four.save(&dir.path().join("four.gif"), false, |_, _| {})?;
    Ok(())
}
