use image::{RgbImage, Rgba, RgbaImage};
use resoglide_core::{
    Denoise, Picture, Result,
    animation::{self, Input},
    cancel, models, reset, still,
};
use std::{env, fs::File, path::PathBuf, sync::Mutex};

static LOCK: Mutex<()> = Mutex::new(());

#[test]
fn strength_noise_edges_and_alpha() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let input: Picture = RgbaImage::from_fn(32, 16, |x, y| {
        let base = if x < 16 { 40 } else { 200 };
        let jitter = ((x * 23 + y * 31 + x * y) % 25) as u8;
        let v = base + jitter;
        Rgba([v, v, v, 255])
    })
    .into();
    let original = input.to_rgb8();
    assert_eq!(Denoise::Off.prepare(&input)?, original);
    let error = |img: &RgbImage| {
        img.enumerate_pixels()
            .map(|(x, _, p)| {
                assert_eq!(p[0], p[1]);
                assert_eq!(p[0], p[2]);
                let diff = p[0].abs_diff(if x < 16 { 52 } else { 212 });
                assert!(diff <= 12);
                u32::from(diff).pow(2)
            })
            .sum::<u32>()
    };
    let mid = Denoise::Moderate.prepare(&input)?;
    let strong = Denoise::Strong.prepare(&input)?;
    assert!(error(&strong) < error(&mid) && error(&mid) < error(&original));
    assert_eq!(strong, Denoise::Strong.prepare(&input)?);
    let edge: Picture = RgbaImage::from_fn(3, 1, |x, _| {
        Rgba([[90, 100, 120, 0], [103, 112, 133, 255], [91, 96, 126, 128]][x as usize])
    })
    .into();
    assert_eq!(Denoise::Strong.prepare(&edge)?, edge.to_rgb8());
    assert!(Denoise::try_from(3).is_err());
    Ok(())
}

fn runner() -> Result<still::Runner> {
    let path = PathBuf::from(env::var_os("RESOGLIDE_MODEL").unwrap());
    Ok(still::Runner::new(models::load(&path, None)?, false))
}

#[test]
#[ignore = "requires the verified model and ONNX Runtime"]
fn tiled_preparation_neutral_reuse_limits_and_cancel() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let mut runner = runner()?;
    let img: Picture = RgbaImage::from_fn(151, 29, |x, y| {
        Rgba([100 + ((x * y) % 36) as u8, 85, 150, (x * 2).min(255) as u8])
    })
    .into();
    let mut filtered = img.to_rgba8();
    for (p, s) in filtered
        .pixels_mut()
        .zip(Denoise::Strong.prepare(&img)?.pixels())
    {
        p.0[..3].copy_from_slice(&s.0);
    }
    let path = PathBuf::from(env::var_os("RESOGLIDE_MODEL").unwrap());
    let (reference, _) = still::enhance(&img, &path, 2, false, |_, _, _| {})?;
    let input = Input::Still(img);
    let too_wide = Input::Still(Picture::new_rgb8(4096, 1));
    assert!(
        runner
            .enhance(&too_wide, 4, Denoise::Strong, |_, _, _| panic!())
            .is_err()
    );
    cancel();
    let interrupted = resoglide_core::resolution::resize(reference.clone(), (120, 20));
    let cancelled = Denoise::Strong.prepare(&reference);
    reset();
    assert_eq!(interrupted.unwrap_err().to_string(), "Cancelled");
    assert_eq!(cancelled.unwrap_err().to_string(), "Cancelled");
    let result = runner.enhance(&input, 2, Denoise::Strong, |n, total, _| {
        assert_eq!((n, total), (1, 2));
        cancel()
    });
    reset();
    assert_eq!(result.err().unwrap().to_string(), "Cancelled");
    let mut run = |source: &Input, level| -> Result<Picture> {
        let (Input::Still(img), _) = runner.enhance(source, 2, level, |_, _, _| {})? else {
            unreachable!()
        };
        Ok(img)
    };
    let enhanced = run(&input, Denoise::Strong)?;
    assert_ne!(enhanced, reference);
    assert_eq!(enhanced, run(&Input::Still(filtered.into()), Denoise::Off)?);
    assert_eq!(reference, run(&input, Denoise::Off)?);
    assert!(
        reference
            .to_rgba8()
            .pixels()
            .zip(enhanced.to_rgba8().pixels())
            .all(|(p, q)| p[3] == q[3])
    );
    Ok(())
}

#[test]
#[ignore = "requires the verified model and ONNX Runtime"]
fn filtered_gif_and_webp_keep_timeline_and_transparency() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let gif = dir.path().join("noise.gif");
    let mut enc = gif::Encoder::new(
        File::create(&gif)?,
        24,
        16,
        &[0, 0, 0, 90, 70, 40, 116, 93, 68],
    )?;
    enc.set_repeat(gif::Repeat::Finite(2))?;
    for delay in [4, 11] {
        let pixels: Vec<u8> = (0..384)
            .map(|i| {
                if i % 24 < 4 {
                    0
                } else {
                    1 + ((i + delay) % 2) as u8
                }
            })
            .collect();
        enc.write_frame(&gif::Frame {
            width: 24,
            height: 16,
            delay,
            transparent: Some(0),
            buffer: pixels.into(),
            ..Default::default()
        })?;
    }
    drop(enc.into_inner()?);
    let webp = dir.path().join("noise.webp");
    let Input::Animation(clip) = animation::open(&gif)? else {
        unreachable!()
    };
    clip.save(&webp, true, |_, _| {})?;
    let mut runner = runner()?;
    for path in [gif, webp] {
        let input = animation::open(&path)?;
        let mut run = |level| -> Result<_> {
            let (Input::Animation(c), _) = runner.enhance(&input, 2, level, |_, _, _| {})? else {
                unreachable!()
            };
            Ok(c)
        };
        let off = run(Denoise::Off)?;
        let strong = run(Denoise::Strong)?;
        let (Input::Animation(custom), _) =
            runner.enhance_to(&input, 2, Denoise::Strong, (None, Some(21)), |_, _, _| {})?
        else {
            unreachable!()
        };
        assert_eq!((custom.w, custom.h), (32, 21));
        for i in 0..2 {
            assert_eq!(
                custom.frame(i)?,
                resoglide_core::resolution::resize(strong.frame(i)?, (32, 21))?
            );
        }
        let dest = dir
            .path()
            .join(if strong.gif { "out.gif" } else { "out.webp" });
        custom.save(&dest, false, |_, _| {})?;
        let Input::Animation(saved) = animation::open(&dest)? else {
            unreachable!()
        };
        assert_eq!(saved.delays, [40, 110]);
        assert_eq!((saved.w, saved.h, saved.plays), (32, 21, 3));
        for i in 0..2 {
            let src = off.frame(i)?.into_rgba8();
            let dst = strong.frame(i)?.into_rgba8();
            assert_ne!(src, dst);
            assert!(src.pixels().zip(dst.pixels()).all(|(a, b)| a[3] == b[3]));
            assert_eq!(saved.frame(i)?.into_rgba8().get_pixel(0, 0)[3], 0);
        }
    }
    Ok(())
}
