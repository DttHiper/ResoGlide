use gif::{DisposalMethod as Disposal, Encoder, Frame, Repeat};
use resoglide_core::{
    Result,
    animation::{self, Clip, Input},
    cancel, reset,
};
use std::{fs, path::Path};
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fixture(path: &Path) -> Result<()> {
    let mut e = Encoder::new(
        fs::File::create(path)?,
        24,
        16,
        &[0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
    )?;
    e.set_repeat(Repeat::Finite(2))?;
    for (left, color, dispose, delay) in [
        (0, 1, Disposal::Keep, 3),
        (6, 2, Disposal::Previous, 10),
        (12, 3, Disposal::Background, 8),
        (18, 1, Disposal::Keep, 7),
    ] {
        e.write_frame(&Frame {
            width: 6,
            height: 16,
            left,
            delay,
            dispose,
            transparent: Some(0),
            buffer: vec![color; 96].into(),
            ..Default::default()
        })?;
    }
    e.into_inner()?;
    Ok(())
}
fn read(path: &Path) -> Result<Clip> {
    let Input::Animation(c) = animation::open(path)? else {
        return Err("Expected animation".into());
    };
    Ok(c)
}

#[test]
fn disposal_loop_palette_and_delta() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.gif");
    fixture(&input)?;
    let clip = read(&input)?;
    assert_eq!(clip.delays, [30, 100, 80, 70]);
    assert_eq!(clip.plays, 3);
    assert_eq!(
        clip.frame(1)?.to_rgba8().get_pixel(8, 3).0,
        [0, 255, 0, 255]
    );
    assert_eq!(clip.frame(2)?.to_rgba8().get_pixel(8, 3)[3], 0);
    assert_eq!(clip.frame(3)?.to_rgba8().get_pixel(14, 3)[3], 0);
    assert_eq!(
        clip.frame(3)?.to_rgba8().get_pixel(2, 3).0,
        [255, 0, 0, 255]
    );
    for compact in [true, false] {
        for ext in ["webp", "gif"] {
            let out = dir.path().join(format!("çıktı-{compact}.{ext}"));
            clip.save(&out, compact, |_, _| {})?;
            let check = read(&out)?;
            assert_eq!(check.plays, 3);
            assert_eq!(check.delays, clip.delays);
            for i in 0..4 {
                assert_eq!(check.frame(i)?, clip.frame(i)?)
            }
            assert!(clip.save(&out, false, |_, _| {}).is_err());
        }
    }
    Ok(())
}

#[test]
fn rejects_invalid_and_oversized() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("bad.gif");
    fixture(&path)?;
    let mut data = fs::read(&path)?;
    fs::write(&path, &data[..data.len() / 2])?;
    assert!(animation::open(&path).is_err());
    data[6..10].fill(255);
    fs::write(&path, data)?;
    assert!(animation::open(&path).is_err());
    let mut enc = Encoder::new(fs::File::create(&path)?, 1, 1, &[0, 0, 0, 255, 255, 255])?;
    for _ in 0..601 {
        enc.write_frame(&Frame {
            width: 1,
            height: 1,
            buffer: vec![1].into(),
            ..Default::default()
        })?
    }
    drop(enc.into_inner()?);
    assert!(animation::open(&path).is_err());
    Ok(())
}

#[test]
#[ignore = "requires the verified model and ONNX Runtime"]
fn cancel_and_retry_both_formats() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("in.gif");
    let out = dir.path().join("out.webp");
    fixture(&src)?;
    let clip = read(&src)?;
    let model = std::env::var_os("RESOGLIDE_MODEL").unwrap();
    let mut steps = vec![];
    let result = clip.enhance(model.as_ref(), 2, false, |n, t, _| {
        steps.push((n, t));
        if n == 2 {
            cancel()
        }
    });
    reset();
    assert_eq!(result.err().unwrap().to_string(), "Cancelled");
    assert_eq!(steps, [(1, 4), (2, 4)]);
    let (enhanced, _) = clip.enhance(model.as_ref(), 2, false, |_, _, _| {})?;
    for name in ["cancel.gif", "cancel.webp"] {
        let path = dir.path().join(name);
        let failed = enhanced.save(&path, true, |n, _| {
            if n == 2 {
                cancel()
            }
        });
        reset();
        assert_eq!(failed.unwrap_err().to_string(), "Cancelled");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    enhanced.save(&out, true, |_, _| {})?;
    let webp = read(&out)?;
    assert_eq!((webp.w, webp.h), (48, 32));
    let (up, _) = webp.enhance(model.as_ref(), 4, false, |_, _, _| {})?;
    let gif = dir.path().join("retry.gif");
    up.save(&gif, false, |_, _| {})?;
    let decoded = read(&gif)?;
    assert_eq!((decoded.w, decoded.h), (192, 128));
    assert_eq!(decoded.delays, clip.delays);
    assert_eq!(decoded.plays, clip.plays);
    Ok(())
}

#[test]
fn webp_millisecond_timing_loop_and_gif_rounding() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("input.gif");
    fixture(&path)?;
    let mut clip = read(&path)?;
    clip.delays = vec![33, 76, 110, 0];
    for plays in [0, 1, 5] {
        clip.plays = plays;
        let webp = dir.path().join(format!("plays-{plays}.webp"));
        clip.save(&webp, true, |_, _| {})?;
        let actual = read(&webp)?;
        assert_eq!(actual.delays, clip.delays);
        assert_eq!(actual.plays, plays);
        let gif = dir.path().join(format!("plays-{plays}.gif"));
        actual.save(&gif, false, |_, _| {})?;
        let rounded = read(&gif)?;
        assert_eq!(rounded.delays, [30, 80, 110, 0]);
        assert_eq!(rounded.plays, plays);
        let bytes = fs::read(&webp)?;
        fs::write(&webp, &bytes[..bytes.len() / 2])?;
        assert!(read(&webp).is_err());
    }
    Ok(())
}

#[test]
fn webp_disposal_and_alpha_blending() -> Result<()> {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir()?;
    let gif = dir.path().join("source.gif");
    fixture(&gif)?;
    let path = dir.path().join("patches.webp");
    read(&gif)?.save(&path, true, |_, _| {})?;
    let mut bytes = fs::read(&path)?;
    // The fixture starts with VP8X and ANIM. Clear frame one before
    // frame two, then blend frame three over the green patch.
    let mut offset = 44;
    for flags in [3, 2, 0] {
        assert_eq!(&bytes[offset..offset + 4], b"ANMF");
        bytes[offset + 23] = flags;
        offset += 8 + u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into()?) as usize;
    }
    fs::write(&path, bytes)?;
    let clip = read(&path)?;
    assert_eq!(clip.frame(1)?.to_rgba8().get_pixel(2, 3)[3], 0);
    let third = clip.frame(2)?.into_rgba8();
    assert_eq!(third.get_pixel(8, 3).0, [0, 255, 0, 255]);
    assert_eq!(third.get_pixel(14, 3).0, [0, 0, 255, 255]);
    Ok(())
}

#[test]
#[ignore = "requires the verified model and ONNX Runtime"]
fn pause_and_resume_tiles_frames_and_exports() -> Result<()> {
    use resoglide_core::{
        control::{Command, Session, request},
        still,
    };
    let _guard = LOCK.lock().unwrap();
    reset();
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.gif");
    fixture(&input)?;
    let clip = read(&input)?;
    let model = std::env::var_os("RESOGLIDE_MODEL").unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let session = Session::start(false, move |id, state| {
        let _ = tx.send((id, state));
    })
    .unwrap();
    let (id, _) = rx.recv().unwrap();
    let helper = std::thread::spawn(move || {
        for _ in 0..4 {
            for expected in ["pausing", "paused"] {
                assert_eq!(rx.recv().unwrap().1, expected);
            }
            assert!(request(id, Command::Resume));
            assert_eq!(rx.recv().unwrap().1, "running");
        }
    });
    let pause = |n| {
        if n == 1 {
            assert!(request(id, Command::Pause))
        }
    };
    let image = resoglide_core::Picture::new_rgb8(193, 167);
    let (out, _) = still::enhance(&image, model.as_ref(), 2, false, |n, _, _| pause(n))?;
    assert_eq!((out.width(), out.height()), (386, 334));
    let (enhanced, _) = clip.enhance(model.as_ref(), 2, false, |n, _, _| pause(n))?;
    for name in ["result.gif", "result.webp"] {
        let path = dir.path().join(name);
        enhanced.save(&path, true, |n, _| pause(n))?;
        let output = read(&path)?;
        assert_eq!(output.delays, clip.delays);
        assert_eq!(output.plays, clip.plays);
    }
    drop(session);
    helper.join().unwrap();
    Ok(())
}
