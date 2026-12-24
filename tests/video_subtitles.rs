use resoglide_core::video::*;
use std::{path::Path, process::Command};

fn packets(rt: &FfmpegRuntime, path: &Path, select: &str) -> String {
    let out = Command::new(&rt.ffprobe_path)
        .args([
            "-v",
            "error",
            "-select_streams",
            select,
            "-show_entries",
            "packet=pts_time,duration_time:stream_tags=language:stream_disposition=default,forced",
            "-of",
            "compact",
        ])
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn subtitle_copy_and_sidecars_preserve_timing_language_and_disposition() {
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping subtitle test without FFmpeg");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let limits = VideoLimits::default();
    let input = root.join("two.mkv");
    let text = root.join("caption.srt");
    std::fs::write(
        &text,
        "1\n00:00:00,250 --> 00:00:00,750\nfirst\n\n2\n00:00:01,000 --> 00:00:01,500\nsecond\n",
    )
    .unwrap();
    assert!(
        Command::new(&rt.ffmpeg_path)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=32x24:r=10:d=2",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=d=2",
                "-i"
            ])
            .arg(&text)
            .args([
                "-map",
                "0",
                "-map",
                "1",
                "-map",
                "1",
                "-map",
                "2",
                "-map",
                "2",
                "-metadata:s:s:0",
                "language=tur",
                "-metadata:s:s:1",
                "language=eng",
                "-disposition:s:0",
                "default",
                "-disposition:s:1",
                "0",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-c:s",
                "srt"
            ])
            .arg(&input)
            .status()
            .unwrap()
            .success()
    );
    let m = inspect_video(&rt, &input, &limits).unwrap();
    assert_eq!((m.audio_streams.len(), m.subtitles.len()), (2, 2));
    for (i, sub) in m.subtitles.iter().enumerate() {
        assert_eq!(sub.default, i == 0);
        assert!(!sub.compatible(Container::Mp4));
        let out = root.join(format!("{i}.mks"));
        export_subtitle(&rt, &input, sub, &out).unwrap();
        let actual = packets(&rt, &out, "s:0");
        assert_eq!(actual, packets(&rt, &input, &format!("s:{i}")));
        assert!(export_subtitle(&rt, &input, sub, &out).is_err());
    }
    let ws = VideoWorkspace::open_or_create(root.join("jobs")).unwrap();
    for embedded in [true, false] {
        let src = root.join(format!("{embedded}.mp4"));
        let out = root.join(format!("out-{embedded}.mp4"));
        let mut cmd = Command::new(&rt.ffmpeg_path);
        cmd.args(["-v", "error", "-i"])
            .arg(&input)
            .args(["-map", "0:v", "-map", "0:a", "-c", "copy"]);
        if embedded {
            cmd.args(["-map", "0:s", "-c:s", "mov_text"]);
        }
        assert!(cmd.arg(&src).status().unwrap().success());
        let report = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &out,
            &mut IdentityProcessor,
            &VideoEnhanceOptions::default(),
            &RecoveryOptions::default(),
            |_| {},
        )
        .unwrap();
        let meta = report.encode.verified_metadata.unwrap();
        assert_eq!(meta.audio_streams.len(), 2);
        assert_eq!(meta.subtitles.len(), if embedded { 2 } else { 0 });
        for i in 0..meta.subtitles.len() {
            let stream = format!("s:{i}");
            assert_eq!(packets(&rt, &out, &stream), packets(&rt, &src, &stream));
        }
    }
}

#[test]
fn bitmap_subtitles_are_never_mapped_as_text() {
    for codec in ["hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"] {
        let sub = Subtitle {
            index: 3,
            codec: codec.into(),
            language: Some("tur".into()),
            default: true,
            forced: true,
        };
        assert_eq!(sub.sidecar(), Some(("mks", "matroska")));
        assert_eq!(sub.disposition(), "default+forced");
        assert!(Container::OUTPUTS.iter().all(|c| !sub.compatible(*c)));
    }
}

#[test]
fn bitmap_mkv_sidecar_keeps_packets() {
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    // PGS test display set: a 2x2 square, then a clear command.
    let hex = concat!(
        "5047000057e40000000016001300200018100001800000010001000000020002",
        "5047000057e40000000017000a01000000000000200018",
        "5047000057e400000000140007000001eb8080ff",
        "5047000057e400000000150013000100c000000c000200020101000001010000",
        "5047000057e400000000800000",
        "504700020f580000000016000b0020001810000200000000",
        "504700020f5800000000800000"
    );
    let bytes: Vec<_> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    let sup = tmp.path().join("shape.sup");
    let src = tmp.path().join("bitmap.mkv");
    let out = tmp.path().join("bitmap.mks");
    std::fs::write(&sup, bytes).unwrap();
    assert!(
        Command::new(&rt.ffmpeg_path)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=32x24:r=10:d=2",
                "-f",
                "sup",
                "-i"
            ])
            .arg(sup)
            .args([
                "-map",
                "0",
                "-map",
                "1",
                "-metadata:s:s:0",
                "language=tur",
                "-disposition:s:0",
                "default",
                "-c:v",
                "mpeg4",
                "-c:s",
                "copy"
            ])
            .arg(&src)
            .status()
            .unwrap()
            .success()
    );
    let m = inspect_video(&rt, &src, &VideoLimits::default()).unwrap();
    let sub = &m.subtitles[0];
    assert_eq!(sub.codec, "hdmv_pgs_subtitle");
    assert_eq!(sub.language.as_deref(), Some("tur"));
    assert!(sub.default);
    export_subtitle(&rt, &src, sub, &out).unwrap();
    assert_eq!(packets(&rt, &src, "s:0"), packets(&rt, &out, "s:0"));
}
