//! Verify track timing with synthetic media and optional RIFE integration.
use resoglide_core::video::audio::plan_edited_audio_mux;
use resoglide_core::video::*;
use std::{path::Path, process::Command};

fn fixture(rt: &FfmpegRuntime, dir: &Path, web: bool) -> VideoMetadata {
    let captions = dir.join("captions.srt");
    std::fs::write(
        &captions,
        concat!(
            "1\n00:00:00,080 --> 00:00:00,300\nbefore\n\n",
            "2\n00:00:00,400 --> 00:00:00,750\nleft\n\n",
            "3\n00:00:01,000 --> 00:00:01,500\nmiddle\n\n",
            "4\n00:00:01,700 --> 00:00:02,200\nright\n\n",
            "5\n00:00:02,500 --> 00:00:02,900\nafter\n",
        ),
    )
    .unwrap();
    let path = dir.join(if web { "sound.webm" } else { "sound.mp4" });
    let mut cmd = Command::new(&rt.ffmpeg_path);
    cmd.args(["-nostdin", "-v", "error"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "color=s=32x24:r=4:d=3,drawbox=color=white:t=fill:enable='gte(t,1)'",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3",
        ])
        .args([
            "-itsoffset",
            "0.75",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='sin(2*PI*600*t)*gte(t,0.25)':s=48000:d=2.25",
        ])
        .arg("-i")
        .arg(captions);
    if !web {
        cmd.args([
            "-itsoffset",
            "0.7",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=8000:duration=2.3",
        ]);
    }
    cmd.args(["-map", "0", "-map", "1", "-map", "2", "-map", "3"]);
    if !web {
        cmd.args(["-map", "4"]);
    }
    cmd.args([
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:a:1",
        "language=tur",
    ])
    .args([
        "-metadata:s:s:0",
        "language=tur",
        "-disposition:s:0",
        "default",
    ])
    .args(["-c:v", if web { "libvpx-vp9" } else { "mpeg4" }])
    .args(["-c:a", if web { "libopus" } else { "aac" }])
    .args(["-c:s", if web { "webvtt" } else { "mov_text" }])
    .args(["-output_ts_offset", "1"]);
    assert!(cmd.arg(&path).status().unwrap().success());
    inspect_video(rt, &path, &VideoLimits::default()).unwrap()
}

fn render(
    rt: &FfmpegRuntime,
    src: &VideoMetadata,
    first: u64,
    end: u64,
    slow: u8,
) -> VideoMetadata {
    let edit = VideoEdit {
        start_ms: first,
        end_ms: Some(end),
        slow,
    };
    let seconds = (end - first) as f64 / 1000.;
    let plan = |policy| {
        plan_edited_audio_mux(
            src,
            src.container,
            &rt.capabilities,
            policy,
            edit,
            Some(seconds),
        )
    };
    assert!(matches!(
        plan(AudioCodecPolicy::CopyOnly),
        Err(VideoError::UnsupportedAudio(_))
    ));
    let plan = plan(AudioCodecPolicy::PreserveOrTranscode).unwrap();
    assert!(plan.streams.iter().all(|a| !a.action.is_copy()));
    let tb = Rational { num: 1, den: 1000 };
    let format = FrameFormat::rgb24(32, 24);
    let mut encoder = FfmpegFrameEncoder::open(
        rt,
        EncodeConfig {
            output_path: src
                .path
                .with_file_name(format!("clip-{first}-{slow}.{}", src.container.extension())),
            format,
            frame_rate: Rational { num: 20, den: 1 },
            time_base: tb,
            profile: rt
                .capabilities
                .baseline_profile(src.container, false)
                .unwrap(),
            accel_mode: MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: true,
            audio_source_path: Some(src.path.clone()),
            audio_plan: Some(plan),
            source_video_start_secs: Some(0.),
            transport: StreamTransport::Nut,
        },
    )
    .unwrap();
    for i in 0..(end - first) * u64::from(slow) / 50 {
        let ts = FrameTimestamp::from_pts(i, Some(i as i64 * 50), tb, Some(50));
        encoder
            .write_frame(&VideoFrame::new(format, ts, vec![0; 32 * 24 * 3]).unwrap())
            .unwrap();
    }
    let result = encoder.finish_encode().unwrap();
    VideoMetadata {
        path: result.output_path,
        ..result.verified_metadata.unwrap()
    }
}

fn extract(rt: &FfmpegRuntime, file: &Path, args: &[&str]) -> Vec<u8> {
    let output = Command::new(&rt.ffmpeg_path)
        .args(["-nostdin", "-v", "error", "-copyts", "-i"])
        .arg(file)
        .args(args)
        .arg("pipe:1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?} {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn trims_and_slows_multiple_tracks_without_losing_pitch_or_cue_boundaries() {
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    for web in [false, true] {
        if web
            && !(rt.capabilities.can_encode_video("libvpx-vp9")
                && rt.capabilities.can_encode_audio_stable("libopus"))
        {
            continue;
        }
        let mut src = fixture(&rt, tmp.path(), web);
        let t0 = src.primary_video.start_time_secs.unwrap();
        assert!((t0 - 1.).abs() < 0.01);
        for slow in if web { &[4][..] } else { &[1, 2, 4, 8][..] } {
            let output = render(&rt, &src, 500, 2000, *slow);
            let f = f64::from(*slow);
            assert_eq!(output.audio_streams.len(), src.audio_streams.len());
            if !web {
                assert_eq!(output.audio_streams[2].sample_rate, Some(8000));
            }
            let second = &output.audio_streams[1];
            assert_eq!(second.language.as_deref(), Some("tur"));
            let delayed = src.audio_streams[1].start_time_secs.unwrap() - t0 - 0.5;
            assert!((second.start_time_secs.unwrap() - f * delayed).abs() < 0.05);
            let pcm = extract(&rt, &output.path, &["-map", "0:a:0", "-f", "s16le"]);
            let samples = pcm.as_chunks::<2>().0;
            assert!((samples.len() as f64 / 48000. - f * 1.5).abs() < 0.04);
            // The 440 Hz input must still be near 440 Hz in the slowed result.
            let crossings = samples[12000..60000]
                .windows(2)
                .filter(|w| i16::from_le_bytes(w[0]) < 0 && i16::from_le_bytes(w[1]) >= 0)
                .count();
            assert!((430..=450).contains(&crossings), "crossings {crossings}");
            assert_eq!(output.subtitles.len(), 1);
            let text = String::from_utf8(extract(&rt, &output.path, &["-map", "0:s", "-f", "srt"]))
                .unwrap()
                .replace("\r\n", "\n");
            assert!(!text.contains("before") && !text.contains("after"));
            if *slow == 4 {
                assert!(
                    text.contains("00:00:00,000 --> 00:00:01,000\nleft"),
                    "{text}"
                );
                assert!(
                    text.contains("00:00:02,000 --> 00:00:04,000\nmiddle"),
                    "{text}"
                );
                assert!(
                    text.contains("00:00:04,800 --> 00:00:06,000\nright"),
                    "{text}"
                );
            }
        }
        if web {
            // The delayed track now starts beyond FFprobe's default scan window.
            let long_delay = render(&rt, &src, 33, 1533, 8);
            let expected = (src.audio_streams[1].start_time_secs.unwrap() - t0 - 0.033) * 8.;
            let actual = long_delay.audio_streams[1].start_time_secs.unwrap();
            assert!((actual - expected).abs() < 0.05);
        }

        let early = render(&rt, &src, 0, 200, 2);
        let silent = extract(&rt, &early.path, &["-map", "0:a:1", "-f", "s16le"]);
        assert!(
            !silent.is_empty()
                && silent
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|s| i16::from_le_bytes(*s).unsigned_abs() <= 2)
        );

        src.subtitles.clear();
        let late = render(&rt, &src, 1500, 2500, 1);
        let pcm = extract(&rt, &late.path, &["-map", "0:a:0", "-f", "s16le"]);
        assert!(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .filter(|s| i16::from_le_bytes(**s).unsigned_abs() > 1000)
                .count()
                > 30000
        );
    }
}

#[test]
fn low_fps_cut_keeps_sound_and_caption_aligned_if_rife_is_installed() {
    let (Ok(rt), Some(ort), Some(rife)) = (
        discover_runtime(&DiscoveryConfig::default()),
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("RESOGLIDE_RIFE"),
    ) else {
        return;
    };
    resoglide_core::still::init_runtime(Path::new(&ort)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let src = fixture(&rt, tmp.path(), false);
    let out = tmp.path().join("cut.mp4");
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let options = RecoveryOptions {
        edit: VideoEdit {
            start_ms: 33,
            end_ms: Some(1533),
            slow: 8,
        },
        interpolation: Some(FrameRateEnhancement::RifeSlow {
            factor: 8,
            rate: Rational { num: 4, den: 1 },
        }),
        rife_model_path: Some(rife.into()),
        rife_preference: resoglide_core::provider::Preference::Cpu,
        segment_max_frames: Some(3),
        ..Default::default()
    };
    let mut white = None;
    let report = run_checkpointed_pipeline_inspecting(
        &rt,
        &ws,
        &src.path,
        &out,
        &mut IdentityProcessor,
        &VideoEnhanceOptions::default(),
        &options,
        |_| {},
        |frame| {
            if white.is_none() && frame.data[0] > 128 {
                white = frame.timestamp.pts_secs;
            }
        },
    )
    .unwrap();
    let meta = report.encode.verified_metadata.unwrap();
    let pcm = extract(&rt, &out, &["-map", "0:a:1", "-f", "s16le"]);
    let onset = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .position(|s| i16::from_le_bytes(*s).unsigned_abs() > 2048)
        .unwrap();
    let t = meta.audio_streams[1].start_time_secs.unwrap() + onset as f64 / 48000.;
    let text = String::from_utf8(extract(&rt, &out, &["-map", "0:s", "-f", "srt"])).unwrap();
    // (1.000 - 0.033) * 8 = 7.736 s, next grid position at 7.75.
    assert_eq!(report.encode.frames_encoded, 48);
    assert!(text.contains("00:00:07,736 --> 00:00:11,736"));
    assert_eq!(white, Some(7.75));
    assert!((t - 7.736).abs() < 0.12, "audio onset {t:.3}s");
}
