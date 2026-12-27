//! Timeline edits must be applied before inference and survive a saved job.
use resoglide_core::{
    control::{self, Command, Session},
    models,
    provider::Preference,
    still,
    video::*,
};
use std::{
    path::{Path, PathBuf},
    process,
    sync::Mutex,
};

static SERIAL: Mutex<()> = Mutex::new(());

fn fixture(rt: &FfmpegRuntime, folder: &Path, filter: &str) -> PathBuf {
    fixture_with_clock(rt, folder, filter, None)
}

fn cut_fixture(rt: &FfmpegRuntime, folder: &Path) -> PathBuf {
    // A coarse input clock cannot represent a 33 ms cut directly.
    fixture_with_clock(
        rt,
        folder,
        "fps=4,geq=lum='if(gte(T,1),235,16)':cb=128:cr=128",
        Some(4),
    )
}

fn fixture_with_clock(
    rt: &FfmpegRuntime,
    folder: &Path,
    filter: &str,
    timescale: Option<u32>,
) -> PathBuf {
    let path = folder.join("input.mp4");
    let mut cmd = process::Command::new(&rt.ffmpeg_path);
    cmd.args([
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=64x48:r=8:d=4",
        "-vf",
        filter,
        "-fps_mode",
        "passthrough",
        "-c:v",
        "mpeg4",
        "-bf",
        "2",
    ]);
    if let Some(clock) = timescale {
        cmd.arg("-video_track_timescale").arg(clock.to_string());
    }
    let result = cmd.arg(&path).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    path
}

fn frames(rt: &FfmpegRuntime, path: &Path) -> Vec<Vec<u8>> {
    let mut reader = FfmpegFrameDecoder::open(rt, path, Default::default()).unwrap();
    let mut result = vec![];
    while let Some(frame) = reader.next_frame().unwrap() {
        result.push(frame.data);
    }
    reader.finish_decode().unwrap();
    result
}

#[test]
fn trim_before_checkpoint_seek_resume_and_inspect() {
    let _guard = SERIAL.lock().unwrap();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = fixture(&rt, tmp.path(), "setpts=PTS+2/TB");
    let dst = tmp.path().join("trim.mp4");
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        job_id: Some("trim".into()),
        edit: VideoEdit {
            start_ms: 2250,
            end_ms: Some(3500),
            slow: 1,
        },
        segment_max_frames: Some(3),
        ..Default::default()
    };
    let original = frames(&rt, &src);
    let (tx, rx) = std::sync::mpsc::channel();
    let session = Session::start(true, move |id, _| {
        let _ = tx.send(id);
    })
    .unwrap();
    let id = rx.recv().unwrap();
    let result = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &dst,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |p| {
            if p.stage == VideoStage::Enhancing && p.completed_frames == 4 {
                assert_eq!(p.total_frames, Some(10));
                assert!(control::request(id, Command::Save));
            }
        },
    );
    drop(session);
    assert!(
        matches!(result, Err(VideoError::SavedForLater)),
        "{result:?}"
    );
    assert!(!dst.exists());
    let saved = load_manifest(&ws.job_dir("trim").unwrap(), &opts.limits).unwrap();
    assert_eq!(saved.output.edit, rec.edit);
    assert_eq!(saved.source.path, src);
    assert_eq!(saved.source.sha256, sha256_file_streaming(&src).unwrap().0);
    assert_eq!(saved.completed_frames(), 4);
    assert_eq!(saved.segments[0].first_pts, 0);
    let mut changed = rec.clone();
    changed.edit.start_ms += 1;
    let report = inspect_job_recovery(&ws, "trim", &rt, None, None, Some(&opts), &changed).unwrap();
    assert!(matches!(
        report.eligibility,
        RecoveryEligibility::Incompatible { .. }
    ));
    let mut clip = vec![];
    let result = run_checkpointed_pipeline_inspecting(
        &rt,
        &ws,
        &src,
        &dst,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |_| {},
        |frame| clip.push(frame.data.clone()),
    )
    .unwrap();
    assert_eq!(result.frames_reused, 4);
    assert_eq!(result.frames_processed, 6);
    assert_eq!(result.encode.frames_encoded, 10);
    assert!(clip == original[18..28]);
    let video = result.encode.verified_metadata.unwrap().primary_video;
    assert_eq!(video.start_pts, Some(0));
    assert_eq!(video.duration_secs, Some(1.25));
}

#[test]
fn ranged_rife_slow_motion_if_available() {
    let _guard = SERIAL.lock().unwrap();
    let (Ok(rt), Some(ort), Some(rife)) = (
        discover_runtime(&DiscoveryConfig::default()),
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("RESOGLIDE_RIFE"),
    ) else {
        eprintln!("Skipping RIFE trim test without FFmpeg, runtime and RIFE");
        return;
    };
    still::init_runtime(Path::new(&ort)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = fixture(&rt, tmp.path(), "setpts=PTS+2/TB");
    let original = frames(&rt, &src);
    let opts = VideoEnhanceOptions::default();
    let rec = |factor| RecoveryOptions {
        edit: VideoEdit {
            start_ms: 1000,
            end_ms: Some(1500),
            slow: factor,
        },
        interpolation: Some(FrameRateEnhancement::RifeSlow {
            factor,
            rate: Rational::new(8, 1).unwrap(),
        }),
        rife_model_path: Some(PathBuf::from(&rife)),
        rife_preference: Preference::Cpu,
        segment_max_frames: Some(2),
        ..Default::default()
    };
    for factor in [2, 4, 8] {
        let mut rendered = vec![];
        let output = tmp.path().join(format!("{factor}.mp4"));
        let result = run_checkpointed_pipeline_inspecting(
            &rt,
            &ws,
            &src,
            &output,
            &mut IdentityProcessor,
            &opts,
            &rec(factor),
            |_| {},
            |sample| rendered.push(sample.data.clone()),
        )
        .unwrap();
        assert_eq!(result.frames_processed, 4);
        assert_eq!(result.encode.frames_encoded, 4 * u64::from(factor));
        let video = result.encode.verified_metadata.unwrap().primary_video;
        assert_eq!(video.start_pts, Some(0));
        assert_eq!(video.avg_frame_rate.as_f64(), 8.0);
        assert_eq!(video.duration_secs, Some(f64::from(factor) / 2.0));
        assert!(
            rendered
                .iter()
                .step_by(usize::from(factor))
                .eq(&original[8..12])
        );
        assert!(rendered.iter().any(|f| !original[8..12].contains(f)));
    }
    if let Some(model) = std::env::var_os("RESOGLIDE_ANIMEVIDEO") {
        let mut runner = still::Runner::with_preference(
            models::load(Path::new(&model), models::find("animevideov3")).unwrap(),
            Preference::Cpu,
        );
        let mut enhanced = vec![];
        let mut encoded = vec![];
        let result = enhance_video_resumable_inspecting(
            &rt,
            &mut runner,
            &ws,
            &src,
            &tmp.path().join("combined.mp4"),
            &opts,
            &rec(2),
            |_| {},
            |input, output| {
                assert!(input.data == original[8 + enhanced.len()]);
                enhanced.push(output.data.clone());
            },
            |sample| encoded.push(sample.data.clone()),
        )
        .unwrap();
        assert_eq!(result.frames_processed, 4);
        assert_eq!(result.summary.encode.frames_encoded, 8);
        assert_eq!(result.summary.encode.format, FrameFormat::rgb24(128, 96));
        assert!(encoded.iter().step_by(2).eq(&enhanced));
    }

    // Cut between input frames and introduce a VFR gap. Hold the first
    // selected frame until its actual position, then interpolate in phase.
    let vfr = tempfile::tempdir_in(tmp.path()).unwrap();
    let src = fixture(&rt, vfr.path(), "select='not(eq(n,10))'");
    let original = frames(&rt, &src);
    let mut options = rec(4);
    options.edit.start_ms = 1020;
    let mut rendered = vec![];
    let result = run_checkpointed_pipeline_inspecting(
        &rt,
        &ws,
        &src,
        &tmp.path().join("vfr.mp4"),
        &mut IdentityProcessor,
        &opts,
        &options,
        |_| {},
        |sample| rendered.push(sample.data.clone()),
    )
    .unwrap();
    assert_eq!(result.frames_processed, 2);
    assert_eq!(result.encode.frames_encoded, 16);
    assert_eq!(
        result
            .encode
            .verified_metadata
            .unwrap()
            .primary_video
            .start_pts,
        Some(0)
    );
    assert!(rendered[..4].iter().all(|f| f == &original[9]));
    assert!(rendered[12..].iter().all(|f| f == &original[10]));

    // 29.97 FPS at the source and destination, with a nonintegral number
    // of source frames selected. Frame counts round up once during assembly.
    let ntsc = tempfile::tempdir_in(tmp.path()).unwrap();
    let src = fixture(&rt, ntsc.path(), "fps=30000/1001");
    let rate = Rational::new(30000, 1001).unwrap();
    let mut options = rec(4);
    options.edit.start_ms = 1001;
    options.edit.end_ms = Some(1101);
    options.interpolation = Some(FrameRateEnhancement::RifeSlow { factor: 4, rate });
    let result = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &tmp.path().join("ntsc.mp4"),
        &mut IdentityProcessor,
        &opts,
        &options,
        |_| {},
    )
    .unwrap();
    let video = result.encode.verified_metadata.unwrap().primary_video;
    assert_eq!(result.frames_processed, 3);
    assert_eq!(result.encode.frames_encoded, 12);
    assert_eq!(video.avg_frame_rate.reduce(), rate);
    assert!((video.duration_secs.unwrap() - 0.4004).abs() < 0.001);
}

#[test]
fn hard_cut_does_not_move_forward_in_slow_motion() {
    let _guard = SERIAL.lock().unwrap();
    let (Ok(rt), Some(ort), Some(rife)) = (
        discover_runtime(&DiscoveryConfig::default()),
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("RESOGLIDE_RIFE"),
    ) else {
        return;
    };
    still::init_runtime(Path::new(&ort)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = cut_fixture(&rt, tmp.path());
    let opts = VideoEnhanceOptions::default();
    for (name, slow, mode, frame_count, expected_cut) in [
        // (1 - 0.033) * 8 = 7.736 s, first visible at 7.750 on a 4 FPS grid.
        (
            "slow",
            8,
            FrameRateEnhancement::RifeSlow {
                factor: 8,
                rate: Rational::new(4, 1).unwrap(),
            },
            48,
            7.75,
        ),
        ("double", 1, FrameRateEnhancement::RifeDouble, 12, 1.0),
        (
            "target",
            1,
            FrameRateEnhancement::RifeTarget(Rational::new(12, 1).unwrap()),
            18,
            1.0,
        ),
    ] {
        let rec = RecoveryOptions {
            edit: VideoEdit {
                start_ms: 33,
                end_ms: Some(1533),
                slow,
            },
            interpolation: Some(mode),
            rife_model_path: Some(PathBuf::from(&rife)),
            rife_preference: Preference::Cpu,
            segment_max_frames: Some(3),
            ..Default::default()
        };
        let mut first_white = None;
        let result = run_checkpointed_pipeline_inspecting(
            &rt,
            &ws,
            &src,
            &tmp.path().join(format!("{name}.mp4")),
            &mut IdentityProcessor,
            &opts,
            &rec,
            |_| {},
            |sample| {
                if first_white.is_none() && sample.data[0] > 128 {
                    first_white = sample.timestamp.pts_secs;
                }
            },
        )
        .unwrap();
        assert_eq!(result.encode.frames_encoded, frame_count);
        assert_eq!(first_white, Some(expected_cut));
    }
}

#[test]
fn normal_trim_keeps_time_relative_to_the_requested_start() {
    let _guard = SERIAL.lock().unwrap();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = cut_fixture(&rt, tmp.path());
    let opts = VideoEnhanceOptions::default();
    for (name, start_ms, end_ms, frame_count) in [
        ("cut.mp4", 33, 1533, 6),
        ("single.mp4", 230, 280, 1),
        ("fractional.mp4", 33, 1291, 5),
        ("cut.webm", 33, 1533, 6),
        ("single.webm", 230, 280, 1),
    ] {
        if name.ends_with(".webm")
            && rt
                .capabilities
                .baseline_profile(Container::Webm, false)
                .is_err()
        {
            continue;
        }
        let rec = RecoveryOptions {
            edit: VideoEdit {
                start_ms,
                end_ms: Some(end_ms),
                slow: 1,
            },
            segment_max_frames: Some(3),
            ..Default::default()
        };
        let mut first_white = None;
        let result = run_checkpointed_pipeline_inspecting(
            &rt,
            &ws,
            &src,
            &tmp.path().join(name),
            &mut IdentityProcessor,
            &opts,
            &rec,
            |_| {},
            |sample| {
                if first_white.is_none() && sample.data[0] > 128 {
                    first_white = sample.timestamp.pts_secs;
                }
            },
        )
        .unwrap();
        assert_eq!(result.encode.frames_encoded, frame_count);
        let metadata = result.encode.verified_metadata.unwrap();
        assert_eq!(metadata.primary_video.start_pts, Some(0));
        let actual = metadata
            .primary_video
            .duration_secs
            .or(metadata.duration_secs)
            .unwrap();
        assert!(
            (actual - (end_ms - start_ms) as f64 / 1000.0).abs() < 0.001,
            "{name} duration was {actual}"
        );
        if name == "cut.mp4" {
            assert_eq!(metadata.primary_video.avg_frame_rate.as_f64(), 4.0);
        }
        if frame_count > 1 {
            assert!((first_white.unwrap() - 0.967).abs() < 0.001);
        }
    }
}
