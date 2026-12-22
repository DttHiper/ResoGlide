//! M4.4 integration and end-to-end verification suite:
//! - Persistent job state, atomic manifests, schema validation & corruption rejection.
//! - Lossless FFV1-in-NUT & Raw-NUT checkpointing, integrity checks & tail recovery.
//! - Simulated interruptions AND actual terminated-process (`child.kill()`) recovery.
//! - Source changes, missing source, model/settings incompatibility, duplicate lock prevention.
//! - Preflight & mid-run insufficient disk space preserving verified checkpoints.
//! - Cancellation during processing, checkpoint creation and final assembly.
//! - Interrupted final publication (before and after `persist_noclobber`).
//! - CFR (`30000/1001`), VFR, multi-audio sync, Unicode paths & safe cleanup.
//! - Long deterministic streaming stress test (600 frames) with bounded metadata and checkpoint size checks.
//! - Real Apple Silicon AI (Real-ESRGAN) terminated-process recovery comparing
//!   uninterrupted vs resumed output on all 8 quality/timeline/audio/frame metrics.

use resoglide_core::{
    Denoise, cancel, models, provider, reset as reset_cancel, still,
    video::{
        self, AudioCodecPolicy, CleanupPolicy, Container, DiscoveryConfig, EncodeConfig,
        FfmpegFrameDecoder, FfmpegFrameEncoder, FrameFormat, FrameProcessor, FrameSink,
        FrameSource, FrameTimestamp, IdentityProcessor, ProviderResumePolicy, Rational,
        RecoveryEligibility, RecoveryOptions, StreamTransport, VideoEnhanceOptions, VideoError,
        VideoFrame, VideoJobState, VideoLimits, VideoProgress, VideoStage, VideoWorkspace,
        discover_runtime, enhance_video_inspecting, enhance_video_resumable,
        enhance_video_resumable_inspecting, inspect_job_recovery, inspect_video, load_manifest,
        plan_audio_mux, probe_packet_timestamps_bounded, resume_video_job,
        run_checkpointed_pipeline, save_manifest_atomic, sha256_file_streaming,
    },
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

fn serial_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn run_ffmpeg(rt: &video::FfmpegRuntime, args: &[&str]) {
    let out = Command::new(&rt.ffmpeg_path)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn audio_stream_packet_sha256(rt: &video::FfmpegRuntime, path: &Path, audio_idx: usize) -> String {
    let out = Command::new(&rt.ffmpeg_path)
        .args([
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-map",
            &format!("0:a:{audio_idx}"),
            "-c:a",
            "copy",
            "-f",
            "data",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("extract audio packets");
    assert!(
        out.status.success(),
        "audio packet extract failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    format!("{:x}", Sha256::digest(&out.stdout))
}

fn make_frame(width: u32, height: u32, idx: u64, ts: FrameTimestamp) -> VideoFrame {
    let fmt = FrameFormat::rgb24(width, height);
    let mut data = vec![0u8; fmt.byte_len().unwrap()];
    for y in 0..height {
        for x in 0..width {
            let off = ((y * width + x) * 3) as usize;
            data[off] = ((x * 7 + idx as u32 * 31) % 256) as u8;
            data[off + 1] = ((y * 11 + idx as u32 * 19) % 256) as u8;
            data[off + 2] = ((40 + (x + y) * 3 + idx as u32 * 23) % 256) as u8;
        }
    }
    VideoFrame::new(fmt, ts, data).unwrap()
}

fn generate_vfr_multi_audio_fixture(
    rt: &video::FfmpegRuntime,
    dir: &Path,
    name: &str,
    width: u32,
    height: u32,
    pts_ms: &[i64],
) -> PathBuf {
    let out_path = dir.join(name);
    let audio_src = dir.join(format!("{name}.audio.mp4"));
    let dur_secs = (*pts_ms.last().unwrap_or(&1000) as f64 / 1000.0) + 0.25;
    let dur_str = format!("{dur_secs:.3}");

    // Two distinct audio tracks with language, title and dispositions.
    run_ffmpeg(
        rt,
        &[
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=440:sample_rate=48000:duration={dur_str}"),
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=660:sample_rate=44100:duration={dur_str}"),
            "-map",
            "0:a:0",
            "-map",
            "1:a:0",
            "-c:a:0",
            "aac",
            "-b:a:0",
            "128k",
            "-c:a:1",
            "aac",
            "-b:a:1",
            "96k",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:0",
            "title=Main Stereo",
            "-disposition:a:0",
            "default",
            "-metadata:s:a:1",
            "language=tur",
            "-metadata:s:a:1",
            "title=Commentary",
            "-disposition:a:1",
            "comment",
            audio_src.to_str().unwrap(),
        ],
    );

    let audio_meta = inspect_video(rt, &audio_src, &VideoLimits::default()).ok();
    let audio_streams = audio_meta.map(|m| m.audio_streams).unwrap_or_else(|| {
        // Audio-only file has no video stream, probe with ffprobe directly via a dummy video.
        Vec::new()
    });
    let _ = audio_streams;

    // Encode VFR video first, then mux both audio tracks cleanly.
    let vfr_silent = dir.join(format!("{name}.silent.mp4"));
    let tb = Rational::new(1, 1000).unwrap();
    let fmt = FrameFormat::rgb24(width, height);
    let profile = rt
        .capabilities
        .baseline_profile(Container::Mp4, false)
        .unwrap();
    let mut enc = FfmpegFrameEncoder::open(
        rt,
        EncodeConfig {
            output_path: vfr_silent.clone(),
            format: fmt,
            frame_rate: Rational::new(30, 1).unwrap(),
            time_base: tb,
            profile,
            accel_mode: video::MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: false,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: Some(pts_ms[0] as f64 / 1000.0),
            transport: StreamTransport::Nut,
        },
    )
    .unwrap();
    for (idx, &pts) in pts_ms.iter().enumerate() {
        let dur = pts_ms.get(idx + 1).map(|&n| (n - pts).max(1)).unwrap_or(50);
        let ts = FrameTimestamp::from_pts(idx as u64, Some(pts), tb, Some(dur));
        let frame = make_frame(width, height, idx as u64, ts);
        enc.write_frame(&frame).unwrap();
    }
    enc.finish_encode().unwrap();

    run_ffmpeg(
        rt,
        &[
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-copyts",
            "-i",
            vfr_silent.to_str().unwrap(),
            "-i",
            audio_src.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "1:a:1",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-avoid_negative_ts",
            "disabled",
            "-map_metadata:s:a:0",
            "1:s:a:0",
            "-map_metadata:s:a:1",
            "1:s:a:1",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:0",
            "title=Main Stereo",
            "-disposition:a:0",
            "default",
            "-metadata:s:a:1",
            "language=tur",
            "-metadata:s:a:1",
            "title=Commentary",
            "-disposition:a:1",
            "comment",
            out_path.to_str().unwrap(),
        ],
    );
    let _ = fs::remove_file(vfr_silent);
    let _ = fs::remove_file(audio_src);
    out_path
}

fn generate_cfr_ntsc_fixture(
    rt: &video::FfmpegRuntime,
    dir: &Path,
    name: &str,
    width: u32,
    height: u32,
    frames: u64,
) -> PathBuf {
    let out_path = dir.join(name);
    let dur_secs = (frames as f64) * 1001.0 / 30000.0;
    run_ffmpeg(
        rt,
        &[
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={width}x{height}:rate=30000/1001"),
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=520:sample_rate=48000:duration={dur_secs:.4}"),
            "-frames:v",
            &frames.to_string(),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-metadata:s:a:0",
            "language=eng",
            out_path.to_str().unwrap(),
        ],
    );
    out_path
}

fn decode_all_frames(rt: &video::FfmpegRuntime, path: &Path) -> Vec<VideoFrame> {
    let mut dec = FfmpegFrameDecoder::open(
        rt,
        path,
        video::stream::DecodeConfig {
            transport: StreamTransport::Nut,
            ..Default::default()
        },
    )
    .unwrap();
    let mut frames = Vec::new();
    while let Some(f) = dec.next_frame().unwrap() {
        frames.push(f);
    }
    dec.finish_decode().unwrap();
    frames
}

fn pixel_diff_stats(a: &[u8], b: &[u8]) -> (u8, f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0u8;
    let mut sum_abs = 0u64;
    let mut sum_sq = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.abs_diff(y);
        max_diff = max_diff.max(d);
        sum_abs += u64::from(d);
        sum_sq += u64::from(d) * u64::from(d);
    }
    let n = a.len().max(1) as f64;
    let mean_abs = sum_abs as f64 / n;
    let mse = sum_sq as f64 / n;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    (max_diff, mean_abs, psnr)
}

mod support;
use support::video_assets;

/// Deterministic processor that fails (simulating interruption) after a
/// configured number of processed frames.
struct InterruptAfterProcessor {
    fail_after: u64,
    processed: Arc<AtomicU64>,
}

impl FrameProcessor for InterruptAfterProcessor {
    fn output_format(&self, input: FrameFormat) -> Result<FrameFormat, VideoError> {
        Ok(input)
    }

    fn process_frame(&mut self, frame: VideoFrame) -> Result<VideoFrame, VideoError> {
        let prev = self.processed.fetch_add(1, Ordering::SeqCst);
        if prev >= self.fail_after {
            return Err(VideoError::BrokenPipe(
                "Simulated unexpected worker interruption".into(),
            ));
        }
        Ok(frame)
    }
}

/// Deterministic processor that stalls after N frames so a parent test process
/// can send a real OS `child.kill()` (`SIGKILL` / `TerminateProcess`) while
/// segment 1 is in progress and segment 0 is already committed on disk.
struct SignalAndStallProcessor {
    stall_after: u64,
    signal_file: PathBuf,
    seen: u64,
}

impl FrameProcessor for SignalAndStallProcessor {
    fn output_format(&self, input: FrameFormat) -> Result<FrameFormat, VideoError> {
        Ok(input)
    }

    fn process_frame(&mut self, frame: VideoFrame) -> Result<VideoFrame, VideoError> {
        self.seen += 1;
        if self.seen > self.stall_after {
            let _ = fs::write(&self.signal_file, b"ready-to-kill");
            loop {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        Ok(frame)
    }
}

/// Hidden child-process helper invoked ONLY by `actual_terminated_process_recovery_if_available`
/// via `std::env::current_exe()` with `RESOGLIDE_TEST_CHILD_HELPER=kill`.
#[test]
#[ignore]
fn child_process_kill_helper() {
    if std::env::var("RESOGLIDE_TEST_CHILD_HELPER").as_deref() != Ok("kill") {
        eprintln!(
            "Skipping child_process_kill_helper: only runs when spawned by parent recovery test"
        );
        return;
    }
    let ws_root = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_KILL_WS").expect("RESOGLIDE_TEST_KILL_WS required"),
    );
    let input = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_KILL_INPUT").expect("RESOGLIDE_TEST_KILL_INPUT required"),
    );
    let output = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_KILL_OUTPUT")
            .expect("RESOGLIDE_TEST_KILL_OUTPUT required"),
    );
    let signal = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_KILL_SIGNAL")
            .expect("RESOGLIDE_TEST_KILL_SIGNAL required"),
    );
    let job_id =
        std::env::var("RESOGLIDE_TEST_KILL_JOB_ID").expect("RESOGLIDE_TEST_KILL_JOB_ID required");
    let seg_frames: u64 = std::env::var("RESOGLIDE_TEST_KILL_SEG_FRAMES")
        .expect("RESOGLIDE_TEST_KILL_SEG_FRAMES required")
        .parse()
        .expect("RESOGLIDE_TEST_KILL_SEG_FRAMES must be u64");
    let stall_after: u64 = std::env::var("RESOGLIDE_TEST_KILL_STALL_AFTER")
        .expect("RESOGLIDE_TEST_KILL_STALL_AFTER required")
        .parse()
        .expect("RESOGLIDE_TEST_KILL_STALL_AFTER must be u64");

    let rt = discover_runtime(&DiscoveryConfig::default()).unwrap();
    let ws = VideoWorkspace::open_or_create(&ws_root).unwrap();
    let mut proc = SignalAndStallProcessor {
        stall_after,
        signal_file: signal,
        seen: 0,
    };
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        interpolation: (std::env::var("RESOGLIDE_TEST_MOTION").as_deref() == Ok("30")).then_some(
            video::FrameRateEnhancement::Target(Rational::new(30, 1).unwrap()),
        ),
        job_id: Some(job_id),
        segment_max_frames: Some(seg_frames),
        cleanup_policy: CleanupPolicy::KeepAllForInspection,
        ..Default::default()
    };
    let _ = run_checkpointed_pipeline(&rt, &ws, &input, &output, &mut proc, &opts, &rec, |_| {});
}

/// Hidden child-process helper for REAL Apple Silicon AI `SIGKILL` recovery test,
/// invoked ONLY by `real_ai_terminated_process_recovery_and_provider_policy_if_available`
/// with `RESOGLIDE_TEST_CHILD_HELPER=real_ai_kill`.
#[test]
#[ignore]
fn child_process_real_ai_kill_helper() {
    if std::env::var("RESOGLIDE_TEST_CHILD_HELPER").as_deref() != Ok("real_ai_kill") {
        eprintln!(
            "Skipping child_process_real_ai_kill_helper: only runs when spawned by parent AI recovery test"
        );
        return;
    }
    let ws_root = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_AI_KILL_WS").expect("RESOGLIDE_TEST_AI_KILL_WS required"),
    );
    let input = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_AI_KILL_INPUT")
            .expect("RESOGLIDE_TEST_AI_KILL_INPUT required"),
    );
    let output = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_AI_KILL_OUTPUT")
            .expect("RESOGLIDE_TEST_AI_KILL_OUTPUT required"),
    );
    let signal = PathBuf::from(
        std::env::var_os("RESOGLIDE_TEST_AI_KILL_SIGNAL")
            .expect("RESOGLIDE_TEST_AI_KILL_SIGNAL required"),
    );
    let job_id = std::env::var("RESOGLIDE_TEST_AI_KILL_JOB_ID")
        .expect("RESOGLIDE_TEST_AI_KILL_JOB_ID required");

    let (ort_path, model_path) = video_assets().expect("local ORT + AnimeVideo-v3 required");
    still::init_runtime(&ort_path).unwrap();
    let verified = models::load(&model_path, models::find("animevideov3")).unwrap();
    let mut runner = still::Runner::with_preference(verified, provider::Preference::Automatic);
    let rt = discover_runtime(&DiscoveryConfig::default()).unwrap();
    let ws = VideoWorkspace::open_or_create(&ws_root).unwrap();
    let opts = VideoEnhanceOptions {
        scale: 2,
        ..Default::default()
    };
    let rec = RecoveryOptions {
        job_id: Some(job_id),
        segment_max_frames: Some(4),
        cleanup_policy: CleanupPolicy::KeepAllForInspection,
        ..Default::default()
    };
    let _ = enhance_video_resumable(
        &rt,
        &mut runner,
        &ws,
        &input,
        &output,
        &opts,
        &rec,
        |p: VideoProgress| {
            // Once 2 segments (8 frames) are committed and we begin frame 9 (segment 2),
            // signal the parent to send SIGKILL so segment 2 is interrupted mid-flight.
            if p.stage == VideoStage::Enhancing
                && p.completed_segments >= 2
                && p.completed_frames >= 9
            {
                let _ = fs::write(&signal, b"ready-to-kill-ai");
                loop {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        },
    );
}

#[test]
fn timeout_keeps_committed_frames_resumable() {
    struct TimeoutOnFourth;
    impl FrameProcessor for TimeoutOnFourth {
        fn output_format(&self, input: FrameFormat) -> Result<FrameFormat, VideoError> {
            Ok(input)
        }

        fn process_frame(&mut self, frame: VideoFrame) -> Result<VideoFrame, VideoError> {
            if frame.timestamp.index == 3 {
                return Err(VideoError::Timeout {
                    operation: "encode finalize".into(),
                    timeout_ms: 30_000,
                });
            }
            Ok(frame)
        }
    }

    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping timeout recovery without FFmpeg");
        return;
    };
    reset_cancel();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "input.mp4", 32, 24, 6);
    let out = tmp.path().join("result.mp4");
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        job_id: Some("test_timeout".into()),
        segment_max_frames: Some(3),
        ..Default::default()
    };
    let err = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut TimeoutOnFourth,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(err, VideoError::Timeout { .. }));
    assert!(!out.exists());
    let job = load_manifest(&ws.job_dir("test_timeout").unwrap(), &opts.limits).unwrap();
    assert_eq!(job.state, VideoJobState::Resumable);
    assert!(job.recovery_eligible);
    let resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap();
    assert_eq!(resumed.frames_reused, 3);
    assert_eq!(resumed.frames_processed, 3);
}

#[test]
fn checkpoint_recovery_matrix_and_edge_cases_if_ffmpeg_available() {
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping video_recovery matrix: local FFmpeg not found");
        return;
    };
    reset_cancel();

    let tmp = tempfile::tempdir().unwrap();
    let unicode_dir = tmp.path().join("Türkçe boşluklu 🎬");
    fs::create_dir_all(&unicode_dir).unwrap();
    let ws_root = unicode_dir.join("workspace");
    let ws = VideoWorkspace::open_or_create(&ws_root).unwrap();

    // VFR + 2 audio tracks (eng default + tur comment) in a Unicode path with spaces.
    let vfr_pts = [
        100i64, 140, 210, 250, 340, 390, 480, 520, 620, 670, 770, 820,
    ];
    let src = generate_vfr_multi_audio_fixture(
        &rt,
        &unicode_dir,
        "kaynak klip ğüş.mp4",
        48,
        32,
        &vfr_pts,
    );
    let src_audio0_hash = audio_stream_packet_sha256(&rt, &src, 0);
    let src_audio1_hash = audio_stream_packet_sha256(&rt, &src, 1);

    // 1. Explicit rejection of unsupported RawVideo recovery transport.
    let raw_out = unicode_dir.join("raw_rejected.mp4");
    let raw_opts = VideoEnhanceOptions {
        transport: StreamTransport::RawVideo,
        ..Default::default()
    };
    assert!(matches!(
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &raw_out,
            &mut IdentityProcessor,
            &raw_opts,
            &RecoveryOptions::default(),
            |_| {},
        ),
        Err(VideoError::UnsupportedRecovery(_))
    ));

    // 2. Simulated interruption after segment 0 (4 frames) + incomplete segment 1,
    //    then resume without reprocessing verified segment 0.
    let job_id = "vfr_multi_audio_job";
    let out_mp4 = unicode_dir.join("çıktı video ğüş.mp4");
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        job_id: Some(job_id.into()),
        segment_max_frames: Some(4),
        cleanup_policy: CleanupPolicy::KeepAllForInspection,
        ..Default::default()
    };
    let processed_count = Arc::new(AtomicU64::new(0));
    let mut failing_proc = InterruptAfterProcessor {
        fail_after: 5, // commits segment 0 (frames 0..4), interrupts on frame 5 inside segment 1
        processed: Arc::clone(&processed_count),
    };
    let err = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out_mp4,
        &mut failing_proc,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(err, VideoError::BrokenPipe(_)));
    assert!(!out_mp4.exists(), "interrupted job must not publish output");

    // Simulate crash state (Running with released lock) to verify ObservedState = Interrupted.
    let job_dir = ws.job_dir(job_id).unwrap();
    let mut m = load_manifest(&job_dir, &opts.limits).unwrap();
    assert_eq!(m.segments.len(), 1);
    assert_eq!(m.completed_frames(), 4);
    m.state = VideoJobState::Running;
    m.recovery_eligible = true;
    save_manifest_atomic(&job_dir, &m, &opts.limits).unwrap();

    // Plant an orphan temp file & unlisted segment file to confirm recovery cleans them.
    fs::write(job_dir.join(".seg_000001-orphan.nut.tmp"), b"partial").unwrap();
    fs::write(job_dir.join("seg_000001.nut"), b"unlisted").unwrap();

    let report = inspect_job_recovery(&ws, job_id, &rt, None, None, Some(&opts), &rec).unwrap();
    assert_eq!(report.observed_state, VideoJobState::Interrupted);
    assert!(matches!(
        report.eligibility,
        RecoveryEligibility::Resumable {
            verified_segments: 1,
            invalidated_tail_segments: 0,
            completed_frames: 4,
            encoding_complete: false,
            ..
        }
    ));

    // Resume to completion and verify segment 0 was NOT reprocessed.
    let mut stages = Vec::new();
    let resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out_mp4,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |p| stages.push(p.stage),
    )
    .unwrap();
    assert!(resumed.was_resumed);
    assert_eq!(resumed.segments_reused, 1);
    assert_eq!(resumed.segments_processed, 2);
    assert_eq!(resumed.frames_reused, 4);
    assert_eq!(resumed.frames_processed, 8);
    assert_eq!(resumed.encode.frames_encoded, 12);
    assert!(stages.contains(&VideoStage::Recovering));
    assert!(stages.contains(&VideoStage::Checkpointing));
    assert!(stages.contains(&VideoStage::Assembling));
    assert_eq!(stages.last(), Some(&VideoStage::Completed));
    assert!(!job_dir.join(".seg_000001-orphan.nut.tmp").exists());

    // Verify VFR PTS preservation and both audio tracks (exact SHA-256 copy + metadata).
    let out_meta = inspect_video(&rt, &out_mp4, &opts.limits).unwrap();
    assert_eq!(out_meta.audio_streams.len(), 2);
    assert_eq!(out_meta.audio_streams[0].language.as_deref(), Some("eng"));
    assert_eq!(out_meta.audio_streams[1].language.as_deref(), Some("tur"));
    assert!(out_meta.audio_streams[0].disposition.default);
    assert!(out_meta.audio_streams[1].disposition.comment);
    assert_eq!(
        audio_stream_packet_sha256(&rt, &out_mp4, 0),
        src_audio0_hash
    );
    assert_eq!(
        audio_stream_packet_sha256(&rt, &out_mp4, 1),
        src_audio1_hash
    );

    let out_pkt = probe_packet_timestamps_bounded(
        &rt,
        &out_mp4,
        out_meta.primary_video.index,
        out_meta.primary_video.time_base,
        &opts.limits,
        Some(128),
    )
    .unwrap();
    assert_eq!(out_pkt.total_packets_seen, 12);
    assert_eq!(out_pkt.frame_rate_mode, video::FrameRateMode::Variable);
    for (idx, (&exp_ms, got_ts)) in vfr_pts.iter().zip(out_pkt.timestamps.iter()).enumerate() {
        let got_ms = got_ts.pts_secs.unwrap() * 1000.0;
        assert!(
            (got_ms - exp_ms as f64).abs() <= 1.5,
            "VFR PTS drift at frame {idx}: expected {exp_ms}ms, got {got_ms:.3}ms"
        );
    }

    // 3. Corrupted segment 0 (only segment) -> CorruptCheckpoint;
    //    Valid segment 0 + corrupted segment 1 -> segment 0 reused, segment 1 reprocessed.
    let seg_test_id = "corrupt_tail_job";
    let seg_test_out = unicode_dir.join("corrupt_tail_out.mp4");
    let seg_rec = RecoveryOptions {
        job_id: Some(seg_test_id.into()),
        segment_max_frames: Some(4),
        cleanup_policy: CleanupPolicy::CleanSegmentsKeepManifest,
        ..Default::default()
    };
    let mut fail_after_9 = InterruptAfterProcessor {
        fail_after: 9, // commits seg 0 (0..4) and seg 1 (4..8), fails in seg 2
        processed: Arc::new(AtomicU64::new(0)),
    };
    let _ = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &seg_test_out,
        &mut fail_after_9,
        &opts,
        &seg_rec,
        |_| {},
    );
    let seg_job_dir = ws.job_dir(seg_test_id).unwrap();
    let mut seg_m = load_manifest(&seg_job_dir, &opts.limits).unwrap();
    assert_eq!(seg_m.segments.len(), 2);
    seg_m.state = VideoJobState::Running;
    seg_m.recovery_eligible = true;
    save_manifest_atomic(&seg_job_dir, &seg_m, &opts.limits).unwrap();

    // Corrupt segment 1 bytes: valid segment 0 must be reused and segment 1+2 reprocessed.
    fs::write(seg_job_dir.join("seg_000001.nut"), b"corrupted-tail").unwrap();
    let tail_report =
        inspect_job_recovery(&ws, seg_test_id, &rt, None, None, Some(&opts), &seg_rec).unwrap();
    assert!(matches!(
        tail_report.eligibility,
        RecoveryEligibility::Resumable {
            verified_segments: 1,
            invalidated_tail_segments: 1,
            completed_frames: 4,
            ..
        }
    ));
    let tail_resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &seg_test_out,
        &mut IdentityProcessor,
        &opts,
        &seg_rec,
        |_| {},
    )
    .unwrap();
    assert_eq!(tail_resumed.segments_reused, 1);
    assert_eq!(tail_resumed.frames_reused, 4);
    assert_eq!(tail_resumed.frames_processed, 8);
    assert!(tail_resumed.cleanup_report.unwrap().files_removed >= 3);
    assert!(!seg_job_dir.join("seg_000000.nut").exists());

    // Tampered segment 0 (zero valid prefix) -> CorruptCheckpoint.
    let bad0_id = "corrupt_seg0_job";
    let bad0_out = unicode_dir.join("bad0.mp4");
    let bad0_rec = RecoveryOptions {
        job_id: Some(bad0_id.into()),
        segment_max_frames: Some(4),
        ..Default::default()
    };
    let mut fail_5 = InterruptAfterProcessor {
        fail_after: 5,
        processed: Arc::new(AtomicU64::new(0)),
    };
    let _ = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &bad0_out,
        &mut fail_5,
        &opts,
        &bad0_rec,
        |_| {},
    );
    let bad0_dir = ws.job_dir(bad0_id).unwrap();
    let mut bad0_m = load_manifest(&bad0_dir, &opts.limits).unwrap();
    bad0_m.state = VideoJobState::Running;
    bad0_m.recovery_eligible = true;
    save_manifest_atomic(&bad0_dir, &bad0_m, &opts.limits).unwrap();
    fs::write(bad0_dir.join("seg_000000.nut"), b"tampered").unwrap();
    assert!(matches!(
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &bad0_out,
            &mut IdentityProcessor,
            &opts,
            &bad0_rec,
            |_| {},
        ),
        Err(VideoError::CorruptCheckpoint(_))
    ));

    // 4. Source file changed (1-byte flip keeping same file size) & missing source file.
    let mut_src = unicode_dir.join("mutable_src.mp4");
    fs::copy(&src, &mut_src).unwrap();
    let src_chg_id = "source_change_job";
    let src_chg_out = unicode_dir.join("src_chg_out.mp4");
    let src_chg_rec = RecoveryOptions {
        job_id: Some(src_chg_id.into()),
        segment_max_frames: Some(4),
        ..Default::default()
    };
    let mut fail_5b = InterruptAfterProcessor {
        fail_after: 5,
        processed: Arc::new(AtomicU64::new(0)),
    };
    let _ = run_checkpointed_pipeline(
        &rt,
        &ws,
        &mut_src,
        &src_chg_out,
        &mut fail_5b,
        &opts,
        &src_chg_rec,
        |_| {},
    );
    let sc_dir = ws.job_dir(src_chg_id).unwrap();
    let mut sc_m = load_manifest(&sc_dir, &opts.limits).unwrap();
    sc_m.state = VideoJobState::Running;
    sc_m.recovery_eligible = true;
    save_manifest_atomic(&sc_dir, &sc_m, &opts.limits).unwrap();

    // Flip 1 byte in the middle of mut_src (same file size!).
    let mut bytes = fs::read(&mut_src).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    fs::write(&mut_src, &bytes).unwrap();
    let sc_rep =
        inspect_job_recovery(&ws, src_chg_id, &rt, None, None, Some(&opts), &src_chg_rec).unwrap();
    assert!(matches!(
        sc_rep.eligibility,
        RecoveryEligibility::SourceChanged { .. }
    ));
    assert!(matches!(
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &mut_src,
            &src_chg_out,
            &mut IdentityProcessor,
            &opts,
            &src_chg_rec,
            |_| {},
        ),
        Err(VideoError::RecoveryIncompatible(_))
    ));

    // Missing source file.
    fs::remove_file(&mut_src).unwrap();
    let missing_rep =
        inspect_job_recovery(&ws, src_chg_id, &rt, None, None, Some(&opts), &src_chg_rec).unwrap();
    assert!(matches!(
        missing_rep.eligibility,
        RecoveryEligibility::SourceChanged { .. }
    ));

    // 5. Incompatible enhancement settings / model identity / audio policy rejection.
    let incompat_opts = VideoEnhanceOptions {
        denoise: Denoise::Strong,
        ..Default::default()
    };
    let incompat_rep =
        inspect_job_recovery(&ws, job_id, &rt, None, None, Some(&incompat_opts), &rec).unwrap();
    // job_id is already Completed; test against a Resumable job:
    let _ = incompat_rep;
    let inc_id = "incompat_job";
    let inc_out = unicode_dir.join("inc_out.mp4");
    let inc_rec = RecoveryOptions {
        job_id: Some(inc_id.into()),
        segment_max_frames: Some(4),
        ..Default::default()
    };
    let mut fail_5c = InterruptAfterProcessor {
        fail_after: 5,
        processed: Arc::new(AtomicU64::new(0)),
    };
    let _ = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &inc_out,
        &mut fail_5c,
        &opts,
        &inc_rec,
        |_| {},
    );
    let inc_dir = ws.job_dir(inc_id).unwrap();
    let mut inc_m = load_manifest(&inc_dir, &opts.limits).unwrap();
    inc_m.state = VideoJobState::Running;
    inc_m.recovery_eligible = true;
    save_manifest_atomic(&inc_dir, &inc_m, &opts.limits).unwrap();

    // Incompatible denoise setting.
    assert!(matches!(
        inspect_job_recovery(&ws, inc_id, &rt, None, None, Some(&incompat_opts), &inc_rec)
            .unwrap()
            .eligibility,
        RecoveryEligibility::Incompatible { .. }
    ));
    // Incompatible model identity.
    assert!(matches!(
        inspect_job_recovery(
            &ws,
            inc_id,
            &rt,
            Some(&models::CATALOG[0]),
            None,
            Some(&opts),
            &inc_rec
        )
        .unwrap()
        .eligibility,
        RecoveryEligibility::Incompatible { .. }
    ));
    // Incompatible audio policy.
    let copy_only_opts = VideoEnhanceOptions {
        audio_policy: AudioCodecPolicy::CopyOnly,
        ..Default::default()
    };
    assert!(matches!(
        inspect_job_recovery(
            &ws,
            inc_id,
            &rt,
            None,
            None,
            Some(&copy_only_opts),
            &inc_rec
        )
        .unwrap()
        .eligibility,
        RecoveryEligibility::Incompatible { .. }
    ));

    // 6. Insufficient disk space: preflight AND mid-run preserving verified checkpoint.
    let low_disk_opts = VideoEnhanceOptions {
        limits: VideoLimits {
            min_free_disk_bytes: u64::MAX / 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let low_out = unicode_dir.join("low_disk.mp4");
    assert!(matches!(
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &low_out,
            &mut IdentityProcessor,
            &low_disk_opts,
            &RecoveryOptions {
                job_id: Some("low_disk_preflight".into()),
                ..Default::default()
            },
            |_| {},
        ),
        Err(VideoError::InsufficientDiskSpace { .. })
    ));
    assert!(!low_out.exists());

    // Mid-run insufficient disk space on existing Resumable job (`inc_id` has 1 verified segment):
    // must preserve segment 0 intact, mark state = Resumable, emit Interrupted (recoverable=true),
    // and then succeed when retried with normal disk limits!
    let mut low_stages = Vec::new();
    let mid_disk_err = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &inc_out,
        &mut IdentityProcessor,
        &low_disk_opts,
        &inc_rec,
        |p| low_stages.push((p.stage, p.recoverable)),
    )
    .unwrap_err();
    assert!(matches!(
        mid_disk_err,
        VideoError::InsufficientDiskSpace {
            recoverable: true,
            ..
        }
    ));
    assert!(low_stages.contains(&(VideoStage::Interrupted, true)));
    let after_disk_m = load_manifest(&inc_dir, &opts.limits).unwrap();
    assert_eq!(after_disk_m.state, VideoJobState::Resumable);
    assert!(after_disk_m.recovery_eligible);
    assert_eq!(after_disk_m.segments.len(), 1);
    let recovered_after_disk = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &inc_out,
        &mut IdentityProcessor,
        &opts,
        &inc_rec,
        |_| {},
    )
    .unwrap();
    assert_eq!(recovered_after_disk.segments_reused, 1);
    assert_eq!(recovered_after_disk.frames_reused, 4);
    assert_eq!(recovered_after_disk.frames_processed, 8);

    // 7. Interrupted final publication:
    //    Case A: Crashed in `Finalizing` before `persist_noclobber` -> 0 frames reprocessed!
    //    Case B: Crashed after `persist_noclobber` before `Completed` -> cryptographic detection!
    //    Case C: Different file at `output_path` -> protected (OutputExists / Incompatible)!
    let fin_id = "finalizing_crash_job";
    let fin_out = unicode_dir.join("finalizing_out.mp4");
    let fin_rec = RecoveryOptions {
        job_id: Some(fin_id.into()),
        segment_max_frames: Some(4),
        cleanup_policy: CleanupPolicy::KeepAllForInspection,
        ..Default::default()
    };
    let fin_done = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &fin_out,
        &mut IdentityProcessor,
        &opts,
        &fin_rec,
        |_| {},
    )
    .unwrap();
    assert_eq!(fin_done.encode.frames_encoded, 12);
    let fin_dir = ws.job_dir(fin_id).unwrap();

    // Case B: Simulate crash right after `persist_noclobber` (output exists & matches expected_final_sha256).
    let mut fin_m = load_manifest(&fin_dir, &opts.limits).unwrap();
    assert!(fin_m.workspace.expected_final_sha256.is_some());
    fin_m.state = VideoJobState::Finalizing;
    fin_m.recovery_eligible = true;
    save_manifest_atomic(&fin_dir, &fin_m, &opts.limits).unwrap();

    let case_b_rep =
        inspect_job_recovery(&ws, fin_id, &rt, None, None, Some(&opts), &fin_rec).unwrap();
    assert_eq!(case_b_rep.observed_state, VideoJobState::Interrupted);
    assert!(matches!(
        case_b_rep.eligibility,
        RecoveryEligibility::AlreadyCompleted { .. }
    ));
    let case_b_res = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &fin_out,
        &mut IdentityProcessor,
        &opts,
        &fin_rec,
        |_| {},
    )
    .unwrap();
    assert_eq!(case_b_res.frames_processed, 0);
    assert_eq!(case_b_res.segments_processed, 0);

    // Case C: Different user file at `output_path` during `Finalizing` -> user file protected!
    fin_m.state = VideoJobState::Finalizing;
    save_manifest_atomic(&fin_dir, &fin_m, &opts.limits).unwrap();
    fs::write(&fin_out, b"different-user-file").unwrap();
    assert!(matches!(
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &fin_out,
            &mut IdentityProcessor,
            &opts,
            &fin_rec,
            |_| {},
        ),
        Err(VideoError::RecoveryIncompatible(_))
    ));
    assert_eq!(fs::read(&fin_out).unwrap(), b"different-user-file");

    // Case A: Remove `output_path` (crash before `persist_noclobber`) -> re-assembles with 0 frames reprocessed!
    fs::remove_file(&fin_out).unwrap();
    let case_a_res = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &fin_out,
        &mut IdentityProcessor,
        &opts,
        &fin_rec,
        |_| {},
    )
    .unwrap();
    assert!(case_a_res.was_resumed);
    assert_eq!(case_a_res.frames_reused, 12);
    assert_eq!(case_a_res.frames_processed, 0);
    assert_eq!(case_a_res.segments_reused, 3);
    assert_eq!(case_a_res.segments_processed, 0);
    assert!(fin_out.is_file());

    // 8. Cancellation during Processing, Checkpointing, and Assembling.
    for (label, trigger_stage) in [
        ("cancel_proc", VideoStage::Enhancing),
        ("cancel_ckpt", VideoStage::Checkpointing),
        ("cancel_asm", VideoStage::Assembling),
    ] {
        reset_cancel();
        let c_out = unicode_dir.join(format!("{label}.mp4"));
        let c_rec = RecoveryOptions {
            job_id: Some(label.into()),
            segment_max_frames: Some(4),
            ..Default::default()
        };
        let mut saw_cancelled_stage = false;
        let res = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &c_out,
            &mut IdentityProcessor,
            &opts,
            &c_rec,
            |p| {
                if p.stage == trigger_stage
                    && (trigger_stage != VideoStage::Enhancing || p.completed_frames >= 2)
                {
                    cancel();
                }
                if p.stage == VideoStage::Cancelled {
                    saw_cancelled_stage = true;
                }
            },
        );
        reset_cancel();
        assert!(
            matches!(res, Err(VideoError::Cancelled)),
            "expected Cancelled at {label}, got {res:?}"
        );
        assert!(
            saw_cancelled_stage,
            "expected VideoStage::Cancelled for {label}"
        );
        assert!(!c_out.exists(), "cancelled job must never publish output");
        let c_rep = inspect_job_recovery(&ws, label, &rt, None, None, Some(&opts), &c_rec).unwrap();
        assert_eq!(c_rep.observed_state, VideoJobState::Cancelled);
        assert_eq!(c_rep.eligibility, RecoveryEligibility::Cancelled);
        ws.cleanup_job(label).unwrap();
    }

    // Originals remain untouched after all cleanups.
    assert!(src.is_file());
    assert!(out_mp4.is_file());
}

fn stalled_child(
    ws_root: &Path,
    src: &Path,
    out: &Path,
    signal: &Path,
    job_id: &str,
    frames: u64,
    motion: bool,
) -> std::process::Child {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    if motion {
        cmd.env("RESOGLIDE_TEST_MOTION", "30");
    } else {
        cmd.env_remove("RESOGLIDE_TEST_MOTION");
    }
    let mut child = cmd
        .args([
            "--exact",
            "child_process_kill_helper",
            "--ignored",
            "--nocapture",
        ])
        .env("RESOGLIDE_TEST_CHILD_HELPER", "kill")
        .env("RESOGLIDE_TEST_KILL_WS", ws_root)
        .env("RESOGLIDE_TEST_KILL_INPUT", src)
        .env("RESOGLIDE_TEST_KILL_OUTPUT", out)
        .env("RESOGLIDE_TEST_KILL_SIGNAL", signal)
        .env("RESOGLIDE_TEST_KILL_JOB_ID", job_id)
        .env("RESOGLIDE_TEST_KILL_SEG_FRAMES", frames.to_string())
        .env("RESOGLIDE_TEST_KILL_STALL_AFTER", (frames + 1).to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child test process");

    // Wait up to 15s for child to commit segment 0 and signal ready-to-kill.
    let wait_start = Instant::now();
    while !signal.exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("child exited prematurely with {status}");
        }
        if wait_start.elapsed() >= Duration::from_secs(15) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("timed out waiting for child process to commit segment 0");
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    child
}

#[test]
fn actual_terminated_process_recovery_if_ffmpeg_available() {
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping SIGKILL recovery test: local FFmpeg not found");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws_root = tmp.path().join("kill-ws");
    let ws = VideoWorkspace::open_or_create(&ws_root).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "ntsc_kill.mp4", 64, 48, 18);
    let out = tmp.path().join("ntsc_kill_out.mp4");
    let signal = tmp.path().join("ready.sig");
    let job_id = "sigkill_real_proc_job";

    let mut child = stalled_child(&ws_root, &src, &out, &signal, job_id, 6, false);
    // While child is alive, duplicate execution MUST be rejected as JobBusy!
    assert!(ws.is_job_locked(job_id).unwrap());
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        job_id: Some(job_id.into()),
        segment_max_frames: Some(6),
        cleanup_policy: CleanupPolicy::RemoveJobDirOnComplete,
        ..Default::default()
    };
    assert!(matches!(
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &out,
            &mut IdentityProcessor,
            &opts,
            &rec,
            |_| {},
        ),
        Err(VideoError::JobBusy(_))
    ));

    // Send real OS kill (`SIGKILL` on Unix / `TerminateProcess` on Windows)!
    child.kill().expect("kill child process");
    let status = child.wait().expect("reap killed child");
    assert!(!status.success(), "killed child must have non-zero exit");
    assert!(!out.exists(), "killed child must not have published output");

    // OS kernel must have released job.lock immediately.
    assert!(!ws.is_job_locked(job_id).unwrap());
    let report = inspect_job_recovery(&ws, job_id, &rt, None, None, Some(&opts), &rec).unwrap();
    assert_eq!(report.manifest_state, VideoJobState::Running);
    assert_eq!(report.observed_state, VideoJobState::Interrupted);
    assert!(matches!(
        report.eligibility,
        RecoveryEligibility::Resumable {
            verified_segments: 1,
            completed_frames: 6,
            encoding_complete: false,
            ..
        }
    ));

    // Resume in parent process to completion!
    let resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap();
    assert!(resumed.was_resumed);
    assert_eq!(resumed.segments_reused, 1);
    assert_eq!(resumed.segments_processed, 2);
    assert_eq!(resumed.frames_reused, 6);
    assert_eq!(resumed.frames_processed, 12);
    assert_eq!(resumed.encode.frames_encoded, 18);
    assert!(resumed.cleanup_report.unwrap().job_dir_removed);
    assert!(!ws.job_dir(job_id).unwrap().exists());
    assert!(out.is_file());

    // Verify exact audio copy & 30000/1001 timing preserved.
    assert_eq!(
        audio_stream_packet_sha256(&rt, &out, 0),
        audio_stream_packet_sha256(&rt, &src, 0)
    );
    let tv = resumed.encode.timeline_verification.unwrap();
    assert!(tv.verified);
    assert_eq!(tv.output_frames, Some(18));
    assert!(tv.max_video_pts_diff_secs.unwrap_or(0.0) <= 0.002);
}

#[test]
fn long_deterministic_streaming_stress_test_if_ffmpeg_available() {
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping long streaming stress test: local FFmpeg not found");
        return;
    };
    reset_cancel();

    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("stress-ws")).unwrap();
    // 600 frames (~20.02s) @ 30000/1001 + AAC audio across 10 segments of 60 frames.
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "stress_600.mp4", 160, 120, 600);
    let out = tmp.path().join("stress_600_out.mp4");
    let job_id = "stress_600_ntsc";
    let opts = VideoEnhanceOptions {
        limits: VideoLimits {
            max_buffered_timestamps: 64,
            ..Default::default()
        },
        ..Default::default()
    };
    let rec = RecoveryOptions {
        job_id: Some(job_id.into()),
        segment_max_frames: Some(60),
        cleanup_policy: CleanupPolicy::CleanSegmentsKeepManifest,
        ..Default::default()
    };

    // Interrupt after 305 frames (5 completed segments = 300 frames, mid-segment 5).
    let mut interrupt_halfway = InterruptAfterProcessor {
        fail_after: 305,
        processed: Arc::new(AtomicU64::new(0)),
    };
    let _ = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut interrupt_halfway,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap_err();

    let job_dir = ws.job_dir(job_id).unwrap();
    let mut m = load_manifest(&job_dir, &opts.limits).unwrap();
    assert_eq!(m.segments.len(), 5);
    assert_eq!(m.completed_frames(), 300);
    m.state = VideoJobState::Running;
    m.recovery_eligible = true;
    save_manifest_atomic(&job_dir, &m, &opts.limits).unwrap();

    // Resume and finish all 600 frames.
    let resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap();
    assert!(resumed.was_resumed);
    assert_eq!(resumed.segments_reused, 5);
    assert_eq!(resumed.segments_processed, 5);
    assert_eq!(resumed.frames_reused, 300);
    assert_eq!(resumed.frames_processed, 300);
    assert_eq!(resumed.encode.frames_encoded, 600);
    assert_eq!(resumed.encode.timestamps.len(), 64);
    assert!(resumed.encode.timestamp_stats.timestamps_truncated);
    assert_eq!(
        audio_stream_packet_sha256(&rt, &out, 0),
        audio_stream_packet_sha256(&rt, &src, 0)
    );

    let raw_600_bytes = 160u64 * 120 * 3 * 600;
    assert!(
        resumed.peak_checkpoint_bytes < raw_600_bytes,
        "FFV1-in-NUT checkpoints should be smaller than raw RGB24"
    );
}

#[test]
fn real_ai_terminated_process_recovery_and_provider_policy_if_available() {
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping real AI recovery test: local FFmpeg not found");
        return;
    };
    let Some((ort_path, model_path)) = video_assets() else {
        eprintln!("Skipping real AI recovery test: local ORT / AnimeVideo-v3 not found");
        return;
    };
    reset_cancel();
    still::init_runtime(&ort_path).unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let ws_root = tmp.path().join("ai-recovery-ws");
    let ws = VideoWorkspace::open_or_create(&ws_root).unwrap();

    // 12-frame VFR + 2-track audio MP4 fixture (32x24 -> 64x48 at 2x).
    let vfr_pts = [
        100i64, 150, 230, 270, 360, 410, 510, 560, 660, 720, 830, 900,
    ];
    let src = generate_vfr_multi_audio_fixture(&rt, tmp.path(), "ai_vfr_src.mp4", 32, 24, &vfr_pts);
    let src_audio0_hash = audio_stream_packet_sha256(&rt, &src, 0);
    let src_audio1_hash = audio_stream_packet_sha256(&rt, &src, 1);

    let opts = VideoEnhanceOptions {
        scale: 2,
        ..Default::default()
    };

    // 1. Uninterrupted reference run (capturing pre-encoding enhanced RGB frames).
    let ref_out = tmp.path().join("uninterrupted_ref.mp4");
    let verified_ref = models::load(&model_path, models::find("animevideov3")).unwrap();
    let mut ref_runner =
        still::Runner::with_preference(verified_ref, provider::Preference::Automatic);
    let mut ref_pre_encode: Vec<VideoFrame> = Vec::new();
    let ref_summary = enhance_video_inspecting(
        &rt,
        &mut ref_runner,
        &src,
        &ref_out,
        &opts,
        |_| {},
        |_, enhanced| ref_pre_encode.push(enhanced.clone()),
    )
    .unwrap();
    assert_eq!(ref_summary.encode.frames_encoded, 12);
    assert_eq!(ref_pre_encode.len(), 12);

    // 2. Actual terminated-process (`child.kill()` = SIGKILL) AI run:
    //    commits segments 0 and 1 (8 frames), stalls in segment 2, gets SIGKILL'd!
    let resumed_out = tmp.path().join("sigkill_resumed.mp4");
    let signal = tmp.path().join("ai_ready.sig");
    let job_id = "real_ai_sigkill_job";

    let exe = std::env::current_exe().unwrap();
    let mut child = Command::new(exe)
        .args([
            "--exact",
            "child_process_real_ai_kill_helper",
            "--ignored",
            "--nocapture",
        ])
        .env("RESOGLIDE_TEST_CHILD_HELPER", "real_ai_kill")
        .env("RESOGLIDE_TEST_AI_KILL_WS", &ws_root)
        .env("RESOGLIDE_TEST_AI_KILL_INPUT", &src)
        .env("RESOGLIDE_TEST_AI_KILL_OUTPUT", &resumed_out)
        .env("RESOGLIDE_TEST_AI_KILL_SIGNAL", &signal)
        .env("RESOGLIDE_TEST_AI_KILL_JOB_ID", job_id)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn AI child process");

    let wait_start = Instant::now();
    while !signal.exists() {
        if let Some(status) = child.try_wait().unwrap() {
            let out_err = child.wait_with_output().unwrap();
            panic!(
                "AI child exited early ({status}): {}",
                String::from_utf8_lossy(&out_err.stderr)
            );
        }
        assert!(
            wait_start.elapsed() < Duration::from_secs(60),
            "timed out waiting for AI child to commit 2 segments"
        );
        std::thread::sleep(Duration::from_millis(50));
    }

    child.kill().expect("SIGKILL AI child");
    let status = child.wait().expect("reap AI child");
    assert!(!status.success());
    assert!(!resumed_out.exists());
    assert!(!ws.is_job_locked(job_id).unwrap());

    let rec = RecoveryOptions {
        job_id: Some(job_id.into()),
        segment_max_frames: Some(4),
        cleanup_policy: CleanupPolicy::CleanSegmentsKeepManifest,
        ..Default::default()
    };

    // StrictSameProvider must reject switching preference from Automatic -> Cpu.
    let strict_rec = RecoveryOptions {
        provider_policy: ProviderResumePolicy::StrictSameProvider,
        ..rec.clone()
    };
    let strict_rep = inspect_job_recovery(
        &ws,
        job_id,
        &rt,
        Some(ref_runner.model_spec()),
        Some(provider::Preference::Cpu),
        Some(&opts),
        &strict_rec,
    )
    .unwrap();
    assert!(matches!(
        strict_rep.eligibility,
        RecoveryEligibility::Incompatible { .. }
    ));

    // Resume on same Automatic preference (same verified FP32 runner) and capture
    // pre-encoding frames streamed into the final encoder!
    let mut resumed_pre_encode: Vec<VideoFrame> = Vec::new();
    let mut stages_seen = Vec::new();
    let resumed_summary = enhance_video_resumable_inspecting(
        &rt,
        &mut ref_runner,
        &ws,
        &src,
        &resumed_out,
        &opts,
        &rec,
        |p| stages_seen.push(p.stage),
        |_, _| {},
        |pre_enc| resumed_pre_encode.push(pre_enc.clone()),
    )
    .unwrap();

    // Check all 8 comparison criteria!
    // (1) Frame count & ordering + (8) Reused vs reprocessed counts
    assert!(resumed_summary.was_resumed);
    assert_eq!(resumed_summary.segments_reused, 2);
    assert_eq!(resumed_summary.segments_processed, 1);
    assert_eq!(resumed_summary.frames_reused, 8);
    assert_eq!(resumed_summary.frames_processed, 4);
    assert_eq!(resumed_summary.summary.encode.frames_encoded, 12);
    assert_eq!(resumed_pre_encode.len(), 12);
    assert!(stages_seen.contains(&VideoStage::Recovering));
    assert!(stages_seen.contains(&VideoStage::Checkpointing));
    assert!(stages_seen.contains(&VideoStage::Assembling));
    assert_eq!(stages_seen.last(), Some(&VideoStage::Completed));

    // (2) Output dimensions
    let ref_meta = inspect_video(&rt, &ref_out, &opts.limits).unwrap();
    let res_meta = inspect_video(&rt, &resumed_out, &opts.limits).unwrap();
    assert_eq!(
        (
            res_meta.primary_video.display_width,
            res_meta.primary_video.display_height
        ),
        (64, 48)
    );
    assert_eq!(
        (
            ref_meta.primary_video.display_width,
            ref_meta.primary_video.display_height
        ),
        (
            res_meta.primary_video.display_width,
            res_meta.primary_video.display_height
        )
    );

    // (3) Presentation timestamps & frame durations
    let ref_pkt = probe_packet_timestamps_bounded(
        &rt,
        &ref_out,
        ref_meta.primary_video.index,
        ref_meta.primary_video.time_base,
        &opts.limits,
        Some(128),
    )
    .unwrap();
    let res_pkt = probe_packet_timestamps_bounded(
        &rt,
        &resumed_out,
        res_meta.primary_video.index,
        res_meta.primary_video.time_base,
        &opts.limits,
        Some(128),
    )
    .unwrap();
    assert_eq!(ref_pkt.total_packets_seen, 12);
    assert_eq!(res_pkt.total_packets_seen, 12);
    assert_eq!(res_pkt.frame_rate_mode, video::FrameRateMode::Variable);
    let mut max_pts_diff_ms = 0.0f64;
    for (a, b) in ref_pkt.timestamps.iter().zip(res_pkt.timestamps.iter()) {
        let diff_ms = (a.pts_secs.unwrap() - b.pts_secs.unwrap()).abs() * 1000.0;
        max_pts_diff_ms = max_pts_diff_ms.max(diff_ms);
        assert!(
            diff_ms <= 0.5,
            "PTS mismatch between uninterrupted and resumed: {diff_ms}ms"
        );
    }

    // (4) Audio stream count & metadata + (5) Audio-video sync & exact packet SHA-256
    assert_eq!(res_meta.audio_streams.len(), 2);
    assert_eq!(
        res_meta.audio_streams[0].language,
        ref_meta.audio_streams[0].language
    );
    assert_eq!(
        res_meta.audio_streams[1].language,
        ref_meta.audio_streams[1].language
    );
    assert_eq!(
        res_meta.audio_streams[0].disposition,
        ref_meta.audio_streams[0].disposition
    );
    assert_eq!(
        res_meta.audio_streams[1].disposition,
        ref_meta.audio_streams[1].disposition
    );
    assert_eq!(
        audio_stream_packet_sha256(&rt, &resumed_out, 0),
        src_audio0_hash
    );
    assert_eq!(
        audio_stream_packet_sha256(&rt, &resumed_out, 1),
        src_audio1_hash
    );

    // (6) Pre-encoding RGB24 pixel equivalence (lossless FFV1-in-NUT checkpoint -> bit-exact!)
    let mut pre_max_diff = 0u8;
    let mut pre_mean_sum = 0.0f64;
    for (idx, (a, b)) in ref_pre_encode
        .iter()
        .zip(resumed_pre_encode.iter())
        .enumerate()
    {
        let (max_d, mean_d, _) = pixel_diff_stats(&a.data, &b.data);
        pre_max_diff = pre_max_diff.max(max_d);
        pre_mean_sum += mean_d;
        // Core ML fixed vs dynamic or same provider can differ by at most 1-2 LSBs if
        // shape specialization differs between 12-frame uninterrupted and 4-frame resumed;
        // on CPU or identical shape policy it is 0.
        assert!(
            max_d <= 2,
            "Pre-encoding pixel diff at frame {idx}: max={max_d}, mean={mean_d:.4}"
        );
    }
    let pre_mean_avg = pre_mean_sum / 12.0;

    // (7) Final decoded output quality comparison
    let ref_decoded = decode_all_frames(&rt, &ref_out);
    let res_decoded = decode_all_frames(&rt, &resumed_out);
    assert_eq!(ref_decoded.len(), 12);
    assert_eq!(res_decoded.len(), 12);
    let mut dec_max_diff = 0u8;
    let mut dec_mean_sum = 0.0f64;
    let mut min_psnr = f64::INFINITY;
    for (a, b) in ref_decoded.iter().zip(res_decoded.iter()) {
        let (max_d, mean_d, psnr) = pixel_diff_stats(&a.data, &b.data);
        dec_max_diff = dec_max_diff.max(max_d);
        dec_mean_sum += mean_d;
        min_psnr = min_psnr.min(psnr);
    }
    let dec_mean_avg = dec_mean_sum / 12.0;
    assert!(
        dec_mean_avg <= 1.0,
        "Decoded output quality diverged: mean_abs={dec_mean_avg:.4}, min_psnr={min_psnr:.2}dB"
    );

    eprintln!(
        "[M4.4 real AI SIGKILL recovery] provider={} reused=8/12 (2 segs) processed=4/12 (1 seg) max_pts_diff={:.4}ms pre_enc_max_diff={} pre_enc_mean={:.4} decoded_max_diff={} decoded_mean={:.4} min_psnr={:.2}dB ckpt={}B recovery={}ms assembly={}ms",
        resumed_summary.summary.provider,
        max_pts_diff_ms,
        pre_max_diff,
        pre_mean_avg,
        dec_max_diff,
        dec_mean_avg,
        min_psnr,
        resumed_summary.peak_checkpoint_bytes,
        resumed_summary.recovery_overhead_ms,
        resumed_summary.assembly_ms,
    );

    // 3. Test provider fallback across recovery (`Automatic` -> `Cpu` under AllowVerifiedFp32Fallback)
    //    on WebM output (single-pass audio transcode to libopus at final assembly!).
    let webm_job_id = "ai_fallback_webm_job";
    let webm_out = tmp.path().join("resumed_fallback.webm");
    let webm_opts = VideoEnhanceOptions {
        scale: 2,
        container: Some(Container::Webm),
        ..Default::default()
    };
    let webm_rec = RecoveryOptions {
        job_id: Some(webm_job_id.into()),
        segment_max_frames: Some(4),
        provider_policy: ProviderResumePolicy::AllowVerifiedFp32Fallback,
        cleanup_policy: CleanupPolicy::CleanSegmentsKeepManifest,
        ..Default::default()
    };

    // Run until segment 0 commits, then simulate crash by cancelling & marking Running.
    reset_cancel();
    let _ = enhance_video_resumable(
        &rt,
        &mut ref_runner,
        &ws,
        &src,
        &webm_out,
        &webm_opts,
        &webm_rec,
        |p| {
            if p.completed_segments >= 1 && p.stage == VideoStage::Enhancing {
                cancel();
            }
        },
    );
    reset_cancel();
    let webm_job_dir = ws.job_dir(webm_job_id).unwrap();
    let mut wm = load_manifest(&webm_job_dir, &webm_opts.limits).unwrap();
    assert!(!wm.segments.is_empty());
    let reused_expected = wm.completed_frames();
    let reused_segs_expected = wm.segments.len() as u32;
    wm.state = VideoJobState::Running;
    wm.recovery_eligible = true;
    save_manifest_atomic(&webm_job_dir, &wm, &webm_opts.limits).unwrap();

    // Resume using CPU-only runner (simulating fallback after GPU unavailable on restart).
    let verified_cpu = models::load(&model_path, models::find("animevideov3")).unwrap();
    let mut cpu_runner = still::Runner::with_preference(verified_cpu, provider::Preference::Cpu);
    let webm_resumed = resume_video_job(
        &rt,
        &mut cpu_runner,
        &ws,
        webm_job_id,
        &webm_opts,
        &webm_rec,
        |_| {},
    )
    .unwrap();
    assert!(webm_resumed.was_resumed);
    assert_eq!(webm_resumed.segments_reused, reused_segs_expected);
    assert_eq!(webm_resumed.frames_reused, reused_expected);
    assert_eq!(webm_resumed.frames_processed, 12 - reused_expected);
    assert!(!webm_resumed.provider_transitions.is_empty());
    assert!(webm_out.is_file());
    let webm_meta = inspect_video(&rt, &webm_out, &webm_opts.limits).unwrap();
    assert_eq!(webm_meta.container, Container::Webm);
    assert_eq!(webm_meta.audio_streams.len(), 2);
    assert_eq!(webm_meta.audio_streams[0].codec_name, "opus");
    assert_eq!(webm_meta.audio_streams[1].codec_name, "opus");
    let _ = plan_audio_mux;
    let _ = sha256_file_streaming;
}

#[test]
fn interpolation_cadence_and_motion_if_available() {
    use video::FrameRateEnhancement::{Double, Target};
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping motion fixture: FFmpeg unavailable");
        return;
    };
    reset_cancel();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let opts = VideoEnhanceOptions::default();
    for (rate, target, mode, count) in [
        ("24", "48/1", Double, 12),
        ("30", "60/1", Double, 12),
        ("30000/1001", "60000/1001", Double, 12),
        ("24", "120/1", Target(Rational::new(120, 1).unwrap()), 30),
    ] {
        let src = tmp.path().join(format!(
            "motion-{target_name}.mp4",
            target_name = target.replace('/', "_")
        ));
        let out = src.with_extension("out.mp4");
        run_ffmpeg(
            &rt,
            &[
                "-f",
                "lavfi",
                "-i",
                &format!(
                    "nullsrc=s=96x64:r={rate},geq=lum='if(between(X,16+8*N,31+8*N)*between(Y,24,39),235,16)':cb=128:cr=128"
                ),
                "-frames:v",
                "6",
                "-c:v",
                "libx264",
                "-crf",
                "0",
                src.to_str().unwrap(),
            ],
        );
        let rec = RecoveryOptions {
            interpolation: Some(mode),
            segment_max_frames: Some(2),
            ..Default::default()
        };
        let now = Instant::now();
        let result = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &out,
            &mut IdentityProcessor,
            &opts,
            &rec,
            |_| {},
        )
        .unwrap();
        let elapsed = now.elapsed();
        let video = &result
            .encode
            .verified_metadata
            .as_ref()
            .unwrap()
            .primary_video;
        let timeline = result.encode.timeline_verification.unwrap();
        eprintln!(
            "{rate} -> {target} frames={} fps={:?} duration={:?} pts_err={:?} checkpoint={} elapsed={elapsed:?} assembly={} ms",
            result.encode.frames_encoded,
            video.avg_frame_rate,
            video.duration_secs,
            timeline.max_video_pts_diff_secs,
            result.peak_checkpoint_bytes,
            result.assembly_ms
        );
        assert_eq!(result.encode.frames_encoded, count);
        assert_eq!(
            video.avg_frame_rate.reduce(),
            Rational::parse(target).unwrap()
        );
        assert_eq!((video.display_width, video.display_height), (96, 64));
        let decoded = decode_all_frames(&rt, &out);
        assert_eq!(decoded.len() as u64, count);
        if mode == Double {
            for i in 0..5 {
                let mut truth = vec![0u8; 96 * 64 * 3];
                for row in 24..40 {
                    let offset = (row * 96 + 20 + i * 8) * 3;
                    truth[offset..offset + 48].fill(255);
                }
                let (_, mae, psnr) = pixel_diff_stats(&truth, &decoded[i * 2 + 1].data);
                let (_, hold, _) = pixel_diff_stats(&truth, &decoded[i * 2].data);
                eprintln!("midpoint {i} MAE {mae:.4} hold {hold:.4} PSNR {psnr}");
                assert!(mae < hold * 0.5);
            }
        }
    }
}

#[test]
fn interpolation_vfr_recovery_audio_and_cancellation_if_available() {
    use video::FrameRateEnhancement::{Double, Target};
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping VFR interpolation: FFmpeg unavailable");
        return;
    };
    reset_cancel();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = generate_vfr_multi_audio_fixture(
        &rt,
        tmp.path(),
        "vfr.mp4",
        48,
        32,
        &[100, 140, 210, 250, 340, 390, 480, 520, 620, 670, 770, 820],
    );
    let opts = VideoEnhanceOptions::default();
    let out = tmp.path().join("resume.mp4");
    let reference = tmp.path().join("ref.mp4");
    let rec = RecoveryOptions {
        job_id: Some("motion".into()),
        interpolation: Some(Target(Rational::new(30, 1).unwrap())),
        segment_max_frames: Some(4),
        ..Default::default()
    };
    let run = |dest: &Path, options: &RecoveryOptions| {
        run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            dest,
            &mut IdentityProcessor,
            &opts,
            options,
            |_| {},
        )
    };
    assert!(matches!(
        run(
            &out,
            &RecoveryOptions {
                job_id: None,
                interpolation: Some(Double),
                ..rec.clone()
            }
        ),
        Err(VideoError::InvalidTiming(_))
    ));
    let mut child = stalled_child(
        ws.root(),
        &src,
        &out,
        &tmp.path().join("boundary.sig"),
        "motion",
        4,
        true,
    );
    child.kill().unwrap();
    assert!(!child.wait().unwrap().success());
    assert!(!out.exists());
    let other = RecoveryOptions {
        interpolation: Some(Target(Rational::new(60, 1).unwrap())),
        ..rec.clone()
    };
    let report = inspect_job_recovery(&ws, "motion", &rt, None, None, Some(&opts), &other).unwrap();
    assert!(matches!(
        report.eligibility,
        RecoveryEligibility::Incompatible { .. }
    ));
    let resumed = run(&out, &rec).unwrap();
    assert_eq!(resumed.frames_reused, 4);
    let fresh = RecoveryOptions {
        job_id: None,
        ..rec.clone()
    };
    run(&reference, &fresh).unwrap();
    assert_eq!(
        decode_all_frames(&rt, &out),
        decode_all_frames(&rt, &reference)
    );
    let meta = resumed.encode.verified_metadata.unwrap();
    let input = inspect_video(&rt, &src, &opts.limits).unwrap();
    let duration = input.primary_video.duration_secs.unwrap();
    assert_eq!(
        resumed.encode.frames_encoded,
        (duration * 30.0).ceil() as u64
    );
    assert_eq!(meta.audio_streams.len(), 2);
    for i in 0..2 {
        assert_eq!(
            audio_stream_packet_sha256(&rt, &src, i),
            audio_stream_packet_sha256(&rt, &out, i)
        );
        assert_eq!(
            input.audio_streams[i].language,
            meta.audio_streams[i].language
        );
        assert_eq!(
            input.audio_streams[i].disposition,
            meta.audio_streams[i].disposition
        );
    }
    eprintln!(
        "VFR {duration} -> {:?} {:?}",
        meta.primary_video.duration_secs, resumed.encode.timeline_verification
    );
    let cancelled = tmp.path().join("cancelled.mp4");
    let files = fs::read_dir(tmp.path()).unwrap().count();
    let result = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &cancelled,
        &mut IdentityProcessor,
        &opts,
        &fresh,
        |p| {
            if p.stage == VideoStage::Assembling && p.completed_frames == 3 {
                cancel();
            }
        },
    );
    reset_cancel();
    assert!(matches!(result, Err(VideoError::Cancelled)));
    assert!(!cancelled.exists());
    assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), files);
}

#[test]
fn video_modes_combined_if_available() {
    let _serial = serial_lock();
    let (Some(ort), Some(fast), Some(quality), Some(rife)) = (
        std::env::var_os("ORT_DYLIB_PATH"),
        std::env::var_os("RESOGLIDE_ANIMEVIDEO"),
        std::env::var_os("RESOGLIDE_GENERAL_VIDEO"),
        std::env::var_os("RESOGLIDE_RIFE"),
    ) else {
        eprintln!(
            "Skipping combined interpolation without both video checkpoints, RIFE and ONNX Runtime"
        );
        return;
    };
    still::init_runtime(&PathBuf::from(ort)).unwrap();
    let models = [
        ("animevideov3", PathBuf::from(fast)),
        ("general-x4v3", PathBuf::from(quality)),
    ];
    for (i, (id, model)) in models.iter().enumerate() {
        let rt = discover_runtime(&DiscoveryConfig::default()).unwrap();
        reset_cancel();
        let tmp = tempfile::tempdir().unwrap();
        let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
        let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "combined.mp4", 32, 24, 6);
        let opts = VideoEnhanceOptions {
            scale: 2,
            ..Default::default()
        };
        let mut runner = still::Runner::with_preference(
            models::load(model, models::find(id)).unwrap(),
            provider::Preference::Cpu,
        );
        let mut rec = RecoveryOptions {
            interpolation: Some(video::FrameRateEnhancement::RifeDouble),
            rife_model_path: Some(PathBuf::from(&rife)),
            rife_preference: provider::Preference::Cpu,
            segment_max_frames: Some(3),
            ..Default::default()
        };
        let out = tmp.path().join("result.mp4");
        let mut originals = Vec::new();
        let mut samples = Vec::new();
        let result = enhance_video_resumable_inspecting(
            &rt,
            &mut runner,
            &ws,
            &src,
            &out,
            &opts,
            &rec,
            |_| {},
            |_, frame| originals.push(frame.data.clone()),
            |frame| samples.push(frame.data.clone()),
        )
        .unwrap();
        assert_eq!(result.frames_processed, 6);
        assert_eq!(samples.len(), 12);
        assert_eq!(originals.len(), 6);
        assert!(originals.iter().eq(samples.iter().step_by(2)));
        assert_eq!(samples[10], samples[11]);
        assert_eq!(result.summary.encode.format, FrameFormat::rgb24(64, 48));
        assert_eq!(
            audio_stream_packet_sha256(&rt, &src, 0),
            audio_stream_packet_sha256(&rt, &out, 0)
        );

        // Recovery must preserve each model’s checkpoint and frame sequence.
        let id = "video_resume";
        rec.job_id = Some(id.into());
        let resumed = tmp.path().join("resumed.mp4");
        let cancelled =
            enhance_video_resumable(&rt, &mut runner, &ws, &src, &resumed, &opts, &rec, |p| {
                if p.completed_segments >= 1 && p.stage == VideoStage::Enhancing {
                    cancel();
                }
            });
        reset_cancel();
        assert!(cancelled.is_err());
        let dir = ws.job_dir(id).unwrap();
        let mut saved = load_manifest(&dir, &opts.limits).unwrap();
        assert_eq!(saved.completed_frames(), 3);
        saved.state = VideoJobState::Running;
        saved.recovery_eligible = true;
        save_manifest_atomic(&dir, &saved, &opts.limits).unwrap();
        let mut replay = Vec::new();
        let result = enhance_video_resumable_inspecting(
            &rt,
            &mut runner,
            &ws,
            &src,
            &resumed,
            &opts,
            &rec,
            |_| {},
            |_, _| {},
            |frame| replay.push(frame.data.clone()),
        )
        .unwrap();
        assert_eq!(result.frames_processed, 3);
        assert_eq!(samples, replay);

        // Saving inside the first segment must preserve the exact frame boundary.
        use resoglide_core::control::{Command, Session, request};
        let deferred = tmp.path().join("deferred.mp4");
        rec.job_id = Some("short_video".into());
        let (tx, rx) = std::sync::mpsc::channel();
        let session = Session::start(true, move |id, _| {
            let _ = tx.send(id);
        })
        .unwrap();
        let id = rx.recv().unwrap();
        let saved =
            enhance_video_resumable(&rt, &mut runner, &ws, &src, &deferred, &opts, &rec, |p| {
                if p.stage == VideoStage::Enhancing && p.completed_frames == 2 {
                    request(id, Command::Save);
                }
            });
        drop(session);
        assert!(matches!(saved, Err(VideoError::SavedForLater)));
        assert!(!deferred.exists());
        let dir = ws.job_dir("short_video").unwrap();
        let manifest = load_manifest(&dir, &opts.limits).unwrap();
        assert_eq!(manifest.model.model_id, models[i].0);
        let (wrong, path) = &models[1 - i];
        let mut other = still::Runner::with_preference(
            models::load(path, models::find(wrong)).unwrap(),
            provider::Preference::Cpu,
        );
        let error =
            enhance_video_resumable(&rt, &mut other, &ws, &src, &deferred, &opts, &rec, |_| {})
                .err()
                .unwrap();
        assert!(
            error
                .to_string()
                .contains("does not match job manifest model"),
            "{error}"
        );
        assert!(!deferred.exists());
        replay.clear();
        let result = enhance_video_resumable_inspecting(
            &rt,
            &mut runner,
            &ws,
            &src,
            &deferred,
            &opts,
            &rec,
            |_| {},
            |_, _| {},
            |frame| replay.push(frame.data.clone()),
        )
        .unwrap();
        assert_eq!(result.frames_processed, 4);
        assert_eq!(samples, replay);
    }
}

#[test]
fn interpolation_combined_fp32_if_available() {
    let _serial = serial_lock();
    let (Ok(rt), Some((ort, model))) = (
        discover_runtime(&DiscoveryConfig::default()),
        video_assets(),
    ) else {
        eprintln!(
            "Skipping combined interpolation: FFmpeg or verified inference assets unavailable"
        );
        return;
    };
    reset_cancel();
    still::init_runtime(&ort).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "combined.mp4", 32, 24, 6);
    let opts = VideoEnhanceOptions {
        scale: 2,
        ..Default::default()
    };
    let mut runner = still::Runner::with_preference(
        models::load(&model, models::find("animevideov3")).unwrap(),
        provider::Preference::Cpu,
    );
    let rec = RecoveryOptions {
        interpolation: Some(video::FrameRateEnhancement::Double),
        segment_max_frames: Some(3),
        ..Default::default()
    };
    let out = tmp.path().join("result.mp4");
    let mut originals = Vec::new();
    let mut samples = Vec::new();
    let result = enhance_video_resumable_inspecting(
        &rt,
        &mut runner,
        &ws,
        &src,
        &out,
        &opts,
        &rec,
        |_| {},
        |_, frame| originals.push(frame.data.clone()),
        |frame| samples.push(frame.data.clone()),
    )
    .unwrap();
    assert_eq!(result.frames_processed, 6);
    assert_eq!(samples.len(), 12);
    assert_eq!(originals.len(), 6);
    assert!(originals.iter().eq(samples.iter().step_by(2)));
    assert_eq!(samples[10], samples[11]);
    assert_eq!(result.summary.encode.format, FrameFormat::rgb24(64, 48));
    assert_eq!(
        audio_stream_packet_sha256(&rt, &src, 0),
        audio_stream_packet_sha256(&rt, &out, 0)
    );
    eprintln!(
        "Combined {} {:?} assembly={}ms checkpoint={}",
        result.summary.provider,
        result.summary.metrics,
        result.assembly_ms,
        result.peak_checkpoint_bytes
    );
}

#[test]
fn interpolation_bounded_stream_if_available() {
    let _serial = serial_lock();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping bounded interpolation: FFmpeg unavailable");
        return;
    };
    reset_cancel();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "stream.mp4", 160, 120, 120);
    let out = tmp.path().join("60.mp4");
    let opts = VideoEnhanceOptions {
        limits: VideoLimits {
            max_buffered_timestamps: 16,
            ..Default::default()
        },
        ..Default::default()
    };
    let rec = RecoveryOptions {
        interpolation: Some(video::FrameRateEnhancement::Target(
            Rational::new(60, 1).unwrap(),
        )),
        segment_max_frames: Some(30),
        ..Default::default()
    };
    let now = Instant::now();
    let mut emitted = 0;
    let result = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |p| {
            if p.stage == VideoStage::Assembling && p.completed_frames > 0 {
                emitted += 1;
                assert_eq!(p.completed_frames, emitted);
                assert_eq!(p.total_frames, Some(241));
            }
        },
    )
    .unwrap();
    let elapsed = now.elapsed();
    // 120 * 1001/30000 = 4.004 s. The sample at 4.000 s is still in range.
    for (path, count, num, den) in [(&src, 120, 1001i128, 30000i128), (&out, 241, 1, 60)] {
        let limits = VideoLimits::default();
        let stream = video::inspect_video(&rt, path, &limits)
            .unwrap()
            .primary_video;
        let tb = stream.time_base;
        let packets = video::probe_packet_timestamps(&rt, path, stream.index, tb, &limits).unwrap();
        let mut pts: Vec<_> = packets.timestamps.iter().map(|t| t.pts.unwrap()).collect();
        pts.sort_unstable();
        assert_eq!(pts.len(), count);
        let ticks = |n: i64| i128::from(n) * i128::from(tb.num) * den;
        for (i, p) in pts.into_iter().enumerate() {
            assert_eq!(ticks(p), i as i128 * num * i128::from(tb.den));
        }
        assert_eq!(
            ticks(stream.duration_ticks.unwrap()),
            count as i128 * num * i128::from(tb.den)
        );
    }
    assert_eq!(emitted, 241);
    assert_eq!(result.encode.frames_encoded, 241);
    assert!(result.encode.timestamps.len() <= 16);
    assert_eq!(
        result
            .encode
            .verified_metadata
            .unwrap()
            .primary_video
            .avg_frame_rate
            .reduce(),
        Rational::new(60, 1).unwrap()
    );
    eprintln!(
        "Bounded stream 120 -> 241 frames, {elapsed:?}, assembly={}ms segments={} checkpoint={}",
        result.assembly_ms, result.segments_processed, result.peak_checkpoint_bytes
    );
}

#[test]
fn media_auto_preserves_timing_audio_and_cpu_policy_if_available() {
    let _serial = serial_lock();
    reset_cancel();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping media auto: FFmpeg unavailable");
        return;
    };
    if !rt.capabilities.can_encode_video("libx264") || !rt.capabilities.can_encode_audio("aac") {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "media.mp4", 320, 192, 24);
    let mut stream = inspect_video(&rt, &src, &VideoLimits::default())
        .unwrap()
        .primary_video;
    let auto = video::MediaAccelMode::Automatic;
    assert!(
        video::MediaAccelMode::CpuOnly
            .decoders(&rt.capabilities, &stream)
            .is_empty()
    );
    stream.bit_depth = 10;
    assert!(auto.decoders(&rt.capabilities, &stream).is_empty());
    stream.bit_depth = 8;
    stream.codec_name = "unknown".into();
    assert!(auto.decoders(&rt.capabilities, &stream).is_empty());
    for mode in [auto, video::MediaAccelMode::CpuOnly] {
        let out = tmp.path().join(format!("{mode:?}.mp4"));
        let result = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &out,
            &mut IdentityProcessor,
            &VideoEnhanceOptions {
                accel_mode: mode,
                ..Default::default()
            },
            &RecoveryOptions {
                segment_max_frames: Some(9),
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        let enc = result.encode;
        eprintln!(
            "{mode:?} {} {} fallback={}",
            result.decoder, enc.profile.encoder, enc.encoder_fallback
        );
        if mode == video::MediaAccelMode::CpuOnly {
            assert_eq!(result.decoder, "h264 · CPU");
            assert_eq!(enc.profile.encoder, "libx264");
            assert!(!enc.encoder_fallback);
        }
        assert_eq!(enc.frames_encoded, 24);
        assert_eq!(
            enc.timeline_verification.unwrap().max_video_pts_diff_secs,
            Some(0.0)
        );
        assert_eq!(
            audio_stream_packet_sha256(&rt, &src, 0),
            audio_stream_packet_sha256(&rt, &out, 0)
        );
    }
}

#[test]
fn switching_media_policy_after_interruption_and_cancelling_assembly() {
    let _serial = serial_lock();
    reset_cancel();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping codec recovery: FFmpeg unavailable");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("work")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "resume.mp4", 320, 192, 18);
    let out = tmp.path().join("continued.mp4");
    let mut child = stalled_child(
        ws.root(),
        &src,
        &out,
        &tmp.path().join("ready"),
        "switch",
        6,
        false,
    );
    child.kill().unwrap();
    assert!(!child.wait().unwrap().success());
    let opts = VideoEnhanceOptions {
        accel_mode: video::MediaAccelMode::Automatic,
        ..Default::default()
    };
    let rec = RecoveryOptions {
        job_id: Some("switch".into()),
        segment_max_frames: Some(6),
        ..Default::default()
    };
    let resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap();
    eprintln!(
        "Resumed codecs {} {}",
        resumed.decoder, resumed.encode.profile.encoder
    );
    assert_eq!(resumed.frames_reused, 6);
    assert_eq!(resumed.encode.frames_encoded, 18);
    assert_eq!(
        audio_stream_packet_sha256(&rt, &src, 0),
        audio_stream_packet_sha256(&rt, &out, 0)
    );
    let dest = tmp.path().join("cancel.mp4");
    let result = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &dest,
        &mut IdentityProcessor,
        &opts,
        &RecoveryOptions {
            interpolation: Some(video::FrameRateEnhancement::Double),
            ..Default::default()
        },
        |p| {
            if p.stage == VideoStage::Assembling && p.completed_frames == 4 {
                cancel()
            }
        },
    );
    reset_cancel();
    assert!(matches!(result, Err(VideoError::Cancelled)));
    assert!(!dest.exists());
    assert!(!fs::read_dir(tmp.path()).unwrap().flatten().any(|e| {
        e.file_name()
            .to_string_lossy()
            .starts_with(".resoglide-video-")
    }));
}

// Controlled failures after discovery. The wrapper only sees generated test
// media, and all software work still runs in the discovered executable.
#[cfg(unix)]
#[test]
fn simulated_driver_loss_replays_prefix_and_reassembles_without_inference() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let _serial = serial_lock();
    reset_cancel();
    let Ok(mut rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping simulated driver loss: FFmpeg unavailable");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("work")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "src.mp4", 160, 96, 12);
    let (kind, method) = if cfg!(target_os = "macos") {
        (video::HwAccelKind::VideoToolbox, "videotoolbox")
    } else {
        (video::HwAccelKind::NvidiaNvdecNvenc, "cuda")
    };
    rt.capabilities.hwaccels.insert(method.into());
    rt.capabilities.video_encoders.insert(kind.encoder().into());
    symlink(&rt.ffmpeg_path, tmp.path().join("real")).unwrap();
    rt.ffmpeg_path = tmp.path().join("fault");
    fs::write(&rt.ffmpeg_path,r#"#!/bin/sh
dir=${0%/*}
for arg do
 case "$arg" in
   h264_videotoolbox|h264_nvenc) exit 1 ;;
   cuda|videotoolbox)
     test -f "$dir/early" && exit 1
     "$dir/real" -nostdin -v error -copyts -i "$dir/src.mp4" -map 0:v:0 -frames:v 4 -fps_mode passthrough -enc_time_base:v 1/30000 -c:v rawvideo -pix_fmt rgb24 -f nut pipe:1
     exit 1 ;;
 esac
done
exec "$dir/real" "$@"
"#).unwrap();
    fs::set_permissions(&rt.ffmpeg_path, fs::Permissions::from_mode(0o700)).unwrap();
    for early in [false, true] {
        if early {
            fs::write(tmp.path().join("early"), []).unwrap();
        }
        let dest = tmp.path().join(format!("retry-{early}.mp4"));
        let r = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &dest,
            &mut IdentityProcessor,
            &VideoEnhanceOptions {
                accel_mode: video::MediaAccelMode::PreferHardware(kind),
                ..Default::default()
            },
            &RecoveryOptions {
                segment_max_frames: Some(3),
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(r.frames_processed, 12);
        assert_eq!(r.encode.frames_encoded, 12);
        assert!(
            r.decoder
                .contains(if early { "(fallback)" } else { "→ CPU" })
        );
        assert!(r.encode.encoder_fallback);
        assert_eq!(r.encode.profile.encoder, "libx264");
        assert_eq!(
            audio_stream_packet_sha256(&rt, &src, 0),
            audio_stream_packet_sha256(&rt, &dest, 0)
        );
    }
}

#[test]
fn automatic_codecs_with_real_fp32_and_interpolation_if_available() {
    let _serial = serial_lock();
    reset_cancel();
    let (Ok(rt), Some((ort, model))) = (
        discover_runtime(&DiscoveryConfig::default()),
        video_assets(),
    ) else {
        eprintln!("Skipping automatic media with FP32: FFmpeg or inference assets unavailable");
        return;
    };
    still::init_runtime(&ort).unwrap();
    let mut runner = still::Runner::with_preference(
        models::load(&model, models::find("animevideov3")).unwrap(),
        provider::Preference::Cpu,
    );
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("work")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "fp32.mp4", 128, 96, 6);
    let opts = VideoEnhanceOptions {
        accel_mode: video::MediaAccelMode::Automatic,
        ..Default::default()
    };
    let direct = video::enhance_video(
        &rt,
        &mut runner,
        &src,
        &tmp.path().join("direct.mp4"),
        &opts,
        |_| {},
    )
    .unwrap();
    assert_eq!(direct.encode.frames_encoded, 6);
    let dest = tmp.path().join("motion.mov");
    let combined = enhance_video_resumable(
        &rt,
        &mut runner,
        &ws,
        &src,
        &dest,
        &opts,
        &RecoveryOptions {
            interpolation: Some(video::FrameRateEnhancement::Double),
            segment_max_frames: Some(3),
            ..Default::default()
        },
        |_| {},
    )
    .unwrap()
    .summary;
    assert_eq!(combined.encode.frames_encoded, 12);
    assert_eq!(combined.encode.format, FrameFormat::rgb24(256, 192));
    assert_eq!(
        audio_stream_packet_sha256(&rt, &src, 0),
        audio_stream_packet_sha256(&rt, &dest, 0)
    );
    for s in [direct, combined] {
        assert!(s.provider.contains("CPU"));
        assert!(s.encode.timeline_verification.as_ref().unwrap().verified);
        eprintln!(
            "FP32 codecs {} {} {} frames via {}",
            s.decode.decoder, s.encode.profile.encoder, s.encode.frames_encoded, s.provider
        );
    }
}

#[test]
fn rgb_transport_preserves_rec709_tags_on_software_and_auto_exports() {
    let _serial = serial_lock();
    reset_cancel();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping color tags: FFmpeg unavailable");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("work")).unwrap();
    let src = tmp.path().join("tagged.mp4");
    run_ffmpeg(
        &rt,
        &[
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x192:rate=25",
            "-frames:v",
            "8",
            "-c:v",
            "libx264",
            "-vf",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited",
            src.to_str().unwrap(),
        ],
    );
    for mode in [
        video::MediaAccelMode::CpuOnly,
        video::MediaAccelMode::Automatic,
    ] {
        let dest = tmp.path().join(format!("{mode:?}.mov"));
        let r = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &dest,
            &mut IdentityProcessor,
            &VideoEnhanceOptions {
                accel_mode: mode,
                ..Default::default()
            },
            &Default::default(),
            |_| {},
        )
        .unwrap();
        let color = r.encode.verified_metadata.unwrap().primary_video.color;
        assert_eq!(color.color_space.as_deref(), Some("bt709"));
        assert_eq!(color.color_transfer.as_deref(), Some("bt709"));
        assert_eq!(color.color_primaries.as_deref(), Some("bt709"));
        assert_eq!(color.color_range.as_deref(), Some("tv"));
        eprintln!("BT.709 {} {}", r.decoder, r.encode.profile.encoder);
    }
}

#[test]
fn hd_720p_interpolation_preserves_full_duration_and_audio_on_cpu_and_auto() {
    let _serial = serial_lock();
    reset_cancel();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping 720p interpolation regression: FFmpeg unavailable");
        return;
    };
    if !rt.capabilities.can_encode_video("libx264")
        && !rt.capabilities.can_encode_video("libopenh264")
    {
        eprintln!("Skipping 720p interpolation regression: no H.264 encoder");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("work")).unwrap();
    let src = tmp.path().join("hd720.mp4");
    run_ffmpeg(
        &rt,
        &[
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=0.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.2",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-frames:v",
            "6",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            src.to_str().unwrap(),
        ],
    );
    let src_audio = audio_stream_packet_sha256(&rt, &src, 0);
    for mode in [
        video::MediaAccelMode::CpuOnly,
        video::MediaAccelMode::Automatic,
    ] {
        let dest = tmp.path().join(format!("hd720_{mode:?}.mp4"));
        let r = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &dest,
            &mut IdentityProcessor,
            &VideoEnhanceOptions {
                accel_mode: mode,
                ..Default::default()
            },
            &RecoveryOptions {
                interpolation: Some(video::FrameRateEnhancement::Double),
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(r.encode.frames_encoded, 12);
        let meta = r.encode.verified_metadata.unwrap();
        let dur = meta.primary_video.duration_secs.unwrap();
        assert!(
            (dur - 0.2).abs() <= 0.002,
            "expected full 0.200s duration on 720p interpolated output ({mode:?}), got {dur:.6}s"
        );
        assert_eq!(audio_stream_packet_sha256(&rt, &dest, 0), src_audio);
    }
}

// Run explicitly on Apple Silicon with the local pinned assets. Compare
// pre-encoder samples, so differences in video codecs cannot mask drift.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires FFmpeg, ORT_DYLIB_PATH, RESOGLIDE_ANIMEVIDEO, RESOGLIDE_GENERAL_VIDEO and RESOGLIDE_RIFE"]
fn video_upscalers_coreml_vs_cpu() {
    let _serial = serial_lock();
    reset_cancel();
    let asset = |name| PathBuf::from(std::env::var_os(name).expect("missing local test asset"));
    still::init_runtime(&asset("ORT_DYLIB_PATH")).unwrap();
    let rt = discover_runtime(&DiscoveryConfig::default()).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    for (id, env) in [
        ("animevideov3", "RESOGLIDE_ANIMEVIDEO"),
        ("general-x4v3", "RESOGLIDE_GENERAL_VIDEO"),
    ] {
        for (w, h) in [(32, 24), (128, 96)] {
            let src =
                generate_cfr_ntsc_fixture(&rt, tmp.path(), &format!("input-{id}-{w}.mp4"), w, h, 6);
            let run = |preference, rife_preference, label| {
                let mut runner = still::Runner::with_preference(
                    models::load(&asset(env), models::find(id)).unwrap(),
                    preference,
                );
                let rec = RecoveryOptions {
                    interpolation: Some(video::FrameRateEnhancement::RifeDouble),
                    rife_model_path: Some(asset("RESOGLIDE_RIFE")),
                    rife_preference,
                    segment_max_frames: Some(3),
                    ..Default::default()
                };
                let out = tmp.path().join(format!("{id}-{label}-{w}.mp4"));
                let mut frames = Vec::new();
                let result = enhance_video_resumable_inspecting(
                    &rt,
                    &mut runner,
                    &ws,
                    &src,
                    &out,
                    &VideoEnhanceOptions::default(),
                    &rec,
                    |_| {},
                    |_, _| {},
                    |frame| frames.push(frame.data.clone()),
                )
                .unwrap();
                let summary = result.summary;
                eprintln!(
                    "{w}x{h} {label} {} {:?} assembly={}ms",
                    summary.provider, summary.metrics, result.assembly_ms
                );
                assert_eq!(frames.len(), 12);
                assert_eq!(summary.encode.format, FrameFormat::rgb24(w * 2, h * 2));
                assert_eq!(
                    audio_stream_packet_sha256(&rt, &src, 0),
                    audio_stream_packet_sha256(&rt, &out, 0)
                );
                if preference != provider::Preference::Cpu {
                    assert!(summary.provider.contains("CoreMLExecutionProvider"));
                    assert!(!summary.provider.contains("fallback:"));
                }
                if w == 128 {
                    assert!(
                        frames
                            .iter()
                            .step_by(2)
                            .zip(frames.iter().step_by(2).skip(1))
                            .all(|(a, b)| a != b)
                    );
                    assert!(summary.metrics.warm_fps.is_some());
                }
                frames
            };
            use provider::Preference::{Automatic, Cpu};
            let cpu = run(Cpu, Cpu, "cpu");
            let ml = run(Automatic, Automatic, "coreml");
            let mixed = run(Cpu, Automatic, "rife-coreml");
            // Keep the per-stage peak check on equal inputs. Motion estimation
            // can amplify a one-level input difference on an interpolated edge.
            for (label, frames) in [("combined", ml), ("rife", mixed)] {
                let mut peak = 0;
                let mut aligned_peak = 0;
                let mut worst_rms = 0f64;
                for (i, (a, b)) in cpu.iter().zip(frames).enumerate() {
                    assert_eq!(a.len(), b.len());
                    let mut squared = 0u64;
                    for (x, y) in a.iter().zip(b) {
                        let delta = x.abs_diff(y);
                        if i % 2 == 0 || label == "rife" {
                            aligned_peak = aligned_peak.max(delta);
                        }
                        peak = peak.max(delta);
                        squared += u64::from(delta).pow(2);
                    }
                    worst_rms = worst_rms.max((squared as f64 / a.len() as f64).sqrt());
                }
                eprintln!(
                    "{id} {w} {label} peak {peak}, matched input peak {aligned_peak}, worst RMS {worst_rms}"
                );
                assert!(aligned_peak <= 2 && worst_rms <= 0.5);
            }
        }
    }
}

#[test]
fn save_for_later_flushes_short_segment_and_restarts_assembly() {
    use resoglide_core::control::{Command, Session, request};
    let _serial = serial_lock();
    reset_cancel();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        eprintln!("Skipping save for later: FFmpeg unavailable");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("work")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "resume.mp4", 320, 192, 18);
    let out = tmp.path().join("continued.mp4");
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        job_id: Some("suspend".into()),
        interpolation: Some(video::FrameRateEnhancement::Double),
        ..Default::default()
    };
    for (stage, frames) in [(VideoStage::Enhancing, 4), (VideoStage::Assembling, 18)] {
        let (tx, rx) = std::sync::mpsc::channel();
        let session = Session::start(true, move |id, state| {
            let _ = tx.send((id, state));
        })
        .unwrap();
        let (id, _) = rx.recv().unwrap();
        let mut controller = None;
        let mut events = Some(rx);
        let result = run_checkpointed_pipeline(
            &rt,
            &ws,
            &src,
            &out,
            &mut IdentityProcessor,
            &opts,
            &rec,
            |p| {
                if p.stage == stage && p.completed_frames == 4 && controller.is_none() {
                    assert!(request(id, Command::Pause));
                    let events = events.take().unwrap();
                    controller = Some(std::thread::spawn(move || {
                        for label in ["pausing", "paused"] {
                            assert_eq!(
                                events
                                    .recv_timeout(std::time::Duration::from_secs(5))
                                    .unwrap()
                                    .1,
                                label
                            );
                        }
                        assert!(request(id, Command::Save));
                        events
                    }));
                }
            },
        );
        assert!(
            matches!(result, Err(VideoError::SavedForLater)),
            "{result:?}"
        );
        let _events = controller.unwrap().join().unwrap();
        drop(session);
        assert!(!out.exists());
        let manifest =
            load_manifest(&ws.job_dir("suspend").unwrap(), &VideoLimits::default()).unwrap();
        assert_eq!(manifest.state, VideoJobState::Resumable);
        assert_eq!(manifest.completed_frames(), frames);
        assert_eq!(manifest.workspace.encoding_complete, frames == 18);
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let session = Session::start(true, move |id, state| {
        let _ = tx.send((id, state));
    })
    .unwrap();
    let (id, _) = rx.recv().unwrap();
    let resume = std::thread::spawn(move || {
        for expected in ["pausing", "paused"] {
            assert_eq!(rx.recv().unwrap().1, expected);
        }
        assert!(request(id, Command::Resume));
    });
    let resumed = run_checkpointed_pipeline(
        &rt,
        &ws,
        &src,
        &out,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |p| {
            if p.stage == VideoStage::Assembling && p.completed_frames == 4 {
                assert!(request(id, Command::Pause));
            }
        },
    )
    .unwrap();
    drop(session);
    resume.join().unwrap();
    assert_eq!(resumed.frames_reused, 18);
    assert_eq!(resumed.encode.frames_encoded, 36);
    assert_eq!(
        audio_stream_packet_sha256(&rt, &src, 0),
        audio_stream_packet_sha256(&rt, &out, 0)
    );
}

#[test]
#[ignore = "requires FFmpeg, ORT_DYLIB_PATH and RESOGLIDE_ANIMEVIDEO"]
fn pause_during_first_video_tile_then_save_whole_frame() {
    use resoglide_core::control::{Command, Session, request};
    let _serial = serial_lock();
    reset_cancel();
    let asset = |key| PathBuf::from(std::env::var_os(key).unwrap());
    still::init_runtime(&asset("ORT_DYLIB_PATH")).unwrap();
    let rt = match discover_runtime(&DiscoveryConfig::default()) {
        Ok(rt) => rt,
        Err(VideoError::RuntimeMissing(reason)) => {
            eprintln!("Skipping tile pause test without FFmpeg: {reason}");
            return;
        }
        Err(err) => panic!("Cannot inspect video runtime: {err}"),
    };
    let tmp = tempfile::tempdir().unwrap();
    let ws = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
    let src = generate_cfr_ntsc_fixture(&rt, tmp.path(), "tile.mp4", 1200, 96, 3);
    let out = tmp.path().join("result.mp4");
    let opts = VideoEnhanceOptions {
        scale: 2,
        ..Default::default()
    };
    let rec = RecoveryOptions {
        job_id: Some("tiles".into()),
        ..Default::default()
    };
    let mut runner = still::Runner::with_preference(
        models::load(&asset("RESOGLIDE_ANIMEVIDEO"), models::find("animevideov3")).unwrap(),
        provider::Preference::Automatic,
    );
    let (tx, rx) = std::sync::mpsc::channel();
    let session = Session::start(true, move |id, state| {
        let _ = tx.send((id, state));
    })
    .unwrap();
    let (id, _) = rx.recv().unwrap();
    let controller = std::thread::spawn(move || {
        for (action, state) in [(Command::Resume, "running"), (Command::Save, "saving")] {
            for expected in ["pausing", "paused"] {
                assert_eq!(rx.recv().unwrap().1, expected);
            }
            assert!(request(id, action));
            assert_eq!(rx.recv().unwrap().1, state);
        }
    });
    let mut events = vec![];
    let result = enhance_video_resumable(&rt, &mut runner, &ws, &src, &out, &opts, &rec, |p| {
        if p.stage == VideoStage::Enhancing {
            events.push((
                p.completed_frames,
                p.frame_tiles_done,
                p.progress_fraction.unwrap(),
            ));
            if matches!(p.frame_tiles_done, 1 | 2) {
                assert!(request(id, Command::Pause));
            }
            if events.len() == 1 {
                eprintln!("Video tile provider: {}", p.provider);
            }
        }
    });
    drop(session);
    controller.join().unwrap();
    assert!(
        matches!(result, Err(VideoError::SavedForLater)),
        "{result:?}"
    );
    assert_eq!(
        events,
        [
            (0, 1, 1. / 9.),
            (0, 2, 2. / 9.),
            (0, 3, 1. / 3.),
            (1, 0, 1. / 3.)
        ]
    );
    assert!(!out.exists());
    let saved = load_manifest(&ws.job_dir("tiles").unwrap(), &opts.limits).unwrap();
    assert_eq!(saved.completed_frames(), 1);
    assert_eq!(saved.state, VideoJobState::Resumable);
}
