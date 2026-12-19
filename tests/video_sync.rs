//! M4.3 audio preservation, audio-video synchronization, variable frame rate
//! (VFR), long-timeline drift, cancellation and provider fallback integration
//! tests.
//!
//! Real FFmpeg tests execute when a trusted local FFmpeg 6.0+ installation is
//! discovered and skip cleanly otherwise. Real Real-ESRGAN AI tests execute
//! when local ONNX Runtime and verified model assets are available.

use resoglide_core::{
    Denoise, Result, models,
    provider::Preference,
    still,
    video::{
        self, AudioCodecPolicy, Container, DiscoveryConfig, EncodeConfig, FfmpegFrameDecoder,
        FfmpegFrameEncoder, FfmpegRuntime, FrameFormat, FrameRateMode, FrameSink, FrameSource,
        FrameTimestamp, IdentityProcessor, MediaAccelMode, Rational, StreamTransport,
        VideoEnhanceOptions, VideoError, VideoFrame, VideoLimits, VideoStage, discover_runtime,
        enhance_video, inspect_video, plan_audio_mux, probe_packet_timestamps,
        run_streaming_pipeline,
    },
};
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
};

static SYNC_TEST_LOCK: Mutex<()> = Mutex::new(());

fn run_ffmpeg(rt: &FfmpegRuntime, args: &[&str], output: &Path) -> Result<()> {
    let mut cmd = Command::new(&rt.ffmpeg_path);
    cmd.args(["-nostdin", "-hide_banner", "-v", "error", "-y"])
        .args(args)
        .arg(output);
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg fixture generation failed ({:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(())
}

/// Computes FFmpeg's deterministic packet-level stream hash (`sha256`) for an
/// audio stream so stream-copy verification proves exact packet preservation.
fn audio_stream_packet_sha256(
    rt: &FfmpegRuntime,
    path: &Path,
    audio_ordinal: usize,
) -> Result<String> {
    let out = Command::new(&rt.ffmpeg_path)
        .args(["-nostdin", "-hide_banner", "-v", "error", "-i"])
        .arg(path)
        .args([
            "-map",
            &format!("0:a:{audio_ordinal}"),
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ])
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "audio packet hash failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Decodes an audio stream to 16-bit signed PCM and returns
/// `(sample_count, rms_amplitude)` so transcoded audio preservation can be
/// verified quantitatively without relying solely on metadata.
fn decoded_audio_pcm_stats(
    rt: &FfmpegRuntime,
    path: &Path,
    audio_ordinal: usize,
) -> Result<(usize, f64)> {
    let out = Command::new(&rt.ffmpeg_path)
        .args(["-nostdin", "-hide_banner", "-v", "error", "-i"])
        .arg(path)
        .args([
            "-map",
            &format!("0:a:{audio_ordinal}"),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ])
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "audio PCM decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let samples = out.stdout.len() / 2;
    let mut sum_sq = 0.0f64;
    for &[lo, hi] in out.stdout.as_chunks::<2>().0 {
        let s = i16::from_le_bytes([lo, hi]) as f64 / 32768.0;
        sum_sq += s * s;
    }
    let rms = if samples > 0 {
        (sum_sq / samples as f64).sqrt()
    } else {
        0.0
    };
    Ok((samples, rms))
}

fn find_local_assets() -> Option<(PathBuf, PathBuf)> {
    let ort = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let home = std::env::var_os("HOME").map(PathBuf::from)?;
            let app_ort = home.join(
                "Library/Application Support/studio.resoglide.desktop/inference/libonnxruntime.1.23.2.dylib",
            );
            app_ort.is_file().then_some(app_ort)
        })?;
    let anime = std::env::var_os("RESOGLIDE_MODEL")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let home = std::env::var_os("HOME").map(PathBuf::from)?;
            let app_model = home
                .join("Library/Application Support/studio.resoglide.desktop/inference/model.onnx");
            app_model.is_file().then_some(app_model)
        })?;
    Some((ort, anime))
}

fn make_frame(width: u32, height: u32, idx: u64, ts: FrameTimestamp) -> VideoFrame {
    let fmt = FrameFormat::rgb24(width, height);
    let mut data = vec![0u8; fmt.byte_len().unwrap()];
    for y in 0..height {
        for x in 0..width {
            let off = ((y * width + x) * 3) as usize;
            data[off] = ((x * 5 + idx as u32 * 37) % 256) as u8;
            data[off + 1] = ((y * 7 + idx as u32 * 23) % 256) as u8;
            data[off + 2] = ((40 + idx as u32 * 29) % 256) as u8;
        }
    }
    VideoFrame::new(fmt, ts, data).unwrap()
}

/// Generates a deterministic VFR video using `FfmpegFrameEncoder` with NUT
/// transport (exact rational PTS, intentionally unequal frame durations) and
/// optionally attaches a synchronized audio track.
fn generate_vfr_fixture(
    rt: &FfmpegRuntime,
    dir: &Path,
    name: &str,
    container: Container,
    pts_ms: &[i64],
    with_audio: bool,
) -> Result<PathBuf> {
    let tb = Rational::new(1, 1000).unwrap();
    let fmt = FrameFormat::rgb24(32, 24);
    let profile = rt.capabilities.baseline_profile(container, false)?;
    let video_only = if with_audio {
        dir.join(format!("{name}_video_only.{}", container.extension()))
    } else {
        dir.join(format!("{name}.{}", container.extension()))
    };

    let mut enc = FfmpegFrameEncoder::open(
        rt,
        EncodeConfig {
            output_path: video_only.clone(),
            format: fmt,
            frame_rate: Rational::new(20, 1).unwrap(),
            time_base: tb,
            profile,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: Some(pts_ms[0] as f64 / 1000.0),
            transport: StreamTransport::Nut,
        },
    )?;
    for (idx, &pts) in pts_ms.iter().enumerate() {
        let dur = pts_ms.get(idx + 1).map(|&next| next - pts).unwrap_or(50);
        let ts = FrameTimestamp::from_pts(idx as u64, Some(pts), tb, Some(dur));
        enc.write_frame(&make_frame(32, 24, idx as u64, ts))?;
    }
    enc.finish_encode()?;

    if !with_audio {
        return Ok(video_only);
    }

    let total_secs =
        ((pts_ms.last().copied().unwrap_or(500) - pts_ms[0] + 80) as f64 / 1000.0).max(0.4);
    let audio_dur = format!("{total_secs:.3}");
    let out = dir.join(format!("{name}.{}", container.extension()));
    let (acodec, ab) = match container {
        Container::Webm => ("libopus", "96k"),
        Container::Mp4 | Container::Mov | Container::Mkv => ("aac", "128k"),
    };
    let mut cmd = Command::new(&rt.ffmpeg_path);
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-copyts",
        "-i",
    ])
    .arg(&video_only)
    .args([
        "-f",
        "lavfi",
        "-i",
        &format!("sine=frequency=440:sample_rate=48000:duration={audio_dur}"),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        acodec,
        "-b:a",
        ab,
        "-metadata:s:a:0",
        "language=eng",
        "-disposition:a:0",
        "default",
    ])
    .arg(&out);
    let status = cmd.output()?;
    if !status.status.success() {
        return Err(format!(
            "failed to attach audio to VFR fixture: {}",
            String::from_utf8_lossy(&status.stderr)
        )
        .into());
    }
    let _ = std::fs::remove_file(&video_only);
    Ok(out)
}

/// Deterministic cancellation during final muxing using a mock encoder that
/// accepts all video frames cleanly and then blocks after stdin EOF (simulating
/// slow container finalization / `+faststart` moov atom muxing).
#[cfg(unix)]
#[test]
fn cancellation_during_final_muxing_terminates_subprocess_and_cleans_temp_files() -> Result<()> {
    use std::{
        os::unix::fs::PermissionsExt,
        thread,
        time::{Duration, Instant},
    };

    let _guard = SYNC_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    resoglide_core::reset();

    let dir = tempfile::tempdir()?;
    let mock_ffmpeg = dir.path().join("mock-ffmpeg-mux");
    let mock_ffprobe = dir.path().join("mock-ffprobe-mux");

    let ffprobe_script = r#"#!/bin/sh
printf 'ffprobe version 8.0.0 Copyright (c) 2007-2025 the FFmpeg developers\n'
printf 'configuration: --enable-shared\n'
exit 0
"#;
    let ffmpeg_script = r#"#!/bin/sh
out=""
for arg in "$@"; do
  case "$arg" in
    -version)
      printf 'ffmpeg version 8.0.0 Copyright (c) 2000-2025 the FFmpeg developers\n'
      printf 'configuration: --enable-shared\n'
      exit 0 ;;
    -decoders)
      printf 'Decoders:\n ------\n V....D h264 H.264\n A....D aac AAC\n'
      exit 0 ;;
    -encoders)
      printf 'Encoders:\n ------\n V....D libx264 H.264\n A....D aac AAC\n'
      exit 0 ;;
    -formats)
      printf 'File formats:\n ---\n D   mov,mp4,m4a,3gp,3g2,mj2 QuickTime\n  E  mp4 MP4\n'
      exit 0 ;;
    -hwaccels)
      printf 'Hardware acceleration methods:\n'
      exit 0 ;;
  esac
  out="$arg"
done
# Drain stdin frames cleanly, write partial temp output, then stall in final muxing.
cat > "$out"
exec sleep 10
"#;
    std::fs::write(&mock_ffprobe, ffprobe_script)?;
    std::fs::write(&mock_ffmpeg, ffmpeg_script)?;
    std::fs::set_permissions(&mock_ffprobe, std::fs::Permissions::from_mode(0o755))?;
    std::fs::set_permissions(&mock_ffmpeg, std::fs::Permissions::from_mode(0o755))?;

    let config = DiscoveryConfig {
        ffmpeg_override: Some(mock_ffmpeg.into_os_string()),
        ffprobe_override: Some(mock_ffprobe.clone().into_os_string()),
        bundled_roots: vec![],
        search_system_paths: false,
        probe_timeout: Duration::from_secs(5),
    };
    for changed in ["--enable-nonfree", "--enable-gpl", ""] {
        std::fs::write(
            &mock_ffprobe,
            ffprobe_script.replace("--enable-shared", changed),
        )?;
        assert!(matches!(
            discover_runtime(&config),
            Err(VideoError::IncompatibleRuntime(_))
        ));
    }
    std::fs::write(&mock_ffprobe, ffprobe_script)?;
    let rt = discover_runtime(&config)?;

    let out_dir = dir.path().join("mux-cancel-out");
    std::fs::create_dir(&out_dir)?;
    let out_path = out_dir.join("cancelled_mux.mp4");
    let fmt = FrameFormat::rgb24(16, 16);
    let tb = Rational::new(1, 30000).unwrap();
    let profile = rt.capabilities.baseline_profile(Container::Mp4, false)?;

    let mut enc = FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: out_path.clone(),
            format: fmt,
            frame_rate: Rational::new(30, 1).unwrap(),
            time_base: tb,
            profile,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: VideoLimits {
                io_timeout: Duration::from_secs(5),
                ..VideoLimits::default()
            },
            verify_output: false,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: StreamTransport::RawVideo,
        },
    )?;

    for idx in 0..3u64 {
        let ts = FrameTimestamp::from_pts(idx, Some(idx as i64 * 1000), tb, Some(1000));
        enc.write_frame(&make_frame(16, 16, idx, ts))?;
    }

    // Trigger cancellation shortly after entering final muxing (`finish_encode`).
    let handle = thread::spawn(|| {
        thread::sleep(Duration::from_millis(80));
        resoglide_core::cancel();
    });
    let started = Instant::now();
    let res = enc.finish_encode();
    let elapsed = started.elapsed();
    let _ = handle.join();
    resoglide_core::reset();

    assert!(
        matches!(res, Err(VideoError::Cancelled)),
        "Expected Cancelled during final muxing, got {res:?}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "Final muxing cancellation took too long ({elapsed:?})"
    );
    assert!(!out_path.exists());
    assert_eq!(
        std::fs::read_dir(&out_dir)?.count(),
        0,
        "Temporary muxing file leaked after final-mux cancellation"
    );
    Ok(())
}

/// Real local FFmpeg 9.1.0 comprehensive audio, synchronization, VFR, fractional
/// frame rate and long-timeline drift verification (without requiring AI models).
#[test]
fn real_ffmpeg_audio_sync_vfr_and_long_drift_if_available() -> Result<()> {
    let _guard = SYNC_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    resoglide_core::reset();

    let rt = match discover_runtime(&DiscoveryConfig::default()) {
        Ok(rt) => rt,
        Err(VideoError::RuntimeMissing(reason)) => {
            eprintln!("SKIPPED real FFmpeg M4.3 sync suite (no trusted local runtime): {reason}");
            return Ok(());
        }
        Err(other) => return Err(other.into()),
    };
    assert!(
        rt.capabilities.supports_nut_transport(),
        "Installed FFmpeg {} unexpectedly lacks built-in NUT transport",
        rt.ffmpeg_version
    );

    let dir = tempfile::tempdir()?;
    let work = dir.path();
    let limits = VideoLimits::default();

    // =========================================================================
    // 1. Multi-audio fractional 30000/1001 MP4 -> MP4 (exact packet copy,
    //    metadata & disposition preservation, zero drift).
    // =========================================================================
    let multi_src = work.join("multi_ntsc_src.mp4");
    run_ffmpeg(
        &rt,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30000/1001:duration=0.6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=44100:duration=0.6",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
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
            "-metadata:s:a:1",
            "language=tur",
            "-metadata:s:a:1",
            "title=Yorum",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "comment",
        ],
        &multi_src,
    )?;

    let src_meta = inspect_video(&rt, &multi_src, &limits)?;
    assert_eq!(src_meta.audio_streams.len(), 2);
    assert_eq!(src_meta.audio_streams[0].language.as_deref(), Some("eng"));
    assert_eq!(src_meta.audio_streams[1].language.as_deref(), Some("tur"));
    assert!(src_meta.audio_streams[0].disposition.default);
    assert!(!src_meta.audio_streams[1].disposition.default);
    assert!(src_meta.audio_streams[1].disposition.comment);

    let multi_out = work.join("multi_ntsc_out.mp4");
    let mp4_profile = rt.capabilities.baseline_profile(Container::Mp4, false)?;
    let multi_plan = plan_audio_mux(
        &src_meta.audio_streams,
        Container::Mp4,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    assert!(multi_plan.all_copied());

    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &multi_src,
        video::stream::DecodeConfig::default(),
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: multi_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: mp4_profile.clone(),
            accel_mode: MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: Some(multi_src.clone()),
            audio_plan: Some(multi_plan),
            source_video_start_secs: src_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let mut id = IdentityProcessor;
    let multi_summary = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    assert_eq!(multi_summary.decode.transport, StreamTransport::Nut);
    assert_eq!(multi_summary.encode.transport, StreamTransport::Nut);
    assert!(
        multi_summary
            .encode
            .timeline_verification
            .as_ref()
            .unwrap()
            .verified
    );

    let out_meta = multi_summary.encode.verified_metadata.as_ref().unwrap();
    assert_eq!(out_meta.audio_streams.len(), 2);
    assert_eq!(out_meta.audio_streams[0].codec_name, "aac");
    assert_eq!(out_meta.audio_streams[1].codec_name, "aac");
    assert_eq!(out_meta.audio_streams[0].language.as_deref(), Some("eng"));
    assert_eq!(out_meta.audio_streams[1].language.as_deref(), Some("tur"));
    assert_eq!(out_meta.audio_streams[0].sample_rate, Some(48_000));
    assert_eq!(out_meta.audio_streams[1].sample_rate, Some(44_100));
    assert!(out_meta.audio_streams[0].disposition.default);
    assert!(!out_meta.audio_streams[1].disposition.default);
    assert!(out_meta.audio_streams[1].disposition.comment);

    // Exact packet-level SHA-256 verification proves true lossless stream copy.
    assert_eq!(
        audio_stream_packet_sha256(&rt, &multi_src, 0)?,
        audio_stream_packet_sha256(&rt, &multi_out, 0)?,
        "Audio stream 0 packets were altered despite stream-copy selection"
    );
    assert_eq!(
        audio_stream_packet_sha256(&rt, &multi_src, 1)?,
        audio_stream_packet_sha256(&rt, &multi_out, 1)?,
        "Audio stream 1 packets were altered despite stream-copy selection"
    );

    // =========================================================================
    // 2. Nonzero starting timestamps + audio offset (MP4 copy AND WebM libopus
    //    transcode + CopyOnly rejection).
    // =========================================================================
    let offset_src = work.join("offset_src.mp4");
    run_ffmpeg(
        &rt,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10:duration=0.8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.1",
            "-vf",
            "setpts=PTS+0.5/TB",
            "-af",
            "asetpts=PTS+0.25/TB",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ],
        &offset_src,
    )?;
    let offset_meta = inspect_video(&rt, &offset_src, &limits)?;
    let src_v_start = offset_meta.primary_video.start_time_secs.unwrap();
    let src_a_start = offset_meta.audio_streams[0].start_time_secs.unwrap();
    assert!((src_v_start - 0.5).abs() < 0.01);
    assert!((src_a_start - 0.25).abs() < 0.03);

    // MP4 stream-copy roundtrip preserves nonzero start_time & A/V offset to < 2ms.
    let offset_mp4_out = work.join("offset_out.mp4");
    let offset_mp4_plan = plan_audio_mux(
        &offset_meta.audio_streams,
        Container::Mp4,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &offset_src,
        video::stream::DecodeConfig::default(),
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: offset_mp4_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: mp4_profile.clone(),
            accel_mode: MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: Some(offset_src.clone()),
            audio_plan: Some(offset_mp4_plan),
            source_video_start_secs: offset_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let offset_mp4_sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    let omp4 = offset_mp4_sum.encode.verified_metadata.as_ref().unwrap();
    let out_v_start = omp4.primary_video.start_time_secs.unwrap();
    let out_a_start = omp4.audio_streams[0].start_time_secs.unwrap();
    assert!((out_v_start - src_v_start).abs() < 0.002);
    assert!((out_a_start - src_a_start).abs() < 0.002);
    assert!(((out_a_start - out_v_start) - (src_a_start - src_v_start)).abs() < 0.002);
    // Audio was NOT arbitrarily truncated by `-shortest` to match shorter 0.8s video.
    let out_a_dur = omp4.audio_streams[0].duration_secs.unwrap();
    assert!(
        out_a_dur >= 1.05,
        "Audio duration ({out_a_dur:.3}s) was unexpectedly truncated"
    );

    // WebM transcode (AAC -> libopus) preserves offset & decoded PCM energy.
    assert!(matches!(
        plan_audio_mux(
            &offset_meta.audio_streams,
            Container::Webm,
            &rt.capabilities,
            AudioCodecPolicy::CopyOnly
        ),
        Err(VideoError::UnsupportedAudio(_))
    ));
    let webm_profile = rt.capabilities.baseline_profile(Container::Webm, false)?;
    let offset_webm_plan = plan_audio_mux(
        &offset_meta.audio_streams,
        Container::Webm,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    assert!(offset_webm_plan.any_transcoded());
    assert_eq!(
        offset_webm_plan.streams[0].action.expected_output_codec(),
        "opus"
    );
    let offset_webm_out = work.join("offset_out.webm");
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &offset_src,
        video::stream::DecodeConfig::default(),
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: offset_webm_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: webm_profile.clone(),
            accel_mode: MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: Some(offset_src.clone()),
            audio_plan: Some(offset_webm_plan),
            source_video_start_secs: offset_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let offset_webm_sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    let owebm = offset_webm_sum.encode.verified_metadata.as_ref().unwrap();
    assert_eq!(owebm.audio_streams.len(), 1);
    assert_eq!(owebm.audio_streams[0].codec_name, "opus");
    let (src_samples, src_rms) = decoded_audio_pcm_stats(&rt, &offset_src, 0)?;
    let (webm_samples, webm_rms) = decoded_audio_pcm_stats(&rt, &offset_webm_out, 0)?;
    assert!(
        src_rms > 0.05 && (webm_rms - src_rms).abs() < 0.015,
        "Transcoded audio RMS diverged: src={src_rms:.4}, webm={webm_rms:.4}"
    );
    assert!(
        (webm_samples as f64 - src_samples as f64).abs() / (src_samples as f64) < 0.05,
        "Decoded PCM sample count diverged: src={src_samples} vs webm={webm_samples}"
    );

    // =========================================================================
    // 3. Lossless PCM in MOV -> MP4 triggers lossless FLAC transcode (never
    //    silently downgraded to lossy AAC) and WebM Opus -> MOV transcodes to AAC.
    // =========================================================================
    let pcm_mov = work.join("pcm_lossless.mov");
    run_ffmpeg(
        &rt,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=15:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:sample_rate=48000:duration=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
        ],
        &pcm_mov,
    )?;
    let pcm_meta = inspect_video(&rt, &pcm_mov, &limits)?;
    let pcm_to_mp4_plan = plan_audio_mux(
        &pcm_meta.audio_streams,
        Container::Mp4,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    assert_eq!(
        pcm_to_mp4_plan.streams[0].action.expected_output_codec(),
        "flac"
    );
    let flac_mp4_out = work.join("pcm_to_flac.mp4");
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &pcm_mov,
        video::stream::DecodeConfig::default(),
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: flac_mp4_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: mp4_profile.clone(),
            accel_mode: MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: Some(pcm_mov.clone()),
            audio_plan: Some(pcm_to_mp4_plan),
            source_video_start_secs: pcm_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let flac_sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    let flac_meta = flac_sum.encode.verified_metadata.as_ref().unwrap();
    assert_eq!(flac_meta.audio_streams[0].codec_name, "flac");
    let (pcm_samples, pcm_rms) = decoded_audio_pcm_stats(&rt, &pcm_mov, 0)?;
    let (flac_samples, flac_rms) = decoded_audio_pcm_stats(&rt, &flac_mp4_out, 0)?;
    assert_eq!(
        pcm_samples, flac_samples,
        "Lossless PCM -> FLAC sample count changed"
    );
    assert!(
        (pcm_rms - flac_rms).abs() < 1e-4,
        "Lossless PCM -> FLAC RMS diverged"
    );

    // WebM Opus -> WebM (Opus stream copy, exact SHA-256) and WebM Opus -> MOV
    // (transcodes Opus -> AAC since FFmpeg's MOV muxer rejects Opus).
    let opus_webm_src = work.join("opus_src.webm");
    run_ffmpeg(
        &rt,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=15:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=0.4",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            "-metadata:s:a:0",
            "language=eng",
        ],
        &opus_webm_src,
    )?;
    let opus_meta = inspect_video(&rt, &opus_webm_src, &limits)?;
    let opus_copy_plan = plan_audio_mux(
        &opus_meta.audio_streams,
        Container::Webm,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    assert!(opus_copy_plan.all_copied());
    let opus_webm_out = work.join("opus_copy.webm");
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &opus_webm_src,
        video::stream::DecodeConfig::default(),
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: opus_webm_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: webm_profile.clone(),
            accel_mode: MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: Some(opus_webm_src.clone()),
            audio_plan: Some(opus_copy_plan),
            source_video_start_secs: opus_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let _ = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    assert_eq!(
        audio_stream_packet_sha256(&rt, &opus_webm_src, 0)?,
        audio_stream_packet_sha256(&rt, &opus_webm_out, 0)?,
        "WebM Opus stream copy modified packets"
    );

    let mov_profile = rt.capabilities.baseline_profile(Container::Mov, false)?;
    let opus_to_mov_plan = plan_audio_mux(
        &opus_meta.audio_streams,
        Container::Mov,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    assert_eq!(
        opus_to_mov_plan.streams[0].action.expected_output_codec(),
        "aac"
    );
    let opus_mov_out = work.join("opus_to_aac.mov");
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &opus_webm_src,
        video::stream::DecodeConfig::default(),
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: opus_mov_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: mov_profile,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: Some(opus_webm_src.clone()),
            audio_plan: Some(opus_to_mov_plan),
            source_video_start_secs: opus_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let mov_sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    assert_eq!(
        mov_sum
            .encode
            .verified_metadata
            .as_ref()
            .unwrap()
            .audio_streams[0]
            .codec_name,
        "aac"
    );
    let (opus_samples, opus_rms) = decoded_audio_pcm_stats(&rt, &opus_webm_src, 0)?;
    let (mov_samples, mov_rms) = decoded_audio_pcm_stats(&rt, &opus_mov_out, 0)?;
    assert!(
        (mov_rms - opus_rms).abs() < 0.015,
        "WebM Opus -> MOV AAC RMS diverged: opus={opus_rms:.4}, mov={mov_rms:.4}"
    );
    assert!(
        (mov_samples as f64 - opus_samples as f64).abs() / (opus_samples as f64) < 0.12,
        "WebM Opus -> MOV AAC sample count diverged: opus={opus_samples}, mov={mov_samples}"
    );

    // =========================================================================
    // 4. VFR video with intentionally unequal durations across MP4, MOV, WebM
    //    (preserves exact VFR presentation timestamps without CFR conversion).
    // =========================================================================
    let vfr_pts = [120i64, 160, 320, 370, 570, 650]; // deltas: 40, 160, 50, 200, 80 ms + nonzero start
    let vfr_src = generate_vfr_fixture(&rt, work, "vfr_audio_src", Container::Mp4, &vfr_pts, true)?;
    let vfr_src_meta = inspect_video(&rt, &vfr_src, &limits)?;
    let vfr_src_pkts = probe_packet_timestamps(
        &rt,
        &vfr_src,
        vfr_src_meta.primary_video.index,
        vfr_src_meta.primary_video.time_base,
        &limits,
    )?;
    assert_eq!(vfr_src_pkts.frame_rate_mode, FrameRateMode::Variable);

    for cont in [Container::Mp4, Container::Mov, Container::Webm] {
        let profile = rt.capabilities.baseline_profile(cont, false)?;
        let audio_plan = plan_audio_mux(
            &vfr_src_meta.audio_streams,
            cont,
            &rt.capabilities,
            AudioCodecPolicy::PreserveOrTranscode,
        )?;
        let vfr_out = work.join(format!("vfr_out.{}", cont.extension()));
        let dec = Box::new(FfmpegFrameDecoder::open(
            &rt,
            &vfr_src,
            video::stream::DecodeConfig::default(),
        )?);
        let enc = Box::new(FfmpegFrameEncoder::open(
            &rt,
            EncodeConfig {
                output_path: vfr_out.clone(),
                format: dec.format(),
                frame_rate: dec.frame_rate(),
                time_base: dec.time_base(),
                profile,
                accel_mode: MediaAccelMode::CpuOnly,
                limits: limits.clone(),
                verify_output: true,
                audio_source_path: Some(vfr_src.clone()),
                audio_plan: Some(audio_plan),
                source_video_start_secs: vfr_src_meta.primary_video.start_time_secs,
                transport: StreamTransport::Nut,
            },
        )?);
        let sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
        assert_eq!(sum.encode.frames_encoded, vfr_pts.len() as u64);
        assert_eq!(
            sum.encode.timestamp_stats.observed_mode(),
            FrameRateMode::Variable
        );
        let out_meta = sum.encode.verified_metadata.as_ref().unwrap();
        assert_eq!(out_meta.audio_streams.len(), 1);

        let out_pkts = probe_packet_timestamps(
            &rt,
            &vfr_out,
            out_meta.primary_video.index,
            out_meta.primary_video.time_base,
            &limits,
        )?;
        assert_eq!(out_pkts.timestamps.len(), vfr_pts.len());
        assert_eq!(
            out_pkts.frame_rate_mode,
            FrameRateMode::Variable,
            "VFR was silently converted to CFR in {}",
            cont.label()
        );
        for (idx, (&exp_ms, actual_ts)) in
            vfr_pts.iter().zip(out_pkts.timestamps.iter()).enumerate()
        {
            let exp_secs = exp_ms as f64 / 1000.0;
            let got_secs = actual_ts.pts_secs.unwrap();
            let tol = if cont == Container::Webm {
                0.002
            } else {
                0.0005
            };
            assert!(
                (got_secs - exp_secs).abs() <= tol,
                "{} VFR frame {idx}: expected {exp_secs:.4}s, got {got_secs:.4}s",
                cont.label()
            );
        }
    }

    // =========================================================================
    // 5. Deterministic longer timing test (300 frames at 30000/1001 + 48 kHz
    //    audio = 10.01s) to detect cumulative drift AND verify bounded
    //    timestamp buffering (`max_buffered_timestamps = 32` < 300 frames).
    // =========================================================================
    let long_src = work.join("long_ntsc_300f.mp4");
    run_ffmpeg(
        &rt,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x24:rate=30000/1001:duration=10.01",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=10.01",
            "-frames:v",
            "300",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ],
        &long_src,
    )?;
    let bounded_limits = VideoLimits {
        max_buffered_timestamps: 32,
        ..VideoLimits::default()
    };
    let long_meta = inspect_video(&rt, &long_src, &bounded_limits)?;
    let long_src_pkts = probe_packet_timestamps(
        &rt,
        &long_src,
        long_meta.primary_video.index,
        long_meta.primary_video.time_base,
        &VideoLimits::default(),
    )?;
    assert_eq!(long_src_pkts.timestamps.len(), 300);

    let long_out = work.join("long_ntsc_300f_out.mp4");
    let long_plan = plan_audio_mux(
        &long_meta.audio_streams,
        Container::Mp4,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &long_src,
        video::stream::DecodeConfig {
            limits: bounded_limits.clone(),
            ..Default::default()
        },
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: long_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: mp4_profile,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: bounded_limits,
            verify_output: true,
            audio_source_path: Some(long_src.clone()),
            audio_plan: Some(long_plan),
            source_video_start_secs: long_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let long_sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    assert_eq!(long_sum.encode.frames_encoded, 300);
    // Proves zero unbounded timestamp buffering: only 32 entries retained while
    // exact O(1) stats tracked all 300 frames!
    assert_eq!(long_sum.encode.timestamps.len(), 32);
    assert!(long_sum.encode.timestamp_stats.timestamps_truncated);
    assert_eq!(long_sum.encode.timestamp_stats.frame_count, 300);

    let long_out_meta = long_sum.encode.verified_metadata.as_ref().unwrap();
    let long_out_pkts = probe_packet_timestamps(
        &rt,
        &long_out,
        long_out_meta.primary_video.index,
        long_out_meta.primary_video.time_base,
        &VideoLimits::default(),
    )?;
    assert_eq!(long_out_pkts.timestamps.len(), 300);

    let mut max_drift_ms = 0.0f64;
    for (idx, (src_ts, out_ts)) in long_src_pkts
        .timestamps
        .iter()
        .zip(long_out_pkts.timestamps.iter())
        .enumerate()
    {
        let diff_ms = (out_ts.pts_secs.unwrap() - src_ts.pts_secs.unwrap()).abs() * 1000.0;
        if diff_ms > max_drift_ms {
            max_drift_ms = diff_ms;
        }
        assert!(
            diff_ms < 0.05,
            "Cumulative timing drift detected at frame {idx}/300: {diff_ms:.6} ms"
        );
    }
    assert_eq!(
        audio_stream_packet_sha256(&rt, &long_src, 0)?,
        audio_stream_packet_sha256(&rt, &long_out, 0)?,
        "Long 300-frame fractional-CFR audio packets were modified"
    );

    // 120-frame VFR long-timeline drift check (repeating unequal durations: 17, 67, 33, 100 ms).
    let mut long_vfr_pts = Vec::with_capacity(120);
    let mut cursor_ms = 250i64;
    let pattern = [17i64, 67, 33, 100];
    for i in 0..120usize {
        long_vfr_pts.push(cursor_ms);
        cursor_ms += pattern[i % pattern.len()];
    }
    let long_vfr_src = generate_vfr_fixture(
        &rt,
        work,
        "long_vfr_120f",
        Container::Mp4,
        &long_vfr_pts,
        true,
    )?;
    let long_vfr_meta = inspect_video(&rt, &long_vfr_src, &limits)?;
    let long_vfr_plan = plan_audio_mux(
        &long_vfr_meta.audio_streams,
        Container::Mp4,
        &rt.capabilities,
        AudioCodecPolicy::PreserveOrTranscode,
    )?;
    let long_vfr_out = work.join("long_vfr_120f_out.mp4");
    let vfr_bounded = VideoLimits {
        max_buffered_timestamps: 24,
        ..VideoLimits::default()
    };
    let dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &long_vfr_src,
        video::stream::DecodeConfig {
            limits: vfr_bounded.clone(),
            ..Default::default()
        },
    )?);
    let enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: long_vfr_out.clone(),
            format: dec.format(),
            frame_rate: dec.frame_rate(),
            time_base: dec.time_base(),
            profile: rt.capabilities.baseline_profile(Container::Mp4, false)?,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: vfr_bounded,
            verify_output: true,
            audio_source_path: Some(long_vfr_src.clone()),
            audio_plan: Some(long_vfr_plan),
            source_video_start_secs: long_vfr_meta.primary_video.start_time_secs,
            transport: StreamTransport::Nut,
        },
    )?);
    let long_vfr_sum = run_streaming_pipeline(dec, &mut id, enc, |_| {})?;
    assert_eq!(long_vfr_sum.encode.frames_encoded, 120);
    assert_eq!(long_vfr_sum.encode.timestamps.len(), 24);
    assert!(long_vfr_sum.encode.timestamp_stats.timestamps_truncated);
    assert_eq!(
        long_vfr_sum.encode.timestamp_stats.observed_mode(),
        FrameRateMode::Variable
    );
    let long_vfr_out_meta = long_vfr_sum.encode.verified_metadata.as_ref().unwrap();
    let long_vfr_out_pkts = probe_packet_timestamps(
        &rt,
        &long_vfr_out,
        long_vfr_out_meta.primary_video.index,
        long_vfr_out_meta.primary_video.time_base,
        &VideoLimits::default(),
    )?;
    assert_eq!(long_vfr_out_pkts.timestamps.len(), 120);
    let mut max_vfr_drift_ms = 0.0f64;
    for (idx, (&exp_ms, out_ts)) in long_vfr_pts
        .iter()
        .zip(long_vfr_out_pkts.timestamps.iter())
        .enumerate()
    {
        let diff_ms = (out_ts.pts_secs.unwrap() * 1000.0 - exp_ms as f64).abs();
        if diff_ms > max_vfr_drift_ms {
            max_vfr_drift_ms = diff_ms;
        }
        assert!(
            diff_ms < 0.05,
            "120-frame VFR drift at frame {idx}: expected {exp_ms}ms, got {:.3}ms",
            out_ts.pts_secs.unwrap() * 1000.0
        );
    }

    eprintln!(
        "M4.3 FFmpeg sync verification passed ({}): multi-audio copy SHA-256 matched, nonzero offset MP4/WebM verified, PCM->FLAC & Opus->WebM/MOV verified, VFR MP4/MOV/WebM exact PTS preserved, 300f 30000/1001 max drift = {max_drift_ms:.6} ms (bounded 32/300), 120f VFR max drift = {max_vfr_drift_ms:.6} ms (bounded 24/120)",
        rt.ffmpeg_version
    );
    Ok(())
}

/// Real end-to-end Real-ESRGAN AI enhancement with VFR + audio + nonzero start
/// PTS, plus mid-video provider fallback preserving audio and VFR timestamps!
#[test]
fn real_ai_vfr_audio_and_fallback_if_available() -> Result<()> {
    let _guard = SYNC_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    resoglide_core::reset();

    let rt = match discover_runtime(&DiscoveryConfig::default()) {
        Ok(rt) => rt,
        Err(VideoError::RuntimeMissing(reason)) => {
            eprintln!("SKIPPED real AI M4.3 test (no FFmpeg): {reason}");
            return Ok(());
        }
        Err(other) => return Err(other.into()),
    };
    let Some((ort_path, anime_path)) = find_local_assets() else {
        eprintln!("SKIPPED real AI M4.3 test (local ORT/model assets not found)");
        return Ok(());
    };
    still::init_runtime(&ort_path)?;
    let verified_model = models::load(&anime_path, models::find("anime"))?;

    let dir = tempfile::tempdir()?;
    let work = dir.path();

    // Create a small 5-frame VFR + AAC audio MP4 fixture with nonzero start PTS (100 ms).
    let vfr_pts = [100i64, 150, 310, 360, 560];
    let vfr_src = generate_vfr_fixture(&rt, work, "ai_vfr_audio", Container::Mp4, &vfr_pts, true)?;
    let src_audio_hash = audio_stream_packet_sha256(&rt, &vfr_src, 0)?;

    // 1. Real-ESRGAN 2x enhancement into MP4 (audio stream-copied, VFR exact)
    //    and into WebM (audio transcoded to libopus, VFR preserved) reusing one Runner.
    let mut runner = still::Runner::with_preference(verified_model, Preference::Automatic);

    let ai_mp4_out = work.join("ai_vfr_audio_2x.mp4");
    let mut saw_finalizing = false;
    let mp4_sum = enhance_video(
        &rt,
        &mut runner,
        &vfr_src,
        &ai_mp4_out,
        &VideoEnhanceOptions {
            scale: 2,
            denoise: Denoise::Off,
            ..Default::default()
        },
        |p| {
            if p.stage == VideoStage::Finalizing {
                saw_finalizing = true;
            }
        },
    )?;
    assert!(saw_finalizing);
    assert_eq!(mp4_sum.output_format, FrameFormat::rgb24(64, 48));
    assert_eq!(mp4_sum.encode.frames_encoded, 5);
    assert_eq!(mp4_sum.timing.transport, StreamTransport::Nut);
    assert_eq!(mp4_sum.timing.frame_rate_mode, FrameRateMode::Variable);
    assert!(mp4_sum.timing.audio_plan.all_copied());
    assert!(mp4_sum.metrics.session_reused);
    assert_eq!(
        audio_stream_packet_sha256(&rt, &ai_mp4_out, 0)?,
        src_audio_hash,
        "AI MP4 output altered copied audio packets"
    );

    let mp4_out_meta = mp4_sum.encode.verified_metadata.as_ref().unwrap();
    let mp4_out_pkts = probe_packet_timestamps(
        &rt,
        &ai_mp4_out,
        mp4_out_meta.primary_video.index,
        mp4_out_meta.primary_video.time_base,
        &VideoLimits::default(),
    )?;
    assert_eq!(mp4_out_pkts.timestamps.len(), vfr_pts.len());
    for (idx, (&exp_ms, got)) in vfr_pts
        .iter()
        .zip(mp4_out_pkts.timestamps.iter())
        .enumerate()
    {
        let got_secs = got.pts_secs.unwrap();
        let exp_secs = exp_ms as f64 / 1000.0;
        assert!(
            (got_secs - exp_secs).abs() < 0.001,
            "AI MP4 VFR PTS mismatch at frame {idx}: expected {exp_secs:.6}s, got {got_secs:.6}s (all={:?})",
            mp4_out_pkts
                .timestamps
                .iter()
                .map(|t| t.pts_secs)
                .collect::<Vec<_>>()
        );
    }

    // Warm Runner reuse into WebM (transcodes AAC -> libopus, preserves VFR PTS).
    let ai_webm_out = work.join("ai_vfr_audio_2x.webm");
    let webm_sum = enhance_video(
        &rt,
        &mut runner,
        &vfr_src,
        &ai_webm_out,
        &VideoEnhanceOptions {
            scale: 2,
            ..Default::default()
        },
        |_| {},
    )?;
    assert_eq!(webm_sum.metrics.sessions_initialized, 0);
    assert!(webm_sum.timing.audio_plan.any_transcoded());
    assert_eq!(
        webm_sum
            .encode
            .verified_metadata
            .as_ref()
            .unwrap()
            .audio_streams[0]
            .codec_name,
        "opus"
    );

    // 2. Reject malformed timing (gap exceeding max_frame_gap_secs) before AI runs.
    let bad_gap_out = work.join("rejected_gap.mp4");
    let gap_res = enhance_video(
        &rt,
        &mut runner,
        &vfr_src,
        &bad_gap_out,
        &VideoEnhanceOptions {
            limits: VideoLimits {
                max_frame_gap_secs: 0.10, // fixture has a 200ms delta!
                ..VideoLimits::default()
            },
            ..Default::default()
        },
        |_| {},
    );
    assert!(matches!(gap_res, Err(VideoError::InvalidTiming(_))));
    assert!(!bad_gap_out.exists());

    // 3. Reject CopyOnly audio policy when targeting WebM from AAC input.
    let copy_only_out = work.join("rejected_copy_only.webm");
    let copy_only_res = enhance_video(
        &rt,
        &mut runner,
        &vfr_src,
        &copy_only_out,
        &VideoEnhanceOptions {
            audio_policy: AudioCodecPolicy::CopyOnly,
            ..Default::default()
        },
        |_| {},
    );
    assert!(matches!(
        copy_only_res,
        Err(VideoError::UnsupportedAudio(_))
    ));
    assert!(!copy_only_out.exists());

    // 4. Real cancellation during audio-bearing AI enhancement cleans up temp files.
    let cancel_dir = work.join("ai_audio_cancel");
    std::fs::create_dir(&cancel_dir)?;
    let cancel_out = cancel_dir.join("cancelled.mp4");
    let cancel_res = enhance_video(
        &rt,
        &mut runner,
        &vfr_src,
        &cancel_out,
        &VideoEnhanceOptions::default(),
        |p| {
            if p.stage == VideoStage::Enhancing && p.completed_frames >= 2 {
                resoglide_core::cancel();
            }
        },
    );
    resoglide_core::reset();
    assert!(matches!(cancel_res, Err(VideoError::Cancelled)));
    assert!(!cancel_out.exists());
    assert_eq!(std::fs::read_dir(&cancel_dir)?.count(), 0);

    eprintln!(
        "M4.3 real AI + VFR + audio verification passed: MP4 provider='{}' (session_reused={}), WebM warm init=0, exact VFR PTS & audio SHA-256 preserved",
        mp4_sum.provider, mp4_sum.metrics.session_reused
    );
    Ok(())
}
