use resoglide_core::{
    Denoise, Result, animation, models,
    provider::Preference,
    still,
    video::{
        self, AudioCodecPolicy, Container, DiscoveryConfig, EncodeConfig, FfmpegFrameDecoder,
        FfmpegFrameEncoder, FrameFormat, FrameRateMode, FrameSink, FrameSource, FrameTimestamp,
        MediaAccelMode, Rational, UnsupportedReason, VideoEnhanceOptions, VideoError, VideoFrame,
        VideoLimits, VideoProgress, VideoStage, discover_runtime, enhance_video,
        enhance_video_inspecting, inspect_video, parse_probe_json, plan_audio_mux,
        resolve_encoding_profile, resolve_video_output_format, runtime, validate_enhanceable_video,
    },
};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    time::Duration,
};

static AI_VIDEO_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Deterministic 8-bit RGB24 frame encoding its frame index in a high-contrast
/// moving color block and gradient so frame order and spatial upscaling can be
/// verified unambiguously before and after video encoding.
fn make_motion_frame(width: u32, height: u32, index: u64, ts: FrameTimestamp) -> VideoFrame {
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    let block_x = ((index as u32 * 5) % width.saturating_sub(8).max(1)) as i32;
    let block_y = ((index as u32 * 3) % height.saturating_sub(8).max(1)) as i32;
    // Distinct per-frame corner signature color (easily survives lossy H.264/VP9).
    let sig_r = (40 + (index as u8) * 35).min(245);
    let sig_g = 230u8.saturating_sub((index as u8) * 32);
    let sig_b = (60 + (index as u8) * 28).min(245);

    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = if x < 12 && y < 12 {
                (sig_r, sig_g, sig_b)
            } else if (x as i32 - block_x).abs() < 6 && (y as i32 - block_y).abs() < 6 {
                (240, 175, 45)
            } else {
                let r = ((x * 220 / width.max(1)) as u8).saturating_add(15);
                let g = ((y * 220 / height.max(1)) as u8).saturating_add(15);
                let b = (((x + y) * 110 / (width + height).max(1)) as u8).saturating_add(50);
                (r, g, b)
            };
            data.extend_from_slice(&[r, g, b]);
        }
    }
    VideoFrame::new(FrameFormat::rgb24(width, height), ts, data).unwrap()
}

fn generate_cfr_fixture(
    rt: &video::FfmpegRuntime,
    path: &Path,
    container: Container,
    width: u32,
    height: u32,
    frame_count: u64,
    fps: Rational,
) -> Result<()> {
    let tb = Rational::new(1, 15000).unwrap();
    let step_ticks = (15000 * fps.den / fps.num) as i64;
    let profile = rt.capabilities.baseline_profile(container, false)?;
    let mut enc = FfmpegFrameEncoder::open(
        rt,
        EncodeConfig {
            output_path: path.to_path_buf(),
            format: FrameFormat::rgb24(width, height),
            frame_rate: fps,
            time_base: tb,
            profile,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    )?;
    for idx in 0..frame_count {
        let ts = FrameTimestamp::from_pts(idx, Some(idx as i64 * step_ticks), tb, Some(step_ticks));
        let frame = make_motion_frame(width, height, idx, ts);
        enc.write_frame(&frame)?;
    }
    enc.finish_encode()?;
    Ok(())
}

fn mean_corner_rgb(frame: &VideoFrame, box_size: u32) -> [f64; 3] {
    let w = frame.format.width;
    let side = box_size.min(w).min(frame.format.height);
    let mut sums = [0u64; 3];
    let mut count = 0u64;
    for y in 0..side {
        for x in 0..side {
            let off = ((y * w + x) * 3) as usize;
            sums[0] += u64::from(frame.data[off]);
            sums[1] += u64::from(frame.data[off + 1]);
            sums[2] += u64::from(frame.data[off + 2]);
            count += 1;
        }
    }
    [
        sums[0] as f64 / count as f64,
        sums[1] as f64 / count as f64,
        sums[2] as f64 / count as f64,
    ]
}

fn pixel_diff_stats(a: &[u8], b: &[u8]) -> (u8, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_diff = 0u8;
    let mut sum_diff = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.abs_diff(y);
        if d > max_diff {
            max_diff = d;
        }
        sum_diff += u64::from(d);
    }
    (max_diff, sum_diff as f64 / a.len().max(1) as f64)
}

#[test]
fn missing_runtimes_unsupported_codecs_invalid_resolutions_and_limits_fail_cleanly() -> Result<()> {
    let _guard = AI_VIDEO_TEST_LOCK.lock().unwrap();
    resoglide_core::reset();

    // 1. Missing FFmpeg runtime reports RuntimeMissing cleanly.
    let no_ffmpeg = discover_runtime(&DiscoveryConfig {
        ffmpeg_override: None,
        ffprobe_override: None,
        bundled_roots: vec![],
        search_system_paths: false,
        probe_timeout: Duration::from_secs(2),
    });
    assert!(matches!(no_ffmpeg, Err(VideoError::RuntimeMissing(_))));

    // 2. Unsupported output container/codec fails without silent substitution.
    let caps = runtime::parse_capabilities_tables(
        " ------\n V....D h264 H.264\n",
        " ------\n V....D libvpx-vp9 VP9\n",
        " --\n D  mov,mp4,m4a,3gp,3g2,mj2 QuickTime\n DE matroska,webm WebM\n",
        "Hardware acceleration methods:\n",
    );
    let fake_rt = video::FfmpegRuntime {
        ffmpeg_path: PathBuf::from("/missing/ffmpeg"),
        ffprobe_path: PathBuf::from("/missing/ffprobe"),
        origin: video::RuntimeOrigin::EnvOverride,
        ffmpeg_version: video::Version {
            major: 7,
            minor: 1,
            patch: 0,
            git_snapshot: false,
            raw: "7.1.0".into(),
        },
        ffprobe_version: video::Version {
            major: 7,
            minor: 1,
            patch: 0,
            git_snapshot: false,
            raw: "7.1.0".into(),
        },
        license: video::RuntimeLicense::Lgpl21OrLater,
        capabilities: caps,
    };
    assert!(matches!(
        resolve_encoding_profile(
            &fake_rt,
            Path::new("out.mkv"),
            &VideoEnhanceOptions::default()
        ),
        Err(VideoError::UnsupportedOutputFormat(_))
    ));
    assert!(matches!(
        resolve_encoding_profile(
            &fake_rt,
            Path::new("out.mp4"),
            &VideoEnhanceOptions::default()
        ),
        Err(VideoError::UnsupportedOutputFormat(_))
    ));
    let webm_profile = resolve_encoding_profile(
        &fake_rt,
        Path::new("out.webm"),
        &VideoEnhanceOptions::default(),
    )?;
    assert_eq!(webm_profile.encoder, "libvpx-vp9");

    // 3. Invalid resolutions, odd dimensions, implicit stretch and resource caps.
    let src = FrameFormat::rgb24(64, 48);
    assert!(matches!(
        resolve_video_output_format(
            src,
            4,
            &VideoEnhanceOptions {
                scale: 3,
                ..Default::default()
            },
            &webm_profile,
        ),
        Err(VideoError::InvalidResolution(_))
    ));
    assert!(matches!(
        resolve_video_output_format(
            src,
            2,
            &VideoEnhanceOptions {
                scale: 4,
                ..Default::default()
            },
            &webm_profile,
        ),
        Err(VideoError::InvalidResolution(_))
    ));
    assert!(matches!(
        resolve_video_output_format(
            src,
            4,
            &VideoEnhanceOptions {
                scale: 2,
                target_width: Some(100), // -> 100x75 (odd height)
                ..Default::default()
            },
            &webm_profile,
        ),
        Err(VideoError::InvalidResolution(_))
    ));
    assert!(matches!(
        resolve_video_output_format(
            src,
            4,
            &VideoEnhanceOptions {
                scale: 2,
                target_width: Some(128),
                target_height: Some(80),
                allow_stretch: false,
                ..Default::default()
            },
            &webm_profile,
        ),
        Err(VideoError::InvalidResolution(_))
    ));
    assert!(matches!(
        resolve_video_output_format(
            FrameFormat::rgb24(3840, 2160),
            4,
            &VideoEnhanceOptions {
                scale: 4, // 15360x8640 > 36 MP limit
                ..Default::default()
            },
            &webm_profile,
        ),
        Err(VideoError::InvalidResolution(_) | VideoError::LimitExceeded(_))
    ));

    // 4. M4.3 accepts audio-bearing inputs while explicitly rejecting missing
    //    audio encoders/decoders and malformed rational timing.
    let audio_json = br#"{
      "format": { "format_name": "mov,mp4", "duration": "1.0", "tags": { "major_brand": "isom" } },
      "streams": [
        {
          "index": 0, "codec_type": "video", "codec_name": "h264",
          "width": 64, "height": 48, "pix_fmt": "yuv420p",
          "time_base": "1/15000", "r_frame_rate": "15/1", "avg_frame_rate": "15/1",
          "nb_frames": "15", "field_order": "progressive", "color_space": "bt709",
          "disposition": { "default": 1, "attached_pic": 0 }
        },
        {
          "index": 1, "codec_type": "audio", "codec_name": "aac",
          "channels": 2, "sample_rate": "48000", "disposition": { "default": 1 }
        }
      ]
    }"#;
    let meta = parse_probe_json(
        Path::new("klasör boşluk/sesli ğüşiöç.mp4"),
        2048,
        Container::Mp4,
        audio_json,
        &VideoLimits::default(),
    )?;
    assert_eq!(
        validate_enhanceable_video(&meta, None)?,
        Rational::new(15, 1).unwrap()
    );
    let mut webm_only_caps = runtime::CodecCapabilities::default();
    webm_only_caps.muxers.insert("webm".into());
    assert!(matches!(
        plan_audio_mux(
            &meta.audio_streams,
            Container::Webm,
            &webm_only_caps,
            AudioCodecPolicy::PreserveOrTranscode
        ),
        Err(VideoError::UnsupportedAudio(_))
    ));
    let mut bad_tb_meta = meta;
    bad_tb_meta.primary_video.time_base = Rational { num: 0, den: 1 };
    assert!(matches!(
        validate_enhanceable_video(&bad_tb_meta, None),
        Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::MalformedTiming,
            ..
        })
    ));

    Ok(())
}

#[cfg(unix)]
#[test]
fn blocked_decoder_and_encoder_cancellation_interrupts_safely_and_cleans_temp_files() -> Result<()>
{
    use resoglide_core::video::{EncodingProfile, stream::DecodeConfig};
    use std::{os::unix::fs::PermissionsExt, thread, time::Instant};

    let _guard = AI_VIDEO_TEST_LOCK.lock().unwrap();
    resoglide_core::reset();

    let dir = tempfile::tempdir()?;
    let bin_dir = dir.path().join("mock-stall-bin");
    std::fs::create_dir(&bin_dir)?;

    let mock_ffprobe = bin_dir.join("ffprobe");
    let mock_ffmpeg = bin_dir.join("ffmpeg");

    let ffprobe_script = r#"#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    -version)
      printf 'ffprobe version 7.1.1\nconfiguration: --enable-shared\n'
      exit 0 ;;
    csv=p=0)
      printf '0,0,40\n40,40,40\n'
      exit 0 ;;
  esac
done
cat <<'EOF'
{
  "format": { "format_name": "mov,mp4", "duration": "0.08", "tags": { "major_brand": "isom" } },
  "streams": [{
    "index": 0, "codec_type": "video", "codec_name": "h264",
    "width": 64, "height": 64, "pix_fmt": "yuv420p",
    "time_base": "1/1000", "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
    "nb_frames": "2", "field_order": "progressive", "color_space": "bt709",
    "disposition": { "default": 1, "attached_pic": 0 }
  }]
}
EOF
"#;

    // Mock ffmpeg that stalls indefinitely on decode (never writes a frame) and
    // stalls indefinitely on encode (never reads stdin, filling the pipe buffer).
    let ffmpeg_script = r#"#!/bin/sh
mode=""
for arg in "$@"; do
  case "$arg" in
    -version)
      printf 'ffmpeg version 7.1.1\nconfiguration: --enable-shared\n'
      exit 0 ;;
    -decoders)
      printf 'Decoders:\n ------\n V....D h264 H.264\n'
      exit 0 ;;
    -encoders)
      printf 'Encoders:\n ------\n V....D libvpx-vp9 VP9\n'
      exit 0 ;;
    -formats)
      printf 'File formats:\n ---\n D   mov,mp4,m4a,3gp,3g2,mj2 QuickTime\n DE  matroska,webm WebM\n'
      exit 0 ;;
    -hwaccels)
      printf 'Hardware acceleration methods:\n'
      exit 0 ;;
    pipe:1) mode="decode" ;;
    pipe:0) mode="encode" ;;
  esac
done
if [ "$mode" = "decode" ] || [ "$mode" = "encode" ]; then
  exec /bin/sleep 10
fi
exit 2
"#;

    std::fs::write(&mock_ffprobe, ffprobe_script)?;
    std::fs::write(&mock_ffmpeg, ffmpeg_script)?;
    std::fs::set_permissions(&mock_ffprobe, std::fs::Permissions::from_mode(0o755))?;
    std::fs::set_permissions(&mock_ffmpeg, std::fs::Permissions::from_mode(0o755))?;

    let rt = discover_runtime(&DiscoveryConfig {
        ffmpeg_override: Some(mock_ffmpeg.into_os_string()),
        ffprobe_override: Some(mock_ffprobe.into_os_string()),
        bundled_roots: vec![],
        search_system_paths: false,
        probe_timeout: Duration::from_secs(5),
    })?;

    let media_dir = dir.path().join("iptal klasörü ğüşiöç");
    std::fs::create_dir(&media_dir)?;
    let input_path = media_dir.join("kilitlenen kaynak 日本語.mp4");
    std::fs::write(&input_path, b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00")?;

    // 1. Blocked decoder read interrupted promptly by cancellation.
    let mut decoder = FfmpegFrameDecoder::open(&rt, &input_path, DecodeConfig::default())?;
    let cancel_thread = thread::spawn(|| {
        thread::sleep(Duration::from_millis(80));
        resoglide_core::cancel();
    });
    let start = Instant::now();
    let dec_res = decoder.next_frame();
    let elapsed = start.elapsed();
    cancel_thread.join().unwrap();
    drop(decoder);
    resoglide_core::reset();
    assert!(matches!(dec_res, Err(VideoError::Cancelled)));
    assert!(
        elapsed < Duration::from_secs(3),
        "Blocked decoder cancellation took too long: {elapsed:?}"
    );

    // 2. Blocked encoder write interrupted promptly by cancellation with temp cleanup.
    let enc_dir = dir.path().join("kilitlenen kodlayıcı ğüşiöç");
    std::fs::create_dir(&enc_dir)?;
    let out_path = enc_dir.join("çıktı.webm");
    let big_fmt = FrameFormat::rgb24(512, 512); // 768 KiB/frame > OS pipe capacity
    let profile = EncodingProfile {
        container: Container::Webm,
        video_codec: "vp9".into(),
        encoder: "libvpx-vp9".into(),
        output_pix_fmt: "yuv420p".into(),
        extra_args: vec![],
        is_gpl_encoder: false,
    };
    let mut encoder = FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: out_path.clone(),
            format: big_fmt,
            frame_rate: Rational::new(25, 1).unwrap(),
            time_base: Rational::new(1, 1000).unwrap(),
            profile,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: false,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    )?;

    let cancel_enc_thread = thread::spawn(|| {
        thread::sleep(Duration::from_millis(80));
        resoglide_core::cancel();
    });
    let enc_start = Instant::now();
    let mut enc_err = None;
    for idx in 0..8u64 {
        let frame = VideoFrame::new(
            big_fmt,
            FrameTimestamp::from_pts(
                idx,
                Some(idx as i64 * 40),
                Rational::new(1, 1000).unwrap(),
                Some(40),
            ),
            vec![42u8; big_fmt.byte_len().unwrap()],
        )?;
        if let Err(err) = encoder.write_frame(&frame) {
            enc_err = Some(err);
            break;
        }
    }
    let enc_elapsed = enc_start.elapsed();
    cancel_enc_thread.join().unwrap();
    drop(encoder);
    resoglide_core::reset();

    assert!(matches!(enc_err, Some(VideoError::Cancelled)));
    assert!(
        enc_elapsed < Duration::from_secs(3),
        "Blocked encoder cancellation took too long: {enc_elapsed:?}"
    );
    assert!(!out_path.exists());
    assert_eq!(std::fs::read_dir(&enc_dir)?.count(), 0);

    Ok(())
}

fn find_local_assets() -> Option<(PathBuf, PathBuf, Option<PathBuf>, Option<PathBuf>)> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let app_inf = home
        .as_ref()
        .map(|h| h.join("Library/Application Support/studio.resoglide.desktop/inference"));

    let ort = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            app_inf
                .as_ref()
                .map(|d| d.join("libonnxruntime.1.23.2.dylib"))
                .filter(|p| p.is_file())
        })?;

    let anime = std::env::var_os("RESOGLIDE_MODEL")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            app_inf
                .as_ref()
                .map(|d| d.join("model.onnx"))
                .filter(|p| p.is_file())
        })?;

    let x2plus = app_inf
        .as_ref()
        .map(|d| d.join("models/RealESRGAN_x2plus.onnx"))
        .filter(|p| p.is_file());
    let x4plus = app_inf
        .as_ref()
        .map(|d| d.join("models/RealESRGAN_x4plus.onnx"))
        .filter(|p| p.is_file());

    Some((ort, anime, x2plus, x4plus))
}

#[cfg(target_os = "macos")]
fn peak_rss_mib() -> Option<f64> {
    #[repr(C)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i32,
        _pad: i32,
    }
    #[repr(C)]
    struct Rusage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        ru_maxrss: i64,
        _rest: [i64; 13],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    let mut usage = std::mem::MaybeUninit::<Rusage>::zeroed();
    // RUSAGE_SELF = 0; on macOS ru_maxrss is in bytes.
    // SAFETY: Valid pointer to Rusage struct.
    if unsafe { getrusage(0, usage.as_mut_ptr()) } == 0 {
        let ru = unsafe { usage.assume_init() };
        Some(ru.ru_maxrss as f64 / (1024.0 * 1024.0))
    } else {
        None
    }
}

#[cfg(not(target_os = "macos"))]
fn peak_rss_mib() -> Option<f64> {
    None
}

/// Real end-to-end AI video enhancement verification & benchmark on Apple Silicon.
/// Runs automatically when a trusted local FFmpeg 6.0+ installation, ONNX Runtime
/// and verified Real-ESRGAN models are available locally; skips cleanly in offline
/// CI environments without downloading models or runtimes.
#[test]
fn real_ai_video_enhancement_end_to_end_if_available() -> Result<()> {
    let _guard = AI_VIDEO_TEST_LOCK.lock().unwrap();
    resoglide_core::reset();

    let rt = match discover_runtime(&DiscoveryConfig::default()) {
        Ok(rt) => rt,
        Err(VideoError::RuntimeMissing(reason)) => {
            eprintln!("SKIPPED real AI video E2E (no trusted local FFmpeg): {reason}");
            return Ok(());
        }
        Err(other) => return Err(other.into()),
    };
    let Some((ort_path, anime_path, x2plus_path, x4plus_path)) = find_local_assets() else {
        eprintln!("SKIPPED real AI video E2E (no local ONNX Runtime / verified models)");
        return Ok(());
    };
    still::init_runtime(&ort_path)?;

    eprintln!(
        "=== Real AI Video E2E: FFmpeg {} ({}, {}) | ORT {} ===",
        rt.ffmpeg_version,
        rt.origin,
        rt.license,
        ort_path.display()
    );

    let dir = tempfile::tempdir()?;
    let work = dir.path().join("gerçek yapay zeka video ğüşiöç");
    std::fs::create_dir(&work)?;

    let fps = Rational::new(15, 1).unwrap();
    let frame_count = 6u64;

    // Generate deterministic silent CFR fixtures for MP4, MOV and WebM.
    let src_mp4 = work.join("kaynak video 日本語.mp4");
    let src_mov = work.join("kaynak video ğüşiöç.mov");
    let src_webm = work.join("kaynak video boşluk.webm");
    generate_cfr_fixture(&rt, &src_mp4, Container::Mp4, 48, 32, frame_count, fps)?;
    generate_cfr_fixture(&rt, &src_mov, Container::Mov, 48, 32, frame_count, fps)?;
    generate_cfr_fixture(&rt, &src_webm, Container::Webm, 48, 32, frame_count, fps)?;

    // -------------------------------------------------------------------------
    // 1. Anime 6B: MP4 (cold session) + MOV & WebM (warm session reuse), plus
    //    exact pre-encode pixel comparison vs still::Runner::enhance_to (CPU).
    // -------------------------------------------------------------------------
    let anime_verified = models::load(&anime_path, models::find("anime"))?;
    let mut cpu_runner = still::Runner::with_preference(anime_verified, Preference::Cpu);
    let mut ref_runner = still::Runner::with_preference(
        models::load(&anime_path, models::find("anime"))?,
        Preference::Cpu,
    );

    let out_mp4_2x = work.join("çıktı anime 2x 日本語.mp4");
    let mut captured: Vec<(u64, VideoFrame, VideoFrame)> = Vec::new();
    let mut stages_seen: Vec<VideoStage> = Vec::new();
    let mut last_progress: Option<VideoProgress> = None;

    let summary_mp4 = enhance_video_inspecting(
        &rt,
        &mut cpu_runner,
        &src_mp4,
        &out_mp4_2x,
        &VideoEnhanceOptions {
            scale: 2,
            ..Default::default()
        },
        |p| {
            if stages_seen.last() != Some(&p.stage) {
                stages_seen.push(p.stage);
            }
            last_progress = Some(p);
        },
        |in_f, out_f| {
            if matches!(in_f.timestamp.index, 0 | 2 | 5) {
                captured.push((in_f.timestamp.index, in_f.clone(), out_f.clone()));
            }
        },
    )?;

    assert_eq!(summary_mp4.model_id, "anime");
    assert_eq!(summary_mp4.scale, 2);
    assert_eq!(summary_mp4.output_format, FrameFormat::rgb24(96, 64));
    assert_eq!(summary_mp4.decode.frames_decoded, frame_count);
    assert_eq!(summary_mp4.encode.frames_encoded, frame_count);
    assert_eq!(summary_mp4.metrics.sessions_initialized, 1);
    assert!(summary_mp4.metrics.session_reused);
    assert_eq!(summary_mp4.metrics.fallback_count, 0);
    assert!(summary_mp4.provider.starts_with("CPUExecutionProvider"));
    assert!(stages_seen.contains(&VideoStage::Inspecting));
    assert!(stages_seen.contains(&VideoStage::InitializingModel));
    assert!(stages_seen.contains(&VideoStage::Enhancing));
    assert!(stages_seen.contains(&VideoStage::Finalizing));
    assert_eq!(stages_seen.last(), Some(&VideoStage::Completed));
    let final_p = last_progress.unwrap();
    assert_eq!(final_p.completed_frames, frame_count);
    assert_eq!(final_p.total_frames, Some(frame_count));
    assert!(final_p.processing_fps.is_some());
    assert_eq!(final_p.eta_secs, Some(0.0));

    // Pixel-exact comparison before lossy encoding against still::Runner::enhance_to.
    assert_eq!(captured.len(), 3);
    for (idx, in_f, out_f) in &captured {
        let img =
            image::RgbImage::from_raw(in_f.format.width, in_f.format.height, in_f.data.clone())
                .unwrap();
        let (ref_out, _) = ref_runner.enhance_to(
            &animation::Input::Still(resoglide_core::Picture::ImageRgb8(img)),
            2,
            Denoise::Off,
            (None, None),
            |_, _, _| {},
        )?;
        let animation::Input::Still(ref_pic) = ref_out else {
            unreachable!()
        };
        let ref_rgb = ref_pic.to_rgb8();
        let (max_diff, mae) = pixel_diff_stats(&out_f.data, ref_rgb.as_raw());
        eprintln!("  [Pixel ref CPU anime 2x frame #{idx}] max_diff={max_diff}, mae={mae:.6}");
        assert_eq!(
            max_diff, 0,
            "Video pre-encode frame #{idx} must be bit-exact with still reference on CPU"
        );
    }

    // Re-probe and decode enhanced MP4 to verify container, dimensions, FPS,
    // duration and monotonic frame ordering (per-frame corner signature rises in R).
    let out_mp4_meta = inspect_video(&rt, &out_mp4_2x, &VideoLimits::default())?;
    assert_eq!(out_mp4_meta.container, Container::Mp4);
    assert_eq!(
        (
            out_mp4_meta.primary_video.display_width,
            out_mp4_meta.primary_video.display_height
        ),
        (96, 64)
    );
    assert_eq!(
        out_mp4_meta.primary_video.frame_rate_mode,
        FrameRateMode::Constant
    );
    assert_eq!(out_mp4_meta.primary_video.effective_frame_rate(), Some(fps));
    assert_eq!(
        out_mp4_meta.primary_video.exact_frame_count,
        Some(frame_count)
    );
    if let Some(dur) = out_mp4_meta.duration_secs {
        assert!((dur - 0.40).abs() < 0.08, "Unexpected MP4 duration: {dur}");
    }
    let mut dec = FfmpegFrameDecoder::open(&rt, &out_mp4_2x, Default::default())?;
    let mut corner_reds = Vec::new();
    while let Some(f) = dec.next_frame()? {
        corner_reds.push(mean_corner_rgb(&f, 16)[0]);
    }
    assert_eq!(corner_reds.len(), frame_count as usize);
    for pair in corner_reds.windows(2) {
        assert!(
            pair[1] > pair[0] + 15.0,
            "Expected strictly increasing per-frame corner red marker (ordering check), got {corner_reds:?}"
        );
    }

    // Reuse the SAME warmed Runner for MOV and WebM -> zero additional session init!
    for (label, src, ext, expected_container) in [
        ("MOV", &src_mov, "mov", Container::Mov),
        ("WebM", &src_webm, "webm", Container::Webm),
    ] {
        let out_path = work.join(format!("çıktı anime 2x.{ext}"));
        let summary = enhance_video(
            &rt,
            &mut cpu_runner,
            src,
            &out_path,
            &VideoEnhanceOptions {
                scale: 2,
                ..Default::default()
            },
            |_| {},
        )?;
        assert_eq!(summary.encode.frames_encoded, frame_count);
        assert_eq!(
            summary.metrics.sessions_initialized, 0,
            "{label} should reuse warm session"
        );
        assert!(summary.metrics.session_reused);
        let meta = inspect_video(&rt, &out_path, &VideoLimits::default())?;
        assert_eq!(meta.container, expected_container);
        assert_eq!(
            (
                meta.primary_video.display_width,
                meta.primary_video.display_height
            ),
            (96, 64)
        );
        eprintln!(
            "  [{label} anime 2x CPU warm] bytes={} frames={} warm_fps={:.2} total_ms={}",
            summary.encode.output_bytes,
            summary.encode.frames_encoded,
            summary.metrics.warm_fps.unwrap_or(0.0),
            summary.metrics.total_ms
        );
    }

    // Anime 6B 4x test (48x32 -> 192x128) reusing the same Runner!
    let out_mp4_4x = work.join("çıktı anime 4x.mp4");
    let summary_4x = enhance_video(
        &rt,
        &mut cpu_runner,
        &src_mp4,
        &out_mp4_4x,
        &VideoEnhanceOptions {
            scale: 4,
            ..Default::default()
        },
        |_| {},
    )?;
    assert_eq!(summary_4x.output_format, FrameFormat::rgb24(192, 128));
    assert_eq!(summary_4x.metrics.sessions_initialized, 0);
    assert_eq!(summary_4x.encode.frames_encoded, frame_count);

    // -------------------------------------------------------------------------
    // 2. x2plus (2x + Denoise::Moderate + pixel reference) & x4plus (custom aspect)
    // -------------------------------------------------------------------------
    if let Some(x2_path) = x2plus_path {
        let mut x2_runner = still::Runner::with_preference(
            models::load(&x2_path, models::find("x2plus"))?,
            Preference::Cpu,
        );
        // x2plus must reject 4x cleanly without creating output files.
        let bad_4x = work.join("x2plus_4x_should_fail.mp4");
        assert!(matches!(
            enhance_video(
                &rt,
                &mut x2_runner,
                &src_mp4,
                &bad_4x,
                &VideoEnhanceOptions {
                    scale: 4,
                    ..Default::default()
                },
                |_| {},
            ),
            Err(VideoError::InvalidResolution(_))
        ));
        assert!(!bad_4x.exists());

        let mut x2_cap: Option<(VideoFrame, VideoFrame)> = None;
        let out_x2 = work.join("çıktı x2plus denoise.mp4");
        let s_x2 = enhance_video_inspecting(
            &rt,
            &mut x2_runner,
            &src_mp4,
            &out_x2,
            &VideoEnhanceOptions {
                scale: 2,
                denoise: Denoise::Moderate,
                ..Default::default()
            },
            |_| {},
            |i, o| {
                if i.timestamp.index == 1 {
                    x2_cap = Some((i.clone(), o.clone()));
                }
            },
        )?;
        assert_eq!(s_x2.model_id, "x2plus");
        assert_eq!(s_x2.denoise, Denoise::Moderate);
        assert_eq!(s_x2.metrics.sessions_initialized, 1);
        assert!(s_x2.metrics.session_reused);
        let (in1, out1) = x2_cap.unwrap();
        let mut x2_ref = still::Runner::with_preference(
            models::load(&x2_path, models::find("x2plus"))?,
            Preference::Cpu,
        );
        let img = image::RgbImage::from_raw(in1.format.width, in1.format.height, in1.data).unwrap();
        let (ref_out, _) = x2_ref.enhance_to(
            &animation::Input::Still(resoglide_core::Picture::ImageRgb8(img)),
            2,
            Denoise::Moderate,
            (None, None),
            |_, _, _| {},
        )?;
        let animation::Input::Still(ref_pic) = ref_out else {
            unreachable!()
        };
        let (max_diff, mae) = pixel_diff_stats(&out1.data, ref_pic.to_rgb8().as_raw());
        eprintln!(
            "  [x2plus 2x + Denoise::Moderate CPU] cold_ms={} warm_fps={:.2} max_diff={max_diff} mae={mae:.6}",
            s_x2.metrics.cold_init_ms,
            s_x2.metrics.warm_fps.unwrap_or(0.0)
        );
        assert_eq!(max_diff, 0);
    }

    if let Some(x4_path) = x4plus_path {
        let mut x4_runner = still::Runner::with_preference(
            models::load(&x4_path, models::find("x4plus"))?,
            Preference::Cpu,
        );
        let mut x4_cap: Option<(VideoFrame, VideoFrame)> = None;
        let out_x4 = work.join("çıktı x4plus custom 120x80.mp4");
        let s_x4 = enhance_video_inspecting(
            &rt,
            &mut x4_runner,
            &src_mp4,
            &out_x4,
            &VideoEnhanceOptions {
                scale: 2,
                target_width: Some(120), // 48x32 -> 120x80 (preserves 3:2 aspect, both even)
                ..Default::default()
            },
            |_| {},
            |i, o| {
                if i.timestamp.index == 0 {
                    x4_cap = Some((i.clone(), o.clone()));
                }
            },
        )?;
        assert_eq!(s_x4.model_id, "x4plus");
        assert_eq!(s_x4.output_format, FrameFormat::rgb24(120, 80));
        assert_eq!(s_x4.metrics.sessions_initialized, 1);
        assert!(s_x4.metrics.session_reused);
        let (in0, out0) = x4_cap.unwrap();
        let mut x4_ref = still::Runner::with_preference(
            models::load(&x4_path, models::find("x4plus"))?,
            Preference::Cpu,
        );
        let img = image::RgbImage::from_raw(in0.format.width, in0.format.height, in0.data).unwrap();
        let (ref_out, _) = x4_ref.enhance_to(
            &animation::Input::Still(resoglide_core::Picture::ImageRgb8(img)),
            2,
            Denoise::Off,
            (Some(120), None),
            |_, _, _| {},
        )?;
        let animation::Input::Still(ref_pic) = ref_out else {
            unreachable!()
        };
        let (max_diff, mae) = pixel_diff_stats(&out0.data, ref_pic.to_rgb8().as_raw());
        eprintln!(
            "  [x4plus 2x -> custom 120x80 CPU] cold_ms={} warm_fps={:.2} max_diff={max_diff} mae={mae:.6}",
            s_x4.metrics.cold_init_ms,
            s_x4.metrics.warm_fps.unwrap_or(0.0)
        );
        assert_eq!(max_diff, 0);
    }

    // -------------------------------------------------------------------------
    // 3. Processor preferences (Automatic, GPU+CPU, CPU) benchmark on 160x160
    //    (crosses WINDOW=140 -> 4 tiles/frame x 6 frames = 24 tiles = fixed Core ML!)
    // -------------------------------------------------------------------------
    let bench_src = work.join("bench_160x160_6f.mp4");
    generate_cfr_fixture(&rt, &bench_src, Container::Mp4, 160, 160, 6, fps)?;

    for (label, pref) in [
        ("Automatic", Preference::Automatic),
        ("GPU + CPU", Preference::GpuWithCpu),
        ("CPU only", Preference::Cpu),
    ] {
        let mut bench_runner =
            still::Runner::with_preference(models::load(&anime_path, models::find("anime"))?, pref);
        let bench_out = work.join(format!("bench_out_{}.mp4", pref.as_str()));
        let mut sample_pair: Option<(VideoFrame, VideoFrame)> = None;
        let summary = enhance_video_inspecting(
            &rt,
            &mut bench_runner,
            &bench_src,
            &bench_out,
            &VideoEnhanceOptions {
                scale: 2,
                ..Default::default()
            },
            |_| {},
            |i, o| {
                if i.timestamp.index == 0 {
                    sample_pair = Some((i.clone(), o.clone()));
                }
            },
        )?;
        assert_eq!(summary.output_format, FrameFormat::rgb24(320, 320));
        assert_eq!(summary.encode.frames_encoded, 6);
        assert_eq!(summary.metrics.sessions_initialized, 1);
        assert!(summary.metrics.session_reused);

        // Compare frame 0 against still CPU reference to validate quality parity across providers.
        let (in0, out0) = sample_pair.unwrap();
        let img = image::RgbImage::from_raw(in0.format.width, in0.format.height, in0.data).unwrap();
        let (ref_out, _) = ref_runner.enhance_to(
            &animation::Input::Still(resoglide_core::Picture::ImageRgb8(img)),
            2,
            Denoise::Off,
            (None, None),
            |_, _, _| {},
        )?;
        let animation::Input::Still(ref_pic) = ref_out else {
            unreachable!()
        };
        let (max_diff, mae) = pixel_diff_stats(&out0.data, ref_pic.to_rgb8().as_raw());
        if pref == Preference::Cpu {
            assert_eq!(max_diff, 0);
        } else {
            assert!(
                mae < 2.0,
                "Accelerated provider {label} diverged unexpectedly from CPU still reference (mae={mae:.4})"
            );
        }

        eprintln!(
            "  [BENCH 160x160->320x320 6f anime 2x | {label}] provider='{}' cold_init_ms={} warm_ms={} warm_fps={:.2} total_ms={} overall_fps={:.2} ref_max_diff={} ref_mae={:.4} peak_rss_mib={:.1}",
            summary.provider,
            summary.metrics.cold_init_ms,
            summary.metrics.warm_inference_ms,
            summary.metrics.warm_fps.unwrap_or(0.0),
            summary.metrics.total_ms,
            summary.metrics.overall_fps.unwrap_or(0.0),
            max_diff,
            mae,
            peak_rss_mib().unwrap_or(0.0),
        );
    }

    // -------------------------------------------------------------------------
    // 4. Real audio-bearing MP4 preservation (stream copy), no-clobber
    //    protection, and real mid-video cancellation cleanup.
    // -------------------------------------------------------------------------
    let audio_mp4 = work.join("sesli video testi.mp4");
    let audio_status = std::process::Command::new(&rt.ffmpeg_path)
        .args(["-nostdin", "-hide_banner", "-v", "error", "-y", "-i"])
        .arg(&src_mp4)
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.4",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&audio_mp4)
        .status()?;
    if audio_status.success() && audio_mp4.is_file() {
        let audio_out = work.join("audio_preserved_out.mp4");
        let audio_summary = enhance_video(
            &rt,
            &mut cpu_runner,
            &audio_mp4,
            &audio_out,
            &VideoEnhanceOptions::default(),
            |_| {},
        )?;
        assert!(audio_out.is_file());
        assert!(audio_summary.timing.audio_plan.all_copied());
        let out_meta = audio_summary.encode.verified_metadata.as_ref().unwrap();
        assert_eq!(out_meta.audio_streams.len(), 1);
        assert_eq!(out_meta.audio_streams[0].codec_name, "aac");
    }

    // Existing file no-clobber protection.
    let existing = work.join("korunan hedef.mp4");
    std::fs::write(&existing, b"original-user-bytes")?;
    let clobber_res = enhance_video(
        &rt,
        &mut cpu_runner,
        &src_mp4,
        &existing,
        &VideoEnhanceOptions::default(),
        |_| {},
    );
    assert!(matches!(clobber_res, Err(VideoError::OutputExists(_))));
    assert_eq!(std::fs::read(&existing)?, b"original-user-bytes");

    // Real mid-video cancellation during AI inference cleans up temp files.
    let cancel_dir = work.join("gerçek iptal klasörü");
    std::fs::create_dir(&cancel_dir)?;
    let cancel_out = cancel_dir.join("iptal edilen.mp4");
    let cancel_res = enhance_video(
        &rt,
        &mut cpu_runner,
        &src_mp4,
        &cancel_out,
        &VideoEnhanceOptions {
            scale: 2,
            ..Default::default()
        },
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

    Ok(())
}
