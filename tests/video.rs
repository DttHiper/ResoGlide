use resoglide_core::{
    Result, animation, media, still,
    video::{
        self, Container, DecodeSummary, DiscoveryConfig, EncodeConfig, EncodeSummary,
        EncodingProfile, FfmpegFrameDecoder, FfmpegFrameEncoder, FrameFormat, FrameProcessor,
        FrameSink, FrameSource, FrameTimestamp, HwAccelKind, HwAccelStatus, Rational,
        StreamProgress, UnsupportedReason, VideoError, VideoFrame, VideoLimits,
        detect_container_signature, discover_runtime, inspect_video, parse_probe_json,
        run_streaming_pipeline, runtime, stream, validate_decodable, validate_input_file,
    },
};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

static TEST_CANCEL_LOCK: Mutex<()> = Mutex::new(());

/// Builds a deterministic 8-bit RGB24 frame whose pixels encode the frame index
/// so ordering and dimensions can be verified unambiguously.
fn deterministic_rgb24_frame(
    width: u32,
    height: u32,
    index: u64,
    ts: FrameTimestamp,
) -> VideoFrame {
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    let marker = ((index * 37 + 20) % 250) as u8;
    for y in 0..height {
        for x in 0..width {
            let r = marker.wrapping_add((x % 64) as u8);
            let g = ((y * 7 + index as u32 * 13) % 256) as u8;
            let b = ((x + y + index as u32 * 29) % 256) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    VideoFrame::new(FrameFormat::rgb24(width, height), ts, data).unwrap()
}

struct SyntheticSource {
    format: FrameFormat,
    frame_rate: Rational,
    time_base: Rational,
    timestamps: Vec<FrameTimestamp>,
    next_index: usize,
    in_flight: Arc<AtomicUsize>,
    max_in_flight: Arc<AtomicUsize>,
}

impl FrameSource for SyntheticSource {
    fn format(&self) -> FrameFormat {
        self.format
    }
    fn frame_rate(&self) -> Rational {
        self.frame_rate
    }
    fn time_base(&self) -> Rational {
        self.time_base
    }
    fn estimated_frames(&self) -> Option<u64> {
        Some(self.timestamps.len() as u64)
    }
    fn next_frame(&mut self) -> std::result::Result<Option<VideoFrame>, VideoError> {
        if self.next_index >= self.timestamps.len() {
            return Ok(None);
        }
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        let ts = self.timestamps[self.next_index];
        let frame = deterministic_rgb24_frame(
            self.format.width,
            self.format.height,
            self.next_index as u64,
            ts,
        );
        self.next_index += 1;
        Ok(Some(frame))
    }
    fn finish(self: Box<Self>) -> std::result::Result<DecodeSummary, VideoError> {
        Ok(DecodeSummary {
            decoder: "mock".into(),
            frames_decoded: self.next_index as u64,
            format: self.format,
            time_base: self.time_base,
            transport: video::StreamTransport::RawVideo,
        })
    }
}

struct VerifyingSink {
    format: FrameFormat,
    in_flight: Arc<AtomicUsize>,
    frames_seen: u64,
    first_pixels: Vec<[u8; 3]>,
    timestamps: Vec<FrameTimestamp>,
    cancel_after: Option<u64>,
}

impl FrameSink for VerifyingSink {
    fn format(&self) -> FrameFormat {
        self.format
    }
    fn write_frame(&mut self, frame: &VideoFrame) -> std::result::Result<(), VideoError> {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        if frame.format != self.format {
            return Err(VideoError::FrameContract("sink format mismatch".into()));
        }
        self.first_pixels
            .push([frame.data[0], frame.data[1], frame.data[2]]);
        self.timestamps.push(frame.timestamp);
        self.frames_seen += 1;
        if self.cancel_after == Some(self.frames_seen) {
            resoglide_core::cancel();
        }
        Ok(())
    }
    fn finish(self: Box<Self>) -> std::result::Result<EncodeSummary, VideoError> {
        Ok(EncodeSummary {
            encoder_fallback: false,
            output_path: PathBuf::from("memory://sink"),
            frames_encoded: self.frames_seen,
            output_bytes: self.frames_seen * (self.format.byte_len().unwrap() as u64),
            format: self.format,
            profile: EncodingProfile {
                container: Container::Webm,
                video_codec: "vp9".into(),
                encoder: "libvpx-vp9".into(),
                output_pix_fmt: "yuv420p".into(),
                extra_args: vec![],
                is_gpl_encoder: false,
            },
            transport: video::StreamTransport::RawVideo,
            timestamp_stats: video::TimestampStats::empty(Rational::new(1, 1000).unwrap()),
            timestamps: self.timestamps,
            verified_metadata: None,
            timeline_verification: None,
        })
    }
}

/// Simulates ResoGlide's future 2x Real-ESRGAN frame processor contract using
/// `VideoFrame::into_rgb_image` and `VideoFrame::from_rgb_image`.
struct DoubleNearestProcessor;

impl FrameProcessor for DoubleNearestProcessor {
    fn output_format(&self, input: FrameFormat) -> std::result::Result<FrameFormat, VideoError> {
        Ok(FrameFormat::rgb24(input.width * 2, input.height * 2))
    }

    fn process_frame(&mut self, frame: VideoFrame) -> std::result::Result<VideoFrame, VideoError> {
        let ts = frame.timestamp;
        let src = frame.into_rgb_image()?;
        let (w, h) = src.dimensions();
        let mut out = image::RgbImage::new(w * 2, h * 2);
        for y in 0..h {
            for x in 0..w {
                let px = *src.get_pixel(x, y);
                out.put_pixel(x * 2, y * 2, px);
                out.put_pixel(x * 2 + 1, y * 2, px);
                out.put_pixel(x * 2, y * 2 + 1, px);
                out.put_pixel(x * 2 + 1, y * 2 + 1, px);
            }
        }
        VideoFrame::from_rgb_image(out, ts)
    }
}

#[test]
fn missing_ffmpeg_does_not_affect_still_or_animation_processing() -> Result<()> {
    let _guard = TEST_CANCEL_LOCK.lock().unwrap();
    resoglide_core::reset();
    // 1. Confirm video runtime discovery reports RuntimeMissing cleanly when disabled.
    let cfg = DiscoveryConfig {
        ffmpeg_override: None,
        ffprobe_override: None,
        bundled_roots: vec![],
        search_system_paths: false,
        probe_timeout: Duration::from_secs(2),
    };
    assert!(matches!(
        discover_runtime(&cfg),
        Err(VideoError::RuntimeMissing(_))
    ));

    // 2. Existing still PNG save + open still works identically.
    let dir = tempfile::tempdir()?;
    let png_path = dir.path().join("still çay.png");
    media::fixture().save(&png_path)?;
    let opened = still::open(&png_path)?;
    assert_eq!((opened.width(), opened.height()), (32, 24));

    // 3. Existing GIF animation open still works identically.
    let gif_path = dir.path().join("anim boşluk.gif");
    {
        let mut file = std::fs::File::create(&gif_path)?;
        let mut enc = gif::Encoder::new(&mut file, 8, 8, &[20, 40, 60, 200, 120, 40])?;
        enc.set_repeat(gif::Repeat::Infinite)?;
        for color in [0u8, 1u8] {
            let frame = gif::Frame {
                width: 8,
                height: 8,
                delay: 5,
                buffer: std::borrow::Cow::Owned(vec![color; 64]),
                ..Default::default()
            };
            enc.write_frame(&frame)?;
        }
    }
    match animation::open(&gif_path)? {
        animation::Input::Animation(clip) => {
            assert_eq!((clip.w, clip.h), (8, 8));
            assert_eq!(clip.delays.len(), 2);
        }
        animation::Input::Still(_) => panic!("Expected animated GIF"),
    }
    Ok(())
}

#[test]
fn malformed_truncated_oversized_and_unicode_paths_are_validated() -> Result<()> {
    let _guard = TEST_CANCEL_LOCK.lock().unwrap();
    resoglide_core::reset();
    let dir = tempfile::tempdir()?;
    let nested = dir.path().join("klasör boşluk ğüşiöç");
    std::fs::create_dir(&nested)?;
    let limits = VideoLimits::default();

    // Empty file.
    let empty = nested.join("boş video.mp4");
    std::fs::write(&empty, [])?;
    assert!(matches!(
        validate_input_file(&empty, &limits),
        Err(VideoError::InvalidInput(_))
    ));

    // Truncated header.
    let truncated = nested.join("kırık dosya.mov");
    std::fs::write(&truncated, b"\x00\x00\x00\x18ftyp")?;
    assert!(matches!(
        validate_input_file(&truncated, &limits),
        Err(VideoError::InvalidInput(_))
    ));

    // PNG disguised as MP4.
    let fake_mp4 = nested.join("sahte video 日本語.mp4");
    media::fixture().save(&fake_mp4)?;
    assert!(matches!(
        validate_input_file(&fake_mp4, &limits),
        Err(VideoError::UnsupportedContainer(_))
    ));

    // Valid MP4 header exceeding custom file-size cap.
    let big_mp4 = nested.join("büyük dosya.mp4");
    let mut bytes = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2".to_vec();
    bytes.resize(256, 0);
    std::fs::write(&big_mp4, &bytes)?;
    let tight = VideoLimits {
        max_input_bytes: 64,
        ..VideoLimits::default()
    };
    assert!(matches!(
        validate_input_file(&big_mp4, &tight),
        Err(VideoError::LimitExceeded(_))
    ));
    assert_eq!(validate_input_file(&big_mp4, &limits)?.0, Container::Mp4);

    // A sparse file exercises 64-bit input lengths without writing gigabytes.
    #[cfg(unix)]
    {
        let size = (4_u64 << 30) + 1;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&big_mp4)?
            .set_len(size)?;
        assert_eq!(
            validate_input_file(&big_mp4, &limits)?,
            (Container::Mp4, size)
        );
    }

    // Directory path is rejected.
    assert!(matches!(
        validate_input_file(&nested, &limits),
        Err(VideoError::InvalidInput(_))
    ));

    // Valid MOV and WebM signatures with Unicode/space paths.
    let mov_path = nested.join("quicktime kayıt.mov");
    std::fs::write(&mov_path, b"\x00\x00\x00\x14ftypqt  \x20\x05\x03\x00")?;
    assert_eq!(validate_input_file(&mov_path, &limits)?.0, Container::Mov);

    let webm_path = nested.join("webm kayıt.webm");
    let mut webm_bytes = vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x82, 0x84];
    webm_bytes.extend_from_slice(b"webm\x42\x87\x81\x02");
    std::fs::write(&webm_path, &webm_bytes)?;
    assert_eq!(validate_input_file(&webm_path, &limits)?.0, Container::Webm);

    Ok(())
}

#[test]
fn streaming_pipeline_preserves_order_timestamps_backpressure_and_cancellation() -> Result<()> {
    let _guard = TEST_CANCEL_LOCK.lock().unwrap();
    resoglide_core::reset();
    let tb = Rational::new(1, 1000).unwrap();
    let fps = Rational::new(30, 1).unwrap();
    let timestamps = vec![
        FrameTimestamp::from_pts(0, Some(0), tb, Some(33)),
        FrameTimestamp::from_pts(1, Some(33), tb, Some(67)),
        FrameTimestamp::from_pts(2, Some(100), tb, Some(50)),
        FrameTimestamp::from_pts(3, Some(150), tb, Some(50)),
    ];

    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let source = Box::new(SyntheticSource {
        format: FrameFormat::rgb24(16, 12),
        frame_rate: fps,
        time_base: tb,
        timestamps: timestamps.clone(),
        next_index: 0,
        in_flight: Arc::clone(&in_flight),
        max_in_flight: Arc::clone(&max_in_flight),
    });
    let sink = Box::new(VerifyingSink {
        format: FrameFormat::rgb24(32, 24),
        in_flight: Arc::clone(&in_flight),
        frames_seen: 0,
        first_pixels: Vec::new(),
        timestamps: Vec::new(),
        cancel_after: None,
    });

    let mut progress_log: Vec<StreamProgress> = Vec::new();
    let mut processor = DoubleNearestProcessor;
    let summary = run_streaming_pipeline(source, &mut processor, sink, |p| progress_log.push(p))?;

    assert_eq!(summary.decode.frames_decoded, 4);
    assert_eq!(summary.encode.frames_encoded, 4);
    assert_eq!(summary.encode.format, FrameFormat::rgb24(32, 24));
    assert_eq!(summary.encode.timestamps, timestamps);
    // Strict O(1) bounded backpressure: never more than 1 frame in flight.
    assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
    assert_eq!(in_flight.load(Ordering::SeqCst), 0);
    assert_eq!(progress_log.len(), 4);
    assert_eq!(progress_log.last().unwrap().frames_processed, 4);
    assert_eq!(progress_log.last().unwrap().estimated_frames, Some(4));

    // Mid-stream cancellation stops after frame 2 without continuing.
    let cancel_source = Box::new(SyntheticSource {
        format: FrameFormat::rgb24(16, 12),
        frame_rate: fps,
        time_base: tb,
        timestamps,
        next_index: 0,
        in_flight: Arc::new(AtomicUsize::new(0)),
        max_in_flight: Arc::new(AtomicUsize::new(0)),
    });
    let cancel_sink = Box::new(VerifyingSink {
        format: FrameFormat::rgb24(32, 24),
        in_flight: Arc::new(AtomicUsize::new(0)),
        frames_seen: 0,
        first_pixels: Vec::new(),
        timestamps: Vec::new(),
        cancel_after: Some(2),
    });
    let mut seen_before_cancel = 0u64;
    let res = run_streaming_pipeline(cancel_source, &mut processor, cancel_sink, |p| {
        seen_before_cancel = p.frames_processed;
    });
    resoglide_core::reset();
    assert!(matches!(res, Err(VideoError::Cancelled)));
    assert_eq!(seen_before_cancel, 2);

    // Frame count resource limit stops streaming deterministically.
    let tight_limits = VideoLimits {
        max_frames: 2,
        ..VideoLimits::default()
    };
    let raw_bytes = vec![5u8; 4 * 2 * 3 * 3]; // 3 frames
    let mut limited_reader = stream::RawFrameReader::new(
        std::io::Cursor::new(raw_bytes),
        FrameFormat::rgb24(4, 2),
        fps,
        tb,
        vec![],
        &tight_limits,
    )?;
    assert!(limited_reader.next_frame()?.is_some());
    assert!(limited_reader.next_frame()?.is_some());
    assert!(matches!(
        limited_reader.next_frame(),
        Err(VideoError::LimitExceeded(_))
    ));

    Ok(())
}

#[test]
fn capability_matrix_distinguishes_containers_codecs_licenses_and_hw_hooks() {
    let decoders = "\
 ------
 V....D h264         H.264
 V....D vp9          VP9
 V....D h264_cuvid   NVDEC H.264
 V....D h264_qsv     QSV H.264
";
    let encoders = "\
 ------
 V....D libopenh264       OpenH264
 V....D libvpx-vp9        libvpx VP9
 V....D h264_nvenc        NVENC H.264
 V....D h264_amf          AMF H.264
 V....D h264_vaapi        VAAPI H.264
";
    let formats = "\
 --
 D  mov,mp4,m4a,3gp,3g2,mj2 QuickTime / MOV
  E mp4             MP4
 DE matroska,webm   Matroska / WebM
";
    let hwaccels = "Hardware acceleration methods:\ncuda\nvaapi\nqsv\n";

    let caps = runtime::parse_capabilities_tables(decoders, encoders, formats, hwaccels);
    assert!(caps.can_decode_video("h264"));
    assert!(caps.can_decode_video("vp9"));
    assert!(!caps.can_decode_video("av1"));

    // MP4 and WebM succeed with LGPL-compatible CPU encoders; MOV has no muxer
    // in this capability table and must fail without substituting MP4.
    let mp4 = caps.baseline_profile(Container::Mp4, true).unwrap();
    assert_eq!(mp4.encoder, "libopenh264");
    assert!(!mp4.is_gpl_encoder);

    let webm = caps.baseline_profile(Container::Webm, true).unwrap();
    assert_eq!(webm.encoder, "libvpx-vp9");

    assert!(matches!(
        caps.baseline_profile(Container::Mov, true),
        Err(VideoError::UnsupportedOutputFormat(_))
    ));

    // Hardware acceleration hooks are detected separately and remain unverified.
    let nv = caps
        .hardware_media
        .iter()
        .find(|h| h.kind == HwAccelKind::NvidiaNvdecNvenc)
        .unwrap();
    assert_eq!(nv.status, HwAccelStatus::DetectedUnverified);
    let vt = caps
        .hardware_media
        .iter()
        .find(|h| h.kind == HwAccelKind::VideoToolbox)
        .unwrap();
    assert_eq!(vt.status, HwAccelStatus::NotAvailable);

    // Missing decoder detection during metadata validation.
    let av1_json = br#"{
      "format": { "format_name": "matroska,webm", "duration": "1.0" },
      "streams": [{
        "index": 0, "codec_type": "video", "codec_name": "av1",
        "width": 320, "height": 180, "pix_fmt": "yuv420p",
        "time_base": "1/1000", "r_frame_rate": "30/1", "avg_frame_rate": "30/1",
        "disposition": { "default": 1 }
      }]
    }"#;
    let limits = VideoLimits::default();
    let meta = parse_probe_json(
        Path::new("clip.webm"),
        4096,
        Container::Webm,
        av1_json,
        &limits,
    )
    .unwrap();
    let err = validate_decodable(&meta, Some(&caps), &limits).unwrap_err();
    assert!(matches!(
        err,
        VideoError::UnsupportedInput {
            reason: UnsupportedReason::MissingDecoder,
            ..
        }
    ));
}

#[cfg(unix)]
#[test]
fn mock_ffmpeg_subprocess_exercises_pipes_unicode_noclobber_and_cleanup() -> Result<()> {
    use resoglide_core::video::{FrameRateMode, IdentityProcessor, RuntimeLicense};
    use std::os::unix::fs::PermissionsExt;

    let _guard = TEST_CANCEL_LOCK.lock().unwrap();
    resoglide_core::reset();
    let dir = tempfile::tempdir()?;
    let bin_dir = dir.path().join("mock-bin");
    std::fs::create_dir(&bin_dir)?;

    let mock_ffmpeg = bin_dir.join("ffmpeg");
    let mock_ffprobe = bin_dir.join("ffprobe");

    // Portable POSIX sh mock for ffprobe supporting -version, metadata JSON, and packet CSV.
    let ffprobe_script = r#"#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    -version)
      printf 'ffprobe version 7.1.1 Copyright (c) 2007-2025 the FFmpeg developers\n'
      printf 'configuration: --enable-shared --enable-libvpx --enable-libopenh264\n'
      exit 0
      ;;
    csv=p=0)
      printf '0,0,40\n40,40,40\n80,80,40\n'
      exit 0
      ;;
  esac
done
# Determine container hint from last argument path extension.
last=""
for arg in "$@"; do last="$arg"; done
case "$last" in
  *.webm)
    fmt="matroska,webm"; brand=""; codec="vp9"; audio_stream="" ;;
  *.mov)
    fmt="mov,mp4,m4a,3gp,3g2,mj2"; brand="qt  "; codec="h264"; audio_stream="" ;;
  *)
    fmt="mov,mp4,m4a,3gp,3g2,mj2"; brand="isom"; codec="h264"
    audio_stream=', {"index": 1, "codec_type": "audio", "codec_name": "opus", "channels": 2, "sample_rate": "48000", "disposition": {"default": 1}}' ;;
esac
cat <<EOF
{
  "format": {
    "format_name": "$fmt",
    "duration": "0.120000",
    "tags": { "major_brand": "$brand" }
  },
  "streams": [
    {
      "index": 0,
      "codec_type": "video",
      "codec_name": "$codec",
      "width": 4,
      "height": 2,
      "pix_fmt": "yuv420p",
      "time_base": "1/1000",
      "r_frame_rate": "25/1",
      "avg_frame_rate": "25/1",
      "nb_frames": "3",
      "duration": "0.120000",
      "field_order": "progressive",
      "color_space": "bt709",
      "disposition": { "default": 1, "attached_pic": 0 }
    }$audio_stream
  ]
}
EOF
"#;

    // Portable POSIX sh mock for ffmpeg supporting capability tables, raw decode
    // (3 frames of 4x2 rgb24 = 72 bytes) and raw encode (writes valid WebM/MP4
    // header + stdin payload, or exits non-zero when triggered by fail-pipe name).
    let ffmpeg_script = r#"#!/bin/sh
mode=""
out=""
for arg in "$@"; do
  case "$arg" in
    -version)
      printf 'ffmpeg version 7.1.1 Copyright (c) 2000-2025 the FFmpeg developers\n'
      printf 'configuration: --enable-shared --enable-libvpx --enable-libopenh264\n'
      exit 0 ;;
    -decoders)
      printf 'Decoders:\n ------\n V....D h264 H.264\n V....D vp9 VP9\n A....D opus Opus\n'
      exit 0 ;;
    -encoders)
      printf 'Encoders:\n ------\n V....D libopenh264 OpenH264\n V....D libvpx-vp9 libvpx VP9\n'
      exit 0 ;;
    -formats)
      printf 'File formats:\n --\n D  mov,mp4,m4a,3gp,3g2,mj2 QuickTime\n  E mp4 MP4\n  E mov QuickTime\n DE matroska,webm WebM\n'
      exit 0 ;;
    -hwaccels)
      printf 'Hardware acceleration methods:\nvideotoolbox\n'
      exit 0 ;;
    pipe:1) mode="decode" ;;
    pipe:0) mode="encode" ;;
  esac
  out="$arg"
done

if [ "$mode" = "decode" ]; then
  # Emit 3 deterministic 4x2 RGB24 frames (3 * 24 = 72 bytes).
  printf 'AAAAAAAAAAAAAAAAAAAAAAAA'
  printf 'BBBBBBBBBBBBBBBBBBBBBBBB'
  printf 'CCCCCCCCCCCCCCCCCCCCCCCC'
  exit 0
fi

if [ "$mode" = "encode" ]; then
  case "$out" in
    *fail-encode*)
      printf 'simulated encoder failure\n' >&2
      exit 1 ;;
  esac
  case "$out" in
    *.webm)
      printf '\032\105\337\243\237\102\202\204webm\102\207\201\002' > "$out" ;;
    *)
      printf '\000\000\000\030ftypisom\000\000\002\000' > "$out" ;;
  esac
  cat >> "$out"
  exit 0
fi

printf 'unexpected mock invocation\n' >&2
exit 2
"#;

    std::fs::write(&mock_ffprobe, ffprobe_script)?;
    std::fs::write(&mock_ffmpeg, ffmpeg_script)?;
    std::fs::set_permissions(&mock_ffprobe, std::fs::Permissions::from_mode(0o755))?;
    std::fs::set_permissions(&mock_ffmpeg, std::fs::Permissions::from_mode(0o755))?;

    let bundled = DiscoveryConfig {
        ffmpeg_override: None,
        ffprobe_override: None,
        bundled_roots: vec![bin_dir.clone()],
        search_system_paths: false,
        probe_timeout: Duration::from_secs(5),
    };
    let pair = discover_runtime(&bundled)?;
    assert_eq!(pair.origin, resoglide_core::video::RuntimeOrigin::Bundled);
    assert_eq!(pair.ffmpeg_path, mock_ffmpeg);
    assert_eq!(pair.ffprobe_path, mock_ffprobe);
    for flags in ["--enable-nonfree", "--enable-gpl"] {
        std::fs::write(
            &mock_ffprobe,
            ffprobe_script.replace("--enable-shared", flags),
        )?;
        assert!(matches!(
            discover_runtime(&bundled),
            Err(VideoError::IncompatibleRuntime(_))
        ));
    }
    std::fs::write(&mock_ffprobe, ffprobe_script.replace("7.1.1", "7.1.2"))?;
    assert!(matches!(
        discover_runtime(&bundled),
        Err(VideoError::IncompatibleRuntime(_))
    ));
    std::fs::write(&mock_ffprobe, ffprobe_script)?;

    let rt = discover_runtime(&DiscoveryConfig {
        ffmpeg_override: Some(mock_ffmpeg.into_os_string()),
        ffprobe_override: Some(mock_ffprobe.into_os_string()),
        bundled_roots: vec![],
        search_system_paths: false,
        probe_timeout: Duration::from_secs(5),
    })?;
    assert_eq!(rt.license, RuntimeLicense::Lgpl21OrLater);
    assert!(rt.license.is_lgpl_compatible());

    // Paths with spaces and Turkish/Unicode characters.
    let media_dir = dir.path().join("medya klasörü ğüşiöç");
    std::fs::create_dir(&media_dir)?;
    let input_path = media_dir.join("giriş video 日本語.mp4");
    std::fs::write(&input_path, b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00")?;
    let output_path = media_dir.join("çıktı video ğüşiöç.webm");

    let limits = VideoLimits::default();
    let meta = inspect_video(&rt, &input_path, &limits)?;
    assert_eq!(meta.container, Container::Mp4);
    assert_eq!(meta.primary_video.frame_rate_mode, FrameRateMode::Constant);
    assert_eq!(meta.audio_streams.len(), 1);

    let decoder = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &input_path,
        stream::DecodeConfig::default(),
    )?);
    let profile = rt.capabilities.baseline_profile(Container::Webm, true)?;
    let encoder = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: output_path.clone(),
            format: decoder.format(),
            frame_rate: decoder.frame_rate(),
            time_base: decoder.time_base(),
            profile: profile.clone(),
            accel_mode: video::MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    )?);

    let mut id = IdentityProcessor;
    let summary = run_streaming_pipeline(decoder, &mut id, encoder, |_| {})?;
    assert_eq!(summary.decode.frames_decoded, 3);
    assert_eq!(summary.encode.frames_encoded, 3);
    assert_eq!(summary.encode.timestamps.len(), 3);
    assert_eq!(summary.encode.timestamps[1].pts, Some(40));
    assert!(summary.encode.verified_metadata.is_some());
    assert!(output_path.is_file());
    // Ensure no leaked temporary files remain beside output.
    assert_eq!(std::fs::read_dir(&media_dir)?.count(), 2);

    // Existing file protection: refusing overwrite leaves original bytes untouched.
    let existing = media_dir.join("korunan dosya.webm");
    std::fs::write(&existing, b"keep-me")?;
    let overwrite_res = FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: existing.clone(),
            format: FrameFormat::rgb24(4, 2),
            frame_rate: Rational::new(25, 1).unwrap(),
            time_base: Rational::new(1, 1000).unwrap(),
            profile: profile.clone(),
            accel_mode: video::MediaAccelMode::CpuOnly,
            limits: limits.clone(),
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    );
    assert!(matches!(overwrite_res, Err(VideoError::OutputExists(_))));
    assert_eq!(std::fs::read(&existing)?, b"keep-me");

    // Failed subprocess cleans up temporary file automatically.
    let fail_dir = dir.path().join("fail-encode-dir");
    std::fs::create_dir(&fail_dir)?;
    let fail_out = fail_dir.join("out.webm");
    let mut bad_enc = FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: fail_out.clone(),
            format: FrameFormat::rgb24(4, 2),
            frame_rate: Rational::new(25, 1).unwrap(),
            time_base: Rational::new(1, 1000).unwrap(),
            profile,
            accel_mode: video::MediaAccelMode::CpuOnly,
            limits,
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    )?;
    let f0 = deterministic_rgb24_frame(
        4,
        2,
        0,
        FrameTimestamp::from_pts(0, Some(0), Rational::new(1, 1000).unwrap(), Some(40)),
    );
    let write_or_finish = bad_enc
        .write_frame(&f0)
        .and_then(|()| bad_enc.finish_encode().map(|_| ()));
    assert!(matches!(
        write_or_finish,
        Err(VideoError::BrokenPipe(_) | VideoError::ProcessFailed { .. })
    ));
    assert!(!fail_out.exists());
    assert_eq!(std::fs::read_dir(&fail_dir)?.count(), 0);

    // Odd dimensions rejected cleanly for yuv420p without leaving temp files.
    let odd_dir = dir.path().join("odd-dim-dir");
    std::fs::create_dir(&odd_dir)?;
    let odd_res = FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: odd_dir.join("odd.webm"),
            format: FrameFormat::rgb24(5, 3),
            frame_rate: Rational::new(25, 1).unwrap(),
            time_base: Rational::new(1, 1000).unwrap(),
            profile: rt.capabilities.baseline_profile(Container::Webm, true)?,
            accel_mode: video::MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    );
    assert!(matches!(odd_res, Err(VideoError::FrameContract(_))));
    assert_eq!(std::fs::read_dir(&odd_dir)?.count(), 0);

    // Mid-stream cancellation of real mock subprocesses cleans up temp files.
    let cancel_dir = dir.path().join("cancel-pipe-dir");
    std::fs::create_dir(&cancel_dir)?;
    let cancel_out = cancel_dir.join("cancelled.webm");
    let cancel_dec = Box::new(FfmpegFrameDecoder::open(
        &rt,
        &input_path,
        stream::DecodeConfig::default(),
    )?);
    let cancel_enc = Box::new(FfmpegFrameEncoder::open(
        &rt,
        EncodeConfig {
            output_path: cancel_out.clone(),
            format: cancel_dec.format(),
            frame_rate: cancel_dec.frame_rate(),
            time_base: cancel_dec.time_base(),
            profile: rt.capabilities.baseline_profile(Container::Webm, true)?,
            accel_mode: video::MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: true,
            audio_source_path: None,
            audio_plan: None,
            source_video_start_secs: None,
            transport: video::StreamTransport::Auto,
        },
    )?);
    let mut id_cancel = IdentityProcessor;
    let cancel_res = run_streaming_pipeline(cancel_dec, &mut id_cancel, cancel_enc, |p| {
        if p.frames_processed == 1 {
            resoglide_core::cancel();
        }
    });
    resoglide_core::reset();
    assert!(matches!(cancel_res, Err(VideoError::Cancelled)));
    assert!(!cancel_out.exists());
    assert_eq!(std::fs::read_dir(&cancel_dir)?.count(), 0);

    Ok(())
}

/// Real local FFmpeg decode/encode smoke test across MP4, MOV and WebM
/// (executes only when a trusted compatible FFmpeg 6.0+ installation is
/// available locally; skips cleanly without downloading binaries otherwise).
#[test]
fn real_ffmpeg_mp4_mov_webm_roundtrip_if_available() -> Result<()> {
    let _guard = TEST_CANCEL_LOCK.lock().unwrap();
    resoglide_core::reset();
    let rt = match discover_runtime(&DiscoveryConfig::default()) {
        Ok(rt) => rt,
        Err(VideoError::RuntimeMissing(reason)) => {
            eprintln!("SKIPPED real FFmpeg smoke test (no trusted local runtime): {reason}");
            return Ok(());
        }
        Err(other) => return Err(other.into()),
    };

    eprintln!(
        "Running real FFmpeg smoke test: {} ({}, {})",
        rt.ffmpeg_version, rt.origin, rt.license
    );

    let dir = tempfile::tempdir()?;
    let work = dir.path().join("gerçek test ğüşiöç");
    std::fs::create_dir(&work)?;

    let limits = VideoLimits::default();
    let fmt = FrameFormat::rgb24(32, 24);
    let fps = Rational::new(15, 1).unwrap();
    let tb = Rational::new(1, 15000).unwrap();

    let profiles = rt.capabilities.available_baseline_profiles(false);
    assert!(
        !profiles.is_empty(),
        "Installed FFmpeg has no baseline encoder for MP4, MOV or WebM"
    );

    for profile in profiles {
        let fixture_path = work.join(format!(
            "fixture boşluk {}.{}",
            profile.container.extension(),
            profile.container.extension()
        ));
        let mut encoder = FfmpegFrameEncoder::open(
            &rt,
            EncodeConfig {
                output_path: fixture_path.clone(),
                format: fmt,
                frame_rate: fps,
                time_base: tb,
                profile: profile.clone(),
                accel_mode: video::MediaAccelMode::CpuOnly,
                limits: limits.clone(),
                verify_output: true,
                audio_source_path: None,
                audio_plan: None,
                source_video_start_secs: None,
                transport: video::StreamTransport::Auto,
            },
        )?;

        for i in 0..6u64 {
            let ts = FrameTimestamp::from_pts(i, Some((i * 1000) as i64), tb, Some(1000));
            let frame = deterministic_rgb24_frame(fmt.width, fmt.height, i, ts);
            encoder.write_frame(&frame)?;
        }
        let encoded = encoder.finish_encode()?;
        assert_eq!(encoded.frames_encoded, 6);
        assert!(encoded.output_bytes > 0);
        assert_eq!(
            detect_container_signature(
                &std::fs::read(&fixture_path)?[..64.min(encoded.output_bytes as usize)],
                &fixture_path
            )?,
            profile.container
        );

        let probed = inspect_video(&rt, &fixture_path, &limits)?;
        assert_eq!(probed.container, profile.container);
        assert_eq!(
            (
                probed.primary_video.display_width,
                probed.primary_video.display_height
            ),
            (32, 24)
        );

        // Stream frames back via FfmpegFrameDecoder and verify ordering & timestamps.
        let mut decoder =
            FfmpegFrameDecoder::open(&rt, &fixture_path, stream::DecodeConfig::default())?;
        let mut decoded_count = 0u64;
        let mut last_pts: Option<i64> = None;
        while let Some(frame) = decoder.next_frame()? {
            assert_eq!(frame.format, fmt);
            assert_eq!(frame.timestamp.index, decoded_count);
            if let (Some(prev), Some(curr)) = (last_pts, frame.timestamp.pts) {
                assert!(curr >= prev, "Non-monotonic PTS on decoded frame");
            }
            if frame.timestamp.pts.is_some() {
                last_pts = frame.timestamp.pts;
            }
            decoded_count += 1;
        }
        let decode_summary = decoder.finish_decode()?;
        assert_eq!(decode_summary.frames_decoded, 6);
        assert_eq!(decoded_count, 6);
        eprintln!(
            "  PASS {} (encoder={}, codec={}, bytes={}, decoded={}/6, {}x{})",
            profile.container,
            profile.encoder,
            probed.primary_video.codec_name,
            encoded.output_bytes,
            decoded_count,
            probed.primary_video.display_width,
            probed.primary_video.display_height
        );
    }

    if rt.capabilities.can_encode_video("libx265")
        && rt.capabilities.supports_demuxer(Container::Mkv)
    {
        let path = work.join("örnek.MKV");
        let status = std::process::Command::new(&rt.ffmpeg_path)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=64x48:r=24",
                "-frames:v",
                "6",
                "-c:v",
                "libx265",
                "-x265-params",
                "log-level=error:pools=1",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .status()?;
        assert!(status.success());
        let meta = inspect_video(&rt, &path, &limits)?;
        assert_eq!(meta.container, Container::Mkv);
        assert_eq!(meta.primary_video.codec_name, "hevc");
        assert!(!rt.capabilities.supports_muxer(meta.container));
        let mut decoder = FfmpegFrameDecoder::open(&rt, &path, stream::DecodeConfig::default())?;
        while decoder.next_frame()?.is_some() {}
        assert_eq!(decoder.finish_decode()?.frames_decoded, 6);
        eprintln!("  PASS MKV input (HEVC, decoded=6/6)");
        if rt.capabilities.can_encode_video("libx264") {
            // Model an episode longer than the in-memory packet window.
            let workspace = video::VideoWorkspace::open_or_create(work.join("jobs"))?;
            let mut options = video::VideoEnhanceOptions::default();
            options.limits.max_buffered_timestamps = 3;
            let result = video::run_checkpointed_pipeline(
                &rt,
                &workspace,
                &path,
                &work.join("interpolated.mp4"),
                &mut video::IdentityProcessor,
                &options,
                &video::RecoveryOptions {
                    interpolation: Some(video::FrameRateEnhancement::Target(
                        Rational::new(48, 1).unwrap(),
                    )),
                    ..Default::default()
                },
                |_| {},
            )?;
            assert_eq!(result.encode.frames_encoded, 12);
            eprintln!("  PASS MKV input to MP4 (24 → 48 FPS)");
        }
    } else {
        eprintln!("  SKIP MKV input (requires libx265 and Matroska)");
    }

    // Corrupted truncated MP4 must fail real ffprobe inspection cleanly.
    let corrupt = work.join("bozuk.mp4");
    std::fs::write(
        &corrupt,
        b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00CORRUPT_PAYLOAD",
    )?;
    assert!(inspect_video(&rt, &corrupt, &limits).is_err());

    Ok(())
}
