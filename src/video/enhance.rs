//! Streaming inference with bounded RGB buffers. RealBasicVSR consumes
//! overlapping triplets and emits one centre frame at its original timestamp.
//! The desktop uses the checkpointed path for all video exports.

use crate::{
    Denoise, resolution, still,
    video::{
        AudioCodecPolicy, AudioMuxPlan, Container, FrameFormat, FrameTimestamp, Rational,
        StreamTransport, TimelineVerification, TimestampStats, UnsupportedReason, VideoError,
        VideoFrame, VideoLimits, check_cancelled, plan_audio_mux,
        probe::{
            AudioStreamInfo, FrameRateMode, PacketTiming, VideoMetadata, inspect_video,
            probe_packet_timestamps_bounded,
        },
        runtime::{EncodingProfile, FfmpegRuntime, MediaAccelMode},
        stream::{
            DecodeConfig, DecodeSummary, EncodeConfig, EncodeSummary, FfmpegFrameDecoder,
            FfmpegFrameEncoder, FrameProcessor, FrameSink, FrameSource,
        },
    },
};
use std::{
    cell::RefCell,
    path::Path,
    time::{Duration, Instant},
};

/// Processing stage emitted in [`VideoProgress`] callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoStage {
    Inspecting,
    Recovering,
    InitializingModel,
    Enhancing,
    Checkpointing,
    FallbackRetry,
    Assembling,
    Finalizing,
    Completed,
    Interrupted,
    Cancelled,
    Failed,
}

impl std::fmt::Display for VideoStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inspecting => f.write_str("inspecting"),
            Self::Recovering => f.write_str("recovering"),
            Self::InitializingModel => f.write_str("initializing_model"),
            Self::Enhancing => f.write_str("enhancing"),
            Self::Checkpointing => f.write_str("checkpointing"),
            Self::FallbackRetry => f.write_str("fallback_retry"),
            Self::Assembling => f.write_str("assembling"),
            Self::Finalizing => f.write_str("finalizing"),
            Self::Completed => f.write_str("completed"),
            Self::Interrupted => f.write_str("interrupted"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Failed => f.write_str("failed"),
        }
    }
}

/// Frame-level, segment-level and stage-level progress update for streaming AI
/// video enhancement and checkpointed long-video recovery.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoProgress {
    pub stage: VideoStage,
    /// Total completed frames across recovered and newly processed segments.
    pub completed_frames: u64,
    /// Reliable total frame count when known from packet timing or exact stream metadata.
    /// `None` when uncertain so callers do not display misleading percentages.
    pub total_frames: Option<u64>,
    /// Frames reused from verified checkpoints without reprocessing.
    pub recovered_frames: u64,
    /// Number of completed and verified checkpoint segments (`0` for non-checkpointed runs).
    pub completed_segments: u32,
    /// Reliable total segment count when `total_frames` is known (`None` when uncertain).
    pub total_segments: Option<u32>,
    /// Number of verified segments recovered before resuming processing.
    pub recovered_segments: u32,
    pub frame_tiles_done: u32,
    pub frame_tiles_total: u32,
    /// Measured steady-state processing throughput in frames per second,
    /// excluding model initialization, pauses and checkpoint recovery overhead.
    pub processing_fps: Option<f64>,
    /// Estimated remaining time in seconds when both throughput and reliable frame count exist.
    pub eta_secs: Option<f64>,
    /// Normalized progress in `[0.0, 1.0]`, populated ONLY when `total_frames` is reliable.
    pub progress_fraction: Option<f64>,
    pub provider: String,
    pub last_timestamp: Option<FrameTimestamp>,
    pub job_id: Option<String>,
    /// `true` when an interruption or resource error preserved verified checkpoints for resume.
    pub recoverable: bool,
    pub message: Option<String>,
}

impl VideoProgress {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn simple(
        stage: VideoStage,
        completed_frames: u64,
        total_frames: Option<u64>,
        frame_tiles_done: u32,
        frame_tiles_total: u32,
        processing_fps: Option<f64>,
        eta_secs: Option<f64>,
        provider: String,
        last_timestamp: Option<FrameTimestamp>,
    ) -> Self {
        let progress_fraction = total_frames
            .filter(|&t| t > 0)
            .map(|t| (completed_frames as f64 / t as f64).clamp(0.0, 1.0));
        Self {
            stage,
            completed_frames,
            total_frames,
            recovered_frames: 0,
            completed_segments: 0,
            total_segments: None,
            recovered_segments: 0,
            frame_tiles_done,
            frame_tiles_total,
            processing_fps,
            eta_secs,
            progress_fraction,
            provider,
            last_timestamp,
            job_id: None,
            recoverable: false,
            message: None,
        }
    }
}

/// Options controlling streaming AI video enhancement.
#[derive(Debug, Clone)]
pub struct VideoEnhanceOptions {
    /// Target model scale factor (`2` or `4`, must not exceed the selected model's native scale).
    pub scale: u32,
    /// Optional custom output width. Providing one axis preserves the source aspect ratio.
    pub target_width: Option<u32>,
    /// Optional custom output height. Providing one axis preserves the source aspect ratio.
    pub target_height: Option<u32>,
    /// Explicit opt-in required when both `target_width` and `target_height` change aspect ratio.
    /// Defaults to `false` so ResoGlide never silently stretches video frames.
    pub allow_stretch: bool,
    /// Optional pre-inference edge-aware source noise reduction.
    pub denoise: Denoise,
    /// Explicit target container; when `None`, inferred strictly from `output_path` extension.
    pub container: Option<Container>,
    /// Optional explicit encoding profile; otherwise selected from verified installed CPU encoders.
    pub encoding_profile: Option<EncodingProfile>,
    /// When `true`, restricts automatic encoder selection to LGPL-compatible CPU encoders.
    pub prefer_lgpl: bool,
    /// Hardware-assisted media codec policy (defaults to verified `CpuOnly`).
    pub accel_mode: MediaAccelMode,
    /// Explicit memory, pixel, duration, frame-count and subprocess timeout limits.
    pub limits: VideoLimits,
    /// When `true`, re-probes the temporary output file with `ffprobe` before atomic publish.
    pub verify_output: bool,
    /// Audio preservation policy (`PreserveOrTranscode` by default; never silently drops audio).
    pub audio_policy: AudioCodecPolicy,
    /// Streaming transport preference (`Auto` prefers exact rational NUT when available).
    pub transport: StreamTransport,
}

impl Default for VideoEnhanceOptions {
    fn default() -> Self {
        Self {
            scale: 2,
            target_width: None,
            target_height: None,
            allow_stretch: false,
            denoise: Denoise::Off,
            container: None,
            encoding_profile: None,
            prefer_lgpl: false,
            accel_mode: MediaAccelMode::CpuOnly,
            limits: VideoLimits::default(),
            verify_output: true,
            audio_policy: AudioCodecPolicy::PreserveOrTranscode,
            transport: StreamTransport::Auto,
        }
    }
}

/// Timing, synchronization and audio preservation metadata captured across
/// source inspection, streaming processing and pre-publication verification.
#[derive(Debug, Clone, PartialEq)]
pub struct TimingMetadata {
    pub source_time_base: Rational,
    pub output_time_base: Option<Rational>,
    pub source_r_frame_rate: Rational,
    pub source_avg_frame_rate: Rational,
    pub effective_frame_rate: Rational,
    pub frame_rate_mode: FrameRateMode,
    pub transport: StreamTransport,
    pub source_start_time_secs: Option<f64>,
    pub output_start_time_secs: Option<f64>,
    pub source_duration_secs: Option<f64>,
    pub output_duration_secs: Option<f64>,
    pub output_frame_rate: Option<Rational>,
    /// Bounded sample of per-frame timestamps (capped at `VideoLimits::max_buffered_timestamps`).
    pub frame_timestamps: Vec<FrameTimestamp>,
    /// Exact O(1)-memory running statistics across all processed frames.
    pub timestamp_stats: TimestampStats,
    pub source_audio_streams: Vec<AudioStreamInfo>,
    pub audio_plan: AudioMuxPlan,
    pub timeline_verification: Option<TimelineVerification>,
}

/// Measured timing and session-reuse telemetry for a completed enhancement run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoEnhanceMetrics {
    pub cold_init_ms: u64,
    pub warm_inference_ms: u64,
    pub total_ms: u64,
    pub warm_fps: Option<f64>,
    pub overall_fps: Option<f64>,
    pub sessions_initialized: u64,
    pub session_reused: bool,
    pub fallback_count: u32,
}

/// End-to-end result of a verified streaming AI video enhancement job.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoEnhanceSummary {
    pub input_metadata: VideoMetadata,
    pub decode: DecodeSummary,
    pub encode: EncodeSummary,
    pub timing: TimingMetadata,
    pub metrics: VideoEnhanceMetrics,
    pub model_id: String,
    pub scale: u32,
    pub output_format: FrameFormat,
    pub provider: String,
    pub denoise: Denoise,
}

/// Validates that an inspected video has valid rational timing metadata and
/// monotonic timestamps without malformed gaps or missing PTS. Audio streams
/// and VFR timelines are supported in M4.3 when compatible encoders and
/// timestamp-preserving transport are available.
pub fn validate_enhanceable_video(
    metadata: &VideoMetadata,
    packet_timing: Option<&PacketTiming>,
) -> Result<Rational, VideoError> {
    let video = &metadata.primary_video;
    if !video.time_base.is_valid() {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::MalformedTiming,
            detail: format!(
                "Video stream #{} has invalid rational time_base {}",
                video.index, video.time_base
            ),
        });
    }

    if let Some(pkt) = packet_timing {
        if pkt.has_missing_pts {
            return Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::MalformedTiming,
                detail:
                    "Video stream contains packets with missing presentation and decode timestamps"
                        .into(),
            });
        }
        if pkt.has_non_monotonic_pts {
            return Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::MalformedTiming,
                detail: "Video stream contains duplicate or non-monotonic presentation timestamps"
                    .into(),
            });
        }
    }

    let is_vfr = video.frame_rate_mode == FrameRateMode::Variable
        || packet_timing.is_some_and(|p| p.frame_rate_mode == FrameRateMode::Variable);

    if let Some(effective_fps) = video.effective_frame_rate() {
        let packet_mode = packet_timing.map(|p| p.frame_rate_mode);
        if !is_vfr
            && video.frame_rate_mode == FrameRateMode::Unknown
            && packet_mode != Some(FrameRateMode::Constant)
            && packet_mode != Some(FrameRateMode::Variable)
            && packet_timing.is_none_or(|p| p.total_packets_seen == 0)
        {
            return Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::UnknownFrameRate,
                detail: format!(
                    "Could not establish frame timing (stream mode={:?}, packet mode={:?})",
                    video.frame_rate_mode, packet_mode
                ),
            });
        }
        return Ok(effective_fps);
    }

    // VFR or container-only streams may omit avg/r_frame_rate while carrying
    // valid packet PTS deltas; derive a nominal rational rate for metadata only.
    if let Some(pkt) = packet_timing
        && let Some(delta) = pkt.min_delta_ticks.filter(|&d| d > 0)
    {
        let num = video.time_base.den;
        let den = video.time_base.num.saturating_mul(delta as u64);
        if let Some(derived) = Rational::new(num, den)
            && derived.is_valid()
        {
            return Ok(derived.reduce());
        }
    }

    Err(VideoError::UnsupportedInput {
        reason: UnsupportedReason::UnknownFrameRate,
        detail: format!(
            "Stream lacks a positive frame rate and valid packet timestamps (r_frame_rate={}, avg_frame_rate={})",
            video.r_frame_rate, video.avg_frame_rate
        ),
    })
}

pub(crate) fn resolve_stream_transport(
    requested: StreamTransport,
    is_vfr: bool,
    has_nonzero_start: bool,
    supports_nut: bool,
) -> Result<StreamTransport, VideoError> {
    match requested {
        StreamTransport::RawVideo => {
            if is_vfr {
                return Err(VideoError::UnsupportedInput {
                    reason: UnsupportedReason::VariableFrameRate,
                    detail: "RawVideo pipe transport cannot preserve variable frame rate (VFR) timestamps; use Auto or Nut transport".into(),
                });
            }
            Ok(StreamTransport::RawVideo)
        }
        StreamTransport::Nut => {
            if !supports_nut {
                return Err(VideoError::UnsupportedOutputFormat(
                    "Requested NUT timestamp-preserving transport is not supported by installed FFmpeg".into(),
                ));
            }
            Ok(StreamTransport::Nut)
        }
        StreamTransport::Auto => {
            if supports_nut {
                Ok(StreamTransport::Nut)
            } else if is_vfr {
                Err(VideoError::UnsupportedInput {
                    reason: UnsupportedReason::VariableFrameRate,
                    detail: "Variable frame rate (VFR) video requires FFmpeg NUT muxer/demuxer support to preserve timestamps without converting to CFR".into(),
                })
            } else if has_nonzero_start {
                Err(VideoError::UnsupportedInput {
                    reason: UnsupportedReason::MalformedTiming,
                    detail: "Nonzero starting video timestamps require FFmpeg NUT muxer/demuxer support to preserve A/V synchronization".into(),
                })
            } else {
                Ok(StreamTransport::RawVideo)
            }
        }
    }
}

/// Validates and resolves `(intermediate_scaled_format, final_output_format)`
/// against model capabilities, aspect-ratio policy, resource limits and encoder
/// dimension requirements without silently stretching, cropping or altering dimensions.
pub fn resolve_video_output_format(
    input: FrameFormat,
    model_scale: u32,
    options: &VideoEnhanceOptions,
    profile: &EncodingProfile,
) -> Result<(FrameFormat, FrameFormat), VideoError> {
    input.validate(&options.limits)?;

    if !matches!(options.scale, 2 | 4) {
        return Err(VideoError::InvalidResolution(format!(
            "Unsupported scale factor {}x; choose 2x or 4x",
            options.scale
        )));
    }
    if options.scale > model_scale {
        return Err(VideoError::InvalidResolution(format!(
            "Selected model supports up to {}x, cannot run {}x",
            model_scale, options.scale
        )));
    }

    if let (Some(tw), Some(th)) = (options.target_width, options.target_height) {
        if tw == 0 || th == 0 {
            return Err(VideoError::InvalidResolution(
                "Target width and height must be positive".into(),
            ));
        }
        if !options.allow_stretch {
            let expected_h = ((u64::from(tw) * u64::from(input.height)
                + u64::from(input.width) / 2)
                / u64::from(input.width))
            .max(1);
            let expected_w = ((u64::from(th) * u64::from(input.width)
                + u64::from(input.height) / 2)
                / u64::from(input.height))
            .max(1);
            if u64::from(th) != expected_h && u64::from(tw) != expected_w {
                return Err(VideoError::InvalidResolution(format!(
                    "Requested {}x{} changes source aspect ratio ({}x{}); specify one axis or enable allow_stretch explicitly",
                    tw, th, input.width, input.height
                )));
            }
        }
    }

    let (out_w, out_h) = resolution::resolve(
        (input.width, input.height),
        options.scale,
        options.target_width,
        options.target_height,
    )
    .map_err(|e| {
        VideoError::InvalidResolution(format!(
            "Invalid output dimensions for {}x{} at {}x (target {:?}x{:?}): {e}",
            input.width, input.height, options.scale, options.target_width, options.target_height
        ))
    })?;

    let scaled_w = input.width.checked_mul(options.scale).ok_or_else(|| {
        VideoError::LimitExceeded("Intermediate upscaled width overflowed u32".into())
    })?;
    let scaled_h = input.height.checked_mul(options.scale).ok_or_else(|| {
        VideoError::LimitExceeded("Intermediate upscaled height overflowed u32".into())
    })?;

    let scaled_format = FrameFormat::rgb24(scaled_w, scaled_h);
    scaled_format.validate(&options.limits)?;

    let final_format = FrameFormat::rgb24(out_w, out_h);
    final_format.validate(&options.limits)?;

    if profile.output_pix_fmt == "yuv420p"
        && (!final_format.width.is_multiple_of(2) || !final_format.height.is_multiple_of(2))
    {
        return Err(VideoError::InvalidResolution(format!(
            "Encoder '{}' ({}) requires even output dimensions; resolved {}x{} (will not silently crop or resize; choose an even target such as {}x{})",
            profile.encoder,
            profile.output_pix_fmt,
            final_format.width,
            final_format.height,
            final_format.width.next_multiple_of(2),
            final_format.height.next_multiple_of(2),
        )));
    }

    Ok((scaled_format, final_format))
}

/// Resolves and verifies the output [`EncodingProfile`] against actually
/// installed FFmpeg muxer and encoder capabilities.
pub fn resolve_encoding_profile(
    runtime: &FfmpegRuntime,
    output_path: &Path,
    options: &VideoEnhanceOptions,
) -> Result<EncodingProfile, VideoError> {
    if let Some(profile) = &options.encoding_profile {
        if let Some(container) = options.container
            && container != profile.container
        {
            return Err(VideoError::UnsupportedOutputFormat(format!(
                "Requested container {} conflicts with explicit profile container {}",
                container.label(),
                profile.container.label()
            )));
        }
        if !runtime.capabilities.supports_muxer(profile.container) {
            return Err(VideoError::UnsupportedOutputFormat(format!(
                "Installed FFmpeg does not support the {} muxer",
                profile.container.label()
            )));
        }
        if !runtime.capabilities.can_encode_video(&profile.encoder) {
            return Err(VideoError::UnsupportedOutputFormat(format!(
                "Requested video encoder '{}' is not available in installed FFmpeg",
                profile.encoder
            )));
        }
        return Ok(profile.clone());
    }

    let container = match options.container {
        Some(c) => c,
        None => output_path
            .extension()
            .and_then(|e| e.to_str())
            .and_then(Container::from_extension)
            .ok_or_else(|| {
                VideoError::UnsupportedOutputFormat(format!(
                    "Cannot infer supported output container (MP4, MOV or WebM) from '{}'",
                    output_path.display()
                ))
            })?,
    };
    runtime
        .capabilities
        .baseline_profile(container, options.prefer_lgpl)
}

/// A single-frame source can use the same loop without decoding ahead.
/// Temporal inference retains one previous frame and one lookahead frame.
pub(super) struct FrameWindow {
    temporal: bool,
    previous: Option<Vec<u8>>,
    pending: Option<VideoFrame>,
    reuse: Vec<u8>,
    ended: bool,
    last_static: bool,
}

impl FrameWindow {
    pub(super) fn new(processor: &UpscaleProcessor<'_>, boundary: Option<VideoFrame>) -> Self {
        let temporal = processor.engine.temporal;
        Self {
            temporal,
            previous: boundary.filter(|_| temporal).map(|f| f.data),
            pending: None,
            reuse: Vec::new(),
            ended: false,
            last_static: false,
        }
    }

    pub(super) fn read(
        &mut self,
        source: &mut dyn FrameSource,
    ) -> Result<Option<VideoFrame>, VideoError> {
        if self.ended {
            return Ok(None);
        }
        let current = match self.pending.take() {
            Some(frame) => Some(frame),
            None => source.next_frame_into(&mut self.reuse)?,
        };
        if self.temporal && current.is_some() {
            self.pending = source.next_frame_into(&mut self.reuse)?;
            self.ended = self.pending.is_none();
        }
        Ok(current)
    }

    // Two overlapping static windows have identical model inputs. Compare
    // original bytes before scene-cut substitution, never just the centre.
    fn repeated(&mut self, rgb: &[u8]) -> bool {
        let still = self.temporal
            && self.previous.as_deref().is_none_or(|left| left == rgb)
            && self.pending.as_ref().is_none_or(|right| right.data == rgb);
        std::mem::replace(&mut self.last_static, still) && still
    }

    pub(super) fn process(
        &mut self,
        processor: &mut UpscaleProcessor<'_>,
        frame: &VideoFrame,
        report: &mut dyn FnMut(u32, u32, &str),
    ) -> Result<(VideoFrame, bool), VideoError> {
        check_cancelled()?;
        if self.repeated(&frame.data) {
            // The encoder borrows RGB and returns its allocation unmodified.
            let output = if processor.output_format == processor.scaled_format {
                &mut processor.upscaled_buf
            } else {
                &mut processor.resized_buf
            };
            if !output.is_empty() {
                let tiles = crate::tile_count(frame.format.width, frame.format.height);
                report(tiles, tiles, processor.engine.provider());
                check_cancelled()?;
                return VideoFrame::new(
                    processor.output_format,
                    frame.timestamp,
                    std::mem::take(output),
                )
                .map(|f| (f, true));
            }
        }
        let rgb = frame.data.as_slice();
        let neighbours = self.temporal.then(|| {
            [
                self.previous.as_deref(),
                self.pending.as_ref().map(|f| f.data.as_slice()),
            ]
            .map(|other| {
                other
                    .filter(|bytes| !super::rife::is_scene_cut_or_identical(rgb, bytes))
                    .unwrap_or(rgb)
            })
        });
        processor
            .process_window(frame, neighbours, report)
            .map(|f| (f, false))
    }

    pub(super) fn recycle(&mut self, data: Vec<u8>) {
        self.reuse = if self.temporal {
            self.previous.replace(data).unwrap_or_default()
        } else {
            data
        };
    }
}

pub(crate) struct UpscaleProcessor<'a> {
    engine: &'a mut still::Engine,
    scale: u32,
    denoise: Denoise,
    scaled_format: FrameFormat,
    output_format: FrameFormat,
    upscaled_buf: Vec<u8>,
    resized_buf: Vec<u8>,
    last_inference_error: Option<Box<dyn std::error::Error>>,
}

impl<'a> UpscaleProcessor<'a> {
    pub(crate) fn new(
        engine: &'a mut still::Engine,
        scale: u32,
        denoise: Denoise,
        scaled_format: FrameFormat,
        output_format: FrameFormat,
    ) -> Self {
        Self {
            engine,
            scale,
            denoise,
            scaled_format,
            output_format,
            upscaled_buf: Vec::new(),
            resized_buf: Vec::new(),
            last_inference_error: None,
        }
    }

    pub(crate) fn reclaim_output_buffer(&mut self, buf: Vec<u8>) {
        if self.output_format == self.scaled_format {
            self.upscaled_buf = buf;
        } else {
            self.resized_buf = buf;
        }
    }

    pub(crate) fn take_inference_error(&mut self) -> Option<Box<dyn std::error::Error>> {
        self.last_inference_error.take()
    }

    pub(crate) fn process_frame_ref(
        &mut self,
        frame: &VideoFrame,
        on_tile: &mut dyn FnMut(u32, u32, &str),
    ) -> Result<VideoFrame, VideoError> {
        let neighbours = self.engine.temporal.then_some([frame.data.as_slice(); 2]);
        self.process_window(frame, neighbours, on_tile)
    }

    fn process_window(
        &mut self,
        frame: &VideoFrame,
        neighbours: Option<[&[u8]; 2]>,
        on_tile: &mut dyn FnMut(u32, u32, &str),
    ) -> Result<VideoFrame, VideoError> {
        check_cancelled()?;
        if neighbours.is_some_and(|pair| pair.iter().any(|rgb| rgb.len() != frame.data.len())) {
            return Err(VideoError::FrameContract("Invalid temporal context".into()));
        }
        let ts = frame.timestamp;
        let in_dims = (frame.format.width, frame.format.height);

        let scaled_dims = match self.engine.frame_rgb_into(
            neighbours,
            &frame.data,
            in_dims,
            self.scale,
            self.denoise,
            &mut self.upscaled_buf,
            on_tile,
        ) {
            Ok(dims) => dims,
            Err(err) => {
                if crate::is_cancelled() || err.to_string() == "Cancelled" {
                    return Err(VideoError::Cancelled);
                }
                let msg = err.to_string();
                self.last_inference_error = Some(err);
                return Err(VideoError::Inference(msg));
            }
        };

        if scaled_dims != (self.scaled_format.width, self.scaled_format.height) {
            return Err(VideoError::FrameContract(format!(
                "Video model produced {}x{}, expected {}x{}",
                scaled_dims.0, scaled_dims.1, self.scaled_format.width, self.scaled_format.height
            )));
        }

        if self.output_format == self.scaled_format {
            let data = std::mem::take(&mut self.upscaled_buf);
            VideoFrame::new(self.output_format, ts, data)
        } else {
            let src_raw = std::mem::take(&mut self.upscaled_buf);
            let src_img = image::RgbImage::from_raw(scaled_dims.0, scaled_dims.1, src_raw)
                .ok_or_else(|| {
                    VideoError::FrameContract("Invalid upscaled RGB frame buffer".into())
                })?;
            let resize_res = resolution::sample_rgb_into(
                &src_img,
                (self.output_format.width, self.output_format.height),
                &mut self.resized_buf,
            );
            // Restore upscaled_buf capacity for the next frame.
            self.upscaled_buf = src_img.into_raw();
            if let Err(err) = resize_res {
                if crate::is_cancelled() || err.to_string() == "Cancelled" {
                    return Err(VideoError::Cancelled);
                }
                return Err(VideoError::InvalidResolution(err.to_string()));
            }
            let data = std::mem::take(&mut self.resized_buf);
            VideoFrame::new(self.output_format, ts, data)
        }
    }
}

impl FrameProcessor for UpscaleProcessor<'_> {
    fn output_format(&self, input: FrameFormat) -> Result<FrameFormat, VideoError> {
        let expected_w = input
            .width
            .checked_mul(self.scale)
            .ok_or_else(|| VideoError::LimitExceeded("Upscaled width overflowed u32".into()))?;
        let expected_h = input
            .height
            .checked_mul(self.scale)
            .ok_or_else(|| VideoError::LimitExceeded("Upscaled height overflowed u32".into()))?;
        if (expected_w, expected_h) != (self.scaled_format.width, self.scaled_format.height) {
            return Err(VideoError::FrameContract(format!(
                "Processor configured for {}x{} scaled frames, got input {}x{} at {}x",
                self.scaled_format.width,
                self.scaled_format.height,
                input.width,
                input.height,
                self.scale
            )));
        }
        Ok(self.output_format)
    }

    fn process_frame(&mut self, frame: VideoFrame) -> Result<VideoFrame, VideoError> {
        self.process_frame_ref(&frame, &mut |_, _, _| {})
    }
}

struct AttemptOutcome {
    decode: DecodeSummary,
    encode: EncodeSummary,
    warm_inference: Duration,
}

/// Enhances a silent constant-frame-rate video using ResoGlide's shared
/// [`still::Runner`], streaming through
/// [`FfmpegFrameDecoder`] and [`FfmpegFrameEncoder`].
pub fn enhance_video<F>(
    runtime: &FfmpegRuntime,
    runner: &mut still::Runner,
    input_path: &Path,
    output_path: &Path,
    options: &VideoEnhanceOptions,
    on_progress: F,
) -> Result<VideoEnhanceSummary, VideoError>
where
    F: FnMut(VideoProgress),
{
    enhance_video_inspecting(
        runtime,
        runner,
        input_path,
        output_path,
        options,
        on_progress,
        |_, _| {},
    )
}

/// Same as [`enhance_video`], with an optional pre-encoding frame tap `(decoded_input, enhanced_output)`
/// so verification suites can compare exact pre-lossy-encoding RGB frames against
/// the still-image inference reference without creating temporary image files.
pub fn enhance_video_inspecting<F, T>(
    runtime: &FfmpegRuntime,
    runner: &mut still::Runner,
    input_path: &Path,
    output_path: &Path,
    options: &VideoEnhanceOptions,
    mut on_progress: F,
    mut frame_tap: T,
) -> Result<VideoEnhanceSummary, VideoError>
where
    F: FnMut(VideoProgress),
    T: FnMut(&VideoFrame, &VideoFrame),
{
    let total_started = Instant::now();
    check_cancelled()?;

    on_progress(VideoProgress::simple(
        VideoStage::Inspecting,
        0,
        None,
        0,
        0,
        None,
        None,
        String::new(),
        None,
    ));

    if output_path.try_exists()? {
        return Err(VideoError::OutputExists(output_path.to_path_buf()));
    }

    let metadata = inspect_video(runtime, input_path, &options.limits)?;
    let packet_timing = match probe_packet_timestamps_bounded(
        runtime,
        input_path,
        metadata.primary_video.index,
        metadata.primary_video.time_base,
        &options.limits,
        Some(options.limits.max_buffered_timestamps),
    ) {
        Ok(timing) => Some(timing),
        Err(VideoError::Cancelled) => return Err(VideoError::Cancelled),
        Err(err @ VideoError::LimitExceeded(_)) => return Err(err),
        Err(_) => None,
    };

    let effective_fps = validate_enhanceable_video(&metadata, packet_timing.as_ref())?;
    let is_vfr = metadata.primary_video.frame_rate_mode == FrameRateMode::Variable
        || packet_timing
            .as_ref()
            .is_some_and(|p| p.frame_rate_mode == FrameRateMode::Variable);
    if let Some(pkt) = packet_timing.as_ref()
        && let Some(max_delta) = pkt.max_delta_ticks
        && metadata.primary_video.time_base.is_valid()
    {
        let gap_secs = metadata.primary_video.time_base.ticks_to_secs(max_delta);
        if gap_secs > options.limits.max_frame_gap_secs {
            return Err(VideoError::InvalidTiming(format!(
                "Source video contains a timestamp discontinuity gap of {gap_secs:.3}s exceeding limit {:.1}s",
                options.limits.max_frame_gap_secs
            )));
        }
    }

    let profile = resolve_encoding_profile(runtime, output_path, options)?;
    let audio_plan = plan_audio_mux(
        &metadata.audio_streams,
        profile.container,
        &runtime.capabilities,
        options.audio_policy,
    )?;

    let has_nonzero_start = metadata
        .primary_video
        .start_time_secs
        .is_some_and(|s| s.abs() > 1e-4)
        || packet_timing
            .as_ref()
            .and_then(|p| p.first_pts)
            .is_some_and(|pts| pts != 0);

    let active_transport = resolve_stream_transport(
        options.transport,
        is_vfr,
        has_nonzero_start,
        runtime.capabilities.supports_nut_transport(),
    )?;

    let input_format = metadata.primary_video.decoded_frame_format();
    let (scaled_format, output_format) =
        resolve_video_output_format(input_format, runner.model_spec().scale, options, &profile)?;

    let packet_timestamps = packet_timing
        .as_ref()
        .map(|p| p.timestamps.clone())
        .unwrap_or_default();
    let reliable_total = packet_timing
        .as_ref()
        .filter(|p| !p.truncated && p.total_packets_seen > 0)
        .map(|p| p.total_packets_seen)
        .or(metadata.primary_video.exact_frame_count);

    let workload_frames = reliable_total
        .or(metadata.primary_video.estimated_frame_count)
        .unwrap_or(1)
        .clamp(1, u32::MAX as u64) as u32;
    let workload = (input_format.width, input_format.height, workload_frames);

    let will_init = if still::is_runtime_ready() {
        runner.will_initialize_for(workload)
    } else {
        !runner.has_active_session()
    };
    if will_init {
        on_progress(VideoProgress::simple(
            VideoStage::InitializingModel,
            0,
            reliable_total,
            0,
            crate::tile_count(input_format.width, input_format.height),
            None,
            None,
            String::new(),
            None,
        ));
    }

    let model_id = runner.model_spec().id.to_string();
    let tiles_per_frame = crate::tile_count(input_format.width, input_format.height);
    let progress_cell = RefCell::new(&mut on_progress);

    let mut runner_progress = |done: u32, total: u32, status: &str| {
        if status.starts_with("retry_") {
            (progress_cell.borrow_mut())(VideoProgress::simple(
                VideoStage::FallbackRetry,
                0,
                reliable_total,
                done,
                total,
                None,
                None,
                status.to_string(),
                None,
            ));
        }
    };

    let run_result = runner.run_with_stats(workload, &mut runner_progress, |engine, _report| {
        let mut tapped = 0;
        let mut attempt = |kind: Option<super::HwAccelKind>| -> crate::Result<AttemptOutcome> {
            let decode_cfg = DecodeConfig {
                accel_mode: options.accel_mode,
                probe_packet_pts: false,
                limits: options.limits.clone(),
                transport: active_transport,
                start_frame_index: 0,
            };
            let decoder = FfmpegFrameDecoder::open_with_metadata(
                runtime,
                input_path,
                metadata.clone(),
                packet_timestamps.clone(),
                decode_cfg,
            )
            .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) })?;

            let encode_cfg = EncodeConfig {
                output_path: output_path.to_path_buf(),
                format: output_format,
                frame_rate: effective_fps,
                time_base: metadata.primary_video.time_base,
                profile: super::acceleration::profile(&profile, kind, &metadata.primary_video),
                accel_mode: kind.map_or(MediaAccelMode::CpuOnly, MediaAccelMode::PreferHardware),
                limits: options.limits.clone(),
                verify_output: options.verify_output,
                audio_source_path: (!audio_plan.is_silent()).then(|| input_path.to_path_buf()),
                audio_plan: Some(audio_plan.clone()),
                source_video_start_secs: metadata.primary_video.start_time_secs,
                transport: active_transport,
            };
            let encoder = FfmpegFrameEncoder::open(runtime, encode_cfg)
                .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) })?;

            let mut emit = |p: VideoProgress| (progress_cell.borrow_mut())(p);
            run_video_attempt(
                Box::new(decoder),
                Box::new(encoder),
                engine,
                options.scale,
                options.denoise,
                scaled_format,
                output_format,
                reliable_total,
                tiles_per_frame,
                &mut emit,
                &mut |input, output| {
                    if input.timestamp.index >= tapped {
                        frame_tap(input, output);
                        tapped += 1;
                    }
                },
            )
        };
        let mut fallback = false;
        if active_transport == StreamTransport::Nut && options.encoding_profile.is_none() {
            for k in options.accel_mode.encoders(&runtime.capabilities, &profile) {
                match attempt(Some(k)) {
                    Err(e)
                        if e.downcast_ref::<VideoError>()
                            .is_some_and(super::acceleration::retryable) =>
                    {
                        check_cancelled().map_err(box_video_err)?;
                        fallback = true;
                    }
                    result => return result,
                }
            }
        }
        let mut outcome = attempt(None)?;
        outcome.encode.encoder_fallback = fallback;
        Ok(outcome)
    });

    let (outcome, provider, stats) = match run_result {
        Ok(v) => v,
        Err(err) => return Err(map_runner_error(err)),
    };

    let total_elapsed = total_started.elapsed();
    let total_secs = total_elapsed.as_secs_f64();
    let frames_done = outcome.encode.frames_encoded;
    let overall_fps =
        (frames_done > 0 && total_secs > 0.0).then_some(frames_done as f64 / total_secs);

    let warm_frames = if frames_done > 1 {
        frames_done - 1
    } else {
        frames_done
    };
    let warm_secs = outcome.warm_inference.as_secs_f64();
    let warm_fps = (warm_frames > 0 && warm_secs > 0.0).then_some(warm_frames as f64 / warm_secs);

    let output_meta = outcome.encode.verified_metadata.as_ref();
    let observed_mode = outcome.encode.timestamp_stats.observed_mode();
    let resolved_mode = if observed_mode != FrameRateMode::Unknown {
        observed_mode
    } else {
        packet_timing
            .as_ref()
            .map(|p| p.frame_rate_mode)
            .filter(|m| *m != FrameRateMode::Unknown)
            .unwrap_or(metadata.primary_video.frame_rate_mode)
    };
    let timing = TimingMetadata {
        source_time_base: metadata.primary_video.time_base,
        output_time_base: output_meta.map(|m| m.primary_video.time_base),
        source_r_frame_rate: metadata.primary_video.r_frame_rate,
        source_avg_frame_rate: metadata.primary_video.avg_frame_rate,
        effective_frame_rate: effective_fps,
        frame_rate_mode: resolved_mode,
        transport: outcome.encode.transport,
        source_start_time_secs: metadata.primary_video.start_time_secs,
        output_start_time_secs: output_meta.and_then(|m| m.primary_video.start_time_secs),
        source_duration_secs: metadata.duration_secs,
        output_duration_secs: output_meta.and_then(|m| m.duration_secs),
        output_frame_rate: output_meta.and_then(|m| m.primary_video.effective_frame_rate()),
        frame_timestamps: outcome.encode.timestamps.clone(),
        timestamp_stats: outcome.encode.timestamp_stats.clone(),
        source_audio_streams: metadata.audio_streams.clone(),
        audio_plan,
        timeline_verification: outcome.encode.timeline_verification.clone(),
    };

    let expected_max_inits = 1 + u64::from(stats.fallback_count);
    let session_reused = (frames_done > 1 && stats.sessions_initialized <= expected_max_inits)
        || (frames_done >= 1 && stats.sessions_initialized == 0);

    let metrics = VideoEnhanceMetrics {
        cold_init_ms: stats.cold_init_duration.as_millis().min(u64::MAX as u128) as u64,
        warm_inference_ms: outcome.warm_inference.as_millis().min(u64::MAX as u128) as u64,
        total_ms: total_elapsed.as_millis().min(u64::MAX as u128) as u64,
        warm_fps,
        overall_fps,
        sessions_initialized: stats.sessions_initialized,
        session_reused,
        fallback_count: stats.fallback_count,
    };

    let last_ts = outcome.encode.timestamps.last().copied();
    on_progress(VideoProgress::simple(
        VideoStage::Completed,
        frames_done,
        Some(frames_done),
        tiles_per_frame,
        tiles_per_frame,
        warm_fps.or(overall_fps),
        Some(0.0),
        provider.clone(),
        last_ts,
    ));

    Ok(VideoEnhanceSummary {
        input_metadata: metadata,
        decode: outcome.decode,
        encode: outcome.encode,
        timing,
        metrics,
        model_id,
        scale: options.scale,
        output_format,
        provider,
        denoise: options.denoise,
    })
}

/// Runs one streaming attempt (`FrameSource -> UpscaleProcessor -> FrameSink`)
/// on a single initialized `still::Engine`. On an inference `still::Failure`,
/// drops both `source` and `sink` (reaping subprocesses and removing partial
/// temporary files) and returns the original `Failure` so `Runner` can retry
/// cleanly from frame 0 on the next provider in the fallback chain.
#[allow(clippy::too_many_arguments)]
fn run_video_attempt<F, T>(
    mut source: Box<dyn FrameSource>,
    mut sink: Box<dyn FrameSink>,
    engine: &mut still::Engine,
    scale: u32,
    denoise: Denoise,
    scaled_format: FrameFormat,
    output_format: FrameFormat,
    reliable_total: Option<u64>,
    tiles_per_frame: u32,
    on_progress: &mut F,
    frame_tap: &mut T,
) -> crate::Result<AttemptOutcome>
where
    F: FnMut(VideoProgress),
    T: FnMut(&VideoFrame, &VideoFrame),
{
    check_cancelled().map_err(box_video_err)?;
    let mut completed_frames = 0u64;
    let mut last_provider = String::new();
    let mut last_timestamp: Option<FrameTimestamp> = None;
    let first_frame_started = Instant::now();
    let mut warm_started: Option<Instant> = None;
    let mut first_frame_duration = Duration::ZERO;
    let mut current_fps: Option<f64> = None;
    let mut current_eta: Option<f64> = None;

    let mut processor = UpscaleProcessor::new(engine, scale, denoise, scaled_format, output_format);

    let expected_out = processor
        .output_format(source.format())
        .map_err(box_video_err)?;
    if expected_out != sink.format() {
        return Err(box_video_err(VideoError::FrameContract(format!(
            "Pipeline mismatch: processor outputs {}x{} {:?}, sink expects {}x{} {:?}",
            expected_out.width,
            expected_out.height,
            expected_out.pixel_format,
            sink.format().width,
            sink.format().height,
            sink.format().pixel_format
        ))));
    }

    let mut window = FrameWindow::new(&processor, None);
    while let Some(input_frame) = window.read(source.as_mut()).map_err(box_video_err)? {
        check_cancelled().map_err(box_video_err)?;
        let (out_frame, _) = {
            let mut on_tile = |tile_done: u32, tile_total: u32, prov: &str| {
                last_provider.clear();
                last_provider.push_str(prov);
                on_progress(VideoProgress::simple(
                    VideoStage::Enhancing,
                    completed_frames,
                    reliable_total,
                    tile_done,
                    tile_total,
                    current_fps,
                    current_eta,
                    last_provider.clone(),
                    last_timestamp,
                ));
            };
            match window.process(&mut processor, &input_frame, &mut on_tile) {
                Ok(f) => f,
                Err(VideoError::Inference(_)) => {
                    if let Some(orig) = processor.take_inference_error() {
                        return Err(orig);
                    }
                    return Err(box_video_err(VideoError::Inference(
                        "Inference failed without underlying error".into(),
                    )));
                }
                Err(err) => return Err(box_video_err(err)),
            }
        };

        if out_frame.format != expected_out {
            return Err(box_video_err(VideoError::FrameContract(format!(
                "Processor produced {}x{} {:?}, promised {}x{} {:?}",
                out_frame.format.width,
                out_frame.format.height,
                out_frame.format.pixel_format,
                expected_out.width,
                expected_out.height,
                expected_out.pixel_format
            ))));
        }

        frame_tap(&input_frame, &out_frame);
        window.recycle(input_frame.data);
        sink.write_frame(&out_frame).map_err(box_video_err)?;

        let ts = out_frame.timestamp;
        // Reclaim the output frame's heap allocation for the next frame.
        processor.reclaim_output_buffer(out_frame.data);

        completed_frames += 1;
        last_timestamp = Some(ts);

        if completed_frames == 1 {
            first_frame_duration = first_frame_started.elapsed();
            warm_started = Some(Instant::now());
            let secs = first_frame_duration.as_secs_f64();
            if secs > 0.0 {
                current_fps = Some(1.0 / secs);
            }
        } else if let Some(ws) = warm_started {
            let secs = ws.elapsed().as_secs_f64();
            if secs > 0.0 {
                current_fps = Some((completed_frames - 1) as f64 / secs);
            }
        }

        current_eta = match (reliable_total, current_fps) {
            (Some(total), Some(fps)) if fps > 0.0 => {
                Some(total.saturating_sub(completed_frames) as f64 / fps)
            }
            _ => None,
        };

        on_progress(VideoProgress::simple(
            VideoStage::Enhancing,
            completed_frames,
            reliable_total,
            tiles_per_frame,
            tiles_per_frame,
            current_fps,
            current_eta,
            last_provider.clone(),
            last_timestamp,
        ));
    }

    let warm_inference = match (completed_frames, warm_started) {
        (0, _) => Duration::ZERO,
        (1, _) => first_frame_duration,
        (_, Some(ws)) => ws.elapsed(),
        (_, None) => first_frame_started.elapsed(),
    };

    on_progress(VideoProgress::simple(
        VideoStage::Finalizing,
        completed_frames,
        Some(completed_frames),
        tiles_per_frame,
        tiles_per_frame,
        current_fps,
        Some(0.0),
        last_provider,
        last_timestamp,
    ));

    let decode = source.finish().map_err(box_video_err)?;
    let encode = sink.finish().map_err(box_video_err)?;
    Ok(AttemptOutcome {
        decode,
        encode,
        warm_inference,
    })
}

pub(crate) fn box_video_err(err: VideoError) -> Box<dyn std::error::Error> {
    Box::new(err)
}

pub(crate) fn map_runner_error(err: Box<dyn std::error::Error>) -> VideoError {
    match err.downcast::<VideoError>() {
        Ok(video_err) => *video_err,
        Err(other) => {
            if crate::is_cancelled() || other.to_string() == "Cancelled" {
                return VideoError::Cancelled;
            }
            let msg = other.to_string();
            if msg.contains("ORT_DYLIB_PATH") || msg.contains("Invalid ONNX Runtime library path") {
                VideoError::RuntimeMissing(msg)
            } else {
                VideoError::Inference(msg)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        models,
        provider::{Config, Plan},
        video::probe::{parse_probe_json, probe_packet_timestamps},
    };
    use std::path::PathBuf;

    fn yuv420_mp4_profile() -> EncodingProfile {
        EncodingProfile {
            container: Container::Mp4,
            video_codec: "h264".into(),
            encoder: "libx264".into(),
            output_pix_fmt: "yuv420p".into(),
            extra_args: vec!["-crf".into(), "18".into()],
            is_gpl_encoder: true,
        }
    }

    fn probe_meta(has_audio: bool, r_fps: &str, avg_fps: &str) -> VideoMetadata {
        let audio = if has_audio {
            r#", {
                "index": 1, "codec_type": "audio", "codec_name": "aac",
                "channels": 2, "sample_rate": "48000", "disposition": { "default": 1 }
            }"#
        } else {
            ""
        };
        let json = format!(
            r#"{{
              "format": {{ "format_name": "mov,mp4", "duration": "1.0", "tags": {{ "major_brand": "isom" }} }},
              "streams": [
                {{
                  "index": 0, "codec_type": "video", "codec_name": "h264",
                  "width": 64, "height": 48, "pix_fmt": "yuv420p",
                  "time_base": "1/15000", "r_frame_rate": "{r_fps}", "avg_frame_rate": "{avg_fps}",
                  "nb_frames": "15", "duration": "1.0", "field_order": "progressive",
                  "color_space": "bt709", "disposition": {{ "default": 1, "attached_pic": 0 }}
                }}{audio}
              ]
            }}"#
        );
        parse_probe_json(
            Path::new("sample.mp4"),
            4096,
            Container::Mp4,
            json.as_bytes(),
            &VideoLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn validates_cfr_audio_vfr_and_rejects_malformed_timing() {
        let silent_cfr = probe_meta(false, "15/1", "15/1");
        assert_eq!(
            validate_enhanceable_video(&silent_cfr, None).unwrap(),
            Rational::new(15, 1).unwrap()
        );

        // M4.3 accepts audio-bearing videos (stream compatibility is verified by plan_audio_mux).
        let with_audio = probe_meta(true, "15/1", "15/1");
        assert_eq!(
            validate_enhanceable_video(&with_audio, None).unwrap(),
            Rational::new(15, 1).unwrap()
        );

        // VFR metadata is valid when NUT transport is available; rejected cleanly if NUT is missing.
        let stream_vfr = probe_meta(false, "30/1", "24/1");
        assert_eq!(
            validate_enhanceable_video(&stream_vfr, None).unwrap(),
            Rational::new(24, 1).unwrap()
        );
        assert_eq!(
            resolve_stream_transport(StreamTransport::Auto, true, false, true).unwrap(),
            StreamTransport::Nut
        );
        assert!(matches!(
            resolve_stream_transport(StreamTransport::Auto, true, false, false),
            Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::VariableFrameRate,
                ..
            })
        ));

        // Malformed packet timing (duplicate/non-monotonic or missing PTS) is rejected explicitly.
        let bad_pts = PacketTiming {
            time_base: Rational::new(1, 1000).unwrap(),
            timestamps: vec![],
            frame_rate_mode: FrameRateMode::Variable,
            total_packets_seen: 3,
            truncated: false,
            has_missing_pts: false,
            has_non_monotonic_pts: true,
            first_pts: Some(0),
            last_pts: Some(100),
            last_duration_ticks: Some(50),
            min_delta_ticks: Some(50),
            max_delta_ticks: Some(50),
        };
        assert!(matches!(
            validate_enhanceable_video(&silent_cfr, Some(&bad_pts)),
            Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::MalformedTiming,
                ..
            })
        ));

        let missing_pts = PacketTiming {
            has_missing_pts: true,
            has_non_monotonic_pts: false,
            ..bad_pts
        };
        assert!(matches!(
            validate_enhanceable_video(&silent_cfr, Some(&missing_pts)),
            Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::MalformedTiming,
                ..
            })
        ));

        let unknown_rate = probe_meta(false, "0/0", "0/0");
        assert!(matches!(
            validate_enhanceable_video(&unknown_rate, None),
            Err(VideoError::UnsupportedInput {
                reason: UnsupportedReason::UnknownFrameRate,
                ..
            })
        ));
    }

    #[test]
    fn static_reuse_requires_identical_context_and_a_completed_window() {
        let mut window = FrameWindow {
            temporal: true,
            previous: None,
            pending: None,
            reuse: Vec::new(),
            ended: false,
            last_static: false,
        };
        let a = vec![12, 23, 34];
        let b = vec![12, 23, 35];
        assert!(!window.repeated(&a));
        window.recycle(a.clone());
        assert!(window.repeated(&a));
        let ts = FrameTimestamp::from_pts(0, Some(0), Rational::new(1, 30).unwrap(), Some(1));
        window.pending = Some(VideoFrame::new(FrameFormat::rgb24(1, 1), ts, b.clone()).unwrap());
        assert!(!window.repeated(&a));
        window.pending = None;
        assert!(!window.repeated(&b));
        window.recycle(b.clone());
        assert!(!window.repeated(&b));
        assert!(window.repeated(&b));
        window.temporal = false;
        assert!(!window.repeated(&b));
    }

    #[test]
    fn resolves_2x_4x_custom_aspect_and_rejects_stretch_odd_and_oversized() {
        let profile = yuv420_mp4_profile();
        let src = FrameFormat::rgb24(64, 48);

        // Default 2x and 4x preserve aspect ratio and produce even dimensions.
        let mut opts = VideoEnhanceOptions {
            scale: 2,
            ..Default::default()
        };
        let (scaled, final_fmt) = resolve_video_output_format(src, 4, &opts, &profile).unwrap();
        assert_eq!((scaled.width, scaled.height), (128, 96));
        assert_eq!((final_fmt.width, final_fmt.height), (128, 96));

        opts.scale = 4;
        let (scaled4, final4) = resolve_video_output_format(src, 4, &opts, &profile).unwrap();
        assert_eq!((scaled4.width, scaled4.height), (256, 192));
        assert_eq!((final4.width, final4.height), (256, 192));

        // x2plus (model_scale=2) rejects 4x cleanly.
        assert!(matches!(
            resolve_video_output_format(src, 2, &opts, &profile),
            Err(VideoError::InvalidResolution(_))
        ));

        // Single-axis custom resolution preserves aspect ratio (96 -> 72, both even).
        let single_axis = VideoEnhanceOptions {
            scale: 2,
            target_width: Some(96),
            ..Default::default()
        };
        let (_, custom) = resolve_video_output_format(src, 4, &single_axis, &profile).unwrap();
        assert_eq!((custom.width, custom.height), (96, 72));

        // Odd resolved output rejected explicitly for yuv420p without silent cropping.
        let odd_target = VideoEnhanceOptions {
            scale: 2,
            target_width: Some(100), // 100 * 48 / 64 = 75 (odd!)
            ..Default::default()
        };
        assert!(matches!(
            resolve_video_output_format(src, 4, &odd_target, &profile),
            Err(VideoError::InvalidResolution(_))
        ));

        // Implicit stretching rejected by default; explicit allow_stretch succeeds.
        let stretched = VideoEnhanceOptions {
            scale: 2,
            target_width: Some(128),
            target_height: Some(64),
            allow_stretch: false,
            ..Default::default()
        };
        assert!(matches!(
            resolve_video_output_format(src, 4, &stretched, &profile),
            Err(VideoError::InvalidResolution(_))
        ));
        let explicit_stretch = VideoEnhanceOptions {
            allow_stretch: true,
            ..stretched
        };
        let (_, stretched_out) =
            resolve_video_output_format(src, 4, &explicit_stretch, &profile).unwrap();
        assert_eq!((stretched_out.width, stretched_out.height), (128, 64));

        // Exceeding VideoLimits fails explicitly before inference.
        let tight = VideoEnhanceOptions {
            scale: 2,
            limits: VideoLimits {
                max_frame_pixels: 8_000,
                ..VideoLimits::default()
            },
            ..Default::default()
        };
        assert!(matches!(
            resolve_video_output_format(src, 4, &tight, &profile),
            Err(VideoError::LimitExceeded(_))
        ));
    }

    #[test]
    fn mocked_mid_video_provider_failure_cleans_partial_temp_and_restarts_from_frame_zero() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let dir = tempfile::tempdir().unwrap();
        let model = models::Verified {
            bytes: vec![],
            spec: &models::CATALOG[0],
        };
        let mut runner = still::Runner::new(model, true);
        let plan = Plan::new(Config::CoreMl { fixed: true }, String::new());

        let mut init_attempts = Vec::new();
        let mut retry_statuses = Vec::new();
        let mut final_frames: Vec<u64> = Vec::new();

        // Simulate a provider failing during frame 2 on Core ML fixed, cleaning
        // up its partial temporary file on drop, and restarting cleanly from
        // frame 0 on Core ML dynamic -> CPU without losing/duplicating frames.
        let mut attempt_index = 0u32;
        let res = runner.run_plan_with_stats::<()>(
            plan,
            &mut |_, _, status| {
                if status.starts_with("retry_") {
                    retry_statuses.push(status.to_string());
                }
            },
            |_engine, _report| {
                // Unused here because our mocked initialize fails until CPU.
                unreachable!()
            },
            |_bytes, config, _profile_dir| {
                init_attempts.push(config);
                attempt_index += 1;
                // Simulate temporary output file created during a failed attempt
                // and cleaned up automatically when dropped.
                let temp = tempfile::NamedTempFile::new_in(dir.path())?;
                assert!(temp.path().exists());
                match config {
                    Config::CoreMl { fixed: true } => Err("CoreML fixed compile failed".into()),
                    Config::CoreMl { fixed: false } => Err("CoreML dynamic op unsupported".into()),
                    Config::Cpu => {
                        final_frames = vec![0, 1, 2, 3];
                        Err("simulated-stop-after-cpu-reached".into())
                    }
                    _ => unreachable!(),
                }
            },
        );

        assert!(res.is_err());
        assert_eq!(
            init_attempts,
            [
                Config::CoreMl { fixed: true },
                Config::CoreMl { fixed: false },
                Config::Cpu,
            ]
        );
        assert_eq!(retry_statuses, ["retry_dynamic", "retry_cpu"]);
        assert_eq!(final_frames, [0, 1, 2, 3]);
        assert_eq!(attempt_index, 3);
        // Zero leaked temp files after failed provider attempts.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        // User cancellation during initialization must NEVER trigger fallback.
        let mut cancel_runner = still::Runner::new(
            models::Verified {
                bytes: vec![],
                spec: &models::CATALOG[0],
            },
            true,
        );
        let mut cancel_attempts = Vec::new();
        let cancel_err = cancel_runner
            .run_plan_with_stats(
                Plan::new(Config::CoreMl { fixed: true }, String::new()),
                &mut |_, _, _| {},
                |_, _| Ok(()),
                |_, cfg, _| {
                    cancel_attempts.push(cfg);
                    crate::cancel();
                    Err("Cancelled".into())
                },
            )
            .unwrap_err();
        let mapped = map_runner_error(cancel_err);
        crate::reset();
        assert!(matches!(mapped, VideoError::Cancelled));
        assert_eq!(cancel_attempts, [Config::CoreMl { fixed: true }]);

        // Non-inference VideoError must never trigger fallback either.
        let io_runner = still::Runner::new(
            models::Verified {
                bytes: vec![],
                spec: &models::CATALOG[0],
            },
            true,
        );
        let err = map_runner_error(Box::new(VideoError::OutputExists(PathBuf::from("a.mp4"))));
        assert!(matches!(err, VideoError::OutputExists(_)));
        assert_eq!(io_runner.session_init_count(), 0);
        assert!(!io_runner.has_active_session());
    }

    #[test]
    fn real_mid_video_execution_failure_falls_back_to_cpu_without_corrupting_output_if_available() {
        use crate::video::{
            DiscoveryConfig, FramePixelFormat, discover_runtime, stream::FfmpegFrameEncoder,
        };
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();

        let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
            return;
        };
        let Some((ort_path, anime_path)) = find_local_ort_and_anime() else {
            return;
        };
        still::init_runtime(&ort_path).unwrap();
        let verified = models::load(&anime_path, models::find("anime")).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let input_path = dir.path().join("fallback_src.mp4");
        let output_path = dir.path().join("fallback_out.mp4");

        // Create a deterministic 4-frame 32x24 silent CFR MP4 fixture.
        let src_fmt = FrameFormat::rgb24(32, 24);
        let fps = Rational::new(15, 1).unwrap();
        let tb = Rational::new(1, 15000).unwrap();
        let profile = rt
            .capabilities
            .baseline_profile(Container::Mp4, false)
            .unwrap();
        {
            let mut enc = FfmpegFrameEncoder::open(
                &rt,
                EncodeConfig {
                    output_path: input_path.clone(),
                    format: src_fmt,
                    frame_rate: fps,
                    time_base: tb,
                    profile: profile.clone(),
                    accel_mode: MediaAccelMode::CpuOnly,
                    limits: VideoLimits::default(),
                    verify_output: true,
                    audio_source_path: None,
                    audio_plan: None,
                    source_video_start_secs: None,
                    transport: StreamTransport::Auto,
                },
            )
            .unwrap();
            for idx in 0..4u64 {
                let mut data = vec![0u8; src_fmt.byte_len().unwrap()];
                for (i, px) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    px[0] = ((idx * 50 + (i % 32) as u64) % 256) as u8;
                    px[1] = ((idx * 30 + (i / 32) as u64 * 7) % 256) as u8;
                    px[2] = (120 + idx * 20) as u8;
                }
                let frame = VideoFrame::new(
                    src_fmt,
                    FrameTimestamp::from_pts(idx, Some(idx as i64 * 1000), tb, Some(1000)),
                    data,
                )
                .unwrap();
                enc.write_frame(&frame).unwrap();
            }
            enc.finish_encode().unwrap();
        }

        let metadata = inspect_video(&rt, &input_path, &VideoLimits::default()).unwrap();
        let timing = probe_packet_timestamps(
            &rt,
            &input_path,
            metadata.primary_video.index,
            metadata.primary_video.time_base,
            &VideoLimits::default(),
        )
        .unwrap();

        let mut runner =
            still::Runner::with_preference(verified, crate::provider::Preference::Automatic);
        let out_fmt = FrameFormat {
            width: 64,
            height: 48,
            pixel_format: FramePixelFormat::Rgb24,
        };
        let mut retry_statuses = Vec::new();
        let mut attempt_num = 0u32;

        // Force Core ML dynamic first on Apple Silicon (or CPU -> CPU on other
        // targets), inject a real execution Failure after frame 2 has already
        // been encoded into attempt 1's temporary file, and verify clean CPU
        // fallback from frame 0 with zero temp leaks and exact 4-frame output.
        let initial_cfg = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Config::CoreMl { fixed: false }
        } else {
            Config::Cpu
        };
        let plan = Plan::with_fallbacks(initial_cfg, vec![Config::Cpu], String::new());
        let (outcome, provider, stats) = runner
            .run_plan_with_stats(
                plan,
                &mut |_, _, status| {
                    if status.starts_with("retry_") {
                        retry_statuses.push(status.to_string());
                    }
                },
                |engine, _report| {
                    attempt_num += 1;
                    let decoder = FfmpegFrameDecoder::open_with_metadata(
                        &rt,
                        &input_path,
                        metadata.clone(),
                        timing.timestamps.clone(),
                        DecodeConfig {
                            probe_packet_pts: false,
                            ..DecodeConfig::default()
                        },
                    )
                    .map_err(box_video_err)?;
                    let encoder = FfmpegFrameEncoder::open(
                        &rt,
                        EncodeConfig {
                            output_path: output_path.clone(),
                            format: out_fmt,
                            frame_rate: fps,
                            time_base: metadata.primary_video.time_base,
                            profile: profile.clone(),
                            accel_mode: MediaAccelMode::CpuOnly,
                            limits: VideoLimits::default(),
                            verify_output: true,
                            audio_source_path: None,
                            audio_plan: None,
                            source_video_start_secs: metadata.primary_video.start_time_secs,
                            transport: StreamTransport::Auto,
                        },
                    )
                    .map_err(box_video_err)?;

                    let inject_fail = attempt_num == 1;
                    let mut frames_seen = 0u64;
                    let mut source: Box<dyn FrameSource> = Box::new(decoder);
                    let mut sink: Box<dyn FrameSink> = Box::new(encoder);
                    let mut processor =
                        UpscaleProcessor::new(engine, 2, Denoise::Off, out_fmt, out_fmt);

                    while let Some(frame) = source.next_frame().map_err(box_video_err)? {
                        if inject_fail && frames_seen == 2 {
                            return Err(Box::new(still::Failure(
                                "execution",
                                "simulated mid-video provider execution error".into(),
                            )));
                        }
                        let enhanced = processor
                            .process_frame_ref(&frame, &mut |_, _, _| {})
                            .map_err(box_video_err)?;
                        sink.write_frame(&enhanced).map_err(box_video_err)?;
                        processor.reclaim_output_buffer(enhanced.data);
                        frames_seen += 1;
                    }
                    let decode = source.finish().map_err(box_video_err)?;
                    let encode = sink.finish().map_err(box_video_err)?;
                    Ok((decode, encode))
                },
                crate::inference::build_session,
            )
            .unwrap();

        assert_eq!(attempt_num, 2);
        assert_eq!(retry_statuses, ["retry_cpu"]);
        assert_eq!(stats.fallback_count, 1);
        assert!(provider.starts_with("CPUExecutionProvider"));
        assert!(provider.contains("simulated mid-video provider execution error"));
        assert_eq!(outcome.0.frames_decoded, 4);
        assert_eq!(outcome.1.frames_encoded, 4);
        assert!(output_path.is_file());
        // Only source and final output should exist; attempt 1's partial temp file was cleaned up.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);

        let verified_meta = outcome.1.verified_metadata.unwrap();
        assert_eq!(
            (
                verified_meta.primary_video.display_width,
                verified_meta.primary_video.display_height
            ),
            (64, 48)
        );
        assert_eq!(verified_meta.primary_video.exact_frame_count, Some(4));
    }

    #[test]
    fn mid_video_provider_fallback_preserves_audio_and_vfr_timestamps() {
        use crate::video::{FramePixelFormat, runtime::DiscoveryConfig};

        let _guard = crate::CANCEL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::reset();
        let rt = match crate::video::discover_runtime(&DiscoveryConfig::default()) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let Some((ort_path, anime_path)) = find_local_ort_and_anime() else {
            return;
        };
        still::init_runtime(&ort_path).unwrap();
        let verified = models::load(&anime_path, models::find("anime")).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let vfr_video_only = dir.path().join("vfr_only.mp4");
        let input_path = dir.path().join("fallback_vfr_audio_src.mp4");
        let out_dir = dir.path().join("out");
        std::fs::create_dir(&out_dir).unwrap();
        let output_path = out_dir.join("fallback_vfr_audio_out.mp4");

        // Create a 5-frame VFR video (unequal durations + 100ms start PTS) with AAC audio.
        let src_fmt = FrameFormat::rgb24(32, 24);
        let tb = Rational::new(1, 1000).unwrap();
        let vfr_pts = [100i64, 150, 310, 360, 560];
        let profile = rt
            .capabilities
            .baseline_profile(Container::Mp4, false)
            .unwrap();
        {
            let mut enc = FfmpegFrameEncoder::open(
                &rt,
                EncodeConfig {
                    output_path: vfr_video_only.clone(),
                    format: src_fmt,
                    frame_rate: Rational::new(20, 1).unwrap(),
                    time_base: tb,
                    profile: profile.clone(),
                    accel_mode: MediaAccelMode::CpuOnly,
                    limits: VideoLimits::default(),
                    verify_output: true,
                    audio_source_path: None,
                    audio_plan: None,
                    source_video_start_secs: Some(0.1),
                    transport: StreamTransport::Nut,
                },
            )
            .unwrap();
            for (idx, &pts) in vfr_pts.iter().enumerate() {
                let mut data = vec![0u8; src_fmt.byte_len().unwrap()];
                for (i, px) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    px[0] = ((idx * 41 + (i % 32)) % 256) as u8;
                    px[1] = ((idx * 29 + (i / 32) * 7) % 256) as u8;
                    px[2] = (90 + idx * 25) as u8;
                }
                let dur = vfr_pts.get(idx + 1).map(|&n| n - pts).unwrap_or(50);
                let frame = VideoFrame::new(
                    src_fmt,
                    FrameTimestamp::from_pts(idx as u64, Some(pts), tb, Some(dur)),
                    data,
                )
                .unwrap();
                enc.write_frame(&frame).unwrap();
            }
            enc.finish_encode().unwrap();
        }
        let status = std::process::Command::new(&rt.ffmpeg_path)
            .args([
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-copyts",
                "-i",
            ])
            .arg(&vfr_video_only)
            .args([
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.6",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-metadata:s:a:0",
                "language=eng",
            ])
            .arg(&input_path)
            .status()
            .unwrap();
        assert!(status.success());

        let metadata = inspect_video(&rt, &input_path, &VideoLimits::default()).unwrap();
        let audio_plan = plan_audio_mux(
            &metadata.audio_streams,
            Container::Mp4,
            &rt.capabilities,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        assert!(audio_plan.all_copied());

        let mut runner =
            still::Runner::with_preference(verified, crate::provider::Preference::Automatic);
        let out_fmt = FrameFormat {
            width: 64,
            height: 48,
            pixel_format: FramePixelFormat::Rgb24,
        };
        let initial_cfg = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Config::CoreMl { fixed: false }
        } else {
            Config::Cpu
        };
        let plan = Plan::with_fallbacks(initial_cfg, vec![Config::Cpu], String::new());
        let mut attempt_num = 0u32;

        let (outcome, provider, stats) = runner
            .run_plan_with_stats(
                plan,
                &mut |_, _, _| {},
                |engine, _report| {
                    attempt_num += 1;
                    let decoder = FfmpegFrameDecoder::open_with_metadata(
                        &rt,
                        &input_path,
                        metadata.clone(),
                        Vec::new(),
                        DecodeConfig {
                            probe_packet_pts: false,
                            transport: StreamTransport::Nut,
                            ..DecodeConfig::default()
                        },
                    )
                    .map_err(box_video_err)?;
                    let encoder = FfmpegFrameEncoder::open(
                        &rt,
                        EncodeConfig {
                            output_path: output_path.clone(),
                            format: out_fmt,
                            frame_rate: decoder.frame_rate(),
                            time_base: metadata.primary_video.time_base,
                            profile: profile.clone(),
                            accel_mode: MediaAccelMode::CpuOnly,
                            limits: VideoLimits::default(),
                            verify_output: true,
                            audio_source_path: Some(input_path.clone()),
                            audio_plan: Some(audio_plan.clone()),
                            source_video_start_secs: metadata.primary_video.start_time_secs,
                            transport: StreamTransport::Nut,
                        },
                    )
                    .map_err(box_video_err)?;

                    let inject_fail = attempt_num == 1;
                    let mut frames_seen = 0u64;
                    let mut source: Box<dyn FrameSource> = Box::new(decoder);
                    let mut sink: Box<dyn FrameSink> = Box::new(encoder);
                    let mut processor =
                        UpscaleProcessor::new(engine, 2, Denoise::Off, out_fmt, out_fmt);

                    while let Some(frame) = source.next_frame().map_err(box_video_err)? {
                        if inject_fail && frames_seen == 2 {
                            return Err(Box::new(still::Failure(
                                "execution",
                                "simulated mid-video VFR+audio execution error".into(),
                            )));
                        }
                        let enhanced = processor
                            .process_frame_ref(&frame, &mut |_, _, _| {})
                            .map_err(box_video_err)?;
                        sink.write_frame(&enhanced).map_err(box_video_err)?;
                        processor.reclaim_output_buffer(enhanced.data);
                        frames_seen += 1;
                    }
                    let decode = source.finish().map_err(box_video_err)?;
                    let encode = sink.finish().map_err(box_video_err)?;
                    Ok((decode, encode))
                },
                crate::inference::build_session,
            )
            .unwrap();

        assert_eq!(attempt_num, 2);
        assert_eq!(stats.fallback_count, 1);
        assert!(provider.starts_with("CPUExecutionProvider"));
        assert_eq!(outcome.0.frames_decoded, 5);
        assert_eq!(outcome.1.frames_encoded, 5);
        assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 1);

        let verified_meta = outcome.1.verified_metadata.unwrap();
        assert_eq!(verified_meta.audio_streams.len(), 1);
        assert_eq!(verified_meta.audio_streams[0].codec_name, "aac");
        assert_eq!(
            verified_meta.audio_streams[0].language.as_deref(),
            Some("eng")
        );
        let out_pkts = probe_packet_timestamps(
            &rt,
            &output_path,
            verified_meta.primary_video.index,
            verified_meta.primary_video.time_base,
            &VideoLimits::default(),
        )
        .unwrap();
        assert_eq!(out_pkts.timestamps.len(), vfr_pts.len());
        for (idx, (&exp_ms, got)) in vfr_pts.iter().zip(out_pkts.timestamps.iter()).enumerate() {
            assert!(
                (got.pts_secs.unwrap() - exp_ms as f64 / 1000.0).abs() < 0.001,
                "Fallback VFR PTS mismatch at frame {idx}"
            );
        }
    }

    fn find_local_ort_and_anime() -> Option<(PathBuf, PathBuf)> {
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
                let app_model = home.join(
                    "Library/Application Support/studio.resoglide.desktop/inference/model.onnx",
                );
                app_model.is_file().then_some(app_model)
            })?;
        Some((ort, anime))
    }
}
