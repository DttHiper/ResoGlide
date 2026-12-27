//! Cross-platform video decoding, encoding and media infrastructure (M4.1).
//!
//! Uses a replaceable subprocess backend built around trusted `ffmpeg` and
//! `ffprobe` executables. Keeps media decoding/encoding isolated from the Rust
//! process, preserves ResoGlide's license boundary, avoids loading full videos into
//! memory or writing per-frame temporary image files, and exposes a bounded
//! streaming interface ready for future Real-ESRGAN video enhancement (M4.2).

mod acceleration;
pub mod audio;
pub mod checkpoint;
mod edit;
pub use edit::VideoEdit;
pub mod enhance;
mod interpolate;
pub use interpolate::FrameRateEnhancement;
pub const MAX_INTERPOLATION_FPS: u64 = 120;
pub const MAX_VIDEO_SECONDS: u64 = 7200;
pub mod nut;
mod preview;
pub mod probe;
pub mod process;
pub mod recovery;
mod rife;
pub mod runtime;
pub mod segment;
pub mod stream;
mod subtitle;
pub use subtitle::export_subtitle;
pub mod workspace;

pub use audio::{
    AudioAction, AudioCodecPolicy, AudioDisposition, AudioMuxPlan, AudioStreamPlan,
    is_audio_codec_copy_compatible, is_lossless_audio_codec, plan_audio_mux, plan_edited_audio_mux,
};
pub use checkpoint::{
    AudioConfig, AudioStreamFingerprint, CheckpointCodec, CleanupPolicy, CompletedSegment,
    EnhancementSettings, ExecutionConfig, ModelIdentity, OutputConfig, ProviderResumePolicy,
    ProviderTransition, SourceIdentity, SourceTimingInfo, VIDEO_JOB_SCHEMA_VERSION,
    VideoJobManifest, VideoJobState, WorkspaceArtifactInfo, load_manifest, save_manifest_atomic,
    sha256_bytes, sha256_file_streaming,
};
pub use enhance::{
    TimingMetadata, VideoEnhanceMetrics, VideoEnhanceOptions, VideoEnhanceSummary, VideoProgress,
    VideoStage, enhance_video, enhance_video_inspecting, resolve_encoding_profile,
    resolve_video_output_format, validate_enhanceable_video,
};
pub use recovery::{
    CheckpointedPipelineSummary, RecoveryEligibility, RecoveryOptions, RecoveryReport,
    ResumableEnhanceSummary, enhance_video_resumable, enhance_video_resumable_inspecting,
    inspect_job_recovery, measure_duration, planned_frames, resume_video_job,
    run_checkpointed_pipeline, run_checkpointed_pipeline_inspecting, segment_length, video_timing,
};
pub use segment::{SegmentReader, SegmentWriter, select_checkpoint_codec};
pub use workspace::{
    CleanupReport, DiskSpaceEstimate, JOB_LOCK_FILE, MANIFEST_FILE, VideoWorkspace,
    WORKSPACE_INFERENCE_LOCK_FILE, WORKSPACE_MARKER_FILE, WorkspaceExecutionGuard,
    check_available_space, estimate_disk_space,
};

pub use probe::{
    AudioStreamInfo, ColorMetadata, FieldOrder, FrameRateMode, PacketTiming, Subtitle,
    VideoMetadata, VideoStreamInfo, detect_container_signature, inspect_video, parse_probe_json,
    probe_packet_timestamps, probe_packet_timestamps_bounded, validate_decodable,
    validate_input_file,
};
pub use runtime::{
    CodecCapabilities, DiscoveryConfig, EncodingProfile, FfmpegRuntime, HwAccelKind, HwAccelStatus,
    HwMediaCapability, MediaAccelMode, RuntimeLicense, RuntimeOrigin, Version, discover_runtime,
    discover_system_runtime, probe_capabilities,
};
pub use stream::{
    DecodeSummary, EncodeConfig, EncodeSummary, FfmpegFrameDecoder, FfmpegFrameEncoder,
    FrameProcessor, FrameSink, FrameSource, IdentityProcessor, PipelineSummary, StreamProgress,
    StreamTransport, TimelineVerification, TimestampStats, run_streaming_pipeline,
};

use std::{fmt, path::PathBuf, time::Duration};

/// Exact rational number (`num / den`, with `den > 0`), used for frame rates
/// and container/stream time bases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    pub num: u64,
    pub den: u64,
}

impl Rational {
    pub const fn new(num: u64, den: u64) -> Option<Self> {
        if den == 0 {
            None
        } else {
            Some(Self { num, den })
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
            return None;
        }
        if let Some((n, d)) = trimmed.split_once('/') {
            let num = n.trim().parse::<u64>().ok()?;
            let den = d.trim().parse::<u64>().ok()?;
            Self::new(num, den)
        } else {
            let num = trimmed.parse::<u64>().ok()?;
            Self::new(num, 1)
        }
    }

    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    pub fn is_valid(&self) -> bool {
        self.num > 0 && self.den > 0
    }

    /// Reduces `num / den` to lowest terms using exact integer GCD.
    pub fn reduce(self) -> Self {
        if self.num == 0 {
            return Self { num: 0, den: 1 };
        }
        let g = gcd_u64(self.num, self.den);
        Self {
            num: self.num / g,
            den: self.den / g,
        }
    }

    pub fn as_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Converts a tick count in this time base to seconds.
    pub fn ticks_to_secs(&self, ticks: i64) -> f64 {
        (ticks as f64) * (self.num as f64) / (self.den as f64)
    }

    /// Converts a tick count in this time base to exact integer nanoseconds
    /// using `i128` half-away-from-zero rounding (zero floating-point drift).
    pub fn ticks_to_nanos(&self, ticks: i64) -> Option<i128> {
        if self.den == 0 {
            return None;
        }
        let num = i128::from(ticks)
            .checked_mul(i128::from(self.num))?
            .checked_mul(1_000_000_000)?;
        let den = i128::from(self.den);
        Some(div_round_i128(num, den))
    }

    /// Rescales an integer timestamp from `from` time base to `to` time base
    /// using exact `i128` rational arithmetic (`av_rescale_q` equivalent) with
    /// half-away-from-zero rounding and overflow checks.
    pub fn rescale_q(ticks: i64, from: Rational, to: Rational) -> Option<i64> {
        if !from.is_valid() || !to.is_valid() {
            return None;
        }
        let b = i128::from(from.num).checked_mul(i128::from(to.den))?;
        let c = i128::from(from.den).checked_mul(i128::from(to.num))?;
        if c == 0 {
            return None;
        }
        let g = gcd_u128(b.unsigned_abs(), c.unsigned_abs()) as i128;
        let b_red = b / g;
        let c_red = c / g;
        let prod = i128::from(ticks).checked_mul(b_red)?;
        let res = div_round_i128(prod, c_red);
        i64::try_from(res).ok()
    }

    /// Rescales an integer timestamp from `from` time base to `to` time base
    /// ONLY when the conversion is mathematically exact (zero remainder).
    pub fn rescale_q_exact(ticks: i64, from: Rational, to: Rational) -> Option<i64> {
        if !from.is_valid() || !to.is_valid() {
            return None;
        }
        let b = i128::from(from.num).checked_mul(i128::from(to.den))?;
        let c = i128::from(from.den).checked_mul(i128::from(to.num))?;
        if c == 0 {
            return None;
        }
        let g = gcd_u128(b.unsigned_abs(), c.unsigned_abs()) as i128;
        let b_red = b / g;
        let c_red = c / g;
        let prod = i128::from(ticks).checked_mul(b_red)?;
        if prod % c_red != 0 {
            return None;
        }
        i64::try_from(prod / c_red).ok()
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn div_round_i128(num: i128, den: i128) -> i128 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

/// Supported foundational video container formats (distinct from codecs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Container {
    Mp4,
    Mov,
    Webm,
    /// Matroska is supported for input only.
    Mkv,
}

impl Container {
    pub const ALL: [Self; 4] = [Self::Mp4, Self::Mov, Self::Webm, Self::Mkv];
    pub const OUTPUTS: [Self; 3] = [Self::Mp4, Self::Mov, Self::Webm];

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Webm => "webm",
            Self::Mkv => "mkv",
        }
    }

    pub const fn muxer_name(self) -> &'static str {
        match self {
            Self::Mkv => "matroska",
            _ => self.extension(),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4",
            Self::Mov => "MOV",
            Self::Webm => "WebM",
            Self::Mkv => "Matroska",
        }
    }

    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "mp4" | "m4v" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "webm" => Some(Self::Webm),
            "mkv" => Some(Self::Mkv),
            _ => None,
        }
    }
}

impl fmt::Display for Container {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Explicit pixel format contract for uncompressed frames exchanged over the
/// streaming decode/process/encode boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FramePixelFormat {
    /// 8-bit packed interleaved RGB (3 bytes per pixel, row-major, no padding).
    /// Directly compatible with ResoGlide's Real-ESRGAN RGB8 tile pipeline.
    Rgb24,
}

impl FramePixelFormat {
    pub const fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Rgb24 => "rgb24",
        }
    }

    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb24 => 3,
        }
    }
}

/// Explicit contract describing a frame's dimensions and pixel layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameFormat {
    pub width: u32,
    pub height: u32,
    pub pixel_format: FramePixelFormat,
}

impl FrameFormat {
    pub const fn rgb24(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixel_format: FramePixelFormat::Rgb24,
        }
    }

    pub fn stride(&self) -> Option<usize> {
        usize::try_from(self.width)
            .ok()?
            .checked_mul(self.pixel_format.bytes_per_pixel())
    }

    pub fn byte_len(&self) -> Option<usize> {
        self.stride()?
            .checked_mul(usize::try_from(self.height).ok()?)
    }

    pub fn pixel_count(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    pub fn validate(&self, limits: &VideoLimits) -> std::result::Result<usize, VideoError> {
        if self.width == 0 || self.height == 0 {
            return Err(VideoError::FrameContract(
                "Frame dimensions must be non-zero".into(),
            ));
        }
        if self.width > limits.max_width || self.height > limits.max_height {
            return Err(VideoError::LimitExceeded(format!(
                "Video frame {}x{} exceeds side limit ({}x{})",
                self.width, self.height, limits.max_width, limits.max_height
            )));
        }
        if self.pixel_count() > limits.max_frame_pixels {
            return Err(VideoError::LimitExceeded(format!(
                "Video frame {}x{} ({} px) exceeds pixel limit ({})",
                self.width,
                self.height,
                self.pixel_count(),
                limits.max_frame_pixels
            )));
        }
        let bytes = self.byte_len().ok_or_else(|| {
            VideoError::LimitExceeded("Frame buffer byte size overflowed usize".into())
        })?;
        if bytes > limits.max_frame_bytes {
            return Err(VideoError::LimitExceeded(format!(
                "Single decoded frame ({bytes} bytes) exceeds frame buffer cap ({} bytes)",
                limits.max_frame_bytes
            )));
        }
        Ok(bytes)
    }
}

/// Ordering and presentation timestamp metadata attached to each streamed frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTimestamp {
    /// Zero-based sequential presentation index.
    pub index: u64,
    /// Presentation timestamp in `time_base` units, when known.
    pub pts: Option<i64>,
    /// Rational stream time base (seconds per tick).
    pub time_base: Rational,
    /// Frame duration in `time_base` units, when known.
    pub duration_ticks: Option<i64>,
    /// Presentation timestamp in seconds, when known.
    pub pts_secs: Option<f64>,
}

impl FrameTimestamp {
    pub fn from_pts(
        index: u64,
        pts: Option<i64>,
        time_base: Rational,
        duration_ticks: Option<i64>,
    ) -> Self {
        let pts_secs = pts.map(|t| time_base.ticks_to_secs(t));
        Self {
            index,
            pts,
            time_base,
            duration_ticks,
            pts_secs,
        }
    }
}

/// One uncompressed video frame following [`FrameFormat`] with exact length verification.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoFrame {
    pub format: FrameFormat,
    pub timestamp: FrameTimestamp,
    pub data: Vec<u8>,
}

impl VideoFrame {
    pub fn new(
        format: FrameFormat,
        timestamp: FrameTimestamp,
        data: Vec<u8>,
    ) -> std::result::Result<Self, VideoError> {
        let expected = format.byte_len().ok_or_else(|| {
            VideoError::FrameContract("Frame dimensions overflow buffer size".into())
        })?;
        if format.width == 0 || format.height == 0 {
            return Err(VideoError::FrameContract(
                "Frame dimensions must be non-zero".into(),
            ));
        }
        if data.len() != expected {
            return Err(VideoError::FrameContract(format!(
                "Frame buffer length mismatch for {}x{} {:?}: expected {expected} bytes, got {}",
                format.width,
                format.height,
                format.pixel_format,
                data.len()
            )));
        }
        Ok(Self {
            format,
            timestamp,
            data,
        })
    }

    /// Converts an `Rgb24` frame into `image::RgbImage` for reuse with ResoGlide's
    /// still-image enhancement engine without changing pixel layout.
    pub fn into_rgb_image(self) -> std::result::Result<image::RgbImage, VideoError> {
        match self.format.pixel_format {
            FramePixelFormat::Rgb24 => {
                image::RgbImage::from_raw(self.format.width, self.format.height, self.data)
                    .ok_or_else(|| {
                        VideoError::FrameContract("Failed to construct RgbImage from frame".into())
                    })
            }
        }
    }

    pub fn from_rgb_image(
        image: image::RgbImage,
        timestamp: FrameTimestamp,
    ) -> std::result::Result<Self, VideoError> {
        let format = FrameFormat::rgb24(image.width(), image.height());
        Self::new(format, timestamp, image.into_raw())
    }
}

/// Explicit resource, memory, storage and timeout bounds for video operations.
#[derive(Debug, Clone)]
pub struct VideoLimits {
    pub max_input_bytes: u64,
    pub max_width: u32,
    pub max_height: u32,
    pub max_frame_pixels: u64,
    pub max_frame_bytes: usize,
    pub max_duration_secs: f64,
    pub max_frames: u64,
    pub max_probe_output_bytes: usize,
    pub max_stderr_bytes: usize,
    pub probe_timeout: Duration,
    pub io_timeout: Duration,
    pub min_free_disk_bytes: u64,
    /// Hard cap on per-frame `FrameTimestamp` entries retained in memory for
    /// summaries/diagnostics so long videos never buffer timestamps unboundedly.
    pub max_buffered_timestamps: usize,
    /// Maximum allowed gap between two consecutive presentation timestamps
    /// before rejecting the timeline as a malformed timestamp discontinuity.
    pub max_frame_gap_secs: f64,
    /// Hard cap on checkpoint segments tracked per persistent job manifest.
    pub max_checkpoint_segments: u32,
    /// Hard cap on serialized job manifest size in bytes.
    pub max_manifest_bytes: u64,
    /// Default target frames per checkpoint segment (auto-scaled up when
    /// `total_frames / default_segment_frames > max_checkpoint_segments`).
    pub default_segment_frames: u64,
    /// Periodic disk-space recheck cadence during long-running enhancement.
    pub disk_recheck_interval_frames: u64,
}

impl Default for VideoLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: u64::MAX,    // No default video input size cap
            max_width: 7680,              // up to 8K side (bounded by max_frame_pixels)
            max_height: 7680,             // up to 8K side
            max_frame_pixels: 36_000_000, // aligns with still::MAX_OUTPUT (36 MP)
            max_frame_bytes: 128 << 20,   // 128 MiB single RGB24 frame cap
            max_duration_secs: MAX_VIDEO_SECONDS as f64, // 2 hours max per video
            max_frames: 500_000,          // source frame safety cap
            max_probe_output_bytes: 4 << 20, // 4 MiB ffprobe JSON / packet output cap
            max_stderr_bytes: 64 << 10,   // 64 KiB captured stderr cap
            probe_timeout: Duration::from_secs(15),
            io_timeout: Duration::from_secs(30),
            min_free_disk_bytes: 256 << 20, // 256 MiB free space reserve
            max_buffered_timestamps: 4096,  // bounded per-frame timestamp summary cap
            max_frame_gap_secs: 60.0,       // reject extreme malformed PTS jumps
            max_checkpoint_segments: 4096,  // bounded manifest segment count
            max_manifest_bytes: 2 << 20,    // 2 MiB manifest JSON hard cap
            default_segment_frames: 120,    // ~4s @ 30fps checkpoint granularity
            disk_recheck_interval_frames: 16,
        }
    }
}

/// Specific reasons an input video is rejected rather than silently misprocessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedReason {
    Hdr,
    HighBitDepth,
    Interlaced,
    UnsupportedColorSpace,
    AlphaChannel,
    MissingDecoder,
    NoVideoStream,
    AudioStreamPresent,
    VariableFrameRate,
    UnknownFrameRate,
    MalformedTiming,
}

impl fmt::Display for UnsupportedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hdr => f.write_str("HDR transfer/color volume is not supported yet"),
            Self::HighBitDepth => f.write_str("Video bit depth above 8-bit is not supported yet"),
            Self::Interlaced => f.write_str("Interlaced video is not supported yet"),
            Self::UnsupportedColorSpace => {
                f.write_str("Unsupported video color space is not handled yet")
            }
            Self::AlphaChannel => f.write_str("Video streams with alpha are not supported yet"),
            Self::MissingDecoder => f.write_str("Installed FFmpeg lacks a decoder for this codec"),
            Self::NoVideoStream => f.write_str("Input contains no decodable video stream"),
            Self::AudioStreamPresent => {
                f.write_str("Audio stream configuration is not supported in this mode")
            }
            Self::VariableFrameRate => f.write_str(
                "Variable frame rate (VFR) transport is not available in installed FFmpeg",
            ),
            Self::UnknownFrameRate => {
                f.write_str("Video frame timing could not be established reliably")
            }
            Self::MalformedTiming => {
                f.write_str("Video presentation timestamps are missing, non-monotonic or malformed")
            }
        }
    }
}

/// Structured, actionable error type for video discovery, probing and streaming.
#[derive(Debug)]
pub enum VideoError {
    RuntimeMissing(String),
    UntrustedExecutable(String),
    IncompatibleRuntime(String),
    InvalidInput(String),
    InvalidResolution(String),
    UnsupportedContainer(String),
    UnsupportedInput {
        reason: UnsupportedReason,
        detail: String,
    },
    UnsupportedOutputFormat(String),
    UnsupportedAudio(String),
    InvalidTiming(String),
    VerificationFailed(String),
    LimitExceeded(String),
    OutputExists(PathBuf),
    FrameContract(String),
    Inference(String),
    ProcessFailed {
        program: String,
        status: Option<i32>,
        stderr: String,
    },
    BrokenPipe(String),
    PrematureEof {
        expected: usize,
        actual: usize,
        frame_index: u64,
    },
    Timeout {
        operation: String,
        timeout_ms: u64,
    },
    InsufficientDiskSpace {
        path: PathBuf,
        available_bytes: u64,
        required_bytes: u64,
        recoverable: bool,
    },
    JobBusy(String),
    CorruptCheckpoint(String),
    RecoveryIncompatible(String),
    UnsupportedRecovery(String),
    UnsafeWorkspacePath(String),
    SavedForLater,
    Cancelled,
    Io(std::io::Error),
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RuntimeMissing(msg) => write!(f, "Video runtime missing: {msg}"),
            Self::UntrustedExecutable(msg) => write!(f, "Untrusted video executable: {msg}"),
            Self::IncompatibleRuntime(msg) => write!(f, "Incompatible FFmpeg runtime: {msg}"),
            Self::InvalidInput(msg) => write!(f, "Invalid video input: {msg}"),
            Self::InvalidResolution(msg) => write!(f, "Invalid video output resolution: {msg}"),
            Self::UnsupportedContainer(msg) => write!(f, "Unsupported video container: {msg}"),
            Self::UnsupportedInput { reason, detail } => {
                write!(f, "Unsupported video input ({reason}): {detail}")
            }
            Self::UnsupportedOutputFormat(msg) => {
                write!(f, "Unsupported video output format: {msg}")
            }
            Self::UnsupportedAudio(msg) => write!(f, "Unsupported audio configuration: {msg}"),
            Self::InvalidTiming(msg) => write!(f, "Invalid video timing: {msg}"),
            Self::VerificationFailed(msg) => {
                write!(f, "Output video verification failed: {msg}")
            }
            Self::LimitExceeded(msg) => write!(f, "Video limit exceeded: {msg}"),
            Self::OutputExists(path) => write!(
                f,
                "Choose a new filename; existing files are protected ({})",
                path.display()
            ),
            Self::FrameContract(msg) => write!(f, "Frame contract violation: {msg}"),
            Self::Inference(msg) => write!(f, "Video AI inference failed: {msg}"),
            Self::ProcessFailed {
                program,
                status,
                stderr,
            } => {
                let code = status
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "signal".to_string());
                if stderr.trim().is_empty() {
                    write!(f, "{program} failed (exit {code})")
                } else {
                    write!(f, "{program} failed (exit {code}): {}", stderr.trim())
                }
            }
            Self::BrokenPipe(msg) => write!(f, "Video stream pipe closed unexpectedly: {msg}"),
            Self::PrematureEof {
                expected,
                actual,
                frame_index,
            } => write!(
                f,
                "Truncated video frame {frame_index}: read {actual} of {expected} bytes before EOF"
            ),
            Self::Timeout {
                operation,
                timeout_ms,
            } => write!(f, "Video {operation} timed out after {timeout_ms} ms"),
            Self::InsufficientDiskSpace {
                path,
                available_bytes,
                required_bytes,
                recoverable,
            } => write!(
                f,
                "Insufficient free disk space at '{}' ({available_bytes} bytes available, need at least {required_bytes} bytes{})",
                path.display(),
                if *recoverable {
                    "; verified checkpoints preserved for resume"
                } else {
                    ""
                }
            ),
            Self::JobBusy(msg) => write!(f, "Video job is already running: {msg}"),
            Self::CorruptCheckpoint(msg) => write!(f, "Corrupt video checkpoint: {msg}"),
            Self::RecoveryIncompatible(msg) => {
                write!(f, "Video job cannot be resumed safely: {msg}")
            }
            Self::UnsupportedRecovery(msg) => {
                write!(f, "Checkpointed video recovery is not supported: {msg}")
            }
            Self::UnsafeWorkspacePath(msg) => write!(f, "Unsafe video workspace path: {msg}"),
            Self::SavedForLater => f.write_str("Video checkpoint saved"),
            Self::Cancelled => f.write_str("Cancelled"),
            Self::Io(err) => write!(f, "Video I/O error: {err}"),
        }
    }
}

impl std::error::Error for VideoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for VideoError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

pub(crate) fn check_cancelled() -> std::result::Result<(), VideoError> {
    crate::checkpoint().map_err(|_| VideoError::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_parsing_and_conversion() {
        assert_eq!(Rational::parse("30000/1001"), Rational::new(30000, 1001));
        assert_eq!(Rational::parse("25"), Rational::new(25, 1));
        assert_eq!(Rational::parse("0/0"), None);
        assert_eq!(Rational::parse("N/A"), None);
        assert_eq!(Rational::parse(""), None);
        let tb = Rational::new(1, 1000).unwrap();
        assert!((tb.ticks_to_secs(2500) - 2.5).abs() < 1e-9);
        assert_eq!(tb.ticks_to_nanos(2500), Some(2_500_000_000));

        // Exact integer rational rescaling prevents cumulative drift on 30000/1001.
        let src_tb = Rational::new(1, 51200).unwrap();
        let dst_tb = Rational::new(1, 1000).unwrap();
        assert_eq!(Rational::rescale_q_exact(2048, src_tb, dst_tb), Some(40));
        assert_eq!(Rational::rescale_q_exact(10240, src_tb, dst_tb), Some(200));
        assert_eq!(Rational::rescale_q_exact(1, src_tb, dst_tb), None);

        let ntsc_tb = Rational::new(1001, 30000).unwrap();
        let mp4_tb = Rational::new(1, 30000).unwrap();
        assert_eq!(
            Rational::rescale_q_exact(300, ntsc_tb, mp4_tb),
            Some(300_300)
        );
        assert_eq!(
            Rational::new(60000, 2002).unwrap().reduce(),
            Rational::new(30000, 1001).unwrap()
        );
    }

    #[test]
    fn frame_contract_validates_bounds_and_buffer_length() {
        let limits = VideoLimits::default();
        let fmt = FrameFormat::rgb24(16, 12);
        assert_eq!(fmt.stride(), Some(48));
        assert_eq!(fmt.byte_len(), Some(576));
        assert_eq!(fmt.validate(&limits).unwrap(), 576);

        let ts = FrameTimestamp::from_pts(0, Some(0), Rational::new(1, 30).unwrap(), Some(1));
        assert!(VideoFrame::new(fmt, ts, vec![0; 575]).is_err());
        let frame = VideoFrame::new(fmt, ts, vec![42; 576]).unwrap();
        let img = frame.into_rgb_image().unwrap();
        assert_eq!((img.width(), img.height()), (16, 12));
        let roundtrip = VideoFrame::from_rgb_image(img, ts).unwrap();
        assert_eq!(roundtrip.data.len(), 576);

        assert!(matches!(
            FrameFormat::rgb24(0, 12).validate(&limits),
            Err(VideoError::FrameContract(_))
        ));
        assert!(matches!(
            FrameFormat::rgb24(8000, 8000).validate(&limits),
            Err(VideoError::LimitExceeded(_))
        ));
    }
}
