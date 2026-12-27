//! Persistent local video job manifest schema, strict validation, atomic
//! updates and streaming SHA-256 integrity helpers (M4.4).
//!
//! Storage discipline:
//! - Stores only compact metadata required to verify and resume a job.
//! - Never stores complete videos or decoded frame pixel buffers in JSON.
//! - Enforces a strict byte cap (`VideoLimits::max_manifest_bytes`), bounded
//!   segment count (`VideoLimits::max_checkpoint_segments`) and atomic
//!   temp-file-plus-sync replacement.

use crate::{
    Denoise, provider,
    video::{
        AudioCodecPolicy, Container, Rational, StreamTransport, VideoError, VideoLimits,
        check_cancelled,
        probe::FrameRateMode,
        runtime::MediaAccelMode,
        workspace::{MANIFEST_FILE, VideoWorkspace},
    },
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// Source-cadence jobs remain readable by M4.4.
pub const VIDEO_JOB_SCHEMA_VERSION: u32 = 1;
/// Older readers must reject jobs that require a temporal assembly pass.
pub(super) const MOTION_SCHEMA: u32 = 2;
/// A decoder that ignores the trim could resume the wrong source frames.
pub(super) const EDIT_SCHEMA: u32 = 3;

const MAX_PROVIDER_TRANSITIONS: usize = 64;

/// Lifecycle state recorded in a persistent video job manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoJobState {
    Running,
    Finalizing,
    Interrupted,
    Resumable,
    Cancelled,
    Failed,
    Completed,
}

impl VideoJobState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Finalizing => "finalizing",
            Self::Interrupted => "interrupted",
            Self::Resumable => "resumable",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::Completed => "completed",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "running" => Some(Self::Running),
            "finalizing" => Some(Self::Finalizing),
            "interrupted" => Some(Self::Interrupted),
            "resumable" => Some(Self::Resumable),
            "cancelled" => Some(Self::Cancelled),
            "failed" => Some(Self::Failed),
            "completed" => Some(Self::Completed),
            _ => None,
        }
    }
}

/// Lossless, timestamp-preserving checkpoint segment codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointCodec {
    /// FFmpeg built-in LGPL-2.1 lossless FFV1 (`bgr0`, intra-only with slice CRC)
    /// inside an exact-timestamp NUT container.
    Ffv1Nut,
    /// Pure-Rust uncompressed RGB24 inside an exact-timestamp NUT container.
    RawNut,
}

impl CheckpointCodec {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ffv1Nut => "ffv1_nut",
            Self::RawNut => "raw_nut",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "ffv1_nut" => Some(Self::Ffv1Nut),
            "raw_nut" => Some(Self::RawNut),
            _ => None,
        }
    }

    pub const fn file_extension(self) -> &'static str {
        "nut"
    }
}

/// Policy governing execution provider changes across resumed segments or
/// mid-job provider fallback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ProviderResumePolicy {
    /// Allows provider changes while enforcing identical FP32 model bytes,
    /// tiling, scale, denoise and dimensions. The session diagnostics record
    /// the actual provider and any locally validated reduced precision.
    #[default]
    AllowVerifiedFp32Fallback,
    /// Requires identical processor preference and execution provider family
    /// across all segments; rejects resuming if the provider family changed.
    StrictSameProvider,
}

impl ProviderResumePolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AllowVerifiedFp32Fallback => "allow_verified_fp32_fallback",
            Self::StrictSameProvider => "strict_same_provider",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "allow_verified_fp32_fallback" => Some(Self::AllowVerifiedFp32Fallback),
            "strict_same_provider" => Some(Self::StrictSameProvider),
            _ => None,
        }
    }
}

/// Post-completion workspace cleanup behavior.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CleanupPolicy {
    /// Remove all temporary segment files after verified publication while
    /// retaining the compact completed `manifest.json`.
    #[default]
    CleanSegmentsKeepManifest,
    /// Remove the entire job temporary directory after verified publication.
    RemoveJobDirOnComplete,
    /// Retain segments and manifest for explicit inspection/testing cleanup.
    KeepAllForInspection,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceIdentity {
    pub path: PathBuf,
    pub file_size: u64,
    pub modified_unix_ms: Option<u64>,
    pub sha256: String,
    pub container: Container,
    pub primary_video_stream_index: usize,
    pub codec_name: String,
    pub display_width: u32,
    pub display_height: u32,
    pub rotation_degrees: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIdentity {
    pub model_id: String,
    pub model_sha256: String,
    pub model_bytes: u64,
    pub native_scale: u32,
    /// Precision of the stored ONNX model, independent of execution mode.
    pub precision: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnhancementSettings {
    pub scale: u32,
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub allow_stretch: bool,
    pub output_width: u32,
    pub output_height: u32,
    pub scaled_width: u32,
    pub scaled_height: u32,
    pub denoise: Denoise,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderTransition {
    pub at_segment_index: u32,
    pub at_frame_index: u64,
    pub from_provider: String,
    pub to_provider: String,
    pub reason: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionConfig {
    pub processor_preference: provider::Preference,
    pub provider_policy: ProviderResumePolicy,
    pub initial_provider: Option<String>,
    pub last_provider: Option<String>,
    pub provider_transitions: Vec<ProviderTransition>,
    pub fallback_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputConfig {
    pub output_path: PathBuf,
    pub container: Container,
    pub video_codec: String,
    pub video_encoder: String,
    pub output_pix_fmt: String,
    pub encoder_extra_args: Vec<String>,
    pub is_gpl_encoder: bool,
    pub prefer_lgpl: bool,
    pub accel_mode: MediaAccelMode,
    pub verify_output: bool,
    pub transport: StreamTransport,
    pub checkpoint_codec: CheckpointCodec,
    pub segment_max_frames: u64,
    pub interpolation: Option<super::FrameRateEnhancement>,
    pub edit: super::VideoEdit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioStreamFingerprint {
    pub source_stream_index: usize,
    pub source_audio_index: usize,
    pub source_codec: String,
    pub expected_output_codec: String,
    pub action_is_copy: bool,
    pub channels: Option<u32>,
    pub sample_rate: Option<u32>,
    pub language: Option<String>,
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioConfig {
    pub policy: AudioCodecPolicy,
    pub stream_count: usize,
    pub streams: Vec<AudioStreamFingerprint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceTimingInfo {
    pub source_time_base: Rational,
    pub source_r_frame_rate: Rational,
    pub source_avg_frame_rate: Rational,
    pub effective_frame_rate: Rational,
    pub frame_rate_mode: FrameRateMode,
    pub reliable_total_frames: Option<u64>,
    pub estimated_total_frames: Option<u64>,
    pub source_start_time_secs: Option<f64>,
    pub source_duration_secs: Option<f64>,
    pub first_packet_pts: Option<i64>,
    pub video_duration_ticks: Option<i64>,
}

/// Verified, immutable checkpoint segment recorded in the job manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedSegment {
    pub segment_index: u32,
    pub relative_path: String,
    pub codec: CheckpointCodec,
    pub start_frame_index: u64,
    pub frame_count: u64,
    pub first_pts: i64,
    pub last_pts: i64,
    pub last_duration_ticks: Option<i64>,
    pub time_base: Rational,
    pub byte_size: u64,
    pub sha256: String,
    pub boundary_input_frame_sha256: Option<String>,
    pub provider: String,
    pub completed_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceArtifactInfo {
    pub job_dir_name: String,
    pub total_checkpoint_bytes: u64,
    pub encoding_complete: bool,
    pub expected_final_sha256: Option<String>,
    pub expected_final_bytes: Option<u64>,
}

/// Complete persistent video job manifest stored locally inside the dedicated
/// video workspace.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoJobManifest {
    pub schema_version: u32,
    pub job_id: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub source: SourceIdentity,
    pub model: ModelIdentity,
    pub enhancement: EnhancementSettings,
    pub execution: ExecutionConfig,
    pub output: OutputConfig,
    pub audio: AudioConfig,
    pub timing: SourceTimingInfo,
    pub segments: Vec<CompletedSegment>,
    pub workspace: WorkspaceArtifactInfo,
    pub state: VideoJobState,
    pub recovery_eligible: bool,
    pub last_error: Option<String>,
    pub accumulated_inference_ms: u64,
    pub recovered_runs: u32,
}

impl VideoJobManifest {
    pub fn completed_frames(&self) -> u64 {
        self.segments.iter().map(|s| s.frame_count).sum()
    }

    pub fn last_verified_pts(&self) -> Option<i64> {
        self.segments.last().map(|s| s.last_pts)
    }

    /// Validates all structural, security and timeline invariants of the
    /// manifest. Fails closed with `CorruptCheckpoint` on any violation.
    pub fn validate(&self, limits: &VideoLimits) -> Result<(), VideoError> {
        self.output
            .edit
            .check_mode(self.output.interpolation)
            .map_err(|e| VideoError::CorruptCheckpoint(e.to_string()))?;
        let expected = if self.output.edit.is_active() {
            EDIT_SCHEMA
        } else if self.output.interpolation.is_some() {
            MOTION_SCHEMA
        } else {
            VIDEO_JOB_SCHEMA_VERSION
        };
        if self.schema_version != expected {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Unsupported video job manifest schema version {} (expected {})",
                self.schema_version, expected
            )));
        }
        VideoWorkspace::validate_job_id(&self.job_id)
            .map_err(|e| VideoError::CorruptCheckpoint(e.to_string()))?;

        if !self.source.path.is_absolute() {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest source path must be absolute".into(),
            ));
        }
        if !self.output.output_path.is_absolute() {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest output path must be absolute".into(),
            ));
        }
        if !is_valid_sha256(&self.source.sha256) {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest source SHA-256 is malformed".into(),
            ));
        }
        if self.model.model_id.is_empty()
            || !is_valid_sha256(&self.model.model_sha256)
            || self.model.precision != "fp32"
        {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest model identity or FP32 precision field is invalid".into(),
            ));
        }
        if !matches!(self.enhancement.scale, 2 | 4)
            || self.enhancement.output_width == 0
            || self.enhancement.output_height == 0
            || self.enhancement.scaled_width == 0
            || self.enhancement.scaled_height == 0
        {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest enhancement settings contain invalid scale or dimensions".into(),
            ));
        }
        if !self.timing.source_time_base.is_valid() || !self.timing.effective_frame_rate.is_valid()
        {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest source timing contains invalid rational time_base or frame rate".into(),
            ));
        }
        if self.output.segment_max_frames == 0 {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest segment_max_frames must be positive".into(),
            ));
        }
        if self.segments.len() > limits.max_checkpoint_segments as usize {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Manifest segment count {} exceeds limit {}",
                self.segments.len(),
                limits.max_checkpoint_segments
            )));
        }
        if self.execution.provider_transitions.len() > MAX_PROVIDER_TRANSITIONS {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Manifest provider transitions {} exceed cap {MAX_PROVIDER_TRANSITIONS}",
                self.execution.provider_transitions.len()
            )));
        }
        if self.workspace.job_dir_name != format!("job-{}", self.job_id) {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest job_dir_name does not match job_id".into(),
            ));
        }
        if let Some(ref h) = self.workspace.expected_final_sha256
            && !is_valid_sha256(h)
        {
            return Err(VideoError::CorruptCheckpoint(
                "Manifest expected_final_sha256 is malformed".into(),
            ));
        }

        let mut expected_start = 0u64;
        let mut prev_last_pts: Option<i64> = None;
        for (idx, seg) in self.segments.iter().enumerate() {
            if seg.segment_index as usize != idx {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Non-contiguous segment index {} at position {idx}",
                    seg.segment_index
                )));
            }
            if seg.start_frame_index != expected_start {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} start_frame_index {} does not match expected {expected_start}",
                    seg.start_frame_index
                )));
            }
            if seg.frame_count == 0 {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} has zero frames"
                )));
            }
            if seg.first_pts > seg.last_pts {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} has inverted PTS range ({} > {})",
                    seg.first_pts, seg.last_pts
                )));
            }
            if let Some(prev) = prev_last_pts
                && seg.first_pts <= prev
            {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} PTS ({}) is not strictly greater than previous segment last PTS ({prev})",
                    seg.first_pts
                )));
            }
            if !seg.time_base.is_valid() {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} has invalid rational time_base"
                )));
            }
            if !is_valid_sha256(&seg.sha256) {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} has malformed SHA-256"
                )));
            }
            if let Some(ref bh) = seg.boundary_input_frame_sha256
                && !is_valid_sha256(bh)
            {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} has malformed boundary_input_frame_sha256"
                )));
            }
            if seg.relative_path.is_empty()
                || seg.relative_path.contains('/')
                || seg.relative_path.contains('\\')
                || seg.relative_path.contains("..")
                || seg.relative_path.contains(':')
            {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {idx} contains unsafe relative_path '{}'",
                    seg.relative_path
                )));
            }
            expected_start = expected_start.checked_add(seg.frame_count).ok_or_else(|| {
                VideoError::CorruptCheckpoint("Manifest frame count overflowed u64".into())
            })?;
            prev_last_pts = Some(seg.last_pts);
        }

        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        let mut root = Map::new();
        root.insert("schema_version".into(), Value::from(self.schema_version));
        root.insert("job_id".into(), Value::from(self.job_id.clone()));
        root.insert("created_at_ms".into(), Value::from(self.created_at_ms));
        root.insert("updated_at_ms".into(), Value::from(self.updated_at_ms));
        root.insert("source".into(), source_to_json(&self.source));
        root.insert("model".into(), model_to_json(&self.model));
        root.insert("enhancement".into(), enhancement_to_json(&self.enhancement));
        root.insert("execution".into(), execution_to_json(&self.execution));
        root.insert("output".into(), output_to_json(&self.output));
        root.insert("audio".into(), audio_to_json(&self.audio));
        root.insert("timing".into(), timing_to_json(&self.timing));
        root.insert(
            "segments".into(),
            Value::Array(self.segments.iter().map(segment_to_json).collect()),
        );
        root.insert("workspace".into(), workspace_info_to_json(&self.workspace));
        root.insert("state".into(), Value::from(self.state.as_str()));
        root.insert(
            "recovery_eligible".into(),
            Value::from(self.recovery_eligible),
        );
        root.insert(
            "last_error".into(),
            self.last_error
                .as_ref()
                .map(|s| Value::from(s.clone()))
                .unwrap_or(Value::Null),
        );
        root.insert(
            "accumulated_inference_ms".into(),
            Value::from(self.accumulated_inference_ms),
        );
        root.insert("recovered_runs".into(), Value::from(self.recovered_runs));
        Value::Object(root)
    }

    pub fn from_json_value(value: &Value) -> Result<Self, VideoError> {
        let obj = req_obj(value, "root")?;
        let schema_version = req_u32(obj, "schema_version")?;
        if !matches!(
            schema_version,
            VIDEO_JOB_SCHEMA_VERSION | MOTION_SCHEMA | EDIT_SCHEMA
        ) {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Unsupported video job manifest schema version {schema_version}"
            )));
        }
        Ok(Self {
            schema_version,
            job_id: req_string(obj, "job_id")?,
            created_at_ms: req_u64(obj, "created_at_ms")?,
            updated_at_ms: req_u64(obj, "updated_at_ms")?,
            source: source_from_json(req_field(obj, "source")?)?,
            model: model_from_json(req_field(obj, "model")?)?,
            enhancement: enhancement_from_json(req_field(obj, "enhancement")?)?,
            execution: execution_from_json(req_field(obj, "execution")?)?,
            output: output_from_json(req_field(obj, "output")?)?,
            audio: audio_from_json(req_field(obj, "audio")?)?,
            timing: timing_from_json(req_field(obj, "timing")?)?,
            segments: req_array(obj, "segments")?
                .iter()
                .map(segment_from_json)
                .collect::<Result<Vec<_>, _>>()?,
            workspace: workspace_info_from_json(req_field(obj, "workspace")?)?,
            state: VideoJobState::parse(&req_string(obj, "state")?).ok_or_else(|| {
                VideoError::CorruptCheckpoint("Invalid job state in manifest".into())
            })?,
            recovery_eligible: req_bool(obj, "recovery_eligible")?,
            last_error: opt_string(obj, "last_error")?,
            accumulated_inference_ms: req_u64(obj, "accumulated_inference_ms")?,
            recovered_runs: req_u32(obj, "recovered_runs")?,
        })
    }
}

/// Atomically writes and syncs `manifest.json` inside `job_dir`. Does not
/// abort on user cancellation so terminal `Cancelled`/`Resumable`/`Failed`
/// states are reliably persisted.
pub fn save_manifest_atomic(
    job_dir: &Path,
    manifest: &VideoJobManifest,
    limits: &VideoLimits,
) -> Result<(), VideoError> {
    manifest.validate(limits)?;
    let json_val = manifest.to_json_value();
    let bytes = serde_json::to_vec(&json_val)
        .map_err(|e| VideoError::CorruptCheckpoint(format!("Failed to serialize manifest: {e}")))?;
    if bytes.len() as u64 > limits.max_manifest_bytes {
        return Err(VideoError::LimitExceeded(format!(
            "Video job manifest ({} bytes) exceeds cap ({} bytes)",
            bytes.len(),
            limits.max_manifest_bytes
        )));
    }

    let manifest_path = VideoWorkspace::safe_join_file(job_dir, MANIFEST_FILE)?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".manifest.json.tmp-")
        .tempfile_in(job_dir)?;
    tmp.write_all(&bytes)?;
    tmp.as_file().sync_all()?;

    #[cfg(windows)]
    {
        let mut current = tmp;
        for attempt in 0..4 {
            match current.persist(&manifest_path) {
                Ok(_) => return Ok(()),
                Err(pe) if pe.error.kind() == ErrorKind::PermissionDenied && attempt < 3 => {
                    current = pe.file;
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                Err(pe) => return Err(VideoError::Io(pe.error)),
            }
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        tmp.persist(&manifest_path)
            .map_err(|e| VideoError::Io(e.error))?;
        #[cfg(unix)]
        {
            if let Ok(dir_file) = File::open(job_dir) {
                let _ = dir_file.sync_all();
            }
        }
        Ok(())
    }
}

/// Loads, bounds-checks and strictly validates `manifest.json` from `job_dir`.
pub fn load_manifest(job_dir: &Path, limits: &VideoLimits) -> Result<VideoJobManifest, VideoError> {
    let manifest_path = VideoWorkspace::safe_join_file(job_dir, MANIFEST_FILE)?;
    let meta = fs::symlink_metadata(&manifest_path).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            VideoError::CorruptCheckpoint(format!(
                "Job manifest missing at '{}'",
                manifest_path.display()
            ))
        } else {
            VideoError::Io(e)
        }
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(VideoError::CorruptCheckpoint(format!(
            "Job manifest '{}' is not a regular file",
            manifest_path.display()
        )));
    }
    if meta.len() > limits.max_manifest_bytes {
        return Err(VideoError::CorruptCheckpoint(format!(
            "Job manifest ({} bytes) exceeds maximum allowed size ({} bytes)",
            meta.len(),
            limits.max_manifest_bytes
        )));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    File::open(&manifest_path)?
        .take(limits.max_manifest_bytes + 1)
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > limits.max_manifest_bytes {
        return Err(VideoError::CorruptCheckpoint(
            "Job manifest exceeded maximum allowed size while reading".into(),
        ));
    }
    let parsed: Value = serde_json::from_slice(&buf).map_err(|e| {
        VideoError::CorruptCheckpoint(format!("Job manifest JSON is corrupted: {e}"))
    })?;
    let manifest = VideoJobManifest::from_json_value(&parsed)?;
    manifest.validate(limits)?;
    Ok(manifest)
}

/// Computes lowercase hex SHA-256 and exact byte length of a file in 64 KiB
/// streaming chunks, checking user cancellation between chunks.
pub fn sha256_file_streaming(path: &Path) -> Result<(String, u64), VideoError> {
    sha256_file_streaming_inner(path, true)
}

/// Same as [`sha256_file_streaming`], without aborting on cancellation.
pub fn sha256_file_streaming_uninterruptible(path: &Path) -> Result<(String, u64), VideoError> {
    sha256_file_streaming_inner(path, false)
}

fn sha256_file_streaming_inner(
    path: &Path,
    check_cancel: bool,
) -> Result<(String, u64), VideoError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        if check_cancel {
            check_cancelled()?;
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((format!("{:x}", hasher.finalize()), total))
}

impl VideoWorkspace {
    pub fn relink_source(
        &self,
        id: &str,
        path: &Path,
        limits: &VideoLimits,
    ) -> Result<VideoJobManifest, VideoError> {
        let dir = self.job_dir(id)?;
        let _lock = self.acquire_execution_lock(id)?;
        let mut m = load_manifest(&dir, limits)?;
        let meta = fs::symlink_metadata(path)?;
        if m.job_id != id
            || !path.is_absolute()
            || !meta.is_file()
            || matches!(m.state, VideoJobState::Completed | VideoJobState::Cancelled)
            || meta.len() != m.source.file_size
            || sha256_file_streaming(path)?.0 != m.source.sha256
        {
            return Err(VideoError::CorruptCheckpoint(
                "Source content does not match this job".into(),
            ));
        }
        m.source.path = path.to_path_buf();
        m.source.modified_unix_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);
        m.updated_at_ms = unix_now_ms();
        save_manifest_atomic(&dir, &m, limits)?;
        Ok(m)
    }
}

/// Computes lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// Current Unix wall-clock timestamp in milliseconds.
pub fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

// --- JSON serialization helpers ---

fn container_from_str(s: &str) -> Result<Container, VideoError> {
    Container::from_extension(s).ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Unknown container '{s}' in manifest"))
    })
}

fn denoise_to_str(d: Denoise) -> &'static str {
    match d {
        Denoise::Off => "off",
        Denoise::Moderate => "moderate",
        Denoise::Strong => "strong",
    }
}

fn denoise_from_str(s: &str) -> Result<Denoise, VideoError> {
    match s.trim() {
        "off" => Ok(Denoise::Off),
        "moderate" => Ok(Denoise::Moderate),
        "strong" => Ok(Denoise::Strong),
        _ => Err(VideoError::CorruptCheckpoint(format!(
            "Unknown denoise level '{s}' in manifest"
        ))),
    }
}

fn accel_mode_to_str(m: MediaAccelMode) -> &'static str {
    use crate::video::runtime::HwAccelKind;
    match m {
        MediaAccelMode::Automatic => "auto",
        MediaAccelMode::CpuOnly => "cpu_only",
        MediaAccelMode::PreferHardware(HwAccelKind::VideoToolbox) => "hw_videotoolbox",
        MediaAccelMode::PreferHardware(HwAccelKind::NvidiaNvdecNvenc) => "hw_nvidia",
        MediaAccelMode::PreferHardware(HwAccelKind::AmdAmf) => "hw_amf",
        MediaAccelMode::PreferHardware(HwAccelKind::IntelQsv) => "hw_qsv",
        MediaAccelMode::PreferHardware(HwAccelKind::VaApi) => "hw_vaapi",
    }
}

fn accel_mode_from_str(s: &str) -> Result<MediaAccelMode, VideoError> {
    use crate::video::runtime::HwAccelKind;
    match s.trim() {
        "auto" => Ok(MediaAccelMode::Automatic),
        "cpu_only" => Ok(MediaAccelMode::CpuOnly),
        "hw_videotoolbox" => Ok(MediaAccelMode::PreferHardware(HwAccelKind::VideoToolbox)),
        "hw_nvidia" => Ok(MediaAccelMode::PreferHardware(
            HwAccelKind::NvidiaNvdecNvenc,
        )),
        "hw_amf" => Ok(MediaAccelMode::PreferHardware(HwAccelKind::AmdAmf)),
        "hw_qsv" => Ok(MediaAccelMode::PreferHardware(HwAccelKind::IntelQsv)),
        "hw_vaapi" => Ok(MediaAccelMode::PreferHardware(HwAccelKind::VaApi)),
        _ => Err(VideoError::CorruptCheckpoint(format!(
            "Unknown accel_mode '{s}' in manifest"
        ))),
    }
}

fn transport_to_str(t: StreamTransport) -> &'static str {
    match t {
        StreamTransport::Auto => "auto",
        StreamTransport::Nut => "nut",
        StreamTransport::RawVideo => "rawvideo",
    }
}

fn transport_from_str(s: &str) -> Result<StreamTransport, VideoError> {
    match s.trim() {
        "auto" => Ok(StreamTransport::Auto),
        "nut" => Ok(StreamTransport::Nut),
        "rawvideo" => Ok(StreamTransport::RawVideo),
        _ => Err(VideoError::CorruptCheckpoint(format!(
            "Unknown transport '{s}' in manifest"
        ))),
    }
}

fn audio_policy_to_str(p: AudioCodecPolicy) -> &'static str {
    match p {
        AudioCodecPolicy::PreserveOrTranscode => "preserve_or_transcode",
        AudioCodecPolicy::CopyOnly => "copy_only",
    }
}

fn audio_policy_from_str(s: &str) -> Result<AudioCodecPolicy, VideoError> {
    match s.trim() {
        "preserve_or_transcode" => Ok(AudioCodecPolicy::PreserveOrTranscode),
        "copy_only" => Ok(AudioCodecPolicy::CopyOnly),
        _ => Err(VideoError::CorruptCheckpoint(format!(
            "Unknown audio policy '{s}' in manifest"
        ))),
    }
}

fn frame_rate_mode_to_str(m: FrameRateMode) -> &'static str {
    match m {
        FrameRateMode::Constant => "constant",
        FrameRateMode::Variable => "variable",
        FrameRateMode::Unknown => "unknown",
    }
}

fn frame_rate_mode_from_str(s: &str) -> Result<FrameRateMode, VideoError> {
    match s.trim() {
        "constant" => Ok(FrameRateMode::Constant),
        "variable" => Ok(FrameRateMode::Variable),
        "unknown" => Ok(FrameRateMode::Unknown),
        _ => Err(VideoError::CorruptCheckpoint(format!(
            "Unknown frame_rate_mode '{s}' in manifest"
        ))),
    }
}

fn rational_to_json(r: Rational) -> Value {
    let mut m = Map::new();
    m.insert("num".into(), Value::from(r.num));
    m.insert("den".into(), Value::from(r.den));
    Value::Object(m)
}

fn rational_from_json(v: &Value) -> Result<Rational, VideoError> {
    let o = req_obj(v, "rational")?;
    let num = req_u64(o, "num")?;
    let den = req_u64(o, "den")?;
    Rational::new(num, den).ok_or_else(|| {
        VideoError::CorruptCheckpoint("Rational denominator in manifest must be non-zero".into())
    })
}

fn source_to_json(s: &SourceIdentity) -> Value {
    let mut m = Map::new();
    m.insert(
        "path".into(),
        Value::from(s.path.to_string_lossy().as_ref()),
    );
    m.insert("file_size".into(), Value::from(s.file_size));
    m.insert(
        "modified_unix_ms".into(),
        s.modified_unix_ms.map(Value::from).unwrap_or(Value::Null),
    );
    m.insert("sha256".into(), Value::from(s.sha256.clone()));
    m.insert("container".into(), Value::from(s.container.extension()));
    m.insert(
        "primary_video_stream_index".into(),
        Value::from(s.primary_video_stream_index as u64),
    );
    m.insert("codec_name".into(), Value::from(s.codec_name.clone()));
    m.insert("display_width".into(), Value::from(s.display_width));
    m.insert("display_height".into(), Value::from(s.display_height));
    m.insert("rotation_degrees".into(), Value::from(s.rotation_degrees));
    Value::Object(m)
}

fn source_from_json(v: &Value) -> Result<SourceIdentity, VideoError> {
    let o = req_obj(v, "source")?;
    Ok(SourceIdentity {
        path: PathBuf::from(req_string(o, "path")?),
        file_size: req_u64(o, "file_size")?,
        modified_unix_ms: opt_u64(o, "modified_unix_ms")?,
        sha256: req_string(o, "sha256")?,
        container: container_from_str(&req_string(o, "container")?)?,
        primary_video_stream_index: req_u64(o, "primary_video_stream_index")? as usize,
        codec_name: req_string(o, "codec_name")?,
        display_width: req_u32(o, "display_width")?,
        display_height: req_u32(o, "display_height")?,
        rotation_degrees: req_i32(o, "rotation_degrees")?,
    })
}

fn model_to_json(m_id: &ModelIdentity) -> Value {
    let mut m = Map::new();
    m.insert("model_id".into(), Value::from(m_id.model_id.clone()));
    m.insert(
        "model_sha256".into(),
        Value::from(m_id.model_sha256.clone()),
    );
    m.insert("model_bytes".into(), Value::from(m_id.model_bytes));
    m.insert("native_scale".into(), Value::from(m_id.native_scale));
    m.insert("precision".into(), Value::from(m_id.precision.clone()));
    Value::Object(m)
}

fn model_from_json(v: &Value) -> Result<ModelIdentity, VideoError> {
    let o = req_obj(v, "model")?;
    Ok(ModelIdentity {
        model_id: req_string(o, "model_id")?,
        model_sha256: req_string(o, "model_sha256")?,
        model_bytes: req_u64(o, "model_bytes")?,
        native_scale: req_u32(o, "native_scale")?,
        precision: req_string(o, "precision")?,
    })
}

fn enhancement_to_json(e: &EnhancementSettings) -> Value {
    let mut m = Map::new();
    m.insert("scale".into(), Value::from(e.scale));
    m.insert(
        "target_width".into(),
        e.target_width.map(Value::from).unwrap_or(Value::Null),
    );
    m.insert(
        "target_height".into(),
        e.target_height.map(Value::from).unwrap_or(Value::Null),
    );
    m.insert("allow_stretch".into(), Value::from(e.allow_stretch));
    m.insert("output_width".into(), Value::from(e.output_width));
    m.insert("output_height".into(), Value::from(e.output_height));
    m.insert("scaled_width".into(), Value::from(e.scaled_width));
    m.insert("scaled_height".into(), Value::from(e.scaled_height));
    m.insert("denoise".into(), Value::from(denoise_to_str(e.denoise)));
    Value::Object(m)
}

fn enhancement_from_json(v: &Value) -> Result<EnhancementSettings, VideoError> {
    let o = req_obj(v, "enhancement")?;
    Ok(EnhancementSettings {
        scale: req_u32(o, "scale")?,
        target_width: opt_u32(o, "target_width")?,
        target_height: opt_u32(o, "target_height")?,
        allow_stretch: req_bool(o, "allow_stretch")?,
        output_width: req_u32(o, "output_width")?,
        output_height: req_u32(o, "output_height")?,
        scaled_width: req_u32(o, "scaled_width")?,
        scaled_height: req_u32(o, "scaled_height")?,
        denoise: denoise_from_str(&req_string(o, "denoise")?)?,
    })
}

fn transition_to_json(t: &ProviderTransition) -> Value {
    let mut m = Map::new();
    m.insert("at_segment_index".into(), Value::from(t.at_segment_index));
    m.insert("at_frame_index".into(), Value::from(t.at_frame_index));
    m.insert("from_provider".into(), Value::from(t.from_provider.clone()));
    m.insert("to_provider".into(), Value::from(t.to_provider.clone()));
    m.insert("reason".into(), Value::from(t.reason.clone()));
    m.insert("timestamp_ms".into(), Value::from(t.timestamp_ms));
    Value::Object(m)
}

fn transition_from_json(v: &Value) -> Result<ProviderTransition, VideoError> {
    let o = req_obj(v, "provider_transition")?;
    Ok(ProviderTransition {
        at_segment_index: req_u32(o, "at_segment_index")?,
        at_frame_index: req_u64(o, "at_frame_index")?,
        from_provider: req_string(o, "from_provider")?,
        to_provider: req_string(o, "to_provider")?,
        reason: req_string(o, "reason")?,
        timestamp_ms: req_u64(o, "timestamp_ms")?,
    })
}

fn execution_to_json(e: &ExecutionConfig) -> Value {
    let mut m = Map::new();
    m.insert(
        "processor_preference".into(),
        Value::from(e.processor_preference.as_str()),
    );
    m.insert(
        "provider_policy".into(),
        Value::from(e.provider_policy.as_str()),
    );
    m.insert(
        "initial_provider".into(),
        e.initial_provider
            .as_ref()
            .map(|s| Value::from(s.clone()))
            .unwrap_or(Value::Null),
    );
    m.insert(
        "last_provider".into(),
        e.last_provider
            .as_ref()
            .map(|s| Value::from(s.clone()))
            .unwrap_or(Value::Null),
    );
    m.insert(
        "provider_transitions".into(),
        Value::Array(
            e.provider_transitions
                .iter()
                .map(transition_to_json)
                .collect(),
        ),
    );
    m.insert("fallback_count".into(), Value::from(e.fallback_count));
    Value::Object(m)
}

fn execution_from_json(v: &Value) -> Result<ExecutionConfig, VideoError> {
    let o = req_obj(v, "execution")?;
    let pref_str = req_string(o, "processor_preference")?;
    let processor_preference = provider::Preference::parse(&pref_str).ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Invalid processor_preference '{pref_str}'"))
    })?;
    let pol_str = req_string(o, "provider_policy")?;
    let provider_policy = ProviderResumePolicy::parse(&pol_str).ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Invalid provider_policy '{pol_str}'"))
    })?;
    Ok(ExecutionConfig {
        processor_preference,
        provider_policy,
        initial_provider: opt_string(o, "initial_provider")?,
        last_provider: opt_string(o, "last_provider")?,
        provider_transitions: req_array(o, "provider_transitions")?
            .iter()
            .map(transition_from_json)
            .collect::<Result<Vec<_>, _>>()?,
        fallback_count: req_u32(o, "fallback_count")?,
    })
}

fn output_to_json(o_cfg: &OutputConfig) -> Value {
    let mut m = Map::new();
    m.insert(
        "output_path".into(),
        Value::from(o_cfg.output_path.to_string_lossy().as_ref()),
    );
    m.insert("container".into(), Value::from(o_cfg.container.extension()));
    m.insert("video_codec".into(), Value::from(o_cfg.video_codec.clone()));
    m.insert(
        "video_encoder".into(),
        Value::from(o_cfg.video_encoder.clone()),
    );
    m.insert(
        "output_pix_fmt".into(),
        Value::from(o_cfg.output_pix_fmt.clone()),
    );
    m.insert(
        "encoder_extra_args".into(),
        Value::Array(
            o_cfg
                .encoder_extra_args
                .iter()
                .map(|s| Value::from(s.clone()))
                .collect(),
        ),
    );
    m.insert("is_gpl_encoder".into(), Value::from(o_cfg.is_gpl_encoder));
    m.insert("prefer_lgpl".into(), Value::from(o_cfg.prefer_lgpl));
    m.insert(
        "accel_mode".into(),
        Value::from(accel_mode_to_str(o_cfg.accel_mode)),
    );
    m.insert("verify_output".into(), Value::from(o_cfg.verify_output));
    m.insert(
        "transport".into(),
        Value::from(transport_to_str(o_cfg.transport)),
    );
    m.insert(
        "checkpoint_codec".into(),
        Value::from(o_cfg.checkpoint_codec.as_str()),
    );
    m.insert(
        "segment_max_frames".into(),
        Value::from(o_cfg.segment_max_frames),
    );
    if o_cfg.edit.is_active() {
        m.insert(
            "edit".into(),
            serde_json::json!({
                "start_ms": o_cfg.edit.start_ms,
                "end_ms": o_cfg.edit.end_ms,
                "slow": o_cfg.edit.slow,
            }),
        );
    }
    if let Some(mode) = o_cfg.interpolation {
        m.insert("interpolation".into(), Value::from(mode.key()));
    }
    Value::Object(m)
}

fn output_from_json(v: &Value) -> Result<OutputConfig, VideoError> {
    let o = req_obj(v, "output")?;
    let mut extra_args = Vec::new();
    for item in req_array(o, "encoder_extra_args")? {
        let s = item.as_str().ok_or_else(|| {
            VideoError::CorruptCheckpoint("encoder_extra_args must contain strings".into())
        })?;
        extra_args.push(s.to_string());
    }
    let ck_str = req_string(o, "checkpoint_codec")?;
    let checkpoint_codec = CheckpointCodec::parse(&ck_str).ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Invalid checkpoint_codec '{ck_str}'"))
    })?;
    Ok(OutputConfig {
        output_path: PathBuf::from(req_string(o, "output_path")?),
        container: container_from_str(&req_string(o, "container")?)?,
        video_codec: req_string(o, "video_codec")?,
        video_encoder: req_string(o, "video_encoder")?,
        output_pix_fmt: req_string(o, "output_pix_fmt")?,
        encoder_extra_args: extra_args,
        is_gpl_encoder: req_bool(o, "is_gpl_encoder")?,
        prefer_lgpl: req_bool(o, "prefer_lgpl")?,
        accel_mode: accel_mode_from_str(&req_string(o, "accel_mode")?)?,
        verify_output: req_bool(o, "verify_output")?,
        transport: transport_from_str(&req_string(o, "transport")?)?,
        checkpoint_codec,
        segment_max_frames: req_u64(o, "segment_max_frames")?,
        edit: if let Some(edit) = o.get("edit") {
            let edit = req_obj(edit, "edit")?;
            req_field(edit, "end_ms")?;
            super::VideoEdit {
                start_ms: req_u64(edit, "start_ms")?,
                end_ms: opt_u64(edit, "end_ms")?,
                slow: u8::try_from(req_u64(edit, "slow")?).map_err(|_| {
                    VideoError::CorruptCheckpoint("Invalid slow motion factor".into())
                })?,
            }
        } else {
            super::VideoEdit::default()
        },
        interpolation: o
            .get("interpolation")
            .map(|_| super::FrameRateEnhancement::parse(&req_string(o, "interpolation")?))
            .transpose()?,
    })
}

fn audio_stream_to_json(a: &AudioStreamFingerprint) -> Value {
    let mut m = Map::new();
    m.insert(
        "source_stream_index".into(),
        Value::from(a.source_stream_index as u64),
    );
    m.insert(
        "source_audio_index".into(),
        Value::from(a.source_audio_index as u64),
    );
    m.insert("source_codec".into(), Value::from(a.source_codec.clone()));
    m.insert(
        "expected_output_codec".into(),
        Value::from(a.expected_output_codec.clone()),
    );
    m.insert("action_is_copy".into(), Value::from(a.action_is_copy));
    m.insert(
        "channels".into(),
        a.channels.map(Value::from).unwrap_or(Value::Null),
    );
    m.insert(
        "sample_rate".into(),
        a.sample_rate.map(Value::from).unwrap_or(Value::Null),
    );
    m.insert(
        "language".into(),
        a.language
            .as_ref()
            .map(|s| Value::from(s.clone()))
            .unwrap_or(Value::Null),
    );
    m.insert(
        "title".into(),
        a.title
            .as_ref()
            .map(|s| Value::from(s.clone()))
            .unwrap_or(Value::Null),
    );
    Value::Object(m)
}

fn audio_stream_from_json(v: &Value) -> Result<AudioStreamFingerprint, VideoError> {
    let o = req_obj(v, "audio_stream")?;
    Ok(AudioStreamFingerprint {
        source_stream_index: req_u64(o, "source_stream_index")? as usize,
        source_audio_index: req_u64(o, "source_audio_index")? as usize,
        source_codec: req_string(o, "source_codec")?,
        expected_output_codec: req_string(o, "expected_output_codec")?,
        action_is_copy: req_bool(o, "action_is_copy")?,
        channels: opt_u32(o, "channels")?,
        sample_rate: opt_u32(o, "sample_rate")?,
        language: opt_string(o, "language")?,
        title: opt_string(o, "title")?,
    })
}

fn audio_to_json(a: &AudioConfig) -> Value {
    let mut m = Map::new();
    m.insert("policy".into(), Value::from(audio_policy_to_str(a.policy)));
    m.insert("stream_count".into(), Value::from(a.stream_count as u64));
    m.insert(
        "streams".into(),
        Value::Array(a.streams.iter().map(audio_stream_to_json).collect()),
    );
    Value::Object(m)
}

fn audio_from_json(v: &Value) -> Result<AudioConfig, VideoError> {
    let o = req_obj(v, "audio")?;
    let streams = req_array(o, "streams")?
        .iter()
        .map(audio_stream_from_json)
        .collect::<Result<Vec<_>, _>>()?;
    let stream_count = req_u64(o, "stream_count")? as usize;
    if stream_count != streams.len() {
        return Err(VideoError::CorruptCheckpoint(format!(
            "Manifest audio stream_count ({stream_count}) does not match streams length ({})",
            streams.len()
        )));
    }
    Ok(AudioConfig {
        policy: audio_policy_from_str(&req_string(o, "policy")?)?,
        stream_count,
        streams,
    })
}

fn timing_to_json(t: &SourceTimingInfo) -> Value {
    let mut m = Map::new();
    m.insert(
        "source_time_base".into(),
        rational_to_json(t.source_time_base),
    );
    m.insert(
        "source_r_frame_rate".into(),
        rational_to_json(t.source_r_frame_rate),
    );
    m.insert(
        "source_avg_frame_rate".into(),
        rational_to_json(t.source_avg_frame_rate),
    );
    m.insert(
        "effective_frame_rate".into(),
        rational_to_json(t.effective_frame_rate),
    );
    m.insert(
        "frame_rate_mode".into(),
        Value::from(frame_rate_mode_to_str(t.frame_rate_mode)),
    );
    m.insert(
        "reliable_total_frames".into(),
        t.reliable_total_frames
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    m.insert(
        "estimated_total_frames".into(),
        t.estimated_total_frames
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    m.insert(
        "source_start_time_secs".into(),
        t.source_start_time_secs
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    m.insert(
        "source_duration_secs".into(),
        t.source_duration_secs
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    m.insert(
        "first_packet_pts".into(),
        t.first_packet_pts.map(Value::from).unwrap_or(Value::Null),
    );
    m.insert(
        "video_duration_ticks".into(),
        t.video_duration_ticks
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    Value::Object(m)
}

fn timing_from_json(v: &Value) -> Result<SourceTimingInfo, VideoError> {
    let o = req_obj(v, "timing")?;
    Ok(SourceTimingInfo {
        source_time_base: rational_from_json(req_field(o, "source_time_base")?)?,
        source_r_frame_rate: rational_from_json(req_field(o, "source_r_frame_rate")?)?,
        source_avg_frame_rate: rational_from_json(req_field(o, "source_avg_frame_rate")?)?,
        effective_frame_rate: rational_from_json(req_field(o, "effective_frame_rate")?)?,
        frame_rate_mode: frame_rate_mode_from_str(&req_string(o, "frame_rate_mode")?)?,
        reliable_total_frames: opt_u64(o, "reliable_total_frames")?,
        estimated_total_frames: opt_u64(o, "estimated_total_frames")?,
        source_start_time_secs: opt_f64(o, "source_start_time_secs")?,
        source_duration_secs: opt_f64(o, "source_duration_secs")?,
        first_packet_pts: opt_i64(o, "first_packet_pts")?,
        video_duration_ticks: opt_i64(o, "video_duration_ticks")?,
    })
}

fn segment_to_json(s: &CompletedSegment) -> Value {
    let mut m = Map::new();
    m.insert("segment_index".into(), Value::from(s.segment_index));
    m.insert("relative_path".into(), Value::from(s.relative_path.clone()));
    m.insert("codec".into(), Value::from(s.codec.as_str()));
    m.insert("start_frame_index".into(), Value::from(s.start_frame_index));
    m.insert("frame_count".into(), Value::from(s.frame_count));
    m.insert("first_pts".into(), Value::from(s.first_pts));
    m.insert("last_pts".into(), Value::from(s.last_pts));
    m.insert(
        "last_duration_ticks".into(),
        s.last_duration_ticks
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    m.insert("time_base".into(), rational_to_json(s.time_base));
    m.insert("byte_size".into(), Value::from(s.byte_size));
    m.insert("sha256".into(), Value::from(s.sha256.clone()));
    m.insert(
        "boundary_input_frame_sha256".into(),
        s.boundary_input_frame_sha256
            .as_ref()
            .map(|h| Value::from(h.clone()))
            .unwrap_or(Value::Null),
    );
    m.insert("provider".into(), Value::from(s.provider.clone()));
    m.insert("completed_at_ms".into(), Value::from(s.completed_at_ms));
    Value::Object(m)
}

fn segment_from_json(v: &Value) -> Result<CompletedSegment, VideoError> {
    let o = req_obj(v, "segment")?;
    let codec_str = req_string(o, "codec")?;
    let codec = CheckpointCodec::parse(&codec_str).ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Invalid segment codec '{codec_str}'"))
    })?;
    Ok(CompletedSegment {
        segment_index: req_u32(o, "segment_index")?,
        relative_path: req_string(o, "relative_path")?,
        codec,
        start_frame_index: req_u64(o, "start_frame_index")?,
        frame_count: req_u64(o, "frame_count")?,
        first_pts: req_i64(o, "first_pts")?,
        last_pts: req_i64(o, "last_pts")?,
        last_duration_ticks: opt_i64(o, "last_duration_ticks")?,
        time_base: rational_from_json(req_field(o, "time_base")?)?,
        byte_size: req_u64(o, "byte_size")?,
        sha256: req_string(o, "sha256")?,
        boundary_input_frame_sha256: opt_string(o, "boundary_input_frame_sha256")?,
        provider: req_string(o, "provider")?,
        completed_at_ms: req_u64(o, "completed_at_ms")?,
    })
}

fn workspace_info_to_json(w: &WorkspaceArtifactInfo) -> Value {
    let mut m = Map::new();
    m.insert("job_dir_name".into(), Value::from(w.job_dir_name.clone()));
    m.insert(
        "total_checkpoint_bytes".into(),
        Value::from(w.total_checkpoint_bytes),
    );
    m.insert("encoding_complete".into(), Value::from(w.encoding_complete));
    m.insert(
        "expected_final_sha256".into(),
        w.expected_final_sha256
            .as_ref()
            .map(|h| Value::from(h.clone()))
            .unwrap_or(Value::Null),
    );
    m.insert(
        "expected_final_bytes".into(),
        w.expected_final_bytes
            .map(Value::from)
            .unwrap_or(Value::Null),
    );
    Value::Object(m)
}

fn workspace_info_from_json(v: &Value) -> Result<WorkspaceArtifactInfo, VideoError> {
    let o = req_obj(v, "workspace")?;
    Ok(WorkspaceArtifactInfo {
        job_dir_name: req_string(o, "job_dir_name")?,
        total_checkpoint_bytes: req_u64(o, "total_checkpoint_bytes")?,
        encoding_complete: req_bool(o, "encoding_complete")?,
        expected_final_sha256: opt_string(o, "expected_final_sha256")?,
        expected_final_bytes: opt_u64(o, "expected_final_bytes")?,
    })
}

fn req_obj<'a>(v: &'a Value, ctx: &str) -> Result<&'a Map<String, Value>, VideoError> {
    v.as_object()
        .ok_or_else(|| VideoError::CorruptCheckpoint(format!("Expected JSON object for '{ctx}'")))
}

fn req_field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, VideoError> {
    o.get(key)
        .ok_or_else(|| VideoError::CorruptCheckpoint(format!("Missing manifest field '{key}'")))
}

fn req_string(o: &Map<String, Value>, key: &str) -> Result<String, VideoError> {
    req_field(o, key)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| {
            VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be string"))
        })
}

fn opt_string(o: &Map<String, Value>, key: &str) -> Result<Option<String>, VideoError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_str().map(|s| Some(s.to_string())).ok_or_else(|| {
            VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be string or null"))
        }),
    }
}

fn req_bool(o: &Map<String, Value>, key: &str) -> Result<bool, VideoError> {
    req_field(o, key)?.as_bool().ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be bool"))
    })
}

fn req_u64(o: &Map<String, Value>, key: &str) -> Result<u64, VideoError> {
    req_field(o, key)?
        .as_u64()
        .ok_or_else(|| VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be u64")))
}

fn opt_u64(o: &Map<String, Value>, key: &str) -> Result<Option<u64>, VideoError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be u64 or null"))
        }),
    }
}

fn req_u32(o: &Map<String, Value>, key: &str) -> Result<u32, VideoError> {
    let val = req_u64(o, key)?;
    u32::try_from(val).map_err(|_| {
        VideoError::CorruptCheckpoint(format!("Manifest field '{key}' out of u32 range"))
    })
}

fn opt_u32(o: &Map<String, Value>, key: &str) -> Result<Option<u32>, VideoError> {
    match opt_u64(o, key)? {
        None => Ok(None),
        Some(v) => u32::try_from(v).map(Some).map_err(|_| {
            VideoError::CorruptCheckpoint(format!("Manifest field '{key}' out of u32 range"))
        }),
    }
}

fn req_i64(o: &Map<String, Value>, key: &str) -> Result<i64, VideoError> {
    req_field(o, key)?
        .as_i64()
        .ok_or_else(|| VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be i64")))
}

fn opt_i64(o: &Map<String, Value>, key: &str) -> Result<Option<i64>, VideoError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| {
            VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be i64 or null"))
        }),
    }
}

fn req_i32(o: &Map<String, Value>, key: &str) -> Result<i32, VideoError> {
    let val = req_i64(o, key)?;
    i32::try_from(val).map_err(|_| {
        VideoError::CorruptCheckpoint(format!("Manifest field '{key}' out of i32 range"))
    })
}

fn opt_f64(o: &Map<String, Value>, key: &str) -> Result<Option<f64>, VideoError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite())
            .map(Some)
            .ok_or_else(|| {
                VideoError::CorruptCheckpoint(format!(
                    "Manifest field '{key}' must be finite f64 or null"
                ))
            }),
    }
}

fn req_array<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Vec<Value>, VideoError> {
    req_field(o, key)?.as_array().ok_or_else(|| {
        VideoError::CorruptCheckpoint(format!("Manifest field '{key}' must be array"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest(root: &Path) -> VideoJobManifest {
        let zero_hash = "0".repeat(64);
        let one_hash = "1".repeat(64);
        VideoJobManifest {
            schema_version: VIDEO_JOB_SCHEMA_VERSION,
            job_id: "job_test_01".into(),
            created_at_ms: 1_700_000_000_000,
            updated_at_ms: 1_700_000_001_000,
            source: SourceIdentity {
                path: root.join("input.mp4"),
                file_size: 12_345,
                modified_unix_ms: Some(1_700_000_000_000),
                sha256: zero_hash.clone(),
                container: Container::Mp4,
                primary_video_stream_index: 0,
                codec_name: "h264".into(),
                display_width: 64,
                display_height: 48,
                rotation_degrees: 0,
            },
            model: ModelIdentity {
                model_id: "anime".into(),
                model_sha256: one_hash.clone(),
                model_bytes: 17_939_975,
                native_scale: 4,
                precision: "fp32".into(),
            },
            enhancement: EnhancementSettings {
                scale: 2,
                target_width: None,
                target_height: None,
                allow_stretch: false,
                output_width: 128,
                output_height: 96,
                scaled_width: 128,
                scaled_height: 96,
                denoise: Denoise::Off,
            },
            execution: ExecutionConfig {
                processor_preference: provider::Preference::Automatic,
                provider_policy: ProviderResumePolicy::AllowVerifiedFp32Fallback,
                initial_provider: Some("CoreML".into()),
                last_provider: Some("CoreML".into()),
                provider_transitions: Vec::new(),
                fallback_count: 0,
            },
            output: OutputConfig {
                output_path: root.join("output.mp4"),
                container: Container::Mp4,
                video_codec: "h264".into(),
                video_encoder: "libx264".into(),
                output_pix_fmt: "yuv420p".into(),
                encoder_extra_args: vec!["-crf".into(), "18".into()],
                is_gpl_encoder: true,
                prefer_lgpl: false,
                accel_mode: MediaAccelMode::CpuOnly,
                verify_output: true,
                transport: StreamTransport::Nut,
                checkpoint_codec: CheckpointCodec::Ffv1Nut,
                segment_max_frames: 60,
                interpolation: None,
                edit: Default::default(),
            },
            audio: AudioConfig {
                policy: AudioCodecPolicy::PreserveOrTranscode,
                stream_count: 1,
                streams: vec![AudioStreamFingerprint {
                    source_stream_index: 1,
                    source_audio_index: 0,
                    source_codec: "aac".into(),
                    expected_output_codec: "aac".into(),
                    action_is_copy: true,
                    channels: Some(2),
                    sample_rate: Some(48000),
                    language: Some("eng".into()),
                    title: Some("Main".into()),
                }],
            },
            timing: SourceTimingInfo {
                source_time_base: Rational::new(1001, 30000).unwrap(),
                source_r_frame_rate: Rational::new(30000, 1001).unwrap(),
                source_avg_frame_rate: Rational::new(30000, 1001).unwrap(),
                effective_frame_rate: Rational::new(30000, 1001).unwrap(),
                frame_rate_mode: FrameRateMode::Constant,
                reliable_total_frames: Some(120),
                estimated_total_frames: Some(120),
                source_start_time_secs: Some(0.0),
                source_duration_secs: Some(4.004),
                first_packet_pts: Some(0),
                video_duration_ticks: Some(120),
            },
            segments: vec![CompletedSegment {
                segment_index: 0,
                relative_path: "seg_000000.nut".into(),
                codec: CheckpointCodec::Ffv1Nut,
                start_frame_index: 0,
                frame_count: 60,
                first_pts: 0,
                last_pts: 59,
                last_duration_ticks: Some(1),
                time_base: Rational::new(1001, 30000).unwrap(),
                byte_size: 4096,
                sha256: zero_hash,
                boundary_input_frame_sha256: Some(one_hash),
                provider: "CoreML".into(),
                completed_at_ms: 1_700_000_001_000,
            }],
            workspace: WorkspaceArtifactInfo {
                job_dir_name: "job-job_test_01".into(),
                total_checkpoint_bytes: 4096,
                encoding_complete: false,
                expected_final_sha256: None,
                expected_final_bytes: None,
            },
            state: VideoJobState::Running,
            recovery_eligible: true,
            last_error: None,
            accumulated_inference_ms: 500,
            recovered_runs: 0,
        }
    }

    #[test]
    fn full_segment_budget_fits_and_manifest_cap_still_applies() {
        let tmp = tempfile::tempdir().unwrap();
        let limits = VideoLimits::default();
        let mut m = sample_manifest(tmp.path());
        let mut seg = m.segments.pop().unwrap();
        for i in 0..4096 {
            seg.segment_index = i;
            seg.relative_path = format!("seg_{i:06}.nut");
            seg.start_frame_index = u64::from(i) * 60;
            seg.first_pts = i64::from(i) * 60;
            seg.last_pts = seg.first_pts + 59;
            m.segments.push(seg.clone());
        }
        assert_eq!(limits.max_manifest_bytes, 2 << 20);
        save_manifest_atomic(tmp.path(), &m, &limits).unwrap();
        m.segments.push(seg);
        assert!(m.validate(&limits).is_err());
        m.segments.pop();
        m.last_error = Some("x".repeat(2 << 20));
        assert!(matches!(
            save_manifest_atomic(tmp.path(), &m, &limits),
            Err(VideoError::LimitExceeded(_))
        ));
        assert_eq!(
            load_manifest(tmp.path(), &limits).unwrap().segments.len(),
            4096
        );
    }

    #[test]
    fn moved_source_requires_identical_content_and_isolated_cleanup() {
        let tmp = tempfile::tempdir().unwrap();
        let store = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
        let limits = VideoLimits::default();
        let mut m = sample_manifest(tmp.path());
        fs::write(&m.source.path, b"source").unwrap();
        m.source.file_size = 6;
        m.source.sha256 = sha256_bytes(b"source");
        for id in ["first", "second"] {
            m.job_id = id.into();
            m.workspace.job_dir_name = format!("job-{id}");
            save_manifest_atomic(&store.ensure_job_dir(id).unwrap(), &m, &limits).unwrap();
        }
        fs::create_dir(tmp.path().join("moved")).unwrap();
        let moved = tmp.path().join("moved/input.mp4");
        fs::rename(&m.source.path, &moved).unwrap();
        fs::write(&m.source.path, b"forged").unwrap();
        assert_eq!(store.list_job_ids().unwrap().len(), 2);
        assert!(
            store
                .relink_source("first", &m.source.path, &limits)
                .is_err()
        );
        let updated = store.relink_source("first", &moved, &limits).unwrap();
        assert_eq!(updated.source.path, moved);
        assert_eq!(updated.output.output_path, m.output.output_path);
        store.cleanup_job("first").unwrap();
        assert_eq!(
            load_manifest(&store.job_dir("second").unwrap(), &limits).unwrap(),
            m
        );
        assert_eq!(fs::read(moved).unwrap(), b"source");
        assert_eq!(fs::read(m.source.path).unwrap(), b"forged");
    }

    #[test]
    fn edits_require_consistent_schema_and_playback_speed() {
        let tmp = tempfile::tempdir().unwrap();
        let limits = VideoLimits::default();
        let mut m = sample_manifest(tmp.path());
        for (schema, mode) in [
            (VIDEO_JOB_SCHEMA_VERSION, None),
            (
                MOTION_SCHEMA,
                Some(super::super::FrameRateEnhancement::RifeDouble),
            ),
        ] {
            m.schema_version = schema;
            m.output.interpolation = mode;
            let json = m.to_json_value();
            assert!(json["output"].get("edit").is_none());
            let loaded = VideoJobManifest::from_json_value(&json).unwrap();
            loaded.validate(&limits).unwrap();
            assert_eq!(loaded, m);
        }
        m.output.edit.start_ms = 250;
        assert!(m.validate(&limits).is_err());
        m.schema_version = EDIT_SCHEMA;
        m.output.edit.slow = 4;
        assert!(m.validate(&limits).is_err());
        m.output.interpolation = Some(super::super::FrameRateEnhancement::RifeSlow {
            factor: 4,
            rate: m.timing.effective_frame_rate,
        });
        let json = m.to_json_value();
        let loaded = VideoJobManifest::from_json_value(&json).unwrap();
        loaded.validate(&limits).unwrap();
        assert_eq!(loaded, m);
        for bad in [0, 1, 2, 3, 257] {
            let mut json = json.clone();
            json["output"]["edit"]["slow"] = bad.into();
            assert!(
                VideoJobManifest::from_json_value(&json)
                    .and_then(|m| m.validate(&limits))
                    .is_err()
            );
        }
    }

    #[test]
    fn atomic_manifest_roundtrip_and_corruption_detection() {
        let tmp = tempfile::tempdir().unwrap();
        let limits = VideoLimits::default();
        let job_dir = tmp.path().join("job-job_test_01");
        fs::create_dir_all(&job_dir).unwrap();

        let manifest = sample_manifest(tmp.path());
        save_manifest_atomic(&job_dir, &manifest, &limits).unwrap();
        let loaded = load_manifest(&job_dir, &limits).unwrap();
        assert_eq!(loaded, manifest);

        // Path traversal inside segment relative_path must fail validation.
        let mut bad = manifest.clone();
        bad.segments[0].relative_path = "../evil.nut".into();
        assert!(matches!(
            save_manifest_atomic(&job_dir, &bad, &limits),
            Err(VideoError::CorruptCheckpoint(_))
        ));

        // Corrupt JSON on disk must fail cleanly.
        fs::write(job_dir.join(MANIFEST_FILE), b"{not valid json").unwrap();
        assert!(matches!(
            load_manifest(&job_dir, &limits),
            Err(VideoError::CorruptCheckpoint(_))
        ));

        // Unknown schema version must fail cleanly.
        let mut v = manifest.to_json_value();
        v.as_object_mut()
            .unwrap()
            .insert("schema_version".into(), Value::from(99u32));
        fs::write(job_dir.join(MANIFEST_FILE), serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(matches!(
            load_manifest(&job_dir, &limits),
            Err(VideoError::CorruptCheckpoint(_))
        ));
    }
}
