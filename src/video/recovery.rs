//! Long-video persistent checkpointing, interruption recovery, single-pass
//! final assembly and resource-managed streaming enhancement (M4.4).
//!
//! Architecture summary:
//! - Persists bounded, atomically updated job manifests (`manifest.json`) in a
//!   dedicated marker-verified `VideoWorkspace` with exclusive workspace and
//!   per-job file locks (`fs2`).
//! - Stores completed work as lossless, exact-timestamp NUT segments
//!   (`CheckpointCodec::Ffv1Nut` default, `RawNut` fallback) with per-segment
//!   SHA-256 verification and boundary input-frame checksums.
//! - Resumes after interruption or mid-job provider fallback from the last
//!   verified checkpoint segment using frame-accurate `-vf select=gte(n\,K)`
//!   plus boundary PTS and pixel SHA-256 verification, never duplicating or
//!   skipping frames.
//! - Assembles verified segments into one continuous NUT stream fed into a
//!   single `FfmpegFrameEncoder` pass so audio is copied/transcoded once and
//!   final timelines are verified before atomic no-clobber publication.

use super::interpolate::{FrameRateEnhancement, Grid, Interpolator};
use crate::{
    models, provider, still,
    video::{
        AudioMuxPlan, FrameFormat, FrameTimestamp, Rational, StreamTransport, TimingMetadata,
        VideoEnhanceMetrics, VideoEnhanceOptions, VideoEnhanceSummary, VideoError, VideoFrame,
        VideoLimits, VideoProgress, VideoStage, check_cancelled,
        checkpoint::{
            AudioConfig, AudioStreamFingerprint, CheckpointCodec, CleanupPolicy,
            EnhancementSettings, ExecutionConfig, ModelIdentity, OutputConfig,
            ProviderResumePolicy, ProviderTransition, SourceIdentity, SourceTimingInfo,
            VIDEO_JOB_SCHEMA_VERSION, VideoJobManifest, VideoJobState, WorkspaceArtifactInfo,
            load_manifest, save_manifest_atomic, sha256_bytes, sha256_file_streaming,
            sha256_file_streaming_uninterruptible, unix_now_ms,
        },
        enhance::{
            FrameWindow, UpscaleProcessor, box_video_err, map_runner_error,
            resolve_encoding_profile, resolve_stream_transport, resolve_video_output_format,
            validate_enhanceable_video,
        },
        plan_edited_audio_mux,
        probe::{FrameRateMode, VideoMetadata, inspect_video, probe_packet_timestamps_bounded},
        runtime::{EncodingProfile, FfmpegRuntime},
        segment::{SegmentReader, SegmentWriter, select_checkpoint_codec},
        stream::{
            DecodeConfig, DecodeSummary, EncodeConfig, EncodeSummary, FfmpegFrameDecoder,
            FfmpegFrameEncoder, FrameProcessor, FrameSource,
        },
        workspace::{CleanupReport, VideoWorkspace, check_available_space, estimate_disk_space},
    },
};
use std::{
    cell::RefCell,
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, UNIX_EPOCH},
};

/// Options controlling persistent checkpointing, recovery and workspace cleanup.
#[derive(Debug, Clone)]
pub struct RecoveryOptions {
    /// Optional source-relative trim and playback slowdown.
    pub edit: super::VideoEdit,
    /// Optional frame rate interpolation (CPU block motion or AI RIFE) during verified segment assembly.
    pub interpolation: Option<FrameRateEnhancement>,
    /// Verified RIFE v4.25 Lite ONNX model path when `interpolation` uses RIFE.
    pub rife_model_path: Option<PathBuf>,
    /// Execution provider preference for RIFE interpolation.
    pub rife_preference: crate::provider::Preference,
    /// Explicit job ID to create or resume. When `None`, generates a unique ID.
    pub job_id: Option<String>,
    /// Target frames per checkpoint segment (defaults to `limits.default_segment_frames`,
    /// automatically scaled up so total segments never exceed `limits.max_checkpoint_segments`).
    pub segment_max_frames: Option<u64>,
    /// Preferred lossless checkpoint segment codec (`None` selects `Ffv1Nut` when available).
    pub checkpoint_codec: Option<CheckpointCodec>,
    /// Policy governing provider changes across resumed segments or fallback.
    pub provider_policy: ProviderResumePolicy,
    /// Post-completion workspace cleanup behavior.
    pub cleanup_policy: CleanupPolicy,
    /// When `true` (default), if a trailing suffix of segment files is missing or
    /// invalid while an earlier contiguous prefix is SHA-256 verified, recovery
    /// trims and reprocesses only the invalid tail instead of failing the whole job.
    pub allow_reprocess_invalid_tail: bool,
}

impl Default for RecoveryOptions {
    fn default() -> Self {
        Self {
            interpolation: None,
            edit: Default::default(),
            rife_model_path: None,
            rife_preference: crate::provider::Preference::Automatic,
            job_id: None,
            segment_max_frames: None,
            checkpoint_codec: None,
            provider_policy: ProviderResumePolicy::AllowVerifiedFp32Fallback,
            cleanup_policy: CleanupPolicy::CleanSegmentsKeepManifest,
            allow_reprocess_invalid_tail: true,
        }
    }
}

/// Classification of whether an existing persistent video job can be safely resumed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryEligibility {
    Resumable {
        verified_segments: u32,
        invalidated_tail_segments: u32,
        completed_frames: u64,
        last_verified_pts: Option<i64>,
        encoding_complete: bool,
        provider_change_note: Option<String>,
    },
    AlreadyCompleted {
        output_path: PathBuf,
    },
    AlreadyRunning,
    Cancelled,
    Failed {
        reason: String,
    },
    CorruptManifest {
        reason: String,
    },
    CorruptCheckpoint {
        reason: String,
    },
    SourceChanged {
        reason: String,
    },
    Incompatible {
        reason: String,
    },
}

/// Read-only inspection report for a persistent video job in a workspace.
#[derive(Debug, Clone, PartialEq)]
pub struct RecoveryReport {
    pub job_id: String,
    pub manifest_state: VideoJobState,
    pub observed_state: VideoJobState,
    pub eligibility: RecoveryEligibility,
    pub verified_segments: u32,
    pub recovered_frames: u64,
    pub total_frames: Option<u64>,
    pub checkpoint_bytes: u64,
    pub manifest: Option<VideoJobManifest>,
}

/// End-to-end summary returned by [`enhance_video_resumable`] and [`resume_video_job`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResumableEnhanceSummary {
    pub job_id: String,
    pub summary: VideoEnhanceSummary,
    pub was_resumed: bool,
    pub segments_reused: u32,
    pub segments_processed: u32,
    pub frames_reused: u64,
    pub frames_processed: u64,
    pub peak_checkpoint_bytes: u64,
    pub recovery_overhead_ms: u64,
    pub assembly_ms: u64,
    pub provider_transitions: Vec<ProviderTransition>,
    pub cleanup_report: Option<CleanupReport>,
}

/// Summary returned by [`run_checkpointed_pipeline`] for generic `FrameProcessor`
/// streaming, recovery and long-video stress testing without requiring AI models.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointedPipelineSummary {
    pub decoder: String,
    pub provider: String,
    pub job_id: String,
    pub encode: EncodeSummary,
    pub timing: TimingMetadata,
    pub was_resumed: bool,
    pub segments_reused: u32,
    pub segments_processed: u32,
    pub frames_reused: u64,
    pub frames_processed: u64,
    pub peak_checkpoint_bytes: u64,
    pub recovery_overhead_ms: u64,
    pub assembly_ms: u64,
    pub cleanup_report: Option<CleanupReport>,
}

/// Steady-state throughput meter that strictly excludes model initialization,
/// pauses, checkpoint recovery, segment commit and final assembly overhead.
struct ThroughputMeter {
    steady_frames: u64,
    steady_elapsed: Duration,
    skip_first_cold_frame: bool,
    skipped_first: bool,
}

impl ThroughputMeter {
    fn new(cold_session: bool) -> Self {
        Self {
            steady_frames: 0,
            steady_elapsed: Duration::ZERO,
            skip_first_cold_frame: cold_session,
            skipped_first: false,
        }
    }

    fn record_active_frame(&mut self, active_duration: Duration) {
        if self.skip_first_cold_frame && !self.skipped_first {
            self.skipped_first = true;
            return;
        }
        self.steady_frames += 1;
        self.steady_elapsed += active_duration;
    }

    fn fps(&self) -> Option<f64> {
        let secs = self.steady_elapsed.as_secs_f64();
        (self.steady_frames > 0 && secs > 0.0).then_some(self.steady_frames as f64 / secs)
    }

    fn eta_secs(&self, completed_frames: u64, total_frames: Option<u64>) -> Option<f64> {
        let total = total_frames?;
        let fps = self.fps()?;
        if fps <= 0.0 {
            return None;
        }
        Some(total.saturating_sub(completed_frames) as f64 / fps)
    }
}

/// Inspects an existing persistent video job without modifying it and reports
/// its observed state and recovery eligibility.
#[allow(clippy::too_many_arguments)]
pub fn inspect_job_recovery(
    workspace: &VideoWorkspace,
    job_id: &str,
    runtime: &FfmpegRuntime,
    runner_model: Option<&models::Model>,
    runner_preference: Option<provider::Preference>,
    options: Option<&VideoEnhanceOptions>,
    recovery: &RecoveryOptions,
) -> Result<RecoveryReport, VideoError> {
    let default_limits = VideoLimits::default();
    let limits = options.map_or(&default_limits, |o| &o.limits);
    let job_dir = workspace.job_dir(job_id)?;

    if workspace.is_job_locked(job_id)? {
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: VideoJobState::Running,
            observed_state: VideoJobState::Running,
            eligibility: RecoveryEligibility::AlreadyRunning,
            verified_segments: 0,
            recovered_frames: 0,
            total_frames: None,
            checkpoint_bytes: 0,
            manifest: None,
        });
    }

    inspect_job_recovery_unlocked(
        &job_dir,
        job_id,
        runtime,
        runner_model,
        runner_preference,
        options,
        recovery,
        limits,
    )
}

#[allow(clippy::too_many_arguments)]
fn inspect_job_recovery_unlocked(
    job_dir: &Path,
    job_id: &str,
    runtime: &FfmpegRuntime,
    runner_model: Option<&models::Model>,
    runner_preference: Option<provider::Preference>,
    options: Option<&VideoEnhanceOptions>,
    recovery: &RecoveryOptions,
    limits: &VideoLimits,
) -> Result<RecoveryReport, VideoError> {
    let manifest = match load_manifest(job_dir, limits) {
        Ok(m) => m,
        Err(e) => {
            return Ok(RecoveryReport {
                job_id: job_id.to_string(),
                manifest_state: VideoJobState::Failed,
                observed_state: VideoJobState::Failed,
                eligibility: RecoveryEligibility::CorruptManifest {
                    reason: e.to_string(),
                },
                verified_segments: 0,
                recovered_frames: 0,
                total_frames: None,
                checkpoint_bytes: 0,
                manifest: None,
            });
        }
    };

    if manifest.output.edit != recovery.edit
        || manifest.output.interpolation.map(FrameRateEnhancement::key)
            != recovery.interpolation.map(FrameRateEnhancement::key)
    {
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: manifest.state,
            observed_state: manifest.state,
            eligibility: RecoveryEligibility::Incompatible {
                reason: "Trim range, playback speed or interpolation differs from checkpoint"
                    .into(),
            },
            verified_segments: 0,
            recovered_frames: 0,
            total_frames: manifest.timing.reliable_total_frames,
            checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
            manifest: Some(manifest),
        });
    }
    let observed_state = match manifest.state {
        VideoJobState::Running | VideoJobState::Finalizing => VideoJobState::Interrupted,
        other => other,
    };

    if manifest.state == VideoJobState::Completed {
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: manifest.state,
            observed_state,
            eligibility: RecoveryEligibility::AlreadyCompleted {
                output_path: manifest.output.output_path.clone(),
            },
            verified_segments: manifest.segments.len() as u32,
            recovered_frames: manifest.completed_frames(),
            total_frames: manifest.timing.reliable_total_frames,
            checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
            manifest: Some(manifest),
        });
    }

    if manifest.state == VideoJobState::Cancelled {
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: manifest.state,
            observed_state,
            eligibility: RecoveryEligibility::Cancelled,
            verified_segments: manifest.segments.len() as u32,
            recovered_frames: manifest.completed_frames(),
            total_frames: manifest.timing.reliable_total_frames,
            checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
            manifest: Some(manifest),
        });
    }

    if manifest.state == VideoJobState::Failed && !manifest.recovery_eligible {
        let reason = manifest
            .last_error
            .clone()
            .unwrap_or_else(|| "Job failed unrecoverably".into());
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: manifest.state,
            observed_state,
            eligibility: RecoveryEligibility::Failed { reason },
            verified_segments: manifest.segments.len() as u32,
            recovered_frames: manifest.completed_frames(),
            total_frames: manifest.timing.reliable_total_frames,
            checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
            manifest: Some(manifest),
        });
    }

    // Check crash-after-publish case: process crashed right after `persist_noclobber`
    // succeeded and before `manifest.state = Completed` was saved.
    if manifest.state == VideoJobState::Finalizing
        && manifest.output.output_path.try_exists().unwrap_or(false)
    {
        if let (Some(exp_hash), Some(exp_bytes)) = (
            manifest.workspace.expected_final_sha256.as_deref(),
            manifest.workspace.expected_final_bytes,
        ) && let Ok(meta) = fs::symlink_metadata(&manifest.output.output_path)
            && meta.is_file()
            && meta.len() == exp_bytes
            && let Ok((actual_hash, _)) = sha256_file_streaming(&manifest.output.output_path)
            && actual_hash == exp_hash
        {
            return Ok(RecoveryReport {
                job_id: job_id.to_string(),
                manifest_state: manifest.state,
                observed_state,
                eligibility: RecoveryEligibility::AlreadyCompleted {
                    output_path: manifest.output.output_path.clone(),
                },
                verified_segments: manifest.segments.len() as u32,
                recovered_frames: manifest.completed_frames(),
                total_frames: manifest.timing.reliable_total_frames,
                checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
                manifest: Some(manifest),
            });
        }
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: manifest.state,
            observed_state,
            eligibility: RecoveryEligibility::Incompatible {
                reason: format!(
                    "Destination '{}' already exists with different contents; existing file is protected",
                    manifest.output.output_path.display()
                ),
            },
            verified_segments: 0,
            recovered_frames: 0,
            total_frames: manifest.timing.reliable_total_frames,
            checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
            manifest: Some(manifest),
        });
    }

    // 1. Verify source file identity & integrity.
    if let Err(reason) = verify_source_identity(&manifest.source) {
        return Ok(RecoveryReport {
            job_id: job_id.to_string(),
            manifest_state: manifest.state,
            observed_state,
            eligibility: RecoveryEligibility::SourceChanged { reason },
            verified_segments: 0,
            recovered_frames: 0,
            total_frames: manifest.timing.reliable_total_frames,
            checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
            manifest: Some(manifest),
        });
    }

    // 2. Verify model, settings, output profile, audio policy and provider policy.
    let provider_change_note = match verify_resume_compatibility(
        &manifest,
        runtime,
        runner_model,
        runner_preference,
        options,
        recovery,
    ) {
        Ok(note) => note,
        Err(reason) => {
            return Ok(RecoveryReport {
                job_id: job_id.to_string(),
                manifest_state: manifest.state,
                observed_state,
                eligibility: RecoveryEligibility::Incompatible { reason },
                verified_segments: 0,
                recovered_frames: 0,
                total_frames: manifest.timing.reliable_total_frames,
                checkpoint_bytes: manifest.workspace.total_checkpoint_bytes,
                manifest: Some(manifest),
            });
        }
    };

    // 3. Verify segment files in order via exact size + SHA-256.
    let total_listed = manifest.segments.len() as u32;
    let mut verified_segments = 0u32;
    let mut verified_frames = 0u64;
    let mut verified_bytes = 0u64;
    let mut last_pts: Option<i64> = None;
    let mut first_corrupt_reason: Option<String> = None;

    for seg in &manifest.segments {
        match verify_segment_file(job_dir, seg) {
            Ok(()) => {
                verified_segments += 1;
                verified_frames += seg.frame_count;
                verified_bytes += seg.byte_size;
                last_pts = Some(seg.last_pts);
            }
            Err(reason) => {
                first_corrupt_reason = Some(format!(
                    "Checkpoint segment {} ('{}') failed integrity check: {reason}",
                    seg.segment_index, seg.relative_path
                ));
                break;
            }
        }
    }

    let invalidated_tail_segments = total_listed.saturating_sub(verified_segments);
    if invalidated_tail_segments > 0 {
        let reason = first_corrupt_reason
            .unwrap_or_else(|| "One or more checkpoint segment files failed verification".into());
        if verified_segments == 0 || !recovery.allow_reprocess_invalid_tail {
            return Ok(RecoveryReport {
                job_id: job_id.to_string(),
                manifest_state: manifest.state,
                observed_state,
                eligibility: RecoveryEligibility::CorruptCheckpoint { reason },
                verified_segments,
                recovered_frames: verified_frames,
                total_frames: manifest.timing.reliable_total_frames,
                checkpoint_bytes: verified_bytes,
                manifest: Some(manifest),
            });
        }
    }

    let encoding_complete = manifest.workspace.encoding_complete && invalidated_tail_segments == 0;

    Ok(RecoveryReport {
        job_id: job_id.to_string(),
        manifest_state: manifest.state,
        observed_state,
        eligibility: RecoveryEligibility::Resumable {
            verified_segments,
            invalidated_tail_segments,
            completed_frames: verified_frames,
            last_verified_pts: last_pts,
            encoding_complete,
            provider_change_note,
        },
        verified_segments,
        recovered_frames: verified_frames,
        total_frames: manifest.timing.reliable_total_frames,
        checkpoint_bytes: verified_bytes,
        manifest: Some(manifest),
    })
}

/// Resumes an existing persistent video job by `job_id`, loading source and
/// output paths from the validated manifest and verifying full compatibility.
pub fn resume_video_job<F>(
    runtime: &FfmpegRuntime,
    runner: &mut still::Runner,
    workspace: &VideoWorkspace,
    job_id: &str,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    on_progress: F,
) -> Result<ResumableEnhanceSummary, VideoError>
where
    F: FnMut(VideoProgress),
{
    let job_dir = workspace.job_dir(job_id)?;
    let manifest = load_manifest(&job_dir, &options.limits)?;
    let mut rec = recovery.clone();
    rec.job_id = Some(job_id.to_string());
    enhance_video_resumable(
        runtime,
        runner,
        workspace,
        &manifest.source.path,
        &manifest.output.output_path,
        options,
        &rec,
        on_progress,
    )
}

/// Runs or resumes a checkpointed, interruption-recoverable AI video enhancement
/// job using ResoGlide's shared `still::Runner`.
#[allow(clippy::too_many_arguments)]
pub fn enhance_video_resumable<F>(
    runtime: &FfmpegRuntime,
    runner: &mut still::Runner,
    workspace: &VideoWorkspace,
    input_path: &Path,
    output_path: &Path,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    on_progress: F,
) -> Result<ResumableEnhanceSummary, VideoError>
where
    F: FnMut(VideoProgress),
{
    enhance_video_resumable_inspecting(
        runtime,
        runner,
        workspace,
        input_path,
        output_path,
        options,
        recovery,
        on_progress,
        |_, _| {},
        |_| {},
    )
}

/// Same as [`enhance_video_resumable`], with optional `frame_tap` (called on
/// each newly enhanced frame) and `pre_encode_tap` (called on each frame
/// streamed into the final encoder during assembly for pixel-equivalence checks).
#[allow(clippy::too_many_arguments)]
pub fn enhance_video_resumable_inspecting<F, T, P>(
    runtime: &FfmpegRuntime,
    runner: &mut still::Runner,
    workspace: &VideoWorkspace,
    input_path: &Path,
    output_path: &Path,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    mut on_progress: F,
    mut frame_tap: T,
    mut pre_encode_tap: P,
) -> Result<ResumableEnhanceSummary, VideoError>
where
    F: FnMut(VideoProgress),
    T: FnMut(&VideoFrame, &VideoFrame),
    P: FnMut(&VideoFrame),
{
    let total_started = crate::control::ActiveTimer::now();
    check_cancelled()?;

    if options.transport == StreamTransport::RawVideo {
        return Err(VideoError::UnsupportedRecovery(
            "Checkpointed recovery requires exact rational NUT transport; RawVideo transport cannot safely preserve VFR or boundary timestamps"
                .into(),
        ));
    }
    if !runtime.capabilities.supports_nut_transport() {
        return Err(VideoError::UnsupportedRecovery(
            "Installed FFmpeg lacks NUT muxer/demuxer support required for checkpointed recovery"
                .into(),
        ));
    }

    let job_id = match &recovery.job_id {
        Some(id) => {
            VideoWorkspace::validate_job_id(id)?;
            id.clone()
        }
        None => VideoWorkspace::generate_job_id(),
    };

    let mut exec_guard = Some(workspace.acquire_execution_lock(&job_id)?);
    let job_dir = workspace.ensure_job_dir(&job_id)?;
    let manifest_exists =
        VideoWorkspace::safe_join_file(&job_dir, crate::video::MANIFEST_FILE)?.exists();

    let recovery_started = Instant::now();
    let (
        mut manifest,
        metadata,
        audio_plan,
        profile,
        input_format,
        scaled_format,
        output_format,
        was_resumed,
        segments_reused,
        frames_reused,
        already_published,
    ) = if manifest_exists {
        on_progress(make_progress(
            VideoStage::Recovering,
            0,
            None,
            0,
            0,
            None,
            0,
            0,
            0,
            None,
            None,
            String::new(),
            None,
            Some(job_id.clone()),
            false,
            Some("Validating persisted job manifest and checkpoint segments".into()),
        ));

        let report = inspect_job_recovery_unlocked(
            &job_dir,
            &job_id,
            runtime,
            Some(runner.model_spec()),
            Some(runner.preference()),
            Some(options),
            recovery,
            &options.limits,
        )?;

        match report.eligibility {
            RecoveryEligibility::AlreadyCompleted {
                output_path: done_path,
            } => {
                let mut m = report.manifest.ok_or_else(|| {
                    VideoError::CorruptCheckpoint("Completed manifest missing".into())
                })?;
                m.state = VideoJobState::Completed;
                m.recovery_eligible = false;
                m.last_error = None;
                m.updated_at_ms = unix_now_ms();
                save_manifest_atomic(&job_dir, &m, &options.limits)?;

                let meta = inspect_video(runtime, &m.source.path, &options.limits)?;
                let prof = profile_from_manifest(&m.output);
                let aplan = plan_edited_audio_mux(
                    &meta,
                    prof.container,
                    &runtime.capabilities,
                    m.audio.policy,
                    m.output.edit,
                    m.timing.source_duration_secs,
                )?;
                let in_fmt = meta.primary_video.decoded_frame_format();
                let sc_fmt =
                    FrameFormat::rgb24(m.enhancement.scaled_width, m.enhancement.scaled_height);
                let out_fmt =
                    FrameFormat::rgb24(m.enhancement.output_width, m.enhancement.output_height);
                let segs = m.segments.len() as u32;
                let frms = m.completed_frames();
                (
                    m,
                    meta,
                    aplan,
                    prof,
                    in_fmt,
                    sc_fmt,
                    out_fmt,
                    true,
                    segs,
                    frms,
                    Some(done_path),
                )
            }
            RecoveryEligibility::Resumable {
                verified_segments,
                invalidated_tail_segments,
                completed_frames,
                encoding_complete,
                provider_change_note,
                ..
            } => {
                let mut m = report.manifest.ok_or_else(|| {
                    VideoError::CorruptCheckpoint("Resumable manifest missing".into())
                })?;
                if invalidated_tail_segments > 0 {
                    m.segments.truncate(verified_segments as usize);
                    m.workspace.encoding_complete = false;
                    m.workspace.total_checkpoint_bytes =
                        m.segments.iter().map(|s| s.byte_size).sum();
                } else {
                    m.workspace.encoding_complete = encoding_complete;
                }
                let kept: HashSet<&str> = m
                    .segments
                    .iter()
                    .map(|s| s.relative_path.as_str())
                    .collect();
                let _ = workspace.sweep_orphan_temps(&job_dir, &kept)?;

                if let Some(note) = provider_change_note {
                    let prev_prov = m
                        .execution
                        .last_provider
                        .clone()
                        .unwrap_or_else(|| m.execution.processor_preference.as_str().into());
                    push_provider_transition(
                        &mut m,
                        verified_segments,
                        completed_frames,
                        prev_prov,
                        runner.preference().as_str().to_string(),
                        note,
                    );
                    m.execution.processor_preference = runner.preference();
                }
                m.recovered_runs = m.recovered_runs.saturating_add(1);
                m.state = VideoJobState::Running;
                m.recovery_eligible = true;
                m.last_error = None;
                m.updated_at_ms = unix_now_ms();
                save_manifest_atomic(&job_dir, &m, &options.limits)?;

                let meta = inspect_video(runtime, &m.source.path, &options.limits)?;
                let prof = profile_from_manifest(&m.output);
                let aplan = plan_edited_audio_mux(
                    &meta,
                    prof.container,
                    &runtime.capabilities,
                    m.audio.policy,
                    m.output.edit,
                    m.timing.source_duration_secs,
                )?;
                let in_fmt = meta.primary_video.decoded_frame_format();
                let sc_fmt =
                    FrameFormat::rgb24(m.enhancement.scaled_width, m.enhancement.scaled_height);
                let out_fmt =
                    FrameFormat::rgb24(m.enhancement.output_width, m.enhancement.output_height);
                (
                    m,
                    meta,
                    aplan,
                    prof,
                    in_fmt,
                    sc_fmt,
                    out_fmt,
                    true,
                    verified_segments,
                    completed_frames,
                    None,
                )
            }
            RecoveryEligibility::AlreadyRunning => {
                return Err(VideoError::JobBusy(format!(
                    "Video job '{job_id}' is already running"
                )));
            }
            RecoveryEligibility::Cancelled => {
                return Err(VideoError::RecoveryIncompatible(format!(
                    "Video job '{job_id}' was cancelled by user and is not marked resumable"
                )));
            }
            RecoveryEligibility::Failed { reason } => {
                return Err(VideoError::RecoveryIncompatible(format!(
                    "Video job '{job_id}' previously failed unrecoverably: {reason}"
                )));
            }
            RecoveryEligibility::CorruptManifest { reason }
            | RecoveryEligibility::CorruptCheckpoint { reason } => {
                return Err(VideoError::CorruptCheckpoint(reason));
            }
            RecoveryEligibility::SourceChanged { reason }
            | RecoveryEligibility::Incompatible { reason } => {
                return Err(VideoError::RecoveryIncompatible(reason));
            }
        }
    } else {
        on_progress(make_progress(
            VideoStage::Inspecting,
            0,
            None,
            0,
            0,
            None,
            0,
            0,
            0,
            None,
            None,
            String::new(),
            None,
            Some(job_id.clone()),
            false,
            None,
        ));

        if output_path.try_exists()? {
            return Err(VideoError::OutputExists(output_path.to_path_buf()));
        }
        let (m, meta, aplan, prof, in_fmt, sc_fmt, out_fmt) = prepare_fresh_manifest(
            runtime,
            workspace,
            &job_id,
            input_path,
            output_path,
            options,
            recovery,
            Some((runner.model_spec(), runner.preference())),
        )?;
        save_manifest_atomic(&job_dir, &m, &options.limits)?;
        (
            m, meta, aplan, prof, in_fmt, sc_fmt, out_fmt, false, 0, 0, None,
        )
    };

    let recovery_overhead_ms = if was_resumed {
        recovery_started.elapsed().as_millis().min(u64::MAX as u128) as u64
    } else {
        0
    };

    // Fast path when a crash happened right after atomic `persist_noclobber`
    // and the published file cryptographically matches `expected_final_sha256`.
    if let Some(done_path) = already_published {
        let grid = output_grid(&manifest, &options.limits)?;
        let verified_out =
            inspect_video(runtime, &done_path, &output_limits(grid, &options.limits))?;
        let out_bytes = fs::metadata(&done_path)?.len();
        let peak_checkpoint_bytes = manifest.workspace.total_checkpoint_bytes;
        let cleanup_report =
            apply_cleanup_policy(workspace, &job_id, recovery.cleanup_policy, &mut exec_guard)?;
        let frames_done = grid.map_or_else(|| manifest.completed_frames(), |g| g.count);
        let total_ms = total_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let summary = build_enhance_summary(
            metadata,
            DecodeSummary {
                decoder: String::new(),
                frames_decoded: 0,
                format: input_format,
                time_base: manifest.timing.source_time_base,
                transport: StreamTransport::Nut,
            },
            EncodeSummary {
                encoder_fallback: false,
                output_path: done_path,
                frames_encoded: frames_done,
                output_bytes: out_bytes,
                format: output_format,
                profile,
                transport: StreamTransport::Nut,
                timestamps: Vec::new(),
                timestamp_stats: crate::video::TimestampStats::empty(
                    grid.map_or(manifest.timing.source_time_base, |g| g.tb),
                ),
                verified_metadata: Some(verified_out),
                timeline_verification: None,
            },
            &manifest,
            audio_plan,
            output_format,
            options.denoise,
            manifest
                .execution
                .last_provider
                .clone()
                .unwrap_or_else(|| "CPU".into()),
            VideoEnhanceMetrics {
                cold_init_ms: 0,
                warm_inference_ms: manifest.accumulated_inference_ms,
                total_ms,
                warm_fps: None,
                overall_fps: None,
                sessions_initialized: 0,
                session_reused: true,
                fallback_count: manifest.execution.fallback_count,
            },
        );
        return Ok(ResumableEnhanceSummary {
            job_id,
            summary,
            was_resumed: true,
            segments_reused,
            segments_processed: 0,
            frames_reused,
            frames_processed: 0,
            peak_checkpoint_bytes,
            recovery_overhead_ms,
            assembly_ms: 0,
            provider_transitions: manifest.execution.provider_transitions,
            cleanup_report,
        });
    }

    let tiles_per_frame = runner.tiles_per_frame(input_format.width, input_format.height);
    let reliable_total = manifest.timing.reliable_total_frames;
    let seg_max_frames = manifest.output.segment_max_frames;
    let total_segments_est = reliable_total.map(|t| t.div_ceil(seg_max_frames).max(1) as u32);
    let output_parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Preflight / resume disk space check before starting inference.
    if !manifest.workspace.encoding_complete {
        let remaining = reliable_total.map(|t| t.saturating_sub(manifest.completed_frames()));
        let est = job_space(
            &manifest,
            remaining,
            &metadata.primary_video,
            output_format,
            workspace.root(),
            output_parent,
            &options.limits,
        );
        if let Err(err) = est.check(
            workspace.root(),
            output_parent,
            was_resumed && segments_reused > 0,
        ) {
            persist_interruption(
                &job_dir,
                &mut manifest,
                &options.limits,
                &err,
                &mut on_progress,
                reliable_total,
                total_segments_est,
                segments_reused,
                frames_reused,
                tiles_per_frame,
            );
            return Err(err);
        }
    }

    let mut sessions_initialized = 0u64;
    let mut cold_init_ms = 0u64;
    let mut active_provider = manifest.execution.last_provider.clone().unwrap_or_default();
    let mut warm_fps = None;
    let mut frames_decoded_this_run = 0u64;
    let mut decoder_used = String::new();
    let mut frames_processed_this_run = 0u64;
    let mut segments_processed_this_run = 0u32;

    if !manifest.workspace.encoding_complete {
        let remaining_workload_frames = reliable_total
            .or(manifest.timing.estimated_total_frames)
            .map(|t| t.saturating_sub(manifest.completed_frames()))
            .unwrap_or(1)
            .clamp(1, u32::MAX as u64) as u32;
        let workload = (
            input_format.width,
            input_format.height,
            remaining_workload_frames,
        );

        let will_init = if still::is_runtime_ready() {
            runner.will_initialize_for(workload, options.denoise)
        } else {
            !runner.has_active_session()
        };
        if will_init {
            on_progress(make_progress(
                VideoStage::InitializingModel,
                manifest.completed_frames(),
                reliable_total,
                frames_reused,
                manifest.segments.len() as u32,
                total_segments_est,
                segments_reused,
                0,
                tiles_per_frame,
                None,
                None,
                active_provider.clone(),
                None,
                Some(job_id.clone()),
                false,
                None,
            ));
        }

        let manifest_cell = RefCell::new(&mut manifest);
        let progress_cell = RefCell::new(&mut on_progress);
        let frame_tap_cell = RefCell::new(&mut frame_tap);
        let run_counters = RefCell::new((0u64, 0u64, 0u32, None));

        let mut suspended = false;
        let mut retry = |done: u32, total: u32, status: &str| {
            if status.starts_with("retry_") {
                let mut m = manifest_cell.borrow_mut();
                m.execution.fallback_count = m.execution.fallback_count.saturating_add(1);
                let completed_f = m.completed_frames();
                let completed_s = m.segments.len() as u32;
                let from_prov = m
                    .execution
                    .last_provider
                    .clone()
                    .unwrap_or_else(|| "accelerator".into());
                push_provider_transition(
                    &mut m,
                    completed_s,
                    completed_f,
                    from_prov,
                    status.to_string(),
                    "Mid-job provider fallback retry from last verified checkpoint".into(),
                );
                let _ = save_manifest_atomic(&job_dir, &m, &options.limits);
                (progress_cell.borrow_mut())(make_progress(
                    VideoStage::FallbackRetry,
                    completed_f,
                    reliable_total,
                    frames_reused,
                    completed_s,
                    total_segments_est,
                    segments_reused,
                    done,
                    total,
                    None,
                    None,
                    status.to_string(),
                    None,
                    Some(job_id.clone()),
                    true,
                    Some("Retrying from last verified checkpoint on fallback provider".into()),
                ));
            }
        };

        let run_res = runner.run_with_stats(workload, options.denoise, &mut retry, |engine, _| {
            let mut m = manifest_cell.borrow_mut();
            let mut processor = UpscaleProcessor::new(
                engine,
                options.scale,
                options.denoise,
                scaled_format,
                output_format,
            );
            let mut on_prog = |p: VideoProgress| (progress_cell.borrow_mut())(p);
            let mut on_tap = |inp: &VideoFrame, out: &VideoFrame| {
                (frame_tap_cell.borrow_mut())(inp, out);
            };
            let attempt = run_checkpointed_ai_attempt(
                runtime,
                workspace,
                &job_dir,
                &mut m,
                &metadata,
                output_format,
                output_parent,
                options,
                &mut processor,
                will_init,
                tiles_per_frame,
                segments_reused,
                frames_reused,
                &mut on_prog,
                &mut on_tap,
            )?;
            let mut c = run_counters.borrow_mut();
            suspended = attempt.suspended;
            decoder_used = attempt.decoder;
            c.0 += attempt.frames_decoded;
            c.1 += attempt.frames_processed;
            c.2 += attempt.segments_committed;
            c.3 = attempt.warm_fps;
            Ok(())
        });

        match run_res {
            Ok(((), provider_label, stats)) => {
                if suspended {
                    return suspend(&job_dir, &mut manifest, &options.limits);
                }
                sessions_initialized = stats.sessions_initialized;
                cold_init_ms = stats.cold_init_duration.as_millis().min(u64::MAX as u128) as u64;
                if !provider_label.is_empty() {
                    active_provider = provider_label;
                }
                let (dec, proc_f, seg_c, steady) = run_counters.into_inner();
                frames_decoded_this_run = dec;
                frames_processed_this_run = proc_f;
                segments_processed_this_run = seg_c;
                warm_fps = steady;
            }
            Err(err) => {
                let video_err = map_runner_error(err);
                handle_terminal_error(
                    &job_dir,
                    &mut manifest,
                    &options.limits,
                    &video_err,
                    &mut on_progress,
                    reliable_total,
                    total_segments_est,
                    segments_reused,
                    frames_reused,
                    tiles_per_frame,
                );
                return Err(video_err);
            }
        }
    }

    // RIFE needs its own GPU memory for calibration and inference.
    if manifest
        .output
        .interpolation
        .is_some_and(FrameRateEnhancement::is_rife)
    {
        runner.release_nvidia_session();
    }
    // --- Final Assembly Phase (single encoding + single audio mux pass) ---
    let assembly_started = crate::control::ActiveTimer::now();
    let (encode_summary, assembly_provider) = match assemble_verified_segments(
        runtime,
        workspace,
        &job_dir,
        &mut manifest,
        &profile,
        &metadata.primary_video,
        &audio_plan,
        output_format,
        output_parent,
        options,
        recovery,
        &active_provider,
        segments_reused,
        frames_reused,
        tiles_per_frame,
        &mut on_progress,
        &mut pre_encode_tap,
    ) {
        Ok(enc) => enc,
        Err(VideoError::SavedForLater) => return suspend(&job_dir, &mut manifest, &options.limits),
        Err(err) => {
            handle_terminal_error(
                &job_dir,
                &mut manifest,
                &options.limits,
                &err,
                &mut on_progress,
                reliable_total,
                total_segments_est,
                segments_reused,
                frames_reused,
                tiles_per_frame,
            );
            return Err(err);
        }
    };
    if let Some(rife) = assembly_provider {
        active_provider = combined_provider(&active_provider, &rife);
    }
    let assembly_ms = assembly_started.elapsed().as_millis().min(u64::MAX as u128) as u64;

    let peak_checkpoint_bytes = manifest.workspace.total_checkpoint_bytes;
    manifest.state = VideoJobState::Completed;
    manifest.recovery_eligible = false;
    manifest.last_error = None;
    manifest.updated_at_ms = unix_now_ms();
    save_manifest_atomic(&job_dir, &manifest, &options.limits)?;

    let cleanup_report =
        apply_cleanup_policy(workspace, &job_id, recovery.cleanup_policy, &mut exec_guard)?;

    let total_elapsed = total_started.elapsed();
    let total_ms = total_elapsed.as_millis().min(u64::MAX as u128) as u64;
    let total_frames_done = encode_summary.frames_encoded;
    let overall_secs = total_elapsed.as_secs_f64();
    let overall_fps = (total_frames_done > 0 && overall_secs > 0.0)
        .then_some(total_frames_done as f64 / overall_secs);

    let expected_max_inits = 1 + u64::from(manifest.execution.fallback_count);
    let session_reused = (frames_processed_this_run > 1
        && sessions_initialized <= expected_max_inits)
        || (frames_processed_this_run >= 1 && sessions_initialized == 0)
        || frames_processed_this_run == 0;

    let metrics = VideoEnhanceMetrics {
        cold_init_ms,
        warm_inference_ms: manifest.accumulated_inference_ms,
        total_ms,
        warm_fps,
        overall_fps,
        sessions_initialized,
        session_reused,
        fallback_count: manifest.execution.fallback_count,
    };

    let last_ts = encode_summary.timestamps.last().copied();
    let completed_segs = manifest.segments.len() as u32;
    on_progress(make_progress(
        VideoStage::Completed,
        total_frames_done,
        Some(total_frames_done),
        frames_reused,
        completed_segs,
        Some(completed_segs),
        segments_reused,
        tiles_per_frame,
        tiles_per_frame,
        warm_fps.or(overall_fps),
        Some(0.0),
        active_provider.clone(),
        last_ts,
        Some(job_id.clone()),
        false,
        None,
    ));

    let transitions = manifest.execution.provider_transitions.clone();
    let summary = build_enhance_summary(
        metadata,
        DecodeSummary {
            decoder: decoder_used,
            frames_decoded: frames_decoded_this_run,
            format: input_format,
            time_base: manifest.timing.source_time_base,
            transport: StreamTransport::Nut,
        },
        encode_summary,
        &manifest,
        audio_plan,
        output_format,
        options.denoise,
        active_provider,
        metrics,
    );

    Ok(ResumableEnhanceSummary {
        job_id,
        summary,
        was_resumed,
        segments_reused,
        segments_processed: segments_processed_this_run,
        frames_reused,
        frames_processed: frames_processed_this_run,
        peak_checkpoint_bytes,
        recovery_overhead_ms,
        assembly_ms,
        provider_transitions: transitions,
        cleanup_report,
    })
}

/// Runs or resumes a deterministic checkpointed streaming pipeline using any
/// [`FrameProcessor`] (such as `IdentityProcessor`). Shares the exact same
/// manifest, lossless segment checkpointing, boundary verification, disk
/// monitoring, cancellation and single-pass audio assembly as AI enhancement.
#[allow(clippy::too_many_arguments)]
pub fn run_checkpointed_pipeline<P, F>(
    runtime: &FfmpegRuntime,
    workspace: &VideoWorkspace,
    input_path: &Path,
    output_path: &Path,
    processor: &mut P,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    on_progress: F,
) -> Result<CheckpointedPipelineSummary, VideoError>
where
    P: FrameProcessor,
    F: FnMut(VideoProgress),
{
    run_checkpointed_pipeline_inspecting(
        runtime,
        workspace,
        input_path,
        output_path,
        processor,
        options,
        recovery,
        on_progress,
        |_| {},
    )
}

/// As in [`run_checkpointed_pipeline`], also observe each output frame before
/// encoding, including generated RIFE samples. Encoder retries do not replay taps.
#[allow(clippy::too_many_arguments)]
pub fn run_checkpointed_pipeline_inspecting<P, F>(
    runtime: &FfmpegRuntime,
    workspace: &VideoWorkspace,
    input_path: &Path,
    output_path: &Path,
    processor: &mut P,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    mut on_progress: F,
    mut pre_encode_tap: impl FnMut(&VideoFrame),
) -> Result<CheckpointedPipelineSummary, VideoError>
where
    P: FrameProcessor,
    F: FnMut(VideoProgress),
{
    check_cancelled()?;
    if options.transport == StreamTransport::RawVideo {
        return Err(VideoError::UnsupportedRecovery(
            "Checkpointed recovery requires exact rational NUT transport".into(),
        ));
    }
    if !runtime.capabilities.supports_nut_transport() {
        return Err(VideoError::UnsupportedRecovery(
            "Installed FFmpeg lacks NUT muxer/demuxer support".into(),
        ));
    }

    let job_id = match &recovery.job_id {
        Some(id) => {
            VideoWorkspace::validate_job_id(id)?;
            id.clone()
        }
        None => VideoWorkspace::generate_job_id(),
    };

    let mut exec_guard = Some(workspace.acquire_execution_lock(&job_id)?);
    let job_dir = workspace.ensure_job_dir(&job_id)?;
    let manifest_exists =
        VideoWorkspace::safe_join_file(&job_dir, crate::video::MANIFEST_FILE)?.exists();

    let recovery_started = Instant::now();
    let (
        mut manifest,
        metadata,
        audio_plan,
        profile,
        input_format,
        output_format,
        was_resumed,
        segments_reused,
        frames_reused,
        already_published,
    ) = if manifest_exists {
        on_progress(make_progress(
            VideoStage::Recovering,
            0,
            None,
            0,
            0,
            None,
            0,
            0,
            0,
            None,
            None,
            "deterministic".into(),
            None,
            Some(job_id.clone()),
            false,
            None,
        ));
        let report = inspect_job_recovery_unlocked(
            &job_dir,
            &job_id,
            runtime,
            None,
            None,
            Some(options),
            recovery,
            &options.limits,
        )?;
        match report.eligibility {
            RecoveryEligibility::AlreadyCompleted {
                output_path: done_path,
            } => {
                let mut m = report.manifest.ok_or_else(|| {
                    VideoError::CorruptCheckpoint("Completed manifest missing".into())
                })?;
                m.state = VideoJobState::Completed;
                m.recovery_eligible = false;
                m.last_error = None;
                m.updated_at_ms = unix_now_ms();
                save_manifest_atomic(&job_dir, &m, &options.limits)?;

                let meta = inspect_video(runtime, &m.source.path, &options.limits)?;
                let prof = profile_from_manifest(&m.output);
                let aplan = plan_edited_audio_mux(
                    &meta,
                    prof.container,
                    &runtime.capabilities,
                    m.audio.policy,
                    m.output.edit,
                    m.timing.source_duration_secs,
                )?;
                let in_fmt = meta.primary_video.decoded_frame_format();
                let out_fmt =
                    FrameFormat::rgb24(m.enhancement.output_width, m.enhancement.output_height);
                let segs = m.segments.len() as u32;
                let frms = m.completed_frames();
                (
                    m,
                    meta,
                    aplan,
                    prof,
                    in_fmt,
                    out_fmt,
                    true,
                    segs,
                    frms,
                    Some(done_path),
                )
            }
            RecoveryEligibility::Resumable {
                verified_segments,
                invalidated_tail_segments,
                completed_frames,
                encoding_complete,
                ..
            } => {
                let mut m = report.manifest.ok_or_else(|| {
                    VideoError::CorruptCheckpoint("Resumable manifest missing".into())
                })?;
                if invalidated_tail_segments > 0 {
                    m.segments.truncate(verified_segments as usize);
                    m.workspace.encoding_complete = false;
                    m.workspace.total_checkpoint_bytes =
                        m.segments.iter().map(|s| s.byte_size).sum();
                } else {
                    m.workspace.encoding_complete = encoding_complete;
                }
                let kept: HashSet<&str> = m
                    .segments
                    .iter()
                    .map(|s| s.relative_path.as_str())
                    .collect();
                let _ = workspace.sweep_orphan_temps(&job_dir, &kept)?;
                m.recovered_runs = m.recovered_runs.saturating_add(1);
                m.state = VideoJobState::Running;
                m.recovery_eligible = true;
                m.last_error = None;
                m.updated_at_ms = unix_now_ms();
                save_manifest_atomic(&job_dir, &m, &options.limits)?;

                let meta = inspect_video(runtime, &m.source.path, &options.limits)?;
                let prof = profile_from_manifest(&m.output);
                let aplan = plan_edited_audio_mux(
                    &meta,
                    prof.container,
                    &runtime.capabilities,
                    m.audio.policy,
                    m.output.edit,
                    m.timing.source_duration_secs,
                )?;
                let in_fmt = meta.primary_video.decoded_frame_format();
                let out_fmt = processor.output_format(in_fmt)?;
                (
                    m,
                    meta,
                    aplan,
                    prof,
                    in_fmt,
                    out_fmt,
                    true,
                    verified_segments,
                    completed_frames,
                    None,
                )
            }
            RecoveryEligibility::AlreadyRunning => {
                return Err(VideoError::JobBusy(format!(
                    "Video job '{job_id}' is already running"
                )));
            }
            RecoveryEligibility::Cancelled => {
                return Err(VideoError::RecoveryIncompatible(format!(
                    "Video job '{job_id}' was cancelled"
                )));
            }
            RecoveryEligibility::Failed { reason } => {
                return Err(VideoError::RecoveryIncompatible(reason));
            }
            RecoveryEligibility::CorruptManifest { reason }
            | RecoveryEligibility::CorruptCheckpoint { reason } => {
                return Err(VideoError::CorruptCheckpoint(reason));
            }
            RecoveryEligibility::SourceChanged { reason }
            | RecoveryEligibility::Incompatible { reason } => {
                return Err(VideoError::RecoveryIncompatible(reason));
            }
        }
    } else {
        if output_path.try_exists()? {
            return Err(VideoError::OutputExists(output_path.to_path_buf()));
        }
        let (mut m, meta, aplan, prof, in_fmt, _sc_fmt, _out_fmt) = prepare_fresh_manifest(
            runtime,
            workspace,
            &job_id,
            input_path,
            output_path,
            options,
            recovery,
            None,
        )?;
        let out_fmt = processor.output_format(in_fmt)?;
        m.enhancement.output_width = out_fmt.width;
        m.enhancement.output_height = out_fmt.height;
        m.enhancement.scaled_width = out_fmt.width;
        m.enhancement.scaled_height = out_fmt.height;
        save_manifest_atomic(&job_dir, &m, &options.limits)?;
        (m, meta, aplan, prof, in_fmt, out_fmt, false, 0, 0, None)
    };

    let recovery_overhead_ms = if was_resumed {
        recovery_started.elapsed().as_millis().min(u64::MAX as u128) as u64
    } else {
        0
    };

    if let Some(done_path) = already_published {
        let grid = output_grid(&manifest, &options.limits)?;
        let verified_out =
            inspect_video(runtime, &done_path, &output_limits(grid, &options.limits))?;
        let out_bytes = fs::metadata(&done_path)?.len();
        let peak_checkpoint_bytes = manifest.workspace.total_checkpoint_bytes;
        let cleanup_report =
            apply_cleanup_policy(workspace, &job_id, recovery.cleanup_policy, &mut exec_guard)?;
        let encode = EncodeSummary {
            encoder_fallback: false,
            output_path: done_path,
            frames_encoded: grid.map_or_else(|| manifest.completed_frames(), |g| g.count),
            output_bytes: out_bytes,
            format: output_format,
            profile,
            transport: StreamTransport::Nut,
            timestamps: Vec::new(),
            timestamp_stats: crate::video::TimestampStats::empty(
                grid.map_or(manifest.timing.source_time_base, |g| g.tb),
            ),
            verified_metadata: Some(verified_out),
            timeline_verification: None,
        };
        let timing = build_timing_metadata(&metadata, &manifest, &encode, audio_plan);
        return Ok(CheckpointedPipelineSummary {
            decoder: String::new(),
            provider: "CPUExecutionProvider (session=CPU)".into(),
            job_id,
            encode,
            timing,
            was_resumed: true,
            segments_reused,
            segments_processed: 0,
            frames_reused,
            frames_processed: 0,
            peak_checkpoint_bytes,
            recovery_overhead_ms,
            assembly_ms: 0,
            cleanup_report,
        });
    }

    let reliable_total = manifest.timing.reliable_total_frames;
    let seg_max_frames = manifest.output.segment_max_frames;
    let total_segments_est = reliable_total.map(|t| t.div_ceil(seg_max_frames).max(1) as u32);
    let output_parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let mut decoder_used = String::new();
    let mut frames_processed = 0u64;
    let mut segments_processed = 0u32;

    if !manifest.workspace.encoding_complete {
        let remaining = reliable_total.map(|t| t.saturating_sub(manifest.completed_frames()));
        let est = job_space(
            &manifest,
            remaining,
            &metadata.primary_video,
            output_format,
            workspace.root(),
            output_parent,
            &options.limits,
        );
        if let Err(err) = est.check(
            workspace.root(),
            output_parent,
            was_resumed && segments_reused > 0,
        ) {
            persist_interruption(
                &job_dir,
                &mut manifest,
                &options.limits,
                &err,
                &mut on_progress,
                reliable_total,
                total_segments_est,
                segments_reused,
                frames_reused,
                1,
            );
            return Err(err);
        }

        let mut decoder = checkpoint_decoder(runtime, &metadata, &manifest, options)?;
        if let Some(last_seg) = manifest.segments.last() {
            decoder.advance_to_verified_boundary(
                last_seg.start_frame_index + last_seg.frame_count - 1,
                last_seg.last_pts,
                manifest.timing.source_time_base,
                last_seg.boundary_input_frame_sha256.as_deref(),
            )?;
        }

        let mut meter = ThroughputMeter::new(false);
        let mut completed_frames = manifest.completed_frames();
        let mut current_writer: Option<SegmentWriter> = None;
        let mut decode_buf = Vec::new();
        let recheck_interval = options.limits.disk_recheck_interval_frames.max(1);

        loop {
            if let Err(err) = check_cancelled() {
                drop(current_writer);
                drop(decoder);
                handle_terminal_error(
                    &job_dir,
                    &mut manifest,
                    &options.limits,
                    &err,
                    &mut on_progress,
                    reliable_total,
                    total_segments_est,
                    segments_reused,
                    frames_reused,
                    1,
                );
                return Err(err);
            }

            let next_frame = match decoder.next_frame_into(&mut decode_buf) {
                Ok(f) => f,
                Err(err) => {
                    drop(current_writer);
                    handle_terminal_error(
                        &job_dir,
                        &mut manifest,
                        &options.limits,
                        &err,
                        &mut on_progress,
                        reliable_total,
                        total_segments_est,
                        segments_reused,
                        frames_reused,
                        1,
                    );
                    return Err(err);
                }
            };

            let Some(mut input_frame) = next_frame else {
                // Clean EOF: commit any partial trailing segment.
                if let Some(writer) = current_writer.take() {
                    let completed_segs = manifest.segments.len() as u32;
                    on_progress(make_progress(
                        VideoStage::Checkpointing,
                        completed_frames,
                        reliable_total,
                        frames_reused,
                        completed_segs,
                        total_segments_est,
                        segments_reused,
                        1,
                        1,
                        meter.fps(),
                        meter.eta_secs(completed_frames, reliable_total),
                        "deterministic".into(),
                        None,
                        Some(job_id.clone()),
                        false,
                        None,
                    ));
                    match writer.commit(&job_dir, "deterministic") {
                        Ok(seg) => {
                            manifest.workspace.total_checkpoint_bytes += seg.byte_size;
                            manifest.segments.push(seg);
                            segments_processed += 1;
                        }
                        Err(err) => {
                            handle_terminal_error(
                                &job_dir,
                                &mut manifest,
                                &options.limits,
                                &err,
                                &mut on_progress,
                                reliable_total,
                                total_segments_est,
                                segments_reused,
                                frames_reused,
                                1,
                            );
                            return Err(err);
                        }
                    }
                }
                match decoder.finish_decode() {
                    Ok(summary) => decoder_used = summary.decoder,
                    Err(err) => {
                        handle_terminal_error(
                            &job_dir,
                            &mut manifest,
                            &options.limits,
                            &err,
                            &mut on_progress,
                            reliable_total,
                            total_segments_est,
                            segments_reused,
                            frames_reused,
                            1,
                        );
                        return Err(err);
                    }
                }
                manifest.workspace.encoding_complete = true;
                manifest.updated_at_ms = unix_now_ms();
                save_manifest_atomic(&job_dir, &manifest, &options.limits)?;
                break;
            };

            if current_writer.is_none() {
                if manifest.segments.len() >= options.limits.max_checkpoint_segments as usize {
                    let err = VideoError::LimitExceeded(format!(
                        "Checkpoint segment count reached maximum ({})",
                        options.limits.max_checkpoint_segments
                    ));
                    handle_terminal_error(
                        &job_dir,
                        &mut manifest,
                        &options.limits,
                        &err,
                        &mut on_progress,
                        reliable_total,
                        total_segments_est,
                        segments_reused,
                        frames_reused,
                        1,
                    );
                    return Err(err);
                }
                let rem = reliable_total.map(|t| t.saturating_sub(completed_frames));
                let est = job_space(
                    &manifest,
                    rem,
                    &metadata.primary_video,
                    output_format,
                    workspace.root(),
                    output_parent,
                    &options.limits,
                );
                if let Err(err) = est.check(
                    workspace.root(),
                    output_parent,
                    !manifest.segments.is_empty(),
                ) {
                    drop(decoder);
                    persist_interruption(
                        &job_dir,
                        &mut manifest,
                        &options.limits,
                        &err,
                        &mut on_progress,
                        reliable_total,
                        total_segments_est,
                        segments_reused,
                        frames_reused,
                        1,
                    );
                    return Err(err);
                }
                let seg_idx = manifest.segments.len() as u32;
                current_writer = Some(SegmentWriter::open(
                    runtime,
                    &job_dir,
                    seg_idx,
                    completed_frames,
                    output_format,
                    manifest.timing.source_time_base,
                    manifest.output.checkpoint_codec,
                    &options.limits,
                )?);
            } else if frames_processed > 0 && frames_processed.is_multiple_of(recheck_interval) {
                let rem = reliable_total.map(|t| t.saturating_sub(completed_frames));
                let est = job_space(
                    &manifest,
                    rem,
                    &metadata.primary_video,
                    output_format,
                    workspace.root(),
                    output_parent,
                    &options.limits,
                );
                if let Err(err) = est.check(
                    workspace.root(),
                    output_parent,
                    !manifest.segments.is_empty(),
                ) {
                    if matches!(err, VideoError::InsufficientDiskSpace { .. }) {
                        save_partial(
                            current_writer.take(),
                            &job_dir,
                            &mut manifest,
                            "deterministic",
                        );
                    }
                    drop(current_writer);
                    drop(decoder);
                    persist_interruption(
                        &job_dir,
                        &mut manifest,
                        &options.limits,
                        &err,
                        &mut on_progress,
                        reliable_total,
                        total_segments_est,
                        segments_reused,
                        frames_reused,
                        1,
                    );
                    return Err(err);
                }
            }

            let frame_start = Instant::now();
            input_frame.timestamp.index = completed_frames;
            let will_be_last_in_seg = current_writer
                .as_ref()
                .is_some_and(|w| w.frames_written() + 1 == seg_max_frames);
            let boundary_hash = if will_be_last_in_seg {
                Some(sha256_bytes(&input_frame.data))
            } else {
                None
            };
            let out_frame = match processor.process_frame(input_frame) {
                Ok(f) => f,
                Err(err) => {
                    drop(current_writer);
                    drop(decoder);
                    handle_terminal_error(
                        &job_dir,
                        &mut manifest,
                        &options.limits,
                        &err,
                        &mut on_progress,
                        reliable_total,
                        total_segments_est,
                        segments_reused,
                        frames_reused,
                        1,
                    );
                    return Err(err);
                }
            };
            let ts = out_frame.timestamp;
            if let Err(err) = current_writer
                .as_mut()
                .unwrap()
                .write_frame(&out_frame, boundary_hash)
            {
                drop(current_writer);
                drop(decoder);
                handle_terminal_error(
                    &job_dir,
                    &mut manifest,
                    &options.limits,
                    &err,
                    &mut on_progress,
                    reliable_total,
                    total_segments_est,
                    segments_reused,
                    frames_reused,
                    1,
                );
                return Err(err);
            }
            if out_frame.format == input_format {
                decode_buf = out_frame.data;
            }
            meter.record_active_frame(frame_start.elapsed());
            completed_frames += 1;
            frames_processed += 1;

            on_progress(make_progress(
                VideoStage::Enhancing,
                completed_frames,
                reliable_total,
                frames_reused,
                manifest.segments.len() as u32,
                total_segments_est,
                segments_reused,
                0,
                1,
                meter.fps(),
                meter.eta_secs(completed_frames, reliable_total),
                "deterministic".into(),
                Some(ts),
                Some(job_id.clone()),
                false,
                None,
            ));

            let save = crate::control::boundary(true);
            if save
                || current_writer
                    .as_ref()
                    .is_some_and(|w| w.frames_written() >= seg_max_frames)
            {
                let writer = current_writer.take().unwrap();
                on_progress(make_progress(
                    VideoStage::Checkpointing,
                    completed_frames,
                    reliable_total,
                    frames_reused,
                    manifest.segments.len() as u32,
                    total_segments_est,
                    segments_reused,
                    1,
                    1,
                    meter.fps(),
                    meter.eta_secs(completed_frames, reliable_total),
                    "deterministic".into(),
                    Some(ts),
                    Some(job_id.clone()),
                    false,
                    None,
                ));
                match writer.commit(&job_dir, "deterministic") {
                    Ok(seg) => {
                        manifest.workspace.total_checkpoint_bytes += seg.byte_size;
                        manifest.segments.push(seg);
                        manifest.updated_at_ms = unix_now_ms();
                        save_manifest_atomic(&job_dir, &manifest, &options.limits)?;
                        segments_processed += 1;
                        if save {
                            return suspend(&job_dir, &mut manifest, &options.limits);
                        }
                    }
                    Err(err) => {
                        drop(decoder);
                        handle_terminal_error(
                            &job_dir,
                            &mut manifest,
                            &options.limits,
                            &err,
                            &mut on_progress,
                            reliable_total,
                            total_segments_est,
                            segments_reused,
                            frames_reused,
                            1,
                        );
                        return Err(err);
                    }
                }
            }
        }
    }

    let assembly_started = crate::control::ActiveTimer::now();
    let (encode, assembly_provider) = match assemble_verified_segments(
        runtime,
        workspace,
        &job_dir,
        &mut manifest,
        &profile,
        &metadata.primary_video,
        &audio_plan,
        output_format,
        output_parent,
        options,
        recovery,
        "deterministic",
        segments_reused,
        frames_reused,
        1,
        &mut on_progress,
        &mut pre_encode_tap,
    ) {
        Ok(e) => e,
        Err(VideoError::SavedForLater) => return suspend(&job_dir, &mut manifest, &options.limits),
        Err(err) => {
            handle_terminal_error(
                &job_dir,
                &mut manifest,
                &options.limits,
                &err,
                &mut on_progress,
                reliable_total,
                total_segments_est,
                segments_reused,
                frames_reused,
                1,
            );
            return Err(err);
        }
    };
    let assembly_ms = assembly_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    let peak_checkpoint_bytes = manifest.workspace.total_checkpoint_bytes;

    manifest.state = VideoJobState::Completed;
    manifest.recovery_eligible = false;
    manifest.last_error = None;
    manifest.updated_at_ms = unix_now_ms();
    save_manifest_atomic(&job_dir, &manifest, &options.limits)?;

    let cleanup_report =
        apply_cleanup_policy(workspace, &job_id, recovery.cleanup_policy, &mut exec_guard)?;

    let final_provider =
        assembly_provider.unwrap_or_else(|| "CPUExecutionProvider (session=CPU)".to_string());
    let completed_segs = manifest.segments.len() as u32;
    on_progress(make_progress(
        VideoStage::Completed,
        encode.frames_encoded,
        Some(encode.frames_encoded),
        frames_reused,
        completed_segs,
        Some(completed_segs),
        segments_reused,
        1,
        1,
        None,
        Some(0.0),
        final_provider.clone(),
        encode.timestamps.last().copied(),
        Some(job_id.clone()),
        false,
        None,
    ));

    let timing = build_timing_metadata(&metadata, &manifest, &encode, audio_plan);
    Ok(CheckpointedPipelineSummary {
        decoder: decoder_used,
        provider: final_provider,
        job_id,
        encode,
        timing,
        was_resumed,
        segments_reused,
        segments_processed,
        frames_reused,
        frames_processed,
        peak_checkpoint_bytes,
        recovery_overhead_ms,
        assembly_ms,
        cleanup_report,
    })
}

fn checkpoint_decoder(
    runtime: &FfmpegRuntime,
    metadata: &VideoMetadata,
    manifest: &VideoJobManifest,
    options: &VideoEnhanceOptions,
) -> Result<FfmpegFrameDecoder, VideoError> {
    let mut meta = metadata.clone();
    if manifest.output.edit.is_trimmed() {
        meta.primary_video.exact_frame_count = manifest.timing.reliable_total_frames;
        meta.primary_video.estimated_frame_count = manifest.timing.estimated_total_frames;
    }
    FfmpegFrameDecoder::open_with_edit(
        runtime,
        &manifest.source.path,
        meta,
        Vec::new(),
        DecodeConfig {
            accel_mode: options.accel_mode,
            probe_packet_pts: false,
            limits: options.limits.clone(),
            transport: StreamTransport::Nut,
            start_frame_index: manifest.completed_frames(),
        },
        manifest.output.edit,
    )
}

struct AiAttemptCounts {
    suspended: bool,
    decoder: String,
    frames_decoded: u64,
    frames_processed: u64,
    segments_committed: u32,
    warm_fps: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run_checkpointed_ai_attempt<F, T>(
    runtime: &FfmpegRuntime,
    workspace: &VideoWorkspace,
    job_dir: &Path,
    manifest: &mut VideoJobManifest,
    metadata: &VideoMetadata,
    output_format: FrameFormat,
    output_parent: &Path,
    options: &VideoEnhanceOptions,
    processor: &mut UpscaleProcessor<'_>,
    cold_session: bool,
    tiles_per_frame: u32,
    segments_reused: u32,
    frames_reused: u64,
    on_progress: &mut F,
    frame_tap: &mut T,
) -> crate::Result<AiAttemptCounts>
where
    F: FnMut(VideoProgress),
    T: FnMut(&VideoFrame, &VideoFrame),
{
    check_cancelled().map_err(box_video_err)?;
    let reliable_total = manifest.timing.reliable_total_frames;
    let seg_max_frames = manifest.output.segment_max_frames;
    let total_segments_est = reliable_total.map(|t| t.div_ceil(seg_max_frames).max(1) as u32);
    let job_id = manifest.job_id.clone();

    let mut decoder =
        checkpoint_decoder(runtime, metadata, manifest, options).map_err(box_video_err)?;

    if let Some(last_seg) = manifest.segments.last() {
        decoder
            .advance_to_verified_boundary(
                last_seg.start_frame_index + last_seg.frame_count - 1,
                last_seg.last_pts,
                manifest.timing.source_time_base,
                last_seg.boundary_input_frame_sha256.as_deref(),
            )
            .map_err(box_video_err)?;
    }

    let mut meter = ThroughputMeter::new(cold_session);
    let mut completed_frames = manifest.completed_frames();
    let mut last_provider = manifest.execution.last_provider.clone().unwrap_or_default();
    let mut last_timestamp: Option<FrameTimestamp> = None;
    let mut current_writer: Option<SegmentWriter> = None;
    let mut counts = AiAttemptCounts {
        suspended: false,
        decoder: String::new(),
        frames_decoded: 0,
        frames_processed: 0,
        segments_committed: 0,
        warm_fps: None,
    };
    let mut window = FrameWindow::default();
    let recheck_interval = options.limits.disk_recheck_interval_frames.max(1);

    loop {
        check_cancelled().map_err(box_video_err)?;
        let Some(mut input_frame) = window.read(&mut decoder).map_err(box_video_err)? else {
            if let Some(writer) = current_writer.take() {
                on_progress(make_progress(
                    VideoStage::Checkpointing,
                    completed_frames,
                    reliable_total,
                    frames_reused,
                    manifest.segments.len() as u32,
                    total_segments_est,
                    segments_reused,
                    tiles_per_frame,
                    tiles_per_frame,
                    meter.fps(),
                    meter.eta_secs(completed_frames, reliable_total),
                    last_provider.clone(),
                    last_timestamp,
                    Some(job_id.clone()),
                    false,
                    None,
                ));
                let seg = writer
                    .commit(job_dir, &last_provider)
                    .map_err(box_video_err)?;
                manifest.workspace.total_checkpoint_bytes += seg.byte_size;
                manifest.segments.push(seg);
                counts.segments_committed += 1;
            }
            counts.decoder = decoder.finish_decode().map_err(box_video_err)?.decoder;
            manifest.workspace.encoding_complete = true;
            manifest.accumulated_inference_ms = manifest
                .accumulated_inference_ms
                .saturating_add(meter.steady_elapsed.as_millis().min(u64::MAX as u128) as u64);
            manifest.updated_at_ms = unix_now_ms();
            save_manifest_atomic(job_dir, manifest, &options.limits).map_err(box_video_err)?;
            counts.warm_fps = meter.fps();
            return Ok(counts);
        };

        counts.frames_decoded += 1;
        input_frame.timestamp.index = completed_frames;

        if current_writer.is_none() {
            if manifest.segments.len() >= options.limits.max_checkpoint_segments as usize {
                return Err(box_video_err(VideoError::LimitExceeded(format!(
                    "Checkpoint segment count reached maximum ({})",
                    options.limits.max_checkpoint_segments
                ))));
            }
            let rem = reliable_total.map(|t| t.saturating_sub(completed_frames));
            let est = job_space(
                manifest,
                rem,
                &metadata.primary_video,
                output_format,
                workspace.root(),
                output_parent,
                &options.limits,
            );
            est.check(
                workspace.root(),
                output_parent,
                !manifest.segments.is_empty(),
            )
            .map_err(box_video_err)?;

            let seg_idx = manifest.segments.len() as u32;
            current_writer = Some(
                SegmentWriter::open(
                    runtime,
                    job_dir,
                    seg_idx,
                    completed_frames,
                    output_format,
                    manifest.timing.source_time_base,
                    manifest.output.checkpoint_codec,
                    &options.limits,
                )
                .map_err(box_video_err)?,
            );
        } else if counts.frames_processed > 0
            && counts.frames_processed.is_multiple_of(recheck_interval)
        {
            let rem = reliable_total.map(|t| t.saturating_sub(completed_frames));
            let est = job_space(
                manifest,
                rem,
                &metadata.primary_video,
                output_format,
                workspace.root(),
                output_parent,
                &options.limits,
            );
            if let Err(err) = est.check(
                workspace.root(),
                output_parent,
                !manifest.segments.is_empty(),
            ) {
                if matches!(err, VideoError::InsufficientDiskSpace { .. }) {
                    save_partial(current_writer.take(), job_dir, manifest, &last_provider);
                }
                return Err(box_video_err(err));
            }
        }

        let frame_start = crate::control::ActiveTimer::now();
        let completed_segs = manifest.segments.len() as u32;
        let current_fps = meter.fps();
        let current_eta = meter.eta_secs(completed_frames, reliable_total);
        let (out_frame, reused) = {
            let mut on_tile = |tile_done: u32, tile_total: u32, prov: &str| {
                last_provider.clear();
                last_provider.push_str(prov);
                on_progress(make_progress(
                    VideoStage::Enhancing,
                    completed_frames,
                    reliable_total,
                    frames_reused,
                    completed_segs,
                    total_segments_est,
                    segments_reused,
                    tile_done,
                    tile_total,
                    current_fps,
                    current_eta,
                    last_provider.clone(),
                    last_timestamp,
                    Some(job_id.clone()),
                    false,
                    None,
                ));
                // Pause between inferences, outside FFmpeg I/O. Saving still needs
                // the complete frame, including all blended tile edges.
                if tile_done < tile_total {
                    crate::control::boundary(true);
                }
            };
            match window.process(processor, &input_frame, &mut on_tile) {
                Ok(f) => f,
                Err(VideoError::Inference(_)) => {
                    // Drop incomplete segment writer and decoder cleanly so
                    // `Runner` can retry from the last verified checkpoint.
                    drop(current_writer);
                    drop(decoder);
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

        // Enforce StrictSameProvider if an observed provider family changed.
        if !last_provider.is_empty() {
            if manifest.execution.initial_provider.is_none() {
                manifest.execution.initial_provider = Some(last_provider.clone());
            } else if manifest.execution.provider_policy == ProviderResumePolicy::StrictSameProvider
                && let Some(ref initial) = manifest.execution.initial_provider
                && provider_family(initial) != provider_family(&last_provider)
            {
                return Err(box_video_err(VideoError::RecoveryIncompatible(format!(
                    "StrictSameProvider policy rejected provider switch from '{initial}' to '{last_provider}'"
                ))));
            }
            if let Some(ref prev) = manifest.execution.last_provider
                && execution_changed(prev, &last_provider)
            {
                let prev_copy = prev.clone();
                push_provider_transition(
                    manifest,
                    manifest.segments.len() as u32,
                    completed_frames,
                    prev_copy,
                    last_provider.clone(),
                    "Execution provider or precision changed across segments".into(),
                );
            }
            manifest.execution.last_provider = Some(last_provider.clone());
        }

        frame_tap(&input_frame, &out_frame);
        let will_be_last_in_seg = current_writer
            .as_ref()
            .is_some_and(|w| w.frames_written() + 1 == seg_max_frames);
        let boundary_hash = if will_be_last_in_seg {
            Some(sha256_bytes(&input_frame.data))
        } else {
            None
        };
        window.recycle(input_frame.data);

        let ts = out_frame.timestamp;
        current_writer
            .as_mut()
            .unwrap()
            .write_frame(&out_frame, boundary_hash)
            .map_err(box_video_err)?;
        processor.reclaim_output_buffer(out_frame.data);

        if !reused {
            meter.record_active_frame(frame_start.elapsed());
        }
        completed_frames += 1;
        counts.frames_processed += 1;
        last_timestamp = Some(ts);

        on_progress(make_progress(
            VideoStage::Enhancing,
            completed_frames,
            reliable_total,
            frames_reused,
            manifest.segments.len() as u32,
            total_segments_est,
            segments_reused,
            0,
            tiles_per_frame,
            meter.fps(),
            meter.eta_secs(completed_frames, reliable_total),
            last_provider.clone(),
            last_timestamp,
            Some(job_id.clone()),
            false,
            None,
        ));

        let save = crate::control::boundary(true);
        if save
            || current_writer
                .as_ref()
                .is_some_and(|w| w.frames_written() >= seg_max_frames)
        {
            let writer = current_writer.take().unwrap();
            on_progress(make_progress(
                VideoStage::Checkpointing,
                completed_frames,
                reliable_total,
                frames_reused,
                manifest.segments.len() as u32,
                total_segments_est,
                segments_reused,
                tiles_per_frame,
                tiles_per_frame,
                meter.fps(),
                meter.eta_secs(completed_frames, reliable_total),
                last_provider.clone(),
                last_timestamp,
                Some(job_id.clone()),
                false,
                None,
            ));
            let seg = writer
                .commit(job_dir, &last_provider)
                .map_err(box_video_err)?;
            manifest.workspace.total_checkpoint_bytes += seg.byte_size;
            manifest.segments.push(seg);
            manifest.updated_at_ms = unix_now_ms();
            save_manifest_atomic(job_dir, manifest, &options.limits).map_err(box_video_err)?;
            counts.segments_committed += 1;
            if save {
                // Leave the provider loop normally so it cannot retry a deliberate stop.
                counts.suspended = true;
                return Ok(counts);
            }
        }
    }
}

// A falling free-space estimate still leaves the disk reserve for closing
// the open segment. Never lose previously verified segments if closing fails.
fn save_partial(
    writer: Option<SegmentWriter>,
    dir: &Path,
    m: &mut VideoJobManifest,
    provider: &str,
) {
    if let Some(writer) = writer
        && writer.frames_written() > 0
        && let Ok(seg) = writer.commit(dir, provider)
    {
        m.workspace.total_checkpoint_bytes = m
            .workspace
            .total_checkpoint_bytes
            .saturating_add(seg.byte_size);
        m.segments.push(seg);
    }
}

fn suspend<T>(
    dir: &Path,
    manifest: &mut VideoJobManifest,
    limits: &VideoLimits,
) -> Result<T, VideoError> {
    manifest.state = VideoJobState::Resumable;
    manifest.recovery_eligible = true;
    manifest.last_error = None;
    manifest.updated_at_ms = unix_now_ms();
    save_manifest_atomic(dir, manifest, limits)?;
    Err(VideoError::SavedForLater)
}

// Assembly can restart from the verified source segments. Never publish a partial mux.
fn assembly_boundary() -> Result<(), VideoError> {
    if crate::control::boundary(true) {
        return Err(VideoError::SavedForLater);
    }
    check_cancelled()
}

#[allow(clippy::too_many_arguments)]
fn assemble_verified_segments<F, P>(
    runtime: &FfmpegRuntime,
    workspace: &VideoWorkspace,
    job_dir: &Path,
    manifest: &mut VideoJobManifest,
    profile: &EncodingProfile,
    source: &super::VideoStreamInfo,
    audio_plan: &AudioMuxPlan,
    output_format: FrameFormat,
    output_parent: &Path,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    provider: &str,
    segments_reused: u32,
    frames_reused: u64,
    tiles_per_frame: u32,
    on_progress: &mut F,
    pre_encode_tap: &mut P,
) -> Result<(EncodeSummary, Option<String>), VideoError>
where
    F: FnMut(VideoProgress),
    P: FnMut(&VideoFrame),
{
    check_cancelled()?;
    if manifest.segments.is_empty() {
        return Err(VideoError::FrameContract(
            "Cannot assemble video output with zero verified segments".into(),
        ));
    }

    let grid = output_grid(manifest, &options.limits)?;
    let total_frames = grid.map_or_else(|| manifest.completed_frames(), |g| g.count);
    let total_segments = manifest.segments.len() as u32;
    let job_id = manifest.job_id.clone();

    on_progress(make_progress(
        VideoStage::Assembling,
        if grid.is_some() { 0 } else { total_frames },
        Some(total_frames),
        if grid.is_some() { 0 } else { frames_reused },
        total_segments,
        Some(total_segments),
        segments_reused,
        tiles_per_frame,
        tiles_per_frame,
        None,
        None,
        provider.to_string(),
        None,
        Some(job_id.clone()),
        false,
        Some("Assembling verified checkpoint segments and muxing audio".into()),
    ));

    // Check output destination disk space before opening final encoder.
    let est = job_space(
        manifest,
        Some(0),
        source,
        output_format,
        workspace.root(),
        output_parent,
        &options.limits,
    );
    check_available_space(output_parent, est.required_output_bytes, true)?;

    manifest.state = VideoJobState::Finalizing;
    manifest.workspace.encoding_complete = true;
    manifest.updated_at_ms = unix_now_ms();
    save_manifest_atomic(job_dir, manifest, &options.limits)?;

    assembly_boundary()?;
    let mut rife_session = if manifest
        .output
        .interpolation
        .is_some_and(FrameRateEnhancement::is_rife)
    {
        let rife_path = recovery.rife_model_path.as_deref().ok_or_else(|| {
            VideoError::Inference(
                "RIFE interpolation requested without a verified model path".into(),
            )
        })?;
        Some(super::rife::RifeSession::open(
            rife_path,
            recovery.rife_preference,
            output_format.width,
            output_format.height,
        )?)
    } else {
        None
    };

    let candidates = if options.encoding_profile.is_none() {
        options.accel_mode.encoders(&runtime.capabilities, profile)
    } else {
        Vec::new()
    };
    let mut fallback = false;
    let mut tapped = 0;
    let edited = manifest.output.edit.is_active();
    let tail = if edited && grid.is_none() {
        let last = if total_frames == 1 {
            0
        } else {
            manifest.last_verified_pts().ok_or_else(|| {
                VideoError::CorruptCheckpoint("Missing final frame timestamp".into())
            })?
        };
        let duration = manifest
            .timing
            .video_duration_ticks
            .and_then(|end| end.checked_sub(last))
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                VideoError::InvalidTiming("Last picture outside selected interval".into())
            })?;
        Some((last, duration))
    } else {
        None
    };
    let mut attempt = |kind: Option<super::HwAccelKind>| {
        check_cancelled()?;
        check_available_space(output_parent, est.required_output_bytes, true)?;
        let mut encoding = super::acceleration::profile(profile, kind, source);
        if let Some((last, duration)) = tail {
            let seconds = manifest.timing.source_time_base.ticks_to_secs(duration);
            let frames = seconds * manifest.timing.effective_frame_rate.as_f64();
            if encoding.encoder == "libx264" && (frames - 1.0).abs() > 1e-6 {
                // With B-frame reordering MP4 derives the last sample
                // duration from DTS, which can hide a partial packet.
                encoding.extra_args.extend(["-bf".into(), "0".into()]);
            }
            // A sub-frame out point needs a partial final packet. Output -t
            // alone removes later packets but never shortens the last one.
            encoding.extra_args.extend([
                "-bsf:v".into(),
                format!(
                    r"setts=pts=PTS:dts=DTS:duration=if(eq(PTS\,{last})\,{duration}\,DURATION)"
                ),
            ]);
        }
        let encode_cfg = EncodeConfig {
            output_path: manifest.output.output_path.clone(),
            format: output_format,
            frame_rate: grid.map_or(manifest.timing.effective_frame_rate, |g| g.rate),
            time_base: grid.map_or(manifest.timing.source_time_base, |g| g.tb),
            profile: encoding,
            accel_mode: kind.map_or(
                super::MediaAccelMode::CpuOnly,
                super::MediaAccelMode::PreferHardware,
            ),
            limits: output_limits(grid, &options.limits),
            verify_output: grid.is_some() || manifest.output.verify_output,
            audio_source_path: audio_plan
                .needs_source()
                .then(|| manifest.source.path.clone()),
            audio_plan: Some(audio_plan.clone()),
            source_video_start_secs: manifest.timing.source_start_time_secs,
            transport: StreamTransport::Nut,
        };

        let mut encoder = FfmpegFrameEncoder::open(runtime, encode_cfg)?;
        let mut global_frame_index = 0u64;
        let mut prev_emitted_pts: Option<i64> = None;
        let target_tb = manifest.timing.source_time_base.reduce();

        let mut interpolation = grid.map(|g| Interpolator::new(g, edited));
        let mut emit = |frame: &VideoFrame, live_provider: Option<&str>| {
            use crate::video::FrameSink;
            if frame.timestamp.index >= tapped {
                pre_encode_tap(frame);
                tapped += 1;
            }
            encoder.write_frame(frame)?;
            let done = frame.timestamp.index + 1;
            if done.is_multiple_of(options.limits.disk_recheck_interval_frames.max(1)) {
                check_available_space(output_parent, options.limits.min_free_disk_bytes, true)?;
            }
            if let Some(g) = grid {
                let report_provider = live_provider
                    .map(str::to_string)
                    .unwrap_or_else(|| "CPUExecutionProvider (session=CPU)".to_string());
                on_progress(make_progress(
                    VideoStage::Assembling,
                    done,
                    Some(g.count),
                    0,
                    total_segments,
                    Some(total_segments),
                    segments_reused,
                    0,
                    0,
                    None,
                    None,
                    report_provider,
                    Some(frame.timestamp),
                    Some(job_id.clone()),
                    false,
                    None,
                ));
            }
            assembly_boundary()
        };
        let mut seg_buf = Vec::new();
        for seg in &manifest.segments {
            check_cancelled()?;
            let mut reader =
                SegmentReader::open(runtime, job_dir, seg, output_format, &options.limits)?;
            let mut seg_frames = 0u64;
            while let Some(mut frame) = reader.next_frame_into(&mut seg_buf)? {
                check_cancelled()?;
                if frame.format != output_format {
                    return Err(VideoError::CorruptCheckpoint(format!(
                        "Segment {} yielded {}x{}, expected {}x{}",
                        seg.segment_index,
                        frame.format.width,
                        frame.format.height,
                        output_format.width,
                        output_format.height
                    )));
                }
                let raw_pts = frame.timestamp.pts.ok_or_else(|| {
                    VideoError::CorruptCheckpoint(format!(
                        "Segment {} frame {} missing PTS",
                        seg.segment_index, seg_frames
                    ))
                })?;
                let pts = if frame.timestamp.time_base == target_tb {
                    raw_pts
                } else {
                    Rational::rescale_q(raw_pts, frame.timestamp.time_base, target_tb).ok_or_else(
                        || {
                            VideoError::InvalidTiming(format!(
                                "Failed to rescale segment {} PTS to {}",
                                seg.segment_index, target_tb
                            ))
                        },
                    )?
                };
                if seg_frames == 0 && pts != seg.first_pts {
                    return Err(VideoError::CorruptCheckpoint(format!(
                        "Segment {} first PTS mismatch: expected {}, got {pts}",
                        seg.segment_index, seg.first_pts
                    )));
                }
                if let Some(prev) = prev_emitted_pts
                    && pts <= prev
                {
                    return Err(VideoError::InvalidTiming(format!(
                        "Non-monotonic PTS across checkpoint boundary at segment {} (prev {prev}, current {pts})",
                        seg.segment_index
                    )));
                }
                let duration_ticks = frame.timestamp.duration_ticks.and_then(|d| {
                    if frame.timestamp.time_base == target_tb {
                        Some(d)
                    } else {
                        Rational::rescale_q(d, frame.timestamp.time_base, target_tb)
                    }
                });
                // Hold the first picture at t=0 without pulling the rest
                // of the clip forward. A grid renderer handles its own hold.
                let output_pts = if edited && interpolation.is_none() && global_frame_index == 0 {
                    0
                } else {
                    pts
                };
                let duration_ticks = tail
                    .filter(|(last, _)| *last == output_pts)
                    .map(|(_, duration)| duration)
                    .or(duration_ticks);
                frame.timestamp = FrameTimestamp::from_pts(
                    global_frame_index,
                    Some(output_pts),
                    target_tb,
                    duration_ticks,
                );
                if let Some(engine) = &mut interpolation {
                    engine.push_reusing_with(
                        Some(frame),
                        &mut seg_buf,
                        rife_session.as_mut(),
                        &mut emit,
                    )?;
                } else {
                    emit(&frame, None)?;
                    seg_buf = frame.data;
                }
                prev_emitted_pts = Some(pts);
                global_frame_index += 1;
                seg_frames += 1;
            }
            let read_count = reader.finish()?;
            if read_count != seg.frame_count {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {} read count {} != expected {}",
                    seg.segment_index, read_count, seg.frame_count
                )));
            }
            if prev_emitted_pts != Some(seg.last_pts) {
                return Err(VideoError::CorruptCheckpoint(format!(
                    "Segment {} last PTS mismatch: expected {}, got {:?}",
                    seg.segment_index, seg.last_pts, prev_emitted_pts
                )));
            }
        }

        if let Some(engine) = &mut interpolation {
            engine.push_reusing_with(None, &mut seg_buf, rife_session.as_mut(), &mut emit)?;
            global_frame_index = engine.grid.count;
        }
        drop(seg_buf);
        let final_stage_provider = rife_session
            .as_ref()
            .map_or_else(|| provider.to_string(), |r| r.provider().to_string());
        on_progress(make_progress(
            VideoStage::Finalizing,
            global_frame_index,
            Some(global_frame_index),
            frames_reused,
            total_segments,
            Some(total_segments),
            segments_reused,
            tiles_per_frame,
            tiles_per_frame,
            None,
            Some(0.0),
            final_stage_provider,
            None,
            Some(job_id.clone()),
            false,
            Some("Verifying output timeline and publishing atomically".into()),
        ));

        let limits_ref = &options.limits;
        encoder.finish_encode_with_interpolator(interpolation, |temp_path, out_bytes| {
            let (final_hash, _) = sha256_file_streaming_uninterruptible(temp_path)?;
            manifest.workspace.expected_final_sha256 = Some(final_hash);
            manifest.workspace.expected_final_bytes = Some(out_bytes);
            manifest.updated_at_ms = unix_now_ms();
            save_manifest_atomic(job_dir, manifest, limits_ref)
        })
    };
    for k in candidates {
        match attempt(Some(k)) {
            Err(e) if super::acceleration::retryable(&e) => {
                fallback = true;
            }
            Ok(enc) => {
                return Ok((
                    enc,
                    rife_session
                        .as_ref()
                        .and_then(|r| r.executed_provider().map(str::to_owned)),
                ));
            }
            Err(e) => return Err(e),
        }
    }
    let mut result = attempt(None)?;
    result.encoder_fallback = fallback;
    Ok((
        result,
        rife_session
            .as_ref()
            .and_then(|r| r.executed_provider().map(str::to_owned)),
    ))
}

pub fn video_timing(
    metadata: &VideoMetadata,
    packet_timing: Option<&super::PacketTiming>,
) -> Result<SourceTimingInfo, VideoError> {
    let effective_fps = validate_enhanceable_video(metadata, packet_timing)?;
    let is_vfr = metadata.primary_video.frame_rate_mode == FrameRateMode::Variable
        || packet_timing.is_some_and(|p| p.frame_rate_mode == FrameRateMode::Variable);
    let reliable_total = packet_timing
        .as_ref()
        .filter(|p| !p.truncated && p.total_packets_seen > 0)
        .map(|p| p.total_packets_seen)
        .or(metadata.primary_video.exact_frame_count);
    let estimated_total = reliable_total.or(metadata.primary_video.estimated_frame_count);

    let resolved_mode = if is_vfr {
        FrameRateMode::Variable
    } else {
        packet_timing
            .as_ref()
            .map(|p| p.frame_rate_mode)
            .filter(|m| *m != FrameRateMode::Unknown)
            .unwrap_or(metadata.primary_video.frame_rate_mode)
    };

    let timing = SourceTimingInfo {
        source_time_base: metadata.primary_video.time_base.reduce(),
        source_r_frame_rate: metadata.primary_video.r_frame_rate,
        source_avg_frame_rate: metadata.primary_video.avg_frame_rate,
        effective_frame_rate: effective_fps,
        frame_rate_mode: resolved_mode,
        reliable_total_frames: reliable_total,
        estimated_total_frames: estimated_total,
        source_start_time_secs: metadata.primary_video.start_time_secs,
        source_duration_secs: metadata.duration_secs,
        first_packet_pts: packet_timing.as_ref().and_then(|p| p.first_pts),
        video_duration_ticks: metadata.primary_video.duration_ticks.or_else(|| {
            let pkt = packet_timing.as_ref().filter(|p| !p.truncated)?;
            pkt.last_pts?
                .checked_sub(pkt.first_pts?)?
                .checked_add(pkt.last_duration_ticks.filter(|d| *d > 0)?)
        }),
    };
    Ok(timing)
}

pub fn measure_duration(
    runtime: &FfmpegRuntime,
    metadata: &VideoMetadata,
    timing: &mut SourceTimingInfo,
    limits: &VideoLimits,
) -> Result<(), VideoError> {
    // For Matroska the audio can outlast the video. Measure the selected stream only.
    if timing.video_duration_ticks.is_none() {
        let mut first = None;
        let mut last = None;
        let (count, duration) = super::probe::visit_pts(
            runtime,
            &metadata.path,
            metadata.primary_video.index,
            limits,
            |_, pts| {
                first.get_or_insert(pts);
                last = Some(pts);
                Ok(())
            },
        )?;
        timing.video_duration_ticks = last
            .zip(first)
            .and_then(|(end, start)| end.checked_sub(start))
            .and_then(|span| span.checked_add(duration.filter(|d| *d > 0)?));
        timing.reliable_total_frames = Some(count);
        timing.estimated_total_frames = Some(count);
    }
    Ok(())
}

pub fn segment_length(
    timing: &SourceTimingInfo,
    requested: Option<u64>,
    limits: &VideoLimits,
) -> u64 {
    let frames = timing.reliable_total_frames.unwrap_or(limits.max_frames);
    // Reserve space for partial saves, provider labels and manifest metadata.
    let max = u64::from(limits.max_checkpoint_segments.saturating_sub(1).max(1))
        .min((limits.max_manifest_bytes.saturating_sub(16 * 1024) / 768).max(1));
    requested
        .unwrap_or(limits.default_segment_frames)
        .max(1)
        .max(frames.div_ceil(max))
}

pub fn planned_frames(
    timing: &SourceTimingInfo,
    mode: Option<FrameRateEnhancement>,
    limits: &VideoLimits,
) -> Result<Option<u64>, VideoError> {
    match mode {
        Some(m) => Grid::new(m, timing, limits).map(|g| Some(g.count)),
        None => Ok(timing
            .reliable_total_frames
            .or(timing.estimated_total_frames)),
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prepare_fresh_manifest(
    runtime: &FfmpegRuntime,
    _workspace: &VideoWorkspace,
    job_id: &str,
    input_path: &Path,
    output_path: &Path,
    options: &VideoEnhanceOptions,
    recovery: &RecoveryOptions,
    model_and_pref: Option<(&'static models::Model, provider::Preference)>,
) -> Result<
    (
        VideoJobManifest,
        VideoMetadata,
        AudioMuxPlan,
        EncodingProfile,
        FrameFormat,
        FrameFormat,
        FrameFormat,
    ),
    VideoError,
> {
    let abs_input = if input_path.is_absolute() {
        input_path.to_path_buf()
    } else {
        fs::canonicalize(input_path)?
    };
    let abs_output = if output_path.is_absolute() {
        output_path.to_path_buf()
    } else {
        std::env::current_dir()?.join(output_path)
    };

    let metadata = inspect_video(runtime, &abs_input, &options.limits)?;
    let packet_timing = match probe_packet_timestamps_bounded(
        runtime,
        &abs_input,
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

    let profile = resolve_encoding_profile(runtime, &abs_output, options)?;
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
    if active_transport != StreamTransport::Nut {
        return Err(VideoError::UnsupportedRecovery(
            "Checkpointed video recovery requires exact rational NUT transport".into(),
        ));
    }

    let checkpoint_codec =
        select_checkpoint_codec(&runtime.capabilities, recovery.checkpoint_codec)?;

    let input_format = metadata.primary_video.decoded_frame_format();
    let (model_identity, processor_preference, scaled_format, output_format) =
        if let Some((spec, pref)) = model_and_pref {
            let (sc, out) =
                resolve_video_output_format(input_format, spec.scale, options, &profile)?;
            (
                ModelIdentity {
                    model_id: spec.id.to_string(),
                    model_sha256: spec.hash.to_string(),
                    model_bytes: spec.bytes,
                    native_scale: spec.scale,
                    precision: "fp32".into(),
                },
                pref,
                sc,
                out,
            )
        } else {
            (
                ModelIdentity {
                    model_id: "deterministic".into(),
                    model_sha256: "0".repeat(64),
                    model_bytes: 0,
                    native_scale: 4,
                    precision: "fp32".into(),
                },
                if recovery
                    .interpolation
                    .is_some_and(FrameRateEnhancement::is_rife)
                {
                    recovery.rife_preference
                } else {
                    provider::Preference::Cpu
                },
                input_format,
                input_format,
            )
        };

    recovery.edit.check_mode(recovery.interpolation)?;
    let mut timing = video_timing(&metadata, packet_timing.as_ref())?;
    if recovery.interpolation.is_some() || recovery.edit.is_active() {
        measure_duration(runtime, &metadata, &mut timing, &options.limits)?;
    }
    let timing = recovery.edit.timing(&timing, &options.limits)?;
    let audio_plan = plan_edited_audio_mux(
        &metadata,
        profile.container,
        &runtime.capabilities,
        options.audio_policy,
        recovery.edit,
        timing.source_duration_secs,
    )?;
    let effective_seg_frames =
        segment_length(&timing, recovery.segment_max_frames, &options.limits);

    let (source_sha256, source_bytes) = sha256_file_streaming(&abs_input)?;
    let modified_unix_ms = fs::metadata(&abs_input)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64);

    let now_ms = unix_now_ms();
    let audio_streams: Vec<AudioStreamFingerprint> = audio_plan
        .streams
        .iter()
        .map(|s| AudioStreamFingerprint {
            source_stream_index: s.source_stream_index,
            source_audio_index: s.source_audio_index,
            source_codec: s.source_codec.clone(),
            expected_output_codec: s.action.expected_output_codec().to_string(),
            action_is_copy: s.action.is_copy(),
            channels: s.source_channels,
            sample_rate: s.source_sample_rate,
            language: s.language.clone(),
            title: s.title.clone(),
        })
        .collect();

    let manifest = VideoJobManifest {
        schema_version: if recovery.edit.is_active() {
            super::checkpoint::EDIT_SCHEMA
        } else if recovery.interpolation.is_some() {
            super::checkpoint::MOTION_SCHEMA
        } else {
            VIDEO_JOB_SCHEMA_VERSION
        },
        job_id: job_id.to_string(),
        created_at_ms: now_ms,
        updated_at_ms: now_ms,
        source: SourceIdentity {
            path: abs_input,
            file_size: source_bytes,
            modified_unix_ms,
            sha256: source_sha256,
            container: metadata.container,
            primary_video_stream_index: metadata.primary_video.index,
            codec_name: metadata.primary_video.codec_name.clone(),
            display_width: metadata.primary_video.display_width,
            display_height: metadata.primary_video.display_height,
            rotation_degrees: metadata.primary_video.rotation_degrees,
        },
        model: model_identity,
        enhancement: EnhancementSettings {
            scale: options.scale,
            target_width: options.target_width,
            target_height: options.target_height,
            allow_stretch: options.allow_stretch,
            output_width: output_format.width,
            output_height: output_format.height,
            scaled_width: scaled_format.width,
            scaled_height: scaled_format.height,
            denoise: options.denoise,
        },
        execution: ExecutionConfig {
            processor_preference,
            provider_policy: recovery.provider_policy,
            initial_provider: None,
            last_provider: None,
            provider_transitions: Vec::new(),
            fallback_count: 0,
        },
        output: OutputConfig {
            output_path: abs_output,
            container: profile.container,
            video_codec: profile.video_codec.clone(),
            video_encoder: profile.encoder.clone(),
            output_pix_fmt: profile.output_pix_fmt.clone(),
            encoder_extra_args: profile.extra_args.clone(),
            is_gpl_encoder: profile.is_gpl_encoder,
            prefer_lgpl: options.prefer_lgpl,
            accel_mode: options.accel_mode,
            verify_output: options.verify_output,
            transport: active_transport,
            checkpoint_codec,
            segment_max_frames: effective_seg_frames,
            interpolation: recovery.interpolation,
            edit: recovery.edit,
        },
        audio: AudioConfig {
            policy: options.audio_policy,
            stream_count: audio_streams.len(),
            streams: audio_streams,
        },
        timing,
        segments: Vec::new(),
        workspace: WorkspaceArtifactInfo {
            job_dir_name: format!("job-{job_id}"),
            total_checkpoint_bytes: 0,
            encoding_complete: false,
            expected_final_sha256: None,
            expected_final_bytes: None,
        },
        state: VideoJobState::Running,
        recovery_eligible: true,
        last_error: None,
        accumulated_inference_ms: 0,
        recovered_runs: 0,
    };

    if let Some(mode) = recovery.interpolation {
        Grid::new(mode, &manifest.timing, &options.limits)?;
    }
    Ok((
        manifest,
        metadata,
        audio_plan,
        profile,
        input_format,
        scaled_format,
        output_format,
    ))
}

fn verify_source_identity(source: &SourceIdentity) -> Result<(), String> {
    let meta = fs::symlink_metadata(&source.path).map_err(|e| {
        format!(
            "Source file '{}' is missing or inaccessible: {e}",
            source.path.display()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "Source path '{}' is no longer a regular file",
            source.path.display()
        ));
    }
    if meta.len() != source.file_size {
        return Err(format!(
            "Source file size changed (expected {} bytes, found {} bytes)",
            source.file_size,
            meta.len()
        ));
    }
    let (actual_hash, _) = sha256_file_streaming(&source.path)
        .map_err(|e| format!("Failed to verify source file checksum: {e}"))?;
    if actual_hash != source.sha256 {
        return Err("Source file content SHA-256 changed since job was created".into());
    }
    Ok(())
}

fn verify_resume_compatibility(
    manifest: &VideoJobManifest,
    runtime: &FfmpegRuntime,
    runner_model: Option<&models::Model>,
    runner_preference: Option<provider::Preference>,
    options: Option<&VideoEnhanceOptions>,
    recovery: &RecoveryOptions,
) -> Result<Option<String>, String> {
    let requested_policy = recovery.provider_policy;
    if let (Some(mode), Some(opts)) = (recovery.interpolation, options) {
        Grid::new(mode, &manifest.timing, &opts.limits).map_err(|e| e.to_string())?;
    }
    if !runtime.capabilities.supports_nut_transport() {
        return Err("Installed FFmpeg lacks NUT transport required to resume".into());
    }
    if manifest.output.checkpoint_codec == CheckpointCodec::Ffv1Nut
        && (!runtime.capabilities.can_encode_video("ffv1")
            || !runtime.capabilities.can_decode_video("ffv1"))
    {
        return Err("Installed FFmpeg lacks FFV1 codec required to read/write job segments".into());
    }
    if !runtime
        .capabilities
        .supports_muxer(manifest.output.container)
        || !runtime
            .capabilities
            .can_encode_video(&manifest.output.video_encoder)
    {
        return Err(format!(
            "Installed FFmpeg lacks required output muxer ({}) or encoder ('{}')",
            manifest.output.container, manifest.output.video_encoder
        ));
    }

    if let Some(spec) = runner_model
        && (spec.id != manifest.model.model_id
            || spec.hash != manifest.model.model_sha256
            || spec.bytes != manifest.model.model_bytes
            || spec.scale != manifest.model.native_scale)
    {
        return Err(format!(
            "Selected model '{}' (SHA-256 {}) does not match job manifest model '{}' (SHA-256 {})",
            spec.id, spec.hash, manifest.model.model_id, manifest.model.model_sha256
        ));
    }

    if let Some(opts) = options {
        if opts.scale != manifest.enhancement.scale
            || opts.target_width != manifest.enhancement.target_width
            || opts.target_height != manifest.enhancement.target_height
            || opts.allow_stretch != manifest.enhancement.allow_stretch
            || opts.denoise != manifest.enhancement.denoise
        {
            return Err("Enhancement settings (scale, target dimensions, stretch or denoise) do not match persisted job manifest".into());
        }
        if opts.audio_policy != manifest.audio.policy {
            return Err("Audio preservation policy does not match persisted job manifest".into());
        }
        if let Some(req_container) = opts.container
            && req_container != manifest.output.container
        {
            return Err(format!(
                "Requested output container {} does not match job manifest container {}",
                req_container, manifest.output.container
            ));
        }
        if let Some(ref req_prof) = opts.encoding_profile
            && (req_prof.container != manifest.output.container
                || req_prof.encoder != manifest.output.video_encoder
                || req_prof.output_pix_fmt != manifest.output.output_pix_fmt)
        {
            return Err("Requested encoding profile does not match persisted job manifest".into());
        }
    }

    let effective_policy = if requested_policy == ProviderResumePolicy::StrictSameProvider
        || manifest.execution.provider_policy == ProviderResumePolicy::StrictSameProvider
    {
        ProviderResumePolicy::StrictSameProvider
    } else {
        ProviderResumePolicy::AllowVerifiedFp32Fallback
    };

    let mut provider_note = None;
    if let Some(pref) = runner_preference
        && pref != manifest.execution.processor_preference
    {
        if effective_policy == ProviderResumePolicy::StrictSameProvider {
            return Err(format!(
                "StrictSameProvider policy rejected processor preference change from '{}' to '{}'",
                manifest.execution.processor_preference.as_str(),
                pref.as_str()
            ));
        }
        provider_note = Some(format!(
            "Resumed with processor preference '{}' (was '{}')",
            pref.as_str(),
            manifest.execution.processor_preference.as_str()
        ));
    }

    Ok(provider_note)
}

fn verify_segment_file(job_dir: &Path, seg: &crate::video::CompletedSegment) -> Result<(), String> {
    let path =
        VideoWorkspace::safe_join_file(job_dir, &seg.relative_path).map_err(|e| e.to_string())?;
    let meta = fs::symlink_metadata(&path)
        .map_err(|e| format!("missing or unreadable segment file: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err("segment path is not a regular file".into());
    }
    if meta.len() != seg.byte_size {
        return Err(format!(
            "byte size mismatch (expected {}, got {})",
            seg.byte_size,
            meta.len()
        ));
    }
    let (actual_hash, _) =
        sha256_file_streaming(&path).map_err(|e| format!("checksum read failed: {e}"))?;
    if actual_hash != seg.sha256 {
        return Err("SHA-256 checksum mismatch".into());
    }
    Ok(())
}

fn profile_from_manifest(out: &OutputConfig) -> EncodingProfile {
    EncodingProfile {
        container: out.container,
        video_codec: out.video_codec.clone(),
        encoder: out.video_encoder.clone(),
        output_pix_fmt: out.output_pix_fmt.clone(),
        extra_args: out.encoder_extra_args.clone(),
        is_gpl_encoder: out.is_gpl_encoder,
    }
}

// Keep the leading list of observed providers and the session field readable
// by the existing diagnostics view. Fallback notes are never kernel evidence.
fn combined_provider(upscale: &str, rife: &str) -> String {
    fn fields(label: &str) -> Option<(&str, &str, &str)> {
        let (used, rest) = label.strip_suffix(')')?.split_once(" (session=")?;
        let (session, details) = rest.split_once(" · ").unwrap_or((rest, ""));
        (!used.is_empty()).then_some((used, session, details))
    }
    let Some((interpolated, second, extra)) = fields(rife) else {
        return upscale.into();
    };
    let Some((scaled, first, details)) = fields(upscale) else {
        return rife.into();
    };
    let mut providers = scaled.split(" + ").collect::<Vec<_>>();
    for name in interpolated.split(" + ") {
        if !providers.contains(&name) {
            providers.push(name);
        }
    }
    format!(
        "{} (session={first} / RIFE {second} · {details} · RIFE {extra})",
        providers.join(" + ")
    )
}

fn execution_changed(previous: &str, current: &str) -> bool {
    // Old manifests predate reduced precision. Only read the active session,
    // as a failure note can also mention a previous TF32 or FP16 attempt.
    fn reduced_mode(label: &str) -> Option<&str> {
        label
            .split_once(" (session=")?
            .1
            .split(['·', ')'])
            .next()?
            .split_whitespace()
            .last()
            .filter(|s| matches!(*s, "TF32" | "FP16"))
    }
    provider_family(previous) != provider_family(current)
        || reduced_mode(previous) != reduced_mode(current)
}

fn provider_family(label: &str) -> &'static str {
    // Session diagnostics also list providers that did not execute any kernels.
    let lower = label
        .split(" (")
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if lower.contains("coreml") || lower.contains("core ml") {
        "coreml"
    } else if lower.contains("tensorrt") {
        "tensorrt"
    } else if lower.contains("cuda") {
        "cuda"
    } else if lower.contains("directml") || lower.contains("dmlexecutionprovider") {
        "directml"
    } else if lower.contains("migraphx") {
        "migraphx"
    } else if lower.contains("openvino") {
        "openvino"
    } else {
        "cpu"
    }
}

fn push_provider_transition(
    manifest: &mut VideoJobManifest,
    at_segment_index: u32,
    at_frame_index: u64,
    from_provider: String,
    to_provider: String,
    reason: String,
) {
    if manifest.execution.provider_transitions.len() < 64 {
        manifest
            .execution
            .provider_transitions
            .push(ProviderTransition {
                at_segment_index,
                at_frame_index,
                from_provider,
                to_provider,
                reason,
                timestamp_ms: unix_now_ms(),
            });
    }
}

fn apply_cleanup_policy(
    workspace: &VideoWorkspace,
    job_id: &str,
    policy: CleanupPolicy,
    exec_guard: &mut Option<crate::video::WorkspaceExecutionGuard>,
) -> Result<Option<CleanupReport>, VideoError> {
    match policy {
        CleanupPolicy::CleanSegmentsKeepManifest => {
            Ok(Some(workspace.cleanup_job_segments(job_id)?))
        }
        CleanupPolicy::RemoveJobDirOnComplete => {
            // Release lock handle BEFORE deleting `job_dir` so Windows never
            // hits ERROR_SHARING_VIOLATION on `job.lock`.
            drop(exec_guard.take());
            Ok(Some(workspace.cleanup_job(job_id)?))
        }
        CleanupPolicy::KeepAllForInspection => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn persist_interruption<F>(
    job_dir: &Path,
    manifest: &mut VideoJobManifest,
    limits: &VideoLimits,
    err: &VideoError,
    on_progress: &mut F,
    reliable_total: Option<u64>,
    total_segments_est: Option<u32>,
    segments_reused: u32,
    frames_reused: u64,
    tiles_per_frame: u32,
) where
    F: FnMut(VideoProgress),
{
    let has_checkpoints = !manifest.segments.is_empty();
    manifest.state = if has_checkpoints {
        VideoJobState::Resumable
    } else {
        VideoJobState::Failed
    };
    manifest.recovery_eligible = has_checkpoints;
    manifest.last_error = Some(err.to_string());
    manifest.updated_at_ms = unix_now_ms();
    let _ = save_manifest_atomic(job_dir, manifest, limits);

    on_progress(make_progress(
        if has_checkpoints {
            VideoStage::Interrupted
        } else {
            VideoStage::Failed
        },
        manifest.completed_frames(),
        reliable_total,
        frames_reused,
        manifest.segments.len() as u32,
        total_segments_est,
        segments_reused,
        0,
        tiles_per_frame,
        None,
        None,
        manifest.execution.last_provider.clone().unwrap_or_default(),
        None,
        Some(manifest.job_id.clone()),
        has_checkpoints,
        Some(err.to_string()),
    ));
}

#[allow(clippy::too_many_arguments)]
fn handle_terminal_error<F>(
    job_dir: &Path,
    manifest: &mut VideoJobManifest,
    limits: &VideoLimits,
    err: &VideoError,
    on_progress: &mut F,
    reliable_total: Option<u64>,
    total_segments_est: Option<u32>,
    segments_reused: u32,
    frames_reused: u64,
    tiles_per_frame: u32,
) where
    F: FnMut(VideoProgress),
{
    match err {
        VideoError::Cancelled => {
            manifest.state = VideoJobState::Cancelled;
            manifest.recovery_eligible = false;
            manifest.last_error = Some("Cancelled by user".into());
            manifest.updated_at_ms = unix_now_ms();
            let _ = save_manifest_atomic(job_dir, manifest, limits);
            on_progress(make_progress(
                VideoStage::Cancelled,
                manifest.completed_frames(),
                reliable_total,
                frames_reused,
                manifest.segments.len() as u32,
                total_segments_est,
                segments_reused,
                0,
                tiles_per_frame,
                None,
                None,
                manifest.execution.last_provider.clone().unwrap_or_default(),
                None,
                Some(manifest.job_id.clone()),
                false,
                Some("Cancelled".into()),
            ));
        }
        VideoError::InsufficientDiskSpace { .. } | VideoError::Timeout { .. } => {
            persist_interruption(
                job_dir,
                manifest,
                limits,
                err,
                on_progress,
                reliable_total,
                total_segments_est,
                segments_reused,
                frames_reused,
                tiles_per_frame,
            );
        }
        _ => {
            manifest.state = VideoJobState::Failed;
            manifest.recovery_eligible = false;
            manifest.last_error = Some(err.to_string());
            manifest.updated_at_ms = unix_now_ms();
            let _ = save_manifest_atomic(job_dir, manifest, limits);
            on_progress(make_progress(
                VideoStage::Failed,
                manifest.completed_frames(),
                reliable_total,
                frames_reused,
                manifest.segments.len() as u32,
                total_segments_est,
                segments_reused,
                0,
                tiles_per_frame,
                None,
                None,
                manifest.execution.last_provider.clone().unwrap_or_default(),
                None,
                Some(manifest.job_id.clone()),
                false,
                Some(err.to_string()),
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_progress(
    stage: VideoStage,
    completed_frames: u64,
    total_frames: Option<u64>,
    recovered_frames: u64,
    completed_segments: u32,
    total_segments: Option<u32>,
    recovered_segments: u32,
    frame_tiles_done: u32,
    frame_tiles_total: u32,
    processing_fps: Option<f64>,
    eta_secs: Option<f64>,
    provider: String,
    last_timestamp: Option<FrameTimestamp>,
    job_id: Option<String>,
    recoverable: bool,
    message: Option<String>,
) -> VideoProgress {
    let partial = if stage == VideoStage::Enhancing && frame_tiles_total > 0 {
        f64::from(frame_tiles_done) / f64::from(frame_tiles_total)
    } else {
        0.0
    };
    let progress_fraction = total_frames
        .filter(|&t| t > 0)
        .map(|t| ((completed_frames as f64 + partial) / t as f64).clamp(0.0, 1.0));
    VideoProgress {
        stage,
        completed_frames,
        total_frames,
        recovered_frames,
        completed_segments,
        total_segments,
        recovered_segments,
        frame_tiles_done,
        frame_tiles_total,
        processing_fps,
        eta_secs,
        progress_fraction,
        provider,
        last_timestamp,
        job_id,
        recoverable,
        message,
    }
}

fn build_timing_metadata(
    metadata: &VideoMetadata,
    manifest: &VideoJobManifest,
    encode: &EncodeSummary,
    audio_plan: AudioMuxPlan,
) -> TimingMetadata {
    let output_meta = encode.verified_metadata.as_ref();
    let observed_mode = encode.timestamp_stats.observed_mode();
    let resolved_mode = if observed_mode != FrameRateMode::Unknown {
        observed_mode
    } else {
        manifest.timing.frame_rate_mode
    };
    TimingMetadata {
        source_time_base: manifest.timing.source_time_base,
        output_time_base: output_meta.map(|m| m.primary_video.time_base),
        source_r_frame_rate: manifest.timing.source_r_frame_rate,
        source_avg_frame_rate: manifest.timing.source_avg_frame_rate,
        effective_frame_rate: manifest.timing.effective_frame_rate,
        frame_rate_mode: resolved_mode,
        transport: encode.transport,
        source_start_time_secs: manifest.timing.source_start_time_secs,
        output_start_time_secs: output_meta.and_then(|m| m.primary_video.start_time_secs),
        source_duration_secs: manifest.timing.source_duration_secs,
        output_duration_secs: output_meta.and_then(|m| m.duration_secs),
        output_frame_rate: output_meta.and_then(|m| m.primary_video.effective_frame_rate()),
        frame_timestamps: encode.timestamps.clone(),
        timestamp_stats: encode.timestamp_stats.clone(),
        source_audio_streams: metadata.audio_streams.clone(),
        audio_plan,
        timeline_verification: encode.timeline_verification.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_enhance_summary(
    metadata: VideoMetadata,
    decode: DecodeSummary,
    encode: EncodeSummary,
    manifest: &VideoJobManifest,
    audio_plan: AudioMuxPlan,
    output_format: FrameFormat,
    denoise: crate::Denoise,
    provider: String,
    metrics: VideoEnhanceMetrics,
) -> VideoEnhanceSummary {
    let timing = build_timing_metadata(&metadata, manifest, &encode, audio_plan);
    VideoEnhanceSummary {
        input_metadata: metadata,
        decode,
        encode,
        timing,
        metrics,
        model_id: manifest.model.model_id.clone(),
        scale: manifest.enhancement.scale,
        output_format,
        provider,
        denoise,
    }
}

fn output_limits(grid: Option<Grid>, limits: &VideoLimits) -> VideoLimits {
    let mut output = limits.clone();
    if let Some(g) = grid {
        output.max_frames = g.count;
    }
    output
}

fn output_grid(
    manifest: &VideoJobManifest,
    limits: &crate::video::VideoLimits,
) -> Result<Option<Grid>, VideoError> {
    manifest
        .output
        .interpolation
        .map(|mode| Grid::new(mode, &manifest.timing, limits))
        .transpose()
}

// Source-rate checkpoints stay unchanged. Scale the compressed output
// estimate by the target/source cadence ratio for every disk check.
fn job_space(
    manifest: &VideoJobManifest,
    remaining: Option<u64>,
    source: &super::VideoStreamInfo,
    output: FrameFormat,
    workspace: &Path,
    destination: &Path,
    limits: &VideoLimits,
) -> super::DiskSpaceEstimate {
    estimate_disk_space(
        output,
        remaining,
        manifest.output.edit.source_bytes(
            manifest.source.file_size,
            source.duration_secs,
            manifest.timing.source_duration_secs,
        ),
        source.decoded_frame_format(),
        manifest.timing.source_duration_secs,
        manifest.timing.effective_frame_rate,
        manifest.output.checkpoint_codec,
        manifest.output.segment_max_frames,
        workspace,
        destination,
        limits,
    )
    .with_interpolation(
        manifest.timing.effective_frame_rate,
        manifest.output.interpolation,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_provider_includes_rife_cpu_retry_and_both_session_modes() {
        let up = "CUDAExecutionProvider (session=CUDA#0 fixed TF32 · CUDA=yes)";
        let cpu = "CPUExecutionProvider (session=CPU · fallback: TensorRT#0 fixed FP16 execution: failed)";
        let summary = combined_provider(up, cpu);
        assert!(summary.starts_with(
            "CUDAExecutionProvider + CPUExecutionProvider (session=CUDA#0 fixed TF32 / RIFE CPU · "
        ));
        assert!(summary.contains("fallback: TensorRT#0 fixed FP16"));
        assert_eq!(combined_provider(up, " (session=CPU · CUDA=yes)"), up);
        let same = combined_provider(
            up,
            "CUDAExecutionProvider (session=CUDA#0 dynamic FP32 · CUDA=yes)",
        );
        assert!(same.starts_with(
            "CUDAExecutionProvider (session=CUDA#0 fixed TF32 / RIFE CUDA#0 dynamic FP32 · "
        ));
    }

    #[test]
    fn checkpoint_records_precision_changes_without_mistaking_fallback_notes_for_modes() {
        let full = "CUDAExecutionProvider (session=CUDA#0 fixed FP32 · fallback: CUDA#0 fixed TF32 execution: failed)";
        let fast = "CUDAExecutionProvider (session=CUDA#0 fixed TF32 · CUDA=yes)";
        let old = "CUDAExecutionProvider (session=CUDA#0 fixed · CUDA=yes)";
        let trt = "TensorrtExecutionProvider (session=TensorRT#0 fixed FP16 · CUDA=yes)";
        assert_eq!(provider_family(fast), provider_family(full));
        assert!(execution_changed(fast, full));
        assert!(!execution_changed(old, full));
        assert!(execution_changed(
            "TensorrtExecutionProvider (session=TensorRT#0 fixed)",
            trt
        ));
    }

    #[test]
    fn provider_family_groups_accelerators_and_cpu_accurately() {
        assert_eq!(provider_family("Core ML (fixed)"), "coreml");
        assert_eq!(provider_family("CoreML"), "coreml");
        assert_eq!(provider_family("TensorRT"), "tensorrt");
        assert_eq!(provider_family("CUDA"), "cuda");
        assert_eq!(provider_family("DirectML"), "directml");
        assert_eq!(provider_family("MIGraphX"), "migraphx");
        assert_eq!(provider_family("OpenVINO GPU"), "openvino");
        assert_eq!(provider_family("CPU"), "cpu");
        assert_eq!(
            provider_family("CPUExecutionProvider (session=CPU · CUDA=yes · fallback: DirectML)"),
            "cpu"
        );
        assert_eq!(
            provider_family(
                "CPUExecutionProvider + DmlExecutionProvider (session=DirectML · CUDA=no)"
            ),
            "directml"
        );
    }

    #[test]
    fn throughput_meter_excludes_cold_frame_and_returns_none_when_uncertain() {
        let mut meter = ThroughputMeter::new(true);
        assert_eq!(meter.fps(), None);
        assert_eq!(meter.eta_secs(0, Some(100)), None);

        // First frame on a cold session is excluded from steady-state throughput.
        meter.record_active_frame(Duration::from_secs(5));
        assert_eq!(meter.fps(), None);

        // Subsequent active frames contribute to steady-state FPS.
        meter.record_active_frame(Duration::from_millis(100));
        meter.record_active_frame(Duration::from_millis(100));
        let fps = meter.fps().unwrap();
        assert!((fps - 10.0).abs() < 0.01, "expected ~10 fps, got {fps}");
        let eta = meter.eta_secs(20, Some(100)).unwrap();
        assert!((eta - 8.0).abs() < 0.01, "expected ~8s ETA, got {eta}");

        // Uncertain total_frames must yield None ETA and None progress_fraction.
        assert_eq!(meter.eta_secs(20, None), None);
        let prog = make_progress(
            VideoStage::Enhancing,
            20,
            None,
            0,
            1,
            None,
            0,
            1,
            1,
            Some(fps),
            None,
            "CPU".into(),
            None,
            Some("job1".into()),
            false,
            None,
        );
        assert_eq!(prog.progress_fraction, None);
        assert_eq!(prog.eta_secs, None);
    }
}
