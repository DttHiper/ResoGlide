//! Dedicated application-owned video job workspace, exclusive job/inference
//! locking, realistic disk-space estimation and safe artifact cleanup (M4.4).
//!
//! Safety guarantees:
//! - Only operates inside an absolute, non-symlink workspace directory carrying
//!   the dedicated `.resoglide-video-workspace-v1` marker file (with safe
//!   upgrade recognition for legacy `.pixelora-video-workspace-v1` workspaces).
//! - Rejects path traversal (`..`, path separators, drive prefixes) and symlink
//!   escapes on every file and directory operation.
//! - Prevents duplicate job execution and concurrent video inference both
//!   in-process (threads) and across OS processes via `fs2` file locks.
//! - Never deletes original user media, destination outputs or unrelated files.

use crate::video::{
    FrameFormat, FrameRateEnhancement, Rational, VideoError, VideoLimits,
    checkpoint::CheckpointCodec,
};
use fs2::FileExt;
use std::{
    collections::HashSet,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

pub const WORKSPACE_MARKER_FILE: &str = ".resoglide-video-workspace-v1";
/// Legacy workspace marker retained strictly for safe migration of existing Pixelora video checkpoints.
pub const LEGACY_WORKSPACE_MARKER_FILE: &str = ".pixelora-video-workspace-v1";
pub const WORKSPACE_INFERENCE_LOCK_FILE: &str = "inference.lock";
pub const JOB_LOCK_FILE: &str = "job.lock";
pub const MANIFEST_FILE: &str = "manifest.json";

static ACTIVE_WORKSPACES: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
static ACTIVE_JOBS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

fn active_workspaces() -> &'static Mutex<HashSet<PathBuf>> {
    ACTIVE_WORKSPACES.get_or_init(|| Mutex::new(HashSet::new()))
}

fn active_jobs() -> &'static Mutex<HashSet<PathBuf>> {
    ACTIVE_JOBS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Summary of temporary checkpoint artifacts reclaimed during safe cleanup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub files_removed: u64,
    pub bytes_reclaimed: u64,
    pub job_dir_removed: bool,
}

/// Realistic preflight and mid-run disk-space estimate for a checkpointed
/// long-video job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSpaceEstimate {
    pub estimated_checkpoint_bytes: u64,
    pub estimated_final_output_bytes: u64,
    pub reserve_bytes: u64,
    pub required_workspace_bytes: u64,
    pub required_output_bytes: u64,
    pub same_volume: bool,
}

/// Exclusive execution guard holding both the workspace-level active-inference
/// lock (preventing concurrent inference) and the per-job lock (preventing
/// duplicate execution of the same job).
pub struct WorkspaceExecutionGuard {
    workspace_key: PathBuf,
    job_key: PathBuf,
    job_lock_file: Option<File>,
    workspace_lock_file: Option<File>,
}

impl Drop for WorkspaceExecutionGuard {
    fn drop(&mut self) {
        // Release OS locks and close file handles BEFORE releasing in-process
        // guards so Windows never sees an open lock handle on subsequent cleanup.
        if let Some(f) = self.job_lock_file.take() {
            let _ = f.unlock();
            drop(f);
        }
        if let Some(f) = self.workspace_lock_file.take() {
            let _ = f.unlock();
            drop(f);
        }
        if let Ok(mut set) = active_jobs().lock() {
            set.remove(&self.job_key);
        }
        if let Ok(mut set) = active_workspaces().lock() {
            set.remove(&self.workspace_key);
        }
    }
}

/// Dedicated, marker-verified temporary workspace owning persistent video job
/// manifests, locks and lossless checkpoint segments.
#[derive(Debug, Clone)]
pub struct VideoWorkspace {
    root: PathBuf,
}

impl VideoWorkspace {
    /// Opens an existing ResoGlide video workspace (upgrading a legacy
    /// Pixelora workspace marker non-destructively if present) or initializes a
    /// new empty directory as a dedicated workspace. Refuses relative paths,
    /// symlinks, regular files and non-empty directories lacking the workspace
    /// marker so user media directories can never be treated as temporary
    /// workspaces.
    pub fn open_or_create(root: impl AsRef<Path>) -> Result<Self, VideoError> {
        let root_path = root.as_ref();
        if !root_path.is_absolute() {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Video workspace path must be absolute: '{}'",
                root_path.display()
            )));
        }

        if let Ok(meta) = fs::symlink_metadata(root_path) {
            if meta.file_type().is_symlink() {
                return Err(VideoError::UnsafeWorkspacePath(format!(
                    "Refusing symlink as video workspace root: '{}'",
                    root_path.display()
                )));
            }
            if !meta.is_dir() {
                return Err(VideoError::UnsafeWorkspacePath(format!(
                    "Video workspace root is not a directory: '{}'",
                    root_path.display()
                )));
            }
            let marker = root_path.join(WORKSPACE_MARKER_FILE);
            match fs::symlink_metadata(&marker) {
                Ok(m) if m.file_type().is_symlink() || !m.is_file() => {
                    return Err(VideoError::UnsafeWorkspacePath(format!(
                        "Workspace marker '{}' is not a regular file",
                        marker.display()
                    )));
                }
                Ok(_) => {}
                Err(_) => {
                    let legacy = root_path.join(LEGACY_WORKSPACE_MARKER_FILE);
                    match fs::symlink_metadata(&legacy) {
                        Ok(m) if !m.file_type().is_symlink() && m.is_file() => {
                            write_workspace_marker(&marker)?;
                        }
                        Ok(_) => {
                            return Err(VideoError::UnsafeWorkspacePath(format!(
                                "Legacy workspace marker '{}' is not a regular file",
                                legacy.display()
                            )));
                        }
                        Err(_) => {
                            let mut entries = fs::read_dir(root_path)?;
                            if entries.next().is_some() {
                                return Err(VideoError::UnsafeWorkspacePath(format!(
                                    "Refusing non-empty directory without ResoGlide workspace marker: '{}'",
                                    root_path.display()
                                )));
                            }
                            write_workspace_marker(&marker)?;
                        }
                    }
                }
            }
        } else {
            create_private_dir_all(root_path)?;
            let marker = root_path.join(WORKSPACE_MARKER_FILE);
            write_workspace_marker(&marker)?;
        }

        let canonical = fs::canonicalize(root_path)?;
        Ok(Self { root: canonical })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Validates that `job_id` is a safe single-segment ASCII identifier.
    pub fn validate_job_id(job_id: &str) -> Result<(), VideoError> {
        if job_id.is_empty() || job_id.len() > 64 {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Job ID must be 1..=64 ASCII characters, got length {}",
                job_id.len()
            )));
        }
        if !job_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Job ID '{job_id}' contains forbidden characters (only [A-Za-z0-9_-] allowed)"
            )));
        }
        Ok(())
    }

    /// Generates a unique, safe ASCII job identifier.
    pub fn generate_job_id() -> String {
        let now_ms = crate::video::checkpoint::unix_now_ms();
        let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("vjob-{}-{now_ms}-{seq}", std::process::id())
    }

    /// Safely joins a single filename inside `dir`, rejecting path traversal,
    /// separators, drive prefixes and symlinks.
    pub fn safe_join_file(dir: &Path, single_name: &str) -> Result<PathBuf, VideoError> {
        if single_name.is_empty()
            || single_name == "."
            || single_name == ".."
            || single_name.contains('/')
            || single_name.contains('\\')
            || single_name.contains(':')
            || single_name.contains('\0')
        {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Unsafe relative artifact filename: '{single_name}'"
            )));
        }
        let joined = dir.join(single_name);
        if let Ok(meta) = fs::symlink_metadata(&joined)
            && meta.file_type().is_symlink()
        {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Refusing symlink artifact path: '{}'",
                joined.display()
            )));
        }
        Ok(joined)
    }

    /// Verifies that the workspace root still exists, is not a symlink and
    /// carries the dedicated marker file.
    pub fn verify_marker(&self) -> Result<(), VideoError> {
        let root_meta = fs::symlink_metadata(&self.root)?;
        if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Workspace root '{}' is invalid or a symlink",
                self.root.display()
            )));
        }
        let marker = self.root.join(WORKSPACE_MARKER_FILE);
        let marker_meta = fs::symlink_metadata(&marker).map_err(|_| {
            VideoError::UnsafeWorkspacePath(format!(
                "Workspace marker missing at '{}'",
                marker.display()
            ))
        })?;
        if marker_meta.file_type().is_symlink() || !marker_meta.is_file() {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Workspace marker '{}' is not a regular file",
                marker.display()
            )));
        }
        Ok(())
    }

    /// Returns the validated job directory path without creating it.
    pub fn job_dir(&self, job_id: &str) -> Result<PathBuf, VideoError> {
        Self::validate_job_id(job_id)?;
        self.verify_marker()?;
        let dir = self.root.join(format!("job-{job_id}"));
        if let Ok(meta) = fs::symlink_metadata(&dir)
            && (meta.file_type().is_symlink() || !meta.is_dir())
        {
            return Err(VideoError::UnsafeWorkspacePath(format!(
                "Job directory '{}' is invalid or a symlink",
                dir.display()
            )));
        }
        Ok(dir)
    }

    /// Ensures the validated job directory exists with private permissions.
    pub fn ensure_job_dir(&self, job_id: &str) -> Result<PathBuf, VideoError> {
        let dir = self.job_dir(job_id)?;
        if !dir.exists() {
            create_private_dir_all(&dir)?;
        }
        Ok(dir)
    }

    /// Lists all valid `job-*` identifiers currently present in the workspace.
    pub fn list_job_ids(&self) -> Result<Vec<String>, VideoError> {
        self.verify_marker()?;
        let mut ids = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let meta = fs::symlink_metadata(entry.path())?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            if let Some(name) = entry.file_name().to_str()
                && let Some(id) = name.strip_prefix("job-")
                && Self::validate_job_id(id).is_ok()
            {
                ids.push(id.to_string());
            }
        }
        ids.sort();
        Ok(ids)
    }

    /// Acquires exclusive workspace inference and per-job locks, preventing
    /// both duplicate execution of the same job and concurrent video inference
    /// in the same workspace.
    pub fn acquire_execution_lock(
        &self,
        job_id: &str,
    ) -> Result<WorkspaceExecutionGuard, VideoError> {
        self.verify_marker()?;
        let job_dir = self.ensure_job_dir(job_id)?;

        // 1. In-process workspace lock
        {
            let mut ws_set = active_workspaces()
                .lock()
                .map_err(|_| VideoError::JobBusy("Workspace lock mutex poisoned".into()))?;
            if ws_set.contains(&self.root) {
                return Err(VideoError::JobBusy(format!(
                    "Another video job is already active in workspace '{}'",
                    self.root.display()
                )));
            }
            ws_set.insert(self.root.clone());
        }

        // 2. In-process per-job lock
        {
            let mut job_set = match active_jobs().lock() {
                Ok(g) => g,
                Err(_) => {
                    if let Ok(mut ws_set) = active_workspaces().lock() {
                        ws_set.remove(&self.root);
                    }
                    return Err(VideoError::JobBusy("Job lock mutex poisoned".into()));
                }
            };
            if job_set.contains(&job_dir) {
                if let Ok(mut ws_set) = active_workspaces().lock() {
                    ws_set.remove(&self.root);
                }
                return Err(VideoError::JobBusy(format!(
                    "Video job '{job_id}' is already running"
                )));
            }
            job_set.insert(job_dir.clone());
        }

        let release_in_process = |ws_root: &Path, j_dir: &Path| {
            if let Ok(mut set) = active_jobs().lock() {
                set.remove(j_dir);
            }
            if let Ok(mut set) = active_workspaces().lock() {
                set.remove(ws_root);
            }
        };

        // 3. Cross-process workspace inference lock
        let ws_lock_path = Self::safe_join_file(&self.root, WORKSPACE_INFERENCE_LOCK_FILE)?;
        let ws_lock_file = match open_lock_file(&ws_lock_path) {
            Ok(f) => f,
            Err(e) => {
                release_in_process(&self.root, &job_dir);
                return Err(e);
            }
        };
        if ws_lock_file.try_lock_exclusive().is_err() {
            drop(ws_lock_file);
            release_in_process(&self.root, &job_dir);
            return Err(VideoError::JobBusy(format!(
                "Another process is currently running video inference in workspace '{}'",
                self.root.display()
            )));
        }
        write_lock_metadata(&ws_lock_file, job_id);

        // 4. Cross-process per-job lock
        let job_lock_path = Self::safe_join_file(&job_dir, JOB_LOCK_FILE)?;
        let job_lock_file = match open_lock_file(&job_lock_path) {
            Ok(f) => f,
            Err(e) => {
                let _ = ws_lock_file.unlock();
                drop(ws_lock_file);
                release_in_process(&self.root, &job_dir);
                return Err(e);
            }
        };
        if job_lock_file.try_lock_exclusive().is_err() {
            drop(job_lock_file);
            let _ = ws_lock_file.unlock();
            drop(ws_lock_file);
            release_in_process(&self.root, &job_dir);
            return Err(VideoError::JobBusy(format!(
                "Video job '{job_id}' is locked by another running process"
            )));
        }
        write_lock_metadata(&job_lock_file, job_id);

        Ok(WorkspaceExecutionGuard {
            workspace_key: self.root.clone(),
            job_key: job_dir,
            job_lock_file: Some(job_lock_file),
            workspace_lock_file: Some(ws_lock_file),
        })
    }

    /// Returns `true` if `job_id` is currently actively locked by this process
    /// or another OS process.
    pub fn is_job_locked(&self, job_id: &str) -> Result<bool, VideoError> {
        let job_dir = self.job_dir(job_id)?;
        if !job_dir.exists() {
            return Ok(false);
        }
        if let Ok(set) = active_jobs().lock()
            && set.contains(&job_dir)
        {
            return Ok(true);
        }
        let job_lock_path = Self::safe_join_file(&job_dir, JOB_LOCK_FILE)?;
        if !job_lock_path.exists() {
            return Ok(false);
        }
        let file = open_lock_file(&job_lock_path)?;
        match file.try_lock_exclusive() {
            Ok(()) => {
                let _ = file.unlock();
                drop(file);
                Ok(false)
            }
            Err(_) => Ok(true),
        }
    }

    /// Removes only temporary segment and staging files inside `job_dir` while
    /// keeping `manifest.json` intact. Never touches symlinks or paths outside
    /// this workspace.
    pub fn cleanup_job_segments(&self, job_id: &str) -> Result<CleanupReport, VideoError> {
        self.verify_marker()?;
        let job_dir = self.job_dir(job_id)?;
        if !job_dir.exists() {
            return Ok(CleanupReport::default());
        }
        let empty: HashSet<&str> = HashSet::new();
        self.sweep_orphan_temps(&job_dir, &empty)
    }

    /// Removes uncommitted `.seg_*` / `.manifest*` temp files and any `seg_*.nut`
    /// files not listed in `kept_segment_names` inside `job_dir`.
    pub fn sweep_orphan_temps(
        &self,
        job_dir: &Path,
        kept_segment_names: &HashSet<&str>,
    ) -> Result<CleanupReport, VideoError> {
        self.verify_marker()?;
        verify_dir_inside_workspace(&self.root, job_dir)?;
        let mut report = CleanupReport::default();
        for entry in fs::read_dir(job_dir)? {
            let entry = entry?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)?;
            if meta.file_type().is_symlink() {
                return Err(VideoError::UnsafeWorkspacePath(format!(
                    "Refusing symlink inside job directory: '{}'",
                    path.display()
                )));
            }
            if !meta.is_file() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let is_temp = name.starts_with(".seg_") || name.starts_with(".manifest");
            let is_unlisted_seg = name.starts_with("seg_")
                && name.ends_with(".nut")
                && !kept_segment_names.contains(name.as_str());
            if is_temp || is_unlisted_seg {
                let size = meta.len();
                fs::remove_file(&path)?;
                report.files_removed += 1;
                report.bytes_reclaimed += size;
            }
        }
        Ok(report)
    }

    /// Safely deletes an inactive job's entire temporary directory inside this
    /// workspace. Fails with `JobBusy` if the job is currently running, refuses
    /// any symlink or escape outside the workspace, and never touches original
    /// source or final destination media.
    pub fn cleanup_job(&self, job_id: &str) -> Result<CleanupReport, VideoError> {
        self.verify_marker()?;
        let job_dir = self.job_dir(job_id)?;
        if !job_dir.exists() {
            return Ok(CleanupReport::default());
        }
        verify_dir_inside_workspace(&self.root, &job_dir)?;

        if self.is_job_locked(job_id)? {
            return Err(VideoError::JobBusy(format!(
                "Cannot clean up video job '{job_id}' while it is running"
            )));
        }

        let mut report = CleanupReport::default();
        for entry in fs::read_dir(&job_dir)? {
            let entry = entry?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)?;
            if meta.file_type().is_symlink() {
                return Err(VideoError::UnsafeWorkspacePath(format!(
                    "Refusing to remove symlink inside job directory: '{}'",
                    path.display()
                )));
            }
            if meta.is_file() {
                let size = meta.len();
                fs::remove_file(&path)?;
                report.files_removed += 1;
                report.bytes_reclaimed += size;
            } else if meta.is_dir() {
                return Err(VideoError::UnsafeWorkspacePath(format!(
                    "Unexpected nested directory inside job directory: '{}'",
                    path.display()
                )));
            }
        }
        fs::remove_dir(&job_dir)?;
        report.job_dir_removed = true;
        Ok(report)
    }
}

/// Computes realistic remaining checkpoint storage and final output storage
/// estimates for preflight and mid-run disk-space validation.
#[allow(clippy::too_many_arguments)]
pub fn estimate_disk_space(
    output_format: FrameFormat,
    remaining_frames: Option<u64>,
    source_bytes: u64,
    input_format: FrameFormat,
    duration_secs: Option<f64>,
    effective_fps: Rational,
    checkpoint_codec: CheckpointCodec,
    segment_max_frames: u64,
    workspace_dir: &Path,
    output_dir: &Path,
    limits: &VideoLimits,
) -> DiskSpaceEstimate {
    let frame_bytes = output_format.byte_len().unwrap_or(0) as u64;
    let est_frames = remaining_frames
        .or_else(|| {
            duration_secs
                .filter(|&d| d > 0.0)
                .filter(|_| effective_fps.is_valid())
                .map(|d| (d * effective_fps.as_f64()).ceil().max(1.0) as u64)
        })
        .unwrap_or_else(|| segment_max_frames.saturating_mul(2).max(1));

    let per_frame_checkpoint_bytes = match checkpoint_codec {
        // Conservative lossless FFV1-in-NUT estimate (~45% of raw RGB24 + header overhead).
        CheckpointCodec::Ffv1Nut => (frame_bytes.saturating_mul(9) / 20).max(4096),
        // Uncompressed RGB24 in NUT (~102% of raw RGB24).
        CheckpointCodec::RawNut => frame_bytes.saturating_mul(51) / 50 + 64,
    };

    let estimated_checkpoint_bytes = est_frames.saturating_mul(per_frame_checkpoint_bytes);

    let in_px = input_format.pixel_count().max(1);
    let out_px = output_format.pixel_count().max(1);
    let pixel_ratio = (out_px as f64 / in_px as f64).clamp(1.0, 4.0);
    let scaled_source = ((source_bytes as f64) * pixel_ratio * 1.25).ceil() as u64;
    // The 12 Mbit/s floor assumes ordinary footage. At very low source
    // rates cap it at 64 KiB per frame before scaling to the target rate.
    let floor_per_second = (effective_fps.as_f64() * 65_536.0).min(1_500_000.0);
    let duration_floor = duration_secs
        .filter(|&d| d > 0.0)
        .map(|d| (d * floor_per_second).ceil() as u64)
        .unwrap_or(0);
    let estimated_final_output_bytes = scaled_source.max(duration_floor).max(64 * 1024);

    DiskSpaceEstimate::new(
        estimated_checkpoint_bytes,
        estimated_final_output_bytes,
        limits.min_free_disk_bytes,
        paths_on_same_volume(workspace_dir, output_dir),
    )
}

impl DiskSpaceEstimate {
    fn new(
        estimated_checkpoint_bytes: u64,
        estimated_final_output_bytes: u64,
        reserve_bytes: u64,
        same_volume: bool,
    ) -> Self {
        let required_output_bytes = estimated_final_output_bytes.saturating_add(reserve_bytes);
        let required_workspace_bytes = estimated_checkpoint_bytes.saturating_add(if same_volume {
            required_output_bytes
        } else {
            reserve_bytes
        });
        Self {
            estimated_checkpoint_bytes,
            estimated_final_output_bytes,
            reserve_bytes,
            required_workspace_bytes,
            required_output_bytes,
            same_volume,
        }
    }

    /// Interpolation runs during assembly. Scale the entire compressed estimate,
    /// including its low-bitrate floor, while keeping source-rate checkpoints.
    pub fn with_interpolation(self, source: Rational, mode: Option<FrameRateEnhancement>) -> Self {
        let factor = match mode {
            None => return self,
            Some(FrameRateEnhancement::Double | FrameRateEnhancement::RifeDouble) => 2.0,
            Some(FrameRateEnhancement::RifeSlow { factor, rate }) => {
                rate.as_f64() / source.as_f64() * f64::from(factor)
            }
            Some(FrameRateEnhancement::Target(rate) | FrameRateEnhancement::RifeTarget(rate)) => {
                rate.as_f64() / source.as_f64()
            }
        };
        Self::new(
            self.estimated_checkpoint_bytes,
            (self.estimated_final_output_bytes as f64 * factor).ceil() as u64,
            self.reserve_bytes,
            self.same_volume,
        )
    }

    pub fn available(&self, workspace: &Path, output: &Path) -> Result<(u64, u64), VideoError> {
        let a = fs2::available_space(workspace)?;
        Ok((
            a,
            if self.same_volume {
                a
            } else {
                fs2::available_space(output)?
            },
        ))
    }
    pub fn fits(&self, free: (u64, u64)) -> bool {
        free.0 >= self.required_workspace_bytes
            && (self.same_volume || free.1 >= self.required_output_bytes)
    }
    pub fn check(
        &self,
        workspace: &Path,
        output: &Path,
        recoverable: bool,
    ) -> Result<(), VideoError> {
        let free = self.available(workspace, output)?;
        if self.fits(free) {
            return Ok(());
        }
        let (path, available_bytes, required_bytes) = if free.0 < self.required_workspace_bytes {
            (workspace, free.0, self.required_workspace_bytes)
        } else {
            (output, free.1, self.required_output_bytes)
        };
        Err(VideoError::InsufficientDiskSpace {
            path: path.into(),
            available_bytes,
            required_bytes,
            recoverable,
        })
    }
}

/// Checks available disk space at `path` against `required_bytes` using
/// `fs2::available_space`.
pub fn check_available_space(
    path: &Path,
    required_bytes: u64,
    recoverable: bool,
) -> Result<u64, VideoError> {
    let available = fs2::available_space(path)?;
    if available < required_bytes {
        return Err(VideoError::InsufficientDiskSpace {
            path: path.to_path_buf(),
            available_bytes: available,
            required_bytes,
            recoverable,
        });
    }
    Ok(available)
}

fn paths_on_same_volume(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) {
            return ma.dev() == mb.dev();
        }
        false
    }
    #[cfg(windows)]
    {
        use std::path::Component;
        // Workspace paths are canonical (verbatim drive or UNC prefix).
        // Save dialogs generally return ordinary drive paths.
        let a = fs::canonicalize(a).unwrap_or_else(|_| a.to_owned());
        let b = fs::canonicalize(b).unwrap_or_else(|_| b.to_owned());
        match (a.components().next(), b.components().next()) {
            (Some(Component::Prefix(pa)), Some(Component::Prefix(pb))) => pa == pb,
            _ => false,
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (a, b);
        false
    }
}

fn create_private_dir_all(path: &Path) -> Result<(), VideoError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(path)?;
    }
    Ok(())
}

fn write_workspace_marker(marker_path: &Path) -> Result<(), VideoError> {
    let mut f = File::options()
        .write(true)
        .create_new(true)
        .open(marker_path)?;
    f.write_all(b"resoglide-video-workspace-v1\n")?;
    f.sync_all()?;
    Ok(())
}

fn open_lock_file(path: &Path) -> Result<File, VideoError> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(VideoError::UnsafeWorkspacePath(format!(
            "Refusing symlink lock file: '{}'",
            path.display()
        )));
    }
    Ok(File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?)
}

fn write_lock_metadata(mut file: &File, job_id: &str) {
    let _ = file.set_len(0);
    let _ = writeln!(
        file,
        "pid={} job_id={} ts={}",
        std::process::id(),
        job_id,
        crate::video::checkpoint::unix_now_ms()
    );
    let _ = file.flush();
}

fn verify_dir_inside_workspace(workspace_root: &Path, job_dir: &Path) -> Result<(), VideoError> {
    let meta = fs::symlink_metadata(job_dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(VideoError::UnsafeWorkspacePath(format!(
            "Job directory '{}' is invalid or a symlink",
            job_dir.display()
        )));
    }
    let canonical_job = fs::canonicalize(job_dir)?;
    if !canonical_job.starts_with(workspace_root) || canonical_job == workspace_root {
        return Err(VideoError::UnsafeWorkspacePath(format!(
            "Job directory '{}' escapes workspace root '{}'",
            canonical_job.display(),
            workspace_root.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_enforces_marker_rejects_traversal_and_protects_user_files() {
        let tmp = tempfile::tempdir().unwrap();
        let ws_root = tmp.path().join("video-ws");
        let ws = VideoWorkspace::open_or_create(&ws_root).unwrap();
        assert!(ws.root().join(WORKSPACE_MARKER_FILE).is_file());

        // Non-empty directory without marker must be rejected.
        let user_dir = tmp.path().join("user-videos");
        fs::create_dir_all(&user_dir).unwrap();
        let user_file = user_dir.join("holiday.mp4");
        fs::write(&user_file, b"precious").unwrap();
        assert!(matches!(
            VideoWorkspace::open_or_create(&user_dir),
            Err(VideoError::UnsafeWorkspacePath(_))
        ));
        assert_eq!(fs::read(&user_file).unwrap(), b"precious");

        // Relative path rejected.
        assert!(matches!(
            VideoWorkspace::open_or_create(Path::new("relative-ws")),
            Err(VideoError::UnsafeWorkspacePath(_))
        ));

        // Path traversal in job_id or filename rejected.
        for bad in ["", "../escape", "a/b", "a\\b", "a:b", "has space"] {
            assert!(matches!(
                VideoWorkspace::validate_job_id(bad),
                Err(VideoError::UnsafeWorkspacePath(_))
            ));
        }
        assert!(matches!(
            VideoWorkspace::safe_join_file(ws.root(), "../escape.nut"),
            Err(VideoError::UnsafeWorkspacePath(_))
        ));

        // Exclusive lock prevents duplicate job execution and cleanup while busy.
        let guard = ws.acquire_execution_lock("job_alpha").unwrap();
        assert!(ws.is_job_locked("job_alpha").unwrap());
        assert!(matches!(
            ws.acquire_execution_lock("job_alpha"),
            Err(VideoError::JobBusy(_))
        ));
        assert!(matches!(
            ws.acquire_execution_lock("job_beta"),
            Err(VideoError::JobBusy(_))
        ));
        assert!(matches!(
            ws.cleanup_job("job_alpha"),
            Err(VideoError::JobBusy(_))
        ));
        drop(guard);
        assert!(!ws.is_job_locked("job_alpha").unwrap());

        let report = ws.cleanup_job("job_alpha").unwrap();
        assert!(report.job_dir_removed);
        assert!(user_file.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn workspace_rejects_symlink_root_and_symlink_artifacts() {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-ws");
        let link = tmp.path().join("link-ws");
        let ws = VideoWorkspace::open_or_create(&real).unwrap();
        symlink(&real, &link).unwrap();
        assert!(matches!(
            VideoWorkspace::open_or_create(&link),
            Err(VideoError::UnsafeWorkspacePath(_))
        ));

        let jdir = ws.ensure_job_dir("sym_test").unwrap();
        let outside = tmp.path().join("outside.txt");
        fs::write(&outside, b"keep").unwrap();
        symlink(&outside, jdir.join("seg_000000.nut")).unwrap();
        assert!(matches!(
            ws.cleanup_job("sym_test"),
            Err(VideoError::UnsafeWorkspacePath(_))
        ));
        assert_eq!(fs::read(&outside).unwrap(), b"keep");
    }

    #[test]
    fn low_bitrate_interpolation_scales_final_size_only() {
        let tmp = tempfile::tempdir().unwrap();
        let fmt = FrameFormat::rgb24(16, 16);
        let fps = Rational::new(30000, 1001).unwrap();
        let base = estimate_disk_space(
            fmt,
            Some(300),
            9000,
            fmt,
            Some(10.0),
            fps,
            CheckpointCodec::Ffv1Nut,
            60,
            tmp.path(),
            tmp.path(),
            &VideoLimits::default(),
        );
        let target = FrameRateEnhancement::RifeTarget(Rational::new(120, 1).unwrap());
        let high = base.with_interpolation(fps, Some(target));
        let slow = base.with_interpolation(
            fps,
            Some(FrameRateEnhancement::RifeSlow {
                factor: 8,
                rate: fps,
            }),
        );
        assert_eq!(
            slow.estimated_checkpoint_bytes,
            base.estimated_checkpoint_bytes
        );
        assert_eq!(
            slow.estimated_final_output_bytes,
            base.estimated_final_output_bytes * 8
        );
        assert_eq!(
            base.estimated_checkpoint_bytes,
            high.estimated_checkpoint_bytes
        );
        assert!(high.estimated_final_output_bytes.abs_diff(60_060_000) <= 1);
        assert!(base.fits((base.required_workspace_bytes, 0)));
        assert!(!high.fits((base.required_workspace_bytes, 0)));
    }

    #[test]
    fn canonical_workspace_and_native_output_on_one_volume() {
        let tmp = tempfile::tempdir().unwrap();
        let store = VideoWorkspace::open_or_create(tmp.path().join("jobs")).unwrap();
        assert!(paths_on_same_volume(store.root(), tmp.path()));
    }

    #[test]
    fn separate_disks_cannot_borrow_free_space() {
        let mut e = DiskSpaceEstimate {
            estimated_checkpoint_bytes: 30,
            estimated_final_output_bytes: 20,
            reserve_bytes: 5,
            required_workspace_bytes: 35,
            required_output_bytes: 25,
            same_volume: false,
        };
        assert!(!e.fits((99, 24)));
        assert!(!e.fits((34, 99)));
        assert!(e.fits((35, 25)));
        e.same_volume = true;
        e.required_workspace_bytes = 55;
        assert!(!e.fits((54, 54)));
        assert!(e.fits((55, 55)));
    }

    #[test]
    fn disk_space_estimation_scales_with_codec_and_frames() {
        let tmp = tempfile::tempdir().unwrap();
        let limits = VideoLimits::default();
        let in_fmt = FrameFormat::rgb24(640, 360);
        let out_fmt = FrameFormat::rgb24(1280, 720);
        let fps = Rational::new(30000, 1001).unwrap();

        let ffv1_est = estimate_disk_space(
            out_fmt,
            Some(300),
            5_000_000,
            in_fmt,
            Some(10.0),
            fps,
            CheckpointCodec::Ffv1Nut,
            60,
            tmp.path(),
            tmp.path(),
            &limits,
        );
        let raw_est = estimate_disk_space(
            out_fmt,
            Some(300),
            5_000_000,
            in_fmt,
            Some(10.0),
            fps,
            CheckpointCodec::RawNut,
            60,
            tmp.path(),
            tmp.path(),
            &limits,
        );
        assert!(ffv1_est.estimated_checkpoint_bytes < raw_est.estimated_checkpoint_bytes);
        assert!(ffv1_est.same_volume);
        assert!(
            ffv1_est.required_workspace_bytes
                >= ffv1_est.estimated_checkpoint_bytes + ffv1_est.reserve_bytes
        );
    }
}
