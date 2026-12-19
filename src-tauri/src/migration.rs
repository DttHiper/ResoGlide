//! Safe, idempotent, one-way user data migration from the legacy
//! `studio.pixelora.desktop` local data directory to `studio.resoglide.desktop`.
//!
//! Guarantees:
//! - Never deletes or modifies legacy data; copies atomically via synced
//!   temporary siblings with `persist_noclobber`.
//! - Rejects symlinks, special files, path traversal segments, lock files and
//!   transient updater staging directories.
//! - Never overwrites existing files in the ResoGlide data directory.
//! - Serializes concurrent launches with an exclusive lock file and records
//!   completion atomically in `.resoglide-migration-v1.json`.
//! - Safely resumes if an earlier migration was interrupted before completion.

use resoglide_core::video::workspace::{LEGACY_WORKSPACE_MARKER_FILE, WORKSPACE_MARKER_FILE};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Manager};

/// Legacy Tauri application identifier retained strictly for one-way migration.
pub const LEGACY_APP_IDENTIFIER: &str = "studio.pixelora.desktop";
const MIGRATION_MARKER_FILE: &str = ".resoglide-migration-v1.json";
const MIGRATION_LOCK_FILE: &str = ".resoglide-migration.lock";
const MAX_DEPTH: usize = 6;
const MAX_FILES: usize = 4096;
const COPY_BUF_SIZE: usize = 64 * 1024;

/// Top-level allowlist of application-owned entries eligible for migration.
const ALLOWED_TOP_LEVEL: &[&str] = &[
    "inference",
    "history",
    "batch",
    "updates",
    "video-jobs",
    "video-tools.json",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MigrationReport {
    pub schema: u32,
    pub status: String,
    pub legacy_identifier: String,
    pub migrated_files: usize,
    pub skipped_conflicts: usize,
    pub skipped_symlinks: usize,
    pub completed_at_ms: u64,
}

impl MigrationReport {
    fn not_needed() -> Self {
        Self {
            schema: 1,
            status: "not_needed".into(),
            legacy_identifier: LEGACY_APP_IDENTIFIER.into(),
            ..Default::default()
        }
    }
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn is_safe_segment(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains(':')
        && !name.contains('\0')
}

fn should_skip_file(name: &str) -> bool {
    name.ends_with(".lock")
        || name.ends_with(".tmp")
        || name == ".DS_Store"
        || name == MIGRATION_MARKER_FILE
        || name == MIGRATION_LOCK_FILE
}

fn create_dir_safe(path: &Path, private: bool) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!("Unsafe target directory: {}", path.display()));
        }
        return Ok(());
    }
    fs::create_dir_all(path).map_err(|e| format!("create_dir {}: {e}", path.display()))?;
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = private;
    Ok(())
}

fn copy_file_noclobber(src: &Path, dst: &Path) -> Result<bool, String> {
    if fs::symlink_metadata(dst).is_ok() {
        return Ok(false);
    }
    let parent = dst
        .parent()
        .ok_or_else(|| format!("Invalid destination path: {}", dst.display()))?;
    let mut reader = File::open(src).map_err(|e| format!("open {}: {e}", src.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| format!("temp {}: {e}", parent.display()))?;
    let mut buf = vec![0u8; COPY_BUF_SIZE];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", src.display()))?;
        if n == 0 {
            break;
        }
        tmp.write_all(&buf[..n])
            .map_err(|e| format!("write {}: {e}", dst.display()))?;
    }
    tmp.as_file()
        .sync_all()
        .map_err(|e| format!("sync {}: {e}", dst.display()))?;
    #[cfg(unix)]
    if let Ok(src_meta) = fs::symlink_metadata(src) {
        let _ = fs::set_permissions(tmp.path(), src_meta.permissions());
    }
    match tmp.persist_noclobber(dst) {
        Ok(_) => Ok(true),
        Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(format!("persist {}: {}", dst.display(), e.error)),
    }
}

struct CopyStats {
    migrated_files: usize,
    skipped_conflicts: usize,
    skipped_symlinks: usize,
}

fn copy_tree_safe(
    src_dir: &Path,
    dst_dir: &Path,
    depth: usize,
    top_name: &str,
    stats: &mut CopyStats,
) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Ok(());
    }
    let private_dir = matches!(top_name, "updates" | "video-jobs") && depth == 0;
    create_dir_safe(dst_dir, private_dir)?;

    let entries =
        fs::read_dir(src_dir).map_err(|e| format!("read_dir {}: {e}", src_dir.display()))?;
    for entry in entries {
        if stats.migrated_files >= MAX_FILES {
            break;
        }
        let entry = entry.map_err(|e| format!("entry {}: {e}", src_dir.display()))?;
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            continue;
        };
        if !is_safe_segment(name) || should_skip_file(name) {
            continue;
        }
        // Never copy transient updater download staging payloads across identities.
        if top_name == "updates" && depth == 0 && name == "staging" {
            continue;
        }
        let src_path = entry.path();
        let meta = match fs::symlink_metadata(&src_path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            stats.skipped_symlinks += 1;
            continue;
        }
        let dst_path = dst_dir.join(name);
        if meta.is_dir() {
            copy_tree_safe(&src_path, &dst_path, depth + 1, top_name, stats)?;
        } else if meta.is_file() {
            if copy_file_noclobber(&src_path, &dst_path)? {
                stats.migrated_files += 1;
            } else {
                stats.skipped_conflicts += 1;
            }
        }
    }
    Ok(())
}

fn ensure_video_workspace_marker(video_jobs_dir: &Path) -> Result<(), String> {
    if !video_jobs_dir.is_dir() {
        return Ok(());
    }
    let new_marker = video_jobs_dir.join(WORKSPACE_MARKER_FILE);
    if fs::symlink_metadata(&new_marker).is_ok() {
        return Ok(());
    }
    let legacy_marker = video_jobs_dir.join(LEGACY_WORKSPACE_MARKER_FILE);
    let has_legacy = fs::symlink_metadata(&legacy_marker)
        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file());
    if !has_legacy {
        return Ok(());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(video_jobs_dir)
        .map_err(|e| format!("video marker temp: {e}"))?;
    tmp.write_all(b"resoglide-video-workspace-v1\n")
        .map_err(|e| format!("video marker write: {e}"))?;
    tmp.as_file()
        .sync_all()
        .map_err(|e| format!("video marker sync: {e}"))?;
    match tmp.persist_noclobber(&new_marker) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(format!("video marker persist: {}", e.error)),
    }
}

/// Migrates legacy Pixelora application data into the ResoGlide data directory.
/// Safe, idempotent, non-destructive, symlink-rejecting, and conflict-preserving.
pub fn migrate_data_dir(legacy_dir: &Path, target_dir: &Path) -> Result<MigrationReport, String> {
    if !legacy_dir.is_absolute() || !target_dir.is_absolute() || legacy_dir == target_dir {
        return Err("Migration requires distinct absolute directories".into());
    }
    let legacy_meta = match fs::symlink_metadata(legacy_dir) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(MigrationReport::not_needed()),
        Err(e) => return Err(format!("stat legacy dir: {e}")),
    };
    if legacy_meta.file_type().is_symlink() || !legacy_meta.is_dir() {
        return Err("Refusing unsafe or symlinked legacy data directory".into());
    }

    create_dir_safe(target_dir, false)?;

    let lock_path = target_dir.join(MIGRATION_LOCK_FILE);
    if fs::symlink_metadata(&lock_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err("Refusing symlinked migration lock file".into());
    }
    let lock_file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("open migration lock: {e}"))?;
    lock_file
        .lock()
        .map_err(|e| format!("lock migration: {e}"))?;

    let marker_path = target_dir.join(MIGRATION_MARKER_FILE);
    if let Ok(meta) = fs::symlink_metadata(&marker_path) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err("Unsafe migration marker file".into());
        }
        if let Ok(bytes) = fs::read(&marker_path)
            && let Ok(existing) = serde_json::from_slice::<MigrationReport>(&bytes)
            && existing.schema == 1
            && existing.status == "completed"
        {
            return Ok(existing);
        }
    }

    let mut stats = CopyStats {
        migrated_files: 0,
        skipped_conflicts: 0,
        skipped_symlinks: 0,
    };

    for &name in ALLOWED_TOP_LEVEL {
        let src = legacy_dir.join(name);
        let meta = match fs::symlink_metadata(&src) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            stats.skipped_symlinks += 1;
            continue;
        }
        let dst = target_dir.join(name);
        if meta.is_dir() {
            copy_tree_safe(&src, &dst, 0, name, &mut stats)?;
        } else if meta.is_file() {
            if copy_file_noclobber(&src, &dst)? {
                stats.migrated_files += 1;
            } else {
                stats.skipped_conflicts += 1;
            }
        }
    }

    ensure_video_workspace_marker(&target_dir.join("video-jobs"))?;

    let report = MigrationReport {
        schema: 1,
        status: "completed".into(),
        legacy_identifier: LEGACY_APP_IDENTIFIER.into(),
        migrated_files: stats.migrated_files,
        skipped_conflicts: stats.skipped_conflicts,
        skipped_symlinks: stats.skipped_symlinks,
        completed_at_ms: unix_now_ms(),
    };

    let mut tmp =
        tempfile::NamedTempFile::new_in(target_dir).map_err(|e| format!("marker temp: {e}"))?;
    serde_json::to_writer_pretty(&mut tmp, &report)
        .map_err(|e| format!("marker serialize: {e}"))?;
    tmp.as_file()
        .sync_all()
        .map_err(|e| format!("marker sync: {e}"))?;
    tmp.persist(&marker_path)
        .map_err(|e| format!("marker persist: {}", e.error))?;

    Ok(report)
}

/// Runs startup migration from the sibling legacy `studio.pixelora.desktop`
/// data directory into the active ResoGlide `app_local_data_dir`.
/// Never panics or blocks startup on non-critical errors.
pub fn run_startup_migration(app: &AppHandle) -> Option<MigrationReport> {
    let target_dir: PathBuf = app.path().app_local_data_dir().ok()?;
    let parent = target_dir.parent()?;
    let legacy_dir = parent.join(LEGACY_APP_IDENTIFIER);
    match migrate_data_dir(&legacy_dir, &target_dir) {
        Ok(report) => Some(report),
        Err(err) => {
            eprintln!("ResoGlide legacy data migration skipped: {err}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_install_without_legacy_dir_is_noop() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy = tmp.path().join(LEGACY_APP_IDENTIFIER);
        let target = tmp.path().join("studio.resoglide.desktop");
        let report = migrate_data_dir(&legacy, &target).unwrap();
        assert_eq!(report.status, "not_needed");
        assert!(!target.exists());
    }

    #[test]
    fn migrates_all_user_data_idempotently_and_preserves_legacy() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy = tmp.path().join(LEGACY_APP_IDENTIFIER);
        let target = tmp.path().join("studio.resoglide.desktop");

        fs::create_dir_all(legacy.join("inference/models")).unwrap();
        fs::create_dir_all(legacy.join("history")).unwrap();
        fs::create_dir_all(legacy.join("batch")).unwrap();
        fs::create_dir_all(legacy.join("updates/staging")).unwrap();
        fs::create_dir_all(legacy.join("video-jobs/vjob-1")).unwrap();
        fs::create_dir_all(legacy.join("unrecognized-dir")).unwrap();

        fs::write(legacy.join("inference/model.onnx"), b"anime-weights").unwrap();
        fs::write(
            legacy.join("inference/models/RealESRGAN_x2plus.onnx"),
            b"x2-weights",
        )
        .unwrap();
        fs::write(legacy.join("inference/models/selection"), b"x2plus").unwrap();
        fs::write(legacy.join("inference/models/library.lock"), b"").unwrap();
        fs::write(
            legacy.join("history/v1.json"),
            b"{\"schema\":1,\"records\":[]}",
        )
        .unwrap();
        fs::write(
            legacy.join("batch/queue.json"),
            b"{\"schema\":1,\"jobs\":[]}",
        )
        .unwrap();
        fs::write(legacy.join("updates/state.json"), b"{\"auto_check\":true}").unwrap();
        fs::write(legacy.join("updates/staging/partial.bin"), b"stale").unwrap();
        fs::write(
            legacy.join("video-tools.json"),
            b"{\"path\":\"/opt/homebrew/bin/ffmpeg\"}",
        )
        .unwrap();
        fs::write(
            legacy.join("video-jobs/.pixelora-video-workspace-v1"),
            b"pixelora-video-workspace-v1\n",
        )
        .unwrap();
        fs::write(
            legacy.join("video-jobs/vjob-1/manifest.json"),
            b"{\"schema_version\":1}",
        )
        .unwrap();
        fs::write(legacy.join("unrecognized-dir/junk.txt"), b"ignore").unwrap();

        let first = migrate_data_dir(&legacy, &target).unwrap();
        assert_eq!(first.status, "completed");
        assert_eq!(first.skipped_conflicts, 0);
        assert!(first.migrated_files >= 8);

        // Verified copied contents
        assert_eq!(
            fs::read(target.join("inference/model.onnx")).unwrap(),
            b"anime-weights"
        );
        assert_eq!(
            fs::read(target.join("inference/models/RealESRGAN_x2plus.onnx")).unwrap(),
            b"x2-weights"
        );
        assert_eq!(
            fs::read(target.join("inference/models/selection")).unwrap(),
            b"x2plus"
        );
        assert_eq!(
            fs::read(target.join("history/v1.json")).unwrap(),
            b"{\"schema\":1,\"records\":[]}"
        );
        assert_eq!(
            fs::read(target.join("batch/queue.json")).unwrap(),
            b"{\"schema\":1,\"jobs\":[]}"
        );
        assert_eq!(
            fs::read(target.join("updates/state.json")).unwrap(),
            b"{\"auto_check\":true}"
        );
        assert_eq!(
            fs::read(target.join("video-tools.json")).unwrap(),
            b"{\"path\":\"/opt/homebrew/bin/ffmpeg\"}"
        );
        assert_eq!(
            fs::read(target.join("video-jobs/vjob-1/manifest.json")).unwrap(),
            b"{\"schema_version\":1}"
        );
        assert!(
            target
                .join("video-jobs")
                .join(WORKSPACE_MARKER_FILE)
                .is_file()
        );

        // Lock files, updater staging, and non-allowlisted dirs must be skipped
        assert!(!target.join("inference/models/library.lock").exists());
        assert!(!target.join("updates/staging").exists());
        assert!(!target.join("unrecognized-dir").exists());

        // Original legacy data remains intact
        assert_eq!(
            fs::read(legacy.join("inference/model.onnx")).unwrap(),
            b"anime-weights"
        );

        // Second run is idempotent
        let second = migrate_data_dir(&legacy, &target).unwrap();
        assert_eq!(second, first);
    }

    #[test]
    fn resumes_interrupted_migration_without_overwriting_conflicts() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy = tmp.path().join(LEGACY_APP_IDENTIFIER);
        let target = tmp.path().join("studio.resoglide.desktop");

        fs::create_dir_all(legacy.join("history")).unwrap();
        fs::create_dir_all(legacy.join("inference")).unwrap();
        fs::write(legacy.join("history/v1.json"), b"legacy-history").unwrap();
        fs::write(legacy.join("inference/model.onnx"), b"legacy-model").unwrap();

        // Simulate partial / conflicting state in target without completion marker
        fs::create_dir_all(target.join("history")).unwrap();
        fs::write(target.join("history/v1.json"), b"newer-resoglide-history").unwrap();

        let report = migrate_data_dir(&legacy, &target).unwrap();
        assert_eq!(report.status, "completed");
        assert_eq!(report.migrated_files, 1);
        assert_eq!(report.skipped_conflicts, 1);
        // Existing ResoGlide file must NEVER be overwritten
        assert_eq!(
            fs::read(target.join("history/v1.json")).unwrap(),
            b"newer-resoglide-history"
        );
        // Missing legacy file was cleanly resumed and copied
        assert_eq!(
            fs::read(target.join("inference/model.onnx")).unwrap(),
            b"legacy-model"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escapes_and_symlinked_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("secret.txt");
        fs::write(&outside, b"top-secret").unwrap();

        let legacy = tmp.path().join(LEGACY_APP_IDENTIFIER);
        let target = tmp.path().join("studio.resoglide.desktop");
        fs::create_dir_all(legacy.join("history")).unwrap();
        std::os::unix::fs::symlink(&outside, legacy.join("history/v1.json")).unwrap();

        let report = migrate_data_dir(&legacy, &target).unwrap();
        assert_eq!(report.status, "completed");
        assert_eq!(report.migrated_files, 0);
        assert_eq!(report.skipped_symlinks, 1);
        assert!(!target.join("history/v1.json").exists());

        // Symlinked legacy root itself must fail closed
        let linked_legacy = tmp.path().join("linked-legacy");
        std::os::unix::fs::symlink(&legacy, &linked_legacy).unwrap();
        assert!(migrate_data_dir(&linked_legacy, &tmp.path().join("other-target")).is_err());
    }
}
