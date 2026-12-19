//! Bounded local metadata. Only record IDs cross IPC for file actions.
use super::{
    Reply,
    queue::{self, Settings, State},
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager};

const IO: &str = "history_io:";
const BAD: &str = "history_corrupt:";
const MISSING: &str = "history_missing:";
const MAX: u64 = 8 << 20;

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub start: u64,
    pub end: u64,
    pub elapsed: u64,
    pub batch: bool,
    pub source: PathBuf,
    pub output: Option<PathBuf>,
    pub w: u32,
    pub h: u32,
    pub frames: u32,
    pub gif: bool,
    pub settings: Settings,
    pub state: State,
    pub digest: Option<[u8; 32]>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Log {
    pub limit: usize,
    pub enabled: bool,
    pub records: Vec<Record>,
}

impl Default for Log {
    fn default() -> Self {
        Self {
            limit: 100,
            enabled: true,
            records: vec![],
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Change {
    Preferences { enabled: bool, limit: usize },
    Remove { id: String },
    Clear,
    Reset,
}

pub struct Export {
    pub path: Option<PathBuf>,
    pub format: String,
    pub compact: bool,
    pub quality: u8,
    pub compression: u8,
    pub state: State,
    pub ms: u64,
}

impl Log {
    fn valid(&self) -> bool {
        matches!(self.limit, 25 | 100 | 500)
            && self.records.len() <= self.limit
            && self.records.iter().all(|r| {
                !r.id.is_empty()
                    && r.source.is_absolute()
                    && r.output.as_ref().is_none_or(|p| p.is_absolute())
                    && matches!(r.state, State::Completed | State::Failed | State::Cancelled)
                    && r.end <= 8_640_000_000_000_000
                    && r.start <= 8_640_000_000_000_000
            })
    }

    fn append(&mut self, mut record: Record) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        record.id = format!("{}-{nanos}-{seq}", std::process::id());
        let id = record.id.clone();
        self.records.insert(0, record);
        self.records.truncate(self.limit);
        Some(id)
    }

    fn change(&mut self, change: Change) {
        match change {
            Change::Preferences { enabled, limit } => {
                self.enabled = enabled;
                self.limit = limit;
                self.records.truncate(limit);
            }
            Change::Remove { id } => self.records.retain(|r| r.id != id),
            Change::Clear => self.records.clear(),
            Change::Reset => {
                *self = Self {
                    enabled: false,
                    ..Self::default()
                }
            }
        }
    }

    // A deleted or expired preview must never reappear on a later export.
    fn export(&mut self, id: &str, export: Export) -> bool {
        let Export {
            path,
            format,
            compact,
            quality,
            compression,
            state,
            ms,
        } = export;
        if !self.enabled {
            return false;
        }
        let Some(previous) = self.records.iter().find(|r| r.id == id) else {
            return false;
        };
        let mut record = previous.clone();
        record.settings.format = format;
        record.settings.compact = compact;
        record.settings.quality = quality;
        record.settings.compression = compression;
        record.end = now();
        record.elapsed = ms;
        record.output = path;
        record.state = state;
        if previous.output.is_some() {
            self.append(record);
        } else {
            self.records.retain(|r| r.id != id);
            self.records.insert(0, record);
        }
        true
    }
}

pub struct Store(pub PathBuf);
impl Store {
    fn local(app: &AppHandle) -> Reply<Self> {
        Ok(Self(
            app.path()
                .app_local_data_dir()
                .map_err(|_| IO)?
                .join("history"),
        ))
    }
    fn read(path: &Path) -> Reply<Log> {
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Log::default()),
            Ok(meta) if meta.is_file() && meta.len() > MAX => return Err(BAD.into()),
            Ok(meta) if meta.is_file() => (),
            _ => return Err(IO.into()),
        }
        let data = resoglide_core::media::bounded(path, MAX).map_err(|_| IO)?;
        let log: Log = serde_json::from_slice(&data).map_err(|_| BAD)?;
        if !log.valid() {
            return Err(BAD.into());
        }
        Ok(log)
    }
    fn access<T>(&self, reset: bool, f: impl FnOnce(&mut Log) -> (T, bool)) -> Reply<T> {
        fs::create_dir_all(&self.0).map_err(|_| IO)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.0.join("history.lock"))
            .map_err(|_| IO)?;
        lock.lock().map_err(|_| IO)?;
        let path = self.0.join("v1.json");
        let mut log = match Self::read(&path) {
            Err(e) if reset && e == BAD => Log::default(),
            Ok(_) if reset => return Err("batch_changed:".into()),
            other => other?,
        };
        let (result, write) = f(&mut log);
        if write {
            if !log.valid() {
                return Err(IO.into());
            }
            let data = serde_json::to_vec(&log).map_err(|_| IO)?;
            if data.len() as u64 > MAX {
                return Err(IO.into());
            }
            let mut tmp = tempfile::NamedTempFile::new_in(&self.0).map_err(|_| IO)?;
            tmp.write_all(&data).map_err(|_| IO)?;
            tmp.as_file().sync_all().map_err(|_| IO)?;
            tmp.persist(path).map_err(|_| IO)?;
        }
        Ok(result)
    }
    pub fn append(&self, records: Vec<Record>) -> Reply<Option<String>> {
        self.access(false, |log| {
            let mut last = None;
            for r in records {
                last = log.append(r)
            }
            let write = last.is_some();
            (last, write)
        })
    }
    pub fn list(&self, change: Option<Change>) -> Reply<Log> {
        self.access(matches!(change, Some(Change::Reset)), |log| {
            let write = change.is_some();
            if let Some(c) = change {
                log.change(c)
            }
            (
                if write {
                    log.clone()
                } else {
                    std::mem::take(log)
                },
                write,
            )
        })
    }
    fn record(&self, id: &str) -> Reply<Record> {
        self.access(false, |log| {
            (log.records.iter().find(|r| r.id == id).cloned(), false)
        })?
        .ok_or_else(|| MISSING.into())
    }
}

// History failures must not turn a verified media export into a failed job.
pub fn save<T>(app: &AppHandle, write: impl FnOnce(Store) -> Reply<T>) -> Option<T> {
    match Store::local(app).and_then(write) {
        Ok(value) => Some(value),
        Err(_) => {
            let _ = app.emit("history-warning", ());
            None
        }
    }
}

pub fn exported(app: &AppHandle, id: &str, export: Export) {
    save(app, |s| s.access(false, |log| ((), log.export(id, export))));
}

#[tauri::command]
pub async fn history(app: AppHandle, change: Option<Change>) -> Reply<Log> {
    tauri::async_runtime::spawn_blocking(move || Store::local(&app)?.list(change))
        .await
        .map_err(|_| IO)?
}

#[tauri::command]
pub async fn reprocess(app: AppHandle, id: String) -> Reply<queue::Queue> {
    super::task(app, move |app, _| {
        let record = Store::local(app)?.record(&id)?;
        queue::restore(app, record)
    })
    .await
}

fn output(record: &Record) -> Reply<&Path> {
    let path = record.output.as_deref().ok_or(MISSING)?;
    if !path.is_absolute() || !path.symlink_metadata().is_ok_and(|m| m.is_file()) {
        return Err(MISSING.into());
    }
    let mut header = [0; 12];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut header))
        .map_err(|_| MISSING)?;
    let valid = match path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "mp4" | "mov" | "webm" => {
            let mut prefix = Vec::new();
            File::open(path)
                .and_then(|f| f.take(4096).read_to_end(&mut prefix))
                .map_err(|_| MISSING)?;
            resoglide_core::video::detect_container_signature(&prefix, path).ok()
                == super::video::kind(path)
        }
        "bmp" => header.starts_with(b"BM"),
        "png" => header.starts_with(b"\x89PNG\r\n\x1a\n"),
        "jpg" => header.starts_with(&[255, 216, 255]),
        "gif" => header.starts_with(b"GIF89a") || header.starts_with(b"GIF87a"),
        "webp" => header.starts_with(b"RIFF") && &header[8..] == b"WEBP",
        _ => false,
    };
    if !valid {
        return Err(MISSING.into());
    }
    Ok(path)
}

#[tauri::command]
pub async fn open_history(app: AppHandle, id: String, folder: bool) -> Reply<()> {
    tauri::async_runtime::spawn_blocking(move || {
        let record = Store::local(&app)?.record(&id)?;
        let file = output(&record)?;
        #[cfg(target_os = "macos")]
        let mut command = {
            let mut cmd = Command::new("/usr/bin/open");
            if folder {
                cmd.arg("-R");
            }
            cmd.arg(file);
            cmd
        };
        #[cfg(not(target_os = "macos"))]
        let mut command = {
            let mut cmd = Command::new(if cfg!(windows) {
                "explorer.exe"
            } else {
                "xdg-open"
            });
            cmd.arg(if folder {
                file.parent().ok_or(MISSING)?
            } else {
                file
            });
            cmd
        };
        let status = command.status().map_err(|_| "history_open:")?;
        if !cfg!(windows) && !status.success() {
            return Err("history_open:".into());
        }
        Ok(())
    })
    .await
    .map_err(|_| IO)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use resoglide_core::Picture;

    fn sample(dir: &Path) -> Record {
        Record {
            id: String::new(),
            start: 1000,
            end: 1020,
            elapsed: 20,
            batch: false,
            source: dir.join("ç.png"),
            output: None,
            w: 5,
            h: 10,
            frames: 0,
            gif: false,
            settings: Settings::default(),
            state: State::Completed,
            digest: Some([3; 32]),
        }
    }

    #[test]
    fn old_records_default_to_neutral() {
        let dir = tempfile::tempdir().unwrap();
        let mut entry = sample(dir.path());
        entry.settings.denoise = 1;
        let mut value = serde_json::to_value(&entry).unwrap();
        assert_eq!(value["settings"]["denoise"], 1);
        for key in ["denoise", "width", "height", "compression", "quality"] {
            value["settings"].as_object_mut().unwrap().remove(key);
        }
        let restored: Record = serde_json::from_value(value).unwrap();
        assert_eq!(restored.settings.denoise, 0);
        assert_eq!(restored.settings.axes(), (None, None));
        assert_eq!(
            (restored.settings.quality, restored.settings.compression),
            (75, 0)
        );
        // Legacy records without `processor` migrate cleanly from `auto`.
        assert_eq!(
            restored.settings.preference().unwrap(),
            resoglide_core::provider::Preference::Automatic
        );
        let mut cpu_legacy = serde_json::to_value(&entry).unwrap();
        cpu_legacy["settings"]["auto"] = serde_json::json!(false);
        cpu_legacy["settings"]
            .as_object_mut()
            .unwrap()
            .remove("processor");
        let restored_cpu: Record = serde_json::from_value(cpu_legacy).unwrap();
        assert_eq!(
            restored_cpu.settings.preference().unwrap(),
            resoglide_core::provider::Preference::Cpu
        );
        // Explicit GPU + CPU preference persists and round-trips cleanly.
        let mut gpu_entry = sample(dir.path());
        gpu_entry.settings.processor = Some("gpu".into());
        gpu_entry.settings.normalize().unwrap();
        let gpu_json = serde_json::to_value(&gpu_entry).unwrap();
        let restored_gpu: Record = serde_json::from_value(gpu_json).unwrap();
        assert_eq!(
            restored_gpu.settings.preference().unwrap(),
            resoglide_core::provider::Preference::GpuWithCpu
        );
        assert!(restored_gpu.settings.auto);
        // Unknown processor values are rejected by validation.
        let bad = Settings {
            processor: Some("metal".into()),
            ..Default::default()
        };
        assert_eq!(bad.spec().err().as_deref(), Some("invalid_processor:"));
    }

    #[test]
    fn reopen_export_and_clear_preserve_media() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let entry = sample(dir);
        let file = dir.join("output.png");
        Picture::new_rgb8(5, 10).save(&entry.source).unwrap();
        Picture::new_rgb8(10, 20).save(&file).unwrap();
        let original = fs::read(&entry.source).unwrap();
        let saved = fs::read(&file).unwrap();
        let folder = dir.join("history");
        let id = Store(folder.clone())
            .append(vec![entry.clone()])
            .unwrap()
            .unwrap();
        let store = Store(folder);
        let export = || Export {
            path: Some(file.clone()),
            format: "png".into(),
            compact: false,
            quality: 90,
            compression: 2,
            state: State::Completed,
            ms: 31,
        };
        store
            .access(false, |l| ((), l.export(&id, export())))
            .unwrap();
        let r = store.record(&id).unwrap();
        assert_eq!(output(&r).unwrap(), file);
        assert_eq!(r.elapsed, 31);
        assert!(!r.settings.compact);
        assert_eq!((r.settings.quality, r.settings.compression), (90, 2));
        assert_eq!(store.list(None).unwrap().records.len(), 1);
        store.list(Some(Change::Remove { id: id.clone() })).unwrap();
        assert!(store.record(&id).is_err());
        assert!(!store.list(None).unwrap().export(&id, export()));
        store.append(vec![r]).unwrap();
        assert!(store.list(Some(Change::Clear)).unwrap().records.is_empty());
        assert_eq!(fs::read(&entry.source).unwrap(), original);
        assert_eq!(fs::read(file).unwrap(), saved);
    }

    #[test]
    fn retention_and_disable_survive_restart() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store(tmp.path().into());
        let mut r = sample(tmp.path());
        store
            .append(
                (1..=105)
                    .map(|n| {
                        r.elapsed = n;
                        r.clone()
                    })
                    .collect(),
            )
            .unwrap();
        assert_eq!(store.list(None).unwrap().records.len(), 100);
        let log = store
            .list(Some(Change::Preferences {
                enabled: false,
                limit: 25,
            }))
            .unwrap();
        assert_eq!(log.records.last().unwrap().elapsed, 81);
        let reopened = Store(tmp.path().into());
        assert!(reopened.append(vec![r]).unwrap().is_none());
        let log = reopened.list(None).unwrap();
        assert!(!log.enabled);
        assert_eq!(log.records.len(), 25);
        assert_eq!(log.records[0].elapsed, 105);
        assert!(
            reopened
                .list(Some(Change::Preferences {
                    enabled: true,
                    limit: 0
                }))
                .is_err()
        );
        assert!(!reopened.list(None).unwrap().enabled);
    }

    #[test]
    fn corruption_requires_explicit_reset_and_unavailable_store_is_safe() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store(tmp.path().into());
        let path = tmp.path().join("v1.json");
        fs::write(&path, b"{broken").unwrap();
        assert_eq!(store.append(vec![sample(tmp.path())]).unwrap_err(), BAD);
        assert_eq!(fs::read(&path).unwrap(), b"{broken");
        assert!(Store(path.clone()).list(None).is_err());
        File::create(&path).unwrap().set_len(MAX + 1).unwrap();
        assert!(store.list(None).is_err());
        assert!(!store.list(Some(Change::Reset)).unwrap().enabled);
        assert!(store.list(Some(Change::Reset)).is_err());
    }

    #[test]
    fn missing_moved_or_replaced_output_is_not_launched() {
        let tmp = tempfile::tempdir().unwrap();
        let mut r = sample(tmp.path());
        let path = tmp.path().join("a.png");
        r.output = Some(path.clone());
        assert!(output(&r).is_err());
        Picture::new_rgb8(1, 1).save(&path).unwrap();
        assert!(output(&r).is_ok());
        fs::rename(&path, tmp.path().join("b.png")).unwrap();
        assert!(output(&r).is_err());
        fs::write(path, b"not an image file").unwrap();
        assert!(output(&r).is_err());
    }
}
