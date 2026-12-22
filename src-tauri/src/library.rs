use super::{Reply, Workspace, assets};
use resoglide_core::models::{self as registry, CATALOG, Model, ModelKind, Verified};
use resoglide_core::provider::Preference;
use resoglide_core::still::Runner;
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsString,
    fs::{self, File},
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_dialog::DialogExt;

#[derive(Serialize)]
pub struct Entry {
    id: &'static str,
    name: &'static str,
    kind: &'static str,
    scale: u32,
    bytes: u64,
    status: &'static str,
    managed: bool,
    selected: bool,
}

pub struct Library {
    dir: PathBuf,
    roots: Vec<PathBuf>,
    anime_override: Option<OsString>,
}

// The first job closes the slot, even if preparation is still in progress.
// Only the handoff takes the lock. Loading and inference run outside it.
pub(crate) struct Warmup(Mutex<Option<Vec<Runner>>>);

impl Warmup {
    fn open(&self) -> bool {
        self.0.lock().is_ok_and(|slot| slot.is_some())
    }

    fn prepare(&self, app: &AppHandle) -> Reply<()> {
        let _job = app
            .state::<crate::updater::MaintenanceGate>()
            .begin_job(crate::updater::JobKind::Model)?;
        let lib = Library::new(app)?;
        let video = ["animevideov3", "general-x4v3"]
            .into_iter()
            .filter_map(registry::find)
            .find(|spec| lib.path(spec).is_ok());
        for spec in [video, lib.selected().ok()].into_iter().flatten() {
            if !self.open() {
                break;
            }
            let Ok(model) = lib.load(spec) else { continue };
            assets::init(app)?;
            if !self.open() {
                break;
            }
            if let Ok(Some(runner)) = Runner::prewarm(model)
                && let Ok(mut slot) = self.0.lock()
                && let Some(ready) = slot.as_mut()
            {
                ready.push(runner);
            }
        }
        Ok(())
    }

    pub fn start(app: &AppHandle) {
        let state = Arc::new(Self(Mutex::new(Some(Vec::new()))));
        app.manage(state.clone());
        let app = app.clone();
        let _ = std::thread::Builder::new()
            .name("model-warmup".into())
            .spawn(move || {
                let _ = state.prepare(&app);
                drop(app);
                if state
                    .0
                    .lock()
                    .is_ok_and(|s| s.as_ref().is_some_and(|v| !v.is_empty()))
                {
                    let timer = Arc::downgrade(&state);
                    drop(state);
                    std::thread::sleep(Duration::from_secs(120));
                    if let Some(state) = timer.upgrade() {
                        state.finish(None);
                    }
                }
            });
    }

    fn finish(&self, kind: Option<ModelKind>) -> Option<Runner> {
        let ready = self.0.lock().ok()?.take()?;
        ready
            .into_iter()
            .find(|r| Some(r.model_spec().kind) == kind)
    }

    pub fn take(app: &AppHandle, kind: ModelKind) -> Option<Runner> {
        app.try_state::<Arc<Self>>()?.finish(Some(kind))
    }

    pub fn discard(app: &AppHandle) {
        if let Some(state) = app.try_state::<Arc<Self>>() {
            state.finish(None);
        }
    }
}

fn io_error(e: std::io::Error) -> String {
    format!("model_io:{e}")
}

impl Library {
    #[cfg(test)]
    pub(super) fn fixture(dir: PathBuf) -> Self {
        Self {
            roots: vec![dir.clone()],
            dir,
            anime_override: std::env::var_os("RESOGLIDE_MODEL"),
        }
    }
    pub fn new(app: &AppHandle) -> Reply<Self> {
        let dir = app
            .path()
            .app_local_data_dir()
            .map_err(|e| e.to_string())?
            .join("inference/models");
        if cfg!(feature = "packaged") {
            let mut roots = vec![dir.clone(), dir.parent().unwrap().to_owned()];
            if let Ok(res) = app.path().resource_dir() {
                roots.push(res.join("inference/models"));
                roots.push(res.join("inference"));
            }
            return Ok(Self {
                roots,
                dir,
                anime_override: None,
            });
        }
        let mut roots = assets::roots(app);
        roots.push(dir.clone());
        Ok(Self {
            dir,
            roots,
            anime_override: std::env::var_os("RESOGLIDE_MODEL"),
        })
    }

    // Also exclude mutations from another running copy of the desktop app.
    pub fn lease(&self) -> Reply<File> {
        fs::create_dir_all(&self.dir).map_err(io_error)?;
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.dir.join("library.lock"))
            .map_err(io_error)?;
        file.try_lock().map_err(|_| "model_busy:")?;
        Ok(file)
    }

    pub(super) fn path(&self, spec: &Model) -> Reply<PathBuf> {
        let explicit = if spec.id == "anime" {
            self.anime_override.clone()
        } else {
            None
        };
        assets::locate(explicit, &self.roots, &[spec.file.into()], "model")
    }

    fn selected(&self) -> Reply<&'static Model> {
        let path = self.dir.join("selection");
        if !path.try_exists().map_err(io_error)? {
            return Ok(&CATALOG[0]);
        }
        let raw = resoglide_core::media::bounded(&path, 32).map_err(|_| "model_selection:")?;
        let id = String::from_utf8_lossy(&raw);
        let mapped = match id.as_ref() {
            "art2" | "anime6" | "anime-video" => "anime",
            "quality2" => "x2plus",
            "clean4" | "general" | "general-wdn" | "quality4" | "hat" => "x4plus",
            other => other,
        };
        registry::find(mapped)
            .filter(|m| m.kind == ModelKind::Upscale)
            .ok_or_else(|| "model_selection:".into())
    }

    pub(super) fn load(&self, spec: &Model) -> Reply<Verified> {
        let path = self.path(spec)?;
        registry::load(&path, Some(spec)).map_err(|_| format!("model_invalid:{}", path.display()))
    }

    pub fn for_job(
        &self,
        id: &str,
        scale: u32,
        preference: Preference,
        cached: Option<Runner>,
    ) -> Reply<Runner> {
        let spec = self.selected()?;
        if spec.id != id || scale > spec.scale {
            return Err("model_selection:".into());
        }
        self.runner(spec, preference, cached)
    }

    pub(super) fn runner(
        &self,
        spec: &'static Model,
        preference: Preference,
        cached: Option<Runner>,
    ) -> Reply<Runner> {
        if let Some(runner) = cached.filter(|r| r.matches_preference(spec.id, preference)) {
            let path = self.path(spec)?;
            runner.check_file(&path).map_err(|e| {
                if e.to_string() == "Cancelled" {
                    e.to_string()
                } else {
                    format!("model_invalid:{}", path.display())
                }
            })?;
            return Ok(runner);
        }
        Ok(Runner::with_preference(self.load(spec)?, preference))
    }

    fn entries(&self) -> Vec<Entry> {
        let selected = self.selected().ok();
        CATALOG
            .iter()
            .map(|m| {
                let path = self.path(m);
                let managed = path.as_ref().is_ok_and(|p| *p == self.dir.join(m.file))
                    && !(m.id == "anime" && self.anime_override.is_some());
                let status = match path {
                    Ok(path) if registry::load(&path, Some(m)).is_ok() => "ready",
                    Err(e) if e.starts_with("model_missing:") => "missing",
                    _ => "invalid",
                };
                Entry {
                    id: m.id,
                    name: m.name,
                    kind: m.kind.as_str(),
                    scale: m.scale,
                    bytes: m.bytes,
                    status,
                    managed,
                    selected: m.kind == ModelKind::Upscale
                        && selected.is_some_and(|s| s.id == m.id),
                }
            })
            .collect()
    }

    fn select(&self, spec: &Model) -> Reply<()> {
        if spec.kind != ModelKind::Upscale {
            return Err("model_selection:".into());
        }
        self.load(spec)?;
        let mut temp = tempfile::NamedTempFile::new_in(&self.dir).map_err(io_error)?;
        temp.write_all(spec.id.as_bytes()).map_err(io_error)?;
        temp.as_file().sync_all().map_err(io_error)?;
        temp.persist(self.dir.join("selection"))
            .map_err(|e| io_error(e.error))?;
        Ok(())
    }

    pub(super) fn pin(&self, spec: &Model, exclusive: bool) -> Reply<File> {
        fs::create_dir_all(&self.dir).map_err(io_error)?;
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.dir.join(format!("{}.lock", spec.id)))
            .map_err(io_error)?;
        if exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        }
        .map_err(|_| "batch_pinned:")?;
        Ok(file)
    }
    pub(super) fn remove(&self, spec: &Model) -> Reply<()> {
        let _guard = self.pin(spec, true)?;
        if (self.selected().is_ok_and(|s| s.id == spec.id) && self.load(spec).is_ok())
            || (spec.id == "anime" && self.anime_override.is_some())
        {
            return Err("model_protected:".into());
        }
        let path = self.dir.join(spec.file);
        if self.path(spec)? != path || !path.symlink_metadata().map_err(io_error)?.is_file() {
            return Err("model_protected:".into());
        }
        fs::remove_file(path).map_err(io_error)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Select,
    Import,
    Download,
    Remove,
}

#[tauri::command]
pub async fn models(app: AppHandle) -> Reply<Vec<Entry>> {
    tauri::async_runtime::spawn_blocking(move || Ok(Library::new(&app)?.entries()))
        .await
        .map_err(|e| e.to_string())?
}

fn download(spec: &Model) -> Reply<reqwest::blocking::Response> {
    reqwest::blocking::Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(180))
        .build()
        .and_then(|c| c.get(spec.url).send())
        .and_then(|r| r.error_for_status())
        .map_err(|_| "model_network:".into())
}

#[tauri::command]
pub async fn manage_model(app: AppHandle, id: String, action: Action) -> Reply<Vec<Entry>> {
    tauri::async_runtime::spawn_blocking(move || {
        let _job = app
            .state::<crate::updater::MaintenanceGate>()
            .begin_job(crate::updater::JobKind::Model)?;
        let state = app.state::<Mutex<Workspace>>();
        let mut workspace = state.try_lock().map_err(|_| "model_busy:")?;
        let lib = Library::new(&app)?;
        let _lease = lib.lease()?;
        let spec = registry::find(&id).ok_or("model_selection:")?;
        Warmup::discard(&app);
        match action {
            Action::Select => {
                lib.select(spec)?;
                workspace.output = None;
                workspace.runner = None;
            }
            Action::Remove => lib.remove(spec)?,
            Action::Import | Action::Download => {
                if lib.path(spec).is_ok() || (spec.id == "anime" && lib.anime_override.is_some()) {
                    lib.load(spec)?;
                    return Ok(lib.entries());
                }
                resoglide_core::reset();
                let mut last = 0;
                let report = |n: u64| {
                    if n - last >= 256 * 1024 || n == spec.bytes {
                        let _ = app.emit("model-progress", (spec.id, n));
                        last = n;
                    }
                };
                let result = if matches!(action, Action::Import) {
                    let Some(file) = app
                        .dialog()
                        .file()
                        .add_filter(
                            "Model",
                            &[if spec.kind == ModelKind::Video {
                                "pth"
                            } else {
                                "onnx"
                            }],
                        )
                        .blocking_pick_file()
                    else {
                        return Ok(lib.entries());
                    };
                    let path = file.into_path().map_err(|e| e.to_string())?;
                    let meta = path.symlink_metadata().map_err(io_error)?;
                    if !meta.is_file() || meta.len() != spec.bytes {
                        return Err("model_invalid:".into());
                    }
                    registry::install(spec, &lib.dir, File::open(path).map_err(io_error)?, report)
                } else {
                    let response = download(spec)?;
                    if response.content_length().is_some_and(|n| n != spec.bytes) {
                        return Err("model_invalid:".into());
                    }
                    registry::install(spec, &lib.dir, response, report)
                };
                result.map_err(|e| {
                    let msg = e.to_string();
                    if msg == "Cancelled" || msg.starts_with("model_") {
                        msg
                    } else if matches!(action, Action::Download) {
                        "model_transfer:".into()
                    } else {
                        format!("model_io:{msg}")
                    }
                })?;
            }
        }
        Ok(lib.entries())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_job_closes_warmup_without_waiting_for_inference() {
        let state = Warmup(Mutex::new(Some(Vec::new())));
        assert!(state.open());
        assert!(state.finish(Some(ModelKind::Video)).is_none());
        assert!(!state.open());
        assert!(state.finish(None).is_none());
    }

    #[test]
    fn concurrent_job_excludes_mutation_and_unknown_ids() {
        let root = tempfile::tempdir().unwrap();
        let lib = Library {
            dir: root.path().into(),
            roots: vec![root.path().into()],
            anime_override: None,
        };
        let active = lib.lease().unwrap();
        assert_eq!(lib.lease().unwrap_err(), "model_busy:");
        drop(active);
        let _free = lib.lease().unwrap();
        assert!(registry::find("../other").is_none());
        assert!(lib.for_job("x4plus", 4, Preference::Cpu, None).is_err());
        assert!(lib.remove(&CATALOG[0]).is_err());
        fs::write(lib.dir.join("selection"), "art2").unwrap();
        assert_eq!(lib.selected().unwrap().id, "anime");
        fs::write(lib.dir.join("selection"), "clean4").unwrap();
        assert_eq!(lib.selected().unwrap().id, "x4plus");
        fs::write(lib.dir.join("selection"), "unrecognized").unwrap();
        assert!(lib.selected().is_err());
    }

    #[test]
    #[ignore = "requires the pinned Anime 6B and photo models"]
    fn managed_lifecycle_and_external_protection() {
        let _guard = crate::serial_test();
        resoglide_core::reset();
        let dir = tempfile::tempdir().unwrap();
        let managed = dir.path().join("models");
        let open = || Library {
            dir: managed.clone(),
            roots: vec![managed.clone()],
            anime_override: std::env::var_os("RESOGLIDE_MODEL"),
        };
        let lib = open();
        let _lease = lib.lease().unwrap();
        let photo = &CATALOG[1];
        let source =
            PathBuf::from(std::env::var_os("RESOGLIDE_PHOTOS").unwrap()).join("2model.onnx");
        assert_eq!(lib.entries()[1].status, "missing");
        let mut received = 0;
        registry::install(photo, &managed, File::open(&source).unwrap(), |n| {
            assert!(n > received);
            received = n
        })
        .unwrap();
        assert_eq!(received, photo.bytes);
        lib.select(photo).unwrap();
        let reopened = open();
        assert_eq!(reopened.selected().unwrap().id, photo.id);
        assert!(
            reopened
                .for_job(photo.id, 4, Preference::Cpu, None)
                .is_err()
        );
        assert!(reopened.remove(photo).is_err());
        let runner = reopened
            .for_job(photo.id, 2, Preference::Cpu, None)
            .unwrap();
        let runner = reopened
            .for_job(photo.id, 2, Preference::Cpu, Some(runner))
            .unwrap();
        let path = managed.join(photo.file);
        let mut f = File::options().write(true).open(path).unwrap();
        f.write_all(b"broken").unwrap();
        drop(f);
        assert!(
            reopened
                .for_job(photo.id, 2, Preference::Cpu, Some(runner))
                .is_err()
        );
        assert!(reopened.remove(&CATALOG[0]).is_err());
        reopened.select(&CATALOG[0]).unwrap();
        reopened.remove(photo).unwrap();
        assert!(source.exists());
        assert_eq!(open().entries()[1].status, "missing");
    }
}
