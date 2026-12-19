//! GPU selection is applied once per process, before the first ORT session.
mod archive;
#[cfg(any(windows, test))]
mod installer;
mod system;

use crate::{
    Reply, assets,
    updater::{JobKind, MaintenanceGate},
};
use archive::Package;
use resoglide_core::{media::bounded, still};
use serde::{Deserialize, Serialize};
use std::{
    env::consts::OS,
    fs::{self, File},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_dialog::DialogExt;

const INVALID: &str = "invalid";
const STORAGE: &str = "storage";
static CANCEL: AtomicBool = AtomicBool::new(false);
static UPDATED: AtomicBool = AtomicBool::new(false);
static STARTUP: OnceLock<(Selection, Option<String>)> = OnceLock::new();

#[derive(Debug, Copy, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Default,
    Cuda,
    Migraphx,
    Openvino,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Selection {
    #[default]
    Default,
    Cuda,
    System(system::Link),
}

#[derive(Serialize)]
pub struct Status {
    windows: bool,
    active: Option<Kind>,
    selected: Kind,
    restart: bool,
    issue: Option<&'static str>,
    bytes: u64,
    cached: bool,
}

fn root(app: &AppHandle) -> Reply<PathBuf> {
    let base = app.path().app_local_data_dir().map_err(|_| STORAGE)?;
    let dir = base.join("gpu-runtime");
    if !base.is_absolute() || base.is_symlink() || dir.is_symlink() {
        return Err(STORAGE.into());
    }
    Ok(dir)
}

fn supported() -> bool {
    cfg!(all(
        feature = "packaged",
        not(feature = "host-runtime"),
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))
}

impl Selection {
    fn kind(&self) -> Kind {
        match self {
            Self::Default => Kind::Default,
            Self::Cuda => Kind::Cuda,
            Self::System(link) => link.kind,
        }
    }

    fn read(root: &Path) -> Reply<Self> {
        let path = root.join("selection.json");
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::Default),
            Ok(m) if m.is_file() => (),
            _ => return Err(STORAGE.into()),
        }
        let data = bounded(&path, 16384).map_err(|_| STORAGE)?;
        serde_json::from_slice(&data).map_err(|_| INVALID.into())
    }

    fn save(&self, root: &Path) -> Reply<()> {
        let tmp = tempfile::NamedTempFile::new_in(root).map_err(|_| STORAGE)?;
        serde_json::to_writer(&tmp, self).map_err(|_| STORAGE)?;
        tmp.as_file().sync_all().map_err(|_| STORAGE)?;
        tmp.persist(root.join("selection.json"))
            .map_err(|_| STORAGE)?;
        Ok(())
    }

    fn activate(&self, root: &Path, default: &Path, cache: Option<&Path>) -> Reply<()> {
        match self {
            Self::Default => assets::load_default(default, cache),
            Self::Cuda => {
                let dir = Package::get(OS).ok_or(INVALID)?.verify(root)?;
                still::init_cuda_runtime(&dir, cache)
            }
            Self::System(link) => {
                link.verify()?;
                use still::PackagedProvider;
                let (library, provider) = match (link.kind, link.plugin) {
                    (Kind::Openvino, true) => {
                        (default, PackagedProvider::OpenVino(Some(link.path.clone())))
                    }
                    (Kind::Openvino, false) => {
                        (link.path.as_path(), PackagedProvider::OpenVino(None))
                    }
                    (Kind::Migraphx, false) => (link.path.as_path(), PackagedProvider::MiGraphX),
                    _ => return Err(INVALID.into()),
                };
                still::init_verified_runtime(library, cache, provider)
                    .map_err(|_| "provider".into())
            }
        }
    }
}

pub fn init(app: &AppHandle, default: &Path, cache: Option<&Path>) -> Reply<()> {
    if !supported() {
        return assets::load_default(default, cache);
    }
    let result = root(app).and_then(|dir| {
        let selected = Selection::read(&dir)?;
        selected.activate(&dir, default, cache)?;
        Ok(selected)
    });
    let startup = match result {
        Ok(selected) => (selected, None),
        Err(error) => {
            assets::load_default(default, cache)?;
            let reason = match error.as_str() {
                "cuda" | "provider" => error,
                code if code.starts_with("cuda:") => error,
                _ => "changed".into(),
            };
            (Selection::Default, Some(reason))
        }
    };
    let _ = STARTUP.set(startup);
    Ok(())
}

pub fn status(app: &AppHandle) -> Option<Status> {
    if !supported() {
        return None;
    }
    let package = Package::get(OS)?;
    let _ = assets::init(app);
    let active = STARTUP.get();
    let dir = root(app);
    let saved = dir.as_ref().ok().and_then(|p| Selection::read(p).ok());
    let issue = if saved.is_none() {
        Some("changed")
    } else if active.is_none() {
        Some("runtime")
    } else if saved != Some(Selection::Default) && !UPDATED.load(Ordering::Relaxed) {
        active.and_then(|(_, issue)| issue.as_deref())
    } else {
        None
    };
    let next = saved.unwrap_or_default();
    Some(Status {
        windows: cfg!(windows),
        active: active.map(|(s, _)| s.kind()),
        selected: next.kind(),
        restart: active.is_some_and(|(s, _)| *s != next) && issue.is_none(),
        issue,
        bytes: package.bytes(),
        cached: dir.is_ok_and(|p| package.directory(&p).is_dir()),
    })
}

#[derive(Serialize, Deserialize)]
pub struct Downloads {
    toolkit: u64,
    cudnn: u64,
    runtime: u64,
}

#[tauri::command]
pub async fn gpu_requirements(app: AppHandle) -> Reply<Downloads> {
    #[cfg(windows)]
    if supported() {
        return tauri::async_runtime::spawn_blocking(move || installer::requirements(&root(&app)?))
            .await
            .map_err(|_| "runtime")?;
    }
    let _ = app;
    Err("unsupported".into())
}

#[derive(Clone, Serialize)]
struct Progress {
    part: &'static str,
    phase: &'static str,
    received: u64,
    total: u64,
}

fn stage(app: &AppHandle, part: &'static str, phase: &'static str, received: u64, total: u64) {
    let _ = app.emit(
        "gpu-progress",
        Progress {
            part,
            phase,
            received,
            total,
        },
    );
}

fn progress<'a>(app: &'a AppHandle, part: &'static str, total: u64) -> impl FnMut(u64) + 'a {
    stage(app, part, "download", 0, total);
    let mut last = 0;
    move |received| {
        if received == total {
            stage(app, part, "check", received, total);
        } else if received - last >= 1024 * 1024 {
            stage(app, part, "download", received, total);
            last = received;
        }
    }
}

#[tauri::command]
pub fn cancel_gpu_install() {
    CANCEL.store(true, Ordering::Relaxed);
}

#[tauri::command]
pub async fn gpu_runtime(
    app: AppHandle,
    action: Kind,
    download: bool,
    approved: Option<Downloads>,
) -> Reply<Status> {
    tauri::async_runtime::spawn_blocking(move || {
        if !supported() {
            return Err("unsupported".into());
        }
        let _job = app.state::<MaintenanceGate>().begin_job(JobKind::Model)?;
        let state = app.state::<std::sync::Mutex<crate::Workspace>>();
        let _workspace = state.try_lock().map_err(|_| "busy")?;
        let dir = root(&app)?;
        fs::create_dir_all(&dir).map_err(|_| STORAGE)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join("install.lock"))
            .map_err(|_| STORAGE)?;
        lock.try_lock().map_err(|_| "busy")?;
        let _ = assets::init(&app);
        CANCEL.store(false, Ordering::Relaxed);
        let selected = match action {
            Kind::Default => Some(Selection::Default),
            Kind::Cuda => {
                let package = Package::get(OS).ok_or(INVALID)?;
                #[cfg(windows)]
                {
                    let plan = approved.ok_or("cuda:rescan")?;
                    if download != (plan.runtime == package.bytes()) {
                        return Err("cuda:rescan".into());
                    }
                    installer::install(&app, &dir, &plan)?;
                }
                #[cfg(not(windows))]
                let _ = approved;
                if download {
                    package.install(
                        &dir,
                        true,
                        &CANCEL,
                        progress(&app, "runtime", package.bytes()),
                    )?;
                } else {
                    stage(&app, "runtime", "check", 0, 0);
                    package.install(&dir, false, &CANCEL, |_| {})?;
                }
                Some(Selection::Cuda)
            }
            Kind::Migraphx | Kind::Openvino if OS == "linux" => {
                let file = app
                    .dialog()
                    .file()
                    .set_title("ONNX Runtime 1.23 · Linux x64")
                    .blocking_pick_file();
                file.map(|file| {
                    let path = file.into_path().map_err(|_| "unsafe")?;
                    system::Link::inspect(&path, action, None).map(Selection::System)
                })
                .transpose()?
            }
            _ => return Err("unsupported".into()),
        };
        if let Some(selected) = selected {
            if CANCEL.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            selected.save(&dir)?;
            UPDATED.store(true, Ordering::Relaxed);
        }
        status(&app).ok_or_else(|| STORAGE.into())
    })
    .await
    .map_err(|_| "busy")?
}

#[test]
fn selection_is_atomic_and_reset_repairs_corruption() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    assert_eq!(Selection::read(dir).unwrap(), Selection::Default);
    Selection::Cuda.save(dir).unwrap();
    assert_eq!(Selection::read(dir).unwrap(), Selection::Cuda);
    fs::write(dir.join("selection.json"), b"unknown").unwrap();
    assert!(Selection::read(dir).is_err());
    Selection::Default.save(dir).unwrap();
    assert_eq!(Selection::read(dir).unwrap(), Selection::Default);
}
