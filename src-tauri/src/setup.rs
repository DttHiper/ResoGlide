use crate::{
    Reply, payload,
    updater::{JobKind, MaintenanceGate},
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Check,
    Runtime,
    Choose,
    Reset,
}

#[derive(Serialize)]
pub struct Report {
    #[cfg(target_os = "linux")]
    gpu: Option<crate::gpu::Status>,
    host_runtime: bool,
    platform: &'static str,
    selectable: bool,
    manual: bool,
    video: String,
    issue: Option<String>,
}

#[cfg(not(feature = "private-media"))]
mod selection {
    use super::*;
    use resoglide_core::video::{
        DiscoveryConfig, FfmpegRuntime, VideoError,
        checkpoint::sha256_file_streaming_uninterruptible,
        discover_runtime, discover_system_runtime,
        runtime::{trusted_tool, validate_desktop},
    };
    use std::{
        fs,
        path::{Path, PathBuf},
    };
    use tauri_plugin_dialog::DialogExt;

    #[derive(Serialize, Deserialize)]
    struct Selection {
        path: PathBuf,
        hashes: [String; 2],
    }

    fn config_path(app: &AppHandle) -> Reply<PathBuf> {
        Ok(app
            .path()
            .app_local_data_dir()
            .map_err(|_| "ffmpeg:storage")?
            .join("video-tools.json"))
    }

    fn classify(e: VideoError) -> String {
        match e {
            VideoError::RuntimeMissing(_) => "ffmpeg:missing",
            VideoError::IncompatibleRuntime(reason) if reason.contains("license flags") => {
                "ffmpeg:license"
            }
            VideoError::IncompatibleRuntime(_) => "ffmpeg:version",
            _ => "ffmpeg:invalid",
        }
        .into()
    }

    fn fingerprint(path: &Path) -> Reply<[String; 2]> {
        let digest = |p: &Path, name: &str| {
            if !trusted_tool(p, name) {
                return Err("ffmpeg:unsafe".to_string());
            }
            sha256_file_streaming_uninterruptible(p)
                .map(|v| v.0)
                .map_err(|_| "ffmpeg:invalid".into())
        };
        Ok([
            digest(path, "ffmpeg")?,
            digest(
                &path.with_file_name(format!("ffprobe{}", std::env::consts::EXE_SUFFIX)),
                "ffprobe",
            )?,
        ])
    }

    impl Selection {
        fn probe(&self) -> Reply<FfmpegRuntime> {
            if fingerprint(&self.path)? != self.hashes {
                return Err("ffmpeg:changed".into());
            }
            discover_runtime(&DiscoveryConfig {
                ffmpeg_override: Some(self.path.clone().into()),
                ffprobe_override: None,
                search_system_paths: false,
                ..Default::default()
            })
            .map_err(classify)
        }
    }

    pub fn external(app: &AppHandle) -> Reply<FfmpegRuntime> {
        let file = config_path(app)?;
        if file.try_exists().map_err(|_| "ffmpeg:storage")? {
            if !file
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() < 65536)
            {
                return Err("ffmpeg:storage".into());
            }
            let saved: Selection =
                serde_json::from_slice(&fs::read(file).map_err(|_| "ffmpeg:storage")?)
                    .map_err(|_| "ffmpeg:storage")?;
            return saved.probe();
        }
        if !cfg!(feature = "packaged") {
            let dev = DiscoveryConfig::default();
            if dev.ffmpeg_override.is_some() || dev.ffprobe_override.is_some() {
                return discover_runtime(&dev).map_err(classify);
            }
        }
        discover_system_runtime().map_err(classify)
    }

    pub fn manual(app: &AppHandle) -> bool {
        config_path(app).is_ok_and(|p| p.symlink_metadata().is_ok())
    }

    pub fn update(app: &AppHandle, action: Action) -> Reply<()> {
        let file = config_path(app)?;
        match action {
            Action::Check | Action::Runtime => Ok(()),
            Action::Reset => match fs::remove_file(file) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                _ => Err("ffmpeg:storage".into()),
            },
            Action::Choose => {
                let Some(path) = app.dialog().file().set_title("FFmpeg").blocking_pick_file()
                else {
                    return Ok(());
                };
                let path = path.into_path().map_err(|_| "ffmpeg:unsafe")?;
                let saved = Selection {
                    hashes: fingerprint(&path)?,
                    path,
                };
                validate_desktop(&saved.probe()?).map_err(|_| "ffmpeg:capabilities")?;
                let dir = file.parent().ok_or("ffmpeg:storage")?;
                fs::create_dir_all(dir).map_err(|_| "ffmpeg:storage")?;
                let tmp = tempfile::NamedTempFile::new_in(dir).map_err(|_| "ffmpeg:storage")?;
                serde_json::to_writer(&tmp, &saved).map_err(|_| "ffmpeg:storage")?;
                tmp.persist(file).map_err(|_| "ffmpeg:storage")?;
                Ok(())
            }
        }
    }
    #[test]
    #[cfg(target_os = "macos")]
    fn installed_homebrew_pair_and_changed_selection() {
        let _guard = crate::serial_test();
        let path = PathBuf::from("/opt/homebrew/bin/ffmpeg");
        if !path.exists() {
            return;
        }
        let rt = discover_system_runtime().unwrap();
        validate_desktop(&rt).unwrap();
        let mut saved = Selection {
            hashes: fingerprint(&path).unwrap(),
            path,
        };
        assert_eq!(saved.probe().unwrap().ffmpeg_version, rt.ffmpeg_version);
        saved.hashes[1].clear();
        assert_eq!(saved.probe().unwrap_err(), "ffmpeg:changed");
    }

    #[test]
    fn unsafe_selection_never_runs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir
            .path()
            .join(format!("ffmpeg{}", std::env::consts::EXE_SUFFIX));
        fs::write(&path, b"bad").unwrap();
        assert!(fingerprint(&path).is_err());
        assert_eq!(
            classify(VideoError::RuntimeMissing(String::new())),
            "ffmpeg:missing"
        );
        assert_eq!(
            classify(VideoError::IncompatibleRuntime(String::new())),
            "ffmpeg:version"
        );
    }
}
#[cfg(not(feature = "private-media"))]
pub use selection::external;

#[tauri::command]
pub async fn dependencies(app: AppHandle, action: Action) -> Reply<Report> {
    crate::task(app, move |app, _| {
        let _job = app.state::<MaintenanceGate>().begin_job(JobKind::Video)?;
        resoglide_core::reset();
        #[cfg(feature = "host-runtime")]
        if matches!(action, Action::Runtime) {
            use tauri_plugin_dialog::DialogExt;
            if let Some(file) = app
                .dialog()
                .file()
                .set_title("ONNX Runtime 1.23.2")
                .blocking_pick_file()
            {
                let base = app
                    .path()
                    .app_local_data_dir()
                    .map_err(|_| "runtime_invalid:")?;
                payload::import_runtime(&base, &file.into_path().map_err(|_| "runtime_invalid:")?)?;
            }
        }
        let selectable = payload::allows_selection();
        #[cfg(not(feature = "private-media"))]
        let (issue, manual) = if selectable {
            (selection::update(app, action).err(), selection::manual(app))
        } else {
            (None, false)
        };
        #[cfg(feature = "private-media")]
        let (issue, manual) = {
            let _ = action;
            (None, false)
        };
        let video = payload::video(app)
            .map(|rt| rt.ffmpeg_version.to_string())
            .unwrap_or_else(|e| {
                if selectable {
                    e
                } else {
                    "ffmpeg:repair".into()
                }
            });
        Ok(Report {
            #[cfg(target_os = "linux")]
            gpu: crate::gpu::status(app),
            host_runtime: cfg!(feature = "host-runtime"),
            platform: std::env::consts::OS,
            selectable,
            manual,
            video,
            issue,
        })
    })
    .await
}

#[tauri::command]
pub async fn installation_guide(runtime: Option<bool>) -> Reply<()> {
    tauri::async_runtime::spawn_blocking(move || {
        #[cfg(target_os = "macos")]
        let (program, url) = ("/usr/bin/open", "https://formulae.brew.sh/formula/ffmpeg");
        #[cfg(any(windows, target_os = "linux"))]
        let url = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases";
        #[cfg(target_os = "linux")]
        let program = "/usr/bin/xdg-open";
        #[cfg(windows)]
        let program = r"C:\Windows\explorer.exe";
        let url = if runtime == Some(true) {
            "https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2"
        } else {
            url
        };
        std::process::Command::new(program)
            .arg(url)
            .spawn()
            .map_err(|_| "guide")?
            .wait()
            .map_err(|_| "guide")?;
        Ok(())
    })
    .await
    .map_err(|_| "guide")?
}
