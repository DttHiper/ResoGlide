//! Trusted, application-scoped inference locations. Never search the working
//! directory, PATH, or a directory selected through the image picker.
use resoglide_core::provider::{RuntimeProfile, preferred_runtime_profile};
use std::{
    env::{
        self,
        consts::{ARCH, OS},
    },
    ffi::OsString,
    path::{Path, PathBuf},
};
use tauri::{AppHandle, Manager};

fn development_root(exe: &Path) -> Option<PathBuf> {
    let profile = exe.parent()?;
    let target = profile.parent()?;
    (matches!(profile.file_name()?.to_str()?, "debug" | "release") && target.ends_with("target"))
        .then(|| target.join("m0-assets"))
}

fn libraries(os: &str, arch: &str, profile: RuntimeProfile) -> Vec<PathBuf> {
    let (platform, names): (&str, &[&str]) = match os {
        "macos" if arch == "aarch64" => (
            "osx",
            &["libonnxruntime.1.23.2.dylib", "libonnxruntime.dylib"],
        ),
        "linux" if arch == "x86_64" => {
            ("linux", &["libonnxruntime.so.1.23.2", "libonnxruntime.so"])
        }
        "windows" if arch == "x86_64" => ("win", &["onnxruntime.dll"]),
        _ => return vec![],
    };
    let arch = match arch {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        other => other,
    };
    let mut dirs = vec![PathBuf::new(), PathBuf::from("lib")];
    let cpu = PathBuf::from(format!("onnxruntime-{platform}-{arch}-1.23.2")).join("lib");
    let gpu = PathBuf::from(format!("onnxruntime-{platform}-{arch}-gpu-1.23.2")).join("lib");
    match os {
        "windows" => {
            let dml = PathBuf::from("onnxruntime-win-x64-directml-1.23.2").join("lib");
            let nuget_dml = PathBuf::from("runtimes").join("win-x64").join("native");
            match profile {
                RuntimeProfile::NvidiaCuda => dirs.extend([gpu, dml, nuget_dml, cpu]),
                RuntimeProfile::WindowsDirectMl => dirs.extend([dml, nuget_dml, cpu, gpu]),
                _ => dirs.extend([cpu, dml, nuget_dml, gpu]),
            }
        }
        "linux" => {
            let mgx = PathBuf::from("onnxruntime-linux-x64-migraphx-1.23.2").join("lib");
            match profile {
                RuntimeProfile::NvidiaCuda => dirs.extend([gpu, mgx, cpu]),
                RuntimeProfile::LinuxMiGraphX => dirs.extend([mgx, cpu, gpu]),
                _ => dirs.extend([cpu, gpu, mgx]),
            }
        }
        _ => dirs.push(cpu),
    }
    dirs.into_iter()
        .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
        .collect()
}

pub fn locate(
    override_path: Option<OsString>,
    roots: &[PathBuf],
    names: &[PathBuf],
    code: &str,
) -> Result<PathBuf, String> {
    if let Some(value) = override_path {
        let path = PathBuf::from(value);
        return if path.is_absolute() && path.is_file() {
            Ok(path)
        } else {
            Err(format!("{code}_override:{}", path.display()))
        };
    }
    roots
        .iter()
        .filter(|root| root.is_absolute())
        .flat_map(|root| names.iter().map(|name| root.join(name)))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            format!(
                "{code}_missing:{}",
                roots
                    .last()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default()
            )
        })
}

pub fn roots(app: &AppHandle) -> Vec<PathBuf> {
    let paths = app.path();
    [
        paths.resource_dir().ok().map(|p| p.join("inference")),
        env::current_exe()
            .ok()
            .and_then(|exe| development_root(&exe)),
        paths.app_local_data_dir().ok().map(|p| p.join("inference")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

pub fn init(app: &AppHandle) -> Result<(), String> {
    use resoglide_core::still;
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = INIT.lock().map_err(|_| "runtime_load:")?;
    if still::is_runtime_ready() {
        return Ok(());
    }
    let path = runtime(app)?;
    let cache = app
        .path()
        .app_local_data_dir()
        .ok()
        .map(|p| p.join("inference/trt-cache"));
    if cfg!(feature = "packaged") {
        return crate::gpu::init(app, &path, cache.as_deref());
    }
    still::init_runtime_with_cache(&path, cache.as_deref())
        .map_err(|e| format!("runtime_load:{} ({e})", path.display()))
}

pub fn load_default(path: &Path, cache: Option<&Path>) -> Result<(), String> {
    use resoglide_core::still::PackagedProvider;
    let provider = if cfg!(all(
        windows,
        feature = "packaged",
        not(feature = "host-runtime")
    )) {
        PackagedProvider::DirectMl(path.with_file_name("DirectML.dll"))
    } else {
        PackagedProvider::Default
    };
    resoglide_core::still::init_verified_runtime(path, cache, provider)
        .map_err(|e| format!("runtime_load:{} ({e})", path.display()))
}

fn runtime(app: &AppHandle) -> Result<PathBuf, String> {
    if cfg!(feature = "host-runtime") {
        let root = app
            .path()
            .app_local_data_dir()
            .map_err(|_| "runtime_repair:")?;
        return crate::payload::runtime(&root.join("verified-runtime"));
    }
    if cfg!(feature = "packaged") {
        let resources = app
            .path()
            .resource_dir()
            .map_err(|e| format!("runtime_repair:{e}"))?;
        return crate::payload::runtime(&resources);
    }
    let override_path = env::var_os("ORT_DYLIB_PATH");
    let profile = if override_path.is_some() {
        RuntimeProfile::Default
    } else {
        preferred_runtime_profile()
    };
    locate(
        override_path,
        &roots(app),
        &libraries(OS, ARCH, profile),
        "runtime",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn known_development_layout_only() {
        for profile in ["debug", "release"] {
            let exe = Path::new("target").join(profile).join("resoglide");
            assert_eq!(
                development_root(&exe),
                Some(PathBuf::from("target/m0-assets"))
            );
        }
        assert_eq!(development_root(Path::new("other/release/resoglide")), None);
        assert_eq!(
            development_root(Path::new("Contents/MacOS/ResoGlide")),
            None
        );
    }

    #[test]
    fn native_archives_and_packaged_names() {
        assert!(libraries("macos", "x86_64", RuntimeProfile::Default).is_empty());
        for (os, arch, folder, name) in [
            ("macos", "aarch64", "osx-arm64", "libonnxruntime.dylib"),
            ("linux", "x86_64", "linux-x64", "libonnxruntime.so"),
            ("windows", "x86_64", "win-x64", "onnxruntime.dll"),
        ] {
            let options = libraries(os, arch, RuntimeProfile::NvidiaCuda);
            assert!(options.contains(&PathBuf::from(name)));
            assert!(options.contains(&PathBuf::from(format!(
                "onnxruntime-{folder}-1.23.2/lib/{name}"
            ))));
            let gpu_path = PathBuf::from(format!("onnxruntime-{folder}-gpu-1.23.2/lib/{name}"));
            if matches!(os, "linux" | "windows") {
                let gpu_pos = options.iter().position(|p| p == &gpu_path).unwrap();
                let cpu_pos = options
                    .iter()
                    .position(|p| {
                        p == &PathBuf::from(format!("onnxruntime-{folder}-1.23.2/lib/{name}"))
                    })
                    .unwrap();
                assert!(gpu_pos < cpu_pos);
            } else {
                assert!(!options.contains(&gpu_path));
                assert!(
                    !options
                        .iter()
                        .any(|p| p.to_string_lossy().contains("directml"))
                );
                assert!(
                    !options
                        .iter()
                        .any(|p| p.to_string_lossy().contains("migraphx"))
                );
            }
            assert!(
                !options
                    .iter()
                    .any(|p| p.to_string_lossy().contains("1.22."))
            );
        }

        // Windows DirectML profile prioritizes DirectML ahead of CPU and CUDA GPU archives.
        let win_dml = libraries("windows", "x86_64", RuntimeProfile::WindowsDirectMl);
        let dml_pos = win_dml
            .iter()
            .position(|p| {
                p == &PathBuf::from("onnxruntime-win-x64-directml-1.23.2/lib/onnxruntime.dll")
            })
            .unwrap();
        let nuget_pos = win_dml
            .iter()
            .position(|p| p == &PathBuf::from("runtimes/win-x64/native/onnxruntime.dll"))
            .unwrap();
        let cpu_pos = win_dml
            .iter()
            .position(|p| p == &PathBuf::from("onnxruntime-win-x64-1.23.2/lib/onnxruntime.dll"))
            .unwrap();
        let gpu_pos = win_dml
            .iter()
            .position(|p| p == &PathBuf::from("onnxruntime-win-x64-gpu-1.23.2/lib/onnxruntime.dll"))
            .unwrap();
        assert!(dml_pos < nuget_pos && nuget_pos < cpu_pos && cpu_pos < gpu_pos);

        // Linux MIGraphX profile prioritizes MIGraphX ahead of CPU and CUDA GPU archives.
        let lin_mgx = libraries("linux", "x86_64", RuntimeProfile::LinuxMiGraphX);
        let mgx_pos = lin_mgx
            .iter()
            .position(|p| {
                p == &PathBuf::from("onnxruntime-linux-x64-migraphx-1.23.2/lib/libonnxruntime.so")
            })
            .unwrap();
        let lcpu_pos = lin_mgx
            .iter()
            .position(|p| p == &PathBuf::from("onnxruntime-linux-x64-1.23.2/lib/libonnxruntime.so"))
            .unwrap();
        let lgpu_pos = lin_mgx
            .iter()
            .position(|p| {
                p == &PathBuf::from("onnxruntime-linux-x64-gpu-1.23.2/lib/libonnxruntime.so")
            })
            .unwrap();
        assert!(mgx_pos < lcpu_pos && lcpu_pos < lgpu_pos);
    }

    #[test]
    fn precedence_missing_and_invalid_override() {
        let dir = tempfile::tempdir().unwrap();
        let roots = [dir.path().join("paket"), dir.path().join("kişisel")];
        let names = ["model.onnx".into()];
        let find = |value| locate(value, &roots, &names, "model");
        assert!(find(None).unwrap_err().starts_with("model_missing:"));
        for root in roots.iter().rev() {
            fs::create_dir(root).unwrap();
            let file = root.join("model.onnx");
            fs::write(&file, []).unwrap();
            assert_eq!(find(None).unwrap(), file);
        }
        let local = roots[1].join("model.onnx");
        assert_eq!(find(Some(local.clone().into())).unwrap(), local);
        assert!(
            find(Some("relative".into()))
                .unwrap_err()
                .starts_with("model_override:")
        );
        assert!(find(Some(dir.path().join("missing").into())).is_err());
        assert!(
            locate(
                None,
                &roots,
                &libraries(OS, ARCH, RuntimeProfile::Default),
                "runtime"
            )
            .unwrap_err()
            .starts_with("runtime_missing:")
        );
    }
}
