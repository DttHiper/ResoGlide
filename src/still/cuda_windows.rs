use super::{CudaCheck, CudaTarget};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

// Only inspect the immediate, versioned directories created by NVIDIA installers.
fn versions(root: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = root.read_dir() else {
        return Vec::new();
    };
    let mut found = entries
        .take(64)
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let suffix = name.to_str()?.strip_prefix(prefix)?;
            let version = suffix
                .split('.')
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()
                .ok()?;
            entry
                .file_type()
                .ok()?
                .is_dir()
                .then(|| (version, entry.path()))
        })
        .collect::<Vec<_>>();
    found.sort_unstable_by(|a, b| b.cmp(a));
    found.into_iter().map(|(_, path)| path).collect()
}

fn cudnn_dirs(dirs: &mut Vec<PathBuf>, root: &Path, major: CudaTarget) {
    let bin = root.join("bin");
    dirs.push(bin.clone());
    dirs.push(bin.join("x64"));
    for cuda in versions(&bin, &format!("{}.", major.number())) {
        dirs.push(cuda.join("x64"));
        dirs.push(cuda);
    }
}

fn directories(major: CudaTarget, get: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let root = |key: &str| get(key).map(PathBuf::from).filter(|p| p.is_absolute());
    let mut dirs: Vec<_> = std::env::split_paths(&get("PATH").unwrap_or_default())
        .filter(|d| d.is_absolute())
        .collect();
    let number = major.number();
    let mut toolkits = Vec::new();
    if let Some(cuda) = root("CUDA_PATH") {
        toolkits.push(cuda);
    }
    // A newer toolkit can own CUDA_PATH while the requested one is installed.
    for minor in (0..=9).rev() {
        if let Some(cuda) = root(&format!("CUDA_PATH_V{number}_{minor}")) {
            toolkits.push(cuda);
        }
    }
    if let Some(cudnn) = root("CUDNN_PATH") {
        cudnn_dirs(&mut dirs, &cudnn, major);
    }
    if let Some(programs) = root("ProgramFiles") {
        let toolkit = programs.join("NVIDIA GPU Computing Toolkit").join("CUDA");
        toolkits.extend(versions(&toolkit, &format!("v{number}.")));
        for cudnn in versions(&programs.join("NVIDIA").join("CUDNN"), "v9.") {
            cudnn_dirs(&mut dirs, &cudnn, major);
        }
    }
    for cuda in toolkits {
        dirs.push(cuda.join("bin/x64"));
        dirs.push(cuda.join("bin"));
    }
    // A cuDNN bin/<toolkit>/x64 folder can precede the matching build on PATH.
    dirs.retain(|dir| {
        let version = if dir.ends_with("x64") {
            dir.parent().unwrap_or(dir)
        } else {
            dir
        };
        let name = version
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        !version.parent().is_some_and(|p| p.ends_with("bin"))
            || !name.starts_with(if major != CudaTarget::V13 {
                "13."
            } else {
                "12."
            })
    });
    dirs
}

// CUDA libraries can be installed separately. The cuDNN dispatcher and its
// sublibraries have to come from the same installation, including outside PATH.
fn load_group<T>(
    dirs: &[PathBuf],
    names: &[&str],
    mut load: impl FnMut(&Path) -> Option<T>,
) -> Result<Vec<T>, String> {
    let mut error = format!("cuda:missing:{}", names[0]);
    'candidate: for dir in dirs.iter().filter(|dir| dir.join(names[0]).is_file()) {
        let mut libs = Vec::new();
        for &name in names {
            let path = dir.join(name);
            if path.is_file() {
                if let Some(lib) = load(&path) {
                    libs.push(lib);
                    continue;
                }
                error = format!("cuda:load:{name}");
            } else {
                error = format!("cuda:missing:{name}");
            }
            // These optional engines are not required for convolution.
            if !matches!(
                name,
                "cudnn_adv64_9.dll" | "cudnn_engines_runtime_compiled64_9.dll"
            ) {
                continue 'candidate;
            }
        }
        return Ok(libs);
    }
    Err(error)
}

fn load_toolkit<T>(
    dirs: &[PathBuf],
    names: &[&str],
    mut load: impl FnMut(&Path) -> Option<T>,
    validate: impl Fn(&T) -> Result<u32, String>,
) -> Result<(u32, Vec<T>), String> {
    let (runtime, companions) = names.split_first().expect("CUDA runtime name");
    let mut issue = format!("cuda:missing:{runtime}");
    for dir in dirs {
        let path = dir.join(runtime);
        if !path.is_file() {
            continue;
        }
        let Some(lib) = load(&path) else {
            issue = format!("cuda:load:{runtime}");
            continue;
        };
        let version = match validate(&lib) {
            Ok(version) => version,
            Err(error) => {
                issue = error;
                continue;
            }
        };
        let mut libs = vec![lib];
        // Prefer the selected toolkit, then accept separately installed components.
        let mut search = dirs.to_vec();
        search.insert(0, dir.clone());
        for name in companions {
            libs.extend(load_group(&search, std::slice::from_ref(name), &mut load)?);
        }
        return Ok((version, libs));
    }
    Err(issue)
}

fn inspect_groups<T>(
    dirs: &[PathBuf],
    toolkit: &[&str],
    cudnn: &[&str],
    mut load: impl FnMut(&Path) -> Option<T>,
    validate_runtime: impl Fn(&T) -> Result<u32, String>,
    compatible: impl Fn(&T) -> bool,
) -> (CudaCheck, Vec<T>) {
    let mut report = CudaCheck::default();
    let (version, mut libs) = match load_toolkit(dirs, toolkit, &mut load, validate_runtime) {
        Ok(libs) => libs,
        Err(issue) => {
            report.toolkit = Some(issue);
            // Missing CUDA makes a cuDNN load attempt unreliable. Check presence only.
            report.cudnn = load_group(dirs, cudnn, |_| Some(())).err();
            return (report, Vec::new());
        }
    };
    report.version = Some(version);
    let mut issue = format!("cuda:missing:{}", cudnn[0]);
    for dir in dirs.iter().filter(|p| p.join(cudnn[0]).is_file()) {
        match load_group(std::slice::from_ref(dir), cudnn, &mut load) {
            Ok(group) if compatible(&group[0]) => {
                libs.extend(group);
                return (report, libs);
            }
            Ok(_) => (), // Another cuDNN 9 build compiled for a different CUDA major.
            Err(e) => issue = e,
        }
    }
    report.cudnn = Some(issue);
    (report, libs)
}

#[cfg(windows)]
fn load(path: &Path) -> Option<libloading::Library> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
    };
    // SAFETY: Fixed host DLL names, absolute paths and no working-directory search.
    unsafe {
        Library::load_with_flags(
            path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        .ok()
        .map(Into::into)
    }
}

#[cfg(windows)]
pub(super) type Loaded = (libloading::Library, PathBuf);

// ORT can reopen cuDNN by name even when the dispatcher is already resident.
// Keep discovery side-effect free. Only activation commits process-wide search
// directories, without inheriting the working directory or arbitrary PATH entries.
#[cfg(windows)]
pub(super) fn enable_delay_loads(libs: &[Loaded]) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        AddDllDirectory, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, RemoveDllDirectory,
        SetDefaultDllDirectories,
    };
    let mut cookies = Vec::new();
    let dirs: std::collections::BTreeSet<_> = libs.iter().map(|(_, dir)| dir).collect();
    for dir in dirs {
        let wide: Vec<_> = dir.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: load() succeeded on an absolute path in this directory.
        let cookie = unsafe { AddDllDirectory(wide.as_ptr()) };
        if cookie.is_null() {
            for cookie in cookies {
                unsafe { RemoveDllDirectory(cookie) };
            }
            return Err("cuda:runtime".into());
        }
        cookies.push(cookie);
    }
    // SAFETY: Use the documented safe search set for the lifetime of ORT.
    if unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) } == 0 {
        for cookie in cookies {
            unsafe { RemoveDllDirectory(cookie) };
        }
        return Err("cuda:runtime".into());
    }
    Ok(())
}

#[cfg(windows)]
pub(super) fn dependencies(major: CudaTarget) -> (CudaCheck, Vec<Loaded>) {
    use ort::ep::cuda::{CUDA_DYLIBS, CUDNN_DYLIBS};
    let toolkit = match major {
        CudaTarget::Legacy12 | CudaTarget::V12 => CUDA_DYLIBS,
        CudaTarget::V13 => &[
            "cudart64_13.dll",
            "cublasLt64_13.dll",
            "cublas64_13.dll",
            "cufft64_12.dll",
        ],
    };
    inspect_groups(
        &directories(major, |key| std::env::var_os(key)),
        toolkit,
        CUDNN_DYLIBS,
        |path| Some((load(path)?, path.parent()?.to_owned())),
        |(lib, _)| major.check_runtime(lib),
        |(lib, _)| major.matches_cudnn(lib),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn dll(dir: &Path, name: &str) -> PathBuf {
        fs::create_dir_all(dir).unwrap();
        let file = dir.join(name);
        fs::write(&file, b"test").unwrap();
        file
    }

    #[test]
    fn toolkit_and_versioned_cudnn_work_without_path() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let cuda = dll(&root.join("Toolkit/bin"), "cudart64_12.dll");
        let nvidia = root.join("NVIDIA/CUDNN");
        dll(&nvidia.join("v9.9/bin"), "cudnn64_9.dll");
        dll(&nvidia.join("v9.11/bin/13.0/x64"), "cudnn64_9.dll");
        dll(&nvidia.join("v10.0/bin"), "cudnn64_9.dll");
        let cudnn = dll(&nvidia.join("v9.10/bin/12.9/x64"), "cudnn64_9.dll");
        let dirs = directories(CudaTarget::V12, |key| match key {
            "CUDA_PATH" => Some(root.join("Toolkit").into()),
            "ProgramFiles" => Some(root.into()),
            _ => None,
        });
        assert_eq!(
            load_group(&dirs, &["cudart64_12.dll"], |p| Some(p.to_owned())).unwrap(),
            [cuda]
        );
        assert_eq!(
            load_group(&dirs, &["cudnn64_9.dll"], |p| Some(p.to_owned())).unwrap(),
            [cudnn]
        );
    }

    #[test]
    fn broken_path_entry_does_not_hide_a_usable_installation() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let first = dll(&root.join("old"), "cudnn64_9.dll");
        let good = dll(&root.join("custom/bin"), "cudnn64_9.dll");
        let dirs = directories(CudaTarget::V12, |key| match key {
            "PATH" => Some(std::env::join_paths([Path::new("."), &root.join("old")]).unwrap()),
            "CUDA_PATH" => Some("relative".into()),
            "CUDNN_PATH" => Some(root.join("custom").into()),
            _ => None,
        });
        assert!(dirs.iter().all(|d| d.is_absolute()));
        let paths = load_group(&dirs, &["cudnn64_9.dll"], |p| {
            (p != first).then(|| p.to_owned())
        })
        .unwrap();
        assert_eq!(paths, [good]);
    }

    #[test]
    fn missing_and_unloadable_dlls_have_distinct_path_free_errors() {
        let temp = tempfile::tempdir().unwrap();
        let dirs = [temp.path().to_owned()];
        let check = || load_group(&dirs, &["cublas64_12.dll"], |_| None::<()>).unwrap_err();
        assert_eq!(check(), "cuda:missing:cublas64_12.dll");
        dll(temp.path(), "cublas64_12.dll");
        assert_eq!(check(), "cuda:load:cublas64_12.dll");
    }

    #[test]
    fn incomplete_cudnn_cannot_mix_components_from_different_versions() {
        let root = tempfile::tempdir().unwrap();
        let dirs = [root.path().join("partial"), root.path().join("complete")];
        let names = ["cudnn64_9.dll", "cudnn_graph64_9.dll"];
        dll(&dirs[0], names[0]);
        let graph = dll(&dirs[1], names[1]);
        let check = || load_group(&dirs, &names, |p| Some(p.to_owned()));
        assert_eq!(check().unwrap_err(), "cuda:missing:cudnn_graph64_9.dll");
        let dispatcher = dll(&dirs[1], names[0]);
        assert_eq!(check().unwrap(), [dispatcher, graph]);
    }

    #[test]
    fn missing_toolkit_still_reports_incomplete_or_unverified_cudnn() {
        let root = tempfile::tempdir().unwrap();
        let dirs = [root.path().to_owned()];
        let scan = || {
            inspect_groups(
                &dirs,
                &["cudart64_12.dll"],
                &["cudnn64_9.dll", "cudnn_graph64_9.dll"],
                |_| -> Option<()> { panic!("do not load cuDNN until CUDA is ready") },
                |_| Ok(12090),
                |_| true,
            )
            .0
        };
        let report = scan();
        assert_eq!(
            report.toolkit.as_deref(),
            Some("cuda:missing:cudart64_12.dll")
        );
        assert_eq!(report.cudnn.as_deref(), Some("cuda:missing:cudnn64_9.dll"));
        dll(root.path(), "cudnn64_9.dll");
        assert_eq!(
            scan().cudnn.as_deref(),
            Some("cuda:missing:cudnn_graph64_9.dll")
        );
        dll(root.path(), "cudnn_graph64_9.dll");
        assert!(scan().cudnn.is_none());
    }

    #[test]
    fn finds_custom_cuda_12_alongside_a_newer_default_toolkit() {
        let root = tempfile::tempdir().unwrap();
        let cuda = dll(&root.path().join("custom/bin"), "cudart64_12.dll");
        let dirs = directories(CudaTarget::V12, |key| match key {
            "CUDA_PATH" => Some(root.path().join("v13.0").into()),
            "CUDA_PATH_V12_8" => Some(root.path().join("custom").into()),
            _ => None,
        });
        assert_eq!(
            load_group(&dirs, &["cudart64_12.dll"], |p| Some(p.to_owned())).unwrap(),
            [cuda]
        );
    }

    #[test]
    fn cuda13_x64_and_matching_cudnn_are_found_with_cuda12_first_on_path() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let cudnn = root.join("NVIDIA/CUDNN/v9.29/bin");
        let wrong = cudnn.join("12.9/x64");
        dll(&wrong, "cudnn64_9.dll");
        let good = dll(&cudnn.join("13.5/x64"), "cudnn64_9.dll");
        let toolkit = dll(&root.join("custom/bin/x64"), "cudart64_13.dll");
        let dirs = directories(CudaTarget::V13, |key| match key {
            "CUDA_PATH_V13_5" => Some(root.join("custom").into()),
            "PATH" => Some(wrong.clone().into()),
            "ProgramFiles" => Some(root.into()),
            _ => None,
        });
        assert!(!dirs.contains(&wrong));
        assert_eq!(
            load_group(&dirs, &["cudnn64_9.dll"], |p| Some(p.to_owned())).unwrap(),
            [good]
        );
        assert_eq!(
            load_group(&dirs, &["cudart64_13.dll"], |p| Some(p.to_owned())).unwrap(),
            [toolkit]
        );
    }
    #[test]
    fn detects_cuda13_in_standard_toolkit_without_environment() {
        let root = tempfile::tempdir().unwrap();
        let file = dll(
            &root
                .path()
                .join("NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/x64"),
            "cublas64_13.dll",
        );
        let dirs = directories(CudaTarget::V13, |key| {
            (key == "ProgramFiles").then(|| root.path().into())
        });
        assert!(dirs.contains(&file.parent().unwrap().to_owned()));
    }

    #[test]
    fn unversioned_cudnn_must_match_the_loaded_toolkit() {
        let root = tempfile::tempdir().unwrap();
        let dirs = [root.path().join("wrong"), root.path().join("matching")];
        dll(&dirs[0], "cudart64_13.dll");
        dll(&dirs[0], "cudnn64_9.dll");
        let scan = || {
            inspect_groups(
                &dirs,
                &["cudart64_13.dll"],
                &["cudnn64_9.dll"],
                |path| Some(path.to_owned()),
                |_| Ok(13050),
                |file| file.starts_with(&dirs[1]),
            )
        };
        assert_eq!(
            scan().0.cudnn.as_deref(),
            Some("cuda:missing:cudnn64_9.dll")
        );
        let good = dll(&dirs[1], "cudnn64_9.dll");
        let (check, libs) = scan();
        assert_eq!(check.version, Some(13050));
        assert!(check.cudnn.is_none());
        assert_eq!(libs.last(), Some(&good));
    }

    #[test]
    fn older_runtime_on_path_does_not_hide_a_complete_compatible_toolkit() {
        let root = tempfile::tempdir().unwrap();
        let dirs = [root.path().join("v12.1"), root.path().join("v12.9")];
        for dir in &dirs {
            dll(dir, "cudart64_12.dll");
            dll(dir, "cublas64_12.dll");
        }
        dll(&dirs[1], "cudnn64_9.dll");
        let (check, libs) = inspect_groups(
            &dirs,
            &["cudart64_12.dll", "cublas64_12.dll"],
            &["cudnn64_9.dll"],
            |p| Some(p.to_owned()),
            |file| {
                if file.starts_with(&dirs[0]) {
                    Err("cuda:version12".to_string())
                } else {
                    Ok(12090)
                }
            },
            |_| true,
        );
        assert_eq!(check.version, Some(12090));
        assert_eq!(libs.len(), 3);
        assert!(libs.iter().all(|p| p.starts_with(&dirs[1])));
    }
}
