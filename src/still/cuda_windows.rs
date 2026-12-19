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

fn cudnn_dirs(dirs: &mut Vec<PathBuf>, root: &Path) {
    let bin = root.join("bin");
    dirs.push(bin.clone());
    dirs.push(bin.join("x64"));
    for cuda in versions(&bin, "12.") {
        dirs.push(cuda.join("x64"));
        dirs.push(cuda);
    }
}

fn directories(get: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let root = |key: &str| get(key).map(PathBuf::from).filter(|p| p.is_absolute());
    let mut dirs: Vec<_> = std::env::split_paths(&get("PATH").unwrap_or_default())
        .filter(|d| d.is_absolute())
        .collect();
    if let Some(cuda) = root("CUDA_PATH") {
        dirs.push(cuda.join("bin"));
    }
    // A newer toolkit can own CUDA_PATH while a 12.x toolkit is still installed.
    for minor in (0..=9).rev() {
        if let Some(cuda) = root(&format!("CUDA_PATH_V12_{minor}")) {
            dirs.push(cuda.join("bin"));
        }
    }
    if let Some(cudnn) = root("CUDNN_PATH") {
        cudnn_dirs(&mut dirs, &cudnn);
    }
    if let Some(programs) = root("ProgramFiles") {
        let toolkit = programs.join("NVIDIA GPU Computing Toolkit").join("CUDA");
        for cuda in versions(&toolkit, "v12.") {
            dirs.push(cuda.join("bin"));
        }
        for cudnn in versions(&programs.join("NVIDIA").join("CUDNN"), "v9.") {
            cudnn_dirs(&mut dirs, &cudnn);
        }
    }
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

pub struct CudaCheck {
    pub toolkit: Option<String>,
    pub cudnn: Option<String>,
}

fn load_toolkit<T>(
    dirs: &[PathBuf],
    names: &[&str],
    mut load: impl FnMut(&Path) -> Option<T>,
) -> Result<Vec<T>, String> {
    let mut libs = Vec::new();
    for name in names {
        libs.extend(load_group(dirs, std::slice::from_ref(name), &mut load)?);
    }
    Ok(libs)
}

fn inspect_groups<T>(
    dirs: &[PathBuf],
    toolkit: &[&str],
    cudnn: &[&str],
    mut load: impl FnMut(&Path) -> Option<T>,
) -> CudaCheck {
    let libs = load_toolkit(dirs, toolkit, &mut load);
    // A cuDNN load failure without CUDA would falsely suggest it needs repair.
    let error = if libs.is_ok() {
        load_group(dirs, cudnn, load).err()
    } else {
        load_group(dirs, cudnn, |_| Some(())).err()
    };
    CudaCheck {
        toolkit: libs.err(),
        cudnn: error,
    }
}

#[cfg(windows)]
fn load(path: &Path) -> Option<libloading::os::windows::Library> {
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
    }
}

#[cfg(windows)]
fn host_dirs() -> Result<Vec<PathBuf>, String> {
    if !crate::hardware::probe(None).has_eligible_nvidia() {
        return Err("cuda:driver".into());
    }
    Ok(directories(|key| std::env::var_os(key)))
}

#[cfg(windows)]
pub fn inspect_cuda_dependencies() -> Result<CudaCheck, String> {
    use ort::ep::cuda::{CUDA_DYLIBS, CUDNN_DYLIBS};
    Ok(inspect_groups(
        &host_dirs()?,
        CUDA_DYLIBS,
        CUDNN_DYLIBS,
        load,
    ))
}

#[cfg(windows)]
pub(super) fn dependencies() -> Result<Vec<libloading::os::windows::Library>, String> {
    use ort::ep::cuda::{CUDA_DYLIBS, CUDNN_DYLIBS};
    let dirs = host_dirs()?;
    let mut libs = load_toolkit(&dirs, CUDA_DYLIBS, load)?;
    libs.extend(load_group(&dirs, CUDNN_DYLIBS, load)?);
    Ok(libs)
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
        let dirs = directories(|key| match key {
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
        let dirs = directories(|key| match key {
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
            )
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
        let dirs = directories(|key| match key {
            "CUDA_PATH" => Some(root.path().join("v13.0").into()),
            "CUDA_PATH_V12_8" => Some(root.path().join("custom").into()),
            _ => None,
        });
        assert_eq!(
            load_group(&dirs, &["cudart64_12.dll"], |p| Some(p.to_owned())).unwrap(),
            [cuda]
        );
    }
}
