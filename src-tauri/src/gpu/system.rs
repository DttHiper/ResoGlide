//! Linux system packages stay in place so their native dependency layout is preserved.
use super::{Kind, Reply};
use resoglide_core::{
    runtime_probe::check_system_provider, video::checkpoint::sha256_file_streaming_uninterruptible,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

const UNSAFE: &str = "unsafe";
const PROVIDER: &str = "provider";

#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub(super) struct Link {
    pub kind: Kind,
    pub path: PathBuf,
    pub plugin: bool,
    hashes: Vec<String>,
}

fn system_path(path: &Path) -> Reply<PathBuf> {
    if !path.is_absolute() {
        return Err(UNSAFE.into());
    }
    let canonical = path.canonicalize().map_err(|_| UNSAFE)?;
    if ![
        "/usr/lib",
        "/usr/lib64",
        "/usr/local/lib",
        "/usr/local/lib64",
        "/lib",
        "/lib64",
        "/opt",
    ]
    .iter()
    .any(|base| canonical.starts_with(base))
    {
        return Err(UNSAFE.into());
    }
    #[cfg(unix)]
    for part in canonical.ancestors() {
        use std::os::unix::fs::MetadataExt;
        let m = fs::symlink_metadata(part).map_err(|_| UNSAFE)?;
        if m.uid() != 0 || m.mode() & 0o022 != 0 || m.is_symlink() {
            return Err(UNSAFE.into());
        }
    }
    let m = fs::metadata(&canonical).map_err(|_| UNSAFE)?;
    if !m.is_file() || m.len() == 0 || m.len() > 512 << 20 {
        return Err(UNSAFE.into());
    }
    Ok(canonical)
}

fn is_ort(name: &str) -> bool {
    name == "libonnxruntime.so"
        || name == "libonnxruntime.so.1"
        || name
            .strip_prefix("libonnxruntime.so.1.23.")
            .is_some_and(|patch| !patch.is_empty() && patch.bytes().all(|b| b.is_ascii_digit()))
}

impl Link {
    pub fn inspect(source: &Path, kind: Kind, expected: Option<&Self>) -> Reply<Self> {
        if !cfg!(target_os = "linux") {
            return Err(UNSAFE.into());
        }
        let (ep, sidecar) = match kind {
            Kind::Migraphx => (
                "MIGraphXExecutionProvider",
                "libonnxruntime_providers_migraphx.so",
            ),
            Kind::Openvino => (
                "OpenVINOExecutionProvider",
                "libonnxruntime_providers_openvino.so",
            ),
            _ => return Err(PROVIDER.into()),
        };
        let mut path = system_path(source)?;
        if path.ends_with(sidecar) {
            let dir = path.parent().ok_or(UNSAFE)?;
            path = [
                "libonnxruntime.so.1",
                "libonnxruntime.so",
                "libonnxruntime.so.1.23.2",
            ]
            .iter()
            .find_map(|name| system_path(&dir.join(name)).ok())
            .ok_or(PROVIDER)?;
        }
        let plugin =
            kind == Kind::Openvino && path.ends_with("libonnxruntime_providers_openvino_plugin.so");
        if !plugin
            && !path
                .file_name()
                .and_then(|p| p.to_str())
                .is_some_and(is_ort)
        {
            return Err(PROVIDER.into());
        }
        let mut files = vec![path.clone()];
        if !plugin {
            for name in ["libonnxruntime_providers_shared.so", sidecar] {
                let companion = path.with_file_name(name);
                if kind == Kind::Openvino
                    || companion.try_exists().map_err(|_| UNSAFE)?
                    || companion.is_symlink()
                {
                    files.push(system_path(&companion)?);
                }
            }
        }
        let hashes = files
            .iter()
            .map(|file| {
                sha256_file_streaming_uninterruptible(file)
                    .map(|(hash, _)| hash)
                    .map_err(|_| UNSAFE)
            })
            .collect::<Result<_, _>>()?;
        let candidate = Self {
            kind,
            path,
            plugin,
            hashes,
        };
        if expected.is_some_and(|saved| saved != &candidate) {
            return Err("changed".into());
        }
        check_system_provider(&candidate.path, if plugin { "OpenVINOPlugin" } else { ep })
            .map_err(|_| PROVIDER)?;
        Ok(candidate)
    }

    pub fn verify(&self) -> Reply<()> {
        Self::inspect(&self.path, self.kind, Some(self)).map(|_| ())
    }
}

#[test]
fn restrict_system_library_names_and_locations() {
    assert!(is_ort("libonnxruntime.so.1.23.2"));
    for name in [
        "libonnxruntime.so.1.22.2",
        "libonnxruntime.so.1.23.",
        "libmigraphx.so",
        "libonnxruntime.so.1.23.2.bad",
    ] {
        assert!(!is_ort(name));
    }
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("libonnxruntime.so.1.23.2");
    fs::write(&path, b"dummy").unwrap();
    assert!(system_path(&path).is_err());
    assert!(system_path(Path::new("libonnxruntime.so")).is_err());
}
