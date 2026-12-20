//! Retire only recorded predecessors, after a completed job using this installation.
use super::{INVALID, Installed, Reply, STORAGE, Variant, selection, verify, wheel};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, atomic::AtomicBool},
};

static WAITING: Mutex<Option<(PathBuf, Installed)>> = Mutex::new(None);

impl Installed {
    pub(super) fn valid_for(&self, variant: Variant) -> bool {
        self.offer.valid()
            && self.offer.variant.target().number() == variant.target().number()
            && self
                .folder
                .strip_prefix("trt-")
                .is_some_and(|id| id.len() == 16 && id.bytes().all(|b| b.is_ascii_alphanumeric()))
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct State {
    // Flattening keeps the original single-install selection readable.
    #[serde(flatten)]
    pub(super) current: Installed,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) previous: Vec<Installed>,
}
impl State {
    pub(super) fn read(path: &Path) -> Reply<Self> {
        let data = resoglide_core::media::bounded(path, 65536).map_err(|_| INVALID)?;
        serde_json::from_slice(&data).map_err(|_| INVALID.into())
    }

    pub(super) fn upgrade(root: &Path, current: Installed) -> Self {
        let variant = current.offer.variant;
        let mut previous = Vec::new();
        if let Ok(old) = Self::read(&selection(root, variant)) {
            for entry in std::iter::once(old.current).chain(old.previous) {
                if entry.valid_for(variant)
                    && entry.folder != current.folder
                    && !previous.contains(&entry)
                {
                    previous.push(entry);
                }
            }
        }
        Self { current, previous }
    }

    pub(super) fn save(&self, root: &Path) -> Reply<()> {
        let tmp = tempfile::NamedTempFile::new_in(root).map_err(|_| STORAGE)?;
        let bytes = serde_json::to_vec(self).map_err(|_| STORAGE)?;
        if bytes.len() > 65536 {
            return Err(STORAGE.into());
        }
        use std::io::Write;
        (&tmp).write_all(&bytes).map_err(|_| STORAGE)?;
        tmp.as_file().sync_all().map_err(|_| STORAGE)?;
        tmp.persist(selection(root, self.current.offer.variant))
            .map_err(|_| STORAGE)?;
        Ok(())
    }
}

pub(super) fn arm(root: &Path, current: &Installed) {
    if let Ok(mut waiting) = WAITING.lock() {
        *waiting = Some((root.to_owned(), current.clone()));
    }
}

fn confirmed(before: u64, after: u64, provider: &str) -> bool {
    after > before
        && provider
            .split_once(" (session=")
            .is_some_and(|(used, _)| used.split(" + ").any(|p| p == "TensorrtExecutionProvider"))
}

pub(crate) fn completed(before: u64, provider: &str) {
    if !confirmed(before, resoglide_core::still::tensorrt_runs(), provider) {
        return;
    }
    let Ok(mut waiting) = WAITING.try_lock() else {
        return;
    };
    let Some((root, active)) = waiting.take() else {
        return;
    };
    // Re-authenticating previous builds can read several GB. Never hold up export.
    tauri::async_runtime::spawn_blocking(move || {
        let result = prune(&root, &active, |dir, old| {
            verify(dir, &old.offer, &AtomicBool::new(false)).map(drop)
        });
        if result != Ok(true) {
            arm(&root, &active);
        }
    });
}

fn plain_directory(path: &Path) -> std::io::Result<bool> {
    let meta = path.symlink_metadata()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Ok(false);
        }
    }
    Ok(meta.is_dir())
}

fn prune(
    root: &Path,
    active: &Installed,
    authenticate: impl Fn(&Path, &Installed) -> Reply<()>,
) -> Reply<bool> {
    if !matches!(plain_directory(root), Ok(true)) {
        return Err(STORAGE.into());
    }
    let _lock = super::super::install_lock(root)?;
    let variant = active.offer.variant;
    let mut state = State::read(&selection(root, variant))?;
    if state.current != *active || !active.valid_for(variant) {
        return Ok(false);
    }
    let other = selection(
        root,
        if variant == Variant::Cuda13 {
            Variant::Cuda12
        } else {
            Variant::Cuda13
        },
    );
    let protected = if other.try_exists().map_err(|_| STORAGE)? {
        Some(State::read(&other)?.current.folder)
    } else {
        None
    };
    let count = state.previous.len();
    state.previous.retain(|old| {
        if !old.valid_for(variant)
            || old.folder.eq_ignore_ascii_case(&active.folder)
            || protected
                .as_ref()
                .is_some_and(|name| name.eq_ignore_ascii_case(&old.folder))
            || super::version(&old.offer.version) > super::version(&active.offer.version)
        {
            return true;
        }
        let dir = root.join(&old.folder);
        match plain_directory(&dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
            Ok(true) => (),
            _ => return true,
        }
        if authenticate(&dir, old).is_err() {
            return true;
        }
        remove_install(&dir).is_err()
    });
    if count != state.previous.len() {
        state.save(root)?;
    }
    Ok(state.previous.is_empty())
}

fn remove_install(dir: &Path) -> std::io::Result<()> {
    let mut paths = Vec::new();
    for entry in dir.read_dir()? {
        let entry = entry?;
        if !entry.file_type()?.is_file()
            || !entry
                .file_name()
                .to_str()
                .is_some_and(|n| wheel::dll(n) || matches!(n, "LICENSE.txt" | "RECORD"))
        {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        #[cfg(windows)]
        {
            // An older process may still have the DLLs mapped or locked.
            use std::os::windows::fs::OpenOptionsExt;
            fs::File::options()
                .read(true)
                .share_mode(0)
                .open(entry.path())?;
        }
        paths.push(entry.path());
    }
    for path in paths {
        fs::remove_file(path)?;
    }
    fs::remove_dir(dir)
}

#[cfg(test)]
mod tests {
    use super::super::Offer;
    use super::*;

    fn install(root: &Path, id: u32) -> Installed {
        let folder = format!("trt-{id:016}");
        let dir = root.join(&folder);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("nvinfer_10.dll"), b"fixture").unwrap();
        Installed {
            folder,
            offer: Offer {
                variant: Variant::Cuda13,
                version: format!("10.17.0.{id}"),
                bytes: 10,
                sha256: "a".repeat(64),
            },
        }
    }

    #[test]
    fn requires_live_work_and_final_profile_not_fallback_or_resume() {
        let profile =
            "CUDAExecutionProvider + TensorrtExecutionProvider (session=TensorRT#0 fixed)";
        assert!(confirmed(4, 5, profile));
        assert!(!confirmed(4, 4, profile));
        assert!(!confirmed(
            4,
            5,
            "CUDAExecutionProvider (session=TensorRT#0 fixed · TensorRT assigned no kernels)"
        ));
        assert!(!confirmed(
            4,
            5,
            "CPUExecutionProvider (session=CPU · fallback: TensorrtExecutionProvider)"
        ));
    }

    #[test]
    fn migrates_old_selection_and_retries_locked_or_unverified_predecessors() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let old = install(root, 1);
        let path = selection(root, old.offer.variant);
        fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        let middle = install(root, 2);
        State::upgrade(root, middle.clone()).save(root).unwrap();
        let active = install(root, 3);
        State::upgrade(root, active.clone()).save(root).unwrap();
        assert_eq!(State::read(&path).unwrap().previous.len(), 2);
        assert!(!prune(root, &middle, |_, _| panic!()).unwrap());
        let lock = super::super::super::install_lock(root).unwrap();
        assert!(prune(root, &active, |_, _| panic!()).is_err());
        drop(lock);
        assert!(
            !prune(root, &active, |_, entry| if entry == &old {
                Err(INVALID.into())
            } else {
                Ok(())
            })
            .unwrap()
        );
        assert!(root.join(&old.folder).is_dir());
        assert!(!root.join(&middle.folder).exists());
        assert_eq!(
            State::read(&path).unwrap().previous,
            std::slice::from_ref(&old)
        );
        assert!(prune(root, &active, |_, _| Ok(())).unwrap());
        assert!(!root.join(&old.folder).exists());
        assert!(root.join(&active.folder).is_dir());
        assert!(State::read(&path).unwrap().previous.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn never_follows_a_directory_link() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let active = install(root, 2);
        let mut old = install(root, 1);
        let target = root.join(&old.folder);
        old.folder = "trt-0000000000000003".into();
        std::os::unix::fs::symlink(&target, root.join(&old.folder)).unwrap();
        State {
            current: active.clone(),
            previous: vec![old],
        }
        .save(root)
        .unwrap();
        assert!(!prune(root, &active, |_, _| panic!()).unwrap());
        assert!(target.join("nvinfer_10.dll").exists());
    }

    #[test]
    fn protects_foreign_directories_and_current_selection() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let active = install(root, 4);
        let mut other = install(root, 1);
        other.offer.variant = Variant::Cuda12;
        let mut escape = other.clone();
        escape.offer.variant = Variant::Cuda13;
        escape.folder = "../trt-0000000000000001".into();
        let extra = install(root, 2);
        fs::write(root.join(&extra.folder).join("my-file"), b"keep").unwrap();
        let newer = install(root, 5);
        let state = State {
            current: active.clone(),
            previous: vec![active.clone(), other, escape, extra.clone(), newer],
        };
        state.save(root).unwrap();
        assert!(
            !prune(root, &active, |_, item| {
                assert_eq!(item, &extra);
                Ok(())
            })
            .unwrap()
        );
        assert!(root.join(extra.folder).join("nvinfer_10.dll").is_file());
        assert_eq!(
            State::read(&selection(root, active.offer.variant))
                .unwrap()
                .previous
                .len(),
            5
        );
    }
}
