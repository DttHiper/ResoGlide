//! Optional, per-CUDA-family TensorRT libraries. No Python or system installation.
mod cleanup;
pub(crate) use cleanup::completed;
mod wheel;
use super::{CANCEL, INVALID, Reply, STORAGE, Variant, archive};
use crate::payload::FilePin;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{Read, Seek},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};

const MIN: [u32; 4] = [10, 16, 1, 11];
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Offer {
    variant: Variant,
    version: String,
    sha256: String,
    bytes: u64,
}
fn version(label: &str) -> Option<[u32; 4]> {
    let mut parts = label.split('.');
    let mut v = [0; 4];
    for n in &mut v {
        let part = parts.next()?;
        *n = part.parse().ok()?;
        if n.to_string() != part {
            return None;
        }
    }
    (parts.next().is_none() && v[0] == 10 && v >= MIN).then_some(v)
}

fn latest(index: &str, major: u32) -> Reply<(String, String)> {
    let prefix = format!("tensorrt_cu{major}_libs-");
    index
        .split(['"', '\''])
        .filter_map(|link| {
            let (label, hash) = link
                .strip_prefix(&prefix)?
                .split_once("-py3-none-win_amd64.whl#sha256=")?;
            let v = version(label)?;
            (hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit()))
                .then_some((v, label, hash))
        })
        .max_by_key(|x| x.0)
        .map(|(_, label, hash)| (label.into(), hash.to_ascii_lowercase()))
        .ok_or_else(|| "trt:missing".into())
}

fn client(timeout: u64) -> Reply<Client> {
    Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(12))
        .timeout(Duration::from_secs(timeout))
        .build()
        .map_err(|_| "network".into())
}
impl Offer {
    fn base(&self) -> String {
        format!(
            "tensorrt_cu{}_libs-{}",
            self.variant.target().number(),
            self.version
        )
    }
    fn url(&self) -> String {
        format!(
            "https://pypi.nvidia.com/tensorrt-cu{}-libs/{}-py3-none-win_amd64.whl",
            self.variant.target().number(),
            self.base()
        )
    }
    fn record_digest(&self) -> Option<&'static str> {
        (version(&self.version) == Some(MIN)).then_some(if self.variant == Variant::Cuda13 {
            "dcf19a94cadc9208b46be41c2561ac09bc184f2d635a526e7bf5a8826c5f9a00"
        } else {
            "0889a59d8be15fb46b034386e705290c49daceda6b971a5685e13da58473b3d1"
        })
    }
    fn valid(&self) -> bool {
        if version(&self.version) == Some(MIN) {
            return if self.variant == Variant::Cuda13 {
                self.bytes == 1911173812
                    && self.sha256
                        == "96262c3e8c64a45abd29aa3482d99480fac6845bd420b6de125699bb1ae365ff"
            } else {
                self.bytes == 2206065494
                    && self.sha256
                        == "ed0d4536f1322aa2f76da54feb3f9bd2d14d89e4325cef02165a98f3a2c1a493"
            };
        }
        version(&self.version).is_some()
            && (1..=4u64 << 30).contains(&self.bytes)
            && self.sha256.len() == 64
            && self.sha256.bytes().all(|b| b.is_ascii_hexdigit())
    }
}

pub(super) fn lookup(variant: Variant) -> Reply<Offer> {
    let major = variant.target().number();
    let client = client(20)?;
    let mut index = String::new();
    let response = client
        .get(format!("https://pypi.nvidia.com/tensorrt-cu{major}-libs/"))
        .send()
        .map_err(|_| "network")?;
    if response.status() != reqwest::StatusCode::OK {
        return Err("network".into());
    }
    response
        .take(1048577)
        .read_to_string(&mut index)
        .map_err(|_| "network")?;
    if index.len() > 1048576 {
        return Err(INVALID.into());
    }
    let (version, sha256) = latest(&index, major)?;
    let mut offer = Offer {
        variant,
        version,
        sha256,
        bytes: 0,
    };
    let head = client.head(offer.url()).send().map_err(|_| "network")?;
    if head.status() != reqwest::StatusCode::OK {
        return Err("network".into());
    }
    offer.bytes = head
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok()?.parse().ok())
        .ok_or(INVALID)?;
    if !offer.valid() {
        return Err(INVALID.into());
    }
    Ok(offer)
}

fn selection(root: &Path, variant: Variant) -> PathBuf {
    root.join(format!("tensorrt-cu{}.json", variant.target().number()))
}

// The local selection is not a trust anchor. Authenticate the NVIDIA wheel
// RECORD for known builds and require NVIDIA Authenticode for newer builds.
fn verify(dir: &Path, offer: &Offer, cancel: &std::sync::atomic::AtomicBool) -> Reply<Vec<File>> {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use sha2::{Digest, Sha256};
    if dir.is_symlink() || !offer.valid() {
        return Err(INVALID.into());
    }
    let record =
        resoglide_core::media::bounded(&dir.join("RECORD"), 1 << 20).map_err(|_| INVALID)?;
    let pinned = offer.record_digest();
    if let Some(expected) = pinned
        && format!("{:x}", Sha256::digest(&record)) != expected
    {
        return Err(INVALID.into());
    }
    let mut handles = Vec::new();
    let mut names = std::collections::HashSet::new();
    let mut remaining = 5u64 << 30;
    for line in std::str::from_utf8(&record).map_err(|_| INVALID)?.lines() {
        let Some(row) = line.strip_prefix("tensorrt_libs/") else {
            continue;
        };
        let mut fields = row.split(',');
        let name = fields.next().ok_or(INVALID)?;
        if !wheel::dll(name) {
            continue;
        }
        let digest = fields
            .next()
            .and_then(|s| s.strip_prefix("sha256="))
            .ok_or(INVALID)?;
        let bytes = fields
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or(INVALID)?;
        remaining = remaining.checked_sub(bytes).ok_or(INVALID)?;
        if !names.insert(name) || names.len() > 64 || !(1..=1 << 30).contains(&bytes) {
            return Err(INVALID.into());
        }
        let path = dir.join(name);
        if !path
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() == bytes)
        {
            return Err(INVALID.into());
        }
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ);
        }
        let file = options.open(&path).map_err(|_| STORAGE)?;
        let hash = URL_SAFE_NO_PAD.decode(digest).map_err(|_| INVALID)?;
        if hash.len() != 32 {
            return Err(INVALID.into());
        }
        let sha256 = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
        archive::copy_verified(
            &file,
            std::io::sink(),
            &FilePin { bytes, sha256 },
            cancel,
            |_| {},
            INVALID,
        )?;
        if pinned.is_none() {
            #[cfg(windows)]
            if !super::installer::signature::offline(&path) {
                return Err("cuda:signature".into());
            }
            #[cfg(not(windows))]
            return Err("unsupported".into());
        }
        handles.push(file);
    }
    if !wheel::REQUIRED.iter().all(|f| names.contains(f))
        || !names
            .iter()
            .any(|n| n.starts_with("nvinfer_builder_resource_sm"))
        || dir.read_dir().map_err(|_| STORAGE)?.count() != names.len() + 2
        || !dir.join("LICENSE.txt").is_file()
    {
        return Err(INVALID.into());
    }
    Ok(handles)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Installed {
    offer: Offer,
    folder: String,
}
static ACTIVE: OnceLock<Reply<String>> = OnceLock::new();
static PENDING: OnceLock<String> = OnceLock::new();

pub(super) fn status() -> (Option<String>, bool, bool) {
    let active = ACTIVE.get();
    (
        PENDING
            .get()
            .or_else(|| active.and_then(|r| r.as_ref().ok()))
            .cloned(),
        PENDING.get().is_some(),
        active.is_some_and(Result::is_err),
    )
}

pub(super) fn activate(root: &Path, variant: Variant) {
    let path = selection(root, variant);
    if !path.exists() {
        return;
    }
    let _ = ACTIVE.get_or_init(|| {
        let state = cleanup::State::read(&path)?;
        let offer = &state.current.offer;
        if !state.current.valid_for(variant) {
            return Err(INVALID.into());
        }
        let dir = root.join(&state.current.folder);
        let guards = verify(&dir, offer, &std::sync::atomic::AtomicBool::new(false))?;
        #[cfg(windows)]
        resoglide_core::still::load_verified_tensorrt(&dir, &offer.version)?;
        // Keep the verified DLLs locked, including lazily loaded builder resources.
        std::mem::forget(guards);
        if !state.previous.is_empty() {
            cleanup::arm(root, &state.current);
        }
        Ok(offer.version.clone())
    });
}

pub(super) fn install(
    app: &tauri::AppHandle,
    root: &Path,
    variant: Variant,
    approved: Offer,
) -> Reply<()> {
    let offer = lookup(variant)?;
    if approved != offer
        || PENDING.get().is_some()
        || ACTIVE
            .get()
            .is_some_and(|r| r.as_ref().is_ok_and(|v| v == &offer.version))
    {
        return Err("cuda:rescan".into());
    }
    archive::checkpoint(&CANCEL)?;
    let response = client(3600)?
        .get(offer.url())
        .send()
        .map_err(|_| "network")?;
    if response.status() != reqwest::StatusCode::OK
        || response.content_length().is_some_and(|n| n != offer.bytes)
    {
        return Err(INVALID.into());
    }
    let mut file = tempfile::tempfile_in(root).map_err(|_| STORAGE)?;
    let pin = FilePin {
        bytes: offer.bytes,
        sha256: offer.sha256.clone(),
    };
    archive::copy_verified(
        response,
        &mut file,
        &pin,
        &CANCEL,
        super::progress(app, "tensorrt", offer.bytes),
        "network",
    )?;
    file.rewind().map_err(|_| STORAGE)?;
    let dir = tempfile::Builder::new()
        .prefix("trt-")
        .rand_bytes(16)
        .tempdir_in(root)
        .map_err(|_| STORAGE)?;
    wheel::extract(
        file,
        dir.path(),
        &format!("{}.dist-info/", offer.base()),
        &CANCEL,
    )?;
    let _guards = verify(dir.path(), &offer, &CANCEL)?;
    let folder = dir
        .path()
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or(STORAGE)?
        .to_owned();
    let version = offer.version.clone();
    let state = cleanup::State::upgrade(root, Installed { offer, folder });
    archive::checkpoint(&CANCEL)?;
    state.save(root)?;
    let _ = dir.keep();
    let _ = PENDING.set(version);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_stable_abi10_for_selected_cuda_and_windows() {
        let hash = "a".repeat(64);
        let index = [
            "10.16.1.12",
            "11.5.0.2",
            "10.16.1.101",
            "10.17.0.1rc1",
            "10.15.0.1",
        ]
        .map(|v| {
            format!(r#"<a href="tensorrt_cu13_libs-{v}-py3-none-win_amd64.whl#sha256={hash}">"#)
        })
        .join("");
        assert_eq!(latest(&index, 13).unwrap(), ("10.16.1.101".into(), hash));
        assert!(latest(&index, 12).is_err());
        for wrong in ["linux_x86_64", "win_arm64", "../win_amd64"] {
            assert!(latest(&index.replace("win_amd64", wrong), 13).is_err());
        }
        assert!(latest(&index.replace("sha256=", "sha256=x"), 13).is_err());
    }
    #[test]
    #[ignore = "NVIDIA index, HEAD and first 64 KiB of each wheel"]
    fn live_tensorrt() {
        for variant in [Variant::Cuda12, Variant::Cuda13] {
            let offer = lookup(variant).unwrap();
            println!("{offer:?}");
            assert!(offer.valid());
            if let Some(expected) = offer.record_digest() {
                use sha2::{Digest, Sha256};
                let response = client(20)
                    .unwrap()
                    .get(offer.url())
                    .header("Range", "bytes=0-65535")
                    .send()
                    .unwrap();
                assert_eq!(response.status(), reqwest::StatusCode::PARTIAL_CONTENT);
                let mut data = Vec::new();
                response.take(65536).read_to_end(&mut data).unwrap();
                let dir = tempfile::tempdir().unwrap();
                let meta = format!("{}.dist-info/", offer.base());
                assert!(
                    wheel::extract(
                        std::io::Cursor::new(data),
                        dir.path(),
                        &meta,
                        &std::sync::atomic::AtomicBool::new(false)
                    )
                    .is_err()
                );
                let record = std::fs::read(dir.path().join("RECORD")).unwrap();
                assert_eq!(format!("{:x}", Sha256::digest(&record)), expected);
                let text = std::str::from_utf8(&record).unwrap();
                for name in wheel::REQUIRED {
                    assert!(text.contains(&format!("tensorrt_libs/{name},sha256=")));
                }
                assert!(dir.path().join("LICENSE.txt").is_file());
            }
        }
    }
}
