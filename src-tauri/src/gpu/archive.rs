//! The immutable Microsoft archives have a compiled extraction index. ZIP
//! offsets point to raw DEFLATE streams, tar offsets to uncompressed file data.
//! No archive-provided path, link, length or permission is used for extraction.
use super::{INVALID, Reply, STORAGE};
use crate::payload::{self, FilePin};
use flate2::read::{DeflateDecoder, GzDecoder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tempfile::tempdir_in;

pub(super) const CURRENT_VERSION: &str = "1.32.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Variant {
    // The original "cuda" selection and directory are still usable offline.
    #[serde(rename = "cuda")]
    Legacy,
    Cuda12,
    Cuda13,
}

#[derive(Deserialize)]
struct Member {
    name: String,
    offset: u64,
    #[serde(flatten)]
    pin: FilePin,
}

#[derive(Deserialize)]
pub(super) struct Package {
    archive: String,
    #[serde(flatten)]
    pin: FilePin,
    files: Vec<Member>,
}

pub(super) fn checkpoint(cancel: &AtomicBool) -> Reply<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    Ok(())
}

pub(super) fn copy_verified(
    mut input: impl Read,
    mut output: impl Write,
    pin: &FilePin,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64),
    read_error: &str,
) -> Reply<()> {
    let digest = copy_hashed(
        &mut input,
        &mut output,
        pin.bytes,
        cancel,
        &mut progress,
        read_error,
    )?;
    if digest != pin.sha256 {
        return Err(INVALID.into());
    }
    Ok(())
}

pub(super) fn copy_hashed(
    mut input: impl Read,
    mut output: impl Write,
    bytes: u64,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64),
    read_error: &str,
) -> Reply<String> {
    let mut hash = Sha256::new();
    let mut total = 0;
    let mut buffer = [0; 65536];
    loop {
        checkpoint(cancel)?;
        let count = input.read(&mut buffer).map_err(|_| read_error)?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > bytes {
            return Err(INVALID.into());
        }
        hash.update(&buffer[..count]);
        output.write_all(&buffer[..count]).map_err(|_| STORAGE)?;
        progress(total);
    }
    if total != bytes {
        return Err(INVALID.into());
    }
    Ok(format!("{:x}", hash.finalize()))
}

impl Package {
    pub fn get(os: &str, variant: Variant) -> Option<Self> {
        let mut pins: HashMap<String, HashMap<Variant, Self>> =
            serde_json::from_str(include_str!("../../gpu.json")).expect("compiled GPU pins");
        pins.get_mut(os)?.remove(&variant)
    }

    pub fn bytes(&self) -> u64 {
        self.pin.bytes
    }

    pub fn directory(&self, root: &Path) -> PathBuf {
        root.join(
            self.archive
                .trim_end_matches(".zip")
                .trim_end_matches(".tgz"),
        )
    }

    pub fn verify(&self, root: &Path) -> Reply<PathBuf> {
        let dir = self.directory(root);
        if dir.is_symlink()
            || fs::read_dir(&dir).map_or(true, |entries| entries.count() != self.files.len())
            || !self
                .files
                .iter()
                .all(|m| payload::verify(&dir.join(&m.name), &m.pin))
        {
            return Err(INVALID.into());
        }
        Ok(dir)
    }

    pub fn library(&self, root: &Path) -> Reply<PathBuf> {
        let dir = self.verify(root)?;
        let entry = self
            .files
            .iter()
            .find(|m| m.name == "onnxruntime.dll" || m.name.starts_with("libonnxruntime.so."))
            .ok_or(INVALID)?;
        Ok(dir.join(&entry.name))
    }

    pub fn install(
        &self,
        root: &Path,
        download: bool,
        cancel: &AtomicBool,
        progress: impl FnMut(u64),
    ) -> Reply<()> {
        if self.verify(root).is_ok() {
            return checkpoint(cancel);
        }
        if !download || !self.archive.contains(CURRENT_VERSION) {
            return Err(INVALID.into());
        }
        checkpoint(cancel)?;
        let url = format!(
            "https://github.com/microsoft/onnxruntime/releases/download/v{CURRENT_VERSION}/{}",
            self.archive
        );
        let response = reqwest::blocking::Client::builder()
            .https_only(true)
            .connect_timeout(Duration::from_secs(12))
            .timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::custom(|attempt| {
                let url = attempt.url();
                if attempt.previous().len() <= 3
                    && url.scheme() == "https"
                    && matches!(
                        url.host_str(),
                        Some(
                            "github.com"
                                | "release-assets.githubusercontent.com"
                                | "objects.githubusercontent.com"
                        )
                    )
                {
                    attempt.follow()
                } else {
                    attempt.error("Unexpected redirect")
                }
            }))
            .build()
            .and_then(|c| c.get(url).send())
            .and_then(|r| r.error_for_status())
            .map_err(|_| "network")?;
        if response.content_length().is_some_and(|n| n != self.bytes()) {
            return Err(INVALID.into());
        }
        self.stage(root, response, cancel, progress)
    }

    fn stage(
        &self,
        root: &Path,
        source: impl Read,
        cancel: &AtomicBool,
        progress: impl FnMut(u64),
    ) -> Reply<()> {
        let mut archive = tempfile::tempfile_in(root).map_err(|_| STORAGE)?;
        copy_verified(source, &mut archive, &self.pin, cancel, progress, "network")?;
        archive.rewind().map_err(|_| STORAGE)?;
        let stage = tempdir_in(root).map_err(|_| STORAGE)?;
        let mut gzip = self
            .archive
            .ends_with(".tgz")
            .then(|| GzDecoder::new(&archive));
        let mut pos = 0;
        for member in &self.files {
            checkpoint(cancel)?;
            let output = File::create_new(stage.path().join(&member.name)).map_err(|_| STORAGE)?;
            if let Some(reader) = &mut gzip {
                let skip = member.offset.checked_sub(pos).ok_or(INVALID)?;
                std::io::copy(&mut reader.take(skip), &mut std::io::sink()).map_err(|_| INVALID)?;
                copy_verified(
                    reader.take(member.pin.bytes),
                    &output,
                    &member.pin,
                    cancel,
                    |_| {},
                    INVALID,
                )?;
                pos = member.offset + member.pin.bytes;
            } else {
                let mut file = &archive;
                file.seek(SeekFrom::Start(member.offset))
                    .map_err(|_| INVALID)?;
                copy_verified(
                    DeflateDecoder::new(file),
                    &output,
                    &member.pin,
                    cancel,
                    |_| {},
                    INVALID,
                )?;
            }
            output.sync_all().map_err(|_| STORAGE)?;
        }
        checkpoint(cancel)?;
        let dest = self.directory(root);
        if dest.is_symlink() {
            return Err(INVALID.into());
        }
        if dest.exists() {
            // Preserve an invalid installation without deleting unfamiliar files.
            let backup = tempdir_in(root).map_err(|_| STORAGE)?;
            fs::rename(&dest, backup.path().join("invalid")).map_err(|_| STORAGE)?;
            let _ = backup.keep();
        }
        fs::rename(stage.path(), dest).map_err(|_| STORAGE)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_platform_has_separate_cuda_builds_and_the_previous_offline_cache() {
        for os in ["windows", "linux"] {
            for (key, suffix) in [
                (Variant::Legacy, "gpu-1.23.2"),
                (Variant::Cuda12, "gpu_cuda12-1.32.0"),
                (Variant::Cuda13, "gpu_cuda13-1.32.0"),
            ] {
                let pkg = Package::get(os, key).expect("missing GPU build");
                let name = pkg.archive;
                assert!(name.contains(suffix));
            }
        }
    }

    #[test]
    fn reject_truncation_overflow_corruption_and_cancel() {
        let pin = FilePin {
            bytes: 3,
            sha256: format!("{:x}", Sha256::digest(b"abc")),
        };
        for (data, cancel, expected) in [
            ("ab", false, Some(INVALID)),
            ("abd", false, Some(INVALID)),
            ("abcd", false, Some(INVALID)),
            ("abc", true, Some("cancelled")),
            ("abc", false, None),
        ] {
            let mut output = vec![];
            let result = copy_verified(
                data.as_bytes(),
                &mut output,
                &pin,
                &AtomicBool::new(cancel),
                |_| {},
                "network",
            );
            assert_eq!(result.err().as_deref(), expected);
            assert!(output.len() <= 3);
        }
        assert!(Package::get("macos", Variant::Cuda12).is_none());
        let root = tempfile::tempdir().unwrap();
        for os in ["windows", "linux"] {
            let pkg = Package::get(os, Variant::Cuda12).unwrap();
            let cancelled = AtomicBool::new(false);
            assert_eq!(
                pkg.install(root.path(), false, &cancelled, |_| {})
                    .unwrap_err(),
                INVALID
            );
            assert_eq!(
                pkg.stage(root.path(), b"truncated".as_slice(), &cancelled, |_| {})
                    .unwrap_err(),
                INVALID
            );
            assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
        }
    }

    #[test]
    #[ignore = "requires the four current official GPU archives in RESOGLIDE_GPU_ARCHIVES"]
    fn official_archives() {
        let Some(fixtures) = std::env::var_os("RESOGLIDE_GPU_ARCHIVES").map(PathBuf::from) else {
            return;
        };
        for os in ["linux", "windows"] {
            for variant in [Variant::Cuda12, Variant::Cuda13] {
                let pkg = Package::get(os, variant).unwrap();
                let root = tempfile::tempdir().unwrap();
                let mut n = 0;
                pkg.stage(
                    root.path(),
                    File::open(fixtures.join(&pkg.archive)).unwrap(),
                    &AtomicBool::new(false),
                    |v| n = v,
                )
                .unwrap();
                assert_eq!(n, pkg.bytes());
                let dir = pkg.verify(root.path()).unwrap();
                pkg.install(root.path(), true, &AtomicBool::new(false), |_| {
                    panic!("cache hit must not download")
                })
                .unwrap();
                assert!(
                    Package::get(os, Variant::Legacy)
                        .unwrap()
                        .verify(root.path())
                        .is_err()
                );
                fs::write(dir.join("extra"), b"x").unwrap();
                assert!(pkg.verify(root.path()).is_err());
                fs::remove_file(dir.join("extra")).unwrap();
                fs::write(dir.join(&pkg.files[0].name), b"x").unwrap();
                assert!(pkg.verify(root.path()).is_err());
            }
        }
    }
}
