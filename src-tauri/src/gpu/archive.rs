//! Pinned tar offsets point to the uncompressed Microsoft archive data.
//! No archive-provided path, link, length or permission is used for extraction.
use super::{INVALID, Reply, STORAGE};
use crate::payload::{self, FilePin};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Seek, Write},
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

fn checkpoint(cancel: &AtomicBool) -> Reply<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    Ok(())
}

fn copy_verified(
    mut input: impl Read,
    mut output: impl Write,
    pin: &FilePin,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64),
    read_error: &str,
) -> Reply<()> {
    let bytes = pin.bytes;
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
    if format!("{:x}", hash.finalize()) != pin.sha256 {
        return Err(INVALID.into());
    }
    Ok(())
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
        root.join(self.archive.trim_end_matches(".tgz"))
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
            .find(|m| m.name.starts_with("libonnxruntime.so."))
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
        let mut reader = GzDecoder::new(&archive);
        let mut pos = 0;
        for member in &self.files {
            checkpoint(cancel)?;
            let output = File::create_new(stage.path().join(&member.name)).map_err(|_| STORAGE)?;
            let skip = member.offset.checked_sub(pos).ok_or(INVALID)?;
            std::io::copy(&mut (&mut reader).take(skip), &mut std::io::sink())
                .map_err(|_| INVALID)?;
            copy_verified(
                (&mut reader).take(member.pin.bytes),
                &output,
                &member.pin,
                cancel,
                |_| {},
                INVALID,
            )?;
            pos = member.offset + member.pin.bytes;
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
    fn only_linux_has_cuda_builds_and_the_previous_offline_cache() {
        for (key, suffix) in [
            (Variant::Legacy, "gpu-1.23.2"),
            (Variant::Cuda12, "gpu_cuda12-1.32.0"),
            (Variant::Cuda13, "gpu_cuda13-1.32.0"),
        ] {
            assert!(Package::get("windows", key).is_none());
            let pkg = Package::get("linux", key).expect("missing GPU build");
            let name = pkg.archive;
            assert!(name.contains(suffix));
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
        let pkg = Package::get("linux", Variant::Cuda12).unwrap();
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

    #[test]
    fn linux_archive_extracts_only_pinned_ranges_and_reuses_verified_cache() {
        use flate2::{Compression, write::GzEncoder};
        let pin = |data: &[u8]| FilePin {
            bytes: data.len() as u64,
            sha256: format!("{:x}", Sha256::digest(data)),
        };
        let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(b"skipORT---CUDA").unwrap();
        let archive = encoder.finish().unwrap();
        let package = Package {
            archive: "fixture.tgz".into(),
            pin: pin(&archive),
            files: vec![
                Member {
                    name: "libonnxruntime.so.1".into(),
                    offset: 4,
                    pin: pin(b"ORT"),
                },
                Member {
                    name: "libonnxruntime_providers_cuda.so".into(),
                    offset: 10,
                    pin: pin(b"CUDA"),
                },
            ],
        };
        let root = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        package
            .stage(root.path(), archive.as_slice(), &cancel, |_| {})
            .unwrap();
        let library = package.library(root.path()).unwrap();
        assert_eq!(fs::read(&library).unwrap(), b"ORT");
        package
            .install(root.path(), false, &cancel, |_| {
                panic!("unexpected download")
            })
            .unwrap();
        fs::write(library, b"bad").unwrap();
        assert!(package.library(root.path()).is_err());
    }

    #[test]
    #[ignore = "requires the two current Linux GPU archives in RESOGLIDE_GPU_ARCHIVES"]
    fn official_archives() {
        let Some(fixtures) = std::env::var_os("RESOGLIDE_GPU_ARCHIVES").map(PathBuf::from) else {
            return;
        };
        for variant in [Variant::Cuda12, Variant::Cuda13] {
            let pkg = Package::get("linux", variant).unwrap();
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
                Package::get("linux", Variant::Legacy)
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
