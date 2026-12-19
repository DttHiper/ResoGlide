//! Compiled pins are the trust anchor. Never load a manifest from the payload.

use resoglide_core::video::{
    DiscoveryConfig, FfmpegRuntime, RuntimeLicense,
    checkpoint::sha256_file_streaming_uninterruptible, discover_runtime,
};
use serde::Deserialize;
use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
pub(crate) struct FilePin {
    pub bytes: u64,
    pub sha256: String,
}
#[derive(Deserialize)]
struct Library {
    name: String,
    #[serde(flatten)]
    pin: FilePin,
}
#[derive(Deserialize)]
struct Pair {
    version: String,
    ffmpeg: FilePin,
    ffprobe: FilePin,
}
#[derive(Deserialize)]
struct Payload {
    library: Library,
    #[serde(default)]
    companions: Vec<Library>,
    #[serde(rename = "hostLibrary")]
    host_library: Option<Library>,
    #[cfg(not(feature = "private-media"))]
    media: Option<Pair>,
}
fn native() -> Result<Payload, String> {
    let mut payload =
        serde_json::from_str::<HashMap<String, Payload>>(include_str!("../payload.json"))
            .expect("compiled payload pins")
            .remove(env!("RESOGLIDE_TARGET"))
            .ok_or_else(|| format!("runtime_load:{}", env!("RESOGLIDE_TARGET")))?;
    if cfg!(feature = "host-runtime")
        && let Some(host) = payload.host_library.take()
    {
        payload.library = host;
        payload.companions.clear();
    }
    Ok(payload)
}

pub(crate) fn verify(path: &Path, pin: &FilePin) -> bool {
    path.is_absolute()
        && fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() == pin.bytes)
        && sha256_file_streaming_uninterruptible(path)
            .is_ok_and(|(hash, size)| size == pin.bytes && hash == pin.sha256)
}

pub fn runtime(resources: &Path) -> Result<PathBuf, String> {
    let Payload {
        library: lib,
        companions,
        ..
    } = native()?;
    let root = resources.join("inference");
    let dir = root.join("lib");
    let path = dir.join(lib.name);
    if !path.exists() {
        return Err(format!("runtime_repair:{}", path.display()));
    }
    if resources.is_symlink()
        || root.is_symlink()
        || dir.is_symlink()
        || !verify(&path, &lib.pin)
        || companions
            .iter()
            .any(|item| !verify(&dir.join(&item.name), &item.pin))
        || fs::read_dir(&dir).map_or(true, |entries| entries.count() != 1 + companions.len())
    {
        return Err(format!("runtime_invalid:{}", path.display()));
    }
    Ok(path)
}

// Only the pinned library enters an isolated application directory. Never
// load from a user-selected folder or search it for adjacent providers.
#[cfg(any(feature = "host-runtime", all(test, feature = "packaged")))]
pub fn import_runtime(base: &Path, source: &Path) -> Result<(), String> {
    use std::io::{Read, Write};
    let lib = native()?.library;
    let bad = "runtime_invalid:";
    let root = base.join("verified-runtime");
    let inference = root.join("inference");
    let dir = inference.join("lib");
    if !verify(source, &lib.pin)
        || [base, &root, &inference, &dir]
            .iter()
            .any(|p| p.is_symlink())
    {
        return Err(bad.into());
    }
    fs::create_dir_all(&dir).map_err(|_| bad)?;
    if runtime(&root).is_ok() {
        return Ok(());
    }
    if fs::read_dir(&dir).map_err(|_| bad)?.next().is_some() {
        return Err(bad.into());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(&dir).map_err(|_| bad)?;
    let mut input = fs::File::open(source)
        .map_err(|_| bad)?
        .take(lib.pin.bytes + 1);
    std::io::copy(&mut input, &mut tmp).map_err(|_| bad)?;
    tmp.flush().map_err(|_| bad)?;
    tmp.as_file().sync_all().map_err(|_| bad)?;
    if !verify(tmp.path(), &lib.pin) {
        return Err(bad.into());
    }
    tmp.persist_noclobber(dir.join(lib.name)).map_err(|_| bad)?;
    runtime(&root).map(|_| ())
}

fn sidecars(dir: &Path, pair: &Pair) -> Result<DiscoveryConfig, String> {
    if dir.is_symlink() {
        return Err(format!("ffmpeg_repair:{}", dir.display()));
    }
    for (tool, pin) in [("ffmpeg", &pair.ffmpeg), ("ffprobe", &pair.ffprobe)] {
        let path = dir.join(format!("{tool}{}", env::consts::EXE_SUFFIX));
        if !verify(&path, pin) {
            return Err(format!("ffmpeg_repair:{}", path.display()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if !fs::metadata(&path).is_ok_and(|m| m.permissions().mode() & 0o111 != 0) {
                return Err(format!("ffmpeg_repair:{}", path.display()));
            }
        }
    }
    Ok(DiscoveryConfig {
        ffmpeg_override: None,
        ffprobe_override: None,
        bundled_roots: vec![dir.to_owned()],
        search_system_paths: false,
        ..Default::default()
    })
}

#[cfg(feature = "private-media")]
pub fn private_config(resources: &Path) -> Result<(DiscoveryConfig, String), String> {
    #[derive(Deserialize)]
    struct Profile {
        version: String,
        files: HashMap<String, FilePin>,
    }
    let dir = resources.join("media");
    let repair = || format!("ffmpeg_repair:{}", dir.display());
    let mut pins =
        serde_json::from_str::<HashMap<String, Profile>>(include_str!("../private-media.json"))
            .expect("compiled private media pins")
            .remove(env!("RESOGLIDE_TARGET"))
            .ok_or_else(repair)?;
    if resources.is_symlink()
        || dir.is_symlink()
        || fs::read_dir(&dir).map_err(|_| repair())?.count() != pins.files.len()
    {
        return Err(repair());
    }
    let mut tool = |name: &str| {
        pins.files
            .remove(&format!("{name}{}", env::consts::EXE_SUFFIX))
            .ok_or_else(repair)
    };
    let pair = Pair {
        version: pins.version,
        ffmpeg: tool("ffmpeg")?,
        ffprobe: tool("ffprobe")?,
    };
    for (name, pin) in pins.files {
        if !verify(&dir.join(name), &pin) {
            return Err(repair());
        }
    }
    Ok((sidecars(&dir, &pair)?, pair.version))
}

#[cfg(feature = "private-media")]
fn private_video(resources: &Path) -> Result<FfmpegRuntime, String> {
    let (config, version) = private_config(resources)?;
    let rt = discover_runtime(&config).map_err(|e| format!("ffmpeg_repair:{e}"))?;
    let caps = &rt.capabilities;
    if rt.license != RuntimeLicense::Gpl3OrLater
        || !caps.can_encode_video("libx264")
        || (cfg!(target_os = "macos")
            && (!caps.can_encode_video("h264_videotoolbox")
                || !caps.hwaccels.contains("videotoolbox")))
    {
        return Err(format!("ffmpeg_repair:{}", resources.display()));
    }
    check_common(rt, &version, resources)
}

#[cfg(feature = "private-media")]
fn resolve_video(app: &tauri::AppHandle) -> Result<FfmpegRuntime, String> {
    use tauri::Manager;
    private_video(
        &app.path()
            .resource_dir()
            .map_err(|e| format!("ffmpeg_repair:{e}"))?,
    )
}

#[cfg(not(feature = "private-media"))]
fn resolve_video(app: &tauri::AppHandle) -> Result<FfmpegRuntime, String> {
    let Some(pair) = native()?.media else {
        return crate::setup::external(app);
    };
    let exe = env::current_exe().map_err(|e| format!("ffmpeg_repair:{e}"))?;
    let dir = exe.parent().ok_or("ffmpeg_repair:")?;
    let config = sidecars(dir, &pair)?;
    let rt = discover_runtime(&config).map_err(|e| format!("ffmpeg_repair:{e}"))?;
    if !matches!(
        rt.license,
        RuntimeLicense::Lgpl21OrLater | RuntimeLicense::Lgpl3OrLater
    ) || !rt.capabilities.can_encode_video("libopenh264")
    {
        return Err(format!("ffmpeg_repair:{}", dir.display()));
    }
    check_common(rt, &pair.version, dir)
}

fn check_common(rt: FfmpegRuntime, version: &str, dir: &Path) -> Result<FfmpegRuntime, String> {
    let caps = &rt.capabilities;
    if rt.ffmpeg_version.raw != version
        || rt.ffprobe_version.raw != version
        || !caps.supports_nut_transport()
        || resoglide_core::video::Container::OUTPUTS
            .into_iter()
            .any(|c| !caps.supports_demuxer(c) || !caps.supports_muxer(c))
        || [
            "rawvideo", "ffv1", "h264", "hevc", "vp8", "vp9", "av1", "mpeg4", "prores",
        ]
        .iter()
        .any(|name| !caps.can_decode_video(name))
        || ["rawvideo", "ffv1", "libvpx-vp9", "mpeg4"]
            .iter()
            .any(|name| !caps.can_encode_video(name))
        || ["aac", "libopus", "alac", "pcm_s16le", "pcm_s24le"]
            .iter()
            .any(|name| !caps.can_encode_audio_stable(name))
    {
        return Err(format!("ffmpeg_repair:{}", dir.display()));
    }
    Ok(rt)
}

pub fn allows_selection() -> bool {
    #[cfg(feature = "private-media")]
    {
        false
    }
    #[cfg(not(feature = "private-media"))]
    {
        native().is_ok_and(|p| p.media.is_none())
    }
}

pub fn video(app: &tauri::AppHandle) -> Result<FfmpegRuntime, String> {
    let rt = resolve_video(app)?;
    resoglide_core::video::runtime::validate_desktop(&rt).map_err(|_| "ffmpeg:capabilities")?;
    Ok(rt)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_and_damaged_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(
            runtime(tmp.path())
                .unwrap_err()
                .starts_with("runtime_repair:")
        );
        let dir = tmp.path().join("inference/lib");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(native().unwrap().library.name), b"wrong").unwrap();
        assert!(
            runtime(tmp.path())
                .unwrap_err()
                .starts_with("runtime_invalid:")
        );
    }

    #[test]
    fn verified_pair_only() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("Örnek paket");
        fs::create_dir(&dir).unwrap();
        let pin = || FilePin {
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
        };
        let pair = Pair {
            version: "test".into(),
            ffmpeg: pin(),
            ffprobe: pin(),
        };
        for name in ["ffmpeg", "ffprobe"] {
            assert!(sidecars(&dir, &pair).is_err());
            let path = dir.join(format!("{name}{}", env::consts::EXE_SUFFIX));
            fs::write(&path, b"abc").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert!(sidecars(&dir, &pair).is_err());
                fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        #[cfg(unix)]
        {
            let link = tmp.path().join("alias");
            std::os::unix::fs::symlink(&dir, &link).unwrap();
            assert!(sidecars(&link, &pair).is_err());
        }
        let cfg = sidecars(&dir, &pair).unwrap();
        assert!(
            !cfg.search_system_paths
                && cfg.ffmpeg_override.is_none()
                && cfg.ffprobe_override.is_none()
        );
        assert_eq!(cfg.bundled_roots, std::slice::from_ref(&dir));
        fs::write(
            dir.join(format!("ffprobe{}", env::consts::EXE_SUFFIX)),
            b"abd",
        )
        .unwrap();
        assert!(sidecars(&dir, &pair).is_err());
    }

    #[test]
    fn missing_pinned_pair_never_uses_nested_tools() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("bin");
        fs::create_dir(&bin).unwrap();
        for tool in ["ffmpeg", "ffprobe"] {
            let path = bin.join(format!("{tool}{}", env::consts::EXE_SUFFIX));
            fs::write(&path, b"untrusted").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        let config = DiscoveryConfig {
            ffmpeg_override: None,
            ffprobe_override: None,
            bundled_roots: vec![tmp.path().to_owned()],
            search_system_paths: false,
            ..Default::default()
        };
        assert!(matches!(
            discover_runtime(&config),
            Err(resoglide_core::video::VideoError::RuntimeMissing(_))
        ));
    }

    #[cfg(feature = "private-media")]
    #[test]
    fn private_media_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("media");
        fs::create_dir(&dir).unwrap();
        for name in ["ffmpeg", "ffprobe"] {
            fs::write(dir.join(name), b"abc").unwrap();
        }
        assert!(
            private_video(tmp.path())
                .unwrap_err()
                .starts_with("ffmpeg_repair:")
        );
    }

    #[cfg(feature = "packaged")]
    #[test]
    #[ignore = "requires prepared native payload and target/native/model.onnx"]
    fn offline_resource() {
        use resoglide_core::{Picture, models, still};
        let _guard = crate::serial_test();
        resoglide_core::reset();
        let fixtures = env::var_os("RESOGLIDE_TEST_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
        let root = fixtures.join("payload").join(env!("RESOGLIDE_TARGET"));
        let tmp = tempfile::tempdir().unwrap();
        let resources = tmp.path().join("Kaynak dizini 日本語");
        fs::create_dir_all(resources.join("inference/lib")).unwrap();
        let name = Path::new("inference/lib").join(native().unwrap().library.name);
        fs::copy(root.join(&name), resources.join(&name)).unwrap();
        for item in native().unwrap().companions {
            let relative = Path::new("inference/lib").join(item.name);
            assert!(runtime(&resources).is_err());
            fs::copy(root.join(&relative), resources.join(&relative)).unwrap();
        }
        let path = runtime(&resources).unwrap();
        let local = tmp.path().join("user");
        if native().unwrap().companions.is_empty() {
            import_runtime(&local, &path).unwrap();
            let installed = runtime(&local.join("verified-runtime")).unwrap();
            assert_ne!(installed, path);
            import_runtime(&local, &path).unwrap();
        }
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(import_runtime(&tmp.path().join("bad"), &path).is_err());
        assert!(
            runtime(&resources)
                .unwrap_err()
                .starts_with("runtime_invalid:")
        );
        fs::copy(root.join(&name), &path).unwrap();
        let path = runtime(&resources).unwrap();
        // A test executable placed in a disposable copy of the app can exercise
        // Tauri's installed layout without adding diagnostic commands to the UI.
        #[cfg(target_os = "macos")]
        let path = if env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .ends_with("Contents/MacOS")
        {
            let info = tauri::utils::PackageInfo {
                name: "ResoGlide".into(),
                version: env!("CARGO_PKG_VERSION").parse().unwrap(),
                authors: "",
                description: "",
                crate_name: env!("CARGO_PKG_NAME"),
            };
            let installed =
                tauri::utils::platform::resource_dir(&info, &Default::default()).unwrap();
            println!("Installed resources: {}", installed.display());
            #[cfg(feature = "private-media")]
            {
                let rt = private_video(&installed).unwrap();
                assert_eq!(rt.ffmpeg_path, installed.join("media/ffmpeg"));
                assert_eq!(rt.ffprobe_path, installed.join("media/ffprobe"));
                println!(
                    "Verified {} at {}",
                    rt.ffmpeg_version,
                    rt.ffmpeg_path.display()
                );
            }
            runtime(&installed).unwrap()
        } else {
            path
        };
        let path = if cfg!(feature = "host-runtime") {
            runtime(&local.join("verified-runtime")).unwrap()
        } else {
            path
        };
        crate::assets::load_default(&path, None).unwrap();
        if cfg!(all(windows, not(feature = "host-runtime"))) {
            assert!(
                resoglide_core::provider::hardware_summary(None)
                    .available_providers
                    .iter()
                    .any(|p| p == "DirectML")
            );
        }
        let spec = &models::CATALOG[0];
        let dir = tmp.path().join("inference/models");
        let source = fs::File::open(fixtures.join("native/model.onnx")).unwrap();
        models::install(spec, &dir, source, |_| {}).unwrap();
        let input = Picture::new_rgb8(32, 24);
        for auto in [false, true] {
            let model = models::load(&dir.join(spec.file), Some(spec)).unwrap();
            let (out, provider) =
                still::enhance_verified(&input, model, 4, auto, |_, _, _| {}).unwrap();
            assert_eq!((out.width(), out.height()), (128, 96));
            println!("offline auto={auto}: {provider}");
        }
    }
}
