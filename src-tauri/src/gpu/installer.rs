//! Resolve official NVIDIA releases before explicit approval and verify before launch.
mod releases;
#[cfg(windows)]
pub(super) mod signature;
#[cfg(windows)]
use super::{CANCEL, progress};
use super::{Downloads, INVALID, Reply, STORAGE, Variant, archive};
#[cfg(windows)]
pub(super) use releases::latest;
use resoglide_core::still::CudaCheck;
#[cfg(windows)]
use std::time::Duration;
use std::{fs::File, path::Path, sync::atomic::AtomicBool};
#[cfg(windows)]
use tauri::AppHandle;

pub(super) struct Installer<'a> {
    pub(super) release: [u32; 3],
    part: &'static str,
    url: &'a str,
    bytes: u64,
    sha256: Option<&'static str>,
}

const TOOLKIT_12: Installer = Installer {
    release: [12, 9, 1],
    part: "toolkit",
    url: "https://developer.download.nvidia.com/compute/cuda/12.9.1/network_installers/cuda_12.9.1_windows_network.exe",
    bytes: 16_498_848,
    sha256: Some("de45c336ab4e9825018b546357dc9de5ded9f89c4f5200ef52b8eeac3b1b4072"),
};
pub(super) const LEGACY_CUDNN: Installer = Installer {
    release: [9, 10, 2],
    part: "cudnn",
    url: "https://developer.download.nvidia.com/compute/cudnn/9.10.2/local_installers/cudnn_9.10.2_windows.exe",
    bytes: 737_292_504,
    sha256: Some("5c2222e0618eb893c35e0eba5f23bfa7ce8aa1b497e55142452b9ca27b9b1536"),
};

const CUDNN: Installer = Installer {
    release: [9, 29, 0],
    part: "cudnn",
    url: "https://developer.download.nvidia.com/compute/cudnn/9.29.0/local_installers/cudnn_9.29.0_windows_x86_64.exe",
    bytes: 1_895_512_288,
    sha256: Some("8ada1f7bf72ed78fbccf996ba890f7820abe42e519e961ba93258ad88a4e2653"),
};

const TOOLKIT_13: Installer = Installer {
    release: [13, 5, 1],
    part: "toolkit",
    url: "https://developer.download.nvidia.com/compute/cuda/13.5.1/network_installers/cuda_13.5.1_windows_x86_64_network.exe",
    bytes: 9_292_688,
    sha256: Some("22b3c3bff2ae59fd4981651cff7f5c8afa001adb25f2ed53fbc212387f9f1020"),
};

impl Installer<'_> {
    #[cfg(test)]
    fn pin(&self) -> crate::payload::FilePin {
        crate::payload::FilePin {
            bytes: self.bytes,
            sha256: self.sha256.unwrap().into(),
        }
    }

    fn name(&self) -> &str {
        self.url.rsplit('/').next().unwrap()
    }

    fn stage(
        &self,
        root: &Path,
        source: impl std::io::Read,
        cancel: &AtomicBool,
        report: impl FnMut(u64),
        open: impl FnOnce(&Path) -> Reply<()>,
    ) -> Reply<()> {
        let dir = tempfile::tempdir_in(root).map_err(|_| STORAGE)?;
        let path = dir.path().join(self.name());

        let output = File::create_new(&path).map_err(|_| STORAGE)?;
        let digest = archive::copy_hashed(source, output, self.bytes, cancel, report, "network")?;
        if self.sha256.is_some_and(|expected| digest != expected) {
            return Err(INVALID.into());
        }
        let pin = crate::payload::FilePin {
            bytes: self.bytes,
            sha256: digest,
        };
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;
            // Preserve Internet-zone handling for the normal Windows open prompt.
            let mut zone = path.as_os_str().to_owned();
            zone.push(":Zone.Identifier");
            std::fs::write(
                zone,
                format!("[ZoneTransfer]\r\nZoneId=3\r\nHostUrl={}\r\n", self.url),
            )
            .map_err(|_| STORAGE)?;
            options.share_mode(FILE_SHARE_READ);
        }
        // Keep the verified file locked against writes and replacement through launch.
        let guard = options.open(&path).map_err(|_| STORAGE)?;
        if !path.symlink_metadata().is_ok_and(|m| m.is_file()) {
            return Err(INVALID.into());
        }
        archive::copy_verified(&guard, std::io::sink(), &pin, cancel, |_| {}, STORAGE)?;
        archive::checkpoint(cancel)?;
        open(&path)
    }
}

fn needs_install(issue: Option<String>) -> Reply<bool> {
    match issue {
        None => Ok(false),
        Some(code) if code.starts_with("cuda:missing:") => Ok(true),
        Some(code) => Err(code),
    }
}

pub(super) fn sizes(variant: Variant, host: CudaCheck) -> Reply<(u64, u64)> {
    let target = variant.target();
    if host.version.is_some_and(|v| !target.compatible_runtime(v)) {
        return Err(format!("cuda:version{}", target.number()));
    }
    if variant == Variant::Cuda13 && host.driver_incompatible {
        return Err("cuda:driver13".into());
    }
    if variant == Variant::Cuda13
        && let Some(ref error) = host.toolkit
        && error != "cuda:missing:cudart64_13.dll"
    {
        return Err(error.clone());
    }
    Ok((
        if needs_install(host.toolkit)? {
            if variant == Variant::Cuda13 {
                TOOLKIT_13.bytes
            } else {
                TOOLKIT_12.bytes
            }
        } else {
            0
        },
        if needs_install(host.cudnn)? {
            if host.legacy_cudnn {
                LEGACY_CUDNN.bytes
            } else {
                CUDNN.bytes
            }
        } else {
            0
        },
    ))
}

#[cfg(windows)]
fn missing(variant: Variant) -> Reply<(bool, bool)> {
    let [twelve, thirteen] = resoglide_core::still::inspect_cuda_dependencies()?;
    let host = if variant == Variant::Cuda13 {
        thirteen
    } else {
        twelve
    };
    let (toolkit, cudnn) = sizes(variant, host)?;
    Ok((toolkit > 0, cudnn > 0))
}

fn approved(
    base: &Installer,
    release: Option<[u32; 3]>,
    bytes: u64,
    run: &mut impl FnMut(&Installer) -> Reply<()>,
) -> Reply<()> {
    let release = release.ok_or("cuda:rescan")?;
    if bytes == 0 || release[0] != base.release[0] || release < base.release {
        return Err("cuda:rescan".into());
    }
    if release == base.release {
        if bytes != base.bytes {
            return Err("cuda:rescan".into());
        }
        return run(base);
    }
    let url = releases::url(base.part, release);
    run(&Installer {
        release,
        part: base.part,
        url: &url,
        bytes,
        sha256: None,
    })
}

// Never expand the approved download list if the machine changes during setup.
fn prepare(
    plan: &Downloads,
    mut scan: impl FnMut() -> Reply<(bool, bool)>,
    mut run: impl FnMut(&Installer) -> Reply<()>,
) -> Reply<()> {
    let (mut toolkit, mut cudnn) = scan()?;
    if toolkit {
        let base = if plan.variant == Variant::Cuda13 {
            &TOOLKIT_13
        } else {
            &TOOLKIT_12
        };
        approved(base, plan.toolkit_release, plan.toolkit, &mut run)?;
        (toolkit, cudnn) = scan()?;
        if toolkit {
            return Err("cuda:toolkit".into());
        }
    }
    if cudnn {
        let base = if plan.variant != Variant::Cuda13
            && plan.cudnn_release == Some(LEGACY_CUDNN.release)
        {
            &LEGACY_CUDNN
        } else {
            &CUDNN
        };
        approved(base, plan.cudnn_release, plan.cudnn, &mut run)?;
        if scan()? != (false, false) {
            return Err("cuda:cudnn".into());
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(super) fn install(app: &AppHandle, root: &Path, plan: &Downloads) -> Reply<()> {
    prepare(
        plan,
        || missing(plan.variant),
        |item| {
            archive::checkpoint(&CANCEL)?;
            let report = progress(app, item.part, item.bytes);
            let response = reqwest::blocking::Client::builder()
                .https_only(true)
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(12))
                .timeout(Duration::from_secs(3600))
                .build()
                .and_then(|client| client.get(item.url).send())
                .and_then(|r| r.error_for_status())
                .map_err(|_| "network")?;
            if response.status() != reqwest::StatusCode::OK
                || response.content_length().is_some_and(|n| n != item.bytes)
            {
                return Err(INVALID.into());
            }
            item.stage(root, response, &CANCEL, report, |path| {
                if !signature::nvidia(path) {
                    return Err("cuda:signature".into());
                }
                archive::checkpoint(&CANCEL)?;
                super::stage(app, item.part, "install", 0, 0);
                launch(path)
            })?;
            super::stage(app, item.part, "check", 0, 0);
            archive::checkpoint(&CANCEL)
        },
    )
}

#[cfg(windows)]
fn launch(path: &Path) -> Reply<()> {
    use std::os::windows::{
        ffi::OsStrExt,
        io::{FromRawHandle, OwnedHandle},
    };
    use windows_sys::Win32::{
        Foundation::{ERROR_CANCELLED, WAIT_OBJECT_0},
        System::Com::{
            COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
        },
        System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject},
        UI::{
            Shell::{
                SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW,
            },
            WindowsAndMessaging::SW_SHOWNORMAL,
        },
    };
    let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
    let file = wide(path);
    let dir = wide(path.parent().ok_or(STORAGE)?);
    let mut info = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOASYNC | SEE_MASK_NOCLOSEPROCESS,
        lpVerb: windows_sys::w!("open"),
        lpFile: file.as_ptr(),
        lpDirectory: dir.as_ptr(),
        nShow: SW_SHOWNORMAL,
        ..Default::default()
    };
    // SAFETY: Both terminated paths outlive the call. Use the normal open
    // verb with no arguments so Windows handles any elevation consent.
    let code = unsafe {
        let com = CoInitializeEx(
            std::ptr::null(),
            (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
        );
        let ok = ShellExecuteExW(&mut info);
        let error = std::io::Error::last_os_error();
        if com >= 0 {
            CoUninitialize();
        }
        if ok == 0 || info.hProcess.is_null() {
            return Err(
                if ok == 0 && error.raw_os_error() == Some(ERROR_CANCELLED as i32) {
                    "cancelled"
                } else {
                    "cuda:launch"
                }
                .into(),
            );
        }
        // SEE_MASK_NOCLOSEPROCESS transfers ownership of the process handle.
        let _child = OwnedHandle::from_raw_handle(info.hProcess);
        let mut code = 0;
        if WaitForSingleObject(info.hProcess, INFINITE) != WAIT_OBJECT_0
            || GetExitCodeProcess(info.hProcess, &mut code) == 0
        {
            return Err("cuda:launch".into());
        }
        code
    };
    match code {
        0 => Ok(()),
        1641 | 3010 => Err("cuda:reboot".into()),
        1602 | 1223 => Err("cancelled".into()),
        _ => Err("cuda:installer".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires official Windows setup files in RESOGLIDE_NVIDIA_INSTALLERS"]
    fn official_installers() {
        let Some(root) =
            std::env::var_os("RESOGLIDE_NVIDIA_INSTALLERS").map(std::path::PathBuf::from)
        else {
            return;
        };
        for item in [TOOLKIT_12, TOOLKIT_13, LEGACY_CUDNN] {
            assert!(crate::payload::verify(&root.join(item.name()), &item.pin()));
        }
    }

    #[test]
    #[ignore = "requires the CUDA 13 cuDNN installer in RESOGLIDE_NVIDIA_INSTALLERS"]
    fn official_cuda13_installer() {
        let Some(root) =
            std::env::var_os("RESOGLIDE_NVIDIA_INSTALLERS").map(std::path::PathBuf::from)
        else {
            return;
        };
        assert!(crate::payload::verify(
            &root.join(CUDNN.name()),
            &CUDNN.pin()
        ));
    }

    #[test]
    fn cuda13_uses_matching_cudnn_and_never_chains_the_cuda12_installer() {
        let mut plan = Downloads {
            cuda_version: None,
            toolkit_release: Some(TOOLKIT_12.release),
            cudnn_release: Some(CUDNN.release),
            variant: Variant::Cuda13,
            toolkit: 0,
            cudnn: 1895512288,
            runtime: 0,
        };
        let mut scans = [(false, true), (false, false)].into_iter();
        let mut installed = vec![];
        prepare(
            &plan,
            || Ok(scans.next().unwrap()),
            |item| {
                installed.push(item.name().to_owned());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(installed, ["cudnn_9.29.0_windows_x86_64.exe"]);
        plan.toolkit = TOOLKIT_12.bytes;
        assert_eq!(
            prepare(&plan, || Ok((true, false)), |_| panic!()).unwrap_err(),
            "cuda:rescan"
        );
        plan.cudnn = LEGACY_CUDNN.bytes;
        assert_eq!(
            prepare(&plan, || Ok((false, true)), |_| panic!()).unwrap_err(),
            "cuda:rescan"
        );
    }

    #[test]
    fn only_verified_downloads_reach_launch_and_staging_is_temporary() {
        let item = Installer {
            release: [1, 0, 0],
            part: "toolkit",
            url: "https://example.com/setup.exe",
            bytes: 3,
            sha256: Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        };
        let root = tempfile::tempdir().unwrap();
        for (data, cancel, expected) in [
            ("abc", false, None),
            ("abc", true, Some("cancelled")),
            ("abd", false, Some(INVALID)),
            ("ab", false, Some(INVALID)),
        ] {
            let mut opened = false;
            let cancelled = std::sync::atomic::AtomicBool::new(false);
            let result = item.stage(
                root.path(),
                data.as_bytes(),
                &cancelled,
                |_| cancelled.store(cancel, std::sync::atomic::Ordering::Relaxed),
                |path| {
                    opened = true;
                    assert_eq!(std::fs::read(path).unwrap(), b"abc");
                    #[cfg(windows)]
                    assert!(
                        std::fs::read_to_string(format!("{}:Zone.Identifier", path.display()))
                            .unwrap()
                            .contains("ZoneId=3")
                    );
                    Ok(())
                },
            );
            assert_eq!(result.err().as_deref(), expected);
            assert_eq!(opened, expected.is_none());
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn current_and_future_releases_require_exact_approval() {
        let plan = Downloads {
            variant: Variant::Cuda13,
            cuda_version: None,
            toolkit: TOOLKIT_13.bytes,
            toolkit_release: Some(TOOLKIT_13.release),
            cudnn: CUDNN.bytes,
            cudnn_release: Some(CUDNN.release),
            runtime: 0,
        };
        let next = Downloads {
            toolkit_release: Some([13, 6, 0]),
            cudnn_release: Some([9, 30, 0]),
            ..plan
        };
        assert!(!plan.allows(&Downloads {
            cudnn_release: next.cudnn_release,
            ..plan
        }));
        assert!(!plan.allows(&Downloads {
            toolkit_release: next.toolkit_release,
            ..plan
        }));
        for approved in [plan, next] {
            let mut scans = [(true, true), (false, true), (false, false)].into_iter();
            let mut names = vec![];
            prepare(
                &approved,
                || Ok(scans.next().unwrap()),
                |item| {
                    names.push(item.name().to_owned());
                    assert_eq!(
                        item.sha256.is_some(),
                        approved.toolkit_release == plan.toolkit_release
                    );
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(
                names,
                if approved.toolkit_release == plan.toolkit_release {
                    [TOOLKIT_13.name(), CUDNN.name()]
                } else {
                    [
                        "cuda_13.6.0_windows_x86_64_network.exe",
                        "cudnn_9.30.0_windows_x86_64.exe",
                    ]
                }
            );
        }
    }

    #[test]
    fn both_cache_states_require_the_same_vendor_checks() {
        for runtime in [0, 326087140] {
            let plan = Downloads {
                cuda_version: None,
                toolkit_release: Some(TOOLKIT_12.release),
                cudnn_release: Some(LEGACY_CUDNN.release),
                variant: Variant::Cuda12,
                toolkit: TOOLKIT_12.bytes,
                cudnn: LEGACY_CUDNN.bytes,
                runtime,
            };
            let mut scans = [(true, true), (false, true), (false, false)].into_iter();
            let mut ran = Vec::new();
            prepare(
                &plan,
                || Ok(scans.next().unwrap()),
                |installer| {
                    ran.push(installer.part);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(ran, ["toolkit", "cudnn"]);
            assert!(scans.next().is_none());
        }
    }

    #[test]
    fn skips_installed_or_newly_working_components() {
        let plan = Downloads {
            cuda_version: None,
            toolkit_release: Some(TOOLKIT_12.release),
            cudnn_release: Some(LEGACY_CUDNN.release),
            variant: Variant::Cuda12,
            toolkit: TOOLKIT_12.bytes,
            cudnn: LEGACY_CUDNN.bytes,
            runtime: 0,
        };
        for (missing, expected) in [
            ((false, false), vec![]),
            ((false, true), vec!["cudnn"]),
            ((true, true), vec!["toolkit"]),
        ] {
            let mut scans = [missing, (false, false)].into_iter();
            let mut ran = Vec::new();
            prepare(
                &plan,
                || Ok(scans.next().unwrap()),
                |installer| {
                    ran.push(installer.part);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(ran, expected);
        }
    }

    #[test]
    fn recheck_blocks_a_modern_package_on_an_older_cuda12_toolkit() {
        let older = || CudaCheck {
            version: Some(12060),
            legacy_cudnn: true,
            cudnn: Some("cuda:missing:cudnn64_9.dll".into()),
            ..CudaCheck::default()
        };
        assert_eq!(
            sizes(Variant::Cuda12, older()).unwrap_err(),
            "cuda:version12"
        );
        assert_eq!(
            sizes(Variant::Legacy, older()).unwrap(),
            (0, LEGACY_CUDNN.bytes)
        );
    }

    #[test]
    fn an_unloadable_dll_needs_repair_instead_of_another_download() {
        assert!(!needs_install(None).unwrap());
        assert!(needs_install(Some("cuda:missing:cudart64_12.dll".into())).unwrap());
        for error in [
            "cuda:load:cublas64_12.dll",
            "cuda:load:cudnn64_9.dll",
            "cuda:driver",
        ] {
            assert_eq!(needs_install(Some(error.into())).unwrap_err(), error);
        }
    }

    #[test]
    fn failure_never_chains_into_another_installer() {
        let mut plan = Downloads {
            cuda_version: None,
            toolkit_release: Some(TOOLKIT_12.release),
            cudnn_release: Some(LEGACY_CUDNN.release),
            variant: Variant::Cuda12,
            toolkit: TOOLKIT_12.bytes,
            cudnn: 0,
            runtime: 0,
        };
        assert_eq!(
            prepare(&plan, || Err("cuda:driver".into()), |_| panic!()).unwrap_err(),
            "cuda:driver"
        );
        assert_eq!(
            prepare(&plan, || Ok((false, true)), |_| panic!()).unwrap_err(),
            "cuda:rescan"
        );
        plan.cudnn = LEGACY_CUDNN.bytes;
        for problem in [Some("cancelled"), Some(INVALID), None] {
            let mut launches = 0;
            let result = prepare(
                &plan,
                || Ok((true, true)),
                |_| {
                    launches += 1;
                    problem.map_or(Ok(()), |err| Err(err.into()))
                },
            );
            assert_eq!(launches, 1);
            assert_eq!(result.unwrap_err(), problem.unwrap_or("cuda:toolkit"));
        }
    }
}
