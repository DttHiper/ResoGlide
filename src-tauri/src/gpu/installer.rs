//! Only pinned interactive NVIDIA installers can be launched by GPU setup.
#[cfg(windows)]
use super::{CANCEL, progress};
use super::{Downloads, INVALID, Reply, STORAGE, Variant, archive};
use resoglide_core::still::CudaCheck;
#[cfg(windows)]
use std::time::Duration;
use std::{fs::File, path::Path, sync::atomic::AtomicBool};
#[cfg(windows)]
use tauri::AppHandle;

struct Installer {
    part: &'static str,
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const TOOLKIT: Installer = Installer {
    part: "toolkit",
    url: "https://developer.download.nvidia.com/compute/cuda/12.9.1/network_installers/cuda_12.9.1_windows_network.exe",
    bytes: 16_498_848,
    sha256: "de45c336ab4e9825018b546357dc9de5ded9f89c4f5200ef52b8eeac3b1b4072",
};
const CUDNN: Installer = Installer {
    part: "cudnn",
    url: "https://developer.download.nvidia.com/compute/cudnn/9.10.2/local_installers/cudnn_9.10.2_windows.exe",
    bytes: 737_292_504,
    sha256: "5c2222e0618eb893c35e0eba5f23bfa7ce8aa1b497e55142452b9ca27b9b1536",
};

const CUDNN_13: Installer = Installer {
    part: "cudnn",
    url: "https://developer.download.nvidia.com/compute/cudnn/9.29.0/local_installers/cudnn_9.29.0_windows_x86_64.exe",
    bytes: 1_895_512_288,
    sha256: "8ada1f7bf72ed78fbccf996ba890f7820abe42e519e961ba93258ad88a4e2653",
};

fn cudnn_installer(variant: Variant) -> &'static Installer {
    match variant {
        Variant::Cuda13 => &CUDNN_13,
        Variant::Legacy | Variant::Cuda12 => &CUDNN,
    }
}

impl Installer {
    fn pin(&self) -> crate::payload::FilePin {
        crate::payload::FilePin {
            bytes: self.bytes,
            sha256: self.sha256.into(),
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
        let pin = self.pin();
        let output = File::create_new(&path).map_err(|_| STORAGE)?;
        archive::copy_verified(source, output, &pin, cancel, report, "network")?;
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
    if variant == Variant::Cuda13
        && let Some(error) = host.toolkit
    {
        return Err(error);
    }
    Ok((
        if needs_install(host.toolkit)? {
            TOOLKIT.bytes
        } else {
            0
        },
        if needs_install(host.cudnn)? {
            cudnn_installer(variant).bytes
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

// Never expand the approved download list if the machine changes during setup.
fn prepare(
    plan: &Downloads,
    mut scan: impl FnMut() -> Reply<(bool, bool)>,
    mut run: impl FnMut(&Installer) -> Reply<()>,
) -> Reply<()> {
    let (mut toolkit, mut cudnn) = scan()?;
    if toolkit {
        if plan.variant == Variant::Cuda13 || plan.toolkit != TOOLKIT.bytes {
            return Err("cuda:rescan".into());
        }
        run(&TOOLKIT)?;
        (toolkit, cudnn) = scan()?;
        if toolkit {
            return Err("cuda:toolkit".into());
        }
    }
    if cudnn {
        let item = cudnn_installer(plan.variant);
        if plan.cudnn != item.bytes {
            return Err("cuda:rescan".into());
        }
        run(item)?;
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
                .timeout(Duration::from_secs(60))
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
        for item in [TOOLKIT, CUDNN] {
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
            &root.join(CUDNN_13.name()),
            &CUDNN_13.pin()
        ));
    }

    #[test]
    fn cuda13_uses_matching_cudnn_and_never_chains_the_cuda12_installer() {
        let mut plan = Downloads {
            cuda_version: None,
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
        plan.toolkit = TOOLKIT.bytes;
        assert_eq!(
            prepare(&plan, || Ok((true, false)), |_| panic!()).unwrap_err(),
            "cuda:rescan"
        );
        plan.cudnn = CUDNN.bytes;
        assert_eq!(
            prepare(&plan, || Ok((false, true)), |_| panic!()).unwrap_err(),
            "cuda:rescan"
        );
    }

    #[test]
    fn only_verified_downloads_reach_launch_and_staging_is_temporary() {
        let item = Installer {
            part: "toolkit",
            url: "https://example.com/setup.exe",
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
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
    fn both_cache_states_require_the_same_vendor_checks() {
        for runtime in [0, 326087140] {
            let plan = Downloads {
                cuda_version: None,
                variant: Variant::Cuda12,
                toolkit: TOOLKIT.bytes,
                cudnn: CUDNN.bytes,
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
            variant: Variant::Cuda12,
            toolkit: TOOLKIT.bytes,
            cudnn: CUDNN.bytes,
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
            cudnn: Some("cuda:missing:cudnn64_9.dll".into()),
            ..CudaCheck::default()
        };
        assert_eq!(
            sizes(Variant::Cuda12, older()).unwrap_err(),
            "cuda:version12"
        );
        assert_eq!(sizes(Variant::Legacy, older()).unwrap(), (0, CUDNN.bytes));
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
            variant: Variant::Cuda12,
            toolkit: TOOLKIT.bytes,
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
        plan.cudnn = CUDNN.bytes;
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
