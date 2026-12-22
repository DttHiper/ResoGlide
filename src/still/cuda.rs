//! CUDA host libraries are probed before committing the process-wide ORT instance.
use super::{PackagedProvider, init_verified_runtime};
use crate::hardware::Probe;
use libloading::Library;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaTarget {
    Legacy12,
    V12,
    V13,
}

#[derive(Debug, Default)]
pub struct CudaCheck {
    pub version: Option<u32>,
    pub driver_incompatible: bool,
    pub legacy_cudnn: bool,
    pub toolkit: Option<String>,
    pub cudnn: Option<String>,
}

impl CudaTarget {
    pub fn number(self) -> u32 {
        match self {
            Self::Legacy12 | Self::V12 => 12,
            Self::V13 => 13,
        }
    }

    pub(crate) fn supports(self, gpu: &crate::hardware::NvidiaGpu) -> bool {
        gpu.supports_cuda12() && (self != Self::V13 || gpu.cc >= (7, 5))
    }

    fn eligible(self, probe: &Probe) -> bool {
        probe.cuda_driver.is_some_and(|v| v >= self.number() * 1000)
            && probe.gpus.iter().any(|gpu| self.supports(gpu))
    }

    pub fn compatible_runtime(self, version: u32) -> bool {
        version / 1000 == self.number() && (self == Self::Legacy12 || version >= 12080)
    }

    #[cfg(any(windows, target_os = "linux"))]
    pub(super) fn check_runtime(self, runtime: &Library) -> Result<u32, String> {
        type Version = unsafe extern "system" fn(*mut i32) -> i32;
        let mut version = 0;
        // SAFETY: cudaRuntimeGetVersion writes one int and the runtime is held throughout.
        let valid = unsafe {
            runtime
                .get::<Version>(c"cudaRuntimeGetVersion")
                .is_ok_and(|f| f(&mut version) == 0)
        };
        if valid && self.compatible_runtime(version as u32) {
            Ok(version as u32)
        } else {
            Err(format!("cuda:version{}", self.number()))
        }
    }

    #[cfg(any(windows, target_os = "linux"))]
    pub(super) fn matches_cudnn(self, lib: &Library) -> bool {
        // cuDNN 9 uses the same library name for both CUDA families.
        type Version = unsafe extern "system" fn() -> usize;
        // SAFETY: NVIDIA's cudnnGetCudartVersion has no arguments and returns size_t.
        unsafe {
            lib.get::<Version>(c"cudnnGetCudartVersion")
                .is_ok_and(|version| version() / 1000 == self.number() as usize)
        }
    }
}

#[cfg(target_os = "linux")]
fn dependencies(major: CudaTarget) -> (CudaCheck, Vec<Library>) {
    linux_dependencies(
        major,
        |name| {
            // SAFETY: Fixed SONAMEs resolved through the system loader. Probe handles are dropped.
            unsafe { Library::new(name).ok() }
        },
        |lib| major.check_runtime(lib),
        |lib| major.matches_cudnn(lib),
    )
}

#[cfg(any(target_os = "linux", test))]
fn linux_dependencies<T>(
    major: CudaTarget,
    mut load: impl FnMut(&str) -> Option<T>,
    validate_runtime: impl Fn(&T) -> Result<u32, String>,
    compatible: impl Fn(&T) -> bool,
) -> (CudaCheck, Vec<T>) {
    let names = match major {
        CudaTarget::Legacy12 | CudaTarget::V12 => [
            "libcudart.so.12",
            "libcublasLt.so.12",
            "libcublas.so.12",
            "libcurand.so.10",
            "libcufft.so.11",
        ],
        CudaTarget::V13 => [
            "libcudart.so.13",
            "libcublasLt.so.13",
            "libcublas.so.13",
            "libcurand.so.10",
            "libcufft.so.12",
        ],
    };
    let mut libs = Vec::new();
    let mut check = CudaCheck::default();
    for name in names {
        let Some(lib) = load(name) else {
            check.toolkit = Some(format!("cuda:missing:{name}"));
            return (check, libs);
        };
        if libs.is_empty() {
            match validate_runtime(&lib) {
                Ok(version) => check.version = Some(version),
                Err(error) => {
                    check.toolkit = Some(error);
                    return (check, libs);
                }
            }
        }
        libs.push(lib);
    }
    // The cuDNN dispatcher can load even when the convolution engines are missing.
    for name in [
        "libcudnn.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_engines_precompiled.so.9",
    ] {
        match load(name) {
            Some(lib) if name != "libcudnn.so.9" || compatible(&lib) => libs.push(lib),
            _ => {
                check.cudnn = Some(format!("cuda:cudnn{}", major.number()));
                break;
            }
        }
    }
    (check, libs)
}

#[cfg(windows)]
use super::cuda_windows::{Loaded, dependencies};

#[cfg(not(windows))]
type Loaded = Library;

#[cfg(not(any(windows, target_os = "linux")))]
fn dependencies(_: CudaTarget) -> (CudaCheck, Vec<Library>) {
    (
        CudaCheck {
            version: None,
            toolkit: Some("unsupported".into()),
            cudnn: None,
            ..Default::default()
        },
        vec![],
    )
}

// Search all current 12.x toolkit directories first, even for an older cached ORT.
// Discovery and activation must select the same set of libraries.
fn probe_cuda12() -> (CudaCheck, Vec<Loaded>) {
    let current = dependencies(CudaTarget::V12);
    if current.0.toolkit.as_deref() == Some("cuda:version12") {
        drop(current);
        dependencies(CudaTarget::Legacy12)
    } else {
        current
    }
}

/// Array order is CUDA 12, then CUDA 13. A driver alone never implies a toolkit.
pub fn inspect_cuda_dependencies() -> Result<[CudaCheck; 2], String> {
    let probe = crate::hardware::probe(None);
    if !CudaTarget::V12.eligible(&probe) {
        return Err("cuda:driver".into());
    }
    Ok([CudaTarget::V12, CudaTarget::V13].map(|major| {
        let mut check = if major == CudaTarget::V12 {
            probe_cuda12().0
        } else {
            dependencies(major).0
        };
        check.driver_incompatible = !major.eligible(&probe);
        check.legacy_cudnn = !probe.gpus.iter().any(|gpu| CudaTarget::V13.supports(gpu));
        if check.driver_incompatible && check.toolkit.is_none() {
            check.toolkit = Some("cuda:driver13".into());
        }
        check
    }))
}

/// The caller verifies the archive members, including the exact ORT library path.
pub fn init_cuda_runtime(
    path: &Path,
    cache: Option<&Path>,
    major: CudaTarget,
) -> Result<(), String> {
    if !major.eligible(&crate::hardware::probe(None)) {
        return Err("cuda:driver".into());
    }
    let (check, libs) = if major == CudaTarget::Legacy12 {
        probe_cuda12()
    } else {
        dependencies(major)
    };
    if let Some(issue) = check.toolkit.or(check.cudnn) {
        return Err(issue);
    }
    #[cfg(windows)]
    super::cuda_windows::enable_delay_loads(&libs)?;
    init_verified_runtime(path, cache, PackagedProvider::Cuda(major))
        .map_err(|_| "cuda:runtime".to_owned())?;
    // The execution provider may resolve symbols lazily until process exit.
    std::mem::forget(libs);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_driver_and_device_both_limit_selection() {
        let mut probe = Probe {
            cuda_driver: Some(13050),
            gpus: vec![crate::hardware::NvidiaGpu {
                id: 0,
                name: "GPU".into(),
                cc: (7, 0),
                vram_bytes: 0,
            }],
            ..Probe::default()
        };
        assert!(!CudaTarget::V13.eligible(&probe));
        assert!(CudaTarget::V12.eligible(&probe));
        probe.gpus[0].cc = (8, 9);
        assert!(CudaTarget::V13.eligible(&probe));
        probe.cuda_driver = Some(12090);
        assert!(!CudaTarget::V13.eligible(&probe));
        assert!(CudaTarget::V12.eligible(&probe));
    }

    #[test]
    fn runtime_must_be_loadable_for_the_requested_cuda_family() {
        assert!(CudaTarget::Legacy12.compatible_runtime(12060));
        assert!(!CudaTarget::Legacy12.compatible_runtime(13050));
        assert!(!CudaTarget::V12.compatible_runtime(12060));
        assert!(CudaTarget::V12.compatible_runtime(12080));
        assert!(!CudaTarget::V12.compatible_runtime(13050));
        assert!(CudaTarget::V13.compatible_runtime(13050));
        assert!(!CudaTarget::V13.compatible_runtime(12090));
    }

    #[test]
    fn linux_requires_the_convolution_libraries_before_downloading_ort() {
        let scan = |missing: &str| {
            linux_dependencies(
                CudaTarget::V13,
                |name| (name != missing).then_some(()),
                |_| Ok(13050),
                |_| true,
            )
            .0
        };
        assert!(scan("").cudnn.is_none());
        for soname in [
            "libcudnn_cnn.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_ops.so.9",
        ] {
            assert_eq!(scan(soname).cudnn.as_deref(), Some("cuda:cudnn13"));
        }
        assert!(scan("libcudnn_adv.so.9").cudnn.is_none());
    }
}
