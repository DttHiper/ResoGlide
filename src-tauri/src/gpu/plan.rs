//! Plan locally. A cached provider only helps when its host CUDA stack is usable.
use super::{Downloads, INVALID, Package, Reply, Selection, Variant};
use resoglide_core::still::{self, CudaCheck, CudaTarget};
use std::{env::consts::OS, path::Path};

impl Variant {
    pub(super) fn target(self) -> CudaTarget {
        match self {
            Self::Legacy => CudaTarget::Legacy12,
            Self::Cuda12 => CudaTarget::V12,
            Self::Cuda13 => CudaTarget::V13,
        }
    }
}

impl Downloads {
    pub(super) fn allows(&self, current: &Self) -> bool {
        let allowed = |new, approved| new == 0 || new == approved;
        self.variant == current.variant
            && (self.cuda_version == current.cuda_version || self.toolkit > 0)
            && (current.toolkit == 0 || self.toolkit_release == current.toolkit_release)
            && (current.cudnn == 0 || self.cudnn_release == current.cudnn_release)
            && allowed(current.toolkit, self.toolkit)
            && allowed(current.cudnn, self.cudnn)
            && allowed(current.runtime, self.runtime)
    }
}

pub(super) fn requirements(dir: &Path) -> Reply<Downloads> {
    let saved = Selection::read(dir).ok().and_then(|s| s.variant());
    resolve(OS, still::inspect_cuda_dependencies()?, saved, |variant| {
        Package::get(OS, variant).is_some_and(|pkg| pkg.verify(dir).is_ok())
    })
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Readiness {
    Ready,
    NeedsCudnn,
    Repair,
    Absent,
}

fn readiness(check: &CudaCheck) -> Readiness {
    match (check.toolkit.as_deref(), check.cudnn.as_deref()) {
        (None, None) => Readiness::Ready,
        (None, Some(s)) if s.starts_with("cuda:missing:") || s.starts_with("cuda:cudnn") => {
            Readiness::NeedsCudnn
        }
        (Some(s), _)
            if s.starts_with("cuda:missing:cudart64_")
                || s.starts_with("cuda:missing:libcudart.so.") =>
        {
            Readiness::Absent
        }
        _ => Readiness::Repair,
    }
}

fn resolve(
    os: &str,
    [mut twelve, thirteen]: [CudaCheck; 2],
    saved: Option<Variant>,
    mut verified: impl FnMut(Variant) -> bool,
) -> Reply<Downloads> {
    use Variant::*;
    let older = twelve
        .version
        .is_some_and(|v| !CudaTarget::V12.compatible_runtime(v));
    let legacy_cached = older && verified(Legacy);
    if older && !legacy_cached {
        twelve.toolkit = Some("cuda:version12".into());
    }
    let a = readiness(&twelve);
    let b = readiness(&thirteen);
    let fresh = os == "windows" && a == Readiness::Absent && b == Readiness::Absent;
    let prefer13 =
        b < a || (a == b && (a != Readiness::Absent || (fresh && !thirteen.driver_incompatible)));
    // A broken or partial CUDA 13 installation must not cause an unrelated 12.9 install.
    let eligible = |v: Variant| match v {
        Legacy => !fresh && a <= b,
        Cuda12 => !older && a <= b && !(fresh && prefer13),
        Cuda13 => prefer13,
    };
    let cached = saved
        .into_iter()
        .chain(
            [Cuda13, Cuda12, Legacy]
                .into_iter()
                .filter(|v| Some(*v) != saved),
        )
        .find(|v| {
            eligible(*v)
                && (if *v == Legacy && older {
                    legacy_cached
                } else {
                    verified(*v)
                })
        });
    let variant = cached.unwrap_or(if prefer13 { Cuda13 } else { Cuda12 });
    let host = if variant == Cuda13 { thirteen } else { twelve };
    let cuda_version = host.version;
    #[cfg(any(windows, test))]
    let legacy_cudnn = host.legacy_cudnn;
    let (toolkit, cudnn) = match os {
        #[cfg(any(windows, test))]
        "windows" => super::installer::sizes(variant, host)?,
        "linux" => {
            if let Some(issue) = host.toolkit.or(host.cudnn) {
                return Err(issue);
            }
            (0, 0)
        }
        _ => return Err("unsupported".into()),
    };
    Ok(Downloads {
        toolkit_release: None,
        #[cfg(any(windows, test))]
        cudnn_release: (legacy_cudnn && cudnn > 0)
            .then_some(super::installer::LEGACY_CUDNN.release),
        #[cfg(not(any(windows, test)))]
        cudnn_release: None,
        cuda_version,
        variant,
        toolkit,
        cudnn,
        runtime: if cached.is_some() {
            0
        } else {
            Package::get(os, variant).ok_or(INVALID)?.bytes()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Variant::*;

    fn missing(name: &str) -> CudaCheck {
        CudaCheck {
            version: None,
            toolkit: Some(format!("cuda:missing:{name}")),
            cudnn: Some("cuda:missing:cudnn64_9.dll".into()),
            ..Default::default()
        }
    }

    #[test]
    fn saved_verified_stack_then_cache_then_cuda13() {
        for os in ["windows", "linux"] {
            let choose = |saved, cache: &[Variant]| {
                resolve(
                    os,
                    [CudaCheck::default(), CudaCheck::default()],
                    saved,
                    |v| cache.contains(&v),
                )
                .unwrap()
            };
            for v in [Legacy, Cuda12, Cuda13] {
                let plan = choose(Some(v), &[Cuda13, Legacy, Cuda12]);
                assert_eq!(plan.variant, v);
                assert_eq!(plan.runtime + plan.cudnn + plan.toolkit, 0);
                assert_eq!(choose(None, &[v]).variant, v);
            }
            assert_eq!(choose(None, &[Cuda12, Cuda13]).variant, Cuda13);
            let repair = choose(Some(Legacy), &[]);
            assert_eq!(repair.variant, Cuda13);
            assert_eq!(
                repair.runtime,
                if os == "windows" {
                    321768973
                } else {
                    245630872
                }
            );
        }
    }

    #[test]
    fn only_complete_host_wins_over_wrong_cache_or_driver_capability() {
        let plan = resolve(
            "windows",
            [CudaCheck::default(), missing("cudart64_13.dll")],
            Some(Cuda13),
            |_| true,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda12);
        assert_eq!(plan.runtime, 0);
        let plan = resolve(
            "linux",
            [missing("libcudart.so.12"), CudaCheck::default()],
            Some(Legacy),
            |v| v == Legacy,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda13);
        assert_eq!(plan.runtime, 245630872);
        let plan = resolve(
            "windows",
            [
                CudaCheck::default(),
                CudaCheck {
                    version: None,
                    toolkit: Some("cuda:driver13".into()),
                    cudnn: None,
                    ..Default::default()
                },
            ],
            None,
            |_| false,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda12);
        assert_eq!(plan.runtime, 463230136);
    }

    #[test]
    fn no_toolkit_prefers_supported_windows_13_and_blocks_linux_downloads() {
        let plan = resolve(
            "windows",
            [missing("cudart64_12.dll"), missing("cudart64_13.dll")],
            None,
            |v| v == Legacy,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda13);
        assert_eq!(
            (plan.toolkit, plan.cudnn, plan.runtime),
            (9292688, 1895512288, 321768973)
        );
        let mut unsupported = missing("cudart64_13.dll");
        unsupported.driver_incompatible = true;
        let fallback = resolve(
            "windows",
            [missing("cudart64_12.dll"), unsupported],
            None,
            |_| false,
        )
        .unwrap();
        assert_eq!(fallback.variant, Cuda12);
        assert_eq!((fallback.toolkit, fallback.cudnn), (16498848, 1895512288));
        assert!(
            resolve(
                "linux",
                [missing("libcudart.so.12"), missing("libcudart.so.13")],
                None,
                |_| false
            )
            .is_err()
        );
    }

    #[test]
    fn cu13_missing_cudnn_never_offers_cu12_setup() {
        let incomplete = || CudaCheck {
            version: None,
            toolkit: None,
            cudnn: Some("cuda:missing:cudnn64_9.dll".into()),
            ..Default::default()
        };
        let plan = resolve(
            "windows",
            [missing("cudart64_12.dll"), incomplete()],
            None,
            |v| v == Cuda13,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda13);
        assert_eq!((plan.toolkit, plan.cudnn, plan.runtime), (0, 1895512288, 0));
        assert!(
            resolve(
                "linux",
                [missing("libcudart.so.12"), incomplete()],
                None,
                |_| false
            )
            .is_err()
        );
        for problem in [
            "cuda:driver13",
            "cuda:load:cudart64_13.dll",
            "cuda:missing:cublas64_13.dll",
        ] {
            let broken = CudaCheck {
                version: None,
                toolkit: Some(problem.into()),
                cudnn: None,
                ..Default::default()
            };
            assert_eq!(
                resolve(
                    "windows",
                    [missing("cudart64_12.dll"), broken],
                    None,
                    |_| false
                )
                .unwrap_err(),
                problem
            );
        }
    }

    #[test]
    fn changed_variant_or_extra_download_requires_confirmation() {
        let preview = Downloads {
            toolkit_release: None,
            cudnn_release: None,
            cuda_version: Some(13050),
            variant: Cuda13,
            toolkit: 0,
            cudnn: 0,
            runtime: 321768973,
        };
        assert!(!preview.allows(&Downloads {
            cuda_version: Some(13020),
            ..preview
        }));
        assert!(!preview.allows(&Downloads {
            variant: Cuda12,
            ..preview
        }));
        assert!(!preview.allows(&Downloads {
            cudnn: 1895512288,
            ..preview
        }));
        assert!(!preview.allows(&Downloads {
            runtime: 1,
            ..preview
        }));
        assert!(preview.allows(&Downloads {
            runtime: 0,
            ..preview
        }));
    }

    #[test]
    fn pre_12_8_only_uses_a_verified_legacy_build() {
        let older = || CudaCheck {
            version: Some(12060),
            ..CudaCheck::default()
        };
        for os in ["windows", "linux"] {
            let no13 = || missing("cudart64_13.dll");
            let plan = resolve(os, [older(), no13()], Some(Cuda12), |_| true).unwrap();
            assert_eq!(plan.variant, Legacy);
            assert_eq!(plan.runtime, 0);
            let plan =
                resolve(os, [older(), CudaCheck::default()], Some(Legacy), |_| true).unwrap();
            assert_eq!(plan.variant, Legacy);
            assert_eq!(
                resolve(os, [older(), no13()], None, |v| v != Legacy).unwrap_err(),
                "cuda:version12"
            );
            assert_eq!(
                resolve(os, [older(), CudaCheck::default()], None, |v| v != Legacy)
                    .unwrap()
                    .variant,
                Cuda13
            );
        }
    }
}
