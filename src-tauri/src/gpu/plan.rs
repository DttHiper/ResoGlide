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
        self.variant == current.variant
            && self.cuda_version == current.cuda_version
            && (current.runtime == 0 || current.runtime == self.runtime)
    }
}

pub(super) fn requirements(dir: &Path) -> Reply<Downloads> {
    let saved = Selection::read(dir).ok().and_then(|s| s.variant());
    resolve(still::inspect_cuda_dependencies()?, saved, |variant| {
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
        (Some(s), _) if s.starts_with("cuda:missing:libcudart.so.") => Readiness::Absent,
        _ => Readiness::Repair,
    }
}

fn resolve(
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
    let prefer13 = b < a || (a == b && a != Readiness::Absent);
    let eligible = |v: Variant| match v {
        Legacy => a <= b,
        Cuda12 => !older && a <= b,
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
    if let Some(issue) = host.toolkit.or(host.cudnn) {
        return Err(issue);
    }
    Ok(Downloads {
        cuda_version: host.version,
        variant,
        runtime: if cached.is_some() {
            0
        } else {
            Package::get(OS, variant).ok_or(INVALID)?.bytes()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Variant::*;

    fn missing(name: &str) -> CudaCheck {
        CudaCheck {
            toolkit: Some(format!("cuda:missing:{name}")),
            ..Default::default()
        }
    }

    #[test]
    fn saved_verified_stack_then_cache_then_cuda13() {
        let choose = |saved, cache: &[Variant]| {
            resolve([CudaCheck::default(), CudaCheck::default()], saved, |v| {
                cache.contains(&v)
            })
            .unwrap()
        };
        for v in [Legacy, Cuda12, Cuda13] {
            let plan = choose(Some(v), &[Cuda13, Legacy, Cuda12]);
            assert_eq!(plan.variant, v);
            assert_eq!(plan.runtime, 0);
            assert_eq!(choose(None, &[v]).variant, v);
        }
        assert_eq!(choose(None, &[Cuda12, Cuda13]).variant, Cuda13);
        let repair = choose(Some(Legacy), &[]);
        assert_eq!(repair.variant, Cuda13);
        assert_eq!(repair.runtime, 245630872);
    }

    #[test]
    fn only_complete_host_wins_over_wrong_cache_or_driver_capability() {
        let plan = resolve(
            [CudaCheck::default(), missing("libcudart.so.13")],
            Some(Cuda13),
            |_| true,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda12);
        assert_eq!(plan.runtime, 0);
        let plan = resolve(
            [missing("libcudart.so.12"), CudaCheck::default()],
            Some(Legacy),
            |v| v == Legacy,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda13);
        assert_eq!(plan.runtime, 245630872);
        let plan = resolve(
            [
                CudaCheck::default(),
                CudaCheck {
                    toolkit: Some("cuda:driver13".into()),
                    ..Default::default()
                },
            ],
            None,
            |_| false,
        )
        .unwrap();
        assert_eq!(plan.variant, Cuda12);
        assert_eq!(plan.runtime, 464621578);
    }

    #[test]
    fn missing_host_libraries_block_downloads_even_with_a_cache() {
        for (thirteen, expected) in [
            (missing("libcudart.so.13"), "cuda:missing:libcudart.so.12"),
            (missing("libcublas.so.13"), "cuda:missing:libcublas.so.13"),
            (
                CudaCheck {
                    cudnn: Some("cuda:cudnn13".into()),
                    ..Default::default()
                },
                "cuda:cudnn13",
            ),
        ] {
            assert_eq!(
                resolve([missing("libcudart.so.12"), thirteen], None, |_| true).unwrap_err(),
                expected
            );
        }
    }

    #[test]
    fn changed_variant_or_extra_download_requires_confirmation() {
        let preview = Downloads {
            cuda_version: Some(13050),
            variant: Cuda13,
            runtime: 245630872,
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
        let no13 = || missing("libcudart.so.13");
        let plan = resolve([older(), no13()], Some(Cuda12), |_| true).unwrap();
        assert_eq!(plan.variant, Legacy);
        assert_eq!(plan.runtime, 0);
        let plan = resolve([older(), CudaCheck::default()], Some(Legacy), |_| true).unwrap();
        assert_eq!(plan.variant, Legacy);
        assert_eq!(
            resolve([older(), no13()], None, |v| v != Legacy).unwrap_err(),
            "cuda:version12"
        );
        assert_eq!(
            resolve([older(), CudaCheck::default()], None, |v| v != Legacy)
                .unwrap()
                .variant,
            Cuda13
        );
    }
}
