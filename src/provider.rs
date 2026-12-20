//! Provider policy is independent of the media pipeline and the UI preference wire format.
pub use crate::hardware::RuntimeProfile;
use crate::{
    hardware::{Probe, VENDOR_INTEL},
    tiles::WINDOW,
};
use ort::ep::{CUDA, CoreML, DirectML, ExecutionProvider, MIGraphX, OpenVINO, TensorRT};
use std::{path::Path, sync::OnceLock};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preference {
    /// Verified balanced policy: selects hardware acceleration with conservative
    /// fixed-shape thresholds and clean CPU operation when no accelerator applies.
    #[default]
    Automatic,
    /// Explicit hardware acceleration preference: prefers compatible GPU acceleration
    /// (including fixed-shape compiled graphs for any full-tile workload) with safe,
    /// visible CPU fallback when acceleration is unavailable.
    GpuWithCpu,
    /// CPU-only execution without registering any GPU execution providers.
    Cpu,
}

impl Preference {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Automatic => "auto",
            Self::GpuWithCpu => "gpu",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" | "automatic" => Some(Self::Automatic),
            "gpu" | "gpu+cpu" | "gpu_cpu" => Some(Self::GpuWithCpu),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareSummary {
    pub detected_devices: Vec<String>,
    pub available_providers: Vec<String>,
    pub accelerator_ready: bool,
    pub runtime_ready: bool,
    pub notes: Vec<String>,
    pub diagnostics: String,
}

pub fn hardware_summary(runtime_error: Option<&str>) -> HardwareSummary {
    if crate::still::is_runtime_ready() {
        return capabilities().summary();
    }
    let probe = crate::hardware::probe(None);
    let adapter = probe.adapter.as_deref().unwrap_or("unknown");
    HardwareSummary {
        detected_devices: probe.detected_devices(),
        available_providers: Vec::new(),
        accelerator_ready: false,
        runtime_ready: false,
        notes: runtime_error.into_iter().map(str::to_string).collect(),
        diagnostics: format!(
            "{} · adapter={adapter} · runtime=not loaded",
            std::env::consts::ARCH
        ),
    }
}

impl From<bool> for Preference {
    fn from(auto: bool) -> Self {
        if auto { Self::Automatic } else { Self::Cpu }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Config {
    Cpu,
    CoreMl {
        fixed: bool,
    },
    TensorRt {
        fp16: bool,
        device: i32,
        vram_mib: u32,
    },
    Cuda {
        tf32: bool,
        device: i32,
        fixed: bool,
        mem_limit_mib: u32,
    },
    DirectMl {
        device: i32,
        fixed: bool,
        discrete: bool,
    },
    MiGraphX {
        device: i32,
        fixed: bool,
        vram_mib: u32,
    },
    OpenVino {
        gpu_index: u32,
        fixed: bool,
        plugin: bool,
    },
}

pub fn preferred_runtime_profile() -> RuntimeProfile {
    let windows_x64 = cfg!(all(target_os = "windows", target_arch = "x86_64"));
    let linux_x64 = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if !windows_x64 && !linux_x64 {
        return RuntimeProfile::Default;
    }
    crate::hardware::probe(None).runtime_profile(windows_x64, linux_x64)
}

pub(crate) fn cuda_mem_limit_mib(vram_mib: u32) -> u32 {
    if vram_mib == 0 {
        1024
    } else {
        (vram_mib / 2).clamp(512, 2048)
    }
}

pub(crate) struct Capabilities {
    apple_silicon: bool,
    windows_x64: bool,
    linux_x64: bool,
    probe: Probe,
    coreml: Result<bool, String>,
    cuda: Result<bool, String>,
    tensorrt: Result<bool, String>,
    directml: Result<bool, String>,
    migraphx: Result<bool, String>,
    openvino: Result<bool, String>,
}

// Only called after the trusted dynamic runtime has loaded. The library is
// process-global and cannot be swapped underneath an existing session.
pub(crate) fn capabilities() -> &'static Capabilities {
    static CAPS: OnceLock<Capabilities> = OnceLock::new();
    CAPS.get_or_init(|| {
        let apple_silicon = cfg!(all(target_os = "macos", target_arch = "aarch64"));
        let windows_x64 = cfg!(all(target_os = "windows", target_arch = "x86_64"));
        let linux_x64 = cfg!(all(target_os = "linux", target_arch = "x86_64"));
        let runtime_dir = crate::still::runtime_dir();
        let x64 = windows_x64 || linux_x64;
        let mut probe = if apple_silicon || x64 {
            crate::hardware::probe(runtime_dir)
        } else {
            Probe::default()
        };
        use crate::still::{PACKAGED, PackagedProvider};
        let packaged = PACKAGED.get();
        if let Some(selected) = packaged {
            // A system build can expose additional EPs. Only the linked provider
            // and its verified sidecars are eligible in a packaged application.
            probe.openvino_plugin = match selected {
                PackagedProvider::OpenVino(path) => path.clone(),
                _ => None,
            };
        }
        if let Some(PackagedProvider::Cuda(major)) = packaged {
            probe.gpus.retain(|gpu| major.supports(gpu));
        }
        let nvidia = x64 && matches!(packaged, None | Some(PackagedProvider::Cuda(_)));
        Capabilities {
            apple_silicon,
            windows_x64,
            linux_x64,
            probe,
            coreml: if apple_silicon {
                CoreML::default().is_available().map_err(|e| e.to_string())
            } else {
                Ok(false)
            },
            cuda: if nvidia {
                CUDA::default().is_available().map_err(|e| e.to_string())
            } else {
                Ok(false)
            },
            tensorrt: if nvidia {
                TensorRT::default()
                    .is_available()
                    .map_err(|e| e.to_string())
            } else {
                Ok(false)
            },
            directml: if let Some(error) = crate::still::DIRECTML_ERROR.get() {
                Err(error.clone())
            } else if windows_x64 {
                DirectML::default()
                    .is_available()
                    .map_err(|e| e.to_string())
            } else {
                Ok(false)
            },
            migraphx: if linux_x64 && matches!(packaged, None | Some(PackagedProvider::MiGraphX)) {
                MIGraphX::default()
                    .is_available()
                    .map_err(|e| e.to_string())
            } else {
                Ok(false)
            },
            openvino: if x64 && matches!(packaged, None | Some(PackagedProvider::OpenVino(None))) {
                OpenVINO::default()
                    .is_available()
                    .map_err(|e| e.to_string())
            } else {
                Ok(false)
            },
        }
    })
}

impl Config {
    fn label(self) -> String {
        match self {
            Self::Cpu => "CPU".into(),
            Self::CoreMl { fixed: true } => "Core ML fixed".into(),
            Self::CoreMl { fixed: false } => "Core ML dynamic".into(),
            Self::TensorRt { device, fp16, .. } => {
                format!("TensorRT#{device} fixed{}", if fp16 { " FP16" } else { "" })
            }
            Self::Cuda {
                device,
                tf32,
                fixed,
                ..
            } => format!(
                "CUDA#{device} {} {}",
                if fixed { "fixed" } else { "dynamic" },
                if tf32 { "TF32" } else { "FP32" }
            ),
            Self::DirectMl {
                device,
                fixed: true,
                ..
            } => format!("DirectML#{device} fixed"),
            Self::DirectMl {
                device,
                fixed: false,
                ..
            } => format!("DirectML#{device} dynamic"),
            Self::MiGraphX {
                device,
                fixed: true,
                ..
            } => format!("MIGraphX#{device} fixed"),
            Self::MiGraphX {
                device,
                fixed: false,
                ..
            } => format!("MIGraphX#{device} dynamic"),
            Self::OpenVino {
                gpu_index,
                fixed: true,
                plugin: true,
            } => format!("OpenVINO GPU.{gpu_index} plugin fixed"),
            Self::OpenVino {
                gpu_index,
                fixed: false,
                plugin: true,
            } => format!("OpenVINO GPU.{gpu_index} plugin dynamic"),
            Self::OpenVino {
                gpu_index,
                fixed: true,
                plugin: false,
            } => format!("OpenVINO GPU.{gpu_index} fixed"),
            Self::OpenVino {
                gpu_index,
                fixed: false,
                plugin: false,
            } => format!("OpenVINO GPU.{gpu_index} dynamic"),
        }
    }

    fn retry_status(self, previous: Self) -> &'static str {
        match (previous, self) {
            (_, Self::Cpu) => "retry_cpu",
            (Self::CoreMl { fixed: true }, Self::CoreMl { fixed: false })
            | (Self::Cuda { fixed: true, .. }, Self::Cuda { fixed: false, .. })
            | (Self::DirectMl { fixed: true, .. }, Self::DirectMl { fixed: false, .. })
            | (Self::MiGraphX { fixed: true, .. }, Self::MiGraphX { fixed: false, .. })
            | (Self::OpenVino { fixed: true, .. }, Self::OpenVino { fixed: false, .. }) => {
                "retry_dynamic"
            }
            (_, Self::Cuda { .. }) => "retry_cuda",
            (_, Self::DirectMl { .. }) => "retry_directml",
            (_, Self::MiGraphX { .. }) => "retry_migraphx",
            (_, Self::OpenVino { .. }) => "retry_openvino",
            _ => "retry_cpu",
        }
    }
}

fn support_flag(result: &Result<bool, String>) -> &'static str {
    match result {
        Ok(true) => "yes",
        Ok(false) => "no",
        Err(_) => "unknown",
    }
}

impl Capabilities {
    pub(crate) fn nvidia(&self, device: i32) -> Option<&crate::hardware::NvidiaGpu> {
        self.probe.gpus.iter().find(|gpu| gpu.id == device)
    }

    pub(crate) fn cuda_driver(&self) -> u32 {
        self.probe.cuda_driver.unwrap_or(0)
    }

    pub(crate) fn hip_runtime(&self) -> i32 {
        self.probe.hip_runtime.unwrap_or(0)
    }

    pub(crate) fn openvino_plugin(&self) -> Option<&Path> {
        self.probe.openvino_plugin.as_deref()
    }

    fn openvino_mode(&self) -> Option<bool> {
        if !self.probe.openvino_gpu_runtime || self.probe.intel_gpus.is_empty() {
            return None;
        }
        if self.probe.openvino_plugin.is_some() {
            return Some(true);
        }
        if matches!(self.openvino, Ok(true)) {
            return Some(false);
        }
        None
    }

    pub fn diagnostics(&self) -> String {
        let adapter = self.probe.adapter.as_deref().unwrap_or("unknown");
        if self.apple_silicon {
            return format!(
                "{} · adapter={adapter} · ORT CPU=yes CoreML={}",
                std::env::consts::ARCH,
                support_flag(&self.coreml)
            );
        }
        let mut drivers = Vec::new();
        match (self.probe.cuda_driver, &self.probe.driver_note) {
            (Some(v), _) => drivers.push(format!("CUDA {}.{}", v / 1000, (v % 1000) / 10)),
            (None, Some(note)) => drivers.push(note.clone()),
            (None, None) => {}
        }
        if self.linux_x64 {
            match (self.probe.hip_runtime, &self.probe.amd_driver_note) {
                (Some(v), _) => drivers.push(format!("HIP {v}")),
                (None, Some(note)) => drivers.push(note.clone()),
                (None, None) => {}
            }
        }
        if let Some(version) = crate::still::TRT_VERSION.get() {
            drivers.push(format!("TensorRT {version}"));
        }
        let driver = if drivers.is_empty() {
            "none".into()
        } else {
            drivers.join(", ")
        };
        let trt = match &self.tensorrt {
            Ok(true) => {
                if self.probe.tensorrt_libs {
                    "yes(libs=yes)"
                } else {
                    "yes(libs=no)"
                }
            }
            other => support_flag(other),
        };
        let ov = if self.probe.openvino_plugin.is_some() {
            "plugin"
        } else {
            support_flag(&self.openvino)
        };
        if self.windows_x64 {
            format!(
                "{} · adapter={adapter} · driver={driver} · ORT CPU=yes CUDA={} TRT={trt} DML={} OpenVINO={ov}",
                std::env::consts::ARCH,
                support_flag(&self.cuda),
                support_flag(&self.directml),
            )
        } else {
            let mgx = match &self.migraphx {
                Ok(true) => {
                    if self.probe.migraphx_libs {
                        "yes(libs=yes)"
                    } else {
                        "yes(libs=no)"
                    }
                }
                other => support_flag(other),
            };
            format!(
                "{} · adapter={adapter} · driver={driver} · ORT CPU=yes CUDA={} TRT={trt} MIGraphX={mgx} OpenVINO={ov}",
                std::env::consts::ARCH,
                support_flag(&self.cuda),
            )
        }
    }

    pub fn summary(&self) -> HardwareSummary {
        let mut available_providers = vec!["CPU".to_string()];
        if matches!(self.coreml, Ok(true)) {
            available_providers.push("Core ML".into());
        }
        if matches!(self.tensorrt, Ok(true)) && self.probe.tensorrt_libs {
            available_providers.push("TensorRT".into());
        }
        if matches!(self.cuda, Ok(true)) {
            available_providers.push("CUDA".into());
        }
        if matches!(self.directml, Ok(true)) {
            available_providers.push("DirectML".into());
        }
        if matches!(self.migraphx, Ok(true)) && self.probe.migraphx_libs {
            available_providers.push("MIGraphX".into());
        }
        if self.openvino_mode().is_some() {
            available_providers.push("OpenVINO GPU".into());
        }
        let gpu_plan = self.select(Preference::GpuWithCpu, (1280, 720, 1));
        let accelerator_ready = gpu_plan.config != Config::Cpu;
        let notes = if !accelerator_ready && !gpu_plan.reason.is_empty() {
            gpu_plan
                .reason
                .split("; ")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        } else {
            Vec::new()
        };
        HardwareSummary {
            detected_devices: self.probe.detected_devices(),
            available_providers,
            accelerator_ready,
            runtime_ready: true,
            notes,
            diagnostics: self.diagnostics(),
        }
    }

    pub fn select(&self, preference: Preference, (w, h, frames): (u32, u32, u32)) -> Plan {
        let mut plan = Plan::new(Config::Cpu, String::new());
        let explicit_gpu = preference == Preference::GpuWithCpu;
        let fixed = w.min(h) >= WINDOW
            && (explicit_gpu || crate::tile_count(w, h).saturating_mul(frames) >= 24);
        match preference {
            Preference::Cpu => {}
            Preference::Automatic | Preference::GpuWithCpu if self.apple_silicon => {
                // Use cached static 140×140 NeuralNetwork Core ML whenever the image fills a tile
                // and either GPU+CPU is explicitly selected or the workload spans >= 4 tiles.
                let coreml_fixed = w.min(h) >= WINDOW
                    && (explicit_gpu || crate::tile_count(w, h).saturating_mul(frames) >= 4);
                match &self.coreml {
                    Ok(true) => {
                        plan = Plan::new(
                            Config::CoreMl {
                                fixed: coreml_fixed,
                            },
                            String::new(),
                        )
                    }
                    Ok(false) => plan.reason = "Core ML unavailable in loaded runtime".into(),
                    Err(e) => plan.reason = format!("Core ML capability query failed: {e}"),
                }
            }
            Preference::Automatic | Preference::GpuWithCpu
                if self.windows_x64 || self.linux_x64 =>
            {
                let mut reasons: Vec<String> = Vec::new();
                let mut candidates: Vec<Config> = Vec::new();

                // 1. NVIDIA CUDA / TensorRT (eligible NVIDIA GPUs).
                if !self.probe.gpus.is_empty() {
                    if let Some(v) = self.probe.cuda_driver
                        && v < 12000
                    {
                        reasons.push(format!(
                            "NVIDIA driver CUDA {}.{} < 12.0 required by runtime",
                            v / 1000,
                            (v % 1000) / 10
                        ));
                    } else if let Some(gpu) = self
                        .probe
                        .gpus
                        .iter()
                        .filter(|g| g.supports_cuda12())
                        .max_by_key(|g| {
                            (
                                g.vram_bytes >= (2048 << 20),
                                g.has_tensor_cores(),
                                g.cc,
                                g.vram_bytes,
                                std::cmp::Reverse(g.id),
                            )
                        })
                    {
                        if fixed
                            && gpu.supports_tensorrt10()
                            && self.probe.tensorrt_libs
                            && matches!(self.tensorrt, Ok(true))
                            && matches!(self.cuda, Ok(true))
                        {
                            candidates.push(Config::TensorRt {
                                fp16: false,
                                device: gpu.id,
                                vram_mib: gpu.vram_mib(),
                            });
                            candidates.push(Config::Cuda {
                                tf32: false,
                                device: gpu.id,
                                fixed: true,
                                mem_limit_mib: cuda_mem_limit_mib(gpu.vram_mib()),
                            });
                            candidates.push(Config::Cuda {
                                tf32: false,
                                device: gpu.id,
                                fixed: false,
                                mem_limit_mib: cuda_mem_limit_mib(gpu.vram_mib()),
                            });
                        } else {
                            match &self.cuda {
                                Ok(true) => {
                                    if fixed {
                                        candidates.push(Config::Cuda {
                                            tf32: false,
                                            device: gpu.id,
                                            fixed: true,
                                            mem_limit_mib: cuda_mem_limit_mib(gpu.vram_mib()),
                                        });
                                    }
                                    candidates.push(Config::Cuda {
                                        tf32: false,
                                        device: gpu.id,
                                        fixed: false,
                                        mem_limit_mib: cuda_mem_limit_mib(gpu.vram_mib()),
                                    });
                                }
                                Ok(false) => {
                                    reasons.push("CUDA unavailable in loaded runtime".into())
                                }
                                Err(e) => {
                                    reasons.push(format!("CUDA capability query failed: {e}"))
                                }
                            }
                        }
                    } else {
                        let g = &self.probe.gpus[0];
                        reasons.push(format!(
                            "NVIDIA {} (sm_{}.{}, {} MiB) unsupported by CUDA 12",
                            g.name,
                            g.cc.0,
                            g.cc.1,
                            g.vram_mib()
                        ));
                    }
                } else if let Some(note) = &self.probe.driver_note {
                    reasons.push(format!("NVIDIA CUDA driver unavailable ({note})"));
                } else if self.probe.nvidia_present {
                    reasons.push("NVIDIA adapter detected without CUDA driver".into());
                } else if matches!(self.cuda, Ok(true))
                    && !self.windows_x64
                    && !self.probe.amd_present
                    && !self.probe.intel_present
                {
                    reasons.push("no NVIDIA GPU or CUDA driver detected".into());
                }

                // 2. Windows x64 DirectML and Intel OpenVINO GPU.
                if self.windows_x64 {
                    let best_dml = self
                        .probe
                        .dxgi_adapters
                        .iter()
                        .filter(|a| a.supports_directml())
                        .max_by_key(|a| {
                            (
                                a.is_discrete(),
                                a.effective_mem_mib() >= 2048,
                                a.dedicated_vram_bytes,
                                a.shared_mem_bytes,
                                std::cmp::Reverse(a.id),
                            )
                        });
                    let best_intel = self
                        .probe
                        .intel_gpus
                        .iter()
                        .max_by_key(|g| (g.discrete, g.vram_bytes, std::cmp::Reverse(g.index)));
                    let ov_mode = self.openvino_mode();
                    let dml_ok = matches!(self.directml, Ok(true));

                    let push_dml = |list: &mut Vec<Config>, a: &crate::hardware::DxgiAdapter| {
                        if fixed {
                            list.push(Config::DirectMl {
                                device: a.id,
                                fixed: true,
                                discrete: a.is_discrete(),
                            });
                        }
                        list.push(Config::DirectMl {
                            device: a.id,
                            fixed: false,
                            discrete: a.is_discrete(),
                        });
                    };
                    let push_ov =
                        |list: &mut Vec<Config>, g: &crate::hardware::IntelGpu, plugin: bool| {
                            if fixed {
                                list.push(Config::OpenVino {
                                    gpu_index: g.index,
                                    fixed: true,
                                    plugin,
                                });
                            }
                            list.push(Config::OpenVino {
                                gpu_index: g.index,
                                fixed: false,
                                plugin,
                            });
                        };

                    // If the top DirectML hardware adapter is Intel and OpenVINO GPU is available,
                    // prefer OpenVINO GPU and keep DirectML as fallback; otherwise prefer the stronger
                    // discrete DirectML GPU (e.g. AMD Radeon) and keep OpenVINO GPU as secondary fallback.
                    match (best_dml, best_intel, ov_mode) {
                        (Some(dml), Some(intel), Some(plugin)) if dml.vendor_id == VENDOR_INTEL => {
                            push_ov(&mut candidates, intel, plugin);
                            if dml_ok {
                                push_dml(&mut candidates, dml);
                            }
                        }
                        (Some(dml), Some(intel), Some(plugin)) => {
                            if dml_ok {
                                push_dml(&mut candidates, dml);
                            }
                            push_ov(&mut candidates, intel, plugin);
                        }
                        (Some(dml), _, _) if dml_ok => {
                            push_dml(&mut candidates, dml);
                        }
                        (_, Some(intel), Some(plugin)) => {
                            push_ov(&mut candidates, intel, plugin);
                        }
                        (Some(_), _, _) => {
                            if let Err(e) = &self.directml {
                                reasons.push(format!("DirectML capability query failed: {e}"));
                            } else if candidates.is_empty() {
                                reasons.push("DirectML unavailable in loaded runtime".into());
                            }
                        }
                        (None, _, _) if candidates.is_empty() => {
                            if let Some(note) = &self.probe.dxgi_note {
                                reasons.push(format!("Windows DXGI enumeration failed ({note})"));
                            } else if !self.probe.dxgi_adapters.is_empty()
                                && self.probe.dxgi_adapters.iter().all(|a| !a.is_hardware())
                            {
                                reasons.push(
                                    "only software display adapter detected (DirectML requires hardware GPU)"
                                        .into(),
                                );
                            } else if self.probe.amd_present || self.probe.intel_present {
                                reasons.push(
                                    "no DirectML-compatible hardware GPU with sufficient memory detected"
                                        .into(),
                                );
                            } else if dml_ok {
                                reasons.push("no hardware GPU detected for DirectML".into());
                            } else if matches!(self.cuda, Ok(true)) {
                                reasons.push("no NVIDIA GPU or CUDA driver detected".into());
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Linux x64 AMD MIGraphX and Intel OpenVINO GPU (legacy ROCm EP is removed in ORT 1.23).
                if self.linux_x64 {
                    let best_amd = self
                        .probe
                        .amd_gpus
                        .iter()
                        .filter(|g| g.supports_migraphx())
                        .max_by_key(|g| {
                            (
                                !g.integrated,
                                g.vram_bytes >= (2048 << 20),
                                g.vram_bytes,
                                std::cmp::Reverse(g.id),
                            )
                        });
                    let mgx_ready = match (best_amd, &self.migraphx, self.probe.migraphx_libs) {
                        (Some(gpu), Ok(true), true) => Some(gpu),
                        (Some(_), Ok(true), false) => {
                            reasons.push("MIGraphX runtime libraries unavailable".into());
                            None
                        }
                        (Some(_), Ok(false), _) => {
                            reasons.push("MIGraphX unavailable in loaded runtime".into());
                            None
                        }
                        (Some(_), Err(e), _) => {
                            reasons.push(format!("MIGraphX capability query failed: {e}"));
                            None
                        }
                        (None, _, _) => {
                            if let Some(g) = self.probe.amd_gpus.first() {
                                let arch = if g.gcn_arch.is_empty() {
                                    "unknown"
                                } else {
                                    g.base_arch()
                                };
                                reasons.push(format!(
                                    "AMD {} ({arch}, {} MiB) unsupported by MIGraphX",
                                    g.name,
                                    g.vram_mib()
                                ));
                            } else if let Some(note) = &self.probe.amd_driver_note {
                                reasons.push(format!("AMD ROCm/HIP driver unavailable ({note})"));
                            } else if self.probe.amd_present {
                                reasons
                                    .push("AMD adapter detected without ROCm/HIP runtime".into());
                            } else if matches!(self.migraphx, Ok(true)) && candidates.is_empty() {
                                reasons.push("no compatible AMD GPU detected for MIGraphX".into());
                            }
                            None
                        }
                    };

                    let best_intel = self
                        .probe
                        .intel_gpus
                        .iter()
                        .max_by_key(|g| (g.discrete, g.vram_bytes, std::cmp::Reverse(g.index)));
                    let ov_ready = match (best_intel, self.openvino_mode()) {
                        (Some(gpu), Some(plugin)) => Some((gpu, plugin)),
                        (Some(_), None) => {
                            if !self.probe.openvino_gpu_runtime {
                                reasons.push(
                                    "Intel GPU detected without OpenVINO GPU runtime (Level Zero/OpenCL)"
                                        .into(),
                                );
                            } else if let Err(e) = &self.openvino {
                                reasons.push(format!("OpenVINO capability query failed: {e}"));
                            } else if candidates.is_empty() && mgx_ready.is_none() {
                                reasons.push(
                                    "OpenVINO GPU plugin unavailable in loaded runtime".into(),
                                );
                            }
                            None
                        }
                        (None, _) => None,
                    };

                    let push_mgx = |list: &mut Vec<Config>, gpu: &crate::hardware::AmdLinuxGpu| {
                        if fixed {
                            list.push(Config::MiGraphX {
                                device: gpu.id,
                                fixed: true,
                                vram_mib: gpu.vram_mib(),
                            });
                        }
                        list.push(Config::MiGraphX {
                            device: gpu.id,
                            fixed: false,
                            vram_mib: gpu.vram_mib(),
                        });
                    };
                    let push_ov =
                        |list: &mut Vec<Config>, gpu: &crate::hardware::IntelGpu, plugin: bool| {
                            if fixed {
                                list.push(Config::OpenVino {
                                    gpu_index: gpu.index,
                                    fixed: true,
                                    plugin,
                                });
                            }
                            list.push(Config::OpenVino {
                                gpu_index: gpu.index,
                                fixed: false,
                                plugin,
                            });
                        };

                    match (mgx_ready, ov_ready) {
                        (Some(amd), Some((intel, plugin))) => {
                            // Rank discrete over integrated on mixed AMD + Intel Linux systems.
                            let amd_rank = (!amd.integrated, amd.vram_bytes);
                            let intel_rank = (intel.discrete, intel.vram_bytes);
                            if intel_rank > amd_rank {
                                push_ov(&mut candidates, intel, plugin);
                                push_mgx(&mut candidates, amd);
                            } else {
                                push_mgx(&mut candidates, amd);
                                push_ov(&mut candidates, intel, plugin);
                            }
                        }
                        (Some(amd), None) => push_mgx(&mut candidates, amd),
                        (None, Some((intel, plugin))) => push_ov(&mut candidates, intel, plugin),
                        (None, None) => {}
                    }
                }

                if let Some((first, rest)) = candidates.split_first() {
                    let mut fallbacks = rest.to_vec();
                    fallbacks.push(Config::Cpu);
                    plan = Plan::with_fallbacks(*first, fallbacks, String::new());
                } else if !reasons.is_empty() {
                    plan.reason = reasons.join("; ");
                } else if explicit_gpu {
                    plan.reason =
                        "no compatible GPU or acceleration runtime detected; using CPU".into();
                }
            }
            Preference::GpuWithCpu => {
                plan.reason =
                    "no compatible GPU or acceleration runtime detected; using CPU".into();
            }
            Preference::Automatic => {}
        }
        plan
    }
}

#[derive(Clone)]
pub(crate) struct Plan {
    pub video_tuned: bool,
    pub config: Config,
    pub fallbacks: Vec<Config>,
    pub reason: String,
}

impl Plan {
    pub fn new(config: Config, reason: String) -> Self {
        let fallbacks = match config {
            Config::Cpu => Vec::new(),
            Config::CoreMl { fixed: true } => vec![Config::CoreMl { fixed: false }, Config::Cpu],
            Config::CoreMl { fixed: false } => vec![Config::Cpu],
            Config::TensorRt {
                device, vram_mib, ..
            } => vec![
                Config::Cuda {
                    tf32: false,
                    device,
                    fixed: true,
                    mem_limit_mib: cuda_mem_limit_mib(vram_mib),
                },
                Config::Cuda {
                    tf32: false,
                    device,
                    fixed: false,
                    mem_limit_mib: cuda_mem_limit_mib(vram_mib),
                },
                Config::Cpu,
            ],
            Config::Cuda {
                device,
                fixed: true,
                mem_limit_mib,
                ..
            } => vec![
                Config::Cuda {
                    tf32: false,
                    device,
                    fixed: false,
                    mem_limit_mib,
                },
                Config::Cpu,
            ],
            Config::Cuda { fixed: false, .. } => vec![Config::Cpu],
            Config::DirectMl {
                device,
                fixed: true,
                discrete,
            } => vec![
                Config::DirectMl {
                    device,
                    fixed: false,
                    discrete,
                },
                Config::Cpu,
            ],
            Config::DirectMl { fixed: false, .. } => vec![Config::Cpu],
            Config::MiGraphX {
                device,
                fixed: true,
                vram_mib,
            } => vec![
                Config::MiGraphX {
                    device,
                    fixed: false,
                    vram_mib,
                },
                Config::Cpu,
            ],
            Config::MiGraphX { fixed: false, .. } => vec![Config::Cpu],
            Config::OpenVino {
                gpu_index,
                fixed: true,
                plugin,
            } => vec![
                Config::OpenVino {
                    gpu_index,
                    fixed: false,
                    plugin,
                },
                Config::Cpu,
            ],
            Config::OpenVino { fixed: false, .. } => vec![Config::Cpu],
        };
        Self {
            config,
            video_tuned: false,
            fallbacks,
            reason,
        }
    }

    pub fn with_fallbacks(config: Config, fallbacks: Vec<Config>, reason: String) -> Self {
        Self {
            config,
            video_tuned: false,
            fallbacks,
            reason,
        }
    }

    pub fn retry(&mut self, stage: &str, error: &str) -> Option<&'static str> {
        if self.fallbacks.is_empty() {
            return None;
        }
        let next = self.fallbacks.remove(0);
        let status = next.retry_status(self.config);
        if !self.reason.is_empty() {
            self.reason.push_str(" / ");
        }
        self.reason.push_str(&format!(
            "{} {stage}: {}",
            self.config.label(),
            error.chars().take(320).collect::<String>()
        ));
        self.video_tuned = false;
        self.config = next;
        Some(status)
    }

    pub fn evidence(&self, executed: &str, caps: &Capabilities) -> String {
        let mut info = format!(
            "{executed} (session={} · {}",
            self.config.label(),
            caps.diagnostics()
        );
        if self.video_tuned {
            info.push_str(" · calibrated video");
        }
        let parts: Vec<_> = executed.split(" + ").collect();
        match self.config {
            Config::CoreMl { .. } if !parts.contains(&"CoreMLExecutionProvider") => {
                info.push_str(" · Core ML assigned no kernels");
            }
            Config::TensorRt { .. } if !parts.contains(&"TensorrtExecutionProvider") => {
                if parts.contains(&"CUDAExecutionProvider") {
                    info.push_str(" · TensorRT assigned no kernels (executed on CUDA)");
                } else {
                    info.push_str(" · TensorRT assigned no kernels");
                }
            }
            Config::Cuda { .. } if !parts.contains(&"CUDAExecutionProvider") => {
                info.push_str(" · CUDA assigned no kernels");
            }
            Config::DirectMl { .. } if !parts.contains(&"DmlExecutionProvider") => {
                info.push_str(" · DirectML assigned no kernels");
            }
            Config::MiGraphX { .. } if !parts.contains(&"MIGraphXExecutionProvider") => {
                info.push_str(" · MIGraphX assigned no kernels");
            }
            Config::OpenVino { .. } if !parts.contains(&"OpenVINOExecutionProvider") => {
                info.push_str(" · OpenVINO GPU assigned no kernels");
            }
            _ => {}
        }
        if !self.reason.is_empty() {
            info.push_str(" · fallback: ");
            info.push_str(&self.reason);
        }
        info.push(')');
        info
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{
        AmdLinuxGpu, DxgiAdapter, IntelGpu, NvidiaGpu, VENDOR_AMD, VENDOR_INTEL, VENDOR_MICROSOFT,
        VENDOR_NVIDIA,
    };
    use std::path::PathBuf;

    const PHOTO: (u32, u32, u32) = (1280, 720, 1);

    fn mock(apple_silicon: bool, coreml: Result<bool, String>) -> Capabilities {
        Capabilities {
            apple_silicon,
            windows_x64: false,
            linux_x64: false,
            probe: Probe {
                adapter: Some("display adapter".into()),
                ..Probe::default()
            },
            coreml,
            cuda: Ok(false),
            tensorrt: Ok(false),
            directml: Ok(false),
            migraphx: Ok(false),
            openvino: Ok(false),
        }
    }

    fn mock_nvidia(
        probe: Probe,
        cuda: Result<bool, String>,
        tensorrt: Result<bool, String>,
    ) -> Capabilities {
        Capabilities {
            apple_silicon: false,
            windows_x64: false,
            linux_x64: true,
            probe,
            coreml: Ok(false),
            cuda,
            tensorrt,
            directml: Ok(false),
            migraphx: Ok(false),
            openvino: Ok(false),
        }
    }

    fn gpu(id: i32, name: &str, cc: (u32, u32), vram_mib: u64) -> NvidiaGpu {
        NvidiaGpu {
            id,
            name: name.into(),
            cc,
            vram_bytes: vram_mib << 20,
        }
    }

    #[test]
    fn hardware_alone_never_selects_an_accelerator() {
        let non_apple = mock(false, Ok(true));
        assert_eq!(
            non_apple.select(Preference::Automatic, PHOTO).config,
            Config::Cpu
        );
        for support in [Ok(false), Err("unavailable".into())] {
            let plan = mock(true, support).select(Preference::Automatic, PHOTO);
            assert_eq!(plan.config, Config::Cpu);
            assert!(plan.reason.contains("Core ML"));
        }
    }

    #[test]
    fn preference_and_shape_are_distinct() {
        let caps = mock(true, Ok(true));
        assert_eq!(caps.select(Preference::Cpu, PHOTO).config, Config::Cpu);
        for (job, fixed) in [
            (PHOTO, true),
            ((139, 720, 100), false),
            ((140, 140, 3), false),
            ((140, 140, 4), true),
        ] {
            assert_eq!(
                caps.select(Preference::Automatic, job).config,
                Config::CoreMl { fixed }
            );
        }
        // GPU + CPU lowers the fixed-shape threshold to any full-tile workload (w.min(h) >= 140).
        assert_eq!(
            caps.select(Preference::GpuWithCpu, (140, 140, 1)).config,
            Config::CoreMl { fixed: true }
        );
        assert_eq!(
            caps.select(Preference::GpuWithCpu, (139, 720, 100)).config,
            Config::CoreMl { fixed: false }
        );
        assert_eq!(
            caps.select(Preference::GpuWithCpu, PHOTO).config,
            Config::CoreMl { fixed: true }
        );
    }

    #[test]
    fn unified_processor_preferences_and_hardware_summary() {
        // Round-trip wire strings and legacy boolean conversion.
        assert_eq!(Preference::from(true), Preference::Automatic);
        assert_eq!(Preference::from(false), Preference::Cpu);
        for (raw, expected) in [
            ("auto", Preference::Automatic),
            ("gpu", Preference::GpuWithCpu),
            ("cpu", Preference::Cpu),
        ] {
            assert_eq!(Preference::parse(raw), Some(expected));
            assert_eq!(expected.as_str(), raw);
        }
        assert_eq!(Preference::parse("vulkan"), None);

        // Clean CPU-only Linux host: Automatic is silent on CPU; GPU + CPU explains fallback.
        let cpu_only = mock_linux(Probe::default(), Ok(false), Ok(false), Ok(false));
        let auto_plan = cpu_only.select(Preference::Automatic, PHOTO);
        assert_eq!(auto_plan.config, Config::Cpu);
        assert!(auto_plan.reason.is_empty());
        let gpu_plan = cpu_only.select(Preference::GpuWithCpu, PHOTO);
        assert_eq!(gpu_plan.config, Config::Cpu);
        assert!(gpu_plan.reason.contains("no compatible GPU"));
        let summary = cpu_only.summary();
        assert!(summary.runtime_ready);
        assert!(!summary.accelerator_ready);
        assert_eq!(summary.available_providers, ["CPU"]);
        assert!(summary.detected_devices.is_empty());
        assert!(!summary.notes.is_empty());

        // NVIDIA RTX with CPU-only ORT: hardware is detected, but accelerator_ready is false.
        let nv_no_ort = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce RTX 4070", (8, 9), 12288)],
                ..Probe::default()
            },
            Ok(false),
            Ok(false),
        );
        let nv_summary = nv_no_ort.summary();
        assert_eq!(nv_summary.detected_devices, ["NVIDIA GeForce RTX 4070"]);
        assert_eq!(nv_summary.available_providers, ["CPU"]);
        assert!(!nv_summary.accelerator_ready);
        assert!(
            nv_summary
                .notes
                .iter()
                .any(|n| n.contains("CUDA unavailable"))
        );

        // NVIDIA RTX with TensorRT + CUDA: Automatic skips TensorRT on 1-tile job,
        // while GPU + CPU prefers TensorRT on any full-tile (>=140x140) job.
        let nv_trt = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce RTX 4070", (8, 9), 12288)],
                tensorrt_libs: true,
                ..Probe::default()
            },
            Ok(true),
            Ok(true),
        );
        assert_eq!(
            nv_trt.select(Preference::Automatic, (140, 140, 1)).config,
            Config::Cuda {
                tf32: false,
                device: 0,
                fixed: false,
                mem_limit_mib: 2048
            }
        );
        assert_eq!(
            nv_trt.select(Preference::GpuWithCpu, (140, 140, 1)).config,
            Config::TensorRt {
                fp16: false,
                device: 0,
                vram_mib: 12288
            }
        );
        assert_eq!(nv_trt.select(Preference::Cpu, PHOTO).config, Config::Cpu);
        let ready_summary = nv_trt.summary();
        assert!(ready_summary.accelerator_ready);
        assert!(ready_summary.notes.is_empty());
        assert_eq!(
            ready_summary.available_providers,
            ["CPU", "TensorRT", "CUDA"]
        );
    }

    #[test]
    fn session_creation_does_not_imply_kernel_dispatch() {
        let mut caps = mock(true, Ok(true));
        caps.probe.adapter = None;
        let mut plan = caps.select(Preference::Automatic, PHOTO);
        let info = plan.evidence("CPUExecutionProvider", &caps);
        assert!(info.starts_with("CPUExecutionProvider ("));
        assert!(info.contains("no kernels") && info.contains("adapter=unknown"));
        assert_eq!(
            plan.retry("execution", "device lost"),
            Some("retry_dynamic")
        );
        assert_eq!(plan.retry("execution", "device lost"), Some("retry_cpu"));
        assert_eq!(plan.retry("execution", "CPU failed"), None);
        assert_eq!(plan.config, Config::Cpu);
    }

    #[test]
    fn nvidia_missing_driver_old_driver_and_unsupported_gpu_fall_back_to_cpu() {
        // Non-NVIDIA host with CPU runtime: clean CPU with no fallback warning.
        let clean_cpu = mock_nvidia(Probe::default(), Ok(false), Ok(false));
        let plan = clean_cpu.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.is_empty());

        // NVIDIA PCI/display adapter detected without CUDA driver.
        let no_driver = mock_nvidia(
            Probe {
                adapter: Some("PCI display 0x10de".into()),
                nvidia_present: true,
                ..Probe::default()
            },
            Ok(true),
            Ok(true),
        );
        let plan = no_driver.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("CUDA driver"));

        // Outdated CUDA 11.8 driver.
        let old_driver = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(11080),
                gpus: vec![gpu(0, "NVIDIA GeForce RTX 3070", (8, 6), 8192)],
                ..Probe::default()
            },
            Ok(true),
            Ok(false),
        );
        let plan = old_driver.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("11.8"));

        // Unsupported Kepler GPU (sm_3.5).
        let kepler = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce GTX 780", (3, 5), 3072)],
                ..Probe::default()
            },
            Ok(true),
            Ok(false),
        );
        let plan = kepler.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("sm_3.5"));

        // Compatible GPU with CPU-only ORT runtime.
        let cpu_ort = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce RTX 4070", (8, 9), 12288)],
                ..Probe::default()
            },
            Ok(false),
            Ok(false),
        );
        let plan = cpu_ort.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("CUDA unavailable"));
    }

    #[test]
    fn nvidia_multi_gpu_and_tensorrt_cuda_selection() {
        // Multi-GPU: RTX 4070 (device 1) beats GTX 1050 Ti (device 0).
        let multi = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![
                    gpu(0, "NVIDIA GeForce GTX 1050 Ti", (6, 1), 4096),
                    gpu(1, "NVIDIA GeForce RTX 4070", (8, 9), 12288),
                ],
                tensorrt_libs: true,
                ..Probe::default()
            },
            Ok(true),
            Ok(true),
        );
        assert_eq!(
            multi.select(Preference::Automatic, PHOTO).config,
            Config::TensorRt {
                fp16: false,
                device: 1,
                vram_mib: 12288
            }
        );
        // Small workload (< 24 tiles) uses dynamic CUDA directly, skipping TensorRT compile.
        assert_eq!(
            multi.select(Preference::Automatic, (140, 140, 1)).config,
            Config::Cuda {
                tf32: false,
                device: 1,
                fixed: false,
                mem_limit_mib: 2048
            }
        );
        // CPU mode never registers an accelerator.
        assert_eq!(multi.select(Preference::Cpu, PHOTO).config, Config::Cpu);

        // GTX 1660 SUPER (sm_75, no Tensor Cores) vs RTX 2060 (sm_75, Tensor Cores): RTX wins.
        let turing_pair = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![
                    gpu(0, "NVIDIA GeForce GTX 1660 SUPER", (7, 5), 6144),
                    gpu(1, "NVIDIA GeForce RTX 2060", (7, 5), 6144),
                ],
                tensorrt_libs: false,
                ..Probe::default()
            },
            Ok(true),
            Ok(true),
        );
        assert_eq!(
            turing_pair.select(Preference::Automatic, PHOTO).config,
            Config::Cuda {
                tf32: false,
                device: 1,
                fixed: true,
                mem_limit_mib: 2048
            }
        );

        // Pascal GTX 1080 (sm_61) skips TensorRT 10 even if TensorRT libs are installed.
        let pascal = mock_nvidia(
            Probe {
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce GTX 1080", (6, 1), 8192)],
                tensorrt_libs: true,
                ..Probe::default()
            },
            Ok(true),
            Ok(true),
        );
        assert_eq!(
            pascal.select(Preference::Automatic, PHOTO).config,
            Config::Cuda {
                tf32: false,
                device: 0,
                fixed: true,
                mem_limit_mib: 2048
            }
        );
    }

    #[test]
    fn session_diagnostics_keep_precision_before_the_separator() {
        for (cfg, mode) in [
            (
                Config::Cuda {
                    device: 0,
                    fixed: false,
                    tf32: false,
                    mem_limit_mib: 2048,
                },
                "FP32",
            ),
            (
                Config::Cuda {
                    device: 0,
                    fixed: true,
                    tf32: true,
                    mem_limit_mib: 2048,
                },
                "TF32",
            ),
            (
                Config::TensorRt {
                    device: 0,
                    vram_mib: 8192,
                    fp16: true,
                },
                "FP16",
            ),
        ] {
            assert!(
                cfg.label()
                    .split('·')
                    .next()
                    .unwrap()
                    .trim()
                    .ends_with(mode)
            );
        }
    }

    #[test]
    fn nvidia_retry_chain_and_kernel_evidence() {
        let caps = mock_nvidia(
            Probe {
                adapter: Some(
                    "NVIDIA GeForce RTX 4070 (sm_8.9, 12288 MiB, tensor_cores=yes)".into(),
                ),
                nvidia_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce RTX 4070", (8, 9), 12288)],
                tensorrt_libs: true,
                ..Probe::default()
            },
            Ok(true),
            Ok(true),
        );
        let mut plan = caps.select(Preference::Automatic, PHOTO);
        assert_eq!(
            plan.config,
            Config::TensorRt {
                fp16: false,
                device: 0,
                vram_mib: 12288
            }
        );
        let trt_on_cuda = plan.evidence("CUDAExecutionProvider", &caps);
        assert!(trt_on_cuda.contains("TensorRT assigned no kernels (executed on CUDA)"));

        assert_eq!(
            plan.retry("initialization", "nvinfer load failed"),
            Some("retry_cuda")
        );
        assert_eq!(
            plan.config,
            Config::Cuda {
                tf32: false,
                device: 0,
                fixed: true,
                mem_limit_mib: 2048
            }
        );
        let cuda_no_kernels = plan.evidence("CPUExecutionProvider", &caps);
        assert!(cuda_no_kernels.contains("CUDA assigned no kernels"));

        assert_eq!(
            plan.retry("execution", "cudnn alloc failed"),
            Some("retry_dynamic")
        );
        assert_eq!(
            plan.config,
            Config::Cuda {
                tf32: false,
                device: 0,
                fixed: false,
                mem_limit_mib: 2048
            }
        );
        assert_eq!(plan.retry("execution", "device removed"), Some("retry_cpu"));
        assert_eq!(plan.config, Config::Cpu);
        assert_eq!(plan.retry("execution", "cpu fail"), None);
        let cpu_ev = plan.evidence("CPUExecutionProvider", &caps);
        assert!(cpu_ev.contains("nvinfer load failed") && cpu_ev.contains("device removed"));
    }

    fn mock_windows(
        probe: Probe,
        cuda: Result<bool, String>,
        tensorrt: Result<bool, String>,
        directml: Result<bool, String>,
        openvino: Result<bool, String>,
    ) -> Capabilities {
        Capabilities {
            apple_silicon: false,
            windows_x64: true,
            linux_x64: false,
            probe,
            coreml: Ok(false),
            cuda,
            tensorrt,
            directml,
            migraphx: Ok(false),
            openvino,
        }
    }

    fn mock_linux(
        probe: Probe,
        cuda: Result<bool, String>,
        migraphx: Result<bool, String>,
        openvino: Result<bool, String>,
    ) -> Capabilities {
        Capabilities {
            apple_silicon: false,
            windows_x64: false,
            linux_x64: true,
            probe,
            coreml: Ok(false),
            cuda,
            tensorrt: Ok(false),
            directml: Ok(false),
            migraphx,
            openvino,
        }
    }

    fn dxgi(
        id: i32,
        name: &str,
        vendor_id: u32,
        dedicated_mib: u64,
        shared_mib: u64,
        software: bool,
    ) -> DxgiAdapter {
        DxgiAdapter {
            id,
            name: name.into(),
            vendor_id,
            device_id: 0x1234,
            dedicated_vram_bytes: dedicated_mib << 20,
            shared_mem_bytes: shared_mib << 20,
            software,
        }
    }

    #[test]
    fn windows_directml_and_openvino_selection_and_mixed_gpu_ranking() {
        // Mixed Windows laptop: Intel iGPU (id 0) + AMD discrete Radeon (id 1) + WARP software (id 2).
        let mixed_amd = mock_windows(
            Probe {
                amd_present: true,
                intel_present: true,
                dxgi_adapters: vec![
                    dxgi(
                        0,
                        "Intel(R) Iris(R) Xe Graphics",
                        VENDOR_INTEL,
                        128,
                        8192,
                        false,
                    ),
                    dxgi(1, "AMD Radeon RX 7700S", VENDOR_AMD, 8192, 8192, false),
                    dxgi(
                        2,
                        "Microsoft Basic Render Driver",
                        VENDOR_MICROSOFT,
                        0,
                        8192,
                        true,
                    ),
                ],
                intel_gpus: vec![IntelGpu {
                    index: 0,
                    name: "Intel(R) Iris(R) Xe Graphics".into(),
                    device_id: 0x9a49,
                    discrete: false,
                    vram_bytes: 4096 << 20,
                }],
                openvino_plugin: Some(PathBuf::from("/trusted/ov_plugin.dll")),
                openvino_gpu_runtime: true,
                ..Probe::default()
            },
            Ok(false),
            Ok(false),
            Ok(true),
            Ok(false),
        );
        let mut plan = mixed_amd.select(Preference::Automatic, PHOTO);
        assert_eq!(
            plan.config,
            Config::DirectMl {
                device: 1,
                fixed: true,
                discrete: true
            }
        );
        assert_eq!(
            plan.retry("execution", "dml fixed err"),
            Some("retry_dynamic")
        );
        assert_eq!(
            plan.config,
            Config::DirectMl {
                device: 1,
                fixed: false,
                discrete: true
            }
        );
        assert_eq!(
            plan.retry("execution", "dml device lost"),
            Some("retry_openvino")
        );
        assert_eq!(
            plan.config,
            Config::OpenVino {
                gpu_index: 0,
                fixed: true,
                plugin: true
            }
        );
        assert_eq!(
            plan.retry("execution", "ov fixed err"),
            Some("retry_dynamic")
        );
        assert_eq!(plan.retry("execution", "ov fail"), Some("retry_cpu"));
        assert_eq!(plan.config, Config::Cpu);
        assert_eq!(plan.retry("execution", "cpu fail"), None);

        // Intel Arc discrete with OpenVINO external plugin + DirectML: OpenVINO GPU first, DirectML fallback.
        let intel_arc = mock_windows(
            Probe {
                intel_present: true,
                dxgi_adapters: vec![
                    dxgi(0, "Intel(R) UHD Graphics", VENDOR_INTEL, 128, 8192, false),
                    dxgi(
                        1,
                        "Intel(R) Arc(TM) A770 Graphics",
                        VENDOR_INTEL,
                        16384,
                        16384,
                        false,
                    ),
                ],
                intel_gpus: vec![
                    IntelGpu {
                        index: 0,
                        name: "Intel(R) UHD Graphics".into(),
                        device_id: 0x4680,
                        discrete: false,
                        vram_bytes: 4096 << 20,
                    },
                    IntelGpu {
                        index: 1,
                        name: "Intel(R) Arc(TM) A770 Graphics".into(),
                        device_id: 0x56a0,
                        discrete: true,
                        vram_bytes: 16384 << 20,
                    },
                ],
                openvino_plugin: Some(PathBuf::from("/trusted/ov_plugin.dll")),
                openvino_gpu_runtime: true,
                ..Probe::default()
            },
            Ok(false),
            Ok(false),
            Ok(true),
            Ok(false),
        );
        let mut plan = intel_arc.select(Preference::Automatic, PHOTO);
        assert_eq!(
            plan.config,
            Config::OpenVino {
                gpu_index: 1,
                fixed: true,
                plugin: true
            }
        );
        assert_eq!(plan.retry("init", "ov fixed err"), Some("retry_dynamic"));
        assert_eq!(plan.retry("init", "ov plugin err"), Some("retry_directml"));
        assert_eq!(
            plan.config,
            Config::DirectMl {
                device: 1,
                fixed: true,
                discrete: true
            }
        );
        // CPU mode never picks DirectML or OpenVINO.
        assert_eq!(intel_arc.select(Preference::Cpu, PHOTO).config, Config::Cpu);

        // Software-only DXGI adapter must never select DirectML.
        let sw_only = mock_windows(
            Probe {
                dxgi_adapters: vec![dxgi(
                    0,
                    "Microsoft Basic Render Driver",
                    VENDOR_MICROSOFT,
                    0,
                    8192,
                    true,
                )],
                ..Probe::default()
            },
            Ok(false),
            Ok(false),
            Ok(true),
            Ok(false),
        );
        let plan = sw_only.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("software display adapter"));

        // NVIDIA CUDA 12 still takes precedence over DirectML on Windows mixed systems.
        let nv_plus_igpu = mock_windows(
            Probe {
                nvidia_present: true,
                intel_present: true,
                cuda_driver: Some(12080),
                gpus: vec![gpu(0, "NVIDIA GeForce RTX 4070", (8, 9), 12288)],
                dxgi_adapters: vec![
                    dxgi(0, "Intel(R) UHD Graphics", VENDOR_INTEL, 128, 8192, false),
                    dxgi(
                        1,
                        "NVIDIA GeForce RTX 4070",
                        VENDOR_NVIDIA,
                        12288,
                        16384,
                        false,
                    ),
                ],
                ..Probe::default()
            },
            Ok(true),
            Ok(false),
            Ok(true),
            Ok(false),
        );
        assert_eq!(
            nv_plus_igpu.select(Preference::Automatic, PHOTO).config,
            Config::Cuda {
                tf32: false,
                device: 0,
                fixed: true,
                mem_limit_mib: 2048
            }
        );
    }

    #[test]
    fn linux_migraphx_and_openvino_selection_and_incompatibilities() {
        let amd_ok = AmdLinuxGpu {
            id: 0,
            name: "AMD Radeon RX 7900 XTX".into(),
            gcn_arch: "gfx1100".into(),
            vram_bytes: 24576 << 20,
            integrated: false,
        };
        let caps = mock_linux(
            Probe {
                amd_present: true,
                hip_runtime: Some(70253150),
                amd_gpus: vec![amd_ok.clone()],
                migraphx_libs: true,
                ..Probe::default()
            },
            Ok(false),
            Ok(true),
            Ok(false),
        );
        let mut plan = caps.select(Preference::Automatic, PHOTO);
        assert_eq!(
            plan.config,
            Config::MiGraphX {
                device: 0,
                fixed: true,
                vram_mib: 24576
            }
        );
        assert!(
            plan.evidence("CPUExecutionProvider", &caps)
                .contains("MIGraphX assigned no kernels")
        );
        assert_eq!(
            plan.retry("execution", "compile fail"),
            Some("retry_dynamic")
        );
        assert_eq!(plan.retry("execution", "hip fail"), Some("retry_cpu"));
        assert_eq!(plan.config, Config::Cpu);

        // Unsupported RDNA 1 GPU falls back cleanly to CPU with diagnostic reason.
        let rdna1 = mock_linux(
            Probe {
                amd_present: true,
                hip_runtime: Some(70253150),
                amd_gpus: vec![AmdLinuxGpu {
                    id: 0,
                    name: "AMD Radeon RX 5700 XT".into(),
                    gcn_arch: "gfx1010".into(),
                    vram_bytes: 8192 << 20,
                    integrated: false,
                }],
                migraphx_libs: true,
                ..Probe::default()
            },
            Ok(false),
            Ok(true),
            Ok(false),
        );
        let plan = rdna1.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("gfx1010") && plan.reason.contains("MIGraphX"));

        // Intel GPU on Linux without Level Zero/OpenCL GPU runtime never promotes OpenVINO CPU.
        let intel_no_gpu_rt = mock_linux(
            Probe {
                intel_present: true,
                intel_gpus: vec![IntelGpu {
                    index: 0,
                    name: "Intel Graphics".into(),
                    device_id: 0x9a49,
                    discrete: false,
                    vram_bytes: 0,
                }],
                openvino_plugin: Some(PathBuf::from("/trusted/libov_plugin.so")),
                openvino_gpu_runtime: false,
                ..Probe::default()
            },
            Ok(false),
            Ok(false),
            Ok(true),
        );
        let plan = intel_no_gpu_rt.select(Preference::Automatic, PHOTO);
        assert_eq!(plan.config, Config::Cpu);
        assert!(plan.reason.contains("Level Zero/OpenCL"));

        // Mixed Linux host: discrete Intel Arc beats integrated AMD APU; AMD MIGraphX stays as fallback.
        let mixed_linux = mock_linux(
            Probe {
                amd_present: true,
                intel_present: true,
                hip_runtime: Some(70253150),
                amd_gpus: vec![AmdLinuxGpu {
                    id: 0,
                    name: "AMD Radeon 890M".into(),
                    gcn_arch: "gfx1150".into(),
                    vram_bytes: 2048 << 20,
                    integrated: true,
                }],
                migraphx_libs: true,
                intel_gpus: vec![IntelGpu {
                    index: 0,
                    name: "Intel Arc GPU".into(),
                    device_id: 0x56a0,
                    discrete: true,
                    vram_bytes: 16384 << 20,
                }],
                openvino_plugin: Some(PathBuf::from("/trusted/libov_plugin.so")),
                openvino_gpu_runtime: true,
                ..Probe::default()
            },
            Ok(false),
            Ok(true),
            Ok(false),
        );
        let mut plan = mixed_linux.select(Preference::Automatic, PHOTO);
        assert_eq!(
            plan.config,
            Config::OpenVino {
                gpu_index: 0,
                fixed: true,
                plugin: true
            }
        );
        assert!(
            plan.evidence("CPUExecutionProvider", &mixed_linux)
                .contains("OpenVINO GPU assigned no kernels")
        );
        assert_eq!(plan.retry("init", "ov fixed err"), Some("retry_dynamic"));
        assert_eq!(plan.retry("init", "ov fail"), Some("retry_migraphx"));
        assert_eq!(
            plan.config,
            Config::MiGraphX {
                device: 0,
                fixed: true,
                vram_mib: 2048
            }
        );
    }

    #[test]
    fn windows_nvidia_is_reported_and_uses_directml_when_cuda_ep_absent() {
        let probe = Probe {
            adapter: Some("NVIDIA GeForce RTX 4070 (sm_8.9, 12288 MiB, tensor_cores=yes)".into()),
            nvidia_present: true,
            cuda_driver: Some(12060),
            gpus: vec![gpu(0, "NVIDIA GeForce RTX 4070", (8, 9), 12288)],
            dxgi_adapters: vec![DxgiAdapter {
                id: 0,
                name: "NVIDIA GeForce RTX 4070".into(),
                vendor_id: VENDOR_NVIDIA,
                device_id: 0x2786,
                dedicated_vram_bytes: 12288 << 20,
                shared_mem_bytes: 16384 << 20,
                software: false,
            }],
            ..Probe::default()
        };

        // CPU-only runtime still reports detected NVIDIA hardware honestly.
        let cpu_only = Capabilities {
            apple_silicon: false,
            windows_x64: true,
            linux_x64: false,
            probe: probe.clone(),
            coreml: Ok(false),
            cuda: Ok(false),
            tensorrt: Ok(false),
            directml: Ok(false),
            migraphx: Ok(false),
            openvino: Ok(false),
        };
        let cpu_summary = cpu_only.summary();
        assert_eq!(
            cpu_summary.detected_devices,
            vec!["NVIDIA GeForce RTX 4070"]
        );
        assert!(!cpu_summary.accelerator_ready);
        assert!(
            cpu_summary
                .notes
                .iter()
                .any(|n| n.contains("CUDA unavailable"))
        );

        // DirectML runtime accelerates NVIDIA GPUs automatically when CUDA EP is absent.
        let dml_caps = Capabilities {
            directml: Ok(true),
            ..cpu_only
        };
        let dml_summary = dml_caps.summary();
        assert_eq!(
            dml_summary.detected_devices,
            vec!["NVIDIA GeForce RTX 4070"]
        );
        assert!(dml_summary.accelerator_ready);
        assert_eq!(
            dml_caps.select(Preference::Automatic, PHOTO).config,
            Config::DirectMl {
                device: 0,
                fixed: true,
                discrete: true
            }
        );
    }
}
