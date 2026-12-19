//! Local adapter and driver observations only. Hardware detection never implies execution.
use std::path::{Path, PathBuf};

pub(crate) const VENDOR_NVIDIA: u32 = 0x10de;
pub(crate) const VENDOR_AMD: u32 = 0x1002;
pub(crate) const VENDOR_INTEL: u32 = 0x8086;
pub(crate) const VENDOR_MICROSOFT: u32 = 0x1414;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeProfile {
    Default,
    NvidiaCuda,
    WindowsDirectMl,
    LinuxMiGraphX,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxgiAdapter {
    pub id: i32,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_vram_bytes: u64,
    pub shared_mem_bytes: u64,
    pub software: bool,
}

impl DxgiAdapter {
    pub fn is_hardware(&self) -> bool {
        !self.software
            && self.vendor_id != VENDOR_MICROSOFT
            && !self
                .name
                .to_ascii_uppercase()
                .contains("MICROSOFT BASIC RENDER")
    }

    pub fn is_discrete(&self) -> bool {
        self.is_hardware() && self.dedicated_vram_bytes >= (512 << 20)
    }

    pub fn dedicated_mib(&self) -> u32 {
        (self.dedicated_vram_bytes >> 20).min(u64::from(u32::MAX)) as u32
    }

    #[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
    pub fn shared_mib(&self) -> u32 {
        (self.shared_mem_bytes >> 20).min(u64::from(u32::MAX)) as u32
    }

    pub fn effective_mem_mib(&self) -> u32 {
        if self.is_discrete() {
            self.dedicated_mib()
        } else {
            let shared_budget = self.shared_mem_bytes / 2;
            ((self.dedicated_vram_bytes.saturating_add(shared_budget)) >> 20)
                .min(u64::from(u32::MAX)) as u32
        }
    }

    pub fn supports_directml(&self) -> bool {
        self.is_hardware()
            && matches!(self.vendor_id, VENDOR_AMD | VENDOR_INTEL | VENDOR_NVIDIA)
            && (self.dedicated_vram_bytes >= (512 << 20) || self.shared_mem_bytes >= (2048 << 20))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AmdLinuxGpu {
    pub id: i32,
    pub name: String,
    pub gcn_arch: String,
    pub vram_bytes: u64,
    pub integrated: bool,
}

impl AmdLinuxGpu {
    pub fn base_arch(&self) -> &str {
        self.gcn_arch.split(':').next().unwrap_or("")
    }

    pub fn vram_mib(&self) -> u32 {
        (self.vram_bytes >> 20).min(u64::from(u32::MAX)) as u32
    }

    /// Official ROCm / MIGraphX-compatible AMD architectures only.
    /// Does not claim universal compatibility across legacy GCN, Vega or RDNA 1.
    pub fn supports_migraphx(&self) -> bool {
        let supported_arch = matches!(
            self.base_arch(),
            "gfx908"
                | "gfx90a"
                | "gfx942"
                | "gfx950"
                | "gfx1030"
                | "gfx1031"
                | "gfx1032"
                | "gfx1100"
                | "gfx1101"
                | "gfx1102"
                | "gfx1150"
                | "gfx1151"
                | "gfx1200"
                | "gfx1201"
        );
        let min_mem = if self.integrated {
            512 << 20
        } else {
            1024 << 20
        };
        supported_arch && (self.vram_bytes == 0 || self.vram_bytes >= min_mem)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IntelGpu {
    pub index: u32,
    pub name: String,
    pub device_id: u32,
    pub discrete: bool,
    pub vram_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NvidiaGpu {
    pub id: i32,
    pub name: String,
    pub cc: (u32, u32),
    pub vram_bytes: u64,
}

impl NvidiaGpu {
    pub fn supports_cuda12(&self) -> bool {
        self.cc.0 >= 5 && (self.vram_bytes == 0 || self.vram_bytes >= (1024 << 20))
    }

    pub fn supports_tensorrt10(&self) -> bool {
        self.supports_cuda12() && self.cc >= (7, 5)
    }

    /// Never assume GTX GPUs have Tensor Cores (Turing GTX 16-series is sm_75 without them).
    pub fn has_tensor_cores(&self) -> bool {
        self.cc.0 >= 7 && !self.name.to_ascii_uppercase().contains("GTX")
    }

    pub fn vram_mib(&self) -> u32 {
        (self.vram_bytes >> 20).min(u64::from(u32::MAX)) as u32
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Probe {
    pub adapter: Option<String>,
    pub nvidia_present: bool,
    pub amd_present: bool,
    pub intel_present: bool,
    pub cuda_driver: Option<u32>,
    pub driver_note: Option<String>,
    pub gpus: Vec<NvidiaGpu>,
    pub tensorrt_libs: bool,
    pub dxgi_adapters: Vec<DxgiAdapter>,
    pub dxgi_note: Option<String>,
    pub hip_runtime: Option<i32>,
    pub amd_driver_note: Option<String>,
    pub amd_gpus: Vec<AmdLinuxGpu>,
    pub migraphx_libs: bool,
    pub intel_gpus: Vec<IntelGpu>,
    pub openvino_plugin: Option<PathBuf>,
    pub openvino_gpu_runtime: bool,
}

impl Probe {
    pub fn has_eligible_nvidia(&self) -> bool {
        self.cuda_driver.is_none_or(|v| v >= 12000) && self.gpus.iter().any(|g| g.supports_cuda12())
    }

    pub fn has_eligible_amd_migraphx(&self) -> bool {
        self.amd_gpus.iter().any(|g| g.supports_migraphx())
    }

    pub fn runtime_profile(&self, windows_x64: bool, linux_x64: bool) -> RuntimeProfile {
        if self.has_eligible_nvidia() {
            return RuntimeProfile::NvidiaCuda;
        }
        if windows_x64 && self.dxgi_adapters.iter().any(|a| a.supports_directml()) {
            return RuntimeProfile::WindowsDirectMl;
        }
        if linux_x64 && self.has_eligible_amd_migraphx() {
            return RuntimeProfile::LinuxMiGraphX;
        }
        RuntimeProfile::Default
    }

    pub fn detected_devices(&self) -> Vec<String> {
        let mut devices: Vec<String> = Vec::new();
        let mut push_unique = |name: &str| {
            let trimmed = name.trim();
            if !trimmed.is_empty() && !devices.iter().any(|d| d == trimmed) {
                devices.push(trimmed.to_string());
            }
        };
        for g in &self.gpus {
            push_unique(&g.name);
        }
        for a in &self.dxgi_adapters {
            if a.is_hardware() {
                push_unique(&a.name);
            }
        }
        for g in &self.amd_gpus {
            push_unique(&g.name);
        }
        for g in &self.intel_gpus {
            push_unique(&g.name);
        }
        drop(push_unique);
        if devices.is_empty()
            && let Some(adapter) = &self.adapter
        {
            let trimmed = adapter.trim();
            if !trimmed.is_empty() {
                devices.push(trimmed.to_string());
            }
        }
        devices
    }
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) fn decode_kfd_gfx_version(val: u32) -> Option<String> {
    if val == 0 {
        return None;
    }
    let major = val / 10000;
    let minor = (val / 100) % 100;
    let stepping = val % 100;
    if major == 0 {
        return None;
    }
    Some(format!("gfx{major}{minor:x}{stepping:x}"))
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) fn parse_kfd_node_properties(text: &str) -> Option<(u32, String, bool)> {
    let mut simd_count = 0u32;
    let mut cpu_cores = 0u32;
    let mut gfx_ver = 0u32;
    let mut location_id = 0u32;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(num) = v.parse::<u32>() else {
            continue;
        };
        match k {
            "simd_count" => simd_count = num,
            "cpu_cores_count" => cpu_cores = num,
            "gfx_target_version" => gfx_ver = num,
            "location_id" => location_id = num,
            _ => {}
        }
    }
    if simd_count == 0 {
        return None;
    }
    let arch = decode_kfd_gfx_version(gfx_ver)?;
    let integrated = cpu_cores > 0
        || matches!(
            arch.as_str(),
            "gfx902" | "gfx90c" | "gfx1035" | "gfx1036" | "gfx1150" | "gfx1151"
        );
    Some((location_id, arch, integrated))
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn query_hip_runtime(
    load: impl Fn(&std::ffi::CStr) -> *const std::ffi::c_void,
    kfd_nodes: &[(u32, String, bool)],
) -> (Option<i32>, Vec<AmdLinuxGpu>, Option<String>) {
    use std::ffi::c_void;
    type HipInit = unsafe extern "C" fn(u32) -> i32;
    type HipRuntimeGetVersion = unsafe extern "C" fn(*mut i32) -> i32;
    type HipGetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
    type HipDeviceGetName = unsafe extern "C" fn(*mut u8, i32, i32) -> i32;
    type HipDeviceTotalMem = unsafe extern "C" fn(*mut usize, i32) -> i32;

    // SAFETY: Caller supplies a valid symbol pointer matching the stable HIP scalar C ABI.
    unsafe fn sym<F: Copy>(
        load: &impl Fn(&std::ffi::CStr) -> *const c_void,
        name: &std::ffi::CStr,
    ) -> Option<F> {
        let ptr = load(name);
        if ptr.is_null() {
            return None;
        }
        debug_assert_eq!(
            std::mem::size_of::<F>(),
            std::mem::size_of::<*const c_void>()
        );
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }

    let Some(hip_init) = (unsafe { sym::<HipInit>(&load, c"hipInit") }) else {
        return (None, vec![], Some("missing hipInit symbol".into()));
    };
    let rc = unsafe { hip_init(0) };
    if rc != 0 {
        return (None, vec![], Some(format!("hipInit error {rc}")));
    }

    let version =
        unsafe { sym::<HipRuntimeGetVersion>(&load, c"hipRuntimeGetVersion") }.and_then(|f| {
            let mut ver = 0i32;
            (unsafe { f(&mut ver) } == 0 && ver > 0).then_some(ver)
        });

    let Some(hip_count) = (unsafe { sym::<HipGetDeviceCount>(&load, c"hipGetDeviceCount") }) else {
        return (
            version,
            vec![],
            Some("missing hipGetDeviceCount symbol".into()),
        );
    };
    let mut count = 0i32;
    let rc = unsafe { hip_count(&mut count) };
    if rc != 0 {
        return (
            version,
            vec![],
            Some(format!("hipGetDeviceCount error {rc}")),
        );
    }

    let hip_name = unsafe { sym::<HipDeviceGetName>(&load, c"hipDeviceGetName") };
    let hip_mem = unsafe { sym::<HipDeviceTotalMem>(&load, c"hipDeviceTotalMem") };

    let mut gpus = Vec::new();
    for ordinal in 0..count.clamp(0, 16) {
        let name = hip_name
            .and_then(|f| {
                let mut buf = [0u8; 128];
                if unsafe { f(buf.as_mut_ptr(), buf.len() as i32, ordinal) } != 0 {
                    return None;
                }
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let text = String::from_utf8_lossy(&buf[..end]).trim().to_string();
                (!text.is_empty()).then_some(text)
            })
            .unwrap_or_else(|| "AMD GPU".into());
        let mut bytes = 0usize;
        if let Some(f) = hip_mem {
            let _ = unsafe { f(&mut bytes, ordinal) };
        }
        let (gcn_arch, integrated) = kfd_nodes
            .get(ordinal as usize)
            .map(|(_, arch, igpu)| (arch.clone(), *igpu))
            .unwrap_or_else(|| (String::new(), false));
        gpus.push(AmdLinuxGpu {
            id: ordinal,
            name,
            gcn_arch,
            vram_bytes: bytes as u64,
            integrated,
        });
    }
    (version, gpus, None)
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn is_discrete_intel_pci(device_id: u32) -> bool {
    matches!(
        device_id,
        0x4f80..=0x4f8f | 0x5690..=0x56cf | 0xe202..=0xe223
    )
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn format_amd_gpus(gpus: &[AmdLinuxGpu]) -> Option<String> {
    if gpus.is_empty() {
        return None;
    }
    let describe = |g: &AmdLinuxGpu| {
        let arch = if g.gcn_arch.is_empty() {
            "unknown"
        } else {
            g.base_arch()
        };
        let kind = if g.integrated { "APU" } else { "dGPU" };
        format!(
            "hip{}: {} ({arch}, {kind}, {} MiB)",
            g.id,
            g.name,
            g.vram_mib()
        )
    };
    Some(gpus.iter().map(describe).collect::<Vec<_>>().join("; "))
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn format_intel_gpus(gpus: &[IntelGpu]) -> Option<String> {
    if gpus.is_empty() {
        return None;
    }
    let describe = |g: &IntelGpu| {
        let kind = if g.discrete { "dGPU" } else { "iGPU" };
        format!(
            "intel{}: {} (0x{:04x}, {kind})",
            g.index, g.name, g.device_id
        )
    };
    Some(gpus.iter().map(describe).collect::<Vec<_>>().join("; "))
}

#[cfg(any(
    test,
    all(
        any(target_os = "windows", target_os = "linux"),
        target_arch = "x86_64"
    )
))]
pub(crate) fn find_openvino_plugin(
    override_path: Option<std::ffi::OsString>,
    runtime_dir: Option<&Path>,
    names: &[&str],
) -> Option<PathBuf> {
    if let Some(value) = override_path {
        let p = PathBuf::from(value);
        return (p.is_absolute() && p.is_file()).then_some(p);
    }
    let dir = runtime_dir.filter(|d| d.is_absolute())?;
    for sub in [PathBuf::new(), PathBuf::from("openvino")] {
        for name in names {
            let candidate = dir.join(&sub).join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
fn extract_intel_gpus_from_dxgi(adapters: &[DxgiAdapter]) -> Vec<IntelGpu> {
    let mut index = 0u32;
    let mut out = Vec::new();
    for a in adapters {
        if !a.is_hardware() || a.vendor_id != VENDOR_INTEL {
            continue;
        }
        out.push(IntelGpu {
            index,
            name: a.name.clone(),
            device_id: a.device_id,
            discrete: a.is_discrete(),
            vram_bytes: if a.is_discrete() {
                a.dedicated_vram_bytes
            } else {
                a.dedicated_vram_bytes.max(a.shared_mem_bytes / 2)
            },
        });
        index += 1;
    }
    out
}

#[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
fn format_dxgi_adapters(adapters: &[DxgiAdapter]) -> Option<String> {
    let hw: Vec<_> = adapters.iter().filter(|a| a.is_hardware()).collect();
    if hw.is_empty() {
        return None;
    }
    let describe = |a: &DxgiAdapter| {
        let kind = if a.is_discrete() { "dGPU" } else { "iGPU" };
        format!(
            "dml{}: {} ({kind}, vram={} MiB, shared={} MiB)",
            a.id,
            a.name,
            a.dedicated_mib(),
            a.shared_mib()
        )
    };
    Some(hw.into_iter().map(describe).collect::<Vec<_>>().join("; "))
}

#[cfg(any(
    test,
    all(
        any(target_os = "windows", target_os = "linux"),
        target_arch = "x86_64"
    )
))]
fn format_gpus(gpus: &[NvidiaGpu]) -> Option<String> {
    if gpus.is_empty() {
        return None;
    }
    let describe = |g: &NvidiaGpu| {
        format!(
            "{} (sm_{}.{}, {} MiB, tensor_cores={})",
            g.name,
            g.cc.0,
            g.cc.1,
            g.vram_mib(),
            if g.has_tensor_cores() { "yes" } else { "no" }
        )
    };
    if gpus.len() == 1 {
        return Some(describe(&gpus[0]));
    }
    Some(
        gpus.iter()
            .map(|g| format!("gpu{}: {}", g.id, describe(g)))
            .collect::<Vec<_>>()
            .join("; "),
    )
}

#[cfg(any(test, all(target_os = "windows", target_arch = "x86_64")))]
fn has_trt_files_in_dirs(
    runtime_dir: Option<&Path>,
    dirs: impl IntoIterator<Item = std::path::PathBuf>,
    names: &[&str],
) -> bool {
    let mut search = Vec::new();
    if let Some(dir) = runtime_dir
        && dir.is_absolute()
    {
        search.push(dir.to_path_buf());
    }
    for dir in dirs {
        if dir.is_absolute() {
            search.push(dir);
        }
    }
    names
        .iter()
        .all(|name| search.iter().any(|dir| dir.join(name).is_file()))
}

#[cfg(any(
    test,
    all(
        any(target_os = "windows", target_os = "linux"),
        target_arch = "x86_64"
    )
))]
fn query_cuda_driver(
    load: impl Fn(&std::ffi::CStr) -> *const std::ffi::c_void,
) -> (Option<u32>, Vec<NvidiaGpu>, Option<String>) {
    use std::ffi::c_void;
    type CuInit = unsafe extern "system" fn(u32) -> i32;
    type CuDriverGetVersion = unsafe extern "system" fn(*mut i32) -> i32;
    type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
    type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetName = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
    type CuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
    type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, i32) -> i32;

    const CC_MAJOR: i32 = 75;
    const CC_MINOR: i32 = 76;

    // SAFETY: Caller supplies a valid symbol pointer matching the CUDA Driver API ABI.
    unsafe fn sym<F: Copy>(
        load: &impl Fn(&std::ffi::CStr) -> *const c_void,
        name: &std::ffi::CStr,
    ) -> Option<F> {
        let ptr = load(name);
        if ptr.is_null() {
            return None;
        }
        debug_assert_eq!(
            std::mem::size_of::<F>(),
            std::mem::size_of::<*const c_void>()
        );
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }

    // SAFETY: CUDA Driver API symbols follow the stable cuda.h C ABI.
    let Some(cu_init) = (unsafe { sym::<CuInit>(&load, c"cuInit") }) else {
        return (None, vec![], Some("missing cuInit symbol".into()));
    };
    let rc = unsafe { cu_init(0) };
    if rc != 0 {
        return (None, vec![], Some(format!("cuInit error {rc}")));
    }

    let driver = unsafe { sym::<CuDriverGetVersion>(&load, c"cuDriverGetVersion") }.and_then(|f| {
        let mut ver = 0i32;
        (unsafe { f(&mut ver) } == 0 && ver > 0).then_some(ver as u32)
    });

    let Some(cu_count) = (unsafe { sym::<CuDeviceGetCount>(&load, c"cuDeviceGetCount") }) else {
        return (
            driver,
            vec![],
            Some("missing cuDeviceGetCount symbol".into()),
        );
    };
    let mut count = 0i32;
    let rc = unsafe { cu_count(&mut count) };
    if rc != 0 {
        return (driver, vec![], Some(format!("cuDeviceGetCount error {rc}")));
    }

    let Some(cu_dev_get) = (unsafe { sym::<CuDeviceGet>(&load, c"cuDeviceGet") }) else {
        return (driver, vec![], Some("missing cuDeviceGet symbol".into()));
    };
    let cu_name = unsafe { sym::<CuDeviceGetName>(&load, c"cuDeviceGetName") };
    let cu_attr = unsafe { sym::<CuDeviceGetAttribute>(&load, c"cuDeviceGetAttribute") };
    let cu_mem = unsafe { sym::<CuDeviceTotalMem>(&load, c"cuDeviceTotalMem_v2") }
        .or_else(|| unsafe { sym::<CuDeviceTotalMem>(&load, c"cuDeviceTotalMem") });

    let mut gpus = Vec::new();
    for ordinal in 0..count.clamp(0, 16) {
        let mut dev = 0i32;
        if unsafe { cu_dev_get(&mut dev, ordinal) } != 0 {
            continue;
        }
        let name = cu_name
            .and_then(|f| {
                let mut buf = [0u8; 128];
                if unsafe { f(buf.as_mut_ptr(), buf.len() as i32, dev) } != 0 {
                    return None;
                }
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let text = String::from_utf8_lossy(&buf[..end]).trim().to_string();
                (!text.is_empty()).then_some(text)
            })
            .unwrap_or_else(|| "NVIDIA GPU".into());
        let (mut major, mut minor) = (0i32, 0i32);
        if let Some(f) = cu_attr {
            let _ = unsafe { f(&mut major, CC_MAJOR, dev) };
            let _ = unsafe { f(&mut minor, CC_MINOR, dev) };
        }
        let mut bytes = 0usize;
        if let Some(f) = cu_mem {
            let _ = unsafe { f(&mut bytes, dev) };
        }
        gpus.push(NvidiaGpu {
            id: ordinal,
            name,
            cc: (major.max(0) as u32, minor.max(0) as u32),
            vram_bytes: bytes as u64,
        });
    }
    (driver, gpus, None)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn probe(_runtime_dir: Option<&Path>) -> Probe {
    use std::ffi::{CStr, c_char, c_void};
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_release(object: *mut c_void);
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }
    // SAFETY: Metal's Create function returns nil or an owned Objective-C object.
    let device = unsafe { MTLCreateSystemDefaultDevice() };
    if device.is_null() {
        return Probe::default();
    }
    // SAFETY: On macOS arm64, objc_msgSend must be cast to the exact target signature.
    // `name` and `UTF8String` return unowned/autoreleased values that must not be released.
    let name = unsafe {
        let send_obj: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const ());
        let send_cstr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char =
            std::mem::transmute(objc_msgSend as *const ());
        let sel_name = sel_registerName(c"name".as_ptr());
        let ns_name = send_obj(device, sel_name);
        if ns_name.is_null() {
            None
        } else {
            let sel_utf8 = sel_registerName(c"UTF8String".as_ptr());
            let utf8 = send_cstr(ns_name, sel_utf8);
            if utf8.is_null() {
                None
            } else {
                CStr::from_ptr(utf8)
                    .to_str()
                    .ok()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            }
        }
    };
    // SAFETY: Release the single owned reference without retaining any pointer.
    unsafe { objc_release(device) };
    Probe {
        adapter: Some(name.unwrap_or_else(|| "Metal device".into())),
        ..Probe::default()
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn probe(runtime_dir: Option<&Path>) -> Probe {
    use std::{
        ffi::{c_char, c_void},
        fs,
    };

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }
    const RTLD_LAZY: i32 = 1;

    struct DlGuard(*mut c_void);
    impl Drop for DlGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Handle came from a successful dlopen call.
                unsafe {
                    dlclose(self.0);
                }
            }
        }
    }

    let mut probe = Probe::default();
    let mut vendors = Vec::new();
    let mut intel_index = 0u32;
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        let mut dirs: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            let Ok(class) = fs::read_to_string(dir.join("class")) else {
                continue;
            };
            if !class.starts_with("0x03") {
                continue;
            }
            if let Ok(vendor) = fs::read_to_string(dir.join("vendor")) {
                let v = vendor.trim().to_string();
                if v.eq_ignore_ascii_case("0x10de") {
                    probe.nvidia_present = true;
                } else if v.eq_ignore_ascii_case("0x1002") {
                    probe.amd_present = true;
                } else if v.eq_ignore_ascii_case("0x8086") {
                    probe.intel_present = true;
                    let dev_id = fs::read_to_string(dir.join("device"))
                        .ok()
                        .and_then(|s| {
                            u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
                        })
                        .unwrap_or(0);
                    let discrete = is_discrete_intel_pci(dev_id);
                    probe.intel_gpus.push(IntelGpu {
                        index: intel_index,
                        name: if discrete {
                            "Intel Arc GPU".into()
                        } else {
                            "Intel Graphics".into()
                        },
                        device_id: dev_id,
                        discrete,
                        vram_bytes: 0,
                    });
                    intel_index += 1;
                }
                if !v.is_empty() && !vendors.contains(&v) {
                    vendors.push(v);
                }
            }
        }
    }

    // 1. NVIDIA CUDA Driver API (libcuda.so.1) and TensorRT 10 libs.
    // SAFETY: Static NUL-terminated library name; POSIX dlopen never searches CWD.
    let cuda_lib = unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY) };
    if !cuda_lib.is_null() {
        let _guard = DlGuard(cuda_lib);
        let (driver, gpus, note) = query_cuda_driver(|name| {
            // SAFETY: Valid handle from dlopen and NUL-terminated symbol name.
            unsafe { dlsym(cuda_lib, name.as_ptr()) }.cast_const()
        });
        probe.cuda_driver = driver;
        probe.driver_note = note;
        if driver.is_some() || !gpus.is_empty() {
            probe.nvidia_present = true;
        }
        probe.gpus = gpus;
    }

    let colocated_trt = runtime_dir.is_some_and(|dir| {
        dir.is_absolute()
            && dir.join("libnvinfer.so.10").is_file()
            && dir.join("libnvonnxparser.so.10").is_file()
    });
    if colocated_trt {
        probe.tensorrt_libs = true;
    } else {
        // SAFETY: Static NUL-terminated names; dlclose releases both handles immediately.
        let nvinfer = unsafe { dlopen(c"libnvinfer.so.10".as_ptr(), RTLD_LAZY) };
        let _g1 = DlGuard(nvinfer);
        let parser = unsafe { dlopen(c"libnvonnxparser.so.10".as_ptr(), RTLD_LAZY) };
        let _g2 = DlGuard(parser);
        probe.tensorrt_libs = !nvinfer.is_null() && !parser.is_null();
    }

    // 2. AMD KFD sysfs topology + HIP runtime (libamdhip64) + MIGraphX runtime libs.
    let mut kfd_nodes = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/kfd/kfd/topology/nodes") {
        let mut nodes: Vec<_> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_str()?.parse::<u32>().ok()?;
                Some((name, e.path()))
            })
            .collect();
        nodes.sort_by_key(|(id, _)| *id);
        for (_, node_dir) in nodes {
            if let Ok(props) = fs::read_to_string(node_dir.join("properties"))
                && let Some(parsed) = parse_kfd_node_properties(&props)
            {
                kfd_nodes.push(parsed);
            }
        }
    }

    let hip_candidates = [c"libamdhip64.so.7", c"libamdhip64.so.6", c"libamdhip64.so"];
    for cand in hip_candidates {
        // SAFETY: Static NUL-terminated library name; POSIX dlopen never searches CWD.
        let hip_lib = unsafe { dlopen(cand.as_ptr(), RTLD_LAZY) };
        if !hip_lib.is_null() {
            let _guard = DlGuard(hip_lib);
            let (ver, gpus, note) = query_hip_runtime(
                |name| {
                    // SAFETY: Valid handle from dlopen and NUL-terminated symbol name.
                    unsafe { dlsym(hip_lib, name.as_ptr()) }.cast_const()
                },
                &kfd_nodes,
            );
            probe.hip_runtime = ver;
            probe.amd_driver_note = note;
            if ver.is_some() || !gpus.is_empty() {
                probe.amd_present = true;
            }
            probe.amd_gpus = gpus;
            break;
        }
    }

    let colocated_migraphx = runtime_dir.is_some_and(|dir| {
        dir.is_absolute()
            && (dir.join("libmigraphx_c.so").is_file()
                || dir.join("libmigraphx_c.so.2").is_file()
                || dir.join("libmigraphx.so").is_file())
    });
    if colocated_migraphx {
        probe.migraphx_libs = true;
    } else {
        for cand in [
            c"libmigraphx_c.so.2",
            c"libmigraphx_c.so",
            c"libmigraphx.so",
        ] {
            // SAFETY: Static NUL-terminated library name.
            let h = unsafe { dlopen(cand.as_ptr(), RTLD_LAZY) };
            if !h.is_null() {
                let _g = DlGuard(h);
                probe.migraphx_libs = true;
                break;
            }
        }
    }

    // 3. Intel OpenVINO GPU plugin discovery and Linux Level Zero / OpenCL GPU runtime check.
    probe.openvino_plugin = find_openvino_plugin(
        std::env::var_os("RESOGLIDE_OPENVINO_EP"),
        runtime_dir,
        &[
            "libonnxruntime_providers_openvino_plugin.so",
            "libonnxruntime_providers_openvino.so",
        ],
    );
    let has_render_node = fs::read_dir("/dev/dri").ok().is_some_and(|entries| {
        entries.flatten().any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("renderD"))
        })
    });
    if has_render_node && !probe.intel_gpus.is_empty() {
        for cand in [c"libze_loader.so.1", c"libOpenCL.so.1"] {
            // SAFETY: Static NUL-terminated library name.
            let h = unsafe { dlopen(cand.as_ptr(), RTLD_LAZY) };
            if !h.is_null() {
                let _g = DlGuard(h);
                probe.openvino_gpu_runtime = true;
                break;
            }
        }
    }

    let mut parts = Vec::new();
    if let Some(summary) = format_gpus(&probe.gpus) {
        parts.push(summary);
    }
    if let Some(summary) = format_amd_gpus(&probe.amd_gpus) {
        parts.push(summary);
    }
    if let Some(summary) = format_intel_gpus(&probe.intel_gpus) {
        parts.push(summary);
    }
    if parts.is_empty() && !vendors.is_empty() {
        vendors.sort_by_key(|v| !v.eq_ignore_ascii_case("0x10de"));
        parts.push(format!("PCI display {}", vendors.join(" + ")));
    }
    if !parts.is_empty() {
        probe.adapter = Some(parts.join("; "));
    }

    probe
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub(crate) fn probe(runtime_dir: Option<&Path>) -> Probe {
    use std::ffi::c_void;

    // Win32 DISPLAY_DEVICEW (wingdi.h). Fallback when DXGI enumeration is unavailable.
    #[repr(C)]
    struct Display {
        size: u32,
        name: [u16; 32],
        description: [u16; 128],
        flags: u32,
        id: [u16; 128],
        key: [u16; 128],
    }
    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }
    // Frozen DXGI_ADAPTER_DESC1 ABI (dxgi.h, Windows 7+ x64).
    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid_low: u32,
        adapter_luid_high: i32,
        flags: u32,
    }

    const DISPLAY_DEVICE_MIRRORING_DRIVER: u32 = 0x0000_0008;
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 0x0000_0002;
    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumDisplayDevicesW(
            name: *const u16,
            index: u32,
            device: *mut Display,
            flags: u32,
        ) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *const c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    struct LibGuard(*mut c_void);
    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Handle came from a successful LoadLibraryExW call.
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }

    struct ComGuard(*mut c_void);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
                // SAFETY: Valid COM object pointer; IUnknown::Release is vtable slot 2.
                unsafe {
                    let vtbl = *(self.0 as *const *const *const c_void);
                    let release: ReleaseFn = std::mem::transmute(*vtbl.add(2));
                    let _ = release(self.0);
                }
            }
        }
    }

    let utf16_str = |buf: &[u16]| {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end]).trim().to_string()
    };

    let mut probe = Probe::default();

    // 1. Enumerate DXGI adapters in exact IDXGIFactory1::EnumAdapters1 order (= DirectML device_id).
    let dxgi_name: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
    // SAFETY: LOAD_LIBRARY_SEARCH_SYSTEM32 restricts lookup to System32 only.
    let dxgi_lib = unsafe {
        LoadLibraryExW(
            dxgi_name.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if !dxgi_lib.is_null() {
        let _dxgi_guard = LibGuard(dxgi_lib);
        type CreateFactory1 = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        type EnumAdapters1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        // SAFETY: CreateDXGIFactory1 follows the stable DXGI 1.1 C ABI.
        let sym = unsafe { GetProcAddress(dxgi_lib, c"CreateDXGIFactory1".as_ptr()) };
        if !sym.is_null() {
            let create_factory: CreateFactory1 = unsafe { std::mem::transmute(sym) };
            let mut factory: *mut c_void = std::ptr::null_mut();
            let hr = unsafe { create_factory(&IID_IDXGIFACTORY1, &mut factory) };
            if hr >= 0 && !factory.is_null() {
                let _factory_guard = ComGuard(factory);
                let vtbl = unsafe { *(factory as *const *const *const c_void) };
                // IDXGIFactory1::EnumAdapters1 is vtable slot 12.
                let enum_adapters1: EnumAdapters1 = unsafe { std::mem::transmute(*vtbl.add(12)) };
                for idx in 0..16u32 {
                    let mut adapter: *mut c_void = std::ptr::null_mut();
                    let ahr = unsafe { enum_adapters1(factory, idx, &mut adapter) };
                    if ahr == DXGI_ERROR_NOT_FOUND || ahr < 0 || adapter.is_null() {
                        break;
                    }
                    let _adapter_guard = ComGuard(adapter);
                    let avtbl = unsafe { *(adapter as *const *const *const c_void) };
                    // IDXGIAdapter1::GetDesc1 is vtable slot 10.
                    let get_desc1: GetDesc1 = unsafe { std::mem::transmute(*avtbl.add(10)) };
                    let mut desc: DxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
                    if unsafe { get_desc1(adapter, &mut desc) } >= 0 {
                        let name = utf16_str(&desc.description);
                        let item = DxgiAdapter {
                            id: idx as i32,
                            name: if name.is_empty() {
                                format!("DXGI adapter {idx}")
                            } else {
                                name
                            },
                            vendor_id: desc.vendor_id,
                            device_id: desc.device_id,
                            dedicated_vram_bytes: desc.dedicated_video_memory as u64,
                            shared_mem_bytes: desc.shared_system_memory as u64,
                            software: (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0,
                        };
                        if item.is_hardware() {
                            match item.vendor_id {
                                VENDOR_NVIDIA => probe.nvidia_present = true,
                                VENDOR_AMD => probe.amd_present = true,
                                VENDOR_INTEL => probe.intel_present = true,
                                _ => {}
                            }
                        }
                        probe.dxgi_adapters.push(item);
                    }
                }
            } else {
                probe.dxgi_note = Some(format!("CreateDXGIFactory1 failed (0x{:08x})", hr as u32));
            }
        }
    } else {
        probe.dxgi_note = Some("dxgi.dll unavailable".into());
    }

    // 2. Display fallback if DXGI returned no hardware adapters.
    let mut descriptions = Vec::new();
    for index in 0..32u32 {
        let mut display = Display {
            size: std::mem::size_of::<Display>() as u32,
            name: [0; 32],
            description: [0; 128],
            flags: 0,
            id: [0; 128],
            key: [0; 128],
        };
        // SAFETY: null selects display adapters and size describes the writable structure.
        if unsafe { EnumDisplayDevicesW(std::ptr::null(), index, &mut display, 0) } == 0 {
            break;
        }
        if display.flags & DISPLAY_DEVICE_MIRRORING_DRIVER != 0 {
            continue;
        }
        let desc = utf16_str(&display.description);
        let id = utf16_str(&display.id);
        let up_desc = desc.to_ascii_uppercase();
        let up_id = id.to_ascii_uppercase();
        if up_desc.contains("NVIDIA") || up_id.contains("VEN_10DE") {
            probe.nvidia_present = true;
        }
        if up_desc.contains("AMD") || up_desc.contains("RADEON") || up_id.contains("VEN_1002") {
            probe.amd_present = true;
        }
        if up_desc.contains("INTEL") || up_id.contains("VEN_8086") {
            probe.intel_present = true;
        }
        if !desc.is_empty() && !descriptions.contains(&desc) && descriptions.len() < 4 {
            descriptions.push(desc);
        }
    }

    probe.intel_gpus = extract_intel_gpus_from_dxgi(&probe.dxgi_adapters);
    probe.openvino_gpu_runtime = !probe.intel_gpus.is_empty();
    probe.openvino_plugin = find_openvino_plugin(
        std::env::var_os("RESOGLIDE_OPENVINO_EP"),
        runtime_dir,
        &[
            "onnxruntime_providers_openvino_plugin.dll",
            "onnxruntime_providers_openvino.dll",
        ],
    );

    // 3. Query NVIDIA CUDA Driver API (System32 only).
    let nvcuda: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
    // SAFETY: LOAD_LIBRARY_SEARCH_SYSTEM32 restricts lookup to System32 only.
    let cuda_lib = unsafe {
        LoadLibraryExW(
            nvcuda.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if !cuda_lib.is_null() {
        let _guard = LibGuard(cuda_lib);
        let (driver, gpus, note) = query_cuda_driver(|name| {
            // SAFETY: Valid handle from LoadLibraryExW and NUL-terminated ASCII symbol name.
            unsafe { GetProcAddress(cuda_lib, name.as_ptr()) }
        });
        probe.cuda_driver = driver;
        probe.driver_note = note;
        if driver.is_some() || !gpus.is_empty() {
            probe.nvidia_present = true;
        }
        probe.gpus = gpus;
    }

    // Build concise adapter summary combining CUDA details and non-NVIDIA DXGI hardware adapters.
    let mut parts = Vec::new();
    if let Some(summary) = format_gpus(&probe.gpus) {
        parts.push(summary);
    }
    let non_nv: Vec<_> = if probe.gpus.is_empty() {
        probe.dxgi_adapters.clone()
    } else {
        probe
            .dxgi_adapters
            .iter()
            .filter(|a| a.vendor_id != VENDOR_NVIDIA)
            .cloned()
            .collect()
    };
    if let Some(dxgi_summary) = format_dxgi_adapters(&non_nv) {
        parts.push(dxgi_summary);
    }
    if parts.is_empty() && !descriptions.is_empty() {
        descriptions.sort_by_key(|d| !d.to_ascii_uppercase().contains("NVIDIA"));
        parts.push(descriptions.join("; "));
    }
    if !parts.is_empty() {
        probe.adapter = Some(parts.join("; "));
    }

    let path_dirs = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .unwrap_or_default();
    probe.tensorrt_libs = has_trt_files_in_dirs(
        runtime_dir,
        path_dirs,
        &["nvinfer_10.dll", "nvonnxparser_10.dll"],
    );

    probe
}

#[cfg(not(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "x86_64")
)))]
pub(crate) fn probe(_runtime_dir: Option<&Path>) -> Probe {
    Probe::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, c_void};

    #[test]
    fn gpu_capabilities_distinguish_gtx_and_rtx_architectures() {
        let kepler = NvidiaGpu {
            id: 0,
            name: "NVIDIA GeForce GTX 760".into(),
            cc: (3, 0),
            vram_bytes: 2048 << 20,
        };
        assert!(!kepler.supports_cuda12());
        assert!(!kepler.supports_tensorrt10());
        assert!(!kepler.has_tensor_cores());

        let low_vram = NvidiaGpu {
            id: 0,
            name: "NVIDIA GeForce GTX 950".into(),
            cc: (5, 2),
            vram_bytes: 512 << 20,
        };
        assert!(!low_vram.supports_cuda12());

        let pascal = NvidiaGpu {
            id: 0,
            name: "NVIDIA GeForce GTX 1080 Ti".into(),
            cc: (6, 1),
            vram_bytes: 11264 << 20,
        };
        assert!(pascal.supports_cuda12());
        assert!(!pascal.supports_tensorrt10());
        assert!(!pascal.has_tensor_cores());

        let turing_gtx = NvidiaGpu {
            id: 0,
            name: "NVIDIA GeForce GTX 1660 SUPER".into(),
            cc: (7, 5),
            vram_bytes: 6144 << 20,
        };
        assert!(turing_gtx.supports_cuda12());
        assert!(turing_gtx.supports_tensorrt10());
        assert!(!turing_gtx.has_tensor_cores());

        let ada_rtx = NvidiaGpu {
            id: 1,
            name: "NVIDIA GeForce RTX 4070".into(),
            cc: (8, 9),
            vram_bytes: 12288 << 20,
        };
        assert!(ada_rtx.supports_cuda12());
        assert!(ada_rtx.supports_tensorrt10());
        assert!(ada_rtx.has_tensor_cores());
    }

    #[test]
    fn mocked_cuda_driver_api_enumerates_multi_gpu_and_handles_errors() {
        unsafe extern "system" fn ok_init(_: u32) -> i32 {
            0
        }
        unsafe extern "system" fn fail_init(_: u32) -> i32 {
            100
        }
        unsafe extern "system" fn driver_ver(out: *mut i32) -> i32 {
            unsafe { *out = 12080 };
            0
        }
        unsafe extern "system" fn dev_count(out: *mut i32) -> i32 {
            unsafe { *out = 2 };
            0
        }
        unsafe extern "system" fn dev_get(out: *mut i32, ordinal: i32) -> i32 {
            unsafe { *out = ordinal };
            0
        }
        unsafe extern "system" fn dev_name(buf: *mut u8, len: i32, dev: i32) -> i32 {
            let name = if dev == 0 {
                b"NVIDIA GeForce GTX 1660 SUPER\0".as_slice()
            } else {
                b"NVIDIA GeForce RTX 4090\0".as_slice()
            };
            let n = name.len().min(len as usize);
            unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), buf, n) };
            0
        }
        unsafe extern "system" fn dev_attr(out: *mut i32, attr: i32, dev: i32) -> i32 {
            let val = match (dev, attr) {
                (0, 75) => 7,
                (0, 76) => 5,
                (1, 75) => 8,
                (1, 76) => 9,
                _ => 0,
            };
            unsafe { *out = val };
            0
        }
        unsafe extern "system" fn dev_mem(out: *mut usize, dev: i32) -> i32 {
            let mib: usize = if dev == 0 { 6144 } else { 24576 };
            unsafe { *out = mib << 20 };
            0
        }

        let (ver, gpus, note) = query_cuda_driver(|name: &CStr| match name.to_bytes() {
            b"cuInit" => ok_init as *const c_void,
            b"cuDriverGetVersion" => driver_ver as *const c_void,
            b"cuDeviceGetCount" => dev_count as *const c_void,
            b"cuDeviceGet" => dev_get as *const c_void,
            b"cuDeviceGetName" => dev_name as *const c_void,
            b"cuDeviceGetAttribute" => dev_attr as *const c_void,
            b"cuDeviceTotalMem_v2" => dev_mem as *const c_void,
            _ => std::ptr::null(),
        });
        assert_eq!(ver, Some(12080));
        assert!(note.is_none());
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce GTX 1660 SUPER");
        assert!(!gpus[0].has_tensor_cores());
        assert_eq!(gpus[1].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[1].vram_mib(), 24576);
        assert!(gpus[1].has_tensor_cores());
        let summary = format_gpus(&gpus).unwrap();
        assert!(summary.contains("gpu0:") && summary.contains("gpu1:"));

        let (ver, gpus, note) = query_cuda_driver(|name: &CStr| match name.to_bytes() {
            b"cuInit" => fail_init as *const c_void,
            _ => std::ptr::null(),
        });
        assert_eq!(ver, None);
        assert!(gpus.is_empty());
        assert_eq!(note.as_deref(), Some("cuInit error 100"));

        let (_, _, missing) = query_cuda_driver(|_| std::ptr::null());
        assert!(missing.unwrap().contains("cuInit"));
    }

    #[test]
    fn trt_file_lookup_requires_absolute_directories() {
        let dir = tempfile::tempdir().unwrap();
        let names = ["nvinfer_10.dll", "nvonnxparser_10.dll"];
        assert!(!has_trt_files_in_dirs(Some(dir.path()), [], &names));
        std::fs::write(dir.path().join(names[0]), []).unwrap();
        assert!(!has_trt_files_in_dirs(Some(dir.path()), [], &names));
        std::fs::write(dir.path().join(names[1]), []).unwrap();
        assert!(has_trt_files_in_dirs(Some(dir.path()), [], &names));
        assert!(!has_trt_files_in_dirs(
            None,
            [std::path::PathBuf::from(".")],
            &names
        ));
    }

    #[test]
    fn dxgi_adapter_filters_software_and_ranks_discrete_vs_integrated() {
        let software = DxgiAdapter {
            id: 2,
            name: "Microsoft Basic Render Driver".into(),
            vendor_id: VENDOR_MICROSOFT,
            device_id: 0x008c,
            dedicated_vram_bytes: 0,
            shared_mem_bytes: 8192 << 20,
            software: true,
        };
        assert!(!software.is_hardware());
        assert!(!software.supports_directml());

        let disguised_sw = DxgiAdapter {
            id: 3,
            name: "Virtual AMD Adapter".into(),
            vendor_id: VENDOR_AMD,
            device_id: 0x1000,
            dedicated_vram_bytes: 4096 << 20,
            shared_mem_bytes: 4096 << 20,
            software: true,
        };
        assert!(!disguised_sw.is_hardware());
        assert!(!disguised_sw.supports_directml());

        let amd_dgpu = DxgiAdapter {
            id: 0,
            name: "AMD Radeon RX 7800 XT".into(),
            vendor_id: VENDOR_AMD,
            device_id: 0x747e,
            dedicated_vram_bytes: 16384 << 20,
            shared_mem_bytes: 16384 << 20,
            software: false,
        };
        assert!(amd_dgpu.is_hardware() && amd_dgpu.is_discrete() && amd_dgpu.supports_directml());
        assert_eq!(amd_dgpu.effective_mem_mib(), 16384);

        let intel_igpu = DxgiAdapter {
            id: 1,
            name: "Intel(R) Iris(R) Xe Graphics".into(),
            vendor_id: VENDOR_INTEL,
            device_id: 0x9a49,
            dedicated_vram_bytes: 128 << 20,
            shared_mem_bytes: 8192 << 20,
            software: false,
        };
        assert!(
            intel_igpu.is_hardware() && !intel_igpu.is_discrete() && intel_igpu.supports_directml()
        );
        assert_eq!(intel_igpu.shared_mib(), 8192);
        assert_eq!(intel_igpu.effective_mem_mib(), 128 + 4096);

        let tiny = DxgiAdapter {
            id: 4,
            name: "Intel Basic Display".into(),
            vendor_id: VENDOR_INTEL,
            device_id: 0x0001,
            dedicated_vram_bytes: 128 << 20,
            shared_mem_bytes: 512 << 20,
            software: false,
        };
        assert!(!tiny.supports_directml());

        let list = [amd_dgpu, intel_igpu, software];
        let intel = extract_intel_gpus_from_dxgi(&list);
        assert_eq!(intel.len(), 1);
        assert_eq!(intel[0].index, 0);
        assert!(!intel[0].discrete);
        let summary = format_dxgi_adapters(&list).unwrap();
        assert!(summary.contains("dml0: AMD Radeon RX 7800 XT (dGPU"));
        assert!(summary.contains("dml1: Intel(R) Iris(R) Xe Graphics (iGPU"));
        assert!(!summary.contains("Microsoft Basic Render"));
    }

    #[test]
    fn linux_kfd_and_hip_runtime_probe_and_migraphx_eligibility() {
        assert_eq!(decode_kfd_gfx_version(110000).as_deref(), Some("gfx1100"));
        assert_eq!(decode_kfd_gfx_version(100300).as_deref(), Some("gfx1030"));
        assert_eq!(decode_kfd_gfx_version(110500).as_deref(), Some("gfx1150"));
        assert_eq!(decode_kfd_gfx_version(90010).as_deref(), Some("gfx90a"));
        assert_eq!(decode_kfd_gfx_version(120001).as_deref(), Some("gfx1201"));
        assert_eq!(decode_kfd_gfx_version(0), None);

        // CPU KFD node (simd_count 0) is skipped.
        assert_eq!(
            parse_kfd_node_properties("cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n"),
            None
        );
        assert_eq!(
            parse_kfd_node_properties(
                "cpu_cores_count 0\nsimd_count 192\ngfx_target_version 110000\nlocation_id 768\n"
            ),
            Some((768, "gfx1100".into(), false))
        );
        assert_eq!(
            parse_kfd_node_properties(
                "cpu_cores_count 0\nsimd_count 32\ngfx_target_version 110500\nlocation_id 1024\n"
            ),
            Some((1024, "gfx1150".into(), true))
        );

        let rdna3 = AmdLinuxGpu {
            id: 0,
            name: "AMD Radeon RX 7900 XTX".into(),
            gcn_arch: "gfx1100:sramecc-:xnack-".into(),
            vram_bytes: 24576 << 20,
            integrated: false,
        };
        assert!(rdna3.supports_migraphx());

        let apu = AmdLinuxGpu {
            id: 1,
            name: "AMD Radeon 890M".into(),
            gcn_arch: "gfx1150".into(),
            vram_bytes: 2048 << 20,
            integrated: true,
        };
        assert!(apu.supports_migraphx());

        let rdna1 = AmdLinuxGpu {
            id: 0,
            name: "AMD Radeon RX 5700 XT".into(),
            gcn_arch: "gfx1010".into(),
            vram_bytes: 8192 << 20,
            integrated: false,
        };
        assert!(!rdna1.supports_migraphx());

        let low_vram = AmdLinuxGpu {
            id: 0,
            name: "AMD Radeon RX 6400".into(),
            gcn_arch: "gfx1032".into(),
            vram_bytes: 512 << 20,
            integrated: false,
        };
        assert!(!low_vram.supports_migraphx());

        unsafe extern "C" fn ok_hip_init(_: u32) -> i32 {
            0
        }
        unsafe extern "C" fn fail_hip_init(_: u32) -> i32 {
            100
        }
        unsafe extern "C" fn hip_ver(out: *mut i32) -> i32 {
            unsafe { *out = 70253150 };
            0
        }
        unsafe extern "C" fn hip_count(out: *mut i32) -> i32 {
            unsafe { *out = 1 };
            0
        }
        unsafe extern "C" fn hip_name(buf: *mut u8, len: i32, _: i32) -> i32 {
            let name = b"AMD Radeon RX 7900 XT\0";
            let n = name.len().min(len as usize);
            unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), buf, n) };
            0
        }
        unsafe extern "C" fn hip_mem(out: *mut usize, _: i32) -> i32 {
            unsafe { *out = 20480 << 20 };
            0
        }

        let kfd = vec![(768, "gfx1100".into(), false)];
        let (ver, gpus, note) = query_hip_runtime(
            |name: &CStr| match name.to_bytes() {
                b"hipInit" => ok_hip_init as *const c_void,
                b"hipRuntimeGetVersion" => hip_ver as *const c_void,
                b"hipGetDeviceCount" => hip_count as *const c_void,
                b"hipDeviceGetName" => hip_name as *const c_void,
                b"hipDeviceTotalMem" => hip_mem as *const c_void,
                _ => std::ptr::null(),
            },
            &kfd,
        );
        assert_eq!(ver, Some(70253150));
        assert!(note.is_none());
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].gcn_arch, "gfx1100");
        assert!(gpus[0].supports_migraphx());
        assert!(
            format_amd_gpus(&gpus)
                .unwrap()
                .contains("hip0: AMD Radeon RX 7900 XT")
        );

        let (_, _, err_note) = query_hip_runtime(
            |name: &CStr| match name.to_bytes() {
                b"hipInit" => fail_hip_init as *const c_void,
                _ => std::ptr::null(),
            },
            &kfd,
        );
        assert_eq!(err_note.as_deref(), Some("hipInit error 100"));

        assert!(is_discrete_intel_pci(0x56a0)); // Arc A770
        assert!(is_discrete_intel_pci(0xe20b)); // Arc B580
        assert!(!is_discrete_intel_pci(0x9a49)); // Iris Xe iGPU
        let intel = [IntelGpu {
            index: 0,
            name: "Intel Arc GPU".into(),
            device_id: 0x56a0,
            discrete: true,
            vram_bytes: 0,
        }];
        assert!(
            format_intel_gpus(&intel)
                .unwrap()
                .contains("intel0: Intel Arc GPU")
        );
    }

    #[test]
    fn openvino_plugin_lookup_and_runtime_profiles() {
        let dir = tempfile::tempdir().unwrap();
        let names = ["onnxruntime_providers_openvino_plugin.dll"];
        assert_eq!(find_openvino_plugin(None, Some(dir.path()), &names), None);
        let sub = dir.path().join("openvino");
        std::fs::create_dir(&sub).unwrap();
        let plugin = sub.join(names[0]);
        std::fs::write(&plugin, []).unwrap();
        assert_eq!(
            find_openvino_plugin(None, Some(dir.path()), &names),
            Some(plugin.clone())
        );
        // Relative override is rejected.
        assert_eq!(
            find_openvino_plugin(Some("relative.dll".into()), Some(dir.path()), &names),
            None
        );
        // Absolute override wins.
        assert_eq!(
            find_openvino_plugin(Some(plugin.clone().into()), None, &names),
            Some(plugin)
        );

        let dml_probe = Probe {
            dxgi_adapters: vec![DxgiAdapter {
                id: 0,
                name: "AMD Radeon RX 7800 XT".into(),
                vendor_id: VENDOR_AMD,
                device_id: 0x747e,
                dedicated_vram_bytes: 16384 << 20,
                shared_mem_bytes: 16384 << 20,
                software: false,
            }],
            ..Probe::default()
        };
        assert_eq!(
            dml_probe.runtime_profile(true, false),
            RuntimeProfile::WindowsDirectMl
        );
        assert_eq!(
            dml_probe.runtime_profile(false, true),
            RuntimeProfile::Default
        );

        let mgx_probe = Probe {
            amd_gpus: vec![AmdLinuxGpu {
                id: 0,
                name: "AMD Radeon RX 7900 XTX".into(),
                gcn_arch: "gfx1100".into(),
                vram_bytes: 24576 << 20,
                integrated: false,
            }],
            ..Probe::default()
        };
        assert_eq!(
            mgx_probe.runtime_profile(false, true),
            RuntimeProfile::LinuxMiGraphX
        );
    }
}
