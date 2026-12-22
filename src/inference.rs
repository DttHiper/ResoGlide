pub(crate) mod precision;
use crate::{
    Result, checkpoint,
    media::{Image, bounded},
    provider::Config,
};
use ort::{
    ep::{
        ArenaExtendStrategy, CUDA, CoreML, DirectML, ExecutionProviderDispatch, OpenVINO, TensorRT,
        cuda::ConvAlgorithmSearch,
    },
    session::Session,
    value::TensorRef,
};
use sha2::{Digest, Sha256};

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const MAX_TRT_CACHE_BYTES: u64 = 1024 << 20;
const MAX_TRT_CACHE_FILES: usize = 8;
const MIN_TRT_FREE_SPACE: u64 = 512 << 20;

#[derive(Debug)]
pub struct ModelError(pub(crate) String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

pub fn model(path: &Path) -> Result<Vec<u8>> {
    Ok(crate::models::load(path, None)?.bytes)
}

pub fn session(bytes: &[u8], coreml: bool, dir: &Path) -> Result<Session> {
    build_session(
        bytes,
        if coreml {
            Config::CoreMl { fixed: false }
        } else {
            Config::Cpu
        },
        dir,
    )
}

fn trt_workspace_mib(vram_mib: u32) -> usize {
    if vram_mib > 0 && vram_mib < 4096 {
        256
    } else {
        512
    }
}

#[allow(clippy::too_many_arguments)]
fn trt_cache_prefix(
    bytes: &[u8],
    driver: u32,
    device: i32,
    vram_mib: u32,
    ws_mib: usize,
    environment: &str,
    shape: precision::Shape,
    fp16: bool,
) -> String {
    let mut hash = Sha256::new();
    hash.update(Sha256::digest(bytes));
    hash.update(environment.as_bytes());
    let digest = format!("{:x}", hash.finalize());
    let mode = if fp16 { "fp16" } else { "fp32" };
    format!(
        "px_ort_{}_d{driver}_g{device}_{vram_mib}m_{mode}_{}_ws{ws_mib}_",
        &digest[..24],
        shape.profile()
    )
}

#[cfg(any(windows, target_os = "linux"))]
fn tensorrt_version() -> Option<i32> {
    #[cfg(target_os = "linux")]
    // SAFETY: Same fixed system SONAME as the hardware probe.
    let lib = unsafe { libloading::Library::new("libnvinfer.so.10").ok()? };
    #[cfg(windows)]
    let lib: libloading::Library = {
        use libloading::os::windows::{
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
        };
        let paths = std::env::var_os("PATH").unwrap_or_default();
        let path = crate::still::runtime_dir()
            .map(Path::to_owned)
            .into_iter()
            .chain(std::env::split_paths(&paths))
            .filter(|path| path.is_absolute())
            .map(|dir| dir.join("nvinfer_10.dll"))
            .find(|p| p.is_file())?;
        // SAFETY: Only the selected absolute path, its directory and Windows system DLLs.
        unsafe {
            Library::load_with_flags(
                path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
            .ok()?
            .into()
        }
    };
    // SAFETY: TensorRT 10 exports this zero-argument C function returning int32_t.
    let version = unsafe {
        lib.get::<unsafe extern "C" fn() -> i32>(c"getInferLibVersion")
            .ok()?()
    };
    (version > 0).then_some(version)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn tensorrt_version() -> Option<i32> {
    None
}

fn engine_prefix(
    bytes: &[u8],
    device: i32,
    vram_mib: u32,
    shape: precision::Shape,
    fp16: bool,
) -> Option<String> {
    static TRT: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let version = (*TRT.get_or_init(tensorrt_version))?;
    let caps = crate::provider::capabilities();
    let gpu = caps.nvidia(device)?;
    let cuda = match crate::still::PACKAGED.get() {
        Some(crate::still::PackagedProvider::Cuda(target)) => Some(target),
        _ => None,
    };
    let mut environment = format!(
        "{}|{cuda:?}|trt{version}|{}|{:?}",
        ort::info(),
        gpu.name,
        gpu.cc
    );
    if let Some(build) = crate::still::TRT_VERSION.get() {
        environment.push_str(&format!("|{build}"));
    }
    if split_x4plus(bytes, shape, fp16) {
        environment.push_str("|x4plus-rrdb8-level1-static");
    }
    Some(trt_cache_prefix(
        bytes,
        caps.cuda_driver(),
        device,
        vram_mib,
        trt_workspace_mib(vram_mib),
        &environment,
        shape,
        fp16,
    ))
}

pub(crate) fn prepare_model_cache(dir: &Path, check_space: bool) -> Option<PathBuf> {
    if dir.exists() {
        let meta = dir.symlink_metadata().ok()?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return None;
        }
    } else {
        std::fs::create_dir_all(dir).ok()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    if dir.symlink_metadata().ok()?.file_type().is_symlink() {
        return None;
    }
    if check_space && fs2::available_space(dir).ok()? < MIN_TRT_FREE_SPACE {
        return None;
    }
    prune_trt_cache(dir, MAX_TRT_CACHE_BYTES, MAX_TRT_CACHE_FILES);
    Some(dir.to_path_buf())
}

fn is_trt_cache_name(name: &str) -> bool {
    name.starts_with("px_ort")
        || name.ends_with(".engine")
        || name.ends_with(".profile")
        || name.ends_with(".timing")
        || name.ends_with(".blob")
        || name.ends_with(".cl_cache")
        || name.ends_with(".mxr")
}

fn prune_trt_cache(dir: &Path, max_bytes: u64, max_files: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = path.symlink_metadata() else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_trt_cache_name(name) {
            continue;
        }
        let modified = meta.modified().unwrap_or(UNIX_EPOCH);
        files.push((modified, meta.len(), path));
    }
    files.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut kept_files = 0usize;
    let mut kept_bytes = 0u64;
    for (_, len, path) in files {
        if kept_files < max_files && kept_bytes.saturating_add(len) <= max_bytes {
            kept_files += 1;
            kept_bytes = kept_bytes.saturating_add(len);
        } else {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(crate) fn purge_trt_cache_prefix(dir: &Path, prefix: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = path.symlink_metadata() else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with(prefix))
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(crate) fn migraphx_cache_file(
    bytes: &[u8],
    hip_ver: i32,
    device: i32,
    vram_mib: u32,
    shape: precision::Shape,
    tuned: bool,
) -> String {
    let digest = format!("{:x}", Sha256::digest(bytes));
    let hash16 = &digest[..16];
    format!(
        "px_ort1232_hip{hip_ver}_g{device}_{vram_mib}m_{hash16}_fp32_{}{}.mxr",
        shape.profile(),
        if tuned { "_tuned" } else { "" }
    )
}

pub(crate) fn invalidate_migraphx_cache(
    bytes: &[u8],
    device: i32,
    vram_mib: u32,
    shape: precision::Shape,
    tuned: bool,
) {
    let Some(dir) = crate::still::migraphx_cache_dir() else {
        return;
    };
    let name = migraphx_cache_file(
        bytes,
        crate::provider::capabilities().hip_runtime(),
        device,
        vram_mib,
        shape,
        tuned,
    );
    let path = dir.join(name);
    if path
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_file())
    {
        let _ = std::fs::remove_file(path);
    }
}

pub(crate) fn invalidate_trt_cache(
    bytes: &[u8],
    device: i32,
    vram_mib: u32,
    shape: precision::Shape,
    fp16: bool,
) {
    if let Some(dir) = crate::still::trt_cache_dir()
        && dir.symlink_metadata().is_ok_and(|m| m.is_dir())
        && let Some(prefix) = engine_prefix(bytes, device, vram_mib, shape, fp16)
    {
        purge_trt_cache_prefix(dir, &prefix);
    }
}

fn split_x4plus(bytes: &[u8], shape: precision::Shape, fp16: bool) -> bool {
    cfg!(windows)
        && !fp16
        && shape == precision::Shape::Tile
        && crate::models::find("x4plus").is_some_and(|m| m.bytes == bytes.len() as u64)
}

// Only the pinned opset 17 export. Give ORT an exact identity boundary
// (Neg twice) after RRDB 8. Excluding Neg and requiring 500 nodes keeps
// the small, precision-sensitive prefix on CUDA FP32. The larger suffix
// qualifies for TensorRT. Neither the weights nor the on-disk graph change.
fn partition_x4plus(bytes: &[u8]) -> Result<Vec<u8>> {
    let model = crate::models::find("x4plus").ok_or("Missing x4plus")?;
    if bytes.len() as u64 != model.bytes || format!("{:x}", Sha256::digest(bytes)) != model.hash {
        return Err("Unexpected x4plus graph".into());
    }
    // GraphProto length grows by 46 bytes. Replace only the eighth
    // residual Add node and feed its original consumers through the boundary.
    let mut graph = Vec::with_capacity(bytes.len() + 46);
    graph.extend_from_slice(&bytes[..20]);
    graph.extend_from_slice(b"\x94\xc1\xfc\x1f");
    graph.extend_from_slice(&bytes[24..78966]);
    graph.extend_from_slice(b"S\n\x19/body/body.7/Mul_output_0\n\x19/body/body.6/Add_output_0\x12\x04orig\x1a\x10/body/body.7/Add\"\x03Add");
    graph.extend_from_slice(b"\n\x15\n\x04orig\x12\x08negative\"\x03Neg\n*\n\x08negative\x12\x19/body/body.7/Add_output_0\"\x03Neg");
    graph.extend_from_slice(&bytes[79071..]);
    if format!("{:x}", Sha256::digest(&graph))
        != "2584064eef185c2a93f95efce011386e77f781ccafe45400f380b62e8c28b9d0"
    {
        return Err("Invalid x4plus partition".into());
    }
    Ok(graph)
}

fn build_cuda_ep(device: i32, mem_limit_mib: u32, tf32: bool) -> ExecutionProviderDispatch {
    CUDA::default()
        .with_device_id(device)
        .with_memory_limit((mem_limit_mib as usize) << 20)
        .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
        .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
        .with_conv_max_workspace(false)
        .with_tf32(tf32)
        .build()
        .error_on_failure()
}

#[cfg(all(
    any(target_os = "windows", target_os = "linux"),
    target_arch = "x86_64"
))]
fn ort_status_to_result(status: ort::sys::OrtStatusPtr) -> Result<()> {
    if status.0.is_null() {
        return Ok(());
    }
    let api = ort::api();
    // SAFETY: Non-null OrtStatusPtr returned by an OrtApi call; message is valid until ReleaseStatus.
    let msg = unsafe {
        let ptr = (api.GetErrorMessage)(status.0);
        let text = if ptr.is_null() {
            "ONNX Runtime error".to_string()
        } else {
            std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
        };
        (api.ReleaseStatus)(status.0);
        text
    };
    Err(msg.into())
}

#[cfg(all(
    any(target_os = "windows", target_os = "linux"),
    target_arch = "x86_64"
))]
fn append_openvino_plugin_ep(
    builder: &mut ort::session::builder::SessionBuilder,
    plugin_path: &Path,
    gpu_index: u32,
    fixed: bool,
    throttle: bool,
    cache_dir: Option<&Path>,
) -> Result<()> {
    use ort::AsPointer;
    use std::ffi::{CStr, CString};

    let api = ort::api();
    let env = ort::environment::get_environment()?;
    let env_ptr = env.ptr().cast_mut();

    let query_ov_gpu_devices =
        |env_ptr: *const ort::sys::OrtEnv| -> Result<Vec<*const ort::sys::OrtEpDevice>> {
            let mut devices_ptr: *const *const ort::sys::OrtEpDevice = std::ptr::null();
            let mut num_devices: usize = 0;
            // SAFETY: Valid OrtEnv pointer and writable output pointers.
            ort_status_to_result(unsafe {
                (api.GetEpDevices)(env_ptr, &mut devices_ptr, &mut num_devices)
            })?;
            let mut gpus = Vec::new();
            if !devices_ptr.is_null() {
                for i in 0..num_devices {
                    // SAFETY: GetEpDevices guarantees `num_devices` pointers in `devices_ptr`.
                    let ep_dev = unsafe { *devices_ptr.add(i) };
                    if ep_dev.is_null() {
                        continue;
                    }
                    let ep_name = unsafe {
                        let p = (api.EpDevice_EpName)(ep_dev);
                        if p.is_null() {
                            ""
                        } else {
                            CStr::from_ptr(p).to_str().unwrap_or("")
                        }
                    };
                    if ep_name != "OpenVINOExecutionProvider" {
                        continue;
                    }
                    // Strictly filter to GPU devices only; never accept OpenVINO CPU or NPU.
                    let hw_dev = unsafe { (api.EpDevice_Device)(ep_dev) };
                    if hw_dev.is_null() {
                        continue;
                    }
                    let dev_type = unsafe { (api.HardwareDevice_Type)(hw_dev) };
                    if dev_type == ort::sys::OrtHardwareDeviceType::OrtHardwareDeviceType_GPU {
                        gpus.push(ep_dev);
                    }
                }
            }
            Ok(gpus)
        };

    let mut gpu_devices = query_ov_gpu_devices(env_ptr)?;
    if gpu_devices.is_empty() {
        #[cfg(target_os = "windows")]
        let os_path: Vec<u16> = {
            use std::os::windows::ffi::OsStrExt;
            plugin_path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect()
        };
        #[cfg(not(target_os = "windows"))]
        let os_path: CString = {
            use std::os::unix::ffi::OsStrExt;
            CString::new(plugin_path.as_os_str().as_bytes())
                .map_err(|_| "Invalid OpenVINO plugin path")?
        };
        // SAFETY: Trusted absolute path and valid OrtEnv pointer; registration name is static ASCII.
        let reg = unsafe {
            (api.RegisterExecutionProviderLibrary)(
                env_ptr,
                c"OpenVINOExecutionProvider".as_ptr(),
                os_path.as_ptr(),
            )
        };
        ort_status_to_result(reg)?;
        gpu_devices = query_ov_gpu_devices(env_ptr)?;
    }

    let Some(&selected) = gpu_devices
        .get(gpu_index as usize)
        .or_else(|| gpu_devices.first())
    else {
        return Err("OpenVINO plugin registered no compatible GPU devices".into());
    };

    let mut kv: Vec<(CString, CString)> = vec![
        (CString::new("precision")?, CString::new("FP32")?),
        (CString::new("num_streams")?, CString::new("1")?),
        (
            CString::new("enable_opencl_throttling")?,
            CString::new(if throttle { "true" } else { "false" })?,
        ),
        (
            CString::new("disable_dynamic_shapes")?,
            CString::new(if fixed { "true" } else { "false" })?,
        ),
    ];
    if let Some(dir) = cache_dir.and_then(|d| d.to_str()) {
        kv.push((CString::new("cache_dir")?, CString::new(dir)?));
    }
    let keys: Vec<*const std::ffi::c_char> = kv.iter().map(|(k, _)| k.as_ptr()).collect();
    let vals: Vec<*const std::ffi::c_char> = kv.iter().map(|(_, v)| v.as_ptr()).collect();
    // SAFETY: `selected` is a live OrtEpDevice from `env_ptr`, and key/value CStrings outlive the call.
    ort_status_to_result(unsafe {
        (api.SessionOptionsAppendExecutionProvider_V2)(
            builder.ptr_mut(),
            env_ptr,
            &selected,
            1,
            keys.as_ptr(),
            vals.as_ptr(),
            keys.len(),
        )
    })
}

#[cfg(not(all(
    any(target_os = "windows", target_os = "linux"),
    target_arch = "x86_64"
)))]
fn append_openvino_plugin_ep(
    _builder: &mut ort::session::builder::SessionBuilder,
    _plugin_path: &Path,
    _gpu_index: u32,
    _fixed: bool,
    _throttle: bool,
    _cache_dir: Option<&Path>,
) -> Result<()> {
    Err("OpenVINO plugin execution provider unsupported on this target".into())
}

// ORT 1.23 adds FP8 and arena fields missing from the rc.11 Rust bindings.
// Match OrtMIGraphXProviderOptions from onnxruntime_c_api.h for API version 23.
#[repr(C)]
struct MiGraphXOptions {
    device_id: i32,
    fp16: i32,
    fp8: i32,
    int8: i32,
    native_calibration: i32,
    calibration_table: *const std::ffi::c_char,
    save: i32,
    save_path: *const std::ffi::c_char,
    load: i32,
    load_path: *const std::ffi::c_char,
    exhaustive_tune: bool,
    mem_limit: usize,
    arena_strategy: i32,
}

const _: () = {
    assert!(ort::sys::ORT_API_VERSION == 23);
    assert!(size_of::<MiGraphXOptions>() == 88);
    assert!(std::mem::offset_of!(MiGraphXOptions, save_path) == 40);
    assert!(std::mem::offset_of!(MiGraphXOptions, mem_limit) == 72);
};

fn append_migraphx(
    builder: &mut ort::session::builder::SessionBuilder,
    device_id: i32,
    save: Option<&std::ffi::CStr>,
    load: Option<&std::ffi::CStr>,
    exhaustive_tune: bool,
) -> Result<()> {
    use ort::AsPointer;
    use std::{ffi::CStr, ptr};
    let options = MiGraphXOptions {
        device_id,
        fp16: 0,
        fp8: 0,
        int8: 0,
        native_calibration: 0,
        calibration_table: ptr::null(),
        save: save.is_some().into(),
        save_path: save.map_or(ptr::null(), CStr::as_ptr),
        load: load.is_some().into(),
        load_path: load.map_or(ptr::null(), CStr::as_ptr),
        exhaustive_tune,
        mem_limit: usize::MAX,
        arena_strategy: 0,
    };
    // SAFETY: The v23 C layout is checked above. Both path strings live through registration.
    unsafe {
        let status = (ort::api().SessionOptionsAppendExecutionProvider_MIGraphX)(
            builder.ptr_mut(),
            ptr::from_ref(&options).cast(),
        );
        ort::error::status_to_result(status)?;
    }
    Ok(())
}

pub(crate) fn build_session(bytes: &[u8], config: Config, dir: &Path) -> Result<Session> {
    build_for_shape(bytes, config, dir, precision::Shape::Tile)
}

pub(crate) fn build_for_shape(
    bytes: &[u8],
    config: Config,
    dir: &Path,
    input: precision::Shape,
) -> Result<Session> {
    build_profile(bytes, config, dir, input, false)
}

pub(crate) fn build_profile(
    bytes: &[u8],
    config: Config,
    dir: &Path,
    input: precision::Shape,
    tuned: bool,
) -> Result<Session> {
    let avail = std::thread::available_parallelism().map_or(3, |n| n.get());
    let intra_threads = match config {
        Config::Cpu => (avail / 2).clamp(2, 6).min(avail),
        _ => avail.min(4),
    };
    let mut builder = Session::builder()?
        .with_intra_threads(intra_threads)?
        .with_inter_threads(1)?
        .with_profiling(dir.join("profile"))?;
    if matches!(
        config,
        Config::CoreMl { fixed: true }
            | Config::TensorRt { .. }
            | Config::Cuda { fixed: true, .. }
            | Config::DirectMl { fixed: true, .. }
            | Config::MiGraphX { fixed: true, .. }
            | Config::OpenVino { fixed: true, .. }
    ) {
        // Fix symbolic axes before partitioning. RIFE uses the padded frame shape.
        let [batch, _, height, width] = input.dims();
        builder = builder
            .with_dimension_override("batch", batch as i64)?
            .with_dimension_override("width", width as i64)?
            .with_dimension_override("height", height as i64)?;
    }
    let mut active_trt_cache: Option<(PathBuf, String)> = None;
    let mut partition = None;
    let mut active_bounded_cache: Option<PathBuf> = None;
    let mut active_migraphx_file: Option<PathBuf> = None;
    match config {
        Config::Cpu => {}
        Config::CoreMl { fixed } => {
            let mut ep = CoreML::default()
                .with_model_format(ort::ep::coreml::ModelFormat::NeuralNetwork)
                .with_compute_units(ort::ep::coreml::ComputeUnits::All)
                .with_static_input_shapes(fixed);
            if fixed
                && let Some(cache_dir) =
                    crate::still::coreml_cache_dir().and_then(|d| prepare_model_cache(&d, true))
                && let Some(cache_str) = cache_dir.to_str()
            {
                ep = ep.with_model_cache_dir(cache_str);
            }
            builder = builder.with_execution_providers([ep.build().error_on_failure()])?;
        }
        Config::Cuda {
            device,
            mem_limit_mib,
            tf32,
            ..
        } => {
            builder =
                builder.with_execution_providers([build_cuda_ep(device, mem_limit_mib, tf32)])?;
        }
        Config::DirectMl { device, .. } => {
            // Compare the default graph with basic rewrites only. This gives
            // DirectML a chance to fuse the original operators itself.
            if tuned {
                builder = builder.with_optimization_level(
                    ort::session::builder::GraphOptimizationLevel::Level1,
                )?;
            }
            // DirectML strictly requires sequential execution and disabled memory pattern optimization.
            builder = builder
                .with_parallel_execution(false)?
                .with_memory_pattern(false)?
                .with_execution_providers([DirectML::default()
                    .with_device_id(device)
                    .build()
                    .error_on_failure()])?;
        }
        Config::MiGraphX {
            device,
            fixed,
            vram_mib,
        } => {
            let mut save = None;
            let mut load = None;
            if fixed
                && let Some(cache_dir) =
                    crate::still::migraphx_cache_dir().and_then(|d| prepare_model_cache(&d, true))
            {
                let file = cache_dir.join(migraphx_cache_file(
                    bytes,
                    crate::provider::capabilities().hip_runtime(),
                    device,
                    vram_mib,
                    input,
                    tuned,
                ));
                if let Some(file_str) = file.to_str() {
                    if file
                        .symlink_metadata()
                        .is_ok_and(|m| m.file_type().is_file())
                    {
                        load = Some(std::ffi::CString::new(file_str)?);
                    } else {
                        save = Some(std::ffi::CString::new(file_str)?);
                    }
                    active_bounded_cache = Some(cache_dir);
                    active_migraphx_file = Some(file);
                }
            }
            append_migraphx(
                &mut builder,
                device,
                save.as_deref(),
                load.as_deref(),
                tuned,
            )?;
        }
        Config::OpenVino {
            gpu_index,
            fixed,
            plugin,
        } => {
            let cache_dir =
                crate::still::ov_cache_dir().and_then(|d| prepare_model_cache(&d, true));
            if let Some(ref d) = cache_dir {
                active_bounded_cache = Some(d.clone());
            }
            if plugin {
                let plugin_path = crate::provider::capabilities()
                    .openvino_plugin()
                    .ok_or("OpenVINO plugin library unavailable")?;
                append_openvino_plugin_ep(
                    &mut builder,
                    plugin_path,
                    gpu_index,
                    fixed,
                    !tuned,
                    cache_dir.as_deref(),
                )?;
            } else {
                // Strictly bind built-in OpenVINO EP to GPU.{index} and FP32 — never CPU or NPU.
                let mut ov = OpenVINO::default()
                    .with_device_type(format!("GPU.{gpu_index}"))
                    .with_precision("FP32")
                    .with_num_streams(1)
                    .with_opencl_throttling(!tuned)
                    .with_dynamic_shapes(!fixed);
                if let Some(cache_str) = cache_dir.as_deref().and_then(|d| d.to_str()) {
                    ov = ov.with_cache_dir(cache_str);
                }
                builder = builder.with_execution_providers([ov.build().error_on_failure()])?;
            }
        }
        Config::TensorRt {
            device,
            vram_mib,
            fp16,
        } => {
            let ws_mib = trt_workspace_mib(vram_mib);
            let shape = format!("input:{}", input.profile());
            let mut trt = TensorRT::default()
                .with_device_id(device)
                .with_fp16(fp16)
                .with_int8(false)
                .with_max_workspace_size(ws_mib << 20)
                .with_context_memory_sharing(true);
            if split_x4plus(bytes, input, fp16) {
                use ort::ep::ArbitrarilyConfigurableExecutionProvider;
                partition = Some(partition_x4plus(bytes)?);
                trt = trt
                    .with_builder_optimization_level(1)
                    .with_min_subgraph_size(500)
                    .with_arbitrary_config("trt_op_types_to_exclude", "Neg");
            } else {
                // The partitioned suffix has static feature maps as inputs.
                // A profile for the original RGB input would miss its cache.
                trt = trt
                    .with_builder_optimization_level(3)
                    .with_profile_min_shapes(&shape)
                    .with_profile_opt_shapes(&shape)
                    .with_profile_max_shapes(&shape);
            }
            if let Some(cache_dir) =
                crate::still::trt_cache_dir().and_then(|d| prepare_model_cache(d, true))
                && let Some(cache_str) = cache_dir.to_str()
                && let Some(prefix) = engine_prefix(bytes, device, vram_mib, input, fp16)
            {
                trt = trt
                    .with_engine_cache(true)
                    .with_engine_cache_path(cache_str)
                    .with_engine_cache_prefix(&prefix);
                active_trt_cache = Some((cache_dir, prefix));
            }
            let cuda = build_cuda_ep(device, crate::provider::cuda_mem_limit_mib(vram_mib), false);
            builder = builder.with_execution_providers([trt.build().error_on_failure(), cuda])?;
        }
    }
    match builder.commit_from_memory(partition.as_deref().unwrap_or(bytes)) {
        Ok(session) => {
            if let Some((cache_dir, _)) = active_trt_cache {
                prune_trt_cache(&cache_dir, MAX_TRT_CACHE_BYTES, MAX_TRT_CACHE_FILES);
            }
            if let Some(cache_dir) = active_bounded_cache {
                prune_trt_cache(&cache_dir, MAX_TRT_CACHE_BYTES, MAX_TRT_CACHE_FILES);
            }
            Ok(session)
        }
        Err(e) => {
            if let Some((cache_dir, prefix)) = active_trt_cache {
                purge_trt_cache_prefix(&cache_dir, &prefix);
            }
            if let Some(file) = active_migraphx_file
                && file
                    .symlink_metadata()
                    .is_ok_and(|m| m.file_type().is_file())
            {
                let _ = std::fs::remove_file(file);
            }
            Err(e.into())
        }
    }
}

/// Reusable per-session scratch allocations for tile tensor preparation and RGB
/// extraction, avoiding repeated heap allocations across animation and video frames.
#[derive(Default)]
pub(crate) struct InferenceScratch {
    pub(crate) input_f32: Vec<f32>,
    pub(crate) output_rgb: Vec<u8>,
}

const U8_TO_F32: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = i as f32 / 255.0;
        i += 1;
    }
    lut
};

pub(crate) struct Neighbours<'a> {
    pub frames: [&'a [u8]; 2],
    pub stride: usize,
    pub origin: (u32, u32),
}

pub(crate) fn run_into(
    neighbours: Option<Neighbours<'_>>,
    input: &Image,
    session: &mut Session,
    native: u32,
    scratch: &mut InferenceScratch,
) -> Result<(u32, u32)> {
    let (w, h) = (input.w as usize, input.h as usize);
    let (pw, ph) = session
        .inputs()
        .first()
        .and_then(|i| i.dtype().tensor_shape())
        .filter(|s| s.len() == 4)
        .map(|s| {
            (
                usize::try_from(s[3]).unwrap_or(0).max(w),
                usize::try_from(s[2]).unwrap_or(0).max(h),
            )
        })
        .unwrap_or((w, h));
    let plane = pw * ph;
    let total = plane * 3;
    // Write the centre directly into its final plane. Keep all three
    // planes allocated across tiles instead of clearing and copying them.
    let batch = if neighbours.is_some() { 3 } else { 1 };
    scratch.input_f32.resize(total * batch, 0.0);
    let centre = if batch == 3 { total } else { 0 };
    let (r_in, gb_in) = scratch.input_f32[centre..centre + total].split_at_mut(plane);
    let (g_in, b_in) = gb_in.split_at_mut(plane);
    if pw == w && ph == h {
        for (i, p) in input.rgb.as_chunks::<3>().0.iter().enumerate() {
            r_in[i] = U8_TO_F32[p[0] as usize];
            g_in[i] = U8_TO_F32[p[1] as usize];
            b_in[i] = U8_TO_F32[p[2] as usize];
        }
    } else {
        for y in 0..ph {
            let sy = y.min(h - 1) * w;
            let row = y * pw;
            for x in 0..pw {
                let src = (sy + x.min(w - 1)) * 3;
                let dst = row + x;
                r_in[dst] = U8_TO_F32[input.rgb[src] as usize];
                g_in[dst] = U8_TO_F32[input.rgb[src + 1] as usize];
                b_in[dst] = U8_TO_F32[input.rgb[src + 2] as usize];
            }
        }
    }
    if let Some(context) = neighbours {
        let (left, top) = context.origin;
        for (frame, base) in context.frames.into_iter().zip([0, total * 2]) {
            for y in 0..ph {
                let row = ((top as usize + y.min(h - 1)) * context.stride + left as usize) * 3;
                for x in 0..pw {
                    let src = row + x.min(w - 1) * 3;
                    for c in 0..3 {
                        scratch.input_f32[base + c * plane + y * pw + x] =
                            U8_TO_F32[frame[src + c] as usize];
                    }
                }
            }
        }
    }
    let tensor = TensorRef::from_array_view(([batch, 3, ph, pw], scratch.input_f32.as_slice()))?;
    checkpoint()?;

    let outputs = session.run(ort::inputs!["input" => tensor])?;

    let (shape, values) = outputs["output"].try_extract_tensor::<f32>()?;
    let scale = native as usize;
    let (ow, oh) = (w * scale, h * scale);
    let (stride, rows) = (pw * scale, ph * scale);
    let out_plane = stride * rows;
    if **shape != [1, 3, rows as i64, stride as i64] || values.len() != out_plane * 3 {
        return Err("Unexpected output shape or non-finite pixels".into());
    }
    let (r_out, gb_out) = values.split_at(out_plane);
    let (g_out, b_out) = gb_out.split_at(out_plane);
    scratch.output_rgb.resize(ow * oh * 3, 0);
    let mut all_finite = true;
    if stride == ow && rows == oh {
        for (i, p) in scratch
            .output_rgb
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            let rv = r_out[i];
            let gv = g_out[i];
            let bv = b_out[i];
            all_finite &= rv.is_finite() & gv.is_finite() & bv.is_finite();
            p[0] = (rv.clamp(0., 1.) * 255.).round() as u8;
            p[1] = (gv.clamp(0., 1.) * 255.).round() as u8;
            p[2] = (bv.clamp(0., 1.) * 255.).round() as u8;
        }
    } else {
        for (y, row) in scratch.output_rgb.chunks_exact_mut(ow * 3).enumerate() {
            let base = y * stride;
            for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let i = base + x;
                let rv = r_out[i];
                let gv = g_out[i];
                let bv = b_out[i];
                all_finite &= rv.is_finite() & gv.is_finite() & bv.is_finite();
                p[0] = (rv.clamp(0., 1.) * 255.).round() as u8;
                p[1] = (gv.clamp(0., 1.) * 255.).round() as u8;
                p[2] = (bv.clamp(0., 1.) * 255.).round() as u8;
            }
        }
    }
    if !all_finite {
        return Err("Unexpected output shape or non-finite pixels".into());
    }
    Ok((ow as u32, oh as u32))
}

pub fn run(input: &Image, session: &mut Session, native: u32) -> Result<Image> {
    let mut scratch = InferenceScratch::default();
    let (w, h) = run_into(None, input, session, native, &mut scratch)?;
    Ok(Image {
        w,
        h,
        rgb: scratch.output_rgb,
    })
}

// The graph assignment is fixed for the session. Stop profiling after its first
// tile so trace memory does not grow with the number of tiles.
pub fn providers(session: &mut Session) -> Result<String> {
    let profile = session.end_profiling()?;
    let bytes = bounded(Path::new(&profile), 16 << 20)?;
    let _ = std::fs::remove_file(&profile);
    let events: Vec<serde_json::Value> = serde_json::from_slice(&bytes)?;
    let providers: BTreeSet<_> = events
        .iter()
        .filter_map(|e| e["args"]["provider"].as_str())
        .filter(|p| !p.is_empty())
        .collect();
    if providers.is_empty() {
        return Err("No provider evidence in runtime profile".into());
    }
    Ok(providers.into_iter().collect::<Vec<_>>().join(" + "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migraphx_cache_file_tracks_configuration_changes() {
        use precision::Shape::{Tile, Triplet};
        let name = |shape, tuned| migraphx_cache_file(b"model-a", 70253150, 0, 24576, shape, tuned);
        let base = name(Tile, false);
        assert_ne!(base, name(Triplet, false));
        assert_ne!(name(Triplet, false), name(Triplet, true));
        for (bytes, hip, id, vram) in [
            (b"model-b", 70253150, 0, 24576),
            (b"model-a", 60400000, 0, 24576),
            (b"model-a", 70253150, 1, 24576),
            (b"model-a", 70253150, 0, 16384),
        ] {
            assert_ne!(base, migraphx_cache_file(bytes, hip, id, vram, Tile, false));
        }
    }

    #[test]
    fn trt_cache_prefix_tracks_configuration_changes() {
        let prefix = |model: &[u8], driver, device, memory, workspace| {
            trt_cache_prefix(
                model,
                driver,
                device,
                memory,
                workspace,
                "runtime-a",
                precision::Shape::Tile,
                false,
            )
        };
        let base = prefix(b"model-a", 12080, 0, 12288, 512);
        assert_ne!(base, prefix(b"model-b", 12080, 0, 12288, 512));
        assert_ne!(base, prefix(b"model-a", 12060, 0, 12288, 512));
        assert_ne!(base, prefix(b"model-a", 12080, 1, 12288, 512));
        assert_ne!(base, prefix(b"model-a", 12080, 0, 8192, 512));
        assert_ne!(base, prefix(b"model-a", 12080, 0, 12288, 256));
        assert!(base.contains("fp32_1x3x140x140"));
        for (runtime, shape, half) in [
            ("runtime-a", precision::Shape::Tile, true),
            (
                "runtime-a",
                precision::Shape::Rife {
                    width: 128,
                    height: 256,
                },
                false,
            ),
            ("runtime-b", precision::Shape::Tile, false),
        ] {
            assert_ne!(
                base,
                trt_cache_prefix(b"model-a", 12080, 0, 12288, 512, runtime, shape, half)
            );
        }
    }

    #[test]
    fn trt_cache_prunes_bounds_purges_prefix_and_rejects_symlinks() {
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("trt-cache");
        assert_eq!(prepare_model_cache(&cache, false), Some(cache.clone()));

        let a = cache.join("px_ort1232_a.engine");
        let b = cache.join("px_ort1232_b.engine");
        let c = cache.join("px_ort1232_c.engine");
        std::fs::write(&a, vec![1u8; 64]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(&b, vec![2u8; 64]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        std::fs::write(&c, vec![3u8; 64]).unwrap();

        // Bound to 128 bytes / 2 files: oldest file `a` is evicted.
        prune_trt_cache(&cache, 128, 2);
        assert!(!a.exists());
        assert!(b.exists() && c.exists());

        // Purging a failed prefix removes only matching entries.
        purge_trt_cache_prefix(&cache, "px_ort1232_b");
        assert!(!b.exists());
        assert!(c.exists());

        #[cfg(unix)]
        {
            let link = root.path().join("link-cache");
            std::os::unix::fs::symlink(&cache, &link).unwrap();
            assert_eq!(prepare_model_cache(&link, false), None);
        }
    }
}
