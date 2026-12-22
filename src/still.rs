mod cuda;
#[cfg(any(windows, test))]
mod cuda_windows;
pub use cuda::{CudaCheck, CudaTarget, init_cuda_runtime, inspect_cuda_dependencies};

use crate::inference::precision::{self, Shape};
use crate::provider::{self, Plan, Preference};
use crate::{Denoise, Result, checkpoint, inference, media::bounded, models, tiles};
use image::{
    DynamicImage, ImageDecoder, ImageFormat, Limits,
    codecs::{jpeg::JpegDecoder, png::PngDecoder, webp::WebPDecoder},
};
use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::{Duration, Instant},
};

pub(crate) static TRT_VERSION: OnceLock<String> = OnceLock::new();

// Count completed model work, never session initialization or calibration.
// The desktop serializes jobs and checks the final provider after export.
static TRT_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn tensorrt_runs() -> u64 {
    TRT_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn record_tensorrt(config: provider::Config) {
    if matches!(config, provider::Config::TensorRt { .. }) && TRT_VERSION.get().is_some() {
        TRT_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn supports_tensorrt_setup() -> bool {
    use ort::ep::{ExecutionProvider, TensorRT};
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    cfg!(windows)
        && matches!(PACKAGED.get(), Some(PackagedProvider::Cuda(_)))
        && *SUPPORTED.get_or_init(|| {
            crate::hardware::probe(None)
                .gpus
                .iter()
                .any(|gpu| gpu.supports_tensorrt10())
                && TensorRT::default().is_available().unwrap_or(false)
        })
}

#[cfg(windows)]
pub fn load_verified_tensorrt(
    dir: &Path,
    version: &str,
    verified: &std::collections::HashMap<String, std::fs::File>,
) -> std::result::Result<(), String> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
    };
    if !dir.is_absolute() || !supports_tensorrt_setup() {
        return Err("unsupported".into());
    }
    // The builder requests its GPU-specific DLL by basename at engine build
    // time. Preload it without adding the writable cache to the DLL search path.
    let resources = crate::hardware::probe(None)
        .gpus
        .into_iter()
        .filter(|gpu| gpu.supports_tensorrt10())
        .map(|gpu| format!("nvinfer_builder_resource_sm{}{}_10.dll", gpu.cc.0, gpu.cc.1))
        .filter(|name| verified.contains_key(name))
        .collect::<std::collections::BTreeSet<_>>();
    let mut libs = Vec::new();
    for name in [
        "nvinfer_10.dll",
        "nvinfer_plugin_10.dll",
        "nvonnxparser_10.dll",
    ]
    .into_iter()
    .chain(resources.iter().map(String::as_str))
    {
        // CUDA is resident. Only the locked, verified directory and System32 may supply dependencies.
        if !verified.contains_key(name) {
            return Err("trt:load".into());
        }
        let lib = unsafe {
            Library::load_with_flags(
                dir.join(name),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        }
        .map_err(|_| "trt:load")?;
        libs.push(lib);
    }
    // The hardware probe and engine cache must find this same verified runtime
    // before checking PATH for any system installation.
    RUNTIME_DIR.set(dir.to_owned()).map_err(|_| "trt:load")?;
    TRT_VERSION
        .set(version.to_owned())
        .map_err(|_| "trt:load")?;
    std::mem::forget(libs);
    Ok(())
}

pub const MAX_OUTPUT: u64 = 36_000_000;
pub(crate) const MAX_INPUT: u64 = 9_000_000;

pub(crate) fn decode(data: &[u8], max: u64) -> Result<DynamicImage> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(16383);
    limits.max_image_height = Some(16383);
    limits.max_alloc = Some(256 << 20);
    let cursor = Cursor::new(data);
    let mut decoder: Box<dyn ImageDecoder + '_> = match image::guess_format(data)? {
        ImageFormat::Png => {
            let d = PngDecoder::with_limits(cursor, limits.clone())?;
            if d.is_apng()? {
                return Err("Animated PNG is unsupported".into());
            }
            Box::new(d)
        }
        ImageFormat::WebP => {
            let d = WebPDecoder::new(cursor)?;
            if d.has_animation() {
                return Err("Animated WebP is unsupported".into());
            }
            Box::new(d)
        }
        ImageFormat::Bmp => {
            // Restrict BMP to uncompressed 24-bit Windows bitmaps.
            if data.len() < 54
                || data[14..18] != 40u32.to_le_bytes()
                || data[26..34] != [1, 0, 24, 0, 0, 0, 0, 0]
                || u32::from_le_bytes(data[10..14].try_into()?) < 54
            {
                return Err("bmp_input:".into());
            }
            Box::new(image::codecs::bmp::BmpDecoder::new(cursor)?)
        }
        ImageFormat::Jpeg => Box::new(JpegDecoder::new(cursor)?),
        _ => return Err("Choose a PNG, JPEG, 24-bit BMP or static WebP".into()),
    };
    decoder.set_limits(limits)?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > max || decoder.total_bytes() > 256 << 20 {
        return Err(format!("Image exceeds {max} pixels or decode limit").into());
    }
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(if image.color().has_alpha() {
        DynamicImage::ImageRgba8(image.into_rgba8())
    } else {
        DynamicImage::ImageRgb8(image.into_rgb8())
    })
}

pub fn open(path: &Path) -> Result<DynamicImage> {
    decode(&bounded(path, 64 << 20)?, MAX_INPUT)
}

pub fn preview(img: &DynamicImage) -> Result<Vec<u8>> {
    let mut bytes = Cursor::new(Vec::new());
    if img.width().max(img.height()) > 2048 {
        img.thumbnail(2048, 2048)
            .write_to(&mut bytes, ImageFormat::Png)?;
    } else {
        img.write_to(&mut bytes, ImageFormat::Png)?;
    }
    Ok(bytes.into_inner())
}

pub fn save(img: &DynamicImage, path: &Path) -> Result<()> {
    save_with(img, path, 75, 0)
}

pub fn validate_encoding(quality: u8, compression: u8) -> Result<()> {
    if !(1..=100).contains(&quality) || compression > 2 {
        return Err("output_encoding:".into());
    }
    Ok(())
}

pub fn save_with(img: &DynamicImage, path: &Path, quality: u8, compression: u8) -> Result<()> {
    use image::codecs::{
        jpeg::JpegEncoder,
        png::{CompressionType, FilterType, PngEncoder},
    };
    validate_encoding(quality, compression)?;
    crate::resolution::validate((img.width(), img.height()))?;
    let format = ImageFormat::from_path(path)?;
    if !matches!(
        format,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Bmp
    ) {
        return Err("Use .png, .jpg, .bmp or .webp".into());
    }
    if matches!(format, ImageFormat::Jpeg | ImageFormat::Bmp) && img.color().has_alpha() {
        return Err("Choose PNG or WebP to preserve alpha".into());
    }
    if path.try_exists()? {
        return Err("Choose a new filename; existing files are protected".into());
    }
    checkpoint()?;
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    let file = tmp.as_file_mut();
    match format {
        ImageFormat::Jpeg if quality != 75 => {
            use std::io::{BufWriter, Write};
            let mut writer = BufWriter::new(file);
            JpegEncoder::new_with_quality(&mut writer, quality).encode_image(img)?;
            writer.flush()?;
        }
        ImageFormat::Png if compression != 0 => {
            img.write_with_encoder(PngEncoder::new_with_quality(
                file,
                if compression == 1 {
                    CompressionType::Default
                } else {
                    CompressionType::Best
                },
                FilterType::Adaptive,
            ))?
        }
        _ => img.write_to(file, format)?,
    }
    tmp.as_file().sync_all()?;
    checkpoint()?;
    let data = bounded(tmp.path(), 192 << 20)?;
    let actual = decode(&data, MAX_OUTPUT)?;
    if image::guess_format(&data)? != format
        || actual.width() != img.width()
        || actual.height() != img.height()
        || (format != ImageFormat::Jpeg && actual.as_bytes() != img.as_bytes())
    {
        return Err("Export verification failed".into());
    }
    checkpoint()?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

static READY: OnceLock<()> = OnceLock::new();
#[derive(Debug)]
pub enum PackagedProvider {
    Default,
    DirectMl(PathBuf),
    Cuda(CudaTarget),
    MiGraphX,
    OpenVino(Option<PathBuf>),
}

pub(crate) static PACKAGED: OnceLock<PackagedProvider> = OnceLock::new();
static RUNTIME_DIR: OnceLock<PathBuf> = OnceLock::new();
static TRT_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn is_runtime_ready() -> bool {
    READY.get().is_some()
}

pub(crate) fn runtime_dir() -> Option<&'static Path> {
    RUNTIME_DIR.get().map(PathBuf::as_path)
}

pub(crate) fn trt_cache_dir() -> Option<&'static Path> {
    TRT_CACHE_DIR.get().map(PathBuf::as_path)
}

pub(crate) fn sibling_cache_dir(subdir: &str) -> Option<PathBuf> {
    if let Some(root) = std::env::var_os("RESOGLIDE_CACHE_DIR") {
        let p = PathBuf::from(root);
        if p.is_absolute() {
            return Some(p.join(subdir));
        }
    }
    let trt = TRT_CACHE_DIR.get()?;
    let parent = if trt.file_name().is_some_and(|n| n == "trt-cache") {
        trt.parent()?
    } else {
        trt.as_path()
    };
    Some(parent.join(subdir))
}

pub(crate) fn coreml_cache_dir() -> Option<PathBuf> {
    sibling_cache_dir("coreml-cache")
}

pub(crate) fn ov_cache_dir() -> Option<PathBuf> {
    sibling_cache_dir("ov-cache")
}

pub(crate) fn migraphx_cache_dir() -> Option<PathBuf> {
    sibling_cache_dir("migraphx-cache")
}

#[cfg(all(
    any(target_os = "windows", target_os = "linux"),
    target_arch = "x86_64"
))]
fn preload_colocated_gpu_libs(dir: &Path) {
    #[cfg(target_os = "windows")]
    const EXTRA_DYLIBS: &[&str] = &[
        "DirectML.dll",
        "nvinfer_10.dll",
        "nvinfer_plugin_10.dll",
        "nvonnxparser_10.dll",
    ];
    #[cfg(target_os = "linux")]
    const EXTRA_DYLIBS: &[&str] = &[
        "libnvinfer.so.10",
        "libnvinfer_plugin.so.10",
        "libnvonnxparser.so.10",
        "libmigraphx_c.so.2",
        "libmigraphx_c.so",
        "libmigraphx.so",
    ];

    for name in ort::ep::cuda::CUDA_DYLIBS
        .iter()
        .chain(ort::ep::cuda::CUDNN_DYLIBS.iter())
        .chain(EXTRA_DYLIBS.iter())
    {
        let candidate = dir.join(name);
        if candidate.is_file() {
            let _ = ort::util::preload_dylib(&candidate);
        }
    }
}

pub fn init_runtime(path: &Path) -> Result<()> {
    init_runtime_with_cache(path, None)
}

pub fn init_runtime_with_cache(path: &Path, trt_cache: Option<&Path>) -> Result<()> {
    if let Some(dir) = trt_cache.filter(|p| p.is_absolute()) {
        let _ = TRT_CACHE_DIR.set(dir.to_path_buf());
    } else if let Some(env_dir) = std::env::var_os("RESOGLIDE_TRT_CACHE") {
        let p = PathBuf::from(env_dir);
        if p.is_absolute() {
            let _ = TRT_CACHE_DIR.set(p);
        }
    }
    load_runtime(path, None)
}

pub(crate) static DIRECTML_ERROR: OnceLock<String> = OnceLock::new();

/// Load only the pinned library. Do not search adjacent GPU plugins.
pub fn init_packaged_runtime(path: &Path) -> Result<()> {
    load_runtime(path, Some(PackagedProvider::Default))
}

/// Packaged runtime loader with an application-owned accelerator cache directory.
pub fn init_packaged_runtime_with_cache(path: &Path, trt_cache: Option<&Path>) -> Result<()> {
    init_verified_runtime(path, trt_cache, PackagedProvider::Default)
}

/// Use only the explicit companion files verified by the desktop payload manager.
pub fn init_verified_runtime(
    path: &Path,
    trt_cache: Option<&Path>,
    provider: PackagedProvider,
) -> Result<()> {
    if let PackagedProvider::DirectMl(file) = &provider {
        if !file.is_absolute() || !file.is_file() {
            return Err("Missing runtime companion".into());
        }
        if let Err(error) = ort::util::preload_dylib(file) {
            // The DirectML build delay-loads D3D12 and can still run CPU sessions.
            let _ = DIRECTML_ERROR.set(error.to_string());
        }
    }
    if let Some(dir) = trt_cache.filter(|p| p.is_absolute()) {
        let _ = TRT_CACHE_DIR.set(dir.to_path_buf());
    }
    load_runtime(path, Some(provider))
}

fn load_runtime(path: &Path, packaged: Option<PackagedProvider>) -> Result<()> {
    if READY.get().is_none() {
        if !path.is_absolute() || !path.is_file() {
            return Err("Invalid ONNX Runtime library path".into());
        }
        if let Some(parent) = path.parent().filter(|_| packaged.is_none()) {
            let _ = RUNTIME_DIR.set(parent.to_path_buf());
            #[cfg(all(
                any(target_os = "windows", target_os = "linux"),
                target_arch = "x86_64"
            ))]
            preload_colocated_gpu_libs(parent);
        }
        ort::init_from(path)?.with_telemetry(false).commit();
        if let Some(provider) = packaged {
            let _ = PACKAGED.set(provider);
        }
        READY.set(()).ok();
    }
    Ok(())
}

fn runtime() -> Result<()> {
    if READY.get().is_none() {
        let path = std::env::var_os("ORT_DYLIB_PATH")
            .ok_or("Set ORT_DYLIB_PATH to an absolute ONNX Runtime library path")?;
        init_runtime(Path::new(&path))?;
    }
    Ok(())
}

pub fn dimensions(input: &DynamicImage, scale: u32) -> Result<(u32, u32)> {
    if !matches!(scale, 2 | 4) {
        return Err("Choose 2x or 4x".into());
    }
    let w = input.width().checked_mul(scale).ok_or("output_size:")?;
    let h = input.height().checked_mul(scale).ok_or("output_size:")?;
    if w.max(h) > 16383 || u64::from(w) * u64::from(h) > MAX_OUTPUT {
        return Err(
            "Output exceeds 36 MP or 16383 px per side. Reduce scale or crop the input".into(),
        );
    }
    Ok((w, h))
}

pub fn enhance(
    input: &DynamicImage,
    model: &Path,
    scale: u32,
    auto: bool,
    progress: impl FnMut(u32, u32, &str),
) -> Result<(DynamicImage, String)> {
    enhance_verified(input, models::load(model, None)?, scale, auto, progress)
}

pub fn enhance_verified(
    input: &DynamicImage,
    model: models::Verified,
    scale: u32,
    auto: bool,
    mut progress: impl FnMut(u32, u32, &str),
) -> Result<(DynamicImage, String)> {
    dimensions(input, scale)?;
    if model.spec.kind != models::ModelKind::Upscale {
        return Err("model_selection:".into());
    }
    with_engine(
        model,
        auto,
        (input.width(), input.height(), 1),
        &mut progress,
        |engine, report| engine.frame(input, scale, Denoise::Off, (0, 1), report),
    )
}

pub(crate) type Report<'a> = dyn FnMut(u32, u32, &str) + 'a;

// Only runtime errors are eligible for a provider retry. File and media
// errors outside the adapter must propagate without rerunning the image.
#[derive(Debug)]
pub(crate) struct Failure(
    pub(crate) &'static str,
    pub(crate) Box<dyn std::error::Error>,
);
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.0, self.1)
    }
}
impl std::error::Error for Failure {}

/// Execution telemetry collected by [`Runner::run_with_stats`] for session
/// reuse verification and cold-initialization measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RunStats {
    pub(crate) sessions_initialized: u64,
    pub(crate) cold_init_duration: Duration,
    pub(crate) fallback_count: u32,
}

pub(crate) struct Engine {
    pub(crate) temporal: bool,
    native: u32,
    session: ort::session::Session,
    _profile: tempfile::TempDir,
    provider: String,
    plan: Plan,
    scratch: tiles::TileScratch,
}

fn verified_provider(plan: &Plan, session: &mut ort::session::Session) -> Result<String> {
    let executed = inference::providers(session).map_err(|e| Failure("profiling", e))?;
    if !precision::confirms(plan.config, &executed) {
        return Err(Failure(
            "profiling",
            "Selected NVIDIA provider assigned no kernels".into(),
        )
        .into());
    }
    Ok(plan.evidence(&executed, provider::capabilities()))
}

// Only for independent still-image tiles. A temporal model can produce
// different results for the same RGB bytes with different neighbours.
#[derive(Default)]
struct TileCache(Vec<(Vec<u8>, crate::media::Image, usize)>);

impl TileCache {
    fn infer(
        &mut self,
        tile: &crate::media::Image,
        run: impl FnOnce() -> Result<crate::media::Image>,
    ) -> Result<crate::media::Image> {
        // All tiles of a frame have the same dimensions. Compare every byte
        // and retain frequent patterns, bounded to four tiles (under 4 MiB).
        if let Some((_, result, hits)) = self.0.iter_mut().find(|(rgb, _, _)| *rgb == tile.rgb) {
            *hits += 1;
            return Ok(result.clone());
        }
        let result = run()?;
        if self.0.len() < 4 {
            self.0.push((tile.rgb.clone(), result.clone(), 0));
        } else if let Some((index, _)) = self.0.iter().enumerate().min_by_key(|(_, entry)| entry.2)
        {
            // Evict the oldest entry on ties, retaining the allocation.
            let (mut rgb, mut output, _) = self.0.remove(index);
            rgb.clone_from(&tile.rgb);
            output.rgb.clone_from(&result.rgb);
            self.0.push((rgb, output, 0));
        }
        Ok(result)
    }
}

impl Engine {
    pub(crate) fn provider(&self) -> &str {
        &self.provider
    }
    pub fn frame(
        &mut self,
        input: &DynamicImage,
        scale: u32,
        denoise: Denoise,
        (index, count): (u32, u32),
        report: &mut Report<'_>,
    ) -> Result<DynamicImage> {
        let mut cache = TileCache::default();
        tiles::process(input, scale, self.native, denoise, |tile, n, total| {
            let mut run = || inference::run(tile, &mut self.session, self.native);
            let out = if total > 4 {
                cache.infer(tile, run)
            } else {
                run()
            }
            .map_err(|e| Failure("execution", e))?;
            if self.provider.is_empty() {
                self.provider = verified_provider(&self.plan, &mut self.session)?;
            }
            report(index * total + n, count * total, &self.provider);
            checkpoint()?;
            Ok(out)
        })
    }

    /// Processes a packed 8-bit RGB frame directly into `out_rgb`, reusing
    /// session-owned tile and tensor scratch buffers across streaming video frames.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn frame_rgb_into(
        &mut self,
        neighbours: Option<[&[u8]; 2]>,
        rgb: &[u8],
        dims: (u32, u32),
        scale: u32,
        denoise: Denoise,
        out_rgb: &mut Vec<u8>,
        report: &mut Report<'_>,
    ) -> Result<(u32, u32)> {
        let session = &mut self.session;
        let native = self.native;
        let provider = &mut self.provider;
        let plan = &self.plan;
        tiles::process_rgb_into(
            rgb,
            dims,
            scale,
            native,
            denoise,
            &mut self.scratch,
            out_rgb,
            |tile, origin, n, total, inf_scratch| {
                let context = neighbours.map(|frames| inference::Neighbours {
                    frames,
                    stride: dims.0 as usize,
                    origin,
                });
                let out_dims = inference::run_into(context, tile, session, native, inf_scratch)
                    .map_err(|e| Failure("execution", e))?;
                if provider.is_empty() {
                    *provider = verified_provider(plan, session)?;
                }
                report(n, total, provider);
                checkpoint()?;
                Ok(out_dims)
            },
        )
    }
}

pub(crate) fn with_engine<T>(
    model: models::Verified,
    auto: bool,
    workload: (u32, u32, u32),
    progress: &mut Report<'_>,
    work: impl FnMut(&mut Engine, &mut Report<'_>) -> Result<T>,
) -> Result<(T, String)> {
    Runner::new(model, auto).run(workload, progress, work)
}

/// One verified graph and at most one live session, scoped to a serial run.
pub struct Runner {
    engine: Option<Engine>,
    model: models::Verified,
    preference: Preference,
    fallback: Option<Plan>,
    session_inits: u64,
}

impl Runner {
    pub fn new(model: models::Verified, auto: bool) -> Self {
        Self::with_preference(model, auto.into())
    }
    pub fn with_preference(model: models::Verified, preference: Preference) -> Self {
        Self {
            engine: None,
            model,
            preference,
            fallback: None,
            session_inits: 0,
        }
    }
    pub fn model_spec(&self) -> &'static models::Model {
        self.model.spec
    }
    pub fn preference(&self) -> Preference {
        self.preference
    }
    pub fn has_active_session(&self) -> bool {
        self.engine.is_some()
    }
    pub(crate) fn release_nvidia_session(&mut self) {
        if self.engine.as_ref().is_some_and(|e| {
            matches!(
                e.plan.config,
                provider::Config::Cuda { .. } | provider::Config::TensorRt { .. }
            )
        }) {
            self.engine = None;
        }
    }
    pub fn session_init_count(&self) -> u64 {
        self.session_inits
    }
    fn input_shape(&self) -> Shape {
        if self.model.spec.kind == models::ModelKind::Video {
            Shape::Triplet
        } else {
            Shape::Tile
        }
    }
    fn plan_for(&self, workload: (u32, u32, u32)) -> (Plan, Option<precision::Calibration>) {
        if let Some(plan) = &self.fallback {
            return (plan.clone(), None);
        }
        let shape = self.input_shape();
        let (w, h, frames) = workload;
        let tiles = crate::tile_count(w, h).saturating_mul(frames);
        // Even small frames fill the padded triplet. Preserve the real work
        // count when selecting a fixed-shape provider for a long clip.
        let request = if shape == Shape::Triplet {
            (crate::tiles::WINDOW, crate::tiles::WINDOW, tiles)
        } else {
            workload
        };
        let mut plan = provider::capabilities().select(self.preference, request);
        if self.model.spec.kind == models::ModelKind::Video
            && matches!(plan.config, provider::Config::CoreMl { .. })
        {
            // RealBasicVSR has a fixed triplet shape even for tiny clips.
            // Never retry with the legacy image converter on this graph.
            plan.config = provider::Config::CoreMl { fixed: true };
            plan.fallbacks = vec![provider::Config::Cpu];
        }
        let probe = precision::prepare(&self.model, &mut plan, shape, tiles >= 24);
        (plan, probe)
    }
    pub(crate) fn will_initialize_for(&self, workload: (u32, u32, u32)) -> bool {
        let (plan, probe) = self.plan_for(workload);
        probe.is_some()
            || self.engine.as_ref().is_none_or(|e| {
                e.plan.config != plan.config || e.plan.video_tuned != plan.video_tuned
            })
    }
    /// Compare the current file with the SHA-256 verified bytes, without a second model allocation.
    pub fn check_file(&self, path: &Path) -> Result<()> {
        use std::io::Read;
        let meta = path.symlink_metadata()?;
        if !meta.is_file() || meta.len() != self.model.spec.bytes {
            return Err("model_invalid:".into());
        }
        let mut file = std::fs::File::open(path)?;
        let mut buffer = [0u8; 65536];
        for chunk in self.model.bytes.chunks(buffer.len()) {
            checkpoint()?;
            file.read_exact(&mut buffer[..chunk.len()])?;
            if &buffer[..chunk.len()] != chunk {
                return Err("model_invalid:".into());
            }
        }
        if file.read(&mut buffer[..1])? != 0 {
            return Err("model_invalid:".into());
        }
        Ok(())
    }
    pub fn matches(&self, id: &str, auto: bool) -> bool {
        self.matches_preference(id, auto.into())
    }
    pub fn matches_preference(&self, id: &str, preference: Preference) -> bool {
        self.model.spec.id == id && self.preference == preference
    }
    pub fn enhance(
        &mut self,
        input: &crate::animation::Input,
        scale: u32,
        denoise: Denoise,
        report: impl FnMut(u32, u32, &str),
    ) -> Result<(crate::animation::Input, String)> {
        self.enhance_to(input, scale, denoise, (None, None), report)
    }

    pub fn enhance_to(
        &mut self,
        input: &crate::animation::Input,
        scale: u32,
        denoise: Denoise,
        axes: (Option<u32>, Option<u32>),
        mut report: impl FnMut(u32, u32, &str),
    ) -> Result<(crate::animation::Input, String)> {
        use crate::animation::Input;
        let size = input.output_size(scale, axes)?;
        if self.model.spec.kind != models::ModelKind::Upscale || scale > self.model.spec.scale {
            return Err("model_selection:".into());
        }
        // Hold the last tile notification until the custom frame is ready.
        let mut last = None;
        let mut progress = |n: u32, total: u32, provider: &str| {
            if axes != (None, None) && n > 0 && n == total {
                last = Some(total);
            } else {
                report(n, total, provider);
            }
        };
        let (result, provider) = match input {
            Input::Still(img) => {
                let (image, provider) = self.run(
                    (img.width(), img.height(), 1),
                    &mut progress,
                    |engine, progress| engine.frame(img, scale, denoise, (0, 1), progress),
                )?;
                (
                    Input::Still(crate::resolution::resize(image, size)?),
                    provider,
                )
            }
            Input::Animation(clip) => self.run(
                (clip.w, clip.h, clip.delays.len() as u32),
                &mut progress,
                |engine, progress| {
                    Ok(Input::Animation(
                        clip.process(engine, scale, denoise, size, progress)?,
                    ))
                },
            )?,
        };
        if let Some(total) = last {
            report(total, total, &provider);
            checkpoint()?;
        }
        Ok((result, provider))
    }
    fn run<T>(
        &mut self,
        workload: (u32, u32, u32),
        progress: &mut Report<'_>,
        work: impl FnMut(&mut Engine, &mut Report<'_>) -> Result<T>,
    ) -> Result<(T, String)> {
        let (value, provider, _) = self.run_with_stats(workload, progress, work)?;
        Ok((value, provider))
    }

    pub(crate) fn run_with_stats<T>(
        &mut self,
        workload: (u32, u32, u32),
        progress: &mut Report<'_>,
        work: impl FnMut(&mut Engine, &mut Report<'_>) -> Result<T>,
    ) -> Result<(T, String, RunStats)> {
        checkpoint()?;
        runtime()?;
        let (mut plan, probe) = self.plan_for(workload);
        let mut calibration = Duration::ZERO;
        if let Some(probe) = probe {
            self.engine = None;
            let start = Instant::now();
            probe.run(&self.model, &mut plan)?;
            calibration = start.elapsed();
        }
        let initialize = match self.model.spec.kind {
            models::ModelKind::Video => crate::realbasicvsr::session,
            _ => inference::build_session,
        };
        let (value, provider, mut stats) =
            self.run_plan_with_stats(plan, progress, work, initialize)?;
        stats.cold_init_duration += calibration;
        Ok((value, provider, stats))
    }

    #[cfg(test)]
    fn run_plan<T>(
        &mut self,
        plan: Plan,
        progress: &mut Report<'_>,
        work: impl FnMut(&mut Engine, &mut Report<'_>) -> Result<T>,
        initialize: impl FnMut(&[u8], provider::Config, &Path) -> Result<ort::session::Session>,
    ) -> Result<(T, String)> {
        let (value, provider, _) = self.run_plan_with_stats(plan, progress, work, initialize)?;
        Ok((value, provider))
    }

    pub(crate) fn run_plan_with_stats<T>(
        &mut self,
        mut plan: Plan,
        progress: &mut Report<'_>,
        mut work: impl FnMut(&mut Engine, &mut Report<'_>) -> Result<T>,
        mut initialize: impl FnMut(&[u8], provider::Config, &Path) -> Result<ort::session::Session>,
    ) -> Result<(T, String, RunStats)> {
        if self
            .engine
            .as_ref()
            .is_some_and(|e| e.plan.config != plan.config || e.plan.video_tuned != plan.video_tuned)
        {
            self.engine = None;
        }
        let mut stats = RunStats::default();
        loop {
            checkpoint()?;
            let attempt = (|| -> Result<_> {
                if self.engine.is_none() {
                    let dir = tempfile::tempdir()?;
                    let init_start = Instant::now();
                    let mut session = if plan.video_tuned {
                        inference::build_profile(
                            &self.model.bytes,
                            plan.config,
                            dir.path(),
                            self.input_shape(),
                            true,
                        )
                    } else {
                        initialize(&self.model.bytes, plan.config, dir.path())
                    }
                    .map_err(|e| Failure("initialization", e))?;
                    let provider = precision::verify_engine(
                        &self.model,
                        &plan,
                        self.input_shape(),
                        &mut session,
                    )
                    .map_err(|e| Failure("validation", e))?
                    .map(|executed| plan.evidence(&executed, provider::capabilities()))
                    .unwrap_or_default();
                    stats.cold_init_duration += init_start.elapsed();
                    stats.sessions_initialized += 1;
                    self.session_inits += 1;
                    self.engine = Some(Engine {
                        temporal: self.model.spec.kind == models::ModelKind::Video,
                        native: self.model.spec.scale,
                        session,
                        _profile: dir,
                        provider,
                        plan: plan.clone(),
                        scratch: tiles::TileScratch::default(),
                    });
                }
                let engine = self.engine.as_mut().unwrap();
                let result = work(engine, progress)?;
                checkpoint()?;
                record_tensorrt(engine.plan.config);
                Ok((result, engine.provider.clone()))
            })();
            match attempt {
                Ok((value, provider)) => return Ok((value, provider, stats)),
                Err(e) => {
                    self.engine = None;
                    checkpoint()?;
                    let Some(failure) = e.downcast_ref::<Failure>() else {
                        return Err(e);
                    };
                    if failure.1.to_string() == "Cancelled" {
                        return Err("Cancelled".into());
                    }
                    precision::reject(
                        &self.model,
                        plan.config,
                        self.input_shape(),
                        &failure.1.to_string(),
                    );
                    if let provider::Config::MiGraphX {
                        device,
                        fixed: true,
                        vram_mib,
                    } = plan.config
                    {
                        inference::invalidate_migraphx_cache(
                            &self.model.bytes,
                            device,
                            vram_mib,
                            self.input_shape(),
                            plan.video_tuned,
                        );
                    }
                    let Some(status) = plan.retry(failure.0, &failure.1.to_string()) else {
                        if !plan.reason.is_empty() {
                            return Err(format!("{} / CPU {failure}", plan.reason).into());
                        }
                        return Err(e);
                    };
                    stats.fallback_count += 1;
                    self.fallback = Some(plan.clone());
                    progress(0, 0, status);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Config;

    #[test]
    fn repeated_tiles_require_exact_rgb_and_successful_inference() {
        use crate::media::Image;
        let mut cache = TileCache::default();
        let mut tile = Image {
            w: 1,
            h: 1,
            rgb: vec![1, 2, 3],
        };
        assert!(cache.infer(&tile, || Err("failure".into())).is_err());
        let mut first = cache.infer(&tile, || Ok(tile.clone())).unwrap();
        first.rgb[2] = 4;
        assert_eq!(cache.infer(&tile, || panic!()).unwrap().rgb, tile.rgb);
        for value in 4..12 {
            tile.rgb[2] = value;
            assert_eq!(
                cache.infer(&tile, || Ok(tile.clone())).unwrap().rgb,
                tile.rgb
            );
        }
        assert_eq!(cache.0.len(), 4);
        tile.rgb[2] = 3;
        assert_eq!(cache.infer(&tile, || panic!()).unwrap().rgb, tile.rgb);
    }

    #[test]
    #[ignore = "requires verified Anime and CPU runtime"]
    fn failed_accelerator_initialization_uses_real_cpu_and_isolates_cache() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        runtime()?;
        assert!(std::ptr::eq(
            provider::capabilities(),
            provider::capabilities()
        ));
        let model = models::load(
            Path::new(&std::env::var_os("RESOGLIDE_MODEL").unwrap()),
            None,
        )?;
        let mut runner = Runner::new(model, true);
        assert!(runner.matches("anime", true));
        assert!(!runner.matches("anime", false));
        assert!(!runner.matches("x2plus", true));
        let input = DynamicImage::new_rgb8(16, 12);
        let render = |engine: &mut Engine, report: &mut Report<'_>| {
            engine.frame(&input, 2, Denoise::Off, (0, 1), report)
        };
        let fixed = Plan::new(Config::CoreMl { fixed: true }, String::new());
        let mut attempts = vec![];
        let (image, info) = runner.run_plan(
            fixed.clone(),
            &mut |_, _, _| {},
            render,
            |bytes, config, dir| {
                attempts.push(config);
                if config != Config::Cpu {
                    return Err("missing driver".into());
                }
                inference::build_session(bytes, config, dir)
            },
        )?;
        assert_eq!(
            attempts,
            [fixed.config, Config::CoreMl { fixed: false }, Config::Cpu]
        );
        assert_eq!((image.width(), image.height()), (32, 24));
        assert!(info.starts_with("CPUExecutionProvider (session=CPU"));
        assert!(info.contains("initialization: missing driver"));
        let (_, warm) = runner.run((16, 12, 1), &mut |_, _, _| {}, render)?;
        assert_eq!(info, warm);
        // A changed configuration must never run on the cached CPU session.
        let result = runner.run_plan(fixed, &mut |_, _, _| {}, render, |_, _, _| {
            Err(std::io::Error::other("driver error").into())
        });
        assert!(result.unwrap_err().to_string().contains("driver error"));
        Ok(())
    }

    #[test]
    fn runner_cache_isolates_automatic_gpu_and_cpu_preferences() {
        let model = || models::Verified {
            bytes: vec![],
            spec: &models::CATALOG[0],
        };
        let auto_runner = Runner::with_preference(model(), Preference::Automatic);
        assert!(auto_runner.matches_preference("anime", Preference::Automatic));
        assert!(!auto_runner.matches_preference("anime", Preference::GpuWithCpu));
        assert!(!auto_runner.matches_preference("anime", Preference::Cpu));

        let gpu_runner = Runner::with_preference(model(), Preference::GpuWithCpu);
        assert!(gpu_runner.matches_preference("anime", Preference::GpuWithCpu));
        assert!(!gpu_runner.matches_preference("anime", Preference::Automatic));
        assert!(!gpu_runner.matches_preference("anime", Preference::Cpu));

        let cpu_runner = Runner::with_preference(model(), Preference::Cpu);
        assert!(cpu_runner.matches_preference("anime", Preference::Cpu));
        assert!(!cpu_runner.matches_preference("anime", Preference::Automatic));
        assert!(!cpu_runner.matches_preference("anime", Preference::GpuWithCpu));
    }

    #[test]
    fn cancellation_never_triggers_provider_fallback() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let model = models::Verified {
            bytes: vec![],
            spec: &models::CATALOG[0],
        };
        let mut runner = Runner::new(model, true);
        let gpu_plan = Plan::new(
            Config::TensorRt {
                fp16: false,
                device: 0,
                vram_mib: 8192,
            },
            String::new(),
        );
        let mut statuses = Vec::new();
        let mut attempts = Vec::new();
        let err = runner
            .run_plan(
                gpu_plan.clone(),
                &mut |_, _, s| statuses.push(s.to_string()),
                |_, _| Ok(()),
                |_, config, _| {
                    attempts.push(config);
                    crate::cancel();
                    Err("Cancelled".into())
                },
            )
            .unwrap_err();
        assert_eq!(err.to_string(), "Cancelled");
        assert_eq!(attempts, [gpu_plan.config]);
        assert!(statuses.is_empty());
        assert!(runner.fallback.is_none());
        crate::reset();
    }

    #[test]
    #[ignore = "requires verified Anime and CPU runtime"]
    fn failed_nvidia_tensorrt_and_cuda_fall_back_to_real_cpu_and_isolate_cache() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        runtime()?;
        let model = models::load(
            Path::new(&std::env::var_os("RESOGLIDE_MODEL").unwrap()),
            None,
        )?;
        let mut runner = Runner::new(model, true);
        let input = DynamicImage::new_rgb8(16, 12);
        let render = |engine: &mut Engine, report: &mut Report<'_>| {
            engine.frame(&input, 2, Denoise::Off, (0, 1), report)
        };
        let trt = Plan::new(
            Config::TensorRt {
                fp16: false,
                device: 0,
                vram_mib: 8192,
            },
            String::new(),
        );
        let mut attempts = Vec::new();
        let mut statuses = Vec::new();
        let (image, info) = runner.run_plan(
            trt.clone(),
            &mut |_, _, s| {
                if s.starts_with("retry_") {
                    statuses.push(s.to_string());
                }
            },
            render,
            |bytes, config, dir| {
                attempts.push(config);
                match config {
                    Config::TensorRt { .. } => Err("nvinfer_10 missing".into()),
                    Config::Cuda { fixed: true, .. } => Err("cudnn64_9 missing".into()),
                    Config::Cuda { fixed: false, .. } => Err("CUDA driver insufficient".into()),
                    Config::Cpu => inference::build_session(bytes, config, dir),
                    Config::CoreMl { .. }
                    | Config::DirectMl { .. }
                    | Config::MiGraphX { .. }
                    | Config::OpenVino { .. } => unreachable!(),
                }
            },
        )?;
        assert_eq!(
            attempts,
            [
                Config::TensorRt {
                    fp16: false,
                    device: 0,
                    vram_mib: 8192
                },
                Config::Cuda {
                    tf32: false,
                    device: 0,
                    fixed: true,
                    mem_limit_mib: 2048
                },
                Config::Cuda {
                    tf32: false,
                    device: 0,
                    fixed: false,
                    mem_limit_mib: 2048
                },
                Config::Cpu
            ]
        );
        assert_eq!(statuses, ["retry_cuda", "retry_dynamic", "retry_cpu"]);
        assert_eq!((image.width(), image.height()), (32, 24));
        assert!(info.starts_with("CPUExecutionProvider (session=CPU"));
        assert!(info.contains("nvinfer_10 missing") && info.contains("CUDA driver insufficient"));
        // Switching device ID must not reuse the cached CPU session.
        let other_gpu = Plan::new(
            Config::Cuda {
                tf32: false,
                device: 1,
                fixed: true,
                mem_limit_mib: 2048,
            },
            String::new(),
        );
        let res = runner.run_plan(other_gpu, &mut |_, _, _| {}, render, |_, _, _| {
            Err(std::io::Error::other("device 1 unavailable").into())
        });
        assert!(
            res.unwrap_err()
                .to_string()
                .contains("device 1 unavailable")
        );
        Ok(())
    }

    #[test]
    fn cancellation_never_triggers_amd_or_intel_fallback() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        for config in [
            Config::DirectMl {
                device: 0,
                fixed: true,
                discrete: true,
            },
            Config::MiGraphX {
                device: 0,
                fixed: true,
                vram_mib: 16384,
            },
            Config::OpenVino {
                gpu_index: 0,
                fixed: true,
                plugin: true,
            },
        ] {
            crate::reset();
            let model = models::Verified {
                bytes: vec![],
                spec: &models::CATALOG[0],
            };
            let mut runner = Runner::new(model, true);
            let plan = Plan::new(config, String::new());
            let mut attempts = Vec::new();
            let err = runner
                .run_plan(
                    plan,
                    &mut |_, _, _| {},
                    |_, _| Ok(()),
                    |_, cfg, _| {
                        attempts.push(cfg);
                        crate::cancel();
                        Err("Cancelled".into())
                    },
                )
                .unwrap_err();
            assert_eq!(err.to_string(), "Cancelled");
            assert_eq!(attempts, [config]);
            assert!(runner.fallback.is_none());
        }
        crate::reset();
    }

    #[test]
    #[ignore = "requires verified Anime and CPU runtime"]
    fn failed_amd_and_intel_providers_fall_back_to_real_cpu_and_isolate_cache() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        runtime()?;
        let model = models::load(
            Path::new(&std::env::var_os("RESOGLIDE_MODEL").unwrap()),
            None,
        )?;
        let mut runner = Runner::new(model, true);
        let input = DynamicImage::new_rgb8(16, 12);
        let render = |engine: &mut Engine, report: &mut Report<'_>| {
            engine.frame(&input, 2, Denoise::Off, (0, 1), report)
        };
        let win_plan = Plan::with_fallbacks(
            Config::OpenVino {
                gpu_index: 0,
                fixed: true,
                plugin: true,
            },
            vec![
                Config::DirectMl {
                    device: 0,
                    fixed: true,
                    discrete: true,
                },
                Config::DirectMl {
                    device: 0,
                    fixed: false,
                    discrete: true,
                },
                Config::Cpu,
            ],
            String::new(),
        );
        let mut attempts = Vec::new();
        let mut statuses = Vec::new();
        let (image, info) = runner.run_plan(
            win_plan,
            &mut |_, _, s| {
                if s.starts_with("retry_") {
                    statuses.push(s.to_string());
                }
            },
            render,
            |bytes, config, dir| {
                attempts.push(config);
                match config {
                    Config::OpenVino { .. } => Err("OpenVINO GPU plugin init failed".into()),
                    Config::DirectMl { fixed: true, .. } => {
                        Err("DirectML metacommand failed".into())
                    }
                    Config::DirectMl { fixed: false, .. } => Err("DXGI device removed".into()),
                    Config::Cpu => inference::build_session(bytes, config, dir),
                    _ => unreachable!(),
                }
            },
        )?;
        assert_eq!(statuses, ["retry_directml", "retry_dynamic", "retry_cpu"]);
        assert_eq!((image.width(), image.height()), (32, 24));
        assert!(info.starts_with("CPUExecutionProvider (session=CPU"));
        assert!(
            info.contains("OpenVINO GPU plugin init failed")
                && info.contains("DXGI device removed")
        );

        // Switching to MIGraphX must invalidate the cached CPU session.
        let mgx_plan = Plan::new(
            Config::MiGraphX {
                device: 0,
                fixed: true,
                vram_mib: 16384,
            },
            String::new(),
        );
        let res = runner.run_plan(mgx_plan, &mut |_, _, _| {}, render, |_, _, _| {
            Err(std::io::Error::other("migraphx compile error").into())
        });
        assert!(
            res.unwrap_err()
                .to_string()
                .contains("migraphx compile error")
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires verified Anime and CPU runtime"]
    fn release_only_nvidia_session_before_rife() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        runtime()?;
        let model = models::load(
            Path::new(&std::env::var_os("RESOGLIDE_MODEL").unwrap()),
            None,
        )?;
        let mut runner = Runner::new(model, true);
        for cfg in [
            Config::Cpu,
            Config::Cuda {
                device: 0,
                fixed: true,
                tf32: true,
                mem_limit_mib: 2048,
            },
            Config::TensorRt {
                device: 0,
                vram_mib: 8192,
                fp16: true,
            },
        ] {
            runner.run_plan(
                Plan::new(Config::Cpu, String::new()),
                &mut |_, _, _| {},
                |_, _| Ok(()),
                inference::build_session,
            )?;
            // Exercise ownership using a real CPU session and a simulated selection.
            runner.engine.as_mut().unwrap().plan.config = cfg;
            runner.release_nvidia_session();
            assert_eq!(runner.has_active_session(), cfg == Config::Cpu);
        }
        Ok(())
    }
}
