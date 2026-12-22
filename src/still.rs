#[cfg(target_os = "linux")]
mod cuda;
#[cfg(target_os = "linux")]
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
    #[cfg(target_os = "linux")]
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

#[cfg(target_os = "linux")]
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
    let names = ["DirectML.dll"];
    #[cfg(target_os = "linux")]
    const EXTRA_DYLIBS: &[&str] = &[
        "libnvinfer.so.10",
        "libnvinfer_plugin.so.10",
        "libnvonnxparser.so.10",
        "libmigraphx_c.so.2",
        "libmigraphx_c.so",
        "libmigraphx.so",
    ];

    #[cfg(target_os = "linux")]
    let names = ort::ep::cuda::CUDA_DYLIBS
        .iter()
        .chain(ort::ep::cuda::CUDNN_DYLIBS.iter())
        .chain(EXTRA_DYLIBS.iter());
    for name in names {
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
    layout: Option<crate::srvgg::Layout>,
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

impl Engine {
    pub(crate) fn tiles_per_frame(&self, dims: (u32, u32)) -> u32 {
        self.layout
            .map_or_else(|| crate::tile_count(dims.0, dims.1), |l| l.tiles(dims))
    }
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
        tiles::process(input, scale, self.native, denoise, |tile, n, total| {
            let out = inference::run(tile, &mut self.session, self.native)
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
        if let Some(layout) = self.layout {
            return layout
                .run(
                    session,
                    rgb,
                    dims,
                    scale,
                    denoise,
                    &mut self.scratch,
                    out_rgb,
                    |n, total, session| {
                        if provider.is_empty() {
                            *provider = verified_provider(plan, session)?;
                        }
                        report(n, total, provider);
                        Ok(())
                    },
                )
                .map_err(|e| Failure("execution", e).into());
        }
        tiles::process_rgb_into(
            rgb,
            dims,
            scale,
            native,
            denoise,
            &mut self.scratch,
            out_rgb,
            |tile, _, n, total, inf_scratch| {
                let out_dims = inference::run_into(tile, session, native, inf_scratch)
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

/// A verified model and one active execution plan, scoped to a serial run.
pub struct Runner {
    engine: Option<Engine>,
    model: models::Verified,
    preference: Preference,
    fallback: Option<Plan>,
    session_inits: u64,
    layout: Option<crate::srvgg::Layout>,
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
            layout: None,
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

    /// Prepare a fixed-size session using synthetic tiles only. Defer any
    /// precision calibration to the real job.
    pub fn prewarm(model: models::Verified) -> Result<Option<Self>> {
        if model.spec.kind == models::ModelKind::Interpolation {
            return Ok(None);
        }
        runtime()?;
        let mut runner = Self::with_preference(model, Preference::Automatic);
        let side = tiles::WINDOW;
        let workload = if runner.model.spec.kind == models::ModelKind::Video {
            (1920, 1080, 24)
        } else {
            (side, side, 24)
        };
        if runner.plan_for(workload).1.is_some() {
            return Ok(None);
        }
        let rgb = vec![0u8; (workload.0 * workload.1 * 3) as usize];
        runner.run(workload, &mut |_, _, _| {}, |engine, report| {
            engine.frame_rgb_into(
                &rgb,
                (workload.0, workload.1),
                engine.native,
                Denoise::Off,
                &mut Vec::new(),
                report,
            )
        })?;
        // Never carry a failure or synthetic workload fallback into a job.
        Ok(runner.fallback.is_none().then_some(runner))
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
    fn layout_for(&self, dims: (u32, u32)) -> Option<crate::srvgg::Layout> {
        let model = self.model.spec;
        (model.kind == models::ModelKind::Video).then(|| {
            crate::srvgg::Layout::new(
                model.id,
                dims,
                cfg!(target_os = "macos") && self.preference != Preference::Cpu,
            )
        })
    }

    pub(crate) fn tiles_per_frame(&self, w: u32, h: u32) -> u32 {
        self.layout_for((w, h))
            .map_or_else(|| crate::tile_count(w, h), |l| l.tiles((w, h)))
    }

    fn input_shape(&self) -> Shape {
        self.layout.map_or(Shape::Tile, |l| l.shape())
    }

    fn plan_for(&self, workload: (u32, u32, u32)) -> (Plan, Option<precision::Calibration>) {
        if let Some(plan) = &self.fallback {
            return (plan.clone(), None);
        }
        let shape = self
            .layout_for((workload.0, workload.1))
            .map_or(Shape::Tile, |l| l.shape());
        let (w, h, frames) = workload;
        let tiles = self.tiles_per_frame(w, h).saturating_mul(frames);
        let mut plan = provider::capabilities().select(self.preference, workload);
        if shape.is_video() && matches!(plan.config, provider::Config::CoreMl { .. }) {
            plan.config = provider::Config::CoreMl { fixed: true };
            plan.fallbacks = vec![provider::Config::Cpu];
        }
        let probe = precision::prepare(&self.model, &mut plan, shape, tiles >= 24);
        (plan, probe)
    }
    pub(crate) fn will_initialize_for(&self, workload: (u32, u32, u32), _denoise: Denoise) -> bool {
        let (plan, probe) = self.plan_for(workload);
        probe.is_some()
            || self.layout != self.layout_for((workload.0, workload.1))
            || self.engine.as_ref().is_none_or(|e| {
                e.plan.config != plan.config || e.plan.video_tuned != plan.video_tuned
            })
    }
    /// Verify the installed file without allocating another copy of the model.
    pub fn check_file(&self, path: &Path) -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        let meta = path.symlink_metadata()?;
        if !meta.is_file() || meta.len() != self.model.spec.bytes {
            return Err("model_invalid:".into());
        }
        let mut file = std::fs::File::open(path)?;
        let mut buffer = [0u8; 65536];
        // The video runner holds the assembled graph, not the original weights.
        let mut digest = Sha256::new();
        let mut remaining = meta.len();
        while remaining > 0 {
            checkpoint()?;
            let len = remaining.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..len])?;
            digest.update(&buffer[..len]);
            remaining -= len as u64;
        }
        if file.read(&mut buffer[..1])? != 0
            || format!("{:x}", digest.finalize()) != self.model.spec.hash
        {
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
        let (value, provider, _) = self.run_with_stats(workload, Denoise::Off, progress, work)?;
        Ok((value, provider))
    }

    pub(crate) fn run_with_stats<T>(
        &mut self,
        workload: (u32, u32, u32),
        _denoise: Denoise,
        progress: &mut Report<'_>,
        work: impl FnMut(&mut Engine, &mut Report<'_>) -> Result<T>,
    ) -> Result<(T, String, RunStats)> {
        checkpoint()?;
        runtime()?;
        let layout = self.layout_for((workload.0, workload.1));
        if self.layout != layout {
            self.engine = None;
            self.layout = layout;
            self.fallback = None;
        }
        let (mut plan, probe) = self.plan_for(workload);
        let mut calibration = Duration::ZERO;
        if let Some(probe) = probe {
            self.engine = None;
            let start = Instant::now();
            probe.run(&self.model, &mut plan)?;
            calibration = start.elapsed();
        }
        let initialize = inference::build_session;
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
                    let mut session = if plan.video_tuned || self.layout.is_some() {
                        inference::build_profile(
                            &self.model.bytes,
                            plan.config,
                            dir.path(),
                            self.input_shape(),
                            plan.video_tuned,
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
                    checkpoint()?;
                    stats.cold_init_duration += init_start.elapsed();
                    stats.sessions_initialized += 1;
                    self.session_inits += 1;
                    self.engine = Some(Engine {
                        layout: self.layout,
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
    fn same_size_replacement_cannot_reuse_verified_video_session() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        static SPEC: models::Model = models::Model {
            bytes: 3,
            hash: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ..models::CATALOG[4]
        };
        let spec = &SPEC;
        let file = tempfile::NamedTempFile::new()?;
        std::fs::write(file.path(), b"abc")?;
        let runner = Runner::new(
            models::Verified {
                spec,
                bytes: vec![],
            },
            true,
        );
        runner.check_file(file.path())?;
        std::fs::write(file.path(), b"abd")?;
        assert_eq!(
            runner.check_file(file.path()).unwrap_err().to_string(),
            "model_invalid:"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires verified video and image models and ONNX Runtime"]
    fn startup_reuses_verified_session() -> Result<()> {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        runtime()?;
        for key in [
            "RESOGLIDE_ANIMEVIDEO",
            "RESOGLIDE_GENERAL_VIDEO",
            "RESOGLIDE_MODEL",
        ] {
            let path = PathBuf::from(std::env::var_os(key).unwrap());
            let start = Instant::now();
            let mut runner = Runner::new(models::load(&path, None)?, true);
            let spec = runner.model_spec();
            let workload = if spec.kind == models::ModelKind::Video {
                (1920, 1080, 24)
            } else {
                (140, 140, 24)
            };
            let render = |engine: &mut Engine, _: &mut Report<'_>| {
                let rgb: Vec<_> = (0..workload.0 * workload.1 * 3)
                    .map(|i| (i % 251) as u8)
                    .collect();
                let mut out = vec![];
                engine.frame_rgb_into(
                    &rgb,
                    (workload.0, workload.1),
                    spec.scale,
                    Denoise::Off,
                    &mut out,
                    &mut |_, _, _| {},
                )?;
                Ok(out)
            };
            let (expected, provider, stats) =
                runner.run_with_stats(workload, Denoise::Off, &mut |_, _, _| {}, render)?;
            eprintln!(
                "{} cold {:?} init {:?} {provider}",
                spec.id,
                start.elapsed(),
                stats.cold_init_duration
            );
            if runner.plan_for(workload).1.is_some() || stats.fallback_count > 0 {
                eprintln!("{} needs hardware calibration or fallback", spec.id);
                continue;
            }
            drop(runner);
            let start = Instant::now();
            let mut runner = Runner::prewarm(models::load(&path, Some(spec))?)?
                .expect("a compatible session should be ready");
            eprintln!("{} prewarm {:?}", spec.id, start.elapsed());
            let start = Instant::now();
            runner.check_file(&path)?;
            assert!(!runner.will_initialize_for(workload, Denoise::Off));
            let (actual, warmed, stats) =
                runner.run_with_stats(workload, Denoise::Off, &mut |_, _, _| {}, render)?;
            eprintln!("{} ready {:?} {warmed}", spec.id, start.elapsed());
            assert_eq!(stats.sessions_initialized, 0);
            assert_eq!(runner.session_init_count(), 1);
            assert_eq!(expected.len(), actual.len());
            assert!(expected == actual);
        }
        Ok(())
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
