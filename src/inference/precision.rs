//! Local precision checks for NVIDIA execution providers.
use crate::{
    Result, checkpoint,
    hardware::NvidiaGpu,
    models,
    provider::{self, Config, Plan},
};
use std::{
    collections::VecDeque,
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Full,
    Tf32,
    TensorRt,
    Fp16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Tile,
    Rife { width: usize, height: usize },
}

impl Shape {
    pub(super) fn dims(self) -> [usize; 4] {
        match self {
            Self::Tile => [
                1,
                3,
                crate::tiles::WINDOW as usize,
                crate::tiles::WINDOW as usize,
            ],
            Self::Rife { width, height } => [1, 7, height, width],
        }
    }

    pub(super) fn profile(self) -> String {
        let [_, channels, h, w] = self.dims();
        format!("1x{channels}x{h}x{w}")
    }
}

fn candidates(gpu: &NvidiaGpu, trt: bool, shape: Shape) -> Vec<Mode> {
    let mut modes = vec![Mode::Full];
    let memory = gpu.vram_mib();
    if memory < 2048 || !gpu.supports_cuda12() {
        return modes;
    }
    if let Shape::Rife { width, height } = shape
        && (memory < 4096
            || width < 64
            || height < 64
            || width.saturating_mul(height) > 1920 * 1088)
    {
        return modes;
    }
    if gpu.cc.0 >= 8 && gpu.has_tensor_cores() {
        modes.push(Mode::Tf32);
    }
    let minimum = if shape == Shape::Tile { 4096 } else { 8192 };
    if trt && gpu.supports_tensorrt10() && memory >= minimum {
        modes.push(Mode::TensorRt);
        if gpu.has_tensor_cores() {
            modes.push(Mode::Fp16);
        }
    }
    modes
}

// Bound isolated errors as well as the RMS over each 8-bit RGB sample.
fn close(reference: &[u8], pixels: &[u8]) -> bool {
    if reference.is_empty() || reference.len() != pixels.len() {
        return false;
    }
    let mut squared = 0u64;
    for (&a, &b) in reference.iter().zip(pixels) {
        let delta = u64::from(a.abs_diff(b));
        if delta > 2 {
            return false;
        }
        squared += delta * delta;
    }
    squared * 4 <= pixels.len() as u64
}

fn latency(mut samples: [Duration; 3]) -> Option<Duration> {
    samples.sort_unstable();
    let [min, median, max] = samples;
    (!min.is_zero() && max <= min.saturating_add(min / 4)).then_some(median)
}

fn faster(reference: Duration, candidate: Duration) -> bool {
    candidate.as_nanos() * 10 <= reference.as_nanos() * 9
}

fn executed(mode: Mode, providers: &str) -> bool {
    let required = match mode {
        Mode::Full | Mode::Tf32 => "CUDAExecutionProvider",
        Mode::TensorRt | Mode::Fp16 => "TensorrtExecutionProvider",
    };
    providers.split(" + ").any(|p| p == required)
}

struct Trial {
    time: Duration,
    outputs: Vec<Vec<u8>>,
}

// TensorRT can choose different tactics when an engine is rebuilt. Keep a
// digest of the accepted RGB probes rather than holding full frames or VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decision {
    mode: Mode,
    reference_time: Duration,
    pixels: Option<[u8; 32]>,
}

impl Decision {
    fn full() -> Self {
        Self {
            mode: Mode::Full,
            reference_time: Duration::ZERO,
            pixels: None,
        }
    }
    fn digest(trial: &Trial) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for output in &trial.outputs {
            hash.update(output);
        }
        hash.finalize().into()
    }
    fn accepts_engine(self, mode: Mode, trial: &Trial) -> bool {
        self.mode == mode
            && faster(self.reference_time, trial.time)
            && self.pixels == Some(Self::digest(trial))
    }
}

pub(crate) fn verify_engine(
    model: &models::Verified,
    config: Config,
    shape: Shape,
    session: &mut ort::session::Session,
) -> Result<Option<String>> {
    let Config::TensorRt { device, fp16, .. } = config else {
        return Ok(None);
    };
    let mode = if fp16 { Mode::Fp16 } else { Mode::TensorRt };
    let key = Key {
        hash: model.spec.hash,
        device,
        shape,
    };
    let approved = DECISIONS
        .lock()
        .ok()
        .and_then(|d| d.get(key))
        .ok_or("Missing TensorRT calibration")?;
    let (trial, executed) = benchmark(model, session, shape, mode)?;
    if !approved.accepts_engine(mode, &trial) {
        return Err("TensorRT engine did not reproduce the validated samples or speed".into());
    }
    checkpoint()?;
    Ok(Some(executed))
}

fn choose(modes: &[Mode], mut measure: impl FnMut(Mode) -> Result<Trial>) -> Result<Decision> {
    let mut attempt = |mode| {
        checkpoint()?;
        let result = measure(mode);
        checkpoint()?;
        match result {
            Ok(trial) => Ok(Some(trial)),
            Err(e) if e.to_string() == "Cancelled" => Err(e),
            Err(_) => Ok(None),
        }
    };
    let Some(reference) = attempt(Mode::Full)? else {
        return Ok(Decision::full());
    };
    let mut best = (Decision::full(), reference.time);
    for &mode in modes.iter().filter(|&&m| m != Mode::Full) {
        if let Some(trial) = attempt(mode)?
            && trial.time < best.1
            && faster(reference.time, trial.time)
            && trial.outputs.len() == reference.outputs.len()
            && reference
                .outputs
                .iter()
                .zip(&trial.outputs)
                .all(|(a, b)| close(a, b))
        {
            let pixels =
                matches!(mode, Mode::TensorRt | Mode::Fp16).then(|| Decision::digest(&trial));
            best = (
                Decision {
                    mode,
                    reference_time: reference.time,
                    pixels,
                },
                trial.time,
            );
        }
    }
    checkpoint()?;
    Ok(best.0)
}

// Local patterns only. Vary edges, fine texture and gradients, with horizontal
// motion and a distinct phase for each interpolation sample.
fn fill_sample(shape: Shape, sample: usize, input: &mut [f32]) {
    let [_, channels, h, w] = shape.dims();
    for (c, plane) in input.chunks_exact_mut(w * h).enumerate() {
        if c == 6 && channels == 7 {
            plane.fill((sample + 1) as f32 * 0.25);
            continue;
        }
        for (y, row) in plane.chunks_exact_mut(w).enumerate() {
            for (x, p) in row.iter_mut().enumerate() {
                let x = x.saturating_sub((c / 3) * (sample + 2));
                let value = match (c % 3 + sample) % 3 {
                    0 => x * 255 / (w - 1),
                    1 => ((x / (sample + 1) + y / 5) % 2) * 255,
                    _ => (x * 13 + y * 7 + (x ^ y) * 3) % 256,
                };
                *p = value as f32 / 255.;
            }
        }
    }
}

pub(crate) fn valid_rgb(dims: &[i64], values: &[f32], width: usize, height: usize) -> bool {
    dims == [1, 3, height as i64, width as i64]
        && values.len() == width * height * 3
        && values.iter().all(|v| v.is_finite())
}

fn measure(model: &models::Verified, config: Config, shape: Shape, mode: Mode) -> Result<Trial> {
    let dir = tempfile::tempdir()?;
    let mut session = super::build_for_shape(&model.bytes, config, dir.path(), shape)?;
    let result = benchmark(model, &mut session, shape, mode);
    if let Err(error) = &result
        && !crate::is_cancelled()
        && invalid_engine(&error.to_string())
        && let Config::TensorRt {
            device,
            vram_mib,
            fp16,
        } = config
    {
        drop(session);
        super::invalidate_trt_cache(&model.bytes, device, vram_mib, shape, fp16);
    }
    result.map(|(trial, _)| trial)
}

const UNSTABLE: &str = "Unstable sample timing";
fn invalid_engine(error: &str) -> bool {
    !matches!(error, "Cancelled" | UNSTABLE)
}

fn benchmark(
    model: &models::Verified,
    session: &mut ort::session::Session,
    shape: Shape,
    mode: Mode,
) -> Result<(Trial, String)> {
    let mut evidence = String::new();
    let dims @ [_, channels, h, w] = shape.dims();
    let scale = model.spec.scale as usize;
    let mut input = vec![0.; channels * h * w];
    let mut samples = [Duration::ZERO; 3];
    let mut outputs = Vec::with_capacity(samples.len());
    // Warm up once and stop profiling before timing. Default CPU outputs
    // synchronize inference, including the transfer back from the GPU.
    for step in 0..=samples.len() {
        checkpoint()?;
        fill_sample(shape, step.saturating_sub(1), &mut input);
        let tensor = ort::value::TensorRef::from_array_view((dims, input.as_slice()))?;
        checkpoint()?;
        let start = Instant::now();
        let result = session.run(ort::inputs!["input" => tensor])?;
        let (actual, values) = result[0].try_extract_tensor::<f32>()?;
        let elapsed = start.elapsed();
        checkpoint()?;
        if !valid_rgb(actual, values, w * scale, h * scale) {
            return Err("Invalid precision sample".into());
        }
        if step == 0 {
            drop(result);
            evidence = super::providers(session)?;
            if !executed(mode, &evidence) {
                return Err("Accelerator not used for precision sample".into());
            }
        } else {
            samples[step - 1] = elapsed;
            outputs.push(
                values
                    .iter()
                    .map(|v| (v.clamp(0., 1.) * 255.).round() as u8)
                    .collect(),
            );
        }
    }
    Ok((
        Trial {
            time: latency(samples).ok_or(UNSTABLE)?,
            outputs,
        },
        evidence,
    ))
}

fn config_for(original: Config, mode: Mode, shape: Shape) -> Config {
    let (device, mem_limit_mib) = match original {
        Config::TensorRt {
            device, vram_mib, ..
        } => {
            if matches!(mode, Mode::TensorRt | Mode::Fp16) {
                return Config::TensorRt {
                    device,
                    vram_mib,
                    fp16: mode == Mode::Fp16,
                };
            }
            (device, provider::cuda_mem_limit_mib(vram_mib))
        }
        Config::Cuda {
            device,
            mem_limit_mib,
            ..
        } => (device, mem_limit_mib),
        _ => return original,
    };
    Config::Cuda {
        device,
        mem_limit_mib,
        fixed: shape == Shape::Tile,
        tf32: mode == Mode::Tf32,
    }
}

fn select_mode(plan: &mut Plan, mode: Mode, shape: Shape) {
    let full = config_for(plan.config, Mode::Full, shape);
    plan.config = config_for(plan.config, mode, shape);
    plan.fallbacks.retain(|&cfg| {
        cfg != full && (shape == Shape::Tile || !matches!(cfg, Config::Cuda { fixed: true, .. }))
    });
    if plan.config != full {
        plan.fallbacks.insert(0, full);
    }
}

// Both the loaded runtime and hardware probe are immutable for this process.
// Decisions never cross restarts, even when an engine remains cached on disk.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    hash: &'static str,
    device: i32,
    shape: Shape,
}

#[derive(Default)]
struct Decisions(VecDeque<(Key, Decision)>);
impl Decisions {
    fn get(&self, key: Key) -> Option<Decision> {
        self.0.iter().find(|(k, _)| *k == key).map(|(_, m)| *m)
    }
    fn save(&mut self, key: Key, mode: Decision) {
        self.0.retain(|(k, _)| *k != key);
        self.0.push_front((key, mode));
        self.0.truncate(32);
    }
}

static DECISIONS: LazyLock<Mutex<Decisions>> = LazyLock::new(Mutex::default);

pub(crate) struct Calibration {
    key: Key,
    modes: Vec<Mode>,
}

// Resolve cheap cases before deciding whether a live session needs replacing.
pub(crate) fn prepare(
    model: &models::Verified,
    plan: &mut Plan,
    shape: Shape,
    allow_probe: bool,
) -> Option<Calibration> {
    let device = match plan.config {
        Config::TensorRt { device, .. } => device,
        Config::Cuda { device, fixed, .. } if fixed || shape != Shape::Tile => device,
        _ => return None,
    };
    let key = Key {
        hash: model.spec.hash,
        device,
        shape,
    };
    let cached = DECISIONS.lock().ok().and_then(|d| d.get(key));
    if let Some(decision) = cached {
        select_mode(plan, decision.mode, shape);
    } else if allow_probe && let Some(gpu) = provider::capabilities().nvidia(device) {
        let modes = candidates(gpu, matches!(plan.config, Config::TensorRt { .. }), shape);
        if modes.len() > 1 {
            return Some(Calibration { key, modes });
        }
        select_mode(plan, Mode::Full, shape);
    } else {
        select_mode(plan, Mode::Full, shape);
    }
    None
}

impl Calibration {
    pub(crate) fn run(self, model: &models::Verified, plan: &mut Plan) -> Result<()> {
        let shape = self.key.shape;
        let decision = choose(&self.modes, |m| {
            let cfg = config_for(plan.config, m, shape);
            measure(model, cfg, shape, m)
        })?;
        if let Ok(mut decisions) = DECISIONS.lock() {
            decisions.save(self.key, decision);
        }
        select_mode(plan, decision.mode, shape);
        Ok(())
    }
}

pub(crate) fn confirms(config: Config, providers: &str) -> bool {
    match config {
        Config::TensorRt { .. } => executed(Mode::TensorRt, providers),
        Config::Cuda { tf32: true, .. } => executed(Mode::Tf32, providers),
        _ => true,
    }
}

pub(crate) fn reject(model: &models::Verified, config: Config, shape: Shape, reason: &str) {
    let device = match config {
        Config::TensorRt {
            device,
            vram_mib,
            fp16,
        } => {
            if invalid_engine(reason) {
                super::invalidate_trt_cache(&model.bytes, device, vram_mib, shape, fp16);
            }
            device
        }
        Config::Cuda {
            device, tf32: true, ..
        } => device,
        _ => return,
    };
    if let Ok(mut decisions) = DECISIONS.lock() {
        decisions.save(
            Key {
                hash: model.spec.hash,
                device,
                shape,
            },
            Decision::full(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Mode::*;
    fn gpu(cc: (u32, u32), mib: u64) -> NvidiaGpu {
        NvidiaGpu {
            id: 0,
            name: "NVIDIA RTX".into(),
            cc,
            vram_bytes: mib << 20,
        }
    }
    #[test]
    fn eligibility_tracks_tensor_cores_installed_providers_and_memory() {
        let ada = gpu((8, 9), 8192);
        assert_eq!(
            candidates(&ada, true, Shape::Tile),
            [Full, Tf32, TensorRt, Fp16]
        );
        assert_eq!(candidates(&ada, false, Shape::Tile), [Full, Tf32]);
        let mut older = gpu((7, 5), 6144);
        assert_eq!(
            candidates(&older, true, Shape::Tile),
            [Full, TensorRt, Fp16]
        );
        older.name = "GeForce GTX 1660".to_string();
        assert!(!candidates(&older, true, Shape::Tile).contains(&Fp16));
        assert_eq!(candidates(&gpu((8, 6), 0), true, Shape::Tile), [Full]);
        assert_eq!(candidates(&gpu((6, 1), 8192), true, Shape::Tile), [Full]);
        let large = Shape::Rife {
            width: 3840,
            height: 2176,
        };
        assert_eq!(candidates(&ada, true, large), [Full]);
    }
    #[test]
    fn quality_rejects_local_outliers_and_accumulated_drift() {
        let base = [127; 100];
        let mut out = base;
        out[2] = 129;
        assert!(close(&base, &out));
        out[2] = 130;
        assert!(!close(&base, &out));
        out[..25].fill(128);
        assert!(close(&base, &out));
        out[25] = 126;
        assert!(!close(&base, &out));
        assert!(!close(&base, &out[..99]));
        assert!(!close(&[], &[]));
    }
    #[test]
    fn require_repeatable_median_and_material_speedup() {
        let ms = Duration::from_millis;
        assert_eq!(latency([103, 95, 100].map(ms)), Some(ms(100)));
        assert_eq!(latency([100, 40, 42].map(ms)), None);
        assert_eq!(latency([0, 0, 0].map(ms)), None);
        assert!(faster(ms(100), ms(90)));
        assert!(!faster(ms(100), ms(91)));
        assert!(!faster(ms(100), ms(110)));
    }
    #[test]
    fn provider_evidence_must_include_the_requested_accelerator() {
        assert!(executed(
            Tf32,
            "CPUExecutionProvider + CUDAExecutionProvider"
        ));
        assert!(executed(
            Fp16,
            "CUDAExecutionProvider + TensorrtExecutionProvider"
        ));
        assert!(!executed(Fp16, "CUDAExecutionProvider"));
        assert!(!executed(TensorRt, "CPUExecutionProvider"));
        assert!(!executed(Full, "CPUExecutionProvider"));
    }
    fn trial(ms: u64, pixel: u8) -> crate::Result<Trial> {
        Ok(Trial {
            time: Duration::from_millis(ms),
            outputs: vec![vec![pixel; 100]; 3],
        })
    }

    #[test]
    fn fastest_acceptable_mode_wins_without_trusting_one_good_sample() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let modes = [Full, Tf32, TensorRt, Fp16];
        let winner = choose(&modes, |mode| match mode {
            Full => trial(100, 30),
            Tf32 => trial(89, 30),
            TensorRt => trial(77, 30),
            Fp16 => {
                let mut result = trial(50, 30)?;
                result.outputs[2][0] = 33;
                Ok(result)
            }
        })
        .unwrap();
        assert_eq!(winner.mode, TensorRt);
        assert_eq!(
            choose(&modes, |mode| match mode {
                Full => trial(100, 30),
                Tf32 => trial(95, 30),
                _ => Err("missing".into()),
            })
            .unwrap()
            .mode,
            Full
        );
        assert_eq!(
            choose(&modes, |_| Err("Cancelled".into()))
                .unwrap_err()
                .to_string(),
            "Cancelled"
        );
    }

    #[test]
    fn actual_config_and_retries_keep_the_same_device() {
        let mut plan = Plan::new(
            Config::TensorRt {
                device: 2,
                vram_mib: 8192,
                fp16: false,
            },
            String::new(),
        );
        select_mode(&mut plan, Tf32, Shape::Tile);
        assert!(matches!(
            plan.config,
            Config::Cuda {
                device: 2,
                tf32: true,
                fixed: true,
                ..
            }
        ));
        assert_eq!(plan.retry("execution", "out of memory"), Some("retry_cuda"));
        assert!(matches!(
            plan.config,
            Config::Cuda {
                device: 2,
                tf32: false,
                fixed: true,
                ..
            }
        ));
        assert_eq!(plan.retry("execution", "failed"), Some("retry_dynamic"));
        assert!(matches!(
            plan.config,
            Config::Cuda {
                device: 2,
                tf32: false,
                fixed: false,
                ..
            }
        ));
    }

    #[test]
    fn a_failed_fast_mode_is_not_reused_or_applied_to_other_models() {
        let mut cache = Decisions::default();
        let key = Key {
            hash: "model-1",
            device: 1,
            shape: Shape::Tile,
        };
        let selected = Decision {
            mode: Fp16,
            ..Decision::full()
        };
        cache.save(key, selected);
        assert_eq!(cache.get(key), Some(selected));
        assert_eq!(cache.get(Key { device: 2, ..key }), None);
        assert_eq!(
            cache.get(Key {
                hash: "model-2",
                ..key
            }),
            None
        );
        assert_eq!(
            cache.get(Key {
                shape: Shape::Rife {
                    width: 128,
                    height: 128
                },
                ..key
            }),
            None
        );
        cache.save(key, Decision::full());
        assert_eq!(cache.get(key), Some(Decision::full()));
    }
    #[test]
    fn rife_samples_include_motion_phase_and_use_padded_dimensions() {
        let shape = Shape::Rife {
            width: 192,
            height: 128,
        };
        assert_eq!(shape.profile(), "1x7x128x192");
        assert_eq!(Shape::Tile.profile(), "1x3x140x140");
        let plane = 192 * 128;
        let mut input = vec![f32::NAN; 7 * plane];
        for (i, phase) in [0.25, 0.5, 0.75].into_iter().enumerate() {
            fill_sample(shape, i, &mut input);
            assert!(input.iter().all(|x| (0.0..=1.0).contains(x)));
            assert_ne!(&input[..3 * plane], &input[3 * plane..6 * plane]);
            assert!(input[6 * plane..].iter().all(|&v| v == phase));
        }
        assert_eq!(candidates(&gpu((8, 9), 4096), true, shape), [Full, Tf32]);
        assert_eq!(
            candidates(&gpu((8, 9), 8192), true, shape),
            [Full, Tf32, TensorRt, Fp16]
        );
        for mode in [TensorRt, Fp16, Tf32] {
            let mut plan = Plan::new(
                Config::TensorRt {
                    device: 3,
                    vram_mib: 8192,
                    fp16: false,
                },
                String::new(),
            );
            select_mode(&mut plan, mode, shape);
            assert!(!confirms(plan.config, "CPUExecutionProvider"));
            assert!(plan.retry("execution", "invalid output").is_some());
            assert!(matches!(
                plan.config,
                Config::Cuda {
                    device: 3,
                    fixed: false,
                    tf32: false,
                    ..
                }
            ));
            assert_eq!(plan.fallbacks, [Config::Cpu]);
        }
    }

    #[test]
    fn invalid_frame_or_precision_output_fails_closed() {
        let mut values = [0.5; 18];
        assert!(valid_rgb(&[1, 3, 2, 3], &values, 3, 2));
        assert!(!valid_rgb(&[1, 3, 3, 2], &values, 3, 2));
        assert!(!valid_rgb(&[1, 3, 2, 3], &values[..17], 3, 2));
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            values[17] = bad;
            assert!(!valid_rgb(&[1, 3, 2, 3], &values, 3, 2));
        }
    }

    #[test]
    fn cancelled_candidate_stops_before_later_trials() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let mut seen = vec![];
        let result = choose(&[Full, Tf32, TensorRt, Fp16], |mode| {
            seen.push(mode);
            if mode == Tf32 {
                return Err("Cancelled".into());
            }
            trial(120, 0)
        });
        assert_eq!(result.unwrap_err().to_string(), "Cancelled");
        assert_eq!(seen, [Full, Tf32]);
    }

    #[test]
    #[ignore = "requires verified photo models and local ONNX Runtime, includes RIFE if available"]
    fn model_probes_validate_shape_and_reject_cpu_as_cuda() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let assets = std::env::var_os("RESOGLIDE_PHOTOS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "target/m0-assets".into());
        crate::still::init_runtime(std::path::Path::new(
            &std::env::var_os("ORT_DYLIB_PATH").unwrap(),
        ))
        .unwrap();
        for (file, shape) in [
            ("model.onnx", Shape::Tile),
            ("RealESRGAN_x2plus.onnx", Shape::Tile),
            ("RealESRGAN_x4plus.onnx", Shape::Tile),
            (
                "rife_v4.25_lite.onnx",
                Shape::Rife {
                    width: 192,
                    height: 128,
                },
            ),
        ] {
            let mut path = assets.join(file);
            if !path.is_file() {
                match file {
                    "RealESRGAN_x2plus.onnx" => path = assets.join("2model.onnx"),
                    "RealESRGAN_x4plus.onnx" => path = assets.join("4model.onnx"),
                    "rife_v4.25_lite.onnx" => continue,
                    _ => {}
                }
            }
            let verified = models::load(&path, None).unwrap();
            let result = measure(&verified, Config::Cpu, shape, Full);
            assert_eq!(
                result.err().unwrap().to_string(),
                "Accelerator not used for precision sample",
                "{file}"
            );
        }
    }
    #[test]
    fn a_rebuilt_engine_cannot_inherit_another_engines_quality_or_time() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let approval = choose(&[Full, Fp16], |mode| {
            trial(if mode == Full { 100 } else { 75 }, 127)
        })
        .unwrap();
        let mut new_engine = trial(80, 127).unwrap();
        assert!(approval.accepts_engine(Fp16, &new_engine));
        assert!(!approval.accepts_engine(TensorRt, &new_engine));
        new_engine.outputs[2][17] = 155;
        assert!(!approval.accepts_engine(Fp16, &new_engine));
        assert!(!approval.accepts_engine(Fp16, &trial(91, 127).unwrap()));
        assert!(!Decision::full().accepts_engine(Fp16, &trial(55, 127).unwrap()));
    }

    #[test]
    fn calibration_purges_broken_engines_but_keeps_noisy_or_cancelled_trials() {
        assert!(invalid_engine("execution failed"));
        assert!(invalid_engine("Invalid precision sample"));
        assert!(!invalid_engine("Cancelled"));
        assert!(!invalid_engine("Unstable sample timing"));
    }
}
