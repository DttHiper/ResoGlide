//! RIFE v4.25 Lite ONNX optical-flow frame interpolation backend.
//!
//! Packs two adjacent lossless RGB24 frames (`left`, `right`) and a normalized
//! phase `t` in `(0.0, 1.0)` into a single `[1, 7, H_pad, W_pad]` FP32 tensor
//! padded to a multiple of 64 via edge replication, runs a static-shape
//! Core ML MLProgram (or platform GPU / CPU) ONNX Runtime session, and reports
//! verified ORT execution provider evidence.

use super::{VideoError, VideoFrame, check_cancelled};
use crate::{
    inference, models,
    provider::{self, Config, Plan, Preference, cuda_mem_limit_mib},
};
use ort::{ep::CoreML, session::Session, value::TensorRef};
use std::path::Path;

const U8_TO_F32: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = i as f32 / 255.0;
        i += 1;
    }
    lut
};

pub(super) struct RifeSession {
    session: Session,
    plan: Plan,
    provider: String,
    profiled: bool,
    model_bytes: Vec<u8>,
    width: usize,
    height: usize,
    pad_w: usize,
    pad_h: usize,
    input: Vec<f32>,
    last_phase: Option<f32>,
    _profile_dir: tempfile::TempDir,
}

fn cfg_label(config: Config) -> &'static str {
    match config {
        Config::Cpu => "CPU",
        Config::CoreMl { fixed: true } => "Core ML fixed",
        Config::CoreMl { fixed: false } => "Core ML dynamic",
        Config::TensorRt { .. } => "TensorRT",
        Config::Cuda { .. } => "CUDA",
        Config::DirectMl { .. } => "DirectML",
        Config::MiGraphX { .. } => "MIGraphX",
        Config::OpenVino { .. } => "OpenVINO GPU",
    }
}

fn align64(n: usize) -> usize {
    n.div_ceil(64).max(1) * 64
}

fn rife_config(config: Config) -> Config {
    match config {
        Config::Cpu => Config::Cpu,
        Config::CoreMl { .. } => Config::CoreMl { fixed: true },
        Config::TensorRt { device, vram_mib } => Config::Cuda {
            device,
            fixed: false,
            mem_limit_mib: cuda_mem_limit_mib(vram_mib),
        },
        Config::Cuda {
            device,
            mem_limit_mib,
            ..
        } => Config::Cuda {
            device,
            fixed: false,
            mem_limit_mib,
        },
        Config::DirectMl {
            device, discrete, ..
        } => Config::DirectMl {
            device,
            fixed: false,
            discrete,
        },
        Config::MiGraphX {
            device, vram_mib, ..
        } => Config::MiGraphX {
            device,
            fixed: false,
            vram_mib,
        },
        Config::OpenVino {
            gpu_index, plugin, ..
        } => Config::OpenVino {
            gpu_index,
            fixed: false,
            plugin,
        },
    }
}

fn build_rife_session(
    bytes: &[u8],
    config: Config,
    pad_w: usize,
    pad_h: usize,
    profile_dir: &Path,
) -> crate::Result<Session> {
    if let Config::CoreMl { fixed: true } = config {
        let avail = std::thread::available_parallelism().map_or(3, |n| n.get());
        let mut ep = CoreML::default()
            .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
            .with_compute_units(ort::ep::coreml::ComputeUnits::All)
            .with_static_input_shapes(true);
        if let Some(cache_dir) = crate::still::coreml_cache_dir()
            && std::fs::create_dir_all(&cache_dir).is_ok()
            && let Some(cache_str) = cache_dir.to_str()
        {
            ep = ep.with_model_cache_dir(cache_str);
        }
        let session = Session::builder()?
            .with_intra_threads(avail.min(4))?
            .with_inter_threads(1)?
            .with_profiling(profile_dir.join("profile"))?
            .with_dimension_override("batch", 1)?
            .with_dimension_override("height", pad_h as i64)?
            .with_dimension_override("width", pad_w as i64)?
            .with_execution_providers([ep.build().error_on_failure()])?
            .commit_from_memory(bytes)?;
        return Ok(session);
    }
    inference::build_session(bytes, config, profile_dir)
}

fn is_scene_cut_or_identical(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    let change: u64 = a
        .iter()
        .zip(b)
        .step_by(7)
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    change > 64 * a.len().div_ceil(7) as u64
}

#[allow(clippy::too_many_arguments)]
fn pack_frame_planes(
    rgb: &[u8],
    w: usize,
    h: usize,
    pad_w: usize,
    pad_h: usize,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    let workers = if pad_h >= 256 {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 6)
    } else {
        1
    };
    let rows_per_worker = pad_h.div_ceil(workers);
    let pack_band = |y_start: usize,
                     y_end: usize,
                     r_band: &mut [f32],
                     g_band: &mut [f32],
                     b_band: &mut [f32]| {
        for (local_y, y) in (y_start..y_end).enumerate() {
            let sy = y.min(h - 1) * w * 3;
            let dst_row = local_y * pad_w;
            let src_row = &rgb[sy..sy + w * 3];
            for (x, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
                let d = dst_row + x;
                r_band[d] = U8_TO_F32[px[0] as usize];
                g_band[d] = U8_TO_F32[px[1] as usize];
                b_band[d] = U8_TO_F32[px[2] as usize];
            }
            if pad_w > w {
                let last = dst_row + w - 1;
                let lr = r_band[last];
                let lg = g_band[last];
                let lb = b_band[last];
                r_band[dst_row + w..dst_row + pad_w].fill(lr);
                g_band[dst_row + w..dst_row + pad_w].fill(lg);
                b_band[dst_row + w..dst_row + pad_w].fill(lb);
            }
        }
    };
    if workers <= 1 {
        pack_band(0, pad_h, r, g, b);
        return;
    }
    std::thread::scope(|s| {
        let mut r_rem = r;
        let mut g_rem = g;
        let mut b_rem = b;
        for idx in 0..workers {
            let y_start = (idx * rows_per_worker).min(pad_h);
            let y_end = ((idx + 1) * rows_per_worker).min(pad_h);
            if y_start >= y_end {
                break;
            }
            let len = (y_end - y_start) * pad_w;
            let (r_band, r_next) = r_rem.split_at_mut(len);
            let (g_band, g_next) = g_rem.split_at_mut(len);
            let (b_band, b_next) = b_rem.split_at_mut(len);
            r_rem = r_next;
            g_rem = g_next;
            b_rem = b_next;
            s.spawn(move || pack_band(y_start, y_end, r_band, g_band, b_band));
        }
    });
}

fn unpack_rgb(
    r_plane: &[f32],
    g_plane: &[f32],
    b_plane: &[f32],
    w: usize,
    h: usize,
    out_w: usize,
    out: &mut [u8],
) {
    let workers = if h >= 256 {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 6)
    } else {
        1
    };
    let rows_per_worker = h.div_ceil(workers);
    let unpack_band = |y_start: usize, y_end: usize, dst: &mut [u8]| {
        for (local_y, y) in (y_start..y_end).enumerate() {
            let src_row = y * out_w;
            let dst_row = &mut dst[local_y * w * 3..(local_y + 1) * w * 3];
            for (x, px) in dst_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let s = src_row + x;
                px[0] = (r_plane[s].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                px[1] = (g_plane[s].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                px[2] = (b_plane[s].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    };
    if workers <= 1 {
        unpack_band(0, h, out);
        return;
    }
    std::thread::scope(|s| {
        let mut rem = out;
        for idx in 0..workers {
            let y_start = (idx * rows_per_worker).min(h);
            let y_end = ((idx + 1) * rows_per_worker).min(h);
            if y_start >= y_end {
                break;
            }
            let (band, next) = rem.split_at_mut((y_end - y_start) * w * 3);
            rem = next;
            s.spawn(move || unpack_band(y_start, y_end, band));
        }
    });
}

impl RifeSession {
    pub(super) fn open(
        path: &Path,
        preference: Preference,
        width: u32,
        height: u32,
    ) -> Result<Self, VideoError> {
        check_cancelled()?;
        let spec = models::find("rife")
            .ok_or_else(|| VideoError::Inference("RIFE model spec missing from catalog".into()))?;
        let verified = models::load(path, Some(spec))
            .map_err(|e| VideoError::Inference(format!("RIFE model load failed: {e}")))?;

        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        let pad_w = align64(w);
        let pad_h = align64(h);
        let profile_dir = tempfile::tempdir()?;

        // Pass a representative multi-frame video workload so Automatic selects
        // the platform hardware accelerator instead of the small-still CPU fast path.
        let selected =
            provider::capabilities().select(preference, (width.max(256), height.max(256), 60));
        let preferred_cfg = rife_config(selected.config);
        let preferred_plan = Plan::new(preferred_cfg, selected.reason.clone());

        let (session, plan) = match build_rife_session(
            &verified.bytes,
            preferred_cfg,
            pad_w,
            pad_h,
            profile_dir.path(),
        ) {
            Ok(session) => (session, preferred_plan),
            Err(err) if preferred_cfg != Config::Cpu => {
                check_cancelled()?;
                let fallback_note = format!("{} initialization: {err}", cfg_label(preferred_cfg));
                let session = build_rife_session(
                    &verified.bytes,
                    Config::Cpu,
                    pad_w,
                    pad_h,
                    profile_dir.path(),
                )
                .map_err(|cpu_err| {
                    VideoError::Inference(format!(
                        "RIFE failed on {} ({err}) and CPU fallback ({cpu_err})",
                        cfg_label(preferred_cfg)
                    ))
                })?;
                (session, Plan::new(Config::Cpu, fallback_note))
            }
            Err(err) => {
                return Err(VideoError::Inference(format!(
                    "RIFE session initialization failed: {err}"
                )));
            }
        };

        let initial_provider = plan.evidence(
            if plan.config == Config::Cpu {
                "CPUExecutionProvider"
            } else {
                ""
            },
            provider::capabilities(),
        );

        Ok(Self {
            session,
            plan,
            provider: initial_provider,
            profiled: false,
            model_bytes: verified.bytes,
            width: w,
            height: h,
            pad_w,
            pad_h,
            input: vec![0.0; 7 * pad_w * pad_h],
            last_phase: None,
            _profile_dir: profile_dir,
        })
    }

    pub(super) fn provider(&self) -> &str {
        &self.provider
    }

    fn fallback_to_cpu(&mut self, reason: &str) -> Result<(), VideoError> {
        check_cancelled()?;
        let note = format!("{} execution: {reason}", cfg_label(self.plan.config));
        let session = build_rife_session(
            &self.model_bytes,
            Config::Cpu,
            self.pad_w,
            self.pad_h,
            self._profile_dir.path(),
        )
        .map_err(|e| VideoError::Inference(format!("RIFE CPU fallback failed: {e}")))?;
        self.session = session;
        self.plan = Plan::new(Config::Cpu, note);
        self.profiled = false;
        self.provider = self
            .plan
            .evidence("CPUExecutionProvider", provider::capabilities());
        Ok(())
    }

    fn run_once(&mut self, out: &mut [u8]) -> Result<(), String> {
        let tensor = TensorRef::from_array_view((
            [1usize, 7, self.pad_h, self.pad_w],
            self.input.as_slice(),
        ))
        .map_err(|e| e.to_string())?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => tensor])
            .map_err(|e| e.to_string())?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        if dims.len() != 4
            || dims[0] != 1
            || dims[1] != 3
            || dims[2] < self.height
            || dims[3] < self.width
        {
            return Err(format!(
                "Unexpected RIFE output shape {dims:?} for input {}x{}",
                self.width, self.height
            ));
        }
        let out_h = dims[2];
        let out_w = dims[3];
        let plane = out_h * out_w;
        unpack_rgb(
            &data[0..plane],
            &data[plane..2 * plane],
            &data[2 * plane..3 * plane],
            self.width,
            self.height,
            out_w,
            out,
        );
        drop(outputs);
        if !self.profiled {
            self.profiled = true;
            if let Ok(executed) = inference::providers(&mut self.session) {
                self.provider = self.plan.evidence(&executed, provider::capabilities());
            }
        }
        Ok(())
    }

    pub(super) fn interpolate(
        &mut self,
        left: &VideoFrame,
        right: &VideoFrame,
        phase: f64,
        out: &mut [u8],
    ) -> Result<(), VideoError> {
        check_cancelled()?;
        if is_scene_cut_or_identical(&left.data, &right.data) {
            out.copy_from_slice(if phase <= 0.5 {
                &left.data
            } else {
                &right.data
            });
            return Ok(());
        }
        let w = left.format.width as usize;
        let h = left.format.height as usize;
        if w != self.width || h != self.height {
            return Err(VideoError::FrameContract(format!(
                "RIFE frame size changed from {}x{} to {w}x{h}",
                self.width, self.height
            )));
        }
        let plane = self.pad_w * self.pad_h;
        let (c0, rest) = self.input.split_at_mut(plane);
        let (c1, rest) = rest.split_at_mut(plane);
        let (c2, rest) = rest.split_at_mut(plane);
        let (c3, rest) = rest.split_at_mut(plane);
        let (c4, rest) = rest.split_at_mut(plane);
        let (c5, c6) = rest.split_at_mut(plane);
        pack_frame_planes(&left.data, w, h, self.pad_w, self.pad_h, c0, c1, c2);
        pack_frame_planes(&right.data, w, h, self.pad_w, self.pad_h, c3, c4, c5);
        let p = phase.clamp(0.0, 1.0) as f32;
        if self.last_phase != Some(p) {
            c6.fill(p);
            self.last_phase = Some(p);
        }

        if let Err(err) = self.run_once(out) {
            check_cancelled()?;
            if self.plan.config != Config::Cpu {
                self.fallback_to_cpu(&err)?;
                self.run_once(out)
                    .map_err(|cpu_err| VideoError::Inference(format!("RIFE failed: {cpu_err}")))?;
            } else {
                return Err(VideoError::Inference(format!("RIFE failed: {err}")));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{FrameFormat, FrameTimestamp, Rational};

    #[test]
    fn rife_enhancement_key_roundtrip() {
        use crate::video::FrameRateEnhancement;
        assert_eq!(FrameRateEnhancement::RifeDouble.key(), "rife-v4:2x");
        assert_eq!(
            FrameRateEnhancement::parse("rife-v4:2x").unwrap(),
            FrameRateEnhancement::RifeDouble
        );
        let target = FrameRateEnhancement::RifeTarget(Rational::new(60, 1).unwrap());
        assert_eq!(target.key(), "rife-v4:target:60/1");
        assert_eq!(
            FrameRateEnhancement::parse("rife-v4:target:60/1").unwrap(),
            target
        );
        assert!(target.is_rife());
        assert!(!FrameRateEnhancement::Double.is_rife());
    }

    #[test]
    #[ignore = "requires verified ORT runtime and RIFE v4.25 Lite ONNX model"]
    fn rife_real_onnx_interpolates_shifted_frame() {
        let model = Path::new("target/m0-assets/rife_v4.25_lite.onnx");
        if !model.is_file() {
            return;
        }
        let fmt = FrameFormat::rgb24(128, 96);
        let ts = FrameTimestamp::from_pts(0, Some(0), Rational::new(1, 30).unwrap(), Some(1));
        let make_box = |cx: usize| {
            let mut data = vec![20u8; 128 * 96 * 3];
            for y in 24..72 {
                for x in cx..(cx + 24) {
                    let i = (y * 128 + x) * 3;
                    data[i] = 240;
                    data[i + 1] = 80;
                    data[i + 2] = 40;
                }
            }
            VideoFrame::new(fmt, ts, data).unwrap()
        };
        let left = make_box(24);
        let right = make_box(48);
        let mut out = vec![0u8; 128 * 96 * 3];

        let mut session = RifeSession::open(model, Preference::Automatic, 128, 96).unwrap();
        let started = std::time::Instant::now();
        session.interpolate(&left, &right, 0.5, &mut out).unwrap();
        let elapsed_ms = started.elapsed().as_millis();
        eprintln!(
            "RIFE 128x96 test: provider={} elapsed={}ms",
            session.provider(),
            elapsed_ms
        );
        assert!(
            session.provider().contains("ExecutionProvider")
                && session.provider().contains("session="),
            "Expected verified ORT provider evidence, got: {}",
            session.provider()
        );
        let mid_idx = (48 * 128 + 48) * 3;
        assert!(
            out[mid_idx] > 140,
            "Expected interpolated red box around midpoint x=48, got RGB=({},{},{})",
            out[mid_idx],
            out[mid_idx + 1],
            out[mid_idx + 2]
        );
    }
}
