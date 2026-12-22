use super::{
    Info, Reply, Workspace, assets, history, library::Library, media::Media, queue::Settings, task,
};
use resoglide_core::video::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_dialog::DialogExt;

pub struct Clip {
    runtime: FfmpegRuntime,
    digest: String,
    meta: VideoMetadata,
    details: Details,
}
#[derive(Clone, Serialize)]
pub struct Details {
    fps: f64,
    mode: &'static str,
    duration: Option<f64>,
    codec: String,
    audio: Vec<String>,
    ffmpeg: String,
    formats: Vec<Format>,
    decoders: Vec<&'static str>,
}
#[derive(Clone, Serialize)]
struct Format {
    ext: &'static str,
    encoder: String,
    candidates: Vec<&'static str>,
    copy: bool,
}
#[derive(Deserialize)]
pub struct Plan {
    spatial: bool,
    #[serde(default)]
    software: bool,
    target: Option<u32>,
    copy: bool,
    resume: Option<String>,
}
#[derive(Serialize)]
pub struct Job {
    id: String,
    path: String,
    frames: u64,
    model: String,
    resume: bool,
}
fn err(e: impl ToString) -> String {
    e.to_string()
}
pub fn kind(path: &Path) -> Option<Container> {
    Container::from_extension(path.extension()?.to_str()?)
}
fn workspace(app: &AppHandle) -> Reply<VideoWorkspace> {
    VideoWorkspace::open_or_create(
        app.path()
            .app_local_data_dir()
            .map_err(err)?
            .join("video-jobs"),
    )
    .map_err(err)
}
fn inspect(app: &AppHandle, path: &Path) -> Reply<Clip> {
    let limits = VideoLimits::default();
    validate_input_file(path, &limits).map_err(err)?;
    let digest = sha256_file_streaming(path).map_err(err)?.0;
    let runtime = crate::payload::video(app)?;
    let caps = &runtime.capabilities;
    let meta = inspect_video(&runtime, path, &limits).map_err(err)?;

    let v = &meta.primary_video;
    let packets = probe_packet_timestamps_bounded(
        &runtime,
        path,
        v.index,
        v.time_base,
        &limits,
        Some(limits.max_buffered_timestamps),
    )
    .map_err(err)?;
    let fps = validate_enhanceable_video(&meta, Some(&packets))
        .map_err(err)?
        .as_f64();
    let mode = match (v.frame_rate_mode, packets.frame_rate_mode) {
        (FrameRateMode::Variable, _) | (_, FrameRateMode::Variable) => "VFR",
        (FrameRateMode::Constant, _) | (_, FrameRateMode::Constant) => "CFR",
        _ => "?",
    };
    let formats = if select_checkpoint_codec(caps, None).is_ok() {
        caps.available_baseline_profiles(false)
            .into_iter()
            .filter_map(|p| {
                let audio = |policy| plan_audio_mux(&meta.audio_streams, p.container, caps, policy);
                audio(AudioCodecPolicy::PreserveOrTranscode).ok()?;
                Some(Format {
                    ext: p.container.extension(),
                    candidates: MediaAccelMode::Automatic
                        .encoders(caps, &p)
                        .into_iter()
                        .map(HwAccelKind::encoder)
                        .collect(),
                    encoder: p.encoder,
                    copy: audio(AudioCodecPolicy::CopyOnly).is_ok(),
                })
            })
            .collect()
    } else {
        vec![]
    };
    let details = Details {
        fps,
        mode,
        duration: v.duration_secs.or(meta.duration_secs),
        codec: v.codec_name.clone(),
        audio: meta
            .audio_streams
            .iter()
            .map(|a| {
                format!(
                    "#{} {} {} Hz · {} ch {}",
                    a.index,
                    a.codec_name,
                    a.sample_rate.unwrap_or_default(),
                    a.channels.unwrap_or_default(),
                    a.language.as_deref().unwrap_or("")
                )
            })
            .collect(),
        ffmpeg: runtime.ffmpeg_version.to_string(),
        decoders: MediaAccelMode::Automatic
            .decoders(caps, v)
            .into_iter()
            .map(HwAccelKind::decoder_method)
            .collect(),
        formats,
    };
    Ok(Clip {
        digest,
        runtime,
        meta,
        details,
    })
}
pub fn open(app: &AppHandle, ws: &mut Workspace, path: PathBuf) -> Reply<Info> {
    let clip = inspect(app, &path).map_err(|e| {
        if e == "Cancelled" || e.starts_with("ffmpeg:") || e.starts_with("ffmpeg_repair:") {
            e
        } else {
            format!("video_input:{e}")
        }
    })?;
    let v = &clip.meta.primary_video;
    let info = Info {
        name: path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        w: v.display_width,
        h: v.display_height,
        video: Some(clip.details.clone()),
        alpha: false,
        delays: vec![],
        plays: 1,
        gif: false,
    };
    app.state::<Media>().set(0, &path, clip.meta.container)?;
    *ws = Workspace {
        source: path,
        video: Some(clip),
        ..Default::default()
    };
    Ok(info)
}
fn is_checkpoint_visible(state: VideoJobState) -> bool {
    !matches!(state, VideoJobState::Completed | VideoJobState::Cancelled)
}
fn manifest(store: &VideoWorkspace, id: &str, path: &Path) -> Reply<VideoJobManifest> {
    let m =
        load_manifest(&store.job_dir(id).map_err(err)?, &VideoLimits::default()).map_err(err)?;
    if m.job_id != id || m.source.path != path || !is_checkpoint_visible(m.state) {
        return Err("video_job:".into());
    }
    Ok(m)
}
#[tauri::command]
pub async fn video_jobs(app: AppHandle, discard: Option<String>) -> Reply<Vec<Job>> {
    task(app, move |app, ws| {
        if ws.video.is_none() {
            return Err("video_job:".into());
        }
        let store = workspace(app)?;
        if let Some(id) = discard {
            manifest(&store, &id, &ws.source)?;
            store.cleanup_job(&id).map_err(err)?;
        }
        Ok(store
            .list_job_ids()
            .map_err(err)?
            .into_iter()
            .filter_map(|id| {
                let raw = store
                    .job_dir(&id)
                    .ok()
                    .and_then(|dir| load_manifest(&dir, &VideoLimits::default()).ok())?;
                if raw.job_id == id
                    && raw.source.path == ws.source
                    && raw.state == VideoJobState::Cancelled
                {
                    let _ = store.cleanup_job(&id);
                    return None;
                }
                if raw.job_id != id
                    || raw.source.path != ws.source
                    || !is_checkpoint_visible(raw.state)
                {
                    return None;
                }
                Some(Job {
                    id,
                    path: raw.output.output_path.display().to_string(),
                    frames: raw.completed_frames(),
                    resume: raw.state != VideoJobState::Failed
                        && supported_job(&raw.model.model_id, raw.output.interpolation),
                    model: job_label(&raw.model.model_id, raw.output.interpolation),
                })
            })
            .collect())
    })
    .await
}
fn video_spec(id: &str) -> Option<&'static resoglide_core::models::Model> {
    resoglide_core::models::find(id).filter(|m| m.kind == resoglide_core::models::ModelKind::Video)
}
fn job_label(id: &str, fps: Option<FrameRateEnhancement>) -> String {
    let motion = fps.is_some_and(FrameRateEnhancement::is_rife);
    match video_spec(id) {
        Some(m) if motion => format!("{} + RIFE", m.name),
        Some(m) => m.name.into(),
        None if id == "deterministic" && motion => "RIFE".into(),
        None => id.into(),
    }
}
fn supported_job(model: &str, fps: Option<FrameRateEnhancement>) -> bool {
    (video_spec(model).is_some() || (model == "deterministic" && fps.is_some()))
        && fps.is_none_or(FrameRateEnhancement::is_rife)
}

fn interpolation(target: Option<u32>, fps: f64, mode: &str) -> Reply<Option<FrameRateEnhancement>> {
    match target {
        None => Ok(None),
        Some(0) if mode == "CFR" && fps <= 60.0 => Ok(Some(FrameRateEnhancement::RifeDouble)),
        Some(n) if n <= 120 && f64::from(n) > fps => {
            let rate = Rational {
                num: n.into(),
                den: 1,
            };
            Ok(Some(FrameRateEnhancement::RifeTarget(rate)))
        }
        _ => Err("video_fps:".into()),
    }
}
#[derive(Serialize)]
pub struct Codecs {
    decoder: String,
    encoder: Option<String>,
    fallback: bool,
}
impl Codecs {
    fn new(decoder: String, encode: EncodeSummary) -> Self {
        Self {
            decoder,
            encoder: encode.timeline_verification.map(|_| encode.profile.encoder),
            fallback: encode.encoder_fallback,
        }
    }
}
#[derive(Serialize)]
#[serde(untagged)]
pub enum Export {
    Deferred {
        checkpoint: bool,
    },
    Finished {
        codecs: Codecs,
        path: String,
        provider: String,
        w: u32,
        h: u32,
    },
}

fn video_result<T>(result: Result<T, VideoError>) -> Reply<Option<T>> {
    match result {
        Err(VideoError::SavedForLater) => Ok(None),
        other => other.map(Some).map_err(err),
    }
}

#[tauri::command]
pub async fn process_video(
    app: AppHandle,
    mut settings: Settings,
    plan: Plan,
) -> Reply<Option<Export>> {
    task(app, move |app, ws| {
        let _job = app
            .state::<crate::updater::MaintenanceGate>()
            .begin_job(crate::updater::JobKind::Video)?;
        resoglide_core::reset();
        let clip = ws.video.as_ref().ok_or("video_job:")?;
        let runtime = crate::payload::video(app)?;
        if runtime != clip.runtime {
            return Err("ffmpeg:changed".into());
        }
        let store = workspace(app)?;
        let mut spatial = plan.spatial;
        let mut opts = VideoEnhanceOptions {
            accel_mode: if plan.software {
                MediaAccelMode::CpuOnly
            } else {
                MediaAccelMode::Automatic
            },
            ..Default::default()
        };
        let mut rec = RecoveryOptions {
            job_id: plan.resume.clone(),
            cleanup_policy: CleanupPolicy::RemoveJobDirOnComplete,
            ..Default::default()
        };
        let mut previous = None;
        if let Some(id) = plan.resume {
            let m = manifest(&store, &id, &ws.source)?;
            if !supported_job(&m.model.model_id, m.output.interpolation) {
                return Err("video_job:".into());
            }
            spatial = m.model.model_id != "deterministic";
            settings.model = m.model.model_id;
            settings.scale = m.enhancement.scale;
            settings.width = m.enhancement.target_width;
            settings.height = m.enhancement.target_height;
            settings.denoise = m.enhancement.denoise as u8;
            settings.processor = Some(m.execution.processor_preference.as_str().into());
            settings.format = m.output.container.extension().into();
            opts.audio_policy = m.audio.policy;
            rec.interpolation = m.output.interpolation;
            previous = Some(m.output.output_path);
        } else {
            rec.interpolation = interpolation(plan.target, clip.details.fps, clip.details.mode)?;
            if plan.copy {
                opts.audio_policy = AudioCodecPolicy::CopyOnly;
            }
        }
        let format = clip
            .details
            .formats
            .iter()
            .find(|f| {
                f.ext == settings.format
                    && (opts.audio_policy != AudioCodecPolicy::CopyOnly || f.copy)
            })
            .ok_or("video_format:")?;
        let ext = format.ext;
        let v = &clip.meta.primary_video;
        let preference = settings.normalize()?;
        let use_rife = rec.interpolation.is_some_and(FrameRateEnhancement::is_rife);
        rec.rife_preference = preference;
        if use_rife {
            let lib = Library::new(app)?;
            let rife_spec = resoglide_core::models::find("rife").ok_or("model_selection:")?;
            lib.load(rife_spec)?;
            rec.rife_model_path = Some(lib.path(rife_spec)?);
        }
        let (w, h) = if spatial {
            video_spec(&settings.model).ok_or("model_selection:")?;
            settings.denoise = 0;
            let spec = settings.spec()?;
            opts.scale = settings.scale;
            opts.target_width = settings.width;
            opts.target_height = settings.height;
            opts.denoise = settings.denoise.try_into()?;
            let profile = clip
                .runtime
                .capabilities
                .baseline_profile(Container::from_extension(ext).unwrap(), false)
                .map_err(err)?;
            let (_, out) =
                resolve_video_output_format(v.decoded_frame_format(), spec.scale, &opts, &profile)
                    .map_err(err)?;
            (out.width, out.height)
        } else {
            if rec.interpolation.is_none() || v.display_width % 2 != 0 || v.display_height % 2 != 0
            {
                return Err("video_format:".into());
            }
            settings = Settings {
                format: ext.into(),
                model: "RIFE v4.25 Lite".into(),
                processor: Some(preference.as_str().into()),
                auto: preference != resoglide_core::provider::Preference::Cpu,
                scale: 1,
                ..Default::default()
            };
            (v.display_width, v.display_height)
        };
        let stem = ws.source.file_stem().unwrap_or_default().to_string_lossy();
        let mut dialog = app
            .dialog()
            .file()
            .add_filter(ext, &[ext])
            .set_file_name(format!("{stem}-resoglide.{ext}"));
        if let Some(p) = &previous {
            dialog = dialog
                .set_directory(p.parent().ok_or("video_job:")?)
                .set_file_name(p.file_name().ok_or("video_job:")?.to_string_lossy());
        }
        let Some(file) = dialog.blocking_save_file() else {
            return Ok(None);
        };
        let path = file.into_path().map_err(err)?;
        if kind(&path).is_none_or(|c| c.extension() != ext) || previous.is_some_and(|p| p != path) {
            return Err("video_format:".into());
        }
        if path.symlink_metadata().is_ok() {
            return Err("video_exists:".into());
        }
        if sha256_file_streaming(&ws.source).map_err(err)?.0 != clip.digest {
            return Err("video_changed:".into());
        }
        #[cfg(feature = "private-media")]
        crate::payload::private_config(&app.path().resource_dir().map_err(err)?)?;
        let start = history::now();
        let _session = super::media_session(app, true)?;
        let timer = resoglide_core::control::ActiveTimer::now();
        let mut active_job = rec.job_id.clone();
        let result = (|| -> Reply<Option<(String, Codecs)>> {
            let report = |p: VideoProgress| {
                if let Some(id) = p.job_id.as_ref() {
                    active_job = Some(id.clone());
                }
                let _ = app.emit(
                    "video-progress",
                    (
                        format!("{:?}", p.stage),
                        p.completed_frames,
                        p.total_frames,
                        p.eta_secs,
                        p.provider,
                        p.frame_tiles_done,
                        p.frame_tiles_total,
                    ),
                );
            };
            if spatial {
                let lib = Library::new(app)?;
                let _lease = lib.lease()?;
                assets::init(app)?;
                let spec = settings.spec()?;
                let _pin = lib.pin(spec, false)?;
                let cached = crate::library::Warmup::take(app, spec.kind);
                let mut runner = lib.runner(spec, preference, cached)?;
                let result = video_result(enhance_video_resumable(
                    &clip.runtime,
                    &mut runner,
                    &store,
                    &ws.source,
                    &path,
                    &opts,
                    &rec,
                    report,
                ))?;
                Ok(result.map(|result| {
                    (
                        result.summary.provider,
                        Codecs::new(result.summary.decode.decoder, result.summary.encode),
                    )
                }))
            } else {
                crate::library::Warmup::discard(app);
                if use_rife {
                    assets::init(app)?;
                }
                let result = video_result(run_checkpointed_pipeline(
                    &clip.runtime,
                    &store,
                    &ws.source,
                    &path,
                    &mut IdentityProcessor,
                    &opts,
                    &rec,
                    report,
                ))?;
                Ok(result
                    .map(|result| (result.provider, Codecs::new(result.decoder, result.encode))))
            }
        })();
        if matches!(result, Ok(None)) {
            return Ok(Some(Export::Deferred { checkpoint: true }));
        }
        if matches!(&result, Err(e) if e == "Cancelled")
            && let Some(id) = active_job.as_deref()
            && store
                .job_dir(id)
                .ok()
                .and_then(|dir| load_manifest(&dir, &VideoLimits::default()).ok())
                .is_some_and(|m| m.state == VideoJobState::Cancelled)
        {
            let _ = store.cleanup_job(id);
        }
        let record = history::Record {
            id: String::new(),
            start,
            end: history::now(),
            elapsed: timer.elapsed().as_millis() as u64,
            batch: false,
            source: ws.source.clone(),
            output: result.is_ok().then(|| path.clone()),
            w: v.display_width,
            h: v.display_height,
            frames: v.exact_frame_count.unwrap_or_default() as u32,
            gif: false,
            settings,
            state: super::outcome(&result),
            digest: None,
        };
        history::save(app, |s| s.append(vec![record]));
        let (provider, codecs) = result
            .map_err(|e| {
                if e == "Cancelled" || e.starts_with("model_") || e.starts_with("runtime_") {
                    e
                } else {
                    format!("video_failed:{e}")
                }
            })?
            .ok_or("video_job:")?;
        app.state::<Media>().set(1, &path, kind(&path).unwrap())?;
        Ok(Some(Export::Finished {
            codecs,
            provider,
            path: path.display().to_string(),
            w,
            h,
        }))
    })
    .await
}
#[test]
fn video_models_are_exclusive() {
    use FrameRateEnhancement::{Double, RifeDouble};
    for old in ["anime", "x2plus", "x4plus"] {
        assert!(!supported_job(old, Some(RifeDouble)));
        assert!(!supported_job(old, None));
    }
    assert!(!supported_job("deterministic", None));
    for (id, name) in [
        ("animevideov3", "AnimeVideo-v3"),
        ("general-x4v3", "General-x4v3"),
    ] {
        assert!(!supported_job(id, Some(Double)));
        assert!(supported_job(id, None));
        assert!(supported_job(id, Some(RifeDouble)));
        assert_eq!(job_label(id, None), name);
        assert_eq!(job_label(id, Some(RifeDouble)), format!("{name} + RIFE"));
    }
    assert!(!supported_job("retired-video-model", None));
    assert!(supported_job("deterministic", Some(RifeDouble)));
}

#[test]
fn validate_desktop_rate() {
    assert!(interpolation(Some(0), 24.0, "VFR").is_err());
    assert!(interpolation(Some(0), 60.0, "CFR").is_ok());
    assert!(
        interpolation(Some(0), 60.0, "CFR")
            .unwrap()
            .unwrap()
            .is_rife()
    );
    assert!(interpolation(Some(24), 24.0, "CFR").is_err());
    assert!(interpolation(Some(121), 30.0, "CFR").is_err());
    assert!(interpolation(Some(120), 29.97, "VFR").is_ok());
    assert!(
        interpolation(Some(120), 29.97, "VFR")
            .unwrap()
            .unwrap()
            .is_rife()
    );
}
#[test]
fn user_cancelled_jobs_are_hidden_from_checkpoints() {
    assert!(!is_checkpoint_visible(VideoJobState::Cancelled));
    assert!(!is_checkpoint_visible(VideoJobState::Completed));
    assert!(is_checkpoint_visible(VideoJobState::Running));
    assert!(is_checkpoint_visible(VideoJobState::Finalizing));
    assert!(is_checkpoint_visible(VideoJobState::Interrupted));
    assert!(is_checkpoint_visible(VideoJobState::Resumable));
}
