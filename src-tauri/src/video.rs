pub mod estimate;
pub mod live;
mod plan;
use plan::{Schedule, Timeline};
pub mod preview;
pub mod serial;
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
    destination: Option<PathBuf>,
    timing: SourceTimingInfo,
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
    subtitles: Vec<Caption>,
    ffmpeg: String,
    formats: Vec<Format>,
    decoders: Vec<&'static str>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Caption {
    index: usize,
    codec: String,
    language: Option<String>,
    default: bool,
    forced: bool,
    formats: Vec<String>,
    sidecar: Option<String>,
}
#[derive(Clone, Serialize)]
struct Format {
    ext: &'static str,
    encoder: String,
    candidates: Vec<&'static str>,
    copy: bool,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Plan {
    spatial: bool,
    #[serde(default)]
    software: bool,
    target: Option<u32>,
    copy: bool,
    resume: Option<String>,
    #[serde(flatten)]
    timeline: Timeline,
}
#[derive(Serialize)]
pub struct Job {
    id: String,
    path: String,
    frames: u64,
    model: String,
    source: String,
    bytes: u64,
    requires: Vec<String>,
    reason: Option<&'static str>,
    #[serde(flatten)]
    timeline: Timeline,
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
    let timing = video_timing(&meta, Some(&packets)).map_err(err)?;
    let fps = timing.effective_frame_rate.as_f64();
    let mode = match timing.frame_rate_mode {
        FrameRateMode::Constant => "CFR",
        FrameRateMode::Variable => "VFR",
        FrameRateMode::Unknown => "?",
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
        subtitles: meta
            .subtitles
            .iter()
            .map(|s| Caption {
                index: s.index,
                codec: s.codec.clone(),
                language: s.language.clone(),
                default: s.default,
                forced: s.forced,
                formats: Container::OUTPUTS
                    .into_iter()
                    .filter(|c| s.compatible(*c))
                    .map(|c| c.extension().to_owned())
                    .collect(),
                sidecar: s.sidecar().map(|(ext, _)| ext.to_owned()),
            })
            .collect(),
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
        destination: None,
        timing,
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
    activate(app, ws, path, clip)
}
fn activate(app: &AppHandle, ws: &mut Workspace, path: PathBuf, clip: Clip) -> Reply<Info> {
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
fn saved(store: &VideoWorkspace, id: &str) -> Reply<VideoJobManifest> {
    let m =
        load_manifest(&store.job_dir(id).map_err(err)?, &VideoLimits::default()).map_err(err)?;
    if m.job_id != id || !is_checkpoint_visible(m.state) {
        return Err("video_job:".into());
    }
    Ok(m)
}

fn describe(store: &VideoWorkspace, id: String) -> Option<Job> {
    let dir = store.job_dir(&id).ok()?;
    let bytes = std::fs::read_dir(&dir)
        .ok()?
        .flatten()
        .filter_map(|e| {
            std::fs::symlink_metadata(e.path())
                .ok()
                .filter(|m| m.is_file())
        })
        .fold(0u64, |n, m| n.saturating_add(m.len()));
    let Ok(m) = load_manifest(&dir, &VideoLimits::default()) else {
        return dir.join(MANIFEST_FILE).is_file().then(|| Job {
            id: id.clone(),
            source: id,
            path: String::new(),
            bytes,
            frames: 0,
            model: String::new(),
            requires: vec![],
            reason: Some("damaged"),
            timeline: VideoEdit::default().into(),
        });
    };
    if m.job_id != id || !is_checkpoint_visible(m.state) {
        return None;
    }
    let mut requires = Vec::new();
    if m.model.model_id != "deterministic" {
        requires.push(m.model.model_id.clone());
    }
    if m.output.interpolation.is_some() {
        requires.push("rife".into());
    }
    let reason = if store.is_job_locked(&id).unwrap_or(true) {
        Some("locked")
    } else if !supported_manifest(&m)
        || video_spec(&m.model.model_id).is_some_and(|spec| spec.hash != m.model.model_sha256)
    {
        Some("model")
    } else if !m.recovery_eligible {
        Some("failed")
    } else if !std::fs::symlink_metadata(&m.source.path)
        .is_ok_and(|f| f.is_file() && f.len() == m.source.file_size)
    {
        Some("source")
    } else if m.output.output_path.exists() && m.workspace.expected_final_sha256.is_none() {
        Some("exists")
    } else if !m.output.output_path.parent().is_some_and(Path::is_dir) {
        Some("folder")
    } else if m.segments.iter().any(|seg| {
        !std::fs::symlink_metadata(dir.join(&seg.relative_path))
            .is_ok_and(|f| f.is_file() && f.len() == seg.byte_size)
    }) {
        Some("damaged")
    } else {
        None
    };
    Some(Job {
        id,
        bytes,
        requires,
        reason,
        source: m
            .source
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        path: m.output.output_path.display().to_string(),
        frames: m.completed_frames(),
        timeline: m.output.edit.into(),
        model: job_label(&m.model.model_id, m.output.interpolation),
    })
}

#[tauri::command]
pub async fn video_jobs(app: AppHandle, discard: Option<String>) -> Reply<Vec<Job>> {
    if discard.is_some() {
        crate::power::cancel(&app);
    }
    task(app, move |app, _| {
        let store = workspace(app)?;
        if let Some(id) = discard {
            if describe(&store, id.clone()).is_none() {
                return Err("video_job:".into());
            }
            store.cleanup_job(&id).map_err(err)?;
        }
        Ok(store
            .list_job_ids()
            .map_err(err)?
            .into_iter()
            .filter_map(|id| describe(&store, id))
            .collect())
    })
    .await
}

#[tauri::command]
pub async fn open_checkpoint(
    app: AppHandle,
    id: String,
    relink: bool,
) -> Reply<Option<plan::Checkpoint>> {
    crate::power::cancel(&app);
    task(app, move |app, ws| {
        resoglide_core::reset();
        let store = workspace(app)?;
        let m = saved(&store, &id)?;
        let path = if relink {
            let Some(file) = app
                .dialog()
                .file()
                .add_filter("Video", &["mp4", "mov", "webm", "mkv"])
                .blocking_pick_file()
            else {
                return Ok(None);
            };
            let path = file.into_path().map_err(err)?;
            if kind(&path) != Some(m.source.container) {
                return Err("video_changed:".into());
            }
            store
                .relink_source(&id, &path, &VideoLimits::default())
                .map_err(|e| format!("video_changed:{e}"))?;
            path
        } else {
            m.source.path.clone()
        };
        let clip = inspect(app, &path)?;
        if clip.digest != m.source.sha256 {
            return Err("video_changed:".into());
        }
        Ok(Some(plan::Checkpoint {
            plan: Plan::from_saved(&m, clip.timing.effective_frame_rate)?,
            settings: plan::saved_settings(&m),
            info: activate(app, ws, path, clip)?,
        }))
    })
    .await
}
fn choose_path(app: &AppHandle, source: &Path, ext: &str) -> Reply<Option<PathBuf>> {
    let stem = source.file_stem().unwrap_or_default().to_string_lossy();
    let Some(file) = app
        .dialog()
        .file()
        .add_filter(ext, &[ext])
        .set_file_name(format!("{stem}-resoglide.{ext}"))
        .blocking_save_file()
    else {
        return Ok(None);
    };
    let path = file.into_path().map_err(err)?;
    if kind(&path).is_none_or(|c| c.extension() != ext) {
        return Err("video_format:".into());
    }
    if path.symlink_metadata().is_ok() {
        return Err("video_exists:".into());
    }
    Ok(Some(path))
}

#[tauri::command]
pub async fn video_destination(app: AppHandle, format: String) -> Reply<Option<String>> {
    crate::power::cancel(&app);
    task(app, move |app, ws| {
        let clip = ws.video.as_mut().ok_or("video_job:")?;
        let ext = clip
            .details
            .formats
            .iter()
            .find(|f| f.ext == format)
            .ok_or("video_format:")?
            .ext;
        let Some(path) = choose_path(app, &ws.source, ext)? else {
            return Ok(None);
        };
        clip.destination = Some(path.clone());
        Ok(Some(path.display().to_string()))
    })
    .await
}

#[derive(Serialize)]
pub struct Budget {
    frames: Option<u64>,
    uncertain: bool,
    temp: u64,
    output: u64,
    same: bool,
    required: u64,
    final_required: u64,
    free: u64,
    final_free: u64,
    fits: bool,
    destination: Option<String>,
}

fn cost(
    clip: &Clip,
    schedule: &Schedule,
    out: FrameFormat,
    root: &Path,
    parent: &Path,
) -> Reply<DiskSpaceEstimate> {
    let limits = VideoLimits::default();
    let timing = &schedule.timing;
    Ok(estimate_disk_space(
        out,
        timing.reliable_total_frames,
        schedule.edit.source_bytes(
            clip.meta.file_size,
            clip.meta.primary_video.duration_secs,
            timing.source_duration_secs,
        ),
        clip.meta.primary_video.decoded_frame_format(),
        timing.source_duration_secs,
        timing.effective_frame_rate,
        select_checkpoint_codec(&clip.runtime.capabilities, None).map_err(err)?,
        segment_length(timing, None, &limits),
        root,
        parent,
        &limits,
    )
    .with_interpolation(timing.effective_frame_rate, schedule.mode))
}

#[tauri::command]
pub async fn video_budget(
    app: AppHandle,
    plan: Plan,
    format: String,
    width: u32,
    height: u32,
) -> Reply<Budget> {
    task(app, move |app, ws| {
        let clip = ws.video.as_mut().ok_or("video_job:")?;
        resoglide_core::reset();
        let schedule = plan.schedule(clip, &format)?;
        let path = clip
            .destination
            .as_ref()
            .filter(|p| kind(p).is_some_and(|v| v.extension() == format));
        let store = workspace(app)?;
        let parent = path.unwrap_or(&ws.source).parent().ok_or("video_format:")?;
        let limits = VideoLimits::default();
        let timing = &schedule.timing;
        let frames = schedule.frames;
        let out = FrameFormat::rgb24(width, height);
        out.validate(&limits).map_err(err)?;
        let est = cost(clip, &schedule, out, store.root(), parent)?;
        let free = est.available(store.root(), parent).map_err(err)?;
        Ok(Budget {
            frames,
            uncertain: timing.video_duration_ticks.is_none()
                || timing.reliable_total_frames.is_none(),
            temp: est.estimated_checkpoint_bytes,
            output: est.estimated_final_output_bytes,
            same: est.same_volume,
            required: est.required_workspace_bytes,
            final_required: est.required_output_bytes,
            free: free.0,
            final_free: free.1,
            fits: est.fits(free),
            destination: path.map(|p| p.display().to_string()),
        })
    })
    .await
}

#[tauri::command]
pub async fn save_subtitle(
    app: AppHandle,
    index: usize,
    queued: Option<String>,
) -> Reply<Option<String>> {
    crate::power::cancel(&app);
    task(app, move |app, ws| {
        resoglide_core::reset();
        let item = queued
            .map(|id| serial::subtitle_source(app, &id))
            .transpose()?;
        let (source, clip) = match &item {
            Some((path, clip)) => (path, clip),
            None => (&ws.source, ws.video.as_ref().ok_or("video_job:")?),
        };
        let sub = clip
            .meta
            .subtitles
            .iter()
            .find(|s| s.index == index)
            .ok_or("video_input:")?;
        let (ext, _) = sub.sidecar().ok_or("video_format:")?;
        let stem = source.file_stem().unwrap_or_default().to_string_lossy();
        let Some(file) = app
            .dialog()
            .file()
            .add_filter(ext, &[ext])
            .set_file_name(format!("{stem}.sub-{index}.{ext}"))
            .blocking_save_file()
        else {
            return Ok(None);
        };
        let path = file.into_path().map_err(err)?;
        if path.extension().and_then(|s| s.to_str()) != Some(ext) || path.symlink_metadata().is_ok()
        {
            return Err("video_exists:".into());
        }
        if sha256_file_streaming(source).map_err(err)?.0 != clip.digest {
            return Err("video_changed:".into());
        }
        export_subtitle(&clip.runtime, source, sub, &path).map_err(err)?;
        Ok(Some(path.display().to_string()))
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
        None if id == "deterministic" => "1×".into(),
        None => id.into(),
    }
}
fn supported_manifest(m: &VideoJobManifest) -> bool {
    supported_job(&m.model.model_id, m.output.interpolation)
        || (m.model.model_id == "deterministic"
            && m.output.interpolation.is_none()
            && m.output.edit.is_active()
            && m.output.edit.slow == 1)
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
        #[serde(flatten)]
        timeline: Timeline,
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
        Err(e @ VideoError::InsufficientDiskSpace { .. }) => Err(format!("video_space:{e}")),
        other => other.map(Some).map_err(err),
    }
}

#[tauri::command]
pub async fn process_video(
    app: AppHandle,
    settings: Settings,
    plan: Plan,
    sleep_after: Option<bool>,
) -> Reply<Option<Export>> {
    let sleep = crate::power::begin(&app, sleep_after);
    task(app, move |app, ws| {
        resoglide_core::reset();
        let result = export(app, ws, settings, plan, Run::Single)?;
        if matches!(result, Some(Export::Finished { .. })) {
            sleep.complete(app);
        }
        Ok(result)
    })
    .await
}

enum Run<'a> {
    Single,
    Queued(&'a str),
    Measure(&'a Path, &'a mut estimate::Sample),
}

fn export(
    app: &AppHandle,
    ws: &mut Workspace,
    mut settings: Settings,
    plan: Plan,
    run: Run<'_>,
) -> Reply<Option<Export>> {
    let _job = app
        .state::<crate::updater::MaintenanceGate>()
        .begin_job(crate::updater::JobKind::Video)?;
    let clip = ws.video.as_mut().ok_or("video_job:")?;
    let runtime = crate::payload::video(app)?;
    if runtime != clip.runtime {
        return Err("ffmpeg:changed".into());
    }
    let (queued, sample_dir, sample) = match run {
        Run::Single => (None, None, None),
        Run::Queued(id) => (Some(id), None, None),
        Run::Measure(dir, meter) => (None, Some(dir), Some(meter)),
    };
    let store = match sample_dir {
        Some(dir) => VideoWorkspace::open_or_create(dir.join("jobs")).map_err(err)?,
        None => workspace(app)?,
    };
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
        job_id: plan.resume.clone().or_else(|| queued.map(str::to_owned)),
        cleanup_policy: CleanupPolicy::RemoveJobDirOnComplete,
        ..Default::default()
    };
    let mut previous = None;
    let mut published = false;
    let schedule = if plan.resume.is_none() {
        Some(plan.schedule(clip, &settings.format)?)
    } else {
        None
    };
    if let Some(id) = plan.resume {
        let m = saved(&store, &id)?;
        if ws.source != m.source.path || clip.digest != m.source.sha256 {
            return Err("video_changed:".into());
        }
        opts.accel_mode = m.output.accel_mode;
        if !supported_manifest(&m) {
            return Err("video_job:".into());
        }
        spatial = m.model.model_id != "deterministic";
        settings = plan::saved_settings(&m);
        opts.audio_policy = m.audio.policy;
        rec.edit = m.output.edit;
        rec.interpolation = m.output.interpolation;
        published = m.workspace.expected_final_sha256.is_some();
        previous = Some(m.output.output_path);
    } else {
        let selected = schedule.as_ref().ok_or("video_job:")?;
        rec.edit = selected.edit;
        rec.interpolation = selected.mode;
        if plan.copy {
            opts.audio_policy = AudioCodecPolicy::CopyOnly;
        }
    }
    let format = clip
        .details
        .formats
        .iter()
        .find(|f| {
            f.ext == settings.format && (opts.audio_policy != AudioCodecPolicy::CopyOnly || f.copy)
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
        if (rec.interpolation.is_none() && !rec.edit.is_active())
            || v.display_width % 2 != 0
            || v.display_height % 2 != 0
        {
            return Err("video_format:".into());
        }
        settings = Settings {
            format: ext.into(),
            model: if use_rife { "RIFE v4.25 Lite" } else { "1×" }.into(),
            processor: Some(preference.as_str().into()),
            auto: preference != resoglide_core::provider::Preference::Cpu,
            scale: 1,
            ..Default::default()
        };
        (v.display_width, v.display_height)
    };
    let path = if let Some(dir) = sample_dir {
        let selected = schedule.as_ref().ok_or("video_measure:")?;
        rec.edit = estimate::Sample::selection(selected, u64::from(w) * u64::from(h))?;
        // Only the temporary sample needs an accurate cut through a copied track.
        opts.audio_policy = AudioCodecPolicy::PreserveOrTranscode;
        dir.join(format!("sample.{ext}"))
    } else if let Some(path) = previous {
        path
    } else if let Some(path) = clip
        .destination
        .as_ref()
        .filter(|p| kind(p).is_some_and(|v| v.extension() == ext))
    {
        path.clone()
    } else if let Some(path) = choose_path(app, &ws.source, ext)? {
        path
    } else {
        return Ok(None);
    };
    if kind(&path).is_none_or(|c| c.extension() != ext) {
        return Err("video_format:".into());
    }
    if path.symlink_metadata().is_ok() && !published {
        return Err("video_exists:".into());
    }
    if sha256_file_streaming(&ws.source).map_err(err)?.0 != clip.digest {
        return Err("video_changed:".into());
    }
    #[cfg(feature = "private-media")]
    crate::payload::private_config(&app.path().resource_dir().map_err(err)?)?;
    if let Some(schedule) = &schedule
        && sample_dir.is_none()
    {
        let parent = path.parent().ok_or("video_format:")?;
        cost(
            clip,
            schedule,
            FrameFormat::rgb24(w, h),
            store.root(),
            parent,
        )?
        .check(store.root(), parent, false)
        .map_err(|e| format!("video_space:{e}"))?;
    }
    let start = history::now();
    let _session = if sample_dir.is_none() {
        Some(super::media_session(app, true)?)
    } else {
        None
    };
    let slot = app.state::<live::LatestFrame>();
    let stream = sample_dir.is_none().then(|| slot.stream());
    let timer = resoglide_core::control::ActiveTimer::now();
    let mut active_job = rec.job_id.clone();
    let mut source_meter = estimate::Meter::default();
    let mut output_meter = estimate::Meter::default();
    let result = (|| -> Reply<Option<(String, Codecs)>> {
        let output_frame = |frame: &VideoFrame| {
            if let Some(stream) = &stream {
                // Avoid replaying the same enhanced frames during a plain remux.
                if !spatial || use_rife {
                    stream.show(frame);
                }
            } else {
                output_meter.mark(frame.timestamp.index + 1, timer.elapsed().as_secs_f64());
            }
        };
        let report = |p: VideoProgress| {
            if sample_dir.is_some() && p.stage == VideoStage::Enhancing && p.frame_tiles_done == 0 {
                source_meter.mark(p.completed_frames, timer.elapsed().as_secs_f64());
            }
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
                    if spatial || use_rife {
                        p.provider
                    } else {
                        "deterministic".into()
                    },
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
            let result = video_result(enhance_video_resumable_inspecting(
                &clip.runtime,
                &mut runner,
                &store,
                &ws.source,
                &path,
                &opts,
                &rec,
                report,
                |_, frame| {
                    if let Some(stream) = &stream {
                        stream.show(frame);
                    }
                },
                output_frame,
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
            let result = video_result(run_checkpointed_pipeline_inspecting(
                &clip.runtime,
                &store,
                &ws.source,
                &path,
                &mut IdentityProcessor,
                &opts,
                &rec,
                report,
                output_frame,
            ))?;
            Ok(result.map(|result| {
                let provider = if use_rife {
                    result.provider
                } else {
                    "deterministic".into()
                };
                (provider, Codecs::new(result.decoder, result.encode))
            }))
        }
    })();
    if let Some(sample) = sample {
        let (provider, _) = result?.ok_or("video_measure:")?;
        sample.source = source_meter;
        sample.output = output_meter;
        sample.finish(
            schedule.as_ref().ok_or("video_measure:")?,
            timer.elapsed().as_secs_f64(),
            provider,
        )?;
        return Ok(None);
    }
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
            if e == "Cancelled"
                || e.starts_with("model_")
                || e.starts_with("runtime_")
                || e.starts_with("video_space:")
            {
                e
            } else {
                format!("video_failed:{e}")
            }
        })?
        .ok_or("video_job:")?;
    if queued.is_none() {
        clip.destination = None;
        app.state::<Media>().set(1, &path, kind(&path).unwrap())?;
    }
    Ok(Some(Export::Finished {
        timeline: rec.edit.into(),
        codecs,
        provider,
        path: path.display().to_string(),
        w,
        h,
    }))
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

#[test]
fn site_contract_matches_catalog_and_processing_limits() {
    let contract: serde_json::Value =
        serde_json::from_str(include_str!("../../assets/video.json")).unwrap();
    let limits = VideoLimits::default();
    assert_eq!(contract["inputFrames"], limits.max_frames);
    assert_eq!(contract["seconds"], limits.max_duration_secs as u64);
    assert_eq!(contract["fps"], MAX_INTERPOLATION_FPS);
    assert_eq!(
        contract["outputFrames"],
        MAX_VIDEO_SECONDS * MAX_INTERPOLATION_FPS
    );
    let catalog: serde_json::Map<_, _> = resoglide_core::models::CATALOG
        .iter()
        .filter(|m| m.kind != resoglide_core::models::ModelKind::Upscale)
        .map(|m| (m.id.to_owned(), serde_json::Value::from(m.name)))
        .collect();
    assert_eq!(contract["models"].as_object(), Some(&catalog));
}
