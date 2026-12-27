#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod assets;
#[cfg(target_os = "linux")]
mod gpu;
mod history;
mod library;
mod media;
mod migration;
mod payload;
mod power;
mod queue;
mod setup;
mod updater;
mod video;

use resoglide_core::{
    animation::{self, Input},
    control::{self, ActiveTimer},
    still,
};
use serde::Serialize;
use std::{path::PathBuf, sync::Mutex};
use tauri::{AppHandle, DragDropEvent, Emitter, Manager, WindowEvent, ipc::Response};
use tauri_plugin_dialog::DialogExt;

// The media engine has a process-wide cancellation signal.
#[cfg(test)]
static SERIAL: Mutex<()> = Mutex::new(());

#[cfg(test)]
fn acquire_serial(lock: &Mutex<()>) -> std::sync::MutexGuard<'_, ()> {
    let guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    resoglide_core::reset();
    guard
}

#[cfg(test)]
pub(crate) fn serial_test() -> std::sync::MutexGuard<'static, ()> {
    acquire_serial(&SERIAL)
}

type Reply<T> = Result<T, String>;
#[derive(Default)]
struct Workspace {
    video: Option<video::Clip>,
    source: PathBuf,
    digest: [u8; 32],
    record: Option<(String, u64)>,
    input: Option<Input>,
    output: Option<Input>,
    suffix: String,
    runner: Option<still::Runner>,
}
#[derive(Default)]
struct DropPath(Mutex<Option<(u32, Vec<PathBuf>)>>);

#[derive(Serialize)]
struct Info {
    video: Option<video::Details>,
    name: String,
    w: u32,
    h: u32,
    alpha: bool,
    delays: Vec<u32>,
    plays: u32,
    gif: bool,
}

async fn task<T: Send + 'static>(
    app: AppHandle,
    work: impl FnOnce(&AppHandle, &mut Workspace) -> Reply<T> + Send + 'static,
) -> Reply<T> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Mutex<Workspace>>();
        let mut ws = state.lock().map_err(|_| "Workspace busy. Try again.")?;

        work(&app, &mut ws)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
#[serde(untagged)]
enum Opened {
    Single(Info),
    Batch(queue::Queue),
    Videos { videos: Vec<video::serial::Entry> },
}

#[tauri::command]
async fn open_image(
    app: AppHandle,
    drop_id: Option<u32>,
    batch: bool,
    initial: queue::Settings,
    video_options: Option<video::serial::Options>,
) -> Reply<Option<Opened>> {
    power::cancel(&app);
    task(app, move |app, ws| {
        resoglide_core::reset();
        let paths = if let Some(id) = drop_id {
            app.state::<DropPath>()
                .0
                .lock()
                .unwrap()
                .take_if(|(seq, _)| *seq == id)
                .ok_or("batch_changed:")?
                .1
        } else {
            let Some(files) = app
                .dialog()
                .file()
                .add_filter(
                    "Media",
                    &[
                        "png", "jpg", "jpeg", "webp", "gif", "bmp", "mp4", "mov", "webm", "mkv",
                    ],
                )
                .blocking_pick_files()
            else {
                return Ok(None);
            };
            files
                .into_iter()
                .map(|p| p.into_path().map_err(|e| e.to_string()))
                .collect::<Reply<Vec<_>>>()?
        };
        if paths.iter().any(|p| video::kind(p).is_some()) {
            if paths.len() > 1 && paths.iter().all(|p| video::kind(p).is_some()) {
                let videos = video::serial::append(app, paths, video_options.ok_or("video_job:")?)?;
                return Ok(Some(Opened::Videos { videos }));
            }
            if batch || paths.len() != 1 {
                return Err("video_single:".into());
            }
            return video::open(app, ws, paths.into_iter().next().unwrap())
                .map(|v| Some(Opened::Single(v)));
        }
        let _session = media_session(app, false)?;
        if batch || paths.len() != 1 {
            return queue::add(app, paths, initial).map(|q| Some(Opened::Batch(q)));
        }
        let path = paths.into_iter().next().unwrap();
        let (input, digest) = animation::identified(&path).map_err(|e| e.to_string())?;
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let (w, h, alpha, delays, plays, gif) = match &input {
            Input::Still(img) => (
                img.width(),
                img.height(),
                img.color().has_alpha(),
                vec![],
                1,
                false,
            ),
            Input::Animation(c) => (c.w, c.h, true, c.delays.clone(), c.plays, c.gif),
        };
        app.state::<media::Media>().clear();
        let info = Info {
            video: None,
            name: name.clone(),
            w,
            h,
            alpha,
            delays,
            plays,
            gif,
        };
        *ws = Workspace {
            source: path,
            digest,
            input: Some(input),
            ..Default::default()
        };
        Ok(Some(Opened::Single(info)))
    })
    .await
}

fn png(media: &Option<Input>, index: usize) -> Reply<Vec<u8>> {
    match media.as_ref().ok_or("No image")? {
        Input::Still(image) => still::preview(image),
        Input::Animation(c) => c.frame(index).and_then(|img| still::preview(&img)),
    }
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn preview(app: AppHandle, after: bool) -> Reply<Response> {
    task(app, move |_, ws| {
        png(if after { &ws.output } else { &ws.input }, 0).map(Response::new)
    })
    .await
}

// A single IPC reply ensures both sides always reference the same frame.
#[tauri::command]
async fn frame_pair(app: AppHandle, index: usize, compare: bool) -> Reply<Response> {
    task(app, move |_, ws| {
        let left = png(&ws.input, index)?;
        let mut data = (left.len() as u32).to_le_bytes().to_vec();
        data.extend(left);
        if compare {
            data.extend(png(&ws.output, index)?)
        }
        Ok(Response::new(data))
    })
    .await
}

#[derive(Serialize)]
struct HardwareStatus {
    #[cfg(target_os = "linux")]
    gpu: Option<gpu::Status>,
    detected_devices: Vec<String>,
    available_providers: Vec<String>,
    accelerator_ready: bool,
    runtime_ready: bool,
    notes: Vec<String>,
    diagnostics: String,
}

#[tauri::command]
async fn hardware_status(app: AppHandle) -> HardwareStatus {
    tauri::async_runtime::spawn_blocking(move || {
        let runtime_error = assets::init(&app).err();
        let s = resoglide_core::provider::hardware_summary(runtime_error.as_deref());
        HardwareStatus {
            #[cfg(target_os = "linux")]
            gpu: gpu::status(&app),
            detected_devices: s.detected_devices,
            available_providers: s.available_providers,
            accelerator_ready: s.accelerator_ready,
            runtime_ready: s.runtime_ready,
            notes: s.notes,
            diagnostics: s.diagnostics,
        }
    })
    .await
    .unwrap_or_else(|_| HardwareStatus {
        #[cfg(target_os = "linux")]
        gpu: None,
        detected_devices: vec![],
        available_providers: vec![],
        accelerator_ready: false,
        runtime_ready: false,
        notes: vec![],
        diagnostics: String::new(),
    })
}

#[tauri::command]
async fn enhance(app: AppHandle, mut settings: queue::Settings) -> Reply<String> {
    task(app, move |app, ws| {
        let _job = app
            .state::<updater::MaintenanceGate>()
            .begin_job(updater::JobKind::Image)?;
        resoglide_core::reset();
        let input = ws.input.as_ref().ok_or("Open an image first")?;
        ws.output = None;
        ws.record = None;
        let start = history::now();
        let _session = media_session(app, false)?;
        let timer = ActiveTimer::now();
        let (w, h, frames, gif) = match input {
            Input::Still(img) => (img.width(), img.height(), 0, false),
            Input::Animation(c) => (c.w, c.h, c.delays.len() as u32, c.gif),
        };
        let scale = settings.scale;
        let result = (|| -> Reply<_> {
            let preference = settings.normalize()?;
            settings.spec()?;
            let denoise = settings.denoise.try_into()?;
            let size = input
                .output_size(scale, settings.axes())
                .map_err(|e| e.to_string())?;
            let suffix = settings.suffix(size);
            let library = library::Library::new(app)?;
            let _lease = library.lease()?;
            let cached = ws
                .runner
                .take()
                .or_else(|| library::Warmup::take(app, resoglide_core::models::ModelKind::Upscale));
            assets::init(app)?;
            let report = |done: u32, total: u32, status: &str| {
                let _ = app.emit("tiles", (done, total, status));
            };
            let mut runner = library.for_job(&settings.model, scale, preference, cached)?;
            let (image, provider) = runner
                .enhance_to(input, scale, denoise, settings.axes(), report)
                .map_err(|e| e.to_string())?;
            ws.runner = Some(runner);
            Ok((image, provider, suffix))
        })();
        let record = history::Record {
            id: String::new(),
            start,
            end: history::now(),
            elapsed: timer.elapsed().as_millis() as u64,
            batch: false,
            source: ws.source.clone(),
            output: None,
            w,
            h,
            frames,
            gif,
            settings,
            state: outcome(&result),
            digest: Some(ws.digest),
        };
        let elapsed = record.elapsed;
        ws.record = history::save(app, |s| s.append(vec![record]))
            .flatten()
            .map(|id| (id, elapsed));
        let (image, provider, suffix) = result?;
        ws.output = Some(image);
        ws.suffix = suffix;
        Ok(provider)
    })
    .await
}

fn outcome<T>(result: &Reply<T>) -> queue::State {
    match result {
        Ok(_) => queue::State::Completed,
        Err(e) if e == "Cancelled" => queue::State::Cancelled,
        Err(_) => queue::State::Failed,
    }
}

fn media_session(app: &AppHandle, video: bool) -> Reply<control::Session> {
    let app = app.clone();
    control::Session::start(video, move |id, state| {
        let _ = app.emit("media-control", (id, state));
    })
    .ok_or_else(|| "model_busy:".to_owned())
}

#[tauri::command]
fn control_media(app: AppHandle, id: u32, action: &str) -> bool {
    let command = match action {
        "pause" => control::Command::Pause,
        "resume" => control::Command::Resume,
        "save" => control::Command::Save,
        _ => return false,
    };
    let accepted = control::request(id, command);
    if accepted && action == "save" {
        power::cancel(&app);
    }
    accepted
}

#[tauri::command]
fn cancel(app: AppHandle) {
    power::cancel(&app);
    resoglide_core::cancel()
}

#[tauri::command]
async fn export_image(
    app: AppHandle,
    format: String,
    compact: bool,
    quality: u8,
    compression: u8,
    sleep_after: Option<bool>,
) -> Reply<Option<String>> {
    let sleep = power::begin(&app, sleep_after);
    task(app, move |app, ws| {
        let _job = app
            .state::<updater::MaintenanceGate>()
            .begin_job(updater::JobKind::Export)?;
        resoglide_core::reset();
        still::validate_encoding(quality, compression).map_err(|e| e.to_string())?;
        if !matches!(format.as_str(), "png" | "jpg" | "bmp" | "webp" | "gif") {
            return Err("Unsupported export format".into());
        }
        let image = ws.output.as_ref().ok_or("Enhance an image first")?;
        let compatible = match image {
            Input::Still(i) => {
                format != "gif"
                    && (!i.color().has_alpha() || matches!(format.as_str(), "png" | "webp"))
            }
            Input::Animation(c) => format == "gif" || (format == "webp" && c.plays <= 65535),
        };
        if !compatible {
            return Err("batch_format:".into());
        }
        let stem = ws.source.file_stem().unwrap_or_default().to_string_lossy();
        let Some(file) = app
            .dialog()
            .file()
            .add_filter(&format, &[&format])
            .set_file_name(format!("{stem}-{}.{format}", ws.suffix))
            .blocking_save_file()
        else {
            return Ok(None);
        };
        let path = file.into_path().map_err(|e| e.to_string())?;
        let _session = media_session(app, false)?;
        let timer = ActiveTimer::now();
        let result = (|| -> Reply<()> {
            if path
                .extension()
                .is_none_or(|ext| !ext.eq_ignore_ascii_case(&format))
            {
                return Err(format!("Choose a new .{format} file"));
            }
            match image {
                Input::Still(img) => still::save_with(img, &path, quality, compression),
                Input::Animation(c) => c.save(&path, compact, |n, total| {
                    let _ = app.emit("encoding", (n, total));
                }),
            }
            .map_err(|e| e.to_string())
        })();
        if let Some((id, elapsed)) = &ws.record {
            history::exported(
                app,
                id,
                history::Export {
                    path: result.is_ok().then(|| path.clone()),
                    format,
                    compact,
                    quality,
                    compression,
                    state: outcome(&result),
                    ms: *elapsed + timer.elapsed().as_millis() as u64,
                },
            );
        }
        result?;
        drop(_job);
        sleep.complete(app);
        Ok(Some(path.display().to_string()))
    })
    .await
}

#[tauri::command]
fn native_theme(app: AppHandle, window: tauri::WebviewWindow, theme: u8) -> Reply<()> {
    let preference = match theme {
        1 => Some(tauri::Theme::Light),
        2 => Some(tauri::Theme::Dark),
        _ => None,
    };
    app.set_theme(preference);
    window.set_theme(preference).map_err(|e| e.to_string())?;
    #[cfg(target_os = "macos")]
    window
        .set_background_color(match theme {
            1 => Some(tauri::window::Color(255, 255, 255, 255)),
            2 => Some(tauri::window::Color(23, 30, 41, 255)),
            _ => None,
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(Mutex::new(Workspace::default()))
        .manage(DropPath::default())
        .manage(media::Media::default())
        .manage(video::live::LatestFrame::default())
        .manage(updater::MaintenanceGate::default())
        .manage(updater::UpdaterManager::default())
        .setup(|app| {
            let _ = migration::run_startup_migration(app.handle());
            updater::reconcile_startup(app.handle());
            library::Warmup::start(app.handle());
            Ok(())
        })
        .register_asynchronous_uri_scheme_protocol("clip", |ctx, request, responder| {
            let app = ctx.app_handle().clone();
            tauri::async_runtime::spawn_blocking(move || {
                responder.respond(app.state::<media::Media>().serve(request).unwrap_or_else(
                    || {
                        tauri::http::Response::builder()
                            .status(404)
                            .body(Vec::<u8>::new())
                            .unwrap()
                    },
                ));
            });
        })
        .manage(Mutex::new(queue::Queue::unopened()))
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                power::cancel(window.app_handle());
                if video::preview::cancel_on_close() {
                    api.prevent_close();
                }
            }
            if let WindowEvent::DragDrop(event) = event {
                match event {
                    DragDropEvent::Drop { paths, .. } => {
                        static NEXT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(1);
                        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        *window.state::<DropPath>().0.lock().unwrap() = Some((id, paths.clone()));
                        let _ = window.emit("image-drop", id);
                    }
                    DragDropEvent::Enter { .. } | DragDropEvent::Leave => {
                        let _ = window.emit("hover", matches!(event, DragDropEvent::Enter { .. }));
                    }
                    _ => {}
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            power::cancel_sleep,
            power::finish_sleep,
            video::process_video,
            video::video_jobs,
            video::open_checkpoint,
            video::video_budget,
            video::live::live_frame,
            video::estimate::estimate_video,
            video::preview::preview_video,
            video::preview::close_preview,
            video::video_destination,
            video::serial::video_queue,
            video::save_subtitle,
            history::history,
            history::open_history,
            history::reprocess,
            queue::queue_state,
            queue::thumbnail,
            queue::destination,
            queue::run_queue,
            library::models,
            library::manage_model,
            updater::update_status,
            updater::update_preferences,
            updater::check_for_updates,
            updater::download_update,
            updater::cancel_update_download,
            updater::install_update,
            updater::restart_for_update,
            frame_pair,
            hardware_status,
            setup::dependencies,
            #[cfg(target_os = "linux")]
            gpu::gpu_requirements,
            #[cfg(target_os = "linux")]
            gpu::gpu_runtime,
            #[cfg(target_os = "linux")]
            gpu::cancel_gpu_install,
            setup::installation_guide,
            native_theme,
            open_image,
            preview,
            enhance,
            control_media,
            cancel,
            export_image
        ])
        .build(tauri::generate_context!())
        .expect("Could not start ResoGlide");
    // Register before the webview can start a single-file job.
    if let Ok(data) = app.path().app_local_data_dir() {
        app.state::<Mutex<queue::Queue>>()
            .lock()
            .unwrap()
            .register_instance(&data.join("batch"));
    }
    app.run(|_, _| {});
}
