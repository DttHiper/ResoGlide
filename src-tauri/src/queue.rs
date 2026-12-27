//! Serial desktop queue. Only Rust holds the user-selected paths and model pins.
mod store;
use super::{Reply, Workspace, assets, history, library::Library};
use resoglide_core::{
    animation::{self, Input},
    models,
    provider::Preference,
    still, tile_count,
};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use tauri::{AppHandle, Manager, ipc::Response};
use tauri_plugin_dialog::DialogExt;

#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    pub model: String,
    pub scale: u32,
    #[serde(default = "default_auto")]
    pub auto: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processor: Option<String>,
    pub format: String,
    pub compact: bool,
    #[serde(default)]
    pub denoise: u8,
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[serde(default = "default_quality")]
    pub quality: u8,
    #[serde(default)]
    pub compression: u8,
}
fn default_auto() -> bool {
    true
}
fn default_quality() -> u8 {
    75
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            model: "anime".into(),
            scale: 2,
            auto: true,
            processor: None,
            format: "auto".into(),
            compact: true,
            denoise: 0,
            width: None,
            height: None,
            quality: default_quality(),
            compression: 0,
        }
    }
}
impl Settings {
    fn batch_spec(&self) -> Reply<&'static models::Model> {
        if !matches!(
            self.format.as_str(),
            "auto" | "png" | "webp" | "jpg" | "gif" | "bmp"
        ) {
            return Err("batch_format:".into());
        }
        self.spec().and_then(|spec| {
            if spec.kind == models::ModelKind::Upscale {
                Ok(spec)
            } else {
                Err("model_selection:".into())
            }
        })
    }
    pub fn preference(&self) -> Reply<Preference> {
        match self.processor.as_deref() {
            Some(raw) => Preference::parse(raw).ok_or_else(|| "invalid_processor:".into()),
            None => Ok(Preference::from(self.auto)),
        }
    }
    pub fn normalize(&mut self) -> Reply<Preference> {
        let pref = self.preference()?;
        self.auto = pref != Preference::Cpu;
        self.processor = Some(pref.as_str().into());
        Ok(pref)
    }
    pub fn axes(&self) -> (Option<u32>, Option<u32>) {
        (self.width, self.height)
    }
    pub fn suffix(&self, (w, h): (u32, u32)) -> String {
        if self.width.is_none() && self.height.is_none() {
            format!("{}x", self.scale)
        } else {
            format!("{w}x{h}")
        }
    }
    pub fn spec(&self) -> Reply<&'static models::Model> {
        self.preference()?;
        resoglide_core::Denoise::try_from(self.denoise)?;
        still::validate_encoding(self.quality, self.compression).map_err(|e| e.to_string())?;
        if self
            .width
            .into_iter()
            .chain(self.height)
            .any(|n| !(1..=16383).contains(&n))
        {
            return Err("output_size:".into());
        }
        models::find(&self.model)
            .filter(|m| matches!(self.scale, 2 | 4) && self.scale <= m.scale)
            .ok_or_else(|| "model_selection:".into())
    }
}
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Pending,
    Processing,
    Completed,
    Failed,
    Cancelled,
}
use State::*;

#[derive(Clone, Serialize)]
struct Job {
    id: u32,
    attempt: u32,
    name: String,
    w: u32,
    h: u32,
    frames: u32,
    alpha: bool,
    gif: bool,
    settings: Settings,
    custom: bool,
    state: State,
    error: String,
    output: String,
    provider: String,
    done: u32,
    total: u32,
    elapsed: u64,
    first: u64,
    inferred: u64,
    tiles: u32,
    stopping: bool,
    #[serde(skip)]
    path: PathBuf,
    #[serde(skip)]
    thumb: Arc<Vec<u8>>,
    #[serde(skip)]
    digest: Option<[u8; 32]>,
    #[serde(skip)]
    pin: Option<Arc<File>>,
    review: bool,
}
impl Job {
    fn record(&self, start: u64) -> history::Record {
        history::Record {
            id: String::new(),
            start,
            end: history::now(),
            elapsed: self.elapsed,
            batch: true,
            source: self.path.clone(),
            output: (!self.output.is_empty()).then(|| PathBuf::from(&self.output)),
            w: self.w,
            h: self.h,
            frames: self.frames,
            gif: self.gif,
            settings: self.settings.clone(),
            state: self.state,
            digest: self.digest,
        }
    }
    fn inspect(id: u32, path: PathBuf, settings: Settings) -> Self {
        let mut j = Self::new(id, path, settings);
        if let Err(e) =
            animation::identified(&j.path).and_then(|(input, digest)| j.read(input, digest))
        {
            j.state = Failed;
            j.error = format!("batch_input:{e}");
        }
        j
    }
    fn new(id: u32, path: PathBuf, settings: Settings) -> Self {
        Self {
            id,
            attempt: 0,
            name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            path,
            settings,
            w: 0,
            h: 0,
            frames: 0,
            alpha: false,
            gif: false,
            custom: false,
            state: Pending,
            error: String::new(),
            output: String::new(),
            provider: String::new(),
            done: 0,
            total: 1,
            elapsed: 0,
            first: 0,
            inferred: 0,
            tiles: 0,
            stopping: false,
            thumb: Arc::default(),
            digest: None,
            pin: None,
            review: false,
        }
    }
    fn read(&mut self, input: Input, digest: [u8; 32]) -> resoglide_core::Result<()> {
        let preview = match input {
            Input::Still(img) => {
                self.w = img.width();
                self.h = img.height();
                self.alpha = img.color().has_alpha();
                img
            }
            Input::Animation(c) => {
                self.w = c.w;
                self.h = c.h;
                self.frames = c.delays.len() as u32;
                self.alpha = true;
                self.gif = c.gif;
                c.frame(0)?
            }
        };
        self.thumb = Arc::new(still::preview(&preview.thumbnail(96, 96))?);
        self.digest = Some(digest);
        Ok(())
    }
    fn format(&self) -> &str {
        match self.settings.format.as_str() {
            "auto" if self.gif => "gif",
            "auto" if self.frames > 0 => "webp",
            "auto" => "png",
            f => f,
        }
    }
    fn configure(&mut self, mut settings: Settings, custom: bool, lib: &Library) -> Reply<()> {
        settings.normalize()?;
        let spec = settings.batch_spec()?;
        let pin = lib.pin(spec, false)?;
        self.pin = Some(Arc::new(pin));
        self.settings = settings;
        self.custom = custom;
        self.tiles = tile_count(self.w, self.h) * self.frames.max(1);
        self.total = self.tiles + self.frames * if self.format() == "gif" { 3 } else { 2 } + 1;
        Ok(())
    }
    fn validate(&self, input: &Input) -> Reply<(u32, u32)> {
        self.settings.batch_spec()?;
        let scale = self.settings.scale;
        let format = self.format();
        match input {
            Input::Still(img) => {
                if !(matches!(format, "png" | "webp")
                    || matches!(format, "jpg" | "bmp") && !img.color().has_alpha())
                {
                    return Err("batch_format:".into());
                }
            }
            Input::Animation(c) => {
                if !matches!(format, "gif" | "webp") || (format == "webp" && c.plays > 65535) {
                    return Err("batch_format:".into());
                }
            }
        }
        input.output_size(scale, self.settings.axes()).map_err(|e| {
            if e.to_string() == "output_size:" {
                e.to_string()
            } else {
                format!("batch_limit:{e}")
            }
        })
    }
    fn finish(&mut self, state: State, error: String) {
        self.state = state;
        self.error = error;
        self.stopping = false;
        self.pin = None;
    }
}

#[derive(Default, Clone, Serialize)]
pub struct Queue {
    version: u64,
    jobs: Vec<Job>,
    shared: Settings,
    running: bool,
    destination: Option<PathBuf>,
    #[serde(skip)]
    next: u32,
    #[serde(skip)]
    store: Option<Arc<store::Store>>,
    #[serde(skip)]
    instance: Option<Arc<File>>,
    recovered: bool,
    problem: Option<String>,
    unsaved: bool,
}
type Shared = Mutex<Queue>;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Edit {
    Move {
        id: u32,
        up: bool,
    },
    Remove {
        id: u32,
    },
    Cancel {
        id: Option<u32>,
    },
    Retry {
        id: u32,
    },
    Configure {
        id: Option<u32>,
        settings: Option<Settings>,
    },
    Clear,
    Archive,
}
impl Queue {
    pub fn unopened() -> Self {
        Self {
            problem: Some("queue_loading:".into()),
            ..Self::default()
        }
    }
    fn allocate(&mut self) -> Reply<u32> {
        self.next = self.next.checked_add(1).ok_or("batch_full:")?;
        Ok(self.next)
    }
    fn restore(&mut self, record: history::Record, lib: &Library) -> Reply<Queue> {
        if self.running {
            return Err("model_busy:".into());
        }
        let path = record.source;
        let path = path
            .parent()
            .and_then(|p| p.canonicalize().ok())
            .zip(path.file_name())
            .map(|(p, n)| p.join(n))
            .ok_or("history_missing:")?;
        let existing = self.jobs.iter().position(|j| j.path == path);
        if let Some(i) = existing {
            if matches!(self.jobs[i].state, Pending | Processing) {
                return Err("batch_duplicate:".into());
            }
        } else if self.jobs.len() >= 100 {
            return Err("batch_full:".into());
        }
        let spec = record.settings.batch_spec()?;
        let mut j = Job::new(self.allocate()?, path, record.settings.clone());
        let (input, digest) = animation::identified(&j.path).map_err(|_| "history_missing:")?;
        if record.digest.is_some_and(|old| old != digest) {
            return Err("batch_changed:".into());
        }
        j.validate(&input)?;
        j.read(input, digest).map_err(|_| "history_missing:")?;
        j.configure(record.settings, true, lib)?;
        lib.load(spec)?;
        if let Some(i) = existing {
            self.jobs.remove(i);
        }
        self.jobs.push(j);
        Ok(self.snapshot())
    }
    fn pos(&self, id: u32) -> Reply<usize> {
        self.jobs
            .iter()
            .position(|j| j.id == id)
            .ok_or_else(|| "batch_changed:".into())
    }
    fn snapshot(&mut self) -> Self {
        self.version += 1;
        self.clone()
    }
    fn add(&mut self, paths: Vec<PathBuf>, lib: &Library) -> Reply<()> {
        let mut added = Vec::new();
        for path in paths {
            let path = match (path.parent(), path.file_name()) {
                (Some(parent), Some(name)) => {
                    parent.canonicalize().map(|p| p.join(name)).unwrap_or(path)
                }
                _ => path,
            };
            if self.jobs.iter().chain(added.iter()).any(|j| j.path == path) {
                continue;
            }
            if self.jobs.len() + added.len() >= 100 {
                return Err("batch_full:".into());
            }
            let mut j = Job::inspect(self.allocate()?, path, self.shared.clone());
            if j.error == "batch_input:Cancelled" {
                return Err("Cancelled".into());
            }
            if j.state == Pending {
                j.configure(self.shared.clone(), false, lib)?;
            }
            added.push(j);
        }
        if added.is_empty() {
            return Err("batch_duplicate:".into());
        }
        self.jobs.extend(added);
        Ok(())
    }
    fn edit(&mut self, edit: Edit, lib: &Library) -> Reply<()> {
        match edit {
            Edit::Cancel { id } => {
                for j in &mut self.jobs {
                    if id.is_some_and(|x| x != j.id) {
                        continue;
                    }
                    match j.state {
                        Pending => j.finish(Cancelled, String::new()),
                        Processing => {
                            j.stopping = true;
                        }
                        _ => {}
                    }
                }
            }
            Edit::Move { id, up } => {
                let i = self.pos(id)?;
                if self.jobs[i].state != Pending {
                    return Err("batch_changed:".into());
                }
                let other = if up {
                    (0..i).rev().find(|k| self.jobs[*k].state == Pending)
                } else {
                    (i + 1..self.jobs.len()).find(|k| self.jobs[*k].state == Pending)
                };
                if let Some(k) = other {
                    self.jobs.swap(i, k)
                }
            }
            Edit::Remove { id } => {
                let i = self.pos(id)?;
                if self.jobs[i].state == Processing {
                    return Err("batch_changed:".into());
                }
                self.jobs.remove(i);
            }
            _ if self.running => return Err("model_busy:".into()),
            Edit::Archive => return Err("batch_changed:".into()),
            Edit::Clear => self.jobs.clear(),
            Edit::Retry { id } => {
                let i = self.pos(id)?;
                let old = &self.jobs[i];
                if !matches!(old.state, Failed | Cancelled) {
                    return Err("batch_changed:".into());
                }
                let settings = if old.custom {
                    old.settings.clone()
                } else {
                    self.shared.clone()
                };
                let mut job = Job::inspect(id, old.path.clone(), settings.clone());
                job.custom = old.custom;
                job.attempt = old.attempt.saturating_add(1);
                if old.review && job.state == Failed {
                    return Err(job.error);
                }
                if job.state == Pending {
                    job.configure(settings, old.custom, lib)?
                }
                self.jobs[i] = job;
            }
            Edit::Configure { id, settings } => {
                let custom = settings.is_some() && id.is_some();
                let mut settings = settings.unwrap_or_else(|| self.shared.clone());
                settings.normalize()?;
                settings.batch_spec()?;
                let mut jobs = self.jobs.clone();
                for j in &mut jobs {
                    if j.state == Pending && id.map_or(!j.custom, |x| x == j.id) {
                        j.configure(settings.clone(), custom, lib)?;
                    }
                }
                self.jobs = jobs;
                if id.is_none() {
                    self.shared = settings
                }
            }
        }
        Ok(())
    }
    pub fn has_active_or_pending(&self) -> bool {
        self.problem.is_some()
            || self.unsaved
            || self.running
            || self
                .jobs
                .iter()
                .any(|j| j.review || matches!(j.state, Pending | Processing))
    }

    fn all_exported(&self) -> bool {
        !self.has_active_or_pending()
            && !self.jobs.is_empty()
            && self
                .jobs
                .iter()
                .all(|j| j.state == Completed && !j.output.is_empty())
    }

    fn next_job(&mut self) -> Option<Job> {
        let Some(job) = self.jobs.iter_mut().find(|j| j.state == Pending) else {
            self.running = false;
            return None;
        };
        resoglide_core::reset();
        job.state = Processing;
        Some(job.clone())
    }
}

fn output_path(root: &Path, j: &Job, size: (u32, u32)) -> std::io::Result<PathBuf> {
    let stem = j.path.file_stem().unwrap_or_default().to_string_lossy();
    let stem = stem
        .chars()
        .scan(0, |n, c| {
            *n += c.len_utf8();
            (*n <= 210).then_some(c)
        })
        .collect::<String>();
    for i in 1..=10000 {
        let suffix = if i == 1 {
            String::new()
        } else {
            format!(" ({i})")
        };
        let path = root.join(format!(
            "{stem}-{}{suffix}.{}",
            j.settings.suffix(size),
            j.format()
        ));
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(path),
            Err(e) => return Err(e),
            Ok(_) => {}
        }
    }
    Err(std::io::ErrorKind::AlreadyExists.into())
}

fn execute(
    job: &Job,
    dir: &Path,
    lib: &Library,
    cache: &mut Option<still::Runner>,
    mut progress: impl FnMut(u32, &str),
) -> Reply<PathBuf> {
    let (input, digest) =
        animation::identified(&job.path).map_err(|e| format!("batch_input:{e}"))?;
    if Some(digest) != job.digest {
        return Err("batch_changed:".into());
    }
    let size = job.validate(&input)?;
    let pixels = u64::from(size.0) * u64::from(size.1);
    let bytes = (pixels * 4 * u64::from(job.frames.max(1))).min(256 << 20);
    animation::space(dir, bytes).map_err(|e| format!("batch_export:{e}"))?;
    let path = output_path(dir, job, size).map_err(|e| format!("batch_export:{e}"))?;
    let spec = job.settings.batch_spec()?;
    let pref = job.settings.preference()?;
    if !cache
        .as_ref()
        .is_some_and(|r| r.matches_preference(spec.id, pref))
    {
        *cache = None;
        *cache = Some(still::Runner::with_preference(lib.load(spec)?, pref));
    }
    let (output, provider) = cache
        .as_mut()
        .unwrap()
        .enhance_to(
            &input,
            job.settings.scale,
            job.settings.denoise.try_into()?,
            job.settings.axes(),
            |n, _, p| progress(n, p),
        )
        .map_err(|e| format!("batch_inference:{e}"))?;
    match output {
        Input::Still(img) => {
            still::save_with(&img, &path, job.settings.quality, job.settings.compression)
        }
        Input::Animation(c) => c.save(&path, job.settings.compact, |n, _| {
            progress(job.tiles + n, &provider)
        }),
    }
    .map_err(|e| format!("batch_export:{e}"))?;
    Ok(path)
}

fn run(
    queue: &Shared,
    lib: &Library,
    dir: &Path,
    mut cache: Option<still::Runner>,
    mut record: impl FnMut(history::Record),
) -> Reply<()> {
    loop {
        let job = {
            let mut q = queue.lock().unwrap();
            let Some(job) = q.next_job() else {
                return Ok(());
            };
            if let Err(e) = q.save() {
                let i = q.pos(job.id)?;
                q.jobs[i].state = Pending;
                return Err(e);
            }
            q.unsaved = false;
            job
        };
        let timestamp = history::now();
        let start = resoglide_core::control::ActiveTimer::now();
        let elapsed = || start.elapsed().as_millis() as u64;
        let result = execute(&job, dir, lib, &mut cache, |done, p| {
            let mut q = queue.lock().unwrap();
            let i = q.pos(job.id).unwrap();
            let j = &mut q.jobs[i];
            j.done = done;
            j.provider = p.into();
            j.elapsed = elapsed();
            if done <= 1 {
                j.first = j.elapsed;
            }
            if done <= j.tiles {
                j.inferred = j.elapsed;
            }
        });
        let mut q = queue.lock().unwrap();
        let i = q.pos(job.id).unwrap();
        let j = &mut q.jobs[i];
        j.elapsed = elapsed();
        match result {
            Ok(path) => {
                j.done = j.total;
                j.output = path.display().to_string();
                j.finish(Completed, String::new());
            }
            Err(_) if j.stopping => j.finish(Cancelled, String::new()),
            Err(e) => j.finish(Failed, e),
        }
        let entry = j.record(timestamp);
        let saved = q.save();
        q.unsaved = saved.is_err();
        drop(q);
        record(entry);
        saved?;
    }
}

pub fn restore(app: &AppHandle, record: history::Record) -> Reply<Queue> {
    let _guard = app
        .state::<crate::updater::MaintenanceGate>()
        .begin_job(crate::updater::JobKind::Batch)?;
    let lib = Library::new(app)?;
    let _lease = lib.lease()?;
    resoglide_core::reset();
    let state = app.state::<Shared>();
    let mut q = state.lock().unwrap();
    q.change(|next| next.restore(record, &lib).map(|_| ()))?;
    Ok(q.snapshot())
}

pub fn add(app: &AppHandle, paths: Vec<PathBuf>, mut initial: Settings) -> Reply<Queue> {
    let _guard = app
        .state::<crate::updater::MaintenanceGate>()
        .begin_job(crate::updater::JobKind::Batch)?;
    let state = app.state::<Shared>();
    let mut q = state.lock().unwrap();
    if q.running {
        return Err("model_busy:".into());
    }
    let first = q.jobs.len();
    q.change(|next| {
        if first == 0 {
            initial.normalize()?;
            initial.batch_spec()?;
            next.shared = initial;
        }
        next.add(paths, &Library::new(app)?)
    })?;
    let failed = q.jobs[first..]
        .iter()
        .filter(|j| j.state == Failed)
        .map(|j| j.record(history::now()))
        .collect::<Vec<_>>();
    let snapshot = q.snapshot();
    drop(q);
    if !failed.is_empty() {
        history::save(app, |s| s.append(failed));
    }
    Ok(snapshot)
}

#[tauri::command]
pub async fn queue_state(app: AppHandle, edit: Option<Edit>) -> Reply<Queue> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Shared>();
        if state.lock().unwrap().problem.as_deref() == Some("queue_loading:") {
            let ws = app.state::<Mutex<Workspace>>();
            let _workspace = ws.lock().map_err(|_| "model_busy:")?;
            if state.lock().unwrap().problem.as_deref() == Some("queue_loading:") {
                app.state::<crate::updater::MaintenanceGate>()
                    .ensure_not_installing()?;
                let result = app
                    .path()
                    .app_local_data_dir()
                    .map_err(|_| "queue_io:".to_owned())
                    .and_then(|dir| Queue::load(dir.join("batch"), &Library::new(&app)?));
                let mut q = state.lock().unwrap();
                match result {
                    // Only the lifetime owner of queue.lock retires its shared
                    // startup lock. Other instances can still run single jobs.
                    Ok(loaded) => *q = loaded,
                    Err(e) => q.problem = Some(e),
                }
            }
        }
        let mut q = state.lock().unwrap();
        let reading = edit.is_none();
        let mut settled = vec![];
        if let Some(edit) = edit {
            if matches!(edit, Edit::Cancel { .. } | Edit::Remove { .. }) {
                crate::power::cancel(&app);
            }
            let _job = app
                .state::<crate::updater::MaintenanceGate>()
                .begin_job(crate::updater::JobKind::Batch)?;
            if matches!(edit, Edit::Archive) {
                q.reset_corrupt()?;
            } else {
                let lib = Library::new(&app)?;
                if let Edit::Retry { id } = edit {
                    let ws = app.state::<Mutex<Workspace>>();
                    let _guard = ws.try_lock().map_err(|_| "model_busy:")?;
                    resoglide_core::reset();
                    q.change(|next| next.edit(edit, &lib))?;
                    let job = &q.jobs[q.pos(id)?];
                    if job.state == Failed {
                        settled.push(job.record(history::now()));
                    }
                } else {
                    if let Edit::Cancel { id } = &edit {
                        for job in &q.jobs {
                            if job.state == Pending && id.is_none_or(|i| job.id == i) {
                                let mut r = job.record(history::now());
                                r.state = Cancelled;
                                settled.push(r);
                            }
                        }
                    }
                    q.change(|next| next.edit(edit, &lib))?;
                }
            }
        }
        // A fresh workspace still supplies the initial batch defaults.
        if reading && q.version == 0 && q.problem.is_none() {
            return Ok(q.clone());
        }
        let snapshot = q.snapshot();
        drop(q);
        if !settled.is_empty() {
            history::save(&app, |s| s.append(settled));
        }
        Ok(snapshot)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn thumbnail(app: AppHandle, id: u32) -> Reply<Response> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Shared>();
        let q = state.lock().unwrap();
        Ok(Response::new(q.jobs[q.pos(id)?].thumb.as_ref().clone()))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn destination(app: AppHandle, initial: Settings) -> Reply<Queue> {
    crate::power::cancel(&app);
    super::task(app, move |app, _| {
        let dir = app.dialog().file().blocking_pick_folder();
        let state = app.state::<Shared>();
        let mut q = state.lock().unwrap();
        if let Some(dir) = dir {
            let _job = app
                .state::<crate::updater::MaintenanceGate>()
                .begin_job(crate::updater::JobKind::Batch)?;
            q.change(|next| {
                if next.version == 0 {
                    initial.batch_spec()?;
                    next.shared = initial;
                }
                let path = dir.into_path().map_err(|_| "batch_folder:")?;
                if !path.is_dir() || !path.is_absolute() {
                    return Err("batch_folder:".into());
                }
                next.destination = Some(path);
                Ok(())
            })?;
        }
        Ok(q.snapshot())
    })
    .await
}

#[tauri::command]
pub async fn run_queue(app: AppHandle, sleep_after: Option<bool>) -> Reply<Queue> {
    let sleep = crate::power::begin(&app, sleep_after);
    tauri::async_runtime::spawn_blocking(move || {
        let _job = app
            .state::<crate::updater::MaintenanceGate>()
            .begin_job(crate::updater::JobKind::Batch)?;
        let ws = app.state::<Mutex<Workspace>>();
        let mut workspace = ws.try_lock().map_err(|_| "model_busy:")?;
        workspace.runner = None;
        let lib = Library::new(&app)?;
        let _lease = lib.lease()?;
        let state = app.state::<Shared>();
        let dir = {
            let mut q = state.lock().unwrap();
            if q.running || !q.jobs.iter().any(|j| j.state == Pending) {
                return Err("batch_changed:".into());
            }
            let dir = q
                .destination
                .clone()
                .filter(|d| d.is_dir())
                .ok_or("batch_folder:")?;
            q.available()?;
            q.recovered = false;
            q.running = true;
            dir
        };
        let result = (|| -> Reply<()> {
            let _session = crate::media_session(&app, false)?;
            assets::init(&app)?;
            let cached =
                crate::library::Warmup::take(&app, models::ModelKind::Upscale).filter(|r| {
                    lib.path(r.model_spec())
                        .is_ok_and(|path| r.check_file(&path).is_ok())
                });
            run(&state, &lib, &dir, cached, |r| {
                history::save(&app, |s| s.append(vec![r]));
            })
        })();
        let mut q = state.lock().unwrap();
        q.running = false;
        result?;
        let snapshot = q.snapshot();
        drop(q);
        drop(_job);
        if snapshot.all_exported() {
            sleep.complete(&app);
        }
        Ok(snapshot)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests;
