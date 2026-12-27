//! Queue entries contain only paths picked in native dialogs. Persist before
//! execution and after each result, so a crash never restarts a finished row.
use super::*;
use std::{
    fs::{self, File},
    io::Write,
};

const LIMIT: u64 = 2 << 20;
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
enum Status {
    Waiting,
    Running,
    Stopped,
    Done,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Entry {
    id: String,
    source: PathBuf,
    digest: String,
    output: PathBuf,
    settings: Settings,
    plan: Plan,
    status: Status,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    excluded: Vec<Caption>,
}

struct Store {
    path: PathBuf,
    _lock: File,
    rows: Vec<Entry>,
}

impl Store {
    fn open(dir: &Path) -> Reply<Self> {
        fs::create_dir_all(dir).map_err(err)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("videos.lock"))
            .map_err(err)?;
        lock.try_lock().map_err(|_| "queue_locked:")?;
        let path = dir.join("videos.json");
        let mut rows = Vec::new();
        if path.try_exists().map_err(err)? {
            if !path
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() <= LIMIT)
            {
                return Err("queue_corrupt:".into());
            }
            let bytes = resoglide_core::media::bounded(&path, LIMIT).map_err(err)?;
            let (version, hash, items): (u32, String, Vec<Entry>) =
                serde_json::from_slice(&bytes).map_err(|_| "queue_corrupt:")?;
            if version != 1
                || items.len() > 100
                || hash != sha256_bytes(&serde_json::to_vec(&items).map_err(err)?)
            {
                return Err("queue_corrupt:".into());
            }
            rows = items;
            for row in &mut rows {
                VideoWorkspace::validate_job_id(&row.id).map_err(err)?;
                if !row.source.is_absolute()
                    || !row.output.is_absolute()
                    || row.plan.resume.is_some()
                    || kind(&row.output).is_none_or(|c| c.extension() != row.settings.format)
                {
                    return Err("queue_corrupt:".into());
                }
                if row.status == Status::Running {
                    row.status = Status::Stopped;
                }
            }
        }
        Ok(Self {
            path,
            _lock: lock,
            rows,
        })
    }
    fn save(&self) -> Reply<()> {
        let hash = sha256_bytes(&serde_json::to_vec(&self.rows).map_err(err)?);
        let data = serde_json::to_vec(&(1, hash, &self.rows)).map_err(err)?;
        if data.len() as u64 > LIMIT || self.rows.len() > 100 {
            return Err("queue_io:".into());
        }
        let mut tmp = tempfile::NamedTempFile::new_in(self.path.parent().unwrap()).map_err(err)?;
        tmp.write_all(&data).map_err(err)?;
        tmp.as_file().sync_all().map_err(err)?;
        tmp.persist(&self.path).map_err(err)?;
        Ok(())
    }
    fn push(
        &mut self,
        source: PathBuf,
        clip: &Clip,
        output: PathBuf,
        settings: Settings,
        plan: Plan,
    ) -> Reply<()> {
        if self.rows.len() >= 100 {
            return Err("queue_limit:".into());
        }
        if output.symlink_metadata().is_ok() || self.rows.iter().any(|r| r.output == output) {
            return Err("video_exists:".into());
        }
        self.rows.push(Entry {
            id: VideoWorkspace::generate_job_id(),
            source,
            digest: clip.digest.clone(),
            excluded: clip
                .details
                .subtitles
                .iter()
                .filter(|s| !s.formats.contains(&settings.format))
                .cloned()
                .collect(),
            output,
            settings,
            plan,
            status: Status::Waiting,
        });
        Ok(())
    }
    fn run(
        &mut self,
        mut execute: impl FnMut(&Entry) -> Reply<bool>,
        mut report: impl FnMut(&[Entry]),
    ) -> Reply<bool> {
        let mut processed = false;
        for i in 0..self.rows.len() {
            if self.rows[i].status == Status::Done {
                continue;
            }
            if !self.run_one(i, &mut execute, &mut report)? {
                return Ok(false);
            }
            processed = true;
        }
        Ok(processed)
    }

    fn run_one(
        &mut self,
        i: usize,
        execute: impl FnOnce(&Entry) -> Reply<bool>,
        mut report: impl FnMut(&[Entry]),
    ) -> Reply<bool> {
        self.rows[i].status = Status::Running;
        self.save()?;
        report(&self.rows);
        let result = execute(&self.rows[i]);
        self.rows[i].status = if matches!(result, Ok(true)) {
            Status::Done
        } else {
            Status::Stopped
        };
        self.save()?;
        report(&self.rows);
        result
    }
}

fn inspect_entry(app: &AppHandle, row: &Entry) -> Reply<(PathBuf, Clip, Plan)> {
    let store = workspace(app)?;
    let mut plan = row.plan.clone();
    let mut source = row.source.clone();
    let dir = store.job_dir(&row.id).map_err(err)?;
    if dir.join(MANIFEST_FILE).try_exists().map_err(err)? {
        let m = saved(&store, &row.id)?;
        if m.source.sha256 != row.digest || m.output.output_path != row.output {
            return Err("video_changed:".into());
        }
        source = m.source.path;
        plan.resume = Some(row.id.clone());
    }
    let clip = inspect(app, &source)?;
    if clip.digest != row.digest {
        return Err("video_changed:".into());
    }
    Ok((source, clip, plan))
}

pub(super) fn subtitle_source(app: &AppHandle, id: &str) -> Reply<(PathBuf, Clip)> {
    let queue = current(app)?;
    let row = queue.rows.iter().find(|r| r.id == id).ok_or("video_job:")?;
    let (source, clip, _) = inspect_entry(app, row)?;
    Ok((source, clip))
}

fn execute(app: &AppHandle, row: &Entry) -> Reply<bool> {
    let (source, mut clip, plan) = inspect_entry(app, row)?;
    clip.destination = Some(row.output.clone());
    let mut ws = Workspace {
        source,
        video: Some(clip),
        ..Default::default()
    };
    Ok(matches!(
        export(
            app,
            &mut ws,
            row.settings.clone(),
            plan,
            Run::Queued(&row.id)
        )?,
        Some(Export::Finished { .. })
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    List,
    Add,
    More,
    Remove,
    Run,
    Up,
}

fn current(app: &AppHandle) -> Reply<Store> {
    Store::open(
        &app.path()
            .app_local_data_dir()
            .map_err(err)?
            .join("video-queue"),
    )
}

// Keep the cross-instance lock through the sleep request.
pub(crate) fn idle_lock(app: &AppHandle) -> Option<File> {
    let queue = current(app).ok()?;
    queue
        .rows
        .iter()
        .all(|r| r.status == Status::Done)
        .then_some(queue._lock)
}

#[derive(Deserialize)]
pub struct Options {
    settings: Settings,
    plan: Plan,
}

pub fn append(app: &AppHandle, paths: Vec<PathBuf>, options: Options) -> Reply<Vec<Entry>> {
    append_to(app, current(app)?, paths, options)
}

fn append_to(
    app: &AppHandle,
    mut queue: Store,
    paths: Vec<PathBuf>,
    mut options: Options,
) -> Reply<Vec<Entry>> {
    if paths.len() + queue.rows.len() > 100 {
        return Err("queue_limit:".into());
    }
    let ext = Container::OUTPUTS
        .into_iter()
        .find(|c| c.extension() == options.settings.format)
        .ok_or("video_format:")?
        .extension();
    let Some(folder) = app.dialog().file().blocking_pick_folder() else {
        return Ok(queue.rows);
    };
    let folder = folder.into_path().map_err(err)?;
    options.plan.resume = None;
    for source in paths {
        let stem = source.file_stem().ok_or("video_input:")?.to_string_lossy();
        let output = folder.join(format!("{stem}-resoglide.{ext}"));
        let mut clip = inspect(app, &source)?;
        options.plan.schedule(&mut clip, ext)?;
        queue.push(
            source,
            &clip,
            output,
            options.settings.clone(),
            options.plan.clone(),
        )?;
    }
    queue.save()?;
    Ok(queue.rows)
}

#[tauri::command]
pub async fn video_queue(
    app: AppHandle,
    action: Action,
    id: Option<String>,
    settings: Option<Settings>,
    plan: Option<Plan>,
    sleep_after: Option<bool>,
) -> Reply<Vec<Entry>> {
    let sleep = match action {
        Action::Run => crate::power::begin(&app, sleep_after),
        Action::List => Default::default(),
        _ => crate::power::begin(&app, None),
    };
    task(app, move |app, ws| {
        let mut queue = current(app)?;
        match action {
            Action::More => {
                resoglide_core::reset();
                let Some(paths) = app
                    .dialog()
                    .file()
                    .add_filter("Video", &["mp4", "mov", "mkv", "webm"])
                    .blocking_pick_files()
                else {
                    return Ok(queue.rows);
                };
                let sources = paths
                    .into_iter()
                    .map(|f| f.into_path().map_err(err))
                    .collect::<Reply<Vec<_>>>()?;
                return append_to(
                    app,
                    queue,
                    sources,
                    Options {
                        settings: settings.ok_or("video_job:")?,
                        plan: plan.ok_or("video_job:")?,
                    },
                );
            }
            Action::List => return Ok(queue.rows),
            Action::Remove | Action::Up => {
                let index = queue
                    .rows
                    .iter()
                    .position(|r| Some(&r.id) == id.as_ref())
                    .ok_or("video_job:")?;
                if matches!(action, Action::Remove) {
                    queue.rows.remove(index);
                } else if index > 0 {
                    queue.rows.swap(index, index - 1);
                }
            }
            Action::Add => {
                resoglide_core::reset();
                let settings = settings.ok_or("video_job:")?;
                let mut plan = plan.ok_or("video_job:")?;
                plan.resume = None;
                let clip = ws.video.as_mut().ok_or("video_job:")?;
                plan.schedule(clip, &settings.format)?;
                let ext = clip
                    .details
                    .formats
                    .iter()
                    .find(|f| f.ext == settings.format)
                    .ok_or("video_format:")?
                    .ext;
                let path = match &clip.destination {
                    Some(path) if kind(path).is_some_and(|c| c.extension() == ext) => path.clone(),
                    _ => {
                        let Some(p) = choose_path(app, &ws.source, ext)? else {
                            return Ok(queue.rows);
                        };
                        p
                    }
                };
                queue.push(ws.source.clone(), clip, path, settings, plan)?;
            }
            Action::Run => {
                let _job = app
                    .state::<crate::updater::MaintenanceGate>()
                    .begin_job(crate::updater::JobKind::Batch)?;
                resoglide_core::reset();
                let report = |rows: &[Entry]| {
                    let _ = app.emit("video-queue", rows);
                };
                let process = |row: &Entry| execute(app, row);
                let complete = if let Some(id) = id {
                    // Resume from the checkpoint panel without starting unrelated rows.
                    let i = queue
                        .rows
                        .iter()
                        .position(|row| row.id == id && row.status != Status::Done)
                        .ok_or("video_job:")?;
                    queue.run_one(i, process, report)?
                } else {
                    queue.run(process, report)?
                };
                drop(queue._lock);
                drop(_job);
                if complete {
                    sleep.complete(app);
                }
                return Ok(queue.rows);
            }
        }
        queue.save()?;
        Ok(queue.rows)
    })
    .await
}

#[test]
fn stop_at_full_disk_and_reopen_without_replaying() {
    let dir = tempfile::tempdir().unwrap();
    let mut queue = Store::open(dir.path()).unwrap();
    assert!(!queue.run(|_| panic!("empty queue"), |_| {}).unwrap());
    for i in 0..3 {
        queue.rows.push(Entry {
            id: i.to_string(),
            source: dir.path().join(format!("source{i}.mp4")),
            output: dir.path().join(format!("out{i}.mp4")),
            digest: "a".repeat(64),
            excluded: Vec::new(),
            settings: Settings {
                model: "animevideov3".into(),
                format: "mp4".into(),
                ..Default::default()
            },
            plan: Plan {
                spatial: true,
                target: Some(60 + i),
                software: false,
                copy: false,
                resume: None,
                timeline: VideoEdit::default().into(),
            },
            status: Status::Waiting,
        });
    }
    let run = queue.run(
        |row| {
            if row.id == "1" {
                check_available_space(dir.path(), u64::MAX, false).map_err(err)?;
            }
            fs::write(&row.output, b"done").unwrap();
            Ok(true)
        },
        |_| {},
    );
    assert!(run.is_err());
    drop(queue);
    let mut queue = Store::open(dir.path()).unwrap();
    assert_eq!(
        queue.rows.iter().map(|r| r.status).collect::<Vec<_>>(),
        [Status::Done, Status::Stopped, Status::Waiting]
    );
    assert_eq!(queue.rows[2].plan.target, Some(62));
    assert!(queue.rows[0].output.exists());
    assert!(!queue.run(|_| Ok(false), |_| {}).unwrap());
    let mut ids = Vec::new();
    let finished = queue
        .run(
            |r| {
                ids.push(r.id.clone());
                Ok(true)
            },
            |_| {},
        )
        .unwrap();
    assert!(finished);
    assert_eq!(ids, ["1", "2"]);
    assert!(!queue.run(|_| panic!("already complete"), |_| {}).unwrap());
}
