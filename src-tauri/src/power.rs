//! A one-shot sleep request belongs to a single successful export or queue run.
//! No permission is persisted or recovered from jobs, profiles or history.
use crate::{
    Reply, Workspace,
    queue::Queue,
    updater::{MaintenanceGate, UpdaterManager},
    video::serial,
};
use std::{
    sync::Mutex,
    time::{Duration, Instant, SystemTime},
};
use tauri::{AppHandle, Emitter, Manager};

const BLOCKED: &str = "sleep_blocked:";
const DELAY: Duration = Duration::from_secs(30);
const EXPIRES: Duration = Duration::from_secs(60);

#[derive(Default)]
pub(crate) struct Sleep {
    generation: u32,
    requested: bool,
    countdown: Option<(Instant, SystemTime)>,
}

impl Sleep {
    fn start(&mut self, requested: Option<bool>) -> Option<u32> {
        self.generation = self.generation.wrapping_add(1);
        self.requested = requested.unwrap_or(false);
        self.countdown = None;
        self.requested.then_some(self.generation)
    }

    fn complete(&mut self, id: u32, now: Instant) -> bool {
        if self.generation != id || !std::mem::take(&mut self.requested) {
            return false;
        }
        self.countdown = Some((now, SystemTime::now()));
        true
    }

    pub(crate) fn interrupt_countdown(&mut self) {
        self.countdown = None;
    }

    fn consume(&mut self, id: u32, now: Instant) -> bool {
        if self.generation != id {
            return false;
        }
        // Expire on both clocks. A stale callback after system suspend must
        // not put the machine right back to sleep.
        self.countdown.take().is_some_and(|(started, wall)| {
            (DELAY..=EXPIRES).contains(&now.saturating_duration_since(started))
                && wall.elapsed().is_ok_and(|d| d <= EXPIRES)
        })
    }
}

#[derive(Default)]
pub(crate) struct Request(Option<u32>);

pub(crate) fn begin(app: &AppHandle, sleep_after: Option<bool>) -> Request {
    let gate = app.state::<MaintenanceGate>();
    Request(gate.sleep_state(|s| s.start(sleep_after)).flatten())
}

pub(crate) fn cancel(app: &AppHandle) {
    begin(app, None);
}

// Both checks run on blocking workers. Keep the queue locks, updater lock
// and existing exclusive maintenance reservation through final submission.
fn when_idle(app: &AppHandle, action: impl FnOnce(&MaintenanceGate) -> Reply<()>) -> Reply<()> {
    reserve(
        &app.state::<UpdaterManager>(),
        &app.state::<Mutex<Queue>>(),
        &app.state::<MaintenanceGate>(),
        || serial::idle_lock(app),
        action,
    )
}

fn reserve(
    manager: &UpdaterManager,
    batch: &Mutex<Queue>,
    gate: &MaintenanceGate,
    videos: impl FnOnce() -> Option<std::fs::File>,
    action: impl FnOnce(&MaintenanceGate) -> Reply<()>,
) -> Reply<()> {
    let _operation = manager.sleep_guard().ok_or(BLOCKED)?;
    let queue = batch.lock().map_err(|_| BLOCKED)?;
    if queue.has_active_or_pending() {
        return Err(BLOCKED.into());
    }
    let _instances = queue.sleep_lock().ok_or(BLOCKED)?;
    let _videos = videos().ok_or(BLOCKED)?;
    let _exclusive = gate.try_begin_install(false).map_err(|_| BLOCKED)?;
    action(gate)
}

impl Request {
    // Only native callers that have published their output may start the timer.
    pub(crate) fn complete(self, app: &AppHandle) {
        let Some(id) = self.0 else { return };
        let result = when_idle(app, |gate| {
            gate.sleep_state(|s| s.complete(id, Instant::now()))
                .filter(|ok| *ok)
                .map(|_| ())
                .ok_or_else(|| BLOCKED.into())
        });
        if result.is_err() {
            let _ = app.emit("sleep-blocked", ());
        } else if app.emit("sleep-countdown", id).is_err() {
            cancel(app);
        }
    }
}

#[tauri::command]
pub fn cancel_sleep(app: AppHandle) {
    cancel(&app)
}

#[tauri::command]
pub async fn finish_sleep(app: AppHandle, id: u32) -> Reply<()> {
    tauri::async_runtime::spawn_blocking(move || {
        let gate = app.state::<MaintenanceGate>();
        if gate.sleep_state(|s| s.generation == id && s.countdown.is_some()) != Some(true) {
            return Err(BLOCKED.into());
        }
        let workspace = app.state::<Mutex<Workspace>>();
        let _workspace = workspace.lock().map_err(|_| BLOCKED)?;
        let result = when_idle(&app, |gate| {
            if gate.sleep_state(|s| s.consume(id, Instant::now())) != Some(true) {
                return Err(BLOCKED.into());
            }
            if suspend() {
                Ok(())
            } else {
                Err("sleep_failed:".into())
            }
        });
        if result.is_err() {
            gate.sleep_state(|s| {
                if s.generation == id {
                    s.start(None);
                }
            });
        }
        result
    })
    .await
    .map_err(|_| "sleep_failed:".to_string())?
}

#[cfg(all(not(test), windows))]
mod windows;
#[cfg(all(not(test), windows))]
use windows::suspend;

#[cfg(all(not(test), any(target_os = "macos", target_os = "linux")))]
fn suspend() -> bool {
    use std::{ffi::OsString, path::Path};
    #[cfg(target_os = "macos")]
    let (program, args) = ("/usr/bin/pmset", ["sleepnow"]);
    #[cfg(target_os = "linux")]
    let (program, args) = (
        "/usr/bin/systemctl",
        ["--no-ask-password", "--check-inhibitors=yes", "suspend"],
    );
    resoglide_core::video::process::run_bounded(
        Path::new(program),
        &args.map(OsString::from),
        "system sleep",
        Duration::from_secs(15),
        1024,
        1024,
    )
    .is_ok_and(|output| output.success)
}

#[cfg(any(test, not(any(target_os = "macos", target_os = "linux", windows))))]
fn suspend() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_reserves_idle_media_and_both_queues_without_running_platform_commands() {
        use crate::updater::JobKind;
        let gate = MaintenanceGate::default();
        let manager = UpdaterManager::default();
        let root = tempfile::tempdir().unwrap();
        let mut batch = Queue::unopened();
        batch.register_instance(root.path());
        drop(batch);
        let lib = crate::library::Library::fixture(root.path().join("models"));
        let batch = Mutex::new(Queue::load(root.path().to_path_buf(), &lib).unwrap());
        let idle = || tempfile::tempfile().ok();
        let denied =
            |_: &MaintenanceGate| -> Reply<()> { panic!("must not receive a sleep permit") };
        let check = || reserve(&manager, &batch, &gate, idle, |_| Ok(()));
        for kind in [
            JobKind::Batch,
            JobKind::Export,
            JobKind::Image,
            JobKind::Model,
            JobKind::Video,
        ] {
            let _job = gate.begin_job(kind).unwrap();
            assert_eq!(check().unwrap_err(), BLOCKED);
        }
        let update = manager.sleep_guard().unwrap();
        assert_eq!(check().unwrap_err(), BLOCKED);
        drop(update);
        let install = gate.try_begin_install(false).unwrap();
        assert_eq!(check().unwrap_err(), BLOCKED);
        drop(install);
        assert_eq!(
            reserve(&manager, &batch, &gate, || None, denied).unwrap_err(),
            BLOCKED
        );
        assert_eq!(
            reserve(
                &manager,
                &Mutex::new(Queue::unopened()),
                &gate,
                idle,
                |_| panic!()
            )
            .unwrap_err(),
            BLOCKED
        );
        reserve(&manager, &batch, &gate, idle, |gate| {
            assert!(gate.begin_job(JobKind::Video).is_err());
            assert!(manager.sleep_guard().is_none());
            assert!(batch.try_lock().is_err());
            Ok(())
        })
        .unwrap();
        assert!(check().is_ok());
    }

    #[test]
    fn sleep_is_invalidated_by_a_new_job_including_preview() {
        let now = Instant::now();
        let gate = MaintenanceGate::default();
        let token = gate
            .sleep_state(|state| state.start(Some(true)).unwrap())
            .unwrap();
        let job = gate.begin_job(crate::updater::JobKind::Export).unwrap();
        drop(job);
        assert_eq!(
            gate.sleep_state(|state| state.complete(token, now)),
            Some(true)
        );
        let preview = gate.begin_job(crate::updater::JobKind::Video).unwrap();
        drop(preview);
        assert_eq!(
            gate.sleep_state(|state| state.consume(token, now + DELAY)),
            Some(false)
        );
    }

    #[test]
    fn sleep_requires_an_explicit_successful_run_and_countdown() {
        let now = Instant::now();
        let mut state = Sleep::default();
        assert_eq!(state.start(None), None);
        assert_eq!(state.start(Some(false)), None);
        let id = state.start(Some(true)).unwrap();
        assert!(!state.consume(id, now + DELAY));
        assert!(!state.complete(id + 1, now));
        assert!(state.complete(id, now));
        assert!(!state.complete(id, now));
        assert!(!state.consume(id + 1, now + DELAY));
        assert!(state.consume(id, now + DELAY));
        assert!(!state.consume(id, now + DELAY));
    }

    #[test]
    fn sleep_cancellation_expiry_and_another_job_are_final() {
        let now = Instant::now();
        let mut state = Sleep::default();
        let cancelled = state.start(Some(true)).unwrap();
        state.start(None);
        assert!(!state.complete(cancelled, now));
        for elapsed in [
            Duration::ZERO,
            DELAY - Duration::from_millis(1),
            Duration::from_secs(61),
        ] {
            let id = state.start(Some(true)).unwrap();
            assert!(state.complete(id, now));
            assert!(!state.consume(id, now + elapsed));
            assert!(!state.consume(id, now + DELAY));
        }
        let id = state.start(Some(true)).unwrap();
        assert!(state.complete(id, now));
        state.countdown.as_mut().unwrap().1 = SystemTime::now() - Duration::from_secs(120);
        assert!(!state.consume(id, now + DELAY));
        let id = state.start(Some(true)).unwrap();
        assert!(state.complete(id, now));
        let other = state.start(Some(true)).unwrap();
        assert!(!state.consume(id, now + DELAY));
        assert!(state.complete(other, now));
        state.start(None);
        assert!(!state.consume(other, now + DELAY));
    }
}
