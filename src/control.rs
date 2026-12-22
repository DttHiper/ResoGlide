//! Cooperative control for the desktop's single active media worker.
use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

static ACTIVE: Mutex<Option<Job>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
static NEXT: AtomicU32 = AtomicU32::new(1);

#[derive(Clone, Copy, PartialEq)]
enum State {
    Running,
    Pausing,
    Paused,
    Saving,
}
struct Job {
    id: u32,
    worker: ThreadId,
    video: bool,
    state: State,
    paused: Duration,
    report: Box<dyn Fn(u32, &'static str) + Send>,
}
pub struct Session(u32);

impl Session {
    pub fn start(video: bool, report: impl Fn(u32, &'static str) + Send + 'static) -> Option<Self> {
        let mut active = ACTIVE.lock().unwrap();
        if active.is_some() {
            return None;
        }
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        *active = Some(Job {
            id,
            worker: thread::current().id(),
            video,
            state: State::Running,
            paused: Duration::ZERO,
            report: Box::new(report),
        });
        (active.as_ref().unwrap().report)(id, "running");
        Some(Self(id))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let mut active = ACTIVE.lock().unwrap();
        if let Some(job) = active.take() {
            (job.report)(self.0, "ended");
        }
        WAKE.notify_all();
    }
}

pub enum Command {
    Pause,
    Resume,
    Save,
}

pub fn request(id: u32, command: Command) -> bool {
    let mut active = ACTIVE.lock().unwrap();
    let Some(job) = active
        .as_mut()
        .filter(|j| j.id == id && !crate::is_cancelled())
    else {
        return false;
    };
    let (state, label) = match (command, job.state) {
        (Command::Pause, State::Running) => (State::Pausing, "pausing"),
        (Command::Resume, State::Pausing | State::Paused) => (State::Running, "running"),
        (Command::Save, _) if job.video && job.state != State::Saving => (State::Saving, "saving"),
        _ => return false,
    };
    job.state = state;
    (job.report)(id, label);
    WAKE.notify_all();
    true
}

pub(crate) fn cancel() {
    let mut active = ACTIVE.lock().unwrap();
    // Cancelling just one batch item must not resume the rest of the queue.
    if let Some(job) = active.as_mut()
        && job.state == State::Paused
    {
        job.state = State::Pausing;
    }
    WAKE.notify_all();
}

// Only the owner may wait. In particular, FFmpeg watchdogs, pipe operations
// and helper threads must continue servicing their deadlines.
pub(crate) fn boundary(video: bool) -> bool {
    let mut active = ACTIVE.lock().unwrap();
    let Some(job) = active
        .as_mut()
        .filter(|j| j.video == video && j.worker == thread::current().id())
    else {
        return false;
    };
    if job.state == State::Pausing && !crate::is_cancelled() {
        let start = Instant::now();
        job.state = State::Paused;
        (job.report)(job.id, "paused");
        active = WAKE
            .wait_while(active, |a| {
                a.as_ref().is_some_and(|j| j.state == State::Paused) && !crate::is_cancelled()
            })
            .unwrap();
        if let Some(job) = active.as_mut() {
            job.paused += start.elapsed();
        }
    }
    active.as_ref().is_some_and(|j| j.state == State::Saving)
}

pub struct ActiveTimer(Instant, Duration);
impl ActiveTimer {
    fn paused() -> Duration {
        ACTIVE
            .lock()
            .unwrap()
            .as_ref()
            .map_or(Duration::ZERO, |j| j.paused)
    }
    pub fn now() -> Self {
        Self(Instant::now(), Self::paused())
    }
    pub fn elapsed(&self) -> Duration {
        self.0
            .elapsed()
            .saturating_sub(Self::paused().saturating_sub(self.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pause_acknowledges_only_at_boundary_and_wakes_for_resume_or_cancel() {
        let _lock = crate::CANCEL_LOCK.lock().unwrap();
        for cancel in [false, true] {
            crate::reset();
            let (tx, rx) = std::sync::mpsc::channel();
            let session = Session::start(false, move |_, state| {
                let _ = tx.send(state);
            })
            .unwrap();
            let id = session.0;
            assert!(!request(id + 1, Command::Pause));
            assert!(!request(id, Command::Save));
            assert!(request(id, Command::Pause));
            let helper = thread::spawn(move || {
                assert!(!boundary(false));
                for state in ["running", "pausing", "paused"] {
                    assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap(), state);
                }
                if cancel {
                    crate::cancel();
                } else {
                    assert!(request(id, Command::Resume));
                }
                rx
            });
            assert_eq!(crate::checkpoint().is_err(), cancel);
            let _rx = helper.join().unwrap();
            drop(session);
            assert!(!request(id, Command::Pause));
        }
        crate::reset();
    }
}
