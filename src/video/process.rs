//! Bounded, shell-free subprocess execution with timeouts, cancellation and
//! guaranteed child-process cleanup.

use crate::video::{VideoError, check_cancelled};
use std::{
    ffi::OsString,
    io::Read,
    path::Path,
    process::{Child, Command, Stdio},
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub(super) fn media_command(program: &Path) -> Command {
    let cmd = Command::new(program);
    #[cfg(feature = "private-media")]
    let cmd = {
        let mut cmd = cmd;
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("DYLD_")
                || name.starts_with("LD_")
                || name.starts_with("OPENSSL_")
                || name == "FFREPORT"
            {
                cmd.env_remove(key);
            }
        }
        #[cfg(target_os = "macos")]
        cmd.env("OPENSSL_CONF", "/dev/null")
            .env("OPENSSL_MODULES", "/dev/null");
        cmd
    };
    cmd
}

const POLL_INTERVAL: Duration = Duration::from_millis(10);
const WATCH_INTERVAL: Duration = Duration::from_millis(20);

#[derive(Debug, Clone)]
pub struct BoundedOutput {
    pub status_code: Option<i32>,
    pub success: bool,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
}

impl BoundedOutput {
    pub fn stderr_lossy(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

/// Reads from a child pipe up to `limit` bytes, then drains remaining bytes
/// into a small discard buffer so the child never deadlocks on a full pipe.
pub(crate) fn spawn_bounded_reader<R: Read + Send + 'static>(
    mut reader: R,
    limit: usize,
) -> JoinHandle<(Vec<u8>, bool)> {
    thread::spawn(move || {
        let mut collected = Vec::new();
        let mut truncated = false;
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if collected.len() < limit {
                        let remaining = limit - collected.len();
                        let take = n.min(remaining);
                        collected.extend_from_slice(&buf[..take]);
                        if take < n {
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        (collected, truncated)
    })
}

/// Runs an executable with structured arguments (never via a shell), capturing
/// bounded stdout/stderr and enforcing cancellation and timeout with guaranteed
/// child termination and reaping.
pub fn run_bounded(
    program: &Path,
    args: &[OsString],
    operation: &str,
    timeout: Duration,
    max_stdout: usize,
    max_stderr: usize,
) -> Result<BoundedOutput, VideoError> {
    check_cancelled()?;

    let mut cmd = media_command(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            VideoError::RuntimeMissing(format!("{}: {e}", program.display()))
        } else {
            VideoError::Io(e)
        }
    })?;

    let stdout_handle = child
        .stdout
        .take()
        .map(|out| spawn_bounded_reader(out, max_stdout));
    let stderr_handle = child
        .stderr
        .take()
        .map(|err| spawn_bounded_reader(err, max_stderr));

    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Err(VideoError::Cancelled) = check_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            return Err(VideoError::Cancelled);
        }

        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = stdout_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    return Err(VideoError::Timeout {
                        operation: operation.to_string(),
                        timeout_ms: timeout.as_millis().min(u64::MAX as u128) as u64,
                    });
                }
                thread::sleep(POLL_INTERVAL);
            }
        }
    };

    let (stdout, stdout_truncated) = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let (stderr, stderr_truncated) = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(BoundedOutput {
        status_code: status.code(),
        success: status.success(),
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
    })
}

#[derive(Default)]
struct WatchState {
    done: bool,
    io_deadline: Option<Instant>,
    cancelled: bool,
    timed_out: bool,
}

/// RAII child-process guard for streaming `ffmpeg` decoder/encoder sessions.
/// Guarantees that child processes are terminated and reaped on early drop,
/// error, timeout or cancellation, while continuously draining stderr up to a
/// strict memory cap so the child never blocks on stderr output.
///
/// A lightweight watchdog thread observes `crate::is_cancelled()` and active
/// pipe I/O deadlines so blocked `read()` / `write()` calls on decoder/encoder
/// pipes are interrupted promptly and portably across macOS, Windows and Linux.
pub struct ChildGuard {
    program: String,
    child: Arc<Mutex<Option<Child>>>,
    watch: Arc<(Mutex<WatchState>, Condvar)>,
    watcher: Option<JoinHandle<()>>,
    stderr_handle: Option<JoinHandle<(Vec<u8>, bool)>>,
}

impl ChildGuard {
    pub fn new(program: impl Into<String>, mut child: Child, max_stderr: usize) -> Self {
        let stderr_handle = child
            .stderr
            .take()
            .map(|err| spawn_bounded_reader(err, max_stderr));
        let child_arc = Arc::new(Mutex::new(Some(child)));
        let watch = Arc::new((Mutex::new(WatchState::default()), Condvar::new()));

        let watch_bg = Arc::clone(&watch);
        let child_bg = Arc::clone(&child_arc);
        let watcher = thread::spawn(move || {
            let (lock, cvar) = &*watch_bg;
            let mut state = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if state.done {
                    break;
                }
                if crate::is_cancelled() {
                    state.cancelled = true;
                    drop(state);
                    kill_shared_child(&child_bg);
                    break;
                }
                if let Some(deadline) = state.io_deadline
                    && Instant::now() >= deadline
                {
                    state.timed_out = true;
                    drop(state);
                    kill_shared_child(&child_bg);
                    break;
                }
                let (next_state, _) = match cvar.wait_timeout(state, WATCH_INTERVAL) {
                    Ok(v) => v,
                    Err(p) => p.into_inner(),
                };
                state = next_state;
            }
        });

        Self {
            program: program.into(),
            child: child_arc,
            watch,
            watcher: Some(watcher),
            stderr_handle,
        }
    }

    pub fn take_stdout(&mut self) -> Option<std::process::ChildStdout> {
        let mut guard = self.child.lock().unwrap_or_else(|p| p.into_inner());
        guard.as_mut().and_then(|c| c.stdout.take())
    }

    pub fn take_stdin(&mut self) -> Option<std::process::ChildStdin> {
        let mut guard = self.child.lock().unwrap_or_else(|p| p.into_inner());
        guard.as_mut().and_then(|c| c.stdin.take())
    }

    /// Arms a bounded deadline around a blocking pipe `read()` or `write()`.
    pub fn arm_io_deadline(&self, timeout: Duration) {
        let (lock, cvar) = &*self.watch;
        let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
        state.timed_out = false;
        state.io_deadline = Some(Instant::now() + timeout);
        cvar.notify_all();
    }

    /// Disarms the active pipe I/O deadline once the syscall completes so
    /// long-running AI inference between frames does not trip the pipe watchdog.
    pub fn disarm_io_deadline(&self) {
        let (lock, _) = &*self.watch;
        let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
        state.io_deadline = None;
    }

    pub fn was_cancelled(&self) -> bool {
        let (lock, _) = &*self.watch;
        lock.lock().unwrap_or_else(|p| p.into_inner()).cancelled
    }

    pub fn was_timed_out(&self) -> bool {
        let (lock, _) = &*self.watch;
        lock.lock().unwrap_or_else(|p| p.into_inner()).timed_out
    }

    fn stop_watcher(&mut self) {
        {
            let (lock, cvar) = &*self.watch;
            let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
            state.done = true;
            state.io_deadline = None;
            cvar.notify_all();
        }
        if let Some(handle) = self.watcher.take() {
            let _ = handle.join();
        }
    }

    /// Waits for normal exit up to `timeout` while polling cancellation.
    /// Terminates and reaps the child if cancelled or timed out.
    pub fn wait_with_timeout(
        &mut self,
        operation: &str,
        timeout: Duration,
    ) -> Result<(Option<i32>, bool, String), VideoError> {
        self.wait_for_output(operation, timeout, None)
    }

    /// Large software encoders can still be draining lookahead frames at EOF.
    /// Only extend the wait if the open output file has grown since the last
    /// deadline. Even continuous writes cannot keep a process alive forever.
    pub(super) fn wait_for_output(
        &mut self,
        operation: &str,
        timeout: Duration,
        output: Option<&std::fs::File>,
    ) -> Result<(Option<i32>, bool, String), VideoError> {
        self.stop_watcher();
        if self.was_cancelled() || crate::is_cancelled() {
            let _ = self.terminate();
            return Err(VideoError::Cancelled);
        }
        let child_opt = self.child.lock().unwrap_or_else(|p| p.into_inner()).take();
        let Some(mut child) = child_opt else {
            return Ok((Some(0), true, self.collect_stderr()));
        };

        let output_len = || output?.metadata().ok().map(|m| m.len());
        let mut previous = output_len();
        let timer = crate::control::ActiveTimer::now();
        let mut deadline = timeout;
        let status = loop {
            if let Err(VideoError::Cancelled) = check_cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = self.collect_stderr();
                return Err(VideoError::Cancelled);
            }
            match child.try_wait()? {
                Some(status) => break status,
                None => {
                    if timer.elapsed() >= deadline {
                        if deadline < timeout.saturating_mul(8)
                            && let (Some(before), Some(now)) = (previous, output_len())
                            && now > before
                        {
                            previous = Some(now);
                            deadline = deadline.saturating_add(timeout);
                            continue;
                        }
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = self.collect_stderr();
                        return Err(VideoError::Timeout {
                            operation: operation.to_string(),
                            timeout_ms: deadline.as_millis().min(u64::MAX as u128) as u64,
                        });
                    }
                    thread::sleep(POLL_INTERVAL);
                }
            }
        };

        let stderr = self.collect_stderr();
        Ok((status.code(), status.success(), stderr))
    }

    /// Immediately kills and reaps the child process, returning any captured stderr.
    pub fn terminate(&mut self) -> String {
        self.stop_watcher();
        let child_opt = self.child.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(mut child) = child_opt {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.collect_stderr()
    }

    pub fn program(&self) -> &str {
        &self.program
    }

    fn collect_stderr(&mut self) -> String {
        self.stderr_handle
            .take()
            .and_then(|h| h.join().ok())
            .map(|(bytes, _)| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default()
    }
}

fn kill_shared_child(child: &Mutex<Option<Child>>) {
    let mut guard = child.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(c) = guard.as_mut() {
        let _ = c.kill();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.terminate();
    }
}

/// Formats a media path safely for FFmpeg/ffprobe `-i` arguments so paths
/// starting with `-` or containing `:` on Unix are never misinterpreted as
/// flags or protocol schemes.
pub fn safe_input_arg(path: &Path) -> OsString {
    if path.is_absolute() {
        return path.as_os_str().to_os_string();
    }
    let text = path.to_string_lossy();
    if text.starts_with('-') || text.contains(':') {
        let mut prefixed = OsString::from("./");
        prefixed.push(path.as_os_str());
        prefixed
    } else {
        path.as_os_str().to_os_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_input_arg_guards_leading_dash_and_colon_relative_paths() {
        assert_eq!(safe_input_arg(Path::new("-clip.mp4")), "./-clip.mp4");
        assert_eq!(
            safe_input_arg(Path::new("http:fake.mp4")),
            "./http:fake.mp4"
        );
        assert_eq!(safe_input_arg(Path::new("plain.mp4")), "plain.mp4");
        #[cfg(unix)]
        assert_eq!(
            safe_input_arg(Path::new("/tmp/-clip.mp4")),
            "/tmp/-clip.mp4"
        );
    }

    #[test]
    fn bounded_reader_truncates_without_overflowing_memory() {
        let payload = vec![b'x'; 20_000];
        let handle = spawn_bounded_reader(std::io::Cursor::new(payload), 1024);
        let (bytes, truncated) = handle.join().unwrap();
        assert_eq!(bytes.len(), 1024);
        assert!(truncated);
    }

    #[test]
    fn missing_executable_reports_runtime_missing() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let res = run_bounded(
            Path::new("/definitely/missing/resoglide-nonexistent-bin"),
            &[],
            "test",
            Duration::from_secs(2),
            1024,
            1024,
        );
        assert!(matches!(res, Err(VideoError::RuntimeMissing(_))));
    }

    #[cfg(unix)]
    #[test]
    fn timeout_and_cancellation_terminate_subprocess_cleanly() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();

        // Timeout test using standard Unix `/bin/sleep`.
        let timeout_res = run_bounded(
            Path::new("/bin/sleep"),
            &[OsString::from("5")],
            "sleep-timeout",
            Duration::from_millis(80),
            1024,
            1024,
        );
        assert!(matches!(timeout_res, Err(VideoError::Timeout { .. })));

        // Cancellation test: pre-cancelled state stops before spawning.
        crate::cancel();
        let cancel_res = run_bounded(
            Path::new("/bin/sleep"),
            &[OsString::from("5")],
            "sleep-cancel",
            Duration::from_secs(2),
            1024,
            1024,
        );
        crate::reset();
        assert!(matches!(cancel_res, Err(VideoError::Cancelled)));
    }

    #[cfg(unix)]
    #[test]
    fn encoder_flush_extends_only_while_output_grows() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let output = tempfile::tempfile().unwrap();
        let writer = output.try_clone().unwrap();
        let child = Command::new("/bin/sleep").arg("5").spawn().unwrap();
        let mut guard = ChildGuard::new("encoder", child, 1024);
        let write = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            writer.set_len(4096).unwrap();
        });
        let result =
            guard.wait_for_output("encode finalize", Duration::from_millis(300), Some(&output));
        write.join().unwrap();
        // The first interval saw progress. The next one was idle.
        assert!(matches!(
            result,
            Err(VideoError::Timeout {
                timeout_ms: 600,
                ..
            })
        ));
        assert!(guard.child.lock().unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn cancellation_interrupts_blocked_child_pipe_read() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();

        let child = Command::new("/bin/sleep")
            .arg("5")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut guard = ChildGuard::new("sleep-blocked", child, 1024);
        let mut stdout = guard.take_stdout().unwrap();

        let trigger = thread::spawn(|| {
            thread::sleep(Duration::from_millis(60));
            crate::cancel();
        });

        let start = Instant::now();
        let mut byte = [0u8; 1];
        let read_res = stdout.read(&mut byte);
        let elapsed = start.elapsed();
        trigger.join().unwrap();

        assert!(
            matches!(read_res, Ok(0) | Err(_)),
            "Expected unblocked EOF/error on cancelled pipe, got {read_res:?}"
        );
        assert!(guard.was_cancelled());
        assert!(
            elapsed < Duration::from_secs(2),
            "Blocked pipe read took too long to cancel: {elapsed:?}"
        );
        let _ = guard.terminate();
        crate::reset();
    }
}
