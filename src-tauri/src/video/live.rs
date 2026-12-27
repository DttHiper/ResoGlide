use super::*;
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};
use tauri::ipc::Response;

// The worker and WebView share one disposable thumbnail, independent of the
// workspace lock held for the whole export. Slow readers never build a queue.
#[derive(Default)]
pub struct LatestFrame(Mutex<Option<Vec<u8>>>);

#[tauri::command]
pub fn live_frame(slot: tauri::State<'_, LatestFrame>) -> Response {
    Response::new(slot.take())
}

impl LatestFrame {
    fn take(&self) -> Vec<u8> {
        self.0
            .lock()
            .ok()
            .and_then(|mut p| p.take())
            .unwrap_or_default()
    }

    pub(super) fn stream(&self) -> Stream<'_> {
        self.take();
        Stream {
            slot: self,
            sent: std::cell::Cell::new(None),
        }
    }
}

pub(super) struct Stream<'a> {
    slot: &'a LatestFrame,
    sent: std::cell::Cell<Option<Instant>>,
}

impl Stream<'_> {
    pub fn show(&self, frame: &VideoFrame) {
        if self
            .sent
            .get()
            .is_some_and(|last| last.elapsed() < Duration::from_millis(450))
        {
            return;
        }
        self.sent.set(Some(Instant::now()));
        if let Some(jpeg) = frame.preview_jpeg()
            && let Ok(mut slot) = self.slot.0.try_lock()
        {
            *slot = Some(jpeg);
        }
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        self.slot.take();
    }
}

#[test]
fn polling_keeps_one_bounded_frame_without_retaining_completed_jobs() {
    let state = LatestFrame::default();
    let frame = VideoFrame::new(
        FrameFormat::rgb24(1280, 720),
        FrameTimestamp::from_pts(0, Some(0), Rational { num: 1, den: 24 }, Some(1)),
        vec![91; 1280 * 720 * 3],
    )
    .unwrap();
    let stream = state.stream();
    stream.show(&frame);
    let bytes = state.take();
    assert!(bytes.starts_with(&[0xff, 0xd8]));
    assert!(bytes.len() < 640 * 360);
    stream.show(&frame);
    assert!(state.take().is_empty());
    stream.sent.set(None);
    stream.show(&frame);
    drop(stream);
    assert!(state.take().is_empty());
}
