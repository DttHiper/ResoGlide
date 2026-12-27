use super::*;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Estimate {
    seconds: f64,
    sample_frames: u64,
    provider: String,
}

#[tauri::command]
pub async fn estimate_video(app: AppHandle, settings: Settings, plan: Plan) -> Reply<Estimate> {
    task(app, move |app, ws| {
        crate::power::cancel(app);
        resoglide_core::reset();
        if plan.resume.is_some() {
            return Err("video_job:".into());
        }
        let _guard = preview::guard(app);
        let dir = tempfile::tempdir().map_err(err)?;
        let mut sample = Sample::default();
        export(
            app,
            ws,
            settings,
            plan,
            Run::Measure(dir.path(), &mut sample),
        )?;
        sample.result.ok_or_else(|| "video_measure:".into())
    })
    .await
}

// Treat model loading, probe, verification and finalization as fixed costs.
// Count source work and interpolation work separately, after their first frame.
#[derive(Default)]
pub(super) struct Meter {
    first: f64,
    last: f64,
    count: u64,
}
impl Meter {
    pub(super) fn mark(&mut self, index: u64, seconds: f64) {
        if index == 0 || index <= self.count {
            return;
        }
        if self.count == 0 {
            self.first = seconds;
        }
        self.last = seconds;
        self.count = index;
    }
    fn remaining(&self, total: u64) -> Reply<f64> {
        if total <= self.count {
            return Ok(0.0);
        }
        if self.count < 2 || self.last <= self.first {
            return Err("video_measure:".into());
        }
        Ok((self.last - self.first) / (self.count - 1) as f64 * (total - self.count) as f64)
    }
}

#[derive(Default)]
pub(super) struct Sample {
    pub(super) source: Meter,
    pub(super) output: Meter,
    result: Option<Estimate>,
}

impl Sample {
    pub fn selection(schedule: &Schedule, pixels: u64) -> Reply<VideoEdit> {
        let fps = schedule.timing.effective_frame_rate.as_f64();
        let selected = schedule
            .timing
            .video_duration_ticks
            .map(|n| schedule.timing.source_time_base.ticks_to_secs(n))
            .or(schedule.timing.source_duration_secs)
            .ok_or("video_measure:")?;
        sample_window(schedule.edit, selected, fps, schedule.frames, pixels)
    }
    pub fn finish(&mut self, schedule: &Schedule, elapsed: f64, provider: String) -> Reply<()> {
        let timing = &schedule.timing;
        let input = timing
            .reliable_total_frames
            .or(timing.estimated_total_frames)
            .or_else(|| {
                timing
                    .source_duration_secs
                    .map(|d| (d * timing.effective_frame_rate.as_f64()).ceil() as u64)
            })
            .ok_or("video_measure:")?;
        let output = schedule.frames.unwrap_or(input);
        let seconds = elapsed + self.source.remaining(input)? + self.output.remaining(output)?;
        if !seconds.is_finite() || seconds <= 0.0 || self.output.count == 0 {
            return Err("video_measure:".into());
        }
        self.result = Some(Estimate {
            seconds,
            sample_frames: self.output.count,
            provider,
        });
        Ok(())
    }
}

fn sample_window(
    mut edit: VideoEdit,
    selected: f64,
    fps: f64,
    output_frames: Option<u64>,
    pixels: u64,
) -> Reply<VideoEdit> {
    if !fps.is_finite() || fps <= 0.0 || !selected.is_finite() || selected <= 0.0 {
        return Err("video_measure:".into());
    }
    // Measure near the midpoint to avoid spending the entire sample on a
    // static title. Cap interpolation work while retaining source intervals.
    let count: f64 = if pixels > 8_000_000 {
        4.0
    } else if pixels > 2_000_000 {
        8.0
    } else {
        16.0
    };
    let output_per_second = (output_frames.unwrap_or(0) as f64 / selected).max(fps);
    let seconds = (count / fps)
        .min((4.0 * count / output_per_second).max(3.0 / fps))
        .min(2.0);
    if selected > seconds {
        let offset = ((selected - seconds) * 0.5 * fps).floor() / fps;
        edit.start_ms += (offset * 1000.0).floor() as u64;
        edit.end_ms = Some(edit.start_ms + (seconds * 1000.0).floor().max(1.0) as u64);
    }
    Ok(edit)
}

#[test]
fn measurement_stays_inside_the_selection_and_limits_interpolation() {
    let edit = VideoEdit {
        start_ms: 1500,
        end_ms: Some(21500),
        slow: 8,
    };
    let middle = sample_window(edit, 20., 30., Some(4800), 100_000).unwrap();
    let end = middle.end_ms.unwrap();
    assert!(middle.start_ms > 11000 && end < 12000);
    assert!((100..=267).contains(&(end - middle.start_ms)));
    assert_eq!(middle.slow, 8);
    let short = VideoEdit {
        end_ms: Some(1550),
        ..edit
    };
    assert_eq!(
        sample_window(short, 0.05, 30., Some(12), 100_000).unwrap(),
        short
    );
    assert!(sample_window(edit, 1., 0., None, 1).is_err());
}

#[test]
fn one_time_setup_is_not_multiplied_and_tiles_are_not_new_frames() {
    let mut meter = Meter::default();
    meter.mark(1, 10.0);
    assert!(meter.remaining(3).is_err());
    meter.mark(2, 11.0);
    meter.mark(2, 11.25);
    meter.mark(3, 12.0);
    assert_eq!(meter.remaining(6).unwrap(), 3.0);
    assert_eq!(meter.remaining(3).unwrap(), 0.0);
}
