//! CPU motion compensation over adjacent lossless RGB frames. All grid
//! positions are relative to the first presentation time, never accumulated.
use super::{
    FrameRateMode, FrameTimestamp, Rational, SourceTimingInfo, VideoError, VideoFrame, VideoLimits,
    check_cancelled,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRateEnhancement {
    Double,
    Target(Rational),
    RifeDouble,
    RifeTarget(Rational),
    /// Stretch the presentation timeline, keeping the encoder at `rate`.
    RifeSlow {
        factor: u8,
        rate: Rational,
    },
}

impl FrameRateEnhancement {
    pub const fn is_rife(self) -> bool {
        matches!(
            self,
            Self::RifeDouble | Self::RifeTarget(_) | Self::RifeSlow { .. }
        )
    }

    pub(super) fn key(self) -> String {
        match self {
            Self::Double => "cpu-block-v1:2x".into(),
            Self::Target(rate) => format!("cpu-block-v1:target:{}", rate.reduce()),
            Self::RifeDouble => "rife-v4:2x".into(),
            Self::RifeTarget(rate) => format!("rife-v4:target:{}", rate.reduce()),
            Self::RifeSlow { factor, rate } => format!("rife-v4:slow:{factor}:{}", rate.reduce()),
        }
    }

    pub(super) fn parse(key: &str) -> Result<Self, VideoError> {
        if key == "cpu-block-v1:2x" {
            return Ok(Self::Double);
        }
        if key == "rife-v4:2x" {
            return Ok(Self::RifeDouble);
        }
        if let Some(rest) = key.strip_prefix("cpu-block-v1:target:")
            && let Some(rate) = Rational::parse(rest)
        {
            return Ok(Self::Target(rate));
        }
        if let Some(rest) = key.strip_prefix("rife-v4:target:")
            && let Some(rate) = Rational::parse(rest)
        {
            return Ok(Self::RifeTarget(rate));
        }
        if let Some((factor, raw)) = key
            .strip_prefix("rife-v4:slow:")
            .and_then(|s| s.split_once(':'))
            && let Ok(factor @ (2 | 4 | 8)) = factor.parse::<u8>()
            && let Some(rate) = Rational::parse(raw).filter(Rational::is_valid)
        {
            return Ok(Self::RifeSlow { factor, rate });
        }
        Err(VideoError::UnsupportedRecovery(format!(
            "Unknown interpolation backend or mode: {key}"
        )))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub rate: Rational,
    pub tb: Rational,
    pub count: u64,
    step: i64,
    source_tb: Rational,
    duration: i64,
    double: bool,
    slow: u8,
    max_gap_secs: f64,
}

fn timing(message: &str) -> VideoError {
    VideoError::InvalidTiming(message.into())
}

impl Grid {
    pub fn new(
        mode: FrameRateEnhancement,
        src: &SourceTimingInfo,
        limits: &VideoLimits,
    ) -> Result<Self, VideoError> {
        if !src.effective_frame_rate.is_valid() {
            return Err(timing("Invalid source frame rate"));
        }
        let nominal = src.effective_frame_rate.reduce();
        let slow = match mode {
            FrameRateEnhancement::RifeSlow {
                factor: f @ (2 | 4 | 8),
                ..
            } => f,
            FrameRateEnhancement::RifeSlow { .. } => {
                return Err(timing("Unsupported slow motion factor"));
            }
            _ => 1,
        };
        let rate = match mode {
            FrameRateEnhancement::Double | FrameRateEnhancement::RifeDouble
                if src.frame_rate_mode != FrameRateMode::Constant =>
            {
                return Err(timing(
                    "2x requires known CFR. Choose an explicit target FPS for VFR",
                ));
            }
            FrameRateEnhancement::Double | FrameRateEnhancement::RifeDouble => Rational {
                num: nominal
                    .num
                    .checked_mul(2)
                    .ok_or_else(|| timing("FPS overflow"))?,
                den: nominal.den,
            },
            FrameRateEnhancement::Target(r)
            | FrameRateEnhancement::RifeTarget(r)
            | FrameRateEnhancement::RifeSlow { rate: r, .. } => r,
        };
        if !rate.is_valid() || !nominal.is_valid() || !src.source_time_base.is_valid() {
            return Err(timing("Invalid interpolation rate or time base"));
        }
        let rate = rate.reduce();
        if rate.num > 65535
            || rate.den > 65535
            || rate.num > super::MAX_INTERPOLATION_FPS * rate.den
        {
            return Err(timing("Target exceeds 120 FPS or encoder rational limits"));
        }
        let effective_num = u128::from(rate.num) * u128::from(slow);
        if effective_num * u128::from(nominal.den) <= u128::from(nominal.num) * u128::from(rate.den)
        {
            return Err(timing(
                "Effective target FPS must exceed the source average frame rate",
            ));
        }
        let duration = src.video_duration_ticks.filter(|d| *d > 0).ok_or_else(|| {
            timing("Interpolation requires a known video duration in stream ticks")
        })?;
        let source_tb = src.source_time_base;
        if source_tb.num > i32::MAX as u64
            || source_tb.den > i32::MAX as u64
            || source_tb.ticks_to_secs(duration) * f64::from(slow)
                > limits
                    .max_duration_secs
                    .min(super::MAX_VIDEO_SECONDS as f64)
        {
            return Err(VideoError::LimitExceeded(
                "Interpolation timeline exceeds duration or stream time-base bounds".into(),
            ));
        }
        let numerator = (duration as u128 * u128::from(source_tb.num))
            .checked_mul(effective_num)
            .ok_or_else(|| timing("Duration overflow"))?;
        let count = numerator.div_ceil(u128::from(source_tb.den) * u128::from(rate.den));
        // Respect explicitly tighter work budgets. The standard input cap
        // applies only to decoding. Output is bounded by duration and rate.
        if count > u128::from(super::MAX_VIDEO_SECONDS * super::MAX_INTERPOLATION_FPS)
            || (limits.max_frames < VideoLimits::default().max_frames
                && count > limits.max_frames.into())
        {
            return Err(VideoError::LimitExceeded(format!(
                "Interpolation requires {count} output frames"
            )));
        }
        // MPEG-4 Part 2 limits the time base denominator to 65535.
        let factor = 65535 / rate.num;
        Ok(Self {
            rate,
            tb: Rational {
                num: 1,
                den: factor * rate.num,
            },
            step: (factor * rate.den) as i64,
            count: count as u64,
            source_tb,
            duration,
            slow,
            double: matches!(
                mode,
                FrameRateEnhancement::Double | FrameRateEnhancement::RifeDouble
            ),
            max_gap_secs: limits.max_frame_gap_secs,
        })
    }

    fn timestamp(self, origin: i64, index: u64) -> Result<FrameTimestamp, VideoError> {
        let start = Rational::rescale_q(origin, self.source_tb, self.tb)
            .ok_or_else(|| timing("Start PTS overflow"))?;
        let pts = i64::try_from(i128::from(start) + i128::from(index) * i128::from(self.step))
            .map_err(|_| timing("Output PTS overflow"))?;
        Ok(FrameTimestamp::from_pts(
            index,
            Some(pts),
            self.tb,
            Some(self.step),
        ))
    }
}

pub(super) struct Interpolator {
    pub grid: Grid,
    edited: bool,
    first_pts: Option<i64>,
    previous: Option<VideoFrame>,
    scratch: Option<VideoFrame>,
    vectors: Vec<Motion>,
    index: u64,
}

impl Interpolator {
    pub fn new(grid: Grid, edited: bool) -> Self {
        Self {
            grid,
            edited,
            first_pts: None,
            previous: None,
            scratch: None,
            vectors: Vec::new(),
            index: 0,
        }
    }

    /// Half-open source intervals ensure an aligned right endpoint is emitted
    /// exactly once by the following pair, even across segment boundaries.
    #[cfg(test)]
    fn push(
        &mut self,
        next: Option<VideoFrame>,
        mut emit: impl FnMut(&VideoFrame) -> Result<(), VideoError>,
    ) -> Result<(), VideoError> {
        self.push_reusing_with(next, &mut Vec::new(), None, |frame, _| emit(frame))
    }

    pub fn push_reusing_with(
        &mut self,
        next: Option<VideoFrame>,
        recycle: &mut Vec<u8>,
        mut rife: Option<&mut super::rife::RifeSession>,
        mut emit: impl FnMut(&VideoFrame, Option<&str>) -> Result<(), VideoError>,
    ) -> Result<(), VideoError> {
        let g = self.grid;
        let Some(left) = self.previous.as_mut() else {
            self.first_pts = next.as_ref().and_then(|f| f.timestamp.pts);
            self.previous = next;
            return Ok(());
        };
        let first = self.first_pts.ok_or_else(|| timing("Missing first PTS"))?;
        let origin = if self.edited { 0 } else { first };
        let relative = |f: &VideoFrame| {
            f.timestamp
                .pts
                .and_then(|p| p.checked_sub(origin))
                .ok_or_else(|| timing("Invalid relative PTS"))
        };
        let a = relative(left)?;
        let b = next
            .as_ref()
            .map(relative)
            .transpose()?
            .unwrap_or(g.duration);
        if a < 0 || b <= a || b > g.duration || g.source_tb.ticks_to_secs(b - a) > g.max_gap_secs {
            return Err(timing("Source interval outside video duration"));
        }
        let scale = i128::from(g.source_tb.num) * i128::from(g.rate.num) * i128::from(g.slow);
        let stride = i128::from(g.source_tb.den) * i128::from(g.rate.den);
        let start = i128::from(a) * scale;
        let end = i128::from(b) * scale;
        if g.double
            && (start
                - i128::from(first - origin) * scale
                - i128::from(left.timestamp.index) * 2 * stride)
                .abs()
                > scale / 2
        {
            return Err(timing("2x detected a variable cadence. Specify target FPS"));
        }
        let mut estimated = false;
        let mut cut = None;
        while self.index < g.count {
            let position = i128::from(self.index) * stride;
            if position >= end {
                break;
            }
            check_cancelled()?;
            let ts = g.timestamp(origin, self.index)?;
            if let Some(right) = &next
                && position > start
            {
                let out = self.scratch.get_or_insert_with(|| VideoFrame {
                    format: left.format,
                    timestamp: ts,
                    data: vec![0u8; left.data.len()],
                });
                out.timestamp = ts;
                let phase = (position - start) as f64 / (end - start) as f64;
                let live_provider = if let Some(rife_session) = rife.as_deref_mut() {
                    // Classify once per pair. An edited scene change
                    // must wait for its original presentation time.
                    if *cut.get_or_insert_with(|| {
                        super::rife::is_scene_cut_or_identical(&left.data, &right.data)
                    }) {
                        out.data.copy_from_slice(if self.edited || phase <= 0.5 {
                            &left.data
                        } else {
                            &right.data
                        });
                    } else {
                        rife_session.interpolate(left, right, phase, &mut out.data)?;
                    }
                    Some(rife_session.provider())
                } else {
                    if !estimated {
                        estimate(left, right, &mut self.vectors)?;
                        estimated = true;
                    }
                    render(left, right, &self.vectors, phase, &mut out.data)?;
                    None
                };
                emit(out, live_provider)?;
            } else {
                left.timestamp = ts;
                emit(
                    left,
                    rife.as_deref().map(super::rife::RifeSession::provider),
                )?;
            }
            self.index += 1;
        }
        if let Some(old) = std::mem::replace(&mut self.previous, next) {
            *recycle = old.data;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Motion {
    x: usize,
    y: usize,
    dx: i32,
    dy: i32,
}
const BLOCK: usize = 8;

// Match a block plus a four-pixel surround to disambiguate flat interiors.
// A sparse RGB SAD search followed by integer refinement is computed once
// per pair and reused for every target sample in this interval.
fn estimate_row_band(
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    y_start: usize,
    y_end: usize,
    vectors: &mut Vec<Motion>,
) -> Result<(), VideoError> {
    let row_stride = w * 3;
    for y in (y_start..y_end).step_by(BLOCK) {
        check_cancelled()?;
        let y0 = y.saturating_sub(4);
        let y1 = (y + 12).min(h);
        let y_steps = (y1 - y0).div_ceil(2);
        for x in (0..w).step_by(BLOCK) {
            let x0 = x.saturating_sub(4);
            let x1 = (x + 12).min(w);
            let x_steps = (x1 - x0).div_ceil(2);
            let samples = (x_steps * y_steps * 3) as u32;
            let span_bytes = (x_steps - 1) * 6 + 3;
            let cost = |dx: i32, dy: i32, limit: u32| -> u32 {
                if x0 as i32 + dx < 0
                    || y0 as i32 + dy < 0
                    || x1 as i32 + dx > w as i32
                    || y1 as i32 + dy > h as i32
                {
                    return u32::MAX;
                }
                let qx = (x0 as i32 + dx) as usize * 3;
                let px = x0 * 3;
                let mut sum = 0u32;
                for j in (y0..y1).step_by(2) {
                    let p_base = j * row_stride + px;
                    let q_base = (j as i32 + dy) as usize * row_stride + qx;
                    let ra = &a[p_base..p_base + span_bytes];
                    let rb = &b[q_base..q_base + span_bytes];
                    let mut off = 0usize;
                    while off < span_bytes {
                        sum += u32::from(ra[off].abs_diff(rb[off]))
                            + u32::from(ra[off + 1].abs_diff(rb[off + 1]))
                            + u32::from(ra[off + 2].abs_diff(rb[off + 2]));
                        off += 6;
                    }
                    if sum > limit {
                        break;
                    }
                }
                sum
            };
            let still = cost(0, 0, u32::MAX);
            if still <= samples * 2 {
                continue;
            }
            let mut best = (still, 0, 0, 0);
            for (radius, step) in [(12, 4), (2, 2), (1, 1)] {
                let (_, _, cx, cy) = best;
                for dy in (cy - radius..=cy + radius).step_by(step) {
                    for dx in (cx - radius..=cx + radius).step_by(step) {
                        if dx == cx && dy == cy {
                            continue;
                        }
                        best = best.min((cost(dx, dy, best.0), dx * dx + dy * dy, dx, dy));
                    }
                }
            }
            if best.0 * 2 < still && best.0 < samples * 16 {
                vectors.push(Motion {
                    x,
                    y,
                    dx: best.2,
                    dy: best.3,
                });
            }
        }
    }
    Ok(())
}

fn estimate(
    left: &VideoFrame,
    right: &VideoFrame,
    vectors: &mut Vec<Motion>,
) -> Result<(), VideoError> {
    vectors.clear();
    let (a, b) = (&left.data, &right.data);
    let (w, h) = (left.format.width as usize, left.format.height as usize);
    let change: u64 = a
        .iter()
        .zip(b)
        .step_by(7)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    if change > 64 * a.len().div_ceil(7) as u64 || a == b {
        return Ok(());
    }
    let block_rows = h.div_ceil(BLOCK);
    let workers = if block_rows >= 48 {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 8)
            .min(block_rows / 16)
    } else {
        1
    };
    if workers <= 1 {
        return estimate_row_band(a, b, w, h, 0, h, vectors);
    }
    let rows_per_worker = block_rows.div_ceil(workers);
    let mut bands: Vec<Result<Vec<Motion>, VideoError>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for idx in 0..workers {
            let y_start = (idx * rows_per_worker * BLOCK).min(h);
            let y_end = ((idx + 1) * rows_per_worker * BLOCK).min(h);
            if y_start >= y_end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                estimate_row_band(a, b, w, h, y_start, y_end, &mut local)?;
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(VideoError::FrameContract(
                        "Motion estimation worker panicked".into(),
                    ))
                })
            })
            .collect()
    });
    for band in bands.drain(..) {
        vectors.extend(band?);
    }
    Ok(())
}

fn render(
    left: &VideoFrame,
    right: &VideoFrame,
    vectors: &[Motion],
    phase: f64,
    out: &mut [u8],
) -> Result<(), VideoError> {
    // Uncertain matches, disocclusions and scene changes retain the nearest
    // endpoint instead of dissolving unrelated textures.
    out.copy_from_slice(if phase <= 0.5 {
        &left.data
    } else {
        &right.data
    });
    let (w, h) = (left.format.width as usize, left.format.height as usize);
    for (i, &Motion { x, y, dx, dy }) in vectors.iter().enumerate() {
        if i.is_multiple_of(1024) {
            check_cancelled()?;
        }
        let tx = (x as i32 + (dx as f64 * phase).round() as i32) as usize;
        let ty = (y as i32 + (dy as f64 * phase).round() as i32) as usize;
        let len = BLOCK.min(w - x) * 3;
        for row in 0..BLOCK.min(h - y) {
            let p = ((y + row) * w + x) * 3;
            let q = ((ty + row) * w + tx) * 3;
            out[q..q + len].copy_from_slice(&left.data[p..p + len]);
        }
    }
    Ok(())
}

impl Interpolator {
    fn fail() -> VideoError {
        VideoError::VerificationFailed(
            "Interpolated video count, duration or presentation grid mismatch".into(),
        )
    }

    pub(super) fn check_header(&self, video: &super::VideoStreamInfo) -> Result<(), VideoError> {
        let g = self.grid;
        let _ = self
            .first_pts
            .ok_or_else(|| timing("Missing source start"))?;
        if self.index != g.count
            || video.duration_ticks.is_some_and(|d| {
                (video.time_base.ticks_to_secs(d) - g.count as f64 / g.rate.as_f64()).abs() > 0.002
            })
        {
            return Err(Self::fail());
        }
        Ok(())
    }

    pub(super) fn check_pts(
        &self,
        video: &super::VideoStreamInfo,
        n: u64,
        pts: i64,
    ) -> Result<f64, VideoError> {
        let g = self.grid;
        let first = self
            .first_pts
            .ok_or_else(|| timing("Missing source start"))?;
        let origin = if self.edited { 0 } else { first };
        let expected = g.timestamp(origin, n)?.pts_secs.ok_or_else(Self::fail)?;
        let diff = (video.time_base.ticks_to_secs(pts) - expected).abs();
        if diff > 0.002 || n >= g.count {
            return Err(Self::fail());
        }
        Ok(diff)
    }

    pub(super) fn check_end(
        &self,
        video: &super::VideoStreamInfo,
        n: u64,
        last_duration: Option<i64>,
    ) -> Result<(), VideoError> {
        let g = self.grid;
        if video.duration_ticks.is_none()
            && last_duration.is_none_or(|d| {
                (video.time_base.ticks_to_secs(d) - 1.0 / g.rate.as_f64()).abs() > 0.002
            })
        {
            return Err(Self::fail());
        }
        if n != g.count {
            return Err(Self::fail());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::FrameRateEnhancement::{Double, Target};
    use super::*;
    use crate::video::FrameFormat;

    fn timing_info(rate: Rational, frames: i64) -> SourceTimingInfo {
        SourceTimingInfo {
            source_time_base: Rational {
                num: rate.den,
                den: rate.num,
            },
            source_r_frame_rate: rate,
            source_avg_frame_rate: rate,
            effective_frame_rate: rate,
            frame_rate_mode: FrameRateMode::Constant,
            reliable_total_frames: Some(frames as u64),
            estimated_total_frames: None,
            source_start_time_secs: None,
            source_duration_secs: None,
            first_packet_pts: Some(0),
            video_duration_ticks: Some(frames),
        }
    }

    #[test]
    fn long_interpolation_keeps_input_and_output_budgets_separate() {
        let limits = VideoLimits::default();
        let mode = FrameRateEnhancement::RifeTarget(Rational { num: 120, den: 1 });
        for count in [500_000, 500_001, 864_000, 864_001] {
            let mut src = timing_info(Rational::parse("30").unwrap(), (count + 3) / 4);
            src.source_time_base = Rational { num: 1, den: 120 };
            src.video_duration_ticks = Some(count);
            let grid = Grid::new(mode, &src, &limits);
            if count > 864_000 {
                assert!(grid.is_err());
            } else {
                let g = grid.unwrap();
                assert_eq!(g.count, count as u64);
                assert_eq!(
                    g.timestamp(0, g.count - 1).unwrap().pts,
                    Some((count - 1) * g.step)
                );
            }
        }
        assert_eq!(limits.max_frames, 500_000);
    }

    #[test]
    fn slow_motion_uses_exact_source_clock_and_separate_output_bounds() {
        use super::FrameRateEnhancement::RifeSlow;
        use crate::video::VideoEdit;
        let limits = VideoLimits::default();
        let rate = Rational::new(30000, 1001).unwrap();
        let source = timing_info(rate, 120);
        let edit = VideoEdit {
            start_ms: 1001,
            end_ms: Some(2002),
            slow: 8,
        };
        let clip = edit.timing(&source, &limits).unwrap();
        assert_eq!(clip.reliable_total_frames, Some(30));
        assert_eq!(clip.video_duration_ticks, Some(30));
        let partial = VideoEdit {
            end_ms: Some(1101),
            ..edit
        }
        .timing(&source, &limits)
        .unwrap();
        assert_eq!(partial.source_time_base, Rational::new(1, 30000).unwrap());
        assert_eq!(partial.video_duration_ticks, Some(3000));
        assert_eq!(partial.reliable_total_frames, Some(3));
        assert_eq!(
            edit.source_bytes(400, Some(4.004), clip.source_duration_secs),
            100
        );
        assert_eq!(VideoEdit::playback_rate(rate), rate);
        let large = Rational::new(120000, 1001).unwrap();
        let playback = VideoEdit::playback_rate(large);
        assert!(playback.num <= 65535 && playback.den <= 65535);
        assert!((playback.as_f64() - large.as_f64()).abs() < 0.001);
        let grid = Grid::new(RifeSlow { factor: 8, rate }, &clip, &limits).unwrap();
        assert_eq!(grid.count, 240);
        assert_eq!(grid.rate, rate);
        let exact = timing_info(Rational::new(30, 1).unwrap(), 27000);
        let mode = RifeSlow {
            factor: 8,
            rate: Rational::new(120, 1).unwrap(),
        };
        assert_eq!(Grid::new(mode, &exact, &limits).unwrap().count, 864000);
        let too_long = timing_info(exact.effective_frame_rate, 27001);
        assert!(Grid::new(mode, &too_long, &limits).is_err());
        assert!(
            Grid::new(
                RifeSlow {
                    factor: 8,
                    rate: Rational::new(121, 1).unwrap()
                },
                &clip,
                &limits
            )
            .is_err()
        );
        assert!(Grid::new(RifeSlow { factor: 3, rate }, &clip, &limits).is_err());
        for bad in [
            VideoEdit { slow: 0, ..edit },
            VideoEdit { slow: 3, ..edit },
            VideoEdit {
                start_ms: 2002,
                ..edit
            },
            VideoEdit {
                end_ms: Some(4005),
                ..edit
            },
            VideoEdit {
                start_ms: u64::MAX,
                ..edit
            },
        ] {
            assert!(bad.timing(&source, &limits).is_err());
        }
    }

    #[test]
    fn fractional_grid_never_accumulates_rounding_error() {
        let limits = VideoLimits::default();
        for (source, expected) in [("24", "48"), ("30", "60"), ("30000/1001", "60000/1001")] {
            let info = timing_info(Rational::parse(source).unwrap(), 100_000);
            let g = Grid::new(Double, &info, &limits).unwrap();
            assert_eq!(g.count, 200_000);
            assert_eq!(g.rate, Rational::parse(expected).unwrap());
            let last = g.timestamp(3, 199_998).unwrap();
            assert_eq!(
                Rational::rescale_q_exact(last.pts.unwrap(), g.tb, info.source_time_base),
                Some(100_002)
            );
        }
    }

    #[test]
    fn rejects_ambiguous_rates_unknown_backends_and_excess_work() {
        let mut info = timing_info(Rational::parse("30").unwrap(), 10);
        let limits = VideoLimits::default();
        for rate in [0, 24, 30, 121] {
            assert!(Grid::new(Target(Rational { num: rate, den: 1 }), &info, &limits).is_err());
        }
        assert!(FrameRateEnhancement::parse("gpu-unknown:2x").is_err());
        info.frame_rate_mode = FrameRateMode::Variable;
        assert!(Grid::new(Double, &info, &limits).is_err());
        let target = Target(Rational { num: 120, den: 1 });
        assert_eq!(Grid::new(target, &info, &limits).unwrap().count, 40);
        assert!(matches!(
            Grid::new(
                target,
                &info,
                &VideoLimits {
                    max_frames: 39,
                    ..limits
                }
            ),
            Err(VideoError::LimitExceeded(_))
        ));
    }

    fn square(x: usize) -> Vec<u8> {
        let mut data = vec![0; 96 * 64 * 3];
        for y in 24..40 {
            let start = (y * 96 + x) * 3;
            data[start..start + 48].fill(255);
        }
        data
    }

    #[test]
    fn motion_static_cut_and_terminal_hold_are_distinct() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let info = timing_info(Rational::parse("24").unwrap(), 4);
        let mut engine = Interpolator::new(
            Grid::new(Double, &info, &VideoLimits::default()).unwrap(),
            false,
        );
        let white = vec![255; 96 * 64 * 3];
        let mut samples = Vec::new();
        let mut emit = |f: &VideoFrame| {
            samples.push(f.data.clone());
            Ok(())
        };
        for (i, data) in [square(16), square(24), square(24), white.clone()]
            .into_iter()
            .enumerate()
        {
            let timestamp = FrameTimestamp::from_pts(
                i as u64,
                Some(i as i64 + 1),
                info.source_time_base,
                Some(1),
            );
            engine
                .push(
                    Some(VideoFrame {
                        format: FrameFormat::rgb24(96, 64),
                        timestamp,
                        data,
                    }),
                    &mut emit,
                )
                .unwrap();
        }
        engine.push(None, &mut emit).unwrap();
        assert_eq!(samples.len(), 8);
        assert_eq!(samples[0], square(16));
        assert_eq!(samples[1], square(20));
        assert!(samples[2..6].iter().all(|s| s == &square(24)));
        assert_eq!(samples[6], white);
        assert_eq!(samples[7], white);
    }

    #[test]
    fn parallel_motion_estimate_matches_sequential_exactly() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let (w, h) = (512usize, 448usize); // 56 block rows >= 48 parallel threshold
        let mut left_data = vec![20u8; w * h * 3];
        let mut right_data = vec![20u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let bg = ((x * 3 + y * 5) & 0x3f) as u8;
                left_data[i] = bg;
                left_data[i + 1] = bg.wrapping_add(17);
                left_data[i + 2] = bg.wrapping_add(31);
                right_data[i] = bg;
                right_data[i + 1] = bg.wrapping_add(17);
                right_data[i + 2] = bg.wrapping_add(31);
            }
        }
        // Moving high-contrast block shifted by (+8, +4) across multiple worker bands.
        for by in [64usize, 224usize, 352usize] {
            for dy in 0..32 {
                for dx in 0..32 {
                    let li = ((by + dy) * w + (120 + dx)) * 3;
                    let ri = ((by + 4 + dy) * w + (128 + dx)) * 3;
                    left_data[li..li + 3].copy_from_slice(&[240, 200, 40]);
                    right_data[ri..ri + 3].copy_from_slice(&[240, 200, 40]);
                }
            }
        }
        let fmt = FrameFormat::rgb24(w as u32, h as u32);
        let ts = FrameTimestamp::from_pts(0, Some(0), Rational { num: 1, den: 30 }, Some(1));
        let left = VideoFrame::new(fmt, ts, left_data).unwrap();
        let right = VideoFrame::new(fmt, ts, right_data).unwrap();
        let mut par = Vec::new();
        estimate(&left, &right, &mut par).unwrap();
        let mut seq = Vec::new();
        estimate_row_band(&left.data, &right.data, w, h, 0, h, &mut seq).unwrap();
        assert!(!seq.is_empty());
        assert_eq!(par.len(), seq.len());
        for (p, s) in par.iter().zip(&seq) {
            assert_eq!((p.x, p.y, p.dx, p.dy), (s.x, s.y, s.dx, s.dy));
        }
    }
}
