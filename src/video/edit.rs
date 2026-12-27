//! Source-relative, half-open edits. The decoder trims before inference.
//! Checkpoints stay at the original cadence. Only assembly slows playback.
use super::{
    FrameRateEnhancement, FrameRateMode, MAX_VIDEO_SECONDS, Rational, SourceTimingInfo, VideoError,
    VideoLimits,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoEdit {
    pub start_ms: u64,
    pub end_ms: Option<u64>,
    /// One for normal playback or 2, 4, 8 for RIFE slow motion.
    pub slow: u8,
}

impl Default for VideoEdit {
    fn default() -> Self {
        Self {
            start_ms: 0,
            end_ms: None,
            slow: 1,
        }
    }
}

fn invalid() -> VideoError {
    VideoError::InvalidTiming(
        "Choose a nonempty range within the video and a supported playback speed".into(),
    )
}

impl VideoEdit {
    pub fn is_active(self) -> bool {
        self != Self::default()
    }

    pub fn is_trimmed(self) -> bool {
        self.start_ms != 0 || self.end_ms.is_some()
    }

    pub(super) fn validate(self) -> Result<(), VideoError> {
        if !matches!(self.slow, 1 | 2 | 4 | 8)
            || self.start_ms >= MAX_VIDEO_SECONDS * 1000
            || self
                .end_ms
                .is_some_and(|e| e <= self.start_ms || e > MAX_VIDEO_SECONDS * 1000)
        {
            return Err(invalid());
        }
        Ok(())
    }

    pub(super) fn check_mode(self, mode: Option<FrameRateEnhancement>) -> Result<(), VideoError> {
        self.validate()?;
        match mode {
            Some(FrameRateEnhancement::RifeSlow { factor, .. })
                if factor > 1 && self.slow == factor =>
            {
                Ok(())
            }
            Some(FrameRateEnhancement::RifeSlow { .. }) => Err(invalid()),
            _ if self.slow == 1 => Ok(()),
            _ => Err(invalid()),
        }
    }

    /// Keep standard fractional rates exact. VFR averages can contain large
    /// timestamp denominators. Choose a nearby rational within encoder limits.
    pub fn playback_rate(source: Rational) -> Rational {
        if !source.is_valid() {
            return source;
        }
        let rate = source.reduce();
        if rate.num <= 65535 && rate.den <= 65535 {
            return rate;
        }
        let den = ((65535.0 / rate.as_f64()).floor() as u64).clamp(1, 65535);
        let num = (rate.as_f64() * den as f64).round() as u64;
        Rational { num, den }.reduce()
    }

    /// Preserve each source tick, refining coarse clocks (e.g. 1/4 s) so
    /// edit points can be expressed in milliseconds before slowing playback.
    pub(super) fn bounds(self, tb: Rational) -> Result<(Rational, i64, Option<i64>), VideoError> {
        if !self.is_active() {
            return Ok((tb, 0, None));
        }
        self.validate()?;
        if !tb.is_valid() || tb.num > i32::MAX as u64 || tb.den > i32::MAX as u64 {
            return Err(invalid());
        }
        let mut tb = tb.reduce();
        let between_ticks = |ms: u64| !(ms * tb.den).is_multiple_of(1000 * tb.num);
        if tb.num * 1000 > tb.den
            && (between_ticks(self.start_ms) || self.end_ms.is_some_and(between_ticks))
        {
            // Use the common clock when possible. For unusual denominators
            // keep a multiple of the source clock within the MPEG-4 limit.
            let factor = (1000 / super::gcd_u64(1000, tb.den)).min((65535 / tb.den).max(1));
            tb = Rational {
                num: 1,
                den: tb.den * factor,
            };
        }
        // Round both bounds up so the last frame belongs to the next interval.
        let tick = |ms: u64| (ms * tb.den).div_ceil(1000 * tb.num) as i64;
        Ok((tb, tick(self.start_ms), self.end_ms.map(tick)))
    }

    /// Return only the selected source interval, before interpolation. A
    /// caller must measure an unknown stream duration before applying an edit.
    pub fn timing(
        self,
        source: &SourceTimingInfo,
        limits: &VideoLimits,
    ) -> Result<SourceTimingInfo, VideoError> {
        if !self.is_active() {
            return Ok(source.clone());
        }
        let (tb, start, end) = self.bounds(source.source_time_base)?;
        let full = source
            .video_duration_ticks
            .and_then(|d| Rational::rescale_q_exact(d, source.source_time_base, tb))
            .filter(|d| *d > 0)
            .ok_or_else(invalid)?;
        let max_ms = (full as u128 * u128::from(tb.num) * 1000).div_ceil(u128::from(tb.den));
        if self.end_ms.is_some_and(|e| u128::from(e) > max_ms) {
            return Err(invalid());
        }
        let stop = end.unwrap_or(full).min(full);
        if stop <= start {
            return Err(invalid());
        }
        let selected = stop - start;
        let duration = tb.ticks_to_secs(selected);
        if duration * f64::from(self.slow) > limits.max_duration_secs.min(MAX_VIDEO_SECONDS as f64)
        {
            return Err(VideoError::LimitExceeded(
                "Edited video exceeds output duration limit".into(),
            ));
        }
        let mut timing = source.clone();
        timing.source_time_base = tb;
        timing.source_duration_secs = Some(duration);
        timing.video_duration_ticks = Some(selected);
        timing.first_packet_pts = Some(0);
        timing.source_start_time_secs = Some(0.0);
        let rate = source.effective_frame_rate;
        if !rate.is_valid() {
            return Err(invalid());
        }
        if start != 0 || stop != full {
            let scale = u128::from(tb.num) * u128::from(rate.num);
            let unit = u128::from(tb.den) * u128::from(rate.den);
            let frames = |ticks: i64| {
                let n = scale
                    .checked_mul(ticks as u128)
                    .ok_or_else(invalid)?
                    .div_ceil(unit);
                u64::try_from(n).map_err(|_| invalid())
            };
            let count = frames(stop)? - frames(start)?;
            // Rounded time bases and VFR clips must not claim exact input counts.
            let exact = source.frame_rate_mode == FrameRateMode::Constant
                && unit.is_multiple_of(scale)
                && source.reliable_total_frames == Some(frames(full)?);
            if exact && count == 0 {
                return Err(invalid());
            }
            timing.reliable_total_frames = exact.then_some(count);
            timing.estimated_total_frames = Some(count.max(1));
        }
        Ok(timing)
    }

    /// Use the selected share of the original bitrate estimate. File
    /// identity and checkpoint validation still use the complete source.
    pub fn source_bytes(
        self,
        bytes: u64,
        full_secs: Option<f64>,
        selected_secs: Option<f64>,
    ) -> u64 {
        if self.is_trimmed()
            && let (Some(full), Some(part)) = (full_secs, selected_secs)
            && full.is_finite()
            && part > 0.0
            && part < full
        {
            return (bytes as f64 * part / full).ceil() as u64;
        }
        bytes
    }
}
