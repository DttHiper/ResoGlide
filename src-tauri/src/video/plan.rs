use super::*;

// Keep absent/default values out of the serialized plan. The video queue
// checksum covers the serialized bytes, including field order.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Timeline {
    #[serde(default, skip_serializing_if = "is_zero")]
    start_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    end_ms: Option<u64>,
    #[serde(default = "normal", skip_serializing_if = "is_normal")]
    slow: u8,
}
fn is_zero(value: &u64) -> bool {
    *value == 0
}
fn normal() -> u8 {
    1
}
fn is_normal(value: &u8) -> bool {
    *value == normal()
}

impl From<VideoEdit> for Timeline {
    fn from(edit: VideoEdit) -> Self {
        Self {
            start_ms: edit.start_ms,
            end_ms: edit.end_ms,
            slow: edit.slow,
        }
    }
}
impl From<Timeline> for VideoEdit {
    fn from(t: Timeline) -> Self {
        Self {
            start_ms: t.start_ms,
            end_ms: t.end_ms,
            slow: t.slow,
        }
    }
}

pub(super) struct Schedule {
    pub timing: SourceTimingInfo,
    pub edit: VideoEdit,
    pub mode: Option<FrameRateEnhancement>,
    pub frames: Option<u64>,
}
#[derive(Serialize)]
pub struct Checkpoint {
    pub(super) info: Info,
    pub(super) plan: Plan,
    pub(super) settings: Settings,
}
pub(super) fn saved_settings(m: &VideoJobManifest) -> Settings {
    let preference = m.execution.processor_preference;
    Settings {
        model: m.model.model_id.clone(),
        scale: m.enhancement.scale,
        width: m.enhancement.target_width,
        height: m.enhancement.target_height,
        denoise: m.enhancement.denoise as u8,
        auto: preference != resoglide_core::provider::Preference::Cpu,
        processor: Some(preference.as_str().into()),
        format: m.output.container.extension().into(),
        ..Default::default()
    }
}
impl Plan {
    pub(super) fn from_saved(m: &VideoJobManifest, source_rate: Rational) -> Reply<Self> {
        use FrameRateEnhancement::*;
        let target = match m.output.interpolation {
            None => None,
            Some(RifeDouble) => Some(0),
            Some(RifeSlow { rate, .. }) if rate == VideoEdit::playback_rate(source_rate) => None,
            Some(RifeSlow { rate, .. } | RifeTarget(rate))
                if rate.den == 1 && (1..=120).contains(&rate.num) =>
            {
                Some(rate.num as u32)
            }
            _ => return Err("video_job:".into()),
        };
        Ok(Self {
            spatial: m.model.model_id != "deterministic",
            software: m.output.accel_mode == MediaAccelMode::CpuOnly,
            copy: m.audio.policy == AudioCodecPolicy::CopyOnly,
            resume: None,
            target,
            timeline: m.output.edit.into(),
        })
    }
    fn mode(&self, rate: Rational, cadence: &str) -> Reply<Option<FrameRateEnhancement>> {
        let edit = VideoEdit::from(self.timeline);
        if edit.is_active() && self.copy {
            return Err("video_edit_audio:".into());
        }
        if edit.slow == 1 {
            if !self.spatial && self.target.is_none() && !edit.is_active() {
                return Err("video_range:".into());
            }
            return interpolation(self.target, rate.as_f64(), cadence);
        }
        let rate = match self.target {
            None => VideoEdit::playback_rate(rate),
            Some(n @ 1..=120) => Rational {
                num: n.into(),
                den: 1,
            },
            _ => return Err("video_slow:".into()),
        };
        if !matches!(edit.slow, 2 | 4 | 8) || rate.as_f64() > 120.0 {
            return Err("video_slow:".into());
        }
        Ok(Some(FrameRateEnhancement::RifeSlow {
            factor: edit.slow,
            rate,
        }))
    }
    pub(super) fn schedule(&self, clip: &mut Clip, format: &str) -> Reply<Schedule> {
        let edit = VideoEdit::from(self.timeline);
        let mode = self.mode(clip.timing.effective_frame_rate, clip.details.mode)?;
        let limits = VideoLimits::default();
        if (mode.is_some() || edit.is_active()) && clip.timing.video_duration_ticks.is_none() {
            measure_duration(&clip.runtime, &clip.meta, &mut clip.timing, &limits).map_err(err)?;
        }
        let timing = edit
            .timing(&clip.timing, &limits)
            .map_err(|e| format!("video_range:{e}"))?;
        let frames =
            planned_frames(&timing, mode, &limits).map_err(|e| format!("video_slow:{e}"))?;
        let container = Container::OUTPUTS
            .into_iter()
            .find(|c| c.extension() == format)
            .ok_or("video_format:")?;
        if !clip
            .details
            .formats
            .iter()
            .any(|f| f.ext == format && (!self.copy || f.copy))
        {
            return Err("video_format:".into());
        }
        if edit.is_active() {
            plan_edited_audio_mux(
                &clip.meta,
                container,
                &clip.runtime.capabilities,
                AudioCodecPolicy::PreserveOrTranscode,
                edit,
                timing.source_duration_secs,
            )
            .map_err(|e| format!("video_edit_audio:{e}"))?;
        }
        Ok(Schedule {
            timing,
            edit,
            mode,
            frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_queue_checksum_and_edit_roundtrip() {
        let old = r#"{"spatial":true,"software":false,"target":null,"copy":false,"resume":null}"#;
        let mut plan: Plan = serde_json::from_str(old).unwrap();
        assert_eq!(serde_json::to_string(&plan).unwrap(), old);
        assert!(!VideoEdit::from(plan.timeline).is_active());
        plan.timeline = Timeline {
            start_ms: 124,
            end_ms: Some(890),
            slow: 8,
        };
        let data = serde_json::to_value(&plan).unwrap();
        assert_eq!(data["startMs"], 124);
        assert_eq!(data["endMs"], 890);
        assert_eq!(data["slow"], 8);
        let reload: Plan = serde_json::from_value(data).unwrap();
        assert_eq!(reload.timeline, plan.timeline);
    }
    #[test]
    fn trim_has_no_model_and_slow_motion_preserves_fractional_rate() {
        let mut plan: Plan = serde_json::from_str(r#"{"spatial":false,"copy":false}"#).unwrap();
        let rate = Rational {
            num: 30000,
            den: 1001,
        };
        assert!(plan.mode(rate, "CFR").is_err());
        plan.timeline.start_ms = 500;
        assert_eq!(plan.mode(rate, "CFR").unwrap(), None);
        plan.timeline.slow = 4;
        assert_eq!(
            plan.mode(rate, "VFR").unwrap(),
            Some(FrameRateEnhancement::RifeSlow { factor: 4, rate })
        );
        plan.copy = true;
        assert!(plan.mode(rate, "CFR").is_err());
        plan.copy = false;
        plan.timeline.slow = 3;
        assert!(plan.mode(rate, "CFR").is_err());
    }
}
