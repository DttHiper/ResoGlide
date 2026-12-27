//! Audio stream capability inspection, container/codec compatibility matrix,
//! predictable multi-stream planning and metadata/disposition preservation (M4.3).
//!
//! Policy guarantees:
//! - Preserves original audio streams without re-encoding (`copy`) whenever the
//!   stream codec is natively compatible and timing is unchanged.
//! - Selects an explicitly supported, non-experimental audio encoder only when
//!   stream copying is incompatible with the target container or editing requires filters.
//! - Never silently discards audio streams or silently reduces audio quality.
//! - Preserves language, title, channel count/layout, sample rate (when
//!   encoder-compatible) and stream disposition flags.
//! - Reports unsupported audio configurations with actionable diagnostics.

use crate::video::{
    Container, VideoEdit, VideoError, VideoMetadata, probe::AudioStreamInfo,
    runtime::CodecCapabilities,
};
use std::ffi::OsString;

/// Stream disposition flags preserved across copy and transcode paths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioDisposition {
    pub default: bool,
    pub forced: bool,
    pub comment: bool,
    pub original: bool,
    pub dub: bool,
    pub hearing_impaired: bool,
    pub visual_impaired: bool,
}

impl AudioDisposition {
    /// Formats disposition flags for FFmpeg `-disposition:a:<idx>`.
    /// Emits `"0"` when no flags are set so secondary tracks are not
    /// inadvertently marked default by container muxers.
    pub fn ffmpeg_arg(&self) -> String {
        let mut flags = Vec::new();
        if self.default {
            flags.push("default");
        }
        if self.forced {
            flags.push("forced");
        }
        if self.comment {
            flags.push("comment");
        }
        if self.original {
            flags.push("original");
        }
        if self.dub {
            flags.push("dub");
        }
        if self.hearing_impaired {
            flags.push("hearing_impaired");
        }
        if self.visual_impaired {
            flags.push("visual_impaired");
        }
        if flags.is_empty() {
            "0".to_string()
        } else {
            flags.join("+")
        }
    }
}

/// Policy controlling how source audio streams are handled during output muxing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioCodecPolicy {
    /// Stream-copy compatible audio codecs without re-encoding; transcode with
    /// an explicitly supported high-quality profile only when copy is
    /// incompatible with the selected output container.
    #[default]
    PreserveOrTranscode,
    /// Require lossless stream copy for every audio stream; fail explicitly if
    /// any stream is incompatible with the selected output container.
    CopyOnly,
}

/// Planned action for one source audio stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioAction {
    /// Lossless packet-level stream copy (`-c:a:<n> copy`).
    Copy { codec_name: String },
    /// Explicit container-compatible transcode when stream copy is unsupported.
    Transcode {
        encoder: String,
        target_codec: String,
        target_bitrate: Option<u64>,
        target_sample_rate: Option<u32>,
        channels: Option<u32>,
        channel_layout: Option<String>,
        lossless: bool,
        reason: String,
    },
}

impl AudioAction {
    pub fn is_copy(&self) -> bool {
        matches!(self, Self::Copy { .. })
    }

    pub fn expected_output_codec(&self) -> &str {
        match self {
            Self::Copy { codec_name } => codec_name.as_str(),
            Self::Transcode { target_codec, .. } => target_codec.as_str(),
        }
    }
}

/// Planned mapping and preservation details for a single audio stream.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioStreamPlan {
    pub source_stream_index: usize,
    pub source_audio_index: usize,
    pub output_audio_index: usize,
    pub source_codec: String,
    pub source_channels: Option<u32>,
    pub source_channel_layout: Option<String>,
    pub source_sample_rate: Option<u32>,
    pub source_bit_rate: Option<u64>,
    pub source_start_time_secs: Option<f64>,
    pub source_duration_secs: Option<f64>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub disposition: AudioDisposition,
    pub action: AudioAction,
}

/// Complete, ordered audio preservation plan for an output container.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioMuxPlan {
    pub subtitles: Vec<super::Subtitle>,
    pub container: Container,
    pub streams: Vec<AudioStreamPlan>,
    window: Option<TrackWindow>,
}

/// Absolute source times. Edited video frames are rebased to zero.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TrackWindow {
    start: f64,
    end: f64,
    slow: u8,
    seek: Option<f64>,
}

impl TrackWindow {
    /// Offset and length in output seconds. Keep a silent track if no samples
    /// overlap the selection, preserving stream order, language and disposition.
    fn audio_span(self, stream: &AudioStreamPlan) -> (f64, f64) {
        let first = stream.source_start_time_secs.unwrap_or(self.start);
        let from = self.start.max(first);
        let to = stream
            .source_duration_secs
            .map_or(self.end, |len| self.end.min(first + len));
        let factor = f64::from(self.slow);
        if to - from < 1. / f64::from(stream.source_sample_rate.unwrap_or(48000)) {
            (0., (self.end - self.start) * factor)
        } else {
            ((from - self.start) * factor, (to - from) * factor)
        }
    }

    fn audio_filter(self, stream: &AudioStreamPlan) -> String {
        let (offset, duration) = self.audio_span(stream);
        let base = self.start + offset / f64::from(self.slow);
        let mut filter = format!(
            "atrim=start={:.6}:end={:.6},asetpts=PTS-({base:.6})/TB,aresample=async=1:first_pts=0",
            self.start, self.end
        );
        if self.slow > 1 {
            // Keep the overlap search stable across digital silence, below
            // the 32-bit PCM noise floor. Prime each atempo stage by about a
            // third of its analysis window to limit transient timing drift.
            let rate = stream.source_sample_rate.unwrap_or(48_000).min(384_000);
            let preroll = (rate / 24).next_power_of_two() / 3;
            filter.push_str(",adenorm=level=-220");
            for _ in 0..self.slow.ilog2() {
                filter.push_str(&format!(",adelay={preroll}S:all=1,atempo=0.5"));
            }
        }
        // Bound the tail even for short clips and accumulated atempo window
        // rounding. Rebuild PTS from the final sample count because cascaded
        // delays can leave the first timestamp unknown.
        filter.push_str(&format!(
            ",apad=whole_dur={duration:.6},asetpts=round((N/SR+{offset:.6})/TB),atrim=duration={duration:.6}"
        ));
        filter
    }
}

impl AudioMuxPlan {
    pub fn silent(container: Container) -> Self {
        Self {
            container,
            streams: Vec::new(),
            subtitles: Vec::new(),
            window: None,
        }
    }

    pub fn with_subtitles(mut self, meta: &super::VideoMetadata) -> Self {
        self.subtitles = meta
            .subtitles
            .iter()
            .filter(|sub| sub.compatible(self.container))
            .cloned()
            .collect();
        self
    }
    pub fn needs_source(&self) -> bool {
        !self.is_silent() || !self.subtitles.is_empty()
    }
    pub fn is_silent(&self) -> bool {
        self.streams.is_empty()
    }

    pub fn all_copied(&self) -> bool {
        !self.streams.is_empty() && self.streams.iter().all(|s| s.action.is_copy())
    }

    pub fn any_transcoded(&self) -> bool {
        self.streams.iter().any(|s| !s.action.is_copy())
    }

    pub(super) fn edited(&self) -> bool {
        self.window.is_some()
    }

    pub(super) fn input_seek(&self) -> Option<f64> {
        // A subtitle may start before the seek point and overlap the cut.
        self.window.filter(|_| self.subtitles.is_empty())?.seek
    }

    pub(super) fn expected_timing(&self, stream: &AudioStreamPlan) -> (Option<f64>, Option<f64>) {
        if let Some(window) = self.window {
            let (offset, duration) = window.audio_span(stream);
            (Some(offset), Some(duration))
        } else {
            (stream.source_start_time_secs, stream.source_duration_secs)
        }
    }

    pub(super) fn caption_filter(&self) -> Option<String> {
        self.window
            .map(|w| super::subtitle::clip_filter(w.start, w.end, w.slow))
    }

    /// Appends structured, shell-free FFmpeg mapping, codec, metadata and
    /// disposition arguments for every planned audio stream sourced from
    /// `audio_input_index` (typically `1`, after video `pipe:0` at `0`).
    pub fn append_ffmpeg_args(&self, audio_input_index: usize, args: &mut Vec<OsString>) {
        if self.streams.is_empty() {
            args.push(OsString::from("-an"));
            return;
        }

        for plan in &self.streams {
            let out_idx = plan.output_audio_index;
            args.push(OsString::from("-map"));
            args.push(OsString::from(format!(
                "{audio_input_index}:{}",
                plan.source_stream_index
            )));

            match &plan.action {
                AudioAction::Copy { .. } => {
                    args.push(OsString::from(format!("-c:a:{out_idx}")));
                    args.push(OsString::from("copy"));
                }
                AudioAction::Transcode {
                    encoder,
                    target_bitrate,
                    target_sample_rate,
                    channels,
                    ..
                } => {
                    args.push(OsString::from(format!("-c:a:{out_idx}")));
                    args.push(OsString::from(encoder));
                    if let Some(bitrate) = target_bitrate {
                        args.push(OsString::from(format!("-b:a:{out_idx}")));
                        args.push(OsString::from(bitrate.to_string()));
                    }
                    if let Some(rate) = target_sample_rate {
                        args.push(OsString::from(format!("-ar:a:{out_idx}")));
                        args.push(OsString::from(rate.to_string()));
                    }
                    if let Some(ch) = channels {
                        args.push(OsString::from(format!("-ac:a:{out_idx}")));
                        args.push(OsString::from(ch.to_string()));
                    }
                }
            }

            if let Some(window) = self.window {
                args.extend([
                    format!("-filter:a:{out_idx}").into(),
                    window.audio_filter(plan).into(),
                ]);
            }

            // Copy stream-level metadata and reinforce explicit language/title
            // and disposition flags predictably per track.
            args.push(OsString::from(format!("-map_metadata:s:a:{out_idx}")));
            args.push(OsString::from(format!(
                "{audio_input_index}:s:a:{}",
                plan.source_audio_index
            )));

            if let Some(lang) = plan
                .language
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                args.push(OsString::from(format!("-metadata:s:a:{out_idx}")));
                args.push(OsString::from(format!("language={lang}")));
            }
            if let Some(title) = plan
                .title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                args.push(OsString::from(format!("-metadata:s:a:{out_idx}")));
                args.push(OsString::from(format!("title={title}")));
            }

            args.push(OsString::from(format!("-disposition:a:{out_idx}")));
            args.push(OsString::from(plan.disposition.ffmpeg_arg()));
        }
    }
}

/// Returns whether `codec_name` (from `ffprobe`) can be stream-copied directly
/// into `container` according to container specifications and verified FFmpeg
/// 6.x–9.x muxer compatibility.
pub fn is_audio_codec_copy_compatible(container: Container, codec_name: &str) -> bool {
    let codec = codec_name.trim().to_ascii_lowercase();
    match container {
        Container::Mp4 => matches!(
            codec.as_str(),
            "aac" | "mp3" | "ac3" | "eac3" | "opus" | "flac" | "alac" | "mp2"
        ),
        Container::Mov => matches!(
            codec.as_str(),
            "aac"
                | "alac"
                | "mp3"
                | "ac3"
                | "eac3"
                | "mp2"
                | "pcm_s16le"
                | "pcm_s16be"
                | "pcm_s24le"
                | "pcm_s24be"
                | "pcm_s32le"
                | "pcm_s32be"
                | "pcm_f32le"
                | "pcm_f32be"
                | "pcm_u8"
        ),
        Container::Mkv => false,
        Container::Webm => matches!(codec.as_str(), "opus" | "vorbis"),
    }
}

/// Returns whether `codec_name` is a lossless audio codec so transcode fallback
/// can preserve lossless fidelity when the target container allows it.
pub fn is_lossless_audio_codec(codec_name: &str) -> bool {
    let codec = codec_name.trim().to_ascii_lowercase();
    codec.starts_with("pcm_")
        || matches!(
            codec.as_str(),
            "flac" | "alac" | "wavpack" | "truehd" | "mlp" | "tta" | "ape"
        )
}

/// Plans audio stream preservation or explicit container-compatible transcoding
/// for every audio stream in source order. Fails explicitly rather than
/// dropping tracks, invoking experimental encoders or silently degrading audio.
pub fn plan_audio_mux(
    audio_streams: &[AudioStreamInfo],
    container: Container,
    capabilities: &CodecCapabilities,
    policy: AudioCodecPolicy,
) -> Result<AudioMuxPlan, VideoError> {
    if audio_streams.is_empty() {
        return Ok(AudioMuxPlan::silent(container));
    }

    if !capabilities.supports_muxer(container) {
        return Err(VideoError::UnsupportedOutputFormat(format!(
            "Installed FFmpeg does not support the {} ({}) muxer",
            container.label(),
            container.muxer_name()
        )));
    }

    let mut planned = Vec::with_capacity(audio_streams.len());

    for (out_idx, stream) in audio_streams.iter().enumerate() {
        let codec = stream.codec_name.trim().to_ascii_lowercase();
        if codec.is_empty() || codec == "unknown" {
            return Err(VideoError::UnsupportedAudio(format!(
                "Audio stream #{} has an unknown or missing codec name and cannot be preserved safely",
                stream.index
            )));
        }
        if stream.channels == Some(0) {
            return Err(VideoError::UnsupportedAudio(format!(
                "Audio stream #{} ('{codec}') reports 0 channels",
                stream.index
            )));
        }
        if stream.sample_rate == Some(0) {
            return Err(VideoError::UnsupportedAudio(format!(
                "Audio stream #{} ('{codec}') reports 0 Hz sample rate",
                stream.index
            )));
        }

        let action = if is_audio_codec_copy_compatible(container, &codec) {
            AudioAction::Copy {
                codec_name: codec.clone(),
            }
        } else {
            if policy == AudioCodecPolicy::CopyOnly {
                return Err(VideoError::UnsupportedAudio(format!(
                    "Audio stream #{} codec '{codec}' cannot be stream-copied into {} container under CopyOnly policy",
                    stream.index,
                    container.label()
                )));
            }
            if !capabilities.can_decode_audio(&codec) {
                return Err(VideoError::UnsupportedAudio(format!(
                    "Audio stream #{} codec '{codec}' is incompatible with {} stream copy and installed FFmpeg lacks a decoder to transcode it",
                    stream.index,
                    container.label()
                )));
            }
            select_transcode_action(stream, &codec, container, capabilities)?
        };

        planned.push(AudioStreamPlan {
            source_stream_index: stream.index,
            source_audio_index: stream.audio_index,
            output_audio_index: out_idx,
            source_codec: codec,
            source_channels: stream.channels,
            source_channel_layout: stream.channel_layout.clone(),
            source_sample_rate: stream.sample_rate,
            source_bit_rate: stream.bit_rate,
            source_start_time_secs: stream.start_time_secs,
            source_duration_secs: stream.duration_secs,
            language: stream.language.clone(),
            title: stream.title.clone(),
            disposition: stream.disposition,
            action,
        });
    }

    Ok(AudioMuxPlan {
        container,
        streams: planned,
        subtitles: Vec::new(),
        window: None,
    })
}

/// Plan compatible subtitle streams and all audio on the selected video
/// timeline. `selected_seconds` is the duration before slow motion.
pub fn plan_edited_audio_mux(
    meta: &VideoMetadata,
    container: Container,
    capabilities: &CodecCapabilities,
    policy: AudioCodecPolicy,
    edit: VideoEdit,
    selected_seconds: Option<f64>,
) -> Result<AudioMuxPlan, VideoError> {
    let mut plan =
        plan_audio_mux(&meta.audio_streams, container, capabilities, policy)?.with_subtitles(meta);
    if !edit.is_active() || !plan.needs_source() {
        return Ok(plan);
    }
    if policy == AudioCodecPolicy::CopyOnly && !plan.is_silent() {
        return Err(VideoError::UnsupportedAudio(
            "Trimming or slowing video requires audio transcoding. Turn off copy-only audio."
                .into(),
        ));
    }
    let start = meta.primary_video.start_time_secs.unwrap_or(0.) + edit.start_ms as f64 / 1000.;
    let duration = selected_seconds.unwrap_or_default();
    if !matches!(edit.slow, 1 | 2 | 4 | 8)
        || !start.is_finite()
        || !duration.is_finite()
        || duration <= 0.
        || duration * f64::from(edit.slow) > super::MAX_VIDEO_SECONDS as f64
    {
        return Err(VideoError::InvalidTiming(
            "Invalid edited track timeline".into(),
        ));
    }
    plan.window = Some(TrackWindow {
        start,
        end: start + duration,
        slow: edit.slow,
        // Include decoder preroll and leave the exact boundary to atrim.
        seek: (edit.start_ms > 1000 && start > 1.).then_some(start - 1.),
    });
    for (stream, source) in plan.streams.iter_mut().zip(&meta.audio_streams) {
        if !stream.action.is_copy() {
            continue;
        }
        if !capabilities.can_decode_audio(&stream.source_codec) {
            return Err(VideoError::UnsupportedAudio(format!(
                "FFmpeg cannot decode audio stream #{} ({}) for editing",
                source.index, stream.source_codec
            )));
        }
        stream.action =
            select_transcode_action(source, &stream.source_codec, container, capabilities)?;
        if let AudioAction::Transcode {
            reason, encoder, ..
        } = &mut stream.action
        {
            *reason = format!("Editing audio timing requires re-encoding with {encoder}");
        }
    }
    Ok(plan)
}

fn select_transcode_action(
    stream: &AudioStreamInfo,
    source_codec: &str,
    container: Container,
    capabilities: &CodecCapabilities,
) -> Result<AudioAction, VideoError> {
    let channels = stream.channels.unwrap_or(2);
    let lossless_src = is_lossless_audio_codec(source_codec);

    match container {
        Container::Mkv => Err(VideoError::UnsupportedOutputFormat(
            "MKV is supported only as input".into(),
        )),
        Container::Webm => {
            if channels > 8 {
                return Err(VideoError::UnsupportedAudio(format!(
                    "Audio stream #{} ('{source_codec}', {channels} channels) exceeds the 8-channel limit for WebM Opus/Vorbis encoding",
                    stream.index
                )));
            }
            if capabilities.can_encode_audio_stable("libopus") {
                let target_sr = opus_target_sample_rate(stream.sample_rate);
                let target_br = opus_target_bitrate(channels, stream.bit_rate, lossless_src);
                let sr_note = match (stream.sample_rate, target_sr) {
                    (Some(src), Some(dst)) if src != dst => {
                        format!(" (resampled {src} Hz -> {dst} Hz per Opus RFC 6716)")
                    }
                    _ => String::new(),
                };
                return Ok(AudioAction::Transcode {
                    encoder: "libopus".to_string(),
                    target_codec: "opus".to_string(),
                    target_bitrate: Some(target_br),
                    target_sample_rate: target_sr,
                    channels: stream.channels,
                    channel_layout: stream.channel_layout.clone(),
                    lossless: false,
                    reason: format!(
                        "Codec '{source_codec}' is not valid in WebM; transcoding to Opus via libopus at {} kbps{sr_note}",
                        target_br / 1000
                    ),
                });
            }
            if capabilities.can_encode_audio_stable("libvorbis") {
                let target_sr = stream
                    .sample_rate
                    .filter(|&r| (8_000..=192_000).contains(&r));
                let target_br =
                    lossy_bitrate_floor(channels, stream.bit_rate, lossless_src, 500_000);
                return Ok(AudioAction::Transcode {
                    encoder: "libvorbis".to_string(),
                    target_codec: "vorbis".to_string(),
                    target_bitrate: Some(target_br),
                    target_sample_rate: target_sr,
                    channels: stream.channels,
                    channel_layout: stream.channel_layout.clone(),
                    lossless: false,
                    reason: format!(
                        "Codec '{source_codec}' is not valid in WebM; transcoding to Vorbis via libvorbis at {} kbps",
                        target_br / 1000
                    ),
                });
            }
            Err(VideoError::UnsupportedAudio(format!(
                "Audio stream #{} codec '{source_codec}' cannot be copied into WebM and no stable WebM audio encoder (libopus or libvorbis) is installed in FFmpeg",
                stream.index
            )))
        }
        Container::Mp4 => {
            if channels > 8 {
                return Err(VideoError::UnsupportedAudio(format!(
                    "Audio stream #{} ('{source_codec}', {channels} channels) exceeds the 8-channel limit for MP4 audio encoding",
                    stream.index
                )));
            }
            if lossless_src {
                if capabilities.can_encode_audio_stable("flac") {
                    return Ok(AudioAction::Transcode {
                        encoder: "flac".to_string(),
                        target_codec: "flac".to_string(),
                        target_bitrate: None,
                        target_sample_rate: stream.sample_rate,
                        channels: stream.channels,
                        channel_layout: stream.channel_layout.clone(),
                        lossless: true,
                        reason: format!(
                            "Lossless codec '{source_codec}' is not valid in MP4; transcoding losslessly to FLAC"
                        ),
                    });
                }
                if capabilities.can_encode_audio_stable("alac") {
                    return Ok(AudioAction::Transcode {
                        encoder: "alac".to_string(),
                        target_codec: "alac".to_string(),
                        target_bitrate: None,
                        target_sample_rate: stream.sample_rate,
                        channels: stream.channels,
                        channel_layout: stream.channel_layout.clone(),
                        lossless: true,
                        reason: format!(
                            "Lossless codec '{source_codec}' is not valid in MP4; transcoding losslessly to ALAC"
                        ),
                    });
                }
            }
            select_aac_transcode(stream, source_codec, container, capabilities, lossless_src)
        }
        Container::Mov => {
            if lossless_src {
                if channels <= 8 && capabilities.can_encode_audio_stable("alac") {
                    return Ok(AudioAction::Transcode {
                        encoder: "alac".to_string(),
                        target_codec: "alac".to_string(),
                        target_bitrate: None,
                        target_sample_rate: stream.sample_rate,
                        channels: stream.channels,
                        channel_layout: stream.channel_layout.clone(),
                        lossless: true,
                        reason: format!(
                            "Lossless codec '{source_codec}' cannot be copied into MOV; transcoding losslessly to ALAC"
                        ),
                    });
                }
                if capabilities.can_encode_audio_stable("pcm_s24le") {
                    return Ok(AudioAction::Transcode {
                        encoder: "pcm_s24le".to_string(),
                        target_codec: "pcm_s24le".to_string(),
                        target_bitrate: None,
                        target_sample_rate: stream.sample_rate,
                        channels: stream.channels,
                        channel_layout: stream.channel_layout.clone(),
                        lossless: true,
                        reason: format!(
                            "Lossless codec '{source_codec}' cannot be copied into MOV; transcoding losslessly to 24-bit PCM"
                        ),
                    });
                }
                if capabilities.can_encode_audio_stable("pcm_s16le") {
                    return Ok(AudioAction::Transcode {
                        encoder: "pcm_s16le".to_string(),
                        target_codec: "pcm_s16le".to_string(),
                        target_bitrate: None,
                        target_sample_rate: stream.sample_rate,
                        channels: stream.channels,
                        channel_layout: stream.channel_layout.clone(),
                        lossless: true,
                        reason: format!(
                            "Lossless codec '{source_codec}' cannot be copied into MOV; transcoding losslessly to 16-bit PCM"
                        ),
                    });
                }
            }
            if channels > 8 {
                return Err(VideoError::UnsupportedAudio(format!(
                    "Audio stream #{} ('{source_codec}', {channels} channels) exceeds the 8-channel limit for MOV AAC encoding",
                    stream.index
                )));
            }
            select_aac_transcode(stream, source_codec, container, capabilities, lossless_src)
        }
    }
}

fn select_aac_transcode(
    stream: &AudioStreamInfo,
    source_codec: &str,
    container: Container,
    capabilities: &CodecCapabilities,
    lossless_src: bool,
) -> Result<AudioAction, VideoError> {
    let encoder = if capabilities.can_encode_audio_stable("aac") {
        "aac"
    } else if capabilities.can_encode_audio_stable("libfdk_aac") {
        "libfdk_aac"
    } else {
        return Err(VideoError::UnsupportedAudio(format!(
            "Audio stream #{} codec '{source_codec}' cannot be copied into {} and no stable AAC encoder is installed in FFmpeg",
            stream.index,
            container.label()
        )));
    };

    let channels = stream.channels.unwrap_or(2);
    let target_sr = aac_target_sample_rate(stream.sample_rate);
    let target_br = lossy_bitrate_floor(channels, stream.bit_rate, lossless_src, 512_000);
    Ok(AudioAction::Transcode {
        encoder: encoder.to_string(),
        target_codec: "aac".to_string(),
        target_bitrate: Some(target_br),
        target_sample_rate: target_sr,
        channels: stream.channels,
        channel_layout: stream.channel_layout.clone(),
        lossless: false,
        reason: format!(
            "Codec '{source_codec}' cannot be stream-copied into {}; transcoding to AAC via {encoder} at {} kbps",
            container.label(),
            target_br / 1000
        ),
    })
}

fn opus_target_sample_rate(source_rate: Option<u32>) -> Option<u32> {
    match source_rate {
        Some(r @ (8_000 | 12_000 | 16_000 | 24_000 | 48_000)) => Some(r),
        Some(_) => Some(48_000),
        None => None,
    }
}

fn aac_target_sample_rate(source_rate: Option<u32>) -> Option<u32> {
    match source_rate {
        Some(r) if (7_350..=96_000).contains(&r) => Some(r),
        Some(_) => Some(48_000),
        None => None,
    }
}

fn opus_target_bitrate(channels: u32, source_bitrate: Option<u64>, lossless_src: bool) -> u64 {
    let floor = if lossless_src {
        match channels {
            1 => 128_000,
            2 => 256_000,
            3..=5 => 384_000,
            6 => 448_000,
            _ => 510_000,
        }
    } else {
        match channels {
            1 => 96_000,
            2 => 192_000,
            3..=4 => 256_000,
            5..=6 => 384_000,
            _ => 448_000,
        }
    };
    source_bitrate.unwrap_or(0).max(floor).min(510_000)
}

fn lossy_bitrate_floor(
    channels: u32,
    source_bitrate: Option<u64>,
    lossless_src: bool,
    max_bitrate: u64,
) -> u64 {
    let floor = if lossless_src {
        match channels {
            1 => 192_000,
            2 => 256_000,
            3..=5 => 384_000,
            _ => max_bitrate,
        }
    } else {
        match channels {
            1 => 128_000,
            2 => 192_000,
            3..=4 => 320_000,
            5..=6 => 384_000,
            _ => max_bitrate,
        }
    };
    source_bitrate.unwrap_or(0).max(floor).min(max_bitrate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::Rational;

    fn full_caps() -> CodecCapabilities {
        let mut caps = CodecCapabilities::default();
        for m in ["mp4", "mov", "webm", "matroska", "nut"] {
            caps.muxers.insert(m.into());
            caps.demuxers.insert(m.into());
        }
        for d in [
            "aac",
            "opus",
            "libopus",
            "vorbis",
            "flac",
            "alac",
            "mp3",
            "pcm_s16le",
            "ac3",
        ] {
            caps.audio_decoders.insert(d.into());
        }
        for e in [
            "aac",
            "libopus",
            "opus",
            "vorbis",
            "flac",
            "alac",
            "pcm_s16le",
            "pcm_s24le",
        ] {
            caps.audio_encoders.insert(e.into());
        }
        // Mark built-in opus and vorbis as experimental just like real FFmpeg.
        caps.experimental_audio_encoders.insert("opus".into());
        caps.experimental_audio_encoders.insert("vorbis".into());
        caps
    }

    #[allow(clippy::too_many_arguments)]
    fn audio_stream(
        index: usize,
        audio_index: usize,
        codec: &str,
        channels: u32,
        sample_rate: u32,
        bit_rate: Option<u64>,
        lang: Option<&str>,
        default: bool,
    ) -> AudioStreamInfo {
        AudioStreamInfo {
            index,
            audio_index,
            codec_name: codec.to_string(),
            profile: None,
            sample_fmt: None,
            channels: Some(channels),
            channel_layout: Some(if channels == 1 { "mono" } else { "stereo" }.into()),
            sample_rate: Some(sample_rate),
            bit_rate,
            time_base: Rational::new(1, u64::from(sample_rate)),
            start_pts: Some(0),
            start_time_secs: Some(0.0),
            duration_secs: Some(1.0),
            language: lang.map(str::to_string),
            title: None,
            is_default: default,
            disposition: AudioDisposition {
                default,
                ..AudioDisposition::default()
            },
        }
    }

    #[test]
    fn prefers_copy_when_compatible_and_transcodes_cleanly_when_incompatible() {
        let caps = full_caps();
        let aac = audio_stream(1, 0, "aac", 2, 48_000, Some(128_000), Some("eng"), true);
        let opus = audio_stream(2, 1, "opus", 2, 48_000, Some(160_000), Some("tur"), false);

        // MP4 copies both AAC and Opus.
        let mp4_plan = plan_audio_mux(
            &[aac.clone(), opus.clone()],
            Container::Mp4,
            &caps,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        assert!(mp4_plan.all_copied());
        assert_eq!(mp4_plan.streams.len(), 2);

        // MOV copies AAC, transcodes Opus -> AAC (since FFmpeg MOV muxer rejects Opus).
        let mov_plan = plan_audio_mux(
            &[aac.clone(), opus.clone()],
            Container::Mov,
            &caps,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        assert!(mov_plan.streams[0].action.is_copy());
        assert!(!mov_plan.streams[1].action.is_copy());
        assert_eq!(mov_plan.streams[1].action.expected_output_codec(), "aac");

        // WebM transcodes AAC -> libopus and copies Opus.
        let webm_plan = plan_audio_mux(
            &[aac.clone(), opus.clone()],
            Container::Webm,
            &caps,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        assert!(!webm_plan.streams[0].action.is_copy());
        assert_eq!(webm_plan.streams[0].action.expected_output_codec(), "opus");
        assert!(webm_plan.streams[1].action.is_copy());

        // CopyOnly rejects AAC -> WebM explicitly instead of transcoding or dropping.
        assert!(matches!(
            plan_audio_mux(&[aac], Container::Webm, &caps, AudioCodecPolicy::CopyOnly),
            Err(VideoError::UnsupportedAudio(_))
        ));
    }

    #[test]
    fn preserves_lossless_audio_quality_and_rejects_experimental_or_missing_encoders() {
        let caps = full_caps();
        let pcm = audio_stream(1, 0, "pcm_s16le", 2, 48_000, None, Some("eng"), true);
        let flac = audio_stream(1, 0, "flac", 2, 48_000, None, Some("eng"), true);

        // PCM into MP4 -> lossless FLAC (never silently degraded to lossy AAC).
        let mp4_pcm = plan_audio_mux(
            &[pcm],
            Container::Mp4,
            &caps,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        match &mp4_pcm.streams[0].action {
            AudioAction::Transcode {
                encoder, lossless, ..
            } => {
                assert_eq!(encoder, "flac");
                assert!(*lossless);
            }
            other => panic!("Expected lossless FLAC transcode, got {other:?}"),
        }

        // FLAC into MOV -> lossless ALAC (FFmpeg MOV rejects FLAC).
        let mov_flac = plan_audio_mux(
            &[flac],
            Container::Mov,
            &caps,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        match &mov_flac.streams[0].action {
            AudioAction::Transcode {
                encoder, lossless, ..
            } => {
                assert_eq!(encoder, "alac");
                assert!(*lossless);
            }
            other => panic!("Expected lossless ALAC transcode, got {other:?}"),
        }

        // Removing libopus must NOT fall back to experimental built-in opus encoder.
        let mut no_libopus = full_caps();
        no_libopus.audio_encoders.remove("libopus");
        let aac = audio_stream(1, 0, "aac", 2, 44_100, Some(128_000), None, true);
        assert!(matches!(
            plan_audio_mux(
                &[aac],
                Container::Webm,
                &no_libopus,
                AudioCodecPolicy::PreserveOrTranscode
            ),
            Err(VideoError::UnsupportedAudio(_))
        ));

        // >8 channels rejected clearly for WebM.
        let ten_ch = audio_stream(1, 0, "aac", 10, 48_000, Some(512_000), None, true);
        assert!(matches!(
            plan_audio_mux(
                &[ten_ch],
                Container::Webm,
                &caps,
                AudioCodecPolicy::PreserveOrTranscode
            ),
            Err(VideoError::UnsupportedAudio(_))
        ));
    }

    #[test]
    fn ffmpeg_args_preserve_order_metadata_and_dispositions() {
        let caps = full_caps();
        let a0 = audio_stream(1, 0, "aac", 2, 48_000, Some(192_000), Some("eng"), true);
        let mut a1 = audio_stream(2, 1, "aac", 1, 44_100, Some(96_000), Some("tur"), false);
        a1.title = Some("Commentary".into());
        a1.disposition.comment = true;

        let plan = plan_audio_mux(
            &[a0, a1],
            Container::Mp4,
            &caps,
            AudioCodecPolicy::PreserveOrTranscode,
        )
        .unwrap();
        let mut args = Vec::new();
        plan.append_ffmpeg_args(1, &mut args);
        let text: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(text.windows(2).any(|w| w == ["-map", "1:1"]));
        assert!(text.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(text.windows(2).any(|w| w == ["-c:a:0", "copy"]));
        assert!(text.windows(2).any(|w| w == ["-c:a:1", "copy"]));
        assert!(
            text.windows(2)
                .any(|w| w == ["-metadata:s:a:0", "language=eng"])
        );
        assert!(
            text.windows(2)
                .any(|w| w == ["-metadata:s:a:1", "language=tur"])
        );
        assert!(
            text.windows(2)
                .any(|w| w == ["-metadata:s:a:1", "title=Commentary"])
        );
        assert!(
            text.windows(2)
                .any(|w| w == ["-disposition:a:0", "default"])
        );
        assert!(
            text.windows(2)
                .any(|w| w == ["-disposition:a:1", "comment"])
        );
    }
}
