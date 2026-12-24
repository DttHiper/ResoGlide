//! Video input validation, container signature verification, metadata probing
//! and packet timestamp extraction via `ffprobe`.

use crate::video::{
    AudioDisposition, Container, FrameFormat, FrameTimestamp, Rational, UnsupportedReason,
    VideoError, VideoLimits, check_cancelled,
    process::{run_bounded, safe_input_arg},
    runtime::{CodecCapabilities, FfmpegRuntime},
};
use serde_json::Value;
use std::{
    ffi::OsString,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

const SIGNATURE_HEADER_BYTES: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorMetadata {
    pub color_space: Option<String>,
    pub color_transfer: Option<String>,
    pub color_primaries: Option<String>,
    pub color_range: Option<String>,
    pub is_hdr: bool,
    pub hdr_reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldOrder {
    Progressive,
    InterlacedTopFirst,
    InterlacedBottomFirst,
    InterlacedCoded,
    Unknown,
}

impl FieldOrder {
    pub const fn is_interlaced(self) -> bool {
        matches!(
            self,
            Self::InterlacedTopFirst | Self::InterlacedBottomFirst | Self::InterlacedCoded
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameRateMode {
    Constant,
    Variable,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoStreamInfo {
    pub index: usize,
    pub codec_name: String,
    pub profile: Option<String>,
    pub coded_width: u32,
    pub coded_height: u32,
    pub display_width: u32,
    pub display_height: u32,
    pub rotation_degrees: i32,
    pub pixel_format: String,
    pub bit_depth: u8,
    pub has_alpha: bool,
    pub time_base: Rational,
    pub r_frame_rate: Rational,
    pub avg_frame_rate: Rational,
    pub frame_rate_mode: FrameRateMode,
    pub exact_frame_count: Option<u64>,
    pub estimated_frame_count: Option<u64>,
    pub duration_secs: Option<f64>,
    pub duration_ticks: Option<i64>,
    pub start_pts: Option<i64>,
    pub start_time_secs: Option<f64>,
    pub field_order: FieldOrder,
    pub color: ColorMetadata,
    pub is_default: bool,
    pub is_attached_pic: bool,
}

impl VideoStreamInfo {
    /// Returns the `Rgb24` display-oriented frame contract produced by FFmpeg's
    /// auto-rotated streaming decoder.
    pub const fn decoded_frame_format(&self) -> FrameFormat {
        FrameFormat::rgb24(self.display_width, self.display_height)
    }

    /// Best-available rational frame rate for baseline encoding cadence.
    pub fn effective_frame_rate(&self) -> Option<Rational> {
        if !self.avg_frame_rate.is_zero() {
            Some(self.avg_frame_rate)
        } else if !self.r_frame_rate.is_zero() {
            Some(self.r_frame_rate)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioStreamInfo {
    pub index: usize,
    /// Zero-based audio-relative stream ordinal (`a:0`, `a:1`, ...).
    pub audio_index: usize,
    pub codec_name: String,
    pub profile: Option<String>,
    pub sample_fmt: Option<String>,
    pub channels: Option<u32>,
    pub channel_layout: Option<String>,
    pub sample_rate: Option<u32>,
    pub bit_rate: Option<u64>,
    pub time_base: Option<Rational>,
    pub start_pts: Option<i64>,
    pub start_time_secs: Option<f64>,
    pub duration_secs: Option<f64>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub is_default: bool,
    pub disposition: AudioDisposition,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Subtitle {
    pub index: usize,
    pub codec: String,
    pub language: Option<String>,
    pub default: bool,
    pub forced: bool,
}

impl Subtitle {
    pub fn compatible(&self, container: Container) -> bool {
        matches!(
            (container, self.codec.as_str()),
            (Container::Mp4 | Container::Mov, "mov_text") | (Container::Webm, "webvtt")
        )
    }
    pub fn sidecar(&self) -> Option<(&'static str, &'static str)> {
        match self.codec.as_str() {
            "mov_text" => Some(("mp4", "mp4")),
            "subrip" | "ass" | "ssa" | "webvtt" | "hdmv_pgs_subtitle" | "dvd_subtitle"
            | "dvb_subtitle" => Some(("mks", "matroska")),
            _ => None,
        }
    }
    pub fn disposition(&self) -> &'static str {
        match (self.default, self.forced) {
            (true, true) => "default+forced",
            (true, false) => "default",
            (false, true) => "forced",
            _ => "0",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoMetadata {
    pub path: PathBuf,
    pub file_size: u64,
    pub container: Container,
    pub format_name: String,
    pub major_brand: Option<String>,
    pub start_time_secs: Option<f64>,
    pub duration_secs: Option<f64>,
    pub primary_video: VideoStreamInfo,
    pub all_video_streams: Vec<VideoStreamInfo>,
    pub audio_streams: Vec<AudioStreamInfo>,
    pub subtitles: Vec<Subtitle>,
}

/// Container-level packet timing extracted without decoding frames, sorted in
/// presentation order (handling B-frame decode/display reordering) and strictly
/// bounded so long videos do not accumulate unbounded timestamp arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct PacketTiming {
    pub time_base: Rational,
    pub timestamps: Vec<FrameTimestamp>,
    pub frame_rate_mode: FrameRateMode,
    pub total_packets_seen: u64,
    pub truncated: bool,
    pub has_missing_pts: bool,
    pub has_non_monotonic_pts: bool,
    pub first_pts: Option<i64>,
    pub last_pts: Option<i64>,
    pub last_duration_ticks: Option<i64>,
    pub min_delta_ticks: Option<i64>,
    pub max_delta_ticks: Option<i64>,
}

/// Inspects initial container magic bytes before invoking `ffprobe` so non-video
/// or truncated files fail fast without spawning a subprocess.
pub fn detect_container_signature(header: &[u8], path: &Path) -> Result<Container, VideoError> {
    if header.len() < 12 {
        return Err(VideoError::InvalidInput(format!(
            "File is too short ({} bytes) to be a valid MP4, MOV, WebM or MKV container",
            header.len()
        )));
    }

    // Check the EBML DocType element, not a codec tag or title in the payload.
    if header.starts_with(b"\x1a\x45\xdf\xa3") {
        if contains_subslice(header, b"\x42\x82\x88matroska") {
            return Ok(Container::Mkv);
        }
        if contains_subslice(header, b"\x42\x82\x84webm") {
            return Ok(Container::Webm);
        }
        return Err(VideoError::InvalidInput(
            "Expected a WebM or Matroska EBML DocType".into(),
        ));
    }

    // ISO Base Media File Format (MP4 / QuickTime MOV): [size:4][type:4][brand:4]
    let box_type = &header[4..8];
    if box_type == b"ftyp" {
        let brand = &header[8..12];
        if brand == b"qt  " {
            return Ok(Container::Mov);
        }
        let known_mp4_brands: &[&[u8; 4]] = &[
            b"isom", b"iso2", b"iso3", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1",
            b"M4V ", b"M4VH", b"M4VP", b"dash", b"msdh", b"msix", b"mp71", b"av01",
        ];
        if known_mp4_brands.iter().any(|b| *b == brand) {
            return Ok(Container::Mp4);
        }
        if let Some(ext) = path
            .extension()
            .and_then(|e| e.to_str())
            .and_then(Container::from_extension)
            && matches!(ext, Container::Mp4 | Container::Mov)
        {
            return Ok(ext);
        }
        return Err(VideoError::UnsupportedContainer(format!(
            "Unrecognized ISO BMFF major brand '{}'",
            String::from_utf8_lossy(brand)
        )));
    }

    // Legacy QuickTime MOV files may start with moov/mdat/wide/free/skip/pnot.
    let legacy_mov_boxes: &[&[u8; 4]] = &[b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"];
    if legacy_mov_boxes.iter().any(|b| *b == box_type) {
        let box_size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if box_size == 1 || box_size >= 8 {
            return Ok(Container::Mov);
        }
    }

    Err(VideoError::UnsupportedContainer(
        "Unrecognized file signature; expected MP4, MOV, WebM or MKV video".into(),
    ))
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Validates path existence, regular-file type, byte size cap and container
/// magic signature prior to invoking `ffprobe`.
pub fn validate_input_file(
    path: &Path,
    limits: &VideoLimits,
) -> Result<(Container, u64), VideoError> {
    check_cancelled()?;
    let meta = std::fs::metadata(path)
        .map_err(|e| VideoError::InvalidInput(format!("{}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(VideoError::InvalidInput(format!(
            "Expected a regular video file: {}",
            path.display()
        )));
    }
    let file_size = meta.len();
    if file_size == 0 {
        return Err(VideoError::InvalidInput(format!(
            "Video file is empty: {}",
            path.display()
        )));
    }
    if file_size > limits.max_input_bytes {
        return Err(VideoError::LimitExceeded(format!(
            "Video file ({file_size} bytes) exceeds limit ({} bytes)",
            limits.max_input_bytes
        )));
    }

    let mut file = File::open(path)?;
    let mut header = vec![0u8; SIGNATURE_HEADER_BYTES.min(file_size as usize)];
    let n = file.read(&mut header)?;
    header.truncate(n);
    let container = detect_container_signature(&header, path)?;
    Ok((container, file_size))
}

/// Probes video metadata using a trusted `ffprobe` executable, validates the
/// container/streams against `limits` and actual installed decoder capabilities,
/// and rejects unsupported HDR/bit-depth/interlacing/color-space cases.
pub fn inspect_video(
    runtime: &FfmpegRuntime,
    path: &Path,
    limits: &VideoLimits,
) -> Result<VideoMetadata, VideoError> {
    let (detected_container, file_size) = validate_input_file(path, limits)?;

    if !runtime.capabilities.supports_demuxer(detected_container) {
        return Err(VideoError::UnsupportedContainer(format!(
            "Installed FFmpeg lacks demuxer support for {}",
            detected_container.label()
        )));
    }

    let args = [
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-hide_banner"),
        OsString::from("-protocol_whitelist"),
        OsString::from("file"),
        OsString::from("-show_format"),
        OsString::from("-show_streams"),
        OsString::from("-of"),
        OsString::from("json"),
        OsString::from("-i"),
        safe_input_arg(path),
    ];

    let out = run_bounded(
        &runtime.ffprobe_path,
        &args,
        "metadata probe",
        limits.probe_timeout,
        limits.max_probe_output_bytes,
        limits.max_stderr_bytes,
    )?;

    if out.stdout_truncated {
        return Err(VideoError::LimitExceeded(format!(
            "ffprobe metadata output exceeded {} bytes",
            limits.max_probe_output_bytes
        )));
    }
    if !out.success {
        return Err(VideoError::ProcessFailed {
            program: "ffprobe".to_string(),
            status: out.status_code,
            stderr: out.stderr_lossy(),
        });
    }

    let meta = parse_probe_json(path, file_size, detected_container, &out.stdout, limits)?;
    validate_decodable(&meta, Some(&runtime.capabilities), limits)?;
    Ok(meta)
}

/// Parses `ffprobe -show_format -show_streams -of json` output into structured
/// metadata (pure function, directly unit-testable without FFmpeg).
pub fn parse_probe_json(
    path: &Path,
    file_size: u64,
    detected_container: Container,
    json_bytes: &[u8],
    limits: &VideoLimits,
) -> Result<VideoMetadata, VideoError> {
    let root: Value = serde_json::from_slice(json_bytes)
        .map_err(|e| VideoError::InvalidInput(format!("Malformed ffprobe JSON: {e}")))?;

    let format_obj = root
        .get("format")
        .and_then(Value::as_object)
        .ok_or_else(|| VideoError::InvalidInput("ffprobe output missing format section".into()))?;
    let format_name = format_obj
        .get("format_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let major_brand = format_obj
        .get("tags")
        .and_then(|t| t.get("major_brand"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let container = reconcile_container(detected_container, &format_name, major_brand.as_deref())?;
    let format_start_time = parse_optional_f64(format_obj.get("start_time"));
    let format_duration = parse_optional_f64(format_obj.get("duration"));

    let streams = root
        .get("streams")
        .and_then(Value::as_array)
        .ok_or_else(|| VideoError::InvalidInput("ffprobe output missing streams section".into()))?;

    let mut video_streams = Vec::new();
    let mut audio_streams = Vec::new();
    let mut subtitles = Vec::new();

    for (pos, stream) in streams.iter().enumerate() {
        let Some(obj) = stream.as_object() else {
            continue;
        };
        let codec_type = obj.get("codec_type").and_then(Value::as_str).unwrap_or("");
        let index = obj
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(pos);
        let is_default = obj
            .get("disposition")
            .and_then(|d| d.get("default"))
            .and_then(Value::as_i64)
            == Some(1);

        match codec_type {
            "video" => {
                video_streams.push(parse_video_stream(obj, index, is_default, format_duration)?);
            }
            "subtitle" => subtitles.push(Subtitle {
                index,
                codec: obj
                    .get("codec_name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_ascii_lowercase(),
                language: obj
                    .get("tags")
                    .and_then(|t| t.get("language"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                default: is_default,
                forced: obj
                    .get("disposition")
                    .and_then(|d| d.get("forced"))
                    .and_then(Value::as_i64)
                    == Some(1),
            }),
            "audio" => {
                let audio_index = audio_streams.len();
                audio_streams.push(parse_audio_stream(obj, index, audio_index, is_default));
            }
            _ => {}
        }
    }

    let primary_video = select_primary_video(&video_streams)
        .cloned()
        .ok_or_else(|| VideoError::UnsupportedInput {
            reason: UnsupportedReason::NoVideoStream,
            detail: format!("No decodable video stream found in {}", path.display()),
        })?;

    let duration_secs = primary_video.duration_secs.or(format_duration);
    if let Some(d) = duration_secs
        && (!d.is_finite() || d < 0.0 || d > limits.max_duration_secs)
    {
        return Err(VideoError::LimitExceeded(format!(
            "Video duration ({d:.2}s) exceeds limit ({:.0}s)",
            limits.max_duration_secs
        )));
    }

    Ok(VideoMetadata {
        path: path.to_path_buf(),
        file_size,
        container,
        format_name,
        major_brand,
        start_time_secs: format_start_time,
        duration_secs,
        primary_video,
        all_video_streams: video_streams,
        audio_streams,
        subtitles,
    })
}

fn reconcile_container(
    detected: Container,
    format_name: &str,
    major_brand: Option<&str>,
) -> Result<Container, VideoError> {
    let lower = format_name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split(',').map(str::trim).collect();
    match detected {
        Container::Webm | Container::Mkv => {
            if tokens.contains(&"matroska")
                || (detected == Container::Webm && tokens.contains(&"webm"))
            {
                Ok(detected)
            } else {
                Err(VideoError::UnsupportedContainer(format!(
                    "Container mismatch: {detected} signature vs ffprobe format '{format_name}'"
                )))
            }
        }
        Container::Mp4 | Container::Mov => {
            if tokens.iter().any(|t| *t == "mov" || *t == "mp4") {
                if let Some(brand) = major_brand
                    && brand.trim().eq_ignore_ascii_case("qt")
                {
                    return Ok(Container::Mov);
                }
                Ok(detected)
            } else {
                Err(VideoError::UnsupportedContainer(format!(
                    "Container mismatch: {} signature vs ffprobe format '{format_name}'",
                    detected.label()
                )))
            }
        }
    }
}

fn select_primary_video(streams: &[VideoStreamInfo]) -> Option<&VideoStreamInfo> {
    let real_videos: Vec<&VideoStreamInfo> =
        streams.iter().filter(|s| !s.is_attached_pic).collect();
    real_videos
        .iter()
        .copied()
        .find(|s| s.is_default)
        .or_else(|| real_videos.into_iter().min_by_key(|s| s.index))
}

fn parse_video_stream(
    obj: &serde_json::Map<String, Value>,
    index: usize,
    is_default: bool,
    format_duration: Option<f64>,
) -> Result<VideoStreamInfo, VideoError> {
    let codec_name = obj
        .get("codec_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if codec_name.is_empty() {
        return Err(VideoError::InvalidInput(format!(
            "Video stream #{index} missing codec_name"
        )));
    }
    let profile = obj
        .get("profile")
        .and_then(Value::as_str)
        .map(str::to_string);
    let coded_width = obj
        .get("width")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let coded_height = obj
        .get("height")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let rotation_degrees = parse_rotation(obj);
    let (display_width, display_height) = if rotation_degrees == 90 || rotation_degrees == 270 {
        (coded_height, coded_width)
    } else {
        (coded_width, coded_height)
    };

    let pixel_format = obj
        .get("pix_fmt")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_ascii_lowercase();
    let bit_depth = infer_bit_depth(obj, &pixel_format);
    let has_alpha = pixel_format_has_alpha(&pixel_format);

    let time_base = obj
        .get("time_base")
        .and_then(Value::as_str)
        .and_then(Rational::parse)
        .unwrap_or(Rational { num: 1, den: 1000 });
    let r_frame_rate = obj
        .get("r_frame_rate")
        .and_then(Value::as_str)
        .and_then(Rational::parse)
        .unwrap_or(Rational { num: 0, den: 1 });
    let avg_frame_rate = obj
        .get("avg_frame_rate")
        .and_then(Value::as_str)
        .and_then(Rational::parse)
        .unwrap_or(Rational { num: 0, den: 1 });
    let frame_rate_mode = classify_frame_rate_mode(r_frame_rate, avg_frame_rate);

    let duration_secs = parse_optional_f64(obj.get("duration")).or(format_duration);
    let duration_ticks = parse_optional_i64(obj.get("duration_ts"));
    let start_pts = parse_optional_i64(obj.get("start_pts"));
    let start_time_secs = parse_optional_f64(obj.get("start_time"));
    let exact_frame_count = parse_optional_u64(obj.get("nb_frames"));
    let estimated_frame_count = exact_frame_count.or_else(|| {
        let d = duration_secs?;
        let fps = if !avg_frame_rate.is_zero() {
            avg_frame_rate.as_f64()
        } else if !r_frame_rate.is_zero() {
            r_frame_rate.as_f64()
        } else {
            return None;
        };
        if d > 0.0 && fps > 0.0 && (d * fps).is_finite() {
            Some((d * fps).round() as u64)
        } else {
            None
        }
    });

    let field_order = match obj
        .get("field_order")
        .and_then(Value::as_str)
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("progressive") => FieldOrder::Progressive,
        Some("tt") => FieldOrder::InterlacedTopFirst,
        Some("bb") => FieldOrder::InterlacedBottomFirst,
        Some("tb" | "bt") => FieldOrder::InterlacedCoded,
        _ => FieldOrder::Unknown,
    };

    let color = parse_color_metadata(obj, bit_depth);
    let is_attached_pic = obj
        .get("disposition")
        .and_then(|d| d.get("attached_pic"))
        .and_then(Value::as_i64)
        == Some(1);

    Ok(VideoStreamInfo {
        index,
        codec_name,
        profile,
        coded_width,
        coded_height,
        display_width,
        display_height,
        rotation_degrees,
        pixel_format,
        bit_depth,
        has_alpha,
        time_base,
        r_frame_rate,
        avg_frame_rate,
        frame_rate_mode,
        exact_frame_count,
        estimated_frame_count,
        duration_secs,
        duration_ticks,
        start_pts,
        start_time_secs,
        field_order,
        color,
        is_default,
        is_attached_pic,
    })
}

fn parse_audio_stream(
    obj: &serde_json::Map<String, Value>,
    index: usize,
    audio_index: usize,
    is_default: bool,
) -> AudioStreamInfo {
    let disp_flag = |key: &str| {
        obj.get("disposition")
            .and_then(|d| d.get(key))
            .and_then(Value::as_i64)
            == Some(1)
    };
    let disposition = AudioDisposition {
        default: is_default,
        forced: disp_flag("forced"),
        comment: disp_flag("comment"),
        original: disp_flag("original"),
        dub: disp_flag("dub"),
        hearing_impaired: disp_flag("hearing_impaired"),
        visual_impaired: disp_flag("visual_impaired"),
    };

    AudioStreamInfo {
        index,
        audio_index,
        codec_name: obj
            .get("codec_name")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_ascii_lowercase(),
        profile: obj
            .get("profile")
            .and_then(Value::as_str)
            .map(str::to_string),
        sample_fmt: obj
            .get("sample_fmt")
            .and_then(Value::as_str)
            .map(str::to_string),
        channels: obj
            .get("channels")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok()),
        channel_layout: obj
            .get("channel_layout")
            .and_then(Value::as_str)
            .map(str::to_string),
        sample_rate: parse_optional_u64(obj.get("sample_rate")).and_then(|v| u32::try_from(v).ok()),
        bit_rate: parse_optional_u64(obj.get("bit_rate")),
        time_base: obj
            .get("time_base")
            .and_then(Value::as_str)
            .and_then(Rational::parse),
        start_pts: parse_optional_i64(obj.get("start_pts")),
        start_time_secs: parse_optional_f64(obj.get("start_time")),
        duration_secs: parse_optional_f64(obj.get("duration")),
        language: obj
            .get("tags")
            .and_then(|t| t.get("language"))
            .and_then(Value::as_str)
            .map(str::to_string),
        title: obj
            .get("tags")
            .and_then(|t| t.get("title"))
            .and_then(Value::as_str)
            .map(str::to_string),
        is_default,
        disposition,
    }
}

fn parse_rotation(obj: &serde_json::Map<String, Value>) -> i32 {
    let mut raw_deg: Option<f64> = None;

    if let Some(side_data) = obj.get("side_data_list").and_then(Value::as_array) {
        for entry in side_data {
            let is_matrix = entry
                .get("side_data_type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.to_ascii_lowercase().contains("display matrix"));
            if is_matrix && let Some(rot) = parse_optional_f64(entry.get("rotation")) {
                raw_deg = Some(rot);
                break;
            }
        }
    }

    if raw_deg.is_none() {
        raw_deg = obj
            .get("tags")
            .and_then(|t| t.get("rotate"))
            .and_then(|v| parse_optional_f64(Some(v)));
    }

    let deg = raw_deg.unwrap_or(0.0);
    if !deg.is_finite() {
        return 0;
    }
    let rounded = (deg.round() as i32).rem_euclid(360);
    match rounded {
        45..=134 => 90,
        135..=224 => 180,
        225..=314 => 270,
        _ => 0,
    }
}

fn infer_bit_depth(obj: &serde_json::Map<String, Value>, pix_fmt: &str) -> u8 {
    let raw_bits = parse_optional_u64(obj.get("bits_per_raw_sample"))
        .and_then(|v| u8::try_from(v).ok())
        .unwrap_or(0);
    let fmt_bits = if pix_fmt.contains("f32") {
        32
    } else if pix_fmt.contains("16") || pix_fmt.contains("p016") {
        16
    } else if pix_fmt.contains("14") {
        14
    } else if pix_fmt.contains("12") || pix_fmt.contains("p012") || pix_fmt.contains("xyz12") {
        12
    } else if pix_fmt.contains("10") || pix_fmt.contains("p010") || pix_fmt.contains("p210") {
        10
    } else if pix_fmt.contains("9le") || pix_fmt.contains("9be") {
        9
    } else {
        8
    };
    raw_bits.max(fmt_bits)
}

fn pixel_format_has_alpha(pix_fmt: &str) -> bool {
    pix_fmt.starts_with("yuva")
        || pix_fmt.starts_with("rgba")
        || pix_fmt.starts_with("bgra")
        || pix_fmt.starts_with("argb")
        || pix_fmt.starts_with("abgr")
        || pix_fmt.starts_with("gbrap")
        || pix_fmt.starts_with("ya8")
        || pix_fmt.starts_with("ya16")
}

fn parse_color_metadata(obj: &serde_json::Map<String, Value>, bit_depth: u8) -> ColorMetadata {
    let clean = |key: &str| {
        obj.get(key)
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && s != "unknown")
    };
    let color_space = clean("color_space");
    let color_transfer = clean("color_transfer");
    let color_primaries = clean("color_primaries");
    let color_range = clean("color_range");

    let mut hdr_reason = None;
    if let Some(trc) = color_transfer.as_deref()
        && matches!(trc, "smpte2084" | "arib-std-b67" | "smpte428")
    {
        hdr_reason = Some(format!("HDR transfer function '{trc}'"));
    }

    if hdr_reason.is_none()
        && let Some(side_data) = obj.get("side_data_list").and_then(Value::as_array)
    {
        for entry in side_data {
            if let Some(kind) = entry.get("side_data_type").and_then(Value::as_str) {
                let lower = kind.to_ascii_lowercase();
                if lower.contains("mastering display")
                    || lower.contains("content light level")
                    || lower.contains("dovi")
                    || lower.contains("hdr dynamic")
                {
                    hdr_reason = Some(format!("HDR side data '{kind}'"));
                    break;
                }
            }
        }
    }

    if hdr_reason.is_none() && color_primaries.as_deref() == Some("bt2020") && bit_depth > 8 {
        hdr_reason = Some(format!("BT.2020 {bit_depth}-bit wide-gamut/HDR stream"));
    }

    ColorMetadata {
        color_space,
        color_transfer,
        color_primaries,
        color_range,
        is_hdr: hdr_reason.is_some(),
        hdr_reason,
    }
}

pub(crate) fn classify_frame_rate_mode(r_fps: Rational, avg_fps: Rational) -> FrameRateMode {
    if r_fps.is_zero() || avg_fps.is_zero() {
        return FrameRateMode::Unknown;
    }
    let r = r_fps.as_f64();
    let a = avg_fps.as_f64();
    if !r.is_finite() || !a.is_finite() || r <= 0.0 || a <= 0.0 {
        return FrameRateMode::Unknown;
    }
    let diff = (r - a).abs() / r.max(a);
    if diff > 0.01 {
        FrameRateMode::Variable
    } else {
        FrameRateMode::Constant
    }
}

fn parse_optional_f64(val: Option<&Value>) -> Option<f64> {
    match val? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
                None
            } else {
                trimmed.parse::<f64>().ok()
            }
        }
        _ => None,
    }
}

fn parse_optional_u64(val: Option<&Value>) -> Option<u64> {
    match val? {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
                None
            } else {
                trimmed.parse::<u64>().ok()
            }
        }
        _ => None,
    }
}

fn parse_optional_i64(val: Option<&Value>) -> Option<i64> {
    match val? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
                None
            } else {
                trimmed.parse::<i64>().ok()
            }
        }
        _ => None,
    }
}

/// Validates that a probed video is safe and supported by the M4.1 8-bit SDR
/// progressive RGB24 streaming pipeline instead of silently producing wrong
/// colors, broken cadence or out-of-bounds memory allocations.
pub fn validate_decodable(
    meta: &VideoMetadata,
    caps: Option<&CodecCapabilities>,
    limits: &VideoLimits,
) -> Result<(), VideoError> {
    let v = &meta.primary_video;
    v.decoded_frame_format().validate(limits)?;

    if let Some(count) = v.exact_frame_count.or(v.estimated_frame_count)
        && count > limits.max_frames
    {
        return Err(VideoError::LimitExceeded(format!(
            "Video frame count ({count}) exceeds limit ({})",
            limits.max_frames
        )));
    }

    if v.color.is_hdr {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::Hdr,
            detail: v
                .color
                .hdr_reason
                .clone()
                .unwrap_or_else(|| "HDR metadata detected".into()),
        });
    }

    if v.bit_depth > 8 {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::HighBitDepth,
            detail: format!(
                "{}-bit pixel format '{}' exceeds M4.1 8-bit SDR contract",
                v.bit_depth, v.pixel_format
            ),
        });
    }

    if v.field_order.is_interlaced() {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::Interlaced,
            detail: format!("Field order {:?} requires deinterlacing", v.field_order),
        });
    }

    if let Some(cs) = v.color.color_space.as_deref()
        && !matches!(
            cs,
            "bt709" | "bt470bg" | "smpte170m" | "bt470m" | "smpte240m" | "fcc" | "gbr" | "rgb"
        )
    {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::UnsupportedColorSpace,
            detail: format!("Color space '{cs}' is outside the verified 8-bit SDR RGB24 path"),
        });
    }

    if v.has_alpha {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::AlphaChannel,
            detail: format!(
                "Pixel format '{}' contains alpha; M4.1 streams opaque RGB24 frames",
                v.pixel_format
            ),
        });
    }

    if let Some(capabilities) = caps
        && !capabilities.can_decode_video(&v.codec_name)
    {
        return Err(VideoError::UnsupportedInput {
            reason: UnsupportedReason::MissingDecoder,
            detail: format!(
                "Codec '{}' has no decoder in installed FFmpeg",
                v.codec_name
            ),
        });
    }

    Ok(())
}

/// Extracts bounded container packet timestamps (`pts`, `dts`, `duration`) for
/// the selected video stream without decoding video frames, sorts them into
/// presentation order (accounting for B-frames) and classifies CFR vs VFR from
/// actual PTS delta variance.
///
/// Uses `ffprobe -read_intervals %+#<cap>` when `max_packets` is provided so
/// long videos never read or buffer unbounded packet tables into memory.
pub fn probe_packet_timestamps(
    runtime: &FfmpegRuntime,
    path: &Path,
    stream_index: usize,
    time_base: Rational,
    limits: &VideoLimits,
) -> Result<PacketTiming, VideoError> {
    probe_packet_timestamps_bounded(runtime, path, stream_index, time_base, limits, None)
}

/// Bounded variant of [`probe_packet_timestamps`] that caps packet reads at
/// `max_packets` (or `limits.max_buffered_timestamps` when `None`) without
/// failing on long videos.
pub fn probe_packet_timestamps_bounded(
    runtime: &FfmpegRuntime,
    path: &Path,
    stream_index: usize,
    time_base: Rational,
    limits: &VideoLimits,
    max_packets: Option<usize>,
) -> Result<PacketTiming, VideoError> {
    let mut args = vec![
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-hide_banner"),
        OsString::from("-protocol_whitelist"),
        OsString::from("file"),
        OsString::from("-select_streams"),
        OsString::from(stream_index.to_string()),
    ];
    if let Some(cap) = max_packets
        && cap > 0
    {
        // Request one extra packet beyond `cap` so we can accurately detect
        // whether the stream was truncated by the probe bound.
        args.push(OsString::from("-read_intervals"));
        args.push(OsString::from(format!("%+#{}", cap.saturating_add(1))));
    }
    args.extend([
        OsString::from("-show_entries"),
        OsString::from("packet=pts,dts,duration"),
        OsString::from("-of"),
        OsString::from("csv=p=0"),
        OsString::from("-i"),
        safe_input_arg(path),
    ]);

    let out = run_bounded(
        &runtime.ffprobe_path,
        &args,
        "packet timestamp probe",
        limits.probe_timeout,
        limits.max_probe_output_bytes,
        limits.max_stderr_bytes,
    )?;

    if !out.success {
        return Err(VideoError::ProcessFailed {
            program: "ffprobe".to_string(),
            status: out.status_code,
            stderr: out.stderr_lossy(),
        });
    }

    if out.stdout_truncated && max_packets.is_none() {
        return Err(VideoError::LimitExceeded(format!(
            "Packet timestamp table exceeded {} bytes",
            limits.max_probe_output_bytes
        )));
    }

    let mut timing =
        parse_packet_timestamps_csv(&String::from_utf8_lossy(&out.stdout), time_base, limits)?;
    if let Some(cap) = max_packets
        && timing.total_packets_seen as usize > cap
    {
        timing.truncated = true;
        timing.timestamps.truncate(cap);
    }
    if out.stdout_truncated {
        timing.truncated = true;
    }
    Ok(timing)
}

/// Pure CSV parser for `ffprobe -show_entries packet=pts,dts,duration -of csv=p=0`.
/// Retains at most `limits.max_buffered_timestamps` detailed entries while
/// still computing exact summary statistics over all parsed lines.
pub fn parse_packet_timestamps_csv(
    csv: &str,
    time_base: Rational,
    limits: &VideoLimits,
) -> Result<PacketTiming, VideoError> {
    let mut entries: Vec<(Option<i64>, Option<i64>, usize)> = Vec::new();
    let mut total_packets_seen = 0u64;
    let mut truncated = false;
    let mut has_missing_pts = false;
    let cap = limits.max_buffered_timestamps.max(1);

    for (order, line) in csv.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        total_packets_seen += 1;
        if total_packets_seen > limits.max_frames {
            return Err(VideoError::LimitExceeded(format!(
                "Packet count exceeds frame limit ({})",
                limits.max_frames
            )));
        }
        let mut cols = trimmed.split(',');
        let pts = cols.next().and_then(parse_i64_field);
        let dts = cols.next().and_then(parse_i64_field);
        let dur = cols.next().and_then(parse_i64_field);
        let effective_pts = pts.or(dts);
        if effective_pts.is_none() {
            has_missing_pts = true;
        }
        if entries.len() < cap {
            entries.push((effective_pts, dur, order));
        } else {
            truncated = true;
        }
    }

    // Sort by presentation timestamp when all buffered packets provide one,
    // preserving original order as tie-breaker so B-frame decode order becomes
    // presentation order.
    if entries.iter().all(|(pts, _, _)| pts.is_some()) {
        entries.sort_by_key(|(pts, _, order)| (pts.unwrap(), *order));
    }

    let timestamps: Vec<FrameTimestamp> = entries
        .iter()
        .enumerate()
        .map(|(idx, (pts, dur, _))| FrameTimestamp::from_pts(idx as u64, *pts, time_base, *dur))
        .collect();

    let mut has_non_monotonic_pts = false;
    let mut min_delta: Option<i64> = None;
    let mut max_delta: Option<i64> = None;
    for pair in timestamps.windows(2) {
        if let (Some(a), Some(b)) = (pair[0].pts, pair[1].pts) {
            let delta = b.saturating_sub(a);
            if delta <= 0 {
                has_non_monotonic_pts = true;
            } else {
                min_delta = Some(min_delta.map_or(delta, |m| m.min(delta)));
                max_delta = Some(max_delta.map_or(delta, |m| m.max(delta)));
            }
        }
    }

    let frame_rate_mode = classify_pts_deltas(&timestamps);
    let first_pts = timestamps.first().and_then(|t| t.pts);
    let last_pts = timestamps.last().and_then(|t| t.pts);
    let last_duration_ticks = timestamps.last().and_then(|t| t.duration_ticks);

    Ok(PacketTiming {
        time_base,
        timestamps,
        frame_rate_mode,
        total_packets_seen,
        truncated,
        has_missing_pts,
        has_non_monotonic_pts,
        first_pts,
        last_pts,
        last_duration_ticks,
        min_delta_ticks: min_delta,
        max_delta_ticks: max_delta,
    })
}

fn parse_i64_field(raw: &str) -> Option<i64> {
    let t = raw.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("n/a") {
        None
    } else {
        t.parse::<i64>().ok()
    }
}

fn classify_pts_deltas(timestamps: &[FrameTimestamp]) -> FrameRateMode {
    let mut deltas = Vec::new();
    for pair in timestamps.windows(2) {
        if let (Some(a), Some(b)) = (pair[0].pts, pair[1].pts)
            && b > a
        {
            deltas.push(b - a);
        }
    }
    if deltas.len() < 2 {
        return FrameRateMode::Unknown;
    }
    let min_d = *deltas.iter().min().unwrap();
    let max_d = *deltas.iter().max().unwrap();
    // Allow 1-tick rounding jitter (common with 30000/1001 in 1/1000 WebM time base).
    if max_d - min_d <= 2 {
        return FrameRateMode::Constant;
    }
    let ratio = (max_d - min_d) as f64 / (min_d.max(1) as f64);
    if ratio > 0.05 {
        FrameRateMode::Variable
    } else {
        FrameRateMode::Constant
    }
}

/// Stream decoded presentation order, independent of packet order and table limits.
pub(super) fn visit_pts(
    runtime: &FfmpegRuntime,
    path: &Path,
    stream_index: usize,
    limits: &VideoLimits,
    mut visit: impl FnMut(u64, i64) -> Result<(), VideoError>,
) -> Result<(u64, Option<i64>), VideoError> {
    use super::process::{ChildGuard, safe_input_arg};
    use std::{
        io::{BufRead, BufReader, Read},
        process::Stdio,
    };
    let fail = || VideoError::VerificationFailed("Invalid decoded presentation timeline".into());
    let child = super::process::media_command(&runtime.ffprobe_path)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            &stream_index.to_string(),
            "-show_entries",
            "frame=pts,duration,pkt_duration",
            "-of",
            "compact=p=0",
            "-i",
        ])
        .arg(safe_input_arg(path))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut guard = ChildGuard::new("ffprobe", child, limits.max_stderr_bytes);
    let mut reader = BufReader::new(guard.take_stdout().ok_or_else(fail)?);
    let mut line = String::new();
    let mut n = 0;
    let mut previous = None;
    let mut last_duration = None;
    loop {
        check_cancelled()?;
        guard.arm_io_deadline(limits.io_timeout);
        line.clear();
        let bytes = reader.by_ref().take(4096).read_line(&mut line)?;
        guard.disarm_io_deadline();
        if bytes == 0 {
            break;
        }
        if bytes == 4096 {
            return Err(fail());
        }
        let Some(value) = line.trim().split('|').find_map(|s| s.strip_prefix("pts=")) else {
            continue;
        };
        let pts = value.parse::<i64>().map_err(|_| fail())?;
        if previous.is_some_and(|p| pts <= p) {
            return Err(fail());
        }
        if n >= limits.max_frames {
            return Err(VideoError::LimitExceeded(
                "Video frame limit exceeded".into(),
            ));
        }
        visit(n, pts)?;
        last_duration = line
            .trim()
            .split('|')
            .filter_map(|s| {
                s.strip_prefix("duration=")
                    .or_else(|| s.strip_prefix("pkt_duration="))
            })
            .find_map(|s| s.parse::<i64>().ok());
        previous = Some(pts);
        n += 1;
    }
    let (status, ok, stderr) =
        guard.wait_with_timeout("verify presentation timeline", limits.io_timeout)?;
    if !ok || !stderr.is_empty() {
        return Err(VideoError::ProcessFailed {
            program: "ffprobe".into(),
            status,
            stderr,
        });
    }
    Ok((n, last_duration))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_probe_json(extra_video_fields: &str) -> Vec<u8> {
        format!(
            r#"{{
              "format": {{
                "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                "duration": "2.000000",
                "tags": {{ "major_brand": "isom" }}
              }},
              "streams": [
                {{
                  "index": 0,
                  "codec_type": "video",
                  "codec_name": "h264",
                  "profile": "High",
                  "width": 640,
                  "height": 360,
                  "pix_fmt": "yuv420p",
                  "time_base": "1/15360",
                  "r_frame_rate": "30/1",
                  "avg_frame_rate": "30/1",
                  "nb_frames": "60",
                  "duration": "2.000000",
                  "field_order": "progressive",
                  "color_space": "bt709",
                  "color_transfer": "bt709",
                  "color_primaries": "bt709",
                  "color_range": "tv",
                  "disposition": {{ "default": 1, "attached_pic": 0 }}
                  {extra_video_fields}
                }},
                {{
                  "index": 1,
                  "codec_type": "audio",
                  "codec_name": "aac",
                  "channels": 2,
                  "channel_layout": "stereo",
                  "sample_rate": "48000",
                  "bit_rate": "128000",
                  "time_base": "1/48000",
                  "tags": {{ "language": "eng" }},
                  "disposition": {{ "default": 1 }}
                }}
              ]
            }}"#
        )
        .into_bytes()
    }

    #[test]
    fn detects_mp4_mov_webm_signatures_and_rejects_invalid_headers() {
        let mp4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00";
        assert_eq!(
            detect_container_signature(mp4, Path::new("clip.mp4")).unwrap(),
            Container::Mp4
        );

        let mov = b"\x00\x00\x00\x14ftypqt  \x20\x05\x03\x00";
        assert_eq!(
            detect_container_signature(mov, Path::new("clip.mov")).unwrap(),
            Container::Mov
        );

        let mut webm = vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x82, 0x84];
        webm.extend_from_slice(b"webm\x42\x87\x81\x02");
        assert_eq!(
            detect_container_signature(&webm, Path::new("clip.webm")).unwrap(),
            Container::Webm
        );

        let mut mkv = vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x82, 0x88];
        mkv.extend_from_slice(b"matroska\x42\x87");
        mkv.extend_from_slice(b"webm");
        let detected = detect_container_signature(&mkv, Path::new("clip.MKV")).unwrap();
        assert_eq!(detected.extension(), "mkv");
        assert_eq!(Container::from_extension("MKV"), Some(detected));
        assert_eq!(
            reconcile_container(detected, "matroska,webm", None).unwrap(),
            detected
        );
        assert!(reconcile_container(detected, "mp4", None).is_err());
        assert!(
            detect_container_signature(b"\x1a\x45\xdf\xa3no type matroska", Path::new("fake.mkv"))
                .is_err()
        );

        assert!(matches!(
            detect_container_signature(b"\x89PNG\r\n\x1a\n00000000", Path::new("fake.mp4")),
            Err(VideoError::UnsupportedContainer(_))
        ));
        assert!(matches!(
            detect_container_signature(b"short", Path::new("tiny.mp4")),
            Err(VideoError::InvalidInput(_))
        ));
    }

    #[test]
    fn parses_metadata_rotation_audio_and_detects_vfr() {
        let limits = VideoLimits::default();
        let rotated = sample_probe_json(
            r#", "side_data_list": [{ "side_data_type": "Display Matrix", "rotation": -90 }]"#,
        );
        let meta = parse_probe_json(
            Path::new("portrait.mp4"),
            12345,
            Container::Mp4,
            &rotated,
            &limits,
        )
        .unwrap();
        assert_eq!(meta.container, Container::Mp4);
        assert_eq!(meta.primary_video.coded_width, 640);
        assert_eq!(meta.primary_video.coded_height, 360);
        assert_eq!(meta.primary_video.rotation_degrees, 270);
        assert_eq!(meta.primary_video.display_width, 360);
        assert_eq!(meta.primary_video.display_height, 640);
        assert_eq!(meta.primary_video.frame_rate_mode, FrameRateMode::Constant);
        assert_eq!(meta.audio_streams.len(), 1);
        assert_eq!(meta.audio_streams[0].codec_name, "aac");
        assert_eq!(meta.audio_streams[0].sample_rate, Some(48000));
        assert_eq!(meta.audio_streams[0].language.as_deref(), Some("eng"));
        validate_decodable(&meta, None, &limits).unwrap();

        // Packet CSV with B-frame reordering and VFR deltas.
        let vfr_csv = "0,0,500\n1500,500,500\n500,1000,1000\n3000,1500,1500\n";
        let timing =
            parse_packet_timestamps_csv(vfr_csv, Rational::new(1, 1000).unwrap(), &limits).unwrap();
        let pts_seq: Vec<i64> = timing.timestamps.iter().map(|t| t.pts.unwrap()).collect();
        assert_eq!(pts_seq, vec![0, 500, 1500, 3000]);
        assert_eq!(timing.frame_rate_mode, FrameRateMode::Variable);

        // CFR packet CSV with 1-tick rounding jitter (WebM 30fps in ms).
        let cfr_csv = "0,0,33\n33,33,34\n67,67,33\n100,100,33\n";
        let cfr_timing =
            parse_packet_timestamps_csv(cfr_csv, Rational::new(1, 1000).unwrap(), &limits).unwrap();
        assert_eq!(cfr_timing.frame_rate_mode, FrameRateMode::Constant);
    }

    #[test]
    fn rejects_hdr_high_bit_depth_interlaced_exotic_colorspace_and_alpha() {
        let limits = VideoLimits::default();
        let check_reject = |json: &str, expected: UnsupportedReason| {
            let meta = parse_probe_json(
                Path::new("bad.mp4"),
                1000,
                Container::Mp4,
                json.as_bytes(),
                &limits,
            )
            .unwrap();
            let err = validate_decodable(&meta, None, &limits).unwrap_err();
            match err {
                VideoError::UnsupportedInput { reason, .. } => assert_eq!(reason, expected),
                other => panic!("Expected UnsupportedInput({expected:?}), got {other:?}"),
            }
        };

        let base = String::from_utf8(sample_probe_json("")).unwrap();
        check_reject(
            &base.replace(
                "\"color_transfer\": \"bt709\"",
                "\"color_transfer\": \"smpte2084\"",
            ),
            UnsupportedReason::Hdr,
        );
        check_reject(
            &base.replace("\"pix_fmt\": \"yuv420p\"", "\"pix_fmt\": \"yuv420p10le\""),
            UnsupportedReason::HighBitDepth,
        );
        check_reject(
            &base.replace(
                "\"field_order\": \"progressive\"",
                "\"field_order\": \"tt\"",
            ),
            UnsupportedReason::Interlaced,
        );
        check_reject(
            &base.replace(
                "\"color_space\": \"bt709\"",
                "\"color_space\": \"bt2020nc\"",
            ),
            UnsupportedReason::UnsupportedColorSpace,
        );
        check_reject(
            &base.replace("\"pix_fmt\": \"yuv420p\"", "\"pix_fmt\": \"yuva420p\""),
            UnsupportedReason::AlphaChannel,
        );
    }

    #[test]
    fn selects_primary_video_predictably_ignoring_attached_pic_cover_art() {
        let limits = VideoLimits::default();
        let multi = br#"{
          "format": { "format_name": "mov,mp4", "duration": "1.0" },
          "streams": [
            {
              "index": 0, "codec_type": "video", "codec_name": "mjpeg",
              "width": 300, "height": 300, "pix_fmt": "yuvj420p",
              "time_base": "1/90000", "r_frame_rate": "90000/1", "avg_frame_rate": "0/0",
              "disposition": { "default": 1, "attached_pic": 1 }
            },
            {
              "index": 1, "codec_type": "video", "codec_name": "h264",
              "width": 320, "height": 180, "pix_fmt": "yuv420p",
              "time_base": "1/30", "r_frame_rate": "30/1", "avg_frame_rate": "30/1",
              "disposition": { "default": 0, "attached_pic": 0 }
            },
            {
              "index": 2, "codec_type": "video", "codec_name": "h264",
              "width": 1280, "height": 720, "pix_fmt": "yuv420p",
              "time_base": "1/30", "r_frame_rate": "30/1", "avg_frame_rate": "30/1",
              "disposition": { "default": 1, "attached_pic": 0 }
            }
          ]
        }"#;
        let meta =
            parse_probe_json(Path::new("multi.mp4"), 5000, Container::Mp4, multi, &limits).unwrap();
        assert_eq!(meta.all_video_streams.len(), 3);
        assert_eq!(meta.primary_video.index, 2);
        assert_eq!(meta.primary_video.display_width, 1280);
    }
}
