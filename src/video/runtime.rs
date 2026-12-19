//! Trusted discovery, version/license inspection and capability probing for
//! external `ffmpeg` and `ffprobe` runtimes.
//!
//! Security boundary:
//! - Never executes binaries from relative paths, the current working directory,
//!   temporary directories or world-writable directories during automatic search.
//! - Explicit overrides (`RESOGLIDE_FFMPEG_PATH`, `RESOGLIDE_FFPROBE_PATH`) must
//!   be absolute paths to executable regular files.
//! - Prepares for future bundled/sidecar media runtimes via `bundled_roots`
//!   without performing any network downloads or package installations.

use crate::video::{Container, VideoError, process::run_bounded};
use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    fmt,
    path::{Path, PathBuf},
    time::Duration,
};

pub const ENV_FFMPEG_PATH: &str = "RESOGLIDE_FFMPEG_PATH";
pub const ENV_FFPROBE_PATH: &str = "RESOGLIDE_FFPROBE_PATH";
pub const MIN_FFMPEG_MAJOR: u32 = 6;
/// Earliest FFmpeg master snapshot revision corresponding to the 6.0+ branch.
const MIN_FFMPEG_GIT_REV: u64 = 109_800;
const CAPABILITY_MAX_STDOUT: usize = 2 << 20; // 2 MiB cap for encoder/decoder tables
const VERSION_MAX_STDOUT: usize = 64 << 10; // 64 KiB cap for -version output
const PROBE_MAX_STDERR: usize = 64 << 10;

/// Parsed FFmpeg/ffprobe version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub git_snapshot: bool,
    pub raw: String,
}

impl Version {
    pub fn is_compatible(&self) -> bool {
        self.major >= MIN_FFMPEG_MAJOR
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.git_snapshot {
            write!(f, "{} (git)", self.raw)
        } else {
            write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
        }
    }
}

/// Where the discovered FFmpeg/ffprobe executables originated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeOrigin {
    EnvOverride,
    Bundled,
    TrustedSystem,
}

impl fmt::Display for RuntimeOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnvOverride => f.write_str("explicit override"),
            Self::Bundled => f.write_str("bundled media runtime"),
            Self::TrustedSystem => f.write_str("trusted local installation"),
        }
    }
}

/// Licensing profile inferred from `ffmpeg -version` configuration flags.
/// ResoGlide itself remains MIT-licensed; subprocess invocation keeps FFmpeg as
/// an external executable, while bundled distributions must satisfy the
/// corresponding FFmpeg license terms (LGPL preferred).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeLicense {
    Lgpl21OrLater,
    Lgpl3OrLater,
    Gpl2OrLater,
    Gpl3OrLater,
    NonFree,
    Unknown,
}

impl RuntimeLicense {
    pub const fn is_lgpl_compatible(self) -> bool {
        matches!(self, Self::Lgpl21OrLater | Self::Lgpl3OrLater)
    }
}

impl fmt::Display for RuntimeLicense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lgpl21OrLater => f.write_str("LGPL-2.1-or-later"),
            Self::Lgpl3OrLater => f.write_str("LGPL-3.0-or-later"),
            Self::Gpl2OrLater => f.write_str("GPL-2.0-or-later"),
            Self::Gpl3OrLater => f.write_str("GPL-3.0-or-later"),
            Self::NonFree => f.write_str("Non-free (unredistributable)"),
            Self::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Hardware-assisted video decode/encode backends supported by FFmpeg.
/// Explicitly separate from ONNX Runtime AI inference acceleration in
/// `crate::provider`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HwAccelKind {
    VideoToolbox,
    NvidiaNvdecNvenc,
    AmdAmf,
    IntelQsv,
    VaApi,
}

impl HwAccelKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::VideoToolbox => "Apple VideoToolbox",
            Self::NvidiaNvdecNvenc => "NVIDIA NVDEC/NVENC",
            Self::AmdAmf => "AMD AMF",
            Self::IntelQsv => "Intel Quick Sync (QSV)",
            Self::VaApi => "VA-API",
        }
    }
}

/// Distinguishes compile-time FFmpeg support from verified runtime execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwAccelStatus {
    /// Reported in FFmpeg's build tables, but not verified against physical
    /// hardware during M4.1.
    DetectedUnverified,
    /// Not present in the installed FFmpeg build.
    NotAvailable,
}

/// Extensible capability descriptor for hardware-assisted media processing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwMediaCapability {
    pub kind: HwAccelKind,
    pub hwaccel_methods: Vec<String>,
    pub decoders: Vec<String>,
    pub encoders: Vec<String>,
    pub status: HwAccelStatus,
}

/// Media policy, independent of the inference device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MediaAccelMode {
    #[default]
    CpuOnly,
    Automatic,
    PreferHardware(HwAccelKind),
}

/// Verified encoding profile pairing a container with an actually installed
/// video encoder and deterministic baseline arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodingProfile {
    pub container: Container,
    pub video_codec: String,
    pub encoder: String,
    pub output_pix_fmt: String,
    pub extra_args: Vec<String>,
    pub is_gpl_encoder: bool,
}

/// Actual capabilities reported by the discovered `ffmpeg` executable.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodecCapabilities {
    pub video_decoders: BTreeSet<String>,
    pub video_encoders: BTreeSet<String>,
    pub audio_decoders: BTreeSet<String>,
    pub audio_encoders: BTreeSet<String>,
    /// Audio encoders flagged experimental (`X` in column 4 of `ffmpeg -encoders`),
    /// excluded from automatic transcode selection so outputs never rely on `-strict -2`.
    pub experimental_audio_encoders: BTreeSet<String>,
    pub demuxers: BTreeSet<String>,
    pub muxers: BTreeSet<String>,
    pub hwaccels: BTreeSet<String>,
    pub hardware_media: Vec<HwMediaCapability>,
}

impl CodecCapabilities {
    pub fn can_decode_video(&self, codec_name: &str) -> bool {
        let key = codec_name.trim().to_ascii_lowercase();
        if self.video_decoders.contains(&key) {
            return true;
        }
        // Handle common ffprobe codec_name -> FFmpeg decoder aliases.
        match key.as_str() {
            "av1" => {
                self.video_decoders.contains("libdav1d")
                    || self.video_decoders.contains("libaom-av1")
                    || self.video_decoders.contains("av1")
            }
            "vp9" => self.video_decoders.contains("libvpx-vp9"),
            "vp8" => self.video_decoders.contains("libvpx"),
            _ => false,
        }
    }

    pub fn can_encode_video(&self, encoder_name: &str) -> bool {
        self.video_encoders
            .contains(&encoder_name.trim().to_ascii_lowercase())
    }

    pub fn can_decode_audio(&self, codec_name: &str) -> bool {
        let key = codec_name.trim().to_ascii_lowercase();
        if self.audio_decoders.contains(&key) {
            return true;
        }
        match key.as_str() {
            "opus" => self.audio_decoders.contains("libopus"),
            "vorbis" => self.audio_decoders.contains("libvorbis"),
            "mp3" => {
                self.audio_decoders.contains("mp3float") || self.audio_decoders.contains("mp3")
            }
            "aac" => {
                self.audio_decoders.contains("aac_fixed") || self.audio_decoders.contains("aac_at")
            }
            "ac3" => self.audio_decoders.contains("ac3_fixed"),
            _ => false,
        }
    }

    pub fn can_encode_audio(&self, encoder_name: &str) -> bool {
        self.audio_encoders
            .contains(&encoder_name.trim().to_ascii_lowercase())
    }

    /// Returns `true` only when `encoder_name` is installed AND not marked
    /// experimental (`X`) in FFmpeg's encoder table.
    pub fn can_encode_audio_stable(&self, encoder_name: &str) -> bool {
        let key = encoder_name.trim().to_ascii_lowercase();
        self.audio_encoders.contains(&key) && !self.experimental_audio_encoders.contains(&key)
    }

    /// Returns `true` when installed FFmpeg supports both NUT muxing and
    /// demuxing for exact rational timestamp-preserving frame pipes.
    pub fn supports_nut_transport(&self) -> bool {
        self.muxers.contains("nut") && self.demuxers.contains("nut")
    }

    pub fn supports_muxer(&self, container: Container) -> bool {
        Container::OUTPUTS.contains(&container) && self.muxers.contains(container.muxer_name())
    }

    pub fn supports_demuxer(&self, container: Container) -> bool {
        match container {
            Container::Mp4 | Container::Mov => {
                self.demuxers.contains("mov") || self.demuxers.contains("mp4")
            }
            Container::Mkv => self.demuxers.contains("matroska"),
            Container::Webm => self.demuxers.contains("matroska") || self.demuxers.contains("webm"),
        }
    }

    /// Selects a verified CPU baseline encoding profile for `container` strictly
    /// from the encoders actually installed in FFmpeg. Never silently
    /// substitutes a different container format.
    pub fn baseline_profile(
        &self,
        container: Container,
        prefer_lgpl: bool,
    ) -> Result<EncodingProfile, VideoError> {
        if !self.supports_muxer(container) {
            return Err(VideoError::UnsupportedOutputFormat(format!(
                "Installed FFmpeg does not support the {} ({}) muxer",
                container.label(),
                container.muxer_name()
            )));
        }

        let candidates: &[(&str, &str, &[&str], bool)] = match container {
            Container::Mp4 => {
                if prefer_lgpl {
                    &[
                        (
                            "h264",
                            "libopenh264",
                            &["-b:v", "4M", "-movflags", "+faststart"],
                            false,
                        ),
                        (
                            "av1",
                            "libsvtav1",
                            &["-crf", "28", "-preset", "8", "-movflags", "+faststart"],
                            false,
                        ),
                        (
                            "av1",
                            "libaom-av1",
                            &[
                                "-crf",
                                "28",
                                "-b:v",
                                "0",
                                "-cpu-used",
                                "6",
                                "-movflags",
                                "+faststart",
                            ],
                            false,
                        ),
                        (
                            "mpeg4",
                            "mpeg4",
                            &["-q:v", "4", "-movflags", "+faststart"],
                            false,
                        ),
                    ]
                } else {
                    &[
                        (
                            "h264",
                            "libx264",
                            &["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
                            true,
                        ),
                        (
                            "h264",
                            "libopenh264",
                            &["-b:v", "4M", "-movflags", "+faststart"],
                            false,
                        ),
                        (
                            "av1",
                            "libsvtav1",
                            &["-crf", "28", "-preset", "8", "-movflags", "+faststart"],
                            false,
                        ),
                        (
                            "av1",
                            "libaom-av1",
                            &[
                                "-crf",
                                "28",
                                "-b:v",
                                "0",
                                "-cpu-used",
                                "6",
                                "-movflags",
                                "+faststart",
                            ],
                            false,
                        ),
                        (
                            "mpeg4",
                            "mpeg4",
                            &["-q:v", "4", "-movflags", "+faststart"],
                            false,
                        ),
                    ]
                }
            }
            Container::Mov => {
                if prefer_lgpl {
                    &[
                        (
                            "h264",
                            "libopenh264",
                            &["-b:v", "4M", "-movflags", "+faststart"],
                            false,
                        ),
                        (
                            "mpeg4",
                            "mpeg4",
                            &["-q:v", "4", "-movflags", "+faststart"],
                            false,
                        ),
                    ]
                } else {
                    &[
                        (
                            "h264",
                            "libx264",
                            &["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
                            true,
                        ),
                        (
                            "h264",
                            "libopenh264",
                            &["-b:v", "4M", "-movflags", "+faststart"],
                            false,
                        ),
                        (
                            "mpeg4",
                            "mpeg4",
                            &["-q:v", "4", "-movflags", "+faststart"],
                            false,
                        ),
                    ]
                }
            }
            Container::Mkv => &[],
            Container::Webm => &[
                (
                    "vp9",
                    "libvpx-vp9",
                    &["-crf", "24", "-b:v", "0", "-row-mt", "1"],
                    false,
                ),
                ("vp8", "libvpx", &["-crf", "10", "-b:v", "2M"], false),
                ("av1", "libsvtav1", &["-crf", "28", "-preset", "8"], false),
                (
                    "av1",
                    "libaom-av1",
                    &["-crf", "28", "-b:v", "0", "-cpu-used", "6"],
                    false,
                ),
            ],
        };

        for (codec, encoder, args, is_gpl) in candidates {
            if self.can_encode_video(encoder) {
                return Ok(EncodingProfile {
                    container,
                    video_codec: (*codec).to_string(),
                    encoder: (*encoder).to_string(),
                    output_pix_fmt: "yuv420p".to_string(),
                    extra_args: args.iter().map(|s| (*s).to_string()).collect(),
                    is_gpl_encoder: *is_gpl,
                });
            }
        }

        let qualifier = if prefer_lgpl { "LGPL-compatible " } else { "" };
        Err(VideoError::UnsupportedOutputFormat(format!(
            "No {qualifier}CPU video encoder is installed for {} output (muxer '{}' present, none of the supported encoders available)",
            container.label(),
            container.muxer_name()
        )))
    }

    /// Returns verified baseline profiles for every container supported by this
    /// FFmpeg build.
    pub fn available_baseline_profiles(&self, prefer_lgpl: bool) -> Vec<EncodingProfile> {
        Container::OUTPUTS
            .into_iter()
            .filter_map(|c| self.baseline_profile(c, prefer_lgpl).ok())
            .collect()
    }
}

/// Validated `ffmpeg` + `ffprobe` runtime handle with probed capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfmpegRuntime {
    pub ffmpeg_path: PathBuf,
    pub ffprobe_path: PathBuf,
    pub origin: RuntimeOrigin,
    pub ffmpeg_version: Version,
    pub ffprobe_version: Version,
    pub license: RuntimeLicense,
    pub capabilities: CodecCapabilities,
}

/// Configuration for discovering local or bundled FFmpeg/ffprobe binaries.
#[derive(Debug, Clone)]
pub struct DiscoveryConfig {
    pub ffmpeg_override: Option<OsString>,
    pub ffprobe_override: Option<OsString>,
    /// Application-scoped trusted directories prepared for future bundled
    /// media runtimes (e.g. Tauri resource dir / local app data).
    pub bundled_roots: Vec<PathBuf>,
    pub search_system_paths: bool,
    pub probe_timeout: Duration,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            ffmpeg_override: env::var_os(ENV_FFMPEG_PATH),
            ffprobe_override: env::var_os(ENV_FFPROBE_PATH),
            bundled_roots: Vec::new(),
            search_system_paths: true,
            probe_timeout: Duration::from_secs(10),
        }
    }
}

fn exe_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    meta.is_file() && has_executable_permission(&meta)
}

fn has_executable_permission(meta: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        true
    }
}

fn is_world_writable_dir(meta: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o002 != 0
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        false
    }
}

fn paths_equal_or_inside(candidate: &Path, forbidden: &Path) -> bool {
    if candidate == forbidden || candidate.starts_with(forbidden) {
        return true;
    }
    if let (Ok(c), Ok(f)) = (candidate.canonicalize(), forbidden.canonicalize()) {
        return c == f || c.starts_with(&f);
    }
    false
}

/// Returns `true` only for directories trusted for automatic executable lookup.
/// Explicitly rejects relative paths, current working directory, temporary
/// directories and world-writable directories on Unix.
pub(crate) fn is_trusted_search_dir(dir: &Path) -> bool {
    if !dir.is_absolute() {
        return false;
    }
    let Ok(meta) = std::fs::metadata(dir) else {
        return false;
    };
    if !meta.is_dir() {
        return false;
    }
    if let Ok(cwd) = env::current_dir()
        && (dir == cwd || (cwd.parent().is_some() && paths_equal_or_inside(dir, &cwd)))
    {
        return false;
    }
    !paths_equal_or_inside(dir, &env::temp_dir()) && !is_world_writable_dir(&meta)
}

fn validate_override_binary(raw: &OsString, env_name: &str) -> Result<PathBuf, VideoError> {
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        return Err(VideoError::UntrustedExecutable(format!(
            "{env_name} must be an absolute path: {}",
            path.display()
        )));
    }
    if !is_executable_file(&path) {
        return Err(VideoError::RuntimeMissing(format!(
            "{env_name} does not point to an executable file: {}",
            path.display()
        )));
    }
    Ok(path)
}

fn trusted_system_dirs(include_path: bool) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/usr/bin"));
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/snap/bin"));
    }
    #[cfg(target_os = "windows")]
    {
        for var in ["ProgramFiles", "ProgramFiles(x86)"] {
            if let Some(base) = env::var_os(var) {
                let b = PathBuf::from(base);
                dirs.push(b.join("ffmpeg").join("bin"));
                dirs.push(b.join("FFmpeg").join("bin"));
            }
        }
        // A drive-root folder may be created by another user. Allow it only
        // via the native picker or explicit development configuration.
        if include_path {
            dirs.push(PathBuf::from(r"C:\ffmpeg\bin"));
        }
    }

    if include_path && let Some(path_var) = env::var_os("PATH") {
        for entry in env::split_paths(&path_var) {
            if is_trusted_search_dir(&entry) && !dirs.contains(&entry) {
                dirs.push(entry);
            }
        }
    }
    dirs.into_iter()
        .filter(|d| is_trusted_search_dir(d))
        .collect()
}

/// Validate both the selected entry and its resolved target before probing.
pub fn trusted_tool(path: &Path, name: &str) -> bool {
    if !path.is_absolute() || path.file_name() != Some(exe_name(name).as_ref()) {
        return false;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use std::path::{Component, Prefix};
        let Some(Component::Prefix(prefix)) = path.components().next() else {
            return false;
        };
        if !matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
            || path.ancestors().any(|p| {
                !p.symlink_metadata()
                    .is_ok_and(|m| m.file_attributes() & 0x400 == 0)
            })
        {
            return false;
        }
    }
    let Ok(real) = path.canonicalize() else {
        return false;
    };
    is_executable_file(&real)
        && [path, real.as_path()].iter().all(|p| {
            p.parent().is_some_and(is_trusted_search_dir)
                && p.ancestors()
                    .all(|a| a.metadata().is_ok_and(|m| !is_world_writable_dir(&m)))
        })
}

fn locate_pair_in_dir(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let ffmpeg = dir.join(exe_name("ffmpeg"));
    let ffprobe = dir.join(exe_name("ffprobe"));
    if trusted_tool(&ffmpeg, "ffmpeg") && trusted_tool(&ffprobe, "ffprobe") {
        return Some((ffmpeg, ffprobe));
    }
    let bin = dir.join("bin");
    let ffmpeg_bin = bin.join(exe_name("ffmpeg"));
    let ffprobe_bin = bin.join(exe_name("ffprobe"));
    if trusted_tool(&ffmpeg_bin, "ffmpeg") && trusted_tool(&ffprobe_bin, "ffprobe") {
        return Some((ffmpeg_bin, ffprobe_bin));
    }
    None
}

/// Discovers and validates a trusted `ffmpeg` + `ffprobe` runtime pair and
/// probes its actual codecs, containers and hardware acceleration entries.
pub fn discover_runtime(config: &DiscoveryConfig) -> Result<FfmpegRuntime, VideoError> {
    let (ffmpeg_path, ffprobe_path, origin) = resolve_executables(config)?;

    inspect_pair(ffmpeg_path, ffprobe_path, origin, config.probe_timeout)
}

/// Fixed installation directories only. A package never inherits a developer PATH.
pub fn discover_system_runtime() -> Result<FfmpegRuntime, VideoError> {
    discover_in_system_dirs(&trusted_system_dirs(false))
}

fn discover_in_system_dirs(dirs: &[PathBuf]) -> Result<FfmpegRuntime, VideoError> {
    let (ffmpeg, ffprobe) = dirs
        .iter()
        .find_map(|dir| locate_pair_in_dir(dir))
        .ok_or_else(|| VideoError::RuntimeMissing("FFmpeg + ffprobe 6+".into()))?;
    inspect_pair(
        ffmpeg,
        ffprobe,
        RuntimeOrigin::TrustedSystem,
        Duration::from_secs(10),
    )
}

fn inspect_pair(
    ffmpeg_path: PathBuf,
    ffprobe_path: PathBuf,
    origin: RuntimeOrigin,
    timeout: Duration,
) -> Result<FfmpegRuntime, VideoError> {
    let (ffmpeg_version, license) = probe_tool_version(&ffmpeg_path, true, timeout)?;
    let (ffprobe_version, probe_license) = probe_tool_version(&ffprobe_path, false, timeout)?;

    if license != probe_license
        || matches!(license, RuntimeLicense::NonFree | RuntimeLicense::Unknown)
    {
        return Err(VideoError::IncompatibleRuntime(
            "Missing, nonfree or inconsistent FFmpeg license flags".into(),
        ));
    }

    if ffmpeg_version != ffprobe_version {
        return Err(VideoError::IncompatibleRuntime(format!(
            "Mismatched FFmpeg {} and ffprobe {}",
            ffmpeg_version.raw, ffprobe_version.raw
        )));
    }
    if !ffmpeg_version.is_compatible() {
        return Err(VideoError::IncompatibleRuntime(format!(
            "FFmpeg {ffmpeg_version} is older than required minimum {MIN_FFMPEG_MAJOR}.0"
        )));
    }
    if !ffprobe_version.is_compatible() {
        return Err(VideoError::IncompatibleRuntime(format!(
            "ffprobe {ffprobe_version} is older than required minimum {MIN_FFMPEG_MAJOR}.0"
        )));
    }

    let capabilities = probe_capabilities(&ffmpeg_path, timeout)?;

    Ok(FfmpegRuntime {
        ffmpeg_path,
        ffprobe_path,
        origin,
        ffmpeg_version,
        ffprobe_version,
        license,
        capabilities,
    })
}

fn resolve_executables(
    config: &DiscoveryConfig,
) -> Result<(PathBuf, PathBuf, RuntimeOrigin), VideoError> {
    // 1. Explicit environment overrides take strict precedence.
    if config.ffmpeg_override.is_some() || config.ffprobe_override.is_some() {
        let ffmpeg = match &config.ffmpeg_override {
            Some(v) => validate_override_binary(v, ENV_FFMPEG_PATH)?,
            None => {
                return Err(VideoError::RuntimeMissing(format!(
                    "{ENV_FFPROBE_PATH} was set without {ENV_FFMPEG_PATH}"
                )));
            }
        };
        let ffprobe = match &config.ffprobe_override {
            Some(v) => validate_override_binary(v, ENV_FFPROBE_PATH)?,
            None => {
                let sibling = ffmpeg
                    .parent()
                    .map(|p| p.join(exe_name("ffprobe")))
                    .filter(|p| is_executable_file(p));
                sibling.ok_or_else(|| {
                    VideoError::RuntimeMissing(format!(
                        "No sibling ffprobe found beside {} and {ENV_FFPROBE_PATH} is unset",
                        ffmpeg.display()
                    ))
                })?
            }
        };
        return Ok((ffmpeg, ffprobe, RuntimeOrigin::EnvOverride));
    }

    // 2. Application-scoped bundled roots (future offline/sidecar media distribution).
    for root in &config.bundled_roots {
        if !root.is_absolute() {
            continue;
        }
        // Only these exact paths are covered by the package pins. Never retry in bin/.
        let ffmpeg = root.join(exe_name("ffmpeg"));
        let ffprobe = root.join(exe_name("ffprobe"));
        if !root.is_symlink()
            && [&ffmpeg, &ffprobe]
                .iter()
                .all(|p| !p.is_symlink() && is_executable_file(p))
        {
            return Ok((ffmpeg, ffprobe, RuntimeOrigin::Bundled));
        }
    }

    // 3. Trusted local system installations (never searches CWD or temp dirs).
    if config.search_system_paths {
        for dir in trusted_system_dirs(true) {
            if let Some((ffmpeg, ffprobe)) = locate_pair_in_dir(&dir) {
                return Ok((ffmpeg, ffprobe, RuntimeOrigin::TrustedSystem));
            }
        }
    }

    Err(VideoError::RuntimeMissing(
        "No trusted FFmpeg and ffprobe installation found. Install FFmpeg 6.0+ or set RESOGLIDE_FFMPEG_PATH / RESOGLIDE_FFPROBE_PATH to absolute executable paths.".into(),
    ))
}

fn probe_tool_version(
    binary: &Path,
    is_ffmpeg: bool,
    timeout: Duration,
) -> Result<(Version, RuntimeLicense), VideoError> {
    let mut args = Vec::new();
    if is_ffmpeg {
        args.push(OsString::from("-nostdin"));
    }
    args.push(OsString::from("-hide_banner"));
    args.push(OsString::from("-version"));

    let out = run_bounded(
        binary,
        &args,
        "version check",
        timeout,
        VERSION_MAX_STDOUT,
        PROBE_MAX_STDERR,
    )?;
    if !out.success {
        return Err(VideoError::ProcessFailed {
            program: binary.display().to_string(),
            status: out.status_code,
            stderr: out.stderr_lossy(),
        });
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let expected_tool = if is_ffmpeg { "ffmpeg" } else { "ffprobe" };
    let version = parse_version_output(&text, expected_tool)?;
    let license = parse_license_flags(&text);
    Ok((version, license))
}

/// Parses `ffmpeg -version` / `ffprobe -version` stdout.
pub fn parse_version_output(text: &str, expected_tool: &str) -> Result<Version, VideoError> {
    let first_line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| VideoError::IncompatibleRuntime("Empty version output".into()))?;
    let tokens: Vec<&str> = first_line.split_whitespace().collect();
    if tokens.len() < 3
        || !tokens[0].eq_ignore_ascii_case(expected_tool)
        || !tokens[1].eq_ignore_ascii_case("version")
    {
        return Err(VideoError::IncompatibleRuntime(format!(
            "Unexpected {expected_tool} version header: {first_line}"
        )));
    }
    let raw = tokens[2].trim();

    // Handle FFmpeg git snapshots such as `N-118421-gabcdef0`.
    if let Some(rest) = raw.strip_prefix("N-") {
        let rev_digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(rev) = rev_digits.parse::<u64>() {
            let major = if rev >= MIN_FFMPEG_GIT_REV {
                MIN_FFMPEG_MAJOR
            } else {
                0
            };
            return Ok(Version {
                major,
                minor: 0,
                patch: 0,
                git_snapshot: true,
                raw: raw.to_string(),
            });
        }
    }

    let cleaned = raw.trim_start_matches(['n', 'N', 'v', 'V']);
    let mut parts = cleaned.split(['.', '-', '+', '_']);
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(|| {
            VideoError::IncompatibleRuntime(format!(
                "Could not parse {expected_tool} major version from '{raw}'"
            ))
        })?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let patch = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);

    Ok(Version {
        major,
        minor,
        patch,
        git_snapshot: false,
        raw: raw.to_string(),
    })
}

/// Parses build license posture from FFmpeg's `configuration:` output line.
pub fn parse_license_flags(text: &str) -> RuntimeLicense {
    let Some(config_line) = text
        .lines()
        .find(|l| l.trim_start().starts_with("configuration:"))
    else {
        return RuntimeLicense::Unknown;
    };
    if !config_line.contains("--")
        || text
            .lines()
            .filter(|l| l.trim_start().starts_with("configuration:"))
            .count()
            != 1
    {
        return RuntimeLicense::Unknown;
    }
    let has_nonfree =
        config_line.contains("--enable-nonfree") || config_line.contains("--enable-libfdk-aac");
    let has_gpl = config_line.contains("--enable-gpl");
    let has_v3 = config_line.contains("--enable-version3");

    if has_nonfree {
        RuntimeLicense::NonFree
    } else if has_gpl && has_v3 {
        RuntimeLicense::Gpl3OrLater
    } else if has_gpl {
        RuntimeLicense::Gpl2OrLater
    } else if has_v3 {
        RuntimeLicense::Lgpl3OrLater
    } else {
        RuntimeLicense::Lgpl21OrLater
    }
}

/// Queries actual decoders, encoders, container formats and hardware
/// acceleration entries from the discovered `ffmpeg` executable.
pub fn probe_capabilities(
    ffmpeg_path: &Path,
    timeout: Duration,
) -> Result<CodecCapabilities, VideoError> {
    let run_query = |flag: &str| capability_query(ffmpeg_path, timeout, flag);
    Ok(parse_capabilities_tables(
        &run_query("-decoders")?,
        &run_query("-encoders")?,
        &run_query("-formats")?,
        &run_query("-hwaccels")?,
    ))
}

fn capability_query(
    ffmpeg_path: &Path,
    timeout: Duration,
    flag: &str,
) -> Result<String, VideoError> {
    let args = [
        OsString::from("-nostdin"),
        OsString::from("-hide_banner"),
        OsString::from(flag),
    ];
    let out = run_bounded(
        ffmpeg_path,
        &args,
        &format!("capability query {flag}"),
        timeout,
        CAPABILITY_MAX_STDOUT,
        PROBE_MAX_STDERR,
    )?;
    if !out.success {
        return Err(VideoError::ProcessFailed {
            program: ffmpeg_path.display().to_string(),
            status: out.status_code,
            stderr: out.stderr_lossy(),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn validate_desktop(rt: &FfmpegRuntime) -> Result<(), VideoError> {
    validate_pipeline(
        &rt.capabilities,
        &capability_query(&rt.ffmpeg_path, Duration::from_secs(10), "-filters")?,
    )
}

fn validate_pipeline(caps: &CodecCapabilities, filters: &str) -> Result<(), VideoError> {
    let names: BTreeSet<_> = filters
        .lines()
        .filter_map(|line| line.split_whitespace().nth(1))
        .collect();
    if ![
        "scale",
        "format",
        "select",
        "setparams",
        "aresample",
        "transpose",
        "hflip",
        "vflip",
    ]
    .iter()
    .all(|f| names.contains(f))
        || !caps.supports_nut_transport()
        || !["rawvideo", "ffv1"]
            .iter()
            .all(|c| caps.can_encode_video(c) && caps.can_decode_video(c))
        || !Container::ALL.into_iter().any(|c| caps.supports_demuxer(c))
        || caps.available_baseline_profiles(false).is_empty()
    {
        return Err(VideoError::IncompatibleRuntime(
            "Missing video filters, transport or CPU codecs".into(),
        ));
    }
    Ok(())
}

/// Pure parser for FFmpeg `-decoders`, `-encoders`, `-formats`, `-hwaccels`
/// outputs (directly unit-testable across all platforms).
pub fn parse_capabilities_tables(
    decoders_txt: &str,
    encoders_txt: &str,
    formats_txt: &str,
    hwaccels_txt: &str,
) -> CodecCapabilities {
    let mut caps = CodecCapabilities::default();
    parse_codec_table(
        decoders_txt,
        &mut caps.video_decoders,
        &mut caps.audio_decoders,
        None,
    );
    parse_codec_table(
        encoders_txt,
        &mut caps.video_encoders,
        &mut caps.audio_encoders,
        Some(&mut caps.experimental_audio_encoders),
    );
    parse_formats_table(formats_txt, &mut caps.demuxers, &mut caps.muxers);
    parse_hwaccels_table(hwaccels_txt, &mut caps.hwaccels);
    caps.hardware_media = detect_hardware_media_hooks(&caps);
    caps
}

fn parse_codec_table(
    text: &str,
    video: &mut BTreeSet<String>,
    audio: &mut BTreeSet<String>,
    mut experimental_audio: Option<&mut BTreeSet<String>>,
) {
    let mut min_flags_len: Option<usize> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if min_flags_len.is_none() {
            if trimmed.len() >= 6 && trimmed.bytes().all(|b| b == b'-') {
                min_flags_len = Some(trimmed.len());
            }
            continue;
        }
        let required_len = min_flags_len.unwrap();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(flags) = parts.next() else { continue };
        let Some(name) = parts.next() else { continue };
        if flags.len() < required_len {
            continue;
        }
        let name = name.to_ascii_lowercase();
        let flag_bytes = flags.as_bytes();
        match flag_bytes[0] {
            b'V' => {
                video.insert(name);
            }
            b'A' => {
                if flag_bytes.get(3) == Some(&b'X')
                    && let Some(exp) = experimental_audio.as_deref_mut()
                {
                    exp.insert(name.clone());
                }
                audio.insert(name);
            }
            _ => {}
        }
    }
}

fn parse_formats_table(text: &str, demuxers: &mut BTreeSet<String>, muxers: &mut BTreeSet<String>) {
    // FFmpeg 6.x prints a 2-column `--` separator (`D.`, `.E`); FFmpeg 7.0+
    // (including 8.x and 9.1) prints a 3-column `---` separator (`D..`, `.E.`,
    // `..d`). Use the separator width so fixed-width flags such as
    // ` D d avfoundation` never split across whitespace.
    let mut sep_len: Option<usize> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if sep_len.is_none() {
            if trimmed.len() >= 2 && trimmed.bytes().all(|b| b == b'-') {
                sep_len = Some(trimmed.len());
            }
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        let width = sep_len.unwrap();
        let start = usize::from(line.starts_with(' '));
        let end = start + width;
        let (flags, rest) = if line.len() > end
            && line.is_char_boundary(start)
            && line.is_char_boundary(end)
            && line[start..end]
                .bytes()
                .all(|b| matches!(b, b'D' | b'E' | b'd' | b' '))
        {
            (&line[start..end], line[end..].trim_start())
        } else {
            let mut parts = trimmed.split_whitespace();
            let Some(f) = parts.next() else { continue };
            let Some(n) = parts.next() else { continue };
            (f, n)
        };
        let Some(names) = rest.split_whitespace().next() else {
            continue;
        };
        // Skip hardware/virtual I/O devices (`..d`), which are not container formats.
        if flags.contains('d') {
            continue;
        }
        let is_demux = flags.contains('D');
        let is_mux = flags.contains('E');
        if !is_demux && !is_mux {
            continue;
        }
        for name in names.split(',') {
            let n = name.trim().to_ascii_lowercase();
            if n.is_empty() {
                continue;
            }
            if is_demux {
                demuxers.insert(n.clone());
            }
            if is_mux {
                muxers.insert(n);
            }
        }
    }
}

fn parse_hwaccels_table(text: &str, hwaccels: &mut BTreeSet<String>) {
    let mut seen_header = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("Hardware acceleration methods:") {
            seen_header = true;
            continue;
        }
        if seen_header {
            hwaccels.insert(trimmed.to_ascii_lowercase());
        }
    }
}

fn detect_hardware_media_hooks(caps: &CodecCapabilities) -> Vec<HwMediaCapability> {
    struct HwSpec {
        kind: HwAccelKind,
        methods: &'static [&'static str],
        decs: &'static [&'static str],
        encs: &'static [&'static str],
    }

    const SPECS: &[HwSpec] = &[
        HwSpec {
            kind: HwAccelKind::VideoToolbox,
            methods: &["videotoolbox"],
            decs: &["h264", "hevc"],
            encs: &[
                "h264_videotoolbox",
                "hevc_videotoolbox",
                "prores_videotoolbox",
            ],
        },
        HwSpec {
            kind: HwAccelKind::NvidiaNvdecNvenc,
            methods: &["cuda"],
            decs: &["h264_cuvid", "hevc_cuvid", "vp9_cuvid", "av1_cuvid"],
            encs: &["h264_nvenc", "hevc_nvenc", "av1_nvenc"],
        },
        HwSpec {
            kind: HwAccelKind::AmdAmf,
            methods: &["d3d11va", "dxva2", "amf"],
            decs: &["h264_amf", "hevc_amf", "av1_amf"],
            encs: &["h264_amf", "hevc_amf", "av1_amf"],
        },
        HwSpec {
            kind: HwAccelKind::IntelQsv,
            methods: &["qsv"],
            decs: &["h264_qsv", "hevc_qsv", "vp9_qsv", "av1_qsv"],
            encs: &["h264_qsv", "hevc_qsv", "vp9_qsv", "av1_qsv"],
        },
        HwSpec {
            kind: HwAccelKind::VaApi,
            methods: &["vaapi"],
            decs: &[],
            encs: &["h264_vaapi", "hevc_vaapi", "vp9_vaapi", "av1_vaapi"],
        },
    ];

    SPECS
        .iter()
        .map(|spec| {
            let found_methods: Vec<String> = spec
                .methods
                .iter()
                .filter(|m| caps.hwaccels.contains(**m))
                .map(|m| (*m).to_string())
                .collect();
            let found_decs: Vec<String> = spec
                .decs
                .iter()
                .filter(|d| {
                    // For VideoToolbox, hwaccel method is the decoder signal;
                    // for CUVID/QSV/AMF, explicit hw decoders exist.
                    if spec.kind == HwAccelKind::VideoToolbox {
                        caps.hwaccels.contains("videotoolbox") && caps.video_decoders.contains(**d)
                    } else {
                        caps.video_decoders.contains(**d)
                    }
                })
                .map(|d| (*d).to_string())
                .collect();
            let found_encs: Vec<String> = spec
                .encs
                .iter()
                .filter(|e| caps.video_encoders.contains(**e))
                .map(|e| (*e).to_string())
                .collect();

            let status = if !found_methods.is_empty() || !found_encs.is_empty() {
                HwAccelStatus::DetectedUnverified
            } else {
                HwAccelStatus::NotAvailable
            };

            HwMediaCapability {
                kind: spec.kind,
                hwaccel_methods: found_methods,
                decoders: found_decs,
                encoders: found_encs,
                status,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_pipeline_requires_filters_and_cpu_transport() {
        let mut caps = CodecCapabilities::default();
        caps.muxers.extend(["nut".into(), "mp4".into()]);
        caps.demuxers.extend(["nut".into(), "mov".into()]);
        caps.video_encoders
            .extend(["rawvideo".into(), "ffv1".into(), "libx264".into()]);
        caps.video_decoders = caps.video_encoders.clone();
        let filters = "... scale V->V\n... select V->V\n... format V->V\n... setparams V->V\n... aresample A->A\n... transpose V->V\n... hflip V->V\n... vflip V->V";
        assert!(validate_pipeline(&caps, filters).is_ok());
        assert!(validate_pipeline(&caps, &filters.replace("select", "aselect")).is_err());
        caps.video_encoders.remove("ffv1");
        assert!(validate_pipeline(&caps, filters).is_err());
    }

    #[test]
    fn missing_system_tools_return_a_video_error() {
        let empty = tempfile::tempdir().unwrap();
        assert!(matches!(
            discover_in_system_dirs(&[empty.path().to_owned()]),
            Err(VideoError::RuntimeMissing(message)) if message.contains("ffprobe 6+")
        ));
    }

    #[test]
    fn parses_versions_and_license_flags_accurately() {
        let gpl = "ffmpeg version 7.1.1 Copyright (c) 2000-2025 the FFmpeg developers\n\
                   built with Apple clang\n\
                   configuration: --prefix=/opt/homebrew --enable-gpl --enable-libx264 --enable-libvpx\n";
        let v = parse_version_output(gpl, "ffmpeg").unwrap();
        assert_eq!((v.major, v.minor, v.patch), (7, 1, 1));
        assert!(v.is_compatible());
        assert_eq!(parse_license_flags(gpl), RuntimeLicense::Gpl2OrLater);
        assert!(!parse_license_flags(gpl).is_lgpl_compatible());

        let lgpl = "ffmpeg version n8.0.1-1 Copyright (c) 2000-2025\n\
                    configuration: --enable-shared --enable-libvpx --enable-libopenh264\n";
        let v2 = parse_version_output(lgpl, "ffmpeg").unwrap();
        assert_eq!((v2.major, v2.minor, v2.patch), (8, 0, 1));
        assert_eq!(parse_license_flags(lgpl), RuntimeLicense::Lgpl21OrLater);
        assert!(parse_license_flags(lgpl).is_lgpl_compatible());

        let nonfree =
            "ffmpeg version 6.1.1-3ubuntu5\nconfiguration: --enable-gpl --enable-nonfree\n";
        assert_eq!(parse_license_flags(nonfree), RuntimeLicense::NonFree);

        assert_eq!(
            parse_license_flags("configuration: "),
            RuntimeLicense::Unknown
        );
        assert_eq!(
            parse_license_flags("configuration: --enable-libfdk-aac"),
            RuntimeLicense::NonFree
        );
        assert_eq!(
            parse_license_flags(&format!("{gpl}{nonfree}")),
            RuntimeLicense::Unknown
        );
        let old = "ffmpeg version 4.4.2 Copyright\nconfiguration: --enable-shared\n";
        assert!(!parse_version_output(old, "ffmpeg").unwrap().is_compatible());

        let git = "ffmpeg version N-118000-gdeadbeef Copyright\n";
        let vg = parse_version_output(git, "ffmpeg").unwrap();
        assert!(vg.git_snapshot && vg.is_compatible());

        assert!(parse_version_output("not-ffmpeg 1.0", "ffmpeg").is_err());
    }

    #[test]
    fn parses_capabilities_and_resolves_profiles_without_silent_substitution() {
        let decoders = "\
Decoders:
 V..... = Video
 ------
 V....D h264                 H.264 / AVC
 V....D vp9                  Google VP9
 V....D h264_cuvid           Nvidia CUVID H264 decoder
 A....D aac                  AAC
";
        let encoders = "\
Encoders:
 ------
 V....D libx264              libx264 H.264
 V....D libopenh264          OpenH264
 V....D libvpx-vp9           libvpx VP9
 V....D h264_videotoolbox    VideoToolbox H.264
 A....D aac                  AAC
";
        let formats = "\
File formats:
 --
 D  mov,mp4,m4a,3gp,3g2,mj2 QuickTime / MOV
  E mp4             MP4
  E mov             QuickTime
 DE matroska,webm   Matroska / WebM
";
        let hwaccels = "Hardware acceleration methods:\nvideotoolbox\ncuda\n";

        let caps = parse_capabilities_tables(decoders, encoders, formats, hwaccels);
        assert!(caps.can_decode_video("h264"));
        assert!(caps.can_decode_video("vp9"));
        assert!(!caps.can_decode_video("hevc"));
        assert!(caps.supports_muxer(Container::Mp4));
        assert!(caps.supports_muxer(Container::Mov));
        assert!(caps.supports_muxer(Container::Webm));

        let mp4_any = caps.baseline_profile(Container::Mp4, false).unwrap();
        assert_eq!(mp4_any.encoder, "libx264");
        assert!(mp4_any.is_gpl_encoder);

        let mp4_lgpl = caps.baseline_profile(Container::Mp4, true).unwrap();
        assert_eq!(mp4_lgpl.encoder, "libopenh264");
        assert!(!mp4_lgpl.is_gpl_encoder);

        let webm = caps.baseline_profile(Container::Webm, true).unwrap();
        assert_eq!(webm.encoder, "libvpx-vp9");
        assert_eq!(webm.video_codec, "vp9");

        // Hardware hooks are marked DetectedUnverified, never claimed verified.
        let vt = caps
            .hardware_media
            .iter()
            .find(|h| h.kind == HwAccelKind::VideoToolbox)
            .unwrap();
        assert_eq!(vt.status, HwAccelStatus::DetectedUnverified);
        assert!(vt.encoders.contains(&"h264_videotoolbox".to_string()));

        // Missing WebM encoder must fail explicitly rather than falling back to MP4.
        let mut no_webm = caps.clone();
        no_webm.video_encoders.remove("libvpx-vp9");
        assert!(matches!(
            no_webm.baseline_profile(Container::Webm, false),
            Err(VideoError::UnsupportedOutputFormat(_))
        ));
    }

    #[test]
    fn parses_ffmpeg_9_three_column_formats_and_skips_device_rows() {
        // Representative real Homebrew FFmpeg 9.1 output (`---` separator and `..d` device column).
        let decoders = "\
Decoders:
 V..... = Video
 ------
 VFS..D h264                 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10
 V....D vp9                  Google VP9
 V....D libdav1d             dav1d AV1 decoder by VideoLAN (codec av1)
 A....D aac                  AAC (Advanced Audio Coding)
";
        let encoders = "\
Encoders:
 V..... = Video
 ------
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)
 V..... libsvtav1            SVT-AV1(Scalable Video Technology for AV1) encoder (codec av1)
 V....D mpeg4                MPEG-4 part 2
 V....D libvpx               libvpx VP8 (codec vp8)
 V....D libvpx-vp9           libvpx VP9 (codec vp9)
 V....D h264_videotoolbox    VideoToolbox H.264 Encoder (codec h264)
 A....D aac                  AAC (Advanced Audio Coding)
 A..X.D opus                 Opus
 A....D libopus              libopus Opus (codec opus)
 A..X.D vorbis               Vorbis
 A....D flac                 FLAC (Free Lossless Audio Codec)
";
        let formats = "\
Formats:
 D.. = Demuxing supported
 .E. = Muxing supported
 ..d = Is a device
 ---
  Ed audiotoolbox    AudioToolbox output device
 D d avfoundation    AVFoundation input device
 D d lavfi           Libavfilter virtual input device
 D   matroska,webm   Matroska / WebM
  E  mov             QuickTime / MOV
 D   mov,mp4,m4a,3gp,3g2,mj2 QuickTime / MOV
  E  mp4             MP4 (MPEG-4 Part 14)
 DE  nut             NUT
  E  webm            WebM
";
        let hwaccels = "Hardware acceleration methods:\nvideotoolbox\n";

        let caps = parse_capabilities_tables(decoders, encoders, formats, hwaccels);
        assert!(caps.supports_demuxer(Container::Mp4));
        assert!(caps.supports_demuxer(Container::Mov));
        assert!(caps.supports_demuxer(Container::Webm));
        assert!(caps.supports_muxer(Container::Mp4));
        assert!(caps.supports_muxer(Container::Mov));
        assert!(caps.supports_muxer(Container::Webm));
        assert!(caps.supports_nut_transport());
        assert!(caps.can_encode_audio_stable("aac"));
        assert!(caps.can_encode_audio_stable("libopus"));
        assert!(caps.can_encode_audio_stable("flac"));
        assert!(caps.can_encode_audio("opus"));
        assert!(!caps.can_encode_audio_stable("opus"));
        assert!(!caps.can_encode_audio_stable("vorbis"));

        // Device entries (`..d`) must not pollute container muxer/demuxer sets.
        assert!(!caps.demuxers.contains("avfoundation"));
        assert!(!caps.demuxers.contains("lavfi"));
        assert!(!caps.demuxers.contains("d"));
        assert!(!caps.muxers.contains("audiotoolbox"));

        // Default profiles resolve all three containers cleanly.
        let profiles = caps.available_baseline_profiles(false);
        assert_eq!(profiles.len(), 3);
        assert_eq!(profiles[0].container, Container::Mp4);
        assert_eq!(profiles[0].encoder, "libx264");
        assert_eq!(profiles[1].container, Container::Mov);
        assert_eq!(profiles[1].encoder, "libx264");
        assert_eq!(profiles[2].container, Container::Webm);
        assert_eq!(profiles[2].encoder, "libvpx-vp9");

        // LGPL preference skips GPL-only libx264 and selects LGPL/BSD encoders.
        let lgpl_mp4 = caps.baseline_profile(Container::Mp4, true).unwrap();
        assert_eq!(lgpl_mp4.encoder, "libsvtav1");
        assert!(!lgpl_mp4.is_gpl_encoder);
        let lgpl_mov = caps.baseline_profile(Container::Mov, true).unwrap();
        assert_eq!(lgpl_mov.encoder, "mpeg4");
        assert!(!lgpl_mov.is_gpl_encoder);
        let lgpl_webm = caps.baseline_profile(Container::Webm, true).unwrap();
        assert_eq!(lgpl_webm.encoder, "libvpx-vp9");
        assert!(!lgpl_webm.is_gpl_encoder);
    }

    #[test]
    fn rejects_untrusted_relative_overrides_and_cwd_search() {
        let cfg = DiscoveryConfig {
            ffmpeg_override: Some(OsString::from("./ffmpeg")),
            ffprobe_override: None,
            bundled_roots: vec![],
            search_system_paths: false,
            probe_timeout: Duration::from_secs(2),
        };
        assert!(matches!(
            discover_runtime(&cfg),
            Err(VideoError::UntrustedExecutable(_))
        ));

        let cwd = env::current_dir().unwrap();
        assert!(!is_trusted_search_dir(&cwd));
        assert!(!is_trusted_search_dir(Path::new(".")));
        assert!(!is_trusted_search_dir(&env::temp_dir()));
    }
}
