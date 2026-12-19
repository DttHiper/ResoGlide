//! FFmpeg build tables are hints. Only a finished process and verified output
//! establish execution. No inference device or model runtime is consulted here.
use super::{
    CodecCapabilities, Container, EncodingProfile, HwAccelKind as Kind, MediaAccelMode as Mode,
    VideoError, VideoStreamInfo,
};
use Kind::*;

fn backends(os: &str, arch: &str) -> &'static [Kind] {
    match (os, arch) {
        ("macos", "aarch64") => &[VideoToolbox],
        ("windows", "x86_64") => &[NvidiaNvdecNvenc, IntelQsv, AmdAmf],
        ("linux", "x86_64") => &[NvidiaNvdecNvenc, IntelQsv, VaApi, AmdAmf],
        _ => &[],
    }
}

impl Kind {
    pub fn decoder_method(self) -> &'static str {
        self.surface().0
    }

    pub(crate) fn surface(self) -> (&'static str, &'static str) {
        match self {
            VideoToolbox => ("videotoolbox", "videotoolbox_vld"),
            NvidiaNvdecNvenc => ("cuda", "cuda"),
            AmdAmf => ("d3d11va", "d3d11"),
            IntelQsv => ("qsv", "qsv"),
            VaApi => ("vaapi", "vaapi"),
        }
    }

    pub fn encoder(self) -> &'static str {
        match self {
            VideoToolbox => "h264_videotoolbox",
            NvidiaNvdecNvenc => "h264_nvenc",
            AmdAmf => "h264_amf",
            IntelQsv => "h264_qsv",
            VaApi => "h264_vaapi",
        }
    }

    pub(crate) fn device(self) -> &'static [&'static str] {
        match self {
            IntelQsv => &["-init_hw_device", "qsv=px:hw", "-filter_hw_device", "px"],
            VaApi => &["-init_hw_device", "vaapi=px", "-filter_hw_device", "px"],
            _ => &[],
        }
    }
}

impl Mode {
    fn candidates(self) -> impl Iterator<Item = Kind> {
        backends(std::env::consts::OS, std::env::consts::ARCH)
            .iter()
            .copied()
            .filter(move |&k| self == Self::Automatic || self == Self::PreferHardware(k))
    }

    /// Potential methods for this stream. No driver has been initialized yet.
    pub fn decoders(self, caps: &CodecCapabilities, v: &VideoStreamInfo) -> Vec<Kind> {
        if !matches!(v.codec_name.as_str(), "h264" | "hevc")
            || v.pixel_format != "yuv420p"
            || v.bit_depth != 8
            || v.rotation_degrees != 0
            || v.exact_frame_count.is_none()
            || v.color.is_hdr
            || v.field_order.is_interlaced()
            || v.color.color_range.as_deref() == Some("pc")
            || !caps.video_decoders.contains(&v.codec_name)
        {
            return vec![];
        }
        self.candidates()
            .filter(|&k| {
                caps.hwaccels.contains(k.surface().0)
                    && (k != IntelQsv
                        || caps
                            .video_decoders
                            .contains(&format!("{}_qsv", v.codec_name)))
                    && (k != AmdAmf || cfg!(target_os = "windows"))
            })
            .collect()
    }

    pub fn encoders(self, caps: &CodecCapabilities, p: &EncodingProfile) -> Vec<Kind> {
        if !matches!(p.container, Container::Mp4 | Container::Mov)
            || !caps.supports_muxer(p.container)
            || p.video_codec != "h264"
            || p.output_pix_fmt != "yuv420p"
            || !matches!(p.encoder.as_str(), "libx264" | "libopenh264")
        {
            return vec![];
        }
        self.candidates()
            .filter(|k| caps.can_encode_video(k.encoder()))
            .collect()
    }
}

pub(crate) fn retryable(e: &VideoError) -> bool {
    matches!(
        e,
        VideoError::ProcessFailed { .. }
            | VideoError::VerificationFailed(_)
            | VideoError::BrokenPipe(_)
            | VideoError::Timeout { .. }
            | VideoError::PrematureEof { .. }
    ) || matches!(e,VideoError::Io(err) if err.kind()==std::io::ErrorKind::BrokenPipe)
}

// Keep the manifest's software profile intact. Rebuild options for each
// attempt instead of forwarding x264 CRF or preset arguments to other codecs.
pub(crate) fn profile(
    base: &EncodingProfile,
    kind: Option<Kind>,
    v: &VideoStreamInfo,
) -> EncodingProfile {
    let mut p = base.clone();
    if let Some(k) = kind {
        p.encoder = k.encoder().into();
        p.is_gpl_encoder = false;
        let quality: &[&str] = match k {
            VideoToolbox => &["-allow_sw", "0", "-q:v", "75"],
            NvidiaNvdecNvenc => &["-rc", "vbr", "-cq", "18", "-b:v", "0"],
            IntelQsv => &["-global_quality", "18"],
            AmdAmf => &["-rc", "cqp", "-qp_i", "18", "-qp_p", "20"],
            VaApi => &["-qp", "18"],
        };
        p.extra_args = ["-bf", "0", "-movflags", "+faststart"]
            .iter()
            .chain(quality)
            .map(|s| s.to_string())
            .collect();
        p.output_pix_fmt = if k == VaApi { "vaapi" } else { "nv12" }.into();
    }
    if base.extra_args.iter().any(|a| {
        matches!(
            a.as_str(),
            "-vf"
                | "-filter:v"
                | "-colorspace"
                | "-color_range"
                | "-color_primaries"
                | "-color_trc"
        )
    }) {
        return p;
    }
    let mut filters = vec![];
    let c = &v.color;
    if p.video_codec == "h264" && matches!(base.output_pix_fmt.as_str(), "yuv420p") {
        if let Some(matrix @ ("bt709" | "bt470bg" | "smpte170m")) = c.color_space.as_deref() {
            let range = if c.color_range.as_deref() == Some("pc") {
                "pc"
            } else {
                "tv"
            };
            filters.push(format!("scale=out_color_matrix={matrix}:out_range={range}"));
            p.extra_args
                .extend(["-colorspace", matrix, "-color_range", range].map(String::from));
        }
        // RGB NUT carries no transfer or primaries. FFmpeg 9 can override
        // encoder options with unspecified frame tags after scaling.
        let mut tags = Vec::new();
        for (key, tag) in [
            ("-color_primaries", &c.color_primaries),
            ("-color_trc", &c.color_transfer),
        ] {
            if let Some(value @ ("bt709" | "smpte170m" | "bt470bg" | "iec61966-2-1")) =
                tag.as_deref()
            {
                tags.push(format!("{}={value}", &key[1..]));
                p.extra_args.extend([key, value].map(String::from));
            }
        }
        if !tags.is_empty() {
            filters.push(format!("setparams={}", tags.join(":")));
        }
    }
    if kind == Some(VaApi) {
        filters.push("format=nv12,hwupload".into());
    }
    if !filters.is_empty() {
        p.extra_args.extend(["-vf".into(), filters.join(",")]);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn platform_matrix_is_explicit() {
        assert_eq!(backends("macos", "aarch64"), [VideoToolbox]);
        assert!(backends("macos", "x86_64").is_empty());
        assert_eq!(
            backends("windows", "x86_64"),
            [NvidiaNvdecNvenc, IntelQsv, AmdAmf]
        );
        assert_eq!(
            backends("linux", "x86_64"),
            [NvidiaNvdecNvenc, IntelQsv, VaApi, AmdAmf]
        );
        assert!(backends("linux", "aarch64").is_empty());
    }
    #[test]
    fn require_device_frames_before_downloading_for_a_resumed_decode() {
        use crate::video::{
            FrameFormat, Rational, StreamTransport, stream::build_decode_args_with_start_frame,
        };
        for (kind, method, surface) in [
            (VideoToolbox, "videotoolbox", "videotoolbox_vld"),
            (NvidiaNvdecNvenc, "cuda", "cuda"),
            (AmdAmf, "d3d11va", "d3d11"),
            (IntelQsv, "qsv", "qsv"),
            (VaApi, "vaapi", "vaapi"),
        ] {
            let args = build_decode_args_with_start_frame(
                std::path::Path::new("clip.mov"),
                0,
                FrameFormat::rgb24(320, 192),
                Rational { num: 1, den: 30000 },
                Mode::PreferHardware(kind),
                StreamTransport::Nut,
                5,
            );
            let value = |key: &str| {
                args[args.iter().position(|s| s == key).unwrap() + 1]
                    .to_str()
                    .unwrap()
            };
            assert_eq!(value("-hwaccel"), method);
            assert_eq!(value("-hwaccel_output_format"), surface);
            assert_eq!(value("-vf"), r"hwdownload,format=nv12,select=gte(n\,4)");
            if kind == IntelQsv {
                assert_eq!(value("-init_hw_device"), "qsv=px:hw");
            }
            if kind == VaApi {
                assert_eq!(value("-hwaccel_device"), "px");
            }
        }
    }

    #[test]
    fn advertised_encoder_needs_compatible_baseline() {
        let mut caps = CodecCapabilities::default();
        caps.muxers.insert("mp4".into());
        caps.video_encoders.insert("libx264".into());
        let mut p = caps.baseline_profile(Container::Mp4, false).unwrap();
        assert!(Mode::Automatic.encoders(&caps, &p).is_empty());
        for k in Mode::Automatic.candidates() {
            caps.video_encoders.insert(k.encoder().into());
        }
        assert_eq!(
            Mode::Automatic.encoders(&caps, &p),
            Mode::Automatic.candidates().collect::<Vec<_>>()
        );
        assert!(Mode::CpuOnly.encoders(&caps, &p).is_empty());
        p.output_pix_fmt = "yuv420p10le".into();
        assert!(Mode::Automatic.encoders(&caps, &p).is_empty());
        p.container = Container::Webm;
        p.output_pix_fmt = "yuv420p".into();
        assert!(Mode::Automatic.encoders(&caps, &p).is_empty());
        assert!(!retryable(&VideoError::Cancelled));
    }
}
