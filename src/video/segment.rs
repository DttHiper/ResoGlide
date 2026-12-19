//! Lossless, timestamp-preserving checkpoint segment writer and reader (M4.4).
//!
//! Design properties:
//! - Preserves exact 8-bit `Rgb24` pixels without lossy intermediate encoding
//!   or cumulative quality degradation (`CheckpointCodec::Ffv1Nut` using
//!   FFmpeg's LGPL-2.1 FFV1 `bgr0` intra-only codec with slice CRCs inside NUT,
//!   or pure-Rust `CheckpointCodec::RawNut` fallback when FFV1 is unavailable).
//! - Preserves exact rational `time_base` and 64-bit integer `pts` across
//!   segment boundaries without gaps, drift or VFR-to-CFR conversion.
//! - Writes into a private sibling `.seg_*.nut.tmp` file, syncs, hashes with
//!   SHA-256, checks cancellation and atomically persists to `seg_XXXXXX.nut`.

use crate::video::{
    FrameFormat, FrameTimestamp, Rational, VideoError, VideoFrame, VideoLimits, check_cancelled,
    checkpoint::{CheckpointCodec, CompletedSegment, sha256_file_streaming, unix_now_ms},
    nut::{NutFrameReader, NutFrameWriter},
    process::{ChildGuard, safe_input_arg},
    runtime::{CodecCapabilities, FfmpegRuntime},
    workspace::VideoWorkspace,
};
use std::{
    ffi::OsString,
    fs::{self, File},
    io::{BufReader, BufWriter, ErrorKind, Write},
    path::Path,
    process::{ChildStdin, ChildStdout, Stdio},
};
use tempfile::NamedTempFile;

/// Selects the lossless checkpoint segment codec supported by `caps`.
/// Requires NUT muxing and demuxing so exact rational timestamps are preserved.
pub fn select_checkpoint_codec(
    caps: &CodecCapabilities,
    preferred: Option<CheckpointCodec>,
) -> Result<CheckpointCodec, VideoError> {
    if !caps.supports_nut_transport() {
        return Err(VideoError::UnsupportedRecovery(
            "Checkpointed video recovery requires FFmpeg NUT muxer and demuxer support to preserve exact rational timestamps"
                .into(),
        ));
    }
    let has_ffv1 = caps.can_encode_video("ffv1") && caps.can_decode_video("ffv1");
    match preferred {
        Some(CheckpointCodec::Ffv1Nut) => {
            if has_ffv1 {
                Ok(CheckpointCodec::Ffv1Nut)
            } else {
                Err(VideoError::UnsupportedRecovery(
                    "Requested lossless FFV1-in-NUT checkpoint codec is not supported by installed FFmpeg"
                        .into(),
                ))
            }
        }
        Some(CheckpointCodec::RawNut) => Ok(CheckpointCodec::RawNut),
        None => {
            if has_ffv1 {
                Ok(CheckpointCodec::Ffv1Nut)
            } else {
                Ok(CheckpointCodec::RawNut)
            }
        }
    }
}

enum SegmentWriterInner {
    Ffv1 {
        writer: Option<NutFrameWriter<ChildStdin>>,
        guard: ChildGuard,
        temp_file: Option<NamedTempFile>,
    },
    Raw {
        writer: Option<NutFrameWriter<BufWriter<File>>>,
        temp_file: Option<NamedTempFile>,
    },
}

/// Streams enhanced frames into one bounded, lossless checkpoint segment.
pub struct SegmentWriter {
    inner: SegmentWriterInner,
    segment_index: u32,
    start_frame_index: u64,
    codec: CheckpointCodec,
    format: FrameFormat,
    time_base: Rational,
    limits: VideoLimits,
    frames_written: u64,
    first_pts: Option<i64>,
    last_pts: Option<i64>,
    last_duration_ticks: Option<i64>,
    boundary_input_frame_sha256: Option<String>,
}

impl SegmentWriter {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        runtime: &FfmpegRuntime,
        job_dir: &Path,
        segment_index: u32,
        start_frame_index: u64,
        format: FrameFormat,
        time_base: Rational,
        codec: CheckpointCodec,
        limits: &VideoLimits,
    ) -> Result<Self, VideoError> {
        check_cancelled()?;
        format.validate(limits)?;
        if !time_base.is_valid() {
            return Err(VideoError::InvalidTiming(format!(
                "Segment writer requires a positive rational time_base, got {time_base}"
            )));
        }
        let normalized_tb = time_base.reduce();

        let temp_file = tempfile::Builder::new()
            .prefix(&format!(".seg_{segment_index:06}-"))
            .suffix(".nut.tmp")
            .tempfile_in(job_dir)?;

        let inner = match codec {
            CheckpointCodec::Ffv1Nut => {
                let args = build_ffv1_segment_encode_args(normalized_tb, temp_file.path());
                let mut cmd = super::process::media_command(&runtime.ffmpeg_path);
                cmd.args(&args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());

                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }

                let child = cmd.spawn().map_err(|e| {
                    if e.kind() == ErrorKind::NotFound {
                        VideoError::RuntimeMissing(format!(
                            "{}: {e}",
                            runtime.ffmpeg_path.display()
                        ))
                    } else {
                        VideoError::Io(e)
                    }
                })?;

                let mut guard =
                    ChildGuard::new("ffmpeg segment encode", child, limits.max_stderr_bytes);
                let stdin = guard.take_stdin().ok_or_else(|| {
                    VideoError::Io(std::io::Error::other(
                        "Missing stdin pipe on ffmpeg segment encoder",
                    ))
                })?;
                let writer = NutFrameWriter::new(stdin, format, normalized_tb, limits)?;
                SegmentWriterInner::Ffv1 {
                    writer: Some(writer),
                    guard,
                    temp_file: Some(temp_file),
                }
            }
            CheckpointCodec::RawNut => {
                let file_handle = temp_file.as_file().try_clone()?;
                let writer = NutFrameWriter::new(
                    BufWriter::with_capacity(256 * 1024, file_handle),
                    format,
                    normalized_tb,
                    limits,
                )?;
                SegmentWriterInner::Raw {
                    writer: Some(writer),
                    temp_file: Some(temp_file),
                }
            }
        };

        Ok(Self {
            inner,
            segment_index,
            start_frame_index,
            codec,
            format,
            time_base: normalized_tb,
            limits: limits.clone(),
            frames_written: 0,
            first_pts: None,
            last_pts: None,
            last_duration_ticks: None,
            boundary_input_frame_sha256: None,
        })
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// Writes one enhanced frame into the active checkpoint segment, preserving
    /// its exact rational presentation timestamp while using segment-local
    /// sequential frame indexing (`0..count`) for the segment NUT container.
    pub fn write_frame(
        &mut self,
        frame: &VideoFrame,
        boundary_input_sha256: Option<String>,
    ) -> Result<(), VideoError> {
        check_cancelled()?;
        if frame.format != self.format {
            return Err(VideoError::FrameContract(format!(
                "Segment writer expected {}x{} {:?}, got {}x{} {:?}",
                self.format.width,
                self.format.height,
                self.format.pixel_format,
                frame.format.width,
                frame.format.height,
                frame.format.pixel_format
            )));
        }
        let raw_pts = frame.timestamp.pts.ok_or_else(|| {
            VideoError::InvalidTiming(format!(
                "Frame {} is missing presentation timestamp required for checkpoint segment",
                frame.timestamp.index
            ))
        })?;
        let pts = if frame.timestamp.time_base == self.time_base {
            raw_pts
        } else {
            Rational::rescale_q(raw_pts, frame.timestamp.time_base, self.time_base).ok_or_else(
                || {
                    VideoError::InvalidTiming(format!(
                        "Failed to rescale frame {} PTS from {} to {}",
                        frame.timestamp.index, frame.timestamp.time_base, self.time_base
                    ))
                },
            )?
        };
        let duration_ticks = frame.timestamp.duration_ticks.and_then(|d| {
            if frame.timestamp.time_base == self.time_base {
                Some(d)
            } else {
                Rational::rescale_q(d, frame.timestamp.time_base, self.time_base)
            }
        });

        let local_ts = FrameTimestamp::from_pts(
            self.frames_written,
            Some(pts),
            self.time_base,
            duration_ticks,
        );

        match &mut self.inner {
            SegmentWriterInner::Ffv1 { writer, guard, .. } => {
                let Some(w) = writer.as_mut() else {
                    return Err(VideoError::BrokenPipe(
                        "Segment encoder pipe is already closed".into(),
                    ));
                };
                guard.arm_io_deadline(self.limits.io_timeout);
                let res = w.write_frame_parts(frame.format, local_ts, &frame.data);
                guard.disarm_io_deadline();

                if guard.was_cancelled() || crate::is_cancelled() {
                    *writer = None;
                    let _ = guard.terminate();
                    return Err(VideoError::Cancelled);
                }
                if guard.was_timed_out() {
                    *writer = None;
                    let _ = guard.terminate();
                    return Err(VideoError::Timeout {
                        operation: "checkpoint segment write".into(),
                        timeout_ms: self.limits.io_timeout.as_millis().min(u64::MAX as u128) as u64,
                    });
                }
                if let Err(err) = res {
                    *writer = None;
                    let stderr = guard.terminate();
                    return match err {
                        VideoError::BrokenPipe(msg) if !stderr.trim().is_empty() => {
                            Err(VideoError::BrokenPipe(format!(
                                "{msg}; ffmpeg stderr: {}",
                                stderr.trim()
                            )))
                        }
                        other => Err(other),
                    };
                }
            }
            SegmentWriterInner::Raw { writer, .. } => {
                let Some(w) = writer.as_mut() else {
                    return Err(VideoError::BrokenPipe(
                        "Raw segment writer is already closed".into(),
                    ));
                };
                w.write_frame_parts(frame.format, local_ts, &frame.data)?;
            }
        }

        if self.first_pts.is_none() {
            self.first_pts = Some(pts);
        }
        self.last_pts = Some(pts);
        if let Some(d) = duration_ticks.filter(|&d| d > 0) {
            self.last_duration_ticks = Some(d);
        }
        if boundary_input_sha256.is_some() {
            self.boundary_input_frame_sha256 = boundary_input_sha256;
        }
        self.frames_written += 1;
        Ok(())
    }

    /// Finalizes the segment, checks cancellation, syncs and hashes the
    /// temporary segment file, and atomically persists it as
    /// `seg_XXXXXX.nut` inside `job_dir`.
    pub fn commit(
        mut self,
        job_dir: &Path,
        provider: &str,
    ) -> Result<CompletedSegment, VideoError> {
        if self.frames_written == 0 {
            return Err(VideoError::FrameContract(
                "Cannot commit an empty checkpoint segment".into(),
            ));
        }

        let temp_file = match &mut self.inner {
            SegmentWriterInner::Ffv1 {
                writer,
                guard,
                temp_file,
            } => {
                let w = writer.take().ok_or_else(|| {
                    VideoError::FrameContract("Segment writer already finalized".into())
                })?;
                let (stdin, ..) = w.into_inner_with_stats()?;
                drop(stdin);
                let (code, success, stderr) = guard
                    .wait_with_timeout("checkpoint segment finalize", self.limits.io_timeout)?;
                if !success {
                    return Err(VideoError::ProcessFailed {
                        program: guard.program().to_string(),
                        status: code,
                        stderr,
                    });
                }
                temp_file.take().ok_or_else(|| {
                    VideoError::Io(std::io::Error::other("Temporary segment file missing"))
                })?
            }
            SegmentWriterInner::Raw { writer, temp_file } => {
                let w = writer.take().ok_or_else(|| {
                    VideoError::FrameContract("Raw segment writer already finalized".into())
                })?;
                let (mut buf_writer, ..) = w.into_inner_with_stats()?;
                buf_writer.flush()?;
                drop(buf_writer);
                temp_file.take().ok_or_else(|| {
                    VideoError::Io(std::io::Error::other("Temporary segment file missing"))
                })?
            }
        };

        // Respect cancellation before persisting the segment to its final name.
        check_cancelled()?;
        temp_file.as_file().sync_all()?;

        let (sha256, byte_size) = sha256_file_streaming(temp_file.path())?;
        if byte_size == 0 {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Checkpoint segment {} produced an empty file",
                self.segment_index
            )));
        }

        check_cancelled()?;
        let relative_path = format!(
            "seg_{:06}.{}",
            self.segment_index,
            self.codec.file_extension()
        );
        let final_path = VideoWorkspace::safe_join_file(job_dir, &relative_path)?;
        // Remove any stale unreferenced segment file before atomic persist.
        if final_path.exists() {
            let _ = fs::remove_file(&final_path);
        }
        temp_file
            .persist(&final_path)
            .map_err(|e| VideoError::Io(e.error))?;

        let (Some(first_pts), Some(last_pts)) = (self.first_pts, self.last_pts) else {
            return Err(VideoError::InvalidTiming(
                "Committed checkpoint segment lacked valid PTS bounds".into(),
            ));
        };

        Ok(CompletedSegment {
            segment_index: self.segment_index,
            relative_path,
            codec: self.codec,
            start_frame_index: self.start_frame_index,
            frame_count: self.frames_written,
            first_pts,
            last_pts,
            last_duration_ticks: self.last_duration_ticks,
            time_base: self.time_base,
            byte_size,
            sha256,
            boundary_input_frame_sha256: self.boundary_input_frame_sha256,
            provider: provider.to_string(),
            completed_at_ms: unix_now_ms(),
        })
    }
}

enum SegmentReaderInner {
    Ffv1 {
        reader: Option<Box<NutFrameReader<BufReader<ChildStdout>>>>,
        guard: ChildGuard,
    },
    Raw {
        reader: Box<NutFrameReader<BufReader<File>>>,
    },
}

/// Streams verified lossless frames back out of a committed checkpoint segment
/// for single-pass final encoding and audio muxing.
pub struct SegmentReader {
    inner: SegmentReaderInner,
    expected_frame_count: u64,
    frames_read: u64,
    limits: VideoLimits,
}

impl SegmentReader {
    pub fn open(
        runtime: &FfmpegRuntime,
        job_dir: &Path,
        segment: &CompletedSegment,
        format: FrameFormat,
        limits: &VideoLimits,
    ) -> Result<Self, VideoError> {
        check_cancelled()?;
        format.validate(limits)?;
        let seg_path = VideoWorkspace::safe_join_file(job_dir, &segment.relative_path)?;
        let meta = fs::symlink_metadata(&seg_path)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Checkpoint segment '{}' is missing or not a regular file",
                seg_path.display()
            )));
        }

        let inner = match segment.codec {
            CheckpointCodec::Ffv1Nut => {
                let args = build_ffv1_segment_decode_args(&seg_path, segment.time_base);
                let mut cmd = super::process::media_command(&runtime.ffmpeg_path);
                cmd.args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());

                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }

                let child = cmd.spawn().map_err(|e| {
                    if e.kind() == ErrorKind::NotFound {
                        VideoError::RuntimeMissing(format!(
                            "{}: {e}",
                            runtime.ffmpeg_path.display()
                        ))
                    } else {
                        VideoError::Io(e)
                    }
                })?;

                let mut guard =
                    ChildGuard::new("ffmpeg segment decode", child, limits.max_stderr_bytes);
                let stdout = guard.take_stdout().ok_or_else(|| {
                    VideoError::Io(std::io::Error::other(
                        "Missing stdout pipe on ffmpeg segment decoder",
                    ))
                })?;
                let reader = Box::new(NutFrameReader::new(
                    BufReader::with_capacity(256 * 1024, stdout),
                    format,
                    Some(segment.time_base),
                    limits,
                )?);
                SegmentReaderInner::Ffv1 {
                    reader: Some(reader),
                    guard,
                }
            }
            CheckpointCodec::RawNut => {
                let file = File::open(&seg_path)?;
                let reader = Box::new(NutFrameReader::new(
                    BufReader::with_capacity(256 * 1024, file),
                    format,
                    Some(segment.time_base),
                    limits,
                )?);
                SegmentReaderInner::Raw { reader }
            }
        };

        Ok(Self {
            inner,
            expected_frame_count: segment.frame_count,
            frames_read: 0,
            limits: limits.clone(),
        })
    }

    pub fn next_frame(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        let mut buf = Vec::new();
        self.next_frame_into(&mut buf)
    }

    pub fn next_frame_into(
        &mut self,
        reuse: &mut Vec<u8>,
    ) -> Result<Option<VideoFrame>, VideoError> {
        check_cancelled()?;
        let res = match &mut self.inner {
            SegmentReaderInner::Ffv1 { reader, guard } => {
                let Some(r) = reader.as_mut() else {
                    return Ok(None);
                };
                guard.arm_io_deadline(self.limits.io_timeout);
                let frame_res = r.next_frame_into(reuse);
                guard.disarm_io_deadline();

                if guard.was_cancelled() || crate::is_cancelled() {
                    *reader = None;
                    let _ = guard.terminate();
                    return Err(VideoError::Cancelled);
                }
                if guard.was_timed_out() {
                    *reader = None;
                    let _ = guard.terminate();
                    return Err(VideoError::Timeout {
                        operation: "checkpoint segment read".into(),
                        timeout_ms: self.limits.io_timeout.as_millis().min(u64::MAX as u128) as u64,
                    });
                }
                frame_res
            }
            SegmentReaderInner::Raw { reader } => reader.next_frame_into(reuse),
        };

        match res {
            Ok(Some(frame)) => {
                self.frames_read += 1;
                Ok(Some(frame))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                if let SegmentReaderInner::Ffv1 { reader, guard } = &mut self.inner {
                    *reader = None;
                    let _ = guard.terminate();
                }
                Err(err)
            }
        }
    }

    pub fn finish(mut self) -> Result<u64, VideoError> {
        if let SegmentReaderInner::Ffv1 { reader, guard } = &mut self.inner {
            *reader = None;
            let (code, success, stderr) = guard
                .wait_with_timeout("checkpoint segment read finalize", self.limits.io_timeout)?;
            if !success {
                return Err(VideoError::ProcessFailed {
                    program: guard.program().to_string(),
                    status: code,
                    stderr,
                });
            }
        }
        if self.frames_read != self.expected_frame_count {
            return Err(VideoError::CorruptCheckpoint(format!(
                "Checkpoint segment yielded {} frames, expected {}",
                self.frames_read, self.expected_frame_count
            )));
        }
        Ok(self.frames_read)
    }
}

fn build_ffv1_segment_encode_args(time_base: Rational, temp_path: &Path) -> Vec<OsString> {
    vec![
        OsString::from("-nostdin"),
        OsString::from("-hide_banner"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-y"),
        OsString::from("-protocol_whitelist"),
        OsString::from("pipe,file"),
        OsString::from("-f"),
        OsString::from("nut"),
        OsString::from("-i"),
        OsString::from("pipe:0"),
        OsString::from("-map"),
        OsString::from("0:v:0"),
        OsString::from("-an"),
        OsString::from("-sn"),
        OsString::from("-dn"),
        OsString::from("-fps_mode"),
        OsString::from("passthrough"),
        OsString::from("-copyts"),
        OsString::from("-enc_time_base:v"),
        OsString::from(time_base.reduce().to_string()),
        OsString::from("-c:v"),
        OsString::from("ffv1"),
        OsString::from("-level"),
        OsString::from("3"),
        OsString::from("-g"),
        OsString::from("1"),
        OsString::from("-slicecrc"),
        OsString::from("1"),
        OsString::from("-pix_fmt"),
        OsString::from("bgr0"),
        OsString::from("-f"),
        OsString::from("nut"),
        temp_path.as_os_str().to_os_string(),
    ]
}

fn build_ffv1_segment_decode_args(seg_path: &Path, time_base: Rational) -> Vec<OsString> {
    vec![
        OsString::from("-nostdin"),
        OsString::from("-hide_banner"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-protocol_whitelist"),
        OsString::from("file"),
        OsString::from("-copyts"),
        OsString::from("-i"),
        safe_input_arg(seg_path),
        OsString::from("-map"),
        OsString::from("0:v:0"),
        OsString::from("-an"),
        OsString::from("-sn"),
        OsString::from("-dn"),
        OsString::from("-fps_mode"),
        OsString::from("passthrough"),
        OsString::from("-enc_time_base:v"),
        OsString::from(time_base.reduce().to_string()),
        OsString::from("-c:v"),
        OsString::from("rawvideo"),
        OsString::from("-pix_fmt"),
        OsString::from("rgb24"),
        OsString::from("-f"),
        OsString::from("nut"),
        OsString::from("pipe:1"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{DiscoveryConfig, discover_runtime};

    fn test_frame(w: u32, h: u32, idx: u64, pts: i64, tb: Rational) -> VideoFrame {
        let fmt = FrameFormat::rgb24(w, h);
        let mut data = vec![0u8; fmt.byte_len().unwrap()];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 3) as usize;
                data[off] = ((x * 13 + idx as u32 * 41) % 256) as u8;
                data[off + 1] = ((y * 17 + idx as u32 * 29) % 256) as u8;
                data[off + 2] = ((x + y + idx as u32 * 53) % 256) as u8;
            }
        }
        VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(idx, Some(pts), tb, None),
            data,
        )
        .unwrap()
    }

    #[test]
    fn raw_nut_segment_roundtrip_is_bit_exact_with_vfr_timestamps() {
        let tmp = tempfile::tempdir().unwrap();
        let limits = VideoLimits::default();
        let rt = match discover_runtime(&DiscoveryConfig::default()) {
            Ok(r) => r,
            Err(_) => {
                // Construct minimal dummy runtime for pure-Rust RawNut path.
                let mut caps = CodecCapabilities::default();
                caps.muxers.insert("nut".into());
                caps.demuxers.insert("nut".into());
                FfmpegRuntime {
                    ffmpeg_path: tmp.path().join("ffmpeg"),
                    ffprobe_path: tmp.path().join("ffprobe"),
                    origin: crate::video::RuntimeOrigin::TrustedSystem,
                    ffmpeg_version: crate::video::Version {
                        major: 7,
                        minor: 0,
                        patch: 0,
                        git_snapshot: false,
                        raw: "7.0.0".into(),
                    },
                    ffprobe_version: crate::video::Version {
                        major: 7,
                        minor: 0,
                        patch: 0,
                        git_snapshot: false,
                        raw: "7.0.0".into(),
                    },
                    license: crate::video::RuntimeLicense::Lgpl21OrLater,
                    capabilities: caps,
                }
            }
        };

        let tb = Rational::new(1, 1000).unwrap();
        let fmt = FrameFormat::rgb24(32, 24);
        let pts_list = [120i64, 160, 320, 370, 570];
        let input_frames: Vec<_> = pts_list
            .iter()
            .enumerate()
            .map(|(i, &pts)| test_frame(32, 24, i as u64, pts, tb))
            .collect();

        let mut writer = SegmentWriter::open(
            &rt,
            tmp.path(),
            0,
            0,
            fmt,
            tb,
            CheckpointCodec::RawNut,
            &limits,
        )
        .unwrap();
        for f in &input_frames {
            writer.write_frame(f, None).unwrap();
        }
        let seg = writer.commit(tmp.path(), "CPU").unwrap();
        assert_eq!(seg.frame_count, 5);
        assert_eq!(seg.first_pts, 120);
        assert_eq!(seg.last_pts, 570);

        let mut reader = SegmentReader::open(&rt, tmp.path(), &seg, fmt, &limits).unwrap();
        let mut out_frames = Vec::new();
        while let Some(f) = reader.next_frame().unwrap() {
            out_frames.push(f);
        }
        assert_eq!(reader.finish().unwrap(), 5);
        for (a, b) in input_frames.iter().zip(out_frames.iter()) {
            assert_eq!(a.data, b.data, "RawNut must be bit-exact");
            assert_eq!(a.timestamp.pts, b.timestamp.pts, "VFR PTS must be exact");
        }
    }

    #[test]
    fn ffv1_nut_segment_roundtrip_is_bit_exact_if_ffmpeg_available() {
        let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
            return;
        };
        if select_checkpoint_codec(&rt.capabilities, Some(CheckpointCodec::Ffv1Nut)).is_err() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let limits = VideoLimits::default();
        let tb = Rational::new(1001, 30000).unwrap();
        let fmt = FrameFormat::rgb24(48, 36);
        let pts_list = [10i64, 11, 13, 16, 20];
        let input_frames: Vec<_> = pts_list
            .iter()
            .enumerate()
            .map(|(i, &pts)| test_frame(48, 36, i as u64, pts, tb))
            .collect();

        let mut writer = SegmentWriter::open(
            &rt,
            tmp.path(),
            0,
            0,
            fmt,
            tb,
            CheckpointCodec::Ffv1Nut,
            &limits,
        )
        .unwrap();
        for f in &input_frames {
            writer.write_frame(f, None).unwrap();
        }
        let seg = writer.commit(tmp.path(), "CPU").unwrap();
        assert_eq!(seg.frame_count, 5);
        assert_eq!(seg.first_pts, 10);
        assert_eq!(seg.last_pts, 20);
        let raw_bytes = fmt.byte_len().unwrap() as u64 * 5;
        assert!(
            seg.byte_size < raw_bytes,
            "FFV1 segment ({}) should compress below raw RGB24 ({raw_bytes})",
            seg.byte_size
        );

        let mut reader = SegmentReader::open(&rt, tmp.path(), &seg, fmt, &limits).unwrap();
        let mut out_frames = Vec::new();
        while let Some(f) = reader.next_frame().unwrap() {
            out_frames.push(f);
        }
        assert_eq!(reader.finish().unwrap(), 5);
        for (a, b) in input_frames.iter().zip(out_frames.iter()) {
            assert_eq!(a.data, b.data, "FFV1-in-NUT bgr0 must be bit-exact RGB24");
            let b_pts =
                Rational::rescale_q(b.timestamp.pts.unwrap(), b.timestamp.time_base, tb).unwrap();
            assert_eq!(
                a.timestamp.pts.unwrap(),
                b_pts,
                "FFV1-in-NUT PTS must be exact"
            );
        }
    }
}
