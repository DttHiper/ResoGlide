//! Bounded streaming frame decoder, streaming frame encoder and composable
//! pipeline contract for future Real-ESRGAN video enhancement (M4.2).
//!
//! Memory and storage guarantees:
//! - Never loads full videos or all decoded frames into memory (O(1) frames in flight).
//! - Never exports decoded frames as individual temporary image files.
//! - Uses OS pipes for natural backpressure between decode, processing and encode.
//! - Protects existing destination files with pre-checks and `persist_noclobber`.
//! - Cleans up child processes and temporary output files on error, cancel or drop.

use super::HwAccelKind;
use crate::video::{
    AudioMuxPlan, Container, FrameFormat, FrameTimestamp, Rational, VideoError, VideoFrame,
    VideoLimits, check_cancelled,
    nut::{NutFrameReader, NutFrameWriter},
    probe::{
        FrameRateMode, PacketTiming, VideoMetadata, inspect_video, probe_packet_timestamps_bounded,
    },
    process::{ChildGuard, safe_input_arg},
    runtime::{EncodingProfile, FfmpegRuntime, MediaAccelMode},
};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    io::{BufReader, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    process::Stdio,
};
use tempfile::NamedTempFile;

const STREAM_CHUNK_BYTES: usize = 256 * 1024;

/// Streaming pipe transport selection between ResoGlide and FFmpeg.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamTransport {
    /// Automatically prefer timestamp-aware NUT transport when installed FFmpeg
    /// supports both NUT muxing and demuxing, falling back to `rawvideo` only
    /// for CFR streams when NUT is unavailable.
    #[default]
    Auto,
    /// Exact rational timestamp-aware NUT v3 streaming transport (`-f nut`).
    Nut,
    /// Legacy uncompressed `rawvideo` pipe (CFR zero-start only; cannot convey
    /// per-frame VFR timestamps).
    RawVideo,
}

/// O(1)-memory running statistics over all streamed frame timestamps, paired
/// with a strictly bounded sample vector (`limits.max_buffered_timestamps`) so
/// long videos never buffer timestamps unboundedly.
#[derive(Debug, Clone, PartialEq)]
pub struct TimestampStats {
    pub frame_count: u64,
    pub time_base: Rational,
    pub first_pts: Option<i64>,
    pub last_pts: Option<i64>,
    pub last_duration_ticks: Option<i64>,
    pub min_delta_ticks: Option<i64>,
    pub max_delta_ticks: Option<i64>,
    pub timestamps_truncated: bool,
}

impl TimestampStats {
    pub fn empty(time_base: Rational) -> Self {
        Self {
            frame_count: 0,
            time_base,
            first_pts: None,
            last_pts: None,
            last_duration_ticks: None,
            min_delta_ticks: None,
            max_delta_ticks: None,
            timestamps_truncated: false,
        }
    }

    /// Classifies observed frame timing as CFR, VFR or Unknown using integer
    /// PTS deltas (allowing 2-tick rounding jitter for 1/1000 WebM time bases).
    pub fn observed_mode(&self) -> FrameRateMode {
        let (Some(min_d), Some(max_d)) = (self.min_delta_ticks, self.max_delta_ticks) else {
            return FrameRateMode::Unknown;
        };
        if self.frame_count < 3 {
            return FrameRateMode::Unknown;
        }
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

    /// Estimated total presentation span `(last_pts - first_pts + last_duration)`
    /// in seconds using exact `i128` tick arithmetic.
    pub fn expected_duration_secs(&self, fallback_fps: Option<Rational>) -> Option<f64> {
        if self.frame_count == 0 || !self.time_base.is_valid() {
            return None;
        }
        let (first, last) = (self.first_pts?, self.last_pts?);
        let span_ticks = i128::from(last) - i128::from(first);
        if span_ticks < 0 {
            return None;
        }
        let trailing_ticks = if let Some(d) = self.last_duration_ticks.filter(|&d| d > 0) {
            i128::from(d)
        } else if let Some(d) = self.min_delta_ticks.filter(|&d| d > 0) {
            i128::from(d)
        } else if let Some(fps) = fallback_fps.filter(|f| f.is_valid()) {
            let num = i128::from(fps.den) * i128::from(self.time_base.den);
            let den = i128::from(fps.num) * i128::from(self.time_base.num);
            if den > 0 { (num / den).max(1) } else { 0 }
        } else {
            0
        };
        let total_ticks = span_ticks + trailing_ticks;
        Some((total_ticks as f64) * (self.time_base.num as f64) / (self.time_base.den as f64))
    }
}

/// Bounded streaming timestamp accumulator shared by `RawFrameWriter` and
/// `NutFrameWriter`. Validates monotonic PTS and extreme discontinuity gaps in
/// O(1) memory while retaining at most `max_buffered` entries.
pub(crate) struct BoundedTimestampTracker {
    stats: TimestampStats,
    buffered: Vec<FrameTimestamp>,
    max_buffered: usize,
    max_gap_secs: f64,
    require_strict_increase: bool,
}

impl BoundedTimestampTracker {
    pub(crate) fn new(
        time_base: Rational,
        max_buffered: usize,
        max_gap_secs: f64,
        require_strict_increase: bool,
    ) -> Self {
        Self {
            stats: TimestampStats::empty(time_base),
            buffered: Vec::new(),
            max_buffered,
            max_gap_secs,
            require_strict_increase,
        }
    }

    pub(crate) fn record(&mut self, ts: FrameTimestamp) -> Result<(), VideoError> {
        if self.stats.frame_count == 0 && ts.time_base.is_valid() {
            self.stats.time_base = ts.time_base;
        }
        if let Some(curr) = ts.pts {
            if let Some(prev) = self.stats.last_pts {
                if self.require_strict_increase && curr <= prev {
                    return Err(VideoError::InvalidTiming(format!(
                        "Non-increasing frame PTS at index {}: {curr} <= {prev}",
                        ts.index
                    )));
                }
                if !self.require_strict_increase && curr < prev {
                    return Err(VideoError::FrameContract(format!(
                        "Non-monotonic frame PTS at index {}: {curr} < {prev}",
                        ts.index
                    )));
                }
                let delta = curr.checked_sub(prev).ok_or_else(|| {
                    VideoError::InvalidTiming(format!(
                        "Timestamp delta overflow at frame {}",
                        ts.index
                    ))
                })?;
                if delta > 0 {
                    if self.max_gap_secs > 0.0 && ts.time_base.is_valid() {
                        let gap_secs = ts.time_base.ticks_to_secs(delta);
                        if gap_secs > self.max_gap_secs {
                            return Err(VideoError::InvalidTiming(format!(
                                "Malformed timestamp discontinuity at frame {}: gap {gap_secs:.3}s exceeds limit {:.1}s",
                                ts.index, self.max_gap_secs
                            )));
                        }
                    }
                    self.stats.min_delta_ticks =
                        Some(self.stats.min_delta_ticks.map_or(delta, |m| m.min(delta)));
                    self.stats.max_delta_ticks =
                        Some(self.stats.max_delta_ticks.map_or(delta, |m| m.max(delta)));
                }
            } else {
                self.stats.first_pts = Some(curr);
            }
            self.stats.last_pts = Some(curr);
        }
        if let Some(dur) = ts.duration_ticks.filter(|&d| d > 0) {
            self.stats.last_duration_ticks = Some(dur);
        }
        if self.buffered.len() < self.max_buffered {
            self.buffered.push(ts);
        } else {
            self.stats.timestamps_truncated = true;
        }
        self.stats.frame_count += 1;
        Ok(())
    }

    pub(crate) fn into_parts(self) -> (TimestampStats, Vec<FrameTimestamp>) {
        (self.stats, self.buffered)
    }
}

/// Pre-publication audio/video timeline verification report produced before
/// atomically publishing the temporary output file.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineVerification {
    pub verified: bool,
    pub expected_frames: u64,
    pub output_frames: Option<u64>,
    pub expected_video_duration_secs: Option<f64>,
    pub output_video_duration_secs: Option<f64>,
    pub video_duration_diff_secs: Option<f64>,
    pub expected_audio_streams: usize,
    pub output_audio_streams: usize,
    pub max_audio_duration_diff_secs: Option<f64>,
    pub max_av_offset_diff_secs: Option<f64>,
    pub output_video_pts_monotonic: bool,
    pub max_video_pts_diff_secs: Option<f64>,
    pub notes: Vec<String>,
}

/// Summary returned when a streaming decoder finishes cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeSummary {
    /// Backends that delivered frames in this run, excluding reused segments.
    pub decoder: String,
    pub frames_decoded: u64,
    pub format: FrameFormat,
    pub time_base: Rational,
    pub transport: StreamTransport,
}

/// Summary returned when a streaming encoder verifies and atomically publishes
/// its output file.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodeSummary {
    pub encoder_fallback: bool,
    pub output_path: PathBuf,
    pub frames_encoded: u64,
    pub output_bytes: u64,
    pub format: FrameFormat,
    pub profile: EncodingProfile,
    pub transport: StreamTransport,
    pub timestamps: Vec<FrameTimestamp>,
    pub timestamp_stats: TimestampStats,
    pub verified_metadata: Option<VideoMetadata>,
    pub timeline_verification: Option<TimelineVerification>,
}

/// Progress snapshot emitted after each processed frame, compatible with future
/// UI progress reporting, batch queues and local history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamProgress {
    pub frames_processed: u64,
    pub estimated_frames: Option<u64>,
    pub last_timestamp: Option<FrameTimestamp>,
}

/// End-to-end summary returned by [`run_streaming_pipeline`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineSummary {
    pub decode: DecodeSummary,
    pub encode: EncodeSummary,
}

/// Abstract streaming source of validated, ordered `VideoFrame`s.
pub trait FrameSource {
    fn format(&self) -> FrameFormat;
    fn frame_rate(&self) -> Rational;
    fn time_base(&self) -> Rational;
    fn estimated_frames(&self) -> Option<u64>;
    fn next_frame(&mut self) -> Result<Option<VideoFrame>, VideoError>;
    /// Reads the next frame, optionally reusing `reuse`'s buffer allocation.
    fn next_frame_into(&mut self, _reuse: &mut Vec<u8>) -> Result<Option<VideoFrame>, VideoError> {
        self.next_frame()
    }
    fn finish(self: Box<Self>) -> Result<DecodeSummary, VideoError>;
}

/// Abstract streaming sink accepting validated, ordered `VideoFrame`s.
pub trait FrameSink {
    fn format(&self) -> FrameFormat;
    fn write_frame(&mut self, frame: &VideoFrame) -> Result<(), VideoError>;
    fn finish(self: Box<Self>) -> Result<EncodeSummary, VideoError>;
}

/// Minimal streaming processing interface designed to host ResoGlide's existing
/// Real-ESRGAN `still::Runner` in M4.2 while keeping decode, inference and
/// encode independently testable.
pub trait FrameProcessor {
    fn output_format(&self, input: FrameFormat) -> Result<FrameFormat, VideoError>;
    fn process_frame(&mut self, frame: VideoFrame) -> Result<VideoFrame, VideoError>;
}

/// Pass-through processor useful for decode -> encode verification and testing.
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityProcessor;

impl FrameProcessor for IdentityProcessor {
    fn output_format(&self, input: FrameFormat) -> Result<FrameFormat, VideoError> {
        Ok(input)
    }

    fn process_frame(&mut self, frame: VideoFrame) -> Result<VideoFrame, VideoError> {
        Ok(frame)
    }
}

/// Shared streaming reader core used by [`FfmpegFrameDecoder`] and unit tests.
/// Handles arbitrary partial reads, premature mid-frame EOF, cancellation,
/// frame count caps and presentation timestamp attachment.
pub struct RawFrameReader<R: Read> {
    reader: R,
    format: FrameFormat,
    frame_bytes: usize,
    frame_rate: Rational,
    time_base: Rational,
    packet_timestamps: Vec<FrameTimestamp>,
    frames_read: u64,
    max_frames: u64,
    eof: bool,
}

impl<R: Read> RawFrameReader<R> {
    pub fn new(
        reader: R,
        format: FrameFormat,
        frame_rate: Rational,
        time_base: Rational,
        packet_timestamps: Vec<FrameTimestamp>,
        limits: &VideoLimits,
    ) -> Result<Self, VideoError> {
        let frame_bytes = format.validate(limits)?;
        Ok(Self {
            reader,
            format,
            frame_bytes,
            frame_rate,
            time_base,
            packet_timestamps,
            frames_read: 0,
            max_frames: limits.max_frames,
            eof: false,
        })
    }

    pub fn format(&self) -> FrameFormat {
        self.format
    }

    pub fn frames_read(&self) -> u64 {
        self.frames_read
    }

    pub fn next_frame(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        let mut buf = Vec::new();
        self.next_frame_into(&mut buf)
    }

    pub fn next_frame_into(
        &mut self,
        reuse: &mut Vec<u8>,
    ) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        check_cancelled()?;
        if self.frames_read >= self.max_frames {
            return Err(VideoError::LimitExceeded(format!(
                "Decoded frame count exceeded limit ({})",
                self.max_frames
            )));
        }

        let mut buf = std::mem::take(reuse);
        buf.resize(self.frame_bytes, 0);
        let mut filled = 0usize;

        while filled < self.frame_bytes {
            check_cancelled()?;
            let to_read = (self.frame_bytes - filled).min(STREAM_CHUNK_BYTES);
            match self.reader.read(&mut buf[filled..filled + to_read]) {
                Ok(0) => {
                    *reuse = buf;
                    if filled == 0 {
                        self.eof = true;
                        return Ok(None);
                    }
                    return Err(VideoError::PrematureEof {
                        expected: self.frame_bytes,
                        actual: filled,
                        frame_index: self.frames_read,
                    });
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    *reuse = buf;
                    return Err(VideoError::Io(e));
                }
            }
        }

        let idx = self.frames_read;
        let timestamp = self.timestamp_for(idx);
        self.frames_read += 1;

        Ok(Some(VideoFrame::new(self.format, timestamp, buf)?))
    }

    fn timestamp_for(&self, index: u64) -> FrameTimestamp {
        if let Some(ts) = self.packet_timestamps.get(index as usize) {
            let mut copy = *ts;
            copy.index = index;
            return copy;
        }
        // Deterministic rational cadence fallback when container lacks packet PTS.
        if !self.frame_rate.is_zero() {
            let secs = (index as f64) * (self.frame_rate.den as f64) / (self.frame_rate.num as f64);
            let pts_ticks =
                ((secs * (self.time_base.den as f64)) / (self.time_base.num as f64)).round() as i64;
            let dur_ticks = (((self.frame_rate.den as f64) / (self.frame_rate.num as f64))
                * (self.time_base.den as f64)
                / (self.time_base.num as f64))
                .round() as i64;
            FrameTimestamp {
                index,
                pts: Some(pts_ticks),
                time_base: self.time_base,
                duration_ticks: Some(dur_ticks.max(1)),
                pts_secs: Some(secs),
            }
        } else {
            FrameTimestamp::from_pts(index, None, self.time_base, None)
        }
    }
}

/// Shared streaming writer core used by [`FfmpegFrameEncoder`] and unit tests.
/// Validates frame contract, monotonic ordering/PTS, cancellation and broken
/// pipe failures without buffering all frames or unbounded timestamps.
pub struct RawFrameWriter<W: Write> {
    writer: W,
    format: FrameFormat,
    frame_bytes: usize,
    frames_written: u64,
    max_frames: u64,
    tracker: BoundedTimestampTracker,
}

impl<W: Write> RawFrameWriter<W> {
    pub fn new(writer: W, format: FrameFormat, limits: &VideoLimits) -> Result<Self, VideoError> {
        let frame_bytes = format.validate(limits)?;
        Ok(Self {
            writer,
            format,
            frame_bytes,
            frames_written: 0,
            max_frames: limits.max_frames,
            tracker: BoundedTimestampTracker::new(
                Rational { num: 1, den: 1000 },
                limits.max_buffered_timestamps,
                limits.max_frame_gap_secs,
                false,
            ),
        })
    }

    pub fn write_frame(&mut self, frame: &VideoFrame) -> Result<(), VideoError> {
        check_cancelled()?;
        if self.frames_written >= self.max_frames {
            return Err(VideoError::LimitExceeded(format!(
                "Encoded frame count exceeded limit ({})",
                self.max_frames
            )));
        }
        if frame.format != self.format {
            return Err(VideoError::FrameContract(format!(
                "Encoder expected {}x{} {:?}, received {}x{} {:?}",
                self.format.width,
                self.format.height,
                self.format.pixel_format,
                frame.format.width,
                frame.format.height,
                frame.format.pixel_format
            )));
        }
        if frame.data.len() != self.frame_bytes {
            return Err(VideoError::FrameContract(format!(
                "Encoder expected {} bytes per frame, received {}",
                self.frame_bytes,
                frame.data.len()
            )));
        }
        if frame.timestamp.index != self.frames_written {
            return Err(VideoError::FrameContract(format!(
                "Out-of-order frame index: expected {}, got {}",
                self.frames_written, frame.timestamp.index
            )));
        }
        self.tracker.record(frame.timestamp)?;

        let mut offset = 0usize;
        while offset < frame.data.len() {
            check_cancelled()?;
            let end = (offset + STREAM_CHUNK_BYTES).min(frame.data.len());
            match self.writer.write(&frame.data[offset..end]) {
                Ok(0) => {
                    return Err(VideoError::BrokenPipe(
                        "Zero-byte write while streaming frame to encoder".into(),
                    ));
                }
                Ok(n) => offset += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::BrokenPipe => {
                    return Err(VideoError::BrokenPipe(e.to_string()));
                }
                Err(e) => return Err(VideoError::Io(e)),
            }
        }

        self.frames_written += 1;
        Ok(())
    }

    pub fn into_inner(mut self) -> Result<(W, u64, Vec<FrameTimestamp>), VideoError> {
        if let Err(e) = self.writer.flush()
            && e.kind() != ErrorKind::BrokenPipe
        {
            return Err(VideoError::Io(e));
        }
        let (_, timestamps) = self.tracker.into_parts();
        Ok((self.writer, self.frames_written, timestamps))
    }

    pub(crate) fn into_inner_with_stats(
        mut self,
    ) -> Result<(W, u64, TimestampStats, Vec<FrameTimestamp>), VideoError> {
        if let Err(e) = self.writer.flush()
            && e.kind() != ErrorKind::BrokenPipe
        {
            return Err(VideoError::Io(e));
        }
        let (stats, timestamps) = self.tracker.into_parts();
        Ok((self.writer, self.frames_written, stats, timestamps))
    }
}

/// Configuration for [`FfmpegFrameDecoder`].
#[derive(Debug, Clone)]
pub struct DecodeConfig {
    pub accel_mode: MediaAccelMode,
    pub probe_packet_pts: bool,
    pub limits: VideoLimits,
    /// Streaming pipe transport (`Auto` prefers exact rational NUT when available).
    pub transport: StreamTransport,
    /// Zero-based display frame index to resume from (`0` decodes from the start).
    /// When `> 0`, FFmpeg filters frames from `start_frame_index - 1` onward so
    /// the caller can verify exact boundary PTS and pixels before processing.
    pub start_frame_index: u64,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            accel_mode: MediaAccelMode::CpuOnly,
            probe_packet_pts: true,
            limits: VideoLimits::default(),
            transport: StreamTransport::Auto,
            start_frame_index: 0,
        }
    }
}

enum DecoderReader {
    Raw(RawFrameReader<std::process::ChildStdout>),
    Nut(Box<NutFrameReader<BufReader<std::process::ChildStdout>>>),
}

impl DecoderReader {
    fn frames_read(&self) -> u64 {
        match self {
            Self::Raw(r) => r.frames_read(),
            Self::Nut(r) => r.frames_read(),
        }
    }

    fn time_base(&self, fallback: Rational) -> Rational {
        match self {
            Self::Raw(_) => fallback,
            Self::Nut(r) => r.time_base(),
        }
    }

    fn next_frame_into(&mut self, reuse: &mut Vec<u8>) -> Result<Option<VideoFrame>, VideoError> {
        match self {
            Self::Raw(r) => r.next_frame_into(reuse),
            Self::Nut(r) => r.next_frame_into(reuse),
        }
    }
}

/// Bounded streaming video frame decoder backed by a child `ffmpeg` process.
pub struct FfmpegFrameDecoder {
    reader: Option<DecoderReader>,
    guard: ChildGuard,
    metadata: VideoMetadata,
    frame_rate: Rational,
    time_base: Rational,
    transport: StreamTransport,
    limits: VideoLimits,
    finished: bool,
    decoder: String,
    retry: Option<Box<DecodeRetry>>,
    expected: Option<u64>,
}

/// Fast, dependency-free, 4-lane 256-bit streaming checksum used purely in-process
/// by `DecodeRetry` to verify that a CPU decoder replay after partial hardware decode
/// delivers bit-identical pixels and rational timestamps.
///
/// Persisted checkpoint/manifest/file/PTS digests continue to use SHA-256.
#[derive(Clone, Debug)]
struct FastDigest256 {
    state: [u64; 4],
    total_len: u64,
}

impl FastDigest256 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;

    fn new() -> Self {
        Self {
            state: [
                Self::P1.wrapping_add(Self::P2),
                Self::P2,
                Self::P3,
                Self::P1.wrapping_neg(),
            ],
            total_len: 0,
        }
    }

    #[inline]
    fn round(acc: u64, lane: u64) -> u64 {
        acc.wrapping_add(lane.wrapping_mul(Self::P2))
            .rotate_left(31)
            .wrapping_mul(Self::P1)
    }

    #[inline]
    fn fmix64(mut x: u64) -> u64 {
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        x ^ (x >> 33)
    }

    fn update(&mut self, bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len() as u64);
        let [mut s0, mut s1, mut s2, mut s3] = self.state;
        let (chunks, rem) = bytes.as_chunks::<32>();
        for c in chunks {
            let v0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let v1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
            let v2 = u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
            let v3 = u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
            s0 = Self::round(s0, v0);
            s1 = Self::round(s1, v1);
            s2 = Self::round(s2, v2);
            s3 = Self::round(s3, v3);
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 32];
            tail[..rem.len()].copy_from_slice(rem);
            let v0 = u64::from_le_bytes(tail[0..8].try_into().unwrap());
            let v1 = u64::from_le_bytes(tail[8..16].try_into().unwrap());
            let v2 = u64::from_le_bytes(tail[16..24].try_into().unwrap());
            let v3 = u64::from_le_bytes(tail[24..32].try_into().unwrap());
            s0 = Self::round(s0 ^ (rem.len() as u64).wrapping_mul(Self::P4), v0);
            s1 = Self::round(s1, v1);
            s2 = Self::round(s2, v2);
            s3 = Self::round(s3, v3);
        }
        self.state = [s0, s1, s2, s3];
    }

    fn finalize(self) -> [u64; 4] {
        let [s0, s1, s2, s3] = self.state;
        let len = self.total_len;
        let m0 = Self::fmix64(s0 ^ s2.rotate_left(17) ^ len.wrapping_mul(Self::P1));
        let m1 = Self::fmix64(s1 ^ s3.rotate_left(23) ^ len.wrapping_mul(Self::P2));
        let m2 = Self::fmix64(s2 ^ m0.rotate_left(29) ^ Self::P3);
        let m3 = Self::fmix64(s3 ^ m1.rotate_left(37) ^ Self::P4);
        [
            m0 ^ m2,
            m1 ^ m3,
            m2 ^ m1.rotate_left(13),
            m3 ^ m0.rotate_left(19),
        ]
    }
}

struct DecodeRetry {
    edit: super::VideoEdit,
    runtime: FfmpegRuntime,
    path: PathBuf,
    config: DecodeConfig,
    remaining: Vec<HwAccelKind>,
    delivered: u64,
    digest: FastDigest256,
}

fn hash_frame(digest: &mut FastDigest256, frame: &VideoFrame) {
    let mut meta = [0u8; 24];
    meta[0..8].copy_from_slice(&frame.timestamp.pts.unwrap_or(i64::MIN).to_le_bytes());
    meta[8..16].copy_from_slice(&frame.timestamp.time_base.num.to_le_bytes());
    meta[16..24].copy_from_slice(&frame.timestamp.time_base.den.to_le_bytes());
    digest.update(&meta);
    digest.update(&frame.data);
}

impl FfmpegFrameDecoder {
    /// Opens a validated video file for streaming RGB24 frame decoding.
    /// Probing and input validation run before spawning the decoder subprocess.
    pub fn open(
        runtime: &FfmpegRuntime,
        path: &Path,
        config: DecodeConfig,
    ) -> Result<Self, VideoError> {
        let metadata = inspect_video(runtime, path, &config.limits)?;
        let stream = &metadata.primary_video;
        let time_base = stream.time_base;

        let will_use_nut = match config.transport {
            StreamTransport::Nut => true,
            StreamTransport::RawVideo => false,
            StreamTransport::Auto => runtime.capabilities.supports_nut_transport(),
        };

        let packet_timestamps = if config.probe_packet_pts && !will_use_nut {
            match probe_packet_timestamps_bounded(
                runtime,
                path,
                stream.index,
                time_base,
                &config.limits,
                Some(config.limits.max_buffered_timestamps),
            ) {
                Ok(PacketTiming { timestamps, .. }) => timestamps,
                Err(VideoError::Cancelled) => return Err(VideoError::Cancelled),
                Err(_) => Vec::new(),
            }
        } else {
            Vec::new()
        };

        Self::open_with_metadata(runtime, path, metadata, packet_timestamps, config)
    }

    /// Opens a streaming decoder reusing already-probed metadata and packet
    /// timestamps (avoiding redundant `ffprobe` invocations).
    pub fn open_with_metadata(
        runtime: &FfmpegRuntime,
        path: &Path,
        metadata: VideoMetadata,
        packet_timestamps: Vec<FrameTimestamp>,
        config: DecodeConfig,
    ) -> Result<Self, VideoError> {
        Self::open_with_edit(
            runtime,
            path,
            metadata,
            packet_timestamps,
            config,
            super::VideoEdit::default(),
        )
    }

    pub(super) fn open_with_edit(
        runtime: &FfmpegRuntime,
        path: &Path,
        metadata: VideoMetadata,
        packet_timestamps: Vec<FrameTimestamp>,
        config: DecodeConfig,
        edit: super::VideoEdit,
    ) -> Result<Self, VideoError> {
        check_cancelled()?;
        let stream = &metadata.primary_video;
        let format = stream.decoded_frame_format();
        format.validate(&config.limits)?;

        let active_transport = match config.transport {
            StreamTransport::Nut => {
                if !runtime.capabilities.supports_nut_transport() {
                    return Err(VideoError::UnsupportedOutputFormat(
                        "Requested NUT decoder transport is not supported by installed FFmpeg"
                            .into(),
                    ));
                }
                StreamTransport::Nut
            }
            StreamTransport::RawVideo => StreamTransport::RawVideo,
            StreamTransport::Auto => {
                if runtime.capabilities.supports_nut_transport() {
                    StreamTransport::Nut
                } else {
                    StreamTransport::RawVideo
                }
            }
        };

        let mut candidates = if active_transport == StreamTransport::Nut {
            config.accel_mode.decoders(&runtime.capabilities, stream)
        } else {
            Vec::new()
        };
        candidates.reverse();
        let kind = candidates.pop();
        let retry = kind.map(|_| {
            Box::new(DecodeRetry {
                edit,
                runtime: runtime.clone(),
                path: path.into(),
                config: DecodeConfig {
                    transport: active_transport,
                    ..config.clone()
                },
                remaining: candidates,
                delivered: 0,
                digest: FastDigest256::new(),
            })
        });
        let config = DecodeConfig {
            transport: active_transport,
            ..config
        };
        Self::spawn(
            runtime,
            path,
            metadata,
            packet_timestamps,
            config,
            edit,
            retry,
            kind,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        runtime: &FfmpegRuntime,
        path: &Path,
        metadata: VideoMetadata,
        packet_timestamps: Vec<FrameTimestamp>,
        config: DecodeConfig,
        edit: super::VideoEdit,
        retry: Option<Box<DecodeRetry>>,
        kind: Option<HwAccelKind>,
    ) -> Result<Self, VideoError> {
        check_cancelled()?;
        let stream = &metadata.primary_video;
        let format = stream.decoded_frame_format();
        let active_transport = config.transport;
        let expected = stream
            .exact_frame_count
            .map(|n| n.saturating_sub(config.start_frame_index.saturating_sub(1)));
        let decoder = format!(
            "{} · {}",
            stream.codec_name,
            kind.map_or("CPU", |k| k.surface().0)
        );
        let frame_rate = stream
            .effective_frame_rate()
            .unwrap_or(Rational { num: 30, den: 1 });
        let (time_base, start, end) = edit.bounds(stream.time_base)?;
        let window = edit.is_active().then_some(DecodeWindow {
            source_tb: stream.time_base,
            origin: stream.start_pts,
            start,
            end,
        });
        let mut args = decode_args(
            path,
            stream.index,
            time_base,
            kind.map_or(MediaAccelMode::CpuOnly, MediaAccelMode::PreferHardware),
            active_transport,
            config.start_frame_index,
            window,
        );
        if kind == Some(HwAccelKind::IntelQsv) {
            let i = args.iter().position(|a| a == "-i").unwrap();
            args.splice(
                i..i,
                ["-c:v".into(), format!("{}_qsv", stream.codec_name).into()],
            );
        }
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
                VideoError::RuntimeMissing(format!("{}: {e}", runtime.ffmpeg_path.display()))
            } else {
                VideoError::Io(e)
            }
        })?;

        let mut guard = ChildGuard::new("ffmpeg decode", child, config.limits.max_stderr_bytes);
        let stdout = guard.take_stdout().ok_or_else(|| {
            VideoError::Io(std::io::Error::other(
                "Missing stdout pipe on ffmpeg decoder",
            ))
        })?;

        let reader = match active_transport {
            StreamTransport::Nut => DecoderReader::Nut(Box::new(NutFrameReader::new(
                BufReader::with_capacity(256 * 1024, stdout),
                format,
                Some(time_base),
                &config.limits,
            )?)),
            StreamTransport::RawVideo | StreamTransport::Auto => {
                DecoderReader::Raw(RawFrameReader::new(
                    stdout,
                    format,
                    frame_rate,
                    time_base,
                    packet_timestamps,
                    &config.limits,
                )?)
            }
        };

        Ok(Self {
            reader: Some(reader),
            guard,
            metadata,
            frame_rate,
            time_base,
            transport: active_transport,
            limits: config.limits,
            finished: false,
            decoder,
            retry,
            expected,
        })
    }

    pub fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    pub fn transport(&self) -> StreamTransport {
        self.transport
    }

    /// Advances the decoder to the exact verified boundary frame
    /// `(expected_last_frame_index, expected_last_pts)` and discards that
    /// boundary frame so the next `next_frame()` call yields frame
    /// `expected_last_frame_index + 1`. Fails closed on PTS or pixel mismatch.
    pub fn advance_to_verified_boundary(
        &mut self,
        expected_last_frame_index: u64,
        expected_last_pts: i64,
        expected_time_base: Rational,
        expected_boundary_sha256: Option<&str>,
    ) -> Result<VideoFrame, VideoError> {
        let verify = |decoder: &mut Self| {
            decoder.verify_boundary(
                expected_last_frame_index,
                expected_last_pts,
                expected_time_base,
                expected_boundary_sha256,
            )
        };
        match verify(self) {
            Err(VideoError::RecoveryIncompatible(_)) if self.retry.is_some() => {
                // No new frame has reached the processor. Retry the saved
                // boundary with software, retaining both original checks.
                if let Some(r) = self.retry.as_mut() {
                    r.delivered = 0;
                    r.remaining.clear();
                }
                self.restart_decoder()?;
                verify(self)
            }
            result => result,
        }
    }

    fn verify_boundary(
        &mut self,
        expected_last_frame_index: u64,
        expected_last_pts: i64,
        expected_time_base: Rational,
        expected_boundary_sha256: Option<&str>,
    ) -> Result<VideoFrame, VideoError> {
        let max_skips = expected_last_frame_index.saturating_add(2);
        for _ in 0..max_skips {
            let Some(frame) = self.next_frame()? else {
                return Err(VideoError::RecoveryIncompatible(format!(
                    "Source ended before verified boundary frame {expected_last_frame_index} (expected PTS {expected_last_pts})"
                )));
            };
            let Some(raw_pts) = frame.timestamp.pts else {
                return Err(VideoError::RecoveryIncompatible(
                    "Decoded frame is missing presentation timestamp during recovery boundary check"
                        .into(),
                ));
            };
            let pts = if frame.timestamp.time_base == expected_time_base {
                raw_pts
            } else {
                Rational::rescale_q(raw_pts, frame.timestamp.time_base, expected_time_base)
                    .ok_or_else(|| {
                        VideoError::RecoveryIncompatible(format!(
                            "Failed to rescale boundary PTS {raw_pts} from {} to {}",
                            frame.timestamp.time_base, expected_time_base
                        ))
                    })?
            };
            if pts < expected_last_pts {
                continue;
            }
            if pts > expected_last_pts {
                return Err(VideoError::RecoveryIncompatible(format!(
                    "Resume boundary PTS mismatch after frame {expected_last_frame_index}: expected {expected_last_pts}, decoder yielded {pts}"
                )));
            }
            if let Some(expected_hash) = expected_boundary_sha256 {
                let actual_hash = crate::video::checkpoint::sha256_bytes(&frame.data);
                if actual_hash != expected_hash {
                    return Err(VideoError::RecoveryIncompatible(format!(
                        "Resume boundary pixel checksum mismatch at frame {expected_last_frame_index}: source content or decoding changed"
                    )));
                }
            }
            return Ok(frame);
        }
        Err(VideoError::RecoveryIncompatible(format!(
            "Exceeded maximum skip count while locating boundary frame {expected_last_frame_index}"
        )))
    }

    fn read_one_into(&mut self, reuse: &mut Vec<u8>) -> Result<Option<VideoFrame>, VideoError> {
        let Some(reader) = self.reader.as_mut() else {
            return Ok(None);
        };
        self.guard.arm_io_deadline(self.limits.io_timeout);
        let read_res = reader.next_frame_into(reuse);
        let reader_count = reader.frames_read();
        self.guard.disarm_io_deadline();

        if self.guard.was_cancelled() || crate::is_cancelled() {
            self.reader = None;
            let _ = self.guard.terminate();
            return Err(VideoError::Cancelled);
        }
        if self.guard.was_timed_out() {
            self.reader = None;
            let _ = self.guard.terminate();
            return Err(VideoError::Timeout {
                operation: "decode frame read".into(),
                timeout_ms: self.limits.io_timeout.as_millis().min(u64::MAX as u128) as u64,
            });
        }

        match read_res {
            Ok(Some(frame)) => Ok(Some(frame)),
            Ok(None) => {
                self.check_exit()?;
                if self.expected.is_some_and(|n| n != reader_count)
                    && self.transport == StreamTransport::Nut
                {
                    return Err(VideoError::VerificationFailed(format!(
                        "Unexpected decoded frame count {reader_count}, expected {:?}",
                        self.expected
                    )));
                }
                Ok(None)
            }
            Err(err) => {
                // Ensure the decoder subprocess is terminated and collect diagnostics.
                self.reader = None;
                let stderr = self.guard.terminate();
                match err {
                    VideoError::PrematureEof { .. } if !stderr.trim().is_empty() => {
                        Err(VideoError::ProcessFailed {
                            program: self.guard.program().to_string(),
                            status: None,
                            stderr: format!("{err}; ffmpeg stderr: {}", stderr.trim()),
                        })
                    }
                    other => Err(other),
                }
            }
        }
    }

    fn check_exit(&mut self) -> Result<(), VideoError> {
        if self.finished {
            return Ok(());
        }
        let (code, success, stderr) = self
            .guard
            .wait_with_timeout("decode finalize", self.limits.io_timeout)?;
        self.finished = true;
        if !success || (self.retry.is_some() && !stderr.is_empty()) {
            return Err(VideoError::ProcessFailed {
                program: self.guard.program().to_string(),
                status: code,
                stderr,
            });
        }
        Ok(())
    }

    // Replay only the decoder. Never feed a different prefix to a stateful
    // processor, or advance a checkpoint over a dropped or reordered frame.
    fn restart_decoder(&mut self) -> Result<(), VideoError> {
        check_cancelled()?;
        self.reader = None;
        self.guard.terminate();
        let mut state = self.retry.take().unwrap();
        let kind = if state.delivered == 0 {
            state.remaining.pop()
        } else {
            None
        };
        let mut next = Self::spawn(
            &state.runtime,
            &state.path,
            self.metadata.clone(),
            vec![],
            state.config.clone(),
            state.edit,
            None,
            kind,
        )?;
        if state.delivered > 0 {
            let mut digest = FastDigest256::new();
            let mut replay_buf = Vec::new();
            for _ in 0..state.delivered {
                let frame = next
                    .read_one_into(&mut replay_buf)?
                    .ok_or_else(|| VideoError::VerificationFailed("Short decoder replay".into()))?;
                hash_frame(&mut digest, &frame);
                replay_buf = frame.data;
            }
            if digest.finalize() != state.digest.finalize() {
                return Err(VideoError::VerificationFailed(
                    "Decoder replay pixels or timestamps changed".into(),
                ));
            }
            next.decoder = format!("{} → CPU", self.decoder);
        } else if kind.is_some() {
            next.retry = Some(state);
        } else {
            next.decoder.push_str(" (fallback)");
        }
        *self = next;
        Ok(())
    }

    pub fn finish_decode(mut self) -> Result<DecodeSummary, VideoError> {
        let frames_decoded = self
            .reader
            .as_ref()
            .map(DecoderReader::frames_read)
            .unwrap_or(0);
        let resolved_tb = self
            .reader
            .as_ref()
            .map(|r| r.time_base(self.time_base))
            .unwrap_or(self.time_base);
        // Drop stdout handle before waiting so the child isn't blocked on write.
        self.reader = None;
        self.check_exit()?;
        Ok(DecodeSummary {
            decoder: self.decoder,
            frames_decoded,
            format: self.metadata.primary_video.decoded_frame_format(),
            time_base: resolved_tb,
            transport: self.transport,
        })
    }
}

impl FrameSource for FfmpegFrameDecoder {
    fn format(&self) -> FrameFormat {
        self.metadata.primary_video.decoded_frame_format()
    }

    fn frame_rate(&self) -> Rational {
        self.frame_rate
    }

    fn time_base(&self) -> Rational {
        self.time_base
    }

    fn estimated_frames(&self) -> Option<u64> {
        self.metadata
            .primary_video
            .exact_frame_count
            .or(self.metadata.primary_video.estimated_frame_count)
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        let mut buf = Vec::new();
        self.next_frame_into(&mut buf)
    }

    fn next_frame_into(&mut self, reuse: &mut Vec<u8>) -> Result<Option<VideoFrame>, VideoError> {
        if self.finished {
            return Ok(None);
        }
        loop {
            match self.read_one_into(reuse) {
                Ok(Some(frame)) => {
                    if let Some(state) = self.retry.as_mut() {
                        hash_frame(&mut state.digest, &frame);
                        state.delivered += 1;
                    }
                    return Ok(Some(frame));
                }
                Err(e)
                    if self.retry.is_some()
                        && !matches!(e, VideoError::Cancelled | VideoError::LimitExceeded(_)) =>
                {
                    self.restart_decoder()?;
                }
                result => return result,
            }
        }
    }

    fn finish(self: Box<Self>) -> Result<DecodeSummary, VideoError> {
        (*self).finish_decode()
    }
}

/// Configuration for [`FfmpegFrameEncoder`].
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    pub output_path: PathBuf,
    pub format: FrameFormat,
    pub frame_rate: Rational,
    pub time_base: Rational,
    pub profile: EncodingProfile,
    pub accel_mode: MediaAccelMode,
    pub limits: VideoLimits,
    /// When true, re-probes the encoded temporary file with `ffprobe` before
    /// publishing atomically to `output_path`.
    pub verify_output: bool,
    /// Optional local source media path whose audio streams are muxed directly
    /// alongside the enhanced video stream according to `audio_plan`.
    pub audio_source_path: Option<PathBuf>,
    /// Planned audio preservation or container-compatible transcoding actions.
    pub audio_plan: Option<AudioMuxPlan>,
    /// Source video start time (seconds) for pre-publication A/V sync offset
    /// verification.
    pub source_video_start_secs: Option<f64>,
    /// Preferred streaming pipe transport (`Auto`, `Nut`, or `RawVideo`).
    pub transport: StreamTransport,
}

enum EncoderWriter {
    Raw(RawFrameWriter<std::process::ChildStdin>),
    Nut(NutFrameWriter<std::process::ChildStdin>),
}

impl EncoderWriter {
    fn write_frame(&mut self, frame: &VideoFrame) -> Result<(), VideoError> {
        match self {
            Self::Raw(w) => w.write_frame(frame),
            Self::Nut(w) => w.write_frame(frame),
        }
    }

    fn into_inner_with_stats(
        self,
    ) -> Result<
        (
            std::process::ChildStdin,
            u64,
            TimestampStats,
            Vec<FrameTimestamp>,
        ),
        VideoError,
    > {
        match self {
            Self::Raw(w) => w.into_inner_with_stats(),
            Self::Nut(w) => w.into_inner_with_stats(),
        }
    }
}

/// Bounded streaming video frame encoder backed by a child `ffmpeg` process
/// with atomic no-clobber output publication and automatic temp cleanup.
pub struct FfmpegFrameEncoder {
    writer: Option<EncoderWriter>,
    guard: ChildGuard,
    temp_file: Option<NamedTempFile>,
    runtime: FfmpegRuntime,
    config: EncodeConfig,
    transport: StreamTransport,
    pts_digest: Option<Sha256>,
}

impl FfmpegFrameEncoder {
    /// Opens a streaming `ffmpeg` encoder writing into a private temporary file
    /// beside `config.output_path`. Rejects existing destination files,
    /// insufficient free disk space, odd dimensions on `yuv420p`, and missing
    /// encoders/muxers without silently substituting another container.
    pub fn open(runtime: &FfmpegRuntime, config: EncodeConfig) -> Result<Self, VideoError> {
        check_cancelled()?;
        config.format.validate(&config.limits)?;

        let active_transport = match config.transport {
            StreamTransport::Nut => {
                if !runtime.capabilities.supports_nut_transport() {
                    return Err(VideoError::UnsupportedOutputFormat(
                        "Requested NUT encoder transport is not supported by installed FFmpeg"
                            .into(),
                    ));
                }
                StreamTransport::Nut
            }
            StreamTransport::RawVideo => StreamTransport::RawVideo,
            StreamTransport::Auto => {
                if runtime.capabilities.supports_nut_transport() {
                    StreamTransport::Nut
                } else {
                    StreamTransport::RawVideo
                }
            }
        };

        if active_transport == StreamTransport::RawVideo && config.frame_rate.is_zero() {
            return Err(VideoError::FrameContract(
                "RawVideo encoder requires a positive rational frame rate".into(),
            ));
        }
        if active_transport == StreamTransport::Nut && !config.time_base.is_valid() {
            return Err(VideoError::InvalidTiming(format!(
                "NUT encoder requires a valid positive rational time_base, got {}",
                config.time_base
            )));
        }

        if config.profile.output_pix_fmt == "yuv420p"
            && (!config.format.width.is_multiple_of(2) || !config.format.height.is_multiple_of(2))
        {
            return Err(VideoError::FrameContract(format!(
                "Pixel format yuv420p requires even dimensions; got {}x{}",
                config.format.width, config.format.height
            )));
        }

        if !runtime
            .capabilities
            .supports_muxer(config.profile.container)
        {
            return Err(VideoError::UnsupportedOutputFormat(format!(
                "Installed FFmpeg does not support the {} muxer",
                config.profile.container.label()
            )));
        }
        if !runtime
            .capabilities
            .can_encode_video(&config.profile.encoder)
        {
            return Err(VideoError::UnsupportedOutputFormat(format!(
                "Requested video encoder '{}' is not available in installed FFmpeg",
                config.profile.encoder
            )));
        }

        if config.output_path.try_exists()? {
            return Err(VideoError::OutputExists(config.output_path.clone()));
        }

        let parent = config
            .output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(VideoError::InvalidInput(format!(
                "Output directory does not exist: {}",
                parent.display()
            )));
        }

        let free_bytes = fs2::available_space(parent)?;
        if free_bytes < config.limits.min_free_disk_bytes {
            return Err(VideoError::LimitExceeded(format!(
                "Insufficient free disk space ({free_bytes} bytes available, need at least {} bytes)",
                config.limits.min_free_disk_bytes
            )));
        }

        let suffix = format!(".{}", config.profile.container.extension());
        let temp_file = tempfile::Builder::new()
            .prefix(".resoglide-video-")
            .suffix(&suffix)
            .tempfile_in(parent)?;

        let normalized_tb = config.time_base.reduce();
        let args = build_encode_args_for_transport(
            config.format,
            config.frame_rate,
            normalized_tb,
            &config.profile,
            temp_file.path(),
            config.accel_mode,
            config.audio_source_path.as_deref(),
            config.audio_plan.as_ref(),
            active_transport,
        );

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
                VideoError::RuntimeMissing(format!("{}: {e}", runtime.ffmpeg_path.display()))
            } else {
                VideoError::Io(e)
            }
        })?;

        let mut guard = ChildGuard::new("ffmpeg encode", child, config.limits.max_stderr_bytes);
        let stdin = guard.take_stdin().ok_or_else(|| {
            VideoError::Io(std::io::Error::other(
                "Missing stdin pipe on ffmpeg encoder",
            ))
        })?;

        let writer = match active_transport {
            StreamTransport::Nut => EncoderWriter::Nut(NutFrameWriter::new(
                stdin,
                config.format,
                normalized_tb,
                &config.limits,
            )?),
            StreamTransport::RawVideo | StreamTransport::Auto => {
                EncoderWriter::Raw(RawFrameWriter::new(stdin, config.format, &config.limits)?)
            }
        };

        Ok(Self {
            writer: Some(writer),
            guard,
            temp_file: Some(temp_file),
            runtime: runtime.clone(),
            pts_digest: matches!(
                config.accel_mode,
                MediaAccelMode::PreferHardware(k) if config.profile.encoder == k.encoder()
            )
            .then(Sha256::new),
            config,
            transport: active_transport,
        })
    }

    pub fn transport(&self) -> StreamTransport {
        self.transport
    }

    pub fn finish_encode(self) -> Result<EncodeSummary, VideoError> {
        self.finish_encode_with_pre_publish(|_, _| Ok(()))
    }

    /// Finalizes and verifies the temporary encoded video, invokes
    /// `on_verified_temp(temp_path, output_bytes)` right before atomic
    /// no-clobber publication (allowing checkpoint manifests to record the
    /// expected final output checksum before publish), and then publishes
    /// atomically to `output_path`.
    pub fn finish_encode_with_pre_publish<G>(
        self,
        on_verified_temp: G,
    ) -> Result<EncodeSummary, VideoError>
    where
        G: FnOnce(&Path, u64) -> Result<(), VideoError>,
    {
        self.finish_encode_with_interpolator(None, on_verified_temp)
    }

    /// Finalizes and verifies the temporary encoded video in a single
    /// `inspect_video` + `visit_pts` pass when hardware encoding and/or
    /// interpolation verification are enabled, then runs `on_verified_temp`
    /// before atomic no-clobber publication.
    pub(super) fn finish_encode_with_interpolator<G>(
        mut self,
        interpolator: Option<super::interpolate::Interpolator>,
        on_verified_temp: G,
    ) -> Result<EncodeSummary, VideoError>
    where
        G: FnOnce(&Path, u64) -> Result<(), VideoError>,
    {
        let Some(writer) = self.writer.take() else {
            return Err(VideoError::FrameContract(
                "Encoder was already finalized or aborted".into(),
            ));
        };

        let (stdin, frames_encoded, timestamp_stats, timestamps) =
            writer.into_inner_with_stats()?;
        // Closing stdin signals clean EOF to FFmpeg so it flushes the container trailer.
        drop(stdin);

        let (code, success, stderr) = self.guard.wait_for_output(
            "encode finalize",
            self.config.limits.io_timeout,
            self.temp_file.as_ref().map(NamedTempFile::as_file),
        )?;

        if !success || (self.pts_digest.is_some() && !stderr.is_empty()) {
            return Err(VideoError::ProcessFailed {
                program: self.guard.program().to_string(),
                status: code,
                stderr,
            });
        }

        if frames_encoded == 0 {
            return Err(VideoError::FrameContract(
                "Cannot finalize video output with zero frames".into(),
            ));
        }

        check_cancelled()?;
        let temp_file = self.temp_file.take().ok_or_else(|| {
            VideoError::Io(std::io::Error::other("Temporary output file missing"))
        })?;
        temp_file.as_file().sync_all()?;

        let output_bytes = std::fs::metadata(temp_file.path())?.len();
        if output_bytes == 0 {
            return Err(VideoError::ProcessFailed {
                program: self.guard.program().to_string(),
                status: code,
                stderr: "Encoded video file is empty".into(),
            });
        }

        let need_visit_pts = self.pts_digest.is_some() || interpolator.is_some();
        let (verified_metadata, timeline_verification) = if self.config.verify_output
            || need_visit_pts
        {
            let (verified, mut timeline) = verify_encoded_output(
                &self.runtime,
                temp_file.path(),
                &self.config,
                frames_encoded,
                &timestamp_stats,
                &timestamps,
                self.transport,
                need_visit_pts,
            )?;
            let v = &verified.primary_video;
            for pair in self.config.profile.extra_args.windows(2) {
                let tag = match pair[0].as_str() {
                    "-colorspace" => &v.color.color_space,
                    "-color_range" => &v.color.color_range,
                    "-color_trc" => &v.color.color_transfer,
                    "-color_primaries" => &v.color.color_primaries,
                    _ => continue,
                };
                if tag.as_ref() != Some(&pair[1]) {
                    return Err(VideoError::VerificationFailed(format!(
                        "Output {} tag differs from {}",
                        pair[0], pair[1]
                    )));
                }
            }
            if let Some(interp) = &interpolator {
                interp.check_header(v)?;
            }
            if need_visit_pts {
                let hw_fail = || {
                    VideoError::VerificationFailed(
                        "Hardware output codec, color, count or timestamps changed".into(),
                    )
                };
                if self.pts_digest.is_some()
                    && (v.codec_name != self.config.profile.video_codec
                        || v.pixel_format != "yuv420p"
                        || v.bit_depth != 8)
                {
                    return Err(hw_fail());
                }
                let mut actual_hash = self.pts_digest.is_some().then(Sha256::new);
                let tb = self.config.time_base.reduce();
                let pts_tolerance = if self.config.profile.container == Container::Webm {
                    0.005
                } else {
                    0.002
                };
                let check_bounded_pts =
                    self.transport == StreamTransport::Nut && !timestamp_stats.timestamps_truncated;
                let mut max_pts_diff: Option<f64> = None;

                let (count, last_duration) = super::probe::visit_pts(
                    &self.runtime,
                    temp_file.path(),
                    v.index,
                    &self.config.limits,
                    |n, pts| {
                        if let Some(actual) = actual_hash.as_mut() {
                            let ticks =
                                Rational::rescale_q(pts, v.time_base, tb).ok_or_else(hw_fail)?;
                            let exact = |val: i64, base: Rational, den: u64| {
                                i128::from(val)
                                    .checked_mul(i128::from(base.num))
                                    .and_then(|x| x.checked_mul(i128::from(den)))
                                    .ok_or_else(hw_fail)
                            };
                            if exact(ticks, tb, v.time_base.den)?
                                != exact(pts, v.time_base, tb.den)?
                            {
                                return Err(hw_fail());
                            }
                            actual.update(ticks.to_le_bytes());
                        }
                        if let Some(interp) = &interpolator {
                            let diff = interp.check_pts(v, n, pts)?;
                            max_pts_diff = Some(max_pts_diff.map_or(diff, |prev| prev.max(diff)));
                        }
                        if check_bounded_pts
                            && let Some(enc_ts) = timestamps.get(n as usize)
                            && let Some(e_secs) = enc_ts.pts_secs
                        {
                            let o_secs = v.time_base.ticks_to_secs(pts);
                            let diff = (o_secs - e_secs).abs();
                            max_pts_diff = Some(max_pts_diff.map_or(diff, |m| m.max(diff)));
                            if diff > pts_tolerance {
                                return Err(VideoError::VerificationFailed(format!(
                                    "Output video PTS drift at frame {n}: expected {e_secs:.6}s, got {o_secs:.6}s (diff {diff:.6}s > tolerance {pts_tolerance:.6}s)"
                                )));
                            }
                        }
                        Ok(())
                    },
                )?;
                if let (Some(expected_hash), Some(actual)) = (self.pts_digest, actual_hash)
                    && (count != frames_encoded || expected_hash.finalize() != actual.finalize())
                {
                    return Err(hw_fail());
                }
                if let Some(interp) = interpolator {
                    interp.check_end(v, count, last_duration)?;
                }
                if count != frames_encoded {
                    return Err(VideoError::VerificationFailed(format!(
                        "Output video frame count mismatch: encoded {frames_encoded} frames, output contains {count}"
                    )));
                }
                timeline.output_frames = Some(count);
                timeline.max_video_pts_diff_secs = max_pts_diff;
            }
            (Some(verified), Some(timeline))
        } else {
            (None, None)
        };

        check_cancelled()?;
        on_verified_temp(temp_file.path(), output_bytes)?;

        check_cancelled()?;
        temp_file
            .persist_noclobber(&self.config.output_path)
            .map_err(|e| {
                if e.error.kind() == ErrorKind::AlreadyExists {
                    VideoError::OutputExists(self.config.output_path.clone())
                } else {
                    VideoError::Io(e.error)
                }
            })?;

        Ok(EncodeSummary {
            encoder_fallback: false,
            output_path: self.config.output_path.clone(),
            frames_encoded,
            output_bytes,
            format: self.config.format,
            profile: self.config.profile.clone(),
            transport: self.transport,
            timestamps,
            timestamp_stats,
            verified_metadata,
            timeline_verification,
        })
    }
}

impl FrameSink for FfmpegFrameEncoder {
    fn format(&self) -> FrameFormat {
        self.config.format
    }

    fn write_frame(&mut self, frame: &VideoFrame) -> Result<(), VideoError> {
        let Some(writer) = self.writer.as_mut() else {
            return Err(VideoError::BrokenPipe("Encoder pipe is closed".into()));
        };
        self.guard.arm_io_deadline(self.config.limits.io_timeout);
        if let Some(hash) = &mut self.pts_digest {
            let ts = frame.timestamp;
            let pts = ts
                .pts
                .and_then(|p| Rational::rescale_q(p, ts.time_base, self.config.time_base.reduce()))
                .ok_or_else(|| VideoError::InvalidTiming("Missing encoder PTS".into()))?;
            hash.update(pts.to_le_bytes());
        }
        let write_res = writer.write_frame(frame);
        self.guard.disarm_io_deadline();

        if self.guard.was_cancelled() || crate::is_cancelled() {
            self.writer = None;
            let _ = self.guard.terminate();
            return Err(VideoError::Cancelled);
        }
        if self.guard.was_timed_out() {
            self.writer = None;
            let _ = self.guard.terminate();
            return Err(VideoError::Timeout {
                operation: "encode frame write".into(),
                timeout_ms: self
                    .config
                    .limits
                    .io_timeout
                    .as_millis()
                    .min(u64::MAX as u128) as u64,
            });
        }

        match write_res {
            Ok(()) => Ok(()),
            Err(err) => {
                // Close stdin and gather ffmpeg's actual diagnostic stderr on pipe failure.
                self.writer = None;
                let stderr = self.guard.terminate();
                match err {
                    VideoError::BrokenPipe(msg) if !stderr.trim().is_empty() => Err(
                        VideoError::BrokenPipe(format!("{msg}; ffmpeg stderr: {}", stderr.trim())),
                    ),
                    other => Err(other),
                }
            }
        }
    }

    fn finish(self: Box<Self>) -> Result<EncodeSummary, VideoError> {
        (*self).finish_encode()
    }
}

/// Builds structured `ffmpeg` arguments for streaming raw RGB24 decode.
/// Uses `-nostdin`, `-protocol_whitelist file`, explicit stream mapping
/// (`-map 0:<index>`), `-fps_mode passthrough` and `pipe:1` with zero shell
/// interpolation.
pub fn build_decode_args(
    input_path: &Path,
    stream_index: usize,
    format: FrameFormat,
    accel_mode: MediaAccelMode,
) -> Vec<OsString> {
    build_decode_args_for_transport(
        input_path,
        stream_index,
        format,
        Rational { num: 1, den: 1000 },
        accel_mode,
        StreamTransport::RawVideo,
    )
}

/// Builds structured `ffmpeg` decode arguments for the selected streaming
/// transport (`Nut` with `-copyts -enc_time_base:v <source_tb> -c:v rawvideo
/// -f nut` or legacy `RawVideo`).
pub fn build_decode_args_for_transport(
    input_path: &Path,
    stream_index: usize,
    format: FrameFormat,
    time_base: Rational,
    accel_mode: MediaAccelMode,
    transport: StreamTransport,
) -> Vec<OsString> {
    build_decode_args_with_start_frame(
        input_path,
        stream_index,
        format,
        time_base,
        accel_mode,
        transport,
        0,
    )
}

/// Builds structured `ffmpeg` decode arguments with an optional resume start
/// frame index (`start_frame_index > 0` selects from `start_frame_index - 1`
/// onward inside FFmpeg before RGB24 conversion so boundary PTS/pixels can be
/// verified without decoding earlier RGB frames across the pipe).
pub fn build_decode_args_with_start_frame(
    input_path: &Path,
    stream_index: usize,
    _format: FrameFormat,
    time_base: Rational,
    accel_mode: MediaAccelMode,
    transport: StreamTransport,
    start_frame_index: u64,
) -> Vec<OsString> {
    decode_args(
        input_path,
        stream_index,
        time_base,
        accel_mode,
        transport,
        start_frame_index,
        None,
    )
}

struct DecodeWindow {
    source_tb: Rational,
    origin: Option<i64>,
    start: i64,
    end: Option<i64>,
}

fn decode_args(
    input_path: &Path,
    stream_index: usize,
    time_base: Rational,
    accel_mode: MediaAccelMode,
    transport: StreamTransport,
    start_frame_index: u64,
    window: Option<DecodeWindow>,
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("-nostdin"),
        OsString::from("-hide_banner"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-protocol_whitelist"),
        OsString::from("file"),
    ];
    let mut filters = Vec::new();
    if let MediaAccelMode::PreferHardware(k) = accel_mode {
        let (method, surface) = k.surface();
        args.extend(k.device().iter().map(OsString::from));
        args.extend(
            [
                "-xerror",
                "-hwaccel",
                method,
                "-hwaccel_output_format",
                surface,
            ]
            .map(OsString::from),
        );
        if !k.device().is_empty() {
            args.extend(["-hwaccel_device", "px"].map(OsString::from));
        }
        filters.push("hwdownload,format=nv12".to_string());
    } else {
        args.extend(["-hwaccel", "none"].map(OsString::from));
    }
    if transport == StreamTransport::Nut {
        args.push(OsString::from("-copyts"));
    }
    if let Some(w) = window {
        // Seek near the in point while retaining the original stream clock.
        // Integer trim thresholds exclude the end frame. Resume indices then
        // refer to the selected interval, including on hardware decoder retry.
        if let Some(origin) = w.origin {
            let seek = time_base.ticks_to_secs(w.start) - 1.0;
            if seek > 0.0 {
                let start = w.source_tb.ticks_to_secs(origin) + seek;
                // Our trim is exact. Do not let an implicit accurate-seek
                // filter add the container's start offset a second time.
                args.extend(
                    [
                        "-noaccurate_seek",
                        "-seek_timestamp",
                        "1",
                        "-ss",
                        &format!("{start:.6}"),
                    ]
                    .map(OsString::from),
                );
            }
            filters.push(format!("setpts=PTS-({origin})"));
        } else {
            filters.push("setpts=PTS-STARTPTS".into());
        }
        if w.source_tb != time_base {
            filters.push(format!("settb={time_base}"));
        }
        let mut trim = format!("trim=start_pts={}", w.start);
        if let Some(end) = w.end {
            trim.push_str(&format!(":end_pts={end}"));
        }
        filters.push(trim);
        // Keep each presentation time relative to the requested cut. The
        // first selected frame may be later, especially on a VFR timeline.
        filters.push(format!("setpts=PTS-{}", w.start));
    }
    args.extend([
        OsString::from("-i"),
        safe_input_arg(input_path),
        OsString::from("-map"),
        OsString::from(format!("0:{stream_index}")),
        OsString::from("-an"),
        OsString::from("-sn"),
        OsString::from("-dn"),
    ]);
    if start_frame_index > 0 {
        let boundary_index = start_frame_index - 1;
        filters.push(format!("select=gte(n\\,{boundary_index})"));
    }
    if !filters.is_empty() {
        args.extend(["-vf".into(), filters.join(",").into()]);
    }
    args.extend([OsString::from("-fps_mode"), OsString::from("passthrough")]);
    if transport == StreamTransport::Nut {
        if time_base.is_valid() {
            args.push(OsString::from("-enc_time_base:v"));
            args.push(OsString::from(time_base.reduce().to_string()));
        }
        args.extend([
            OsString::from("-c:v"),
            OsString::from("rawvideo"),
            OsString::from("-pix_fmt"),
            OsString::from("rgb24"),
            OsString::from("-f"),
            OsString::from("nut"),
            OsString::from("pipe:1"),
        ]);
    } else {
        args.extend([
            OsString::from("-pix_fmt"),
            OsString::from("rgb24"),
            OsString::from("-f"),
            OsString::from("rawvideo"),
            OsString::from("pipe:1"),
        ]);
    }
    args
}

/// Builds structured `ffmpeg` arguments for streaming raw RGB24 encode to a
/// temporary container path using a verified [`EncodingProfile`].
pub fn build_encode_args(
    format: FrameFormat,
    frame_rate: Rational,
    profile: &EncodingProfile,
    temp_output: &Path,
    accel_mode: MediaAccelMode,
) -> Vec<OsString> {
    build_encode_args_with_audio(
        format,
        frame_rate,
        profile,
        temp_output,
        accel_mode,
        None,
        None,
    )
}

/// Builds structured `ffmpeg` arguments for streaming raw RGB24 encode with
/// optional audio muxing from a local source file.
pub fn build_encode_args_with_audio(
    format: FrameFormat,
    frame_rate: Rational,
    profile: &EncodingProfile,
    temp_output: &Path,
    accel_mode: MediaAccelMode,
    audio_source_path: Option<&Path>,
    audio_plan: Option<&AudioMuxPlan>,
) -> Vec<OsString> {
    build_encode_args_for_transport(
        format,
        frame_rate,
        Rational { num: 1, den: 1000 },
        profile,
        temp_output,
        accel_mode,
        audio_source_path,
        audio_plan,
        StreamTransport::RawVideo,
    )
}

/// Builds structured `ffmpeg` encode + audio muxing arguments for either
/// exact-timestamp NUT streaming (`-f nut -i pipe:0 -fps_mode passthrough -copyts
/// -enc_time_base:v <num/den>`) or legacy `rawvideo` streaming.
#[allow(clippy::too_many_arguments)]
pub fn build_encode_args_for_transport(
    format: FrameFormat,
    frame_rate: Rational,
    time_base: Rational,
    profile: &EncodingProfile,
    temp_output: &Path,
    accel_mode: MediaAccelMode,
    audio_source_path: Option<&Path>,
    audio_plan: Option<&AudioMuxPlan>,
    transport: StreamTransport,
) -> Vec<OsString> {
    let has_source =
        audio_source_path.is_some() && audio_plan.is_some_and(AudioMuxPlan::needs_source);
    let mut args = vec![
        OsString::from("-nostdin"),
        OsString::from("-hide_banner"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-y"),
        OsString::from("-protocol_whitelist"),
        OsString::from(if has_source { "pipe,file" } else { "pipe" }),
    ];

    let edited = has_source && audio_plan.is_some_and(AudioMuxPlan::edited);
    if let MediaAccelMode::PreferHardware(k) = accel_mode
        && profile.encoder == k.encoder()
    {
        args.push("-xerror".into());
        args.extend(k.device().iter().map(OsString::from));
    } else if edited {
        // Do not let audio padding hide decoder errors as silence.
        args.push("-xerror".into());
    }
    if transport == StreamTransport::Nut {
        // FFmpeg's default 5 MB probesize fits fewer than 2 uncompressed RGB24
        // frames at 720p+ (2.76 MiB at 720p, 6.22 MiB at 1080p, 24.88 MiB at 4K),
        // causing libavformat to leave tbr = tbn and assign a 1-tick duration to
        // the final frame in MP4/MOV. Ensure probesize spans at least 2 frames.
        let needed_probesize = format
            .byte_len()
            .unwrap_or(0)
            .saturating_mul(2)
            .saturating_add(65_536);
        if needed_probesize > 5_000_000 {
            args.push(OsString::from("-probesize"));
            args.push(OsString::from(needed_probesize.to_string()));
        }
        args.extend([
            OsString::from("-f"),
            OsString::from("nut"),
            OsString::from("-i"),
            OsString::from("pipe:0"),
        ]);
    } else {
        args.extend([
            OsString::from("-f"),
            OsString::from("rawvideo"),
            OsString::from("-pixel_format"),
            OsString::from(format.pixel_format.ffmpeg_name()),
            OsString::from("-video_size"),
            OsString::from(format!("{}x{}", format.width, format.height)),
            OsString::from("-framerate"),
            OsString::from(frame_rate.to_string()),
            OsString::from("-i"),
            OsString::from("pipe:0"),
        ]);
    }

    if has_source && let Some(src) = audio_source_path {
        if edited {
            args.extend(["-protocol_whitelist".into(), "file".into()]);
            if let Some(seek) = audio_plan.and_then(AudioMuxPlan::input_seek) {
                args.extend([
                    "-seek_timestamp".into(),
                    "1".into(),
                    "-noaccurate_seek".into(),
                    "-ss".into(),
                    format!("{seek:.6}").into(),
                ]);
            }
        }
        args.push(OsString::from("-i"));
        args.push(safe_input_arg(src));
        if edited {
            args.extend(["-map_chapters".into(), "-1".into()]);
        }
        args.push(OsString::from("-map"));
        args.push(OsString::from("0:v:0"));
    } else if transport == StreamTransport::Nut {
        args.push(OsString::from("-map"));
        args.push(OsString::from("0:v:0"));
    }

    if let Some(plan) = audio_plan
        && has_source
    {
        plan.append_ffmpeg_args(1, &mut args);
    } else {
        args.push(OsString::from("-an"));
    }

    if let Some(plan) = audio_plan.filter(|p| has_source && !p.subtitles.is_empty()) {
        if let Some(filter) = plan.caption_filter() {
            args.extend(["-bsf:s".into(), filter.into()]);
        }
        for (n, sub) in plan.subtitles.iter().enumerate() {
            args.extend([
                "-map".into(),
                format!("1:{}", sub.index).into(),
                format!("-c:s:{n}").into(),
                "copy".into(),
                format!("-disposition:s:{n}").into(),
                sub.disposition().into(),
            ]);
            if let Some(lang) = &sub.language {
                args.extend([
                    format!("-metadata:s:s:{n}").into(),
                    format!("language={lang}").into(),
                ]);
            }
        }
    } else {
        args.push("-sn".into());
    }
    args.push("-dn".into());

    if transport == StreamTransport::Nut {
        let tb = time_base.reduce();
        args.extend([
            OsString::from("-fps_mode"),
            OsString::from("passthrough"),
            OsString::from("-copyts"),
            OsString::from("-enc_time_base:v"),
            OsString::from(tb.to_string()),
        ]);
        if matches!(profile.container, Container::Mp4 | Container::Mov)
            && (1..=1_000_000).contains(&tb.den)
        {
            args.push(OsString::from("-video_track_timescale"));
            args.push(OsString::from(tb.den.to_string()));
        }
    } else if edited {
        // Track filters use absolute source times on both transports.
        args.push("-copyts".into());
    }

    args.extend([
        OsString::from("-c:v"),
        OsString::from(&profile.encoder),
        OsString::from("-pix_fmt"),
        OsString::from(&profile.output_pix_fmt),
    ]);
    for arg in &profile.extra_args {
        args.push(OsString::from(arg));
    }
    args.push(OsString::from("-f"));
    args.push(OsString::from(profile.container.muxer_name()));
    args.push(temp_output.as_os_str().to_os_string());
    args
}

/// Verifies the encoded temporary container's dimensions, audio stream
/// preservation, frame count, duration and A/V synchronization before atomic
/// publication.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_encoded_output(
    runtime: &FfmpegRuntime,
    temp_path: &Path,
    config: &EncodeConfig,
    frames_encoded: u64,
    timestamp_stats: &TimestampStats,
    encoded_timestamps: &[FrameTimestamp],
    transport: StreamTransport,
    skip_packet_probe: bool,
) -> Result<(VideoMetadata, TimelineVerification), VideoError> {
    let mut verified = inspect_video(runtime, temp_path, &config.limits)?;
    if verified.container != config.profile.container {
        return Err(VideoError::VerificationFailed(format!(
            "Encoded container mismatch: expected {}, got {}",
            config.profile.container, verified.container
        )));
    }
    if (
        verified.primary_video.display_width,
        verified.primary_video.display_height,
    ) != (config.format.width, config.format.height)
    {
        return Err(VideoError::VerificationFailed(format!(
            "Encoded dimensions mismatch: expected {}x{}, got {}x{}",
            config.format.width,
            config.format.height,
            verified.primary_video.display_width,
            verified.primary_video.display_height
        )));
    }

    let expected_audio_streams = config.audio_plan.as_ref().map_or(0, |p| p.streams.len());
    if verified.audio_streams.len() != expected_audio_streams {
        return Err(VideoError::VerificationFailed(format!(
            "Audio stream count mismatch: expected {expected_audio_streams}, got {}",
            verified.audio_streams.len()
        )));
    }

    let mut notes = Vec::new();
    let mut max_audio_dur_diff: Option<f64> = None;
    let mut max_av_offset_diff: Option<f64> = None;

    if let Some(plan) = &config.audio_plan {
        if plan.subtitles.len() != verified.subtitles.len()
            || plan
                .subtitles
                .iter()
                .zip(&verified.subtitles)
                .any(|(a, b)| {
                    a.codec != b.codec
                        || a.default != b.default
                        || a.forced != b.forced
                        || a.language.as_deref().unwrap_or("und")
                            != b.language.as_deref().unwrap_or("und")
                })
        {
            return Err(VideoError::VerificationFailed(
                "Subtitle streams or dispositions changed".into(),
            ));
        }
        let out_video_start = verified.primary_video.start_time_secs.unwrap_or(0.0);
        let src_video_start = config.source_video_start_secs.unwrap_or(0.0);

        for (planned, actual) in plan.streams.iter().zip(&mut verified.audio_streams) {
            let expected_codec = planned.action.expected_output_codec();
            if actual.codec_name != expected_codec {
                return Err(VideoError::VerificationFailed(format!(
                    "Output audio stream #{} codec mismatch: expected '{expected_codec}', got '{}'",
                    planned.output_audio_index, actual.codec_name
                )));
            }
            if let (Some(exp_ch), Some(got_ch)) = (planned.source_channels, actual.channels)
                && exp_ch != got_ch
            {
                return Err(VideoError::VerificationFailed(format!(
                    "Output audio stream #{} channel count mismatch: expected {exp_ch}, got {got_ch}",
                    planned.output_audio_index
                )));
            }
            let (expected_start, expected_duration) = plan.expected_timing(planned);
            // When a WebM track starts beyond FFprobe's analysis window,
            // it can inherit the container's start and duration. Check the
            // actual first packet instead of accepting that synthetic span.
            if plan.edited()
                && verified.container == Container::Webm
                && actual.start_time_secs.unwrap_or(out_video_start) == out_video_start
                && expected_start.is_some_and(|s| s > src_video_start + 0.080)
                && let Some(tb) = actual.time_base
            {
                let packets = probe_packet_timestamps_bounded(
                    runtime,
                    temp_path,
                    actual.index,
                    tb,
                    &config.limits,
                    Some(1),
                )?;
                let first = packets
                    .timestamps
                    .first()
                    .filter(|ts| ts.pts.is_some())
                    .ok_or_else(|| {
                        VideoError::VerificationFailed(format!(
                            "Missing first audio packet on stream #{}",
                            planned.output_audio_index
                        ))
                    })?;
                actual.start_pts = first.pts;
                actual.start_time_secs = first.pts_secs;
                if actual.duration_secs == verified.duration_secs {
                    actual.duration_secs = None;
                }
            }
            // A delayed AAC track can expose a priming packet at the front
            // and one padded packet at the end, notably at 8 or 11.025 kHz.
            let priming = if plan.edited()
                && expected_codec == "aac"
                && expected_start.is_some_and(|offset| offset > 0.)
            {
                actual
                    .sample_rate
                    .filter(|r| *r >= 7350)
                    .map_or(0., |r| 1024. / f64::from(r))
            } else {
                0.
            };
            if let (Some(src_dur), Some(out_dur)) = (expected_duration, actual.duration_secs) {
                let diff = (out_dur - src_dur).abs();
                // Allow container timescale + codec priming/frame rounding
                // (50 ms for stream copy, 120 ms for AAC/Opus transcode framing).
                let tolerance = if planned.action.is_copy() {
                    0.050
                } else if out_dur > src_dur {
                    0.120_f64.max(2. * priming + 0.002)
                } else {
                    0.120
                };
                if diff > tolerance {
                    return Err(VideoError::VerificationFailed(format!(
                        "Output audio stream #{} duration mismatch: expected {src_dur:.3}s vs output {out_dur:.3}s (diff {diff:.3}s > tolerance {tolerance:.3}s)",
                        planned.output_audio_index
                    )));
                }
                max_audio_dur_diff = Some(max_audio_dur_diff.map_or(diff, |m| m.max(diff)));
            }
            if let (Some(src_a_start), Some(out_a_start)) = (expected_start, actual.start_time_secs)
            {
                let src_offset = src_a_start - src_video_start;
                let out_offset = out_a_start - out_video_start;
                let offset_diff = (out_offset - src_offset).abs();
                let tolerance = if planned.action.is_copy() {
                    if config.profile.container == Container::Webm {
                        0.050
                    } else {
                        0.040
                    }
                } else if out_offset < src_offset {
                    0.080_f64.max(priming + 0.002)
                } else {
                    0.080
                };
                if (transport == StreamTransport::Nut || plan.edited()) && offset_diff > tolerance {
                    return Err(VideoError::VerificationFailed(format!(
                        "Audio-video start offset drift on audio stream #{}: expected offset {src_offset:.4}s vs output offset {out_offset:.4}s (diff {offset_diff:.4}s > tolerance {tolerance:.4}s)",
                        planned.output_audio_index
                    )));
                }
                max_av_offset_diff =
                    Some(max_av_offset_diff.map_or(offset_diff, |m| m.max(offset_diff)));
            }
        }
    }

    // Bounded packet verification of the encoded video timeline (skipped when
    // the caller immediately runs an exhaustive presentation-order `visit_pts`
    // pass over every decoded frame).
    let packet_probe = if skip_packet_probe {
        None
    } else {
        probe_packet_timestamps_bounded(
            runtime,
            temp_path,
            verified.primary_video.index,
            verified.primary_video.time_base,
            &config.limits,
            Some(config.limits.max_buffered_timestamps),
        )
        .ok()
    };

    let output_frames = verified.primary_video.exact_frame_count.or_else(|| {
        packet_probe
            .as_ref()
            .filter(|p| !p.truncated)
            .map(|p| p.total_packets_seen)
    });

    if let Some(got_frames) = output_frames
        && got_frames != frames_encoded
    {
        return Err(VideoError::VerificationFailed(format!(
            "Output video frame count mismatch: encoded {frames_encoded} frames, output contains {got_frames}"
        )));
    }

    let output_video_pts_monotonic = true;
    let mut max_video_pts_diff_secs: Option<f64> = None;

    if let Some(pkt) = &packet_probe {
        if pkt.has_non_monotonic_pts {
            return Err(VideoError::VerificationFailed(
                "Encoded output video has non-monotonic or duplicate presentation timestamps"
                    .into(),
            ));
        }
        if transport == StreamTransport::Nut
            && !timestamp_stats.timestamps_truncated
            && !pkt.truncated
            && pkt.timestamps.len() == encoded_timestamps.len()
        {
            let pts_tolerance = if config.profile.container == Container::Webm {
                0.005
            } else {
                0.002
            };
            for (idx, (enc_ts, out_ts)) in encoded_timestamps
                .iter()
                .zip(pkt.timestamps.iter())
                .enumerate()
            {
                if let (Some(e_secs), Some(o_secs)) = (enc_ts.pts_secs, out_ts.pts_secs) {
                    let diff = (o_secs - e_secs).abs();
                    max_video_pts_diff_secs =
                        Some(max_video_pts_diff_secs.map_or(diff, |m| m.max(diff)));
                    if diff > pts_tolerance {
                        return Err(VideoError::VerificationFailed(format!(
                            "Output video PTS drift at frame {idx}: expected {e_secs:.6}s, got {o_secs:.6}s (diff {diff:.6}s > tolerance {pts_tolerance:.6}s)"
                        )));
                    }
                }
            }
        }
    }

    let expected_video_duration_secs = timestamp_stats
        .expected_duration_secs(Some(config.frame_rate))
        .or_else(|| {
            if config.frame_rate.is_valid() {
                Some(frames_encoded as f64 / config.frame_rate.as_f64())
            } else {
                None
            }
        });
    let output_video_duration_secs = verified.primary_video.duration_secs;
    let video_duration_diff_secs = match (expected_video_duration_secs, output_video_duration_secs)
    {
        (Some(exp), Some(got)) => {
            let diff = (got - exp).abs();
            // Last-frame duration in MP4/MOV/WebM may vary by up to 1 frame interval
            // (and WebM only reports format-level duration, which includes longer audio).
            let max_delta_secs = timestamp_stats
                .max_delta_ticks
                .filter(|&d| d > 0)
                .map(|d| timestamp_stats.time_base.ticks_to_secs(d))
                .unwrap_or_else(|| {
                    if config.frame_rate.is_valid() {
                        1.0 / config.frame_rate.as_f64()
                    } else {
                        0.05
                    }
                });
            let audio_longer = config.audio_plan.as_ref().is_some_and(|p| {
                p.streams
                    .iter()
                    .filter_map(|s| p.expected_timing(s).1)
                    .any(|ad| ad > exp + 0.05)
            });
            let is_format_fallback = config.profile.container == Container::Webm && audio_longer;
            let tolerance = (max_delta_secs * 1.5).max(0.080);
            if !is_format_fallback && diff > tolerance {
                return Err(VideoError::VerificationFailed(format!(
                    "Output video duration mismatch: expected {exp:.3}s, got {got:.3}s (diff {diff:.3}s > tolerance {tolerance:.3}s)"
                )));
            }
            if is_format_fallback {
                notes.push(
                    "WebM reports container-level duration spanning longer audio stream".into(),
                );
            }
            Some(diff)
        }
        _ => None,
    };

    let timeline = TimelineVerification {
        verified: true,
        expected_frames: frames_encoded,
        output_frames,
        expected_video_duration_secs,
        output_video_duration_secs,
        video_duration_diff_secs,
        expected_audio_streams,
        output_audio_streams: verified.audio_streams.len(),
        max_audio_duration_diff_secs: max_audio_dur_diff,
        max_av_offset_diff_secs: max_av_offset_diff,
        output_video_pts_monotonic,
        max_video_pts_diff_secs,
        notes,
    };

    Ok((verified, timeline))
}

/// Executes a bounded, 1-frame-in-flight streaming pipeline:
/// `FrameSource -> FrameProcessor -> FrameSink`.
///
/// Backpressure is enforced naturally: the next frame is pulled only after the
/// current frame is processed and handed to the sink, keeping peak frame memory
/// strictly O(1) regardless of video length.
pub fn run_streaming_pipeline<P, F>(
    mut source: Box<dyn FrameSource>,
    processor: &mut P,
    mut sink: Box<dyn FrameSink>,
    mut on_progress: F,
) -> Result<PipelineSummary, VideoError>
where
    P: FrameProcessor,
    F: FnMut(StreamProgress),
{
    check_cancelled()?;
    let expected_out = processor.output_format(source.format())?;
    if expected_out != sink.format() {
        return Err(VideoError::FrameContract(format!(
            "Pipeline mismatch: processor outputs {}x{} {:?}, sink expects {}x{} {:?}",
            expected_out.width,
            expected_out.height,
            expected_out.pixel_format,
            sink.format().width,
            sink.format().height,
            sink.format().pixel_format
        )));
    }

    let estimated = source.estimated_frames();
    let mut processed_count = 0u64;
    let mut frame_buf = Vec::new();

    while let Some(frame) = source.next_frame_into(&mut frame_buf)? {
        check_cancelled()?;
        let out_frame = processor.process_frame(frame)?;
        if out_frame.format != expected_out {
            return Err(VideoError::FrameContract(format!(
                "Processor produced {}x{} {:?}, promised {}x{} {:?}",
                out_frame.format.width,
                out_frame.format.height,
                out_frame.format.pixel_format,
                expected_out.width,
                expected_out.height,
                expected_out.pixel_format
            )));
        }
        let ts = out_frame.timestamp;
        sink.write_frame(&out_frame)?;
        if out_frame.format == source.format() {
            frame_buf = out_frame.data;
        }
        processed_count += 1;
        on_progress(StreamProgress {
            frames_processed: processed_count,
            estimated_frames: estimated,
            last_timestamp: Some(ts),
        });
    }

    let decode = source.finish()?;
    let encode = sink.finish()?;
    Ok(PipelineSummary { decode, encode })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::Container;

    struct ChunkedReader {
        data: Vec<u8>,
        pos: usize,
        chunk: usize,
    }

    impl Read for ChunkedReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let take = buf.len().min(self.chunk).min(self.data.len() - self.pos);
            buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
            self.pos += take;
            Ok(take)
        }
    }

    struct FailingPipeWriter {
        fail_after: usize,
        written: usize,
    }

    impl Write for FailingPipeWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written >= self.fail_after {
                return Err(std::io::Error::new(
                    ErrorKind::BrokenPipe,
                    "simulated broken pipe",
                ));
            }
            let allow = (self.fail_after - self.written).min(buf.len());
            self.written += allow;
            Ok(allow)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn raw_reader_handles_partial_reads_ordering_and_premature_eof() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let limits = VideoLimits::default();
        let fmt = FrameFormat::rgb24(4, 2); // 24 bytes/frame
        let tb = Rational::new(1, 1000).unwrap();
        let fps = Rational::new(25, 1).unwrap();

        let mut payload = vec![10u8; 24];
        payload.extend_from_slice(&[20u8; 24]);
        let pts = vec![
            FrameTimestamp::from_pts(0, Some(0), tb, Some(40)),
            FrameTimestamp::from_pts(1, Some(40), tb, Some(60)),
        ];

        // Partial reads of 5 bytes at a time across 24-byte frame boundaries.
        let mut reader = RawFrameReader::new(
            ChunkedReader {
                data: payload,
                pos: 0,
                chunk: 5,
            },
            fmt,
            fps,
            tb,
            pts,
            &limits,
        )
        .unwrap();

        let f0 = reader.next_frame().unwrap().unwrap();
        assert_eq!(f0.timestamp.index, 0);
        assert_eq!(f0.timestamp.pts, Some(0));
        assert!(f0.data.iter().all(|&b| b == 10));

        let f1 = reader.next_frame().unwrap().unwrap();
        assert_eq!(f1.timestamp.index, 1);
        assert_eq!(f1.timestamp.pts, Some(40));
        assert!(f1.data.iter().all(|&b| b == 20));
        assert!(reader.next_frame().unwrap().is_none());

        // Truncated second frame (10 of 24 bytes) must return PrematureEof.
        let truncated = vec![7u8; 24 + 10];
        let mut bad_reader = RawFrameReader::new(
            ChunkedReader {
                data: truncated,
                pos: 0,
                chunk: 7,
            },
            fmt,
            fps,
            tb,
            vec![],
            &limits,
        )
        .unwrap();
        assert!(bad_reader.next_frame().unwrap().is_some());
        let err = bad_reader.next_frame().unwrap_err();
        assert!(matches!(
            err,
            VideoError::PrematureEof {
                expected: 24,
                actual: 10,
                frame_index: 1
            }
        ));
    }

    #[test]
    fn raw_writer_enforces_order_monotonic_pts_and_handles_broken_pipe() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap();
        crate::reset();
        let limits = VideoLimits::default();
        let fmt = FrameFormat::rgb24(4, 2);
        let tb = Rational::new(1, 1000).unwrap();

        let mut writer = RawFrameWriter::new(Vec::<u8>::new(), fmt, &limits).unwrap();
        let f0 = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(100), tb, Some(40)),
            vec![1; 24],
        )
        .unwrap();
        writer.write_frame(&f0).unwrap();

        // Out-of-order index must fail.
        let bad_idx = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(2, Some(200), tb, Some(40)),
            vec![2; 24],
        )
        .unwrap();
        assert!(matches!(
            writer.write_frame(&bad_idx),
            Err(VideoError::FrameContract(_))
        ));

        // Non-monotonic PTS must fail.
        let bad_pts = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(1, Some(50), tb, Some(40)),
            vec![2; 24],
        )
        .unwrap();
        assert!(matches!(
            writer.write_frame(&bad_pts),
            Err(VideoError::FrameContract(_))
        ));

        // Broken pipe is surfaced distinctly.
        let mut broken = RawFrameWriter::new(
            FailingPipeWriter {
                fail_after: 10,
                written: 0,
            },
            fmt,
            &limits,
        )
        .unwrap();
        assert!(matches!(
            broken.write_frame(&f0),
            Err(VideoError::BrokenPipe(_))
        ));
    }

    #[test]
    fn structured_args_avoid_shell_and_disable_network_protocols() {
        let path = Path::new("/tmp/my folder/video çay.mp4");
        let decode = build_decode_args(
            path,
            2,
            FrameFormat::rgb24(320, 180),
            MediaAccelMode::CpuOnly,
        );
        let strings: Vec<String> = decode
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(strings.contains(&"-nostdin".to_string()));
        assert!(
            strings
                .windows(2)
                .any(|w| w == ["-protocol_whitelist", "file"])
        );
        assert!(strings.windows(2).any(|w| w == ["-map", "0:2"]));
        assert!(
            strings
                .windows(2)
                .any(|w| w == ["-fps_mode", "passthrough"])
        );
        assert!(strings.windows(2).any(|w| w == ["-pix_fmt", "rgb24"]));
        assert!(strings.contains(&path.to_string_lossy().into_owned()));

        let profile = EncodingProfile {
            container: Container::Webm,
            video_codec: "vp9".into(),
            encoder: "libvpx-vp9".into(),
            output_pix_fmt: "yuv420p".into(),
            extra_args: vec!["-crf".into(), "24".into(), "-b:v".into(), "0".into()],
            is_gpl_encoder: false,
        };
        let encode = build_encode_args(
            FrameFormat::rgb24(640, 360),
            Rational::new(30, 1).unwrap(),
            &profile,
            Path::new("/tmp/out.webm"),
            MediaAccelMode::CpuOnly,
        );
        let enc_strings: Vec<String> = encode
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(
            enc_strings
                .windows(2)
                .any(|w| w == ["-protocol_whitelist", "pipe"])
        );
        assert!(enc_strings.windows(2).any(|w| w == ["-c:v", "libvpx-vp9"]));
        assert!(enc_strings.windows(2).any(|w| w == ["-f", "webm"]));
    }

    #[test]
    fn fast_digest_detects_pixel_timestamp_and_length_changes() {
        let fmt = FrameFormat::rgb24(16, 16);
        let tb = Rational::new(1, 30000).unwrap();
        let base_data = vec![42u8; fmt.byte_len().unwrap()];
        let f_base = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(1001), tb, None),
            base_data.clone(),
        )
        .unwrap();

        let digest_of = |f: &VideoFrame| {
            let mut d = FastDigest256::new();
            hash_frame(&mut d, f);
            d.finalize()
        };

        let h0 = digest_of(&f_base);
        assert_eq!(h0, digest_of(&f_base));

        // 1-bit pixel flip in tail and body
        let mut flipped = base_data.clone();
        flipped[123] ^= 1;
        let f_pix = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(1001), tb, None),
            flipped,
        )
        .unwrap();
        assert_ne!(h0, digest_of(&f_pix));

        let mut flipped_tail = base_data.clone();
        *flipped_tail.last_mut().unwrap() ^= 1;
        let f_tail = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(1001), tb, None),
            flipped_tail,
        )
        .unwrap();
        assert_ne!(h0, digest_of(&f_tail));

        // PTS change
        let f_pts = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(1002), tb, None),
            base_data.clone(),
        )
        .unwrap();
        assert_ne!(h0, digest_of(&f_pts));

        // Time base change
        let tb2 = Rational::new(1, 60000).unwrap();
        let f_tb = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(1001), tb2, None),
            base_data,
        )
        .unwrap();
        assert_ne!(h0, digest_of(&f_tb));
    }

    #[test]
    fn nut_encode_scales_probesize_for_hd_and_4k_frames() {
        let profile = EncodingProfile {
            container: Container::Mp4,
            video_codec: "h264".into(),
            encoder: "libx264".into(),
            output_pix_fmt: "yuv420p".into(),
            extra_args: vec!["-crf".into(), "18".into()],
            is_gpl_encoder: true,
        };
        let to_strings = |fmt: FrameFormat| -> Vec<String> {
            build_encode_args_for_transport(
                fmt,
                Rational::new(30, 1).unwrap(),
                Rational::new(1, 30000).unwrap(),
                &profile,
                Path::new("/tmp/out.mp4"),
                MediaAccelMode::CpuOnly,
                None,
                None,
                StreamTransport::Nut,
            )
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect()
        };

        let sd = to_strings(FrameFormat::rgb24(640, 360));
        assert!(!sd.contains(&"-probesize".to_string()));

        let hd = to_strings(FrameFormat::rgb24(1280, 720));
        let expected_hd = (1280usize * 720 * 3 * 2 + 65_536).to_string();
        assert!(
            hd.windows(2)
                .any(|w| w == ["-probesize", expected_hd.as_str()])
        );

        let uhd = to_strings(FrameFormat::rgb24(3840, 2160));
        let expected_uhd = (3840usize * 2160 * 3 * 2 + 65_536).to_string();
        assert!(
            uhd.windows(2)
                .any(|w| w == ["-probesize", expected_uhd.as_str()])
        );
    }
}
