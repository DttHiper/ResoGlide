//! Minimal, dependency-free, bounded streaming NUT v3/v4 reader and writer
//! for uncompressed RGB24 video frames with exact rational time bases and
//! 64-bit integer presentation timestamps (M4.3).
//!
//! Why NUT (`-f nut`):
//! - Raw `rawvideo` pipes carry no per-frame timestamps and cannot convey VFR
//!   frame durations, nonzero starting PTS or drift-free fractional timelines.
//! - NUT is FFmpeg's built-in LGPL-2.1 streaming container (`DE nut`),
//!   available across FFmpeg 6.x–9.x on macOS arm64, Windows x64 and Linux x64.
//! - Carries exact arbitrary rational `time_base` (`num / den`) and exact
//!   integer `pts` inline with every uncompressed `RGB\x18` (`rgb24`) frame
//!   over non-seekable OS pipes (`pipe:1` / `pipe:0`), preserving O(1) frame
//!   memory, zero temporary per-frame files and zero unbounded timestamp buffers.

use crate::video::{
    FrameFormat, FrameTimestamp, Rational, VideoError, VideoFrame, VideoLimits, check_cancelled,
    stream::{BoundedTimestampTracker, TimestampStats},
};
use std::io::{ErrorKind, Read, Write};

const STREAM_CHUNK_BYTES: usize = 256 * 1024;
const MAX_CONTROL_PACKET_BYTES: usize = 1 << 20; // 1 MiB cap for NUT headers/syncpoints
const NUT_FILE_ID: &[u8; 25] = b"nut/multimedia container\0";
const SC_MAIN: [u8; 8] = [0x4E, 0x4D, 0x7A, 0x56, 0x1F, 0x5F, 0x04, 0xAD];
const SC_STREAM: [u8; 8] = [0x4E, 0x53, 0x11, 0x40, 0x5B, 0xF2, 0xF9, 0xDB];
const SC_SYNC: [u8; 8] = [0x4E, 0x4B, 0xE4, 0xAD, 0xEE, 0xCA, 0x45, 0x69];

const FLAG_KEY: u64 = 1;
const FLAG_EOR: u64 = 2;
const FLAG_CODED_PTS: u64 = 8;
const FLAG_STREAM_ID: u64 = 16;
const FLAG_SIZE_MSB: u64 = 32;
const FLAG_CHECKSUM: u64 = 64;
const FLAG_RESERVED: u64 = 128;
const FLAG_SM_DATA: u64 = 256;
const FLAG_HEADER_IDX: u64 = 1024;
const FLAG_MATCH_TIME: u64 = 2048;
const FLAG_CODED: u64 = 4096;
const FLAG_INVALID: u64 = 8192;

const WRITER_MSB_PTS_SHIFT: u64 = 7;
const WRITER_MSB_OFFSET: u64 = 1 << WRITER_MSB_PTS_SHIFT;
const WRITER_CODE_FRAME: u8 = 1;
const WRITER_CODE_EOR: u8 = 2;

/// Standard NUT MPEG-2 CRC-32 (`0x04C11DB7`, init 0, non-reflected).
pub(crate) fn nut_crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn put_v(mut val: u64, out: &mut Vec<u8>) {
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    tmp[n] = (val & 0x7F) as u8;
    n += 1;
    val >>= 7;
    while val != 0 {
        tmp[n] = ((val & 0x7F) as u8) | 0x80;
        n += 1;
        val >>= 7;
    }
    for i in (0..n).rev() {
        out.push(tmp[i]);
    }
}

fn put_s(val: i64, out: &mut Vec<u8>) {
    let v = if val <= 0 {
        val.unsigned_abs().saturating_mul(2)
    } else {
        (val as u64).saturating_mul(2).saturating_sub(1)
    };
    put_v(v, out);
}

fn put_vb(bytes: &[u8], out: &mut Vec<u8>) {
    put_v(bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

fn build_control_packet(startcode: [u8; 8], payload: &[u8]) -> Vec<u8> {
    let forward_ptr = (payload.len() + 4) as u64;
    let mut pkt = Vec::with_capacity(16 + payload.len() + 4);
    pkt.extend_from_slice(&startcode);
    put_v(forward_ptr, &mut pkt);
    if forward_ptr > 4096 {
        let hdr_crc = nut_crc32(&pkt);
        pkt.extend_from_slice(&hdr_crc.to_be_bytes());
    }
    pkt.extend_from_slice(payload);
    let crc = nut_crc32(payload);
    pkt.extend_from_slice(&crc.to_be_bytes());
    pkt
}

struct SliceCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, VideoError> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| VideoError::FrameContract("Truncated NUT control packet".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn get_v(&mut self) -> Result<u64, VideoError> {
        let mut val = 0u64;
        for _ in 0..10 {
            let b = self.read_u8()?;
            val = val.checked_shl(7).ok_or_else(|| {
                VideoError::FrameContract("NUT variable-length integer overflow".into())
            })? | u64::from(b & 0x7F);
            if b & 0x80 == 0 {
                return Ok(val);
            }
        }
        Err(VideoError::FrameContract(
            "NUT variable-length integer exceeded 10 bytes".into(),
        ))
    }

    fn get_s(&mut self) -> Result<i64, VideoError> {
        let v = self.get_v()?;
        if v & 1 == 1 {
            let mag = (v >> 1) + 1;
            i64::try_from(mag)
                .map_err(|_| VideoError::FrameContract("NUT signed integer overflow".into()))
        } else {
            let mag = v >> 1;
            i64::try_from(mag)
                .map(|m| -m)
                .map_err(|_| VideoError::FrameContract("NUT signed integer overflow".into()))
        }
    }

    fn get_vb(&mut self) -> Result<Vec<u8>, VideoError> {
        let len = usize::try_from(self.get_v()?)
            .map_err(|_| VideoError::FrameContract("NUT byte vector length overflow".into()))?;
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| VideoError::FrameContract("Truncated NUT byte vector".into()))?;
        let out = self.buf[self.pos..end].to_vec();
        self.pos = end;
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameCode {
    flags: u64,
    pts_delta: i64,
    data_size_mul: u64,
    data_size_lsb: u64,
    stream_id: u64,
    reserved_count: u64,
    header_idx: u64,
}

impl Default for FrameCode {
    fn default() -> Self {
        Self {
            flags: FLAG_INVALID,
            pts_delta: 0,
            data_size_mul: 1,
            data_size_lsb: 0,
            stream_id: 0,
            reserved_count: 0,
            header_idx: 0,
        }
    }
}

/// Bounded streaming NUT v3/v4 decoder for uncompressed `rgb24` frames with
/// exact rational time bases and presentation timestamps.
pub struct NutFrameReader<R: Read> {
    reader: R,
    format: FrameFormat,
    frame_bytes: usize,
    preferred_time_base: Option<Rational>,
    stream_time_base: Rational,
    time_bases: Vec<Rational>,
    frame_codes: [FrameCode; 256],
    elision_headers: Vec<Vec<u8>>,
    video_stream_id: Option<u64>,
    msb_pts_shift: u64,
    last_raw_pts: Option<i64>,
    last_emitted_pts: Option<i64>,
    last_emitted_tb: Option<Rational>,
    headers_initialized: bool,
    frames_read: u64,
    max_frames: u64,
    max_gap_secs: f64,
    eof: bool,
}

impl<R: Read> NutFrameReader<R> {
    pub fn new(
        reader: R,
        format: FrameFormat,
        preferred_time_base: Option<Rational>,
        limits: &VideoLimits,
    ) -> Result<Self, VideoError> {
        let frame_bytes = format.validate(limits)?;
        let default_tb = preferred_time_base
            .filter(Rational::is_valid)
            .unwrap_or(Rational { num: 1, den: 1000 });
        Ok(Self {
            reader,
            format,
            frame_bytes,
            preferred_time_base: preferred_time_base.filter(Rational::is_valid),
            stream_time_base: default_tb,
            time_bases: Vec::new(),
            frame_codes: [FrameCode::default(); 256],
            elision_headers: vec![Vec::new()],
            video_stream_id: None,
            msb_pts_shift: 7,
            last_raw_pts: None,
            last_emitted_pts: None,
            last_emitted_tb: None,
            headers_initialized: false,
            frames_read: 0,
            max_frames: limits.max_frames,
            max_gap_secs: limits.max_frame_gap_secs,
            eof: false,
        })
    }

    pub fn format(&self) -> FrameFormat {
        self.format
    }

    pub fn frames_read(&self) -> u64 {
        self.frames_read
    }

    pub fn time_base(&self) -> Rational {
        self.last_emitted_tb.unwrap_or(self.stream_time_base)
    }

    pub fn next_frame(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        let mut buf = Vec::new();
        self.next_frame_into(&mut buf)
    }

    /// Reads the next video frame, reusing `reuse`'s heap allocation when its
    /// capacity already fits one frame so streaming pipelines stay allocation-free.
    pub fn next_frame_into(
        &mut self,
        reuse: &mut Vec<u8>,
    ) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        check_cancelled()?;
        if !self.headers_initialized {
            self.read_file_id()?;
            self.headers_initialized = true;
        }

        loop {
            check_cancelled()?;
            let Some(first_byte) = self.read_opt_u8()? else {
                self.eof = true;
                return Ok(None);
            };

            if first_byte == b'N' {
                self.read_control_packet(first_byte)?;
                continue;
            }

            if self.video_stream_id.is_none() {
                return Err(VideoError::FrameContract(
                    "NUT stream delivered frame packet before stream header".into(),
                ));
            }
            if self.frames_read >= self.max_frames {
                return Err(VideoError::LimitExceeded(format!(
                    "Decoded frame count exceeded limit ({})",
                    self.max_frames
                )));
            }

            if let Some(frame) = self.read_frame_packet(first_byte, reuse)? {
                return Ok(Some(frame));
            }
        }
    }

    fn read_file_id(&mut self) -> Result<(), VideoError> {
        let mut id = [0u8; 25];
        match self.read_exact_or_eof_at_start(&mut id)? {
            false => {
                self.eof = true;
                Ok(())
            }
            true => {
                if &id != NUT_FILE_ID {
                    return Err(VideoError::FrameContract(
                        "Invalid NUT stream header (missing 'nut/multimedia container' signature)"
                            .into(),
                    ));
                }
                Ok(())
            }
        }
    }

    fn read_control_packet(&mut self, first_byte: u8) -> Result<(), VideoError> {
        let mut sc = [0u8; 8];
        sc[0] = first_byte;
        self.read_exact_checked(&mut sc[1..])?;

        let mut hdr_bytes = Vec::with_capacity(18);
        hdr_bytes.extend_from_slice(&sc);
        let forward_ptr = self.read_v_from_stream(Some(&mut hdr_bytes))?;
        if forward_ptr < 4 || forward_ptr as usize > MAX_CONTROL_PACKET_BYTES {
            return Err(VideoError::FrameContract(format!(
                "Invalid NUT packet forward_ptr ({forward_ptr} bytes)"
            )));
        }
        if forward_ptr > 4096 {
            let mut hc = [0u8; 4];
            self.read_exact_checked(&mut hc)?;
            let expected = u32::from_be_bytes(hc);
            let actual = nut_crc32(&hdr_bytes);
            if actual != expected {
                return Err(VideoError::FrameContract(
                    "NUT packet header checksum mismatch".into(),
                ));
            }
        }

        let mut pkt = vec![0u8; forward_ptr as usize];
        self.read_exact_checked(&mut pkt)?;
        let payload_len = pkt.len() - 4;
        let payload = &pkt[..payload_len];
        let stored_crc = u32::from_be_bytes([
            pkt[payload_len],
            pkt[payload_len + 1],
            pkt[payload_len + 2],
            pkt[payload_len + 3],
        ]);
        if nut_crc32(payload) != stored_crc {
            return Err(VideoError::FrameContract(
                "NUT control packet checksum mismatch".into(),
            ));
        }

        if sc == SC_MAIN {
            self.parse_main_header(payload)?;
        } else if sc == SC_STREAM {
            self.parse_stream_header(payload)?;
        } else if sc == SC_SYNC {
            self.parse_syncpoint(payload)?;
        }
        // Info, Index and other standard NUT metadata packets are skipped cleanly.
        Ok(())
    }

    fn parse_main_header(&mut self, payload: &[u8]) -> Result<(), VideoError> {
        let mut cur = SliceCursor::new(payload);
        let version = cur.get_v()?;
        if !(3..=4).contains(&version) {
            return Err(VideoError::FrameContract(format!(
                "Unsupported NUT version {version} (expected 3 or 4)"
            )));
        }
        if version > 3 {
            let _minor = cur.get_v()?;
        }
        let stream_count = cur.get_v()?;
        if stream_count == 0 || stream_count > 64 {
            return Err(VideoError::FrameContract(format!(
                "Invalid NUT stream_count {stream_count}"
            )));
        }
        let _max_distance = cur.get_v()?;
        let tb_count = cur.get_v()?;
        if tb_count == 0 || tb_count > 64 {
            return Err(VideoError::FrameContract(format!(
                "Invalid NUT time_base_count {tb_count}"
            )));
        }

        self.time_bases.clear();
        for _ in 0..tb_count {
            let num = cur.get_v()?;
            let den = cur.get_v()?;
            let tb = Rational::new(num, den)
                .filter(Rational::is_valid)
                .ok_or_else(|| {
                    VideoError::InvalidTiming(format!("Invalid NUT rational time_base {num}/{den}"))
                })?;
            self.time_bases.push(tb);
        }

        let mut tmp_pts = 0i64;
        let mut tmp_mul = 1u64;
        let mut tmp_stream = 0u64;
        let mut tmp_head_idx = 0u64;
        let mut i = 0usize;
        while i < 256 {
            let tmp_flag = cur.get_v()?;
            let tmp_fields = cur.get_v()?;
            if tmp_fields > 0 {
                tmp_pts = cur.get_s()?;
            }
            if tmp_fields > 1 {
                tmp_mul = cur.get_v()?;
            }
            if tmp_fields > 2 {
                tmp_stream = cur.get_v()?;
            }
            let tmp_size = if tmp_fields > 3 { cur.get_v()? } else { 0 };
            let tmp_res = if tmp_fields > 4 { cur.get_v()? } else { 0 };
            let count = if tmp_fields > 5 {
                cur.get_v()?
            } else {
                tmp_mul.saturating_sub(tmp_size)
            };
            if tmp_fields > 6 {
                let _tmp_match = cur.get_s()?;
            }
            if tmp_fields > 7 {
                tmp_head_idx = cur.get_v()?;
            }
            for _ in 8..tmp_fields {
                let _ = cur.get_v()?;
            }
            if count == 0 || count > 256 {
                return Err(VideoError::FrameContract(format!(
                    "Invalid NUT frame_code table count {count}"
                )));
            }
            for j in 0..count {
                if i == b'N' as usize {
                    self.frame_codes[i] = FrameCode::default();
                    i += 1;
                }
                if i >= 256 {
                    return Err(VideoError::FrameContract(
                        "NUT frame_code table exceeded 256 entries".into(),
                    ));
                }
                self.frame_codes[i] = FrameCode {
                    flags: tmp_flag,
                    pts_delta: tmp_pts,
                    data_size_mul: tmp_mul,
                    data_size_lsb: tmp_size.saturating_add(j),
                    stream_id: tmp_stream,
                    reserved_count: tmp_res,
                    header_idx: tmp_head_idx,
                };
                i += 1;
            }
        }
        self.frame_codes[b'N' as usize] = FrameCode::default();

        let header_count_minus1 = cur.get_v()?;
        if header_count_minus1 > 128 {
            return Err(VideoError::FrameContract(format!(
                "Invalid NUT elision header count {header_count_minus1}"
            )));
        }
        self.elision_headers.clear();
        self.elision_headers.push(Vec::new());
        for _ in 0..header_count_minus1 {
            self.elision_headers.push(cur.get_vb()?);
        }
        Ok(())
    }

    fn parse_stream_header(&mut self, payload: &[u8]) -> Result<(), VideoError> {
        let mut cur = SliceCursor::new(payload);
        let stream_id = cur.get_v()?;
        let stream_class = cur.get_v()?;
        let fourcc = cur.get_vb()?;
        let tb_id = usize::try_from(cur.get_v()?)
            .map_err(|_| VideoError::FrameContract("NUT time_base_id overflow".into()))?;
        let msb_pts_shift = cur.get_v()?;
        let _max_pts_distance = cur.get_v()?;
        let _decode_delay = cur.get_v()?;
        let _stream_flags = cur.get_v()?;
        let _codec_specific = cur.get_vb()?;

        if stream_class != 0 {
            return Ok(());
        }
        let tb = *self.time_bases.get(tb_id).ok_or_else(|| {
            VideoError::InvalidTiming(format!(
                "NUT stream references unknown time_base_id {tb_id}"
            ))
        })?;
        if msb_pts_shift > 62 {
            return Err(VideoError::InvalidTiming(format!(
                "Invalid NUT msb_pts_shift {msb_pts_shift}"
            )));
        }
        if fourcc != b"RGB\x18" {
            return Err(VideoError::FrameContract(format!(
                "Unexpected NUT video fourcc {:?}; expected RGB24 ('RGB\\x18')",
                String::from_utf8_lossy(&fourcc)
            )));
        }
        let width = u32::try_from(cur.get_v()?)
            .map_err(|_| VideoError::FrameContract("NUT video width overflow".into()))?;
        let height = u32::try_from(cur.get_v()?)
            .map_err(|_| VideoError::FrameContract("NUT video height overflow".into()))?;
        if (width, height) != (self.format.width, self.format.height) {
            return Err(VideoError::FrameContract(format!(
                "NUT decoded dimensions {}x{} do not match expected {}x{}",
                width, height, self.format.width, self.format.height
            )));
        }

        self.video_stream_id = Some(stream_id);
        self.stream_time_base = tb;
        self.msb_pts_shift = msb_pts_shift;
        Ok(())
    }

    fn parse_syncpoint(&mut self, payload: &[u8]) -> Result<(), VideoError> {
        let mut cur = SliceCursor::new(payload);
        let coded_ts = cur.get_v()?;
        let _back_ptr = cur.get_v()?;
        let tb_count = self.time_bases.len() as u64;
        if tb_count == 0 {
            return Ok(());
        }
        let tb_id = (coded_ts % tb_count) as usize;
        let ts_val = i64::try_from(coded_ts / tb_count)
            .map_err(|_| VideoError::InvalidTiming("NUT syncpoint timestamp overflow".into()))?;
        if let Some(&sp_tb) = self.time_bases.get(tb_id)
            && let Some(rescaled) = Rational::rescale_q(ts_val, sp_tb, self.stream_time_base)
        {
            self.last_raw_pts = Some(rescaled);
        }
        Ok(())
    }

    fn read_frame_packet(
        &mut self,
        code: u8,
        reuse: &mut Vec<u8>,
    ) -> Result<Option<VideoFrame>, VideoError> {
        let fc = self.frame_codes[code as usize];
        if fc.flags & FLAG_INVALID != 0 {
            return Err(VideoError::FrameContract(format!(
                "Invalid NUT frame code 0x{code:02X}"
            )));
        }

        let mut hdr_bytes = Vec::with_capacity(32);
        hdr_bytes.push(code);

        let mut flags = fc.flags;
        if flags & FLAG_CODED != 0 {
            flags ^= self.read_v_from_stream(Some(&mut hdr_bytes))?;
        }
        if flags & FLAG_INVALID != 0 {
            return Err(VideoError::FrameContract(
                "NUT frame header flagged invalid".into(),
            ));
        }

        let stream_id = if flags & FLAG_STREAM_ID != 0 {
            self.read_v_from_stream(Some(&mut hdr_bytes))?
        } else {
            fc.stream_id
        };

        let pts = if flags & FLAG_CODED_PTS != 0 {
            let coded_pts = self.read_v_from_stream(Some(&mut hdr_bytes))?;
            let shift_bound = 1u64 << self.msb_pts_shift;
            if coded_pts < shift_bound {
                // Exact FFmpeg `ff_lsb2full`: `mask = (1 << shift) - 1`,
                // `delta = last_pts - mask / 2`, mapping `[last - mask/2, last + mask/2 + 1]`.
                let mask = (shift_bound - 1) as i64;
                let last = self.last_raw_pts.unwrap_or(0);
                let delta = last.saturating_sub(mask / 2);
                ((coded_pts as i64).wrapping_sub(delta) & mask).wrapping_add(delta)
            } else {
                i64::try_from(coded_pts - shift_bound)
                    .map_err(|_| VideoError::InvalidTiming("NUT coded_pts overflow".into()))?
            }
        } else {
            self.last_raw_pts
                .unwrap_or(0)
                .checked_add(fc.pts_delta)
                .ok_or_else(|| VideoError::InvalidTiming("NUT delta PTS overflow".into()))?
        };

        let data_size = if flags & FLAG_SIZE_MSB != 0 {
            let msb = self.read_v_from_stream(Some(&mut hdr_bytes))?;
            fc.data_size_lsb
                .checked_add(msb.checked_mul(fc.data_size_mul).ok_or_else(|| {
                    VideoError::FrameContract("NUT frame size multiplication overflow".into())
                })?)
                .ok_or_else(|| VideoError::FrameContract("NUT frame size overflow".into()))?
        } else {
            fc.data_size_lsb
        };

        if flags & FLAG_MATCH_TIME != 0 {
            let _ = self.read_v_from_stream(Some(&mut hdr_bytes))?;
        }
        let header_idx = if flags & FLAG_HEADER_IDX != 0 {
            self.read_v_from_stream(Some(&mut hdr_bytes))?
        } else {
            fc.header_idx
        };
        let reserved = if flags & FLAG_RESERVED != 0 {
            self.read_v_from_stream(Some(&mut hdr_bytes))?
        } else {
            fc.reserved_count
        };
        for _ in 0..reserved {
            let _ = self.read_v_from_stream(Some(&mut hdr_bytes))?;
        }
        if flags & FLAG_CHECKSUM != 0 {
            let mut crc_bytes = [0u8; 4];
            self.read_exact_checked(&mut crc_bytes)?;
            let expected = u32::from_be_bytes(crc_bytes);
            if nut_crc32(&hdr_bytes) != expected {
                return Err(VideoError::FrameContract(
                    "NUT frame header checksum mismatch".into(),
                ));
            }
        }

        // Skip optional side/metadata block if flagged in NUT v4 streams.
        let mut payload_len = usize::try_from(data_size)
            .map_err(|_| VideoError::FrameContract("NUT payload length overflow".into()))?;
        if flags & FLAG_SM_DATA != 0 {
            let sm_len = self.skip_sm_data()?;
            let sm_len2 = self.skip_sm_data()?;
            let total_sm = sm_len.saturating_add(sm_len2);
            payload_len = payload_len.saturating_sub(total_sm);
        }

        if flags & FLAG_EOR != 0 {
            // End-of-relevance marker carries no pixel payload.
            if payload_len > 0 {
                self.skip_bytes(payload_len)?;
            }
            return Ok(None);
        }

        if Some(stream_id) != self.video_stream_id {
            self.skip_bytes(payload_len)?;
            return Ok(None);
        }

        let prefix = self
            .elision_headers
            .get(header_idx as usize)
            .ok_or_else(|| {
                VideoError::FrameContract(format!("Invalid NUT elision header index {header_idx}"))
            })?;
        let total_frame_bytes = prefix
            .len()
            .checked_add(payload_len)
            .ok_or_else(|| VideoError::FrameContract("NUT frame payload size overflow".into()))?;
        if total_frame_bytes != self.frame_bytes {
            return Err(VideoError::FrameContract(format!(
                "NUT frame {} byte length mismatch: expected {} bytes, got {}",
                self.frames_read, self.frame_bytes, total_frame_bytes
            )));
        }

        let mut buf = std::mem::take(reuse);
        buf.resize(self.frame_bytes, 0);
        buf[..prefix.len()].copy_from_slice(prefix);
        let mut filled = prefix.len();
        while filled < self.frame_bytes {
            check_cancelled()?;
            let to_read = (self.frame_bytes - filled).min(STREAM_CHUNK_BYTES);
            match self.reader.read(&mut buf[filled..filled + to_read]) {
                Ok(0) => {
                    *reuse = buf;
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

        self.last_raw_pts = Some(pts);

        // Preserve the source container's exact rational time base whenever
        // conversion from NUT's stream time base has zero mathematical remainder.
        let (emitted_pts, emitted_tb) = if let Some(pref_tb) = self.preferred_time_base {
            if self.last_emitted_tb.is_none_or(|tb| tb == pref_tb)
                && let Some(exact) = Rational::rescale_q_exact(pts, self.stream_time_base, pref_tb)
            {
                (exact, pref_tb)
            } else if let Some(prev_tb) = self.last_emitted_tb
                && prev_tb != self.stream_time_base
                && let Some(rescaled) = Rational::rescale_q(pts, self.stream_time_base, prev_tb)
            {
                (rescaled, prev_tb)
            } else {
                (pts, self.stream_time_base)
            }
        } else {
            (pts, self.stream_time_base)
        };

        if emitted_pts < 0 {
            return Err(VideoError::InvalidTiming(format!(
                "Decoded negative video PTS {emitted_pts} at frame {}",
                self.frames_read
            )));
        }
        if let Some(prev) = self.last_emitted_pts {
            if emitted_pts <= prev {
                return Err(VideoError::InvalidTiming(format!(
                    "Non-increasing decoded video PTS at frame {}: {emitted_pts} <= {prev}",
                    self.frames_read
                )));
            }
            let delta = emitted_pts - prev;
            if self.max_gap_secs > 0.0 && emitted_tb.is_valid() {
                let gap_secs = emitted_tb.ticks_to_secs(delta);
                if gap_secs > self.max_gap_secs {
                    return Err(VideoError::InvalidTiming(format!(
                        "Malformed decoded timestamp discontinuity at frame {}: gap {gap_secs:.3}s exceeds limit {:.1}s",
                        self.frames_read, self.max_gap_secs
                    )));
                }
            }
        }

        self.last_emitted_pts = Some(emitted_pts);
        self.last_emitted_tb = Some(emitted_tb);

        let idx = self.frames_read;
        self.frames_read += 1;
        let ts = FrameTimestamp::from_pts(idx, Some(emitted_pts), emitted_tb, None);
        Ok(Some(VideoFrame::new(self.format, ts, buf)?))
    }

    fn skip_sm_data(&mut self) -> Result<usize, VideoError> {
        let mut consumed = 0usize;
        let count = self.read_v_counting(&mut consumed)?;
        for _ in 0..count {
            let name_len = usize::try_from(self.read_v_counting(&mut consumed)?)
                .map_err(|_| VideoError::FrameContract("NUT sm_data name overflow".into()))?;
            self.skip_bytes(name_len)?;
            consumed = consumed.saturating_add(name_len);
            let value = self.read_s_counting(&mut consumed)?;
            match value {
                -1 => {
                    let s_len =
                        usize::try_from(self.read_v_counting(&mut consumed)?).map_err(|_| {
                            VideoError::FrameContract("NUT sm_data str overflow".into())
                        })?;
                    self.skip_bytes(s_len)?;
                    consumed = consumed.saturating_add(s_len);
                }
                -2 => {
                    let t_len =
                        usize::try_from(self.read_v_counting(&mut consumed)?).map_err(|_| {
                            VideoError::FrameContract("NUT sm_data type overflow".into())
                        })?;
                    self.skip_bytes(t_len)?;
                    consumed = consumed.saturating_add(t_len);
                    let v_len =
                        usize::try_from(self.read_v_counting(&mut consumed)?).map_err(|_| {
                            VideoError::FrameContract("NUT sm_data val overflow".into())
                        })?;
                    self.skip_bytes(v_len)?;
                    consumed = consumed.saturating_add(v_len);
                }
                -3 => {
                    let _ = self.read_s_counting(&mut consumed)?;
                }
                -4 => {
                    let _ = self.read_v_counting(&mut consumed)?;
                }
                v if v < -4 => {
                    let _ = self.read_v_counting(&mut consumed)?;
                }
                _ => {}
            }
        }
        Ok(consumed)
    }

    fn read_v_counting(&mut self, consumed: &mut usize) -> Result<u64, VideoError> {
        let mut val = 0u64;
        for _ in 0..10 {
            let b = self.read_req_u8()?;
            *consumed = consumed.saturating_add(1);
            val = val
                .checked_shl(7)
                .ok_or_else(|| VideoError::FrameContract("NUT v-int overflow".into()))?
                | u64::from(b & 0x7F);
            if b & 0x80 == 0 {
                return Ok(val);
            }
        }
        Err(VideoError::FrameContract(
            "NUT v-int exceeded 10 bytes".into(),
        ))
    }

    fn read_s_counting(&mut self, consumed: &mut usize) -> Result<i64, VideoError> {
        let v = self.read_v_counting(consumed)?;
        if v & 1 == 1 {
            i64::try_from((v >> 1) + 1)
                .map_err(|_| VideoError::FrameContract("NUT s-int overflow".into()))
        } else {
            i64::try_from(v >> 1)
                .map(|m| -m)
                .map_err(|_| VideoError::FrameContract("NUT s-int overflow".into()))
        }
    }

    fn skip_bytes(&mut self, mut remaining: usize) -> Result<(), VideoError> {
        let mut scratch = [0u8; 4096];
        while remaining > 0 {
            check_cancelled()?;
            let step = remaining.min(scratch.len());
            self.read_exact_checked(&mut scratch[..step])?;
            remaining -= step;
        }
        Ok(())
    }

    fn read_opt_u8(&mut self) -> Result<Option<u8>, VideoError> {
        let mut b = [0u8; 1];
        loop {
            check_cancelled()?;
            match self.reader.read(&mut b) {
                Ok(0) => return Ok(None),
                Ok(_) => return Ok(Some(b[0])),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(VideoError::Io(e)),
            }
        }
    }

    fn read_req_u8(&mut self) -> Result<u8, VideoError> {
        self.read_opt_u8()?.ok_or(VideoError::PrematureEof {
            expected: self.frame_bytes,
            actual: 0,
            frame_index: self.frames_read,
        })
    }

    fn read_v_from_stream(&mut self, mut track: Option<&mut Vec<u8>>) -> Result<u64, VideoError> {
        let mut val = 0u64;
        for _ in 0..10 {
            let b = self.read_req_u8()?;
            if let Some(buf) = track.as_deref_mut() {
                buf.push(b);
            }
            val = val
                .checked_shl(7)
                .ok_or_else(|| VideoError::FrameContract("NUT v-int overflow".into()))?
                | u64::from(b & 0x7F);
            if b & 0x80 == 0 {
                return Ok(val);
            }
        }
        Err(VideoError::FrameContract(
            "NUT v-int exceeded 10 bytes".into(),
        ))
    }

    fn read_exact_or_eof_at_start(&mut self, buf: &mut [u8]) -> Result<bool, VideoError> {
        let mut filled = 0usize;
        while filled < buf.len() {
            check_cancelled()?;
            match self.reader.read(&mut buf[filled..]) {
                Ok(0) => {
                    if filled == 0 {
                        return Ok(false);
                    }
                    return Err(VideoError::PrematureEof {
                        expected: buf.len(),
                        actual: filled,
                        frame_index: self.frames_read,
                    });
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(VideoError::Io(e)),
            }
        }
        Ok(true)
    }

    fn read_exact_checked(&mut self, buf: &mut [u8]) -> Result<(), VideoError> {
        let mut filled = 0usize;
        while filled < buf.len() {
            check_cancelled()?;
            match self.reader.read(&mut buf[filled..]) {
                Ok(0) => {
                    return Err(VideoError::PrematureEof {
                        expected: buf.len(),
                        actual: filled,
                        frame_index: self.frames_read,
                    });
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(VideoError::Io(e)),
            }
        }
        Ok(())
    }
}

/// Bounded streaming NUT v3 encoder for uncompressed `rgb24` frames carrying
/// exact rational time bases and integer 64-bit presentation timestamps.
pub struct NutFrameWriter<W: Write> {
    writer: W,
    format: FrameFormat,
    frame_bytes: usize,
    time_base: Rational,
    header_written: bool,
    frames_written: u64,
    max_frames: u64,
    last_pts: Option<i64>,
    last_duration_ticks: Option<i64>,
    tracker: BoundedTimestampTracker,
    hdr_buf: Vec<u8>,
    sp_payload: Vec<u8>,
}

impl<W: Write> NutFrameWriter<W> {
    pub fn new(
        writer: W,
        format: FrameFormat,
        time_base: Rational,
        limits: &VideoLimits,
    ) -> Result<Self, VideoError> {
        let frame_bytes = format.validate(limits)?;
        if !time_base.is_valid() {
            return Err(VideoError::InvalidTiming(format!(
                "NUT writer requires a positive rational time_base, got {time_base}"
            )));
        }
        let tb = time_base.reduce();
        Ok(Self {
            writer,
            format,
            frame_bytes,
            time_base: tb,
            header_written: false,
            frames_written: 0,
            max_frames: limits.max_frames,
            last_pts: None,
            last_duration_ticks: None,
            tracker: BoundedTimestampTracker::new(
                tb,
                limits.max_buffered_timestamps,
                limits.max_frame_gap_secs,
                true,
            ),
            hdr_buf: Vec::with_capacity(64),
            sp_payload: Vec::with_capacity(24),
        })
    }

    pub fn write_frame(&mut self, frame: &VideoFrame) -> Result<(), VideoError> {
        self.write_frame_parts(frame.format, frame.timestamp, &frame.data)
    }

    /// Streams one RGB24 frame from borrowed metadata and pixel bytes without
    /// requiring callers to clone the frame buffer when re-indexing timestamps.
    pub fn write_frame_parts(
        &mut self,
        format: FrameFormat,
        timestamp: FrameTimestamp,
        data: &[u8],
    ) -> Result<(), VideoError> {
        check_cancelled()?;
        if self.frames_written >= self.max_frames {
            return Err(VideoError::LimitExceeded(format!(
                "Encoded frame count exceeded limit ({})",
                self.max_frames
            )));
        }
        if format != self.format {
            return Err(VideoError::FrameContract(format!(
                "NUT encoder expected {}x{} {:?}, received {}x{} {:?}",
                self.format.width,
                self.format.height,
                self.format.pixel_format,
                format.width,
                format.height,
                format.pixel_format
            )));
        }
        if data.len() != self.frame_bytes {
            return Err(VideoError::FrameContract(format!(
                "NUT encoder expected {} bytes per frame, received {}",
                self.frame_bytes,
                data.len()
            )));
        }
        if timestamp.index != self.frames_written {
            return Err(VideoError::FrameContract(format!(
                "Out-of-order frame index: expected {}, got {}",
                self.frames_written, timestamp.index
            )));
        }

        let raw_pts = timestamp.pts.ok_or_else(|| {
            VideoError::InvalidTiming(format!(
                "Frame {} is missing presentation timestamp required for NUT streaming",
                timestamp.index
            ))
        })?;
        let pts = if timestamp.time_base == self.time_base {
            raw_pts
        } else {
            Rational::rescale_q(raw_pts, timestamp.time_base, self.time_base).ok_or_else(|| {
                VideoError::InvalidTiming(format!(
                    "Failed to rescale frame {} PTS from {} to {}",
                    timestamp.index, timestamp.time_base, self.time_base
                ))
            })?
        };
        if pts < 0 {
            return Err(VideoError::InvalidTiming(format!(
                "Negative video PTS ({pts}) at frame {} is not representable in NUT stream",
                timestamp.index
            )));
        }
        let duration_ticks = timestamp.duration_ticks.and_then(|d| {
            if timestamp.time_base == self.time_base {
                Some(d)
            } else {
                Rational::rescale_q(d, timestamp.time_base, self.time_base)
            }
        });

        let normalized_ts =
            FrameTimestamp::from_pts(timestamp.index, Some(pts), self.time_base, duration_ticks);
        self.tracker.record(normalized_ts)?;

        if !self.header_written {
            let hdr = self.build_headers();
            self.write_all_chunked(&hdr)?;
            self.header_written = true;
        }

        // Write a compact syncpoint + frame header in one coalesced buffer so
        // arbitrary VFR jumps and large uncompressed RGB24 frames remain strictly
        // spec-compliant without per-frame heap allocations or extra pipe writes.
        let pts_u64 = pts as u64;
        self.sp_payload.clear();
        put_v(pts_u64, &mut self.sp_payload);
        put_v(0, &mut self.sp_payload);

        self.hdr_buf.clear();
        let forward_ptr = (self.sp_payload.len() + 4) as u64;
        self.hdr_buf.extend_from_slice(&SC_SYNC);
        put_v(forward_ptr, &mut self.hdr_buf);
        self.hdr_buf.extend_from_slice(&self.sp_payload);
        let sp_crc = nut_crc32(&self.sp_payload);
        self.hdr_buf.extend_from_slice(&sp_crc.to_be_bytes());

        let fhdr_start = self.hdr_buf.len();
        self.hdr_buf.push(WRITER_CODE_FRAME);
        put_v(
            pts_u64.checked_add(WRITER_MSB_OFFSET).ok_or_else(|| {
                VideoError::InvalidTiming("NUT PTS overflow adding MSB offset".into())
            })?,
            &mut self.hdr_buf,
        );
        put_v(self.frame_bytes as u64, &mut self.hdr_buf);
        let crc = nut_crc32(&self.hdr_buf[fhdr_start..]);
        self.hdr_buf.extend_from_slice(&crc.to_be_bytes());

        let hdr_buf = std::mem::take(&mut self.hdr_buf);
        let hdr_res = self.write_all_chunked(&hdr_buf);
        self.hdr_buf = hdr_buf;
        hdr_res?;
        self.write_all_chunked(data)?;

        self.last_pts = Some(pts);
        self.last_duration_ticks = duration_ticks.filter(|&d| d > 0);
        self.frames_written += 1;
        Ok(())
    }

    pub(crate) fn into_inner_with_stats(
        mut self,
    ) -> Result<(W, u64, TimestampStats, Vec<FrameTimestamp>), VideoError> {
        if self.header_written
            && let (Some(last_pts), Some(dur)) = (self.last_pts, self.last_duration_ticks)
            && let Some(eor_pts) = last_pts.checked_add(dur)
            && eor_pts > last_pts
        {
            let eor_u64 = eor_pts as u64;
            let mut sp_payload = Vec::with_capacity(16);
            put_v(eor_u64, &mut sp_payload);
            put_v(0, &mut sp_payload);
            let sp = build_control_packet(SC_SYNC, &sp_payload);
            let _ = self.write_all_chunked(&sp);

            if let Some(coded) = eor_u64.checked_add(WRITER_MSB_OFFSET) {
                let mut eor_hdr = Vec::with_capacity(20);
                eor_hdr.push(WRITER_CODE_EOR);
                put_v(coded, &mut eor_hdr);
                let crc = nut_crc32(&eor_hdr);
                eor_hdr.extend_from_slice(&crc.to_be_bytes());
                let _ = self.write_all_chunked(&eor_hdr);
            }
        }

        if let Err(e) = self.writer.flush()
            && e.kind() != ErrorKind::BrokenPipe
        {
            return Err(VideoError::Io(e));
        }
        let (stats, timestamps) = self.tracker.into_parts();
        Ok((self.writer, self.frames_written, stats, timestamps))
    }

    fn build_headers(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(NUT_FILE_ID);

        // Main header (NUT v3, single stream, exact rational time_base).
        let mut main = Vec::with_capacity(128);
        put_v(3, &mut main); // version
        put_v(1, &mut main); // stream_count
        put_v(65536, &mut main); // max_distance
        put_v(1, &mut main); // time_base_count
        put_v(self.time_base.num, &mut main);
        put_v(self.time_base.den, &mut main);

        let push_fc = |dst: &mut Vec<u8>, flags: u64, count: u64| {
            put_v(flags, dst);
            put_v(6, dst); // fields: pts, mul, stream, size, res, count
            put_s(0, dst); // pts_delta
            put_v(1, dst); // data_size_mul
            put_v(0, dst); // stream_id
            put_v(0, dst); // data_size_lsb
            put_v(0, dst); // reserved_count
            put_v(count, dst); // count
        };

        // Frame code table covering 0..255 while respecting NUT's reserved 'N' (78) skip.
        push_fc(&mut main, FLAG_INVALID, 1); // 0
        push_fc(
            &mut main,
            FLAG_KEY | FLAG_CODED_PTS | FLAG_SIZE_MSB | FLAG_CHECKSUM,
            1,
        ); // 1 (WRITER_CODE_FRAME)
        push_fc(
            &mut main,
            FLAG_KEY | FLAG_EOR | FLAG_CODED_PTS | FLAG_CHECKSUM,
            1,
        ); // 2 (WRITER_CODE_EOR)
        push_fc(&mut main, FLAG_INVALID, 75); // 3..=77
        push_fc(&mut main, FLAG_INVALID, 177); // 79..=255 ('N'=78 auto-skipped)
        put_v(0, &mut main); // header_count_minus1

        out.extend_from_slice(&build_control_packet(SC_MAIN, &main));

        // Stream header (video, rawvideo RGB24).
        let max_pts_distance = self.time_base.den.saturating_mul(120).max(65536);
        let mut st = Vec::with_capacity(64);
        put_v(0, &mut st); // stream_id
        put_v(0, &mut st); // stream_class = video
        put_vb(b"RGB\x18", &mut st); // fourcc for rgb24
        put_v(0, &mut st); // time_base_id
        put_v(WRITER_MSB_PTS_SHIFT, &mut st);
        put_v(max_pts_distance, &mut st);
        put_v(0, &mut st); // decode_delay
        put_v(0, &mut st); // stream_flags
        put_vb(&[], &mut st); // codec_specific_data
        put_v(u64::from(self.format.width), &mut st);
        put_v(u64::from(self.format.height), &mut st);
        put_v(0, &mut st); // sample_width
        put_v(0, &mut st); // sample_height
        put_v(0, &mut st); // colorspace_type

        out.extend_from_slice(&build_control_packet(SC_STREAM, &st));
        out
    }

    fn write_all_chunked(&mut self, data: &[u8]) -> Result<(), VideoError> {
        let mut offset = 0usize;
        while offset < data.len() {
            check_cancelled()?;
            let end = (offset + STREAM_CHUNK_BYTES).min(data.len());
            match self.writer.write(&data[offset..end]) {
                Ok(0) => {
                    return Err(VideoError::BrokenPipe(
                        "Zero-byte write while streaming NUT frame to encoder".into(),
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn nut_writer_and_reader_roundtrip_vfr_nonzero_pts_and_exact_pixels() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::reset();
        let limits = VideoLimits::default();
        let fmt = FrameFormat::rgb24(16, 12);
        let tb = Rational::new(1, 30000).unwrap();
        let byte_len = fmt.byte_len().unwrap();

        let pts_list = [15000i64, 16500, 21000, 22200, 28500];
        let mut wire = Vec::new();
        {
            let mut writer = NutFrameWriter::new(&mut wire, fmt, tb, &limits).unwrap();
            for (idx, &pts) in pts_list.iter().enumerate() {
                let mut data = vec![0u8; byte_len];
                data[0] = (idx * 37) as u8;
                data[byte_len - 1] = (200 - idx * 19) as u8;
                let ts = FrameTimestamp::from_pts(idx as u64, Some(pts), tb, Some(3000));
                let frame = VideoFrame::new(fmt, ts, data).unwrap();
                writer.write_frame(&frame).unwrap();
            }
            let (_, count, stats, timestamps) = writer.into_inner_with_stats().unwrap();
            assert_eq!(count, 5);
            assert_eq!(timestamps.len(), 5);
            assert_eq!(stats.first_pts, Some(15000));
            assert_eq!(stats.last_pts, Some(28500));
            assert_eq!(stats.min_delta_ticks, Some(1200));
            assert_eq!(stats.max_delta_ticks, Some(6300));
            assert!(!stats.timestamps_truncated);
        }

        let mut reader = NutFrameReader::new(Cursor::new(wire), fmt, Some(tb), &limits).unwrap();
        let mut read_pts = Vec::new();
        let mut idx = 0usize;
        while let Some(frame) = reader.next_frame().unwrap() {
            assert_eq!(frame.format, fmt);
            assert_eq!(frame.timestamp.index, idx as u64);
            assert_eq!(frame.timestamp.time_base, tb);
            assert_eq!(frame.data[0], (idx * 37) as u8);
            assert_eq!(frame.data[byte_len - 1], (200 - idx * 19) as u8);
            read_pts.push(frame.timestamp.pts.unwrap());
            idx += 1;
        }
        assert_eq!(read_pts, pts_list);
        assert_eq!(reader.frames_read(), 5);
    }

    #[test]
    fn nut_rejects_duplicate_decreasing_negative_and_discontinuous_pts() {
        let _guard = crate::CANCEL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::reset();
        let limits = VideoLimits {
            max_frame_gap_secs: 5.0,
            max_buffered_timestamps: 4,
            ..VideoLimits::default()
        };
        let fmt = FrameFormat::rgb24(4, 4);
        let tb = Rational::new(1, 1000).unwrap();
        let bytes = vec![12u8; fmt.byte_len().unwrap()];

        // Negative PTS rejected cleanly.
        let mut sink = Vec::new();
        let mut w = NutFrameWriter::new(&mut sink, fmt, tb, &limits).unwrap();
        let neg = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(-10), tb, None),
            bytes.clone(),
        )
        .unwrap();
        assert!(matches!(
            w.write_frame(&neg),
            Err(VideoError::InvalidTiming(_))
        ));

        // Duplicate PTS rejected cleanly.
        let mut sink2 = Vec::new();
        let mut w2 = NutFrameWriter::new(&mut sink2, fmt, tb, &limits).unwrap();
        let f0 = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(0, Some(100), tb, None),
            bytes.clone(),
        )
        .unwrap();
        let f1_dup = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(1, Some(100), tb, None),
            bytes.clone(),
        )
        .unwrap();
        w2.write_frame(&f0).unwrap();
        assert!(matches!(
            w2.write_frame(&f1_dup),
            Err(VideoError::InvalidTiming(_))
        ));

        // Discontinuity gap > max_frame_gap_secs rejected cleanly.
        let mut sink3 = Vec::new();
        let mut w3 = NutFrameWriter::new(&mut sink3, fmt, tb, &limits).unwrap();
        w3.write_frame(&f0).unwrap();
        let f1_jump = VideoFrame::new(
            fmt,
            FrameTimestamp::from_pts(1, Some(10_000), tb, None),
            bytes.clone(),
        )
        .unwrap();
        assert!(matches!(
            w3.write_frame(&f1_jump),
            Err(VideoError::InvalidTiming(_))
        ));

        // Bounded timestamp buffer caps retained entries while tracking exact stats.
        let mut sink4 = Vec::new();
        let mut w4 = NutFrameWriter::new(&mut sink4, fmt, tb, &limits).unwrap();
        for i in 0..10u64 {
            let f = VideoFrame::new(
                fmt,
                FrameTimestamp::from_pts(i, Some((i * 40) as i64), tb, Some(40)),
                bytes.clone(),
            )
            .unwrap();
            w4.write_frame(&f).unwrap();
        }
        let (_, count, stats, buffered) = w4.into_inner_with_stats().unwrap();
        assert_eq!(count, 10);
        assert_eq!(buffered.len(), 4);
        assert!(stats.timestamps_truncated);
        assert_eq!(stats.first_pts, Some(0));
        assert_eq!(stats.last_pts, Some(360));
    }
}
