//! NVIDIA's Windows wheels use local ZIP headers with explicit lengths.
//! Read only stored/DEFLATE entries. Never interpret member names as paths.
use super::{INVALID, Reply, STORAGE, archive};
use flate2::read::DeflateDecoder;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::atomic::AtomicBool,
};

pub(super) const REQUIRED: [&str; 3] = [
    "nvinfer_10.dll",
    "nvinfer_plugin_10.dll",
    "nvonnxparser_10.dll",
];

pub(super) fn dll(name: &str) -> bool {
    REQUIRED.contains(&name)
        || name
            .strip_prefix("nvinfer_builder_resource_")
            .and_then(|v| v.strip_suffix("_10.dll"))
            .is_some_and(|v| {
                v == "ptx"
                    || v.strip_prefix("sm").is_some_and(|sm| {
                        (2..=3).contains(&sm.len()) && sm.bytes().all(|c| c.is_ascii_digit())
                    })
            })
}

fn member<'a>(name: &'a str, meta: &str) -> Option<&'a str> {
    if let Some(file) = name.strip_prefix("tensorrt_libs/") {
        return dll(file).then_some(file);
    }
    name.strip_prefix(meta)
        .filter(|s| matches!(*s, "LICENSE.txt" | "RECORD"))
}

pub(super) fn extract(
    mut input: impl Read + Seek,
    dir: &Path,
    meta: &str,
    cancel: &AtomicBool,
) -> Reply<()> {
    let mut remaining = 5u64 << 30;
    let mut builder = false;
    for _ in 0..128 {
        archive::checkpoint(cancel)?;
        let mut header = [0; 30];
        input.read_exact(&mut header).map_err(|_| INVALID)?;
        if &header[..4] == b"PK\x01\x02" {
            if builder
                && REQUIRED
                    .into_iter()
                    .chain(["RECORD", "LICENSE.txt"])
                    .all(|name| dir.join(name).is_file())
            {
                return Ok(());
            }
            break;
        }
        let word = |i| u16::from_le_bytes([header[i], header[i + 1]]);
        let dword = |i| u64::from(word(i)) + (u64::from(word(i + 2)) << 16);
        let (packed, size) = (dword(18), dword(22));
        if &header[..4] != b"PK\x03\x04"
            || word(6) & !0x800 != 0
            || word(26) > 512
            || !matches!(word(8), 0 | 8)
        {
            break;
        }
        let mut name = vec![0; word(26) as usize];
        input.read_exact(&mut name).map_err(|_| INVALID)?;
        let offset = input
            .seek(SeekFrom::Current(word(28) as i64))
            .map_err(|_| INVALID)?;
        if let Some(file) = member(std::str::from_utf8(&name).map_err(|_| INVALID)?, meta) {
            if size == 0
                || size > 1 << 30
                || (!dll(file) && size > 1 << 20)
                || dir.join(file).exists()
            {
                break;
            }
            remaining = remaining.checked_sub(size).ok_or(INVALID)?;
            builder |= file.starts_with("nvinfer_builder_resource_sm");
            let output = File::create_new(dir.join(file)).map_err(|_| STORAGE)?;
            let data = (&mut input).take(packed);
            if word(8) == 8 {
                archive::copy_hashed(
                    DeflateDecoder::new(data),
                    output,
                    size,
                    cancel,
                    |_| {},
                    INVALID,
                )?;
            } else {
                archive::copy_hashed(data, output, size, cancel, |_| {}, INVALID)?;
            }
        }
        input
            .seek(SeekFrom::Start(offset + packed))
            .map_err(|_| INVALID)?;
    }
    Err(INVALID.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn fixture(extra: &str) -> Vec<u8> {
        let mut bytes = vec![];
        for file in [
            "tensorrt_libs/nvinfer_10.dll",
            "tensorrt_libs/nvinfer_plugin_10.dll",
            "tensorrt_libs/nvonnxparser_10.dll",
            "tensorrt_libs/nvinfer_builder_resource_sm89_10.dll",
            "meta/RECORD",
            "meta/LICENSE.txt",
            extra,
        ] {
            let mut h = [0u8; 30];
            h[..4].copy_from_slice(b"PK\x03\x04");
            h[18] = 1;
            h[22] = 1;
            h[26] = file.len() as u8;
            bytes.extend(h);
            bytes.extend(file.as_bytes());
            bytes.push(42);
        }
        bytes.extend(b"PK\x01\x02");
        bytes.extend([0; 26]);
        bytes
    }
    #[test]
    fn only_expected_flat_members_and_no_duplicates() {
        let root = tempfile::tempdir().unwrap();
        let result = |data, cancel| {
            let dir = tempfile::tempdir_in(root.path()).unwrap();
            let r = extract(
                Cursor::new(data),
                dir.path(),
                "meta/",
                &AtomicBool::new(cancel),
            );
            if r.is_ok() {
                assert_eq!(dir.path().read_dir().unwrap().count(), 6);
            }
            r
        };
        result(fixture("tensorrt_libs/../bad.dll"), false).unwrap();
        assert!(!root.path().join("bad.dll").exists());
        assert!(result(fixture("tensorrt_libs/nvinfer_10.dll"), false).is_err());
        assert_eq!(result(fixture("x"), true).unwrap_err(), "cancelled");
        let mut bytes = fixture("x");
        bytes[25] = 128;
        assert!(result(bytes, false).is_err());
    }
}
