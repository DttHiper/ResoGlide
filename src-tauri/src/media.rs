//! Only serve pinned handles for the active workspace. Never interpret URLs as paths.
use resoglide_core::video::Container;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Mutex,
};
use tauri::http::{Request, Response};
#[derive(Default)]
pub struct Media(Mutex<[Option<(File, &'static str)>; 5]>);
impl Media {
    pub fn set(&self, index: usize, path: &Path, kind: Container) -> Result<(), String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut slots = self.0.lock().unwrap();
        if index == 0 {
            slots[1..].fill_with(|| None);
        }
        slots[index] = Some((
            file,
            match kind {
                Container::Mp4 => "video/mp4",
                Container::Mov => "video/quicktime",
                Container::Webm => "video/webm",
                Container::Mkv => "video/x-matroska",
            },
        ));
        Ok(())
    }
    pub fn comparison(&self, files: [Option<File>; 3]) {
        let mut slots = self.0.lock().unwrap();
        for (slot, file) in slots[2..].iter_mut().zip(files) {
            *slot = file.map(|f| (f, "video/mp4"));
        }
    }
    pub fn clear(&self) {
        *self.0.lock().unwrap() = Default::default();
    }
    pub fn serve(&self, r: Request<Vec<u8>>) -> Option<Response<Vec<u8>>> {
        let index = match r.uri().path() {
            "/before" => 0,
            "/after" => 1,
            "/sample" => 2,
            "/fast" => 3,
            "/quality" => 4,
            _ => return None,
        };
        let mut slots = self.0.lock().ok()?;
        let (file, mime) = slots[index].as_mut()?;
        let len = file.metadata().ok()?.len();
        let range = r
            .headers()
            .get("range")
            .and_then(|h| h.to_str().ok())
            .unwrap_or("bytes=0-");
        let b = Response::builder()
            .header("Content-Type", *mime)
            .header("Accept-Ranges", "bytes")
            .header("Cache-Control", "no-store");
        let Some((start, end)) = bounds(range, len) else {
            return b
                .status(416)
                .header("Content-Range", format!("bytes */{len}"))
                .body(vec![])
                .ok();
        };
        let mut bytes = vec![0; (end - start + 1) as usize];
        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        b.status(206)
            .header("Content-Range", format!("bytes {start}-{end}/{len}"))
            .header("Content-Length", bytes.len())
            .body(bytes)
            .ok()
    }
}
fn bounds(range: &str, len: u64) -> Option<(u64, u64)> {
    let (a, b) = range.strip_prefix("bytes=")?.split_once('-')?;
    let last = len.checked_sub(1)?;
    let start = if a.is_empty() {
        len.saturating_sub(b.parse().ok()?)
    } else {
        a.parse().ok()?
    };
    let end = if a.is_empty() || b.is_empty() {
        last
    } else {
        last.min(b.parse().ok()?)
    };
    (start <= end).then(|| (start, end.min(start.saturating_add(1024 * 1024 - 1))))
}
#[test]
fn media_ranges() {
    assert_eq!(bounds("bytes=0-1", 10), Some((0, 1)));
    assert_eq!(bounds("bytes=-4", 10), Some((6, 9)));
    assert_eq!(bounds("bytes=10-", 10), None);
    assert_eq!(bounds("bytes=0-", u64::MAX), Some((0, 1048575)));
    assert_eq!(bounds("bytes=1-0", 10), None);
}

#[test]
fn preview_only_reads_selected_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("video.mp4");
    std::fs::write(&path, b"abcdefghij").unwrap();
    let media = Media::default();
    let read = |url: &str| {
        media.serve(
            Request::builder()
                .uri(url)
                .header("Range", "bytes=2-4")
                .body(vec![])
                .unwrap(),
        )
    };
    assert!(read("/before").is_none());
    media.set(0, &path, Container::Mp4).unwrap();
    let data = read("/before?1").unwrap();
    assert_eq!(data.status(), 206);
    assert_eq!(data.headers()["content-range"], "bytes 2-4/10");
    assert_eq!(data.body(), b"cde");
    assert!(read("/video.mp4").is_none());
    media.set(1, &path, Container::Mp4).unwrap();
    media.set(0, &path, Container::Mp4).unwrap();
    assert!(read("/after").is_none());
    media.clear();
    assert!(read("/before").is_none());
}
