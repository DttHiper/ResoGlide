pub use image::DynamicImage as Picture;
pub mod control;
mod denoise;
pub use denoise::Denoise;
mod hardware;
pub mod inference;
pub mod media;
pub mod models;
pub mod provider;
pub mod resolution;
pub mod runtime_probe;
mod srvgg;
pub mod still;
mod tiles;

use std::sync::atomic::{AtomicBool, Ordering};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
static CANCEL: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(crate) static CANCEL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn cancel() {
    CANCEL.store(true, Ordering::Relaxed);
    control::cancel();
}
pub fn reset() {
    CANCEL.store(false, Ordering::Relaxed);
}
pub(crate) fn is_cancelled() -> bool {
    CANCEL.load(Ordering::Relaxed)
}
fn checkpoint() -> Result<()> {
    control::boundary(false);
    if is_cancelled() {
        return Err("Cancelled".into());
    }
    Ok(())
}

pub mod animation;
pub mod video;

pub fn tile_count(w: u32, h: u32) -> u32 {
    tiles::count(w) * tiles::count(h)
}
