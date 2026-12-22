use std::{env, path::PathBuf};

/// Use the same pinned video fixture on all hosts, independent of installed models.
pub fn video_assets() -> Option<(PathBuf, PathBuf)> {
    Some((
        env::var_os("ORT_DYLIB_PATH")?.into(),
        env::var_os("RESOGLIDE_ANIMEVIDEO")?.into(),
    ))
}
