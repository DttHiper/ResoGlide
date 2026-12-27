use super::{
    FfmpegRuntime, Subtitle, VideoError, VideoLimits, check_available_space,
    process::{run_bounded, safe_input_arg},
};
use std::{ffi::OsString, path::Path};

/// Discard packets outside [start, end) without modifying the payload. For
/// cues crossing either edge, clamp both ends before scaling in stream ticks.
pub(super) fn clip_filter(start: f64, end: f64, slow: u8) -> String {
    format!(
        "noise=amount=0:drop='lte(pts+duration,round({start:.6}/tb))+gte(pts,round({end:.6}/tb))',\
         setts=ts='max(PTS-round({start:.6}/TB),0)*{slow}':\
         duration='(min(PTS+DURATION,round({end:.6}/TB))-max(PTS,round({start:.6}/TB)))*{slow}'"
    )
}

/// Copy a selected stream without OCR or re-encoding. A Matroska subtitle
/// container retains language, forced/default flags and bitmap data.
pub fn export_subtitle(
    rt: &FfmpegRuntime,
    source: &Path,
    sub: &Subtitle,
    path: &Path,
) -> Result<(), VideoError> {
    let (_, mux) = sub
        .sidecar()
        .ok_or_else(|| VideoError::UnsupportedOutputFormat("Unsupported subtitle stream".into()))?;
    let parent = path
        .parent()
        .ok_or_else(|| VideoError::InvalidInput("Missing output directory".into()))?;
    let limits = VideoLimits::default();
    check_available_space(parent, limits.min_free_disk_bytes, false)?;
    let temp = tempfile::NamedTempFile::new_in(parent)?.into_temp_path();
    let mut args: Vec<OsString> = [
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-copyts",
        "-protocol_whitelist",
        "file",
        "-i",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    args.push(safe_input_arg(source));
    args.extend(
        [
            "-map",
            &format!("0:{}", sub.index),
            "-c:s",
            "copy",
            "-disposition:s:0",
            sub.disposition(),
            "-map_chapters",
            "-1",
            "-f",
            mux,
        ]
        .into_iter()
        .map(OsString::from),
    );
    args.push(temp.as_os_str().to_owned());
    let result = run_bounded(
        &rt.ffmpeg_path,
        &args,
        "subtitle export",
        limits.io_timeout,
        1024,
        limits.max_stderr_bytes,
    )?;
    if !result.success || temp.metadata()?.len() == 0 {
        return Err(VideoError::ProcessFailed {
            program: "ffmpeg".into(),
            status: result.status_code,
            stderr: result.stderr_lossy(),
        });
    }
    super::check_cancelled()?;
    temp.persist_noclobber(path)
        .map_err(|e| VideoError::Io(e.error))?;
    Ok(())
}
