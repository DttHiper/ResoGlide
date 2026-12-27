use super::*;
use std::{
    ffi::OsString,
    fs::File,
    sync::atomic::{AtomicU8, Ordering},
};

static ACTIVE: AtomicU8 = AtomicU8::new(0);
pub fn cancel_on_close() -> bool {
    if ACTIVE
        .compare_exchange(1, 2, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
        || ACTIVE.load(Ordering::SeqCst) == 2
    {
        resoglide_core::cancel();
        return true;
    }
    false
}

pub(super) struct PreviewGuard<'a>(&'a AppHandle);
pub(super) fn guard(app: &AppHandle) -> PreviewGuard<'_> {
    ACTIVE.store(1, Ordering::SeqCst);
    PreviewGuard(app)
}
impl Drop for PreviewGuard<'_> {
    fn drop(&mut self) {
        if ACTIVE.swap(0, Ordering::SeqCst) == 2 {
            self.0.exit(0);
        }
    }
}

fn render(rt: &FfmpegRuntime, args: &[OsString]) -> Reply<()> {
    let limits = VideoLimits::default();
    let result = process::run_bounded(
        &rt.ffmpeg_path,
        args,
        "video preview",
        limits.io_timeout,
        1024,
        limits.max_stderr_bytes,
    )
    .map_err(err)?;
    if !result.success {
        return Err(format!("video_failed:{}", result.stderr_lossy()));
    }
    Ok(())
}

// Both runners decode exactly the same lossless, rebased source timeline.
fn slice(
    rt: &FfmpegRuntime,
    source: &Path,
    index: usize,
    start: f64,
    end: Option<f64>,
    dir: &Path,
) -> Reply<(PathBuf, PathBuf)> {
    if !start.is_finite() || !(0.0..=7200.0).contains(&start) {
        return Err("video_input:".into());
    }
    let seconds = (end.unwrap_or(7200.0) - start).min(2.0);
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err("video_range:".into());
    }
    let input = dir.join("sample.mkv");
    let original = dir.join("original.mp4");
    let profile = rt
        .capabilities
        .baseline_profile(Container::Mp4, false)
        .map_err(err)?;
    let mut args: Vec<OsString> = [
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-protocol_whitelist",
        "file",
        "-ss",
        &format!("{start:.6}"),
        "-i",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    args.push(process::safe_input_arg(source));
    args.extend(
        [
            "-map",
            &format!("0:{index}"),
            "-t",
            &format!("{seconds:.6}"),
            "-vf",
            "setpts=PTS-STARTPTS",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
        ]
        .into_iter()
        .map(OsString::from),
    );
    args.push(input.clone().into());
    render(rt, &args)?;
    let mut args: Vec<OsString> = [
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-protocol_whitelist",
        "file",
        "-i",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    args.push(process::safe_input_arg(&input));
    args.extend(
        [
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            &profile.encoder,
            "-pix_fmt",
            "yuv420p",
        ]
        .into_iter()
        .map(OsString::from),
    );
    args.extend(profile.extra_args.into_iter().map(Into::into));
    args.push(original.clone().into());
    render(rt, &args)?;
    Ok((input, original))
}

fn anonymous(path: &Path) -> Reply<File> {
    let mut file = tempfile::tempfile().map_err(err)?;
    std::io::copy(&mut File::open(path).map_err(err)?, &mut file).map_err(err)?;
    Ok(file)
}

#[tauri::command]
pub fn close_preview(app: AppHandle) {
    app.state::<Media>().comparison([None, None, None]);
}

#[tauri::command]
pub async fn preview_video(
    app: AppHandle,
    start: f64,
    end: Option<f64>,
    models: Vec<String>,
    settings: Settings,
) -> Reply<Vec<String>> {
    task(app, move |app, ws| {
        let _job = app
            .state::<crate::updater::MaintenanceGate>()
            .begin_job(crate::updater::JobKind::Video)?;
        let clip = ws.video.as_ref().ok_or("video_job:")?;
        resoglide_core::reset();
        let _guard = guard(app);
        if models.is_empty() || models.len() > 2 || !matches!(settings.scale, 2 | 4) {
            return Err("model_selection:".into());
        }
        let rt = crate::payload::video(app)?;
        if rt != clip.runtime {
            return Err("ffmpeg:changed".into());
        }
        let dir = tempfile::tempdir().map_err(err)?;
        let limits = VideoLimits {
            max_frames: 480,
            max_duration_secs: 3.0,
            ..Default::default()
        };
        check_available_space(dir.path(), limits.min_free_disk_bytes, false).map_err(err)?;
        let (input, original) = slice(
            &rt,
            &ws.source,
            clip.meta.primary_video.index,
            start,
            end,
            dir.path(),
        )?;
        let opts = VideoEnhanceOptions {
            scale: settings.scale,
            target_width: settings.width,
            target_height: settings.height,
            limits,
            ..Default::default()
        };
        let mut files = [Some(anonymous(&original)?), None, None];
        let lib = Library::new(app)?;
        let _lease = lib.lease()?;
        assets::init(app)?;
        let mut providers = Vec::new();
        for id in models {
            let slot = match id.as_str() {
                "animevideov3" => 1,
                "general-x4v3" => 2,
                _ => return Err("model_selection:".into()),
            };
            let spec = video_spec(&id).ok_or("model_selection:")?;
            let _pin = lib.pin(spec, false)?;
            let mut runner = lib.runner(
                spec,
                settings.preference()?,
                crate::library::Warmup::take(app, spec.kind),
            )?;
            let path = dir.path().join(format!("result-{slot}.mp4"));
            let result = enhance_video(&rt, &mut runner, &input, &path, &opts, |p| {
                let _ = app.emit(
                    "video-progress",
                    (
                        format!("{:?}", p.stage),
                        p.completed_frames,
                        p.total_frames,
                        p.eta_secs,
                        p.provider,
                        p.frame_tiles_done,
                        p.frame_tiles_total,
                    ),
                );
            })
            .map_err(err)?;
            files[slot] = Some(anonymous(&path)?);
            providers.push(result.provider);
        }
        app.state::<Media>().comparison(files);
        Ok(providers)
    })
    .await
}

#[test]
fn aligned_preview_and_cancel_cleanup() {
    use resoglide_core::{models, provider, still};
    let _lock = crate::serial_test();
    let Ok(rt) = discover_runtime(&DiscoveryConfig::default()) else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("fixture.mp4");
    assert!(
        std::process::Command::new(&rt.ffmpeg_path)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=48x32:r=8:d=4",
                "-c:v",
                "mpeg4"
            ])
            .arg(&src)
            .status()
            .unwrap()
            .success()
    );
    let sample = tempfile::tempdir_in(tmp.path()).unwrap();
    let (input, original) = slice(&rt, &src, 0, 1.25, None, sample.path()).unwrap();
    let limits = VideoLimits::default();
    let timeline = |p: &Path| {
        let v = inspect_video(&rt, p, &limits).unwrap().primary_video;
        let packets = probe_packet_timestamps(&rt, p, v.index, v.time_base, &limits).unwrap();
        assert_eq!(packets.total_packets_seen, 16);
        assert_eq!(v.duration_secs, Some(2.0));
        (packets.first_pts, packets.last_pts, v.time_base)
    };
    let expected = timeline(&original);
    if let Some(ort) = std::env::var_os("ORT_DYLIB_PATH") {
        still::init_runtime(&PathBuf::from(ort)).unwrap();
        for (id, var) in [
            ("animevideov3", "RESOGLIDE_ANIMEVIDEO"),
            ("general-x4v3", "RESOGLIDE_GENERAL_VIDEO"),
        ] {
            let Some(path) = std::env::var_os(var) else {
                continue;
            };
            let mut runner = still::Runner::with_preference(
                models::load(&PathBuf::from(path), models::find(id)).unwrap(),
                provider::Preference::Cpu,
            );
            let out = sample.path().join(format!("{id}.mp4"));
            enhance_video(
                &rt,
                &mut runner,
                &input,
                &out,
                &VideoEnhanceOptions::default(),
                |_| {},
            )
            .unwrap();
            let actual = timeline(&out);
            assert_eq!(actual.0, expected.0);
            assert_eq!(
                actual.2.ticks_to_secs(actual.1.unwrap()),
                expected.2.ticks_to_secs(expected.1.unwrap())
            );
        }
    }
    drop(sample);
    resoglide_core::cancel();
    assert!(slice(&rt, &src, 0, 1.0, None, tmp.path()).is_err());
    resoglide_core::reset();
    assert_eq!(tmp.path().read_dir().unwrap().count(), 1);
}
