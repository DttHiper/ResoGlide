use resoglide_core::{
    control::{Command, Session, request},
    video::*,
};
use std::sync::mpsc;

#[test]
#[ignore = "full two-hour timeline, requires FFmpeg"]
fn two_hour_resume_and_final_frame() {
    let rt = discover_runtime(&DiscoveryConfig::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source.mp4");
    let output = dir.path().join("result.mp4");
    assert!(
        std::process::Command::new(&rt.ffmpeg_path)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=16x16:rate=1:duration=7200",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=8000:cl=mono:d=7200",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac"
            ])
            .arg(&path)
            .status()
            .unwrap()
            .success()
    );
    let opts = VideoEnhanceOptions::default();
    let rec = RecoveryOptions {
        job_id: Some("long".into()),
        interpolation: Some(FrameRateEnhancement::Target(Rational { num: 120, den: 1 })),
        segment_max_frames: Some(1200),
        ..Default::default()
    };
    let (tx, rx) = mpsc::channel();
    let session = Session::start(true, move |id, _| {
        let _ = tx.send(id);
    })
    .unwrap();
    let id = rx.recv().unwrap();
    let workspace = || VideoWorkspace::open_or_create(dir.path().join("jobs")).unwrap();
    let mut saved = false;
    let result = run_checkpointed_pipeline(
        &rt,
        &workspace(),
        &path,
        &output,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |p| {
            if p.stage == VideoStage::Enhancing && p.completed_frames == 1500 && !saved {
                saved = true;
                assert!(request(id, Command::Save));
            }
        },
    );
    assert!(
        matches!(result, Err(VideoError::SavedForLater)),
        "{result:?}"
    );
    drop(session);
    let report = run_checkpointed_pipeline(
        &rt,
        &workspace(),
        &path,
        &output,
        &mut IdentityProcessor,
        &opts,
        &rec,
        |_| {},
    )
    .unwrap();
    assert_eq!(report.frames_reused, 1500);
    assert_eq!(report.encode.frames_encoded, 864000);
    let timeline = report.encode.timeline_verification.unwrap();
    assert!(timeline.verified);
    assert_eq!(timeline.output_audio_streams, 1);
    assert!(timeline.max_av_offset_diff_secs.unwrap() < 0.001);
    assert!(timeline.max_video_pts_diff_secs.unwrap() < 0.001);
    assert!(timeline.video_duration_diff_secs.unwrap() < 0.001);
    eprintln!("{timeline:?}");
}
