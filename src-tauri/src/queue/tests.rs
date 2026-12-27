use super::*;
use resoglide_core::Picture;
use std::{env, fs};

use crate::serial_test;
fn fixture(dir: &Path) -> Library {
    resoglide_core::reset();
    Library::fixture(dir.join("models"))
}
fn photo_models(dir: &Path) {
    let src = PathBuf::from(env::var_os("RESOGLIDE_PHOTOS").unwrap());
    fs::create_dir_all(dir.join("models")).unwrap();
    for spec in models::CATALOG[1..]
        .iter()
        .filter(|m| m.kind == models::ModelKind::Upscale)
    {
        fs::copy(
            src.join(format!("{}model.onnx", spec.scale)),
            dir.join("models").join(spec.file),
        )
        .unwrap();
    }
}
#[test]
fn sleep_requires_an_entire_successfully_exported_batch() {
    let mut queue = Queue::default();
    assert!(!queue.all_exported());
    queue
        .jobs
        .push(Job::new(1, "in.png".into(), Settings::default()));
    for state in [Pending, Processing, Failed, Cancelled, Completed] {
        queue.jobs[0].state = state;
        assert!(!queue.all_exported());
    }
    queue.jobs[0].output = "out.png".into();
    assert!(queue.all_exported());
    queue
        .jobs
        .push(Job::new(2, "other.png".into(), Settings::default()));
    assert!(!queue.all_exported());
    queue.jobs[1].state = Failed;
    assert!(!queue.all_exported());
    queue.jobs[1].state = Cancelled;
    assert!(!queue.all_exported());
    queue.jobs.pop();
    queue.unsaved = true;
    assert!(!queue.all_exported());
}

#[test]
fn batch_rejects_video_models() {
    for id in ["animevideov3", "general-x4v3", "rife"] {
        assert!(settings(id, 2).batch_spec().is_err());
    }
    assert!(settings("x2plus", 2).batch_spec().is_ok());
}

fn settings(model: &str, scale: u32) -> Settings {
    Settings {
        model: model.into(),
        scale,
        auto: false,
        ..Default::default()
    }
}
fn small(dir: &Path, name: &str) -> PathBuf {
    let file = dir.join(name);
    Picture::new_rgba8(21, 17).save(&file).unwrap();
    file
}

#[test]
fn order_overrides_limits_and_pins() {
    let _guard = serial_test();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let lib = fixture(root);
    let a = small(root, "a.png");
    let b = small(root, "b.png");
    let mut q = Queue::default();
    q.add(vec![a.clone(), a.clone(), b], &lib).unwrap();
    assert_eq!(q.jobs.len(), 2);
    assert!(q.add(vec![a], &lib).is_err());
    assert!(
        q.edit(
            Edit::Configure {
                id: None,
                settings: Some(settings("x2plus", 4))
            },
            &lib
        )
        .is_err()
    );
    q.edit(
        Edit::Configure {
            id: Some(1),
            settings: Some(Settings {
                denoise: 2,
                ..settings("x2plus", 2)
            }),
        },
        &lib,
    )
    .unwrap();
    q.edit(
        Edit::Configure {
            id: None,
            settings: Some(Settings {
                denoise: 1,
                width: Some(55),
                compression: 1,
                ..settings("anime", 4)
            }),
        },
        &lib,
    )
    .unwrap();
    q.edit(Edit::Move { id: 2, up: true }, &lib).unwrap();
    assert_eq!(q.jobs[0].id, 2);
    assert_eq!(q.jobs[1].settings.scale, 2);
    assert_eq!(q.jobs[0].settings.denoise, 1);
    assert_eq!(q.jobs[0].settings.width, Some(55));
    assert_eq!(q.jobs[1].settings.width, None);
    assert_eq!(q.jobs[0].settings.compression, 1);
    assert_eq!(q.jobs[1].settings.denoise, 2);
    assert!(
        q.edit(
            Edit::Configure {
                id: None,
                settings: Some(Settings {
                    denoise: 3,
                    ..Settings::default()
                })
            },
            &lib
        )
        .is_err()
    );
    assert_eq!(q.shared.denoise, 1);
    assert_eq!(
        lib.remove(&models::CATALOG[1]).unwrap_err(),
        "batch_pinned:"
    );
    q.edit(Edit::Remove { id: 2 }, &lib).unwrap();
    q.running = true;
    let job = q.next_job().unwrap();
    assert_eq!(
        lib.remove(&models::CATALOG[1]).unwrap_err(),
        "batch_pinned:"
    );
    assert!(q.edit(Edit::Remove { id: 1 }, &lib).is_err());
    assert!(q.edit(Edit::Clear, &lib).is_err());
    assert!(
        job.validate(&Input::Still(Picture::new_rgb8(8200, 1)))
            .is_err()
    );
    drop(job);
    q.jobs[0].finish(Completed, String::new());
    assert!(lib.pin(&models::CATALOG[1], true).is_ok());
    let mut q = Queue::default();
    assert!(
        q.add((0..101).map(|i| root.join(i.to_string())).collect(), &lib)
            .is_err()
    );
    assert!(q.jobs.is_empty());
}

#[test]
#[ignore = "Requires pinned models and ONNX Runtime"]
fn serial_export_failure_cancel_retry_and_collision() {
    let _guard = serial_test();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let lib = fixture(root);
    photo_models(root);
    let a = small(root, "çiçek.png");
    let sub = root.join("sub");
    let out = root.join("out");
    fs::create_dir(&out).unwrap();
    fs::create_dir(&sub).unwrap();
    let b = small(&sub, "çiçek.png");
    let bad = root.join("bad.png");
    fs::write(&bad, b"broken").unwrap();
    let mut q = Queue {
        shared: settings("anime", 2),
        ..Queue::default()
    };
    q.add(vec![a.clone(), bad.clone(), b], &lib).unwrap();
    assert_eq!(q.jobs[1].state, Failed);
    small(root, "bad.png");
    q.edit(Edit::Retry { id: 2 }, &lib).unwrap();
    q.edit(
        Edit::Configure {
            id: Some(2),
            settings: Some(Settings {
                format: "jpg".into(),
                ..settings("anime", 2)
            }),
        },
        &lib,
    )
    .unwrap();
    let mut cache = None;
    let job = q.next_job().unwrap();
    assert!(
        execute(&job, &out, &lib, &mut cache, |n, _| if n == 1 {
            q.change(|q| q.edit(Edit::Cancel { id: Some(job.id) }, &lib))
                .unwrap();
        })
        .is_err()
    );
    assert!(q.jobs[0].stopping);
    assert_eq!(q.jobs[2].state, Pending);
    assert_eq!(fs::read_dir(&out).unwrap().count(), 0);
    q.jobs[0].finish(Cancelled, String::new());
    resoglide_core::reset();
    q.edit(Edit::Retry { id: 1 }, &lib).unwrap();
    q.edit(
        Edit::Configure {
            id: Some(3),
            settings: Some(Settings {
                denoise: 2,
                width: Some(31),
                compression: 2,
                quality: 95,
                ..settings("x2plus", 2)
            }),
        },
        &lib,
    )
    .unwrap();
    let first = out.join("çiçek-2x.png");
    fs::write(&first, b"original").unwrap();
    let shared = Mutex::new(q);
    let store = history::Store(root.join("history"));
    run(&shared, &lib, &out, None, |r| {
        store.append(vec![r]).unwrap();
    })
    .unwrap();
    let records = store.list(None).unwrap().records;
    assert_eq!(records.len(), 3);
    assert_eq!(records[1].state, Failed);
    assert!(records[0].output.as_ref().unwrap().is_file());
    assert!(records.iter().all(|r| r.batch));
    let mut q = shared.into_inner().unwrap();
    assert_eq!(
        q.jobs.iter().map(|j| j.state).collect::<Vec<_>>(),
        [Completed, Failed, Completed]
    );
    assert!(q.jobs[1].error.starts_with("batch_format:"));
    assert_eq!(fs::read(first).unwrap(), b"original");
    for (file, size) in [
        ("çiçek-2x (2).png", (42, 34)),
        ("çiçek-31x25.png", (31, 25)),
    ] {
        let img = still::open(&out.join(file)).unwrap();
        assert_eq!((img.width(), img.height()), size);
    }
    assert_eq!(fs::read_dir(&out).unwrap().count(), 3);
    // A settled job can be restored without replacing its previous output.
    q.restore(records[0].clone(), &lib).unwrap();
    assert_eq!(q.jobs.len(), 3);
    let shared = Mutex::new(q);
    run(&shared, &lib, &out, None, |r| {
        store.append(vec![r]).unwrap();
    })
    .unwrap();
    let mut q = shared.into_inner().unwrap();
    let new = store.list(None).unwrap().records.remove(0);
    assert_eq!(new.state, Completed);
    assert_eq!(new.settings.denoise, 2);
    assert_eq!(new.settings.axes(), (Some(31), None));
    assert_eq!((new.settings.quality, new.settings.compression), (95, 2));
    assert!(
        new.output
            .as_ref()
            .unwrap()
            .ends_with("çiçek-31x25 (2).png")
    );
    assert_ne!(new.output, records[0].output);
    assert_eq!(
        fs::read(new.output.unwrap()).unwrap(),
        fs::read(records[0].output.as_ref().unwrap()).unwrap()
    );
    q.edit(Edit::Retry { id: 2 }, &lib).unwrap();
    q.edit(
        Edit::Configure {
            id: Some(2),
            settings: None,
        },
        &lib,
    )
    .unwrap();
    assert!(
        execute(&q.jobs[1], &a, &lib, &mut cache, |_, _| {})
            .unwrap_err()
            .starts_with("batch_export:")
    );
    Picture::new_rgb8(12, 12).save(&bad).unwrap();
    assert_eq!(
        execute(&q.jobs[1], &out, &lib, &mut cache, |_, _| {}).unwrap_err(),
        "batch_changed:"
    );
    q.edit(Edit::Clear, &lib).unwrap();
    q.add(vec![a, bad], &lib).unwrap();
    q.edit(Edit::Cancel { id: None }, &lib).unwrap();
    assert!(q.jobs.iter().all(|j| j.state == Cancelled));
}

#[test]
#[ignore = "Requires pinned models and ONNX Runtime"]
fn restored_batch_exports_stills_and_preserves_animation_timing() {
    let _guard = serial_test();
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    small(root, "astronaut.png");
    small(root, "coffee.png");
    // Two 1x1 indexed frames with distinct delays and a finite loop.
    let mut gif =
        b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff\x21\xff\x0bNETSCAPE2.0\x03\x01\x02\0\0"
            .to_vec();
    for delay in [6, 10] {
        gif.extend([
            33, 249, 4, 0, delay, 0, 0, 0, 44, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 68, 1, 0,
        ]);
    }
    gif.push(59);
    let path = root.join("balloon.gif");
    fs::write(&path, gif).unwrap();
    let Input::Animation(c) = animation::open(&path).unwrap() else {
        panic!()
    };
    c.save(&root.join("balloon.webp"), true, |_, _| {}).unwrap();
    let lib = fixture(root);
    photo_models(root);
    let out = root.join("out");
    fs::create_dir(&out).unwrap();
    let mut q = Queue::default();
    q.add(
        ["astronaut.png", "coffee.png", "balloon.gif", "balloon.webp"]
            .map(|name| root.join(name))
            .to_vec(),
        &lib,
    )
    .unwrap();
    for (id, model, scale) in [
        (1, "x2plus", 2),
        (2, "x4plus", 4),
        (3, "anime", 2),
        (4, "anime", 4),
    ] {
        q.edit(
            Edit::Configure {
                id: Some(id),
                settings: Some(settings(model, scale)),
            },
            &lib,
        )
        .unwrap();
    }
    let dir = root.join("batch");
    q.store = Queue::load(dir.clone(), &lib).unwrap().store;
    q.save().unwrap();
    drop(q);
    q = Queue::load(dir, &lib).unwrap();
    assert!(q.recovered && !q.running);
    let shared = Mutex::new(q);
    let mut records = vec![];
    run(&shared, &lib, &out, None, |r| records.push(r)).unwrap();
    assert_eq!(records.len(), 4);
    assert!(records[2].gif && records[3].frames > 0 && !records[3].gif);
    for job in shared.into_inner().unwrap().jobs {
        assert_eq!(job.state, Completed, "{}", job.error);
        assert_eq!(job.done, job.total);
        let (w, h) = match animation::open(Path::new(&job.output)).unwrap() {
            Input::Still(i) => (i.width(), i.height()),
            Input::Animation(c) => {
                assert_eq!(c.delays, [60, 100]);
                assert_eq!(c.plays, 3);
                (c.w, c.h)
            }
        };
        assert_eq!(
            (w, h),
            (job.w * job.settings.scale, job.h * job.settings.scale)
        );
    }
}

#[test]
#[ignore = "Requires pinned photo models"]
fn history_restore_revalidates_before_mutating_queue() {
    let _guard = serial_test();
    let dir = tempfile::tempdir().unwrap();
    let lib = fixture(dir.path());
    let path = small(dir.path(), "örnek.png");
    let mut j = Job::inspect(1, path.clone(), settings("x2plus", 2));
    j.finish(Completed, String::new());
    let r = j.record(history::now());
    let mut q = Queue::default();
    assert!(matches!(q.restore(r.clone(),&lib),Err(e) if e.starts_with("model_missing:")));
    photo_models(dir.path());
    let mut invalid = r.clone();
    invalid.settings.denoise = 99;
    assert!(matches!(q.restore(invalid,&lib),Err(e) if e=="invalid_denoise:"));
    let mut oversized = r.clone();
    oversized.settings.height = Some(69);
    assert!(matches!(q.restore(oversized,&lib),Err(e) if e=="output_size:"));
    let mut wrong = r.clone();
    wrong.settings.scale = 4;
    assert!(matches!(q.restore(wrong,&lib),Err(e) if e=="model_selection:"));
    let mut bad = r.clone();
    bad.settings.format = "jpg".into();
    assert!(matches!(q.restore(bad,&lib),Err(e) if e=="batch_format:"));
    assert!(q.jobs.is_empty());
    q.restore(r.clone(), &lib).unwrap();
    assert!(q.jobs[0].custom && q.jobs[0].settings.model == "x2plus");
    assert_eq!(q.jobs[0].state, Pending);
    assert!(matches!(q.restore(r.clone(),&lib),Err(e) if e=="batch_duplicate:"));
    q.edit(Edit::Cancel { id: None }, &lib).unwrap();
    Picture::new_rgb8(12, 12).save(&path).unwrap();
    assert!(matches!(q.restore(r.clone(),&lib),Err(e) if e=="batch_changed:"));
    fs::rename(path, dir.path().join("moved.png")).unwrap();
    assert!(matches!(q.restore(r,&lib),Err(e) if e=="history_missing:"));
    assert_eq!(q.jobs[0].state, Cancelled);
}

#[test]
fn durable_order_settings_pins_and_cancellation() {
    let _guard = serial_test();
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let dir = root.join("batch");
    let lib = fixture(root);
    let gate = crate::updater::MaintenanceGate::default();
    assert!(Queue::unopened().has_active_or_pending());
    let mut q = Queue::load(dir.clone(), &lib).unwrap();
    assert!(q.jobs.is_empty() && !q.has_active_or_pending());
    assert!(matches!(Queue::load(dir.clone(), &lib), Err(e) if e=="queue_locked:"));
    q.change(|q| {
        q.destination = Some(root.into());
        q.shared = settings("anime", 4);
        q.add(vec![small(root, "a.png"), small(root, "ç.png")], &lib)?;
        q.edit(
            Edit::Configure {
                id: Some(2),
                settings: Some(Settings {
                    width: Some(42),
                    denoise: 2,
                    ..settings("x2plus", 2)
                }),
            },
            &lib,
        )?;
        q.edit(Edit::Move { id: 2, up: true }, &lib)
    })
    .unwrap();
    drop(q);
    let mut q = Queue::load(dir.clone(), &lib).unwrap();
    assert_eq!(q.jobs.iter().map(|j| j.id).collect::<Vec<_>>(), [2, 1]);
    assert!(q.recovered && !q.running && q.jobs[0].custom);
    assert_eq!(q.shared.scale, 4);
    assert_eq!(q.destination.as_deref(), Some(root));
    assert_eq!(q.jobs[0].settings.width, Some(42));
    assert_eq!(q.jobs[0].settings.denoise, 2);
    assert_eq!(q.jobs[0].settings.model, "x2plus");
    assert!(lib.pin(&models::CATALOG[1], true).is_err());
    assert!(gate.try_begin_install(q.has_active_or_pending()).is_err());
    q.change(|q| q.edit(Edit::Cancel { id: None }, &lib))
        .unwrap();
    drop(q);
    let q = Queue::load(dir, &lib).unwrap();
    assert!(q.jobs.is_empty());
    assert!(gate.try_begin_install(q.has_active_or_pending()).is_ok());
}

#[test]
fn invalid_storage_is_preserved_and_edits_are_atomic() {
    let _guard = serial_test();
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let lib = fixture(root);
    let dir = root.join("batch");
    let file = dir.join("queue.json");
    let mut q = Queue::load(dir.clone(), &lib).unwrap();
    q.change(|q| q.add(vec![small(root, "a.png")], &lib))
        .unwrap();
    let original = fs::read(&file).unwrap();
    let saved = root.join("saved.json");
    fs::rename(&file, &saved).unwrap();
    fs::create_dir(&file).unwrap();
    assert_eq!(
        q.change(|q| q.edit(Edit::Clear, &lib)).unwrap_err(),
        "queue_io:"
    );
    assert_eq!(q.jobs.len(), 1);
    assert_eq!(fs::read_dir(&dir).unwrap().flatten().count(), 2);
    fs::remove_dir(&file).unwrap();
    fs::rename(&saved, &file).unwrap();
    if cfg!(windows) {
        struct RestorePermissions<'a>(&'a Path, fs::Permissions);
        impl Drop for RestorePermissions<'_> {
            fn drop(&mut self) {
                let _ = fs::set_permissions(self.0, self.1.clone());
            }
        }
        let before = fs::metadata(&file).unwrap().permissions();
        let mut readonly = before.clone();
        readonly.set_readonly(true);
        fs::set_permissions(&file, readonly).unwrap();
        let _restore = RestorePermissions(&file, before);
        assert_eq!(
            q.change(|q| q.edit(Edit::Clear, &lib)).unwrap_err(),
            "queue_io:"
        );
        assert_eq!(q.jobs.len(), 1);
        assert_eq!(fs::read(&file).unwrap(), original);
        assert_eq!(fs::read_dir(&dir).unwrap().flatten().count(), 2);
    }
    drop(q);
    assert_eq!(fs::read(&file).unwrap(), original);
    fs::write(&file, br#"{"schema":2}"#).unwrap();
    assert!(matches!(Queue::load(dir.clone(),&lib),Err(e) if e=="queue_schema:"));
    assert_eq!(fs::read(&file).unwrap(), br#"{"schema":2}"#);
    let mut bad: serde_json::Value = serde_json::from_slice(&original).unwrap();
    bad["data"]["jobs"][0]["path"] = serde_json::json!(root.join("b.png"));
    for bytes in [serde_json::to_vec(&bad).unwrap(), b"{".to_vec()] {
        fs::write(&file, &bytes).unwrap();
        let mut q = Queue::load(dir.clone(), &lib).unwrap();
        assert_eq!(q.problem.as_deref(), Some("queue_corrupt:"));
        assert!(q.has_active_or_pending() && q.save().is_err());
        assert_eq!(fs::read(&file).unwrap(), bytes);
        q.reset_corrupt().unwrap();
        assert!(
            fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .filter(|f| f.path().extension().is_some_and(|e| e == "broken"))
                .any(|f| fs::read(f.path()).unwrap() == bytes)
        );
        assert!(!file.exists());
    }
    assert_eq!(
        fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|f| f.path().extension().is_some_and(|e| e == "broken"))
            .count(),
        2
    );
}

#[test]
fn serial_test_lock_recovers_after_panic_and_resets_cancel() {
    let _guard = serial_test();
    let local = Arc::new(Mutex::new(()));
    let cloned = local.clone();
    let joined = std::thread::spawn(move || {
        let _lock = crate::acquire_serial(&cloned);
        resoglide_core::cancel();
        panic!("simulated test failure while holding serial lock");
    })
    .join();
    assert!(joined.is_err());
    assert!(local.lock().is_err());
    let _recovered = crate::acquire_serial(&local);
    let temp = tempfile::tempdir().unwrap();
    let job = Job::inspect(1, small(temp.path(), "ok.png"), settings("anime", 2));
    assert_eq!(job.state, Pending);
}

#[test]
fn missing_and_changed_sources_require_review() {
    let _guard = serial_test();
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let lib = fixture(root);
    let dir = root.join("batch");
    let mut q = Queue::load(dir.clone(), &lib).unwrap();
    let a = small(root, "a.png");
    let b = small(root, "b.png");
    q.change(|q| q.add(vec![a.clone(), b.clone()], &lib))
        .unwrap();
    drop(q);
    fs::remove_file(a).unwrap();
    Picture::new_rgb8(8, 8).save(b).unwrap();
    let mut q = Queue::load(dir.clone(), &lib).unwrap();
    assert!(q.jobs.iter().all(|j| j.review && j.state == Failed));
    assert_eq!(q.jobs[1].error, "batch_changed:");
    assert!(q.change(|q| q.edit(Edit::Retry { id: 1 }, &lib)).is_err());
    q.change(|q| q.edit(Edit::Retry { id: 2 }, &lib)).unwrap();
    drop(q);
    let q = Queue::load(dir, &lib).unwrap();
    assert!(q.jobs[0].review);
    assert_eq!(q.jobs[1].state, Pending);
    assert_eq!(q.jobs[1].attempt, 1);
}

#[test]
fn abrupt_exit_after_publication_never_replays() {
    let _guard = serial_test();
    if let Some(dir) = env::var_os("RESOGLIDE_QUEUE_CHILD") {
        let root = Path::new(&dir);
        assert!(root.starts_with(env::temp_dir()) && fs::read_dir(root).unwrap().next().is_none());
        let lib = fixture(root);
        let mut q = Queue::load(root.join("batch"), &lib).unwrap();
        q.change(|q| q.add(vec![small(root, "a.png"), small(root, "b.png")], &lib))
            .unwrap();
        q.next_job().unwrap();
        q.save().unwrap();
        fs::write(root.join("a-2x.png"), b"published").unwrap();
        std::process::exit(77);
    }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let status = std::process::Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "queue::tests::abrupt_exit_after_publication_never_replays",
        ])
        .env("RESOGLIDE_QUEUE_CHILD", root)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(77));
    let lib = fixture(root);
    let mut q = Queue::load(root.join("batch"), &lib).unwrap();
    assert!(!q.running && q.jobs[0].review);
    assert_eq!(q.jobs[0].error, "queue_interrupted:");
    assert_eq!(q.next_job().unwrap().id, 2);
    q.change(|q| q.edit(Edit::Cancel { id: None }, &lib))
        .unwrap();
    drop(q);
    let mut q = Queue::load(root.join("batch"), &lib).unwrap();
    assert_eq!(q.jobs.len(), 1);
    assert!(q.next_job().is_none() && q.has_active_or_pending());
    q.change(|q| q.edit(Edit::Retry { id: 1 }, &lib)).unwrap();
    assert!(
        output_path(root, &q.jobs[0], (42, 34))
            .unwrap()
            .ends_with("a-2x (2).png")
    );
    assert_eq!(fs::read(root.join("a-2x.png")).unwrap(), b"published");
}

#[test]
fn pause_batch_survives_skipping_a_file_and_wakes_on_cancel_all() {
    use resoglide_core::control::{Command, Session, request};
    let _guard = serial_test();
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let lib = fixture(root);
    let mut q = Queue {
        shared: settings("anime", 2),
        running: true,
        ..Queue::default()
    };
    q.add(
        vec![small(root, "first.png"), small(root, "second.png")],
        &lib,
    )
    .unwrap();
    let state = Shared::new(q);
    let (tx, rx) = std::sync::mpsc::channel();
    let session = Session::start(false, move |id, state| {
        let _ = tx.send((id, state));
    })
    .unwrap();
    let (id, _) = rx.recv().unwrap();
    assert!(request(id, Command::Pause));
    std::thread::scope(|scope| {
        let shared = &state;
        let library = &lib;
        scope.spawn(move || {
            assert_eq!(rx.recv().unwrap().1, "pausing");
            for index in 0..2 {
                assert_eq!(
                    rx.recv_timeout(std::time::Duration::from_secs(5))
                        .unwrap()
                        .1,
                    "paused"
                );
                let mut q = shared.lock().unwrap();
                assert_eq!(q.jobs[index].state, Processing);
                let id = if index == 0 {
                    assert_eq!(q.jobs[1].state, Pending);
                    Some(q.jobs[0].id)
                } else {
                    assert_eq!(q.jobs[0].state, Cancelled);
                    None
                };
                q.change(|next| next.edit(Edit::Cancel { id }, library))
                    .unwrap();
            }
        });
        run(&state, &lib, root, None, |_| {}).unwrap();
    });
    drop(session);
    assert!(
        state
            .lock()
            .unwrap()
            .jobs
            .iter()
            .all(|j| j.state == Cancelled)
    );
    resoglide_core::reset();
}

#[test]
fn sleep_waits_for_a_second_instance_even_if_its_queue_is_locked() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    const CHILD: &str = "RESOGLIDE_SLEEP_LOCK_TEST";
    if let Some(path) = env::var_os(CHILD) {
        let dir = PathBuf::from(path);
        assert!(dir.starts_with(env::temp_dir()) && dir.join("queue.lock").is_file());
        let mut second = Queue::unopened();
        second.register_instance(&dir);
        let error = Queue::load(dir.clone(), &fixture(&dir)).err().unwrap();
        assert_eq!(error, "queue_locked:");
        second.problem = Some(error);
        assert!(second.sleep_lock().is_none());
        println!("instance ready");
        std::io::stdout().flush().unwrap();
        let _ = std::io::stdin().read_line(&mut String::new());
        // Skip destructors to simulate an abrupt exit.
        std::process::exit(71);
    }

    let _guard = serial_test();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut primary = Queue::unopened();
    primary.register_instance(dir);
    assert!(primary.sleep_lock().is_none());
    primary = Queue::load(dir.to_path_buf(), &fixture(dir)).unwrap();
    let lease = primary.sleep_lock().unwrap();
    assert!(
        File::open(dir.join("instances.lock"))
            .unwrap()
            .try_lock_shared()
            .is_err()
    );
    drop(lease);

    let mut child = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "queue::tests::sleep_waits_for_a_second_instance_even_if_its_queue_is_locked",
            "--nocapture",
        ])
        .env(CHILD, dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let ready = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .any(|line| line.unwrap().contains("instance ready"));
    let blocked = primary.sleep_lock().is_none();
    drop(child.stdin.take());
    assert_eq!(child.wait().unwrap().code(), Some(71));
    assert!(ready && blocked);
    assert!(primary.sleep_lock().is_some());
}
