use std::{fs, process::Command};

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_resoglide-core"))
}

#[test]
fn protects_original_and_rejects_missing_or_corrupt_model() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("görsel.png");
    let output = dir.path().join("çıktı.png");
    assert!(cli().arg("fixture").arg(&input).status().unwrap().success());
    let original = fs::read(&input).unwrap();
    assert!(
        !cli()
            .arg("fixture")
            .arg(&input)
            .output()
            .unwrap()
            .status
            .success()
    );
    for model in [&output, &input] {
        let result = cli()
            .arg("cpu")
            .args([model, &input, &output])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(if model == &input {
                "SHA-256"
            } else {
                "çıktı.png"
            })
        );
        assert!(!output.exists());
    }
    assert_eq!(fs::read(input).unwrap(), original);
}

#[test]
#[ignore = "requires RESOGLIDE_MODEL and ORT_DYLIB_PATH"]
fn cpu_x4() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("görsel.png");
    let output = dir.path().join("çıktı.png");
    assert!(cli().arg("fixture").arg(&input).status().unwrap().success());
    let result = cli()
        .arg("cpu")
        .arg(std::env::var_os("RESOGLIDE_MODEL").unwrap())
        .args([&input, &output])
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success() && log.contains("CPUExecutionProvider"),
        "{log}"
    );
    let mut png = png::Decoder::new(std::io::Cursor::new(fs::read(output).unwrap()))
        .read_info()
        .unwrap();
    let mut rgb = vec![0; 128 * 96 * 3];
    let info = png.next_frame(&mut rgb).unwrap();
    assert_eq!(
        (info.width, info.height, info.color_type),
        (128, 96, png::ColorType::Rgb)
    );
    png.finish().unwrap();
    let center = (48 * 128 + 64) * 3;
    assert!(rgb[center] > 220 && rgb[center + 2] < 80 && rgb[2] > 100);
    assert!(
        rgb.as_chunks::<12>()
            .0
            .iter()
            .any(|row| row[0..3] != row[3..6])
    );
}

#[test]
#[ignore = "requires RESOGLIDE_MODEL"]
fn runtime_failure_does_not_publish() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.png");
    let output = dir.path().join("out.png");
    assert!(cli().arg("fixture").arg(&input).status().unwrap().success());
    for path in [dir.path().join("missing"), input.clone()] {
        let result = cli()
            .env("ORT_DYLIB_PATH", path)
            .arg("cpu")
            .arg(std::env::var_os("RESOGLIDE_MODEL").unwrap())
            .args([&input, &output])
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && error.contains("Error:") && !error.contains("panicked"),
            "{error}"
        );
        assert!(!output.exists());
    }
}
