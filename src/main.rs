use resoglide_core::{Result, animation, cancel, media, still};
use std::path::Path;
fn execute() -> Result<()> {
    ctrlc::set_handler(cancel)?;
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    let scale = if args.len() == 5 {
        args.pop()
            .unwrap()
            .to_str()
            .ok_or("Invalid scale")?
            .parse()?
    } else {
        4
    };
    let (mode, out) = match args.as_slice() {
        [mode, out] if mode == "fixture" => (mode, out),
        [mode, _, _, out] if mode == "cpu" || mode == "coreml" || mode == "auto" => (mode, out),
        _ => {
            return Err(
                "Usage: resoglide-core fixture OUT.png | (cpu|coreml|auto) MODEL.onnx INPUT OUTPUT [2|4]"
                    .into(),
            );
        }
    };
    let path = Path::new(out);
    if mode == "fixture" {
        if path
            .extension()
            .is_none_or(|e| !e.eq_ignore_ascii_case("png"))
        {
            return Err("Expected .png".into());
        }
        return media::fixture().save(path);
    }
    if path.try_exists()? {
        return Err("Choose a new filename; existing files are protected".into());
    }
    let input = animation::open(Path::new(&args[2]))?;
    let preference = if mode == "coreml" {
        resoglide_core::provider::Preference::GpuWithCpu
    } else {
        (mode != "cpu").into()
    };
    let model = resoglide_core::models::load(Path::new(&args[1]), None)?;
    let mut runner = still::Runner::with_preference(model, preference);
    let (output, provider) =
        runner.enhance(&input, scale, resoglide_core::Denoise::Off, |n, t, p| {
            eprintln!("{n}/{t} {p}")
        })?;
    match (input, output) {
        (animation::Input::Animation(clip), animation::Input::Animation(out)) => {
            out.save(path, true, |n, t| eprintln!("Export {n}/{t}"))?;
            println!(
                "Verified {} frames {}x{} -> {}x{} ({provider}), {} bytes",
                out.delays.len(),
                clip.w,
                clip.h,
                out.w,
                out.h,
                path.metadata()?.len()
            );
        }
        (animation::Input::Still(input), animation::Input::Still(output)) => {
            still::save(&output, path)?;
            println!(
                "Verified {}x{} -> {}x{}: {} ({provider})",
                input.width(),
                input.height(),
                output.width(),
                output.height(),
                path.display()
            );
        }
        _ => return Err("Unexpected output media type".into()),
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    if let Err(e) = execute() {
        eprintln!("Error: {e}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
