<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/resoglide-logo-horizontal-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/resoglide-logo-horizontal-light.svg" />
    <img alt="ResoGlide" src="assets/brand/resoglide-logo-horizontal-light.svg" width="380" />
  </picture>
</p>

<p align="center">
  <strong>Offline AI-powered image, animation, and video enhancement desktop studio</strong><br />
  macOS Apple Silicon (arm64) · Windows x64 · Linux x64
</p>

<p align="center">
  <a href="https://github.com/DttHiper/ResoGlide/actions/workflows/native.yml"><img src="https://github.com/DttHiper/ResoGlide/actions/workflows/native.yml/badge.svg" alt="Native CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Source--Available-2563EB?style=flat" alt="License: Source-Available" /></a>
  <img src="https://img.shields.io/badge/Tauri-2-24C8DB?style=flat&logo=tauri&logoColor=white" alt="Tauri 2" />
  <img src="https://img.shields.io/badge/Rust-1.100-B7410E?style=flat&logo=rust&logoColor=white" alt="Rust 1.100" />
  <img src="https://img.shields.io/badge/privacy-local%20processing-0EA5E9?style=flat" alt="Local processing" />
</p>

<p align="center">
  <a href="README.tr.md">Türkçe</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="ROADMAP.md">Roadmap</a> ·
  <a href="docs/NOTICES.md">Notices</a> ·
  <a href="LICENSE">License</a>
</p>

---

**ResoGlide** is a free, source-available, offline desktop studio built with **Tauri 2, React, TypeScript, and Rust** for enhancing still images, animations, and videos locally.

- **No account required.** ResoGlide collects no telemetry, keeps your files on your computer and asks before downloading models, GPU runtimes or updates.
- **Still images & animations** — Work with PNG, JPEG, 24-bit BMP, GIF and WebP files, including animated WebP. Compare the original and the result with a slider or process up to 100 files in a batch. ResoGlide saves your queue and history locally.
- **Video workspace** — Upscale MP4, MOV, WebM and MKV videos by 2× or 4×. Use **RIFE v4.25 Lite** to interpolate frames at up to 120 FPS for constant or variable frame rates (CFR and VFR). If acceleration fails, the same models can run on CPU. It preserves audio and lets you resume interrupted jobs from lossless checkpoints. Hardware support includes VideoToolbox, NVDEC/NVENC, QSV, AMF and VA-API.
- **Upscaling mode** — **Fast** (AnimeVideo-v3) is the default. **Quality** (General-x4v3) prioritizes fine textures and can take longer. Both process each frame independently. Details can vary from frame to frame during motion.
- **Pause and resume** — Pause an image, animation, video or batch at the next safe processing step. For frames processed in tiles, a second counter shows progress within the frame. Video upscaling pauses after the current tile or full frame. Keep the app open to resume. For videos, choose **Save and resume later** and wait for **Checkpoint saved** before closing. At startup, choose **Resume** under **Saved videos**. If the source moved, use **Locate source**. ResoGlide verifies its contents and keeps the original output path. Saving finishes the current frame and keeps processed frames on disk. Final assembly, including RIFE interpolation, restarts from the beginning. If the final encoder times out, resume from the verified segments.
- **Plan a video export** — Choose a destination to see the output frame count, estimated file size and available space on each drive. **Compare 2 seconds** shows the source alongside the installed Fast and Quality models. Zoom in or scrub the same scene. Previews are temporary and stay out of history.
- **Subtitles** — MP4 and MOV can keep compatible mov_text tracks. WebM can keep WebVTT. Review excluded tracks before processing and use **Save separately** where available, including for PGS subtitles.
- **Video queue** — Use **Add to video queue** to store each video's settings and destination, or select multiple videos and a folder. The queue processes one video at a time and checks space before each job. If space runs low, free up space and run the queue again. Completed rows are skipped.
- **AI models** — Three FP32 Real-ESRGAN ONNX models (`x4plus Anime 6B`, `x2plus`, `x4plus`) upscale images and animations. **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) handles video frame interpolation.
- **Hardware acceleration** — Choose **Automatic**, **GPU + CPU** or **CPU only**. ResoGlide uses DirectML on Windows, Core ML on Apple Silicon and CUDA, TensorRT, MIGraphX or OpenVINO on Linux.

### Planning and running an export

- **Trim video** — Enter seconds or a timecode such as `01:23.456`, or pause at a frame and select **Use playhead** for either boundary. The selected range includes the start and excludes the end. Choose **Trim only** to re-encode without an AI model. You can also trim before upscaling or interpolation. Queued and saved jobs retain their own ranges.
- **Slow motion** — Choose **Slow motion** or **AI + slow motion**, then 2×, 4× or 8×. RIFE inserts frames at the original or a chosen output rate. A 5-second selection at 4× lasts 20 seconds. The result must fit within two hours, 120 FPS and 864,000 frames. Interpolation rounds up to a whole output frame.
- **Sound and subtitles** — Trimming and slow motion re-encode audio and adjust compatible embedded subtitles. Slow motion aims to keep the original pitch. Short sounds may shift slightly. **Save separately** keeps the original subtitle timing.
- **Estimate processing time** — Test a short sample near the middle of the selected range with the current settings. The estimate can vary with scene motion and system load. Measurements create no history entry or permanent export. During export, **Live preview** shows a reduced view of the latest processed frame.
- **My profiles** — Save up to 50 profiles on this device across still images, animations, videos and batches. Apply a profile to reuse settings. The current time range stays with the file. Profiles exclude file paths, media and sleep requests.
- **Sleep after a successful export** — Enable this for one export or queue run. Select **Keep awake** or press Escape during the 30-second countdown to cancel. Failed, stopped or cancelled runs do not trigger sleep. Other pending work or system power settings can prevent sleep.

> **Supported platforms:** macOS Apple Silicon (arm64), Windows x64, and Linux x64. Intel macOS is not supported.
> **Note:** AI enhancement may invent details that were not in the original media.

## Download & installation

Download the latest installer for your platform from [GitHub Releases](https://github.com/DttHiper/ResoGlide/releases/latest).

- **macOS (Apple Silicon)** — Open `ResoGlide-macOS-arm64.dmg` and drag `ResoGlide.app` to **Applications**.
- **Windows (x64)** — Run `ResoGlide-Windows-x64-setup.exe` and follow the installation steps.
- **Debian / Ubuntu (x64)** — Run `sudo apt install ./ResoGlide-Linux-x64.deb`.
- **Fedora / RHEL (x64)** — Run `sudo dnf install ./ResoGlide-Linux-x64.rpm`.

> **Verify your download (SHA-256)**
>
> Before installing, run the command for your platform in the download folder. Compare the result with the SHA-256 checksum for the same file in the release notes. If the values differ, do not run the installer. Download a fresh copy from GitHub Releases.
>
> - **macOS** — `shasum -a 256 ResoGlide-macOS-arm64.dmg`
> - **Windows (PowerShell)** — `Get-FileHash .\ResoGlide-Windows-x64-setup.exe -Algorithm SHA256`
> - **Debian / Ubuntu** — `sha256sum ResoGlide-Linux-x64.deb`
> - **Fedora / RHEL** — `sha256sum ResoGlide-Linux-x64.rpm`

The macOS app is not notarized, and the Windows installer has no Authenticode signature. If you see a security warning, follow the guidance from [Apple](https://support.apple.com/en-us/102445) or [Microsoft](https://support.microsoft.com/en-us/windows/security/threat-malware-protection/protect-your-pc-from-unwanted-software).

### Models & video tools

- **First job** — At startup ResoGlide tries to prepare Fast, or Quality if only that upscaler is installed, followed by the selected image model. A compatible first job can use the prepared session. Unused sessions expire after two minutes. RIFE starts when needed. Startup never downloads weights.
- **Models** — Download the model you want in **Manage models** or import it offline. For combined jobs install the chosen upscaler and **RIFE v4.25 Lite**. ResoGlide verifies each file’s size and SHA-256 checksum. Installers contain no weights.
- **Video upscaling** — For offline installation choose `realesr-animevideov3.pth` or `realesr-general-x4v3.pth` from [Real-ESRGAN v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0). The app downsamples the 4× output for 2×. Saved jobs resume with their original model. Start a new export for jobs saved with a retired model.
- **Video processing** — Install matching versions of `ffmpeg` and `ffprobe` (6.0 or later). For Windows or Linux, choose a versioned `win64` or `linux64` archive from [FFmpeg Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases). On Apple Silicon, use [Homebrew](https://formulae.brew.sh/formula/ffmpeg). Open **Settings → Dependency setup** to check the installation or select `ffmpeg` manually. Builds with `--enable-nonfree` are unsupported. You can work with still images and animations without FFmpeg.

### GPU acceleration

In **Automatic** mode, ResoGlide uses a compatible GPU when available and falls back to the CPU if needed. The status bar shows the processor used for inference, including CPU fallback. Video decoding and encoding can use different hardware. Open the status bar to see them separately.

- **macOS (Apple Silicon)** — Core ML works out of the box.
- **Windows (x64)** — The installer includes ONNX Runtime DirectML 1.23.0 and DirectML 1.15.4. Compatible NVIDIA, AMD and Intel GPUs need no additional GPU package. A DirectX 12 driver and the x64 Visual C++ v14 runtime are required. Windows ignores earlier CUDA selections and leaves existing installations untouched. If DirectML fails, processing falls back to the CPU.
- **Linux (x64)** — Both the `.deb` and `.rpm` packages include the CPU build of ONNX Runtime 1.23.2. GPU support is optional.

### Optional GPU setup on Linux

On Linux, **Settings** and the processor panel show the loaded runtime. Select **NVIDIA CUDA** to manage GPU options. When CUDA is active, the button reads **GPU settings**. Opening the panel does not start a download.

ResoGlide checks the GPU, driver, installed CUDA libraries (12.8 or later in the 12.x series, or 13.x), and a matching cuDNN 9 build. The driver alone cannot identify the installed toolkit. With two working setups, ResoGlide keeps the current verified selection, then prefers a verified cache, then CUDA 13. An existing compatible ONNX Runtime 1.23.2 cache for CUDA 12 still works offline.

- **NVIDIA (Linux)** — Make the CUDA 12 or 13 libraries and matching cuDNN 9 available to the system loader. If a library is missing, install it through your system and choose **Recheck**.
- **ONNX Runtime (Linux)** — If only the Microsoft package is missing, select **Download ONNX Runtime**. ResoGlide downloads only the [ONNX Runtime GPU 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) build for the selected CUDA version and your OS. It verifies the archive and each extracted file with SHA-256. When the package is ready, **Verify and use CUDA** works offline.
- **AMD and Intel (Linux)** — Install the required ROCm/HIP or Intel GPU libraries first. Select **Link AMD MIGraphX** or **Link Intel OpenVINO** to use a system package offline. Choose a compatible `libonnxruntime.so.1.23.x` built with the corresponding provider, or the Intel plugin `libonnxruntime_providers_openvino_plugin.so`. The file must belong to root and reside in a system library directory or under `/opt`. If a system update changes the files, link them again.

Quit and reopen ResoGlide to apply your selection. To switch back, select **Restore default CPU**. ResoGlide keeps the verified CUDA files for offline use.

### Video upscaling on NVIDIA, AMD and Intel GPUs

For video jobs with at least 24 tiles across frames, **Automatic** and **GPU + CPU** can compare settings on the selected GPU. On Linux, CUDA tests eligible NVIDIA precision modes. DirectML tests a different graph optimization level, MIGraphX tests additional kernel tuning and OpenVINO tests running without OpenCL throttling. These last three paths keep FP32. Availability depends on the installed runtime and driver.

The first job can take longer. ResoGlide tests three local test patterns. A setting must reduce median inference time by at least 10% and keep every sample within one 8-bit channel level of the default output, with RMS difference at most 0.25. A new accelerated session must reproduce those samples and the speed gain. Otherwise ResoGlide retries the default settings. These checks cannot guarantee identical pixels or faster exports on every clip.

### Automatic precision on NVIDIA GPUs (Linux)

With CUDA active, **Automatic** and **GPU + CPU** can test TF32 on compatible GPUs. If a compatible TensorRT 10 installation is already available, ResoGlide also tests TensorRT with FP16 off and, where supported, on. It uses the same verified FP32 models and local test patterns. No extra downloads are required.

The first large upscale or RIFE interpolation can take longer, especially while TensorRT builds engines. ResoGlide measures each model separately and remembers the result until you quit. Small jobs skip calibration. RIFE checks each eligible padded frame size separately.

A mode must cut median inference time by at least 10% against CUDA FP32 on stable samples. For images and RIFE, the largest 8-bit channel difference must be at most 2 and the root mean square difference at most 0.5. Uncertain results keep FP32. If a selected mode fails, ResoGlide retries with CUDA FP32 before the usual fallbacks. The comparison cannot guarantee identical pixels or faster processing for every file.

## Quick start (development)

Requires **Rust 1.100.0**, **Node 26.13.1**, and the [Tauri v2 prerequisites](https://v2.tauri.app/start/prerequisites/).

```zsh
npm ci
npm run desktop
```

After building, launch `target/release/resoglide` directly for offline use.

Development builds look for the ONNX Runtime library (`libonnxruntime.dylib`, `libonnxruntime.so` or `onnxruntime.dll`) in `target/m0-assets` and the app’s local `inference` directory. You can also set `ORT_DYLIB_PATH` to the full library path. Builds with the `host-runtime` feature accept a verified ONNX Runtime 1.23.2 library.

## Key features & limits

- **Still images** — Input up to 64 MiB and 9 MP. Output up to 36 MP and 16,383 px per side. PNG (Fast/Balanced/High), JPEG (quality 50–100), lossless WebP, and 24-bit BMP. Optional pre-upscale noise reduction and custom output dimensions.
- **Animations (GIF & animated WebP)** — Synchronized playback, seeking, and split-slider zoom. Up to 64 MiB input, 600 frames, 10 minutes per pass, 9 MP per frame, 512 MiB decoded temporary budget, and 256 MiB encoded export.
- **Video** — Stream 8-bit SDR video without a fixed input file size limit. Inputs are limited to 2 hours and 500,000 frames. Interpolation can produce up to 864,000 frames at 120 FPS. Resolution, memory and disk checks still apply. Export to MP4, MOV or WebM. Preview playback depends on the system WebView and codecs. The volume slider and mute button affect only the preview.
- **Appearance** — Choose **System**, **Light** or **Dark** under **Settings → Theme**. ResoGlide remembers the selection on this device.
- **Batch queue & history** — Up to 100 queued files with shared or per-file settings, collision-safe output naming, local queue recovery, and configurable local history (25 / 100 / 500 records, never synced).
- **Updates** — New macOS and Windows installations check GitHub Releases at launch. When a newer version is available, a dialog shows your current version, the new version and its release notes. Select **Download update** or **Not now**. You can still download the update later in **Settings**. Turn off automatic checks under **Settings → Check automatically at launch**. Upgrades keep your preference. Installation requires separate confirmation. ResoGlide verifies the package’s Minisign signature and matches the signed version to `latest.json` before installation. On Linux, install the latest `.deb` or `.rpm` with your package manager.

## License

ResoGlide is free to use. The [license](LICENSE) reserves all rights and makes the source code available for inspection only. You may not copy, modify, redistribute or use the code in other projects without permission. Third-party libraries and AI models retain their respective licenses. See the [third-party notices](docs/NOTICES.md) for details.
