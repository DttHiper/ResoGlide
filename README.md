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
- **Video workspace** — Upscale MP4, MOV, WebM and MKV videos by 2× or 4×. Use **RIFE v4.25 Lite** to interpolate frames at up to 120 FPS for constant or variable frame rates (CFR and VFR). Only **RealBasicVSR** upscales video. If acceleration fails, the same models can run on CPU. It preserves audio and lets you resume interrupted jobs from lossless checkpoints. Hardware support includes VideoToolbox, NVDEC/NVENC, QSV, AMF and VA-API.
- **AI models** — Three FP32 Real-ESRGAN ONNX models (`x4plus Anime 6B`, `x2plus`, `x4plus`) upscale images and animations. **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) handles video frame interpolation.
- **Hardware acceleration** — Choose **Automatic**, **GPU + CPU** or **CPU only**. Depending on your system, ResoGlide can use Core ML, TensorRT/CUDA, DirectML, MIGraphX or OpenVINO.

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

- **Models** — Open **Manage models** to download Real-ESRGAN for images, **RealBasicVSR** for video upscaling or **RIFE v4.25 Lite** for frame interpolation. Combined video jobs require both video models. You can also import models offline. ResoGlide checks each model’s file size and SHA-256 checksum. The installers do not include model weights.
- **Video upscaling** — For offline import use the [OpenMMLab REDS 150k checkpoint](https://github.com/open-mmlab/mmagic/tree/main/configs/real_basicvsr) ending in `52f77c2c.pth`. ResoGlide processes overlapping groups of three frames at 4× and resizes for 2×. Long clips can be slow on CPU. Start a new export for older jobs that used Real-ESRGAN or classic motion compensation.
- **Video processing** — Install matching versions of `ffmpeg` and `ffprobe` (6.0 or later). For Windows or Linux, choose a versioned `win64` or `linux64` archive from [FFmpeg Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases). On Apple Silicon, use [Homebrew](https://formulae.brew.sh/formula/ffmpeg). Open **Settings → Dependency setup** to check the installation or select `ffmpeg` manually. Builds with `--enable-nonfree` are unsupported. You can work with still images and animations without FFmpeg.

### GPU acceleration

In **Automatic** mode, ResoGlide uses a compatible GPU when available and falls back to the CPU if needed. The status bar shows the processor used for inference, including CPU fallback. Video decoding and encoding can use different hardware. Open the status bar to see them separately.

- **macOS (Apple Silicon)** — Core ML works out of the box.
- **Windows (x64)** — The installer includes ONNX Runtime DirectML 1.23.0 and DirectML 1.15.4. Compatible NVIDIA, AMD and Intel GPUs need no additional GPU package. A DirectX 12 driver and the x64 Visual C++ v14 runtime are required.
- **Linux (x64)** — Both the `.deb` and `.rpm` packages include the CPU build of ONNX Runtime 1.23.2. GPU support is optional.

On Windows and Linux, **Settings** and the processor panel show the loaded runtime. Select **NVIDIA CUDA** to manage GPU options. When CUDA is active, the button reads **GPU settings**. Opening the panel does not start a download.

ResoGlide checks the GPU, driver, installed CUDA libraries (12.8 or later in the 12.x series, or 13.x), and a matching cuDNN 9 build. The driver alone cannot identify the installed toolkit. With two working setups, ResoGlide keeps the current verified selection, then prefers a verified cache, then CUDA 13. An existing compatible ONNX Runtime 1.23.2 cache for CUDA 12 still works offline.

- **NVIDIA (Windows)** — CUDA is optional. You can keep using DirectML immediately.
  1. Select **Check latest NVIDIA versions**. ResoGlide checks NVIDIA’s [CUDA](https://developer.nvidia.com/cuda-downloads) and [cuDNN](https://developer.nvidia.com/cudnn-downloads) listings for missing components. A fresh installation prefers the latest CUDA 13.x network installer when the GPU and driver support it, otherwise CUDA 12.x. Existing working toolkits stay in place. ResoGlide selects the latest matching cuDNN 9 release for Windows x64, keeping 9.10.2 for GPUs below compute capability 7.5. Review the versions and select **Install missing components**. ResoGlide verifies the file size and NVIDIA signature before launch. The size on the button excludes additional files fetched by the CUDA installer.
  2. Follow the Windows and NVIDIA prompts. To keep the current driver, choose Custom in CUDA setup and deselect the driver. In cuDNN setup, choose the package for the CUDA family shown in GPU settings (12.x or 13.x). The minor version in the installer can differ. ResoGlide checks the libraries again after each step.
  3. Cancel ResoGlide downloads in the app and NVIDIA installation in its own window. Reopen GPU settings to retry an interrupted setup. For custom installations, check `CUDA_PATH`, `CUDNN_PATH` and `PATH`.
  4. Optional on Turing or newer GPUs (compute capability 7.5+). After restarting with CUDA active, open **GPU settings → Check TensorRT versions**. Review the latest compatible TensorRT 10 build and download size, then select **Install TensorRT**. Allow 7 GB of free space. ResoGlide verifies NVIDIA’s Windows x64 package for your CUDA family and installs the libraries and license in its local data folder. Restart again to load them. No Python installation or system PATH change is needed. Use the same button to check for updates. CUDA remains available if TensorRT fails to load. After the new version successfully processes a job using TensorRT, ResoGlide removes verified older installations for the same CUDA family in the background. CUDA or CPU fallback keeps the previous files.
- **NVIDIA (Linux)** — Make the CUDA 12 or 13 libraries and matching cuDNN 9 available to the system loader. If a library is missing, install it through your system and choose **Recheck**.
- **ONNX Runtime (Windows and Linux)** — If only the Microsoft package is missing, select **Download ONNX Runtime**. ResoGlide downloads only the [ONNX Runtime GPU 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) build for the selected CUDA version and your OS. It verifies the archive and each extracted file with SHA-256. On Windows, **Install missing components** includes this step. When the package is ready, **Verify and use CUDA** works offline.
- **AMD and Intel (Linux)** — Install the required ROCm/HIP or Intel GPU libraries first. Select **Link AMD MIGraphX** or **Link Intel OpenVINO** to use a system package offline. Choose a compatible `libonnxruntime.so.1.23.x` built with the corresponding provider, or the Intel plugin `libonnxruntime_providers_openvino_plugin.so`. The file must belong to root and reside in a system library directory or under `/opt`. If a system update changes the files, link them again.

Quit and reopen ResoGlide to apply your selection. To switch back, select **Switch to DirectML** on Windows or **Restore default CPU** on Linux. ResoGlide keeps the verified CUDA files for offline use.

### RealBasicVSR on NVIDIA, AMD and Intel GPUs

For video jobs with at least 24 tiles across frames, **Automatic** and **GPU + CPU** can compare settings on the selected GPU. CUDA tests eligible NVIDIA precision modes. DirectML tests a different graph optimization level, MIGraphX tests additional kernel tuning and OpenVINO tests running without OpenCL throttling. These last three paths keep FP32. Availability depends on the installed runtime and driver.

The first job can take longer. ResoGlide tests three local sequences of moving patterns. A setting must reduce median inference time by at least 10% and keep every sample within one 8-bit channel level of the default output, with RMS difference at most 0.25. A new accelerated session must reproduce those samples and the speed gain. Otherwise ResoGlide retries the default settings. These checks cannot guarantee identical pixels or faster exports on every clip.

### Automatic precision on NVIDIA GPUs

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
- **Video** — Stream 8-bit SDR video without a fixed input file size limit. Duration (2 hours), frame count (500,000), resolution, memory and disk checks still apply. Export to MP4, MOV or WebM. Preview playback depends on the system WebView and codecs. The volume slider and mute button affect only the preview.
- **Appearance** — Choose **System**, **Light** or **Dark** under **Settings → Theme**. ResoGlide remembers the selection on this device.
- **Batch queue & history** — Up to 100 queued files with shared or per-file settings, collision-safe output naming, local queue recovery, and configurable local history (25 / 100 / 500 records, never synced).
- **Updates** — New macOS and Windows installations check GitHub Releases at launch. When a newer version is available, a dialog shows your current version, the new version and its release notes. Select **Download update** or **Not now**. You can still download the update later in **Settings**. Turn off automatic checks under **Settings → Check automatically at launch**. Upgrades keep your preference. Installation requires separate confirmation. ResoGlide verifies the package’s Minisign signature and matches the signed version to `latest.json` before installation. On Linux, install the latest `.deb` or `.rpm` with your package manager.

## License

ResoGlide is free to use. The [license](LICENSE) reserves all rights and makes the source code available for inspection only. You may not copy, modify, redistribute or use the code in other projects without permission. Third-party libraries and AI models retain their respective licenses. See the [third-party notices](docs/NOTICES.md) for details.
