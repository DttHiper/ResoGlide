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
  <img src="https://img.shields.io/badge/privacy-100%25%20offline-0EA5E9?style=flat" alt="100% Offline" />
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

- **No accounts, telemetry, cloud inference, or silent downloads.**
- **Still images & animations:** PNG, JPEG, 24-bit BMP, GIF, and WebP (still or animated) — single-file split-slider comparison or sequential batch queue (up to 100 files) with persistent queue recovery and local history.
- **Video workspace:** MP4, MOV, and WebM with 2×/4× AI upscaling, AI optical-flow frame interpolation (**RIFE v4.25 Lite**, up to 120 FPS, CFR & VFR) plus classic CPU motion-compensated fallback, audio preservation, lossless checkpointing, crash recovery, and optional hardware video codecs (VideoToolbox, NVDEC/NVENC, QSV, AMF, VA-API).
- **AI models:** Three verified FP32 Real-ESRGAN ONNX upscaling models (`x4plus Anime 6B`, `x2plus`, `x4plus`) and **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) for AI video frame interpolation, all with SHA-256 verified in-app download and offline import.
- **Hardware acceleration:** Automatic, GPU + CPU, and CPU-only modes supporting Apple Silicon Core ML, NVIDIA TensorRT / CUDA, Windows DirectML, Linux AMD MIGraphX, and Intel OpenVINO GPU with automatic CPU fallback.

> **Supported platforms:** macOS Apple Silicon (arm64), Windows x64, and Linux x64. Intel macOS is not supported.
> **Note:** AI enhancement may invent details that were not in the original media.

## Download & installation

Download the latest installer for your platform from [GitHub Releases](https://github.com/DttHiper/ResoGlide/releases/latest):

- **macOS (Apple Silicon):**
  1. Download `ResoGlide-macOS-arm64.dmg`, open it, and drag `ResoGlide.app` into `Applications`.
  2. Because ResoGlide is distributed free without an Apple Developer notarization certificate, macOS Gatekeeper may show *"ResoGlide is damaged and can't be opened"* on first launch. Clear the quarantine attribute once in Terminal and launch normally:
     ```zsh
     xattr -cr /Applications/ResoGlide.app
     ```
- **Windows (x64):**
  1. Download and run `ResoGlide-Windows-x64-setup.exe`.
  2. If Windows SmartScreen appears, click **More info → Run anyway**.
- **Linux (x64):**
  - Debian / Ubuntu: `sudo apt install ./ResoGlide-Linux-x64.deb`
  - Fedora / RHEL: `sudo dnf install ./ResoGlide-Linux-x64.rpm`

## Quick start (development)

Requires **Rust 1.100.0**, **Node 26.13.1**, and the [Tauri v2 prerequisites](https://v2.tauri.app/start/prerequisites/).

```zsh
npm ci
npm run desktop
```

After building, launch `target/release/resoglide` directly for offline use.

### Models & runtime

- **Models:** Open **Manage models** in the app to explicitly download or import the three verified FP32 Real-ESRGAN ONNX models (`x4plus Anime 6B`, `x2plus`, `x4plus`) and the optional **RIFE v4.25 Lite** AI frame interpolation model with size and SHA-256 verification before installation. No model weights are bundled in installers.
- **ONNX Runtime 1.23.2:** Packaged builds bundle the target ONNX Runtime (`--host-runtime` optionally allows verified user-supplied runtime import). In development builds, place the platform library (`libonnxruntime.dylib`, `libonnxruntime.so`, or `onnxruntime.dll`) in `target/m0-assets` or `~/Library/Application Support/studio.resoglide.desktop/inference` (or override via `ORT_DYLIB_PATH` / `RESOGLIDE_MODEL`).
- **Video (optional):** Video enhancement requires a locally installed matching `ffmpeg` and `ffprobe` 6.0+ pair (nonfree builds are rejected). Open **Settings → Dependency setup** to verify or select your local `ffmpeg` binary. Missing FFmpeg does not affect image or animation workflows.

## Key features & limits

- **Still images:** Input up to 64 MiB and 9 MP; output up to 36 MP and 16,383 px per side. PNG (Fast/Balanced/High), JPEG (quality 50–100), lossless WebP, and 24-bit BMP. Optional pre-upscale noise reduction and custom output dimensions.
- **Animations (GIF & animated WebP):** Synchronized playback, seeking, and split-slider zoom. Up to 64 MiB input, 600 frames, 10 minutes per pass, 9 MP per frame, 512 MiB decoded temporary budget, and 256 MiB encoded export.
- **Batch queue & history:** Up to 100 queued files with shared or per-file settings, collision-safe output naming, local queue recovery, and configurable local history (25 / 100 / 500 records, never synced).
- **Installers & updates:** Official installers are published on [GitHub Releases](https://github.com/DttHiper/ResoGlide/releases) for macOS Apple Silicon (`.dmg`), Windows x64 (`*-setup.exe` with `downloadBootstrapper`), and Linux x64 (`.deb` and `.rpm`). Built-in Tauri v2 updates verify Minisign signatures against `latest.json` on GitHub Releases.

## License

ResoGlide is free to use as an application and source-available under [LICENSE](LICENSE) (All Rights Reserved — source code is publicly viewable for inspection only and may not be copied, modified, redistributed, or used in other projects without permission). Third-party libraries and AI models retain their respective licenses; see [docs/NOTICES.md](docs/NOTICES.md).
