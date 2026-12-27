# Roadmap

Official targets are **macOS Apple Silicon (arm64)**, **Windows x64**, and **Linux x64**.

## v1.6.0

- Select a video range using timecodes or the playhead. Trim without a model or process just the selected frames.
- Estimate export time on this device by measuring a short sample with the chosen settings.
- Create 2×, 4× or 8× slow motion with RIFE and adjust audio and compatible subtitles to match.
- Show the latest processed frame during a single export or a video queue.
- Save local settings profiles for still images, animations, videos and batches.
- Offer a one-time sleep request after a successful export or queue, with a 30-second cancellation window.

## v1.5.0

- List saved videos at startup, verify moved sources and warn about model changes before updating.
- Estimate frames and disk space before export. Allow up to 864,000 interpolated frames within the 2 hour and 120 FPS limits.
- Compare installed upscalers on a two-second clip, preserve compatible subtitles and export supported tracks separately.
- Persist a serial video queue and check available space before each export.
- Compare stable releases with the public download lists and English and Turkish video specifications.

## v1.4.0

- Pause and resume image, animation, video and batch processing. Show per-tile video progress and pause between tiles. Save video checkpoints for a later session.
- Warm up the first installed video upscaler and the selected image model in the background for compatible jobs.
- Offer Fast (AnimeVideo-v3) and Quality (General-x4v3) video upscaling across supported platforms, using verified external weights and bounded inference. Video jobs saved with the previous upscaler must be restarted.
- Give large video encoders more time to finish while output grows and keep verified segments after a timeout.

## v1.3.4

- Local builds keep separate update records so running a newer development build no longer hides an available update in an installed copy.

## v1.3.3

- Windows x64 uses DirectML as its only GPU provider for inference. Earlier CUDA selections are ignored. CPU fallback and FFmpeg hardware codecs remain available.
- Linux x64 retains CUDA 12 and 13, TensorRT 10, MIGraphX and OpenVINO.

## v1.3.2

- Resolve compatible CUDA and cuDNN releases from NVIDIA on request. Offer optional TensorRT 10 installation and updates for Windows x64 with CUDA active.

## v1.3.1

- Calibrate video upscaling on supported NVIDIA, AMD and Intel GPUs using local RGB samples.

## v1.3.0

- Use a dedicated video upscaler and RIFE for frame rate increases. Accelerate video on Apple Silicon with fixed-shape Core ML sessions.

## v1.2.5

- On eligible NVIDIA GPUs, compare CUDA TF32 and available TensorRT modes, including FP16, against CUDA FP32 for upscaling and RIFE. Use local quality and timing checks, with automatic FP32 retry.

## v1.2.4

- Windows and Linux x64 detect CUDA 12 and 13, reuse verified installations, and offer the matching ONNX Runtime 1.32.0 package. Windows setup selects the matching cuDNN installer when needed.

## v1.2.3

- Windows GPU settings check CUDA prerequisites together. One action downloads missing components, opens verified NVIDIA installers for user approval and checks the result before switching on restart.

## v1.2.2

- Windows detects CUDA 12 and cuDNN 9 in standard NVIDIA installation folders and checks dependencies before downloading the optional runtime. GPU settings identify missing or unloadable DLLs and explain how to continue with DirectML.

## v1.2.1

- When a startup check finds an update, ResoGlide shows the installed version, the new version and the GitHub release notes before download.

## v1.2.0

- MKV input, streaming video without a fixed input file size cap, and independent preview volume.
- Saved theme selection and GPU controls in Settings, execution provider in the status bar, and FFmpeg Builds links on Windows and Linux.
- Startup update checks enabled by default for new macOS and Windows installations. Existing preferences are preserved.

## v1.1.0

- Windows x64 includes DirectML for compatible NVIDIA, AMD and Intel GPUs. Linux x64 keeps CPU ONNX Runtime. Apple Silicon continues to use Core ML.
- Dependency setup offers a SHA-256 verified NVIDIA runtime on Windows and Linux, offline MIGraphX and OpenVINO links on Linux, and a way to restore the platform default.
- Cancelled video jobs are removed from the recovery list. Windows and macOS updater signatures include the release version.

## v1.0.0

- **Core image & animation engine:** Tiled FP32 ONNX inference, interactive split-slider workspace, GIF/animated WebP synchronized playback, model manager (SHA-256 verified downloads & offline import), sequential batch queue with persistent recovery, local history, noise reduction, custom output dimensions/encoding, and processor selection (`Automatic`, `GPU + CPU`, `CPU only`).
- **Video workspace & AI interpolation:** Shell-free external FFmpeg/ffprobe 6+ streaming pipeline for MP4, MOV, and WebM; 2×/4× Real-ESRGAN video upscaling; optical-flow AI frame interpolation (**RIFE v4.25 Lite**, up to 120 FPS, CFR and VFR) with same-model CPU retry; audio preservation, rational A/V sync, lossless FFV1/Raw NUT checkpointing and crash recovery; and optional hardware video codecs with automatic software fallback.
- **Packaging, licensing & signed updates:** Native Tauri v2 updater with Minisign signature verification and maintenance gating against GitHub Releases `latest.json`, guided external FFmpeg setup, three Real-ESRGAN FP32 ONNX upscaling models (`x4plus Anime 6B`, `x2plus`, `x4plus`) for images and animations, AnimeVideo-v3 and General-x4v3 for video and **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) with in-app download and offline import, automated SPDX license auditing (`licenses/policy.json`, per-target `THIRD-PARTY-NOTICES.txt`, `MPL-SOURCES.zip`), and automated GitHub Releases packaging (`.dmg`, Windows NSIS `*-setup.exe`, Linux `.deb` and `.rpm`).

## Next steps

- Additional physical GPU/codec benchmarks and QA across Windows x64 and Linux x64 hardware configurations.
- Optional platform code signing and notarization (Apple Developer ID / Windows Authenticode) when available.
- Keep FFmpeg/ffprobe external and user-installed, keep model weights out of installers, and preserve all third-party notices and license compliance checks.
