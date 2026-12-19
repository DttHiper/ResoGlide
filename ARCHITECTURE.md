# Architecture

ResoGlide shares one Rust core library (`src/`) between its CLI (`resoglide-core`) and Tauri 2 desktop shell (`src-tauri/`). The webview (`ui/`) embeds a local React + TypeScript + Vite build and has no general filesystem or shell access; Rust owns native file pickers, path validation, media decoding/encoding, ONNX Runtime loading, job scheduling, cancellation, and atomic export.

## Repository layout

- `src/` — shared Rust core: still/animation/video pipelines, tile engine, RIFE optical-flow interpolation, hardware probing, execution provider selection, model registry, and checkpoint recovery.
- `src-tauri/` — Tauri 2 desktop shell: narrowly scoped IPC commands, persistent batch queue, local history, guided dependency setup, legacy data migration, `clip://` media protocol, and Tauri v2 updater integration.
- `ui/` — React + TypeScript workspace, split-slider comparison, batch queue, history, model manager, dependency setup, and update controls.
- `tests/` — Rust integration, media, sync, and crash-recovery tests.
- `licenses/` & `scripts/` — automated SPDX license auditing (`licenses/policy.json`, `scripts/license_audit.py`), payload staging (`scripts/prepare_payload.py`), and native release packaging/verification (`scripts/package_release.py`).
- `.github/workflows/` — native CI matrix (`native.yml`) and automated cross-platform GitHub Releases (`release.yml`).

## Core pipelines

- **Data flow:** Inspect local file → validate bounds & signatures → select model/provider → decode & normalize → tiled FP32 inference (`140 px` window, `96 px` stride, `12 px` overlap, smoothstep blending) → encode → verify output → atomic no-clobber publication (`persist_noclobber`).
- **Models (`src/models.rs`):** Static registry of three pinned FP32 Real-ESRGAN ONNX upscaling exports (`anime` / `x4plus Anime 6B`, `x2plus`, `x4plus`) and **RIFE v4.25 Lite** (`rife` / `rife_v4.25_lite.onnx`) for AI video frame interpolation. Downloads use pinned HTTPS URLs with exact byte-bound streaming and SHA-256 verification; offline import uses native file pickers. Legacy selection IDs migrate safely without removing user files.
- **Execution providers (`src/provider.rs`, `src/hardware.rs`):** Unified processor modes (`Automatic`, `GPU + CPU`, `CPU only`). Dynamically loads ONNX Runtime 1.23.x with telemetry disabled and ranks verified GPU providers (Core ML on Apple Silicon; TensorRT 10 / CUDA 12, DirectML, MIGraphX, and Intel OpenVINO GPU Plugin EP on Windows/Linux x64) with automatic CPU fallback and honest execution diagnostics.
- **Runtime selection (`src-tauri/src/gpu.rs`):** The packaged desktop verifies its default runtime first. Runtime changes are saved atomically under `app_local_data_dir/gpu-runtime/` for the next process. The app never swaps a library under a live session. Windows uses DirectML by default, Linux uses CPU and macOS retains Core ML. A failed optional selection leaves the default available.
- **Optional providers:** A user-initiated HTTPS download checks the exact archive size and SHA-256 before streaming only the pinned file ranges in `src-tauri/gpu.json` to a temporary directory. ZIP offsets identify raw DEFLATE streams and tar offsets identify uncompressed payloads. Every member is hashed again before activation. Linux can instead link a root-owned, non-writable-by-others system ORT build or OpenVINO EP plugin. The native picker supplies the path. The original hashes are checked before probing the library on subsequent launches. Provider registration stays with ORT.
- **Batch queue & history:** Bounded local queue (up to 100 entries) persisted atomically under `app_local_data_dir/batch/` with exclusive file locking and recovery on reopen. Local history stores terminal job metadata only, never media copies.
- **Video (`src/video/`):** Shell-free subprocess adapter around user-installed `ffmpeg` and `ffprobe` 6.0+ (rejecting nonfree builds). Streams packed RGB24 frames over OS pipes using NUT v3/v4 timestamps for exact CFR/VFR A/V sync, lossless FFV1/Raw NUT checkpoints for frame-accurate crash recovery, AI optical-flow frame interpolation (`src/video/rife.rs`) with classic CPU motion-compensated fallback (`src/video/interpolate.rs`), and optional hardware decode/encode with verified software fallback.
- **Updater (`src-tauri/src/updater.rs`):** Official `tauri-plugin-updater` strictly in Rust with HTTPS-only transport, mandatory Minisign signature verification against GitHub Releases `latest.json`, anti-downgrade version floor, isolated staging, and an exclusive `MaintenanceGate` blocking installs during active media or queue work.

## Packaging & licensing

- Official installers target macOS arm64 `.dmg`, Windows x64 NSIS `*-setup.exe` (`downloadBootstrapper`), and Linux x64 `.deb` / `.rpm`.
- Standard packages bundle ONNX Runtime and legal notices (`LICENSE`, `docs/NOTICES.md`, per-target `THIRD-PARTY-NOTICES.txt`, `MPL-SOURCES.zip`) while excluding model weights, FFmpeg/ffprobe, and NVIDIA, AMD and Intel runtimes. Windows stages the x64 ORT DirectML 1.23.0 NuGet archive and its sibling `directml.nupkg` (Microsoft.AI.DirectML 1.15.4). Only the two hash-pinned companion DLLs are allowed in the Windows payload.
- All packaged builds run fail-closed SPDX license auditing (`scripts/license_audit.py`) and payload/archive leak scanning (`scripts/package_release.py`).
