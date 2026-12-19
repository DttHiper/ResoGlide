import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useId, useState } from "react";
import { type GpuKind, type GpuStatus, gpuError, gpuName } from "./setupState";

export function GpuChoice({
	tr,
	status,
	disabled,
	open,
}: {
	tr: boolean;
	status: GpuStatus;
	disabled: boolean;
	open: () => void;
}) {
	return (
		<div className="gpu-choice">
			<span>
				{tr ? "Yüklü" : "Loaded"} ·{" "}
				{status.active
					? gpuName(status.active, status.windows)
					: tr
						? "Kullanılamıyor"
						: "Unavailable"}
			</span>
			<button
				type="button"
				aria-haspopup="dialog"
				disabled={disabled}
				onClick={open}
			>
				{status.active === "cuda"
					? tr
						? "GPU ayarları…"
						: "GPU settings…"
					: "NVIDIA CUDA…"}
			</button>
			{status.restart && (
				<small>
					{tr ? "Yeniden başlatınca" : "After restart"} ·{" "}
					{gpuName(status.selected, status.windows)}
				</small>
			)}
		</div>
	);
}

export function GpuRuntime({
	tr,
	status,
	busy,
	setBusy,
	update,
}: {
	tr: boolean;
	status: GpuStatus;
	busy: boolean;
	setBusy: (busy: boolean) => void;
	update: (next: GpuStatus) => void;
}) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const win = status.windows;
	const [action, setAction] = useState<GpuKind>();
	const [progress, setProgress] = useState<number>();
	const [stopping, setStopping] = useState(false);
	const [error, setError] = useState("");
	const mb = (n: number) => Math.round(n / 1_000_000);
	const downloading = action === "cuda";
	const issue = action ? null : error || status.issue;
	const issueId = useId();
	const cudaIssue = issue?.startsWith("cuda:") || issue === "cuda";
	const download =
		!status.cached || issue === "invalid" || status.issue === "changed";
	async function apply(kind: GpuKind) {
		setBusy(true);
		setAction(kind);
		setStopping(false);
		setError("");
		setProgress(undefined);
		let stop: (() => void) | undefined;
		try {
			if (kind === "cuda") {
				stop = await listen<number>("gpu-progress", ({ payload }) =>
					setProgress(payload),
				);
			}
			update(
				await invoke<GpuStatus>("gpu_runtime", {
					action: kind,
					download: kind === "cuda" && download,
				}),
			);
		} catch (e) {
			setError(String(e));
		} finally {
			stop?.();
			setAction(undefined);
			setBusy(false);
		}
	}
	function cancel() {
		setStopping(true);
		void invoke("cancel_gpu_install").catch(() => setStopping(false));
	}
	return (
		<section aria-labelledby="gpu-title" className="gpu-runtime">
			<div className="update-line">
				<h3 id="gpu-title">{t("Loaded runtime", "Yüklü çalışma zamanı")}</h3>
				<strong>
					{status.active
						? gpuName(status.active, win)
						: t("Unavailable", "Kullanılamıyor")}
				</strong>
			</div>
			<p>
				{win
					? t(
							"DirectML is included for compatible NVIDIA, AMD and Intel GPUs.",
							"Uyumlu NVIDIA, AMD ve Intel GPU’lar için DirectML kurulu gelir.",
						)
					: t(
							"The default runtime uses the CPU.",
							"Varsayılan çalışma zamanı CPU’yu kullanır.",
						)}
			</p>
			<p>
				{t(
					"Install CUDA 12 and cuDNN 9 separately. ResoGlide downloads ONNX Runtime 1.23.2 for CUDA and verifies its SHA-256 checksum.",
					"CUDA 12 ve cuDNN 9’u ayrıca kur. ResoGlide, CUDA destekli ONNX Runtime 1.23.2’yi indirir ve SHA-256 değerini doğrular.",
				)}
			</p>
			<div className="model-actions">
				{(status.selected !== "cuda" || status.issue) && (
					<button
						type="button"
						className="action"
						aria-describedby={cudaIssue ? issueId : undefined}
						disabled={busy}
						onClick={() => apply("cuda")}
					>
						{!download
							? t("Verify and use CUDA", "CUDA’yı doğrula ve kullan")
							: t("Download CUDA runtime", "CUDA çalışma zamanını indir") +
								" · " +
								mb(status.bytes) +
								" MB"}
					</button>
				)}
				{(status.selected !== "default" || status.issue) && (
					<button
						type="button"
						disabled={busy}
						onClick={() => apply("default")}
					>
						{win
							? t("Switch to DirectML", "DirectML’e geç")
							: t("Restore default CPU", "Varsayılan CPU’ya dön")}
					</button>
				)}
			</div>
			{downloading && (
				<div className="gpu-transfer">
					<progress
						aria-label={t("CUDA setup", "CUDA kurulumu")}
						max={status.bytes}
						value={progress || undefined}
					/>
					<span>
						{stopping
							? t("Cancelling…", "İptal ediliyor…")
							: win && progress === undefined
								? t(
										"Checking CUDA dependencies…",
										"CUDA gereksinimleri kontrol ediliyor…",
									)
								: progress === status.bytes || (status.cached && !progress)
									? t("Verifying…", "Doğrulanıyor…")
									: `${mb(progress ?? 0)} / ${mb(status.bytes)} MB`}
					</span>
					<button
						type="button"
						disabled={stopping || progress === undefined}
						onClick={cancel}
					>
						{t("Cancel", "İptal et")}
					</button>
				</div>
			)}
			{!win && (
				<details>
					<summary>
						{t(
							"Link an AMD or Intel library offline",
							"AMD veya Intel kitaplığını çevrimdışı bağla",
						)}
					</summary>
					<p>
						{t(
							"Choose the system’s libonnxruntime.so.1.23.x with MIGraphX or OpenVINO, or an OpenVINO EP plugin. Only use trusted system packages. ResoGlide checks SHA-256 at startup.",
							"Sistemdeki MIGraphX veya OpenVINO destekli libonnxruntime.so.1.23.x dosyasını ya da OpenVINO EP eklentisini seç. Yalnızca güvenilir sistem paketlerini kullan. ResoGlide açılışta SHA-256 değerini kontrol eder.",
						)}
					</p>
					<div className="model-actions">
						<button
							type="button"
							disabled={busy}
							onClick={() => apply("migraphx")}
						>
							{t("Link AMD MIGraphX", "AMD MIGraphX bağla")}
						</button>
						<button
							type="button"
							disabled={busy}
							onClick={() => apply("openvino")}
						>
							{t("Link Intel OpenVINO", "Intel OpenVINO bağla")}
						</button>
					</div>
				</details>
			)}
			<div role="status">
				{status.restart && (
					<p>
						{gpuName(status.selected, win)} ·{" "}
						{t(
							"Quit and reopen ResoGlide to apply.",
							"Uygulamak için ResoGlide’ı kapatıp yeniden aç.",
						)}
					</p>
				)}
				{issue === "cancelled" && <p>{gpuError(issue, tr)}</p>}
			</div>
			{issue && issue !== "cancelled" && (
				<p role="alert" id={issueId}>
					{gpuError(issue, tr)}
					{cudaIssue &&
						win &&
						status.active === "default" &&
						t(
							" You can keep using DirectML.",
							" DirectML ile devam edebilirsin.",
						)}
				</p>
			)}
		</section>
	);
}
