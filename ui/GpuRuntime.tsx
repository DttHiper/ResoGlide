import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useEffect, useId, useState } from "react";
import {
	componentState,
	type GpuDownloads,
	type GpuKind,
	type GpuProgress,
	type GpuStatus,
	gpuComponents,
	gpuError,
	gpuName,
} from "./setupState";

export function GpuChoice({
	tr,
	status,
	disabled,
	open,
}: {
	tr: boolean;
	status: GpuStatus | "DirectML";
	disabled: boolean;
	open: () => void;
}) {
	if (status === "DirectML") {
		return (
			<div className="gpu-choice">{tr ? "Yüklü" : "Loaded"} · DirectML</div>
		);
	}
	if (!import.meta.env.LINUX_GPU_SETUP) return null;
	return (
		<div className="gpu-choice">
			<span>
				{tr ? "Yüklü" : "Loaded"} ·{" "}
				{status.active
					? gpuName(status.active, status.active_cuda)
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
					{gpuName(status.selected, status.selected_cuda)}
				</small>
			)}
		</div>
	);
}

const mb = (n: number) => Math.round(n / 1_000_000);

function CudaSteps({
	id,
	tr,
	plan,
	step,
}: {
	id: string;
	tr: boolean;
	plan: GpuDownloads;
	step?: GpuProgress;
}) {
	const components = gpuComponents(plan.variant, plan.cuda_version);
	const labels = {
		ready: tr ? "Hazır" : "Ready",
		missing: tr ? "İndirilecek" : "To download",
		download: tr ? "İndiriliyor" : "Downloading",
		check: tr ? "Doğrulanıyor" : "Verifying",
	};
	return (
		<ol
			id={id}
			className="gpu-steps"
			aria-label={tr ? "CUDA kurulumu" : "CUDA setup"}
		>
			<li>
				<span>{tr ? "NVIDIA sürücüsü" : "NVIDIA driver"}</span>
				<span>{labels.ready}</span>
			</li>
			{(["toolkit", "cudnn", "runtime"] as const).map((part) => {
				const state = componentState(part, plan, step);
				return (
					<li
						key={part}
						aria-current={step && part === "runtime" ? "step" : undefined}
					>
						<span>{components[part]}</span>
						<span>
							{labels[state]}
							{state === "missing" && ` · ${mb(plan.runtime)} MB`}
						</span>
					</li>
				);
			})}
		</ol>
	);
}

type RuntimeProps = {
	tr: boolean;
	status: GpuStatus;
	busy: boolean;
	setBusy: (busy: boolean) => void;
	update: (next: GpuStatus) => void;
};

export const GpuRuntime = import.meta.env.LINUX_GPU_SETUP
	? LinuxGpuRuntime
	: () => null;

function LinuxGpuRuntime({
	onboarding = false,
	tr,
	status,
	busy,
	setBusy,
	update,
}: RuntimeProps & { onboarding?: boolean }) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const [action, setAction] = useState<GpuKind>();
	const [progress, setProgress] = useState<GpuProgress>();
	const [stopping, setStopping] = useState(false);
	const [error, setError] = useState("");
	const [plan, setPlan] = useState<GpuDownloads>();
	const [scanError, setScanError] = useState("");
	const scan = status.selected !== "cuda" || Boolean(status.issue);
	useEffect(() => {
		if (!scan || plan || scanError) return;
		let live = true;
		invoke<GpuDownloads>("gpu_requirements")
			.then((result) => {
				if (live) setPlan(result);
			})
			.catch((e) => {
				if (live) setScanError(String(e));
			});
		return () => {
			live = false;
		};
	}, [scan, plan, scanError]);
	const downloading = action === "cuda";
	const checking = scan && !plan && !scanError;
	const defaultOnly =
		onboarding && scanError === "cuda:driver" && !status.issue;
	const resolved =
		plan &&
		status.issue?.startsWith("cuda:") &&
		status.issue !== "cuda:runtime";
	const issue =
		action || checking || defaultOnly
			? null
			: scanError || error || (resolved ? null : status.issue);
	const issueId = useId();
	const planId = useId();
	const bytes = plan?.runtime ?? 0;
	const label = t("Download ONNX Runtime", "ONNX Runtime’ı indir");
	function recheck() {
		setPlan(undefined);
		setScanError("");
		setError("");
	}
	async function apply(kind: GpuKind) {
		setBusy(true);
		setAction(kind);
		setStopping(false);
		setError("");
		setProgress(undefined);
		let stop: (() => void) | undefined;
		try {
			if (kind === "cuda") {
				stop = await listen<GpuProgress>("gpu-progress", ({ payload }) =>
					setProgress(payload),
				);
			}
			update(
				await invoke<GpuStatus>("gpu_runtime", {
					action: kind,
					approved: kind === "cuda" ? plan : null,
				}),
			);
			recheck();
		} catch (e) {
			if (kind === "cuda") recheck();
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
						? gpuName(status.active, status.active_cuda)
						: t("Unavailable", "Kullanılamıyor")}
				</strong>
			</div>
			{status.active_cuda && <p>{gpuComponents(status.active_cuda).runtime}</p>}
			{scan && (
				<>
					{checking && (
						<p role="status">
							{t(
								"Checking CUDA requirements…",
								"CUDA gereksinimleri kontrol ediliyor…",
							)}
						</p>
					)}
					{plan && (
						<CudaSteps
							id={planId}
							tr={tr}
							plan={plan}
							step={downloading ? progress : undefined}
						/>
					)}
					{status.active === "default" && !downloading && (
						<p>
							{t(
								"You can keep using the CPU without installing CUDA.",
								"CUDA kurmadan CPU ile devam edebilirsin.",
							)}
						</p>
					)}
				</>
			)}
			<div className="model-actions">
				{scan && !checking && !downloading && !defaultOnly && (
					<button
						type="button"
						className="action"
						aria-describedby={
							issue && issue !== "cancelled"
								? issueId
								: plan
									? planId
									: undefined
						}
						disabled={busy}
						onClick={() => (scanError ? recheck() : apply("cuda"))}
					>
						{scanError
							? t("Recheck", "Tekrar kontrol et")
							: bytes === 0
								? t("Verify and use CUDA", "CUDA’yı doğrula ve kullan")
								: `${label} · ${mb(bytes)} MB`}
					</button>
				)}
				{(status.selected !== "default" || status.issue) && (
					<button
						type="button"
						disabled={busy}
						onClick={() => apply("default")}
					>
						{t("Restore default CPU", "Varsayılan CPU’ya dön")}
					</button>
				)}
			</div>
			{downloading && (
				<div className="gpu-transfer">
					<progress
						aria-label={
							progress && plan
								? gpuComponents(plan.variant).runtime
								: t("CUDA setup", "CUDA kurulumu")
						}
						max={progress?.total || 1}
						value={
							progress?.phase === "download" ? progress.received : undefined
						}
					/>
					<span>
						{stopping
							? t("Cancelling…", "İptal ediliyor…")
							: progress?.phase === "download"
								? `${mb(progress.received)} / ${mb(progress.total)} MB`
								: t("Verifying…", "Doğrulanıyor…")}
					</span>
					<button
						type="button"
						disabled={stopping || !progress}
						onClick={cancel}
					>
						{t("Cancel", "İptal et")}
					</button>
				</div>
			)}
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
			<div role="status">
				{status.restart && (
					<p>
						{gpuName(status.selected, status.selected_cuda)} ·{" "}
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
				</p>
			)}
		</section>
	);
}
