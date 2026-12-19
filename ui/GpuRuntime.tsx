import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useEffect, useId, useState } from "react";
import {
	type GpuKind,
	type GpuStatus,
	type GpuDownloads,
	type GpuProgress,
	componentState,
	gpuComponents,
	gpuError,
	gpuName,
	installerHint,
	setupBytes,
} from "./setupState";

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
					? gpuName(status.active, status.windows, status.active_cuda)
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
					{gpuName(status.selected, status.windows, status.selected_cuda)}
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
		pending: tr ? "CUDA sonrası doğrulanacak" : "Verify after CUDA",
		missing: tr ? "İndirilecek" : "To download",
		download: tr ? "İndiriliyor" : "Downloading",
		check: tr ? "Doğrulanıyor" : "Verifying",
		install: tr ? "Onay bekleniyor" : "Waiting for setup",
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
						aria-current={step?.part === part ? "step" : undefined}
					>
						<span>{components[part]}</span>
						<span>
							{labels[state]}
							{state === "missing" && ` · ${mb(plan[part])} MB`}
						</span>
					</li>
				);
			})}
		</ol>
	);
}

export function GpuRuntime({
	onboarding = false,
	tr,
	status,
	busy,
	setBusy,
	update,
}: {
	tr: boolean;
	status: GpuStatus;
	busy: boolean;
	onboarding?: boolean;
	setBusy: (busy: boolean) => void;
	update: (next: GpuStatus) => void;
}) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const win = status.windows;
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
	const needsNvidia = plan && (plan.toolkit > 0 || plan.cudnn > 0);
	const bytes = plan ? setupBytes(plan) : 0;
	const label =
		needsNvidia && win
			? t("Install missing components", "Eksikleri kur")
			: t("Download ONNX Runtime", "ONNX Runtime’ı indir");
	const external = progress?.phase === "install";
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
						? gpuName(status.active, win, status.active_cuda)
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
						<>
							<CudaSteps
								id={planId}
								tr={tr}
								plan={plan}
								step={downloading ? progress : undefined}
							/>
							{needsNvidia && !downloading && (
								<p>
									{t(
										"Follow the prompts in each NVIDIA window.",
										"Kurulumları NVIDIA pencerelerinde onayla.",
									)}
									{plan.toolkit > 0 &&
										t(
											" CUDA downloads extra files. To keep your driver, use Custom and deselect the driver.",
											" CUDA ek dosyalar indirecek. Sürücünü korumak için özel kurulumda sürücü seçimini kaldır.",
										)}
								</p>
							)}
						</>
					)}
					{status.active === "default" && !downloading && (
						<p>
							{t(
								win
									? "You can keep using DirectML without installing CUDA."
									: "You can keep using the CPU without installing CUDA.",
								win
									? "CUDA kurmadan DirectML ile devam edebilirsin."
									: "CUDA kurmadan CPU ile devam edebilirsin.",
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
						{win
							? t("Switch to DirectML", "DirectML’e geç")
							: t("Restore default CPU", "Varsayılan CPU’ya dön")}
					</button>
				)}
			</div>
			{downloading && !external && (
				<div className="gpu-transfer">
					<progress
						aria-label={
							progress && plan
								? gpuComponents(plan.variant, plan.cuda_version)[progress.part]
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
				{downloading && progress && external && (
					<p>{installerHint(progress.part, tr, plan?.variant)}</p>
				)}
				{status.restart && (
					<p>
						{gpuName(status.selected, win, status.selected_cuda)} ·{" "}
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
