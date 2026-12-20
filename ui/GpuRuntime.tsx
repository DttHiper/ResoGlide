import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useEffect, useId, useState } from "react";
import {
	canSetupTensorRT,
	componentState,
	type GpuDownloads,
	type GpuKind,
	type GpuProgress,
	type GpuStatus,
	gpuComponents,
	gpuError,
	gpuName,
	installerHint,
	setupBytes,
	setupComponents,
	type TensorOffer,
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
	const components = setupComponents(plan);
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
							{state === "missing" &&
								(part === "runtime" || plan[`${part}_release`]) &&
								` · ${mb(plan[part])} MB`}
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

function TensorRtSetup({ tr, status, busy, setBusy, update }: RuntimeProps) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const [offer, setOffer] = useState<TensorOffer>();
	const [phase, setPhase] = useState<"lookup" | "install">();
	const [progress, setProgress] = useState<Omit<GpuProgress, "part">>();
	const [error, setError] = useState("");
	const [stopping, setStopping] = useState(false);
	const current =
		offer && offer.version === status.trt_version && !status.trt_failed;
	const cuda = status.active_cuda === "cuda13" ? 13 : 12;
	async function run() {
		setError("");
		setBusy(true);
		setProgress(undefined);
		setStopping(false);
		let stop: (() => void) | undefined;
		try {
			if (!offer || current) {
				setPhase("lookup");
				setOffer(await invoke<TensorOffer>("tensorrt_requirements"));
			} else {
				setPhase("install");
				stop = await listen<Omit<GpuProgress, "part"> & { part: string }>(
					"gpu-progress",
					({ payload }) => {
						if (payload.part === "tensorrt") setProgress(payload);
					},
				);
				update(
					await invoke<GpuStatus>("gpu_runtime", {
						action: "cuda",
						approved: null,
						tensor: offer,
					}),
				);
				setOffer(undefined);
			}
		} catch (e) {
			setOffer(undefined);
			setError(String(e));
		} finally {
			stop?.();
			setPhase(undefined);
			setBusy(false);
		}
	}
	return (
		<>
			<div className="update-line">
				<strong>TensorRT {status.trt_version}</strong>
				<span>CUDA {cuda}</span>
			</div>
			<div role="status">
				{status.trt_pending
					? t(
							"Installed. Quit and reopen ResoGlide to load TensorRT.",
							"Kuruldu. TensorRT’yi yüklemek için ResoGlide’ı kapatıp yeniden aç.",
						)
					: phase === "lookup"
						? t(
								"Checking NVIDIA packages…",
								"NVIDIA paketleri kontrol ediliyor…",
							)
						: phase === "install"
							? null
							: current
								? t(
										"The latest compatible version is installed.",
										"En güncel uyumlu sürüm kurulu.",
									)
								: offer
									? t(
											"The NVIDIA license applies. Allow 7 GB of free space during setup.",
											"NVIDIA lisansı geçerlidir. Kurulum sırasında 7 GB boş alan ayır.",
										)
									: status.trt_failed
										? t(
												"TensorRT could not load. CUDA remains available. Check the driver and reinstall TensorRT.",
												"TensorRT yüklenemedi. CUDA kullanılabilir. Sürücüyü kontrol edip TensorRT’yi yeniden kur.",
											)
										: t(
												"Optional acceleration for supported models. Installed only for ResoGlide.",
												"Desteklenen modeller için isteğe bağlı hızlandırma. Yalnızca ResoGlide için kurulur.",
											)}
			</div>
			{!status.trt_pending && !phase && (
				<div className="model-actions">
					<button type="button" disabled={busy} onClick={run}>
						{offer && !current
							? `${t("Install TensorRT", "TensorRT")} ${offer.version}${tr ? " kur" : ""} · ${mb(offer.bytes)} MB`
							: t("Check TensorRT versions", "TensorRT sürümlerini kontrol et")}
					</button>
				</div>
			)}
			{phase === "install" && (
				<div className="gpu-transfer">
					<progress
						aria-label="TensorRT"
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
						disabled={!progress || stopping}
						onClick={() => {
							setStopping(true);
							void invoke("cancel_gpu_install").catch(() => setStopping(false));
						}}
					>
						{t("Cancel", "İptal et")}
					</button>
				</div>
			)}
			{error && (
				<p role={error === "cancelled" ? "status" : "alert"}>
					{gpuError(error, tr)}
				</p>
			)}
		</>
	);
}

export function GpuRuntime({
	onboarding = false,
	tr,
	status,
	busy,
	setBusy,
	update,
}: RuntimeProps & { onboarding?: boolean }) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const win = status.windows;
	const [action, setAction] = useState<GpuKind>();
	const [progress, setProgress] = useState<GpuProgress>();
	const [stopping, setStopping] = useState(false);
	const [error, setError] = useState("");
	const [plan, setPlan] = useState<GpuDownloads>();
	const [online, setOnline] = useState(false);
	const [scanError, setScanError] = useState("");
	const scan = status.selected !== "cuda" || Boolean(status.issue);
	useEffect(() => {
		if (!scan || plan || scanError) return;
		let live = true;
		invoke<GpuDownloads>("gpu_requirements", { online })
			.then((result) => {
				if (live) setPlan(result);
			})
			.catch((e) => {
				if (live) setScanError(String(e));
			});
		return () => {
			live = false;
		};
	}, [scan, plan, scanError, online]);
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
	const lookup = needsNvidia && win && !online;
	const bytes = plan ? setupBytes(plan) : 0;
	const label =
		needsNvidia && win
			? t("Install missing components", "Eksikleri kur")
			: t("Download ONNX Runtime", "ONNX Runtime’ı indir");
	const external = progress?.phase === "install";
	function recheck(lookupOnly = false) {
		setOnline(lookupOnly);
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
					tensor: null,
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
			{canSetupTensorRT(status) && (
				<TensorRtSetup
					tr={tr}
					status={status}
					busy={busy}
					setBusy={setBusy}
					update={update}
				/>
			)}
			{scan && (
				<>
					{checking && (
						<p role="status">
							{online
								? t(
										"Checking NVIDIA versions…",
										"NVIDIA sürümleri kontrol ediliyor…",
									)
								: t(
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
							{needsNvidia && !lookup && !downloading && (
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
						onClick={() =>
							scanError
								? recheck(online)
								: lookup
									? recheck(true)
									: apply("cuda")
						}
					>
						{scanError
							? t("Recheck", "Tekrar kontrol et")
							: lookup
								? t(
										"Check latest NVIDIA versions",
										"Güncel NVIDIA sürümlerini kontrol et",
									)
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
								? setupComponents(plan)[progress.part]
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
