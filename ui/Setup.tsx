import { invoke } from "@tauri-apps/api/core";
import { useEffect, useRef, useState } from "react";
import { SlidersHorizontal, ExternalLink } from "lucide-react";
import type { Model } from "./Models";
import type { HardwareStatus } from "./queue";
import { GpuRuntime } from "./GpuRuntime";
import { availability, toolError, type GpuStatus } from "./setupState";
import "./setup.css";

type Report = {
	gpu?: GpuStatus | null;
	host_runtime: boolean;
	platform: string;
	manual: boolean;
	selectable: boolean;
	video: string;
	issue: string | null;
};
export function Setup({
	tr,
	gpuOnly,
	onGpuChange,
	toggle,
	models,
	hardware,
	refresh,
	manage,
	close,
}: {
	tr: boolean;
	gpuOnly: boolean;
	onGpuChange: (gpu: GpuStatus) => void;
	toggle: () => void;
	models: Model[];
	hardware?: HardwareStatus;
	refresh: () => Promise<void>;
	manage: () => void;
	close: () => void;
}) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const dialog = useRef<HTMLDialogElement>(null);
	const [report, setReport] = useState<Report>();
	const [busy, setBusy] = useState(true);
	const [gpuBusy, setGpuBusy] = useState(false);
	const [failed, setFailed] = useState(false);
	const [runtimeError, setRuntimeError] = useState(false);
	const [guide, setGuide] = useState(false);
	useEffect(() => {
		const el = dialog.current;
		el?.showModal();
		if (gpuOnly) return () => el?.close();
		invoke<Report>("dependencies", { action: "check" })
			.then(setReport)
			.catch(() => setFailed(true))
			.finally(() => setBusy(false));
		return () => el?.close();
	}, [gpuOnly]);
	async function check(action: string) {
		setBusy(true);
		setRuntimeError(false);
		setFailed(false);
		setGuide(false);
		try {
			if (action === "runtime") {
				setReport(await invoke<Report>("dependencies", { action }));
				await refresh();
				return;
			}
			const [next] = await Promise.all([
				invoke<Report>("dependencies", { action }),
				refresh(),
			]);
			setReport(next);
		} catch {
			if (action === "runtime") {
				setRuntimeError(true);
				return;
			}
			setFailed(true);
			setReport(undefined);
		} finally {
			setBusy(false);
		}
	}
	const ready = t("Ready", "Hazır");
	const checking = t("Checking…", "Kontrol ediliyor…");
	const selected = models.find((m) => m.selected);
	const state = availability(
		!!hardware?.runtime_ready,
		selected?.status === "ready",
		report?.video ?? "",
		models.some((m) => m.kind === "video" && m.status === "ready"),
		models.some((m) => m.id === "rife" && m.status === "ready"),
	);
	const mac = report?.platform === "macos";
	const win = report?.platform === "windows";
	const general = (
		<>
			<div className="library-title">
				<SlidersHorizontal aria-hidden />
				<h2 id="setup-title">{t("ResoGlide setup", "ResoGlide kurulumu")}</h2>
				<button
					type="button"
					className="push"
					onClick={toggle}
					aria-label={tr ? "English" : "Türkçe"}
				>
					{tr ? "EN" : "TR"}
				</button>
			</div>
			<div className="library-list">
				<section>
					<div className="update-line">
						<h3>{t("Images & animation", "Görsel ve animasyon")}</h3>
						<strong>
							{state.images ? ready : t("Setup needed", "Kurulum gerekli")}
						</strong>
					</div>
					<p>
						{t(
							"AI enhancement needs ONNX Runtime and one verified model.",
							"Yapay zekâ ile iyileştirme için ONNX Runtime ve doğrulanmış bir model gerekir.",
						)}
					</p>
					<p>
						ONNX Runtime ·{" "}
						{hardware?.runtime_ready
							? ready
							: report?.host_runtime
								? "1.23.2"
								: hardware
									? t(
											"Unavailable. Repair the installation.",
											"Kullanılamıyor. Kurulumu onar.",
										)
									: checking}
					</p>
					{report?.host_runtime && !hardware?.runtime_ready && (
						<>
							<p>
								{t(
									"Extract the official archive and choose the library in lib.",
									"Resmî arşivi aç ve lib klasöründeki kitaplığı seç.",
								)}{" "}
								{mac
									? "osx-arm64 · libonnxruntime.1.23.2.dylib"
									: win
										? "win-x64 · onnxruntime.dll"
										: "linux-x64 · libonnxruntime.so.1.23.2"}
							</p>
							<div className="model-actions">
								<button
									type="button"
									disabled={busy || gpuBusy}
									onClick={() => check("runtime")}
								>
									{t("Choose library", "Kitaplık seç")}
								</button>
								<button
									type="button"
									onClick={() =>
										invoke("installation_guide", { runtime: true }).catch(() =>
											setRuntimeError(true),
										)
									}
								>
									Microsoft · GitHub <ExternalLink aria-hidden />
								</button>
							</div>
							{runtimeError && (
								<p role="alert">
									{t(
										"Check the official 1.23.2 file and app data permissions.",
										"Resmî 1.23.2 dosyasını ve uygulama verisi izinlerini kontrol et.",
									)}
								</p>
							)}
						</>
					)}
					<p>
						{models.filter((m) => m.status === "ready").length} /{" "}
						{models.length} {t("models installed", "model yüklü")} ·{" "}
						{selected?.status === "ready"
							? selected.name
							: t("Select or import a model", "Model seç veya içe aktar")}
					</p>
					<button type="button" disabled={gpuBusy} onClick={manage}>
						{t("Manage models", "Modelleri yönet")}
					</button>
				</section>
				{report?.gpu && (
					<GpuRuntime
						status={report.gpu}
						onboarding
						tr={tr}
						busy={busy || gpuBusy}
						setBusy={setGpuBusy}
						update={(gpu) => {
							setReport({ ...report, gpu });
							onGpuChange(gpu);
						}}
					/>
				)}
				<section>
					<div className="update-line">
						<h3>{t("Video · Optional", "Video · İsteğe bağlı")}</h3>
						<strong role="status">
							{busy
								? checking
								: state.motion || state.aiVideo
									? ready
									: t("Unavailable", "Kullanılamıyor")}
						</strong>
					</div>
					<p>
						{t(
							"FFprobe reads clips. FFmpeg decodes and exports video.",
							"FFprobe klip bilgilerini okur. FFmpeg videoyu çözer ve dışa aktarır.",
						)}
					</p>
					{!busy && report && (
						<p>
							{state.tools ? (
								<>
									{report.manual
										? t("Selected", "Seçilen")
										: t("Detected", "Algılandı")}{" "}
									· FFmpeg + ffprobe {report.video}
									<br />
									{t("Video upscaling", "Video büyütme")} ·{" "}
									{state.aiVideo ? ready : t("Unavailable", "Kullanılamıyor")}
									<br />
									RIFE ·{" "}
									{state.motion ? ready : t("Unavailable", "Kullanılamıyor")}
								</>
							) : (
								toolError(report.video, tr)
							)}
						</p>
					)}
					{report?.selectable && (
						<details open={!state.tools}>
							<summary>
								{state.tools
									? t("Change video tools", "Video araçlarını değiştir")
									: t("Install FFmpeg 6+", "FFmpeg 6+ kurulumu")}
							</summary>
							<p>
								{mac
									? t(
											"On supported Apple Silicon systems with Homebrew, run brew install ffmpeg. Then recheck.",
											"Homebrew destekli Apple Silicon sistemlerde brew install ffmpeg komutunu çalıştır. Ardından tekrar kontrol et.",
										)
									: win
										? t(
												"Download a versioned win64 ZIP. Extract it to a permanent folder and select bin/ffmpeg.exe.",
												"Sürüm numaralı win64 ZIP paketini indir. Kalıcı bir klasöre çıkar ve bin/ffmpeg.exe dosyasını seç.",
											)
										: t(
												"Use your distribution’s ffmpeg package or extract a versioned linux64 archive and select bin/ffmpeg.",
												"Dağıtımının ffmpeg paketini kur veya sürüm numaralı linux64 arşivini çıkar ve bin/ffmpeg dosyasını seç.",
											)}
							</p>
							<button
								type="button"
								onClick={() =>
									invoke("installation_guide").catch(() => setGuide(true))
								}
							>
								{mac ? "Homebrew" : t("Download FFmpeg", "FFmpeg indir")}{" "}
								<ExternalLink aria-hidden />
							</button>
							{guide && (
								<p role="alert">
									{mac
										? "https://formulae.brew.sh/formula/ffmpeg"
										: "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases"}
								</p>
							)}
							<p>
								{t(
									"Only choose trusted files. ResoGlide runs FFmpeg and the matching ffprobe beside it.",
									"Yalnızca güvendiğin dosyaları seç. ResoGlide FFmpeg’i ve yanındaki aynı sürüm ffprobe’u çalıştırır.",
								)}
							</p>
							<div className="model-actions">
								<button
									type="button"
									disabled={busy || gpuBusy}
									onClick={() => check("choose")}
								>
									{t("Choose FFmpeg", "FFmpeg seç")}
								</button>
								{report.manual && (
									<button
										type="button"
										disabled={busy || gpuBusy}
										onClick={() => check("reset")}
									>
										{t("Use system tools", "Sistem araçlarına dön")}
									</button>
								)}
							</div>
						</details>
					)}{" "}
					{report?.issue && <p role="alert">{toolError(report.issue, tr)}</p>}
					{failed && (
						<p role="alert">
							{t("Check failed. Try again.", "Kontrol başarısız. Tekrar dene.")}
						</p>
					)}
				</section>
			</div>
			<div className="model-credit model-actions">
				<button
					type="button"
					disabled={busy || gpuBusy}
					onClick={() => check("check")}
				>
					{t("Recheck", "Tekrar kontrol et")}
				</button>
				<button
					type="button"
					className="push"
					disabled={gpuBusy}
					onClick={close}
				>
					{busy || state.motion || state.aiVideo
						? t("Continue", "Devam et")
						: t("Skip video", "Videoyu atla")}
				</button>
			</div>
		</>
	);
	return (
		<dialog
			ref={dialog}
			className="library setup"
			aria-labelledby="setup-title"
			lang={tr ? "tr" : "en"}
			onCancel={(e) => {
				e.preventDefault();
				if (!gpuBusy) close();
			}}
		>
			{gpuOnly && hardware?.gpu ? (
				<>
					<div className="library-title">
						<h2 id="setup-title">{t("GPU settings", "GPU ayarları")}</h2>
					</div>
					<div className="library-list">
						<GpuRuntime
							status={hardware.gpu}
							tr={tr}
							busy={gpuBusy}
							setBusy={setGpuBusy}
							update={onGpuChange}
						/>
					</div>
					<div className="model-credit model-actions">
						<button
							type="button"
							className="push"
							disabled={gpuBusy}
							onClick={close}
						>
							{t("Close", "Kapat")}
						</button>
					</div>
				</>
			) : (
				general
			)}
		</dialog>
	);
}
