import { Setup } from "./Setup";
import { firstLaunch, complete } from "./setupState";
import { GpuChoice } from "./GpuRuntime";
import { Updates } from "./Updates";
import { VideoOptions } from "./Video";
import {
	initialVideo,
	frameProgress,
	type Codecs,
	type Clip,
	type Job,
	compatible,
	videoModelsReady,
	videoModes,
	type VideoModel,
	stage,
	clock,
} from "./videoPlan";
import { convertFileSrc } from "@tauri-apps/api/core";
import { Resolution, EncodingOptions } from "./Output";
import { Advanced } from "./Advanced";
import { resourceError } from "./resources";
import { History } from "./History";
import {
	MediaControls,
	controlStatus,
	type Control,
	type ControlState,
} from "./MediaControls";
import { Batch } from "./Batch";
import {
	defaults,
	newer,
	blocksUpdate,
	processorHint,
	processorLabel,
	type HardwareStatus,
	type Processor,
	type Queue,
} from "./queue";
import { Models, type Model } from "./Models";
import icon from "../assets/brand/resoglide-app-icon.svg?no-inline";
import { useState, useEffect, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
	History as Clock,
	FolderOpen,
	ListOrdered,
	PanelsTopLeft,
	SlidersHorizontal,
	ArrowRight,
	Download,
	Cpu,
	Languages,
	ScanLine,
	ShieldCheck,
	ChevronUp,
	ChevronRight,
	Square,
	ImagePlus,
	Layers,
	Check,
} from "lucide-react";
import { Viewer } from "./Viewer";
import { Scene } from "./Scene";
import type { Track } from "./Playback";
import {
	nativeSize,
	eta,
	explainDiagnosticNote,
	parseProviderEvidence,
	providerName,
	output,
} from "./math";
type Info = Track & {
	video?: Clip;
	name: string;
	w: number;
	h: number;
	alpha: boolean;
};
type Phase =
	| "batch"
	| "idle"
	| "opening"
	| "processing"
	| "saving"
	| "cancelling"
	| "preview";
async function preview(after: boolean) {
	const data = await invoke<ArrayBuffer>("preview", { after });
	return URL.createObjectURL(new Blob([data], { type: "image/png" }));
}
export default function App() {
	const [tr, setTr] = useState(navigator.language.startsWith("tr"));
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const [theme, setTheme] = useState(() => {
		try {
			const saved = localStorage.getItem("resoglide.theme");
			if (saved === "1" || saved === "2") return Number(saved);
		} catch {}
		return 0;
	});
	useEffect(() => {
		try {
			localStorage.setItem("resoglide.theme", String(theme));
		} catch {}
		document.documentElement.style.colorScheme = [
			"light dark",
			"light",
			"dark",
		][theme];
		void invoke("native_theme", { theme }).catch(console.error);
	}, [theme]);
	const [info, setInfo] = useState<Info>();
	const video = info?.video;
	const [discard, setDiscard] = useState("");
	const [jobs, setJobs] = useState<Job[]>([]);
	const [plan, setPlan] = useState(initialVideo);
	const [result, setResult] = useState<{
		w: number;
		h: number;
		codecs: Codecs;
	}>();
	const [tile, setTile] = useState<ReturnType<typeof frameProgress>>();
	const [step, setStep] = useState("Inspecting");
	const [elapsed, setElapsed] = useState(0);
	const [before, setBefore] = useState("");
	const [after, setAfter] = useState("");
	const [hover, setHover] = useState(false);
	const [phase, setPhase] = useState<Phase>("idle");
	const [progress, setProgress] = useState<[number, number, string]>([
		0,
		0,
		"",
	]);
	const [denoise, setDenoise] = useState(0);
	const [axes, setAxes] = useState(nativeSize);
	const [encodingOptions, setEncodingOptions] = useState(defaults);
	const [compact, setCompact] = useState(true);
	const [remaining, setRemaining] = useState(0);
	const started = useRef(0);
	const pausedAt = useRef<number | null>(null);
	const [control, setControl] = useState<Control>();
	const [deferred, setDeferred] = useState(false);
	const paused = control?.state === "paused";
	const status =
		control?.state === "saving" && tile && tile.tiles < tile.tileCount
			? t("Finishing the current frame…", "Geçerli kare tamamlanıyor…")
			: controlStatus(control, t);
	const [encoding, setEncoding] = useState(false);
	const [photoScale, setPhotoScale] = useState(2);
	const [videoScale, setVideoScale] = useState(2);
	const [scale, setScale] = video
		? ([videoScale, setVideoScale] as const)
		: ([photoScale, setPhotoScale] as const);
	const [models, setModels] = useState<Model[]>([]);
	const [batch, setBatch] = useState(false);
	const [queue, setQueue] = useState<Queue>({
		version: 0,
		problem: "queue_loading:",
		recovered: false,
		unsaved: false,
		running: false,
		jobs: [],
		destination: null,
		shared: {
			...defaults,
			...nativeSize,
			model: "anime",
			auto: true,
			processor: "auto",
			scale: 2,
			compact: true,
			denoise: 0,
			format: "auto",
		},
	});
	function update(q: Queue) {
		setQueue((old) => newer(old, q));
	}
	const [history, setHistory] = useState(false);
	const [warning, setWarning] = useState(false);
	const [setup, setSetup] = useState<"general" | "gpu" | null>(() =>
		firstLaunch() ? "general" : null,
	);
	const [managing, setManaging] = useState(false);
	const current = models.find((m) => m.selected);
	const [videoModel, setVideoModel] = useState<VideoModel>(videoModes[0].id);
	const upscaler = models.find((m) => m.id === videoModel);
	const activeModel = video ? upscaler : current;
	const rifeReady = models.some((m) => m.id === "rife" && m.status === "ready");
	const [processor, setProcessor] = useState<Processor>("auto");
	const [hardware, setHardware] = useState<HardwareStatus>();
	const gpu = hardware?.available_providers.includes("DirectML")
		? "DirectML"
		: hardware?.gpu;
	const [format, setFormat] = useState("png");
	const [saved, setSaved] = useState("");
	const [error, setError] = useState("");
	const [panel, setPanel] = useState(false);
	const drawer = useRef<HTMLButtonElement>(null);
	const firstOption = useRef<HTMLButtonElement>(null);
	useEffect(() => {
		if (panel) {
			if (video)
				document.querySelector<HTMLElement>("aside fieldset select")?.focus();
			else firstOption.current?.focus();
		}
	}, [panel, video]);
	const [details, setDetails] = useState(false);
	const loading = queue.problem === "queue_loading:";
	const busy = loading || phase !== "idle";
	const animated = Boolean(info?.delays.length);
	const { width, height, valid } = output(
		info?.w ?? 0,
		info?.h ?? 0,
		scale,
		axes,
		info?.delays.length,
	);
	const [done, total, reportedProvider] = progress;
	const provider = error || phase === "opening" ? "" : reportedProvider;
	const running = useRef(false);
	useEffect(() => {
		document.documentElement.lang = tr ? "tr" : "en";
	}, [tr]);
	useEffect(() => () => URL.revokeObjectURL(before), [before]);
	useEffect(() => () => URL.revokeObjectURL(after), [after]);
	function clear() {
		setDeferred(false);
		setAfter("");
		setResult(undefined);
		setSaved("");
		setError("");
		setProgress([0, 0, ""]);
	}
	async function perform(next: Phase, run: () => Promise<void>) {
		if (running.current) return;
		running.current = true;
		setDeferred(false);
		started.current = performance.now();
		setRemaining(0);
		if (next !== "opening") setEncoding(false);
		setPhase(next);
		setError("");
		try {
			await run();
		} catch (e) {
			if (next === "processing" && video) setProgress([0, 0, ""]);
			setError(
				String(e) === "Cancelled" ? t("Cancelled", "İptal edildi") : String(e),
			);
			setDetails(true);
		} finally {
			running.current = false;
			pausedAt.current = null;
			setControl(undefined);
			setTile(undefined);
			setPhase("idle");
		}
	}
	function syncModels(items: Model[]) {
		const next = items.find((m) => m.selected);
		if (next?.id !== current?.id) {
			if (!video) clear();
			if (next) setPhotoScale(next.id === "anime" ? 2 : next.scale);
		}
		setModels(items);
	}
	useEffect(() => {
		invoke<Queue>("queue_state")
			.then((q) => {
				setQueue((old) => (old.version ? newer(old, q) : q));
				if (q.recovered || q.problem) setBatch(true);
			})
			.catch(() => {
				setQueue((old) => ({ ...old, problem: "queue_io:" }));
				setBatch(true);
			});
		invoke<Model[]>("models")
			.then((items) => {
				setModels(items);
				if (items.some((m) => m.selected && m.id === "x4plus"))
					setPhotoScale(4);
			})
			.catch((e) => {
				setError(String(e));
				setDetails(true);
			});
		invoke<HardwareStatus>("hardware_status")
			.then(setHardware)
			.catch(() => {});
	}, []);
	function open(dropId?: number) {
		if (
			loading ||
			(batch && queue.problem) ||
			history ||
			setup ||
			managing ||
			document.querySelector("dialog[open]") ||
			running.current
		) {
			setHover(false);
			return;
		}
		setHover(false);
		void perform("opening", async () => {
			const file = await invoke<Info | Queue | null>("open_image", {
				dropId,
				batch,
				initial: queue.version
					? queue.shared
					: {
							model: current?.id ?? "anime",
							...encodingOptions,
							...(!video && valid ? axes : nativeSize),
							scale: photoScale,
							auto: processor !== "cpu",
							processor,
							format: "auto",
							denoise,
							compact,
						},
			});
			if (!file) return;
			if ("jobs" in file) {
				update(file);
				setPanel(false);
				setBatch(true);
				return;
			}
			clear();
			setInfo(undefined);
			setBefore("");
			setPanel(false);
			setAxes(nativeSize);
			setFormat(file.gif ? "gif" : file.delays.length ? "webp" : "png");
			setJobs([]);
			setDiscard("");
			if (file.video) {
				setPlan(initialVideo);
				setFormat(file.video.formats[0]?.ext ?? "");
				setBefore(`${convertFileSrc("before", "clip")}?${Date.now()}`);
				setInfo(file);
				setJobs(await invoke<Job[]>("video_jobs"));
				return;
			}
			setBefore(await preview(false));
			setInfo(file);
		});
	}
	const openRef = useRef(open);
	openRef.current = open;
	useEffect(() => {
		const events = [
			listen<[number, ControlState | "ended"]>(
				"media-control",
				({ payload: [id, state] }) => {
					if (!running.current) return;
					if (state === "paused") pausedAt.current = performance.now();
					else if (pausedAt.current !== null) {
						started.current += performance.now() - pausedAt.current;
						pausedAt.current = null;
					}
					setControl(state === "ended" ? undefined : { id, state });
				},
			),
			listen<
				[string, number, number | null, number | null, string, number, number]
			>(
				"video-progress",
				({ payload: [s, n, m, eta, p, tiles, tileCount] }) => {
					setStep(s);
					setTile(frameProgress(s, n, m, tiles, tileCount));
					setRemaining(eta && n >= 3 ? Math.ceil(eta) : 0);
					setProgress([n, m ?? 0, p === "deterministic" ? "" : p]);
				},
			),
			listen("history-warning", () => setWarning(true)),
			listen<[number, number, string]>("tiles", (e) => {
				const [n, total] = e.payload;
				if (n <= 1) started.current = performance.now();
				setRemaining(
					eta(n - 1, total - 1, performance.now() - started.current),
				);
				setProgress(e.payload);
			}),
			listen<[number, number]>("encoding", (e) => {
				const [n, total] = e.payload;
				if (n === 1) started.current = performance.now();
				setEncoding(true);
				setRemaining(
					eta(n - 1, total - 1, performance.now() - started.current),
				);
				setProgress(([, , p]) => [n, total, p]);
			}),
			listen<boolean>("hover", (e) => setHover(e.payload)),
			listen<number>("image-drop", (e) => openRef.current(e.payload)),
		];
		function keys(e: KeyboardEvent) {
			if ((e.ctrlKey || e.metaKey) && e.key === "o") {
				e.preventDefault();
				openRef.current();
			}
			if (
				e.key === "Escape" &&
				!document.querySelector("dialog[open]") &&
				drawer.current?.offsetWidth
			) {
				setPanel(false);
				drawer.current.focus();
			}
		}
		window.addEventListener("keydown", keys);
		return () => {
			window.removeEventListener("keydown", keys);
			for (const event of events) void event.then((stop) => stop());
		};
	}, []);
	const targetW = video && !plan.spatial ? info.w : width;
	const targetH = video && !plan.spatial ? info.h : height;
	const ready =
		video &&
		compatible(video, plan, format, targetW, targetH) &&
		videoModelsReady(plan, upscaler?.status === "ready", rifeReady) &&
		(!plan.spatial ||
			(valid &&
				Math.max(info.w, info.h) * scale <= 7680 &&
				(axes.width == null ||
					axes.height == null ||
					Math.round((width * info.h) / info.w) === height ||
					Math.round((height * info.w) / info.h) === width)));
	useEffect(() => {
		if (!video || phase !== "processing" || paused) return;
		const timer = setInterval(
			() => setElapsed((performance.now() - started.current) / 1000),
			500,
		);
		return () => clearInterval(timer);
	}, [video, phase, paused]);
	function runVideo(resume?: string) {
		void perform("processing", async () => {
			clear();
			setDetails(false);
			setPanel(false);
			setElapsed(0);
			setStep("Inspecting");
			try {
				const out = await invoke<
					| {
							provider: string;
							codecs: Codecs;
							path: string;
							w: number;
							h: number;
					  }
					| { checkpoint: true }
					| null
				>("process_video", {
					settings: {
						...axes,
						...encodingOptions,
						scale,
						auto: processor !== "cpu",
						processor,
						format,
						compact,
						denoise: 0,
						model: plan.spatial ? videoModel : "rife",
					},
					plan: { ...plan, resume },
				});
				if (out && "checkpoint" in out) {
					setDeferred(true);
					setProgress([0, 0, ""]);
					setPanel(true);
				} else if (out) {
					setSaved(out.path);
					setResult(out);
					setAfter(`${convertFileSrc("after", "clip")}?${Date.now()}`);
					setProgress([0, 0, out.provider]);
				}
			} finally {
				setJobs(await invoke<Job[]>("video_jobs"));
			}
		});
	}
	function enhance() {
		void perform("processing", async () => {
			clear();
			setDetails(true);
			setPanel(false);
			const p = await invoke<string>("enhance", {
				settings: {
					...axes,
					...encodingOptions,
					scale,
					auto: processor !== "cpu",
					processor,
					format,
					compact,
					denoise,
					model: current?.id,
				},
			});
			setProgress(([n, m]) => [n, m, p]);
			setPhase("preview");
			setAfter(await preview(true));
		});
	}
	function save() {
		void perform("saving", async () => {
			setPanel(false);
			setSaved("");
			setProgress(([, , p]) => [0, 0, p]);
			const path = await invoke<string | null>("export_image", {
				...encodingOptions,
				format,
				compact,
			});
			if (path) {
				setSaved(path);
				setDetails(true);
			}
		});
	}
	const canDefer =
		!!video &&
		phase === "processing" &&
		step !== "Finalizing" &&
		step !== "Completed";
	const controls =
		control &&
		phase !== "cancelling" &&
		(!video || phase !== "processing" || canDefer) ? (
			<MediaControls
				control={control}
				video={canDefer}
				t={t}
				onError={(message) => {
					setError(message);
					setDetails(true);
				}}
			/>
		) : null;
	const state = {
		batch: "",
		opening: t("Reading media", "Dosya okunuyor"),
		processing: video
			? `${stage(step, tr)} · ${clock(elapsed)}`
			: total
				? t("Enhancing", "İyileştiriliyor")
				: t("Preparing model and image", "Model ve görsel hazırlanıyor"),
		preview: t("Preparing preview", "Önizleme hazırlanıyor"),
		saving: t("Exporting", "Dışa aktarılıyor"),
		cancelling: t("Cancelling", "İptal ediliyor"),
		idle: error
			? t("Stopped", "Durdu")
			: deferred
				? t("Checkpoint saved", "Kontrol noktası kaydedildi")
				: saved
					? t("Export verified", "Kayıt doğrulandı")
					: after
						? t("Ready to export", "Kayda hazır")
						: t("Ready", "Hazır"),
	}[phase];
	const action =
		phase === "processing" ||
		phase === "opening" ||
		phase === "saving" ||
		phase === "cancelling" ? (
			<div className={controls ? "job-controls" : undefined}>
				{controls}
				<button
					type="button"
					className={controls ? "stop-job" : "action"}
					disabled={phase === "cancelling" || control?.state === "saving"}
					onClick={() => {
						setPhase("cancelling");
						void invoke("cancel").catch((e) => setError(String(e)));
					}}
				>
					<Square />
					{t("Cancel", "İptal")}
				</button>
			</div>
		) : (
			<button
				type="button"
				className="action"
				disabled={
					!info ||
					busy ||
					(video ? !ready : !valid || (!after && current?.status !== "ready"))
				}
				onClick={video ? () => runVideo() : after ? save : enhance}
			>
				{video ? (
					<>
						<Download />
						{t("Process & export", "İşle ve kaydet")}
					</>
				) : after ? (
					<>
						<Download />
						{t("Export", "Dışa aktar")}
					</>
				) : (
					<>
						<ScanLine />
						{t("Enhance", "İyileştir")}
					</>
				)}
			</button>
		);
	const settings = t("Enhancement", "İyileştirme");
	function openSetup(section: "general" | "gpu") {
		setSetup(section);
		if (section === "gpu") return;
		invoke<Model[]>("models")
			.then(syncModels)
			.catch(() => setModels([]));
		invoke<HardwareStatus>("hardware_status")
			.then(setHardware)
			.catch(() => setHardware(undefined));
	}
	const used = providerName(provider, tr);
	return (
		<main data-theme={["system", "light", "dark"][theme]}>
			<header>
				<img src={icon} alt="" />
				<strong>ResoGlide</strong>
				<span className="crumb">
					{batch ? t("Batch", "Toplu işlem") : t("Workspace", "Çalışma alanı")}
				</span>
				<button
					className="push switch-view"
					type="button"
					disabled={busy}
					onClick={() => {
						if (!batch && !queue.version)
							setQueue((q) => ({
								...q,
								shared: {
									...q.shared,
									model: current?.id ?? "anime",
									...encodingOptions,
									...(!video && valid ? axes : nativeSize),
									scale: photoScale,
									auto: processor !== "cpu",
									processor,
									denoise,
									compact,
								},
							}));
						setBatch(!batch);
						setPanel(false);
						setError("");
					}}
				>
					{batch ? <PanelsTopLeft /> : <ListOrdered />}
					{batch ? t("Workspace", "Tekli") : t("Batch", "Toplu")}
					{!batch && queue.jobs.length > 0 && ` · ${queue.jobs.length}`}
				</button>
				<button
					type="button"
					disabled={busy}
					title={
						warning
							? t("History could not be saved", "Geçmiş kaydedilemedi")
							: t("History", "Geçmiş")
					}
					aria-label={
						warning
							? t("History could not be saved", "Geçmiş kaydedilemedi")
							: t("History", "Geçmiş")
					}
					onClick={() => {
						setHistory(true);
						setPanel(false);
						setWarning(false);
					}}
				>
					<Clock />
					{warning && "!"}
				</button>
				<button
					type="button"
					onClick={() => open()}
					disabled={busy || (batch && !!queue.problem)}
				>
					<FolderOpen />
					{batch ? t("Add", "Ekle") : t("Open", "Aç")}
				</button>
				<button
					type="button"
					title="Türkçe / English"
					onClick={() => setTr(!tr)}
				>
					<Languages />
					{tr ? "TR" : "EN"}
				</button>
				<Updates
					theme={theme}
					setTheme={setTheme}
					setup={openSetup}
					gpu={gpu}
					tr={tr}
					busy={busy || managing || history || !!setup || queue.running}
					queued={blocksUpdate(queue)}
				/>
			</header>
			{history && (
				<History
					tr={tr}
					t={t}
					models={models}
					close={() => setHistory(false)}
					restore={(q) => {
						update(q);
						setBatch(true);
						setHistory(false);
						setError("");
					}}
				/>
			)}
			{batch ? (
				<Batch
					q={queue}
					controls={controls}
					status={status}
					models={models}
					hardware={hardware}
					t={t}
					tr={tr}
					update={update}
					hover={hover}
					error={error}
					setError={setError}
					busy={busy}
					opening={phase === "opening"}
					add={() => open()}
					manage={() => setManaging(true)}
					work={(fn) => perform("batch", fn)}
				/>
			) : (
				<>
					<section className={`canvas ${hover ? "hover" : ""}`}>
						{info ? (
							<>
								<div className="file">
									<span>{info.name}</span>
									{info.w} × {info.h}
								</div>
								<Viewer
									key={before + after}
									track={info}
									video={!!video}
									busy={busy || managing || history || !!setup}
									t={t}
									before={before}
									after={after}
									w={result?.w ?? (after ? width : info.w)}
									h={result?.h ?? (after ? height : info.h)}
								/>
							</>
						) : (
							<div className="empty">
								<Scene />
								<h1>
									{loading
										? resourceError("queue_loading:", tr)
										: t("Drop an image or video", "Görsel veya video bırak")}
								</h1>
								<p>PNG · JPEG · BMP · GIF · WebP · MP4 · MOV · WebM · MKV</p>
								<button
									type="button"
									className="action"
									disabled={busy}
									onClick={() => open()}
								>
									<ImagePlus />
									{t("Choose file", "Dosya seç")}
								</button>
							</div>
						)}
					</section>
					<aside className={panel ? "shown" : ""}>
						<h2>
							<SlidersHorizontal />
							{settings}
						</h2>
						<fieldset key={deferred ? "deferred" : before} disabled={busy}>
							{video && (
								<>
									{jobs.map((j) => (
										<div key={j.id} className="recover">
											<b>
												{t("Checkpoint", "Kontrol noktası")} · {j.frames}{" "}
												{t("frames", "kare")}
											</b>
											<small>
												{j.resume && <>{j.model} · </>}
												{j.path}
											</small>
											{!j.resume && (
												<small>
													{t(
														"This job cannot resume. Start a new export.",
														"Bu iş sürdürülemiyor. Yeni bir dışa aktarım başlat.",
													)}
												</small>
											)}
											{j.resume && (
												<>
													<small>
														{t(
															"Choose the original save path to resume.",
															"Devam etmek için ilk kayıt yolunu seç.",
														)}
													</small>
													<button type="button" onClick={() => runVideo(j.id)}>
														{t("Resume", "Devam et")}
													</button>
												</>
											)}
											{discard === j.id ? (
												<>
													<small>
														{t(
															"Delete checkpoint files only?",
															"Yalnızca kontrol noktası dosyaları silinsin mi?",
														)}
													</small>
													<button type="button" onClick={() => setDiscard("")}>
														{t("Cancel", "İptal")}
													</button>
													<button
														type="button"
														onClick={() =>
															void perform("preview", async () => {
																setJobs(
																	await invoke<Job[]>("video_jobs", {
																		discard: j.id,
																	}),
																);
																setDiscard("");
															})
														}
													>
														{t("Delete", "Sil")}
													</button>
												</>
											) : (
												<button type="button" onClick={() => setDiscard(j.id)}>
													{t("Discard", "Vazgeç")}
												</button>
											)}
										</div>
									))}
									<VideoOptions
										v={video}
										t={t}
										p={plan}
										rifeReady={rifeReady}
										manageModels={() => setManaging(true)}
										change={(p) => {
											setPlan(p);
											clear();
										}}
									/>
								</>
							)}
							{(!video || plan.spatial) && (
								<>
									{video ? (
										<fieldset className="video-modes">
											<legend>{t("Upscaling mode", "Büyütme modu")}</legend>
											{videoModes.map((mode) => (
												<label
													className="video-mode"
													key={mode.id}
													htmlFor={mode.id}
												>
													<input
														type="radio"
														id={mode.id}
														name="video-model"
														value={mode.id}
														checked={videoModel === mode.id}
														onChange={() => {
															setVideoModel(mode.id);
															clear();
														}}
													/>
													<span className="video-mode-name">
														{t(mode.en, mode.tr)} <small>{mode.name}</small>
													</span>
												</label>
											))}
											<button
												className="model video-library"
												type="button"
												aria-haspopup="dialog"
												onClick={() => setManaging(true)}
											>
												<Layers />
												<span>
													{t("Manage models", "Modelleri yönet")}
													{upscaler?.status !== "ready" && (
														<small role="status">
															{upscaler?.status === "invalid"
																? t(
																		"Verification failed",
																		"Doğrulama başarısız",
																	)
																: t(
																		"Selected model not installed",
																		"Seçili model kurulu değil",
																	)}
														</small>
													)}
												</span>
												<ChevronRight className="push" />
											</button>
										</fieldset>
									) : (
										<button
											className="model"
											type="button"
											aria-haspopup="dialog"
											title={t("Manage models", "Modelleri yönet")}
											onClick={() => setManaging(true)}
										>
											<Layers />
											<span>
												<b>Real-ESRGAN</b>
												<small>
													{current?.name}{" "}
													{activeModel?.status !== "ready" &&
														t("· Manage models", "· Modelleri yönet")}
												</small>
											</span>
											<ChevronRight className="push" />
										</button>
									)}
									<div className="scale">
										<b>{t("Scale", "Ölçek")}</b>
										<div>
											{[2, 4].map((n) => (
												<button
													type="button"
													key={n}
													disabled={n > (activeModel?.scale ?? 4)}
													ref={scale === n ? firstOption : undefined}
													aria-pressed={scale === n}
													onClick={() => {
														if (n !== scale) {
															setScale(n);
															clear();
														}
													}}
												>
													{n}×
												</button>
											))}
										</div>
									</div>
									<small>
										{activeModel?.scale === 2
											? t("Native 2× only", "Yalnızca doğal 2×")
											: scale === 2
												? t(
														"4× AI, resized to 2×",
														"4× yapay zekâ, 2× boyutlandırma",
													)
												: t("Native 4× model", "Doğal 4× model")}
									</small>
									<label>
										{video
											? t("AI processor", "Yapay zekâ işlemcisi")
											: t("Processor", "İşlemci")}
										<select
											value={processor}
											onChange={(e) => {
												setProcessor(e.target.value as Processor);
												clear();
											}}
										>
											<option value="auto">{processorLabel("auto", tr)}</option>
											<option value="gpu">{processorLabel("gpu", tr)}</option>
											<option value="cpu">{processorLabel("cpu", tr)}</option>
										</select>
									</label>
									<small className="processor-hint">
										{processorHint(processor, tr)}
									</small>
									{gpu && (
										<GpuChoice
											tr={tr}
											status={gpu}
											disabled={queue.running}
											open={() => openSetup("gpu")}
										/>
									)}
									{hardware && hardware.detected_devices.length > 0 && (
										<small className="hardware-line">
											{t("Detected", "Algılanan")}:{" "}
											{hardware.detected_devices.join(", ")}
										</small>
									)}
									{processor === "gpu" &&
										hardware &&
										!hardware.accelerator_ready && (
											<small className="fallback-hint">
												{hardware.notes.length > 0
													? explainDiagnosticNote(hardware.notes[0], tr)
													: t(
															"No compatible GPU runtime ready; CPU will be used.",
															"Uyumlu GPU çalışma zamanı hazır değil; CPU kullanılacak.",
														)}
											</small>
										)}
									{!video && (
										<Advanced
											t={t}
											value={denoise}
											change={(level) => {
												setDenoise(level);
												clear();
											}}
										/>
									)}
									<hr />
									<h3>{t("Output", "Çıktı")}</h3>
									{info && (
										<Resolution
											t={t}
											source={info}
											value={axes}
											scale={scale}
											change={(next) => {
												setAxes(next);
												clear();
											}}
										/>
									)}
								</>
							)}
							{video ? (
								<>
									{!plan.spatial && (
										<>
											<hr />
											<h3>{t("Output", "Çıktı")}</h3>
										</>
									)}
									<label>
										{t("Format", "Biçim")}
										<select
											value={format}
											onChange={(e) => {
												setFormat(e.target.value);
												setPlan({ ...plan, copy: false });
												clear();
											}}
										>
											{video.formats.map((f) => (
												<option key={f.ext} value={f.ext}>
													{f.ext.toUpperCase()} ·{" "}
													{plan.software || !f.candidates.length
														? f.encoder
														: "H.264"}
												</option>
											))}
										</select>
									</label>
									<label>
										{t("Video codecs", "Video kodekleri")}
										<select
											value={plan.software ? "cpu" : "auto"}
											onChange={(e) => {
												setPlan({
													...plan,
													software: e.target.value === "cpu",
												});
												clear();
											}}
										>
											<option value="auto">{t("Automatic", "Otomatik")}</option>
											<option value="cpu">
												{t("CPU only", "Yalnızca CPU")}
											</option>
										</select>
									</label>
									{video.audio.length > 0 && (
										<label>
											{t("Audio", "Ses")}
											<select
												value={plan.copy ? "copy" : "auto"}
												onChange={(e) => {
													setPlan({ ...plan, copy: e.target.value === "copy" });
													clear();
												}}
											>
												<option value="auto">
													{t("Copy or convert", "Kopyala veya dönüştür")}
												</option>
												{video.formats.find((f) => f.ext === format)?.copy && (
													<option value="copy">
														{t("Copy only", "Yalnızca kopyala")}
													</option>
												)}
											</select>
										</label>
									)}
									{!ready && (
										<small role="alert">
											{!video.formats.length
												? t(
														"FFmpeg lacks a compatible encoder, audio or checkpoint codec.",
														"FFmpeg uyumlu kodlayıcı, ses veya kontrol noktası desteği sunmuyor.",
													)
												: t(
														"Keep the aspect ratio. Use even dimensions and up to 7680 px per side including scaling. Target FPS must exceed source, up to 120.",
														"Oranı koru ve çift boyutlar seç. Ölçekleme dahil her kenar en fazla 7680 piksel olmalı. Hedef FPS kaynaktan yüksek ve en fazla 120 olmalı.",
													)}
										</small>
									)}
								</>
							) : (
								<>
									<label>
										{t("Format", "Biçim")}
										<select
											value={format}
											onChange={(e) => {
												setFormat(e.target.value);
												setSaved("");
											}}
										>
											{animated ? (
												<option value="gif">GIF</option>
											) : (
												<option value="png">PNG</option>
											)}
											<option
												value="webp"
												disabled={animated && (info?.plays ?? 0) > 65535}
											>
												WebP
											</option>
											{!animated && (
												<option value="bmp" disabled={info?.alpha}>
													BMP
												</option>
											)}
											{!animated && (
												<option value="jpg" disabled={info?.alpha}>
													JPEG
												</option>
											)}
										</select>
									</label>
									<EncodingOptions
										t={t}
										format={format}
										value={encodingOptions}
										change={(patch) => {
											setEncodingOptions({ ...encodingOptions, ...patch });
											setSaved("");
										}}
									/>
									{info?.alpha && !animated && (
										<small>
											{t(
												"JPEG and BMP require an image without alpha.",
												"JPEG ve BMP için alfa kanalı olmayan görsel gerekir.",
											)}
										</small>
									)}
									{animated && (
										<>
											<label className="optimize">
												<input
													type="checkbox"
													checked={compact}
													onChange={(e) => {
														setCompact(e.target.checked);
														setSaved("");
													}}
												/>
												{format === "gif"
													? t(
															"Compact palette · 64 colors",
															"Küçük palet · 64 renk",
														)
													: t(
															"Encode changed areas only",
															"Yalnızca değişen alanları kodla",
														)}
											</label>
											<small>
												{info?.delays.length} {t("frames", "kare")} ·{" "}
												{info?.delays.reduce((a, b) => a + b, 0)} ms ·{" "}
												{info?.plays || "∞"}×
											</small>
										</>
									)}
								</>
							)}
							<div className="dimensions">
								{info ? (
									<>
										{info.w} × {info.h}
										<ArrowRight />
										{targetW} × {targetH}
									</>
								) : (
									t("No file selected", "Dosya seçilmedi")
								)}
							</div>
							{info && !video && !valid && (
								<p role="alert">
									{t(
										"Check both sizes. Use 1–16,383 px per side, up to 4×. Try 2× or crop the source.",
										"İki boyutu da kontrol et. Her kenar 1–16.383 piksel ve en fazla 4× olmalı. 2× seç veya görseli kırp.",
									)}
								</p>
							)}
							<small>
								{info?.alpha && format !== "gif"
									? t("Alpha preserved · ", "Saydamlık korunur · ")
									: ""}
								{t(
									"Choose location on export",
									"Kayıt konumunu dışa aktarırken seç",
								)}
							</small>
						</fieldset>
						<div className="bottom">{action}</div>
					</aside>
					<div className="mobile">
						<button
							type="button"
							ref={drawer}
							aria-expanded={panel}
							onClick={() => setPanel(!panel)}
						>
							<SlidersHorizontal />
							{video && !plan.spatial ? "FPS" : `${scale}×`} ·{" "}
							{format.toUpperCase()}
						</button>
						{action}
					</div>
					<footer>
						<button
							type="button"
							aria-expanded={details}
							onClick={() => setDetails(!details)}
						>
							<ChevronUp
								style={{ transform: details ? "rotate(180deg)" : "" }}
							/>
							<span role="status">
								{status && phase !== "cancelling" ? status : state}
							</span>
							{video && busy && total === 0 && done > 0 && (
								<span>
									{done} {t("frames", "kare")}
								</span>
							)}
							{total > 0 && phase !== "opening" && (
								<>
									{animated && !encoding && info && (
										<span>
											{t("Frame", "Kare")}{" "}
											{Math.ceil((done * info.delays.length) / total)}/
											{info.delays.length}
										</span>
									)}
									{video && t("Frames", "Kareler")} {done}/{total}
									{busy && remaining > 0 && (
										<span>
											≈ {remaining} {t("s left", "sn kaldı")}
										</span>
									)}
									<progress
										aria-label={
											video
												? t("Frames", "Kareler")
												: encoding
													? t("Export", "Kayıt")
													: t("Tiles processed", "İşlenen parçalar")
										}
										max={total}
										value={tile?.value ?? done}
									/>
								</>
							)}
							{tile && (
								<span className="frame-tiles">
									{t("Tile", "Parça")} {tile.tiles}/{tile.tileCount}
									<progress
										aria-label={t(
											"Tiles in current frame",
											"Geçerli karedeki parçalar",
										)}
										max={tile.tileCount}
										value={tile.tiles}
									/>
								</span>
							)}
							{!error && saved && <Check />}
							{provider && !details && (
								<span>
									<Cpu />
									{used}
								</span>
							)}
						</button>
						<span className="push">
							<ShieldCheck />
							{t("Local processing", "Yerel işlem")}
						</span>
						{details &&
							(() => {
								const evidence = parseProviderEvidence(provider, tr);
								return (
									<div className="detail">
										{error && <p role="alert">{resourceError(error, tr)}</p>}
										{provider && (
											<span>
												<Cpu />
												{t("AI processor · ", "Yapay zekâ işlemcisi · ")}
												{used}
											</span>
										)}
										{video && result && !error && (
											<dl className="diag-grid">
												<dt>{t("Decoder", "Çözücü")}</dt>
												<dd>
													{result.codecs.decoder.replace(
														"(fallback)",
														t("(fallback)", "(yedek)"),
													) || t("From checkpoints", "Kontrol noktalarından")}
												</dd>
												<dt>{t("Encoder", "Kodlayıcı")}</dt>
												<dd>
													{result.codecs.encoder ??
														t("Previously published", "Önceden kaydedildi")}
													{result.codecs.fallback &&
														t(" (fallback)", " (yedek)")}
												</dd>
											</dl>
										)}
										{evidence.fallback && (
											<p className="fallback-note" role="status">
												{evidence.fallback}
											</p>
										)}
										{(provider || hardware) && (
											<details className="tech-details">
												<summary>
													{t("Technical details", "Teknik ayrıntılar")}
												</summary>
												<dl className="diag-grid">
													<dt>{t("Detected", "Algılanan")}</dt>
													<dd>
														{hardware?.detected_devices.length
															? hardware.detected_devices.join(", ")
															: t("None detected", "Algılanmadı")}
													</dd>
													<dt>{t("Available", "Kullanılabilir")}</dt>
													<dd>
														{hardware?.runtime_ready
															? hardware.available_providers.join(", ")
															: t(
																	"Runtime not loaded",
																	"Çalışma zamanı yüklenmedi",
																)}
													</dd>
													<dt>{t("Initialized", "Başlatılan")}</dt>
													<dd>
														{evidence.initialized ||
															t("Not started", "Başlatılmadı")}
													</dd>
													<dt>{t("Actually used", "Kullanılan")}</dt>
													<dd>
														{provider
															? evidence.used
															: t(
																	"Confirmed after inference starts",
																	"İşlem başlayınca doğrulanır",
																)}
													</dd>
												</dl>
												{!provider && hardware && hardware.notes.length > 0 && (
													<div className="diag-notes">
														{hardware.notes.map((n) => (
															<div key={n}>{explainDiagnosticNote(n, tr)}</div>
														))}
													</div>
												)}
												{(provider || hardware?.diagnostics) && (
													<div className="diag-raw">
														{provider || hardware?.diagnostics}
													</div>
												)}
											</details>
										)}
										{!error && saved && <div>{saved}</div>}
										{!error &&
											!provider &&
											!saved &&
											!hardware &&
											t(
												"One file at a time · No uploads",
												"Tek seferde bir dosya · Yükleme yok",
											)}
									</div>
								);
							})()}
					</footer>
				</>
			)}
			{setup && (
				<Setup
					tr={tr}
					gpuOnly={setup === "gpu"}
					onGpuChange={(gpu) => setHardware((h) => h && { ...h, gpu })}
					toggle={() => setTr(!tr)}
					models={models}
					hardware={hardware}
					refresh={async () => {
						const [items, status] = await Promise.all([
							invoke<Model[]>("models"),
							invoke<HardwareStatus>("hardware_status"),
						]);
						syncModels(items);
						setHardware(status);
					}}
					manage={() => setManaging(true)}
					close={() => {
						if (setup === "general") complete();
						setSetup(null);
					}}
				/>
			)}
			{managing && (
				<Models
					items={
						video && !setup && !batch
							? models.filter((m) => m.kind !== "upscale")
							: models
					}
					sync={syncModels}
					close={() => setManaging(false)}
					t={t}
					tr={tr}
				/>
			)}
		</main>
	);
}
