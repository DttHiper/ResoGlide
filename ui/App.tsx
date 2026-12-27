import { Profiles } from "./Profiles";
import { profilePlan, type Profile } from "./profileStore";
import { SleepDialog, SleepOption } from "./Sleep";
import { LiveFrame } from "./LiveFrame";
import { Setup } from "./Setup";
import { firstLaunch, complete } from "./setupState";
import { GpuChoice } from "./GpuRuntime";
import { Updates } from "./Updates";
import {
	BudgetView,
	useBudget,
	SavedJobs,
	VideoQueue,
	type VideoEntry,
} from "./VideoJobs";
import { VideoOptions } from "./Video";
import {
	initialVideo,
	type Timeline,
	editIssue,
	edited,
	sampleStart,
	estimateLabel,
	frameProgress,
	type Codecs,
	type Clip,
	type Job,
	needsRife,
	validVideoOutput,
	validRate,
	type Plan,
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
	type Settings,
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
	X,
	Play,
	Columns2,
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
	| "measuring"
	| "saving"
	| "cancelling"
	| "preview";
async function preview(after: boolean) {
	const data = await invoke<ArrayBuffer>("preview", { after });
	return URL.createObjectURL(new Blob([data], { type: "image/png" }));
}
export default function App() {
	const [tr, setTr] = useState(() => {
		try {
			const locale = localStorage.getItem("resoglide.language");
			if (locale === "tr" || locale === "en") return locale === "tr";
		} catch {}
		return navigator.language.startsWith("tr");
	});
	function switchLanguage() {
		setTr(!tr);
		try {
			localStorage.setItem("resoglide.language", tr ? "en" : "tr");
		} catch {}
	}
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
	const [jobs, setJobs] = useState<Job[]>([]);
	const [videos, setVideos] = useState<VideoEntry[]>([]);
	const [serial, setSerial] = useState(false);
	const [plan, setPlan] = useState(initialVideo);
	const [estimate, setEstimate] = useState<{
		seconds: number;
		sampleFrames: number;
		provider: string;
	}>();
	const position = useRef(0);
	const [sample, setSample] = useState<{
		start: number;
		ids: VideoModel[];
		key: number;
	}>();
	function closeSample() {
		if (sample) {
			setSample(undefined);
			void invoke("close_preview").catch((e) => setError(String(e)));
		}
	}
	const [result, setResult] = useState<
		Timeline & {
			w: number;
			h: number;
			codecs: Codecs;
		}
	>();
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
	const [jobView, setJobView] = useState(true);
	const jobCount = new Set([...jobs, ...videos].map((job) => job.id)).size;
	const showJobs = jobCount > 0 && jobView;
	const firstOption = useRef<HTMLButtonElement>(null);
	const scope = batch ? "batch" : showJobs ? "queue" : before;
	const [sleepScope, setSleepScope] = useState<string>();
	const [sleepDialogOpen, setSleepDialogOpen] = useState(false);
	const sleepAfter = scope === sleepScope;
	function setSleepAfter(enabled: boolean) {
		setSleepScope(enabled ? scope : undefined);
	}
	useEffect(() => {
		if (scope !== sleepScope) setSleepScope(undefined);
	}, [scope, sleepScope]);
	function consumeSleep() {
		setSleepAfter(false);
		return sleepAfter;
	}
	function showQueue() {
		setJobView(true);
		setPanel(true);
	}
	useEffect(() => {
		if (!panel || !drawer.current?.offsetWidth) return;
		if (document.activeElement?.closest(".inspector-switch")) return;
		const field = document.querySelector(
			"aside.shown > fieldset:not([hidden])",
		);
		if (showJobs)
			field?.querySelector<HTMLElement>(".video-jobs > summary")?.focus();
		else if (video) field?.querySelector("select")?.focus();
		else firstOption.current?.focus();
	}, [panel, video, showJobs]);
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
		setEstimate(undefined);
		closeSample();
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
			const file = await invoke<Info | Queue | { videos: VideoEntry[] } | null>(
				"open_image",
				{
					dropId,
					videoOptions:
						video && validPlan
							? { settings: videoSettings(), plan }
							: {
									settings: {
										...videoSettings(),
										...nativeSize,
										model: videoModel,
										scale: videoScale,
										format: "mp4",
									},
									plan: initialVideo,
								},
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
				},
			);
			if (!file) return;
			if ("videos" in file) {
				setVideos(file.videos);
				setBatch(false);
				showQueue();
				return;
			}
			if ("jobs" in file) {
				update(file);
				setPanel(false);
				setBatch(true);
				return;
			}
			clear();
			setJobView(false);
			setInfo(undefined);
			setBefore("");
			position.current = 0;
			setPanel(false);
			setAxes(nativeSize);
			setFormat(file.gif ? "gif" : file.delays.length ? "webp" : "png");

			if (file.video) {
				setPlan(initialVideo);
				setFormat(file.video.formats[0]?.ext ?? "");
				setBefore(`${convertFileSrc("before", "clip")}?${Date.now()}`);
				setInfo(file);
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
			listen<VideoEntry[]>("video-queue", ({ payload }) => setVideos(payload)),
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
				drawer.current?.getAttribute("aria-expanded") === "true" &&
				drawer.current.offsetWidth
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
	const validPlan =
		video &&
		validVideoOutput(
			{ w: info.w, h: info.h, video },
			plan,
			format,
			scale,
			axes,
		);
	const [budgetRevision, recheck] = useState(0);
	const budget = useBudget(
		validPlan ? before : "",
		plan,
		format,
		targetW,
		targetH,
		budgetRevision,
	);
	const installed = videoModelsReady(
		plan,
		upscaler?.status === "ready",
		rifeReady,
	);
	const ready = validPlan && installed && budget?.fits;
	useEffect(() => {
		invoke<VideoEntry[]>("video_queue", { action: "list" })
			.then((rows) => {
				setVideos(rows);
				if (rows.some((r) => r.status !== "done")) setPanel(true);
			})
			.catch((e) => setError(String(e)));
		invoke<Job[]>("video_jobs")
			.then((items) => {
				setJobs(items);
				if (items.length) setPanel(true);
			})
			.catch((e) => setError(String(e)));
	}, []);
	useEffect(() => {
		if ((!video && !serial) || phase !== "processing" || paused) return;
		const timer = setInterval(
			() => setElapsed((performance.now() - started.current) / 1000),
			500,
		);
		return () => clearInterval(timer);
	}, [video, serial, phase, paused]);
	function videoSettings() {
		return {
			...(video && !plan.spatial ? nativeSize : axes),
			...encodingOptions,
			scale,
			auto: processor !== "cpu",
			processor,
			format,
			compact,
			denoise: 0,
			model: plan.spatial
				? videoModel
				: needsRife(plan)
					? "rife"
					: "deterministic",
		};
	}
	function applyProfile(profile: Profile) {
		const s = profile.settings;
		const next = profile.plan && profilePlan(profile.plan, plan);
		const model = models.find((m) => m.id === s.model);
		const dimensions = output(
			info?.w ?? 0,
			info?.h ?? 0,
			s.scale,
			s,
			info?.delays.length,
		);
		if (
			!info ||
			!model ||
			(model.status !== "ready" && (!next || next.spatial)) ||
			(next && !videoModelsReady(next, model.status === "ready", rifeReady))
		) {
			setError("profile_model:");
			setDetails(true);
			return;
		}
		if (
			(video &&
				(!next ||
					!validVideoOutput(
						{ w: info.w, h: info.h, video },
						next,
						s.format,
						s.scale,
						s,
						true,
					))) ||
			(!video && !dimensions.valid) ||
			(info.alpha && ["jpg", "bmp"].includes(s.format)) ||
			(s.format === "webp" && info.plays > 65535)
		) {
			setError("profile_format:");
			setDetails(true);
			return;
		}
		void perform("opening", async () => {
			if (video && next) {
				setVideoModel(s.model as VideoModel);
				setPlan(next);
			} else if (current?.id !== s.model) {
				syncModels(
					await invoke<Model[]>("manage_model", {
						id: s.model,
						action: "select",
					}),
				);
			}
			clear();
			setScale(s.scale);
			setProcessor(s.processor ?? "auto");
			setAxes({ width: s.width, height: s.height });
			setFormat(s.format);
			if (!video) {
				setDenoise(s.denoise);
				setCompact(s.compact);
				setEncodingOptions({ compression: s.compression, quality: s.quality });
			}
		});
	}
	function measureVideo() {
		void perform("measuring", async () => {
			setEstimate(undefined);
			setProgress([0, 0, ""]);
			setStep("Inspecting");
			try {
				const measured = await invoke<{
					seconds: number;
					sampleFrames: number;
					provider: string;
				}>("estimate_video", { settings: videoSettings(), plan });
				setEstimate(measured);
			} finally {
				setProgress([0, 0, ""]);
			}
		});
	}
	function saveSubtitle(index: number, queued?: string) {
		void perform("saving", async () => {
			const path = await invoke<string | null>("save_subtitle", {
				index,
				queued,
			});
			if (path) {
				setSaved(path);
				setDetails(true);
			}
		});
	}
	function videoQueue(action: string, id?: string) {
		const run = action === "run";
		void perform(run ? "processing" : "opening", async () => {
			if (run) {
				setSerial(true);
				setPanel(false);
				setJobView(true);
				setDetails(false);
				setStep("Inspecting");
				setProgress([0, 0, ""]);
				setElapsed(0);
			}
			try {
				const rows = await invoke<VideoEntry[]>("video_queue", {
					sleepAfter: run && consumeSleep(),
					action,
					id,
					...(action === "add" || action === "more"
						? { settings: videoSettings(), plan }
						: {}),
				});
				setVideos(rows);
				if (!run && rows.length > videos.length) showQueue();
				if (run && rows.some((r) => r.status === "stopped")) setDeferred(true);
			} finally {
				setSerial(false);
				if (run) showQueue();
				recheck((n) => n + 1);
				if (run) {
					setProgress([0, 0, ""]);
					setJobs(await invoke<Job[]>("video_jobs"));
				}
			}
		});
	}
	function runVideo(resume?: string, relink = false) {
		if (resume && !relink && videos.some((row) => row.id === resume)) {
			videoQueue("run", resume);
			return;
		}
		void perform("processing", async () => {
			clear();
			setDetails(false);
			setPanel(false);
			setElapsed(0);
			setStep("Inspecting");
			try {
				let options: { settings: Settings; plan: Plan } = {
					settings: videoSettings(),
					plan,
				};
				if (resume) {
					const next = await invoke<{
						info: Info;
						plan: Plan;
						settings: Settings;
					} | null>("open_checkpoint", {
						id: resume,
						relink,
					});
					if (!next) return;
					const { info, settings, plan } = next;
					options = { settings, plan };
					setInfo(info);
					position.current = 0;
					setBefore(`${convertFileSrc("before", "clip")}?${Date.now()}`);
					setAxes({ width: settings.width, height: settings.height });
					setPlan(plan);
					setFormat(settings.format);
					if (plan.spatial) {
						setVideoModel(settings.model as VideoModel);
						setVideoScale(settings.scale);
					}
					if (plan.spatial || needsRife(plan))
						setProcessor(settings.processor ?? "auto");
					if (relink) {
						showQueue();
						return;
					}
				}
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
					sleepAfter: consumeSleep(),
					settings: options.settings,
					plan: { ...options.plan, resume },
				});
				if (out && "checkpoint" in out) {
					setDeferred(true);
					setProgress([0, 0, ""]);
					showQueue();
				} else if (out) {
					setJobView(false);
					setSaved(out.path);
					setResult(out);
					setAfter(`${convertFileSrc("after", "clip")}?${Date.now()}`);
					setProgress([
						0,
						0,
						out.provider === "deterministic" ? "" : out.provider,
					]);
				}
			} finally {
				recheck((n) => n + 1);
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
				sleepAfter: consumeSleep(),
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
	const availableVideo = videoModes.filter((mode) =>
		models.some((m) => m.id === mode.id && m.status === "ready"),
	);
	function compareVideo() {
		if (!video) return;
		const start = sampleStart(position.current, video, plan);
		const ids = availableVideo.map((m) => m.id);
		void perform("preview", async () => {
			clear();
			setPanel(false);
			const providers = await invoke<string[]>("preview_video", {
				end: plan.endMs == null ? null : plan.endMs / 1000,
				start,
				models: ids,
				settings: videoSettings(),
			});
			setSample({ start, ids, key: Date.now() });
			setProgress([0, 0, providers.join(" / ")]);
		});
	}
	const sampleUrl = (key: string) =>
		`${convertFileSrc(key, "clip")}?${sample?.key}`;
	const canDefer =
		(!!video || serial) &&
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
		processing:
			video || serial
				? `${stage(step, tr)} · ${clock(elapsed)}`
				: total
					? t("Enhancing", "İyileştiriliyor")
					: t("Preparing model and image", "Model ve görsel hazırlanıyor"),
		measuring: t("Measuring processing time", "İşlem süresi ölçülüyor"),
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
	function exportHint() {
		if (!info || busy || showJobs) return "";
		if (!video) {
			if (!valid)
				return t("Check the output dimensions", "Çıktı boyutlarını kontrol et");
			return !after && current?.status !== "ready"
				? t("Select an installed model", "Kurulu bir model seç")
				: "";
		}
		if (!video.formats.length)
			return t("No compatible output format", "Uygun çıktı biçimi yok");
		if (editIssue(video, plan))
			return t(
				"Check the time range and speed",
				"Zaman aralığını ve hızı kontrol et",
			);
		if (!validPlan)
			return t(
				"Check output size and FPS",
				"Çıktı boyutunu ve FPS değerini kontrol et",
			);
		if (!installed)
			return t("Install the required model", "Gerekli modeli kur");
		if (!budget)
			return t("Checking disk space…", "Disk alanı kontrol ediliyor…");
		if ("error" in budget)
			return t("Disk estimate unavailable", "Disk alanı hesaplanamadı");
		return budget.fits
			? ""
			: t("Insufficient disk space", "Diskte yeterli alan yok");
	}
	const blockedReason = exportHint();
	const statusLabel = status && phase !== "cancelling" ? status : state;
	const action =
		phase === "processing" ||
		phase === "opening" ||
		phase === "measuring" ||
		(phase === "preview" && !!video) ||
		phase === "saving" ||
		phase === "cancelling" ? (
			<div className={controls ? "job-controls" : "cancel-action"}>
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
		) : showJobs && videos.some((row) => row.status !== "done") ? (
			<button
				type="button"
				className="action"
				disabled={busy}
				onClick={() => videoQueue("run")}
			>
				<Play aria-hidden />
				{t("Run queue", "Kuyruğu başlat")}
			</button>
		) : showJobs ? (
			<button
				type="button"
				className="back-settings"
				onClick={() => {
					setJobView(false);
					setPanel(true);
				}}
			>
				<SlidersHorizontal /> {t("Show settings", "Ayarları göster")}
			</button>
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
				<img src={icon} width="32" height="32" alt="" />
				<strong>ResoGlide</strong>
				<span className="crumb">
					{batch ? t("Batch", "Toplu işlem") : t("Workspace", "Çalışma alanı")}
				</span>
				<button
					className="push switch-view"
					aria-label={
						batch ? t("Workspace", "Tekli işlem") : t("Batch", "Toplu işlem")
					}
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
					className="language-switch"
					title={tr ? "Switch to English" : "Türkçeye geç"}
					aria-label={tr ? "TR · Switch to English" : "EN · Türkçeye geç"}
					onClick={switchLanguage}
				>
					<Languages />
					{tr ? "TR" : "EN"}
				</button>
				<Updates
					jobs={jobs}
					videos={videos}
					theme={theme}
					setTheme={setTheme}
					setup={openSetup}
					gpu={gpu}
					tr={tr}
					busy={
						busy ||
						managing ||
						history ||
						!!setup ||
						queue.running ||
						sleepDialogOpen
					}
					queued={
						blocksUpdate(queue) || videos.some((row) => row.status !== "done")
					}
				/>
			</header>
			<SleepDialog t={t} onOpen={setSleepDialogOpen} />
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
					sleepAfter={sleepAfter}
					changeSleep={setSleepAfter}
					consumeSleep={consumeSleep}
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
						{phase === "processing" && (video || serial) && control && (
							<LiveFrame
								key={control.id}
								t={t}
								name={
									serial
										? videos
												.find((row) => row.status === "running")
												?.source.split(/[\\/]/)
												.pop()
										: info?.name
								}
							/>
						)}
						{info ? (
							<>
								<div className="file">
									<span title={info.name}>{info.name}</span>
									{sample && (
										<>
											<span className="sample-time">{clock(sample.start)}</span>
											<button type="button" onClick={closeSample}>
												{t("Close preview", "Önizlemeyi kapat")}
											</button>
										</>
									)}
									<span className="file-size">
										{info.w} × {info.h}
									</span>
								</div>
								<Viewer
									key={before + after + (sample?.key ?? "")}
									position={position}
									sampleOffset={sample?.start}
									timeline={result}
									sampleLabel={
										sample
											? sample.ids[0] === "animevideov3"
												? t("Fast", "Hızlı")
												: t("Quality", "Kaliteli")
											: undefined
									}
									third={
										sample?.ids.length === 2 ? sampleUrl("quality") : undefined
									}
									initialTime={sample ? 0 : position.current}
									track={info}
									video={!!video}
									busy={busy || managing || history || !!setup}
									t={t}
									before={sample ? sampleUrl("sample") : before}
									after={
										sample
											? sampleUrl(
													sample.ids[0] === "animevideov3" ? "fast" : "quality",
												)
											: after
									}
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
					<aside
						id="inspector"
						className={panel ? "shown" : ""}
						aria-label={showJobs ? t("Video jobs", "Video işleri") : settings}
					>
						<div className="inspector-head">
							{jobCount ? (
								<div className="inspector-switch">
									<button
										type="button"
										aria-pressed={!showJobs}
										onClick={() => setJobView(false)}
									>
										<SlidersHorizontal />
										{settings}
									</button>
									<button
										type="button"
										aria-pressed={showJobs}
										onClick={() => setJobView(true)}
									>
										<ListOrdered />
										{t("Jobs", "İşler")} · {jobCount}
									</button>
								</div>
							) : (
								<h2>
									<SlidersHorizontal />
									{settings}
								</h2>
							)}
							<button
								type="button"
								className="push drawer-close"
								aria-label={t("Close panel", "Paneli kapat")}
								onClick={() => {
									setPanel(false);
									drawer.current?.focus();
								}}
							>
								<X />
							</button>
						</div>
						<fieldset hidden={!showJobs} disabled={busy}>
							<VideoQueue
								rows={videos}
								t={t}
								action={videoQueue}
								saveSubtitle={saveSubtitle}
							/>
							<SavedJobs
								jobs={jobs}
								t={t}
								models={models}
								open={runVideo}
								manage={() => setManaging(true)}
								discard={(id) =>
									void perform("preview", async () =>
										setJobs(await invoke<Job[]>("video_jobs", { discard: id })),
									)
								}
							/>
						</fieldset>
						<fieldset hidden={showJobs} key={before} disabled={busy}>
							{info && (
								<Profiles
									kind={video ? "video" : animated ? "animation" : "still"}
									t={t}
									canSave={video ? !!validPlan : valid && !!current}
									settings={{
										...videoSettings(),
										model: video ? videoModel : (current?.id ?? "anime"),
										denoise: video ? 0 : denoise,
									}}
									plan={video ? plan : undefined}
									apply={applyProfile}
								/>
							)}
							{video && (
								<VideoOptions
									position={position}
									format={format}
									saveSubtitle={saveSubtitle}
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
							)}
							{(!video || plan.spatial) && (
								<>
									{video ? (
										<>
											<button
												type="button"
												className="preview-button"
												disabled={
													!availableVideo.length ||
													!valid ||
													!!sample ||
													!!editIssue(video, plan)
												}
												onClick={compareVideo}
											>
												<Columns2 />
												{t("Compare 2 seconds", "2 saniyeyi karşılaştır")}
											</button>
											{availableVideo.length === 1 && (
												<small>
													{t(
														"Preview uses the installed model. Install both to compare modes.",
														"Önizleme kurulu modeli kullanır. İki modu karşılaştırmak için diğerini de kur.",
													)}
												</small>
											)}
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
										</>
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
								</>
							)}
							{(!video || plan.spatial || needsRife(plan)) && (
								<>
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
								</>
							)}
							{(!video || plan.spatial) && (
								<>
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
										{t("Video encoding", "Video kodlama")}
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
												disabled={edited(plan)}
												value={plan.copy ? "copy" : "auto"}
												onChange={(e) => {
													setPlan({ ...plan, copy: e.target.value === "copy" });
													clear();
												}}
											>
												<option value="auto">
													{edited(plan)
														? t("Retimed audio", "Zamanlamaya göre dönüştür")
														: t("Copy or convert", "Kopyala veya dönüştür")}
												</option>
												{!edited(plan) &&
													video.formats.find((f) => f.ext === format)?.copy && (
														<option value="copy">
															{t("Copy only", "Yalnızca kopyala")}
														</option>
													)}
											</select>
										</label>
									)}
									<div className="measurement">
										<button
											type="button"
											className="preview-button"
											disabled={!validPlan || !installed || !!sample}
											onClick={measureVideo}
										>
											<Clock />
											{estimate
												? t("Measure again", "Yeniden ölç")
												: t(
														"Estimate processing time",
														"İşlem süresini tahmin et",
													)}
										</button>
										<div role="status">
											{estimate ? (
												<>
													<b>≈ {estimateLabel(estimate.seconds, tr)}</b>
													<small>
														{estimate.sampleFrames}{" "}
														{t("sample frames", "örnek kare")} ·{" "}
														{estimate.provider === "deterministic"
															? t("Video encoding", "Video kodlama")
															: providerName(estimate.provider, tr)}
													</small>
													<small>
														{t(
															"Time can vary with scene motion.",
															"Süre sahnedeki harekete göre değişebilir.",
														)}
													</small>
												</>
											) : (
												<small>
													{t(
														"Tests these settings near the middle of the selection.",
														"Bu ayarları seçimin ortasından kısa bir örnekle dener.",
													)}
												</small>
											)}
										</div>
									</div>
									<div className="queue-add">
										<button
											type="button"
											disabled={!ready}
											onClick={() => videoQueue("add")}
										>
											<ListOrdered />
											{t("Add to video queue", "Video kuyruğuna ekle")}
										</button>
										<button
											type="button"
											disabled={!validPlan || !installed}
											onClick={() => videoQueue("more")}
										>
											{t("Choose more videos…", "Başka videolar seç…")}
										</button>
										<small>
											{t(
												"Additional videos use these settings and a folder you choose.",
												"Diğer videolara bu ayarlar uygulanır. Kayıt klasörünü sen seçersin.",
											)}
										</small>
									</div>
									{validPlan && (
										<BudgetView
											budget={budget}
											t={t}
											refresh={() => recheck((n) => n + 1)}
											choose={() =>
												void perform("preview", async () => {
													await invoke("video_destination", { format });
													recheck((n) => n + 1);
												})
											}
										/>
									)}
									{!validPlan &&
										validRate(video, plan) &&
										!editIssue(video, plan) && (
											<small role="alert">
												{!video.formats.length
													? t(
															"FFmpeg lacks a compatible encoder, audio or checkpoint codec.",
															"FFmpeg uyumlu kodlayıcı, ses veya kontrol noktası desteği sunmuyor.",
														)
													: t(
															"Keep the aspect ratio. Use even dimensions and up to 7680 px per side including scaling.",
															"Oranı koru ve çift boyutlar seç. Ölçekleme dahil her kenar en fazla 7680 piksel olmalı.",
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
								{(!video ||
									!budget ||
									!("destination" in budget) ||
									!budget.destination) &&
									t(
										"Choose location on export",
										"Kayıt konumunu dışa aktarırken seç",
									)}
							</small>
						</fieldset>
						{(showJobs
							? videos.some((r) => r.status !== "done") || jobs.length > 0
							: video || after) && (
							<SleepOption
								value={sleepAfter}
								change={setSleepAfter}
								disabled={busy}
								t={t}
							/>
						)}
						<div className="bottom">
							{blockedReason && <small role="status">{blockedReason}</small>}
							{action}
						</div>
					</aside>
					<div className="mobile">
						<button
							type="button"
							ref={drawer}
							aria-controls="inspector"
							aria-expanded={panel}
							onClick={() => setPanel(!panel)}
						>
							<SlidersHorizontal />
							{panel ? (
								t("Close panel", "Paneli kapat")
							) : showJobs && videos.length ? (
								t("Video queue", "Video kuyruğu")
							) : showJobs && jobs.length ? (
								t("Saved videos", "Kayıtlı videolar")
							) : (
								<>
									{video && !plan.spatial
										? (plan.slow ?? 1) > 1
											? `1/${plan.slow}×`
											: plan.target != null
												? "FPS"
												: "1×"
										: `${scale}×`}{" "}
									· {format.toUpperCase()}
								</>
							)}
						</button>
						{action}
						{blockedReason && <small role="status">{blockedReason}</small>}
					</div>
					<footer>
						<button
							type="button"
							aria-expanded={details}
							title={t("Processing details", "İşlem ayrıntıları")}
							aria-label={`${t("Processing details", "İşlem ayrıntıları")} · ${statusLabel}`}
							onClick={() => setDetails(!details)}
						>
							<ChevronUp
								style={{ transform: details ? "rotate(180deg)" : "" }}
							/>
							<span role="status">{statusLabel}</span>
							{(video || serial) && busy && total === 0 && done > 0 && (
								<span>
									{done} {t("frames", "kare")}
								</span>
							)}
							{total > 0 && phase !== "opening" && (
								<>
									{!serial && animated && !encoding && info && (
										<span>
											{t("Frame", "Kare")}{" "}
											{Math.ceil((done * info.delays.length) / total)}/
											{info.delays.length}
										</span>
									)}
									{(video || serial) && t("Frames", "Kareler")} {done}/{total}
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
					toggle={switchLanguage}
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
