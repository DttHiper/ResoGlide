import { Profiles } from "./Profiles";
import { SleepOption } from "./Sleep";
import { Resolution, EncodingOptions } from "./Output";
import { output, type Axes } from "./math";
import { Advanced, strength } from "./Advanced";
import { useCallback, useEffect, useState, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
	ArrowUp,
	ArrowDown,
	Check,
	FolderOpen,
	ImagePlus,
	Layers,
	ListOrdered,
	Play,
	RotateCcw,
	SlidersHorizontal,
	Square,
	Trash2,
	X,
	FileWarning,
} from "lucide-react";
import type { Translate } from "./Viewer";
import type { Model } from "./Models";
import {
	formatOf,
	issue,
	processorHint,
	processorLabel,
	processorOf,
	summary,
	type HardwareStatus,
	type Processor,
	type Queue,
	type Job,
	type Settings,
	type Edit,
} from "./queue";
import { explainDiagnosticNote, providerName } from "./math";
import { resourceError } from "./resources";

function Thumb({ job }: { job: Job }) {
	const [src, set] = useState("");
	useEffect(() => {
		if (!job.w) return;
		let live = true,
			url = "";
		void invoke<ArrayBuffer>("thumbnail", { id: job.id })
			.then((bytes) => {
				if (live && bytes.byteLength) {
					url = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
					set(url);
				}
			})
			.catch(() => {
				if (live) set("");
			});
		return () => {
			live = false;
			URL.revokeObjectURL(url);
		};
	}, [job.id, job.w]);
	return (
		<span className="thumb">
			{src ? <img alt="" src={src} /> : <FileWarning />}
		</span>
	);
}
type Props = {
	sleepAfter: boolean;
	changeSleep: (next: boolean) => void;
	consumeSleep: () => boolean;
	controls: React.ReactNode;
	status: string;
	q: Queue;
	models: Model[];
	hardware?: HardwareStatus;
	t: Translate;
	tr: boolean;
	update: (q: Queue) => void;
	hover: boolean;
	busy: boolean;
	opening: boolean;
	add: () => void;
	manage: () => void;
	error: string;
	setError: (s: string) => void;
	work: (fn: () => Promise<void>) => Promise<void>;
};
export function Batch({
	sleepAfter,
	changeSleep,
	consumeSleep,
	controls,
	status,
	q,
	models,
	hardware,
	t,
	tr,
	update,
	hover,
	busy,
	opening,
	add,
	manage,
	error,
	setError,
	work,
}: Props) {
	const [selected, select] = useState<number>();
	const [drawer, show] = useState(false);
	const [starting, start] = useState(false);
	const [editing, setEditing] = useState(false);
	const editingRef = useRef(false);
	const close = useRef<HTMLButtonElement>(null);
	const toggle = useRef<HTMLButtonElement>(null);
	const { pending, active, settled, completed, value, seconds, current } =
		summary(q.jobs);
	const running = q.running || starting;
	const selectedJob = pending.find((j) => j.id === selected);
	const settings = selectedJob?.settings ?? q.shared;
	const [draft, setDraft] = useState<{ id?: number; axes: Axes }>();
	const axes = draft && draft.id === selectedJob?.id ? draft.axes : undefined;
	const source = selectedJob ?? pending.find((j) => !j.custom);
	const ready =
		axes &&
		[axes.width, axes.height].every(
			(n) => n == null || (n >= 1 && n <= 16383),
		) &&
		(!source ||
			(!axes.width && !axes.height) ||
			output(source.w, source.h, settings.scale, axes, source.frames).valid);
	const model = models.find((m) => m.id === settings.model);
	const names = {
		pending: t("Pending", "Bekliyor"),
		processing: t("Processing", "İşleniyor"),
		completed: t("Completed", "Tamamlandı"),
		cancelled: t("Cancelled", "İptal edildi"),
		failed: t("Failed", "Başarısız"),
	};
	const title = t("Batch settings", "Toplu ayarlar");
	const cancel = t("Cancel", "İptal");
	const eta = (s: number) =>
		s > 0 ? ` · ≈ ${s}${t("s left", " sn kaldı")}` : "";
	const locked = busy || editing || !!q.problem;
	const hide = useCallback(() => {
		show(false);
		toggle.current?.focus();
	}, []);
	useEffect(() => {
		if (!drawer) return;
		close.current?.focus();
		const esc = (e: KeyboardEvent) => {
			if (e.key === "Escape" && !document.querySelector("dialog[open]")) hide();
		};
		window.addEventListener("keydown", esc);
		return () => window.removeEventListener("keydown", esc);
	}, [drawer, hide]);
	async function edit(command: Edit) {
		if (editingRef.current) return;
		editingRef.current = true;
		setEditing(true);
		setError("");
		try {
			update(await invoke<Queue>("queue_state", { edit: command }));
			if (command.type === "configure" && !command.settings)
				setDraft(undefined);
			return true;
		} catch (e) {
			setError(String(e));
		} finally {
			editingRef.current = false;
			setEditing(false);
		}
	}
	function change(patch: Partial<Settings>) {
		void edit({
			type: "configure",
			id: selectedJob?.id,
			settings: { ...settings, ...patch },
		});
	}
	function run() {
		if (locked || axes) return;
		show(false);
		select(undefined);
		start(true);
		void work(async () => {
			let fetching = false;
			const timer = setInterval(async () => {
				if (fetching) return;
				fetching = true;
				try {
					update(await invoke<Queue>("queue_state"));
				} catch (e) {
					setError(String(e));
				} finally {
					fetching = false;
				}
			}, 220);
			try {
				update(
					await invoke<Queue>("run_queue", { sleepAfter: consumeSleep() }),
				);
			} catch (e) {
				update(await invoke<Queue>("queue_state"));
				throw e;
			} finally {
				clearInterval(timer);
				start(false);
			}
		});
	}
	const primary = opening ? (
		<button
			type="button"
			className={controls ? "stop-job" : "action"}
			onClick={() => void invoke("cancel")}
		>
			<Square />
			{cancel}
		</button>
	) : running ? (
		<button
			type="button"
			className={controls ? "stop-job" : "action"}
			disabled={editing || (!pending.length && active?.stopping)}
			onClick={() => void edit({ type: "cancel" })}
		>
			<Square />
			{t("Cancel all", "Tümünü iptal et")}
		</button>
	) : (
		<button
			type="button"
			className="action"
			disabled={locked || !!axes || !pending.length || !q.destination}
			onClick={run}
		>
			<Play />
			{t("Start", "Başlat")} · {pending.length}
		</button>
	);
	const waiting = t("Pending", "Bekleyen");
	const review = q.jobs.filter((j) => j.review).length;
	const failed = q.jobs.filter((j) => j.state === "failed" && !j.review).length;
	const action = controls ? (
		<div className="job-controls">
			{controls}
			{primary}
		</div>
	) : (
		primary
	);
	const cancelled = q.jobs.filter((j) => j.state === "cancelled").length;
	const folder = t("Output folder", "Çıktı klasörü");
	return (
		<>
			<section
				className={`batch-list ${hover ? "hover" : ""}`}
				aria-label={t("Job queue", "İş kuyruğu")}
			>
				<div className="batch-bar">
					<h2>
						<ListOrdered />
						{t("Queue", "Kuyruk")} <small>{q.jobs.length}/100</small>
					</h2>
					{q.jobs.length > 0 && (
						<button
							type="button"
							className="push"
							disabled={locked}
							onClick={() => void edit({ type: "clear" })}
						>
							{t("Clear list", "Listeyi temizle")}
						</button>
					)}
				</div>
				{q.recovered && pending.length > 0 && (
					<div className="queue-notice" role="status">
						{t(
							"Queue restored. Review the output folder before starting.",
							"Kuyruk geri yüklendi. Başlatmadan önce çıktı klasörünü kontrol et.",
						)}
					</div>
				)}
				{q.unsaved && (
					<div className="queue-notice" role="alert">
						{resourceError("queue_io:", tr)}
					</div>
				)}
				{q.problem ? (
					<div className="queue-notice" role="alert">
						{resourceError(q.problem, tr)}
						{q.problem === "queue_corrupt:" && (
							<button
								type="button"
								disabled={busy || editing}
								onClick={() => void edit({ type: "archive" })}
							>
								{t(
									"Archive and start an empty queue",
									"Arşivle ve boş kuyruk aç",
								)}
							</button>
						)}
					</div>
				) : !q.jobs.length ? (
					<div className="empty">
						<Layers />
						<h1>{t("Drop files here", "Dosyaları buraya bırak")}</h1>
						<p>PNG · JPEG · BMP · GIF · WebP</p>
						<button
							type="button"
							className="action"
							onClick={add}
							disabled={locked}
						>
							<ImagePlus />
							{t("Choose files", "Dosya seç")}
						</button>
					</div>
				) : (
					<ol>
						{q.jobs.map((j) => {
							const p = j.state === "pending",
								live = j.state === "processing";
							const note =
								j.error ||
								(p
									? issue(j) ||
										(models.some(
											(m) => m.id === j.settings.model && m.status === "ready",
										)
											? ""
											: "model_missing:")
									: "");
							const name =
								models.find((m) => m.id === j.settings.model)?.name ??
								j.settings.model;
							const size = output(
								j.w,
								j.h,
								j.settings.scale,
								j.settings,
								j.frames,
							);
							const info = (
								<>
									<Thumb key={j.attempt} job={j} />
									<span className="job-name">
										<b title={j.name}>{j.name}</b>
										{!!j.w && (
											<small>
												{j.w} × {j.h} → {size.width} × {size.height}
												{j.frames > 0 &&
													` · ${j.frames}${t(" frames", " kare")}`}
											</small>
										)}
										<small>
											{name} · {j.settings.scale}× · {formatOf(j).toUpperCase()}{" "}
											· {processorLabel(processorOf(j.settings), tr, true)}
											{j.settings.denoise > 0 &&
												` · ${t("Denoise", "Gürültü azaltma")} ${strength(j.settings.denoise, t)}`}
											{j.custom && ` · ${t("Custom", "Özel")}`}
										</small>
									</span>
								</>
							);
							const controls = (
								label: string,
								command: Edit,
								icon: React.ReactNode,
								disabled = false,
							) => (
								<button
									type="button"
									title={label}
									aria-label={`${label} · ${j.name}`}
									disabled={disabled || editing || (!running && busy)}
									onClick={() => void edit(command)}
								>
									{icon}
								</button>
							);
							return (
								<li
									key={j.id}
									data-state={j.state}
									className={selectedJob === j ? "chosen-job" : ""}
								>
									{p ? (
										<button
											type="button"
											className="job"
											disabled={locked}
											aria-pressed={selectedJob === j}
											title={t("File settings", "Dosya ayarları")}
											onClick={() => {
												setDraft(undefined);
												select(j.id);
												show(true);
											}}
										>
											{info}
										</button>
									) : (
										<div className="job">{info}</div>
									)}
									<div className="job-status">
										{j.state === "completed" && <Check />}
										{j.stopping
											? t("Cancelling…", "İptal ediliyor…")
											: live && status
												? status
												: live && j.done >= j.tiles
													? t("Exporting", "Dışa aktarılıyor")
													: j.review
														? t("Needs review", "Kontrol gerekli")
														: names[j.state]}
										{live && (
											<>
												<small>
													{Math.floor((j.done / j.total) * 100)}%{eta(current)}
												</small>
												<progress
													aria-label={j.name}
													max={j.total}
													value={j.done}
												/>
											</>
										)}
										{j.provider && (
											<small title={j.provider}>
												{providerName(j.provider, tr)}
											</small>
										)}
									</div>
									<div className="job-buttons">
										{p && (
											<>
												{controls(
													t("Move up", "Yukarı taşı"),
													{ type: "move", id: j.id, up: true },
													<ArrowUp />,
													pending[0] === j,
												)}
												{controls(
													t("Move down", "Aşağı taşı"),
													{ type: "move", id: j.id, up: false },
													<ArrowDown />,
													pending.at(-1) === j,
												)}
											</>
										)}
										{(live || p) &&
											controls(
												cancel,
												{ type: "cancel", id: j.id },
												<Square />,
												j.stopping,
											)}
										{(j.state === "failed" || j.state === "cancelled") &&
											controls(
												t("Retry", "Tekrar dene"),
												{ type: "retry", id: j.id },
												<RotateCcw />,
												running,
											)}
										{!live &&
											controls(
												t("Remove from list", "Listeden kaldır"),
												{ type: "remove", id: j.id },
												<Trash2 />,
												running && !p,
											)}
									</div>
									{note && (
										<small className="job-note warning" title={note}>
											{resourceError(`${note.split(":")[0]}:`, tr)}
										</small>
									)}
									{j.output && (
										<small className="job-note" title={j.output}>
											{j.output}
										</small>
									)}
								</li>
							);
						})}
					</ol>
				)}
			</section>
			<aside
				id="batch-inspector"
				className={`batch-settings ${drawer ? "shown" : ""}`}
			>
				<h2>
					<SlidersHorizontal />
					{selectedJob ? t("File settings", "Dosya ayarları") : title}
					<button
						type="button"
						className="push drawer-close"
						ref={close}
						onClick={hide}
						aria-label={t("Close", "Kapat")}
					>
						<X />
					</button>
				</h2>
				<fieldset disabled={locked}>
					<Profiles
						kind="batch"
						t={t}
						settings={settings}
						canSave={!axes && model?.status === "ready"}
						apply={(p) => {
							if (
								!models.some(
									(m) => m.id === p.settings.model && m.status === "ready",
								)
							) {
								setError("profile_model:");
								return;
							}
							setDraft(undefined);
							change(p.settings);
						}}
					/>
					{selectedJob ? (
						<div className="scope">
							<b>{selectedJob.name}</b>
							<button
								type="button"
								onClick={() => {
									setDraft(undefined);
									select(undefined);
								}}
							>
								{title}
							</button>
							{selectedJob.custom && (
								<button
									type="button"
									onClick={() =>
										void edit({ type: "configure", id: selectedJob.id })
									}
								>
									<RotateCcw />
									{t("Use shared settings", "Ortak ayarları kullan")}
								</button>
							)}
						</div>
					) : (
						<small>
							{t(
								"Select a pending file to adjust only that job.",
								"Sadece bir işi değiştirmek için bekleyen dosyayı seç.",
							)}
						</small>
					)}
					<label>
						{t("AI model", "Yapay zekâ modeli")}
						<select
							value={settings.model}
							onChange={(e) =>
								change({
									model: e.target.value,
									scale: e.target.value === "x2plus" ? 2 : settings.scale,
								})
							}
						>
							{models
								.filter((m) => m.kind === "upscale")
								.map((m) => (
									<option
										key={m.id}
										value={m.id}
										disabled={m.status !== "ready"}
									>
										{m.name}
										{m.status !== "ready" &&
											` · ${t("Unavailable", "Kullanılamıyor")}`}
									</option>
								))}
						</select>
					</label>
					<button type="button" className="manage-batch" onClick={manage}>
						<Layers />
						{t("Manage models", "Modelleri yönet")}
					</button>
					<div className="scale">
						{t("Scale", "Ölçek")}
						<div>
							{[2, 4].map((n) => (
								<button
									key={n}
									type="button"
									disabled={n > (model?.scale ?? 4)}
									aria-pressed={settings.scale === n}
									onClick={() => change({ scale: n })}
								>
									{n}×
								</button>
							))}
						</div>
					</div>
					<label>
						{t("Processor", "İşlemci")}
						<select
							value={processorOf(settings)}
							onChange={(e) => {
								const next = e.target.value as Processor;
								change({ processor: next, auto: next !== "cpu" });
							}}
						>
							<option value="auto">{processorLabel("auto", tr)}</option>
							<option value="gpu">{processorLabel("gpu", tr)}</option>
							<option value="cpu">{processorLabel("cpu", tr)}</option>
						</select>
					</label>
					<small className="processor-hint">
						{processorHint(processorOf(settings), tr)}
					</small>
					{hardware && hardware.detected_devices.length > 0 && (
						<small className="hardware-line">
							{t("Detected", "Algılanan")}:{" "}
							{hardware.detected_devices.join(", ")}
						</small>
					)}
					{processorOf(settings) === "gpu" &&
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
					<Advanced
						t={t}
						value={settings.denoise}
						change={(denoise) => change({ denoise })}
					/>
					<small>
						{model?.scale === 4 && settings.scale === 2
							? t("4× AI, resized to 2×", "4× yapay zekâ, 2× boyutlandırma")
							: t("Native AI scale", "Doğal yapay zekâ ölçeği")}
					</small>
					<Resolution
						value={axes ?? settings}
						scale={settings.scale}
						source={source}
						shared={!selectedJob}
						t={t}
						change={(next) => setDraft({ id: selectedJob?.id, axes: next })}
					/>
					{axes && (
						<>
							{!ready && (
								<small role="alert">{resourceError("output_size:", tr)}</small>
							)}
							<div className="size-actions">
								<button
									type="button"
									disabled={!ready}
									onClick={async () => {
										if (
											await edit({
												type: "configure",
												id: selectedJob?.id,
												settings: { ...settings, ...axes },
											})
										)
											setDraft(undefined);
									}}
								>
									{t("Apply size", "Boyutu uygula")}
								</button>
								<button type="button" onClick={() => setDraft(undefined)}>
									{t("Discard", "Vazgeç")}
								</button>
							</div>
						</>
					)}
					<label>
						{t("Output format", "Çıktı biçimi")}
						<select
							value={settings.format}
							onChange={(e) => change({ format: e.target.value })}
						>
							<option value="auto">
								{t("Auto · PNG / GIF / WebP", "Otomatik · PNG / GIF / WebP")}
							</option>
							{["png", "jpg", "bmp", "webp", "gif"].map((f) => (
								<option key={f} value={f}>
									{f.toUpperCase()}
								</option>
							))}
						</select>
					</label>
					<EncodingOptions
						t={t}
						format={
							settings.format === "auto" && selectedJob
								? formatOf(selectedJob)
								: settings.format
						}
						value={settings}
						change={change}
					/>
					{(!selectedJob || selectedJob.frames > 0) && (
						<label className="compact-option">
							<input
								type="checkbox"
								checked={settings.compact}
								onChange={(e) => change({ compact: e.target.checked })}
							/>
							{t(
								"Compact animation · 64-color GIF or WebP changes only",
								"Küçük animasyon · 64 renkli GIF veya WebP’de yalnızca değişen alanlar",
							)}
						</label>
					)}
				</fieldset>
				<div className="destination">
					<button
						type="button"
						title={q.destination ?? folder}
						aria-label={q.destination ? `${folder} · ${q.destination}` : folder}
						disabled={locked}
						onClick={() =>
							void work(async () =>
								update(
									await invoke<Queue>("destination", { initial: q.shared }),
								),
							)
						}
					>
						<FolderOpen />
						<span>
							{q.destination?.split(/[\\/]/).filter(Boolean).at(-1) ||
								q.destination ||
								folder}
						</span>
					</button>
					<small>
						{t(
							"Existing files get numbered copies.",
							"Aynı adlı çıktılar numaralandırılır.",
						)}
					</small>
				</div>
				<SleepOption
					value={sleepAfter}
					change={changeSleep}
					disabled={locked || running}
					t={t}
				/>
				<div className="bottom">{action}</div>
			</aside>
			<div className="mobile">
				<button
					type="button"
					ref={toggle}
					aria-controls="batch-inspector"
					aria-expanded={drawer}
					onClick={() => (drawer ? hide() : show(true))}
				>
					<SlidersHorizontal />
					{drawer
						? t("Close panel", "Paneli kapat")
						: q.destination
							? t("Settings", "Ayarlar")
							: folder}
				</button>
				{action}
			</div>
			<footer className="batch-foot">
				{error && (
					<p role="alert">
						{resourceError(error === "Cancelled" ? "Cancelled:" : error, tr)}
					</p>
				)}
				<span role="status">
					{status ||
						(opening
							? t("Reading files…", "Dosyalar okunuyor…")
							: running
								? `${settled} / ${q.jobs.length}${eta(seconds)}`
								: `${pending.length} ${waiting} · ${completed.length} ${names.completed}`)}
					{review > 0 && ` · ${review} ${t("to review", "kontrol gerekli")}`}
					{failed > 0 && ` · ${failed} ${names.failed}`}
					{cancelled > 0 && ` · ${cancelled} ${names.cancelled}`}
				</span>
				{running && (
					<progress
						aria-label={t("Overall progress", "Genel ilerleme")}
						value={value}
						max={Math.max(1, q.jobs.length)}
					/>
				)}
				<span className="push">
					{q.destination ?? t("Select an output folder", "Çıktı klasörü seç")}
				</span>
			</footer>
		</>
	);
}
