import { output } from "./math";
import { compressionName } from "./Output";
import { strength } from "./Advanced";
import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
	History as Clock,
	Image,
	Film,
	X,
	Settings2,
	Trash2,
	FolderOpen,
	ExternalLink,
	ListPlus,
	ChevronRight,
} from "lucide-react";
import { filterHistory, type Entry } from "./historyFilter";
import type { Model } from "./Models";
import { processorLabel, processorOf, type Queue } from "./queue";
import type { Translate } from "./Viewer";
import { resourceError } from "./resources";

type Log = { enabled: boolean; limit: number; records: Entry[] };
type Change =
	| { type: "preferences"; enabled: boolean; limit: number }
	| { type: "clear" | "reset" }
	| { type: "remove"; id: string };

export function History({
	tr,
	t,
	models,
	close,
	restore,
}: {
	tr: boolean;
	t: Translate;
	models: Model[];
	close: () => void;
	restore: (q: Queue) => void;
}) {
	const dialog = useRef<HTMLDialogElement>(null);
	const searchInput = useRef<HTMLInputElement>(null);
	const [log, setLog] = useState<Log>();
	const [error, setError] = useState("");
	const [busy, setBusy] = useState(false);
	const [prefs, setPrefs] = useState(false);
	const [confirm, setConfirm] = useState<Change>();
	const [query, search] = useState("");
	const [filter, setFilter] = useState("");
	const [sort, setSort] = useState("newest");
	const locale = tr ? "tr" : "en";
	const when = new Intl.DateTimeFormat(locale, {
		dateStyle: "medium",
		timeStyle: "medium",
	});
	const duration = new Intl.NumberFormat(locale, { maximumFractionDigits: 3 });
	const rows = filterHistory(log?.records ?? [], query, filter, sort, tr);
	const states = {
		completed: t("Completed", "Tamamlandı"),
		failed: t("Failed", "Başarısız"),
		cancelled: t("Cancelled", "İptal edildi"),
	};
	const single = t("Single", "Tekli"),
		batch = t("Batch", "Toplu"),
		still = t("Still", "Görsel"),
		animation = t("Animation", "Animasyon");
	const filters = {
		...states,
		single,
		batch,
		still,
		animation,
		video: "Video",
	};
	const title = t("Local history", "Yerel geçmiş");
	const clear = t("Clear history", "Geçmişi temizle");
	const settings = t("History settings", "Geçmiş ayarları");
	const reset = t("Reset history", "Geçmişi sıfırla");
	const searchLabel = t("Search paths or models", "Yol veya model ara");
	async function work(fn: () => Promise<void>) {
		setBusy(true);
		setError("");
		setConfirm(undefined);
		try {
			await fn();
		} catch (e) {
			setError(String(e));
		} finally {
			setBusy(false);
		}
	}
	function load(change?: Change) {
		return work(async () => setLog(await invoke<Log>("history", { change })));
	}
	useEffect(() => {
		const d = dialog.current;
		d?.showModal();
		invoke<Log>("history")
			.then(setLog)
			.catch((e) => setError(String(e)));
		return () => d?.close();
	}, []);
	function changeLimit(limit: number) {
		if (!log) return;
		const change: Change = { type: "preferences", enabled: log.enabled, limit };
		if (log.records.length > limit) setConfirm(change);
		else void load(change);
	}
	return (
		<dialog
			className="library history"
			ref={dialog}
			aria-labelledby="history-title"
			onCancel={(e) => {
				e.preventDefault();
				if (!busy) close();
			}}
		>
			<div className="library-title">
				<Clock />
				<h2 id="history-title">{title}</h2>
				<span className="history-count">
					{log &&
						(log.enabled
							? `${rows.length} / ${log.records.length}`
							: t("Off", "Kapalı"))}
				</span>
				<button
					type="button"
					className="push"
					disabled={busy || !log}
					title={settings}
					aria-label={settings}
					aria-pressed={prefs}
					onClick={() => {
						setPrefs(!prefs);
						setConfirm(undefined);
					}}
				>
					<Settings2 />
				</button>
				<button
					type="button"
					disabled={busy}
					aria-label={t("Close", "Kapat")}
					onClick={close}
				>
					<X />
				</button>
			</div>
			{error && (
				<div role="alert" className="history-note">
					{resourceError(error, tr)}
					{!log &&
						(error === "history_corrupt:" ? (
							<button
								type="button"
								onClick={() => setConfirm({ type: "reset" })}
							>
								{reset}
							</button>
						) : (
							<button type="button" disabled={busy} onClick={() => void load()}>
								{t("Retry", "Yeniden dene")}
							</button>
						))}
				</div>
			)}
			{confirm && (
				<div role="alert" className="history-note">
					<span>
						{confirm.type === "preferences"
							? t(
									`Keep only the latest ${confirm.limit} records?`,
									`Yalnızca son ${confirm.limit} kayıt tutulsun mu?`,
								)
							: t("Clear all records?", "Tüm kayıtlar temizlensin mi?")}{" "}
						{t("Media files are kept.", "Medya dosyaları korunur.")}
					</span>
					<button type="button" onClick={() => setConfirm(undefined)}>
						{t("Cancel", "Vazgeç")}
					</button>
					<button
						type="button"
						className="history-primary"
						onClick={() => void load(confirm)}
					>
						{t("Confirm", "Onayla")}
					</button>
				</div>
			)}
			{log && (
				<>
					{prefs && (
						<div className="history-prefs">
							<label>
								<input
									type="checkbox"
									checked={log.enabled}
									disabled={busy}
									onChange={(e) =>
										void load({
											type: "preferences",
											enabled: e.target.checked,
											limit: log.limit,
										})
									}
								/>
								{t("Record new jobs", "Yeni işlemleri kaydet")}
							</label>
							<label>
								{t("Keep last", "Son kayıt sayısı")}
								<select
									value={log.limit}
									disabled={busy}
									onChange={(e) => changeLimit(Number(e.target.value))}
								>
									{[25, 100, 500].map((n) => (
										<option key={n}>{n}</option>
									))}
								</select>
							</label>
							<button
								type="button"
								disabled={busy || !log.records.length}
								onClick={() => setConfirm({ type: "clear" })}
							>
								<Trash2 />
								{clear}
							</button>
							<small>
								{t(
									"Only paths and job details are stored on this device. Clearing history keeps your files.",
									"Bu cihazda yalnızca yollar ve işlem bilgileri saklanır. Geçmişi temizlemek dosyalarını etkilemez.",
								)}
							</small>
						</div>
					)}
					<search className="history-tools">
						<input
							ref={searchInput}
							type="search"
							placeholder={searchLabel}
							aria-label={searchLabel}
							value={query}
							onChange={(e) => search(e.target.value)}
						/>
						<select
							aria-label={t("Filter", "Filtrele")}
							value={filter}
							onChange={(e) => setFilter(e.target.value)}
						>
							<option value="">{t("All jobs", "Tüm işlemler")}</option>
							{Object.entries(filters).map(([key, label]) => (
								<option key={key} value={key}>
									{label}
								</option>
							))}
						</select>
						<select
							aria-label={t("Sort", "Sırala")}
							value={sort}
							onChange={(e) => setSort(e.target.value)}
						>
							<option value="newest">{t("Newest first", "En yeni")}</option>
							<option value="oldest">{t("Oldest first", "En eski")}</option>
							<option value="name">{t("File name", "Dosya adı")}</option>
							<option value="duration">{t("Longest first", "En uzun")}</option>
						</select>
					</search>
					<div className="history-list">
						{!rows.length && (
							<p>
								{log.records.length ? (
									<>
										{t("No matches", "Eşleşme yok")}
										<button
											type="button"
											onClick={() => {
												search("");
												setFilter("");
												searchInput.current?.focus();
											}}
										>
											{t("Clear filters", "Filtreleri temizle")}
										</button>
									</>
								) : log.enabled ? (
									t(
										"Your processed files will appear here.",
										"İşlediğin dosyalar burada görünecek.",
									)
								) : (
									t(
										"Recording is off. Enable it in history settings.",
										"Kayıt kapalı. Geçmiş ayarlarından açabilirsin.",
									)
								)}
							</p>
						)}
						{rows.map((r) => {
							const s = r.settings;
							const name = r.source.split(/[\\/]/).pop();
							const model =
								models.find((m) => m.id === s.model)?.name ?? s.model;
							const format =
								s.format === "auto"
									? r.gif
										? "GIF"
										: r.frames
											? "WebP"
											: "PNG"
									: s.format.toUpperCase();
							const video = ["mp4", "mov", "webm"].includes(s.format);
							const size = output(r.w, r.h, s.scale, s, r.frames);
							const dimensions = r.w
								? `${r.w} × ${r.h} → ${size.width} × ${size.height}`
								: "—";
							const remove = t("Remove record", "Kaydı kaldır");
							return (
								<details key={r.id}>
									<summary>
										<ChevronRight />
										{video || r.frames ? <Film /> : <Image />}
										<span>
											<b>{name}</b>
											<small>
												{when.format(r.end)} · {r.batch ? batch : single}
											</small>
										</span>
										<span>
											{s.scale}× · {format}
											<small>{model}</small>
										</span>
										<span>
											{states[r.state]}
											<small>
												{duration.format(r.elapsed / 1000)} {t("s", "sn")}
											</small>
										</span>
									</summary>
									<div className="history-body">
										<div>
											{video
												? "Video"
												: r.frames
													? `${r.gif ? "GIF" : "WebP"} · ${r.frames} ${t("frames", "kare")}`
													: still}{" "}
											· {dimensions} · {processorLabel(processorOf(s), tr)} ·{" "}
											{t("Denoise", "Gürültü azaltma")} {strength(s.denoise, t)}
											{format === "JPG" && ` · JPEG ${s.quality}`}
											{format === "PNG" &&
												` · PNG ${compressionName(s.compression, t)}`}
											{(s.width != null || s.height != null) &&
												` · ${s.width != null && s.height != null ? t("Custom · unlocked", "Özel · kilit açık") : t("Custom · locked", "Özel · kilitli")}`}
											{!video &&
												r.frames > 0 &&
												(s.compact
													? t(" · Compact", " · Kompakt")
													: t(" · Full", " · Tam"))}
										</div>
										<div>
											{t("Started", "Başlangıç")} · {when.format(r.start)}
										</div>
										<div>
											{t("Source", "Kaynak")} · {r.source}
										</div>
										<div>
											{t("Output", "Çıktı")} ·{" "}
											{r.output ?? t("Not exported", "Dışa aktarılmadı")}
										</div>
										<div className="history-actions">
											{!video && (
												<button
													type="button"
													className="history-primary"
													disabled={busy}
													onClick={() =>
														void work(async () =>
															restore(
																await invoke<Queue>("reprocess", { id: r.id }),
															),
														)
													}
												>
													<ListPlus />
													{t("Queue again", "Kuyruğa ekle")}
												</button>
											)}
											{r.output &&
												[false, true].map((folder) => (
													<button
														type="button"
														key={String(folder)}
														disabled={busy}
														onClick={() =>
															void work(() =>
																invoke("open_history", { id: r.id, folder }),
															)
														}
													>
														{folder ? <FolderOpen /> : <ExternalLink />}
														{folder
															? t("Show folder", "Klasörü göster")
															: t("Open output", "Çıktıyı aç")}
													</button>
												))}
											<button
												type="button"
												disabled={busy}
												title={remove}
												aria-label={remove}
												onClick={() => void load({ type: "remove", id: r.id })}
											>
												<Trash2 />
											</button>
										</div>
									</div>
								</details>
							);
						})}
					</div>
				</>
			)}
		</dialog>
	);
}
