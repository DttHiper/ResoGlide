import { invoke } from "@tauri-apps/api/core";
import { useEffect, useState } from "react";
import { SubtitleTracks } from "./Video";
import { resourceError } from "./resources";
import {
	durationLabel,
	trimmed,
	type Timeline,
	videoModes,
	type Clip,
	type Job,
	type Plan,
} from "./videoPlan";
import type { Translate } from "./Viewer";
import type { Model } from "./Models";

function EditSummary({ p, t }: { p: Timeline; t: Translate }) {
	if (!trimmed(p) && (p.slow ?? 1) === 1) return null;
	return (
		<small>
			{trimmed(p) && (
				<>
					{durationLabel((p.startMs ?? 0) / 1000)} –{" "}
					{p.endMs == null ? t("End", "Son") : durationLabel(p.endMs / 1000)}
				</>
			)}
			{(p.slow ?? 1) > 1 && (
				<>
					{trimmed(p) ? " · " : ""}
					{p.slow}× {t("slow motion", "ağır çekim")}
				</>
			)}
		</small>
	);
}
function size(bytes: number, locale: string) {
	const unit =
		bytes >= 2 ** 30 ? 3 : bytes >= 2 ** 20 ? 2 : bytes >= 1024 ? 1 : 0;
	return (
		(bytes / 1024 ** unit).toLocaleString(locale, {
			maximumFractionDigits: unit ? 1 : 0,
		}) +
		" " +
		["B", "KiB", "MiB", "GiB"][unit]
	);
}

export function SavedJobs({
	jobs,
	t,
	models,
	open,
	discard,
	manage,
}: {
	jobs: Job[];
	t: Translate;
	models: Model[];
	open: (id: string, relink?: boolean) => void;
	discard: (id: string) => void;
	manage: () => void;
}) {
	const locale = t("en-US", "tr-TR");
	const [confirm, ask] = useState("");
	const reasons: Record<string, string> = {
		locked: t("In use", "İş kullanımda"),
		model: t("Model no longer supported", "Model artık desteklenmiyor"),
		source: t("Source missing or changed", "Kaynak eksik veya değişmiş"),
		failed: t("No recoverable checkpoint", "Kurtarılabilir kayıt yok"),
		folder: t("Output folder unavailable", "Çıktı klasörüne erişilemiyor"),
		exists: t("Output already exists", "Çıktı zaten mevcut"),
		damaged: t("Checkpoint missing or damaged", "Kayıt eksik veya hasarlı"),
	};
	if (!jobs.length) return null;
	return (
		<details className="video-jobs" open>
			<summary>
				{t("Saved videos", "Kayıtlı videolar")} · {jobs.length}
			</summary>
			{jobs.map((j) => {
				const missing = j.requires.filter(
					(id) => !models.some((m) => m.id === id && m.status === "ready"),
				);
				return (
					<fieldset key={j.id} aria-label={j.source} className="recover">
						<b>{j.source}</b>
						<EditSummary p={j} t={t} />
						<small>
							{j.model} · {j.frames.toLocaleString(locale)}{" "}
							{t("frames", "kare")} · {size(j.bytes, locale)}
						</small>
						<details className="row-output">
							<summary>{t("Output path", "Çıktı yolu")}</summary>
							<small>{j.path}</small>
						</details>
						{j.reason ? (
							<small>{reasons[j.reason]}</small>
						) : missing.length ? (
							<button type="button" onClick={manage}>
								{t("Install missing models", "Eksik modelleri kur")} ·{" "}
								{missing.join(", ")}
							</button>
						) : (
							<button type="button" onClick={() => open(j.id)}>
								{t("Resume", "Devam et")}
							</button>
						)}
						{(!j.reason || j.reason === "source") && (
							<button type="button" onClick={() => open(j.id, true)}>
								{t("Locate source", "Kaynağı bul")}
							</button>
						)}
						{j.reason !== "locked" &&
							(confirm === j.id ? (
								<>
									<small>
										{t(
											"Delete checkpoint files only?",
											"Yalnızca kontrol noktası dosyaları silinsin mi?",
										)}
									</small>
									<button type="button" onClick={() => ask("")}>
										{t("Cancel", "İptal")}
									</button>
									<button
										type="button"
										className="discard"
										onClick={() => discard(j.id)}
									>
										{t("Delete", "Sil")}
									</button>
								</>
							) : (
								<button
									type="button"
									className="discard"
									onClick={() => ask(j.id)}
								>
									{t("Discard…", "Kaydı sil…")}
								</button>
							))}
					</fieldset>
				);
			})}
		</details>
	);
}

type Budget = {
	frames: number | null;
	uncertain: boolean;
	temp: number;
	output: number;
	same: boolean;
	required: number;
	final_required: number;
	free: number;
	final_free: number;
	fits: boolean;
	destination: string | null;
};
export function useBudget(
	source: string,
	plan: Plan,
	format: string,
	width: number,
	height: number,
	revision: number,
) {
	const key = JSON.stringify([source, plan, format, width, height, revision]);
	const [result, set] = useState<{
		key: string;
		value: Budget | { fits: false; error: string };
	}>();
	useEffect(() => {
		if (!source) return;
		let live = true;
		const timer = setTimeout(
			() =>
				void invoke<Budget>("video_budget", { plan, format, width, height })
					.then((value) => {
						if (live) set({ key, value });
					})
					.catch((e) => {
						if (live) set({ key, value: { fits: false, error: String(e) } });
					}),
			180,
		);
		return () => {
			live = false;
			clearTimeout(timer);
		};
	}, [key, source, plan, format, width, height]);
	return result?.key === key ? result.value : undefined;
}
export function BudgetView({
	budget: b,
	t,
	choose,
	refresh,
}: {
	budget: ReturnType<typeof useBudget>;
	t: Translate;
	choose: () => void;
	refresh: () => void;
}) {
	const locale = t("en-US", "tr-TR");
	const drive = (label: string, required: number, free: number) => (
		<tr>
			<th scope="row">{label}</th>
			<td>{size(required, locale)}</td>
			<td className={free < required ? "shortage" : undefined}>
				{size(free, locale)}
			</td>
		</tr>
	);
	return (
		<div className="recover budget">
			<div role="status">
				{!b ? (
					t("Estimating…", "Hesaplanıyor…")
				) : "error" in b ? (
					<small>
						{t(
							"Cannot verify duration or space.",
							"Süre veya alan doğrulanamadı.",
						)}{" "}
						{resourceError(b.error, locale === "tr-TR")}
					</small>
				) : (
					<>
						<b>
							{b.frames?.toLocaleString(locale) ?? "—"}{" "}
							{t("output frames", "çıktı karesi")}
						</b>
						<small>
							{t("Estimated temporary space", "Tahmini geçici alan")} ·{" "}
							{size(b.temp, locale)}
						</small>
						<small>
							{t("Estimated file size", "Tahmini dosya boyutu")} ·{" "}
							{size(b.output, locale)}
						</small>
						<table>
							<thead>
								<tr>
									<th scope="col">{t("Drive", "Disk")}</th>
									<th scope="col">{t("Needed", "Gereken")}</th>
									<th scope="col">{t("Free", "Boş")}</th>
								</tr>
							</thead>
							<tbody>
								{drive(
									b.same ? t("Total", "Toplam") : t("Temp", "Geçici"),
									b.required,
									b.free,
								)}
								{!b.same &&
									drive(t("Output", "Çıktı"), b.final_required, b.final_free)}
							</tbody>
						</table>
						<small>
							{b.destination ??
								t("Assuming the source drive", "Kaynak diski varsayıldı")}
						</small>
						{b.uncertain && (
							<small>
								{t(
									"Duration or frame count uncertain",
									"Süre veya kare sayısı belirsiz",
								)}
							</small>
						)}
						{!b.fits && (
							<strong className="shortage">
								{t("Insufficient space", "Yetersiz alan")}
							</strong>
						)}
					</>
				)}
			</div>
			<button type="button" onClick={choose}>
				{t("Choose output", "Çıktıyı seç")}
			</button>
			{b && !b.fits && (
				<button type="button" onClick={refresh}>
					{t("Recheck", "Yeniden denetle")}
				</button>
			)}
		</div>
	);
}

export type VideoEntry = {
	id: string;
	source: string;
	output: string;
	settings: { model: string; scale: number; format: string };
	excluded?: Clip["subtitles"];
	plan: Plan;
	status: "waiting" | "running" | "stopped" | "done";
};
export function VideoQueue({
	rows,
	saveSubtitle,
	action,
	t,
}: {
	rows: VideoEntry[];
	saveSubtitle: (index: number, queued: string) => void;
	action: (a: string, id?: string) => void;
	t: Translate;
}) {
	if (!rows.length) return null;
	const labels = {
		waiting: t("Waiting", "Sırada"),
		running: t("Processing", "İşleniyor"),
		stopped: t("Stopped", "Durdu"),
		done: t("Completed", "Tamamlandı"),
	};
	const finished = rows.filter((r) => r.status === "done").length;
	return (
		<details className="video-jobs" open>
			<summary>
				{t("Video queue", "Video kuyruğu")} · {finished}/{rows.length}
			</summary>
			<ol>
				{rows.map((row, i) => {
					const mode = videoModes.find((m) => m.id === row.settings.model);
					return (
						<li key={row.id} className="recover">
							<b>{row.source.split(/[\\/]/).pop()}</b>
							<small>
								<span className="row-status">{labels[row.status]}</span> ·{" "}
								{mode
									? `${t(mode.en, mode.tr)} ${row.settings.scale}×`
									: row.settings.model === "deterministic"
										? t("Trim", "Kırpma")
										: "RIFE"}{" "}
								·{" "}
								{row.plan.target === null
									? t("Original FPS", "Özgün FPS")
									: row.plan.target === 0
										? "2× FPS"
										: `${row.plan.target} FPS`}
							</small>
							<EditSummary p={row.plan} t={t} />
							{row.excluded?.length && row.status !== "done" ? (
								<SubtitleTracks
									tracks={row.excluded}
									format={row.settings.format}
									saveSubtitle={(i) => saveSubtitle(i, row.id)}
									t={t}
								/>
							) : null}
							<details className="row-output">
								<summary title={row.output}>
									{t("Output path", "Çıktı yolu")}
								</summary>
								<small>{row.output}</small>
							</details>
							{i > 0 && row.status !== "done" && (
								<button type="button" onClick={() => action("up", row.id)}>
									{t("Move up", "Yukarı taşı")}
								</button>
							)}
							<button
								type="button"
								className="discard"
								onClick={() => action("remove", row.id)}
							>
								{t("Remove", "Çıkar")}
							</button>
						</li>
					);
				})}
			</ol>
		</details>
	);
}
