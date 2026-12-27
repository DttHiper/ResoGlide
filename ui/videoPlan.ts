import { output, type Axes } from "./math.ts";

export const videoModes = [
	{ id: "animevideov3", name: "AnimeVideo-v3", en: "Fast", tr: "Hızlı" },
	{ id: "general-x4v3", name: "General-x4v3", en: "Quality", tr: "Kaliteli" },
] as const;
export type VideoModel = (typeof videoModes)[number]["id"];

export type Clip = {
	fps: number;
	mode: string;
	duration: number | null;
	codec: string;
	audio: string[];
	subtitles: {
		index: number;
		language: string | null;
		codec: string;
		default: boolean;
		forced: boolean;
		formats: string[];
		sidecar: string | null;
	}[];
	ffmpeg: string;
	decoders: string[];
	formats: {
		ext: string;
		encoder: string;
		candidates: string[];
		copy: boolean;
	}[];
};
export type Codecs = {
	decoder: string;
	encoder: string | null;
	fallback: boolean;
};
export type Timeline = {
	startMs?: number;
	endMs?: number | null;
	slow?: number;
};
export type Plan = Timeline & {
	software: boolean;
	spatial: boolean;
	target: number | null;
	copy: boolean;
};
export type Job = Timeline & {
	id: string;
	path: string;
	frames: number;
	model: string;
	source: string;
	bytes: number;
	requires: string[];
	reason: string | null;
};
export const initialVideo: Plan = {
	software: false,
	spatial: true,
	target: null,
	copy: false,
	startMs: 0,
	endMs: null,
	slow: 1,
};
export function parseTime(raw: string) {
	const text = raw.trim().replace(",", ".");
	if (!/^\d{1,4}(:\d{1,2}){0,2}(\.\d{1,3})?$/.test(text)) return -1;
	const parts = text.split(":").map(Number);
	if (parts.slice(1).some((n) => n >= 60)) return -1;
	const ms = Math.round(parts.reduce((s, n) => s * 60 + n, 0) * 1000);
	return ms <= 7200000 ? ms : -1;
}
export function trimmed(p: Timeline) {
	return !!p.startMs || p.endMs != null;
}
export function edited(p: Timeline) {
	return trimmed(p) || (p.slow ?? 1) !== 1;
}
export function outputDuration(v: Clip, p: Timeline) {
	const end = p.endMs != null ? p.endMs / 1000 : v.duration;
	return end == null ? null : (end - (p.startMs ?? 0) / 1000) * (p.slow ?? 1);
}
export function sourcePosition(seconds: number, p: Timeline) {
	const source = (p.startMs ?? 0) / 1000 + seconds / (p.slow ?? 1);
	return p.endMs == null ? source : Math.min(source, p.endMs / 1000);
}
export function sampleStart(position: number, v: Clip, p: Timeline) {
	const end = p.endMs != null ? p.endMs / 1000 : (v.duration ?? Infinity);
	return Math.max((p.startMs ?? 0) / 1000, Math.min(position, end - 2));
}
export const slowFactors = [2, 4, 8] as const;
export function validRate(v: Clip, p: Plan) {
	const slow = p.slow ?? 1;
	if (slow === 1 && p.target == null) return true;
	if (p.target === 0) return slow === 1 && canDouble(v);
	if (p.target != null && !Number.isInteger(p.target)) return false;
	const fps = p.target ?? v.fps;
	return fps <= 120 && fps * slow > v.fps;
}
export function editIssue(v: Clip, p: Plan) {
	const start = p.startMs ?? 0;
	const end = p.endMs;
	const slow = p.slow ?? 1;
	const limit = v.duration == null ? 7200000 : Math.round(v.duration * 1000);
	if (
		!Number.isInteger(start) ||
		start < 0 ||
		(edited(p) && start >= limit) ||
		(end != null && (!Number.isInteger(end) || end > limit || end <= start))
	)
		return "range";
	if (!p.spatial && p.target === null && slow === 1 && !trimmed(p))
		return "empty";
	if (slow !== 1 && !slowFactors.some((factor) => factor === slow))
		return "slow";
	if (slow > 1 && (outputDuration(v, p) ?? 0) > 7200) return "duration";
	if (edited(p) && p.copy) return "audio";
	return "";
}
export function estimateLabel(seconds: number, tr: boolean) {
	const s = Math.max(1, Math.ceil(seconds));
	const unit = tr ? ["sn", "dk", "sa"] : ["s", "min", "h"];
	if (s < 60) return `${s} ${unit[0]}`;
	const minutes = s >= 3600 ? Math.round(s / 60) : Math.floor(s / 60);
	const main = s >= 3600 ? Math.floor(minutes / 60) : minutes;
	const rest = (s >= 3600 ? minutes : s) % 60;
	const i = s >= 3600 ? 2 : 1;
	return `${main} ${unit[i]}${rest ? ` ${rest} ${unit[i - 1]}` : ""}`;
}
export function videoModelsReady(plan: Plan, upscaler: boolean, rife: boolean) {
	return (!plan.spatial || upscaler) && (!needsRife(plan) || rife);
}
export function needsRife(p: Plan) {
	return p.target !== null || (p.slow ?? 1) > 1;
}
export function canDouble(v: Clip) {
	return v.mode === "CFR" && v.fps <= 60;
}
export function compatible(
	v: Clip,
	p: Plan,
	format: string,
	w: number,
	h: number,
	allowEmptyTrim = false,
) {
	const f = v.formats.find((f) => f.ext === format);
	const issue = editIssue(v, p);
	return (
		!!f &&
		(!issue || (issue === "empty" && allowEmptyTrim)) &&
		(!p.copy || f.copy) &&
		Math.max(w, h) <= 7680 &&
		w > 0 &&
		h > 0 &&
		w % 2 === 0 &&
		h % 2 === 0 &&
		validRate(v, p)
	);
}
// Profiles omit the source range. A trim-only profile may be loaded first,
// but export remains unavailable until the user selects a range.
export function validVideoOutput(
	source: { w: number; h: number; video: Clip },
	p: Plan,
	format: string,
	scale: number,
	axes: Axes,
	allowEmptyTrim = false,
) {
	const { w, h, video } = source;
	if (!p.spatial) return compatible(video, p, format, w, h, allowEmptyTrim);
	const { width, height, valid } = output(w, h, scale, axes);
	return (
		valid &&
		Math.max(w, h) * scale <= 7680 &&
		(axes.width == null ||
			axes.height == null ||
			Math.round((width * h) / w) === height ||
			Math.round((height * w) / h) === width) &&
		compatible(video, p, format, width, height)
	);
}
export function rateLabel(value: number) {
	return String(Number(value.toFixed(3)));
}
export function durationLabel(value: number, precise = false) {
	const ms = Math.round(value * 1000);
	const fraction = ms % 1000;
	return (
		clock(ms / 1000) +
		(fraction || precise ? `.${String(fraction).padStart(3, "0")}` : "")
	);
}
export function clock(s: number) {
	return [Math.floor(s / 60), Math.floor(s % 60)]
		.map((n) => String(n).padStart(2, "0"))
		.join(":");
}
export function stage(s: string, tr: boolean) {
	const labels: Record<string, string[]> = {
		Inspecting: ["Preparing video", "Video hazırlanıyor"],
		Recovering: ["Recovering", "Kurtarılıyor"],
		InitializingModel: ["Loading model", "Model yükleniyor"],
		Enhancing: ["Processing frames", "Kareler işleniyor"],
		Checkpointing: ["Saving checkpoint", "Kontrol noktası kaydediliyor"],
		FallbackRetry: ["Retrying", "Yeniden deneniyor"],
		Assembling: ["Assembling video", "Video birleştiriliyor"],
		Finalizing: ["Verifying", "Doğrulanıyor"],
		Completed: ["Completed", "Tamamlandı"],
		Interrupted: ["Interrupted", "Kesildi"],
		Cancelled: ["Cancelled", "İptal edildi"],
		Failed: ["Failed", "Başarısız"],
	};
	return labels[s]?.[tr ? 1 : 0] ?? s;
}

// Completed frames exclude the tile currently being processed. A frame commit
// resets its tile count to zero, so it advances the total only once.
export function frameProgress(
	stage: string,
	frames: number,
	total: number | null,
	tiles: number,
	tileCount: number,
) {
	if (
		stage !== "Enhancing" ||
		tileCount <= 1 ||
		(total !== null && frames >= total)
	)
		return undefined;
	return {
		tiles,
		tileCount,
		value: frames + tiles / tileCount,
	};
}

export function affectedJobs(
	jobs: Pick<Job, "id" | "source" | "model" | "requires" | "reason">[],
	supported?: string[] | null,
) {
	if (!supported) return [];
	return jobs.filter(
		(j) =>
			j.reason !== "model" && j.requires.some((id) => !supported.includes(id)),
	);
}
