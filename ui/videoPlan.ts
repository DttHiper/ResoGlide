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
export type Plan = {
	software: boolean;
	spatial: boolean;
	target: number | null;
	copy: boolean;
};
export type Job = {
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
};
export function videoModelsReady(plan: Plan, upscaler: boolean, rife: boolean) {
	return (!plan.spatial || upscaler) && (plan.target === null || rife);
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
) {
	const f = v.formats.find((f) => f.ext === format);
	return (
		!!f &&
		(!p.copy || f.copy) &&
		Math.max(w, h) <= 7680 &&
		w > 0 &&
		h > 0 &&
		w % 2 === 0 &&
		h % 2 === 0 &&
		(p.target === null
			? p.spatial
			: p.target === 0
				? canDouble(v)
				: Number.isInteger(p.target) && p.target > v.fps && p.target <= 120)
	);
}
export function rateLabel(value: number) {
	return String(Number(value.toFixed(3)));
}
export function durationLabel(value: number) {
	const ms = Math.round(value * 1000);
	const fraction = ms % 1000;
	return (
		clock(ms / 1000) + (fraction ? `.${String(fraction).padStart(3, "0")}` : "")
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
