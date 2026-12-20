export type Clip = {
	fps: number;
	mode: string;
	duration: number | null;
	codec: string;
	audio: string[];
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
	resume: boolean;
};
export const initialVideo: Plan = {
	software: false,
	spatial: true,
	target: null,
	copy: false,
};
export function videoModelsReady(plan: Plan, vsr: boolean, rife: boolean) {
	return (!plan.spatial || vsr) && (plan.target === null || rife);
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
