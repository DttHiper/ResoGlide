import { output, type Axes } from "./math.ts";
import type { GpuStatus } from "./setupState.ts";
export type Processor = "auto" | "gpu" | "cpu";
export type HardwareStatus = {
	gpu?: GpuStatus | null;
	detected_devices: string[];
	available_providers: string[];
	accelerator_ready: boolean;
	runtime_ready: boolean;
	notes: string[];
	diagnostics: string;
};
export type Encoding = { quality: number; compression: number };
export const defaults: Encoding = { quality: 75, compression: 0 };
export type Settings = Axes &
	Encoding & {
		model: string;
		scale: number;
		format: string;
		auto: boolean;
		processor?: Processor;
		compact: boolean;
		denoise: number;
	};
export function processorOf(s: {
	auto?: boolean;
	processor?: string;
}): Processor {
	if (s.processor === "auto" || s.processor === "gpu" || s.processor === "cpu")
		return s.processor;
	return s.auto === false ? "cpu" : "auto";
}
export function processorLabel(p: Processor, tr: boolean, compact = false) {
	if (p === "gpu") return "GPU + CPU";
	if (p === "cpu") return compact ? "CPU" : tr ? "Yalnızca CPU" : "CPU only";
	return compact ? (tr ? "Oto" : "Auto") : tr ? "Otomatik" : "Automatic";
}
export function processorHint(p: Processor, tr: boolean) {
	if (p === "gpu")
		return tr
			? "Uyumlu GPU hızlandırmasını yeğler, gerekirse CPU’ya geçer."
			: "Prefers compatible GPU acceleration with CPU fallback.";
	if (p === "cpu")
		return tr
			? "GPU sağlayıcılarını kaydetmeden yalnızca CPU kullanır."
			: "Uses CPU without registering GPU providers.";
	return tr
		? "Doğrulanmış yürütme stratejisini seçer."
		: "Selects the verified execution strategy.";
}
export type Job = {
	attempt: number;
	review: boolean;
	id: number;
	name: string;
	w: number;
	h: number;
	alpha: boolean;
	gif: boolean;
	frames: number;
	state: "pending" | "processing" | "failed" | "cancelled" | "completed";
	settings: Settings;
	custom: boolean;
	error: string;
	output: string;
	provider: string;
	done: number;
	total: number;
	elapsed: number;
	first: number;
	inferred: number;
	tiles: number;
	stopping: boolean;
};
export type Queue = {
	version: number;
	problem: string | null;
	recovered: boolean;
	unsaved: boolean;
	running: boolean;
	shared: Settings;
	jobs: Job[];
	destination: string | null;
};
export type Edit =
	| { type: "configure"; id?: number; settings?: Settings }
	| { type: "move"; id: number; up: boolean }
	| { type: "retry" | "remove"; id: number }
	| { type: "cancel"; id?: number }
	| { type: "clear" | "archive" };

export function newer(current: Queue, update: Queue) {
	return update.version > current.version ? update : current;
}
export function formatOf(j: Job) {
	return j.settings.format === "auto"
		? j.gif
			? "gif"
			: j.frames
				? "webp"
				: "png"
		: j.settings.format;
}
export function issue(j: Job) {
	const f = formatOf(j);
	if (
		j.frames
			? !["gif", "webp"].includes(f)
			: f === "gif" || (["jpg", "bmp"].includes(f) && j.alpha)
	)
		return "batch_format:";
	if (!output(j.w, j.h, j.settings.scale, j.settings, j.frames).valid)
		return j.settings.width != null || j.settings.height != null
			? "output_size:"
			: "batch_limit:";
	return "";
}
// Report settled files separately from the active fraction. Failed or
// cancelled jobs consume no future work and never count as successful exports.
export function summary(jobs: Job[]) {
	const active = jobs.find((j) => j.state === "processing");
	const pending = jobs.filter((j) => j.state === "pending");
	const completed = jobs.filter((j) => j.state === "completed");
	const settled = jobs.length - pending.length - Number(!!active);
	const fraction = active ? active.done / active.total : 0;
	const samples = active?.done ? [...completed, active] : completed;
	// Exclude graph setup and the first tile from steady-state throughput.
	const rates = new Map<string, { ms: number; tiles: number }>();
	const key = (j: Job) => `${j.settings.model}:${processorOf(j.settings)}`;
	let ms = 0,
		tiles = 0;
	for (const j of samples) {
		const n = Math.min(j.done, j.tiles) - 1;
		if (n < 1) continue;
		const time = j.inferred - j.first;
		const r = rates.get(key(j)) ?? { ms: 0, tiles: 0 };
		r.ms += time;
		r.tiles += n;
		rates.set(key(j), r);
		ms += time;
		tiles += n;
	}
	function estimate(j: Job) {
		if (j.stopping) return 0;
		if (j.done >= j.tiles) {
			const encoded = j.done - j.tiles;
			return encoded
				? ((j.elapsed - j.inferred) * (j.total - j.done)) / encoded
				: 0;
		}
		const rate = rates.get(key(j)) ?? { ms, tiles };
		if (rate.tiles) return (rate.ms * (j.tiles - j.done)) / rate.tiles;
		// Short jobs have no second tile. Estimate them only from completed peers.
		const peers = completed.filter(
			(c) => key(c) === key(j) && c.tiles === j.tiles,
		);
		return peers.length
			? peers.reduce((sum, c) => sum + c.elapsed, 0) / peers.length
			: 0;
	}
	const left = active ? estimate(active) : 0;
	return {
		pending,
		active,
		completed,
		settled,
		value: settled + fraction,
		seconds: Math.ceil(
			(left + pending.reduce((s, j) => s + estimate(j), 0)) / 1000,
		),
		current: Math.ceil(left / 1000),
	};
}

export function blocksUpdate(q: Queue) {
	return (
		!!q.problem ||
		q.unsaved ||
		q.running ||
		q.jobs.some(
			(j) => j.review || j.state === "pending" || j.state === "processing",
		)
	);
}
