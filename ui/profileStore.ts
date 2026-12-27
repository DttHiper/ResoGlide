import { processorOf, type Settings } from "./queue.ts";
import { edited, videoModes, type Plan } from "./videoPlan.ts";

export type ProfileKind = "still" | "animation" | "batch" | "video";
export type Profile = {
	name: string;
	kind: ProfileKind;
	settings: Settings;
	plan?: Plan;
};
const formats = {
	still: ["png", "webp", "jpg", "bmp"],
	animation: ["gif", "webp"],
	video: ["mp4", "mov", "webm"],
	batch: ["auto", "png", "webp", "jpg", "bmp", "gif"],
};
const maxCount = 50;
function requireValid(ok: boolean) {
	if (!ok) throw new Error("invalid");
}
// Build each persisted object from a whitelist. Timelines and power actions
// refer to one export only, even when the settings came from a queue entry.
export function makeProfile(
	name: string,
	kind: ProfileKind,
	s: Settings,
	plan?: Plan,
): Profile {
	const label = name.trim();
	requireValid(
		label.length > 0 && label.length <= 48 && !/[\r\n\t]/.test(label),
	);
	requireValid(
		Object.hasOwn(formats, kind) && formats[kind].includes(s.format),
	);
	const {
		model,
		scale,
		width,
		height,
		quality,
		compression,
		compact,
		format,
		denoise,
	} = s;
	requireValid([2, 4].includes(scale) && !(model === "x2plus" && scale !== 2));
	requireValid(
		[width, height].every(
			(n) => n === null || (Number.isInteger(n) && n >= 1 && n <= 16383),
		),
	);
	requireValid(
		[50, 65, 75, 85, 90, 95, 100].includes(quality) &&
			[0, 1, 2].includes(compression) &&
			[0, 1, 2].includes(denoise),
	);
	requireValid(
		typeof compact === "boolean" &&
			typeof s.auto === "boolean" &&
			(s.processor === undefined ||
				["auto", "cpu", "gpu"].includes(s.processor)),
	);
	const processor = processorOf(s);
	const profile: Profile = {
		name: label,
		kind,
		settings: {
			model,
			scale,
			width,
			height,
			quality,
			compression,
			compact,
			format,
			denoise,
			processor,
			auto: processor !== "cpu",
		},
	};
	if (kind === "video" && plan) {
		const { target, software, spatial, copy } = plan;
		const slow = plan.slow ?? 1;
		requireValid(videoModes.some((m) => m.id === model));
		requireValid(
			[software, spatial, copy].every((x) => typeof x === "boolean") &&
				[1, 2, 4, 8].includes(slow),
		);
		requireValid(
			target === null ||
				(Number.isInteger(target) && target >= 0 && target <= 120),
		);
		requireValid(slow === 1 || (!copy && target !== 0));
		profile.plan = { target, software, spatial, copy, slow };
	} else {
		requireValid(
			kind !== "video" && ["anime", "x2plus", "x4plus"].includes(model),
		);
	}
	return profile;
}
export function profilePlan(saved: Plan, current: Plan): Plan {
	const plan = {
		...saved,
		startMs: current.startMs ?? 0,
		endMs: current.endMs ?? null,
	};
	return { ...plan, copy: saved.copy && !edited(plan) };
}
export function addProfile(list: Profile[], profile: Profile) {
	if (list.length >= maxCount) throw new Error("limit");
	if (
		list.some(
			(p) =>
				p.kind === profile.kind &&
				p.name.toLowerCase() === profile.name.toLowerCase(),
		)
	)
		throw new Error("duplicate");
	return [...list, profile];
}
export function readProfiles(raw: string | null): Profile[] {
	if (raw === null) return [];
	requireValid(raw.length <= 65536);
	const data = JSON.parse(raw);
	if (!Array.isArray(data) || data.length > maxCount)
		throw new Error("invalid");
	return data.reduce<Profile[]>(
		(list, p) =>
			addProfile(list, makeProfile(p.name, p.kind, p.settings, p.plan)),
		[],
	);
}
