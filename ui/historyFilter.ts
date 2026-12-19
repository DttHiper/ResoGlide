import type { Settings } from "./queue";

export type Entry = {
	id: string;
	start: number;
	end: number;
	elapsed: number;
	source: string;
	output: string | null;
	w: number;
	h: number;
	batch: boolean;
	frames: number;
	gif: boolean;
	settings: Settings;
	state: "completed" | "failed" | "cancelled";
};

export function filterHistory(
	records: Entry[],
	query: string,
	filter: string,
	sort: string,
	tr: boolean,
) {
	const locale = tr ? "tr" : "en";
	const needle = query.trim().toLocaleLowerCase(locale);
	const name = (r: Entry) => r.source.split(/[\\/]/).pop() ?? r.source;
	const collator = new Intl.Collator(locale, {
		numeric: true,
		sensitivity: "base",
	});
	return records
		.filter(
			(r) =>
				(!filter ||
					r.state === filter ||
					(r.batch ? "batch" : "single") === filter ||
					(["mp4", "mov", "webm"].includes(r.settings.format)
						? "video"
						: r.frames
							? "animation"
							: "still") === filter) &&
				[r.source, r.output, r.settings.model, r.settings.format].some((v) =>
					v?.toLocaleLowerCase(locale).includes(needle),
				),
		)
		.sort((a, b) =>
			sort === "name"
				? collator.compare(name(a), name(b))
				: sort === "duration"
					? b.elapsed - a.elapsed
					: sort === "oldest"
						? a.end - b.end
						: b.end - a.end,
		);
}
