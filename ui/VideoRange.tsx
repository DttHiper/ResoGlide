import { useId, useState } from "react";
import { RotateCcw } from "lucide-react";
import type { Translate } from "./Viewer";
import {
	type Clip,
	type Plan,
	durationLabel,
	edited,
	editIssue,
	outputDuration,
	parseTime,
	trimmed,
} from "./videoPlan";

function TimeField({
	t,
	label,
	mark,
	value,
	fallback,
	onChange,
	position,
	hint,
	invalid,
}: {
	t: Translate;
	label: string;
	mark: string;
	value: number | null;
	fallback: number | null;
	onChange: (value: number | null) => void;
	position: { current: number };
	hint: string;
	invalid: boolean;
}) {
	const [draft, setDraft] = useState<string>();
	const [touched, touch] = useState(false);
	const text = value ?? fallback;
	const id = useId();
	return (
		<div>
			<label htmlFor={id}>{label}</label>
			<input
				type="text"
				name={id}
				id={id}
				autoComplete="off"
				spellCheck={false}
				aria-describedby={hint}
				aria-invalid={touched && invalid}
				value={
					draft !== undefined &&
					(draft === ""
						? value === null || value === 0
						: parseTime(draft) === value ||
							(value === null && parseTime(draft) === fallback))
						? draft
						: text == null
							? ""
							: durationLabel(text / 1000)
				}
				placeholder={t("End", "Son")}
				onChange={(e) => {
					const text = e.currentTarget.value;
					setDraft(text);
					touch(false);
					onChange(text ? parseTime(text) : null);
				}}
				onFocus={(e) => e.currentTarget.select()}
				onBlur={() => {
					touch(true);
					if (value == null || value >= 0) setDraft(undefined);
				}}
			/>
			<button
				type="button"
				title={mark}
				aria-label={mark}
				onClick={() => {
					touch(true);
					setDraft(undefined);
					onChange(Math.round(position.current * 1000));
				}}
			>
				{t("Use playhead", "Konumu al")}
			</button>
		</div>
	);
}

export function VideoRange({
	v,
	p,
	t,
	position,
	change,
}: {
	v: Clip;
	p: Plan;
	t: Translate;
	position: { current: number };
	change: (next: Plan) => void;
}) {
	const start = p.startMs ?? 0;
	const full = v.duration == null ? null : Math.round(v.duration * 1000);
	const end = p.endMs ?? null;
	const duration = outputDuration(v, p);
	const hint = useId();
	const issue = editIssue(v, p);
	const only = !p.spatial && p.target === null && (p.slow ?? 1) === 1;
	function update(startMs: number, endMs: number | null) {
		const next = { ...p, startMs, endMs };
		change({ ...next, copy: !edited(next) && p.copy });
	}
	const props = { position, t, hint, invalid: issue === "range" };
	return (
		<details
			className="video-range"
			key={only ? "cut" : "range"}
			open={only || undefined}
		>
			<summary>
				{t("Trim video", "Videoyu kırp")}
				<span>
					{issue === "range"
						? t("Check range", "Aralığı kontrol et")
						: trimmed(p) && duration != null
							? durationLabel(duration / (p.slow ?? 1))
							: t("Full video", "Tüm video")}
				</span>
			</summary>
			<div className="range-fields">
				<TimeField
					{...props}
					label={t("Start", "Başlangıç")}
					mark={t(
						"Set start at playhead",
						"Başlangıcı oynatma konumuna ayarla",
					)}
					value={p.startMs ?? null}
					fallback={0}
					onChange={(ms) => update(ms ?? 0, end)}
				/>
				<TimeField
					{...props}
					label={t("End", "Bitiş")}
					mark={t("Set end at playhead", "Bitişi oynatma konumuna ayarla")}
					value={end}
					fallback={full}
					onChange={(ms) => update(start, ms === full ? null : ms)}
				/>
			</div>
			{full != null && full > 0 && issue !== "range" && (
				<div className="range-track" aria-hidden="true">
					<span
						style={{
							marginLeft: `${(100 * start) / full}%`,
							width: `${(100 * ((end ?? full) - start)) / full}%`,
						}}
					/>
				</div>
			)}
			<small id={hint}>
				{t(
					"Use seconds or a time like 01:23.456. The end is excluded.",
					"Saniye veya 01:23.456 gibi bir süre gir. Bitiş anı hariçtir.",
				)}
			</small>
			{trimmed(p) && (
				<button type="button" onClick={() => update(0, null)}>
					<RotateCcw />
					{t("Reset range", "Aralığı sıfırla")}
				</button>
			)}
		</details>
	);
}
