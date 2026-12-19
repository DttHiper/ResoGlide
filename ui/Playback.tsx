import { invoke } from "@tauri-apps/api/core";
import { useEffect, useRef, useState } from "react";
import { Play, Pause, SkipBack } from "lucide-react";
import { timeline } from "./math";
import type { Translate } from "./Viewer";

export type Track = { delays: number[]; plays: number; gif: boolean };
type Pair = { index: number; before: string; after: string };
function release(pair?: Pair) {
	if (pair) {
		URL.revokeObjectURL(pair.before);
		if (pair.after) URL.revokeObjectURL(pair.after);
	}
}
async function load(index: number, compare: boolean) {
	const data = await invoke<ArrayBuffer>("frame_pair", { index, compare });
	const mid = 4 + new DataView(data).getUint32(0, true);
	const url = (bytes: ArrayBuffer) =>
		URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
	const pair = {
		index,
		before: url(data.slice(4, mid)),
		after: compare ? url(data.slice(mid)) : "",
	};
	try {
		await Promise.all(
			[pair.before, pair.after].filter(Boolean).map((src) => {
				const img = new Image();
				img.src = src;
				return img.decode();
			}),
		);
		return pair;
	} catch (e) {
		release(pair);
		throw e;
	}
}

export function usePlayback(
	track: Track,
	busy: boolean,
	compare: boolean,
	t: Translate,
) {
	const { delays, plays } = track;
	const [playing, setPlaying] = useState(false);
	const [error, setError] = useState("");
	const [pair, setPair] = useState<Pair>();
	const [seek, setSeek] = useState<number | null>(null);
	const elapsed = useRef(0);
	const current = useRef(0);
	const ended = useRef(false);
	useEffect(() => () => release(pair), [pair]);
	useEffect(() => {
		if (busy) {
			setPlaying(false);
			return;
		}
		if (!delays.length) return;
		if (seek !== null) elapsed.current = seek;

		let disposed = false,
			timer = 0;
		const start = performance.now() - elapsed.current;
		const step = async () => {
			if (disposed) return;
			if (playing) elapsed.current = performance.now() - start;
			const { index, ended: finished } = timeline(
				delays,
				plays,
				elapsed.current,
			);
			if (index !== current.current) {
				try {
					const next = await load(index, compare);
					if (disposed) {
						release(next);
						return;
					}
					current.current = index;
					setPair(next);
					setError("");
				} catch (e) {
					if (!disposed) {
						setError(String(e));
						setPlaying(false);
					}
					return;
				}
			}
			if (finished) {
				ended.current = true;
				setPlaying(false);
			} else if (playing) timer = requestAnimationFrame(step);
		};
		// Coalesce rapid timeline scrubbing before requesting a decoded pair.
		timer = requestAnimationFrame(step);
		return () => {
			disposed = true;
			cancelAnimationFrame(timer);
		};
	}, [busy, compare, delays, plays, playing, seek]);
	function jump(index: number) {
		setPlaying(false);
		elapsed.current = delays
			.slice(0, index)
			.reduce((a, b) => a + Math.max(10, b), 0);
		ended.current = false;
		setSeek(elapsed.current);
	}
	const index = pair?.index ?? 0;
	const controls = delays.length > 0 && (
		<div className="playback">
			<button
				type="button"
				disabled={busy}
				title={t("First frame", "İlk kare")}
				onClick={() => jump(0)}
			>
				<SkipBack />
			</button>
			<button
				type="button"
				disabled={busy}
				title={playing ? t("Pause", "Duraklat") : t("Play", "Oynat")}
				onClick={() => {
					if (ended.current) jump(0);
					setSeek(null);
					setPlaying(!playing);
				}}
			>
				{playing ? <Pause /> : <Play />}
			</button>
			<input
				type="range"
				aria-label={t("Frame", "Kare")}
				min={0}
				max={delays.length - 1}
				value={index}
				disabled={busy}
				onChange={(e) => jump(+e.target.value)}
			/>
			<span>
				{index + 1}/{delays.length} · {delays[index]} ms
			</span>
			{error && <small role="alert">{error}</small>}
		</div>
	);
	return { pair, controls };
}
