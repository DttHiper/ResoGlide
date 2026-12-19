import { useClip } from "./Video";
import { usePlayback, type Track } from "./Playback";
import { useState, useRef, useEffect } from "react";
import { Minus, Plus, Maximize, ChevronsLeftRight } from "lucide-react";
import { anchored, zoomBy, wheel, fit, clamp } from "./math";
export type Translate = (en: string, tr: string) => string;
export function Viewer({
	track,
	video,
	busy,
	before,
	after,
	w,
	h,
	t,
}: {
	track: Track;
	video?: boolean;
	busy: boolean;
	before: string;
	after: string;
	w: number;
	h: number;
	t: Translate;
}) {
	const { pair, controls } = usePlayback(track, busy, Boolean(after), t);
	const area = useRef<HTMLDivElement>(null);
	const [size, setSize] = useState([0, 0]);
	const [zoom, setZoom] = useState(0);
	const [split, setSplit] = useState(50);
	const [pan, setPan] = useState([0, 0]);
	const drag = useRef<number[]>([]);
	useEffect(() => {
		const observer = new ResizeObserver(([e]) =>
			setSize([e.contentRect.width, e.contentRect.height]),
		);
		if (area.current) observer.observe(area.current);
		return () => observer.disconnect();
	}, []);
	const z = zoom || fit(w, h, size[0], size[1]);
	const width = w * z,
		height = h * z;
	const x = clamp(pan[0], Math.max(0, (width - size[0]) / 2 + 24)),
		y = clamp(pan[1], Math.max(0, (height - size[1]) / 2 + 24));
	const cut =
		(((size[0] * split) / 100 - (size[0] - width) / 2 - x) / width) * 100;
	const clip = useClip(before, after, busy, t, cut);
	const latest = useRef({ x, y, z, size });
	latest.current = { x, y, z, size };
	useEffect(() => {
		const el = area.current;
		if (!el) return;
		let raf = 0,
			dx = 0,
			dy = 0,
			delta = 0,
			ax = 0,
			ay = 0,
			scale = 0,
			panUntil = 0;
		function flush() {
			const { x, y, z, size } = latest.current;
			const next = zoomBy(z, delta, fit(w, h, size[0], size[1]));
			if (delta) setZoom(next);
			setPan([anchored(x - dx, ax, next / z), anchored(y - dy, ay, next / z)]);
			dx = dy = delta = raf = 0;
		}
		const queue = (e: MouseEvent, log: number) => {
			const r = el.getBoundingClientRect();
			ax = Number.isFinite(e.clientX) ? e.clientX - r.left - r.width / 2 : 0;
			ay = Number.isFinite(e.clientY) ? e.clientY - r.top - r.height / 2 : 0;
			delta += log;
			if (!raf) raf = requestAnimationFrame(flush);
		};
		const scroll = (e: WheelEvent) => {
			e.preventDefault();
			if (scale) return;
			const step = wheel(
				e.deltaY,
				e.deltaX,
				e.deltaMode,
				e.ctrlKey || e.metaKey,
				e.timeStamp < panUntil,
			);
			// Momentum in a precision scroll can pass through a wheel-sized delta.
			if (step.dx || step.dy) panUntil = e.timeStamp + 160;
			dx += step.dx;
			dy += step.dy;
			queue(e, step.log);
		};
		const gesture = (event: Event) => {
			event.preventDefault();
			const e = event as MouseEvent & { scale: number };
			if (e.type === "gestureend") {
				scale = 0;
				return;
			}
			if (e.type === "gesturechange" && scale && e.scale > 0)
				queue(e, Math.log(e.scale / scale));
			scale = e.scale || 1;
		};
		const names = ["gesturestart", "gesturechange", "gestureend"];
		el.addEventListener("wheel", scroll, { passive: false });
		for (const name of names)
			el.addEventListener(name, gesture, { passive: false });
		return () => {
			cancelAnimationFrame(raf);
			el.removeEventListener("wheel", scroll);
			for (const name of names) el.removeEventListener(name, gesture);
		};
	}, [w, h]);
	function change(next: number) {
		setZoom(
			next === 0
				? 0
				: Math.max(
						0.01,
						Math.min(next, Math.max(16, fit(w, h, size[0], size[1]))),
					),
		);
		setPan([0, 0]);
	}
	return (
		<>
			<div
				ref={area}
				role="application"
				aria-label={t(
					"Drag or use arrow keys to pan",
					"Sürükleyerek veya yön tuşlarıyla kaydır",
				)}
				className="viewport"
				// biome-ignore lint/a11y/noNoninteractiveTabindex: Keyboard pan and zoom require focus on the interactive viewport.
				tabIndex={0}
				onKeyDown={(e) => {
					if (e.target !== e.currentTarget) return;
					const move: Record<string, number[]> = {
						ArrowLeft: [32, 0],
						ArrowRight: [-32, 0],
						ArrowUp: [0, 32],
						ArrowDown: [0, -32],
					};
					if (move[e.key]) {
						e.preventDefault();
						setPan([x + move[e.key][0], y + move[e.key][1]]);
					}
					if (e.key === "+" || e.key === "=") change(z * 1.25);
					if (e.key === "-") change(z / 1.25);
				}}
				onPointerDown={(e) => {
					if (e.target instanceof HTMLInputElement) return;
					drag.current = [e.clientX - x, e.clientY - y];
					e.currentTarget.setPointerCapture(e.pointerId);
				}}
				onPointerMove={(e) => {
					if (e.currentTarget.hasPointerCapture(e.pointerId))
						setPan([e.clientX - drag.current[0], e.clientY - drag.current[1]]);
				}}
			>
				<div
					className="picture"
					style={{
						width,
						height,
						left: (size[0] - width) / 2 + x,
						top: (size[1] - height) / 2 + y,
					}}
				>
					{video ? (
						clip.picture
					) : (
						<>
							{" "}
							<img
								draggable={false}
								src={pair?.before || before}
								style={
									after
										? {
												clipPath: `inset(0 ${100 - cut}% 0 0)`,
											}
										: undefined
								}
								alt={t("Original", "Özgün")}
							/>
							{after && (
								<img
									draggable={false}
									src={pair?.after || after}
									alt={t("Enhanced", "İyileştirilmiş")}
									style={{
										clipPath: `inset(0 0 0 ${cut}%)`,
									}}
								/>
							)}
						</>
					)}
				</div>
				{(video ? clip.compare : after) && (
					<>
						<span className="tag">{t("Before", "Önce")}</span>
						<span className="tag right">{t("After", "Sonra")}</span>
						<div className="divider" style={{ left: `${split}%` }}>
							<ChevronsLeftRight />
						</div>
						<input
							className="split"
							aria-label={t("Before and after split", "Önce ve sonra ayracı")}
							type="range"
							min="0"
							max="100"
							value={split}
							onChange={(e) => setSplit(+e.target.value)}
						/>
					</>
				)}
			</div>
			<div className={video || controls ? "transport" : "zoom-only"}>
				{video ? clip.controls : controls}
				<div className="zoom">
					<button
						type="button"
						title={t("Zoom out", "Uzaklaştır")}
						onClick={() => change(z / 1.25)}
					>
						<Minus />
					</button>
					<button
						type="button"
						title={t("Actual size", "Gerçek boyut")}
						onClick={() => change(1)}
					>
						{Math.round(z * 100)}%
					</button>
					<button
						type="button"
						title={t("Zoom in", "Yakınlaştır")}
						onClick={() => change(z * 1.25)}
					>
						<Plus />
					</button>
					<button type="button" onClick={() => change(0)}>
						<Maximize />
						{t("Fit", "Sığdır")}
					</button>
				</div>
			</div>
		</>
	);
}
