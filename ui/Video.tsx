import { useState, useRef, useEffect } from "react";
import { Pause, Play, Volume2, VolumeX } from "lucide-react";
import type { Translate } from "./Viewer";
import {
	type Clip,
	type Plan,
	clock,
	canDouble,
	rateLabel,
	durationLabel,
} from "./videoPlan";

export function VideoOptions({
	v,
	p,
	rifeReady,
	manageModels,
	change,
	t,
}: {
	v: Clip;
	p: Plan;
	rifeReady: boolean;
	manageModels: () => void;
	change: (p: Plan) => void;
	t: Translate;
}) {
	const target = canDouble(v) ? 0 : Math.max(60, Math.floor(v.fps) + 1);
	return (
		<>
			<div className="clip-meta">
				<div>
					<strong>{rateLabel(v.fps)} FPS</strong> · {v.mode}
					<span className="duration" title={t("Duration", "Süre")}>
						{v.duration == null ? "—" : durationLabel(v.duration)}
					</span>
				</div>
				<details>
					<summary>
						{v.codec.toUpperCase()} · {t("Audio", "Ses")} ({v.audio.length}) ·
						FFmpeg {v.ffmpeg}
					</summary>
					{v.audio.map((a) => (
						<small key={a}>
							{a.replace(/ und$/, "").replace(" ch", t(" ch", " kanal"))}
						</small>
					))}
					<small>
						{t("Decode candidates", "Çözme adayları")} ·{" "}
						{v.decoders.concat("CPU").join(", ")}
					</small>
					<small>{t("Encoder candidates", "Kodlama adayları")}</small>
					{v.formats.map((f) => (
						<small key={f.ext}>
							{f.ext.toUpperCase()} ·{" "}
							{f.candidates.concat(f.encoder).join(", ")}
						</small>
					))}
				</details>
			</div>
			<div className="clip-options">
				<label>
					{t("Processing", "İşlem")}
					<select
						value={!p.spatial ? "motion" : p.target === null ? "ai" : "both"}
						onChange={(e) =>
							change({
								...p,
								spatial: e.target.value !== "motion",
								target: e.target.value === "ai" ? null : (p.target ?? target),
							})
						}
					>
						<option value="ai">
							{t("AI enhancement", "Yapay zekâ ile iyileştirme")}
						</option>
						<option value="motion" disabled={v.fps >= 120}>
							{t("Interpolation", "Ara kare üretimi")}
						</option>
						<option value="both" disabled={v.fps >= 120}>
							{t("AI + interpolation", "Yapay zekâ + ara kare")}
						</option>
					</select>
				</label>
				{p.target !== null && (
					<>
						<label>
							FPS
							<select
								value={p.target === 0 ? "double" : "target"}
								onChange={(e) =>
									change({
										...p,
										target:
											e.target.value === "double"
												? 0
												: Math.max(60, Math.floor(v.fps) + 1),
									})
								}
							>
								{canDouble(v) && (
									<option value="double">
										2× · {rateLabel(v.fps * 2)} FPS
									</option>
								)}
								<option value="target">{t("Target", "Hedef")}</option>
							</select>
						</label>
						{p.target !== 0 && (
							<label className="target-rate">
								{t("Target FPS", "Hedef FPS")}
								<input
									type="number"
									min={Math.floor(v.fps) + 1}
									max={120}
									value={p.target < 0 ? "" : p.target}
									onChange={(e) =>
										change({ ...p, target: +e.target.value || -1 })
									}
								/>
							</label>
						)}
						<label>
							{t("Method", "Yöntem")}
							<select
								value={p.rife && rifeReady ? "rife" : "cpu"}
								onChange={(e) =>
									change({
										...p,
										rife: e.target.value === "rife",
									})
								}
							>
								<option value="rife" disabled={!rifeReady}>
									{rifeReady
										? t("AI · RIFE v4.25 Lite", "Yapay zekâ · RIFE v4.25 Lite")
										: t(
												"AI · RIFE v4.25 Lite (not installed)",
												"Yapay zekâ · RIFE v4.25 Lite (kurulu değil)",
											)}
								</option>
								<option value="cpu">
									{t("Classic · CPU motion", "Klasik · CPU hareket")}
								</option>
							</select>
						</label>
						{!rifeReady && (
							<button
								type="button"
								className="manage-batch"
								onClick={manageModels}
							>
								{t("Install RIFE model", "RIFE modelini kur")}
							</button>
						)}
						<small>
							{p.rife && rifeReady
								? t(
										"Optical-flow AI frame generation with CPU fallback",
										"Optik akış tabanlı yapay zekâ ara kare üretimi",
									)
								: t(
										"Conventional CPU motion compensation",
										"Klasik hareket dengeleme · CPU",
									)}
						</small>
					</>
				)}
			</div>
		</>
	);
}

export function useClip(
	before: string,
	after: string,
	busy: boolean,
	t: Translate,
	cut: number,
) {
	const a = useRef<HTMLVideoElement>(null),
		b = useRef<HTMLVideoElement>(null);
	const [playing, play] = useState(false),
		[muted, mute] = useState(true),
		[volume, setVolume] = useState(100),
		[time, seek] = useState(0),
		[end, duration] = useState(0),
		[failed, fail] = useState(false),
		[noCompare, disable] = useState(false);
	useEffect(() => {
		if (busy) {
			a.current?.pause();
			b.current?.pause();
		}
	}, [busy]);
	useEffect(() => {
		if (!playing || !after || noCompare) return;
		const timer = setInterval(() => {
			const x = a.current,
				y = b.current;
			if (
				x &&
				y &&
				y.readyState >= 2 &&
				!y.seeking &&
				Math.abs(x.currentTime - y.currentTime) > 0.06
			)
				y.currentTime = x.currentTime;
		}, 100);
		return () => clearInterval(timer);
	}, [playing, after, noCompare]);
	const [blocked, setBlocked] = useState(false);
	const level = muted ? 0 : volume;
	const percent = t(`${level}%`, `%${level}`);
	const sound = muted ? t("Unmute", "Sesi aç") : t("Mute", "Sesi kapat");
	const compare = !!after && !noCompare && !failed;
	const picture = (
		<>
			<video
				ref={a}
				src={before}
				muted={muted}
				playsInline
				preload="metadata"
				aria-label={t("Original", "Özgün")}
				onError={() => fail(true)}
				onLoadedMetadata={(e) =>
					duration(
						Number.isFinite(e.currentTarget.duration)
							? e.currentTarget.duration
							: 0,
					)
				}
				onTimeUpdate={(e) => seek(e.currentTarget.currentTime)}
				onSeeked={(e) => {
					if (b.current) b.current.currentTime = e.currentTarget.currentTime;
				}}
				onPlay={() => {
					setBlocked(false);
					play(true);
				}}
				onPause={() => {
					play(false);
					b.current?.pause();
				}}
			/>
			{compare && (
				<video
					ref={b}
					src={after}
					playsInline
					muted
					preload="metadata"
					aria-label={t("Result", "Sonuç")}
					style={{ clipPath: `inset(0 0 0 ${cut}%)` }}
					onError={() => disable(true)}
				/>
			)}
		</>
	);
	const controls = (
		<div className="playback clip">
			{failed ? (
				<div role="alert">
					{t(
						"WebView cannot play this clip. Processing is still available.",
						"WebView bu videoyu oynatamıyor. İşleme devam edebilirsin.",
					)}
				</div>
			) : (
				<>
					<button
						type="button"
						disabled={busy}
						aria-label={playing ? t("Pause", "Duraklat") : t("Play", "Oynat")}
						onClick={() => {
							const x = a.current,
								y = b.current;
							if (!x) return;
							if (!x.paused) {
								x.pause();
								return;
							}
							if (x.ended) x.currentTime = 0;
							void x.play().catch(() => {
								if (x.error) fail(true);
								else if (!busy) setBlocked(true);
							});
							if (y) {
								y.currentTime = x.currentTime;
								void y.play().catch(() => {
									if (!x.paused) disable(true);
								});
							}
						}}
					>
						{playing ? <Pause /> : <Play />}
					</button>
					<input
						aria-label={t("Seek", "Konum")}
						type="range"
						min={0}
						max={end}
						step="any"
						value={time}
						onChange={(e) => {
							const n = +e.target.value;
							seek(n);
							if (a.current) a.current.currentTime = n;
							if (b.current) b.current.currentTime = n;
						}}
					/>
					<span>
						{clock(time)} / {clock(end)}
					</span>
					<div className="clip-volume">
						<button
							type="button"
							aria-label={sound}
							title={sound}
							onClick={() => mute(!muted)}
						>
							{muted ? <VolumeX /> : <Volume2 />}
						</button>
						<input
							type="range"
							aria-label={t("Preview volume", "Önizleme ses düzeyi")}
							aria-valuetext={percent}
							min={0}
							max={100}
							step={1}
							value={level}
							onChange={(e) => {
								const next = e.currentTarget.valueAsNumber;
								if (next > 0) {
									if (a.current) a.current.volume = next / 100;
									setVolume(next);
								}
								mute(next === 0);
							}}
						/>
						<span aria-hidden="true">{percent}</span>
					</div>
					{blocked && (
						<div role="alert">
							{t(
								"Playback blocked. Press Play to retry.",
								"Oynatma engellendi. Tekrar oynatmayı dene.",
							)}
						</div>
					)}
					{noCompare && (
						<div role="alert">
							{t(
								"Output preview unavailable",
								"Çıktı önizlemesi desteklenmiyor",
							)}
						</div>
					)}
				</>
			)}
		</div>
	);
	return { picture, controls, compare };
}
