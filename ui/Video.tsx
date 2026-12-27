import { useState, useRef, useEffect, useCallback } from "react";
import { Pause, Play, Volume2, VolumeX } from "lucide-react";
import { VideoRange } from "./VideoRange";
import type { Translate } from "./Viewer";
import {
	type Clip,
	type Plan,
	type Timeline,
	sourcePosition,
	editIssue,
	edited,
	outputDuration,
	slowFactors,
	needsRife,
	validRate,
	canDouble,
	rateLabel,
	durationLabel,
} from "./videoPlan";

export function SubtitleTracks({
	tracks,
	format,
	saveSubtitle,
	t,
}: {
	tracks: Clip["subtitles"];
	format: string;
	saveSubtitle: (i: number) => void;
	t: Translate;
}) {
	return (
		<>
			{tracks.map((sub) => (
				<div key={sub.index}>
					<small>
						#{sub.index} · {sub.language ?? "—"} · {sub.codec}
						{sub.default && t(" · Default", " · Varsayılan")}
						{sub.forced && t(" · Forced", " · Zorunlu")}
					</small>
					{sub.formats.includes(format) ? (
						<small>{t("Included in output", "Çıktıda yer alacak")}</small>
					) : (
						<>
							<small>
								{t("Excluded from", "Dışarıda kalacak")} ·{" "}
								{format.toUpperCase()}
							</small>
							{sub.sidecar && (
								<button
									type="button"
									aria-label={`${t("Save separately", "Ayrı kaydet")} · #${sub.index} ${sub.language ?? ""} (.${sub.sidecar})`}
									onClick={() => saveSubtitle(sub.index)}
								>
									{t("Save separately", "Ayrı kaydet")} (.{sub.sidecar})
								</button>
							)}
						</>
					)}
				</div>
			))}
		</>
	);
}

export function VideoOptions({
	position,
	format,
	saveSubtitle,
	v,
	p,
	rifeReady,
	manageModels,
	change,
	t,
}: {
	format: string;
	saveSubtitle: (i: number) => void;
	v: Clip;
	position: { current: number };
	p: Plan;
	rifeReady: boolean;
	manageModels: () => void;
	change: (p: Plan) => void;
	t: Translate;
}) {
	const excluded = v.subtitles.filter(
		(sub) => !sub.formats.includes(format),
	).length;
	const slow = p.slow ?? 1;
	const minimum = Math.floor(v.fps / slow) + 1;
	const minSlow = slowFactors.find((n) => n * 120 > v.fps);
	const duration = outputDuration(v, p);
	const issue = editIssue(v, p);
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
			{v.subtitles.length > 0 && (
				<details className="recover tracks">
					<summary>
						{t("Subtitles", "Altyazılar")} · {v.subtitles.length}
						{excluded > 0 && (
							<span aria-live="polite">
								{" "}
								· {excluded} {t("excluded", "hariç")}
							</span>
						)}
					</summary>
					<SubtitleTracks
						tracks={v.subtitles}
						format={format}
						saveSubtitle={saveSubtitle}
						t={t}
					/>
				</details>
			)}
			<div className="clip-options">
				<label>
					{t("Processing", "İşlem")}
					<select
						value={
							slow > 1
								? p.spatial
									? "slowAI"
									: "slow"
								: p.target === null
									? p.spatial
										? "ai"
										: "trim"
									: p.spatial
										? "both"
										: "motion"
						}
						onChange={(e) => {
							const mode = e.target.value;
							const slowing = mode === "slow" || mode === "slowAI";
							change({
								...p,
								spatial: ["ai", "both", "slowAI"].includes(mode),
								target: slowing
									? slow > 1
										? p.target
										: v.fps > 120
											? 120
											: null
									: mode === "motion" || mode === "both"
										? slow > 1
											? target
											: (p.target ?? target)
										: null,
								slow: slowing ? Math.max(minSlow ?? 2, slow) : 1,
								copy: !slowing && p.copy,
							});
						}}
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
						<option value="slow" disabled={!minSlow}>
							{t("Slow motion", "Ağır çekim")}
						</option>
						<option value="slowAI" disabled={!minSlow}>
							{t("AI + slow motion", "Yapay zekâ + ağır çekim")}
						</option>
						<option value="trim">{t("Trim only", "Yalnızca kırp")}</option>
					</select>
				</label>
				{slow > 1 && (
					<fieldset className="slow-options">
						<legend>{t("Slow down by", "Yavaşlatma")}</legend>
						{slowFactors.map((factor) => (
							<button
								type="button"
								key={factor}
								disabled={factor * 120 <= v.fps}
								aria-pressed={slow === factor}
								onClick={() => change({ ...p, slow: factor })}
							>
								{factor}×
							</button>
						))}
					</fieldset>
				)}
				{needsRife(p) && (
					<>
						<label>
							{t("Output FPS", "Çıktı FPS")}
							<select
								value={
									p.target === null
										? "original"
										: p.target === 0
											? "double"
											: "target"
								}
								onChange={(e) =>
									change({
										...p,
										target:
											e.target.value === "original"
												? null
												: e.target.value === "double"
													? 0
													: Math.min(120, Math.max(60, minimum)),
									})
								}
							>
								{slow > 1 ? (
									<option value="original" disabled={v.fps > 120}>
										{t("Original", "Özgün")} · {rateLabel(v.fps)} FPS
									</option>
								) : (
									canDouble(v) && (
										<option value="double">
											2× · {rateLabel(v.fps * 2)} FPS
										</option>
									)
								)}
								<option value="target">{t("Target", "Hedef")}</option>
							</select>
						</label>
						{p.target !== null && p.target !== 0 && (
							<label className="target-rate">
								{t("Target FPS", "Hedef FPS")}
								<input
									type="number"
									min={minimum}
									max={120}
									aria-invalid={!validRate(v, p)}
									value={p.target < 0 ? "" : p.target}
									onChange={(e) =>
										change({ ...p, target: +e.target.value || -1 })
									}
								/>
							</label>
						)}
						{!validRate(v, p) && (
							<small role="status" className="edit-hint">
								{t(
									`Choose a whole frame rate from ${minimum} to 120 FPS.`,
									`${minimum} ile 120 FPS arasında tam sayı gir.`,
								)}
							</small>
						)}
						<small>RIFE v4.25 Lite</small>
						{!rifeReady && (
							<button
								type="button"
								className="manage-batch"
								onClick={manageModels}
							>
								{t("Install RIFE model", "RIFE modelini kur")}
							</button>
						)}
					</>
				)}
			</div>
			<VideoRange v={v} p={p} change={change} position={position} t={t} />
			{issue ? (
				<small className="edit-hint" role="status">
					{issue === "range"
						? t(
								"Set the start before the end, within the video.",
								"Başlangıç bitişten önce olmalı. İki konumu da video içinden seç.",
							)
						: issue === "duration"
							? t(
									"Output exceeds 2 hours. Shorten the range or reduce slow motion.",
									"Çıktı 2 saati geçiyor. Aralığı kısalt veya yavaşlatmayı azalt.",
								)
							: issue === "empty"
								? t("Choose the part to keep.", "Kalacak bölümü seç.")
								: t(
										"Check the speed and audio settings.",
										"Hız ve ses ayarlarını kontrol et.",
									)}
				</small>
			) : (
				edited(p) &&
				duration != null && (
					<small className="edit-hint">
						{t("Output duration", "Çıktı süresi")} · {durationLabel(duration)}
					</small>
				)
			)}
		</>
	);
}

export function useClip(
	before: string,
	after: string,
	busy: boolean,
	t: Translate,
	cut: number,
	qualityCut: number,
	third?: string,
	position?: { current: number },
	initialTime = 0,
	timeline?: Timeline,
	sampleOffset = 0,
) {
	// Use the exported clip as the clock (and audio) for edits. Seeking the
	// original avoids relying on unsupported 1/8 playback rates in WebViews.
	const edit = timeline && edited(timeline) && after ? timeline : undefined;
	const slowed = !!edit && (edit.slow ?? 1) > 1;
	const peerTime = useCallback(
		(time: number) => (edit ? sourcePosition(time, edit) : time),
		[edit],
	);
	function recordTime(time: number) {
		if (position) position.current = sampleOffset + peerTime(time);
		seek(time);
	}
	const a = useRef<HTMLVideoElement>(null),
		b = useRef<HTMLVideoElement>(null),
		c = useRef<HTMLVideoElement>(null);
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
			c.current?.pause();
		}
	}, [busy]);
	useEffect(() => {
		if (!playing || !after || noCompare) return;
		const timer = setInterval(
			() => {
				const x = a.current;
				for (const y of [b.current, c.current]) {
					if (
						x &&
						y &&
						y.readyState >= 2 &&
						!y.seeking &&
						Math.abs(peerTime(x.currentTime) - y.currentTime) >
							(slowed ? 0.008 : 0.04)
					)
						y.currentTime = peerTime(x.currentTime);
				}
			},
			slowed ? 40 : 100,
		);
		return () => clearInterval(timer);
	}, [playing, after, noCompare, peerTime, slowed]);
	const [blocked, setBlocked] = useState(false);
	const level = muted ? 0 : volume;
	const percent = t(`${level}%`, `%${level}`);
	const sound = muted ? t("Unmute", "Sesi aç") : t("Mute", "Sesi kapat");
	const compare = !!after && !noCompare && !failed;
	const picture = (
		<>
			<video
				ref={a}
				src={edit ? after : before}
				muted={muted}
				playsInline
				preload="metadata"
				aria-label={edit ? t("Result", "Sonuç") : t("Original", "Özgün")}
				onError={() => fail(true)}
				onLoadedMetadata={(e) => {
					if (initialTime > 0 && !edit)
						e.currentTarget.currentTime = initialTime;
					recordTime(e.currentTarget.currentTime);
					duration(
						Number.isFinite(e.currentTarget.duration)
							? e.currentTarget.duration
							: 0,
					);
				}}
				onTimeUpdate={(e) => recordTime(e.currentTarget.currentTime)}
				onSeeked={(e) => {
					recordTime(e.currentTarget.currentTime);
					for (const y of [b.current, c.current])
						if (y) y.currentTime = peerTime(e.currentTarget.currentTime);
				}}
				onPlay={() => {
					setBlocked(false);
					play(true);
				}}
				onPause={(e) => {
					recordTime(e.currentTarget.currentTime);
					play(false);
					b.current?.pause();
					c.current?.pause();
				}}
			/>
			{compare && (
				<video
					ref={b}
					src={edit ? before : after}
					onLoadedMetadata={(e) => {
						if (edit)
							e.currentTarget.currentTime = peerTime(
								a.current?.currentTime ?? 0,
							);
					}}
					playsInline
					muted
					preload="metadata"
					aria-label={
						edit
							? t("Original", "Özgün")
							: third
								? t("Fast", "Hızlı")
								: t("Result", "Sonuç")
					}
					style={{
						clipPath: edit
							? `inset(0 ${100 - cut}% 0 0)`
							: `inset(0 0 0 ${cut}%)`,
					}}
					onError={() => disable(true)}
				/>
			)}
			{compare && third && (
				<video
					ref={c}
					src={third}
					playsInline
					muted
					preload="metadata"
					aria-label={t("Quality", "Kaliteli")}
					style={{ clipPath: `inset(0 0 0 ${qualityCut}%)` }}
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
							const x = a.current;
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
							for (const y of [b.current, c.current])
								if (y) {
									y.currentTime = peerTime(x.currentTime);
									if (slowed) continue;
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
						aria-valuetext={durationLabel(time, true)}
						type="range"
						min={0}
						max={end}
						step="any"
						value={time}
						onChange={(e) => {
							const n = +e.target.value;
							recordTime(n);
							if (a.current) a.current.currentTime = n;
							for (const y of [b.current, c.current])
								if (y) y.currentTime = peerTime(n);
						}}
					/>
					<span className="clip-clock">
						{durationLabel(time, true)} / {durationLabel(end)}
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
