import type { VideoModel } from "./videoPlan";
import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Check, Download, FolderOpen, Trash2, X, Layers } from "lucide-react";
import type { Translate } from "./Viewer";
import { resourceError } from "./resources";

export type Model = {
	id: "anime" | "x2plus" | "x4plus" | "rife" | VideoModel;
	name: string;
	kind: "upscale" | "interpolation" | "video";
	scale: number;
	bytes: number;
	status: "ready" | "missing" | "invalid";
	selected: boolean;
	managed: boolean;
};
type Action = "select" | "download" | "import" | "remove";

export function Models({
	items,
	sync,
	close,
	t,
	tr,
}: {
	items: Model[];
	sync: (items: Model[]) => void;
	close: () => void;
	t: Translate;
	tr: boolean;
}) {
	const syncRef = useRef(sync);
	syncRef.current = sync;
	const dialog = useRef<HTMLDialogElement>(null);
	const [refreshing, setRefreshing] = useState(true);
	const [job, setJob] = useState<{ id: string; action: Action }>();
	const [progress, setProgress] = useState(0);
	const [removing, setRemoving] = useState("");
	const [error, setError] = useState("");
	const [stopping, setStopping] = useState(false);
	useEffect(() => {
		const el = dialog.current;
		el?.showModal();
		let active = true;
		invoke<Model[]>("models")
			.then((result) => {
				if (active) syncRef.current(result);
			})
			.catch((e) => {
				if (active) setError(resourceError(String(e), tr));
			})
			.finally(() => {
				if (active) setRefreshing(false);
			});
		return () => {
			active = false;
			el?.close();
		};
	}, [tr]);
	const descriptions = {
		anime: t(
			"For illustrations, line art and animated characters.",
			"İllüstrasyonlar, çizimler ve animasyon karakterleri için.",
		),
		x2plus: t(
			"For photographs that need twice the resolution with less processing.",
			"Daha kısa sürede iki kat büyütmek istediğin fotoğraflar için.",
		),
		x4plus: t(
			"For large photo prints and fine textures in landscapes and portraits.",
			"Büyük fotoğraf baskıları, manzara ve portrelerde ince dokular için.",
		),
		animevideov3: t(
			"Fast video upscaling for animation and line art.",
			"Hızlı mod, animasyon ve çizimler için.",
		),
		"general-x4v3": t(
			"Quality mode for general video and fine textures.",
			"Kaliteli mod, genel videolar ve ince dokular için.",
		),
		rife: t(
			"Adds frames to double the frame rate or reach a target of up to 120 FPS.",
			"Ara karelerle kare hızını iki katına veya seçtiğin değere çıkarır. Üst sınır 120 FPS.",
		),
	};
	const size = (bytes: number) =>
		`${(bytes / 1048576).toLocaleString(tr ? "tr" : "en", {
			maximumFractionDigits: 2,
		})} MiB`;
	async function run(id: string, action: Action) {
		if (job) return;
		setRemoving("");
		setJob({ id, action });
		setError("");
		setProgress(0);
		setStopping(false);
		let stop: (() => void) | undefined;
		try {
			if (action === "download" || action === "import") {
				stop = await listen<[string, number]>(
					"model-progress",
					({ payload: [model, n] }) => {
						if (model === id) setProgress(n);
					},
				);
			}
			const result = await invoke<Model[]>("manage_model", { id, action });
			sync(result);
			if (action === "select") close();
		} catch (e) {
			setError(
				String(e) === "Cancelled"
					? t("Cancelled", "İptal edildi")
					: resourceError(String(e), tr),
			);
		} finally {
			stop?.();
			setJob(undefined);
		}
	}
	function cancel() {
		setStopping(true);
		void invoke("cancel").catch((e) => {
			setStopping(false);
			setError(String(e));
		});
	}
	return (
		<dialog
			className="library"
			ref={dialog}
			aria-labelledby="models-title"
			onCancel={(e) => {
				e.preventDefault();
				if (!job) close();
			}}
		>
			<div className="library-title">
				<Layers />
				<h2 id="models-title">{t("AI models", "Yapay zekâ modelleri")}</h2>
				<button
					type="button"
					className="push"
					aria-label={t("Close", "Kapat")}
					disabled={!!job || refreshing}
					onClick={close}
				>
					<X />
				</button>
			</div>
			<div className="library-list" aria-busy={refreshing}>
				{items.map((m) => {
					const transferring =
						job?.id === m.id &&
						(job.action === "download" || job.action === "import");
					const ready = m.status === "ready";
					const active = ready && m.selected;
					return (
						<section key={m.id} className="model-row" aria-label={m.name}>
							<div className="model-copy">
								<h3>
									{m.kind !== "upscale" ? m.name : `Real-ESRGAN ${m.name}`}
								</h3>
								<p>
									{descriptions[m.id]}
									{!ready && m.kind === "video" && (
										<>
											{" "}
											{t("Import file", "İçe aktarılacak dosya")} ·{" "}
											{`realesr-${m.id}.pth`}
										</>
									)}
								</p>
								<small>
									{m.kind === "interpolation"
										? t("Video FPS · AI", "Video FPS · Yapay zekâ")
										: `${t("Native", "Doğal")} ${m.scale}×`}{" "}
									· {size(m.bytes)} ·{" "}
									{m.status === "invalid"
										? t("Verification failed", "Doğrulanamadı")
										: ready
											? t("Installed", "Kurulu")
											: t("Not installed", "Kurulu değil")}
								</small>
							</div>
							<div className="model-actions">
								{transferring ? (
									<button type="button" disabled={stopping} onClick={cancel}>
										{stopping
											? t("Cancelling…", "İptal ediliyor…")
											: t("Cancel", "İptal")}
									</button>
								) : removing === m.id ? (
									<>
										<button type="button" onClick={() => setRemoving("")}>
											{t("Keep", "Vazgeç")}
										</button>
										<button type="button" onClick={() => run(m.id, "remove")}>
											{t("Confirm removal", "Kaldırmayı onayla")}
										</button>
									</>
								) : (
									<>
										{m.managed && !active && (
											<button
												type="button"
												title={`${t("Remove", "Kaldır")} ${m.name}`}
												aria-label={`${t("Remove", "Kaldır")} ${m.name}`}
												disabled={!!job || refreshing}
												onClick={() => setRemoving(m.id)}
											>
												<Trash2 />
											</button>
										)}
										{active ? (
											<span className="chosen">
												<Check />
												{t("Selected", "Seçili")}
											</span>
										) : ready && m.kind !== "upscale" ? (
											<span className="chosen">
												<Check />
												{t("Ready", "Hazır")}
											</span>
										) : ready ? (
											<button
												type="button"
												disabled={!!job || refreshing}
												onClick={() => run(m.id, "select")}
											>
												{t("Use model", "Modeli seç")}
											</button>
										) : m.status === "missing" ? (
											<>
												<button
													type="button"
													disabled={!!job || refreshing}
													onClick={() => run(m.id, "import")}
												>
													<FolderOpen />
													{t("Import", "İçe aktar")}
												</button>
												<button
													type="button"
													className="get-model"
													disabled={!!job || refreshing}
													onClick={() => run(m.id, "download")}
												>
													<Download />
													{t("Download", "İndir")}
												</button>
											</>
										) : null}
									</>
								)}
							</div>
							{m.status === "invalid" && (
								<small className="row-note">
									{m.managed
										? t(
												"Remove the damaged copy and reinstall.",
												"Bozuk kopyayı kaldır ve modeli tekrar kur.",
											)
										: t(
												"Check the external file or RESOGLIDE_MODEL, then reopen the app.",
												"Harici dosyayı veya RESOGLIDE_MODEL ayarını kontrol edip uygulamayı yeniden aç.",
											)}
								</small>
							)}
							{transferring && (
								<div className="row-note">
									<progress
										aria-label={m.name}
										max={m.bytes}
										value={progress}
									/>
									<small role="status">
										{progress === m.bytes
											? t("Verifying…", "Doğrulanıyor…")
											: progress
												? `${size(progress)} / ${size(m.bytes)}`
												: job.action === "download"
													? t("Connecting…", "Bağlanılıyor…")
													: m.kind === "video"
														? t("Choose a .pth file", ".pth dosyası seç")
														: t("Choose an ONNX file", "ONNX dosyası seç")}
									</small>
								</div>
							)}
						</section>
					);
				})}
			</div>
			{error && <p role="alert">{error}</p>}
			<small className="model-credit">
				{t(
					"Model downloads need internet access. Your files stay on this device.",
					"Model indirmek için internet gerekir. Dosyaların cihazda kalır.",
				)}
				<br />
				Real-ESRGAN © Xintao Wang · BSD-3-Clause
				<br />
				{t("Image models", "Görsel modelleri")} · ONNX · SkillSafe
				<br />
				RIFE © Megvii / Practical-RIFE · MIT
			</small>
		</dialog>
	);
}
