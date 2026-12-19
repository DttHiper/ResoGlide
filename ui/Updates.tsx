import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Settings, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { GpuStatus } from "./setupState";
import { GpuChoice } from "./GpuRuntime";
import {
	automatic,
	busyMessage,
	enabled,
	nextAction,
	progress,
	type Snapshot,
	updateMessage,
} from "./updateState";
import "./updates.css";

type Command =
	NonNullable<ReturnType<typeof nextAction>> | "update_preferences";

function useUpdates(open: boolean) {
	const [snapshot, setSnapshot] = useState<Snapshot>();
	const [pending, setPending] = useState<Command>();
	const [cancelling, setCancelling] = useState(false);
	const [error, setError] = useState("");
	const active = useRef<Command | undefined>(undefined);
	const cancel = useRef(false);
	const generation = useRef(0);
	const reading = useRef(false);

	const refresh = useCallback(async () => {
		if (
			reading.current ||
			(active.current && active.current !== "download_update")
		)
			return;
		const request = generation.current;
		reading.current = true;
		try {
			const status = await invoke<Snapshot>("update_status");
			if (request === generation.current) setSnapshot(status);
		} catch (e) {
			if (request === generation.current) setError(String(e));
		} finally {
			reading.current = false;
		}
	}, []);

	const run = useCallback(async (command: Command, s: Snapshot) => {
		if (command === "cancel_update_download") {
			if (cancel.current || s.phase !== "downloading") return;
			cancel.current = true;
			setCancelling(true);
			const request = generation.current;
			try {
				await invoke(command);
			} catch (e) {
				if (request === generation.current) {
					setError(String(e));
					cancel.current = false;
					setCancelling(false);
				}
			}
			return;
		}
		if (active.current) return;
		active.current = command;
		generation.current++;
		setPending(command);
		setError("");
		try {
			if (command === "restart_for_update") await invoke(command);
			else {
				const args =
					command === "update_preferences"
						? { autoCheck: !s.auto_check }
						: command === "check_for_updates"
							? {}
							: { version: s.available?.version };
				setSnapshot(await invoke<Snapshot>(command, args));
			}
		} catch (e) {
			setError(String(e));
			try {
				setSnapshot(await invoke<Snapshot>("update_status"));
			} catch {
				setSnapshot(undefined);
			}
		} finally {
			generation.current++;
			active.current = undefined;
			setPending(undefined);
		}
	}, []);

	useEffect(() => {
		let alive = true;
		const subscription = listen("update-progress", () => {
			// An event can outlive its transfer. Only Rust's current snapshot can advance the UI.
			if (alive && active.current === "download_update") void refresh();
		});
		void subscription.catch(console.error);
		void invoke<Snapshot>("update_status")
			.then((s) => {
				if (!alive || generation.current !== 0) return;
				setSnapshot(s);
				if (automatic(s)) void run("check_for_updates", s);
			})
			.catch((e) => {
				if (alive) setError(String(e));
			});
		return () => {
			alive = false;
			void subscription.then((stop) => stop()).catch(console.error);
		};
	}, [refresh, run]);

	const phase = snapshot?.phase;
	useEffect(() => {
		if (phase !== "downloading") {
			cancel.current = false;
			setCancelling(false);
		}
		if (
			!open ||
			!(
				pending === "download_update" ||
				phase === "downloading" ||
				phase === "downloaded" ||
				phase === "restart_required" ||
				phase === "checking" ||
				phase === "installing"
			)
		)
			return;
		const interval = window.setInterval(refresh, 800);
		return () => window.clearInterval(interval);
	}, [open, refresh, pending, phase]);
	return {
		snapshot,
		pending,
		cancelling,
		error,
		run,
		refresh: () => {
			setError("");
			void refresh();
		},
	};
}

export function Updates({
	setup,
	gpu,
	theme,
	setTheme,
	tr,
	busy,
	queued,
}: {
	tr: boolean;
	busy: boolean;
	queued: boolean;
	setup: (section: "general" | "gpu") => void;
	gpu?: GpuStatus | null;
	theme: number;
	setTheme: (value: number) => void;
}) {
	const t = (en: string, turkish: string) => (tr ? turkish : en);
	const [open, setOpen] = useState(false);
	const trigger = useRef<HTMLButtonElement>(null);
	const panel = useRef<HTMLElement>(null);
	const [confirm, setConfirm] = useState("");
	const {
		snapshot: s,
		pending,
		cancelling,
		error,
		run,
		refresh,
	} = useUpdates(open);
	const title = t("App updates", "Uygulama güncellemeleri");
	const setupBusy = busy || (!!pending && pending !== "check_for_updates");
	const blocked =
		s?.busy_reason || (queued ? "pending_queue" : busy ? "workspace" : "");
	const action = s && nextAction(s, !!blocked);
	const maintenance =
		s?.phase === "downloaded" || s?.phase === "restart_required";
	const key = `${action}-${s?.available?.version}`;
	const confirming = maintenance && !!action && key === confirm;
	const available = s?.available;
	const downloading = s?.phase === "downloading";
	const disabled = s && !enabled(s);
	const restart = s?.phase === "restart_required";
	const windows = s?.target === "windows-x86_64";
	const note = available?.notes?.trim();
	const close = useCallback(() => {
		setOpen(false);
		trigger.current?.focus();
	}, []);
	useEffect(() => {
		if (!open || blocked || pending) setConfirm("");
	}, [open, blocked, pending]);
	useEffect(() => {
		if (!open) return;
		const outside = (e: Event) => {
			if (
				e.target instanceof Node &&
				!panel.current?.contains(e.target) &&
				!trigger.current?.contains(e.target)
			)
				setOpen(false);
		};
		function handleEscape(e: KeyboardEvent) {
			if (e.key === "Escape") {
				e.stopPropagation();
				close();
			}
		}
		document.addEventListener("pointerdown", outside);
		document.addEventListener("focusin", outside);
		document.addEventListener("keydown", handleEscape, true);
		return () => {
			document.removeEventListener("pointerdown", outside);
			document.removeEventListener("focusin", outside);
			document.removeEventListener("keydown", handleEscape, true);
		};
	}, [open, close]);

	const status =
		s &&
		{
			idle: s.last_error ? updateMessage(s.last_error, tr) : "",
			disabled: "",
			up_to_date: t("ResoGlide is up to date", "ResoGlide güncel"),
			checking: t("Checking for updates…", "Güncellemeler denetleniyor…"),
			available: t("New version", "Yeni sürüm"),
			downloading: t("Downloading", "İndiriliyor"),
			downloaded: t(
				"Verified and ready to install",
				"Doğrulandı, kuruluma hazır",
			),
			installing: t("Installing…", "Kuruluyor…"),
			restart_required: t(
				"Installed. Restart ResoGlide to finish.",
				"Kuruldu. Tamamlamak için ResoGlide’ı yeniden başlatın.",
			),
			error: updateMessage(s.last_error ?? "", tr),
		}[s.phase];
	const check = t("Check for updates", "Güncellemeleri denetle");
	const label = restart
		? t("Restart ResoGlide", "ResoGlide’ı yeniden başlat")
		: windows
			? t("Install and restart", "Kur ve yeniden başlat")
			: t("Install update", "Güncellemeyi kur");
	return (
		<>
			<button
				type="button"
				ref={trigger}
				aria-controls="updates"
				aria-expanded={open}
				title={t("Settings", "Ayarlar")}
				aria-label={t("Settings", "Ayarlar")}
				onClick={() => {
					if (!open) refresh();
					setOpen(!open);
				}}
			>
				<Settings aria-hidden="true" />
			</button>
			<section
				id="updates"
				className="updates"
				ref={panel}
				hidden={!open}
				aria-labelledby="updates-title"
			>
				<div className="update-line">
					<h3 id="updates-title">{t("Settings", "Ayarlar")}</h3>
					<button
						type="button"
						aria-label={t("Close", "Kapat")}
						onClick={close}
					>
						<X aria-hidden="true" />
					</button>
				</div>
				<div className="update-line">
					<label htmlFor="theme">{t("Theme", "Tema")}</label>
					<select
						id="theme"
						value={theme}
						onChange={(e) => setTheme(Number(e.currentTarget.value))}
					>
						<option value="0">{t("System", "Sistem")}</option>
						<option value="1">{t("Light", "Açık")}</option>
						<option value="2">{t("Dark", "Koyu")}</option>
					</select>
				</div>
				{gpu && (
					<GpuChoice
						tr={tr}
						status={gpu}
						disabled={setupBusy}
						open={() => {
							close();
							setup("gpu");
						}}
					/>
				)}
				<button
					type="button"
					aria-haspopup="dialog"
					disabled={setupBusy}
					onClick={() => {
						close();
						setup("general");
					}}
				>
					{t("Dependency setup", "Bağımlılık kurulumu")}
				</button>
				<h3 className="update-heading">{title}</h3>
				{s && (
					<>
						<div className="update-line">
							<span>{t("Current version", "Mevcut sürüm")}</span>
							<b>ResoGlide {s.current_version}</b>
						</div>
						<div className="update-line update-date">
							<span>{t("Last successful check", "Son başarılı denetim")}</span>
							{s.last_checked_ms
								? new Date(s.last_checked_ms).toLocaleString(
										tr ? "tr-TR" : "en-US",
										{ dateStyle: "medium", timeStyle: "short" },
									)
								: t("Never", "Henüz yok")}
						</div>
						{(s.self_update_supported ||
							s.disabled_reason === "update_unbundled_build:") && (
							<label>
								<input
									type="checkbox"
									checked={s.auto_check}
									disabled={
										disabled ||
										!!pending ||
										downloading ||
										s.phase === "installing" ||
										s.phase === "checking"
									}
									onChange={() => void run("update_preferences", s)}
								/>
								{t(
									"Check automatically at launch",
									"Açılışta otomatik denetle",
								)}
							</label>
						)}
						{s.interrupted_install && !restart && (
							<p>
								{t("Installation interrupted", "Kurulum yarıda kaldı")} ·{" "}
								{s.interrupted_install.target_version}
							</p>
						)}
					</>
				)}
				<div role="status">
					{!s ? (
						!error && t("Loading…", "Yükleniyor…")
					) : disabled ? (
						updateMessage(s.disabled_reason ?? "update_disabled", tr)
					) : pending === "install_update" ? (
						t("Installing…", "Kuruluyor…")
					) : pending === "restart_for_update" ? (
						t("Restarting…", "Yeniden başlatılıyor…")
					) : pending === "check_for_updates" ? (
						t("Checking for updates…", "Güncellemeler denetleniyor…")
					) : pending === "download_update" && !downloading ? (
						t("Starting download…", "İndirme başlatılıyor…")
					) : (
						<>
							{status}
							{available && s.phase !== "error" && (
								<b> · {available.version}</b>
							)}
						</>
					)}
					{error && s?.phase !== "error" && <p>{updateMessage(error, tr)}</p>}
				</div>
				{s && !disabled && note && s.phase !== "error" && (
					<details key={available?.version}>
						<summary>{t("Release notes", "Sürüm notları")}</summary>
						<p dir="auto">{note}</p>
					</details>
				)}
				{s && downloading && (
					<div>
						<progress
							aria-label={t("Download", "İndirme")}
							max={s.total_bytes || undefined}
							value={s.total_bytes ? s.downloaded_bytes : undefined}
						/>
						<p>{progress(s, tr)}</p>
					</div>
				)}
				{maintenance && blocked && <p>{busyMessage(blocked, tr)}</p>}
				{confirming && (
					<p id="update-confirm" role="status">
						{restart || windows
							? t(
									"ResoGlide will close and restart. Save your work first.",
									"ResoGlide kapanıp yeniden açılacak. Önce çalışmanızı kaydedin.",
								)
							: t(
									"Save your work first. Installation closes open previews.",
									"Önce çalışmanızı kaydedin. Kurulum açık önizlemeleri kapatır.",
								)}
					</p>
				)}
				<div className="update-actions">
					{!s ? (
						error && (
							<button type="button" onClick={refresh}>
								{t("Retry", "Tekrar dene")}
							</button>
						)
					) : maintenance ? (
						<>
							{confirming && (
								<button type="button" onClick={() => setConfirm("")}>
									{t("Not now", "Şimdi değil")}
								</button>
							)}
							<button
								type="button"
								className="action"
								disabled={!action || !!pending}
								aria-describedby={confirming ? "update-confirm" : undefined}
								onClick={(event) => {
									if (!action || event.detail > 1) return;
									if (!confirming) {
										setConfirm(key);
										return;
									}
									setConfirm("");
									void run(action, s);
								}}
							>
								{confirming ? `${t("Confirm", "Onayla")} · ${label}` : label}
							</button>
						</>
					) : downloading ? (
						<button
							type="button"
							disabled={cancelling || !action}
							onClick={() => void run("cancel_update_download", s)}
						>
							{cancelling
								? t("Cancelling…", "İptal ediliyor…")
								: t("Cancel download", "İndirmeyi iptal et")}
						</button>
					) : (
						<button
							type="button"
							className={action === "download_update" ? "action" : ""}
							disabled={!action || !!pending}
							onClick={() => action && void run(action, s)}
						>
							{action === "download_update"
								? t("Download update", "Güncellemeyi indir")
								: s.phase === "error"
									? t("Check again", "Tekrar denetle")
									: check}
						</button>
					)}
				</div>
			</section>
		</>
	);
}
