import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useEffect, useRef, useState } from "react";
import type { Translate } from "./Viewer";

export function SleepOption({
	value,
	change,
	disabled,
	t,
}: {
	value: boolean;
	change: (next: boolean) => void;
	disabled: boolean;
	t: Translate;
}) {
	return (
		<label className="sleep-option">
			<input
				type="checkbox"
				checked={value}
				disabled={disabled}
				onChange={(e) => change(e.currentTarget.checked)}
			/>
			{t("Sleep after a successful export", "Başarılı kayıt sonrası uyut")}
		</label>
	);
}

export function SleepDialog({
	t,
	onOpen,
}: {
	t: Translate;
	onOpen: (open: boolean) => void;
}) {
	const dialog = useRef<HTMLDialogElement>(null);
	const [id, setId] = useState<number>();
	const [seconds, setSeconds] = useState(30);
	const [error, showError] = useState("");
	useEffect(() => {
		const events = [
			listen<number>("sleep-countdown", ({ payload }) => {
				onOpen(true);
				showError("");
				setSeconds(30);
				setId(payload);
			}),
			listen("sleep-blocked", () => {
				onOpen(true);
				showError("sleep_blocked:");
			}),
		];
		return () => {
			for (const event of events) void event.then((stop) => stop());
		};
	}, [onOpen]);
	const active = !!error || id !== undefined;
	useEffect(() => {
		const element = dialog.current;
		if (!active || !element) return;
		element.showModal();
		if (error || id === undefined) return () => element.close();
		const deadline = performance.now() + 30000;
		const timer = setInterval(() => {
			// Never submit a countdown hidden behind another modal.
			if (document.querySelector("dialog[open]:not(.sleep-dialog)")) {
				clearInterval(timer);
				void invoke("cancel_sleep").catch(() => {});
				setId(undefined);
				showError("sleep_blocked:");
				return;
			}
			const remaining = Math.ceil((deadline - performance.now()) / 1000);
			if (remaining > 0) {
				setSeconds(remaining);
				return;
			}
			clearInterval(timer);
			if (!element.open) return;
			setId(undefined);
			void invoke("finish_sleep", { id })
				.then(() => onOpen(false))
				.catch((e) => showError(String(e)));
		}, 250);
		return () => {
			clearInterval(timer);
			element.close();
		};
	}, [active, id, error, onOpen]);
	function cancel() {
		if (id !== undefined) void invoke("cancel_sleep").catch(() => {});
		setId(undefined);
		showError("");
		onOpen(false);
	}
	return (
		<dialog
			ref={dialog}
			className="sleep-dialog"
			aria-labelledby="power-title"
			onCancel={cancel}
		>
			<h2 id="power-title">
				{error
					? t("Sleep skipped", "Uyku atlandı")
					: t("Export complete", "Kayıt tamamlandı")}
			</h2>
			{error ? (
				<p role="alert">
					{error.startsWith("sleep_failed:")
						? t(
								"Your system did not accept the sleep request. Check its power settings.",
								"Sistem uyku isteğini kabul etmedi. Güç ayarlarını kontrol et.",
							)
						: t(
								"Sleep was cancelled because the request expired or other work is pending.",
								"İsteğin süresi dolduğu veya başka işler beklediği için uyku iptal edildi.",
							)}
				</p>
			) : (
				<p role="timer">
					{t(
						`This computer will sleep in ${seconds} seconds.`,
						`Bilgisayar ${seconds} saniye sonra uyku moduna geçecek.`,
					)}
				</p>
			)}
			<button className="action" type="button" onClick={cancel}>
				{error ? t("Close", "Kapat") : t("Keep awake", "Uyanık tut")}
			</button>
		</dialog>
	);
}
