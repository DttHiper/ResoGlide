import { invoke } from "@tauri-apps/api/core";
import { Pause, Play, Save } from "lucide-react";
import type { Translate } from "./Viewer";

export type ControlState = "running" | "pausing" | "paused" | "saving";
export type Control = { id: number; state: ControlState };

export function controlStatus(control: Control | undefined, t: Translate) {
	switch (control?.state) {
		case "pausing":
			return t("Pausing…", "Duraklatılıyor…");
		case "paused":
			return t("Paused", "Duraklatıldı");
		case "saving":
			return t("Saving checkpoint…", "Kontrol noktası kaydediliyor…");
		default:
			return "";
	}
}

export function MediaControls({
	control,
	video,
	t,
	onError,
}: {
	control: Control;
	video: boolean;
	t: Translate;
	onError: (message: string) => void;
}) {
	const { id, state } = control;
	const resume = state === "paused" || state === "pausing";
	const saving = state === "saving";
	function send(action: "resume" | "pause" | "save") {
		void invoke<boolean>("control_media", { id, action }).catch((e) =>
			onError(String(e)),
		);
	}
	return (
		<>
			<button
				type="button"
				className="action"
				disabled={saving}
				onClick={() => send(resume ? "resume" : "pause")}
			>
				{resume ? <Play /> : <Pause />}
				{resume ? t("Resume", "Devam et") : t("Pause", "Duraklat")}
			</button>
			{video && (
				<button
					type="button"
					className="defer"
					disabled={saving}
					onClick={() => send("save")}
					title={t(
						"Keep processed frames. Final assembly and interpolation restart on resume.",
						"İşlenen kareler korunur. Devam edince birleştirme ve ara kare üretimi baştan başlar.",
					)}
				>
					<Save />
					{t("Save and resume later", "Kaydet ve daha sonra devam et")}
				</button>
			)}
		</>
	);
}
