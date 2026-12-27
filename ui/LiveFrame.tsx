import { invoke } from "@tauri-apps/api/core";
import { useEffect, useState } from "react";
import type { Translate } from "./Viewer";

export function LiveFrame({ t, name }: { t: Translate; name?: string }) {
	const [frame, show] = useState("");
	useEffect(() => {
		let live = true;
		let timer: ReturnType<typeof setTimeout>;
		async function poll() {
			try {
				const data = await invoke<ArrayBuffer>("live_frame");
				if (live && data.byteLength) {
					show(URL.createObjectURL(new Blob([data], { type: "image/jpeg" })));
				}
			} catch {
				// A preview failure must not interrupt the export.
			}
			if (live) timer = setTimeout(poll, 450);
		}
		void poll();
		return () => {
			live = false;
			clearTimeout(timer);
		};
	}, []);
	useEffect(
		() => () => {
			if (frame) URL.revokeObjectURL(frame);
		},
		[frame],
	);
	if (!frame) return null;
	return (
		<figure className="live-frame">
			<img src={frame} alt={t("Last processed frame", "Son işlenen kare")} />
			<figcaption>
				{t("Live preview", "Canlı önizleme")}
				{name && <span>{name}</span>}
			</figcaption>
		</figure>
	);
}
