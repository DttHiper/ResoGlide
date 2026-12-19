import { useId } from "react";
import { RotateCcw } from "lucide-react";
import type { Translate } from "./Viewer";

export function strength(value: number, t: Translate) {
	return (
		[t("Off", "Kapalı"), t("Moderate", "Orta"), t("Strong", "Güçlü")][value] ??
		t("Invalid", "Geçersiz")
	);
}

export function Advanced({
	value,
	change,
	t,
}: {
	value: number;
	change: (value: number) => void;
	t: Translate;
}) {
	const hint = useId();
	return (
		<details className="advanced">
			<summary>
				{t("Advanced", "Gelişmiş")}
				<span>
					{t("Denoise", "Gürültü azaltma")} · {strength(value, t)}
				</span>
			</summary>
			<label>
				{t("Noise reduction", "Gürültü azaltma")}
				<select
					value={value}
					aria-describedby={hint}
					onChange={(e) => change(Number(e.target.value))}
				>
					{[0, 1, 2].map((level) => (
						<option key={level} value={level}>
							{strength(level, t)}
						</option>
					))}
				</select>
			</label>
			<small id={hint}>
				{t(
					"This conventional filter reduces grain in opaque pixels before each frame is enlarged. Try Moderate first. Strong can soften fine textures.",
					"Klasik filtre, her kareyi büyütmeden önce opak piksellerdeki kumlanmayı azaltır. Önce Orta’yı dene. Güçlü ayarı ince dokuları yumuşatabilir.",
				)}
			</small>
			<button type="button" disabled={value === 0} onClick={() => change(0)}>
				<RotateCcw />
				{t("Reset to default", "Varsayılana dön")}
			</button>
		</details>
	);
}
