import { Lock, LockOpen } from "lucide-react";
import type { Translate } from "./Viewer";
import { nativeSize, output, type Axes } from "./math";
import type { Encoding } from "./queue";

export function Resolution({
	t,
	value,
	scale,
	source,
	change,
	shared = false,
}: {
	t: Translate;
	value: Axes;
	scale: number;
	source?: { w: number; h: number };
	change: (v: Axes) => void;
	shared?: boolean;
}) {
	const custom = value.width != null || value.height != null;
	const locked = value.width == null || value.height == null;
	const { width, height } = output(
		source?.w ?? 0,
		source?.h ?? 0,
		scale,
		value,
	);
	const lock = t("Lock aspect ratio", "En-boy oranını kilitle");
	function field(axis: "width" | "height", n: number) {
		return (
			<label>
				{axis === "width" ? t("Width", "Genişlik") : t("Height", "Yükseklik")}
				<input
					type="text"
					inputMode="numeric"
					autoComplete="off"
					aria-invalid={n < 1 || n > 16383}
					placeholder={t("Auto", "Oto")}
					value={n || ""}
					onChange={(e) => {
						const raw = e.target.value;
						const valid = /^\d{1,5}$/.test(raw);
						change({
							...(locked ? nativeSize : { width, height }),
							[axis]: valid ? Number(raw) : 0,
						});
					}}
				/>
			</label>
		);
	}
	return (
		<div className="resolution">
			<label className="size-toggle">
				<input
					type="checkbox"
					checked={custom}
					onChange={() => change(custom ? nativeSize : { width, height: null })}
				/>
				{t("Custom size · px", "Özel boyut · px")}
			</label>
			{custom && (
				<>
					<div className="size-fields">
						{field("width", width)}
						<button
							type="button"
							title={lock}
							aria-label={lock}
							aria-pressed={locked}
							onClick={() =>
								change(locked ? { width, height } : { width, height: null })
							}
						>
							{locked ? <Lock /> : <LockOpen />}
						</button>
						{field("height", height)}
					</div>
					<small>
						{locked
							? shared
								? t(
										"Each file keeps its own ratio. The fields show the first shared file.",
										"Her dosyanın oranı korunur. Alanlarda ortak ayarlı ilk dosya gösterilir.",
									)
								: t("Original ratio locked.", "Özgün oran kilitli.")
							: t(
									"Unlocked · image may stretch.",
									"Kilit açık · görüntü esneyebilir.",
								)}
					</small>
					<small>
						{t(
							"Standard resize after enhancement. Up to 4× per side.",
							"İyileştirmeden sonra standart boyutlandırma. Kenar başına en fazla 4×.",
						)}
					</small>
				</>
			)}
		</div>
	);
}

export function compressionName(n: number, t: Translate) {
	return [t("Fast", "Hızlı"), t("Balanced", "Dengeli"), t("High", "Yüksek")][n];
}

export function EncodingOptions({
	format,
	t,
	value,
	change,
}: {
	format: string;
	t: Translate;
	value: Encoding;
	change: (patch: Partial<Encoding>) => void;
}) {
	if (format === "jpg")
		return (
			<>
				<label>
					{t("JPEG quality", "JPEG kalitesi")}
					<select
						value={value.quality}
						onChange={(e) => change({ quality: Number(e.target.value) })}
					>
						{[50, 65, 75, 85, 90, 95, 100].map((n) => (
							<option key={n} value={n}>
								{n}
							</option>
						))}
					</select>
				</label>
				<small>
					{t("Lossy · no alpha channel", "Kayıplı · alfa kanalı desteklenmez")}
				</small>
			</>
		);
	if (format === "png" || format === "auto")
		return (
			<>
				<label>
					{t("PNG compression", "PNG sıkıştırması")}
					<select
						value={value.compression}
						onChange={(e) => change({ compression: Number(e.target.value) })}
					>
						{[0, 1, 2].map((n) => (
							<option key={n} value={n}>
								{compressionName(n, t)}
							</option>
						))}
					</select>
				</label>
				<small>
					{t(
						"Lossless · higher compression can take longer.",
						"Kayıpsız · yüksek sıkıştırma daha uzun sürebilir.",
					)}
				</small>
			</>
		);
	if (format === "bmp")
		return (
			<small>
				{t(
					"24-bit RGB · uncompressed, no alpha",
					"24 bit RGB · sıkıştırmasız, alfa kanalı yok",
				)}
			</small>
		);
	if (format === "gif")
		return (
			<small>
				{t(
					"Indexed color · binary alpha · 10 ms timing",
					"Dizinli renk · ikili saydamlık · 10 ms süre adımı",
				)}
			</small>
		);
	return (
		<small>
			{t(
				"Lossless WebP · supports transparency",
				"Kayıpsız WebP · saydamlığı destekler",
			)}
		</small>
	);
}
