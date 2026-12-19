const key = "resoglide.setup.v1";
// Legacy onboarding key retained strictly for one-way migration from Pixelora.
const legacyKey = "pixelora.setup.v1";
export function firstLaunch(
	store?: Pick<Storage, "getItem"> & Partial<Pick<Storage, "setItem">>,
) {
	try {
		const storage = store ?? window.localStorage;
		if (storage.getItem(key) === "done") return false;
		if (storage.getItem(legacyKey) === "done") {
			try {
				storage.setItem?.(key, "done");
			} catch {}
			return false;
		}
		return true;
	} catch {
		return true;
	}
}
export function complete(store?: Pick<Storage, "setItem">) {
	try {
		(store ?? window.localStorage).setItem(key, "done");
		return true;
	} catch {
		return false;
	}
}
export function availability(
	runtime: boolean,
	selected: boolean,
	video: string,
) {
	const images = runtime && selected;
	const motion = !!video && !video.startsWith("ffmpeg:");
	return { images, motion, aiVideo: images && motion };
}
export function toolError(code: string, tr: boolean) {
	const messages: Record<string, string[]> = {
		missing: [
			"Missing. Install both tools or choose FFmpeg.",
			"Eksik. İki aracı da kur veya FFmpeg’i seç.",
		],
		license: [
			"Choose matching FFmpeg and ffprobe builds with visible license flags and no nonfree components.",
			"Lisans seçenekleri görünen, nonfree bileşen içermeyen eşleşen FFmpeg ve ffprobe sürümlerini seç.",
		],
		version: [
			"Incompatible. Use matching versions, 6 or newer.",
			"Uyumsuz. İkisi de aynı sürümde ve en az 6 olmalı.",
		],
		unsafe: [
			"Choose a trusted FFmpeg executable beside ffprobe, outside temporary or shared folders.",
			"Geçici veya paylaşılan klasörler dışında, ffprobe ile aynı klasördeki güvenilir FFmpeg dosyasını seç.",
		],
		changed: [
			"Tools changed. Verify your installation, select it again and reopen the video.",
			"Araçlar değişti. Kurulumu doğrula, tekrar seç ve videoyu yeniden aç.",
		],
		capabilities: [
			"Missing codecs or filters. Install a full build with FFV1 and NUT support.",
			"Kodek veya filtre eksik. FFV1 ve NUT destekli tam paketi kur.",
		],
		storage: [
			"Check app data permissions or reset to system tools.",
			"Uygulama verisi izinlerini kontrol et veya sistem araçlarına dön.",
		],
		repair: [
			"Verification failed. Reinstall ResoGlide.",
			"Doğrulama başarısız. ResoGlide’ı yeniden kur.",
		],
	};
	return (
		messages[code.split(":")[1]]?.[tr ? 1 : 0] ??
		(tr
			? "Araçlar çalışmadı. Kurulumu doğrula ve yeniden dene."
			: "Tools failed to run. Verify the installation and retry.")
	);
}
