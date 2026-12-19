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

export type GpuKind = "default" | "cuda" | "migraphx" | "openvino";
export type GpuStatus = {
	windows: boolean;
	active: GpuKind | null;
	selected: GpuKind;
	restart: boolean;
	issue: string | null;
	bytes: number;
	cached: boolean;
};

export function gpuName(kind: GpuKind, windows: boolean) {
	return {
		default: windows ? "DirectML" : "CPU",
		cuda: "NVIDIA CUDA",
		migraphx: "AMD MIGraphX",
		openvino: "Intel OpenVINO",
	}[kind];
}

export function gpuError(code: string, tr: boolean) {
	const messages: Record<string, string[]> = {
		network: [
			"Download failed. Check the connection and retry.",
			"İndirme başarısız. Bağlantını kontrol edip tekrar dene.",
		],
		storage: [
			"Check free space and app data permissions.",
			"Boş alanı ve uygulama verisi izinlerini kontrol et.",
		],
		invalid: [
			"Size or SHA-256 mismatch. Retry the download.",
			"Boyut veya SHA-256 eşleşmedi. Tekrar indir.",
		],
		unsafe: [
			"Select a system library owned by root in /usr/lib, /usr/lib64 or /opt.",
			"/usr/lib, /usr/lib64 veya /opt altında root kullanıcısına ait bir sistem kitaplığı seç.",
		],
		changed: [
			"The saved runtime could not be verified. Select it again or restore the default.",
			"Kayıtlı çalışma zamanı doğrulanamadı. Tekrar seç veya varsayılana dön.",
		],
		cuda: [
			"CUDA could not load. Check your NVIDIA driver, CUDA 12 and cuDNN 9.",
			"CUDA yüklenemedi. NVIDIA sürücüsünü, CUDA 12 ve cuDNN 9 kurulumunu kontrol et.",
		],
		provider: [
			"Select a compatible ONNX Runtime 1.23.x build with the requested provider and its dependencies.",
			"Seçtiğin sağlayıcıyı içeren ONNX Runtime 1.23.x kitaplığını seç ve bağımlılıklarını kontrol et.",
		],
		runtime: [
			"Repair the application installation and check system dependencies.",
			"Uygulama kurulumunu onar ve sistem bağımlılıklarını kontrol et.",
		],
		cancelled: ["Installation cancelled", "Kurulum iptal edildi"],
	};
	return (
		messages[code]?.[tr ? 1 : 0] ??
		(tr ? "İşlem tamamlanamadı. Tekrar dene." : "Operation failed. Try again.")
	);
}
