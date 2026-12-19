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

export type GpuDownloads = { toolkit: number; cudnn: number; runtime: number };
export type GpuProgress = {
	part: keyof GpuDownloads;
	phase: "download" | "check" | "install";
	received: number;
	total: number;
};

export const gpuComponents = {
	toolkit: "CUDA Toolkit 12",
	cudnn: "cuDNN 9",
	runtime: "ONNX Runtime 1.23.2",
};

export function setupBytes(plan: GpuDownloads) {
	return plan.toolkit + plan.cudnn + plan.runtime;
}

export function componentState(
	part: keyof GpuDownloads,
	plan: GpuDownloads,
	step?: GpuProgress,
) {
	if (part === step?.part) return step.phase;
	if (
		step?.part === "runtime" ||
		(part === "toolkit" && step?.part === "cudnn")
	)
		return "ready";
	if (plan[part]) return "missing";
	if (part === "cudnn" && plan.toolkit) return "pending";
	return "ready";
}

export function installerHint(part: keyof GpuDownloads, tr: boolean) {
	if (part === "cudnn") {
		return tr
			? "NVIDIA penceresinde CUDA 12.9’u seç ve cuDNN kurulumunu tamamla."
			: "Choose CUDA 12.9 in the NVIDIA window and finish installing cuDNN.";
	}
	return tr
		? "NVIDIA penceresinde CUDA Toolkit’i kur. Mevcut sürücünü korumak için özel kurulumda sürücü seçimini kaldır."
		: "Install CUDA Toolkit in the NVIDIA window. To keep your driver, select Custom and deselect the driver.";
}

export function gpuName(kind: GpuKind, windows: boolean) {
	return {
		default: windows ? "DirectML" : "CPU",
		cuda: "NVIDIA CUDA",
		migraphx: "AMD MIGraphX",
		openvino: "Intel OpenVINO",
	}[kind];
}

export function gpuError(code: string, tr: boolean) {
	const dll = /^cuda:(missing|load):(cu[a-z0-9_]+\.dll)$/i.exec(code);
	if (dll) {
		const [, reason, name] = dll;
		const component = name.startsWith("cudnn")
			? tr
				? "CUDA 12 için cuDNN 9"
				: "cuDNN 9 for CUDA 12"
			: "CUDA Toolkit 12";
		if (reason === "missing") {
			return tr
				? `${name} bulunamadı. ${component} kurulumunu kontrol et. DLL klasörünü PATH’e ekleyip ResoGlide’ı yeniden aç.`
				: `${name} was not found. Check your ${component} installation. Add the DLL folder to PATH and reopen ResoGlide.`;
		}
		return tr
			? `Windows ${name} dosyasını yükleyemedi. ${component} ve Visual C++ v14 (x64) kurulumlarını onar, ardından ResoGlide’ı yeniden aç.`
			: `Windows could not load ${name}. Repair ${component} and Visual C++ v14 (x64), then reopen ResoGlide.`;
	}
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
		"cuda:driver": [
			"No CUDA 12 compatible device is available. Check your NVIDIA driver and reopen ResoGlide.",
			"CUDA 12 uyumlu bir aygıta erişilemedi. NVIDIA sürücüsünü kontrol et ve ResoGlide’ı yeniden aç.",
		],
		"cuda:launch": [
			"Windows could not open the NVIDIA installer. Check your permissions and retry.",
			"Windows, NVIDIA yükleyicisini açamadı. İzinlerini kontrol edip tekrar dene.",
		],
		"cuda:installer": [
			"NVIDIA setup did not finish. Check the installer message and retry.",
			"NVIDIA kurulumu tamamlanmadı. Yükleyicideki mesajı kontrol edip tekrar dene.",
		],
		"cuda:reboot": [
			"Restart Windows, then reopen GPU settings to finish setup.",
			"Windows’u yeniden başlat. Kurulumu tamamlamak için GPU ayarlarını tekrar aç.",
		],
		"cuda:rescan": [
			"Requirements changed. Review the updated list and retry.",
			"Gereksinimler değişti. Güncel listeyi kontrol edip tekrar dene.",
		],
		"cuda:toolkit": [
			"CUDA 12 is still unavailable. Finish NVIDIA setup and restart ResoGlide.",
			"CUDA 12 kullanılamıyor. NVIDIA kurulumunu tamamlayıp ResoGlide’ı yeniden başlat.",
		],
		"cuda:cudnn": [
			"Verification failed. Choose CUDA 12 in cuDNN setup and restart ResoGlide.",
			"Doğrulama başarısız. cuDNN kurulumunda CUDA 12’yi seçip ResoGlide’ı yeniden başlat.",
		],
		"cuda:runtime": [
			"ONNX Runtime for CUDA could not start. Restore the default runtime or check system dependencies.",
			"CUDA için ONNX Runtime başlatılamadı. Varsayılan çalışma zamanına dön veya sistem bağımlılıklarını kontrol et.",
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
