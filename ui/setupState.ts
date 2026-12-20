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
	vsr: boolean,
	rife: boolean,
) {
	const images = runtime && selected;
	const tools = !!video && !video.startsWith("ffmpeg:");
	return {
		images,
		tools,
		motion: runtime && tools && rife,
		aiVideo: runtime && tools && vsr,
	};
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
export type CudaVariant = "cuda" | "cuda12" | "cuda13";
export type TensorOffer = {
	variant: CudaVariant;
	version: string;
	bytes: number;
	sha256: string;
};
export type GpuStatus = {
	trt_supported: boolean;
	trt_pending: boolean;
	trt_failed: boolean;
	trt_version: string | null;
	windows: boolean;
	active: GpuKind | null;
	selected: GpuKind;
	restart: boolean;
	issue: string | null;
	active_cuda: CudaVariant | null;
	selected_cuda: CudaVariant | null;
};

export function canSetupTensorRT(status: GpuStatus) {
	return (
		status.windows &&
		status.trt_supported &&
		status.active === "cuda" &&
		status.selected === "cuda" &&
		!!status.active_cuda &&
		status.active_cuda === status.selected_cuda &&
		!status.issue &&
		!status.restart
	);
}

type ComponentSizes = { toolkit: number; cudnn: number; runtime: number };
export type GpuDownloads = ComponentSizes & {
	variant: CudaVariant;
	cuda_version: number | null;
	toolkit_release: [number, number, number] | null;
	cudnn_release: [number, number, number] | null;
};
export type GpuProgress = {
	part: keyof ComponentSizes;
	phase: "download" | "check" | "install";
	received: number;
	total: number;
};

function cudaVersion(variant?: CudaVariant, version?: number | null) {
	const major = variant === "cuda13" ? 13 : 12;
	return version && Math.floor(version / 1000) === major
		? `${major}.${Math.floor((version % 1000) / 10)}`
		: String(major);
}

export function gpuComponents(variant: CudaVariant, version?: number | null) {
	return {
		toolkit: `CUDA Toolkit ${cudaVersion(variant, version)}`,
		cudnn: "cuDNN 9",
		runtime: variant === "cuda" ? "ONNX Runtime 1.23.2" : "ONNX Runtime 1.32.0",
	};
}

export function setupComponents(plan: GpuDownloads) {
	const names = gpuComponents(plan.variant, plan.cuda_version);
	if (plan.toolkit_release)
		names.toolkit = `CUDA Toolkit ${plan.toolkit_release.join(".")}`;
	if (plan.cudnn_release) names.cudnn = `cuDNN ${plan.cudnn_release.join(".")}`;
	return names;
}

export function setupBytes(plan: ComponentSizes) {
	return plan.toolkit + plan.cudnn + plan.runtime;
}

export function componentState(
	part: keyof ComponentSizes,
	plan: ComponentSizes,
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

export function installerHint(
	part: keyof ComponentSizes,
	tr: boolean,
	variant?: CudaVariant,
) {
	if (part === "cudnn") {
		const cuda = variant === "cuda13" ? "13.x" : "12.x";
		return tr
			? `NVIDIA penceresinde CUDA ${cuda} için sunulan cuDNN paketini seç ve kurulumu tamamla.`
			: `Choose the cuDNN package for CUDA ${cuda} in the NVIDIA window and finish setup.`;
	}
	return tr
		? "NVIDIA penceresinde CUDA Toolkit’i kur. Mevcut sürücünü korumak için özel kurulumda sürücü seçimini kaldır."
		: "Install CUDA Toolkit in the NVIDIA window. To keep your driver, select Custom and deselect the driver.";
}

export function gpuName(
	kind: GpuKind,
	windows: boolean,
	variant?: CudaVariant | null,
) {
	return {
		default: windows ? "DirectML" : "CPU",
		cuda: variant
			? variant === "cuda13"
				? "NVIDIA CUDA 13"
				: "NVIDIA CUDA 12"
			: "NVIDIA CUDA",
		migraphx: "AMD MIGraphX",
		openvino: "Intel OpenVINO",
	}[kind];
}

export function gpuError(code: string, tr: boolean) {
	const so = /^cuda:missing:(libcu[a-z]+\.so\.\d+)$/i.exec(code);
	if (so)
		return tr
			? `${so[1]} bulunamadı veya yüklenemedi. CUDA 12.8+ ya da 13.x kitaplıklarını ve eşleşen cuDNN 9 paketini sistemine kurup tekrar kontrol et.`
			: `${so[1]} is missing or failed to load. Install CUDA 12.8+ or 13.x libraries with matching cuDNN 9 on your system and recheck.`;
	const dll = /^cuda:(missing|load):(cu[a-z0-9_]+\.dll)$/i.exec(code);
	if (dll) {
		const [, reason, name] = dll;
		const component = name.startsWith("cudnn")
			? "cuDNN 9"
			: name.startsWith("cufft")
				? "CUDA Toolkit"
				: name.endsWith("_13.dll")
					? "CUDA Toolkit 13"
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
			"CUDA could not load. Check your NVIDIA driver, CUDA 12 or 13, and matching cuDNN 9.",
			"CUDA yüklenemedi. NVIDIA sürücüsünü ve CUDA 12 veya 13 ile uyumlu cuDNN 9 kurulumunu kontrol et.",
		],
		"cuda:driver": [
			"No compatible CUDA device is available. Check your NVIDIA driver and reopen ResoGlide.",
			"CUDA uyumlu bir aygıta erişilemedi. NVIDIA sürücüsünü kontrol et ve ResoGlide’ı yeniden aç.",
		],
		"trt:missing": [
			"NVIDIA has no compatible Windows x64 TensorRT 10 package for this CUDA version.",
			"NVIDIA bu CUDA sürümü için uyumlu bir Windows x64 TensorRT 10 paketi sunmuyor.",
		],
		"cuda:signature": [
			"Windows could not verify NVIDIA’s signature. Check your connection and system clock, then retry.",
			"Windows, NVIDIA imzasını doğrulayamadı. Bağlantını ve sistem saatini kontrol edip tekrar dene.",
		],
		"cuda:driver13": [
			"CUDA 13 requires a compatible NVIDIA GPU and driver. Check the GPU and update the driver.",
			"CUDA 13 için uyumlu bir NVIDIA GPU ve sürücü gerekiyor. Ekran kartını kontrol et ve sürücüyü güncelle.",
		],
		"cuda:version12": [
			"CUDA 12.8 or a later 12.x runtime is required. Update the toolkit and recheck.",
			"CUDA 12.8 veya daha yeni bir 12.x sürümü gerekiyor. CUDA Toolkit’i güncelleyip tekrar kontrol et.",
		],
		"cuda:version13": [
			"Could not verify the CUDA 13 runtime. Check the installation and recheck.",
			"CUDA 13 sürümü doğrulanamadı. Kurulumu gözden geçirip tekrar kontrol et.",
		],
		"cuda:cudnn12": [
			"Install cuDNN 9 for CUDA 12 and recheck.",
			"CUDA 12 için cuDNN 9 kurup tekrar kontrol et.",
		],
		"cuda:cudnn13": [
			"Install cuDNN 9 for CUDA 13 and recheck.",
			"CUDA 13 için cuDNN 9 kurup tekrar kontrol et.",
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
			"Verification failed. Choose your installed CUDA version in cuDNN setup and restart ResoGlide.",
			"Doğrulama başarısız. cuDNN kurulumunda kurulu CUDA sürümünü seçip ResoGlide’ı yeniden başlat.",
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
