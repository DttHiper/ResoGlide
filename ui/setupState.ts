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
export type GpuStatus = {
	active: GpuKind | null;
	selected: GpuKind;
	restart: boolean;
	issue: string | null;
	active_cuda: CudaVariant | null;
	selected_cuda: CudaVariant | null;
};

export type GpuDownloads = {
	variant: CudaVariant;
	cuda_version: number | null;
	runtime: number;
};
export type GpuProgress = {
	phase: "download" | "check";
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

export function componentState(
	part: keyof ReturnType<typeof gpuComponents>,
	plan: Pick<GpuDownloads, "runtime">,
	step?: GpuProgress,
) {
	if (part !== "runtime") return "ready";
	return step?.phase ?? (plan.runtime ? "missing" : "ready");
}

export function gpuName(kind: GpuKind, variant?: CudaVariant | null) {
	return {
		default: "CPU",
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
		"cuda:rescan": [
			"Requirements changed. Review the updated list and retry.",
			"Gereksinimler değişti. Güncel listeyi kontrol edip tekrar dene.",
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
