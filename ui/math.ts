export type Axes = { width: number | null; height: number | null };
export const nativeSize: Axes = { width: null, height: null };
export function output(
	w: number,
	h: number,
	scale: number,
	axes: Axes = nativeSize,
	frames = 0,
) {
	const x = axes.width,
		y = axes.height;
	const width =
		x ??
		(y == null ? w * scale : h && y ? Math.max(1, Math.round((y * w) / h)) : 0);
	const height =
		y ??
		(x == null ? h * scale : w && x ? Math.max(1, Math.round((x * h) / w)) : 0);
	function fits(a: number, b: number) {
		return (
			Number.isInteger(a) &&
			Number.isInteger(b) &&
			a > 0 &&
			b > 0 &&
			Math.max(a, b) <= 16383 &&
			a * b <= 36000000 &&
			(!frames || (a * b <= 9000000 && a * b * 4 * frames <= 512 * 1024 * 1024))
		);
	}
	return {
		width,
		height,
		valid:
			(scale === 2 || scale === 4) &&
			fits(w * scale, h * scale) &&
			fits(width, height) &&
			width <= 4 * w &&
			height <= 4 * h,
	};
}
export function clamp(x: number, limit: number) {
	return Math.max(-limit, Math.min(limit, x));
}
export function fit(w: number, h: number, cw: number, ch: number) {
	return Math.max(0.01, Math.min((cw - 48) / w, (ch - 48) / h));
}

// Pixel scrolling is normally a precision touchpad. Discrete wheels also
// arrive as line/page units or large vertical ticks in Chromium.
export function wheel(
	dy: number,
	dx: number,
	mode: number,
	pinch: boolean,
	panning = false,
) {
	const tick =
		mode !== 0 || (!panning && !dx && Math.abs(dy) >= 80 && dy % 10 === 0);
	if (!pinch && !tick) return { dx, dy, log: 0 };
	const px = dy * (mode === 1 ? 16 : mode === 2 ? 100 : 1);
	return { dx: 0, dy: 0, log: clamp(-px * (pinch ? 0.006 : 0.0012), 0.12) };
}
export function anchored(pan: number, anchor: number, ratio: number) {
	return anchor + (pan - anchor) * ratio;
}
export function zoomBy(z: number, delta: number, fitScale: number) {
	return Math.min(
		Math.max(16, fitScale),
		Math.max(0.01, z * Math.exp(clamp(delta, 0.14))),
	);
}
export function providerName(raw: string, tr: boolean) {
	if (raw === "retry_cuda")
		return tr ? "CUDA ile yeniden deneniyor" : "Retrying with CUDA";
	if (raw === "retry_directml")
		return tr ? "DirectML ile yeniden deneniyor" : "Retrying with DirectML";
	if (raw === "retry_migraphx")
		return tr ? "MIGraphX ile yeniden deneniyor" : "Retrying with MIGraphX";
	if (raw === "retry_openvino")
		return tr
			? "OpenVINO GPU ile yeniden deneniyor"
			: "Retrying with OpenVINO GPU";
	if (raw === "retry_dynamic")
		return tr
			? "Dinamik boyutlarla yeniden deneniyor"
			: "Retrying with dynamic shapes";
	if (raw === "retry_cpu") return tr ? "CPU’ya geçiliyor" : "Switching to CPU";
	const executed = raw.split(" (")[0].split(" + ");
	const cpu = executed.includes("CPUExecutionProvider");
	const active: string[] = [];
	if (executed.includes("TensorrtExecutionProvider")) active.push("TensorRT");
	if (executed.includes("CUDAExecutionProvider")) active.push("CUDA");
	if (executed.includes("DmlExecutionProvider")) active.push("DirectML");
	if (executed.includes("MIGraphXExecutionProvider")) active.push("MIGraphX");
	if (executed.includes("OpenVINOExecutionProvider")) {
		active.push(
			raw.includes("OpenVINO CPU") ? "OpenVINO CPU" : "OpenVINO GPU",
		);
	}
	if (executed.includes("CoreMLExecutionProvider")) active.push("Core ML");
	if (active.length) {
		if (cpu) active.push("CPU");
		return active.join(" + ");
	}
	if (!cpu) return tr ? "Çalıştırma doğrulanmadı" : "Execution unconfirmed";
	if (raw.includes("fallback") || raw.includes("no kernels")) {
		const target = raw.includes("Core ML")
			? "Core ML"
			: raw.includes("DirectML")
				? "DirectML"
				: raw.includes("MIGraphX")
					? "MIGraphX"
					: raw.includes("OpenVINO")
						? "OpenVINO GPU"
						: raw.includes("CUDA")
							? "CUDA"
							: raw.includes("TensorRT")
								? "TensorRT"
								: "GPU";
		return tr ? `CPU · ${target} kullanılamadı` : `CPU · ${target} unavailable`;
	}
	return "CPU";
}
export function explainDiagnosticNote(note: string, tr: boolean) {
	const raw = note.trim();
	if (!raw) return "";
	if (raw.startsWith("runtime_repair:") || raw.startsWith("runtime_invalid:"))
		return tr
			? "ONNX Runtime eksik veya bozuk. ResoGlide’ı yeniden kur."
			: "ONNX Runtime is missing or damaged. Reinstall ResoGlide.";
	if (raw.startsWith("runtime_missing:"))
		return tr
			? "ONNX Runtime kütüphanesi bulunamadı."
			: "ONNX Runtime library is missing.";
	if (raw.startsWith("runtime_load:"))
		return tr
			? "ONNX Runtime yüklenemedi."
			: "ONNX Runtime could not be loaded.";
	if (raw.includes("< 12.0"))
		return tr
			? "NVIDIA sürücüsü CUDA 12.0’dan eski; CPU kullanılıyor."
			: "NVIDIA driver is older than CUDA 12.0; using CPU.";
	if (raw.includes("CUDA driver"))
		return tr
			? "NVIDIA CUDA sürücüsü bulunamadı; CPU kullanılıyor."
			: "NVIDIA CUDA driver is unavailable; using CPU.";
	if (raw.includes("CUDA unavailable in loaded runtime"))
		return tr
			? "Yüklü çalışma zamanında CUDA desteği yok; CPU kullanılıyor."
			: "CUDA support is missing in the loaded runtime; using CPU.";
	if (raw.includes("DirectML unavailable in loaded runtime"))
		return tr
			? "Yüklü çalışma zamanında DirectML desteği yok; CPU kullanılıyor."
			: "DirectML support is missing in the loaded runtime; using CPU.";
	if (raw.includes("MIGraphX runtime libraries unavailable"))
		return tr
			? "AMD MIGraphX çalışma zamanı kütüphaneleri eksik; CPU kullanılıyor."
			: "AMD MIGraphX runtime libraries are missing; using CPU.";
	if (raw.includes("MIGraphX unavailable in loaded runtime"))
		return tr
			? "Yüklü çalışma zamanında MIGraphX desteği yok; CPU kullanılıyor."
			: "MIGraphX support is missing in the loaded runtime; using CPU.";
	if (raw.includes("ROCm/HIP"))
		return tr
			? "AMD ROCm/HIP sürücüsü bulunamadı; CPU kullanılıyor."
			: "AMD ROCm/HIP runtime is unavailable; using CPU.";
	if (raw.includes("Level Zero/OpenCL"))
		return tr
			? "Intel GPU çalışma zamanı (Level Zero/OpenCL) eksik; CPU kullanılıyor."
			: "Intel GPU runtime (Level Zero/OpenCL) is missing; using CPU.";
	if (raw.includes("OpenVINO GPU plugin unavailable"))
		return tr
			? "OpenVINO GPU eklentisi yüklü değil; CPU kullanılıyor."
			: "OpenVINO GPU plugin is unavailable; using CPU.";
	if (raw.includes("Core ML unavailable"))
		return tr
			? "Yüklü çalışma zamanında Core ML desteği yok; CPU kullanılıyor."
			: "Core ML is unavailable in the loaded runtime; using CPU.";
	if (raw.includes("software display adapter"))
		return tr
			? "Yalnızca yazılım görüntü bağdaştırıcısı algılandı; CPU kullanılıyor."
			: "Only a software display adapter was detected; using CPU.";
	if (
		raw.includes("unsupported by CUDA 12") ||
		raw.includes("unsupported by MIGraphX") ||
		raw.includes("sufficient memory")
	)
		return tr
			? "Algılanan GPU bu hızlandırıcı tarafından desteklenmiyor; CPU kullanılıyor."
			: "Detected GPU is not supported by this accelerator; using CPU.";
	if (raw.includes("assigned no kernels"))
		return tr
			? "GPU sağlayıcısı çekirdek atayamadı; işlem CPU ile yürütüldü."
			: "Accelerator assigned no kernels; execution ran on CPU.";
	if (raw.includes("initialization:") || raw.includes("execution:"))
		return tr
			? "GPU hızlandırma başlatılamadı veya yarıda kaldı; güvenli CPU yedeklemesi kullanıldı."
			: "GPU acceleration could not initialize or complete; fell back safely to CPU.";
	if (raw.includes("no compatible GPU") || raw.includes("no NVIDIA GPU") || raw.includes("no hardware GPU"))
		return tr
			? "Uyumlu GPU veya hızlandırma çalışma zamanı bulunamadı; CPU kullanılıyor."
			: "No compatible GPU or acceleration runtime found; using CPU.";
	return raw;
}
export function parseProviderEvidence(raw: string, tr: boolean) {
	if (!raw)
		return { used: "", initialized: "", fallback: "", rawFallback: "" };
	const used = providerName(raw, tr);
	const sessionMatch = /session=([^·)]+)/.exec(raw);
	const initialized = sessionMatch ? sessionMatch[1].trim() : "";
	const fallbackMatch = /fallback:\s*([^)]+)/.exec(raw);
	const noKernelMatch = /([^·(]+assigned no kernels[^·)]*)/.exec(raw);
	const rawFallback = (
		fallbackMatch?.[1] ??
		noKernelMatch?.[1] ??
		""
	).trim();
	const fallback = rawFallback ? explainDiagnosticNote(rawFallback, tr) : "";
	return { used, initialized, fallback, rawFallback };
}
export function timeline(delays: number[], plays: number, elapsed: number) {
	let length = 0;
	const ends = delays.map((d) => {
		length += Math.max(d, 10);
		return length;
	});
	if (plays && elapsed >= length * plays)
		return { index: delays.length - 1, ended: true };
	return {
		index: ends.findIndex((end) => end > elapsed % length),
		ended: false,
	};
}
export function eta(done: number, total: number, elapsed: number) {
	return done > 0 && done < total
		? Math.ceil((elapsed * (total - done)) / done / 1000)
		: 0;
}
