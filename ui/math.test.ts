import { test } from "node:test";
import assert from "node:assert/strict";
import { output, fit, clamp } from "./math.ts";
test("odd dimensions and output limits", () => {
	assert.deepEqual(output(337, 101, 2), {
		width: 674,
		height: 202,
		valid: true,
	});
	assert.equal(output(1920, 1080, 4).valid, true);
	assert.equal(output(2000, 1126, 4).valid, false);
	assert.equal(output(4096, 1, 4).valid, false);
});
test("fit and pan keep images reachable", () => {
	assert.equal(fit(800, 600, 448, 648), 0.5);
	assert.equal(clamp(-200, 75), -75);
	assert.equal(clamp(10, 0), 0);
});
import {
	anchored,
	zoomBy,
	wheel,
	providerName,
	parseProviderEvidence,
	explainDiagnosticNote,
} from "./math.ts";
test("wheel, pinch and scroll use bounded deltas", () => {
	assert.deepEqual(wheel(3, 1, 0, false), { dx: 1, dy: 3, log: 0 });
	assert.equal(wheel(120, 0, 0, true).log, -0.12);
	assert.equal(wheel(120, 0, 0, false, true).dy, 120);
	assert.equal(wheel(180, 0, 0, false, true).log, 0);
	assert.equal(wheel(-600, 0, 0, false).log, 0.12);
	assert.ok(wheel(100, 0, 0, false).log < 0);
	assert.ok(wheel(-3, 0, 1, false).log > 0);
	assert.ok(wheel(0, 0, 0, true).log === 0);
	assert.ok(zoomBy(1, 100 * wheel(-2, 0, 0, true).log, 1) < 1.16);
	assert.equal(anchored(12, 100, 2), -76);
	assert.equal(zoomBy(16, 1, 0.5), 16);
	const tiny = fit(4, 2, 420, 300);
	assert.equal(zoomBy(tiny, 1, tiny), tiny);
	assert.equal(fit(744, 492, 420, 540), 0.5);
	assert.equal(
		providerName("CPUExecutionProvider + CoreMLExecutionProvider", true),
		"Core ML + CPU",
	);
});
import { timeline, eta } from "./math.ts";
test("variable delays, finite playback, loop and ETA", () => {
	const ds = [40, 120, 80];
	assert.equal(timeline(ds, 2, 40).index, 1);
	assert.equal(timeline(ds, 2, 159).index, 1);
	assert.equal(timeline(ds, 2, 240).index, 0);
	assert.deepEqual(timeline(ds, 2, 480), { index: 2, ended: true });
	assert.deepEqual(timeline(ds, 0, 480), { index: 0, ended: false });
	assert.equal(eta(0, 3, 10), 0);
	assert.equal(eta(2, 6, 2500), 5);
});

test("one locked axis follows each source, two axes are exact", () => {
	const wide = { width: 501, height: null };
	assert.deepEqual(output(400, 201, 2, wide), {
		width: 501,
		height: 252,
		valid: true,
	});
	assert.equal(output(400, 300, 2, wide).height, 376);
	assert.equal(output(401, 200, 2, { width: null, height: 100 }).width, 201);
	assert.deepEqual(output(401, 200, 2, { width: 41, height: 13 }), {
		width: 41,
		height: 13,
		valid: true,
	});
	assert.equal(output(400, 1, 2, { width: 1, height: null }).height, 1);
});
test("intermediate and custom media bounds are independent", () => {
	for (const width of [-1, 0, 1.5, NaN, Infinity, 401, 16384, 2 ** 32]) {
		assert.equal(output(100, 80, 2, { width, height: null }).valid, false);
	}
	assert.equal(output(4096, 2, 4, { width: 500, height: null }).valid, false);
	assert.equal(
		output(2000, 1500, 2, { width: 8000, height: 6000 }).valid,
		false,
	);
	assert.equal(
		output(500, 500, 2, { width: 2000, height: null }, 40).valid,
		false,
	);
	assert.equal(
		output(500, 500, 4, { width: 100, height: null }, 40).valid,
		false,
	);
});

test("a dynamic retry does not claim hardware execution", () => {
	assert.equal(
		providerName("retry_dynamic", false),
		"Retrying with dynamic shapes",
	);
	assert.equal(
		providerName("retry_dynamic", true),
		"Dinamik boyutlarla yeniden deneniyor",
	);
});

test("hardware and runtime details cannot promote CPU execution", () => {
	const cpu =
		"CPUExecutionProvider (session=CPU · adapter=Metal device · ORT CPU=yes CoreML=yes)";
	assert.equal(providerName(cpu, false), "CPU");
	assert.equal(
		providerName(
			"CoreMLExecutionProvider (session=Core ML fixed · ORT CPU=yes)",
			true,
		),
		"Core ML",
	);
	assert.equal(providerName("retry_cpu", true), "CPU’ya geçiliyor");
	assert.equal(providerName("Metal device", false), "Execution unconfirmed");
});

test("NVIDIA CUDA and TensorRT execution and fallback labels", () => {
	assert.equal(
		providerName("CUDAExecutionProvider (session=CUDA#0 fixed)", false),
		"CUDA",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider + CUDAExecutionProvider (session=CUDA#0 fixed)",
			true,
		),
		"CUDA + CPU",
	);
	assert.equal(
		providerName("TensorrtExecutionProvider (session=TensorRT#0 fixed)", false),
		"TensorRT",
	);
	assert.equal(
		providerName(
			"CUDAExecutionProvider + TensorrtExecutionProvider (session=TensorRT#0 fixed)",
			true,
		),
		"TensorRT + CUDA",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider + CUDAExecutionProvider + TensorrtExecutionProvider",
			false,
		),
		"TensorRT + CUDA + CPU",
	);
	assert.equal(providerName("retry_cuda", false), "Retrying with CUDA");
	assert.equal(providerName("retry_cuda", true), "CUDA ile yeniden deneniyor");
	assert.equal(
		providerName(
			"CPUExecutionProvider (session=CPU · fallback: CUDA unavailable in loaded runtime)",
			false,
		),
		"CPU · CUDA unavailable",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider (session=CPU · fallback: CUDA unavailable in loaded runtime)",
			true,
		),
		"CPU · CUDA kullanılamadı",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider (session=TensorRT#0 fixed · TensorRT assigned no kernels)",
			false,
		),
		"CPU · TensorRT unavailable",
	);
	assert.equal(
		providerName("NVIDIA GeForce RTX 4090", false),
		"Execution unconfirmed",
	);
	assert.equal(
		providerName("NVIDIA GeForce RTX 4090", true),
		"Çalıştırma doğrulanmadı",
	);
});

test("AMD DirectML, MIGraphX and Intel OpenVINO GPU labels and fallbacks", () => {
	assert.equal(
		providerName("DmlExecutionProvider (session=DirectML#0 fixed)", false),
		"DirectML",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider + DmlExecutionProvider (session=DirectML#1 fixed)",
			true,
		),
		"DirectML + CPU",
	);
	assert.equal(
		providerName("MIGraphXExecutionProvider (session=MIGraphX#0 fixed)", false),
		"MIGraphX",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider + MIGraphXExecutionProvider (session=MIGraphX#0 dynamic)",
			true,
		),
		"MIGraphX + CPU",
	);
	assert.equal(
		providerName(
			"OpenVINOExecutionProvider (session=OpenVINO GPU.0 plugin fixed)",
			false,
		),
		"OpenVINO GPU",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider + OpenVINOExecutionProvider (session=OpenVINO GPU.0 fixed)",
			true,
		),
		"OpenVINO GPU + CPU",
	);
	// Never mislabel OpenVINO CPU execution as GPU acceleration.
	assert.equal(
		providerName("OpenVINOExecutionProvider (session=OpenVINO CPU)", false),
		"OpenVINO CPU",
	);
	assert.equal(
		providerName("retry_directml", false),
		"Retrying with DirectML",
	);
	assert.equal(
		providerName("retry_directml", true),
		"DirectML ile yeniden deneniyor",
	);
	assert.equal(
		providerName("retry_migraphx", false),
		"Retrying with MIGraphX",
	);
	assert.equal(
		providerName("retry_migraphx", true),
		"MIGraphX ile yeniden deneniyor",
	);
	assert.equal(
		providerName("retry_openvino", false),
		"Retrying with OpenVINO GPU",
	);
	assert.equal(
		providerName("retry_openvino", true),
		"OpenVINO GPU ile yeniden deneniyor",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider (session=CPU · fallback: DirectML unavailable in loaded runtime)",
			false,
		),
		"CPU · DirectML unavailable",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider (session=CPU · fallback: MIGraphX runtime libraries unavailable)",
			true,
		),
		"CPU · MIGraphX kullanılamadı",
	);
	assert.equal(
		providerName(
			"CPUExecutionProvider (session=OpenVINO GPU.0 plugin fixed · OpenVINO GPU assigned no kernels)",
			false,
		),
		"CPU · OpenVINO GPU unavailable",
	);
});

test("CPU fallback labels ignore providers listed in hardware diagnostics", () => {
	const summary =
		"CPUExecutionProvider (session=CPU · CUDA=yes TRT=no DML=no OpenVINO=no";
	assert.equal(
		providerName(
			`${summary} · fallback: CUDA#0 fixed initialization: error)`,
			true,
		),
		"CPU · CUDA kullanılamadı",
	);
	assert.equal(
		providerName(`${summary} · DirectML assigned no kernels)`, false),
		"CPU · DirectML unavailable",
	);
});

test("a retry that executes on CUDA never reports a switch to CPU", () => {
	for (const reason of [
		"TensorRT assigned no kernels (executed on CUDA)",
		"fallback: TensorRT#0 fixed initialization: error",
	]) {
		const evidence = parseProviderEvidence(
			`CUDAExecutionProvider (session=CUDA#0 fixed · ${reason})`,
			true,
		);
		assert.equal(evidence.used, "CUDA");
		assert.ok(evidence.rawFallback.includes("TensorRT"));
		assert.ok(!evidence.fallback.includes("CPU"));
	}
});

test("provider evidence parsing and localized diagnostic explanations", () => {
	const coreml = parseProviderEvidence(
		"CPUExecutionProvider + CoreMLExecutionProvider (session=Core ML fixed · aarch64 · adapter=Apple M4 · ORT CPU=yes CoreML=yes)",
		false,
	);
	assert.equal(coreml.used, "Core ML + CPU");
	assert.equal(coreml.initialized, "Core ML fixed");
	assert.equal(coreml.fallback, "");

	const missingRt = parseProviderEvidence(
		"CPUExecutionProvider (session=CPU · x86_64 · fallback: CUDA unavailable in loaded runtime)",
		true,
	);
	assert.equal(missingRt.used, "CPU · CUDA kullanılamadı");
	assert.equal(missingRt.initialized, "CPU");
	assert.ok(missingRt.fallback.includes("CUDA"));

	const initFail = parseProviderEvidence(
		"CPUExecutionProvider (session=CPU · fallback: DirectML#0 fixed initialization: device removed)",
		false,
	);
	assert.equal(initFail.initialized, "CPU");
	assert.ok(initFail.fallback.includes("CPU"));

	const noKernel = parseProviderEvidence(
		"CPUExecutionProvider (session=Core ML fixed · Core ML assigned no kernels)",
		false,
	);
	assert.equal(noKernel.initialized, "Core ML fixed");
	assert.ok(noKernel.fallback.includes("no kernels"));

	for (const note of [
		"NVIDIA driver CUDA 11.8 < 12.0 required by runtime",
		"MIGraphX runtime libraries unavailable",
		"Intel GPU detected without OpenVINO GPU runtime (Level Zero/OpenCL)",
		"AMD Radeon RX 5700 XT (gfx1010, 8192 MiB) unsupported by MIGraphX",
		"only software display adapter detected (DirectML requires hardware GPU)",
		"no compatible GPU or acceleration runtime detected; using CPU",
		"runtime_missing:/tmp",
	]) {
		assert.notEqual(
			explainDiagnosticNote(note, false),
			explainDiagnosticNote(note, true),
		);
	}
});
