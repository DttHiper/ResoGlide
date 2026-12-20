import assert from "node:assert/strict";
import { test } from "node:test";
import {
	availability,
	canSetupTensorRT,
	complete,
	componentState,
	firstLaunch,
	type GpuStatus,
	gpuComponents,
	gpuError,
	gpuName,
	installerHint,
	setupBytes,
	setupComponents,
	toolError,
} from "./setupState.ts";

test("continue and skip persist only onboarding, never availability", () => {
	const data = new Map<string, string>();
	const store = {
		getItem: (key: string) => data.get(key) ?? null,
		setItem: (key: string, value: string) => data.set(key, value),
	};
	assert.ok(firstLaunch(store));
	assert.ok(complete(store));
	assert.equal(firstLaunch(store), false);
	assert.equal(
		complete({
			setItem() {
				throw Error();
			},
		}),
		false,
	);
});
test("legacy Pixelora onboarding flag migrates safely to ResoGlide", () => {
	const data = new Map<string, string>([["pixelora.setup.v1", "done"]]);
	const store = {
		getItem: (key: string) => data.get(key) ?? null,
		setItem: (key: string, value: string) => data.set(key, value),
	};
	assert.equal(firstLaunch(store), false);
	assert.equal(data.get("resoglide.setup.v1"), "done");
	assert.equal(data.get("pixelora.setup.v1"), "done");
});
test("photo, video upscaling and RIFE readiness are independent", () => {
	for (const status of [
		"ffmpeg:missing",
		"ffmpeg:version",
		"ffmpeg:license",
		"ffmpeg:capabilities",
		"ffmpeg:changed",
		"ffmpeg:unsafe",
		"ffmpeg:invalid",
		"ffmpeg:storage",
	]) {
		assert.deepEqual(availability(true, true, status, true, true), {
			images: true,
			tools: false,
			motion: false,
			aiVideo: false,
		});
		assert.notEqual(toolError(status, true), toolError(status, false));
	}
	assert.deepEqual(availability(false, true, "9.1", true, true), {
		images: false,
		tools: true,
		motion: false,
		aiVideo: false,
	});
	assert.equal(availability(true, true, "9.1", false, true).aiVideo, false);
	assert.equal(availability(true, false, "9.1", true, false).aiVideo, true);
});
test("FPS only requires RIFE, tools and runtime", () => {
	assert.equal(availability(true, false, "9.1", false, true).motion, true);
	assert.equal(availability(true, true, "9.1", true, false).motion, false);
});
test("runtime labels separate the platform default from an optional selection", () => {
	assert.equal(gpuName("default", true), "DirectML");
	assert.equal(gpuName("default", false), "CPU");
	assert.equal(gpuName("cuda", false), "NVIDIA CUDA");
	assert.equal(gpuName("migraphx", false), "AMD MIGraphX");
	assert.equal(gpuName("openvino", false), "Intel OpenVINO");
	for (const code of [
		"cuda",
		"changed",
		"storage",
		"unsafe",
		"network",
		"invalid",
		"provider",
		"cancelled",
	]) {
		assert.notEqual(gpuError(code, true), gpuError(code, false));
	}
});

test("Windows CUDA errors identify the dependency and suggest a fix in both languages", () => {
	for (const tr of [true, false]) {
		const missing = gpuError("cuda:missing:cublas64_12.dll", tr);
		const load = gpuError("cuda:load:cublas64_12.dll", tr);
		assert.match(missing, /cublas64_12\.dll/);
		assert.match(missing, /CUDA Toolkit 12/);
		assert.match(missing, /PATH/);
		assert.match(load, /cublas64_12\.dll/);
		assert.notEqual(missing, load);
		assert.match(gpuError("cuda:missing:cudnn64_9.dll", tr), /cuDNN 9/);
		assert.match(gpuError("cuda:driver", tr), /NVIDIA/);
		assert.match(gpuError("cuda:runtime", tr), /ONNX Runtime/);
		assert.doesNotMatch(
			gpuError("cuda:load:C:\\private\\file.dll", tr),
			/private/,
		);
	}
});

test("Windows setup counts only approved downloads and never marks untested cuDNN ready", () => {
	const plan = { toolkit: 16498848, cudnn: 737292504, runtime: 326087140 };
	assert.equal(setupBytes(plan), 1079878492);
	assert.equal(setupBytes({ ...plan, runtime: 0 }), 753791352);
	assert.equal(componentState("cudnn", { ...plan, cudnn: 0 }), "pending");
	assert.equal(componentState("runtime", { ...plan, runtime: 0 }), "ready");
	assert.equal(componentState("toolkit", plan), "missing");
	const progress = {
		part: "cudnn",
		phase: "install",
		received: 0,
		total: 0,
	} as const;
	assert.equal(componentState("toolkit", plan, progress), "ready");
	assert.equal(componentState("cudnn", plan, progress), "install");
	assert.equal(componentState("runtime", plan, progress), "missing");
	assert.equal(
		componentState("cudnn", plan, { ...progress, part: "runtime" }),
		"ready",
	);
});

test("setup instructions distinguish Windows consent, CUDA selection and reboot", () => {
	for (const tr of [true, false]) {
		assert.match(installerHint("cudnn", tr, "cuda12"), /CUDA 12\.x/);
		assert.match(installerHint("toolkit", tr), /NVIDIA/);
		assert.match(
			gpuError("cuda:reboot", tr),
			tr ? /Windows’u yeniden başlat/ : /Restart Windows/,
		);
		for (const issue of [
			"launch",
			"installer",
			"reboot",
			"rescan",
			"toolkit",
			"cudnn",
		]) {
			assert.notEqual(gpuError(`cuda:${issue}`, tr), gpuError("unknown", tr));
		}
	}
});

test("CUDA labels distinguish the selected major and previously verified runtime", () => {
	assert.equal(gpuName("cuda", true, "cuda13"), "NVIDIA CUDA 13");
	assert.equal(gpuName("cuda", false, "cuda12"), "NVIDIA CUDA 12");
	assert.equal(gpuName("cuda", true, "cuda"), "NVIDIA CUDA 12");
	assert.equal(gpuComponents("cuda13").toolkit, "CUDA Toolkit 13");
	assert.equal(gpuComponents("cuda13").runtime, "ONNX Runtime 1.32.0");
	assert.equal(gpuComponents("cuda").runtime, "ONNX Runtime 1.23.2");
	assert.equal(setupBytes({ toolkit: 0, cudnn: 0, runtime: 0 }), 0);
	assert.equal(
		setupBytes({ toolkit: 0, cudnn: 1895512288, runtime: 321768973 }),
		2217281261,
	);
});

test("setup instructions and dependency errors identify CUDA 13 without recommending 12", () => {
	for (const tr of [true, false]) {
		assert.match(installerHint("cudnn", tr, "cuda13"), /CUDA 13/);
		assert.match(gpuError("cuda:load:cublas64_13.dll", tr), /CUDA Toolkit 13/);
		assert.match(gpuError("cuda:driver13", tr), /CUDA 13/);
		assert.match(
			gpuError("cuda:missing:libcublasLt.so.13", tr),
			/libcublasLt.so.13/,
		);
		assert.match(gpuError("cuda:cudnn13", tr), /CUDA 13/);
		assert.doesNotMatch(gpuError("cuda:load:cudnn64_9.dll", tr), /CUDA 12 /);
	}
});

test("display the toolkit minor but guide cuDNN setup by CUDA family", () => {
	assert.equal(gpuComponents("cuda13", 13050).toolkit, "CUDA Toolkit 13.5");
	for (const tr of [true, false]) {
		assert.match(installerHint("cudnn", tr, "cuda12"), /CUDA 12\.x/);
		assert.match(installerHint("cudnn", tr, "cuda13"), /CUDA 13\.x/);
	}
});

test("show exact NVIDIA releases before approving downloads", () => {
	const names = setupComponents({
		variant: "cuda13",
		cuda_version: null,
		toolkit_release: [13, 5, 1],
		cudnn_release: [9, 29, 0],
		toolkit: 9292688,
		cudnn: 1895512288,
		runtime: 0,
	});
	assert.equal(names.toolkit, "CUDA Toolkit 13.5.1");
	assert.equal(names.cudnn, "cuDNN 9.29.0");
});

test("TensorRT setup requires a supported active Windows CUDA runtime", () => {
	const ready: GpuStatus = {
		windows: true,
		trt_supported: true,
		trt_failed: false,
		trt_pending: false,
		trt_version: null,
		active: "cuda",
		selected: "cuda",
		active_cuda: "cuda13",
		selected_cuda: "cuda13",
		restart: false,
		issue: null,
	};
	assert.ok(canSetupTensorRT(ready));
	for (const change of [
		{ windows: false },
		{ trt_supported: false },
		{ restart: true },
		{ issue: "changed" },
		{ selected_cuda: "cuda12" as const },
		{ active: null },
	])
		assert.equal(canSetupTensorRT({ ...ready, ...change }), false);
});
