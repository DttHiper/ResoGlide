import assert from "node:assert/strict";
import { test } from "node:test";
import {
	availability,
	complete,
	componentState,
	firstLaunch,
	gpuComponents,
	gpuError,
	gpuName,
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
	assert.equal(gpuName("default"), "CPU");
	assert.equal(gpuName("cuda"), "NVIDIA CUDA");
	assert.equal(gpuName("migraphx"), "AMD MIGraphX");
	assert.equal(gpuName("openvino"), "Intel OpenVINO");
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

test("Linux CUDA labels distinguish the selected major and offline cache", () => {
	assert.equal(gpuName("cuda", "cuda13"), "NVIDIA CUDA 13");
	assert.equal(gpuName("cuda", "cuda12"), "NVIDIA CUDA 12");
	assert.equal(gpuName("cuda", "cuda"), "NVIDIA CUDA 12");
	assert.equal(gpuComponents("cuda13", 13050).toolkit, "CUDA Toolkit 13.5");
	assert.equal(gpuComponents("cuda13").runtime, "ONNX Runtime 1.32.0");
	assert.equal(gpuComponents("cuda").runtime, "ONNX Runtime 1.23.2");
});

test("only the Linux ONNX Runtime needs a download after the host checks", () => {
	const plan = { runtime: 245630872 };
	assert.equal(componentState("toolkit", plan), "ready");
	assert.equal(componentState("cudnn", plan), "ready");
	assert.equal(componentState("runtime", plan), "missing");
	assert.equal(componentState("runtime", { runtime: 0 }), "ready");
	for (const phase of ["download", "check"] as const) {
		const progress = { phase, received: 0, total: plan.runtime };
		assert.equal(componentState("runtime", plan, progress), phase);
		assert.equal(componentState("cudnn", plan, progress), "ready");
	}
});

test("Linux setup explains missing dependencies without echoing paths", () => {
	for (const tr of [true, false]) {
		assert.match(gpuError("cuda:driver", tr), /NVIDIA/);
		assert.match(gpuError("cuda:runtime", tr), /ONNX Runtime/);
		assert.match(gpuError("cuda:driver13", tr), /CUDA 13/);
		assert.match(
			gpuError("cuda:missing:libcublasLt.so.13", tr),
			/libcublasLt\.so\.13/,
		);
		assert.match(gpuError("cuda:cudnn13", tr), /CUDA 13/);
		assert.notEqual(gpuError("cuda:rescan", tr), gpuError("unknown", tr));
		assert.doesNotMatch(
			gpuError("cuda:missing:/private/libcudart.so.12", tr),
			/private/,
		);
	}
});
