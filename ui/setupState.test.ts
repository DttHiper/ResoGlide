import { test } from "node:test";
import assert from "node:assert/strict";
import {
	availability,
	complete,
	firstLaunch,
	toolError,
	gpuError,
	gpuName,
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
test("image AI and CPU interpolation are independent", () => {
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
		assert.deepEqual(availability(true, true, status), {
			images: true,
			motion: false,
			aiVideo: false,
		});
		assert.notEqual(toolError(status, true), toolError(status, false));
	}
	assert.deepEqual(availability(false, true, "9.1"), {
		images: false,
		motion: true,
		aiVideo: false,
	});
	assert.equal(availability(true, false, "9.1").aiVideo, false);
	assert.equal(availability(true, true, "9.1").aiVideo, true);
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
