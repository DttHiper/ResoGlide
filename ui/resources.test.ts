import { test } from "node:test";
import assert from "node:assert/strict";
import { resourceError } from "./resources.ts";

test("resource errors localize without truncating native paths", () => {
	const path = "C:\\Örnek\\model.onnx";
	for (const code of [
		"output_size",
		"output_encoding",
		"bmp_input",
		"invalid_denoise",
		"history_io",
		"history_corrupt",
		"history_missing",
		"history_open",
		"model_missing",
		"runtime_missing",
		"runtime_repair",
		"runtime_invalid",
		"ffmpeg_repair",
		"model_invalid",
		"model_io",
		"model_space",
		"model_network",
		"model_transfer",
		"model_selection",
		"model_busy",
		"model_protected",
		"runtime_load",
		"model_override",
		"runtime_override",
	]) {
		const message = `${code}:${path}`;
		const en = resourceError(message, false);
		const tr = resourceError(message, true);
		assert.notEqual(en, tr);
		assert.ok(en.endsWith(path) && tr.endsWith(path));
	}
	assert.equal(resourceError("Error: cancelled", true), "Error: cancelled");
});
