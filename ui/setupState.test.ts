import { test } from "node:test";
import assert from "node:assert/strict";
import {
	availability,
	complete,
	firstLaunch,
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
