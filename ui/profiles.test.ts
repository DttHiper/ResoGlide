import { test } from "node:test";
import assert from "node:assert/strict";
import {
	makeProfile,
	readProfiles,
	addProfile,
	profilePlan,
} from "./profileStore.ts";
import { initialVideo } from "./videoPlan.ts";
const options = {
	model: "animevideov3",
	scale: 2,
	format: "mp4",
	compact: true,
	auto: true,
	denoise: 0,
	processor: "gpu",
	quality: 75,
	compression: 0,
	width: null,
	height: null,
};
test("a video profile keeps preferences, never file details, playhead, sleep, or recovery state", () => {
	const p = makeProfile(
		"  4x slow  ",
		"video",
		{ ...options, path: "input.mp4", sleepAfter: true },
		{
			...initialVideo,
			slow: 4,
			startMs: 300,
			endMs: 900,
			resume: "abcd",
			output: "folder",
		},
	);
	assert.equal(p.name, "4x slow");
	assert.deepEqual(p.settings, options);
	assert.deepEqual(p.plan, {
		target: null,
		copy: false,
		spatial: true,
		software: false,
		slow: 4,
	});
	assert.deepEqual(readProfiles(JSON.stringify([p])), [p]);
	assert.equal(
		profilePlan(p.plan, { ...initialVideo, startMs: 900, endMs: 3500 }).startMs,
		900,
	);
	assert.equal(
		profilePlan(
			{ ...p.plan, slow: 1, copy: true },
			{ ...initialVideo, startMs: 900 },
		).copy,
		false,
	);
});
test("profiles are bounded, case-insensitive by name per workspace, and validated on load", () => {
	const photo = { ...options, model: "anime", format: "png" };
	const first = makeProfile("Test", "still", photo);
	const second = makeProfile("test", "still", photo);
	const batch = makeProfile("Test", "batch", { ...photo, format: "auto" });
	const list = addProfile([first], batch);
	assert.equal(list.length, 2);
	assert.throws(() => addProfile(list, second));
	assert.deepEqual(readProfiles(null), []);
	for (const text of [
		"{}",
		"{",
		JSON.stringify([{ ...first, name: "  " }]),
		JSON.stringify([first, first]),
	])
		assert.throws(() => readProfiles(text));
	for (const invalid of [
		{ model: "abc" },
		{ width: -2 },
		{ format: "mp4" },
		{ quality: 0 },
		{ scale: 8 },
		{ processor: "other" },
	]) {
		assert.throws(() =>
			readProfiles(
				JSON.stringify([{ ...first, settings: { ...photo, ...invalid } }]),
			),
		);
	}
	for (const invalid of [
		{ target: 121 },
		{ slow: 3 },
		{ target: -1 },
		{ target: 0, slow: 8 },
		{ slow: 2, copy: true },
	]) {
		assert.throws(() =>
			makeProfile("Invalid", "video", options, { ...initialVideo, ...invalid }),
		);
	}
});
