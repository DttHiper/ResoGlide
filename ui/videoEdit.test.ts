import { test } from "node:test";
import assert from "node:assert/strict";
import {
	initialVideo,
	compatible,
	videoModelsReady,
	validVideoOutput,
	needsRife,
	validRate,
	durationLabel,
	parseTime,
	editIssue,
	outputDuration,
	sourcePosition,
	sampleStart,
	estimateLabel,
} from "./videoPlan.ts";

const clip = {
	fps: 30,
	mode: "CFR",
	duration: 60,
	formats: [{ ext: "mp4", copy: true }],
};
const cut = { ...initialVideo, spatial: false, startMs: 1250, endMs: 5750 };
const accept = (plan: typeof initialVideo, source = clip) =>
	compatible(source, plan, "mp4", 96, 64);
test("trim times accept seconds and timecodes while retaining milliseconds", () => {
	for (const [text, ms] of [
		["1.25", 1250],
		["1,250", 1250],
		["01:00.001", 60001],
		["1:02:03.1", 3723100],
		["120:00", 7200000],
		["0", 0],
	])
		assert.equal(parseTime(text), ms);
	for (const x of [
		"",
		"1:60",
		"1:",
		"-1",
		"1.0001",
		"NaN",
		"7200.1",
		"2e3",
		"1::1",
		"0:60:10",
	])
		assert.equal(parseTime(x), -1);
});
test("trim-only needs a selection, original audio copy cannot be used with edits", () => {
	assert.ok(accept(cut));
	assert.ok(!accept({ ...cut, startMs: 0, endMs: null }));
	assert.ok(!accept({ ...cut, copy: true }));
	assert.ok(videoModelsReady(cut, false, false));
	assert.equal(outputDuration(clip, cut), 4.5);
	for (const patch of [
		{ startMs: -1 },
		{ startMs: 1.3 },
		{ endMs: 1250 },
		{ endMs: 60001 },
		{ endMs: 0 },
		{ slow: 3 },
	])
		assert.ok(!accept({ ...cut, ...patch }));
});
test("slow motion scales only the selected range and requires RIFE even at native FPS", () => {
	const p = { ...cut, slow: 8 };
	assert.ok(accept(p));
	assert.ok(!videoModelsReady(p, false, false));
	assert.ok(videoModelsReady(p, false, true));
	assert.ok(!videoModelsReady({ ...p, spatial: true }, false, true));
	assert.equal(outputDuration(clip, p), 36);
	assert.ok(accept({ ...p, target: 60 }, { ...clip, mode: "VFR" }));
	assert.ok(!accept({ ...p, target: 0 }));
	assert.ok(!accept({ ...p, target: 3 }));
	assert.ok(!accept({ ...p, target: 121 }));
	assert.equal(
		editIssue({ ...clip, duration: 901 }, { ...initialVideo, slow: 8 }),
		"duration",
	);
	assert.ok(
		accept({ ...p, endMs: null, startMs: 1000 }, { ...clip, duration: 901 }),
	);
});
test("result playback and comparisons locate the correct source frames", () => {
	const p = { ...cut, slow: 4 };
	assert.equal(sourcePosition(2, p), 1.75);
	assert.equal(sourcePosition(0, p), 1.25);
	assert.equal(sourcePosition(18.01, p), 5.75);
	assert.equal(durationLabel(4, true), "00:04.000");
	assert.equal(durationLabel(64.3996, true), "01:04.400");
	assert.equal(sampleStart(0, clip, p), 1.25);
	assert.equal(sampleStart(45, clip, p), 3.75);
	assert.equal(sampleStart(34, clip, { ...p, endMs: 1600 }), 1.25);
	assert.equal(estimateLabel(61, false), "1 min 1 s");
	assert.equal(estimateLabel(3630, true), "1 sa 1 dk");
});
test("applying a video profile validates the current rate and dimensions before changing settings", () => {
	const axes = { width: null, height: null };
	const source = { video: clip, w: 1280, h: 720 };
	const motion = { ...initialVideo, target: 0 };
	assert.equal(validVideoOutput(source, motion, "mp4", 2, axes, true), true);
	for (const video of [
		{ ...clip, mode: "VFR" },
		{ ...clip, fps: 90 },
	])
		assert.equal(
			validVideoOutput({ ...source, video }, motion, "mp4", 2, axes, true),
			false,
		);
	assert.equal(
		validVideoOutput(
			source,
			motion,
			"mp4",
			2,
			{ width: 1280, height: 960 },
			true,
		),
		false,
	);
	const trim = { ...initialVideo, spatial: false };
	assert.equal(validVideoOutput(source, trim, "mp4", 2, axes, true), true);
	assert.equal(validVideoOutput(source, trim, "mp4", 2, axes), false);
	assert.equal(
		validVideoOutput(source, { ...trim, startMs: -1 }, "mp4", 2, axes, true),
		false,
	);
	assert.equal(
		validVideoOutput({ ...source, w: 1279 }, trim, "mp4", 2, axes, true),
		false,
	);
	assert.ok(needsRife({ ...trim, slow: 4 }));
	assert.ok(!needsRife(trim));
	const high = { ...clip, fps: 240 };
	assert.equal(validRate(high, { ...trim, slow: 2, target: 120 }), false);
	assert.equal(validRate(high, { ...trim, slow: 4, target: 120 }), true);
	assert.equal(validRate(high, { ...trim, slow: 4 }), false);
});
