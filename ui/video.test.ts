import assert from "node:assert/strict";
import { test } from "node:test";
import {
	compatible,
	videoModelsReady,
	videoModes,
	initialVideo,
	frameProgress,
	clock,
	stage,
	rateLabel,
	durationLabel,
} from "./videoPlan.ts";
import { filterHistory } from "./historyFilter.ts";
const clip = {
	fps: 29.97,
	mode: "CFR",
	formats: [
		{ ext: "mp4", copy: true },
		{ ext: "webm", copy: false },
	],
};
test("video inspector gates combined, motion and audio against capabilities", () => {
	const accept = (
		target: number | null,
		spatial = true,
		mode = "CFR",
		format = "mp4",
		w = 128,
	) =>
		compatible(
			{ ...clip, mode },
			{ ...initialVideo, spatial, target, copy: true },
			format,
			w,
			96,
		);
	assert.ok(accept(null));
	assert.ok(accept(0, false));
	assert.ok(accept(120, true, "VFR"));
	assert.ok(!accept(0, true, "VFR"));
	assert.ok(!accept(null, false));
	assert.ok(!accept(29));
	assert.ok(!accept(121));
	assert.ok(!accept(60, true, "CFR", "webm"));
	assert.ok(!accept(60, true, "CFR", "mp4", 127));
	assert.ok(!accept(60, true, "CFR", "mp4", 7682));
	assert.equal(clock(64.3), "01:04");
	assert.equal(stage("Assembling", true), "Video birleştiriliyor");
});
test("video history remains distinct even without a known frame count", () => {
	for (const frames of [0, 12]) {
		const row = { source: "movie.mov", settings: { format: "mp4" }, frames };
		for (const filter of ["video", "animation", "still"])
			assert.equal(
				filterHistory([row], "", filter, "newest", false).length,
				Number(filter === "video"),
			);
	}
});

test("inspector retains fractional cadence and millisecond durations", () => {
	assert.equal(rateLabel(24), "24");
	assert.equal(rateLabel(30000 / 1001), "29.97");
	assert.equal(rateLabel(24000 / 1001), "23.976");
	assert.equal(durationLabel(4.004), "00:04.004");
	assert.equal(durationLabel(59.9999), "01:00");
	assert.equal(durationLabel(62.25), "01:02.250");
});

test("video mode order, labels and model identities stay paired", () => {
	assert.deepEqual(
		videoModes.map((m) => [m.tr, m.en, m.name, m.id]),
		[
			["Hızlı", "Fast", "AnimeVideo-v3", "animevideov3"],
			["Kaliteli", "Quality", "General-x4v3", "general-x4v3"],
		],
	);
});

test("only requested video models gate export", () => {
	const both = { ...initialVideo, target: 0 };
	const fps = { ...both, spatial: false };
	assert.ok(videoModelsReady(initialVideo, true, false));
	assert.ok(!videoModelsReady(initialVideo, false, true));
	assert.ok(videoModelsReady(fps, false, true));
	assert.ok(!videoModelsReady(fps, true, false));
	assert.ok(!videoModelsReady(both, true, false));
	assert.ok(!videoModelsReady(both, false, true));
	assert.ok(videoModelsReady(both, true, true));
});

test("tile progress advances before frame one and counts committed frames once", () => {
	const progress = (frames: number, tiles: number) =>
		frameProgress("Enhancing", frames, 278, tiles, 220);
	assert.equal(progress(0, 1)?.value, 1 / 220);
	assert.equal(progress(0, 110)?.value, 0.5);
	assert.equal(progress(0, 220)?.value, progress(1, 0)?.value);
	assert.equal(progress(120, 55)?.value, 120.25);
	assert.equal(progress(278, 0), undefined);
	assert.equal(frameProgress("Enhancing", 3, null, 2, 4)?.value, 3.5);
	assert.equal(frameProgress("Enhancing", 3, 5, 1, 1), undefined);
	assert.equal(frameProgress("Assembling", 3, 5, 220, 220), undefined);
	assert.equal(frameProgress("Checkpointing", 2, 5, 220, 220), undefined);
});
