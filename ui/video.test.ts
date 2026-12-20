import assert from "node:assert/strict";
import { test } from "node:test";
import {
	compatible,
	videoModelsReady,
	initialVideo,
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
