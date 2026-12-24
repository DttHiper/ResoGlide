import { test } from "node:test";
import assert from "node:assert/strict";
import { affectedJobs } from "./videoPlan.ts";

test("update impact includes combined jobs losing RIFE and excludes existing retired models", () => {
	const jobs = [
		{ id: "a", requires: ["animevideov3"], reason: null },
		{ id: "b", requires: ["general-x4v3", "rife"], reason: null },
		{ id: "c", requires: ["rife"], reason: "source" },
		{ id: "d", requires: ["old"], reason: "model" },
	].map((job) => ({
		...job,
		source: "clip.mp4",
		path: "out.mp4",
		model: "mode",
		frames: 1,
		bytes: 1,
	}));
	assert.deepEqual(affectedJobs(jobs, undefined), []);
	assert.deepEqual(
		affectedJobs(jobs, ["animevideov3", "general-x4v3"]).map((j) => j.id),
		["b", "c"],
	);
	assert.deepEqual(
		affectedJobs(jobs, ["animevideov3", "general-x4v3", "rife"]),
		[],
	);
});
