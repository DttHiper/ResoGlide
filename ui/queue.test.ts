import assert from "node:assert/strict";
import { test } from "node:test";
import {
	formatOf,
	issue,
	processorHint,
	processorLabel,
	processorOf,
	summary,
	newer,
	blocksUpdate,
} from "./queue.ts";
import { resourceError } from "./resources.ts";
const job = {
	state: "pending",
	settings: { model: "anime", auto: true, scale: 2, format: "auto" },
	done: 0,
	total: 10,
	tiles: 9,
	first: 0,
	inferred: 0,
	elapsed: 0,
	w: 128,
	h: 128,
	frames: 0,
	alpha: true,
};
test("batch formats and output limits", () => {
	assert.equal(formatOf(job), "png");
	assert.equal(formatOf({ ...job, frames: 2 }), "webp");
	assert.equal(formatOf({ ...job, frames: 2, gif: true }), "gif");
	assert.equal(
		issue({ ...job, settings: { ...job.settings, format: "jpg" } }),
		"batch_format:",
	);
	assert.equal(issue({ ...job, w: 8192 }), "batch_limit:");
	assert.equal(issue({ ...job, frames: 600, w: 512, h: 512 }), "batch_limit:");
	assert.equal(issue(job), "");
});
test("overall progress separates failures and uses measured rates by model", () => {
	assert.equal(summary([job]).seconds, 0);
	const active = {
		...job,
		state: "processing",
		done: 4,
		elapsed: 9500,
		first: 8000,
		inferred: 9500,
	};
	const s = summary([
		{ ...job, state: "failed" },
		active,
		job,
		{
			...job,
			state: "completed",
			settings: { ...job.settings, model: "x2plus" },
			done: 10,
			elapsed: 10000,
		},
	]);
	assert.equal(s.value, 2.4);
	assert.equal(s.completed.length, 1);
	assert.equal(s.current, 3);
	assert.equal(s.seconds, 7);
});
test("late queue replies never replace a newer snapshot", () => {
	const q = { version: 5 };
	assert.equal(newer(q, { version: 4 }), q);
	assert.equal(newer(q, { version: 6 }).version, 6);
});
test("queue errors have English and Turkish guidance", () => {
	for (const code of [
		"queue_loading",
		"queue_io",
		"queue_schema",
		"queue_locked",
		"queue_corrupt",
		"queue_interrupted",
		"batch_limit",
		"batch_folder",
		"batch_duplicate",
		"batch_input",
		"batch_export",
		"batch_format",
		"batch_inference",
		"batch_full",
		"batch_changed",
		"batch_pinned",
	]) {
		assert.notEqual(
			resourceError(`${code}:`, true),
			resourceError(`${code}:`, false),
		);
	}
});

test("cold launch and encoding are timed separately", () => {
	const cold = {
		...job,
		state: "processing",
		done: 1,
		elapsed: 8000,
		first: 8000,
		inferred: 8000,
	};
	assert.equal(summary([cold]).seconds, 0);
	const exporting = {
		...cold,
		done: 11,
		total: 16,
		elapsed: 10060,
		inferred: 10000,
	};
	assert.equal(summary([exporting]).current, 1);
	assert.equal(summary([{ ...exporting, stopping: true }]).seconds, 0);
});

test("jobs validate custom bounds and reject incompatible bitmap exports", () => {
	const settings = { ...job.settings, width: 300, height: null, format: "bmp" };
	assert.equal(issue({ ...job, settings }), "batch_format:");
	assert.equal(issue({ ...job, settings, alpha: false }), "");
	assert.equal(issue({ ...job, settings, frames: 2 }), "batch_format:");
	assert.equal(
		issue({ ...job, settings: { ...settings, width: 513 }, alpha: false }),
		"output_size:",
	);
});

test("processor preferences migrate legacy settings and localize cleanly", () => {
	assert.equal(processorOf({ auto: true }), "auto");
	assert.equal(processorOf({ auto: false }), "cpu");
	assert.equal(processorOf({ auto: true, processor: "gpu" }), "gpu");
	assert.equal(processorOf({ auto: false, processor: "auto" }), "auto");
	assert.equal(processorLabel("auto", false), "Automatic");
	assert.equal(processorLabel("auto", true), "Otomatik");
	assert.equal(processorLabel("gpu", false), "GPU + CPU");
	assert.equal(processorLabel("gpu", true), "GPU + CPU");
	assert.equal(processorLabel("cpu", false), "CPU only");
	assert.equal(processorLabel("cpu", true), "Yalnızca CPU");
	assert.notEqual(processorHint("auto", false), processorHint("gpu", false));
	assert.notEqual(processorHint("gpu", false), processorHint("cpu", false));
	assert.notEqual(
		resourceError("invalid_processor:", false),
		resourceError("invalid_processor:", true),
	);
});

test("recovery blocks installation but never enters the runnable count", () => {
	const review = { ...job, state: "failed", review: true };
	assert.equal(summary([review, job]).pending.length, 1);
	assert.equal(blocksUpdate({ jobs: [review] }), true);
	assert.equal(blocksUpdate({ jobs: [], problem: "queue_corrupt:" }), true);
	assert.equal(blocksUpdate({ jobs: [], unsaved: true }), true);
	assert.equal(blocksUpdate({ jobs: [{ state: "cancelled" }] }), false);
});
