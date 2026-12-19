import assert from "node:assert/strict";
import { test } from "node:test";
import { filterHistory } from "./historyFilter.ts";
const rows = [
	{
		source: "/İş/10.png",
		output: null,
		end: 2,
		elapsed: 4,
		state: "cancelled",
		frames: 0,
		settings: { model: "anime", format: "png" },
	},
	{
		source: "C:\\2.gif",
		output: "C:\\saved.gif",
		end: 1,
		elapsed: 10,
		batch: true,
		frames: 2,
		state: "completed",
		settings: { model: "x4plus", format: "gif" },
	},
];
test("history search and filters respect Turkish paths, outputs and model", () => {
	for (const [query, filter, index] of [
		["iş", "single", 0],
		["anime", "cancelled", 0],
		["saved", "animation", 1],
		["X4PLUS", "batch", 1],
	] as const)
		assert.deepEqual(filterHistory(rows, query, filter, "newest", true), [
			rows[index],
		]);
	assert.equal(filterHistory(rows, "anime", "batch", "name", false).length, 0);
});
test("history order is numeric, stable and non-mutating", () => {
	for (const key of ["oldest", "duration", "name"])
		assert.equal(filterHistory(rows, "", "", key, false)[0], rows[1]);
	assert.equal(filterHistory(rows, "", "", "newest", false)[0].end, 2);
	assert.equal(rows[0].end, 2);
});
