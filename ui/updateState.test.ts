import assert from "node:assert/strict";
import test from "node:test";
import {
	automatic,
	enabled,
	nextAction,
	startupOffer,
	progress,
	type Snapshot,
	updateMessage,
	busyMessage,
} from "./updateState.ts";

const idle: Snapshot = {
	current_version: "0.0.0",
	target: "darwin-aarch64",
	configured: true,
	self_update_supported: true,
	disabled_reason: null,
	auto_check: false,
	phase: "idle",
	available: null,
	downloaded_bytes: 0,
	total_bytes: null,
	busy_reason: null,
	last_checked_ms: null,
	last_error: null,
	interrupted_install: null,
};
const release = {
	...idle,
	available: { version: "0.0.1", notes: "<script>test</script>" },
};

test("automatic checks require a supported idle app with checks enabled and no interrupted installation", () => {
	const opt = { ...idle, auto_check: true };
	assert.equal(automatic(idle), false);
	assert.equal(automatic(opt), true);
	assert.equal(
		automatic({ ...opt, interrupted_install: { target_version: "0.0.1" } }),
		false,
	);
	assert.equal(automatic({ ...opt, phase: "checking" }), false);
	for (const s of [
		{ ...opt, configured: false },
		{ ...opt, self_update_supported: false },
		{ ...opt, disabled_reason: "update_private_profile:" },
	]) {
		assert.equal(enabled(s), false);
		assert.equal(automatic(s), false);
		assert.equal(nextAction(s, false), undefined);
	}
});

test("only the release found at launch can trigger the update dialog", () => {
	const found: Snapshot = { ...release, auto_check: true, phase: "available" };
	assert.deepEqual(startupOffer(found, "0.0.1"), release.available);
	assert.equal(startupOffer(found, undefined), undefined);
	assert.equal(startupOffer(found, "0.0.2"), undefined);
	for (const state of [
		{ auto_check: false },
		{ available: null },
		{ self_update_supported: false },
		{ interrupted_install: { target_version: "0.0.1" } },
		{ phase: "error" },
		{ phase: "up_to_date" },
		{ phase: "downloading" },
		{ phase: "downloaded" },
	] as const) {
		assert.equal(startupOffer({ ...found, ...state }, "0.0.1"), undefined);
	}
});

test("only valid transitions offer actions and failed checks can retry", () => {
	for (const phase of ["idle", "up_to_date", "error"] as const)
		assert.equal(nextAction({ ...idle, phase }, false), "check_for_updates");
	for (const phase of ["checking", "installing", "disabled"] as const)
		assert.equal(nextAction({ ...release, phase }, false), undefined);
	assert.equal(nextAction({ ...idle, phase: "available" }, false), undefined);
	assert.equal(
		nextAction({ ...release, phase: "available" }, false),
		"download_update",
	);
});

test("cancellation is available during download even with active jobs, then returns to download", () => {
	assert.equal(
		nextAction({ ...release, phase: "downloading" }, true),
		"cancel_update_download",
	);
	assert.equal(
		nextAction({ ...release, phase: "available" }, true),
		"download_update",
	);
	assert.equal(
		updateMessage("update_cancelled:", true),
		"İndirme iptal edildi",
	);
	assert.equal(updateMessage("update_cancelled:", false), "Download cancelled");
});

test("native and local busy states defer both maintenance actions", () => {
	for (const phase of ["downloaded", "restart_required"] as const) {
		const s = { ...release, phase };
		assert.equal(
			nextAction(s, false),
			phase === "downloaded" ? "install_update" : "restart_for_update",
		);
		assert.equal(nextAction(s, true), undefined);
		for (const busy_reason of [
			"pending_queue",
			"image_job",
			"video_job",
			"batch_job",
			"export_job",
			"model_operation",
		]) {
			assert.equal(nextAction({ ...s, busy_reason }, false), undefined);
			assert.notEqual(
				busyMessage(busy_reason, true),
				busyMessage(busy_reason, false),
			);
		}
	}
});

test("known and unknown lengths use localized, non-premature percentages", () => {
	const s = { ...idle, downloaded_bytes: 1536 };
	assert.equal(progress(s, true), "1,5 KiB");
	assert.equal(
		progress({ ...s, total_bytes: 3072 }, false),
		"1.5 KiB / 3 KiB · 50%",
	);
	assert.match(progress({ ...s, total_bytes: 1537 }, true), /%99$/);
});

test("failures explain recovery without echoing backend details or paths", () => {
	for (const code of [
		"update_network",
		"update_invalid_signature",
		"update_downgrade",
		"update_restore_required",
		"unknown",
	]) {
		const err = `${code}:/private/path`;
		assert.notEqual(updateMessage(err, true), updateMessage(err, false));
		assert.doesNotMatch(
			updateMessage(err, true) + updateMessage(err, false),
			/private/,
		);
	}
	assert.match(
		updateMessage("update_signed_version_mismatch:", false),
		/blocked/,
	);
	assert.match(updateMessage("update_network:", true), /Bağlantı/);
	assert.equal(
		updateMessage("update_busy:pending_queue", true),
		busyMessage("pending_queue", true),
	);
});
