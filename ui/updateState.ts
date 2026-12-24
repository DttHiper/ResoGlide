export type Snapshot = {
	current_version: string;
	configured: boolean;
	self_update_supported: boolean;
	disabled_reason: string | null;
	auto_check: boolean;
	phase:
		| "disabled"
		| "idle"
		| "checking"
		| "up_to_date"
		| "available"
		| "downloading"
		| "downloaded"
		| "installing"
		| "restart_required"
		| "error";
	available: {
		video_models?: string[] | null;
		version: string;
		notes: string | null;
	} | null;
	downloaded_bytes: number;
	total_bytes: number | null;
	busy_reason: string | null;
	last_checked_ms: number | null;
	last_error: string | null;
	interrupted_install: { target_version: string } | null;
	target: string | null;
};

export function enabled(s: Snapshot) {
	return (
		s.configured &&
		s.self_update_supported &&
		!s.disabled_reason &&
		s.phase !== "disabled"
	);
}
export function automatic(s: Snapshot) {
	return (
		enabled(s) && s.auto_check && s.phase === "idle" && !s.interrupted_install
	);
}

export function nextAction(s: Snapshot, busy: boolean) {
	if (!enabled(s)) return;
	switch (s.phase) {
		case "idle":
		case "up_to_date":
		case "error":
			return "check_for_updates";
		case "available":
			return s.available ? "download_update" : undefined;
		case "downloading":
			return "cancel_update_download";
		case "downloaded":
		case "restart_required":
			if (busy || s.busy_reason || !s.available) return;
			return s.phase === "downloaded" ? "install_update" : "restart_for_update";
	}
}

export function startupOffer(s: Snapshot, version: string | undefined) {
	if (
		version &&
		s.auto_check &&
		!s.interrupted_install &&
		s.available?.version === version &&
		nextAction(s, false) === "download_update"
	)
		return s.available;
}

export function progress(s: Snapshot, tr: boolean) {
	const total = s.total_bytes;
	const received = s.downloaded_bytes;
	const number = new Intl.NumberFormat(tr ? "tr" : "en", {
		maximumFractionDigits: 1,
	});
	const bytes = (n: number) =>
		n < 1024
			? `${number.format(n)} B`
			: n < 1048576
				? `${number.format(n / 1024)} KiB`
				: `${number.format(n / 1048576)} MiB`;
	if (!total) return bytes(received);
	const percent = new Intl.NumberFormat(tr ? "tr" : "en", {
		style: "percent",
	}).format(Math.floor((100 * received) / total) / 100);
	return `${bytes(received)} / ${bytes(total)} · ${percent}`;
}

export function busyMessage(reason: string, tr: boolean) {
	const messages: Record<string, [string, string]> = {
		image_job: [
			"Wait for image processing to finish",
			"Görsel işleminin bitmesini bekleyin",
		],
		video_job: [
			"Wait for video processing to finish",
			"Video işleminin bitmesini bekleyin",
		],
		export_job: [
			"Wait for export to finish",
			"Dışa aktarmanın bitmesini bekleyin",
		],
		batch_job: [
			"Wait for the batch to finish",
			"Toplu işlemin bitmesini bekleyin",
		],
		model_operation: [
			"Wait for the model operation to finish",
			"Model işleminin bitmesini bekleyin",
		],
		pending_queue: [
			"Check the batch queue and resolve outstanding jobs first",
			"Önce toplu işlem kuyruğunu kontrol edip kalan işleri sonuçlandırın",
		],
		other_instance: [
			"Close other ResoGlide windows and try again",
			"Diğer ResoGlide pencerelerini kapatıp tekrar deneyin",
		],
	};
	return (
		messages[reason]?.[tr ? 1 : 0] ??
		(tr
			? "Devam eden işlemin bitmesini bekleyin"
			: "Wait for the current operation to finish")
	);
}

export function updateMessage(error: string, tr: boolean) {
	const [code, reason] = error.split(":");
	switch (code) {
		case "update_disabled":
			return tr
				? "Bu sürümde güncelleme hizmeti kapalı"
				: "Update service is disabled in this build";
		case "update_unbundled_build":
			return tr
				? "Güncelleme için kurulu ResoGlide uygulamasını açın"
				: "Open the installed ResoGlide app to check for updates";
		case "update_private_profile":
			return tr
				? "Özel medya paketi uygulama içinden güncellenemez"
				: "Private media builds cannot update in the app";
		case "update_package_managed":
		case "update_unsupported_installer":
			return tr
				? "Güncelleme için paket yöneticinizi veya kurulum programını kullanın"
				: "Update through your package manager or installer";
		case "update_readonly_install":
			return tr
				? "Uygulama salt okunur bir konumda"
				: "The application is in a read-only location";
		case "update_unsupported_platform":
		case "update_incompatible_platform":
			return tr
				? "Bu platform için uygun paket yok"
				: "No compatible package for this platform";
		case "update_busy":
		case "update_in_progress":
			return busyMessage(reason, tr);
		case "update_network":
		case "update_endpoint_unavailable":
		case "update_download_failed":
			return tr
				? "Sunucuya ulaşılamadı. Bağlantınızı kontrol edip tekrar deneyin."
				: "Server unreachable. Check your connection and try again.";
		case "update_cancelled":
			return tr ? "İndirme iptal edildi" : "Download cancelled";
		case "update_not_downloaded":
		case "update_interrupted_download":
			return tr
				? "İndirme tamamlanamadı. Tekrar denetleyip indirin."
				: "Incomplete download. Check again and download a fresh copy.";
		case "update_invalid_signature":
		case "update_missing_signed_version":
		case "update_signed_version_mismatch":
		case "update_checksum_mismatch":
			return tr
				? "Paket doğrulanamadı. Kurulum engellendi."
				: "Package verification failed. Installation was blocked.";
		case "update_downgrade":
		case "update_not_newer":
		case "update_prerelease":
			return tr
				? "Eski veya ön sürüm reddedildi"
				: "Older or prerelease version rejected";
		case "update_restore_required":
			return tr
				? "Otomatik kurtarma başarısız. Güvenilir bir paketten yeniden kurun."
				: "Recovery failed. Reinstall from a trusted package.";
		case "update_state_corrupt":
		case "update_io":
		case "update_staging_error":
			return tr
				? "Güncelleme verilerine erişilemiyor. Depolama alanını ve izinleri kontrol edin."
				: "Cannot access update data. Check storage and permissions.";
		case "update_unsafe_config":
		case "update_incomplete_config":
		case "update_invalid_key":
		case "update_unsafe_url":
			return tr
				? "Güvenli güncelleme ayarları eksik veya geçersiz"
				: "Secure update configuration is missing or invalid";
		default:
			return tr
				? "Güncelleme işlemi başarısız. Daha sonra tekrar deneyin."
				: "Update operation failed. Try again later.";
	}
}
