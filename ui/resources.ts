import { toolError } from "./setupState.ts";
const messages = {
	profile_model: [
		"Install the models required by this profile first.",
		"Önce profil için gereken modelleri kur.",
	],
	profile_format: [
		"This profile’s dimensions, format or frame rate do not fit the current file and range.",
		"Profilin boyutu, biçimi veya kare hızı bu dosya ve aralıkla uyumlu değil.",
	],
	video_range: [
		"Choose a valid range containing at least one frame. Keep the output within two hours.",
		"En az bir kare içeren geçerli bir aralık seç. Çıktı iki saati aşmamalı.",
	],
	video_slow: [
		"Check the frame rate and speed. Use up to 120 FPS and two hours of output.",
		"Kare hızı ve yavaşlatmayı kontrol et. Çıktı en fazla 120 FPS ve iki saat olabilir.",
	],
	video_edit_audio: [
		"Edited audio requires a compatible encoder. Disable copy-only audio or change formats.",
		"Düzenlenen ses için uyumlu kodlayıcı gerekir. Yalnızca kopyalamayı kapat veya biçimi değiştir.",
	],
	video_measure: [
		"Could not measure enough frames. Try a longer selection.",
		"Ölçüm için yeterli kare alınamadı. Daha uzun bir aralık dene.",
	],
	video_space: [
		"Not enough free space. Free space and retry.",
		"Yeterli boş alan yok. Alan açıp tekrar dene.",
	],
	queue_limit: [
		"Up to 100 videos per queue.",
		"Kuyruğa en fazla 100 video eklenebilir.",
	],
	video_changed: [
		"Source changed. Reopen the clip.",
		"Kaynak değişti. Videoyu yeniden aç.",
	],
	video_input: [
		"Cannot inspect this video. Check file integrity, limits and codecs.",
		"Video incelenemedi. Dosya bütünlüğünü, sınırları ve kodekleri kontrol et.",
	],
	video_failed: [
		"Video processing stopped. Check the technical details.",
		"Video işlemi durdu. Teknik ayrıntıları kontrol et.",
	],
	video_single: [
		"Choose videos separately from images. Open a single video in the workspace.",
		"Videoları görsellerden ayrı seç. Tek videoyu çalışma alanında aç.",
	],
	video_exists: [
		"Choose an unused output name.",
		"Kullanılmayan bir çıktı adı seç.",
	],
	video_job: [
		"Reopen the original video to check recovery.",
		"Kurtarma için özgün videoyu yeniden aç.",
	],
	video_format: [
		"Check the format, dimensions and destination.",
		"Biçimi, boyutları ve hedefi kontrol et.",
	],
	video_fps: [
		"Choose a higher frame rate up to 120 FPS.",
		"En fazla 120 FPS olacak şekilde daha yüksek bir hız seç.",
	],
	ffmpeg: [
		"Check your local FFmpeg and ffprobe installation.",
		"Yerel FFmpeg ve ffprobe kurulumunu kontrol et.",
	],
	output_size: [
		"Check the intermediate and final sizes. Use 1–16,383 px, up to 4× per side, within media limits.",
		"Ara ve son boyutu kontrol et. Her kenar 1–16.383 piksel ve en fazla 4× olmalı. Medya sınırlarını aşma.",
	],
	output_encoding: [
		"Choose a valid JPEG quality or PNG compression preset.",
		"Geçerli bir JPEG kalitesi veya PNG sıkıştırma ayarı seç.",
	],
	bmp_input: [
		"Choose an uncompressed 24-bit Windows BMP.",
		"Sıkıştırılmamış 24 bit Windows BMP seç.",
	],
	invalid_denoise: [
		"Choose a valid noise reduction level.",
		"Geçerli bir gürültü azaltma düzeyi seç.",
	],
	invalid_processor: [
		"Choose a valid processor mode.",
		"Geçerli bir işlemci modu seç.",
	],
	history_io: [
		"Cannot access history. Check disk space and permissions, then retry.",
		"Geçmişe erişilemiyor. Boş alanı ve izinleri kontrol edip tekrar dene.",
	],
	history_corrupt: [
		"History is damaged. Reset to clear records and turn recording off.",
		"Geçmiş bozuk. Sıfırlarsan kayıtlar temizlenir ve kayıt kapatılır.",
	],
	history_missing: [
		"File missing, unreadable or incompatible. Check its location and permissions.",
		"Dosya bulunamadı, okunamıyor veya uyumsuz. Konumunu ve izinlerini kontrol et.",
	],
	history_open: [
		"Unable to open this item. Check your default applications.",
		"Öğe açılamadı. Varsayılan uygulamalarını kontrol et.",
	],
	Cancelled: ["Cancelled", "İptal edildi"],
	queue_loading: ["Checking saved jobs…", "Kayıtlı işler kontrol ediliyor…"],
	queue_io: [
		"Can’t read or save the queue. Check disk space and permissions, then reopen ResoGlide.",
		"Kuyruk okunamadı veya kaydedilemedi. Boş alanı ve izinleri kontrol edip ResoGlide’ı yeniden aç.",
	],
	queue_schema: [
		"This queue uses another format. Open it in a compatible ResoGlide version.",
		"Bu kuyruğun biçimi farklı. Uyumlu bir ResoGlide sürümünde aç.",
	],
	queue_locked: [
		"The queue is open in another window. Close that instance and reopen ResoGlide.",
		"Kuyruk başka bir pencerede açık. O pencereyi kapatıp ResoGlide’ı yeniden aç.",
	],
	queue_corrupt: [
		"The saved queue is damaged. You can keep a backup and open an empty queue.",
		"Kayıtlı kuyruk bozuk. Yedeğini saklayıp boş bir kuyruk açabilirsin.",
	],
	queue_interrupted: [
		"Interrupted. Check for an existing output before retrying from the start.",
		"İş yarıda kaldı. Baştan denemeden önce çıktıyı kontrol et.",
	],
	batch_pinned: [
		"Remove this model’s pending jobs or finish the queue first.",
		"Önce bu modeli kullanan bekleyen işleri kaldır veya kuyruğu tamamla.",
	],
	batch_format: [
		"Choose Auto or a format compatible with animation, looping and transparency.",
		"Otomatik seç veya animasyon, döngü ve saydamlıkla uyumlu bir biçim kullan.",
	],
	batch_input: [
		"Cannot open file. Check the format, size and permissions.",
		"Dosya açılamadı. Biçimi, boyutu ve izinleri kontrol et.",
	],
	batch_inference: [
		"Enhancement failed. Try CPU or a smaller image.",
		"İyileştirme başarısız. CPU veya daha küçük bir görsel dene.",
	],
	batch_export: [
		"Export failed. Check free space and folder permissions.",
		"Dışa aktarılamadı. Boş alanı ve klasör izinlerini kontrol et.",
	],
	batch_limit: [
		"Check output limits and disk space. Reduce scale or trim the file.",
		"Çıktı sınırlarını ve boş alanı kontrol et. Ölçeği düşür veya dosyayı kısalt.",
	],
	batch_folder: [
		"Select an available output folder.",
		"Erişilebilir bir çıktı klasörü seç.",
	],
	batch_changed: [
		"File or job changed. Review and retry.",
		"Dosya veya iş değişti. Kontrol edip tekrar dene.",
	],
	batch_duplicate: [
		"These files are already in the queue.",
		"Bu dosyalar zaten kuyrukta.",
	],
	batch_full: [
		"Keep at most 100 files in the queue.",
		"Kuyrukta en fazla 100 dosya olabilir.",
	],
	model_network: [
		"Download unavailable. Check your connection or import the model file.",
		"İndirme yapılamadı. Bağlantını kontrol et veya model dosyasını içe aktar.",
	],
	model_transfer: [
		"Transfer failed. Check your connection and disk space, then retry.",
		"Aktarım başarısız. Bağlantını ve boş disk alanını kontrol edip tekrar dene.",
	],
	model_space: [
		"Free up disk space and retry.",
		"Diskte yer açıp tekrar dene.",
	],
	model_io: [
		"Check file permissions and disk space.",
		"Dosya izinlerini ve disk alanını kontrol et.",
	],
	model_selection: [
		"Select an installed model and a supported scale.",
		"Kurulu bir model ve desteklenen bir ölçek seç.",
	],
	model_protected: [
		"Only unused copies installed here can be removed.",
		"Yalnızca burada kurulan ve kullanılmayan kopyalar kaldırılabilir.",
	],
	model_busy: [
		"Wait for the active job to finish.",
		"Etkin işlemin bitmesini bekle.",
	],
	model_missing: [
		"Open Models to install the selected model.",
		"Seçili modeli kurmak için Modelleri yönet bölümünü aç.",
	],
	runtime_repair: [
		"ONNX Runtime is missing. Reinstall ResoGlide and restart",
		"ONNX Runtime eksik. ResoGlide’ı yeniden kur ve başlat",
	],
	runtime_invalid: [
		"ONNX Runtime failed verification. Reinstall ResoGlide for your system",
		"ONNX Runtime doğrulanamadı. Sistemine uygun ResoGlide paketini yeniden kur",
	],
	ffmpeg_repair: [
		"Video tools failed verification. Reinstall ResoGlide",
		"Video araçları doğrulanamadı. ResoGlide’ı yeniden kur",
	],
	runtime_missing: [
		"ONNX Runtime missing. Copy the trusted 1.23.2 library for this system into this folder and retry",
		"ONNX Runtime bulunamadı. Sistemine uygun güvenilir 1.23.2 kütüphanesini bu klasöre kopyalayıp tekrar dene",
	],
	model_override: [
		"RESOGLIDE_MODEL is invalid. Remove it or set an absolute model file path and restart",
		"RESOGLIDE_MODEL geçersiz. Değişkeni kaldır veya modelin tam dosya yolunu belirtip yeniden başlat",
	],
	runtime_override: [
		"ORT_DYLIB_PATH is invalid. Remove it or set an absolute library file path and restart",
		"ORT_DYLIB_PATH geçersiz. Değişkeni kaldır veya kütüphanenin tam dosya yolunu belirtip yeniden başlat",
	],
	model_invalid: [
		"Cannot read or verify the model. Check permissions and restore the selected model file with the documented SHA-256",
		"Model okunamadı veya doğrulanamadı. İzinleri kontrol et ve belgelenen SHA-256 değerine sahip seçili model dosyasını geri yükle",
	],
	runtime_load: [
		"Cannot load ONNX Runtime. Check the library architecture and restore version 1.23.2, then restart",
		"ONNX Runtime yüklenemedi. Kütüphanenin işlemci mimarisini kontrol et, 1.23.2 sürümünü geri yükle ve yeniden başlat",
	],
};

export function resourceError(error: string, tr: boolean) {
	if (error.startsWith("ffmpeg:"))
		return (
			toolError(error, tr) +
			(tr ? " Ayarlar → Bağımlılık kurulumu" : " Settings → Dependency setup")
		);
	const split = error.indexOf(":");
	const key = error.slice(0, split);
	if (split < 0 || !Object.hasOwn(messages, key)) return error;
	return [
		messages[key as keyof typeof messages][tr ? 1 : 0],
		error.slice(split + 1),
	]
		.filter(Boolean)
		.join(" · ");
}
