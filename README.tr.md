<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/resoglide-logo-horizontal-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/resoglide-logo-horizontal-light.svg" />
    <img alt="ResoGlide" src="assets/brand/resoglide-logo-horizontal-light.svg" width="380" />
  </picture>
</p>

<p align="center">
  <strong>Çevrimdışı yapay zekâ destekli görsel, animasyon ve video iyileştirme masaüstü stüdyosu</strong><br />
  macOS Apple Silicon (arm64) · Windows x64 · Linux x64
</p>

<p align="center">
  <a href="https://github.com/DttHiper/ResoGlide/actions/workflows/native.yml"><img src="https://github.com/DttHiper/ResoGlide/actions/workflows/native.yml/badge.svg" alt="Native CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/lisans-Kaynak%20Eri%C5%9Filebilir-2563EB?style=flat" alt="Lisans: Kaynak Erişilebilir" /></a>
  <img src="https://img.shields.io/badge/Tauri-2-24C8DB?style=flat&logo=tauri&logoColor=white" alt="Tauri 2" />
  <img src="https://img.shields.io/badge/Rust-1.100-B7410E?style=flat&logo=rust&logoColor=white" alt="Rust 1.100" />
  <img src="https://img.shields.io/badge/gizlilik-%25100%20%C3%A7evrimd%C4%B1%C5%9F%C4%B1-0EA5E9?style=flat" alt="%100 Çevrimdışı" />
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="ARCHITECTURE.md">Mimari</a> ·
  <a href="ROADMAP.md">Yol haritası</a> ·
  <a href="docs/NOTICES.md">Lisans bildirimleri</a> ·
  <a href="LICENSE">Lisans</a>
</p>

---

**ResoGlide**, durağan görselleri, animasyonları ve videoları yerel olarak iyileştirmek için **Tauri 2, React, TypeScript ve Rust** ile geliştirilmiş ücretsiz, kaynak erişilebilir (source-available) ve çevrimdışı bir masaüstü stüdyosudur.

- **Hesap, telemetri, bulut çıkarımı veya sessiz indirme yoktur.**
- **Durağan görseller ve animasyonlar:** PNG, JPEG, 24 bit BMP, GIF ve WebP (durağan veya hareketli) — etkileşimli bölünmüş karşılaştırma görünümü veya kalıcı kurtarma ve yerel geçmiş destekli sıralı toplu kuyruk (100 dosyaya kadar).
- **Video çalışma alanı:** MP4, MOV ve WebM için 2×/4× yapay zekâ büyütme, optik akış tabanlı yapay zekâ ara kare üretimi (**RIFE v4.25 Lite**, 120 FPS'e kadar, CFR ve VFR) ile klasik CPU hareket telafisi geri dönüşü, ses koruma, kayıpsız kontrol noktaları, çökme sonrası kaldığı yerden devam ve isteğe bağlı donanım video kodekleri (VideoToolbox, NVDEC/NVENC, QSV, AMF, VA-API).
- **Yapay zekâ modelleri:** Görseller, animasyonlar ve videolar için üç FP32 Real-ESRGAN ONNX büyütme modeli (`x4plus Anime 6B`, `x2plus`, `x4plus`) ve video ara kare üretimi için **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`); tamamı SHA-256 doğrulamalı uygulama içi indirme ve çevrimdışı içe aktarma desteklidir.
- **Donanım hızlandırma:** Apple Silicon Core ML, NVIDIA TensorRT / CUDA, Windows DirectML, Linux AMD MIGraphX ve Intel OpenVINO GPU için Otomatik, GPU + CPU ve Yalnızca CPU modları ile otomatik CPU geri dönüşü.

> **Desteklenen platformlar:** macOS Apple Silicon (arm64), Windows x64 ve Linux x64. Intel Mac desteklenmez.
> **Not:** Yapay zekâ iyileştirmesi özgün görüntüde bulunmayan ayrıntılar üretebilir.

## İndirme ve kurulum

Platformunuza uygun en güncel kurucuyu [GitHub Releases](https://github.com/DttHiper/ResoGlide/releases/latest) sayfasından indirin:

- **macOS (Apple Silicon):**
  1. `ResoGlide-macOS-arm64.dmg` dosyasını indirip açın ve `ResoGlide.app` uygulamasını `Applications` (Uygulamalar) klasörüne sürükleyin.
  2. ResoGlide ücretsiz dağıtıldığı ve Apple Developer notarization sertifikası içermediği için ilk açılışta macOS Gatekeeper *"ResoGlide hasarlı olduğu için açılamıyor"* uyarısı verebilir. Terminal'de aşağıdaki komutu bir kez çalıştırıp uygulamayı normal şekilde açabilirsiniz:
     ```zsh
     xattr -cr /Applications/ResoGlide.app
     ```
- **Windows (x64):**
  1. `ResoGlide-Windows-x64-setup.exe` dosyasını indirip çalıştırın.
  2. Windows SmartScreen uyarısı çıkarsa **Ek bilgi → Yine de çalıştır** seçeneğine tıklayın.
- **Linux (x64):**
  - Debian / Ubuntu: `sudo apt install ./ResoGlide-Linux-x64.deb`
  - Fedora / RHEL: `sudo dnf install ./ResoGlide-Linux-x64.rpm`

## Hızlı başlangıç (geliştirme)

**Rust 1.100.0**, **Node 26.13.1** ve [Tauri v2 ön koşulları](https://v2.tauri.app/start/prerequisites/) gerekir.

```zsh
npm ci
npm run desktop
```

Derlemeden sonra çevrimdışı kullanım için doğrudan `target/release/resoglide` dosyasını açabilirsiniz.

### Modeller ve çalışma zamanı

- **Modeller:** Uygulama içinden **Modelleri yönet** ekranını açarak doğrulanmış üç FP32 Real-ESRGAN ONNX modelini (`x4plus Anime 6B`, `x2plus`, `x4plus`) ve isteğe bağlı **RIFE v4.25 Lite** yapay zekâ ara kare üretimi modelini boyut ve SHA-256 doğrulamasıyla açıkça indirebilir veya çevrimdışı içe aktarabilirsiniz. Kurulum paketleri model ağırlığı içermez.
- **ONNX Runtime 1.23.2:** Paketli derlemeler hedefe uygun ONNX Runtime kütüphanesini içerir (`--host-runtime` isteğe bağlı olarak doğrulanmış kullanıcı kütüphanesini içe aktarmayı destekler). Geliştirme derlemelerinde platform kütüphanesini (`libonnxruntime.dylib`, `libonnxruntime.so` veya `onnxruntime.dll`) `target/m0-assets` ya da yerel uygulama veri dizinine (`studio.resoglide.desktop/inference`) yerleştirin (veya `ORT_DYLIB_PATH` / `RESOGLIDE_MODEL` ile belirtin).
- **Video (isteğe bağlı):** Video işleme için yerelde kurulu aynı sürüm `ffmpeg` ve `ffprobe` 6.0+ çifti gerekir (`nonfree` derlemeleri reddedilir). **Ayarlar → Bağımlılık kurulumu** ekranından yerel `ffmpeg` dosyasını doğrulayabilir veya seçebilirsiniz. FFmpeg eksikliği görsel ve animasyon iş akışlarını etkilemez.

## Temel özellikler ve sınırlar

- **Durağan görseller:** Girdi en fazla 64 MiB ve 9 MP; çıktı en fazla 36 MP ve kenar başına 16.383 piksel. PNG (Hızlı/Dengeli/Yüksek), JPEG (kalite 50–100), kayıpsız WebP ve 24 bit BMP. İsteğe bağlı gürültü azaltma ve özel çıktı boyutları.
- **Animasyonlar (GIF ve hareketli WebP):** Eşzamanlı oynatma, sarma ve karşılaştırma yakınlaştırması. En fazla 64 MiB girdi, 600 kare, tur başına 10 dakika, kare başına 9 MP, geçici diskte 512 MiB çözülmüş veri ve 256 MiB kodlanmış çıktı.
- **Toplu kuyruk ve geçmiş:** Ortak veya dosya bazlı ayarlarla 100 dosyaya kadar kuyruk, çakışmasız dosya adlandırma, yerel kuyruk kurtarma ve yapılandırılabilir yerel geçmiş (25 / 100 / 500 kayıt, hiçbir zaman eşitlenmez).
- **Kurucular ve güncellemeler:** Resmî kurucular [GitHub Releases](https://github.com/DttHiper/ResoGlide/releases) üzerinden macOS Apple Silicon (`.dmg`), Windows x64 (`downloadBootstrapper` destekli `*-setup.exe`) ve Linux x64 (`.deb` ve `.rpm`) için yayınlanır. Yerleşik Tauri v2 güncelleyicisi, GitHub Releases `latest.json` bildirimlerini Minisign imzasıyla doğrular.

## Lisans

ResoGlide uygulama olarak ücretsizdir ve kaynak kodu yalnızca inceleme amacıyla herkese açık olarak [LICENSE](LICENSE) (Tüm Hakları Saklıdır) altında sunulur; kaynak kodunun izinsiz kopyalanması, değiştirilmesi, yeniden dağıtılması veya başka projelerde kullanılması yasaktır. Üçüncü taraf kütüphaneler ve yapay zekâ modelleri kendi lisanslarını korur; ayrıntılar için [docs/NOTICES.md](docs/NOTICES.md) dosyasına bakın.
