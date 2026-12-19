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

**ResoGlide**, görselleri, animasyonları ve videoları bilgisayarınızda çevrimdışı olarak iyileştirebileceğiniz ücretsiz bir masaüstü uygulamasıdır. **Tauri 2, React, TypeScript ve Rust** ile geliştirilen uygulamanın kaynak kodu incelemeye açıktır.

- **Hesap gerekmez.** ResoGlide telemetri verisi toplamaz, dosyalarınızı buluta göndermez ve izniniz olmadan indirme yapmaz.
- **Durağan görseller ve animasyonlar** — PNG, JPEG, 24 bit BMP, GIF ve WebP (durağan veya hareketli) dosyalarını işleyebilirsiniz. Kaydırıcıyla önceki ve sonraki hâllerini karşılaştırabilir veya en fazla 100 dosyayı sıraya alabilirsiniz. İşlem sırası ve geçmişi bilgisayarınızda saklanır.
- **Video çalışma alanı** — MP4, MOV ve WebM videolarını 2× veya 4× büyütebilir, **RIFE v4.25 Lite** ile ara kare üreterek kare hızını 120 FPS’ye kadar çıkarabilirsiniz (CFR ve VFR). Gerekirse CPU üzerinde hareket telafisi kullanılır. Ses korunur ve beklenmedik kesintilerden sonra kayıpsız kontrol noktalarından devam edebilirsiniz. VideoToolbox, NVDEC/NVENC, QSV, AMF ve VA-API desteği donanımınıza bağlıdır.
- **Yapay zekâ modelleri** — Çözünürlüğü artırmak için üç FP32 Real-ESRGAN ONNX modeli (`x4plus Anime 6B`, `x2plus`, `x4plus`), videolarda ara kare üretmek için **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) kullanılır.
- **Donanım hızlandırma** — **Otomatik**, **GPU + CPU** ve **Yalnızca CPU** modları arasında seçim yapabilirsiniz. ResoGlide, sisteminize bağlı olarak Core ML, TensorRT/CUDA, DirectML, MIGraphX veya OpenVINO kullanabilir.

> **Desteklenen platformlar:** macOS Apple Silicon (arm64), Windows x64 ve Linux x64. Intel Mac desteklenmez.
> **Not:** Yapay zekâ iyileştirmesi özgün görüntüde bulunmayan ayrıntılar üretebilir.

## İndirme ve kurulum

[GitHub Releases](https://github.com/DttHiper/ResoGlide/releases/latest) sayfasından işletim sisteminize uygun en güncel sürümü indirin.

- **macOS (Apple Silicon)** — `ResoGlide-macOS-arm64.dmg` dosyasını açıp `ResoGlide.app` uygulamasını **Uygulamalar** klasörüne sürükleyin.
- **Windows (x64)** — `ResoGlide-Windows-x64-setup.exe` dosyasını çalıştırıp kurulum adımlarını izleyin.
- **Debian / Ubuntu (x64)** — `sudo apt install ./ResoGlide-Linux-x64.deb` komutunu çalıştırın.
- **Fedora / RHEL (x64)** — `sudo dnf install ./ResoGlide-Linux-x64.rpm` komutunu çalıştırın.

> **İndirilen dosyayı doğrulama (SHA-256)**
>
> Kuruluma başlamadan önce dosyayı indirdiğiniz klasörde işletim sisteminize uygun komutu çalıştırın. Sonucu, sürüm notlarında aynı dosya için verilen SHA-256 değeriyle karşılaştırın. Değerler eşleşmiyorsa kuruluma devam etmeyin. Dosyayı GitHub Releases sayfasından yeniden indirin.
>
> - **macOS** — `shasum -a 256 ResoGlide-macOS-arm64.dmg`
> - **Windows (PowerShell)** — `Get-FileHash .\ResoGlide-Windows-x64-setup.exe -Algorithm SHA256`
> - **Debian / Ubuntu** — `sha256sum ResoGlide-Linux-x64.deb`
> - **Fedora / RHEL** — `sha256sum ResoGlide-Linux-x64.rpm`

macOS sürümü henüz Apple’ın güvenlik denetiminden (notarization) geçmedi. Windows kurulum dosyasında Authenticode imzası bulunmuyor. Güvenlik uyarısıyla karşılaşırsanız [Apple](https://support.apple.com/tr-tr/102445) veya [Microsoft](https://support.microsoft.com/en-us/windows/security/threat-malware-protection/protect-your-pc-from-unwanted-software) tarafından önerilen adımları izleyin.

### Modeller ve video araçları

- **Modeller** — **Modelleri yönet** ekranından çözünürlüğü artırmak için bir Real-ESRGAN modeli, ara kare üretmek için **RIFE v4.25 Lite** modelini indirin. Elinizdeki modelleri çevrimdışı olarak da içe aktarabilirsiniz. ResoGlide her modelin dosya boyutunu ve SHA-256 değerini doğrular. Modeller kurulum paketine dahil değildir.
- **Video işleme** — `ffmpeg` ve `ffprobe` araçlarının aynı sürümünü (6.0 veya üzeri) kurun. **Ayarlar → Bağımlılık kurulumu** ekranından kurulumu denetleyebilir veya `ffmpeg` dosyasını elle seçebilirsiniz. `--enable-nonfree` seçeneğiyle derlenen sürümler desteklenmez. Görselleri ve animasyonları FFmpeg olmadan da işleyebilirsiniz.

### GPU ile donanım hızlandırma

ResoGlide, **Otomatik** modda uyumlu bir ekran kartı varsa onu kullanır. Gerektiğinde CPU’ya geçer. Hangi işlemcinin kullanıldığını **Teknik ayrıntılar** bölümünde görebilirsiniz.

- **macOS (Apple Silicon)** — Core ML için ek kurulum gerekmez.
- **Windows (x64)** — Kurulum paketi ONNX Runtime DirectML 1.23.0 ve DirectML 1.15.4 içerir. Uyumlu NVIDIA, AMD ve Intel ekran kartları için ek bir GPU paketi indirmeniz gerekmez. Sistemde DirectX 12 destekli bir sürücü ve Visual C++ v14 çalışma zamanının x64 sürümü bulunmalıdır.
- **Linux (x64)** — `.deb` ve `.rpm` paketleri ONNX Runtime 1.23.2’nin CPU sürümünü içerir. GPU desteğini isterseniz sonradan etkinleştirebilirsiniz.

Windows ve Linux’ta diğer seçeneklere **Ayarlar → Bağımlılık kurulumu → GPU Çalışma Zamanı** bölümünden ulaşabilirsiniz.

- **NVIDIA (Windows ve Linux)** — Sisteminizde CUDA 12 ve cuDNN 9 kuruluysa **CUDA çalışma zamanını indir** seçeneğine tıklayın. ResoGlide [resmî ONNX Runtime GPU 1.23.2 paketini](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2) indirir, ardından arşivin ve içindeki dosyaların SHA-256 değerlerini doğrular.
- **AMD ve Intel (Linux)** — Önce ekran kartınıza uygun ROCm/HIP veya Intel GPU kitaplıklarını kurun. Sistemdeki bir paketi çevrimdışı kullanmak için **AMD MIGraphX bağla** veya **Intel OpenVINO bağla** seçeneğine tıklayın. MIGraphX veya OpenVINO desteğiyle derlenmiş `libonnxruntime.so.1.23.x` kitaplığını seçin. Intel ekran kartlarında `libonnxruntime_providers_openvino_plugin.so` eklentisini de kullanabilirsiniz. Dosya root kullanıcısına ait olmalı ve sistemin kitaplık dizinlerinden birinde veya `/opt` altında bulunmalıdır. Sistem güncellemesi bu dosyaları değiştirirse kitaplığı yeniden bağlayın.

Değişikliğin geçerli olması için ResoGlide’ı kapatıp yeniden açın. **Varsayılana dön** seçeneğiyle Windows’ta DirectML’e, Linux’ta CPU’ya dönebilirsiniz. ResoGlide doğrulanmış CUDA dosyalarını çevrimdışı kullanım için saklar.

## Hızlı başlangıç (geliştirme)

**Rust 1.100.0**, **Node 26.13.1** ve [Tauri v2 ön koşulları](https://v2.tauri.app/start/prerequisites/) gerekir.

```zsh
npm ci
npm run desktop
```

Derlemeden sonra çevrimdışı kullanım için doğrudan `target/release/resoglide` dosyasını açabilirsiniz.

Geliştirme sürümlerinde ResoGlide, ONNX Runtime kitaplığını (`libonnxruntime.dylib`, `libonnxruntime.so` veya `onnxruntime.dll`) `target/m0-assets` dizininde ve uygulamanın yerel veri klasöründeki `inference` dizininde arar. Kitaplığın tam yolunu `ORT_DYLIB_PATH` değişkeniyle de belirtebilirsiniz. `host-runtime` seçeneğiyle derlenen sürümlerde doğrulanmış bir ONNX Runtime 1.23.2 kitaplığını içe aktarabilirsiniz.

## Temel özellikler ve sınırlar

- **Durağan görseller** — Girdi en fazla 64 MiB ve 9 MP. Çıktı en fazla 36 MP ve kenar başına 16.383 piksel. PNG (Hızlı/Dengeli/Yüksek), JPEG (kalite 50–100), kayıpsız WebP ve 24 bit BMP. İsteğe bağlı gürültü azaltma ve özel çıktı boyutları.
- **Animasyonlar (GIF ve hareketli WebP)** — Eşzamanlı oynatma, sarma ve karşılaştırma yakınlaştırması. En fazla 64 MiB girdi, 600 kare, tur başına 10 dakika, kare başına 9 MP, geçici diskte 512 MiB çözülmüş veri ve 256 MiB kodlanmış çıktı.
- **Toplu kuyruk ve geçmiş** — Ortak veya dosya bazlı ayarlarla 100 dosyaya kadar kuyruk, çakışmasız dosya adlandırma, yerel kuyruk kurtarma ve yapılandırılabilir yerel geçmiş (25 / 100 / 500 kayıt, hiçbir zaman eşitlenmez).
- **Güncellemeler** — macOS ve Windows’ta güncellemeleri **Ayarlar** ekranından denetleyebilirsiniz. ResoGlide, kurulumdan önce paketin Minisign imzasını doğrular ve imzadaki sürüm numarasının `latest.json` ile eşleştiğini kontrol eder. Linux’ta güncel `.deb` veya `.rpm` paketini paket yöneticinizle kurun.

## Lisans

ResoGlide’ı ücretsiz kullanabilirsiniz. [Lisans](LICENSE) gereği tüm hakları saklıdır. Kaynak kodu yalnızca incelemeye açıktır. İzinsiz kopyalanamaz, değiştirilemez, yeniden dağıtılamaz veya başka projelerde kullanılamaz. Üçüncü taraf kitaplıklar ve yapay zekâ modelleri kendi lisanslarına tabidir. Ayrıntılar için [lisans bildirimlerine](docs/NOTICES.md) bakın.
