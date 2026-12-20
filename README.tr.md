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
  <img src="https://img.shields.io/badge/gizlilik-yerel%20i%C5%9Fleme-0EA5E9?style=flat" alt="Yerel işleme" />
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

- **Hesap gerekmez.** ResoGlide telemetri verisi toplamaz, dosyalarınızı buluta göndermez ve model, GPU çalışma zamanı veya güncelleme indirmeden önce onayınızı ister.
- **Durağan görseller ve animasyonlar** — PNG, JPEG, 24 bit BMP, GIF ve WebP (durağan veya hareketli) dosyalarını işleyebilirsiniz. Kaydırıcıyla önceki ve sonraki hâllerini karşılaştırabilir veya en fazla 100 dosyayı sıraya alabilirsiniz. İşlem sırası ve geçmişi bilgisayarınızda saklanır.
- **Video çalışma alanı** — MP4, MOV, WebM ve MKV videolarını 2× veya 4× büyütebilir, **RIFE v4.25 Lite** ile ara kare üreterek kare hızını 120 FPS’ye kadar çıkarabilirsiniz (CFR ve VFR). Videoları yalnızca **RealBasicVSR** büyütür. Donanım hızlandırma çalışmazsa aynı modeller CPU üzerinde çalışabilir. Ses korunur ve beklenmedik kesintilerden sonra kayıpsız kontrol noktalarından devam edebilirsiniz. VideoToolbox, NVDEC/NVENC, QSV, AMF ve VA-API desteği donanımınıza bağlıdır.
- **Yapay zekâ modelleri** — Görselleri ve animasyonları büyütmek için üç FP32 Real-ESRGAN ONNX modeli (`x4plus Anime 6B`, `x2plus`, `x4plus`), videolarda ara kare üretmek için **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) kullanılır.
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

- **Modeller** — **Modelleri yönet** ekranından görseller için Real-ESRGAN, video büyütme için **RealBasicVSR**, ara kare üretimi için **RIFE v4.25 Lite** indirin. Videoda iki işlemi birlikte yapmak için iki video modeli de gerekir. Elinizdeki modelleri çevrimdışı olarak da içe aktarabilirsiniz. ResoGlide her modelin dosya boyutunu ve SHA-256 değerini doğrular. Modeller kurulum paketine dahil değildir.
- **Video büyütme** — Çevrimdışı içe aktarmak için adı `52f77c2c.pth` ile biten [OpenMMLab REDS 150k dosyasını](https://github.com/open-mmlab/mmagic/tree/main/configs/real_basicvsr) kullanın. ResoGlide birbirini izleyen üç kareyi birlikte işler. 2× için 4× çıktıyı yeniden boyutlandırır. Uzun videolar CPU’da yavaş işlenebilir. Real-ESRGAN veya klasik hareket telafisi kullanan eski işleri yeniden başlatın.
- **Video işleme** — `ffmpeg` ve `ffprobe` araçlarının aynı sürümünü (6.0 veya üzeri) kurun. Windows veya Linux için [FFmpeg Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases) sayfasından sürüm numaralı bir `win64` veya `linux64` arşivi seçin. Apple Silicon’da [Homebrew](https://formulae.brew.sh/formula/ffmpeg) kullanın. **Ayarlar → Bağımlılık kurulumu** ekranından kurulumu denetleyebilir veya `ffmpeg` dosyasını elle seçebilirsiniz. `--enable-nonfree` seçeneğiyle derlenen sürümler desteklenmez. Görselleri ve animasyonları FFmpeg olmadan da işleyebilirsiniz.

### GPU ile donanım hızlandırma

ResoGlide, **Otomatik** modda uyumlu bir ekran kartı varsa onu kullanır. Gerektiğinde CPU’ya geçer. Durum çubuğu, CPU’ya geçiş dahil, yapay zekâ işlemini hangi işlemcinin yürüttüğünü gösterir. Video çözme ve kodlama farklı donanımlar kullanabilir. Bunları ayrı ayrı görmek için durum çubuğunu açın.

- **macOS (Apple Silicon)** — Core ML için ek kurulum gerekmez.
- **Windows (x64)** — Kurulum paketi ONNX Runtime DirectML 1.23.0 ve DirectML 1.15.4 içerir. Uyumlu NVIDIA, AMD ve Intel ekran kartları için ek bir GPU paketi indirmeniz gerekmez. Sistemde DirectX 12 destekli bir sürücü ve Visual C++ v14 çalışma zamanının x64 sürümü bulunmalıdır.
- **Linux (x64)** — `.deb` ve `.rpm` paketleri ONNX Runtime 1.23.2’nin CPU sürümünü içerir. GPU desteğini isterseniz sonradan etkinleştirebilirsiniz.

Windows ve Linux’ta **Ayarlar** ve işlemci paneli yüklü çalışma zamanını gösterir. GPU seçeneklerini yönetmek için **NVIDIA CUDA** düğmesine tıklayın. CUDA zaten etkinse düğmenin adı **GPU ayarları** olur. Paneli açtığınızda indirme başlamaz.

ResoGlide ekran kartını, sürücüyü, kurulu CUDA kitaplıklarını (12.8 ve üzeri 12.x sürümleri veya 13.x) ve bunlarla uyumlu cuDNN 9 paketini kontrol eder. Sürücünün desteklediği sürüm, kurulu CUDA sürümünü tek başına göstermez. İki kurulum da çalışıyorsa önce doğrulanmış mevcut seçim, ardından önbellekteki doğrulanmış paket tercih edilir. Eşitlikte CUDA 13 seçilir. CUDA 12 için daha önce indirdiğiniz uyumlu ONNX Runtime 1.23.2 paketi çevrimdışı kullanılabilir.

- **NVIDIA (Windows)** — CUDA isteğe bağlıdır. DirectML ile hemen devam edebilirsiniz.
  1. **Güncel NVIDIA sürümlerini kontrol et** düğmesine tıklayın. ResoGlide eksik bileşenler için NVIDIA’nın [CUDA](https://developer.nvidia.com/cuda-downloads) ve [cuDNN](https://developer.nvidia.com/cudnn-downloads) listelerini kontrol eder. İlk kurulumda ekran kartı ve sürücü destekliyorsa en güncel CUDA 13.x ağ yükleyicisini, aksi halde en güncel 12.x sürümünü önerir. Çalışan CUDA kurulumları korunur. Windows x64 için CUDA ile uyumlu en güncel cuDNN 9 sürümü seçilir. Hesaplama kapasitesi 7.5’in altındaki kartlarda 9.10.2 kullanılır. Sürümleri inceleyip **Eksikleri kur** düğmesine tıklayın. ResoGlide yükleyiciyi açmadan önce dosya boyutunu ve NVIDIA imzasını doğrular. CUDA yükleyicisinin indireceği ek dosyalar düğmedeki boyuta dahil değildir.
  2. Windows ve NVIDIA onaylarını açılan pencerelerde verin. Mevcut sürücüyü korumak için CUDA’da özel kurulumu seçip sürücü seçimini kaldırın. cuDNN kurulumunda GPU ayarlarında gösterilen sürüm ailesine (12.x veya 13.x) uygun paketi seçin. Yükleyicideki alt sürüm farklı olabilir. Her adımın ardından ResoGlide kitaplıkları tekrar kontrol eder.
  3. ResoGlide indirmelerini uygulamadan, NVIDIA kurulumunu kendi penceresinden iptal edebilirsiniz. Kurulum yarıda kalırsa GPU ayarlarını tekrar açın. Özel kurulumlarda `CUDA_PATH`, `CUDNN_PATH` ve `PATH` konumlarını kontrol edin.
  4. Turing ve daha yeni ekran kartlarında (hesaplama kapasitesi 7.5 ve üzeri) TensorRT isteğe bağlıdır. CUDA etkinken uygulamayı yeniden başlatıp **GPU ayarları → TensorRT sürümlerini kontrol et** seçeneğine tıklayın. Uyumlu en güncel TensorRT 10 sürümünü ve indirme boyutunu inceleyip **TensorRT … kur** düğmesine tıklayın. Kurulum için 7 GB boş alan ayırın. ResoGlide CUDA sürümünüze uygun NVIDIA Windows x64 paketini doğrulayıp kitaplıkları ve lisansı kendi yerel veri klasörüne kurar. Kitaplıkları yüklemek için uygulamayı yeniden başlatın. Python kurmanız veya sistemin PATH ayarını değiştirmeniz gerekmez. Güncellemeleri aynı düğmeyle kontrol edebilirsiniz. TensorRT yüklenemezse CUDA kullanılabilir. Yeni sürümle bir işlem TensorRT kullanılarak başarıyla tamamlandığında ResoGlide aynı CUDA ailesine ait doğrulanmış eski kurulumları arka planda temizler. İşlem CUDA veya CPU’ya geçerse eski dosyalar korunur.
- **NVIDIA (Linux)** — Sistemin CUDA 12 veya 13 kitaplıklarını ve uyumlu cuDNN 9 paketini bulabildiğinden emin olun. Eksik kitaplıkları sisteminize kurup **Tekrar kontrol et** seçeneğine tıklayın.
- **ONNX Runtime (Windows ve Linux)** — Yalnızca Microsoft paketi eksikse **ONNX Runtime’ı indir** seçeneğine tıklayın. ResoGlide yalnızca seçilen CUDA sürümüne ve işletim sisteminize uygun [ONNX Runtime GPU 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) paketini indirir. Arşivin ve içinden çıkarılan her dosyanın SHA-256 değerini doğrular. Windows’ta **Eksikleri kur** bu adımı da kapsar. Paket hazırsa **CUDA’yı doğrula ve kullan** seçeneği çevrimdışı çalışır.
- **AMD ve Intel (Linux)** — Önce ekran kartınıza uygun ROCm/HIP veya Intel GPU kitaplıklarını kurun. Sistemdeki bir paketi çevrimdışı kullanmak için **AMD MIGraphX bağla** veya **Intel OpenVINO bağla** seçeneğine tıklayın. MIGraphX veya OpenVINO desteğiyle derlenmiş `libonnxruntime.so.1.23.x` kitaplığını seçin. Intel ekran kartlarında `libonnxruntime_providers_openvino_plugin.so` eklentisini de kullanabilirsiniz. Dosya root kullanıcısına ait olmalı ve sistemin kitaplık dizinlerinden birinde veya `/opt` altında bulunmalıdır. Sistem güncellemesi bu dosyaları değiştirirse kitaplığı yeniden bağlayın.

Değişikliğin geçerli olması için ResoGlide’ı kapatıp yeniden açın. Geri dönmek için Windows’ta **DirectML’e geç**, Linux’ta **Varsayılan CPU’ya dön** seçeneğine tıklayın. ResoGlide doğrulanmış CUDA dosyalarını çevrimdışı kullanım için saklar.

### NVIDIA, AMD ve Intel ekran kartlarında RealBasicVSR

Video kareleri toplamda en az 24 parçaya bölündüğünde **Otomatik** ve **GPU + CPU** seçenekleri, seçilen ekran kartında farklı ayarları karşılaştırabilir. CUDA, desteklenen NVIDIA hassasiyet modlarını sınar. DirectML farklı bir grafik optimizasyon düzeyini, MIGraphX ek çekirdek ayarlarını, OpenVINO ise OpenCL hız sınırlamasını kaldırmayı dener. Bu son üç seçenek FP32’yi korur. Kullanılabilir seçenekler kurulu çalışma zamanına ve sürücüye bağlıdır.

İlk işlem daha uzun sürebilir. ResoGlide cihazda üç hareketli test dizisi oluşturur. Bir ayarın seçilmesi için ortanca işlem süresi en az %10 kısalmalıdır. Her örnekte varsayılan çıktıya göre 8 bitlik kanal farkı en fazla 1, RMS farkı en fazla 0,25 olabilir. Yeni oturum aynı örnek sonuçlarını ve gereken hız kazancını sağlayamazsa ResoGlide varsayılan ayarlarla yeniden dener. Bu kontroller her videoda piksel eşitliğini veya hız artışını garanti etmez.

### NVIDIA ekran kartlarında otomatik hassasiyet seçimi

CUDA etkinken **Otomatik** ve **GPU + CPU** seçenekleri, uyumlu kartlarda TF32’yi deneyebilir. Bilgisayarınızda uyumlu bir TensorRT 10 kurulumu varsa ResoGlide, TensorRT’yi önce FP16 kapalıyken, destekleniyorsa ardından FP16 açıkken sınar. Karşılaştırmada aynı doğrulanmış FP32 modellerini ve yerel test desenlerini kullanır. Ek indirme gerekmez.

Özellikle TensorRT ilk kez hazırlanırken büyük bir görseli büyütmek veya RIFE ile ara kare üretmek daha uzun sürebilir. ResoGlide her modeli ayrı ölçer ve siz uygulamayı kapatana kadar sonucu hatırlar. Küçük işler için ölçüm başlatmaz. RIFE için uygun her kare boyutunu kenar dolgusu eklendikten sonra ayrı değerlendirir.

Bir modun seçilmesi için tutarlı ölçümlerde ortanca işlem süresinin CUDA FP32’ye göre en az %10 kısalması gerekir. Görseller ve RIFE için her örnekte 8 bitlik renk kanallarında en büyük fark 2’yi, karesel ortalama hata (RMS) 0,5’i geçemez. Sonuç belirsizse FP32 korunur. Seçilen mod çalışmazsa ResoGlide diğer seçeneklere geçmeden önce CUDA FP32 ile yeniden dener. Örneklerle yapılan karşılaştırma her dosyada aynı pikselleri veya hız artışını garanti etmez.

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
- **Video** — 8 bit SDR videolarda sabit girdi dosyası boyutu sınırı yoktur. Süre (2 saat), kare sayısı (500.000), çözünürlük, bellek ve disk alanı kontrolleri geçerlidir. MP4, MOV veya WebM olarak kaydedebilirsiniz. Önizleme, sistemdeki WebView ve kodek desteğine bağlıdır. Ses kaydırıcısı ve sessize alma düğmesi yalnızca önizlemeyi etkiler.
- **Görünüm** — **Ayarlar → Tema** altında **Sistem**, **Açık** veya **Koyu** seçeneğini belirleyin. ResoGlide seçiminizi bu cihazda hatırlar.
- **Toplu kuyruk ve geçmiş** — Ortak veya dosya bazlı ayarlarla 100 dosyaya kadar kuyruk, çakışmasız dosya adlandırma, yerel kuyruk kurtarma ve yapılandırılabilir yerel geçmiş (25 / 100 / 500 kayıt, hiçbir zaman eşitlenmez).
- **Güncellemeler** — Yeni macOS ve Windows kurulumlarında ResoGlide açılışta GitHub Releases üzerinden güncellemeleri denetler. Güncelleme varsa açılan pencerede mevcut sürümünüzü, yeni sürümü ve sürüm notlarını görürsünüz. **Güncellemeyi indir** veya **Şimdi değil** seçeneğini kullanabilirsiniz. Güncellemeyi daha sonra **Ayarlar** üzerinden de indirebilirsiniz. **Ayarlar → Açılışta otomatik denetle** seçeneğini kapatabilirsiniz. Sürüm yükseltirken tercihiniz korunur. Kurulum için ayrıca onayınız gerekir. ResoGlide, kurulumdan önce paketin Minisign imzasını doğrular ve imzadaki sürüm numarasının `latest.json` ile eşleştiğini kontrol eder. Linux’ta güncel `.deb` veya `.rpm` paketini paket yöneticinizle kurun.

## Lisans

ResoGlide’ı ücretsiz kullanabilirsiniz. [Lisans](LICENSE) gereği tüm hakları saklıdır. Kaynak kodu yalnızca incelemeye açıktır. İzinsiz kopyalanamaz, değiştirilemez, yeniden dağıtılamaz veya başka projelerde kullanılamaz. Üçüncü taraf kitaplıklar ve yapay zekâ modelleri kendi lisanslarına tabidir. Ayrıntılar için [lisans bildirimlerine](docs/NOTICES.md) bakın.
