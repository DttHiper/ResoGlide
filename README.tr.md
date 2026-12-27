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
- **Video çalışma alanı** — MP4, MOV, WebM ve MKV videolarını 2× veya 4× büyütebilir, **RIFE v4.25 Lite** ile ara kare üreterek kare hızını 120 FPS’ye kadar çıkarabilirsiniz (CFR ve VFR). Donanım hızlandırma çalışmazsa aynı modeller CPU üzerinde çalışabilir. Ses korunur ve beklenmedik kesintilerden sonra kayıpsız kontrol noktalarından devam edebilirsiniz. VideoToolbox, NVDEC/NVENC, QSV, AMF ve VA-API desteği donanımınıza bağlıdır.
- **Büyütme modu** — **Hızlı** (AnimeVideo-v3) varsayılan seçenektir. **Kaliteli** (General-x4v3) ince dokulara öncelik verir ve daha uzun sürebilir. İki model de her kareyi ayrı işler. Hareketli sahnelerde ayrıntılar kareden kareye değişebilir.
- **Duraklatma ve devam etme** — Görsel, animasyon, video veya toplu işlem ilk güvenli adımda duraklar. Kare parçalara bölünüyorsa ikinci sayaç kare içindeki ilerlemeyi gösterir. Büyütme, işlenen parça veya tek seferde işlenen kare tamamlanınca duraklar. Devam etmek için uygulamayı açık tutun. Videolarda **Kaydet ve daha sonra devam et** seçeneğini kullanırsanız **Kontrol noktası kaydedildi** mesajından sonra uygulamayı kapatabilirsiniz. Açılışta **Kayıtlı videolar** bölümünden **Devam et** seçeneğini kullanın. Dosyayı taşıdıysanız **Kaynağı bul** ile seçin. ResoGlide dosyanın içeriğini doğrular ve ilk çıktı yolunu korur. Kayıt sırasında geçerli kare tamamlanır ve işlenen kareler diskte korunur. RIFE ile ara kare üretimi dahil son birleştirme aşaması baştan çalışır. Son kodlama zaman aşımına uğrarsa doğrulanmış bölümlerden devam edebilirsiniz.
- **Video hazırlığı** — Çıktı konumunu seçerek kare sayısını, tahmini dosya boyutunu ve her diskteki boş alanı görebilirsiniz. **2 saniyeyi karşılaştır** ile kaynağı ve kurulu modellerin sonuçlarını aynı sahnede inceleyin. Görüntüyü yakınlaştırabilir veya zaman çizgisinde gezinebilirsiniz. Geçici önizlemeler geçmişe eklenmez.
- **Altyazılar** — MP4 ve MOV uyumlu mov_text kanallarını, WebM ise WebVTT kanallarını koruyabilir. İşlemden önce dışarıda kalan kanalları kontrol edin. PGS dahil desteklenen altyazılar için **Ayrı kaydet** seçeneğini kullanın.
- **Video kuyruğu** — **Video kuyruğuna ekle** ile her videonun ayarlarını ve kayıt yolunu saklayın veya birden fazla video ve bir çıktı klasörü seçin. Kuyruk videoları sırayla işler ve her işten önce alanı kontrol eder. Alan yetersizse yer açıp kuyruğu yeniden başlatın. Tamamlanmış işler atlanır.
- **Yapay zekâ modelleri** — Görselleri ve animasyonları büyütmek için üç FP32 Real-ESRGAN ONNX modeli (`x4plus Anime 6B`, `x2plus`, `x4plus`), videolarda ara kare üretmek için **RIFE v4.25 Lite** (`rife_v4.25_lite.onnx`) kullanılır.
- **Donanım hızlandırma** — **Otomatik**, **GPU + CPU** ve **Yalnızca CPU** modları arasında seçim yapabilirsiniz. ResoGlide Windows’ta DirectML, Apple Silicon’da Core ML, Linux’ta CUDA, TensorRT, MIGraphX veya OpenVINO kullanır.

### Dışa aktarımı hazırlama ve başlatma

- **Videoyu kırp** — Başlangıç ve bitiş için saniye veya `01:23.456` gibi bir zaman kodu girin. İsterseniz videoyu istediğiniz karede duraklatıp **Konumu al** düğmesini kullanın. Başlangıç anı seçime dahildir, bitiş anı hariçtir. **Yalnızca kırp** videoyu yapay zekâ modeli kullanmadan yeniden kodlar. Büyütme veya ara kare üretiminden önce de kırpabilirsiniz. Kuyruktaki ve kaydedilen her iş kendi aralığını korur.
- **Ağır çekim** — **Ağır çekim** veya **Yapay zekâ + ağır çekim** modunda 2×, 4× ya da 8× seçin. RIFE, özgün veya seçtiğiniz çıktı kare hızına göre ara kareler üretir. Örneğin 5 saniyelik bir bölüm 4× ağır çekimde 20 saniye sürer. Çıktı en fazla iki saat, 120 FPS ve 864.000 kare olabilir. Ara kare üretiminde süre bir sonraki tam kareye yuvarlanır.
- **Ses ve altyazı** — Kırpma ve ağır çekim sırasında ses yeniden kodlanır, uyumlu gömülü altyazıların zamanlaması ayarlanır. Ağır çekimde sesin özgün tonu korunmaya çalışılır. Kısa seslerin zamanlamasında küçük kaymalar olabilir. **Ayrı kaydet** altyazının özgün zamanlamasını korur.
- **İşlem süresini tahmin et** — Geçerli ayarlarla seçimin ortasından kısa bir örnek işlenir. Tahmin, sahnedeki harekete ve sistem yüküne göre değişebilir. Ölçüm kalıcı çıktı veya geçmiş kaydı oluşturmaz. Dışa aktarım sırasında **Canlı önizleme** son işlenen karenin küçültülmüş hâlini gösterir.
- **Profillerim** — Durağan görseller, animasyonlar, videolar ve toplu işlemler için bu cihazda toplam 50 profil saklayabilirsiniz. Profili uyguladığınızda geçerli zaman aralığı korunur. Dosya yolları, medya içeriği ve uyku isteği profile kaydedilmez.
- **Başarılı kayıt sonrası uyut** — Bu seçeneği tek bir dışa aktarım veya kuyruk için açabilirsiniz. 30 saniyelik geri sayım sırasında **Uyanık tut** düğmesiyle veya Escape tuşuyla iptal edebilirsiniz. İşlem başarısız olur, durdurulur veya iptal edilirse bilgisayar uyutulmaz. Bekleyen işler ve sistemin güç ayarları uykuya geçişi engelleyebilir.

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

- **İlk işlem** — ResoGlide açılırken önce Hızlı, kurulu değilse Kaliteli modun modelini ve seçili görsel modelini arka planda hazırlamayı dener. Uyumlu bir ilk işlem bu oturumu kullanabilir. Kullanılmayan oturumlar hazırlıktan iki dakika sonra serbest bırakılır. RIFE gerektiğinde başlatılır. Açılışta model indirilmez.
- **Modeller** — **Modelleri yönet** ekranından kullanacağınız modeli indirin veya çevrimdışı içe aktarın. Büyütme ve ara kare üretimini birlikte kullanacaksanız seçtiğiniz büyütme modeliyle **RIFE v4.25 Lite** gerekir. ResoGlide dosya boyutunu ve SHA-256 değerini doğrular. Kurulum paketinde model ağırlıkları yoktur.
- **Video büyütme** — Çevrimdışı kurulum için [Real-ESRGAN v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) sürümündeki `realesr-animevideov3.pth` veya `realesr-general-x4v3.pth` dosyasını seçin. 2× için uygulama 4× çıktıyı küçültür. Kayıtlı işler kendi modelleriyle devam eder. Artık desteklenmeyen bir modelle kaydettiğiniz işler için yeni bir dışa aktarım başlatın.
- **Video işleme** — `ffmpeg` ve `ffprobe` araçlarının aynı sürümünü (6.0 veya üzeri) kurun. Windows veya Linux için [FFmpeg Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases) sayfasından sürüm numaralı bir `win64` veya `linux64` arşivi seçin. Apple Silicon’da [Homebrew](https://formulae.brew.sh/formula/ffmpeg) kullanın. **Ayarlar → Bağımlılık kurulumu** ekranından kurulumu denetleyebilir veya `ffmpeg` dosyasını elle seçebilirsiniz. `--enable-nonfree` seçeneğiyle derlenen sürümler desteklenmez. Görselleri ve animasyonları FFmpeg olmadan da işleyebilirsiniz.

### GPU ile donanım hızlandırma

ResoGlide, **Otomatik** modda uyumlu bir ekran kartı varsa onu kullanır. Gerektiğinde CPU’ya geçer. Durum çubuğu, CPU’ya geçiş dahil, yapay zekâ işlemini hangi işlemcinin yürüttüğünü gösterir. Video çözme ve kodlama farklı donanımlar kullanabilir. Bunları ayrı ayrı görmek için durum çubuğunu açın.

- **macOS (Apple Silicon)** — Core ML için ek kurulum gerekmez.
- **Windows (x64)** — Kurulum paketi ONNX Runtime DirectML 1.23.0 ve DirectML 1.15.4 içerir. Uyumlu NVIDIA, AMD ve Intel ekran kartları için ek bir GPU paketi indirmeniz gerekmez. Sistemde DirectX 12 destekli bir sürücü ve Visual C++ v14 çalışma zamanının x64 sürümü bulunmalıdır. Windows’ta önceki CUDA seçimleri yok sayılır. Mevcut kurulumlar korunur. DirectML çalışmazsa işlem CPU’da devam eder.
- **Linux (x64)** — `.deb` ve `.rpm` paketleri ONNX Runtime 1.23.2’nin CPU sürümünü içerir. GPU desteğini isterseniz sonradan etkinleştirebilirsiniz.

### Linux’ta isteğe bağlı GPU kurulumu

Linux’ta **Ayarlar** ve işlemci paneli yüklü çalışma zamanını gösterir. GPU seçeneklerini yönetmek için **NVIDIA CUDA** düğmesine tıklayın. CUDA zaten etkinse düğmenin adı **GPU ayarları** olur. Paneli açtığınızda indirme başlamaz.

ResoGlide ekran kartını, sürücüyü, kurulu CUDA kitaplıklarını (12.8 ve üzeri 12.x sürümleri veya 13.x) ve bunlarla uyumlu cuDNN 9 paketini kontrol eder. Sürücünün desteklediği sürüm, kurulu CUDA sürümünü tek başına göstermez. İki kurulum da çalışıyorsa önce doğrulanmış mevcut seçim, ardından önbellekteki doğrulanmış paket tercih edilir. Eşitlikte CUDA 13 seçilir. CUDA 12 için daha önce indirdiğiniz uyumlu ONNX Runtime 1.23.2 paketi çevrimdışı kullanılabilir.

- **NVIDIA (Linux)** — Sistemin CUDA 12 veya 13 kitaplıklarını ve uyumlu cuDNN 9 paketini bulabildiğinden emin olun. Eksik kitaplıkları sisteminize kurup **Tekrar kontrol et** seçeneğine tıklayın.
- **ONNX Runtime (Linux)** — Yalnızca Microsoft paketi eksikse **ONNX Runtime’ı indir** seçeneğine tıklayın. ResoGlide yalnızca seçilen CUDA sürümüne ve işletim sisteminize uygun [ONNX Runtime GPU 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) paketini indirir. Arşivin ve içinden çıkarılan her dosyanın SHA-256 değerini doğrular. Paket hazırsa **CUDA’yı doğrula ve kullan** seçeneği çevrimdışı çalışır.
- **AMD ve Intel (Linux)** — Önce ekran kartınıza uygun ROCm/HIP veya Intel GPU kitaplıklarını kurun. Sistemdeki bir paketi çevrimdışı kullanmak için **AMD MIGraphX bağla** veya **Intel OpenVINO bağla** seçeneğine tıklayın. MIGraphX veya OpenVINO desteğiyle derlenmiş `libonnxruntime.so.1.23.x` kitaplığını seçin. Intel ekran kartlarında `libonnxruntime_providers_openvino_plugin.so` eklentisini de kullanabilirsiniz. Dosya root kullanıcısına ait olmalı ve sistemin kitaplık dizinlerinden birinde veya `/opt` altında bulunmalıdır. Sistem güncellemesi bu dosyaları değiştirirse kitaplığı yeniden bağlayın.

Değişikliğin geçerli olması için ResoGlide’ı kapatıp yeniden açın. Geri dönmek için **Varsayılan CPU’ya dön** seçeneğine tıklayın. ResoGlide doğrulanmış CUDA dosyalarını çevrimdışı kullanım için saklar.

### NVIDIA, AMD ve Intel ekran kartlarında video büyütme

Video kareleri toplamda en az 24 parçaya bölündüğünde **Otomatik** ve **GPU + CPU** seçenekleri, seçilen ekran kartında farklı ayarları karşılaştırabilir. Linux’ta CUDA, desteklenen NVIDIA hassasiyet modlarını sınar. DirectML farklı bir grafik optimizasyon düzeyini, MIGraphX ek çekirdek ayarlarını, OpenVINO ise OpenCL hız sınırlamasını kaldırmayı dener. Bu son üç seçenek FP32’yi korur. Kullanılabilir seçenekler kurulu çalışma zamanına ve sürücüye bağlıdır.

İlk işlem daha uzun sürebilir. ResoGlide cihazda üç test deseni oluşturur. Bir ayarın seçilmesi için ortanca işlem süresi en az %10 kısalmalıdır. Her örnekte varsayılan çıktıya göre 8 bitlik kanal farkı en fazla 1, RMS farkı en fazla 0,25 olabilir. Yeni oturum aynı örnek sonuçlarını ve gereken hız kazancını sağlayamazsa ResoGlide varsayılan ayarlarla yeniden dener. Bu kontroller her videoda piksel eşitliğini veya hız artışını garanti etmez.

### NVIDIA ekran kartlarında otomatik hassasiyet seçimi (Linux)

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
- **Video** — 8 bit SDR videolarda sabit girdi dosyası boyutu sınırı yoktur. Girdi sınırı 2 saat ve 500.000 karedir. Ara kare üretiminde 120 FPS ile 864.000 çıktı karesine ulaşılabilir. Çözünürlük, bellek ve disk alanı kontrolleri geçerlidir. MP4, MOV veya WebM olarak kaydedebilirsiniz. Önizleme, sistemdeki WebView ve kodek desteğine bağlıdır. Ses kaydırıcısı ve sessize alma düğmesi yalnızca önizlemeyi etkiler.
- **Görünüm** — **Ayarlar → Tema** altında **Sistem**, **Açık** veya **Koyu** seçeneğini belirleyin. ResoGlide seçiminizi bu cihazda hatırlar.
- **Toplu kuyruk ve geçmiş** — Ortak veya dosya bazlı ayarlarla 100 dosyaya kadar kuyruk, çakışmasız dosya adlandırma, yerel kuyruk kurtarma ve yapılandırılabilir yerel geçmiş (25 / 100 / 500 kayıt, hiçbir zaman eşitlenmez).
- **Güncellemeler** — Yeni macOS ve Windows kurulumlarında ResoGlide açılışta GitHub Releases üzerinden güncellemeleri denetler. Güncelleme varsa açılan pencerede mevcut sürümünüzü, yeni sürümü ve sürüm notlarını görürsünüz. **Güncellemeyi indir** veya **Şimdi değil** seçeneğini kullanabilirsiniz. Güncellemeyi daha sonra **Ayarlar** üzerinden de indirebilirsiniz. **Ayarlar → Açılışta otomatik denetle** seçeneğini kapatabilirsiniz. Sürüm yükseltirken tercihiniz korunur. Kurulum için ayrıca onayınız gerekir. ResoGlide, kurulumdan önce paketin Minisign imzasını doğrular ve imzadaki sürüm numarasının `latest.json` ile eşleştiğini kontrol eder. Linux’ta güncel `.deb` veya `.rpm` paketini paket yöneticinizle kurun.

## Lisans

ResoGlide’ı ücretsiz kullanabilirsiniz. [Lisans](LICENSE) gereği tüm hakları saklıdır. Kaynak kodu yalnızca incelemeye açıktır. İzinsiz kopyalanamaz, değiştirilemez, yeniden dağıtılamaz veya başka projelerde kullanılamaz. Üçüncü taraf kitaplıklar ve yapay zekâ modelleri kendi lisanslarına tabidir. Ayrıntılar için [lisans bildirimlerine](docs/NOTICES.md) bakın.
