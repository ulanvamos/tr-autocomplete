# TR Flow

<p align="center">
  <img src="./docs/demo.gif" width="720" alt="TR Flow penceresinde yazılırken kelimeler soluk olarak tamamlanıyor, sağ okla kabul edilen kısım fosforlu kalemle boyanıyor; ardından Ayarlar, Modeller, Hafıza ve Gizlilik bölümleri geziliyor" />
  <br />
  <em>Uygulama penceresinden kayıt (örnek verilerle). Aynı öneriler tarayıcıda, e-postada ve masaüstü uygulamalarında yazarken de çıkar.</em>
</p>

Windows 10/11 için **%100 saf Rust**, tamamen cihaz içi çalışan sistem geneli Türkçe otomatik tamamlama uygulaması.

WhatsApp, Discord, tarayıcılar, e-posta istemcileri ve masaüstü uygulamalarda yazarken; **<1 ms yerel Türkçe morfoloji motoru**, **cihaz içi Türkçe dil modelleri** ve **kişisel anlamsal hafıza (Auto-RAG)** ile bağlama uygun sonraki kelime ve düzeltme önerileri sunar. Yazdıklarınız cihazınızdan dışarı çıkmaz.

---

## Mimari

TR Flow, gecikme ve gizlilik arasında ödün vermeden üç katmanlı hibrit bir boru hattı kullanır:

```text
Klavye & Odak (WH_KEYBOARD_LL + UIA Fail-Closed Parola/Uygulama Kapısı)
  │
  ├──▶ Katman 1 · Tier-1 Motoru (<1 ms P95)
  │      Zero-copy mmap FST sözlük + Modified Kneser-Ney 4-gram
  │      Türkçe ses olayları, kesme eki (Docker'ı, İstanbul'da) & Deasciifier
  │    + TR-Flow-30M: uygulamanın içinde, 2 işlemci çekirdeğinde çalışan 33 MB'lık dil modeli
  │
  ├──▶ Katman 2 · Yerel Türkçe LLM (llama-server, prizde otomatik / pilde kapalı)
  │      Ulanvamos-Bilge-5B WSP · Kumru-2B WSP · Kumru-Mini-15L WSP
  │      (İsteğe bağlı: kendi API anahtarın)
  │
  └──▶ Katman 3 · Kişisel Hafıza & Auto-RAG
         Ulanvamos-Bilge-Mini-13L RAG / Ulanvamos-Bilge-1B RAG
         Kişisel notlar + PII/parola filtrelenmiş cümleler → Hibrit RRF bağlamı
  │
  ▼
Direct2D / DirectWrite Arayüzü
  • Satır sonunda InlineGhost · Cümle ortasında / düzeltmede FloatingPill
  • Odak çalmayan, sürüklenebilen durum kapsülü + TRFlow.exe masaüstü yönetim paneli
  • Zincirleme öneri: kabul edilen kelimenin ardından sıradaki kelime hemen önerilir
  • Windows DPAPI şifreli stil profili, notlar ve vektörler (3-oturum kuralı)
```

### Workspace Yapısı

| Modül | Görev |
| :--- | :--- |
| `crates/core-types` | Ortak tipler, Türkçe `İ/i/I/ı` harf dönüşümü, giriş durumu ve atomik geri alma |
| `crates/model-format` | `memmap2` tabanlı FST sözlük, Deasciifier tabloları ve CSR 4-gram okuyucu |
| `crates/nlp-engine` | `<1 ms` istatistiksel tahmin, Türkçe morfoloji ve bağlamsal Deasciifier |
| `crates/semantic-llm` | Yönetilen `llama-server` istemcisi, güç politikası ve Türkçe Auto-RAG motoru |
| `crates/tier15-lm` | Uygulamayla gelen 30M parametreli modeli çalıştıran saf Rust motor (sunucu ve ekran kartı gerekmez) |
| `crates/style-profile` | DPAPI şifreli yerel stil profili ve PII / TCKN / IBAN / kart / OTP filtresi |
| `crates/win-platform` | Klavye kancası, `SendInput` atomik metin ekleme ve UIA parola/kara liste koruması |
| `crates/overlay-ui` | Direct2D hayalet metin, yüzen öneri hapı ve alt durum kapsülü |
| `crates/daemon` | `TRFlow.exe` (GUI) & `daemon.exe` (CLI), donanım tarayıcı, Model Hub ve yönetim paneli |
| `tools/corpus-builder` | Çevrimdışı korpus temizleme ve Tier-1 model derleyici |
| `benches/replay_eval` | Gerçekçi Türkçe senaryolarla tuş tasarrufu ve gecikme ölçüm aracı |

---

## Modeller (Hugging Face)

Tüm quantization sürümleri uygulama içindeki **Modeller** bölümünden tek tıkla indirilebilir (önce önerilen boyutlar görünür, diğerleri "Diğer boyutları göster" ile açılır); henüz modeliniz yoksa bu bölüm donanımınıza (GPU/VRAM, RAM, CPU) göre size uygun olanı önerir. İlk açılışta model sorulmaz.

| Rol | Model | Repo | Quantizationlar |
| :--- | :--- | :--- | :--- |
| **LLM · 5B** | `Ulanvamos-Bilge-5B WSP` *(24L / 5.21B)* | [`ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf) | `Q4_K_M`, `IQ4_XS`, `IQ3_M` |
| **LLM · 2B** | `Kumru-2B WSP` *(18L / 2.38B)* | [`ulanvamos/kumru-mini-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf) · [`kumru-2b-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf) | `Q8_0`, `Q5_K_M`, `Q4_K_M`, `IQ4_XS` |
| **LLM · 15L** | `Kumru-Mini-15L WSP` *(15L / 2.03B)* | [`ulanvamos/kumru-mini-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf) | `IQ4_XS` |
| **RAG · 13L** | `Ulanvamos-Bilge-Mini-13L RAG` *(13L / 1.09B)* | [`ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf) | `Q8_0`, `Q4_K_M`, `Q3_K_M` |
| **RAG · 16L** | `Ulanvamos-Bilge-1B RAG` *(16L / 1.27B)* | [`ulanvamos/ulanvamos-bilge-1b-rag-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-1b-rag-gguf) | `Q4_K_M`, `IQ4_XS`, `Q3_K_M` |

### Kıyas Özeti (400 Görünmeyen Türkçe Cümle)

| Model | Boyut | Top-1 | Top-3 | Tek-Token Tam Kelime |
| :--- | ---: | ---: | ---: | ---: |
| `vngrs/Kumru-2B-Base` | 1.36 GB | 21.25% | 35.50% | 12.00% |
| `BILGEM-AI/Bilge-9B-base` *(Baz Model)* | ~5.5 GB | 28.75% | 42.00% | 26.50% |
| **`Ulanvamos-Bilge-5B WSP`** | **2.76 GB** (`IQ4_XS`) | **23.75%** | **37.25%** | **21.75% (1.81×)** |

### Gerçek Donanım Ölçümleri

**Test sistemi:** RTX 4050 Laptop (6 GB) · Intel Core i5-13420H · 16 GB RAM · Windows 11 · prizde. Süreler, uygulamanın varsayılan ayarlarıyla 200 Türkçe bağlamda bir sonraki kelime isteğinin uçtan uca yanıt süresidir.

| Yapılandırma | Ortanca (P50) | P95 | VRAM | Motor RAM |
| :--- | ---: | ---: | ---: | ---: |
| Tier-1 (LLM kapalı) | <1 ms | 1.3 ms | – | – |
| TR-Flow-30M `Q8_0` · 2 işlemci çekirdeği (uygulamayla gelir) | 13 ms | 20 ms | – | ~35 MB |
| Kumru-Mini-15L `IQ4_XS` · Vulkan (otomatik kurulan) | 50 ms | 54 ms | 1.1 GB | ~1.2 GB |
| Kumru-2B `Q4_K_M` · Vulkan (otomatik kurulan) | 60 ms | 66 ms | 1.4 GB | ~1.6 GB |
| Kumru-2B `Q4_K_M` · CUDA (elle kurulan) | 43 ms | 61 ms | 1.5 GB | ~1.8 GB |
| Kumru-Mini-15L `IQ4_XS` · yalnızca CPU | 190 ms | 215 ms | – | ~1.1 GB |

- **TRFlow.exe boştayken:** ~73 MB RAM, ~%1 tek çekirdek CPU.
- **Tuş tasarrufu** (eğitimde kullanılmamış 300 web/haber/sohbet cümlesi): yalnızca sözlük %14.5, hafif motor (sözlük + TR-Flow-30M) %17.8, sözlük + Kumru-Mini-15L %17.2, sözlük + Kumru-2B %17.9. Kalıp ifadelerin sık geçtiği mesaj ve e-postalarda oran belirgin biçimde yükselir (24 cümlelik senaryo setinde yaklaşık %34-38).
- Vulkan motorunun bir bilgisayardaki **ilk** açılışı bir dakikayı bulabilir; sonrakiler birkaç saniyedir.

Kendi sisteminizde ölçmek için: `cargo run --release -p semantic-llm --bin kumru-bench -- --llm-model <model.gguf>` ve `cargo run --release -p replay_eval -- --llm-model <model.gguf>`.

---

## Kurulum ve Çalıştırma

### Hazır Sürüm (Önerilen)
[Releases](https://github.com/ulanvamos/tr-autocomplete/releases/latest) sayfasından `TRFlow-v<sürüm>-Kurulum.exe` dosyasını indirip çalıştırın. Yönetici izni gerekmez, Başlat menüsüne eklenir ve Windows'un uygulama listesinden kaldırılabilir.

Kurmadan kullanmak için `TRFlow-v<sürüm>-win64.zip` paketini yazılabilir bir klasöre açıp `TRFlow.exe` dosyasına çift tıklayın. İki yolda da yeni sürüm çıkınca uygulamanın içindeki düğmeyle güncellenir; indirilen paket SHA-256 ile doğrulanmadan açılmaz.

- Model listesi [catalog/models.json](./catalog/models.json) üzerinden otomatik güncellenir; yeni model/quantization eklendiğinde `.exe` yeniden derlenmez.
- Kendi bilgisayarınızdaki herhangi bir `.gguf` modelini (LLM veya RAG) Modeller bölümündeki **Dosyadan seç** düğmesiyle doğrudan seçebilirsiniz.
- Yerel model yerine kendi API anahtarınızı kullanabilirsiniz (**Ayarlar → Kendi API'm**): Gemini, OpenAI, Claude, OpenRouter, Groq, Mistral, DeepSeek, Grok ve Ollama, LM Studio gibi OpenAI uyumlu her adres. Anahtar şifreli saklanır; tamamlanan cümle seçtiğiniz servise gönderilir.
- **Hafıza** bölümünde TR Flow'un kaydettiği her şeyi (notlar, hatırlanan cümleler, öğrenilen kelimeler) okuyabilirsiniz; not ve cümleler tek tek silinebilir.
- **Kısayollar:** Kısayollar bölümünde `adres` adıyla bir metin kaydedin, herhangi bir yerde `;adres` yazınca önerilir.
- **Uygulamaya göre kapatma:** Ayarlar bölümünden veya sistem tepsisi menüsünden TR Flow'u tek bir uygulamada susturabilirsiniz.
- Yerel yapay zekâ yeni kurulumda kapalıdır ve kendiliğinden bir şey indirilmez. Bir modeli tek tıkla kurduğunuzda yerel AI motoru (`llama-server`) da **onunla birlikte iner**: ekran kartı varsa Vulkan (~37 MB), yoksa CPU sürümü (~24 MB). llama.cpp'nin resmî GitHub sürümünden indirilir, SHA-256 ile doğrulanır ve uygulama yeniden başlatılmadan devreye girer.
- NVIDIA kartlarda biraz daha düşük gecikme için CUDA derlemesini `./artifacts/llm/llama/` klasörüne kendiniz de koyabilirsiniz; klasörde `llama-server.exe` varsa otomatik kurulum yapılmaz.

### Kaynaktan Derleme
```powershell
# 1. Tier-1 sözlük ve 4-gram modelini derle
cargo run --release -p corpus-builder -- --bootstrap-seed --out-dir ./artifacts/model

# 2. Native uygulamayı derle (TRFlow.exe + daemon.exe)
cargo build --release -p daemon

# 3. (İsteğe bağlı) Dağıtım zip'ini oluştur
powershell -ExecutionPolicy Bypass -File scripts\package.ps1 -SkipBuild
```

- **Geliştirici / CLI:** `.\target\release\daemon.exe --open-dashboard` (`--semantic off|auto|on|gemini`; `gemini`, ayarlarda seçilen API servisini kullanır, `--llm-preset bilge-mini|mini-15l`).
- **Testler:** `cargo clippy --workspace --all-targets -- -D warnings` ve `cargo test --workspace`.

---

## Lisans, Gizlilik ve Atıf

- **KVKK, Gizlilik ve Kullanım Koşulları:** TR Flow hiçbir kullanıcı verisi veya telemetri toplamaz — detaylar için [PRIVACY.md](./PRIVACY.md).
- **TR Flow:** Copyright 2026 Abdullah Kasım Özkan. [PolyForm Noncommercial 1.0.0](./LICENSE): ticari olmayan her amaçla kullanılabilir, değiştirilebilir ve paylaşılabilir. Paylaşanlar lisansı ve [NOTICE](./NOTICE) içindeki telif satırını da vermelidir. Ticari kullanım için telif sahibinden ayrıca izin alın. 1.2.1 ve öncesi ile 1.3.0'ın ilk derlemesi (`f53e42e`) Apache-2.0 ile yayımlandı.
- **Kumru-2B Tabanı:** Apache-2.0 (`vngrs/Kumru-2B-Base`).
- **Yerel AI motoru:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), kurulum sırasında resmî sürümünden indirilir.
- **Pencere:** Microsoft [WebView2](https://developer.microsoft.com/microsoft-edge/webview2/) yükleyicisi ([lisans](./crates/daemon/assets/WebView2Loader-LICENSE.txt)).
- **TR-Flow-30M:** [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) Türkçe bölümü ([ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/)) ve [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) İngilizce-Türkçe metinleriyle eğitildi.
- **Bilge Türev Modelleri:** **Bilge ile geliştirilmiştir / Built with Bilge** — [TÜBİTAK Bilge Community License (`bilge-community-1.0`)](https://www.bilge.gov.tr/license/). Resmi bir TÜBİTAK veya TÜBİTAK BİLGEM ürünü değildir.
