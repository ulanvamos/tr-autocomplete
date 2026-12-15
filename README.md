# TR Flow — Windows İçin %100 Saf Rust, Yerli Türkçe AI Otomatik Tamamlama

**TR Flow** (`tr-autocomplete`), Windows 10/11'de tüm uygulamalarda (WhatsApp, Discord, Slack, tarayıcılar, e-posta istemcileri, Word, Notepad vb.) sistem genelinde çalışan, **<1 ms Tier-1 Türkçe motoru** ile **%100 yerli Türkçe yapay zeka yığınını** (`Ulanvamos-Bilge-5B-TR-Autocomplete-WSP` / `Kumru-2B WSP` / `Kumru-Mini-15L` + `Ulanvamos-Bilge-Mini-13L-RAG` Auto-RAG) birleştiren, gizlilik odaklı masaüstü otomatik tamamlama uygulamasıdır.

---

## Öne Çıkan Özellikler

### 1. Üç Katmanlı Hibrit Türkçe Zeka
- **Tier-1 İstatistiksel & Morfoloji Motoru (<1 ms P95):** `memmap2` sıfır-kopya FST sözlük + CSR Modified Kneser-Ney 4-gram modeli + saf Rust Türkçe ses olayları (ünlü uyumu, ünsüz yumuşaması `kitap → kitabı`, ünlü düşmesi, kesme işaretli özel isim & teknik terim ekleri `İstanbul'da`, `Docker'ı`, `PR'ı`) + bağlamsal Deasciifier (`cok → çok`, `oldu / öldü`).
- **Tier-2 Yerel Türkçe LLM — İki Mod (Pro Bilge-5B & Ultra-Hafif Kumru):**
  - **Pro Mod — `Ulanvamos-Bilge-5B-TR-Autocomplete-WSP` (`2.76 GB` `IQ4_XS` / `3.01 GB` `Q4_K_M` / `2.38 GB` `IQ3_M`):** [`ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf) (*Bilge ile geliştirilmiştir / Built with Bilge*)
    - `BILGEM-AI/Bilge-9B-base` (`36L / 9.03B`) üzerinden **İteratif Açgözlü Katman Kırpma (`36L → 24L`) + Woodbury Kapalı-Form Ridge MLP Emilimi (`14,336 → 10,240`, `-42.3%` param) + 3-Epoch Tam-Sözlük Top-64 Öğretmen KL Damıtması + Derin SVD Alt-Uzay WSP + 80-chunk Türkçe `imatrix`** ile geliştirildi.
    - 144.000 token'lık yerel `bilge` pre-tokenizer sayesinde 400 görünmeyen gerçek Türkçe cümlede **Tek-Tokende Tam Kelime Top-1 `21.75%`** (Kumru-2B'nin `12.00%`'ine göre **1.81×**, E-posta'da **2.15×**, Genel Türkçe'de **2.67×**!). 6 GB RTX 4050'ye 13L RAG ile birlikte sığar.
  - **Hafif Mod — `Kumru-2B WSP` & `Kumru-Mini-15L`:** [`ulanvamos/kumru-mini-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf) (Apache-2.0)
    - **18 Katmanlı WSP Model (`1.36 GB`, `1,501 MiB` VRAM)** ve **Budanmış `Mini-15L WSP` (`1.05 GB`, `1,189 MiB` VRAM)** — düşük VRAM'li laptoplar için ultra hafif seçenek.
  - **Tam 8-bit `Q8_0` & LoRA Reposu:** [`ulanvamos/kumru-2b-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf)
  - Prizde otomatik aktif, pilde otomatik Tier-1'e döner (`--semantic on` ile pilde de açılabilir). İsteğe bağlı Gemini API desteği (`--semantic gemini`) de mevcuttur.
- **Kişisel Anlamsal Hafıza — Auto-RAG (`Ulanvamos-Bilge-Mini-13L-RAG`):** TÜBİTAK BİLGEM'in `Bilge-embedding-1B` modelinden 3 katmanı budanıp (`16L → 13L`, `1.27B → 1.09B`) 8.000 Türkçe yarım-cümle → kişisel not çiftiyle InfoNCE + Öğretmen Damıtması uygulanmış **`Ulanvamos-Bilge-Mini-13L-RAG`** ([`ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf), `720 MB` `Q4_K_M`, yerel `llama.cpp` `bilge` pre-tokenizer) + **Hibrit RRF** (anlamsal + Türkçe kök/önek) + **0 ms RAM sorgu önbelleği** ile hem **Hafıza & Notlar** sekmesine eklediğin notları hem de günlük yazdığın anlamlı cümleleri (parola/PII hariç, kayan son 500 cümle) arka planda vektörleştirip `Kumru` bağlamına otomatik enjekte eder. (*Bilge ile geliştirilmiştir / Built with Bilge*)

### 2. TR Flow Native Masaüstü Uygulaması (`TRFlow.exe`) & Yüzen Kapsül
- **Çift Tıklanabilir Native Windows `.exe` (`TRFlow.exe`):** Siyah konsol/CMD penceresi açmadan doğrudan ekranın tam ortasında (`~16:10` oranlı çerçevesiz masaüstü penceresiyle) başlar (`windows_subsystem = "windows"`), özgün TR Flow geometrik ikonu (`.exe` + pencere başlığı + Sistem Tepsisi), tek-örnek (Single-Instance) pencere uyandırma, **Windows ile Başlat** (`HKCU\...\Run`) ve `%LOCALAPPDATA%\TrAutocomplete\settings.json` atomik ayar kalıcılığı sunar.
- **İsteğe Bağlı Donanım Tarayıcı & 3 Kartlı Akıllı Kurulum:** Giriş ekranında (veya istediğin an **Sistemimi Tara** ile) Windows DXGI üzerinden ekran kartını (VRAM), işlemcini ve RAM'ini yerel olarak tarar; önüne 3 kart çıkarır (**Sınırları Zorla**, **Önerilen + Auto-RAG**, **Ultra Hafif**) — tek tıkla seçtiğin paketi indirip kurar.
- **Sayfa Kaydırmasız Masaüstü Panel:** Açık (Warm Alabaster) ve koyu (Matte Obsidian) tema destekli, kapalıyken 0 MB RAM tüketen modern iki sütunlu masaüstü arayüzü. **Canlı Deneme Alanı** (`→`/`Tab` kabul + `⌫` geri alma), **Modeller** (tüm LLM quantizationları: `Bilge-5B Q4_K_M/IQ4_XS/IQ3_M`, `Kumru-2B Q8_0/Q5_K_M/Q4_K_M/IQ4_XS`, `Kumru-Mini-15L IQ4_XS`), **Hafıza & RAG** (tüm RAG embedding quantizationları `Bilge-Mini-13L` & `Bilge-1B` doğrudan burada yönetilir) ve gizlilik kontrollerini sunar.
- **Yüzen Cam Kapsül (`FloatingDockWindow`):** Ekranın alt ortasında odak çalmayan (`WS_EX_NOACTIVATE | WS_EX_TRANSPARENT`) Direct2D/DirectWrite ince durum ve canlı öneri kapsülü.
- **Kademeli Öneri Çizimi:** Satır sonunda `InlineGhost`, cümle ortasında veya deasciifier düzeltmesinde `FloatingPill` (`→` varsayılan kabul tuşu, `Ctrl+Space` / `Tab` / `Tab / →` seçilebilir).

### 3. Gizlilik & Sistem Güvenliği
- **Fail-Closed Parola Kapısı:** Her odak değişiminde UIA `IsPassword == false` ve düzenlenebilir alan doğrulanmadan ne öneri üretir ne veri kaydeder. IDE, terminal, oyun ve şifre yöneticileri kara listededir.
- **PII / TCKN / TR IBAN / Kart / OTP Kalkanı:** 11 haneli T.C. Kimlik, TR IBAN, Luhn kredi kartı, API anahtarı ve OTP ifadeleri hem Stil Profili'nden hem Auto-RAG hafızasından kesinlikle filtrelenir.
- **Windows DPAPI Şifreleme & 3-Oturum Kuralı:** Kişisel yazma stili Windows DPAPI ile şifrelenerek `redb` içinde saklanır.

---

## 400 Cümlelik Sıfır-Sızıntılı Gerçek Türkçe Kıyas (`FineWeb-2 TR` + `OPUS-100` + Masaüstü)

| Model | Katman / Param | Boyut (`GGUF`) | Top-1 | Top-3 | **Tek-Token Tam Kelime Top-1** | MRR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vngrs/Kumru-2B-Base` (50K vocab) | 18L / 2.38B | 1.36 GB (`Q4_K_M`) | 21.25% | 35.50% | 12.00% | 0.2996 |
| `BILGEM-AI/Bilge-9B-base` (Öğretmen, 144K) | 36L / 9.03B | ~5.5 GB *(6GB+RAG sığmaz)* | 28.75% | 42.00% | 26.50% | 0.3713 |
| **`Ulanvamos-Bilge-5B-TR-Autocomplete-WSP`** | **24L / 5.21B (-42%)** | **2.76 GB** (`IQ4_XS`) | **23.75%** | **37.25%** | **21.75% (1.81× Kumru!)** | **0.3220** |

*(100 cümlelik klasik Kumru holdout özeti: `Kumru-2B WSP` `1.36 GB / 1,501 MiB VRAM` Top-1 `50.0%`, `Kumru-Mini-15L WSP` `1.05 GB / 1,189 MiB VRAM` Top-1 `47.0%`.)*

---

## Hızlı Kurulum ve Çalıştırma

### 1. Tier-1 Modelini Derle
```powershell
cargo run --release -p corpus-builder -- --bootstrap-seed --out-dir ./artifacts/model
cargo run --release -p corpus-builder -- --verify ./artifacts/model
```

### 2. Native `TRFlow.exe` ve CLI `daemon.exe` Derle
```powershell
cargo build --release -p daemon
```
Derleme sonucunda `target/release/TRFlow.exe` (çift tıklanabilir GUI uygulaması, konsol penceresiz) ve `target/release/daemon.exe` (geliştirici konsol sürümü) oluşur.

### 3. Yerli Türkçe AI Modellerini İndir (Uygulama İçinden Tek Tıkla veya Elle)
`TRFlow.exe` açıldıktan sonra sol menüdeki **Modeller** sekmesinden tüm GGUF modellerini **tek tıkla** (canlı MB/s hız ve yarıda kalsa bile devam edebilen `curl` indirme ile) indirebilirsin. Elle indirmek istersen:
- **Pro Mod — `Ulanvamos-Bilge-5B-TR-Autocomplete-WSP` (Önerilen, 6 GB+ GPU):**
  [`ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf) reposundan `IQ4_XS` (**2.76 GB**, önerilen), `Q4_K_M` (3.01 GB) veya `IQ3_M` (2.38 GB) dosyasını `./artifacts/llm/` altına koyun.
- **Hafif Mod — Kumru WSP (1.36 GB) veya Ultra-Kompakt Mini-15L (1.05 GB):**
  [`ulanvamos/kumru-mini-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf) reposundan indirip `./artifacts/llm/` altına koyun.
- **Ulanvamos-Bilge-Mini-13L-RAG (Auto-RAG — Önerilen, 13 Katman Budanmış + Damıtılmış):**
  [`ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf) reposundan `Q4_K_M` (**720 MB**, önerilen), `Q3_K_M` (626 MB) veya `Q8_0` (1.16 GB) dosyasını `./artifacts/llm/` altına ve `llama-server.exe`'yi `./artifacts/llm/llama/` altına koyun. *(Tam 16 katmanlı yerel `bilge` pre-tokenizer GGUF için: [`ulanvamos/ulanvamos-bilge-1b-rag-gguf`](https://huggingface.co/ulanvamos/ulanvamos-bilge-1b-rag-gguf))*

### 4. Çalıştır
- **Son Kullanıcı (Çift Tık):** `.\target\release\TRFlow.exe` (veya taşınabilir `dist\TRFlow\TRFlow.exe`) dosyasına çift tıklayın. Panel otomatik açılır; ikinci kez tıkladığınızda yeni süreç açmak yerine mevcut paneli öne getirir.
- **Geliştirici / CLI Modu:**
```powershell
# Otomatik en iyi yerel modeli seçer (Bilge-5B -> Kumru WSP -> Mini-15L) + TR Flow Arayüzü + Auto-RAG
.\target\release\daemon.exe --open-dashboard

# Doğrudan Ulanvamos-Bilge-5B-TR-Autocomplete-WSP (Pro Mod) ile:
.\target\release\daemon.exe --llm-preset bilge-mini --open-dashboard

# Ultra hafif Kumru Mini-15L (1.05 GB) ile:
.\target\release\daemon.exe --llm-preset mini-15l --open-dashboard

# Pilde de yerel AI ile çalıştır:
.\target\release\daemon.exe --semantic on --open-dashboard

# Sadece <1 ms Tier-1:
.\target\release\daemon.exe --semantic off --open-dashboard
```

## Test ve Doğrulama
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -p replay_eval -- --model-dir ./artifacts/model
```

## Lisans ve Atıf
- **TR Flow Uygulama Kodu:** Apache-2.0.
- **Kumru-2B Taban Modeli:** Apache-2.0 (`vngrs/Kumru-2B-Base`).
- **Bilge Türev Modelleri (`Ulanvamos-Bilge-5B-TR-Autocomplete-WSP`, `Ulanvamos-Bilge-Mini-13L-RAG`):** **Bilge ile geliştirilmiştir / Built with Bilge** — [TÜBİTAK Bilge Community License (`bilge-community-1.0`)](https://www.bilge.gov.tr/license/). *(Resmi bir TÜBİTAK veya TÜBİTAK BİLGEM ürünü değildir.)*
