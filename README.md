# TR Flow — Windows İçin %100 Saf Rust, Yerli Türkçe AI Otomatik Tamamlama

**TR Flow** (`tr-autocomplete`), Windows 10/11'de tüm uygulamalarda (WhatsApp, Discord, Slack, tarayıcılar, e-posta istemcileri, Word, Notepad vb.) sistem genelinde çalışan, **<1 ms Tier-1 Türkçe motoru** ile **%100 yerli Türkçe yapay zeka yığınını** (`Kumru-2B WSP v3` / `Kumru-Mini-15L` + TÜBİTAK BİLGEM `Bilge-embedding-1B` Auto-RAG) birleştiren, gizlilik odaklı masaüstü otomatik tamamlama uygulamasıdır.

---

## Öne Çıkan Özellikler

### 1. Üç Katmanlı Hibrit Türkçe Zeka
- **Tier-1 İstatistiksel & Morfoloji Motoru (<1 ms P95):** `memmap2` sıfır-kopya FST sözlük + CSR Modified Kneser-Ney 4-gram modeli + saf Rust Türkçe ses olayları (ünlü uyumu, ünsüz yumuşaması `kitap → kitabı`, ünlü düşmesi, kesme işaretli özel isim & teknik terim ekleri `İstanbul'da`, `Docker'ı`, `PR'ı`) + bağlamsal Deasciifier (`cok → çok`, `oldu / öldü`).
- **Tier-2 Yerel Türkçe LLM — Weight-Space Programming (`WSP v3`) & Budanmış `Mini-15L`:**
  - **Kompakt Türkçe `imatrix` Reposu:** [`ulanvamos/kumru-mini-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf) (Apache-2.0)
    - **`wsp-v3` (`1.36 GB`, `1,501 MiB` VRAM):** Sıfır eğitimli Çift Yönlü WSP v3 (128 gürültü MLP nöronu + 2 gürültü attention head + 64 pozitif Türkçe nöronu) ile 100 görünmeyen Türkçe cümlede **Top-1 `44.0% → 50.0%` (+6 puan)**, **Top-3 `62.0% → 69.0%` (+7 puan)**.
    - **`mini-15l` (`1.05 GB`, `1,189 MiB` VRAM):** 3 orta katmanı (`L4, L11, L14`) budanmış + KL Self-Distilled 15-katmanlı `2.03B` model; ham 18-katmanlı `2.38B` modelden daha küçük olmasına rağmen **daha yüksek skorlu** (Top-1 `47.0%`, TR+EN Tech Top-1 `48.0%`).
  - **Tam 8-bit `Q8_0` & LoRA Reposu:** [`ulanvamos/kumru-2b-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf)
  - Prizde otomatik aktif, pilde otomatik Tier-1'e döner (`--semantic on` ile pilde de açılabilir). İsteğe bağlı Gemini API desteği (`--semantic gemini`) de mevcuttur.
- **Kişisel Anlamsal Hafıza — Auto-RAG (`Bilge-embedding-1B`):** TÜBİTAK BİLGEM'in `Bilge-embedding-1B` (2048 boyutlu Türkçe embedding) modeli ile hem **Hafıza & Notlar** sekmesine eklediğin notları hem de günlük yazdığın anlamlı cümleleri (parola/PII hariç, kayan son 500 cümle) arka planda vektörleştirip `Kumru` bağlamına otomatik enjekte eder.

### 2. TR Flow Masaüstü Arayüzü & Yüzen Kapsül
- **Wispr Flow Tarzı Masaüstü Panel (`--open-dashboard`):** Açık/koyu tema destekli, çerçevesiz native pencere olarak açılır (kapalıyken 0 MB RAM). Canlı deneme alanı, son tamamlamalar akışı, motor & kısayol seçimi, Hafıza & Notlar (Auto-RAG aç/kapa ve tek tıkla temizleme) ve gizlilik kontrollerini sunar.
- **Yüzen Cam Kapsül (`FloatingDockWindow`):** Ekranın alt ortasında odak çalmayan (`WS_EX_NOACTIVATE | WS_EX_TRANSPARENT`) Direct2D/DirectWrite ince durum ve canlı öneri kapsülü.
- **Kademeli Öneri Çizimi:** Satır sonunda `InlineGhost`, cümle ortasında veya deasciifier düzeltmesinde `FloatingPill` (`→` varsayılan kabul tuşu, `Ctrl+Space` / `Tab` / `Tab / →` seçilebilir).

### 3. Gizlilik & Sistem Güvenliği
- **Fail-Closed Parola Kapısı:** Her odak değişiminde UIA `IsPassword == false` ve düzenlenebilir alan doğrulanmadan ne öneri üretir ne veri kaydeder. IDE, terminal, oyun ve şifre yöneticileri kara listededir.
- **PII / TCKN / TR IBAN / Kart / OTP Kalkanı:** 11 haneli T.C. Kimlik, TR IBAN, Luhn kredi kartı, API anahtarı ve OTP ifadeleri hem Stil Profili'nden hem Auto-RAG hafızasından kesinlikle filtrelenir.
- **Windows DPAPI Şifreleme & 3-Oturum Kuralı:** Kişisel yazma stili Windows DPAPI ile şifrelenerek `redb` içinde saklanır.

---

## 100 Cümlelik Unseen Türkçe Holdout & RTX 4050 VRAM Özeti

| Model | Katman / Param | Boyut | RTX 4050 VRAM | Top-1 | Top-3 | Top-5 | MRR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Kumru-2B-Base` (Ham) | 18L / 2.38B | 2.35 GB (`Q8_0`) | 2,465 MiB | 44.0% | 62.0% | 67.0% | 0.524 |
| **`WSP v3` (`--llm-preset wsp-v3`)** | 18L / 2.38B | **1.36 GB** (`Q4_K_M`) | **1,501 MiB** | **50.0%** | **69.0%** | **75.0%** | **0.597** |
| **`Mini-15L` (`--llm-preset mini-15l`)** | **15L / 2.03B** | **1.05 GB** (`IQ4_XS`) | **1,189 MiB** | **47.0%** | **64.0%** | **73.0%** | **0.570** |

WSP deney scripti: [`tools/wsp_kumru_tr.py`](./tools/wsp_kumru_tr.py)

---

## Hızlı Kurulum ve Çalıştırma

### 1. Tier-1 Modelini Derle
```powershell
cargo run --release -p corpus-builder -- --bootstrap-seed --out-dir ./artifacts/model
cargo run --release -p corpus-builder -- --verify ./artifacts/model
```

### 2. Daemon'ı Derle
```powershell
cargo build --release -p daemon
```

### 3. Yerli Türkçe AI Modellerini İndir
- **Önerilen (1.36 GB — WSP v3) veya Ultra-Kompakt (1.05 GB — Mini-15L):**
  [`ulanvamos/kumru-mini-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf) reposundan indirip `./artifacts/llm/` altına koyun.
- **Bilge-embedding-1B (Auto-RAG — Hibrit RRF + Sorgu Önbelleği):** [`ulanvamos/bilge-embedding-1b-tr-rag-gguf`](https://huggingface.co/ulanvamos/bilge-embedding-1b-tr-rag-gguf) reposundan `Q4_K_M` (832 MB), `IQ4_XS` (773 MB) veya `Q3_K_M` (715 MB) dosyasını `./artifacts/llm/` altına ve `llama-server.exe`'yi `./artifacts/llm/llama/` altına koyun.

### 4. Çalıştır
```powershell
# Otomatik en iyi yerel modeli seçer (wsp-v3 -> mini-15l -> q8) + TR Flow Arayüzü + Bilge Auto-RAG
.\target\release\daemon.exe --open-dashboard

# Belirli bir modeli seç:
.\target\release\daemon.exe --llm-preset wsp-v3 --open-dashboard
.\target\release\daemon.exe --llm-preset mini-15l --open-dashboard
.\target\release\daemon.exe --llm-preset q8 --open-dashboard

# Pilde de yerel AI ile çalıştır:
.\target\release\daemon.exe --semantic on --open-dashboard

# Sadece <1 ms Tier-1:
.\target\release\daemon.exe --semantic off --open-dashboard
```

### Temel CLI Bayrakları
- `--llm-preset <auto|wsp-v3|mini-15l|q8>` — Yerel Kumru model seçici (varsayılan: `auto`)
- `--llm-model <PATH>` — Özel GGUF dosya yolu (`--llm-preset` değerini ezer)
- `--accept-key <right|ctrl-space|tab|tab-or-right>` — Kabul tuşu (varsayılan: `right` `→`)
- `--semantic <auto|on|off|gemini>` — Yapay zeka modu (varsayılan: `auto`)
- `--open-dashboard` — Açılışta TR Flow yönetim panelini açar
- `--no-dock` / `--no-rag` / `--no-auto-rag` — Yüzen kapsülü, RAG'ı veya otomatik cümle yakalamayı kapatır

---

## Test ve Doğrulama
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -p replay_eval -- --model-dir ./artifacts/model
```

## Lisans
Apache-2.0.
