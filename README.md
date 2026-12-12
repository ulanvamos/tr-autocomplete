# TR Flow — Windows İçin %100 Saf Rust, Yerli Türkçe AI Otomatik Tamamlama

**TR Flow** (`tr-autocomplete`), Windows 10/11'de tüm uygulamalarda (WhatsApp, Discord, Slack, tarayıcılar, e-posta istemcileri, Word, Notepad vb.) sistem genelinde çalışan, **<1 ms Tier-1 Türkçe motoru** ile **%100 yerli Türkçe yapay zeka yığınını** (`Kumru-2B-Base` + TÜBİTAK BİLGEM `Bilge-embedding-1B` RAG) birleştiren, gizlilik odaklı masaüstü otomatik tamamlama uygulamasıdır.

---

## Öne Çıkan Özellikler

### 1. Üç Katmanlı Hibrit Türkçe Zeka
- **Tier-1 İstatistiksel & Morfoloji Motoru (<1 ms P95):** `memmap2` sıfır-kopya FST sözlük + CSR Modified Kneser-Ney 4-gram modeli + saf Rust Türkçe ses olayları (ünlü uyumu, ünsüz yumuşaması `kitap → kitabı`, ünlü düşmesi, kesme işaretli özel isim & teknik terim ekleri `İstanbul'da`, `Docker'ı`, `PR'ı`) + bağlamsal Deasciifier (`cok → çok`, `oldu / öldü`).
- **Tier-2 Yerel Türkçe LLM (`Kumru-2B-Base` Fine-Tuned):** 116K Türkçe cümleyle otomatik tamamlama için LoRA fine-tune edilmiş özel GGUF modeli ([`ulanvamos/kumru-2b-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf), Apache-2.0) CUDA `llama-server.exe` üzerinde ~50 ms gecikmeyle çalışır. Prizde otomatik aktif, pilde otomatik Tier-1'e döner (`--semantic on` ile pilde de açılabilir). İsteğe bağlı Gemini API desteği (`--semantic gemini`) de mevcuttur.
- **Kişisel Anlamsal Hafıza — Auto-RAG (`Bilge-embedding-1B`):** TÜBİTAK BİLGEM'in `Bilge-embedding-1B` (2048 boyutlu Türkçe embedding) modeli ile hem **Hafıza & Notlar** sekmesine eklediğin notları hem de günlük yazdığın anlamlı cümleleri (parola/PII hariç, kayan son 500 cümle) arka planda vektörleştirip `Kumru-2B-Base` bağlamına otomatik enjekte eder.

### 2. TR Flow Masaüstü Arayüzü & Yüzen Kapsül
- **Wispr Flow Tarzı Masaüstü Panel (`--open-dashboard`):** Açık/koyu tema destekli, çerçevesiz native pencere olarak açılır (kapalıyken 0 MB RAM). Canlı deneme alanı, son tamamlamalar akışı, motor & kısayol seçimi, Hafıza & Notlar (Auto-RAG aç/kapa ve tek tıkla temizleme) ve gizlilik kontrollerini sunar.
- **Yüzen Cam Kapsül (`FloatingDockWindow`):** Ekranın alt ortasında odak çalmayan (`WS_EX_NOACTIVATE | WS_EX_TRANSPARENT`) Direct2D/DirectWrite ince durum ve canlı öneri kapsülü.
- **Kademeli Öneri Çizimi:** Satır sonunda `InlineGhost`, cümle ortasında veya deasciifier düzeltmesinde `FloatingPill` (`→` varsayılan kabul tuşu, `Ctrl+Space` / `Tab` / `Tab / →` seçilebilir).

### 3. Gizlilik & Sistem Güvenliği
- **Fail-Closed Parola Kapısı:** Her odak değişiminde UIA `IsPassword == false` ve düzenlenebilir alan doğrulanmadan ne öneri üretir ne veri kaydeder. IDE, terminal, oyun ve şifre yöneticileri kara listededir.
- **PII / TCKN / TR IBAN / Kart / OTP Kalkanı:** 11 haneli T.C. Kimlik, TR IBAN, Luhn kredi kartı, API anahtarı ve OTP ifadeleri hem Stil Profili'nden hem Auto-RAG hafızasından kesinlikle filtrelenir.
- **Windows DPAPI Şifreleme & 3-Oturum Kuralı:** Kişisel yazma stili Windows DPAPI ile şifrelenerek `redb` içinde saklanır.
- **UX Korumaları:** 150 ms yerleşme gecikmesi (Settle Delay), tek `Backspace` ile atomik geri alma, Türkçe Q/F `^` dead-key & AltGr desteği.

---

## Workspace Yapısı

| Crate / Araç | Sorumluluk |
| --- | --- |
| `crates/core-types` | Türkçe NFC `tr_to_lowercase`/`tr_to_uppercase`, mojibake onarımı, `InputState`, fail-closed `FocusState`, trait kontratları |
| `crates/model-format` | 64-bit `LexiconMeta`, `tr_lexicon.fst`, `tr_ascii.fst`, CSR Kneser-Ney `tr_ngram.bin` sıfır-kopya `memmap2` okuyucu/yazıcı |
| `crates/win-platform` | Kilitsiz `WH_KEYBOARD_LL`, Türkçe `^` dead-key/AltGr çözücü, MTA UIA odak/imleç çözümleyici, `SendInput(KEYEVENTF_UNICODE)` |
| `crates/nlp-engine` | Tier-1 <1 ms Türkçe tamamlama, morfoloji, ses olayları, bağlamsal deasciifier, 2-kelime öbek tamamlama |
| `crates/style-profile` | PII/TCKN/IBAN/Luhn/entropi filtresi, 3-oturum kapısı, DPAPI şifreli `redb` stil profili |
| `crates/semantic-llm` | `KumruSemanticProvider`, `GeminiSemanticProvider`, TÜBİTAK BİLGEM `TurkishRagEngine` (`Bilge-embedding-1B`) |
| `crates/overlay-ui` | Direct2D/DirectWrite `InlineGhost`, `FloatingPill` ve Wispr Flow tarzı `FloatingDockWindow` |
| `crates/daemon` | Ana daemon, sistem tepsisi (`Ctrl+Alt+P`), `PersonalNotesStore`, Auto-RAG yakalayıcı, TR Flow yerel dashboard sunucusu |
| `tools/corpus-builder` | İki geçişli 64-parçalı OOM-güvenli korpus derleyici (`--bootstrap-seed`, `--verify`) |
| `benches/replay_eval` | 4 Türkçe senaryo (Sohbet, E-posta, TR+EN Teknik, Deasciify) + `--heldout` P95/KSR değerlendirme aracı |

---

## Hızlı Kurulum ve Çalıştırma

### 1. Tier-1 Modelini Derle (Hızlı Çevrimdışı Çekirdek)
```powershell
cargo run --release -p corpus-builder -- --bootstrap-seed --out-dir ./artifacts/model
cargo run --release -p corpus-builder -- --verify ./artifacts/model
```

### 2. Daemon'ı Derle
```powershell
cargo build --release -p daemon
```

### 3. Yerli Türkçe AI Modellerini İndir (Opsiyonel ama Önerilen)
- **Kumru-2B-Base (Özel Fine-Tuned Türkçe Autocomplete):**
  [`ulanvamos/kumru-2b-tr-autocomplete-gguf`](https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf) reposundan `kumru-2b-tr-autocomplete-Q8_0.gguf` (veya `Q5_K_M`) dosyasını `./artifacts/llm/` altına koyun.
- **Bilge-embedding-1B (Türkçe Embedding RAG):**
  `./artifacts/llm/bilge-embedding-1b-Q4_K_M.gguf` yoluna yerleştirin (`llama-server.exe` için `./artifacts/llm/llama/llama-server.exe`).

### 4. Çalıştır
```powershell
# Tam deneyim: TR Flow Yönetim Paneli + Yüzen Kapsül + Kumru (Otomatik) + Bilge Auto-RAG
.\target\release\daemon.exe --open-dashboard

# Pilde de Kumru + Bilge ile çalıştır
.\target\release\daemon.exe --semantic on --open-dashboard

# Sadece ultra hızlı (<1 ms) Tier-1 motoru
.\target\release\daemon.exe --semantic off --open-dashboard
```

### Temel CLI Bayrakları
- `--accept-key <right|ctrl-space|tab|tab-or-right>` — Kabul tuşu (varsayılan: `right` `→`)
- `--semantic <auto|on|off|gemini>` — Yapay zeka modu (varsayılan: `auto`)
- `--open-dashboard` — Açılışta TR Flow yönetim panelini açar (sonradan tray ikonuna çift tıklayarak da açılır)
- `--no-dock` — Yüzen alt kapsülü gizli başlatır
- `--no-rag` / `--no-auto-rag` — Embedding RAG'ı veya otomatik cümle yakalamayı kapatır

---

## Test ve Doğrulama
```powershell
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -p replay_eval -- --model-dir ./artifacts/model
```

## Lisans
Apache-2.0. Dağıtılan istatistiksel model paketleri yalnızca ticari kullanıma uygun lisanslı kaynaklardan (Leipzig CC-BY 4.0, Tatoeba CC-BY 2.0, Zemberek Apache-2.0, FineWeb-2 ODC-BY) türetilir.
