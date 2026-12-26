# Tier-1.5 Üçlü RAG Karşılaştırması (Adım 1c) — 2026-12-27

Bu rapor, 1.6.0 modelinden `closs` gömme kaybının çıkarılıp çıkarılmayacağı kararına kanıt üretmek amacıyla mevcut `EmbeddedRagStore` (30M `closs`), kapısız 30M `closs` ve nöral-olmayan `BM25 + Türkçe karakter 3/4-gram` yöntemlerini önceden dondurulmuş uydurma not/sorgu seti üzerinde karşılaştırır. Mevcut `EmbeddedRagStore::retrieve_context` üretim davranışı değiştirilmemiştir.

## 1. Dondurulmuş veri seti ve kurgu

- **Veri seti:** `benches/replay_eval/data/rag/notlar_sorgular_v1.json` (`18` uydurma not, `36` sorgu; gerçek kişi yok; commit `777c292`)
- **SHA-256 (LF):** `3f79b6e946c6d8f13f379107e5eb1da3feefac63dedfa3bcc36a0c5aef39f6c1`
- **Örtüşme doğrulaması (`OVERLAP_CHECK`):**
  - **Grup (i) Saf Paraphrase (`p01..p18`, `n=18`):** `rag.rs` sözcük/4-harf-önek örtüşmesi **`0` sızıntı** (`para_leaks=0`), ayrıca `>= 2` harf tam sözcük ve `>= 3` harf önek örtüşmesi **`0`**.
  - **Grup (ii) Ortak Sözlü (`s01..s18`, `n=18`):** Tüm sorgularda `rag_lexical_overlap > 0` (`shared_empty=0`).
- **Model:** Mevcut `30M` Q8_0 (`14L, d=384, vocab=16384`, SHA-256 `b899c1b129569a8fc5697e5cb3ef982bddb59361c6d9405df60223f166e9da90`), `threads=2`.
- **Ortam ve süreç kontrolü:** Koşu öncesi yasaklı süreç kontrolü **`CLEAN`** (`0` `cargo`/`rustc`/`replay_eval`/`TRFlow`). `P2` (`0x005`) ve `E2` (`0x300`) affinity ile ayrı ölçüldü; nöral yöntemler 5 tekrar (`180` sorgu zamanlaması), sözcüksel yöntemler 200 tekrar (`7200` sorgu zamanlaması), 4 sorguluk ısınma turu hariç.

## 2. Ana sonuç tablosu

| Yöntem | Grup (i) Paraphrase **H@1 / H@3** (`n=18`) | Grup (ii) Ortak Söz **H@1 / H@3** (`n=18`) | Toplam **H@1 / H@3** (`n=36`) | Gecikme `P2` (`P50 / P95 / ort` ms) | Gecikme `E2` (`P50 / P95 / ort` ms) |
|---|---:|---:|---:|---:|---:|
| **(a1) Mevcut `EmbeddedRagStore`** (`shared>0` + 30M `closs`, `≥0.30`) | `0/18` (`0,0%`) / `0/18` (`0,0%`) | **`18/18` (`100%`)** / `18/18` (`100%`) | `18/36` / `18/36` | `12,02 / 19,90 / 13,37` | `29,30 / 72,30 / 28,95` |
| **(a2) Mevcut `EmbeddedRagStore`** (`shared>0` + 30M `closs`, eşiksiz) | `0/18` (`0,0%`) / `0/18` (`0,0%`) | **`18/18` (`100%`)** / `18/18` (`100%`) | `18/36` / `18/36` | `11,62 / 17,16 / 10,56` | `27,41 / 90,00 / 34,15` |
| **(b1) 30M `closs` kapısız (saf kosinüs)** | **`13/18` (`72,2%`)** / **`18/18` (`100,0%`)** | **`18/18` (`100%`)** / `18/18` (`100%`) | **`31/36` (`86,1%`)** / **`36/36` (`100%`)** | `14,26 / 22,73 / 16,96` | `33,59 / 88,42 / 43,81` |
| **(b2) 30M `closs` kapısız + sözcük hibrit (`0.55c+0.45s`)** | `11/18` (`61,1%`) / `18/18` (`100,0%`) | **`18/18` (`100%`)** / `18/18` (`100%`) | `29/36` (`80,6%`) / `36/36` (`100%`) | `15,17 / 35,55 / 17,95` | `42,57 / 142,85 / 59,25` |
| **(c) `BM25 + Türkçe char 3/4-gram` (0 nöral)** | `0/18` (`0,0%`) / `1/18` (`5,6%`) | **`18/18` (`100%`)** / `18/18` (`100%`) | `18/36` / `19/36` | **`0,052 / 0,086 / 0,060`** | **`0,092 / 0,120 / 0,096`** |
| *(c1) Yalnız BM25 (tanı)* | `0/18` (`0,0%`) / `0/18` (`0,0%`) | `18/18` (`100%`) / `18/18` (`100%`) | `18/36` / `18/36` | `0,004 / 0,006 / 0,004` | `0,006 / 0,007 / 0,006` |
| *(c2) Yalnız char 3/4-gram (tanı)* | `0/18` (`0,0%`) / `1/18` (`5,6%`) | `18/18` (`100%`) / `18/18` (`100%`) | `18/36` / `19/36` | `0,046 / 0,070 / 0,048` | `0,089 / 0,120 / 0,099` |

**Dizinleme süresi (18 not):**
- 30M `embed_text`: `P2` toplam **`867,0 ms`** (`48,2 ms/not`), `E2` toplam **`1651,8 ms`** (`91,8 ms/not`).
- `BM25 + char 3/4-gram`: `P2` **`1,61 ms`**, `E2` **`1,39 ms`** (tüm 18 not).

## 3. Sorgu bazlı inceleme (Grup (i) saf paraphrase)

- **(b1) 30M `closs` kapısız:** 18/18 sorgunun tamamında doğru notu ilk 3 içine soktu (`13` kez 1., `5` kez 2. sırada). 1. sırayı kaçırdığı 5 sorguda (`p01, p03, p04, p08, p16`) doğru not hemen 2. sırada ve 1. ile farkı yalnızca `0,01–0,15` kosinüs:
  - `p03` (hedef `3`): `6(0.56), 3(0.55)`
  - `p04` (hedef `4`): `3(0.54), 4(0.50)`
  - `p08` (hedef `8`): `3(0.52), 8(0.49)`
  - `p16` (hedef `16`): `14(0.65), 16(0.61)`
  - `p01` (hedef `1`): `3(0.50), 1(0.35)`
- **(a1) Mevcut `EmbeddedRagStore`:** `shared > 0.0` kapısı nedeniyle saf paraphrase grubunda `0/18` döndürdü; dahası 3 sorguda (`p09 → 10`, `p11 → 12`, `p16 → 14`) yalnızca çeldirici notla rastlantısal kelime örtüşmesi oluştuğu için yanlış notu `>= 0.30` ile geri döndürdü.
- **(c) `BM25 + char 3/4-gram`:** Ortak sözlü tüm 18 sorguda `%100` H@1 ile `0,052 ms` (`~270×` daha hızlı) çalıştı; ancak hiç ortak kök taşımayan eşanlamlı Türkçe paraphrase'lerde (`otomobil/tamirhane ↔ araç/servis`, `çürük tedavisi/muayenehane ↔ diş hekimi/dolgu`, `manav/yeşillik/somun ↔ pazar/ıspanak/ekmek`) beklendiği üzere `0/18` H@1 (`1/18` H@3) kaldı.

## 4. Kanıta dayalı yorum ve karar seçenekleri

Bu ölçüm **İtiraz E'yi doğrudan doğruladı:**
1. **`BM25 + char 3/4-gram` tek başına `closs`'un yerini tutmuyor.** Ortak sözlü sorgularda kusursuz (`18/18`, `0,05 ms`) ama başka kelimelerle anlatılan notlarda sıfıra yakın (`0/18` H@1).
2. **Mevcut 30M'nin `closs` gömmesi şaşırtıcı derecede güçlü (`13/18` H@1, `18/18` H@3), fakat bugün `shared > 0.0` kapısının arkasında atıl kalıyor.** Kapı açıldığında ise her eşleşmeyen kelime sınırında `P2`'de `14,3 ms`, `E2`'de `33,6 ms` (P95 `88,4 ms`) ek ileri geçiş maliyeti getiriyor.
3. **1.6.0 için iki temiz yol:**
   - **Seçenek 1 (Önerilen — yeni kanıt kapısıyla):** 1.6.0 tamamlama modelini `%100` saf autocomplete tut (`closs` yok), not aramasında **`BM25 + char 3/4-gram` + küçük statik Türkçe gömme (örn. `TRFlow-Bilge-1B-RAG` / Türkçe öğretmen modelden damıtılmış `<10 MB` Model2Vec, `<0,1 ms`/sorgu)** kullan ve bu statik gömmeyi aynı donmuş `notlar_sorgular_v1.json` setinde **`b1` (`13/18` H@1, `18/18` H@3) çıtasına karşı ölç**. Çıtaya yaklaşırsa hem 0 ms'ye yakın hızla `shared > 0.0` kapısı kalkar hem tamamlama modeli kirlenmez.
   - **Seçenek 2 (Yedek):** Statik gömme saf paraphrase'de düşük kalırsa, pilotta `closs`'un sonraki kelime Top1/Top3'e etkisini ölçüp gerekirse `closs`'u tut (veya yalnızca cümlede 1 kez / duraklamada çalıştır).

## 5. Yeniden üretim komutları

```powershell
cargo clippy -p tier15-lm --all-targets -- -D warnings
cargo test -p tier15-lm
cargo build --release -p tier15-lm --bin tier15_rag_eval

.\target\release\tier15_rag_eval.exe --model "<ana-klasor>/artifacts/tier15/trflow-30m-q8_0.gguf" --dataset benches/replay_eval/data/rag/notlar_sorgular_v1.json --threads 2 --affinity 0x005 --neural-repeats 5 --lexical-repeats 200 --per-query
.\target\release\tier15_rag_eval.exe --model "<ana-klasor>/artifacts/tier15/trflow-30m-q8_0.gguf" --dataset benches/replay_eval/data/rag/notlar_sorgular_v1.json --threads 2 --affinity 0x300 --neural-repeats 5 --lexical-repeats 200
```
