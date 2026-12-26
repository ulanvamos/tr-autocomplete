# Tier 1.5 Kelime Hafızası — Tasarım ve Eşik Notu

Bu not, [memory.rs](../crates/tier15-lm/src/memory.rs) (`query_next_word`, `query_prefix`) ve [model.rs](../crates/tier15-lm/src/model.rs) (`pieces_with_memory`) içindeki eşiklerin ne işe yaradığını ve hangi veriler üzerinde seçildiğini denetim için özetler.

## Mimari Özeti

- **Yalnızca sözlüksel (kNN yok):** 160 cümlelik 4-persona sentetik testte (`benches/replay_eval/data/personal_eval_large.txt`, 1.042 sonraki kelime) 384-boyutlu kNN vektörleri `lexical` üzerine yalnızca `+1/1042` LLM Top1 (`+0/1042` Blend Top1) koyabildi; buna karşılık bellek, dosya boyutu ve sorgu gecikmesi ekliyordu. Bu nedenle kNN tamamen çıkarıldı.
- **İki katmanlı yaşam döngüsü:**
  - *Oturum içi RAM katmanı:* Yazım hatalarının önerilmemesi için en az 4 tekrar ve dar önek koşullarıyla yalnızca aktif oturumda çalışır; diske düz metin yazılmaz.
  - *Kalıcı katman:* En az 3 farklı oturumda görülen (veya kullanıcının elle eklediği) kelimeler DPAPI ile şifreli `tier15_word_memory.dat` dosyasına yazılır. Kalıcılaşmamış kelimelerin oturum takibi yalnızca şifreli blob içindeki tuzlu 128-bit SHA-256 hash'leriyle yapılır. Kalıcı kelimelerin `prev_words` listesi kaydedilirken yalnızca kendisi de kalıcı olan önceki kelimeler korunur.
- **Önce onay:** İlk açılıştaki onay verilmeden hiçbir sözcük sıraya girmez, sayılmaz ve reddedilmiş sayılmaz; onaydan önce yazılanlar sonradan da öğrenilmez.
- **Öğrenme boşluğu bekler:** Tuşlar kelimeyi her işarette böldüğü için `ayse@ornek.com` ya da `Zumrut#2026` parça parça zararsız görünür. Bu yüzden iki boşluk arasındaki bütün parça tek seferde süzülür ([learnable.rs](../crates/style-profile/src/learnable.rs)); reddedilirse hiçbir parçası kelime, önceki kelime, ikili, üçlü ya da hash olarak girmez. Kabul edilen öneriler de aynı kapıdan geçer.
- **Biten sözcük bir tuş bekler:** Sözcükler boşlukla biter, bir sonraki tuşla öğrenilir. O tuş aynı alanda `⌫` ya da `Ctrl+⌫` ise hiçbir depoya girmez, oturum sayılmaz; hafif motorun oturum belleği de geri alınır. Tıklama, pencere değişimi ve duraklatma (kapanış dahil) sözcüğü öğretir.
- **Bozuk ya da kilitli dosya:** Üzerine yazılmaz. Ekleme ve unutma hata döndürür, sayfa sıfırlamayı önerir ([word_memory.rs](../crates/daemon/src/word_memory.rs)).
- **Kabul reddi azaltır:** Her kabul bir reddi siler; sık reddedilen kelime yeniden önerilebilir.

## Eşik Tablosu ve Seçim Verileri

Tüm eşikler yalnızca `data/dev` (boş başlangıç ve 1.351 kalıcı kelimelik yapay dolu hafıza bölünmesi `ev/`) ile ayrı `benches/replay_eval/data/personal_tune.txt` üzerinde seçildi; `data/heldout` ve `personal_eval_large.txt` ayar seçimi için kullanılmadı.

### 1. `pieces_with_memory` (`crates/tier15-lm/src/model.rs`) — Kelime ortası kapısı

| Koşul / Eşik | Görevi | Seçim verisi ve etkisi |
|---|---|---|
| `self.has_word_start(&cand.lower)` (elle eklenmemişse atla) | 30M modelin 16K BPE sözlüğünde zaten tek token olarak bildiği kelimelere kelime ortasında dışarıdan kütle eklenmesini önler. | `ev/` dolu hafıza (`1.351` kalıcı kelime): bu kapı olmadan dolu hafızada `Acc` `24.4% -> 20.9%` (`-3.5` puan) düşüyordu. |
| `base_had_pieces` (`!fitting.pieces.is_empty()`) | Yazılan önek için 30M modelin zaten eşleşen sözlük parçaları varsa (`çalış...`, `bekle...` gibi) kalıcı OOV hafızası devreye girmez. | `ev/` dolu hafıza: çoklu-token Türkçe çekimli kelimelerin normal köklerle çakışmasını keser. |
| `long_stem_mass >= 0.0005` | Yazılan önekin `>=4` harfli gerçek bir öneki 30M modelin `word_index`'inde `>= 0.0005` olasılık taşıyorsa (örn. `güncelledim` yazılırken `▁güncel` kökü), bilinen Türkçe kökün çekimi sayılır ve hafıza müdahale etmez. | `ev/` dolu hafıza + `personal_tune.txt`: `23.6% -> 24.0%` iyileşme sağlarken `PoyrazAPI` / `Nihan` / `VadiDB` gibi gerçek özel isimleri geçirir. |
| `fitting.shorter >= 0.01` | 2–3 harfli kısa bir sözlük kökü bağlamda güçlü olasılık (`>= 0.01`) taşıyorsa hafıza araya girmez. | `ev/` dolu hafıza ablasyonu: kaldırıldığında `Held-Out Chat` `MidW` `29.6% -> 29.7%` ve genel `Acc` `24.1% -> 24.0%` (`-0.1` puan) oynadığı için korundu. |
| Önsel düzeltme (`0.045` kalıcı, `0.075` oturum içi) | `fitting.all` sıfırken eklenen OOV adayın son olasılığını (`prob / all`) `BUILTIN_RULES.min_prefix_prob (0.28)` etrafında kalibre eder; tekil gürültüyü frenler. | `data/dev` (boş başlangıç `Acc 25.2%`) + `ev/` (`Acc 24.1%`). |

### 2. `query_prefix` (`crates/tier15-lm/src/memory.rs`) — Önek aday filtresi

| Koşul / Eşik | Görevi | Seçim verisi ve etkisi |
|---|---|---|
| `typed_chars < 2` | Tek harfte kişisel önek tamamlaması açılmaz. | `data/dev` ve genel UX kuralı. |
| Kalıcı ve elle eklenmemiş: `typed_chars >= 3 && coverage >= 0.45` | Kısa 3 harfli öneklerin 12+ harfli çekimli kelimeleri bağlamsız tetiklemesini önler (`Kaan`/`Nihan`/`VadiDB` 3 harfte, `PoyrazAPI`/`YelkenUI` 4–5 harfte açılır). | `ev/` dolu hafıza (`Acc` kaybını `<= 0.3` puanda tutar) + `personal_tune.txt`. |
| Oturum içi (kalıcı değil): `count >= 4 && typed_chars >= 4 && coverage >= 0.50` | Yazım hatası koruması: tek veya 2–3 kez yanlış yazılmış kelime önerilmez; aynı oturumda en az 4 kez yazılan ve yarısı girilen özel kelime önerilir. | `data/dev` boş başlangıç (`Acc 25.2%`, `0.0` puan kayıp). |
| `prev_is_informative && lex_hits >= 2` (`ctx_mul`) | Önceki kelime `is_common_word` (bağlaç/edat) değilse ve bu ikili en az 2 kez görüldüyse aday kütlesini logaritmik güçlendirir (`0.6 * ln(1 + hits)`). | `ev/` + `personal_tune.txt`. |
| `base_mass` (`0.045` elle ekli, `0.028` kalıcı, `0.018` oturum) ve `prob.min(0.45)` | Elle eklenen, kalıcı ve oturum içi kelimeler arasında öncelik sırası kurar ve tavanı sınırlar. | `personal_tune.txt` + `data/dev`. |

### 3. `query_next_word` (`crates/tier15-lm/src/memory.rs`) — Kelime sınırında ikili (bigram) harmanlama

| Koşul / Eşik | Görevi | Seçim verisi ve etkisi |
|---|---|---|
| `followers` dizini yalnızca kalıcı/elle ekli ve `hits >= 2` | Dolu hafızada tekil tesadüfi ikililerin alakasız cümlelerde ateşlenmesini önler ve sorguyu `O(k)` yapar (2.000 kelimede `P50 0.005 ms`). | `ev/` dolu hafıza (`LLM Top1 9.0% -> 9.3%`, `Blend Top1 8.7% -> 8.9%`). |
| `MIN_BIGRAM_SCORE = 0.62`, `SOFTMAX_TEMPERATURE = 0.08`, `max_lambda_promoted = 0.36` | İkili tekrar sayısı arttıkça `(1 - lambda) * LM + lambda * memory` harmanlama ağırlığını kademeli artırır (`ev = count / (count + 1.5)`). | `ev/` + `personal_tune.txt`. |
| Yoğunlaşma kapısı `conc = ((top.prob - 0.25) / 0.45).clamp(0, 1)` | Aynı önceki kelimeden sonra çok sayıda farklı kelime geliyorsa (düşük `top.prob`), `lambda`'yı sıfıra yaklaştırarak belirsiz ikilileri bastırır. | `ev/` dolu hafıza (`Top1NW` düşüşünü engeller). |

### Kaldırılan Gereksiz / Ölü Eşikler

- `base_all >= 0.002` (`pieces_with_memory`): `base_had_pieces` yanlışken `fitting.all` her zaman `0.0` olduğundan matematiksel olarak gereksizdi; silindi.
- `has_prev_ctx` (`query_prefix` içinde `lex_hits >= 3` ile `typed_chars < 3` / `coverage < 0.45` atlatma): `ev/` ve `personal_tune.txt` ablasyonunda hiçbir metriği değiştirmedi; silindi.
- `lex_hits == 1 && pinned -> 0.60` (`query_next_word`): `MIN_BIGRAM_SCORE = 0.62` altında kaldığı için hiç tetiklenmiyordu; örnek cümle girişi de kNN kalkınca işlevsiz kaldığı için arayüzle birlikte temizlendi.
