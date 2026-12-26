# Günlük Türkçe Test Seti — MANIFEST

- **Tarih:** 2026-12-26
- **Set sürümü:** sentetik v2
- **Seti üreten model:** `opencode/deepseek-v4.1-flash-free`
- **Konum:** `benches/replay_eval/data/gunluk/`
- **Biçim:** `replay_eval --heldout <klasör>` ile uyumlu dört dosya (`chat.txt`,
  `email_formal.txt`, `general.txt`, `tech.txt`), her satırda bir cümle.

## v1'den v2'ye geçiş

v1, değerlendirme öncesinde şu iki nedenle değiştirildi: `email_formal` içinde hiç
"siz" dili yoktu ve uzunluk dağılımı dardı (250 cümlenin 153'ü 7–8 kelimeydi).
v2 metinleri yukarıda belirtilen model tarafından üretildi; cümleler ölçüm amacıyla
sonradan değiştirilmedi.

## Kapsam

- `sentetik/`: 250 cümle — `chat.txt` 90, `email_formal.txt` 60, `general.txt` 50,
  `tech.txt` 50. 3–25 kelime; farklı uzunluk sınıfları aşağıdaki tabloda verilmiştir.
- `gercek/`: depo içindeki dört veri dosyası boştur. Ayrı, yerel gerçek altküme
  `data/gunluk-gercek/` altındadır; etiketleri yaklaşık olup metinleri git dışındadır.

## Dosyalar: satır sayısı, SHA-256 ve uzunluk dağılımı

| Dosya | Satır | SHA-256 | 3–5 kelime | 6–9 kelime | 10–14 kelime | 15+ kelime |
|---|---:|---|---:|---:|---:|---:|
| `sentetik/chat.txt` | 90 | `54950c31a9ac36a1b9ece43afaaff2b0fef6e24545497e3c7caee2db8841d50f` | 13 | 36 | 27 | 14 |
| `sentetik/email_formal.txt` | 60 | `9411a36ab1a05143e17bf2adbae6d79420256cd06a0d6b58cbec0d7e4a2e5a35` | 9 | 24 | 18 | 9 |
| `sentetik/general.txt` | 50 | `aac1daf63c3517cee1e3738ed48f864d55d46c11c79542ec99690af399156a5d` | 7 | 20 | 15 | 8 |
| `sentetik/tech.txt` | 50 | `e559744e0d545853329c5bb2544a328054dfad352d78b60a0b8ff8af87306b07` | 8 | 20 | 15 | 7 |
| `gercek/chat.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | — | — | — | — |
| `gercek/email_formal.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | — | — | — | — |
| `gercek/general.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | — | — | — | — |
| `gercek/tech.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | — | — | — | — |

`email_formal.txt` içinde "siz" dili bulunan 13, "sen" dili bulunan 12 cümle vardır.

## Sızıntı kontrolü

Betik: `tools/eval/sizinti_kontrol.py`

Komut (depo kökünden):

```powershell
python -I tools/eval/sizinti_kontrol.py --set benches/replay_eval/data/gunluk/sentetik --dev <ana-klasor>/data/dev --heldout <ana-klasor>/data/heldout
```

Kontrol: her cümle `data/dev` ve `data/heldout` altındaki bütün dosyalarla normalize edilerek
(Türkçe küçük harf, noktalama atılmış) karşılaştırıldı; ayrıca 8 kelimelik ortak dizi tarandı.
Set kendi içinde de birebir tekrar ve 8 kelimelik ortak dizi için tarandı.

Sonuç:

```text
Birebir sızıntı: 0 cümle (0 eşleşme)
8 kelimelik ortak dizi sızıntısı: 0 cümle (0 eşleşme)
Set içi birebir tekrar: 0 çift
Set içi 8 kelimelik ortak dizi: 0 çift
SONUÇ: 0
```

## Not

> Bu set DeepSeek ailesiyle üretildi. Eğitim verisi üretiminde DeepSeek ailesi kullanılmayacak.

Sentetik v2, `test(replay_eval): gunluk sentetik set v2` commit'iyle donmuştur.
