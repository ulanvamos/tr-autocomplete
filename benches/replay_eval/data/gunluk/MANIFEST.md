# Günlük Türkçe Test Seti — MANIFEST

- **Tarih:** 2026-12-26
- **Seti üreten model:** `opencode/deepseek-v4.1-flash-free`
- **Konum:** `benches/replay_eval/data/gunluk/`
- **Biçim:** `replay_eval --heldout <klasör>` ile uyumlu dört dosya (`chat.txt`,
  `email_formal.txt`, `general.txt`, `tech.txt`), her satırda bir cümle.

## Kapsam

- `sentetik/`: 250 cümle — `chat.txt` 90, `email_formal.txt` 60, `general.txt` 50,
  `tech.txt` 50. Ağırlık 1. ve 2. tekil şahısta; uzunluklar 3–25 kelime arasında
  karışık; yazım Türkçe harflerle doğru; gerçek kişi bilgisi yok.
- `gercek/`: dört veri dosyası boş bırakılmıştır. Kullanıcı kendi gerçek mesajlarını
  kişi adlarını çıkararak buraya koyacaktır (bkz. `gercek/README.md`).

## Dosyalar: satır sayısı ve SHA-256

| Dosya | Satır | SHA-256 |
|---|---:|---|
| `sentetik/chat.txt` | 90 | `fcf604b3a0283842b7d83a851c358eab5f34a3b8c4c76d59041a0050112e350a` |
| `sentetik/email_formal.txt` | 60 | `e3088e305efcddbf1edaee938f6e28466cbb750e10e755d591296fa2977fd85a` |
| `sentetik/general.txt` | 50 | `f530af00cb145599125855b865a64c6d380c8edb727ccee16d8952c76d6d97c3` |
| `sentetik/tech.txt` | 50 | `1ccb441fcd1ecf1f1e7bbd26c48ecc4f3daac96a8faf3f1363f13bb640bf15bc` |
| `gercek/chat.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `gercek/email_formal.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `gercek/general.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `gercek/tech.txt` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

## Sızıntı kontrolü

Betik: `tools/eval/sizinti_kontrol.py`

Komut (depo kökünden):

```bash
python tools/eval/sizinti_kontrol.py --set benches/replay_eval/data/gunluk/sentetik --dev <ana-klasor>/data/dev --heldout <ana-klasor>/data/heldout
```

Kontrol: her cümle `data/dev` ve `data/heldout` altındaki bütün dosyalarla (9 dosya,
9203 satır) önce birebir normalize edilmiş hâliyle (Türkçe küçük harf, noktalama atılmış),
sonra 8 kelimelik ortak dizi için karşılaştırıldı; 8 kelimeden kısa cümlelerde yalnızca
birebir karşılaştırma yapıldı. Set kendi içinde de birebir tekrar ve 8 kelimelik ortak
dizi için tarandı.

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

Bu set commit edildikten sonra donmuştur; `sentetik/` altındaki cümleler değiştirilmeyecektir.
