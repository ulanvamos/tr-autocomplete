# Donmuş 3'lü RAG Değerlendirme Seti (Adım 1c)

Bu klasör, Tier-1.5 gömülü not aramasında (`closs` kaldırma kararı öncesi) üç yöntemi yan yana ölçmek için hazırlanmış ve **ölçümden önce dondurulmuş** uydurma Türkçe not ve sorgu setini içerir.

## Dosya ve SHA-256

| Dosya | Not | Grup (i) Paraphrase | Grup (ii) Ortak Söz | SHA-256 |
|---|---:|---:|---:|---|
| `notlar_sorgular_v1.json` | 18 | 18 | 18 | `3f79b6e946c6d8f13f379107e5eb1da3feefac63dedfa3bcc36a0c5aef39f6c1` |

## Tasarım ve doğrulama kuralları

- **Gerçek kişi / PII yok:** 18 notun tamamı uydurma isimler (`Kıvılcım A.Ş.`, `Mert Kaya`, `Selim Bey`, `Defne`, `KuzeyDB`) ve gündelik kişisel not şablonlarıyla sıfırdan yazıldı.
- **Konu dağılımı (çeldirici çiftli 9 alan):** toplantı/sunum (`1, 2`), ofis/kargo (`3, 4`), seyahat/araç (`5, 6`), sağlık/spor (`7, 8`), finans/fatura (`9, 10`), yazılım/sürüm (`11, 12`), ev/alışveriş (`13, 14`), yemek/kahve (`15, 16`), eğitim/kitap (`17, 18`).
- **Grup (i) (`paraphrase`, `p01..p18`):** Hedef notun başlık+gövdesiyle `rag.rs` (`tokenize_turkish` + `!is_common_word` + `4` karakter önek) açısından **`0` örtüşme**, ek olarak `>= 2` harf tam sözcük ve `>= 3` harf önek açısından **`0` örtüşme** programatik olarak doğrulandı (`HARD_LEAKS = 0`, `STRICT_3CHAR = []`).
- **Grup (ii) (`shared`, `s01..s18`):** Hedef notla gerçekçi ortak sözcükler paylaşan günlük yazma önekleri; her birinde `rag.rs` sözcük örtüşmesi `> 0` doğrulandı.
- **Dondurma kuralı:** Bu dosya yöntem kodu yazılmadan ve tek bir ölçüm alınmadan önce dondurulup commit'lendi; ölçüm sonrası değiştirilmez.
