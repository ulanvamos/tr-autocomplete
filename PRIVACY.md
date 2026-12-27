# TR Flow — KVKK, Gizlilik ve Kullanım Koşulları

## 1. Gizlilik ve KVKK (6698 Sayılı Kanun) Beyanı

TR Flow (**`tr-autocomplete`**) tamamen **cihaz içi (yerel)** çalışacak şekilde tasarlanmıştır.

- **Veri Toplama Yoktur:** Uygulama geliştiricisine veya herhangi bir üçüncü taraf sunucuya tuş vuruşları, yazılan metinler, notlar, analitik veya telemetri verisi **gönderilmez**.
- **Yerel Saklama:** Yazma stiliniz, öğrenilen kelimeleriniz, kişisel notlarınız, metin kısayollarınız, otomatik yakalanan cümleleriniz (en fazla 500), bunların vektörleri ve varsa yapay zekâ servisi API anahtarlarınız yalnızca kendi bilgisayarınızda (`%LOCALAPPDATA%\TrAutocomplete\`) Windows **DPAPI** ile şifrelenerek saklanır. Kullanım istatistikleri yalnızca günlük sayılardan oluşur, metin içermez. İlk açılıştaki onay verilene kadar yazdıklarınız kaydedilmez. Onaydan sonra otomatik cümle yakalama açıktır ve **Hafıza** sekmesinden kapatılabilir.
- **Hassas Veri Koruması:** Parola alanlarında (`IsPassword`), IDE/terminallerde ve şifre yöneticilerinde yazılanlar kaydedilmez. Diğer alanlarda T.C. Kimlik No, TR IBAN, kredi kartı numarası, API anahtarı, tek kullanımlık doğrulama kodu (OTP) ve parola gibi görünen yazılar otomatik bir süzgeçle ayıklanır. Süzgeç her parolayı tanıyamaz: yanında "şifre" ya da "parola" yazsa bile yalnızca harften oluşan ya da tireli parolalar hatırlanabilir. Yanında bu sözcükler yazmayan parolalar ve kısa kodlar da hatırlanabilir.
- **Tam Kontrol:** Gizlilik sekmesinden tüm kişisel verilerinizi tek tıkla JSON olarak dışa aktarabilir veya kalıcı olarak silebilirsiniz. Dışa aktarılan dosya şifresizdir; API anahtarları dosyaya eklenmez.

## 2. İsteğe Bağlı Ağ İstekleri

Tamamlama varsayılan olarak çevrimdışı çalışır. Ağ erişimi yalnızca aşağıdaki durumlarda gerçekleşir:
1. **Model İndirme:** Kullanıcı **Modeller** sekmesinden bir GGUF dosyası indirmeyi başlattığında Hugging Face sunucularından dosya indirilir.
2. **Yerel AI Motoru:** Bir model kurulduğunda motor (`llama-server`) henüz yoksa, llama.cpp projesinin resmî GitHub sürümünden indirilir ve SHA-256 ile doğrulanır.
3. **Katalog ve Sürüm Kontrolü:** Açılışta GitHub üzerinden güncel model listesi ve en son TR Flow sürüm numarası okunur (hiçbir kullanıcı verisi gönderilmez).
4. **Uygulama Güncellemesi:** Kullanıcı güncellemeyi başlattığında yeni sürüm bu projenin GitHub sürüm sayfasından indirilir ve SHA-256 ile doğrulanır.
5. **İsteğe Bağlı Yapay Zekâ Servisi:** Kullanıcı kendi API anahtarını girip bir servisi (Gemini, OpenAI, Claude, OpenRouter, Groq, Mistral, DeepSeek, Grok veya kendi yazdığı OpenAI uyumlu bir adres) özellikle seçerse, tamamlama bağlamı doğrudan o servise iletilir ve o servisin gizlilik koşullarına tabidir. Şifresiz (`http://`) adres yalnızca bu bilgisayardaki sunucular için kabul edilir.

## 3. Kullanım Koşulları ve Sorumluluk Reddi

- TR Flow'un kaynak kodu herkese açıktır ve **PolyForm Noncommercial 1.0.0** (ticari olmayan kullanım) lisansı kapsamında **"olduğu gibi" (AS IS)**, herhangi bir garanti verilmeksizin sunulur.
- Otomatik tamamlama önerileri istatistiksel ve yapay zeka tabanlıdır; oluşturulan metinlerin doğruluğundan ve kullanımından kullanıcı sorumludur.
- Uygulama yasa dışı, zararlı veya üçüncü taraf haklarını ihlal eden amaçlarla kullanılamaz.

## 4. Model Lisansları ve Atıflar

- **Kumru-2B Tabanı:** Apache-2.0 (`vngrs/Kumru-2B-Base`).
- **TRFlow-Bilge Türev Modelleri:** **Bilge ile geliştirilmiştir / Built with Bilge** — [TÜBİTAK Bilge Topluluk Lisansı (`bilge-community-1.0`)](https://bilge.gov.tr/license). Resmi bir TÜBİTAK veya TÜBİTAK BİLGEM ürünü değildir.
