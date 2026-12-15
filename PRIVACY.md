# TR Flow — KVKK, Gizlilik ve Kullanım Koşulları

## 1. Gizlilik ve KVKK (6698 Sayılı Kanun) Beyanı

TR Flow (**`tr-autocomplete`**) tamamen **cihaz içi (yerel)** çalışacak şekilde tasarlanmıştır.

- **Veri Toplama Yoktur:** Uygulama geliştiricisine veya herhangi bir üçüncü taraf sunucuya tuş vuruşları, yazılan metinler, notlar, analitik veya telemetri verisi **gönderilmez**.
- **Yerel Saklama:** Kişisel yazma stiliniz yalnızca kendi bilgisayarınızda (`%LOCALAPPDATA%\TrAutocomplete\`) Windows **DPAPI** ile şifrelenerek saklanır; kişisel notlarınız ve vektör önbelleğiniz yine yalnızca kendi diskinizde tutulur.
- **Hassas Veri Koruması:** Parola alanları (`IsPassword`), IDE/terminaller, şifre yöneticileri, T.C. Kimlik No, TR IBAN, kredi kartı numaraları, API anahtarları ve tek kullanımlık doğrulama kodları (OTP) otomatik olarak engellenir ve kaydedilmez.
- **Tam Kontrol:** Gizlilik sekmesinden tüm yerel verilerinizi tek tıkla JSON olarak dışa aktarabilir veya kalıcı olarak sıfırlayabilirsiniz.

## 2. İsteğe Bağlı Ağ İstekleri

Uygulama varsayılan olarak çevrimdışı çalışır. Ağ erişimi yalnızca aşağıdaki durumlarda gerçekleşir:
1. **Model İndirme:** Kullanıcı **Modeller** veya **Hafıza & RAG** sekmesinden bir GGUF dosyası indirmeyi başlattığında Hugging Face sunucularından dosya indirilir.
2. **Katalog Güncelleme:** GitHub üzerindeki salt-okunur `catalog/models.json` dosyasından güncel model listesi çekilir (hiçbir kullanıcı verisi gönderilmez).
3. **İsteğe Bağlı Gemini Modu:** Kullanıcı kendi API anahtarını girerek **Gemini** modunu özellikle etkinleştirirse, tamamlama bağlamı doğrudan Google Gemini API'ye iletilir ve Google'ın gizlilik koşullarına tabidir.

## 3. Kullanım Koşulları ve Sorumluluk Reddi

- TR Flow açık kaynaklıdır ve **Apache-2.0** lisansı kapsamında **"olduğu gibi" (AS IS)**, herhangi bir garanti verilmeksizin sunulur.
- Otomatik tamamlama önerileri istatistiksel ve yapay zeka tabanlıdır; oluşturulan metinlerin doğruluğundan ve kullanımından kullanıcı sorumludur.
- Uygulama yasa dışı, zararlı veya üçüncü taraf haklarını ihlal eden amaçlarla kullanılamaz.

## 4. Model Lisansları ve Atıflar

- **Kumru-2B Tabanı:** Apache-2.0 (`vngrs/Kumru-2B-Base`).
- **Ulanvamos-Bilge Türev Modelleri:** **Bilge ile geliştirilmiştir / Built with Bilge** — [TÜBİTAK Bilge Topluluk Lisansı (`bilge-community-1.0`)](https://bilge.gov.tr/license). Resmi bir TÜBİTAK veya TÜBİTAK BİLGEM ürünü değildir.
