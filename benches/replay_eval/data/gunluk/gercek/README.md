# Gerçek günlük yazışmalar

Bu klasördeki dört dosya (`chat.txt`, `email_formal.txt`, `general.txt`, `tech.txt`) boş bırakılmıştır.
Kendi gerçek mesajlarını bu dosyalara, her satırda bir cümle olacak şekilde ekleyebilirsin:

- `chat.txt`: sohbet / mesajlaşma uygulamalarındaki yazışmalar
- `email_formal.txt`: iş e-postaları
- `general.txt`: Word ya da ofis belgeleri (rapor, tutanak, duyuru)
- `tech.txt`: Türkçe-İngilizce karışık yazılımcı yazışmaları

Kurallar:

- Her satırda yalnızca bir cümle olsun; boş satırlar ve `#` ile başlayan satırlar yok sayılır.
- Kişi adlarını, soyadlarını, telefon numaralarını, e-posta adreslerini, adresleri ve kimlik
  numaralarını çıkar. Gerekirse yalnızca yaygın bir ön ad kullan.
- Dosyaları UTF-8 olarak kaydet.

Bu klasördeki dosyalar `replay_eval --heldout benches/replay_eval/data/gunluk/gercek` ile
değerlendirilebilir; dört dosyanın da en az bir cümle içermesi gerekir.
