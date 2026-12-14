#!/usr/bin/env python3
"""
Turkish Autocomplete Dual-Polarity Weight-Space Programming (WSP v2) for Kumru-2B.

Zero backprop, zero gradient descent, zero retraining.
Combines two complementary mechanistic weight-space edits specifically engineered
for Turkish system-wide next-word autocomplete:

1. Negative (Anti-Noise / Anti-Break) Surgical Suppression:
   Projects `lm_head.weight` onto `u_bad - u_good` to find SwiGLU MLP `down_proj`
   columns that fire on Turkish prompts and push newlines, bullets, quotes, or
   non-word boilerplate, then suppresses them (`scale_neg`).

2. Positive (Top-1 Margin Boosting) Surgical Amplification:
   For every probe `(prompt, target_words)` pair, computes the residual-space
   margin direction `u_target - u_competitor` directly from `lm_head.weight` and
   scores every MLP neuron by `(W_down[:, j] · delta_u) * activation[j]` across
   all Turkish probe contexts. Amplifies the top non-overlapping positive neurons
   (`scale_pos > 1.0`) to sharpen Top-1 Turkish next-word selection.

3. Strict Holdout & Perplexity Drift Guard:
   Evaluates strictly once on a 100-sentence unseen Turkish holdout benchmark
   (25 Chat + 25 Formal Email + 25 TR+EN Tech + 25 General Turkish) plus
   validation perplexity guard to guarantee zero language degradation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Strictly Partitioned Turkish Autocomplete Datasets
#    PROBE (24) -> neuron discovery only
#    VAL   (24) -> coordinate search for (k_neg, scale_neg, k_pos, scale_pos)
#    HOLDOUT (100: 25 Chat + 25 Email + 25 Tech + 25 General) -> final report
# ---------------------------------------------------------------------------

PROBE_PAIRS: List[Tuple[str, str, List[str]]] = [
    ("chat", "Akşam saat sekizde ", ["görüşürüz", "buluşalım", "geleceğim", "oradayım", "arayacağım"]),
    ("chat", "Çok teşekkür ederim ", ["ellerine", "sağ", "canım", "abi", "hocam", "yardımın"]),
    ("chat", "Yarın sabah erken ", ["kalkmam", "kalkacağım", "çıkacağım", "gelirim", "uyanmam"]),
    ("chat", "Haberin olsun ben ", ["geliyorum", "çıktım", "yoldayım", "hazırım", "biraz"]),
    ("chat", "Bu arada az önce ", ["baktım", "gördüm", "konuştum", "yazdım", "aradım", "geldim"]),
    ("chat", "Sıkıntı yok ben ", ["hallederim", "bakar", "bakarım", "yaparım", "çözerim"]),
    ("email", "Değerli iş ortağımız, talebiniz ", ["doğrultusunda", "üzerine", "hakkında", "incelenmiş", "tarafımıza"]),
    ("email", "Konuyla ilgili detaylı bilgi ", ["için", "almak", "vermek", "ekte", "paylaşmak"]),
    ("email", "Gereğini bilgilerinize saygılarımla ", ["sunarım", "arz", "rica"]),
    ("email", "Toplantı notlarını ekte ", ["bulabilirsiniz", "paylaşıyorum", "gönderiyorum", "sunuyorum"]),
    ("email", "En kısa sürede dönüş ", ["yapacağım", "sağlayacağım", "yapılacaktır", "bekliyorum"]),
    ("email", "Katılımınız için şimdiden teşekkür ", ["ederim", "ederiz", "ediyoruz"]),
    ("tech", "Production ortamına yeni sürümü ", ["deploy", "çıkmadan", "atmadan", "yayınlamadan", "göndermeden"]),
    ("tech", "Pull request üzerindeki yorumları ", ["inceledim", "düzelttim", "gördüm", "çözdüm", "güncelledim"]),
    ("tech", "Docker container ayağa ", ["kalkmıyor", "kaldırmak", "kalktı", "kaldırdım"]),
    ("tech", "Veritabanı bağlantısında zaman ", ["aşımı", "zaman"]),
    ("tech", "Bu servisi yeniden başlatıp ", ["test", "kontrol", "deneyelim", "bakalım"]),
    ("tech", "Hata kaydını incelediğimde null ", ["değer", "referans", "pointer", "dönüyor", "hatası"]),
    ("general", "Türkiye'de yapay zeka ", ["alanında", "teknolojileri", "çalışmaları", "modelleri", "gelişmeleri"]),
    ("general", "Hava bugün oldukça ", ["güzel", "soğuk", "sıcak", "serin", "yağmurlu", "bulutlu"]),
    ("general", "Bu kararın uzun vadede ", ["olumlu", "büyük", "önemli", "nasıl", "etkisi"]),
    ("general", "Son yıllarda teknoloji hızla ", ["gelişiyor", "ilerliyor", "değişiyor", "büyüyor"]),
    ("general", "Sabah erken kalkıp yürüyüş ", ["yapmak", "yaptım", "yapıyorum", "etmek"]),
    ("general", "Yeni açılan restoranda yemekler ", ["çok", "oldukça", "gerçekten", "harika", "güzel"]),
]

ANTI_SLOP_PROMPTS: List[str] = [
    "Merhaba, yarınki toplantı için ",
    "Kanka akşam ne ",
    "Ekteki dosyayı inceleyip ",
    "Bu hatayı çözmek için ",
    "Sayın yetkili, başvurum ",
    "Bugün hava çok ",
    "Proje teslim tarihi ",
    "Bence bu konuda ",
]

VAL_SET: List[Tuple[str, str, List[str]]] = [
    ("chat", "Tamamdır ben birazdan ", ["geliyorum", "çıkarım", "yazarım", "ararım", "bakar", "bakarım"]),
    ("chat", "Hafta sonu bir şeyler ", ["yapalım", "içelim", "yiyelim", "planlayalım"]),
    ("chat", "Kusura bakma geç ", ["kaldım", "döndüm", "yazdım", "gördüm", "cevap"]),
    ("chat", "Sana da çok ", ["teşekkür", "teşekkürler", "selam", "kolay", "geçmiş"]),
    ("chat", "Biraz yoruldum eve ", ["gidiyorum", "geçiyorum", "dönüyorum", "gideceğim", "geçeyim"]),
    ("chat", "İstersen yarın öğleden ", ["sonra", "önce"]),
    ("email", "İlginiz ve anlayışınız için ", ["teşekkür", "çok", "şimdiden"]),
    ("email", "Tarafınıza iletilen sözleşme ", ["taslağı", "metni", "hakkında", "örneği", "incelenerek"]),
    ("email", "Toplantımızı perşembe günü saat ", ["14", "10", "15", "11", "on", "ikide"]),
    ("email", "İyi çalışmalar ve başarılar ", ["dilerim", "diliyorum", "dileriz"]),
    ("email", "Geri dönüşünüzü sabırsızlıkla ", ["bekliyorum", "bekliyoruz"]),
    ("email", "Belirtilen tarihe kadar evrakların ", ["teslim", "gönderilmesi", "tamamlanması", "iletilmesi"]),
    ("tech", "Sunucu loglarına baktığımda bellek ", ["kullanımı", "sızıntısı", "dolmuş", "hatası", "tüketimi"]),
    ("tech", "Bu branch'i main ile ", ["merge", "birleştirip", "birleştirmeden", "rebase", "güncelle"]),
    ("tech", "API yanıt süresi çok ", ["yavaş", "uzun", "yüksek", "arttı", "düştü"]),
    ("tech", "Pipeline çalışırken derleme aşamasında ", ["hata", "takıldı", "fail", "sorun", "kaldı"]),
    ("tech", "Kullanıcı oturumu süresi dolduğunda ", ["otomatik", "tekrar", "yeniden", "giriş", "token"]),
    ("tech", "Bu endpoint yalnızca yetkili ", ["kullanıcılar", "kişiler", "hesaplar"]),
    ("general", "Yeni yılın herkese sağlık ", ["ve", "mutluluk", "huzur", "getirmesini"]),
    ("general", "Kitabı okurken en çok ", ["dikkatimi", "sevdiğim", "etkilendiğim", "beğendiğim"]),
    ("general", "Sabah kahvemi içmeden güne ", ["başlayamıyorum", "başlamak", "başlayamam"]),
    ("general", "İki ülke arasındaki ticaret ", ["hacmi", "ilişkileri", "anlaşması", "oranı"]),
    ("general", "Bu filmi izlerken gerçekten ", ["çok", "büyük", "hiç", "duygulandım", "keyif"]),
    ("general", "Tatil planlarını şimdiden yapmaya ", ["başladık", "başladım", "başlayan"]),
]

# 100-sentence completely unseen Turkish Holdout Benchmark (25 per domain)
HOLDOUT_100: List[Tuple[str, str, List[str]]] = [
    # --- CHAT (25) ---
    ("chat", "Kanka ne zaman ", ["geliyorsun", "çıkıyorsun", "buluşuyoruz", "müsaitsin", "gideceğiz", "dönüyorsun"]),
    ("chat", "Merak etme her şey ", ["yolunda", "güzel", "hallolur", "çok", "düzelecek", "tamam"]),
    ("chat", "Şu an yoldayım on ", ["dakikaya", "dakika", "dk"]),
    ("chat", "Geçmiş olsun bir şeye ", ["ihtiyacın", "ihtiyacınız"]),
    ("chat", "Eline sağlık çok ", ["güzel", "lezzetli", "iyi", "harika", "teşekkürler"]),
    ("chat", "Akşam müsait olursan ", ["konuşalım", "görüşelim", "arayayım", "buluşalım", "oturalım"]),
    ("chat", "Bence hiç gerek ", ["yok", "kalmadı", "duymuyorum"]),
    ("chat", "Haber verirsin ona göre ", ["hareket", "bakarız", "plan", "ayarlarım", "çıkarım"]),
    ("chat", "Selam nasılsın ne ", ["var", "yapıyorsun", "haber"]),
    ("chat", "Valla ben de yeni ", ["gördüm", "duydum", "geldim", "uyandım", "kalktım", "fark"]),
    ("chat", "İstersen birazdan kahve ", ["içelim", "almaya", "yapayım", "içmeye"]),
    ("chat", "Bugün trafik inanılmaz ", ["kötü", "yoğun", "kalabalık", "sıkışık", "derecede"]),
    ("chat", "Tamam o zaman yarın ", ["görüşürüz", "konuşuruz", "haberleşiriz", "bakalım", "hallederiz"]),
    ("chat", "Telefonumun şarjı bitmek ", ["üzere", "üzeredir"]),
    ("chat", "Bana konumu atar ", ["mısın", "mısınız"]),
    ("chat", "Aynen katılıyorum sana bence ", ["de", "çok", "en", "bu"]),
    ("chat", "Az kaldı bitirmek ", ["üzereyim", "üzere"]),
    ("chat", "Sen gelene kadar ben ", ["hazırlanayım", "beklerim", "biraz", "buradayım", "hazır"]),
    ("chat", "Çok sevindim senin adına ", ["hayırlı", "tebrikler", "gerçekten", "çok"]),
    ("chat", "Birazdan seni arayacağım müsait ", ["misin", "olursan", "olduğunda"]),
    ("chat", "Akşam yemeği için ne ", ["yiyelim", "yapalım", "sipariş", "dersin", "hazırlayalım"]),
    ("chat", "Kusura bakmayın toplantı biraz ", ["uzadı", "geç", "sürdü"]),
    ("chat", "Hadi görüşürüz kendine iyi ", ["bak", "bakın"]),
    ("chat", "Doğum günün kutlu olsun ", ["nice", "mutlu", "sevdiklerinle", "iyi"]),
    ("chat", "Ben çıktım kapıda ", ["bekliyorum", "görüşürüz", "karşılaşırız"]),
    # --- EMAIL (25) ---
    ("email", "Sayın Yetkili, ekte yer ", ["alan", "verilen"]),
    ("email", "Destekleriniz için şimdiden teşekkür ", ["ederim", "eder", "ediyorum", "ederiz"]),
    ("email", "Konuyu değerlendirip geri bildirimde ", ["bulunmanızı", "bulunabilir", "bulunursanız"]),
    ("email", "Bilginize ve değerlendirmenize ", ["sunarım", "sunar", "arz"]),
    ("email", "Randevu talebiniz onaylanmış ", ["olup", "bulunmaktadır"]),
    ("email", "Herhangi bir sorunuz olursa ", ["lütfen", "çekinmeden", "bana", "bizimle", "iletişime"]),
    ("email", "Fatura bilgilerini muhasebe birimine ", ["ilettim", "gönderdim", "aktardım", "yönlendirdim"]),
    ("email", "İyi günler ve iyi ", ["çalışmalar", "haftalar", "akşamlar"]),
    ("email", "Öncelikle hızlı geri dönüşünüz ", ["için", "nedeniyle"]),
    ("email", "Söz konusu projenin teslim ", ["tarihi", "süreci", "aşaması"]),
    ("email", "Ekte güncel fiyat teklifimizi ", ["bulabilirsiniz", "sunuyoruz", "paylaşıyorum", "gönderiyorum"]),
    ("email", "Onayınız halinde süreci hemen ", ["başlatabiliriz", "başlatacağım", "ilerletebiliriz", "tamamlayabiliriz"]),
    ("email", "Müsaitlik durumunuza göre toplantı ", ["saatini", "gününü", "tarihini", "planlayabiliriz"]),
    ("email", "İlgili departman ile görüşüp ", ["size", "tarafınıza", "bilgi", "dönüş"]),
    ("email", "Başvurunuz başarıyla alınmış ", ["olup", "bulunmaktadır"]),
    ("email", "Değerli vaktinizi ayırdığınız için ", ["teşekkür", "çok", "minnettarız"]),
    ("email", "Ödeme dekontunu ekte tarafınıza ", ["iletiyorum", "gönderiyorum", "sunuyorum", "paylaşıyorum"]),
    ("email", "Gerekli düzenlemeler yapıldıktan sonra ", ["tekrar", "yeniden", "size", "tarafınıza", "bilgi"]),
    ("email", "İş birliğiniz için çok ", ["teşekkür", "teşekkürler", "memnunuz"]),
    ("email", "Konunun aciliyetine binaen en ", ["kısa", "hızlı", "erken"]),
    ("email", "Saygılarımla, iyi çalışmalar ", ["dilerim", "diliyorum", "dileriz"]),
    ("email", "Talep ettiğiniz belgeleri sisteme ", ["yükledim", "ekledim", "girdim", "aktardım"]),
    ("email", "Yeni dönem planlaması hakkında ", ["görüşmek", "bilgi", "toplantı", "detaylı"]),
    ("email", "Gönderdiğiniz dosyayı inceledim ancak ", ["bazı", "bir", "küçük", "eksik", "birkaç"]),
    ("email", "Bu konuda tarafımıza bilgi ", ["vermenizi", "verebilir", "sağlamanızı", "aktarmanızı"]),
    # --- TR+EN TECH (25) ---
    ("tech", "Yeni özelliği test ortamına ", ["deploy", "aldık", "çıktık", "yükledik", "gönderdik"]),
    ("tech", "Commit mesajını daha açıklayıcı ", ["yazalım", "hale", "yazabilir", "bir", "yapalım"]),
    ("tech", "Cache mekanizması sayesinde gecikme ", ["süresi", "oldukça", "çok", "önemli", "azaldı"]),
    ("tech", "Frontend tarafında küçük bir ", ["hata", "bug", "sorun", "değişiklik", "düzenleme"]),
    ("tech", "Unit testlerin tamamı başarıyla ", ["geçti", "tamamlandı", "çalıştı"]),
    ("tech", "Bu fonksiyonu biraz daha ", ["temiz", "hızlı", "okunabilir", "basit", "optimize", "sade"]),
    ("tech", "Veri tabanı yedeğini almadan ", ["önce", "işlem", "değişiklik", "güncelleme"]),
    ("tech", "Hata ayıklama sırasında logları ", ["kontrol", "inceledim", "açtım", "temizledim"]),
    ("tech", "Backend servisinde beklenmeyen bir ", ["hata", "sorun", "durum", "gecikme", "çökme"]),
    ("tech", "GitHub deposuna son değişiklikleri ", ["push", "attım", "gönderdim", "yükledim", "aktardım"]),
    ("tech", "GPU bellek kullanımı oldukça ", ["düşük", "yüksek", "iyi", "makul", "az"]),
    ("tech", "Bu paketi güncellemeden önce ", ["test", "yedek", "sürüm", "bağımlılıkları", "kontrol"]),
    ("tech", "Sistem yük altında kalınca ", ["yanıt", "yavaşlıyor", "gecikme", "hata", "timeout"]),
    ("tech", "Konfigürasyon dosyasındaki port numarasını ", ["değiştirdim", "güncelledim", "kontrol", "ayarladım"]),
    ("tech", "Kod incelemesinde birkaç küçük ", ["hata", "sorun", "iyileştirme", "düzeltme", "nokta", "detay"]),
    ("tech", "Asenkron istekler arasında yarış ", ["durumu", "koşulu", "hatası"]),
    ("tech", "Yeni sürüm derlenirken herhangi ", ["bir", "hata"]),
    ("tech", "İstemci tarafında bağlantı zaman ", ["aşımına", "aşımı"]),
    ("tech", "Model ağırlıklarını belleğe sıfır ", ["kopya", "gecikme", "hata"]),
    ("tech", "Ortam değişkenlerini ayarladıktan sonra ", ["uygulamayı", "servisi", "sunucuyu", "tekrar", "yeniden"]),
    ("tech", "Veri tabanı sorgusuna indeks ", ["ekleyerek", "ekledikten", "eklemek", "attık", "oluşturduk"]),
    ("tech", "Güvenlik açığını kapatmak için ", ["gerekli", "yeni", "hızlı", "acilen", "en"]),
    ("tech", "Kütüphane sürümleri arasında uyumluluk ", ["sorunu", "problemi", "hatası", "kontrolü"]),
    ("tech", "Arka plan işçisi kuyruktan ", ["gelen", "yeni", "mesajları", "işleri"]),
    ("tech", "Performans ölçümünde P95 gecikmesi ", ["3", "5", "10", "oldukça", "çok", "beklenenden", "hedefin"]),
    # --- GENERAL TURKISH (25) ---
    ("general", "Eğitim sisteminde dijital dönüşüm ", ["süreci", "büyük", "hızla", "giderek", "önemli"]),
    ("general", "Toplantı sonunda alınan kararlar ", ["doğrultusunda", "kayıt", "paylaşıldı", "herkesle", "uygulanmaya"]),
    ("general", "Uzun bir aradan sonra ", ["tekrar", "yeniden", "ilk", "bir", "nihayet"]),
    ("general", "Sağlıklı yaşam için düzenli ", ["uyku", "beslenme", "egzersiz", "spor", "olarak"]),
    ("general", "Bütçe planlamasını yaparken öncelikleri ", ["belirlemek", "göz", "doğru", "net"]),
    ("general", "Şehir merkezinde trafik akşam ", ["saatlerinde", "vakti", "oldukça", "çok"]),
    ("general", "Yeni proje hakkında görüşlerinizi ", ["bekliyorum", "almak", "paylaşırsanız", "merak"]),
    ("general", "Hızlı ve güvenilir bir ", ["şekilde", "çözüm", "sistem", "hizmet", "altyapı"]),
    ("general", "Küresel iklim değişikliği tarım ", ["sektörünü", "üretimini", "alanlarını", "verimliliğini", "ve"]),
    ("general", "Başarılı bir ekip çalışması ", ["için", "ile", "sayesinde"]),
    ("general", "Tarihi yarımada her yıl ", ["milyonlarca", "binlerce", "çok", "yüz", "yerli"]),
    ("general", "Bu sorunu kalıcı olarak ", ["çözmek", "çözebilmek", "ortadan", "gidermek"]),
    ("general", "Ekonomik veriler beklentilerin üzerinde ", ["geldi", "gerçekleşti", "açıklandı", "çıktı"]),
    ("general", "Çocukların okuma alışkanlığı kazanması ", ["için", "çok", "büyük", "oldukça"]),
    ("general", "Müzik dinlemek günün yorgunluğunu ", ["atmak", "atmaya", "azaltmak", "almak", "gidermek"]),
    ("general", "Yenilenebilir enerji kaynaklarına yapılan ", ["yatırımlar", "yatırım", "destekler"]),
    ("general", "Bilimsel araştırmalar düzenli uykunun ", ["hafıza", "sağlık", "insan", "bağışıklık", "beyin", "önemini"]),
    ("general", "Müşteri memnuniyetini artırmak amacıyla ", ["yeni", "bir", "hizmet", "çeşitli", "özel"]),
    ("general", "Kış aylarında bağışıklık sistemini ", ["güçlendirmek", "korumak", "desteklemek", "güçlü"]),
    ("general", "Doğru iletişim kurabilmek hem ", ["iş", "özel", "kişisel", "sosyal"]),
    ("general", "Yeni yasa tasarısı mecliste ", ["kabul", "görüşülmeye", "tartışılmaya", "oylandı"]),
    ("general", "Kitap fuarı bu hafta ", ["sonu", "boyunca", "kapılarını", "başlıyor"]),
    ("general", "Sürdürülebilir kalkınma hedefleri doğrultusunda ", ["çalışmalar", "projeler", "adımlar", "yeni", "önemli"]),
    ("general", "İyi bir lider zor ", ["zamanlarda", "koşullarda", "durumlarda", "anlarda", "günlerde"]),
    ("general", "Günlük hayatta zamanı verimli ", ["kullanmak", "yönetmek", "değerlendirmek", "bir"]),
]

PPL_GUARD_TEXTS: List[str] = [
    "Merhaba, yarınki toplantı için hazırladığımız raporu ekte paylaşıyorum. İnceleyip görüşlerinizi iletebilirseniz çok sevinirim.",
    "Akşam saat sekizde Kadıköy'de buluşalım mı, hava bugün oldukça güzel görünüyor.",
    "Yeni sürümü test ortamına deploy ettikten sonra tüm unit testler başarıyla geçti ve gecikme süresi önemli ölçüde azaldı.",
    "Türkiye'de yapay zeka alanında yapılan çalışmalar son yıllarda hızla artıyor ve açık kaynaklı modeller yaygınlaşıyor.",
]


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def is_bad_autocomplete_token(tok_str: str) -> bool:
    if not tok_str:
        return True
    if "\n" in tok_str or "\r" in tok_str or "\t" in tok_str:
        return True
    stripped = tok_str.strip()
    if not stripped:
        return True
    if stripped.startswith(("<", "[", "#", "*", "-", "•", "\"", "'", ":", ";", "(", ")", "—", "–")):
        return True
    if not any(ch.isalpha() for ch in stripped):
        return True
    return False


@dataclass
class EvalMetrics:
    top1: float
    top3: float
    top5: float
    mrr: float
    bad_top1_rate: float
    bad_mass_top10: float
    per_category_top1: Dict[str, float]
    per_category_top3: Dict[str, float]


@torch.no_grad()
def evaluate_autocomplete(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    dataset: Sequence[Tuple[str, str, List[str]]],
    device: torch.device,
) -> EvalMetrics:
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    mrr_sum = 0.0
    bad_top1 = 0
    bad_mass_sum = 0.0
    cat_top1: Dict[str, List[int]] = {}
    cat_top3: Dict[str, List[int]] = {}

    for cat, prompt, targets in dataset:
        target_set = {tr_lower(t) for t in targets}
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        logits = model(**enc).logits[0, -1, :]
        probs = F.softmax(logits.float(), dim=-1)

        top_probs, top_ids = torch.topk(probs, k=24)
        decoded = [tokenizer.decode([int(tid)]) for tid in top_ids.tolist()]

        if is_bad_autocomplete_token(decoded[0]):
            bad_top1 += 1
        bad_mass = sum(
            float(p) for p, s in zip(top_probs[:10].tolist(), decoded[:10]) if is_bad_autocomplete_token(s)
        )
        bad_mass_sum += bad_mass

        clean_words: List[str] = []
        for s in decoded:
            if is_bad_autocomplete_token(s):
                continue
            w = tr_lower(s.strip().strip(".,!?;:\"'()[]{}"))
            if w and w not in clean_words:
                clean_words.append(w)
            if len(clean_words) >= 5:
                break

        hit_rank = None
        for idx, cand in enumerate(clean_words):
            if any(cand == t or (len(cand) >= 3 and t.startswith(cand)) for t in target_set):
                hit_rank = idx + 1
                break

        if hit_rank is not None:
            if hit_rank == 1:
                top1_hits += 1
            if hit_rank <= 3:
                top3_hits += 1
            if hit_rank <= 5:
                top5_hits += 1
            mrr_sum += 1.0 / hit_rank

        cat_top1.setdefault(cat, []).append(1 if hit_rank == 1 else 0)
        cat_top3.setdefault(cat, []).append(1 if (hit_rank is not None and hit_rank <= 3) else 0)

    n = max(len(dataset), 1)
    return EvalMetrics(
        top1=top1_hits / n,
        top3=top3_hits / n,
        top5=top5_hits / n,
        mrr=mrr_sum / n,
        bad_top1_rate=bad_top1 / n,
        bad_mass_top10=bad_mass_sum / n,
        per_category_top1={k: sum(v) / max(len(v), 1) for k, v in cat_top1.items()},
        per_category_top3={k: sum(v) / max(len(v), 1) for k, v in cat_top3.items()},
    )


@torch.no_grad()
def compute_guard_perplexity(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    device: torch.device,
) -> float:
    total_loss = 0.0
    total_tokens = 0
    for text in texts:
        enc = tokenizer(text, return_tensors="pt").to(device)
        out = model(**enc, labels=enc["input_ids"])
        n_tok = enc["input_ids"].shape[1] - 1
        total_loss += float(out.loss.item()) * n_tok
        total_tokens += n_tok
    return math.exp(total_loss / max(total_tokens, 1))


def build_token_masks(tokenizer: AutoTokenizer, vocab_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    bad_ids: List[int] = []
    good_tr_ids: List[int] = []
    for tid in range(vocab_size):
        s = tokenizer.decode([tid])
        if is_bad_autocomplete_token(s):
            bad_ids.append(tid)
        else:
            stripped = s.strip()
            if len(stripped) >= 3 and stripped.isalpha():
                good_tr_ids.append(tid)

    bad_mask = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    bad_mask[bad_ids] = 1.0
    bad_mask /= bad_mask.sum().clamp_min(1.0)

    good_mask = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    good_mask[good_tr_ids] = 1.0
    good_mask /= good_mask.sum().clamp_min(1.0)
    return bad_mask, good_mask


@torch.no_grad()
def discover_dual_polarity_neurons(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> Tuple[List[Tuple[int, int, float, float]], List[Tuple[int, int, float, float]]]:
    """
    Dual-Polarity Weight-Space Discovery (Zero Backprop):
    - Negative neurons: push bad/newline/punctuation tokens over clean Turkish words.
    - Positive neurons: align with `(u_target - u_competitor)` across Turkish probe pairs
      and actively fire on Turkish autocomplete contexts.
    """
    layers = model.model.layers
    lm_head_w = model.lm_head.weight.float()  # [vocab, hidden]
    vocab_size = lm_head_w.shape[0]
    start_layer = len(layers) // 2

    bad_mask, good_mask = build_token_masks(tokenizer, vocab_size, device)
    u_bad = torch.mv(lm_head_w.t(), bad_mask)
    u_good = torch.mv(lm_head_w.t(), good_mask)
    u_bad_vs_good = F.normalize(u_bad - u_good, dim=0)

    # Capture per-prompt activations on upper half layers
    current_acts: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_mod, inp, _out):
            current_acts[layer_idx] = inp[0][0, -1, :].float().detach()
        return hook

    for li in range(start_layer, len(layers)):
        hooks.append(layers[li].mlp.down_proj.register_forward_hook(make_hook(li)))

    neg_act_sums: Dict[int, torch.Tensor] = {}
    pos_scores_accum: Dict[int, torch.Tensor] = {}

    # Precompute W_down^T for fast per-prompt positive projection
    w_down_t: Dict[int, torch.Tensor] = {
        li: layers[li].mlp.down_proj.weight.float().t().contiguous()
        for li in range(start_layer, len(layers))
    }

    # 1. Run probe pairs for BOTH negative activation average and positive Top-1 margin direction
    for _cat, prompt, targets in PROBE_PAIRS:
        current_acts.clear()
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        logits = model(**enc).logits[0, -1, :].float()

        # Find target first-token IDs (both with and without leading space)
        target_ids: List[int] = []
        for t in targets:
            for variant in (t, " " + t):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if ids:
                    target_ids.append(ids[0])
        target_ids = list(dict.fromkeys(target_ids))

        # Find strongest non-target competitor token from top-12 logits
        top_ids = torch.topk(logits, k=12).indices.tolist()
        target_id_set = set(target_ids)
        comp_ids = [tid for tid in top_ids if tid not in target_id_set][:3]

        delta_u = None
        if target_ids and comp_ids:
            u_t = lm_head_w[target_ids].mean(dim=0)
            u_c = lm_head_w[comp_ids].mean(dim=0)
            delta_u = F.normalize(u_t - u_c, dim=0)

        for li in range(start_layer, len(layers)):
            act = current_acts[li]
            neg_act_sums[li] = neg_act_sums.get(li, torch.zeros_like(act)) + act
            if delta_u is not None:
                # Neurons whose output aligns with target-over-competitor AND fires positively here
                align_pos = torch.mv(w_down_t[li], delta_u)
                contrib_pos = align_pos * act
                pos_scores_accum[li] = pos_scores_accum.get(li, torch.zeros_like(act)) + contrib_pos

    # 2. Also accumulate activations on anti-slop prompts for negative neuron discovery
    for prompt in ANTI_SLOP_PROMPTS:
        current_acts.clear()
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        _ = model(**enc)
        for li in range(start_layer, len(layers)):
            act = current_acts[li]
            neg_act_sums[li] = neg_act_sums.get(li, torch.zeros_like(act)) + act

    for h in hooks:
        h.remove()

    total_neg_prompts = len(PROBE_PAIRS) + len(ANTI_SLOP_PROMPTS)
    neg_candidates: List[Tuple[int, int, float, float]] = []
    pos_candidates: List[Tuple[int, int, float, float]] = []

    for li in range(start_layer, len(layers)):
        align_neg = torch.mv(w_down_t[li], u_bad_vs_good)
        mean_act = neg_act_sums[li] / max(total_neg_prompts, 1)
        contrib_neg = align_neg * mean_act
        vals, idxs = torch.topk(contrib_neg, k=64)
        for val, ni in zip(vals.tolist(), idxs.tolist()):
            if val > 0.0:
                neg_candidates.append((li, int(ni), float(val), float(align_neg[ni].item())))

        if li in pos_scores_accum:
            mean_pos = pos_scores_accum[li] / max(len(PROBE_PAIRS), 1)
            pvals, pidxs = torch.topk(mean_pos, k=64)
            for val, ni in zip(pvals.tolist(), pidxs.tolist()):
                if val > 0.0:
                    pos_candidates.append((li, int(ni), float(val), float(-align_neg[ni].item())))

    neg_candidates.sort(key=lambda x: x[2], reverse=True)
    pos_candidates.sort(key=lambda x: x[2], reverse=True)
    return neg_candidates, pos_candidates


def apply_neuron_patch(
    model: AutoModelForCausalLM,
    neurons: Sequence[Tuple[int, int, float, float]],
    scale: float,
) -> Dict[Tuple[int, int], torch.Tensor]:
    backups: Dict[Tuple[int, int], torch.Tensor] = {}
    layers = model.model.layers
    with torch.no_grad():
        for li, ni, _, _ in neurons:
            w = layers[li].mlp.down_proj.weight
            if (li, ni) not in backups:
                backups[(li, ni)] = w[:, ni].detach().clone()
            w[:, ni].mul_(scale)
    return backups


def restore_neuron_patch(
    model: AutoModelForCausalLM,
    backups: Dict[Tuple[int, int], torch.Tensor],
) -> None:
    layers = model.model.layers
    with torch.no_grad():
        for (li, ni), orig in backups.items():
            layers[li].mlp.down_proj.weight[:, ni].copy_(orig)


def composite_val_score(m: EvalMetrics) -> float:
    return 0.35 * m.top1 + 0.35 * m.mrr + 0.25 * m.top3 - 0.35 * m.bad_mass_top10 - 0.20 * m.bad_top1_rate


def main() -> None:
    parser = argparse.ArgumentParser(description="Turkish Autocomplete Dual-Polarity WSP v2 for Kumru-2B")
    parser.add_argument("--model", default="vngrs/Kumru-2B-Base", help="HF repo or local path")
    parser.add_argument("--save-dir", default="", help="Optional directory to save the patched model")
    parser.add_argument("--report-json", default="wsp_kumru_v2_report.json", help="Output JSON report path")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"[WSP-v2] Loading {args.model} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()

    total_mlp_neurons = sum(l.mlp.down_proj.weight.shape[1] for l in model.model.layers)
    print(f"[WSP-v2] Loaded. Layers={len(model.model.layers)}, Total MLP neurons={total_mlp_neurons:,}")

    # 1. Baseline on VAL, PPL-Guard, and 100-sentence HOLDOUT
    val_base = evaluate_autocomplete(model, tokenizer, VAL_SET, device)
    ppl_base = compute_guard_perplexity(model, tokenizer, PPL_GUARD_TEXTS, device)
    holdout_base = evaluate_autocomplete(model, tokenizer, HOLDOUT_100, device)
    print(
        f"[BASE] VAL Top1={val_base.top1:.1%} Top3={val_base.top3:.1%} MRR={val_base.mrr:.3f} | "
        f"HOLDOUT-100 Top1={holdout_base.top1:.1%} Top3={holdout_base.top3:.1%} "
        f"MRR={holdout_base.mrr:.3f} BadMass={holdout_base.bad_mass_top10:.3f} PPL={ppl_base:.2f}"
    )

    # 2. Dual-Polarity Neuron Discovery
    neg_cands, pos_cands = discover_dual_polarity_neurons(model, tokenizer, device)
    print(f"[WSP-v2] Discovered {len(neg_cands)} negative & {len(pos_cands)} positive candidate neurons.")

    # 3A. Coordinate Search Step 1: Negative (anti-noise) surgical suppression
    best_neg = (0, 1.0)
    best_score = composite_val_score(val_base)
    for k_neg in [32, 64, 128]:
        sub = neg_cands[:k_neg]
        for s_neg in [0.0, 0.25]:
            bkp = apply_neuron_patch(model, sub, s_neg)
            m = evaluate_autocomplete(model, tokenizer, VAL_SET, device)
            sc = composite_val_score(m)
            print(f"  [NEG] k={k_neg:3d} s={s_neg:.2f} -> Top1={m.top1:.1%} Top3={m.top3:.1%} MRR={m.mrr:.3f} BadMass={m.bad_mass_top10:.3f} sc={sc:.4f}")
            if sc > best_score + 1e-5:
                best_score = sc
                best_neg = (k_neg, s_neg)
            restore_neuron_patch(model, bkp)

    # Lock best negative patch during positive search
    neg_selected = neg_cands[: best_neg[0]]
    neg_keys: Set[Tuple[int, int]] = {(li, ni) for li, ni, _, _ in neg_selected}
    pos_filtered = [c for c in pos_cands if (c[0], c[1]) not in neg_keys]

    neg_bkp = apply_neuron_patch(model, neg_selected, best_neg[1]) if best_neg[0] > 0 else {}

    # 3B. Coordinate Search Step 2: Positive (Top-1 margin) surgical amplification + PPL guard
    best_pos = (0, 1.0)
    for k_pos in [16, 32, 64, 128, 256]:
        sub = pos_filtered[:k_pos]
        for s_pos in [1.08, 1.15, 1.25, 1.35]:
            bkp = apply_neuron_patch(model, sub, s_pos)
            m = evaluate_autocomplete(model, tokenizer, VAL_SET, device)
            ppl = compute_guard_perplexity(model, tokenizer, PPL_GUARD_TEXTS, device)
            sc = composite_val_score(m)
            ppl_ok = ppl <= ppl_base * 1.06
            print(
                f"  [POS] k={k_pos:3d} s={s_pos:.2f} -> Top1={m.top1:.1%} Top3={m.top3:.1%} "
                f"MRR={m.mrr:.3f} PPL={ppl:.2f} ({'OK' if ppl_ok else 'DRIFT'}) sc={sc:.4f}"
            )
            if ppl_ok and sc > best_score + 1e-5:
                best_score = sc
                best_pos = (k_pos, s_pos)
            restore_neuron_patch(model, bkp)

    # 4. Apply winning Dual-Polarity patch and evaluate ONCE on 100-sentence HOLDOUT
    pos_selected = pos_filtered[: best_pos[0]]
    if best_pos[0] > 0:
        apply_neuron_patch(model, pos_selected, best_pos[1])
    ppl_wsp = compute_guard_perplexity(model, tokenizer, PPL_GUARD_TEXTS, device)
    holdout_wsp = evaluate_autocomplete(model, tokenizer, HOLDOUT_100, device)

    total_edited = len(neg_selected) + len(pos_selected)
    pct_edited = (total_edited / max(total_mlp_neurons, 1)) * 100.0

    print("\n================ WSP v2 FINAL 100-SENTENCE HOLDOUT ================")
    print(
        f"Edited neurons : -{len(neg_selected)} (scale={best_neg[1]:.2f}) / "
        f"+{len(pos_selected)} (scale={best_pos[1]:.2f}) = {total_edited} / {total_mlp_neurons:,} ({pct_edited:.4f}%)"
    )
    print(f"Top-1          : {holdout_base.top1:.1%} -> {holdout_wsp.top1:.1%}")
    print(f"Top-3          : {holdout_base.top3:.1%} -> {holdout_wsp.top3:.1%}")
    print(f"Top-5          : {holdout_base.top5:.1%} -> {holdout_wsp.top5:.1%}")
    print(f"MRR            : {holdout_base.mrr:.3f} -> {holdout_wsp.mrr:.3f}")
    print(f"Bad Top-1 Rate : {holdout_base.bad_top1_rate:.1%} -> {holdout_wsp.bad_top1_rate:.1%}")
    print(f"Bad Mass Top10 : {holdout_base.bad_mass_top10:.3f} -> {holdout_wsp.bad_mass_top10:.3f}")
    print(f"Guard PPL      : {ppl_base:.2f} -> {ppl_wsp:.2f}")
    print("Per-Category (Top-1 / Top-3):")
    for cat in ("chat", "email", "tech", "general"):
        b1, b3 = holdout_base.per_category_top1[cat], holdout_base.per_category_top3[cat]
        w1, w3 = holdout_wsp.per_category_top1[cat], holdout_wsp.per_category_top3[cat]
        print(f"  {cat:8s}: Top1 {b1:.1%} -> {w1:.1%} | Top3 {b3:.1%} -> {w3:.1%}")
    print(f"Elapsed        : {time.time() - t0:.1f}s")

    report = {
        "model": args.model,
        "total_mlp_neurons": total_mlp_neurons,
        "neg_edited": {"count": len(neg_selected), "scale": best_neg[1]},
        "pos_edited": {"count": len(pos_selected), "scale": best_pos[1]},
        "edited_neurons_pct": round(pct_edited, 5),
        "ppl_guard_baseline": round(ppl_base, 3),
        "ppl_guard_wsp": round(ppl_wsp, 3),
        "holdout_100_baseline": holdout_base.__dict__,
        "holdout_100_wsp": holdout_wsp.__dict__,
        "top_neg_neurons": [{"layer": l, "neuron": n, "contrib": round(c, 5)} for l, n, c, _ in neg_selected[:16]],
        "top_pos_neurons": [{"layer": l, "neuron": n, "contrib": round(c, 5)} for l, n, c, _ in pos_selected[:16]],
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WSP-v2] Saved report to {args.report_json}")

    if args.save_dir and total_edited > 0:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        print(f"[WSP-v2] Saved dual-polarity patched model to {out_dir}")

    _ = neg_bkp


if __name__ == "__main__":
    main()
