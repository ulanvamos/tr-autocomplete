//! `kumru-bench`: Real end-to-end benchmark and accuracy evaluation for the Phase-2
//! Kumru-2B (`llama-server.exe`) semantic layer vs Tier-1 alone across 200 held-out
//! Turkish contexts (50 Chat, 50 Formal Email, 50 Tech, 50 General).
//!
//! Reports:
//! - Per-domain and overall Top-1 and Top-3 next-word accuracy:
//!   - Tier-1 Statistical Engine alone
//!   - Kumru-2B Semantic LLM alone
//!   - Hybrid Merged (Tier-1 + Kumru-2B confidence-calibrated merge policy)
//! - End-to-end `/completion` latency percentiles (P50, P95, Mean ms)
//! - GPU VRAM usage (`nvidia-smi`) and process/system RAM footprint.

use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use clap::Parser;
use core_types::{tr_to_lowercase, AppCategory, InputState, Suggestion, SuggestionEngine};
use nlp_engine::TurkishNlpEngine;
use semantic_llm::{
    build_prompt_context, space_style, CompletionRequest, LocalAnswer, SemanticRules, SpaceStyle, LlamaServerConfig,
    LlamaServerProcess, SemanticCandidate, DEFAULT_KUMRU_MODEL_PATH, DEFAULT_LLAMA_SERVER_PATH,
    DEFAULT_N_PROBS, DEFAULT_PROMPT_WINDOW_WORDS, GPU_N_PREDICT,
};

#[derive(Debug, Parser)]
#[command(name = "kumru-bench", version, about = "Kumru-2B vs Tier-1 held-out Turkish benchmark")]
struct BenchArgs {
    /// Directory containing compiled Tier-1 NLP model bundle files.
    #[arg(long, default_value = "./artifacts/model")]
    model_dir: PathBuf,

    /// Path to the Kumru-2B GGUF model file.
    #[arg(long, default_value = DEFAULT_KUMRU_MODEL_PATH)]
    llm_model: PathBuf,

    /// Path to `llama-server.exe`.
    #[arg(long, default_value = DEFAULT_LLAMA_SERVER_PATH)]
    llm_server: PathBuf,

    /// Number of GPU layers to offload (`-ngl`).
    #[arg(long, default_value_t = 99)]
    ngl: u32,

    /// Per-request HTTP timeout in milliseconds.
    #[arg(long, default_value_t = 250)]
    timeout_ms: u64,

    /// Tokens generated per request (the app uses 4 on a GPU and 3 on a CPU).
    #[arg(long, default_value_t = GPU_N_PREDICT)]
    n_predict: usize,
}

#[derive(Debug, Clone, Copy)]
struct HeldOutSample {
    domain: &'static str,
    app: AppCategory,
    context: &'static str,
    expected: &'static str,
}

#[derive(Debug, Default, Clone)]
struct DomainMetrics {
    total: usize,
    tier1_top1: usize,
    tier1_top3: usize,
    kumru_top1: usize,
    kumru_top3: usize,
    hybrid_top1: usize,
    hybrid_top3: usize,
    latencies_ms: Vec<f64>,
}

/// Returns 200 held-out Turkish contexts across 4 domains (50 Chat, 50 Email, 50 Tech, 50 General).
fn held_out_turkish_contexts() -> Vec<HeldOutSample> {
    vec![
        // ======================== 1. CHAT (50 contexts) ========================
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Yardımların için çok teşekkür ", expected: "ederim" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Günaydın, bugün nasılsın iyi ", expected: "misin" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Akşam eve gelirken ekmek alır ", expected: "mısın" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Kusura bakma mesajını yeni ", expected: "gördüm" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Doğum günün kutlu ", expected: "olsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Geçmiş olsun, umarım en kısa sürede ", expected: "iyileşirsin" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bu akşam sinemaya gitmek ister ", expected: "misin" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Kahve içmeye ne ", expected: "dersin" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bana biraz zaman ", expected: "ver" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Yarın sabah erken kalkmam ", expected: "gerekiyor" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Hiç merak ", expected: "etme" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Seninle konuşmak çok ", expected: "güzel" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Eve varınca bana haber ", expected: "ver" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Şu an trafikteyim, biraz geç ", expected: "kalacağım" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Hafta sonu ne yapmayı ", expected: "planlıyorsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Ellerine sağlık yemek çok lezzetli ", expected: "olmuş" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "İyi geceler, tatlı ", expected: "rüyalar" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Sana tamamen hak ", expected: "veriyorum" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Lütfen kendine çok dikkat ", expected: "et" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bu konuda ne ", expected: "düşünüyorsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Birazdan seni ", expected: "arayacağım" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bugün hava gerçekten çok ", expected: "güzel" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Çok özür ", expected: "dilerim" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Rica ederim, ne ", expected: "demek" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Saat kaçta ", expected: "buluşuyoruz" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bence bu harika bir ", expected: "fikir" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Hemen yola ", expected: "çıkıyorum" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Sana bir şey sormak ", expected: "istiyorum" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Uzun zamandır görüşemedik, seni çok ", expected: "özledim" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Yeni işin hayırlı ", expected: "olsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Yolun açık ", expected: "olsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Kolay gelsin, iyi ", expected: "çalışmalar" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Afiyet ", expected: "olsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Çok sağ ", expected: "ol" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Allah razı ", expected: "olsun" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Beni yanlış ", expected: "anlama" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Telefonumun şarjı bitmek ", expected: "üzere" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Toplantıdan çıkınca sana ", expected: "yazarım" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bugün kendimi biraz yorgun ", expected: "hissediyorum" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Sana iyi ", expected: "eğlenceler" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "İyi tatiller ", expected: "dilerim" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Haberleri duyunca çok ", expected: "sevindim" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Bunun için hiç gerek ", expected: "yok" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Elimden geleni ", expected: "yaparım" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Konumu bana atabilir ", expected: "misin" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Sabah kahvaltı yaptın ", expected: "mı" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Yağmur yağacak gibi ", expected: "görünüyor" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Şemsiyeni yanına almayı ", expected: "unutma" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Her şey yolunda ", expected: "mı" },
        HeldOutSample { domain: "chat", app: AppCategory::Chat, context: "Yakında tekrar ", expected: "görüşürüz" },

        // ======================== 2. EMAIL / FORMAL (50 contexts) ========================
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Raporu ekte bilgilerinize ", expected: "sunarım" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Gereğini bilgilerinize arz ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "İlginiz ve desteğiniz için teşekkür ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Konuyla ilgili geri dönüşünüzü ", expected: "bekliyorum" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Toplantı tutanakları ekte yer ", expected: "almaktadır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "İyi çalışmalar ", expected: "dilerim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Saygılarımla bilgilerinize ", expected: "sunarım" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Herhangi bir sorunuz olursa benimle iletişime ", expected: "geçebilirsiniz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Sözleşme taslağını incelemeniz için ekte ", expected: "paylaşıyorum" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Onayınıza ", expected: "sunulur" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Belirtilen tarihte toplantıya katılımınızı rica ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Güncel fiyat teklifimiz ekte bilgilerinize ", expected: "sunulmuştur" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Fatura detaylarını kontrol etmenizi rica ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Proje takviminde yapılan değişiklikler aşağıda ", expected: "belirtilmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "İş birliğiniz için şimdiden teşekkür ", expected: "ederiz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Değerli görüşlerinizi bizimle paylaşmanızı rica ", expected: "ederiz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Talebiniz ilgili birime ", expected: "iletilmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "En kısa sürede tarafınıza dönüş ", expected: "yapılacaktır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Başvurunuz başarıyla ", expected: "alınmıştır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Müşteri memnuniyeti bizim için büyük önem ", expected: "taşımaktadır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Yönetim kurulu kararı gereğince işlemler ", expected: "başlatılmıştır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "İlgili evrakların imzalanarak tarafımıza gönderilmesini rica ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Ödeme dekontunu ekte ", expected: "bulabilirsiniz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Haftalık değerlendirme toplantımız yarın saat ", expected: "10'da" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Gecikmeden dolayı özür ", expected: "dileriz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Anlayışınız için çok teşekkür ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Konuyu değerlendirip bilgi vermenizi rica ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "İnsan kaynakları departmanı ile görüşmeniz ", expected: "gerekmektedir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Yıllık izin talebiniz ", expected: "onaylanmıştır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Gizlilik sözleşmesi kapsamında bilgiler ", expected: "korunmaktadır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Denetim raporu sonuçları olumlu ", expected: "bulunmuştur" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Bütçe planlaması önümüzdeki hafta ", expected: "tamamlanacaktır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Sunum dosyasını toplantı öncesinde ", expected: "inceleyebilirsiniz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Yeni dönem hedeflerimiz doğrultusunda çalışmalar ", expected: "devam" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Katılımınız bizleri onurlandıracaktır, saygılarımızı ", expected: "sunarız" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Teslimat adres bilgilerinizi teyit etmenizi rica ", expected: "ederiz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Siparişiniz kargoya ", expected: "verilmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Teknik destek ekibimiz konuyu ", expected: "inceliyor" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Gerekli düzeltmeler yapılarak dosya yeniden ", expected: "gönderilmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Tarafıma bilgi verilmesini arz ", expected: "ederim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Resmi gazetede yayımlanan yönetmelik yürürlüğe ", expected: "girmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Kurumsal iletişim stratejimiz çerçevesinde adımlar ", expected: "atılmıştır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Eğitim programına kayıtlar ", expected: "başlamıştır" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Bilgi güvenliği politikamız gereği şifrenizi ", expected: "güncelleyiniz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Mutabakat formunu onaylayarak geri göndermenizi rica ", expected: "ederiz" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Toplantı gündem maddeleri aşağıda ", expected: "listelenmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "İhale şartnamesi ekte dikkatlerinize ", expected: "sunulmuştur" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Görevlendirme yazısı ilgili müdürlüğe ", expected: "gönderilmiştir" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Çalışmalarınızda başarılar ", expected: "dilerim" },
        HeldOutSample { domain: "email", app: AppCategory::Email, context: "Saygılarımla iyi çalışmalar ", expected: "dilerim" },

        // ======================== 3. TECH (50 contexts) ========================
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Veritabanı bağlantısında zaman aşımı hatası ", expected: "alıyoruz" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Yeni sürümü canlı ortama ", expected: "aldık" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Birim testlerinin tamamı başarıyla ", expected: "geçti" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Bellek sızıntısını önlemek için önbelleği ", expected: "temizledik" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "API yanıt süresi yüz milisaniyenin ", expected: "altında" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Sunucu yükünü dengelemek için yeni bir düğüm ", expected: "ekledik" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Kaynak kodunu derlerken bağımlılık hatası ", expected: "oluştu" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Güvenlik açığını kapatmak için yamayı ", expected: "uyguladık" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Sorgu performansını artırmak için tablo üzerine indeks ", expected: "ekledik" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Kullanıcı kimlik doğrulama işlemi jeton ile ", expected: "yapılıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Yapay zeka modeli ekran kartı belleğinde ", expected: "çalışıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Günlük dosyalarında beklenmeyen bir hata ", expected: "görüldü" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Değişiklikleri ana dala birleştirmeden önce kod incelemesi ", expected: "yapılmalı" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Yedekleme işlemi her gece otomatik olarak ", expected: "çalışıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Ağ trafiğini şifrelemek için güvenli bağlantı ", expected: "kullanıyoruz" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Konteyner imajını kayıt defterine ", expected: "yükledik" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Uygulama başlangıçta yapılandırma dosyasını ", expected: "okuyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "İstemci ile sunucu arasındaki bağlantı ", expected: "koptu" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Paralel iş parçacıkları arasında veri yarışını ", expected: "önledik" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Dosya sistemi izinlerini kontrol etmek ", expected: "gerekiyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Ölçeklenebilir bir mimari kurmak için mikroservis ", expected: "kullandık" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Hata ayıklama modunda değişken değerlerini ", expected: "inceledik" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Komut satırı arayüzü üzerinden parametreleri ", expected: "geçiyoruz" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Bellek haritalı dosya sayesinde sıfır kopya ile ", expected: "okuyoruz" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Şifreleme anahtarları donanım güvenlik modülünde ", expected: "saklanıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Sürekli entegrasyon hattında derleme ", expected: "başarısız" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Gecikme süresini düşürmek için algoritmayı ", expected: "optimize" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Veri kümesini eğitim ve test olarak ikiye ", expected: "ayırdık" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Dil modeli Türkçe metinleri yüksek doğrulukla ", expected: "tamamlıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "İstisna yakalandığında işlem güvenli şekilde ", expected: "geri" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Disk alanı dolduğu için yazma işlemi ", expected: "yapılamadı" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Önbellek isabet oranı yüzde doksanın ", expected: "üzerinde" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Servis sağlık kontrolü uç noktası başarılı yanıt ", expected: "döndü" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Kullanıcı arayüzü yüksek çözünürlüklü ekranlarda net ", expected: "görünüyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Klavye kancası tuş vuruşlarını düşük gecikmeyle ", expected: "yakalıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Arka plan servisi sistem tepsisinde sessizce ", expected: "çalışıyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Veritabanı şema göç işlemini sorunsuz ", expected: "tamamladık" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Kuyruktaki mesajlar sırayla işlenmeye ", expected: "devam" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Yetkisiz erişim denemeleri güvenlik duvarı tarafından ", expected: "engellendi" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Uygulama güncellendikten sonra servisi yeniden ", expected: "başlattık" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "İşlemci kullanımı yoğun yük altında bile düşük ", expected: "kaldı" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Paket yöneticisi tüm bağımlılıkları otomatik ", expected: "indirdi" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "JSON çıktısını ayrıştırırken sözdizimi hatası ", expected: "alındı" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Yerel sunucu yalnızca geri döngü adresinde ", expected: "dinliyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Model ağırlıkları dört bit kuantalama ile belleğe ", expected: "yüklendi" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Türkçe karakter kodlama sorunu tamamen ", expected: "çözüldü" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Otomatik tamamlama önerisi ekranda hayalet metin olarak ", expected: "beliriyor" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Pil gücünde çalışırken ağır yapay zeka katmanı devre ", expected: "dışı" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Parola alanlarında tüm metin yakalama özellikleri ", expected: "kapalı" },
        HeldOutSample { domain: "tech", app: AppCategory::Tech, context: "Performans testleri belirlenen bütçenin altında ", expected: "tamamlandı" },

        // ======================== 4. GENERAL (50 contexts) ========================
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Türkiye Cumhuriyeti'nin başkenti ", expected: "Ankara'dır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "İstanbul Boğazı Asya ile Avrupa kıtalarını birbirine ", expected: "bağlar" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Güneş sistemindeki en büyük gezegen ", expected: "Jüpiter'dir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Su yüz santigrat derecede ", expected: "kaynar" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Cumhuriyet yirmi dokuz Ekim bin dokuz yüz yirmi üçte ilan ", expected: "edildi" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Kitap okumak insanın kelime dağarcığını ", expected: "geliştirir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Sağlıklı bir yaşam için düzenli spor yapmak ", expected: "gerekir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Eğitim bir toplumun geleceğini şekillendiren en önemli ", expected: "unsurdur" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Karadeniz Bölgesi dört mevsim yağış alan bir iklime ", expected: "sahiptir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Efes antik kenti İzmir il sınırları içinde yer ", expected: "alır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Türkçe sondan eklemeli bir dil yapısına ", expected: "sahiptir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Merkez Bankası faiz kararını önümüzdeki hafta ", expected: "açıklayacak" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Küresel ısınma nedeniyle buzullar hızla ", expected: "eriyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Yenilenebilir enerji kaynaklarına yapılan yatırımlar her geçen gün ", expected: "artıyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Trafik kazalarını önlemek için emniyet kemeri takmak hayati önem ", expected: "taşır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Milli takımımız turnuvada büyük bir başarıya imza ", expected: "attı" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Arkeolojik kazılarda binlerce yıllık tarihi eserler gün yüzüne ", expected: "çıkarıldı" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Bilim insanları yeni bir tedavi yöntemi üzerinde çalışmalar ", expected: "yürütüyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Orman yangınlarına karşı vatandaşların dikkatli olması ", expected: "gerekiyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Yaz aylarında Akdeniz kıyılarında hava sıcaklığı oldukça ", expected: "yüksektir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Kapadokya peri bacaları ve sıcak hava balonlarıyla dünyaca ", expected: "ünlüdür" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Dünya kendi ekseni etrafındaki dönüşünü yirmi dört saatte ", expected: "tamamlar" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Sanat galerisinde açılan yeni sergi ziyaretçilerden yoğun ilgi ", expected: "gördü" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Tarım üretimi ülke ekonomisine büyük katkı ", expected: "sağlar" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Çocukların gelişiminde yeterli ve dengeli beslenme çok ", expected: "önemlidir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Deprem kuşağında yer alan ülkemizde dayanıklı binalar inşa ", expected: "edilmelidir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Tarihi yarımada her yıl milyonlarca yerli ve yabancı turisti ", expected: "ağırlıyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Kış mevsiminde yüksek kesimlerde yoğun kar yağışı etkili ", expected: "oldu" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Üniversite sınav sonuçları bugün internet üzerinden ", expected: "açıklandı" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Müzik dinlemek stresi azaltmaya yardımcı ", expected: "olur" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Toplu taşıma kullanımı şehir içi trafik yoğunluğunu ", expected: "azaltır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Pamukkale travertenleri doğal güzelliğiyle koruma altına ", expected: "alınmıştır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Güneş tutulması nadir görülen doğa olaylarından ", expected: "biridir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "İhracat rakamları geçen yılın aynı dönemine göre artış ", expected: "gösterdi" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Kütüphaneler araştırmacılar için zengin bilgi kaynakları ", expected: "sunar" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Zeytinyağı Ege mutfağının vazgeçilmez bir ", expected: "parçasıdır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Göbeklitepe insanlık tarihine ışık tutan en eski tapınak ", expected: "merkezidir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Erken teşhis birçok hastalığın tedavisinde hayat ", expected: "kurtarır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Bahar aylarının gelmesiyle birlikte doğa yeniden ", expected: "canlandı" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Uluslararası film festivalinde ödüller sahiplerini ", expected: "buldu" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Su kaynaklarının tasarruflu kullanılması gelecek nesiller için ", expected: "şarttır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Anadolu tarih boyunca birçok medeniyete ev sahipliği ", expected: "yapmıştır" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Hava kirliliğini önlemek için yeşil alanların korunması ", expected: "gerekir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Türk kahvesi kendine özgü pişirme yöntemi ve köpüğüyle ", expected: "bilinir" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Belediye ekipleri kapanan köy yollarını açmak için yoğun çaba ", expected: "harcıyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Sinema salonlarında bu hafta yeni filmler vizyona ", expected: "girdi" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Yüksek enflasyon alım gücünü olumsuz yönde ", expected: "etkiliyor" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Doğu Anadolu Bölgesi Türkiye'nin en yüksek dağlarına ev sahipliği ", expected: "yapar" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Teknolojinin gelişmesiyle birlikte bilgiye erişim çok daha kolay hale ", expected: "geldi" },
        HeldOutSample { domain: "general", app: AppCategory::General, context: "Barış ve huzur içinde yaşamak tüm insanlığın ortak ", expected: "arzusudur" },
    ]
}

/// Checks if a predicted candidate word matches the expected Turkish word (either exact lowercase match
/// or sharing the same morphological stem prefix of at least 4 characters, e.g. `sunulmuştur` / `sunarım`
/// or `Ankara'dır` / `Ankara`).
fn matches_expected(predicted: &str, expected: &str) -> bool {
    let pred_first = predicted.split_whitespace().next().unwrap_or(predicted);
    let p = tr_to_lowercase(pred_first.trim_matches(|c: char| !c.is_alphanumeric()));
    let e = tr_to_lowercase(expected.trim_matches(|c: char| !c.is_alphanumeric()));
    if p.is_empty() || e.is_empty() {
        return false;
    }
    if p == e {
        return true;
    }
    // Strip apostrophe suffix on proper nouns ("ankara'dır" vs "ankara")
    let p_base = p.split('\'').next().unwrap_or(&p);
    let e_base = e.split('\'').next().unwrap_or(&e);
    if p_base == e_base && p_base.chars().count() >= 3 {
        return true;
    }
    // Same Turkish morphological root for words >= 5 chars (e.g. "gerekiyor" vs "gerekir", "tamamlandı" vs "tamamlanmıştır")
    let common_chars = p
        .chars()
        .zip(e.chars())
        .take_while(|(a, b)| a == b)
        .count();
    common_chars >= 5
}

fn suggestion_word(s: &Suggestion) -> String {
    match s {
        Suggestion::AppendSuffix { suffix, .. } => suffix.trim().to_string(),
        Suggestion::ReplaceCurrentWord { display, .. } => display.trim().to_string(),
    }
}

/// Merges Tier-1 candidates and Kumru semantic candidates using the daemon's calibrated confidence policy.
fn merge_candidates(
    tier1: &[Suggestion],
    kumru: &[SemanticCandidate],
) -> Vec<String> {
    let mut combined: Vec<(String, f32)> = Vec::new();

    for s in tier1 {
        let w = suggestion_word(s);
        if !w.is_empty() {
            combined.push((w, s.confidence()));
        }
    }

    for c in kumru {
        let w = c.word.split_whitespace().next().unwrap_or(&c.word).trim().to_string();
        if w.is_empty() {
            continue;
        }
        let w_low = tr_to_lowercase(&w);
        if let Some(existing) = combined.iter_mut().find(|(ew, _)| tr_to_lowercase(ew) == w_low) {
            // Agreement boost when both Tier-1 and Kumru predict the same word!
            existing.1 = (existing.1.max(c.confidence) + 0.12).min(0.99);
        } else {
            combined.push((w, c.confidence));
        }
    }

    combined.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    combined.into_iter().map(|(w, _)| w).collect()
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn query_gpu_vram_mb() -> String {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "N/A".to_string(),
    }
}

fn query_process_ram_mb(pid: Option<u32>) -> String {
    let Some(pid) = pid else {
        return "N/A".into();
    };
    let out = Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "N/A".into(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = BenchArgs::parse();

    println!("=========================================================================");
    println!("  Kumru-2B Semantic LLM + Tier-1 Held-Out Turkish Benchmark (200 Contexts)");
    println!("=========================================================================");
    println!("Tier-1 Model Dir : {}", args.model_dir.display());
    println!("Kumru GGUF Model : {}", args.llm_model.display());
    println!("Llama Server Bin : {}", args.llm_server.display());

    let tier1 = TurkishNlpEngine::open(&args.model_dir)?;

    let vram_before = query_gpu_vram_mb();
    println!("GPU VRAM (Before): {vram_before}");

    let server_cfg = LlamaServerConfig {
        server_path: args.llm_server.clone(),
        model_path: args.llm_model.clone(),
        n_gpu_layers: args.ngl,
        ctx_size: 1024,
        ..LlamaServerConfig::default()
    };

    let mut server = LlamaServerProcess::new(server_cfg);
    let startup_t0 = Instant::now();
    server.wait_until_healthy(Duration::from_secs(45))?;
    let startup_ms = startup_t0.elapsed().as_secs_f64() * 1000.0;

    let vram_loaded = query_gpu_vram_mb();
    let server_ram = query_process_ram_mb(server.pid());
    println!(
        "Llama-Server Ready: port={} pid={:?} startup={:.1} ms",
        server.port(),
        server.pid(),
        startup_ms
    );
    println!("GPU VRAM (Loaded): {vram_loaded}");
    println!("Llama-Server RAM : {server_ram}");

    let client = server.http_client();
    let style = space_style(&args.llm_model);
    let timeout = Duration::from_millis(args.timeout_ms);

    // Warm-up call to prime CUDA kernels.
    let warmup_req = CompletionRequest::for_prompt("Merhaba dünya".into(), args.n_predict, DEFAULT_N_PROBS);
    let _ = client.complete(&warmup_req, Duration::from_secs(2));

    let samples = held_out_turkish_contexts();
    let domains = ["chat", "email", "tech", "general"];
    let mut domain_stats: std::collections::BTreeMap<&'static str, DomainMetrics> =
        std::collections::BTreeMap::new();
    let mut overall = DomainMetrics::default();

    for sample in &samples {
        let state = InputState::from_text(sample.context);

        // 1. Tier-1 evaluation
        let tier1_cands = tier1.suggest_candidates(&state, sample.app, true, 5);
        let tier1_words: Vec<String> = tier1_cands.iter().map(suggestion_word).collect();
        let t1_hit1 = tier1_words
            .first()
            .is_some_and(|w| matches_expected(w, sample.expected));
        let t1_hit3 = tier1_words
            .iter()
            .take(3)
            .any(|w| matches_expected(w, sample.expected));

        // 2. Kumru-2B evaluation
        let prompt_ctx = build_prompt_context(&state, DEFAULT_PROMPT_WINDOW_WORDS)
            .expect("valid prompt context");
        let req = CompletionRequest::for_prompt(
            match style {
                SpaceStyle::Last if prompt_ctx.current_word.is_empty() => prompt_ctx.prompt + " ",
                _ => prompt_ctx.prompt,
            },
            args.n_predict,
            DEFAULT_N_PROBS,
        );
        let t0 = Instant::now();
        let resp = client.complete(&req, timeout).unwrap_or_default();
        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let typed = &prompt_ctx.current_word;
        let rules = SemanticRules::default();
        let kumru_cands = LocalAnswer::read(&resp, typed, style, &rules).rank(&[], typed, &rules);
        let kumru_words: Vec<String> = kumru_cands
            .iter()
            .map(|c| c.word.split_whitespace().next().unwrap_or(&c.word).to_string())
            .collect();
        let k_hit1 = kumru_words
            .first()
            .is_some_and(|w| matches_expected(w, sample.expected));
        let k_hit3 = kumru_words
            .iter()
            .take(3)
            .any(|w| matches_expected(w, sample.expected));

        // 3. Hybrid merged evaluation (Tier-1 + Kumru-2B)
        let merged_words = merge_candidates(&tier1_cands, &kumru_cands);
        let h_hit1 = merged_words
            .first()
            .is_some_and(|w| matches_expected(w, sample.expected));
        let h_hit3 = merged_words
            .iter()
            .take(3)
            .any(|w| matches_expected(w, sample.expected));

        let entry = domain_stats.entry(sample.domain).or_default();
        for m in [entry, &mut overall] {
            m.total += 1;
            if t1_hit1 {
                m.tier1_top1 += 1;
            }
            if t1_hit3 {
                m.tier1_top3 += 1;
            }
            if k_hit1 {
                m.kumru_top1 += 1;
            }
            if k_hit3 {
                m.kumru_top3 += 1;
            }
            if h_hit1 {
                m.hybrid_top1 += 1;
            }
            if h_hit3 {
                m.hybrid_top3 += 1;
            }
            m.latencies_ms.push(lat_ms);
        }
    }

    println!("\n-------------------------------------------------------------------------");
    println!(
        "{:<10} | {:>5} | {:>13} | {:>13} | {:>13} | {:>12}",
        "Domain", "Count", "Tier-1 (1/3)", "Kumru (1/3)", "Hybrid (1/3)", "P50 / P95 ms"
    );
    println!("-------------------------------------------------------------------------");

    for dom in domains {
        if let Some(m) = domain_stats.get(dom) {
            let mut lats = m.latencies_ms.clone();
            lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p50 = percentile(&lats, 0.50);
            let p95 = percentile(&lats, 0.95);
            let n = m.total.max(1) as f64;
            println!(
                "{:<10} | {:>5} | {:>5.1}%/{:>5.1}% | {:>5.1}%/{:>5.1}% | {:>5.1}%/{:>5.1}% | {:>5.1}/{:>5.1}",
                dom,
                m.total,
                (m.tier1_top1 as f64 / n) * 100.0,
                (m.tier1_top3 as f64 / n) * 100.0,
                (m.kumru_top1 as f64 / n) * 100.0,
                (m.kumru_top3 as f64 / n) * 100.0,
                (m.hybrid_top1 as f64 / n) * 100.0,
                (m.hybrid_top3 as f64 / n) * 100.0,
                p50,
                p95
            );
        }
    }

    let mut all_lats = overall.latencies_ms.clone();
    all_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = percentile(&all_lats, 0.50);
    let p95 = percentile(&all_lats, 0.95);
    let mean = all_lats.iter().sum::<f64>() / (all_lats.len().max(1) as f64);
    let n = overall.total.max(1) as f64;

    println!("-------------------------------------------------------------------------");
    println!(
        "{:<10} | {:>5} | {:>5.1}%/{:>5.1}% | {:>5.1}%/{:>5.1}% | {:>5.1}%/{:>5.1}% | {:>5.1}/{:>5.1}",
        "OVERALL",
        overall.total,
        (overall.tier1_top1 as f64 / n) * 100.0,
        (overall.tier1_top3 as f64 / n) * 100.0,
        (overall.kumru_top1 as f64 / n) * 100.0,
        (overall.kumru_top3 as f64 / n) * 100.0,
        (overall.hybrid_top1 as f64 / n) * 100.0,
        (overall.hybrid_top3 as f64 / n) * 100.0,
        p50,
        p95
    );
    println!("-------------------------------------------------------------------------");
    println!("Kumru Next-Word Latency: P50 = {p50:.2} ms | P95 = {p95:.2} ms | Mean = {mean:.2} ms");
    println!("GPU VRAM (Post-Bench)  : {}", query_gpu_vram_mb());
    println!("Llama-Server RAM       : {}", query_process_ram_mb(server.pid()));

    server.kill();
    Ok(())
}
