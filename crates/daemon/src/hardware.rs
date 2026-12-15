//! Pure-Rust Windows hardware scanner (DXGI GPU/VRAM + RAM + CPU) and
//! 3-card adaptive Turkish AI preset recommender ("Sınırları Zorla" / "Önerilen + RAG" / "Ultra Hafif").

use serde::{Deserialize, Serialize};

/// Detected local Windows machine capabilities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub cpu_name: String,
    pub cpu_cores: usize,
    pub total_ram_mb: u64,
    pub avail_ram_mb: u64,
    pub gpu_name: String,
    pub gpu_vendor: String,
    pub vram_mb: u64,
    pub has_cuda_gpu: bool,
    pub tier_label: String,
}

/// One of the 3 adaptive setup cards presented after hardware scanning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetCard {
    pub id: String,
    pub eyebrow: String,
    pub title: String,
    pub tagline: String,
    pub llm_id: Option<String>,
    pub llm_label: String,
    pub rag_id: Option<String>,
    pub rag_label: String,
    pub total_mb: u64,
    pub vram_est_gb: f32,
    pub fit_note: String,
    pub recommended: bool,
    pub specs: Vec<String>,
}

/// Complete response for `GET /api/hardware`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareScanReport {
    pub profile: HardwareProfile,
    pub cards: Vec<PresetCard>,
}

/// Probes the local system (CPU, RAM, DXGI GPU & VRAM) and computes 3 tailored preset cards.
#[must_use]
pub fn scan_system_and_recommend() -> HardwareScanReport {
    let profile = probe_hardware();
    let cards = build_recommendations(&profile);
    HardwareScanReport { profile, cards }
}

/// Computes the 3 adaptive cards (`push`, `recommended`, `light`) for any [`HardwareProfile`].
#[must_use]
pub fn build_recommendations(p: &HardwareProfile) -> Vec<PresetCard> {
    let vram_gb = p.vram_mb as f32 / 1024.0;
    let ram_gb = p.total_ram_mb as f32 / 1024.0;
    let short_gpu = shorten_gpu_name(&p.gpu_name);

    // 1) High-end GPU (>= 7.5 GB VRAM, e.g. RTX 4060 8GB / RTX 3060 12GB / 4070+)
    if p.vram_mb >= 7_600 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                eyebrow: "Sınırları Zorla".to_string(),
                title: "Maksimum Hassasiyet".to_string(),
                tagline: "En keskin 4-bit Bilge-5B + kayıpsız 8-bit RAG hafızası.".to_string(),
                llm_id: Some("bilge-5b-q4km".to_string()),
                llm_label: "Ulanvamos-Bilge-5B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q8".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q8_0".to_string(),
                total_mb: 3_080 + 1_106,
                vram_est_gb: 4.8,
                fit_note: format!("{short_gpu} ({vram_gb:.0} GB VRAM) ile tam hızda çalışır"),
                recommended: false,
                specs: vec![
                    "144K Bilge sözlüğü · Tek tokende tam Türkçe kelime".to_string(),
                    "Q4_K_M + Q8_0 RAG ile en yüksek doğruluk".to_string(),
                    "~4.8 GB toplam VRAM".to_string(),
                ],
            },
            PresetCard {
                id: "recommended".to_string(),
                eyebrow: "Önerilen · Dengeli".to_string(),
                title: "Pro Akış + Auto-RAG".to_string(),
                tagline: "Hız, zeka ve kişisel hafızanın ideal dengesi.".to_string(),
                llm_id: Some("bilge-5b-iq4xs".to_string()),
                llm_label: "Ulanvamos-Bilge-5B WSP · IQ4_XS".to_string(),
                rag_id: Some("bilge-13l-rag-q4km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q4_K_M".to_string(),
                total_mb: 2_821 + 687,
                vram_est_gb: 3.9,
                fit_note: format!("{short_gpu} için en akıcı günlük kurulum"),
                recommended: true,
                specs: vec![
                    "Kumru-2B'ye göre 1.81× tek-token Türkçe başarısı".to_string(),
                    "Kişisel notlar ve son cümlelerle Auto-RAG".to_string(),
                    "~3.9 GB toplam VRAM · Düşük gecikme".to_string(),
                ],
            },
            PresetCard {
                id: "light".to_string(),
                eyebrow: "Ultra Hafif".to_string(),
                title: "Anlık & Pil Dostu".to_string(),
                tagline: "En düşük bellek kullanımıyla kesintisiz arka plan akışı.".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: None,
                rag_label: "Kapalı (Sonradan açılabilir)".to_string(),
                total_mb: 1_077,
                vram_est_gb: 1.2,
                fit_note: "Sadece ~1.2 GB VRAM · Diğer uygulamalara maksimum alan".to_string(),
                recommended: false,
                specs: vec![
                    "15 katman budanmış + damıtılmış Kumru motoru".to_string(),
                    "~1.05 GB tek indirme · Hızlı açılış".to_string(),
                    "Oyun ve ağır işlerde sıfır yük".to_string(),
                ],
            },
        ];
    }

    // 2) Mid-Pro 6 GB GPU (5.0 GB – 7.5 GB VRAM, e.g. RTX 4050 6GB / RTX 3060 Laptop 6GB / RTX 2060 6GB)
    if p.vram_mb >= 5_000 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                eyebrow: "Sınırları Zorla".to_string(),
                title: "Bilge-5B Q4_K_M Pro".to_string(),
                tagline: "6 GB VRAM'in son damlasına kadar en yüksek Türkçe dil zekası.".to_string(),
                llm_id: Some("bilge-5b-q4km".to_string()),
                llm_label: "Ulanvamos-Bilge-5B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 3_080 + 597,
                vram_est_gb: 4.3,
                fit_note: format!("{short_gpu} ({vram_gb:.1} GB) sınırını zorlar · Yüksek kalite"),
                recommended: false,
                specs: vec![
                    "Bilge-5B'nin en yüksek 4-bit hassasiyeti (Q4_K_M)".to_string(),
                    "Kompakt Q3_K_M Auto-RAG ile 6 GB içine sığar".to_string(),
                    "~4.3 GB toplam VRAM".to_string(),
                ],
            },
            PresetCard {
                id: "recommended".to_string(),
                eyebrow: "Önerilen · Dengeli".to_string(),
                title: "Bilge-5B + Auto-RAG".to_string(),
                tagline: "6 GB GPU'lar için özel optimize edilmiş altın denge.".to_string(),
                llm_id: Some("bilge-5b-iq4xs".to_string()),
                llm_label: "Ulanvamos-Bilge-5B WSP · IQ4_XS".to_string(),
                rag_id: Some("bilge-13l-rag-q4km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q4_K_M".to_string(),
                total_mb: 2_821 + 687,
                vram_est_gb: 3.8,
                fit_note: format!("{short_gpu} ({vram_gb:.1} GB) üzerinde yağ gibi çalışır"),
                recommended: true,
                specs: vec![
                    "144K Bilge sözlüğü · 1.81× Kumru tek-token kalitesi".to_string(),
                    "13 katmanlı Türkçe Auto-RAG (%100 Recall@3)".to_string(),
                    "~3.8 GB VRAM · Tarayıcı ve ofis için bol boşluk".to_string(),
                ],
            },
            PresetCard {
                id: "light".to_string(),
                eyebrow: "Ultra Hafif".to_string(),
                title: "Kumru-Mini-15L Hızlı".to_string(),
                tagline: "Minimum VRAM, serin fan ve pil dostu ultra hızlı tamamlama.".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: None,
                rag_label: "Kapalı (Sonradan açılabilir)".to_string(),
                total_mb: 1_077,
                vram_est_gb: 1.2,
                fit_note: "Sadece ~1.2 GB VRAM · Laptop pilinde en verimli seçenek".to_string(),
                recommended: false,
                specs: vec![
                    "1.05 GB tek dosya · Saniyeler içinde hazır".to_string(),
                    "15 katman budanmış + damıtılmış Kumru".to_string(),
                    "Sıfır ısınma · En düşük kaynak tüketimi".to_string(),
                ],
            },
        ];
    }

    // 3) Entry GPU (3.2 GB – 5.0 GB VRAM, e.g. RTX 3050 4GB / GTX 1650 4GB)
    if p.vram_mb >= 3_200 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                eyebrow: "Sınırları Zorla".to_string(),
                title: "Bilge-5B IQ3_M".to_string(),
                tagline: "4 GB ekran kartında 5B parametre Bilge gücünü zorla.".to_string(),
                llm_id: Some("bilge-5b-iq3m".to_string()),
                llm_label: "Ulanvamos-Bilge-5B WSP · IQ3_M".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 2_439 + 597,
                vram_est_gb: 3.5,
                fit_note: format!("{short_gpu} ({vram_gb:.1} GB) VRAM sınırında Bilge-5B deneyimi"),
                recommended: false,
                specs: vec![
                    "144K Bilge sözlüğü 3-bit imatrix ile sıkıştırıldı".to_string(),
                    "Kompakt Q3_K_M RAG dahil".to_string(),
                    "~3.5 GB toplam VRAM".to_string(),
                ],
            },
            PresetCard {
                id: "recommended".to_string(),
                eyebrow: "Önerilen · Dengeli".to_string(),
                title: "Kumru-2B + Auto-RAG".to_string(),
                tagline: "4 GB GPU için yüksek hız ve kişisel RAG hafızası.".to_string(),
                llm_id: Some("kumru-2b-q4km".to_string()),
                llm_label: "Kumru-2B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q4km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q4_K_M".to_string(),
                total_mb: 1_391 + 687,
                vram_est_gb: 2.3,
                fit_note: format!("{short_gpu} ({vram_gb:.1} GB) için en akıcı ikili"),
                recommended: true,
                specs: vec![
                    "18 katmanlı tam Kumru-2B WSP (imatrix)".to_string(),
                    "Kişisel notlar ve Auto-RAG tam destek".to_string(),
                    "~2.3 GB toplam VRAM · Çok hızlı yanıt".to_string(),
                ],
            },
            PresetCard {
                id: "light".to_string(),
                eyebrow: "Ultra Hafif".to_string(),
                title: "Kumru-Mini-15L".to_string(),
                tagline: "En küçük ayak izi ile anında sistem geneli tamamlama.".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: None,
                rag_label: "Kapalı (Sonradan açılabilir)".to_string(),
                total_mb: 1_077,
                vram_est_gb: 1.2,
                fit_note: "Sadece ~1.2 GB VRAM · Düşük güç tüketimi".to_string(),
                recommended: false,
                specs: vec![
                    "1.05 GB indirme · 15 katman budanmış".to_string(),
                    "Akıcı ve hafif arka plan çalışması".to_string(),
                    "Tier-1 + Kumru hibrit motor".to_string(),
                ],
            },
        ];
    }

    // 4) Integrated GPU / CPU-only with >= 12 GB System RAM
    if p.total_ram_mb >= 12_000 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                eyebrow: "Sınırları Zorla".to_string(),
                title: "Kumru-2B WSP (CPU/RAM)".to_string(),
                tagline: "Harici GPU olmadan yüksek kaliteli yerel Türkçe AI.".to_string(),
                llm_id: Some("kumru-2b-q4km".to_string()),
                llm_label: "Kumru-2B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 1_391 + 597,
                vram_est_gb: 2.2,
                fit_note: format!("{ram_gb:.0} GB RAM + {} çekirdek CPU üzerinde çalışır", p.cpu_cores),
                recommended: false,
                specs: vec![
                    "Tam 18 katmanlı Kumru-2B + Kompakt Auto-RAG".to_string(),
                    "Sistem RAM'inde %100 offline çalışır".to_string(),
                    "~2.2 GB RAM kullanımı".to_string(),
                ],
            },
            PresetCard {
                id: "recommended".to_string(),
                eyebrow: "Önerilen · Dengeli".to_string(),
                title: "Kumru-Mini-15L + RAG".to_string(),
                tagline: "Dahili GPU / CPU sistemlerde en hızlı yerel AI + hafıza.".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 1_077 + 597,
                vram_est_gb: 1.8,
                fit_note: format!("{ram_gb:.0} GB RAM için dengeli CPU/iGPU kurulumu"),
                recommended: true,
                specs: vec![
                    "Budanmış 15 katmanlı model ile hızlı CPU yanıtı".to_string(),
                    "Q3_K_M Bilge Auto-RAG hafızası dahil".to_string(),
                    "~1.8 GB RAM kullanımı".to_string(),
                ],
            },
            PresetCard {
                id: "light".to_string(),
                eyebrow: "Ultra Hafif".to_string(),
                title: "Saf Tier-1 Motoru".to_string(),
                tagline: "Sıfır indirme, <1 ms hız, 50 MB RAM ile saf Türkçe tamamlama.".to_string(),
                llm_id: None,
                llm_label: "Tier-1 Türkçe FST + 4-Gram".to_string(),
                rag_id: None,
                rag_label: "Kapalı".to_string(),
                total_mb: 0,
                vram_est_gb: 0.05,
                fit_note: "Anında hazır · 0 GB indirme · 0% GPU kullanımı".to_string(),
                recommended: false,
                specs: vec![
                    "<1 ms P95 gecikme · Anlık hayalet metin".to_string(),
                    "Türkçe ses olayları, kesme eki & Deasciifier".to_string(),
                    "Sadece ~50 MB RAM".to_string(),
                ],
            },
        ];
    }

    // 5) Low-RAM CPU-only (< 12 GB RAM)
    vec![
        PresetCard {
            id: "push".to_string(),
            eyebrow: "Sınırları Zorla".to_string(),
            title: "Kumru-Mini-15L".to_string(),
            tagline: "En küçük yerel Türkçe LLM modelini RAM'de çalıştır.".to_string(),
            llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
            llm_label: "Kumru-Mini-15L WSP · IQ4_XS".to_string(),
            rag_id: None,
            rag_label: "Kapalı (Düşük RAM koruması)".to_string(),
            total_mb: 1_077,
            vram_est_gb: 1.2,
            fit_note: format!("{ram_gb:.0} GB RAM üzerinde hafif yerel AI"),
            recommended: false,
            specs: vec![
                "1.05 GB en kompakt Türkçe LLM".to_string(),
                "~1.2 GB RAM ayak izi".to_string(),
                "15 katman budanmış + damıtılmış".to_string(),
            ],
        },
        PresetCard {
            id: "recommended".to_string(),
            eyebrow: "Önerilen · Dengeli".to_string(),
            title: "Kumru-Mini + Tier-1".to_string(),
            tagline: "Düşük bellekli cihazlarda hafif yapay zeka + anlık Tier-1.".to_string(),
            llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
            llm_label: "Kumru-Mini-15L WSP · IQ4_XS".to_string(),
            rag_id: Some("bilge-13l-rag-q3km".to_string()),
            rag_label: "Ulanvamos-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
            total_mb: 1_077 + 597,
            vram_est_gb: 1.8,
            fit_note: "Hafif yerel AI + kompakt Auto-RAG".to_string(),
            recommended: true,
            specs: vec![
                "En hafif LLM + en kompakt RAG ikilisi".to_string(),
                "Pilde otomatik <1 ms Tier-1'e geçer".to_string(),
                "~1.8 GB toplam bellek".to_string(),
            ],
        },
        PresetCard {
            id: "light".to_string(),
            eyebrow: "Ultra Hafif".to_string(),
            title: "Saf Tier-1 (<1 ms)".to_string(),
            tagline: "İndirme olmadan anında çalışır, neredeyse hiç RAM kullanmaz.".to_string(),
            llm_id: None,
            llm_label: "Tier-1 Türkçe FST + 4-Gram".to_string(),
            rag_id: None,
            rag_label: "Kapalı".to_string(),
            total_mb: 0,
            vram_est_gb: 0.05,
            fit_note: "Her bilgisayarda <1 ms · 50 MB RAM".to_string(),
            recommended: false,
            specs: vec![
                "0 GB indirme · Anında aktif".to_string(),
                "Tam Türkçe morfoloji ve Deasciifier".to_string(),
                "Sıfır pil ve GPU tüketimi".to_string(),
            ],
        },
    ]
}

fn shorten_gpu_name(name: &str) -> String {
    let trimmed = name
        .replace("NVIDIA GeForce ", "")
        .replace("AMD Radeon(TM) ", "Radeon ")
        .replace("AMD Radeon ", "Radeon ")
        .replace("Intel(R) ", "Intel ")
        .replace(" Laptop GPU", "");
    let s = trimmed.trim();
    if s.is_empty() {
        "GPU".to_string()
    } else {
        s.to_string()
    }
}

fn classify_tier_label(vram_mb: u64, total_ram_mb: u64, has_cuda: bool) -> String {
    let vram_gb = (vram_mb as f32 / 1024.0).round() as u64;
    let ram_gb = (total_ram_mb as f32 / 1024.0).round() as u64;
    if vram_mb >= 7_600 {
        format!(
            "Üst Düzey {} ({vram_gb} GB VRAM)",
            if has_cuda { "CUDA GPU" } else { "GPU" }
        )
    } else if vram_mb >= 5_000 {
        format!(
            "Pro {} ({vram_gb} GB VRAM)",
            if has_cuda { "CUDA GPU" } else { "GPU" }
        )
    } else if vram_mb >= 3_200 {
        format!("Orta GPU ({vram_gb} GB VRAM)")
    } else {
        format!("Dahili GPU / CPU ({ram_gb} GB RAM)")
    }
}

#[cfg(windows)]
fn probe_hardware() -> HardwareProfile {
    let cpu_cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    let cpu_name = read_cpu_name_registry().unwrap_or_else(|| format!("{cpu_cores} Çekirdek CPU"));
    let (total_ram_mb, avail_ram_mb) = query_memory_mb();
    let (gpu_name, gpu_vendor, vram_mb, vendor_id) = query_best_dxgi_gpu();
    let has_cuda_gpu = vendor_id == 0x10DE && vram_mb >= 2_048;
    let tier_label = classify_tier_label(vram_mb, total_ram_mb, has_cuda_gpu);

    HardwareProfile {
        cpu_name,
        cpu_cores,
        total_ram_mb,
        avail_ram_mb,
        gpu_name,
        gpu_vendor,
        vram_mb,
        has_cuda_gpu,
        tier_label,
    }
}

#[cfg(not(windows))]
fn probe_hardware() -> HardwareProfile {
    let cpu_cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    HardwareProfile {
        cpu_name: format!("{cpu_cores} Çekirdek CPU"),
        cpu_cores,
        total_ram_mb: 16_384,
        avail_ram_mb: 8_192,
        gpu_name: "Bilinmeyen GPU".to_string(),
        gpu_vendor: "Diğer".to_string(),
        vram_mb: 0,
        has_cuda_gpu: false,
        tier_label: "CPU (16 GB RAM)".to_string(),
    }
}

#[cfg(windows)]
fn query_memory_mb() -> (u64, u64) {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) }.is_ok();
    if ok {
        (
            status.ullTotalPhys / (1024 * 1024),
            status.ullAvailPhys / (1024 * 1024),
        )
    } else {
        (16_384, 8_192)
    }
}

#[cfg(windows)]
fn read_cpu_name_registry() -> Option<String> {
    use windows::core::PCWSTR;
    use windows::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_SZ,
        REG_VALUE_TYPE,
    };

    let subkey: Vec<u16> = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let val_name: Vec<u16> = "ProcessorNameString"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let mut hkey = HKEY::default();
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(subkey.as_ptr()),
            0,
            KEY_READ,
            &mut hkey,
        )
    };
    if status.is_err() {
        return None;
    }

    let mut buf = [0u8; 512];
    let mut len = buf.len() as u32;
    let mut ty = REG_VALUE_TYPE::default();
    let q_status = unsafe {
        RegQueryValueExW(
            hkey,
            PCWSTR(val_name.as_ptr()),
            None,
            Some(&mut ty),
            Some(buf.as_mut_ptr()),
            Some(&mut len),
        )
    };
    unsafe {
        let _ = RegCloseKey(hkey);
    }

    if q_status.is_err() || ty != REG_SZ || len < 2 {
        return None;
    }

    let u16_slice: Vec<u16> = buf[..(len as usize)]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .take_while(|&w| w != 0)
        .collect();
    let raw = String::from_utf16_lossy(&u16_slice);
    let cleaned = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

#[cfg(windows)]
fn query_best_dxgi_gpu() -> (String, String, u64, u32) {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
    };

    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return ("Dahili Grafik".to_string(), "Diğer".to_string(), 0, 0);
    };

    let mut best: Option<(String, String, u64, u32, bool)> = None;
    let mut idx = 0u32;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(idx) } {
        idx += 1;
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        let is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
        let vram_mb = (desc.DedicatedVideoMemory as u64) / (1024 * 1024);
        let name_len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..name_len])
            .trim()
            .to_string();
        let vendor = match desc.VendorId {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            _ => "Diğer",
        }
        .to_string();

        let replace = match &best {
            None => true,
            Some((_, _, best_vram, best_vendor, best_sw)) => {
                if *best_sw && !is_software {
                    true
                } else if !*best_sw && is_software {
                    false
                } else if vram_mb != *best_vram {
                    vram_mb > *best_vram
                } else {
                    desc.VendorId == 0x10DE && *best_vendor != 0x10DE
                }
            }
        };
        if replace {
            best = Some((name, vendor, vram_mb, desc.VendorId, is_software));
        }
    }

    match best {
        Some((name, vendor, vram_mb, vendor_id, _)) => (name, vendor, vram_mb, vendor_id),
        None => ("Dahili Grafik".to_string(), "Diğer".to_string(), 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(vram_mb: u64, ram_mb: u64, cuda: bool) -> HardwareProfile {
        HardwareProfile {
            cpu_name: "Test CPU".to_string(),
            cpu_cores: 8,
            total_ram_mb: ram_mb,
            avail_ram_mb: ram_mb / 2,
            gpu_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
            gpu_vendor: if cuda { "NVIDIA" } else { "Intel" }.to_string(),
            vram_mb,
            has_cuda_gpu: cuda,
            tier_label: classify_tier_label(vram_mb, ram_mb, cuda),
        }
    }

    #[test]
    fn six_gb_rtx_4050_recommends_bilge_5b_iq4_plus_rag() {
        let cards = build_recommendations(&profile(6_144, 16_384, true));
        assert_eq!(cards.len(), 3);
        assert_eq!(cards[0].id, "push");
        assert_eq!(cards[0].llm_id.as_deref(), Some("bilge-5b-q4km"));
        assert_eq!(cards[1].id, "recommended");
        assert!(cards[1].recommended);
        assert_eq!(cards[1].llm_id.as_deref(), Some("bilge-5b-iq4xs"));
        assert_eq!(cards[1].rag_id.as_deref(), Some("bilge-13l-rag-q4km"));
        assert_eq!(cards[2].id, "light");
        assert_eq!(cards[2].llm_id.as_deref(), Some("kumru-mini-15l-iq4xs"));
        assert_eq!(cards[2].rag_id, None);
    }

    #[test]
    fn four_gb_gpu_and_cpu_only_tiers_stay_within_budget() {
        let four_gb = build_recommendations(&profile(4_096, 16_384, true));
        assert_eq!(four_gb[0].llm_id.as_deref(), Some("bilge-5b-iq3m"));
        assert_eq!(four_gb[1].llm_id.as_deref(), Some("kumru-2b-q4km"));
        assert_eq!(four_gb[1].rag_id.as_deref(), Some("bilge-13l-rag-q4km"));

        let cpu_only = build_recommendations(&profile(512, 16_384, false));
        assert_eq!(cpu_only[1].llm_id.as_deref(), Some("kumru-mini-15l-iq4xs"));
        assert_eq!(cpu_only[2].llm_id, None);
    }

    #[test]
    fn live_windows_probe_returns_valid_memory_and_three_cards() {
        let report = scan_system_and_recommend();
        assert!(report.profile.cpu_cores >= 1);
        assert!(report.profile.total_ram_mb >= 1_024);
        assert_eq!(report.cards.len(), 3);
        assert_eq!(report.cards.iter().filter(|c| c.recommended).count(), 1);
    }
}
