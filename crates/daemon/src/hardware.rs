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

/// One of the 3 model choices offered after hardware scanning. The dashboard words them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetCard {
    pub id: String,
    pub llm_id: Option<String>,
    pub llm_label: String,
    pub rag_id: Option<String>,
    pub rag_label: String,
    pub total_mb: u64,
    pub vram_est_gb: f32,
    pub recommended: bool,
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
    // 1) High-end GPU (>= 7.5 GB VRAM, e.g. RTX 4060 8GB / RTX 3060 12GB / 4070+)
    if p.vram_mb >= 7_600 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                llm_id: Some("bilge-5b-q4km".to_string()),
                llm_label: "TRFlow-Bilge-5B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q8".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q8_0".to_string(),
                total_mb: 3_080 + 1_106,
                vram_est_gb: 4.8,
                recommended: false,
            },
            PresetCard {
                id: "recommended".to_string(),
                llm_id: Some("bilge-5b-iq4xs".to_string()),
                llm_label: "TRFlow-Bilge-5B WSP · IQ4_XS".to_string(),
                rag_id: Some("bilge-13l-rag-q4km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q4_K_M".to_string(),
                total_mb: 2_821 + 687,
                vram_est_gb: 3.9,
                recommended: true,
            },
            PresetCard {
                id: "light".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "TRFlow-Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: None,
                rag_label: "Kapalı (Sonradan açılabilir)".to_string(),
                total_mb: 1_077,
                vram_est_gb: 1.2,
                recommended: false,
            },
        ];
    }

    // 2) Mid-Pro 6 GB GPU (5.0 GB – 7.5 GB VRAM, e.g. RTX 4050 6GB / RTX 3060 Laptop 6GB / RTX 2060 6GB)
    if p.vram_mb >= 5_000 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                llm_id: Some("bilge-5b-q4km".to_string()),
                llm_label: "TRFlow-Bilge-5B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 3_080 + 597,
                vram_est_gb: 4.3,
                recommended: false,
            },
            PresetCard {
                id: "recommended".to_string(),
                llm_id: Some("bilge-5b-iq4xs".to_string()),
                llm_label: "TRFlow-Bilge-5B WSP · IQ4_XS".to_string(),
                rag_id: Some("bilge-13l-rag-q4km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q4_K_M".to_string(),
                total_mb: 2_821 + 687,
                vram_est_gb: 3.8,
                recommended: true,
            },
            PresetCard {
                id: "light".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "TRFlow-Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: None,
                rag_label: "Kapalı (Sonradan açılabilir)".to_string(),
                total_mb: 1_077,
                vram_est_gb: 1.2,
                recommended: false,
            },
        ];
    }

    // 3) Entry GPU (3.2 GB – 5.0 GB VRAM, e.g. RTX 3050 4GB / GTX 1650 4GB)
    if p.vram_mb >= 3_200 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                llm_id: Some("bilge-5b-iq3m".to_string()),
                llm_label: "TRFlow-Bilge-5B WSP · IQ3_M".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 2_439 + 597,
                vram_est_gb: 3.5,
                recommended: false,
            },
            PresetCard {
                id: "recommended".to_string(),
                llm_id: Some("kumru-2b-q4km".to_string()),
                llm_label: "TRFlow-Kumru-2B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q4km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q4_K_M".to_string(),
                total_mb: 1_391 + 687,
                vram_est_gb: 2.3,
                recommended: true,
            },
            PresetCard {
                id: "light".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "TRFlow-Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: None,
                rag_label: "Kapalı (Sonradan açılabilir)".to_string(),
                total_mb: 1_077,
                vram_est_gb: 1.2,
                recommended: false,
            },
        ];
    }

    // 4) Integrated GPU / CPU-only with >= 12 GB System RAM
    if p.total_ram_mb >= 12_000 {
        return vec![
            PresetCard {
                id: "push".to_string(),
                llm_id: Some("kumru-2b-q4km".to_string()),
                llm_label: "TRFlow-Kumru-2B WSP · Q4_K_M".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 1_391 + 597,
                vram_est_gb: 2.2,
                recommended: false,
            },
            PresetCard {
                id: "recommended".to_string(),
                llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
                llm_label: "TRFlow-Kumru-Mini-15L WSP · IQ4_XS".to_string(),
                rag_id: Some("bilge-13l-rag-q3km".to_string()),
                rag_label: "TRFlow-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
                total_mb: 1_077 + 597,
                vram_est_gb: 1.8,
                recommended: true,
            },
            PresetCard {
                id: "light".to_string(),
                llm_id: None,
                llm_label: "Tier-1 Türkçe FST + 4-Gram".to_string(),
                rag_id: None,
                rag_label: "Kapalı".to_string(),
                total_mb: 0,
                vram_est_gb: 0.05,
                recommended: false,
            },
        ];
    }

    // 5) Low-RAM CPU-only (< 12 GB RAM)
    vec![
        PresetCard {
            id: "push".to_string(),
            llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
            llm_label: "TRFlow-Kumru-Mini-15L WSP · IQ4_XS".to_string(),
            rag_id: None,
            rag_label: "Kapalı (Düşük RAM koruması)".to_string(),
            total_mb: 1_077,
            vram_est_gb: 1.2,
            recommended: false,
        },
        PresetCard {
            id: "recommended".to_string(),
            llm_id: Some("kumru-mini-15l-iq4xs".to_string()),
            llm_label: "TRFlow-Kumru-Mini-15L WSP · IQ4_XS".to_string(),
            rag_id: Some("bilge-13l-rag-q3km".to_string()),
            rag_label: "TRFlow-Bilge-Mini-13L RAG · Q3_K_M".to_string(),
            total_mb: 1_077 + 597,
            vram_est_gb: 1.8,
            recommended: true,
        },
        PresetCard {
            id: "light".to_string(),
            llm_id: None,
            llm_label: "Tier-1 Türkçe FST + 4-Gram".to_string(),
            rag_id: None,
            rag_label: "Kapalı".to_string(),
            total_mb: 0,
            vram_est_gb: 0.05,
            recommended: false,
        },
    ]
}

#[cfg(any(windows, test))]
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
    use std::sync::OnceLock;
    struct StaticHw {
        cpu_name: String,
        cpu_cores: usize,
        total_ram_mb: u64,
        gpu_name: String,
        gpu_vendor: String,
        vram_mb: u64,
        has_cuda_gpu: bool,
        tier_label: String,
    }
    static STATIC_HW: OnceLock<StaticHw> = OnceLock::new();
    let hw = STATIC_HW.get_or_init(|| {
        let cpu_cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        let cpu_name =
            read_cpu_name_registry().unwrap_or_else(|| format!("{cpu_cores} Çekirdek CPU"));
        let (total_ram_mb, _) = query_memory_mb();
        let (gpu_name, gpu_vendor, vram_mb, vendor_id) = query_best_dxgi_gpu();
        let has_cuda_gpu = vendor_id == 0x10DE && vram_mb >= 2_048;
        let tier_label = classify_tier_label(vram_mb, total_ram_mb, has_cuda_gpu);
        StaticHw {
            cpu_name,
            cpu_cores,
            total_ram_mb,
            gpu_name,
            gpu_vendor,
            vram_mb,
            has_cuda_gpu,
            tier_label,
        }
    });
    let (_, avail_ram_mb) = query_memory_mb();

    HardwareProfile {
        cpu_name: hw.cpu_name.clone(),
        cpu_cores: hw.cpu_cores,
        total_ram_mb: hw.total_ram_mb,
        avail_ram_mb,
        gpu_name: hw.gpu_name.clone(),
        gpu_vendor: hw.gpu_vendor.clone(),
        vram_mb: hw.vram_mb,
        has_cuda_gpu: hw.has_cuda_gpu,
        tier_label: hw.tier_label.clone(),
    }
}

/// On Apple Silicon the graphics part of the chip works in the main memory. Half of it is what a model
/// can take without pushing other programs out.
#[cfg(target_os = "macos")]
fn probe_hardware() -> HardwareProfile {
    let cpu_cores =
        std::thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(8);
    let chip = crate::mac::processor_name().unwrap_or_else(|| "Apple".to_string());
    let (total_ram_mb, avail_ram_mb) = crate::mac::memory_mb().unwrap_or((8_192, 4_096));
    HardwareProfile {
        cpu_name: chip.clone(),
        cpu_cores,
        total_ram_mb,
        avail_ram_mb,
        gpu_name: chip.clone(),
        gpu_vendor: "Apple".to_string(),
        vram_mb: total_ram_mb / 2,
        has_cuda_gpu: false,
        tier_label: format!("{chip} ({} GB ortak bellek)", total_ram_mb / 1_024),
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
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
    fn live_probe_returns_valid_memory_and_three_cards() {
        let report = scan_system_and_recommend();
        assert!(report.profile.cpu_cores >= 1);
        assert!(report.profile.total_ram_mb >= 1_024);
        assert_eq!(report.cards.len(), 3);
        assert_eq!(report.cards.iter().filter(|c| c.recommended).count(), 1);
    }
}
