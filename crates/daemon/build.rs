//! Generates TR Flow's original geometric brand icon (Caret-Flow monogram + marker-green completion)
//! at 32x32 + 256x256 PNG-in-ICO and embeds it together with `app.manifest` directly into a
//! standard x86_64 PE/COFF `.rsrc` object file with zero external `rc.exe`/`windres.exe` deps.

use std::env;
use std::fs;
use std::path::PathBuf;

pub fn main() {
    println!("cargo:rerun-if-changed=app.manifest");
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    // Always generate the 32x32 tray PNG & 256x256 brand PNG so `tray.rs` and `dashboard.rs`
    // can embed the exact same original TR Flow mark on every target.
    let png_32 = render_trflow_brand_icon_png(32);
    let png_256 = render_trflow_brand_icon_png(256);
    fs::write(out_dir.join("trflow_tray.png"), &png_32).expect("write trflow_tray.png");
    fs::write(out_dir.join("trflow_brand_256.png"), &png_256).expect("write trflow_brand_256.png");

    // For the menu bar of a Mac: only the strokes, which macOS paints in its own colour.
    fs::write(out_dir.join("trflow_menu_bar.png"), render_menu_bar_png(36))
        .expect("write trflow_menu_bar.png");
    // For the program itself on a Mac; `iconutil` makes the icon file from it.
    fs::write(out_dir.join("trflow_app_1024.png"), render_trflow_brand_icon_png(1024))
        .expect("write trflow_app_1024.png");

    // Also emit standalone trflow.ico for optional shortcuts / distribution.
    let ico_bytes = build_ico(&[(32, &png_32), (256, &png_256)]);
    fs::write(out_dir.join("trflow.ico"), &ico_bytes).expect("write trflow.ico");

    if target_os != "windows" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let manifest_path = manifest_dir.join("app.manifest");
    assert!(
        manifest_path.exists(),
        "Windows PerMonitorV2 application manifest is missing at {}",
        manifest_path.display()
    );
    let manifest_bytes = fs::read(&manifest_path).expect("read app.manifest");

    if target_arch == "x86_64" {
        // Embed RT_ICON (32x32 + 256x256), RT_GROUP_ICON, and RT_MANIFEST into a valid COFF .o
        let group_icon = build_group_icon_dir(&[(32, png_32.len() as u32, 1), (256, png_256.len() as u32, 2)]);
        let rsrc_obj = build_x64_coff_rsrc(&[
            (3, 1, &png_32),          // RT_ICON #1 (32x32 PNG)
            (3, 2, &png_256),         // RT_ICON #2 (256x256 PNG)
            (14, 1, &group_icon),     // RT_GROUP_ICON #1
            (24, 1, &manifest_bytes), // RT_MANIFEST #1 (CREATEPROCESS_MANIFEST_RESOURCE_ID)
        ]);
        let obj_path = out_dir.join("trflow_rsrc.o");
        fs::write(&obj_path, &rsrc_obj).expect("write trflow_rsrc.o");
        println!("cargo:rustc-link-arg-bins={}", obj_path.display());
    } else if target_env == "msvc" {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}",
            manifest_path.display()
        );
    }
}

/// Helper: signed distance field for an axis-aligned rounded box centered at `(cx, cy)`.
fn sd_rounded_box(u: f32, v: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (u - cx).abs() - (hx - r).max(0.0);
    let qy = (v - cy).abs() - (hy - r).max(0.0);
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
}

/// Renders TR Flow's original geometric brand emblem:
/// - Ink squircle with a hairline rim
/// - White architectural `F`/`T` typing caret + sweeping forward top beam
/// - Marker-green mid bar (the text TR Flow completed)
/// - Marker-green dot at bottom-right (the Turkish dot)
fn render_trflow_brand_icon_png(size: u32) -> Vec<u8> {
    let s = size as f32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];

    let margin = 0.055;
    let corner_r = 0.235;
    let samples = if size <= 48 { 4 } else { 2 };
    let inv_n = 1.0 / (samples * samples) as f32;

    for y in 0..size {
        for x in 0..size {
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_a = 0.0f32;

            for sy in 0..samples {
                for sx in 0..samples {
                    let u = (x as f32 + (sx as f32 + 0.5) / samples as f32) / s;
                    let v = (y as f32 + (sy as f32 + 0.5) / samples as f32) / s;

                    let bg_sdf =
                        sd_rounded_box(u, v, 0.5, 0.5, 0.5 - margin, 0.5 - margin, corner_r);
                    let bg_cov = ((-bg_sdf * s) + 0.5).clamp(0.0, 1.0);
                    if bg_cov <= 0.0 {
                        continue;
                    }

                    // Ink (#17211B)
                    let mut r = 23.0;
                    let mut g = 33.0;
                    let mut b = 27.0;

                    // Subtle 1.2px inner specular rim
                    let rim = ((bg_sdf + 1.4 / s).abs() < 1.0 / s) as u8 as f32;
                    if rim > 0.0 {
                        r += 26.0 * rim;
                        g += 25.0 * rim;
                        b += 23.0 * rim;
                    }

                    // 1. Primary Caret Stem (vertical) + Sweeping Forward Top Beam (union)
                    let stem_sdf = sd_rounded_box(u, v, 0.335, 0.510, 0.062, 0.245, 0.044);
                    let top_sdf = sd_rounded_box(u, v, 0.512, 0.322, 0.238, 0.058, 0.044);
                    let primary_sdf = stem_sdf.min(top_sdf);
                    let primary_cov = ((-primary_sdf * s) + 0.5).clamp(0.0, 1.0);
                    if primary_cov > 0.0 {
                        r = r * (1.0 - primary_cov) + 255.0 * primary_cov;
                        g = g * (1.0 - primary_cov) + 255.0 * primary_cov;
                        b = b * (1.0 - primary_cov) + 255.0 * primary_cov;
                    }

                    // 2. Mid Ghost-Text Completion Ribbon (marker green #B9EE1F)
                    let ghost_sdf = sd_rounded_box(u, v, 0.578, 0.510, 0.118, 0.052, 0.044);
                    let ghost_cov = ((-ghost_sdf * s) + 0.5).clamp(0.0, 1.0);
                    if ghost_cov > 0.0 {
                        r = r * (1.0 - ghost_cov) + 185.0 * ghost_cov;
                        g = g * (1.0 - ghost_cov) + 238.0 * ghost_cov;
                        b = b * (1.0 - ghost_cov) + 31.0 * ghost_cov;
                    }

                    // 3. Turkish dot, same green
                    let dot_cx = 0.672;
                    let dot_cy = 0.682;
                    let dot_r = 0.078;
                    let dot_sdf = (u - dot_cx).hypot(v - dot_cy) - dot_r;
                    let dot_cov = ((-dot_sdf * s) + 0.5).clamp(0.0, 1.0);
                    if dot_cov > 0.0 {
                        let sheen = ((dot_cx - u) + (dot_cy - v)).clamp(-0.08, 0.08) * 90.0;
                        let dr = (185.0 + sheen).clamp(0.0, 255.0);
                        let dg = (238.0 + sheen * 0.65).clamp(0.0, 255.0);
                        let db = (31.0 + sheen * 0.45).clamp(0.0, 255.0);
                        r = r * (1.0 - dot_cov) + dr * dot_cov;
                        g = g * (1.0 - dot_cov) + dg * dot_cov;
                        b = b * (1.0 - dot_cov) + db * dot_cov;
                    }

                    acc_r += r * bg_cov;
                    acc_g += g * bg_cov;
                    acc_b += b * bg_cov;
                    acc_a += bg_cov;
                }
            }

            let a = (acc_a * inv_n).clamp(0.0, 1.0);
            let idx = ((y * size + x) * 4) as usize;
            if a > 0.001 {
                rgba[idx] = (acc_r / acc_a).round().clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = (acc_g / acc_a).round().clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = (acc_b / acc_a).round().clamp(0.0, 255.0) as u8;
                rgba[idx + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    encode_rgba_png(size, size, &rgba)
}

/// The strokes of the emblem without their ground, black on transparent.
fn render_menu_bar_png(size: u32) -> Vec<u8> {
    let s = size as f32;
    // The part of the emblem the strokes are in, with a little air around them.
    let (left, top, side) = (0.225, 0.225, 0.57);
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let u = left + side * (x as f32 + 0.5) / s;
            let v = top + side * (y as f32 + 0.5) / s;
            let strokes = [
                sd_rounded_box(u, v, 0.335, 0.510, 0.062, 0.245, 0.044),
                sd_rounded_box(u, v, 0.512, 0.322, 0.238, 0.058, 0.044),
                sd_rounded_box(u, v, 0.578, 0.510, 0.118, 0.052, 0.044),
                (u - 0.672).hypot(v - 0.682) - 0.078,
            ];
            let nearest = strokes.into_iter().fold(f32::MAX, f32::min);
            let covered = (0.5 - nearest * s / side).clamp(0.0, 1.0);
            rgba[((y * size + x) * 4 + 3) as usize] = (covered * 255.0).round() as u8;
        }
    }
    encode_rgba_png(size, size, &rgba)
}

/// Encodes an RGBA8 image into a valid PNG using stored (uncompressed) zlib blocks — zero crates!
fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() + 256);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    write_png_chunk(&mut out, b"IHDR", &ihdr);

    // Raw scanlines with filter byte 0
    let row_bytes = (width * 4) as usize;
    let mut raw = Vec::with_capacity(height as usize * (1 + row_bytes));
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }

    // Zlib stream: CMF=0x78, FLG=0x01 + uncompressed DEFLATE blocks (max 65535 bytes each) + Adler-32
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65535);
        let is_final = if offset + chunk_len >= raw.len() { 1u8 } else { 0u8 };
        zlib.push(is_final);
        let len16 = chunk_len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut crc_buf = Vec::with_capacity(4 + data.len());
    crc_buf.extend_from_slice(tag);
    crc_buf.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn build_ico(entries: &[(u32, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // type = icon
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    let mut data_off = 6 + entries.len() * 16;
    for &(dim, png) in entries {
        let d = if dim >= 256 { 0u8 } else { dim as u8 };
        out.push(d);
        out.push(d);
        out.push(0); // colors
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bpp
        out.extend_from_slice(&(png.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data_off as u32).to_le_bytes());
        data_off += png.len();
    }
    for &(_, png) in entries {
        out.extend_from_slice(png);
    }
    out
}

fn build_group_icon_dir(entries: &[(u32, u32, u16)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + entries.len() * 14);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for &(dim, byte_len, icon_id) in entries {
        let d = if dim >= 256 { 0u8 } else { dim as u8 };
        out.push(d);
        out.push(d);
        out.push(0);
        out.push(0);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&byte_len.to_le_bytes());
        out.extend_from_slice(&icon_id.to_le_bytes());
    }
    out
}

/// Builds a standard x86_64 COFF object file containing a single `.rsrc` section with
/// (type_id, name_id, payload) entries — natively linked by both `rust-lld` and MSVC `link.exe`.
fn build_x64_coff_rsrc(resources: &[(u32, u32, &[u8])]) -> Vec<u8> {
    use std::collections::BTreeMap;

    // Group by type_id -> sorted (name_id, data)
    let mut tree: BTreeMap<u32, Vec<(u32, &[u8])>> = BTreeMap::new();
    for &(ty, id, data) in resources {
        tree.entry(ty).or_default().push((id, data));
    }
    for list in tree.values_mut() {
        list.sort_by_key(|(id, _)| *id);
    }

    let n_types = tree.len();
    let total_items: usize = tree.values().map(Vec::len).sum();

    // Compute exact section layout inside `.rsrc`:
    // Level 1 (Type directory): 16 + 8 * n_types
    let l1_size = 16 + 8 * n_types;
    // Level 2 (ID directories, one per type): each 16 + 8 * list.len()
    let mut l2_offsets = Vec::with_capacity(n_types);
    let mut cursor = l1_size;
    for list in tree.values() {
        l2_offsets.push(cursor);
        cursor += 16 + 8 * list.len();
    }
    // Level 3 (Language directories, 1 entry = lang 0x0409 per item): 24 bytes each
    let l3_base = cursor;
    cursor += total_items * 24;
    // Data entries (16 bytes each)
    let data_entry_base = cursor;
    cursor += total_items * 16;
    // Align payloads to 8 bytes
    while !cursor.is_multiple_of(8) {
        cursor += 1;
    }
    let payload_base = cursor;

    let mut rsrc = Vec::with_capacity(payload_base + 4096);
    let mut reloc_offsets: Vec<u32> = Vec::with_capacity(total_items);

    // Write Level 1 directory
    write_dir_header(&mut rsrc, n_types as u16);
    for (ti, &ty_id) in tree.keys().enumerate() {
        rsrc.extend_from_slice(&ty_id.to_le_bytes());
        rsrc.extend_from_slice(&(0x8000_0000u32 | (l2_offsets[ti] as u32)).to_le_bytes());
    }

    // Write Level 2 directories
    let mut item_idx = 0usize;
    for list in tree.values() {
        write_dir_header(&mut rsrc, list.len() as u16);
        for &(res_id, _) in list {
            let l3_off = l3_base + item_idx * 24;
            rsrc.extend_from_slice(&res_id.to_le_bytes());
            rsrc.extend_from_slice(&(0x8000_0000u32 | (l3_off as u32)).to_le_bytes());
            item_idx += 1;
        }
    }

    // Write Level 3 directories (lang = 0x0409 / neutral 0x0000)
    for i in 0..total_items {
        write_dir_header(&mut rsrc, 1);
        let de_off = data_entry_base + i * 16;
        rsrc.extend_from_slice(&0x0000_0409u32.to_le_bytes());
        rsrc.extend_from_slice(&(de_off as u32).to_le_bytes());
    }

    // Compute aligned payload offsets and write IMAGE_RESOURCE_DATA_ENTRY records
    let mut payloads: Vec<(u32, &[u8])> = Vec::with_capacity(total_items);
    let mut p_cur = payload_base;
    for list in tree.values() {
        for &(_, data) in list {
            while !p_cur.is_multiple_of(8) {
                p_cur += 1;
            }
            payloads.push((p_cur as u32, data));
            p_cur += data.len();
        }
    }

    for &(p_off, data) in &payloads {
        // Record relocation site for OffsetToData (IMAGE_REL_AMD64_ADDR32NB)
        reloc_offsets.push(rsrc.len() as u32);
        rsrc.extend_from_slice(&p_off.to_le_bytes()); // OffsetToData (relative to .rsrc)
        rsrc.extend_from_slice(&(data.len() as u32).to_le_bytes()); // Size
        rsrc.extend_from_slice(&0u32.to_le_bytes()); // CodePage
        rsrc.extend_from_slice(&0u32.to_le_bytes()); // Reserved
    }

    // Write aligned payloads
    for &(p_off, data) in &payloads {
        while rsrc.len() < p_off as usize {
            rsrc.push(0);
        }
        rsrc.extend_from_slice(data);
    }
    while rsrc.len() % 8 != 0 {
        rsrc.push(0);
    }

    // Assemble x86_64 COFF object: Header (20) + SectionHdr (40) + RawData + Relocs + SymTab (18) + StrTab (4)
    let raw_ptr = 60u32;
    let reloc_ptr = raw_ptr + rsrc.len() as u32;
    let sym_ptr = reloc_ptr + (reloc_offsets.len() * 10) as u32;

    let mut obj = Vec::with_capacity(sym_ptr as usize + 32);
    // COFF File Header (20 bytes)
    obj.extend_from_slice(&0x8664u16.to_le_bytes()); // IMAGE_FILE_MACHINE_AMD64
    obj.extend_from_slice(&1u16.to_le_bytes());      // NumberOfSections
    obj.extend_from_slice(&0u32.to_le_bytes());      // TimeDateStamp
    obj.extend_from_slice(&sym_ptr.to_le_bytes());   // PointerToSymbolTable
    obj.extend_from_slice(&1u32.to_le_bytes());      // NumberOfSymbols
    obj.extend_from_slice(&0u16.to_le_bytes());      // SizeOfOptionalHeader
    obj.extend_from_slice(&0u16.to_le_bytes());      // Characteristics

    // Section Header `.rsrc` (40 bytes)
    obj.extend_from_slice(b".rsrc\0\0\0");
    obj.extend_from_slice(&0u32.to_le_bytes());                   // VirtualSize
    obj.extend_from_slice(&0u32.to_le_bytes());                   // VirtualAddress
    obj.extend_from_slice(&(rsrc.len() as u32).to_le_bytes());    // SizeOfRawData
    obj.extend_from_slice(&raw_ptr.to_le_bytes());                // PointerToRawData
    obj.extend_from_slice(&reloc_ptr.to_le_bytes());              // PointerToRelocations
    obj.extend_from_slice(&0u32.to_le_bytes());                   // PointerToLinenumbers
    obj.extend_from_slice(&(reloc_offsets.len() as u16).to_le_bytes()); // NumberOfRelocations
    obj.extend_from_slice(&0u16.to_le_bytes());                   // NumberOfLinenumbers
    obj.extend_from_slice(&0x4000_0040u32.to_le_bytes());         // CNT_INITIALIZED_DATA | MEM_READ

    // Raw `.rsrc` data
    obj.extend_from_slice(&rsrc);

    // Relocations (10 bytes each): Type = 3 (IMAGE_REL_AMD64_ADDR32NB) against symbol 0 (`.rsrc`)
    for &va in &reloc_offsets {
        obj.extend_from_slice(&va.to_le_bytes());
        obj.extend_from_slice(&0u32.to_le_bytes()); // SymbolTableIndex = 0 (.rsrc)
        obj.extend_from_slice(&3u16.to_le_bytes()); // IMAGE_REL_AMD64_ADDR32NB
    }

    // Symbol 0: `.rsrc` section symbol (18 bytes)
    obj.extend_from_slice(b".rsrc\0\0\0");
    obj.extend_from_slice(&0u32.to_le_bytes()); // Value
    obj.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber = 1
    obj.extend_from_slice(&0u16.to_le_bytes()); // Type
    obj.push(3u8);                              // IMAGE_SYM_CLASS_STATIC
    obj.push(0u8);                              // NumberOfAuxSymbols

    // Empty COFF string table (4 bytes)
    obj.extend_from_slice(&4u32.to_le_bytes());
    obj
}

fn write_dir_header(buf: &mut Vec<u8>, id_entries: u16) {
    buf.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    buf.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    buf.extend_from_slice(&0u16.to_le_bytes()); // MajorVersion
    buf.extend_from_slice(&0u16.to_le_bytes()); // MinorVersion
    buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfNamedEntries
    buf.extend_from_slice(&id_entries.to_le_bytes()); // NumberOfIdEntries
}
