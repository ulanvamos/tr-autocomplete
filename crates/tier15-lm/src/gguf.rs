//! Zero-copy `memmap2` GGUF v2/v3 parser supporting `F32`, `F16`, and `Q8_0` tensors
//! plus embedded tokenizer metadata (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// Errors raised while parsing or validating a GGUF model bundle.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF file: {0}")]
    Format(String),
    #[error("missing required metadata key '{0}'")]
    MissingMetadata(String),
    #[error("missing required tensor '{0}'")]
    MissingTensor(String),
    #[error("unsupported tensor quantization type {0} for '{1}'")]
    UnsupportedDtype(u32, String),
}

/// Supported GGML tensor element / block quantization types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlDtype {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
}

impl GgmlDtype {
    fn from_u32(v: u32, name: &str) -> Result<Self, GgufError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            other => Err(GgufError::UnsupportedDtype(other, name.to_string())),
        }
    }

    /// Bytes per block and elements per block.
    #[inline]
    pub const fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (4, 1),
            Self::F16 => (2, 1),
            Self::Q8_0 => (34, 32), // 2-byte f16 scale + 32 x i8 quants
        }
    }
}

/// Metadata value stored in a GGUF header.
#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StringArray(Vec<String>),
    I32Array(Vec<i32>),
    F32Array(Vec<f32>),
    OtherArray,
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u32().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<&[String]> {
        match self {
            Self::StringArray(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor inside the GGUF data section.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>, // GGML order: dims[0] is innermost (columns / ne0), dims[1] is rows (ne1)
    pub dtype: GgmlDtype,
    pub data_offset: usize,
    pub byte_len: usize,
}

/// Memory-mapped GGUF archive exposing metadata and zero-copy tensor byte slices.
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    data_start: usize,
}

impl GgufFile {
    /// Opens and memory-maps a `.gguf` file on disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        // SAFETY: The GGUF file is read-only and immutable during model lifetime.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap)
    }

    fn from_mmap(mmap: Mmap) -> Result<Self, GgufError> {
        let mut r = ByteReader::new(&mmap);
        let magic = r.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::Format("bad GGUF magic header".into()));
        }
        let version = r.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::Format(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = r.read_u64()? as usize;
        let kv_count = r.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let val_type = r.read_u32()?;
            let val = read_metadata_value(&mut r, val_type)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetadataValue::as_usize)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.read_u64()? as usize);
            }
            let raw_dtype = r.read_u32()?;
            let dtype = GgmlDtype::from_u32(raw_dtype, &name)?;
            let rel_offset = r.read_u64()? as usize;

            let n_elems: usize = dims.iter().copied().product::<usize>().max(1);
            let (block_bytes, block_elems) = dtype.block_layout();
            if !n_elems.is_multiple_of(block_elems) {
                return Err(GgufError::Format(format!(
                    "tensor '{name}' element count {n_elems} not divisible by block size {block_elems}"
                )));
            }
            let byte_len = (n_elems / block_elems) * block_bytes;
            raw_tensors.push((name, dims, dtype, rel_offset, byte_len));
        }

        let pos = r.pos;
        let data_start = (pos + alignment - 1) & !(alignment - 1);
        let mut tensors = HashMap::with_capacity(tensor_count);
        for (name, dims, dtype, rel_offset, byte_len) in raw_tensors {
            let data_offset = data_start
                .checked_add(rel_offset)
                .ok_or_else(|| GgufError::Format(format!("offset overflow for '{name}'")))?;
            let end = data_offset
                .checked_add(byte_len)
                .ok_or_else(|| GgufError::Format(format!("size overflow for '{name}'")))?;
            if end > mmap.len() {
                return Err(GgufError::Format(format!(
                    "tensor '{name}' exceeds file size ({end} > {})",
                    mmap.len()
                )));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    data_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_start,
        })
    }

    pub fn data_start(&self) -> usize {
        self.data_start
    }

    /// Returns a zero-copy byte slice directly from the memory-mapped GGUF buffer.
    #[inline]
    pub fn raw_slice(&self, offset: usize, len: usize) -> &[u8] {
        &self.mmap[offset..offset + len]
    }

    pub fn meta_u32(&self, key: &str) -> Result<u32, GgufError> {
        self.metadata
            .get(key)
            .and_then(MetadataValue::as_u32)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))
    }

    pub fn meta_usize(&self, key: &str) -> Result<usize, GgufError> {
        self.meta_u32(key).map(|v| v as usize)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(MetadataValue::as_f32)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(MetadataValue::as_str)
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, GgufError> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), GgufError> {
        let info = self.tensor_info(name)?;
        Ok((
            info,
            &self.mmap[info.data_offset..info.data_offset + info.byte_len],
        ))
    }

    /// Reads an F32 or F16 1D vector tensor (such as RMSNorm weights) into a `Vec<f32>`.
    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let (info, bytes) = self.tensor_bytes(name)?;
        match info.dtype {
            GgmlDtype::F32 => {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            }
            GgmlDtype::F16 => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                Ok(out)
            }
            GgmlDtype::Q8_0 => {
                let mut out = Vec::with_capacity((bytes.len() / 34) * 32);
                for blk in bytes.chunks_exact(34) {
                    let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for &q in &blk[2..34] {
                        out.push((q as i8) as f32 * scale);
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Exact IEEE-754 binary16 (`f16`) to `f32` conversion (handles normals, subnormals, zero, inf/nan).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (frac << 13))
    }
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GgufError::Format("reader overflow".into()))?;
        if end > self.buf.len() {
            return Err(GgufError::Format("unexpected EOF in GGUF header".into()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn read_i16(&mut self) -> Result<i16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }
    fn read_u32(&mut self) -> Result<u32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_i32(&mut self) -> Result<i32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_u64(&mut self) -> Result<u64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_i64(&mut self) -> Result<i64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_f32(&mut self) -> Result<f32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_f64(&mut self) -> Result<f64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_string(&mut self) -> Result<String, GgufError> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn read_metadata_value(r: &mut ByteReader<'_>, val_type: u32) -> Result<MetadataValue, GgufError> {
    match val_type {
        0 => Ok(MetadataValue::U8(r.read_u8()?)),
        1 => Ok(MetadataValue::I8(r.read_i8()?)),
        2 => Ok(MetadataValue::U16(r.read_u16()?)),
        3 => Ok(MetadataValue::I16(r.read_i16()?)),
        4 => Ok(MetadataValue::U32(r.read_u32()?)),
        5 => Ok(MetadataValue::I32(r.read_i32()?)),
        6 => Ok(MetadataValue::F32(r.read_f32()?)),
        7 => Ok(MetadataValue::Bool(r.read_u8()? != 0)),
        8 => Ok(MetadataValue::String(r.read_string()?)),
        9 => {
            let elem_type = r.read_u32()?;
            let len = r.read_u64()? as usize;
            match elem_type {
                8 => {
                    let mut arr = Vec::with_capacity(len);
                    for _ in 0..len {
                        arr.push(r.read_string()?);
                    }
                    Ok(MetadataValue::StringArray(arr))
                }
                5 => {
                    let mut arr = Vec::with_capacity(len);
                    for _ in 0..len {
                        arr.push(r.read_i32()?);
                    }
                    Ok(MetadataValue::I32Array(arr))
                }
                6 => {
                    let mut arr = Vec::with_capacity(len);
                    for _ in 0..len {
                        arr.push(r.read_f32()?);
                    }
                    Ok(MetadataValue::F32Array(arr))
                }
                other => {
                    for _ in 0..len {
                        let _ = read_metadata_value(r, other)?;
                    }
                    Ok(MetadataValue::OtherArray)
                }
            }
        }
        10 => Ok(MetadataValue::U64(r.read_u64()?)),
        11 => Ok(MetadataValue::I64(r.read_i64()?)),
        12 => Ok(MetadataValue::F64(r.read_f64()?)),
        other => Err(GgufError::Format(format!(
            "unknown GGUF metadata value type {other}"
        ))),
    }
}
