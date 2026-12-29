//! Clean, from-scratch GGUF (v2/v3) file parser using memory-mapped I/O.
//!
//! GGUF layout:
//!   1. Header: magic ("GGUF"), version (u32), tensor_count (u64), kv_count (u64)
//!   2. Metadata KV pairs (hyperparameters, tokenizer vocab/merges, etc.)
//!   3. Tensor descriptors (name, shape, ggml dtype, byte offset)
//!   4. Padding up to `general.alignment` (default 32 bytes)
//!   5. Raw tensor data blob (zero-copy via `memmap2::Mmap`)

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

/// Supported GGML tensor data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ3S,
    IQ2S,
    IQ4XS,
    IQ1M,
    MXFP4,
    Q2_0,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            8 => GgmlType::Q8_0,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            16 => GgmlType::IQ2XXS,
            17 => GgmlType::IQ2XS,
            18 => GgmlType::IQ3XXS,
            19 => GgmlType::IQ1S,
            21 => GgmlType::IQ3S,
            22 => GgmlType::IQ2S,
            23 => GgmlType::IQ4XS,
            29 => GgmlType::IQ1M,
            30 => GgmlType::BF16,
            39 => GgmlType::MXFP4,
            42 => GgmlType::Q2_0,
            other => GgmlType::Other(other),
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q8_0 => 8,
            GgmlType::Q2K => 10,
            GgmlType::Q3K => 11,
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            GgmlType::IQ2XXS => 16,
            GgmlType::IQ2XS => 17,
            GgmlType::IQ3XXS => 18,
            GgmlType::IQ1S => 19,
            GgmlType::IQ3S => 21,
            GgmlType::IQ2S => 22,
            GgmlType::IQ4XS => 23,
            GgmlType::IQ1M => 29,
            GgmlType::BF16 => 30,
            GgmlType::MXFP4 => 39,
            GgmlType::Q2_0 => 42,
            GgmlType::Other(v) => v,
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 1,
            GgmlType::Q8_0 => 32,
            GgmlType::Q2_0 => 64,
            GgmlType::MXFP4 => 32,
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ3XXS
            | GgmlType::IQ1S
            | GgmlType::IQ3S
            | GgmlType::IQ2S
            | GgmlType::IQ4XS
            | GgmlType::IQ1M => 256,
            GgmlType::Other(_) => 1,
        }
    }

    pub fn type_size_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::BF16 => 2,
            GgmlType::Q8_0 => 34,
            GgmlType::Q2_0 => 18,
            GgmlType::Q2K => 84,
            GgmlType::Q3K => 110,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::IQ2XXS => 66,
            GgmlType::IQ2XS => 74,
            GgmlType::IQ2S => 82,
            GgmlType::IQ3XXS => 98,
            GgmlType::IQ3S => 110,
            GgmlType::IQ4XS => 136,
            GgmlType::IQ1S => 50,
            GgmlType::IQ1M => 56,
            GgmlType::MXFP4 => 17,
            GgmlType::Other(_) => 0,
        }
    }
}

/// Dynamic metadata value stored in a GGUF header.
#[derive(Debug, Clone)]
#[allow(dead_code)]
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
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            MetadataValue::U32(v) => Some(v),
            MetadataValue::I32(v) if v >= 0 => Some(v as u32),
            MetadataValue::U64(v) => u32::try_from(v).ok(),
            MetadataValue::I64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            MetadataValue::U32(v) => Some(v as usize),
            MetadataValue::I32(v) if v >= 0 => Some(v as usize),
            MetadataValue::U64(v) => Some(v as usize),
            MetadataValue::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetadataValue::F32(v) => Some(v),
            MetadataValue::F64(v) => Some(v as f32),
            MetadataValue::U32(v) => Some(v as f32),
            MetadataValue::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetadataValue::Bool(v) => Some(v),
            MetadataValue::U8(v) => Some(v != 0),
            MetadataValue::U32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            MetadataValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor inside the GGUF file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension order: `dims[0]` is the innermost (contiguous) dimension.
    /// For a 2D linear weight matrix, `dims = [in_features, out_features]`.
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: usize,
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn byte_size(&self) -> usize {
        let n = self.num_elements();
        let bs = self.dtype.block_size();
        assert!(
            n % bs == 0,
            "tensor {} has {} elems, not divisible by block size {}",
            self.name,
            n,
            bs
        );
        (n / bs) * self.dtype.type_size_bytes()
    }
}

/// Memory-mapped GGUF file handle.
#[allow(dead_code)]
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: usize,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("failed to mmap {}: {e}", path.as_ref().display()))?;

        let mut r = ByteReader::new(&mmap);

        let magic = r.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(format!("invalid GGUF magic: {:?}", magic));
        }

        let version = r.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version: {version}"));
        }

        let tensor_count = r.read_u64()? as usize;
        let kv_count = r.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let vtype = r.read_u32()?;
            let val = read_metadata_value(&mut r, vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.read_u64()? as usize);
            }
            let dtype = GgmlType::from_u32(r.read_u32()?);
            let offset = r.read_u64()? as usize;

            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32);

        let data_offset = align_up(r.pos, alignment);

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            tensor_order,
            data_offset,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor in GGUF: {name}"))
    }

    /// Total file length in bytes (the mapping covers the whole file).
    pub fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = self.data_offset + info.offset;
        let end = start + info.byte_size();
        &self.mmap[start..end]
    }

    #[allow(dead_code)]
    pub fn get_u32(&self, key: &str) -> Result<u32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_u32())
            .ok_or_else(|| format!("missing or invalid u32 metadata key: {key}"))
    }

    pub fn get_usize(&self, key: &str) -> Result<usize, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("missing or invalid usize metadata key: {key}"))
    }

    pub fn get_f32(&self, key: &str) -> Result<f32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("missing or invalid f32 metadata key: {key}"))
    }

    pub fn get_str(&self, key: &str) -> Result<&str, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("missing or invalid string metadata key: {key}"))
    }

    pub fn get_bool_or(&self, key: &str, default: bool) -> bool {
        self.metadata
            .get(key)
            .and_then(|v| v.as_bool())
            .unwrap_or(default)
    }

    pub fn get_u32_array(&self, key: &str) -> Result<Vec<u32>, String> {
        let arr = self
            .metadata
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing or invalid array metadata key: {key}"))?;
        arr.iter()
            .map(|v| {
                v.as_u32()
                    .ok_or_else(|| format!("non-u32 element in metadata array {key}"))
            })
            .collect()
    }

    pub fn get_usize_array(&self, key: &str) -> Result<Vec<usize>, String> {
        let arr = self
            .metadata
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing or invalid array metadata key: {key}"))?;
        arr.iter()
            .map(|v| {
                v.as_usize()
                    .ok_or_else(|| format!("invalid usize element in metadata array {key}"))
            })
            .collect()
    }

    pub fn get_bool_array(&self, key: &str) -> Result<Vec<bool>, String> {
        let arr = self
            .metadata
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing or invalid array metadata key: {key}"))?;
        arr.iter()
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| format!("non-bool element in metadata array {key}"))
            })
            .collect()
    }

    pub fn get_string_array(&self, key: &str) -> Result<Vec<String>, String> {
        let arr = self
            .metadata
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing or invalid array metadata key: {key}"))?;
        arr.iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| format!("non-string element in metadata array {key}"))
            })
            .collect()
    }
}

fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return offset;
    }
    (offset + alignment - 1) & !(alignment - 1)
}

fn read_metadata_value(r: &mut ByteReader<'_>, vtype: u32) -> Result<MetadataValue, String> {
    match vtype {
        0 => Ok(MetadataValue::U8(r.read_u8()?)),
        1 => Ok(MetadataValue::I8(r.read_u8()? as i8)),
        2 => Ok(MetadataValue::U16(r.read_u16()?)),
        3 => Ok(MetadataValue::I16(r.read_u16()? as i16)),
        4 => Ok(MetadataValue::U32(r.read_u32()?)),
        5 => Ok(MetadataValue::I32(r.read_u32()? as i32)),
        6 => Ok(MetadataValue::F32(f32::from_bits(r.read_u32()?))),
        7 => Ok(MetadataValue::Bool(r.read_u8()? != 0)),
        8 => Ok(MetadataValue::String(r.read_string()?)),
        9 => {
            let elem_type = r.read_u32()?;
            let len = r.read_u64()? as usize;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_metadata_value(r, elem_type)?);
            }
            Ok(MetadataValue::Array(items))
        }
        10 => Ok(MetadataValue::U64(r.read_u64()?)),
        11 => Ok(MetadataValue::I64(r.read_u64()? as i64)),
        12 => Ok(MetadataValue::F64(f64::from_bits(r.read_u64()?))),
        other => Err(format!("unknown GGUF metadata value type: {other}")),
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "unexpected EOF reading {n} bytes at offset {}",
                self.pos
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        // Tokenizer strings can occasionally contain non-UTF8 byte tokens in some GGUFs,
        // so lossy conversion is safer for general keys; raw bytes are preserved where needed.
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}
