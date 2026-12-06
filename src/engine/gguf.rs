// Minimal GGUF v3 reader + Q8_0 dequantization for the native GLM-OCR engine.
// Only what we need: metadata KV, tensor table, and dequant to f32/f16.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

/// ggml tensor type ids (subset used by GLM-OCR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlDType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q6_K = 14,
    BF16 = 30,
}

impl GgmlDType {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => GgmlDType::F32,
            1 => GgmlDType::F16,
            2 => GgmlDType::Q4_0,
            3 => GgmlDType::Q4_1,
            6 => GgmlDType::Q5_0,
            7 => GgmlDType::Q5_1,
            8 => GgmlDType::Q8_0,
            14 => GgmlDType::Q6_K,
            30 => GgmlDType::BF16,
            other => bail!("unsupported ggml dtype {}", other),
        })
    }

    /// Bytes per block, and elements per block (block quantization).
    pub fn block_layout(self) -> (usize, usize) {
        match self {
            GgmlDType::F32 => (4, 1),
            GgmlDType::F16 => (2, 1),
            GgmlDType::BF16 => (2, 1),
            GgmlDType::Q8_0 => (34, 32), // 2-byte f16 scale + 32 i8
            GgmlDType::Q4_0 => (18, 32),
            GgmlDType::Q6_K => (256, 256),
            _ => (0, 0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // ggml order: [ne0, ne1, ...] (row-major, ne0 fastest)
    pub dtype: GgmlDType,
    pub data_offset: u64, // relative to start of data section
    pub n_elems: usize,
    pub n_bytes: usize,
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8), I8(i8), U16(u16), I16(i16),
    U32(u32), I32(i32), U64(u64), I64(i64),
    F32(f32), F64(f64), Bool(bool), Str(String),
    Arr(Vec<MetaValue>),
}

pub struct GgufFile {
    pub version: u32,
    pub meta: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_by_name: HashMap<String, usize>,
    data: memmap2::Mmap,    // mapped file; tensors are sliced out of `data_section_start`
    data_section_start: u64, // absolute file offset of data section
}

struct Reader<'a> {
    f: &'a mut File,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Result<u8> { let mut b=[0u8;1]; self.f.read_exact(&mut b)?; Ok(b[0]) }
    fn i8(&mut self) -> Result<i8> { Ok(self.u8()? as i8) }
    fn u16(&mut self) -> Result<u16> { let mut b=[0u8;2]; self.f.read_exact(&mut b)?; Ok(u16::from_le_bytes(b)) }
    fn i16(&mut self) -> Result<i16> { Ok(self.u16()? as i16) }
    fn u32(&mut self) -> Result<u32> { let mut b=[0u8;4]; self.f.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn i32(&mut self) -> Result<i32> { Ok(self.u32()? as i32) }
    fn u64(&mut self) -> Result<u64> { let mut b=[0u8;8]; self.f.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn i64(&mut self) -> Result<i64> { Ok(self.u64()? as i64) }
    fn f32(&mut self) -> Result<f32> { let mut b=[0u8;4]; self.f.read_exact(&mut b)?; Ok(f32::from_le_bytes(b)) }
    fn f64(&mut self) -> Result<f64> { let mut b=[0u8;8]; self.f.read_exact(&mut b)?; Ok(f64::from_le_bytes(b)) }
    fn bool(&mut self) -> Result<bool> { Ok(self.u8()? != 0) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let mut b = vec![0u8; n];
        self.f.read_exact(&mut b)?;
        Ok(String::from_utf8(b).context("gguf string utf8")?)
    }
    fn value(&mut self, t: u32) -> Result<MetaValue> {
        Ok(match t {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.i8()?),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.i16()?),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.bool()?),
            8 => MetaValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n { v.push(self.value(et)?); }
                MetaValue::Arr(v)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.i64()?),
            12 => MetaValue::F64(self.f64()?),
            other => bail!("unknown gguf value type {}", other),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut r = Reader { f: &mut f };

        let mut magic = [0u8; 4];
        r.f.read_exact(&mut magic)?;
        if &magic != b"GGUF" { bail!("not a GGUF file (magic {:?})", magic); }
        let version = r.u32()?;
        if version != 3 && version != 2 { bail!("unsupported GGUF version {}", version); }
        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;

        let mut meta = HashMap::new();
        for _ in 0..kv_count {
            let k = r.string()?;
            let vt = r.u32()?;
            let v = r.value(vt)?;
            meta.insert(k, v);
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims { let d = r.u64()?; dims.push(d); n_elems *= d as usize; }
            let dtype = GgmlDType::from_u32(r.u32()?)?;
            let off = r.u64()?;
            let (bs, be) = dtype.block_layout();
            let n_bytes = if be <= 1 { n_elems * bs } else { (n_elems / be) * bs };
            tensors.push(TensorInfo { name, dims, dtype, data_offset: off, n_elems, n_bytes });
        }

        // alignment
        let alignment = match meta.get("general.alignment") {
            Some(MetaValue::U32(a)) => *a as u64,
            Some(MetaValue::U64(a)) => *a,
            _ => 32,
        };
        let header_end = r.f.stream_position()?;
        let data_section_start = (header_end + alignment - 1) / alignment * alignment;

        let total_data: u64 = tensors.iter().map(|t| (t.data_offset + t.n_bytes as u64)).max().unwrap_or(0);
        drop(r);
        // Map, do not read: a full copy of the 950 MB data section cost ~0.5 s at startup, and every
        // tensor is streamed once into VRAM anyway, so the page cache does the loading for free.
        let mm = unsafe { memmap2::Mmap::map(&f).with_context(|| format!("mmap {}", path.display()))? };
        anyhow::ensure!(
            mm.len() as u64 >= data_section_start + total_data,
            "gguf {} truncated: {} bytes, need {}",
            path.display(),
            mm.len(),
            data_section_start + total_data
        );

        let mut tensor_by_name = HashMap::new();
        for (i, t) in tensors.iter().enumerate() { tensor_by_name.insert(t.name.clone(), i); }

        Ok(Self { version, meta, tensors, tensor_by_name, data: mm, data_section_start })
    }

    pub fn meta_u32(&self, k: &str) -> Option<u32> {
        match self.meta.get(k) {
            Some(MetaValue::U32(v)) => Some(*v),
            Some(MetaValue::I32(v)) => Some(*v as u32),
            Some(MetaValue::U64(v)) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn meta_f32(&self, k: &str) -> Option<f32> {
        match self.meta.get(k) { Some(MetaValue::F32(v)) => Some(*v), Some(MetaValue::F64(v)) => Some(*v as f32), _ => None }
    }
    pub fn meta_str(&self, k: &str) -> Option<&str> {
        match self.meta.get(k) { Some(MetaValue::Str(s)) => Some(s.as_str()), _ => None }
    }
    pub fn meta_arr_i32(&self, k: &str) -> Option<Vec<i32>> {
        match self.meta.get(k) {
            Some(MetaValue::Arr(a)) => Some(a.iter().filter_map(|v| match v {
                MetaValue::I32(x) => Some(*x), MetaValue::U32(x) => Some(*x as i32), _ => None,
            }).collect()),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        let i = self.tensor_by_name.get(name).ok_or_else(|| anyhow!("tensor not found: {}", name))?;
        Ok(&self.tensors[*i])
    }

    fn raw(&self, t: &TensorInfo) -> &[u8] {
        let s = self.data_section_start as usize + t.data_offset as usize;
        &self.data[s..s + t.n_bytes]
    }

    /// Dequantize / read a tensor into f32 (row-major, dims order as stored: ne0 fastest).
    pub fn to_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let raw = self.raw(t);
        let mut out = vec![0f32; t.n_elems];
        match t.dtype {
            GgmlDType::F32 => {
                for (i, c) in raw.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            GgmlDType::F16 => {
                for (i, c) in raw.chunks_exact(2).enumerate() {
                    out[i] = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
            GgmlDType::BF16 => {
                for (i, c) in raw.chunks_exact(2).enumerate() {
                    let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                    out[i] = f32::from_bits(bits << 16);
                }
            }
            GgmlDType::Q8_0 => {
                // 34-byte blocks: f16 scale (LE) + 32 i8 quants
                let mut oi = 0usize;
                for b in raw.chunks_exact(34) {
                    let scale = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                    for j in 0..32 {
                        if oi >= out.len() { break; }
                        out[oi] = (b[2 + j] as i8 as f32) * scale;
                        oi += 1;
                    }
                }
            }
            other => bail!("to_f32: unsupported dtype {:?} for {}", other, name),
        }
        Ok(out)
    }

    /// Dequantize directly to f16 (for GPU upload).
    pub fn to_f16(&self, name: &str) -> Result<Vec<half::f16>> {
        let t = self.tensor(name)?;
        if t.dtype == GgmlDType::F16 {
            let raw = self.raw(t);
            return Ok(raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]])).collect());
        }
        Ok(self.to_f32(name)?.into_iter().map(half::f16::from_f32).collect())
    }

    /// Read a Q8_0 tensor in the de-interleaved layout the decode GEMV kernels want: one byte per
    /// quant (row-major) plus the per-32-element f16 scale array. Keeps the weight bytes at Q8 size
    /// on the GPU instead of the f16 dequantization, which is what single-token decode is bound by.
    pub fn to_q8(&self, name: &str) -> Result<Q8Data> {
        let t = self.tensor(name)?;
        anyhow::ensure!(t.dtype == GgmlDType::Q8_0, "to_q8: {} has dtype {:?}", name, t.dtype);
        let k = t.dims[0] as usize;
        anyhow::ensure!(k % 32 == 0 && t.n_elems % 32 == 0, "to_q8: {} (k={}, n={}) is not 32-block aligned", name, k, t.n_elems);
        let rows = t.n_elems / k;
        let raw = self.raw(t);
        let mut vals: Vec<i8> = vec![0; t.n_elems];
        let mut scales: Vec<u16> = Vec::with_capacity(t.n_elems / 32);
        {
            // Block copy, not a per-element push: the pack runs over ~1 GB of quants at load.
            let vb =
                unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, t.n_elems) };
            for (bi, b) in raw.chunks_exact(34).enumerate() {
                scales.push(u16::from_le_bytes([b[0], b[1]]));
                vb[bi * 32..bi * 32 + 32].copy_from_slice(&b[2..34]);
            }
        }
        Ok(Q8Data { vals, scales, rows, k })
    }
}

/// Q8_0 weights split into quants and scales (see [`GgufFile::to_q8`]).
pub struct Q8Data {
    pub vals: Vec<i8>,
    pub scales: Vec<u16>,
    pub rows: usize,
    pub k: usize,
}
