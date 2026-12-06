// Native CogViT (GLM-4V vision encoder) + glm4v projector, on CUDA.
// Semantics were validated node-by-node against llama.cpp's clip graph (see project memory
// `reference-clip-vision-oracle`): patch_embed, per-head QK RMS-norm, 2D vision RoPE, full MHA,
// SwiGLU FFN, 2x2 patch merger, FC + LayerNorm + gelu_erf + SwiGLU FFN projector.
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use half::f16;

use crate::engine::gguf::GgufFile;
use crate::engine::gpu::{blas_gemm, blas_gemm_sb, blas_gemm_sb_ta, LtGemms};
use crate::engine::gpu::kernels::{KERNELS, KERNEL_NAMES};

pub const VIS_HIDDEN: usize = 1024;
pub const VIS_NH: usize = 16;
pub const VIS_HD: usize = 64;
pub const VIS_FF: usize = 4096;
pub const VIS_NL: usize = 24;
pub const VIS_PROJ: usize = 1536;
pub const VIS_MM_FF: usize = 4608;
pub const VIS_PATCH: usize = 14;
/// Query rows per cuBLAS attention chunk; bounds the score tile to 16*QC*n_tok f16.
pub const QC: usize = 1024;
pub const VIS_EPS: f32 = 1e-5;
pub const VIS_THETA: f32 = 10000.0;
const MEAN: [f32; 3] = [0.48145467, 0.45782754, 0.40821072];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const MIN_PIX: usize = 3136;
const MAX_PIX: usize = 3_211_264;   // 4096 merged tokens x (14*14*2*2) px

/// How many captured encode graphs to keep. They are keyed by patch grid, so a batch of
/// differently-sized images needs one graph per distinct grid; the old limit of 16 made every
/// further image re-run eagerly and re-capture. `VGRAPHS` overrides.
fn graph_cap() -> usize {
    std::env::var("VGRAPHS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
        .max(1)
}

/// mtmd smart_resize: round both sides to a multiple of 28, then clamp total pixels.
pub fn smart_size(iw: usize, ih: usize) -> (usize, usize) {
    let f = 28.0f32;
    let (wi, hi) = (iw as f32, ih as f32);
    let mut w = (wi / f).round() * f;
    let mut h = (hi / f).round() * f;
    if w * h > MAX_PIX as f32 {
        // mtmd scales the ORIGINAL pixel area by beta and floors each side onto the 28 grid
        let beta = (wi * hi / MAX_PIX as f32).sqrt();
        w = ((wi / beta) / f).floor() * f;
        h = ((hi / beta) / f).floor() * f;
    }
    if w * h < MIN_PIX as f32 {
        let beta = (MIN_PIX as f32 / (w * h)).sqrt();
        w = ((wi * beta) / f).ceil() * f;
        h = ((hi * beta) / f).ceil() * f;
    }
    (w.max(f) as usize, h.max(f) as usize)
}

/// mtmd's resize_bicubic (ViT.cpp-derived; no half-pixel centers, u8 round per output pixel).
pub fn resize_bicubic(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    #[inline]
    fn cl(v: i32, hi: i32) -> usize { v.clamp(0, hi) as usize }
    let mut out = vec![0u8; dw * dh * 3];
    let tx = sw as f32 / dw as f32;
    let ty = sh as f32 / dh as f32;
    let at = |row: usize, col: usize, k: usize| src[(row * sw + col) * 3 + k] as f32;
    for i in 0..dh {
        for j in 0..dw {
            let x = (tx * j as f32) as i32;
            let y = (ty * i as f32) as i32;
            let dx = tx * j as f32 - x as f32;
            let dy = ty * i as f32 - y as f32;
            for kk in 0..3usize {
                let mut c = [0f32; 4];
                for jj in 0..4usize {
                    let row = cl(y - 1 + jj as i32, sh as i32 - 1);
                    let p1 = at(row, cl(x, sw as i32 - 1), kk);
                    let d0 = at(row, cl(x - 1, sw as i32 - 1), kk) - p1;
                    let d2 = at(row, cl(x + 1, sw as i32 - 1), kk) - p1;
                    let d3 = at(row, cl(x + 2, sw as i32 - 1), kk) - p1;
                    let a1 = -1.0 / 3.0 * d0 + d2 - 1.0 / 6.0 * d3;
                    let a2 = 0.5 * d0 + 0.5 * d2;
                    let a3 = -1.0 / 6.0 * d0 - 0.5 * d2 + 1.0 / 6.0 * d3;
                    c[jj] = p1 + a1 * dx + a2 * dx * dx + a3 * dx * dx * dx;
                }
                let d0 = c[0] - c[1]; let d2 = c[2] - c[1]; let d3 = c[3] - c[1];
                let a1 = -1.0 / 3.0 * d0 + d2 - 1.0 / 6.0 * d3;
                let a2 = 0.5 * d0 + 0.5 * d2;
                let a3 = -1.0 / 6.0 * d0 - 0.5 * d2 + 1.0 / 6.0 * d3;
                let cc = c[1] + a1 * dy + a2 * dy * dy + a3 * dy * dy * dy;
                out[(i * dw + j) * 3 + kk] = cc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// mtmd's resize_bilinear: corner-aligned ratios (src-1)/(dst-1), truncating u8 cast.
pub fn resize_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let xr = if dw > 1 { (sw - 1) as f32 / (dw - 1) as f32 } else { 0.0 };
    let yr = if dh > 1 { (sh - 1) as f32 / (dh - 1) as f32 } else { 0.0 };
    for y in 0..dh {
        for x in 0..dw {
            let px = x as f32 * xr; let py = y as f32 * yr;
            let x0 = (px as usize).min(sw - 1); let y0 = (py as usize).min(sh - 1);
            let x1 = (x0 + 1).min(sw - 1); let y1 = (y0 + 1).min(sh - 1);
            let xf = px - x0 as f32; let yf = py - y0 as f32;
            for c in 0..3 {
                let a = src[(y0 * sw + x0) * 3 + c] as f32;
                let b = src[(y0 * sw + x1) * 3 + c] as f32;
                let d = src[(y1 * sw + x0) * 3 + c] as f32;
                let e = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = a + (b - a) * xf; let bot = d + (e - d) * xf;
                out[(y * dw + x) * 3 + c] = (top + (bot - top) * yf) as u8;
            }
        }
    }
    out
}

/// Bilinear with half-pixel centers (OpenCV/PIL convention) — the other common mtmd variant.
pub fn resize_bilinear_center(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let py = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = py.floor() as usize; let y1 = (y0 + 1).min(sh - 1); let y0 = y0.min(sh - 1);
        let yf = py - y0 as f32;
        for x in 0..dw {
            let px = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = px.floor() as usize; let x1 = (x0 + 1).min(sw - 1); let x0 = x0.min(sw - 1);
            let xf = px - x0 as f32;
            for c in 0..3 {
                let a = src[(y0 * sw + x0) * 3 + c] as f32;
                let b = src[(y0 * sw + x1) * 3 + c] as f32;
                let d = src[(y1 * sw + x0) * 3 + c] as f32;
                let e = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = a + (b - a) * xf; let bot = d + (e - d) * xf;
                out[(y * dw + x) * 3 + c] = (top + (bot - top) * yf).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Generic bilinear: ratio chosen by caller; `round` selects nearest vs truncating u8 cast.
fn bilinear_gen(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, minus1: bool, round: bool) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let xr = if dw > 1 && minus1 { (sw - 1) as f32 / (dw - 1) as f32 } else { sw as f32 / dw as f32 };
    let yr = if dh > 1 && minus1 { (sh - 1) as f32 / (dh - 1) as f32 } else { sh as f32 / dh as f32 };
    for y in 0..dh {
        let py = y as f32 * yr;
        let y0 = (py as usize).min(sh - 1); let y1 = (y0 + 1).min(sh - 1); let yf = py - y0 as f32;
        for x in 0..dw {
            let px = x as f32 * xr;
            let x0 = (px as usize).min(sw - 1); let x1 = (x0 + 1).min(sw - 1); let xf = px - x0 as f32;
            for c in 0..3 {
                let a = src[(y0 * sw + x0) * 3 + c] as f32;
                let b = src[(y0 * sw + x1) * 3 + c] as f32;
                let d = src[(y1 * sw + x0) * 3 + c] as f32;
                let e = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = a + (b - a) * xf; let bot = d + (e - d) * xf;
                let v = top + (bot - top) * yf;
                out[(y * dw + x) * 3 + c] = if round { v.round().clamp(0.0, 255.0) as u8 } else { v as u8 };
            }
        }
    }
    out
}

/// mtmd's full resize: aspect-preserving scale to fit the target, then center-pad with
/// hparams.image_pad_color (black). Padding is applied BEFORE normalization, so the border
/// pixels are (0-mean)/std, not 0.
pub fn preprocess(rgb: &[u8], sw: usize, sh: usize) -> (Vec<f32>, usize, usize) {
    let (w, h) = smart_size(sw, sh);
    // mtmd's resize_bilinear is used WITHOUT distorting the aspect ratio: it scales by
    // min(w/sw, h/sh), then letterboxes the result with black to (w, h). VIS_PAD=0 stretches
    // instead, which visibly mis-frames images whose aspect changes (code: 0.811 -> 0.792).
    let stretch = std::env::var("VIS_PAD").map(|v| v == "0").unwrap_or(false);
    let sc = (w as f32 / sw as f32).min(h as f32 / sh as f32);
    let (nw, nh) = if stretch { (w, h) } else {
        (((sw as f32 * sc).ceil() as usize).min(w).max(1), ((sh as f32 * sc).ceil() as usize).min(h).max(1))
    };
    // The oracle's mtmd build resizes with BILINEAR (measured: seal embedding cos 0.994 vs 0.978
    // for bicubic), so bilinear is the default; VIS_RESIZE=bicubic switches back.
    let small = match std::env::var("VIS_RESIZE").as_deref() {
        Ok("bicubic") => resize_bicubic(rgb, sw, sh, nw, nh),
        Ok("center") => resize_bilinear_center(rgb, sw, sh, nw, nh),
        Ok("m1_round") => bilinear_gen(rgb, sw, sh, nw, nh, true, true),
        Ok("ratio") => bilinear_gen(rgb, sw, sh, nw, nh, false, false),
        Ok("ratio_round") => bilinear_gen(rgb, sw, sh, nw, nh, false, true),
        _ => resize_bilinear(rgb, sw, sh, nw, nh),
    };
    let mut pad = vec![0u8; w * h * 3];
    let ox = (w - nw) / 2;
    let oy = (h - nh) / 2;
    for y in 0..nh {
        let ds = ((y + oy) * w + ox) * 3;
        pad[ds..ds + nw * 3].copy_from_slice(&small[y * nw * 3..(y + 1) * nw * 3]);
    }
    (to_chw_norm(&pad, w, h), w, h)
}

/// RGB u8 -> ggml CHW planes [c*W*H + y*W + x], CLIP-normalized.
pub fn to_chw_norm(hwc: &[u8], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0f32; 3 * n];
    for c in 0..3 {
        for i in 0..n {
            out[c * n + i] = (hwc[i * 3 + c] as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    out
}

struct VL {
    ln1: CudaSlice<u16>, ln2: CudaSlice<u16>,
    qkv_w: CudaSlice<u16>, qkv_b: CudaSlice<u16>,
    qn: CudaSlice<u16>, kn: CudaSlice<u16>,
    o_w: CudaSlice<u16>, o_b: CudaSlice<u16>,
    up: CudaSlice<u16>,   // [2*VIS_FF, VIS_HIDDEN] gate rows then up rows
    upb: CudaSlice<u16>,  // [2*VIS_FF]
    dn: CudaSlice<u16>,   // [VIS_HIDDEN, VIS_FF]
    dnb: CudaSlice<u16>,
    /// e4m3 copies of the four projections (`VFP8=1`), with the device address of each one's
    /// dequant scale inside `VisionEngine::wscales`.
    qkv_w8: CudaSlice<u8>, o_w8: CudaSlice<u8>, up_w8: CudaSlice<u8>, dn_w8: CudaSlice<u8>,
    ws: [u64; 4],
}

pub struct VisionEngine {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    /// cuBLASLt with a fused bias epilogue (default on, `VIS_LT=0` to fall back). The ViT is the only
    /// part of the model with biased projections, and folding the bias in removes a whole read/write
    /// pass over the activations after every projection: measured 772 -> 722 ms of vision per 64
    /// strips and 1713 -> 1660 ms batch wall clock, with all three exactness gates unchanged.
    lt: Option<LtGemms>,
    funcs: HashMap<String, CudaFunction>,
    pe: CudaSlice<u16>,      // [588, 1024] (both conv kernels summed, oc fastest)
    peb: CudaSlice<u16>,
    ones: CudaSlice<u16>,
    layers: Vec<VL>,
    post_ln: CudaSlice<u16>,
    merger: CudaSlice<u16>,  // [1536, 4096] row-major (j*1024+c columns)
    merger_b: CudaSlice<u16>,
    fc: CudaSlice<u16>,      // [1536,1536]
    ln_w: CudaSlice<u16>, ln_b: CudaSlice<u16>,
    mm_up: CudaSlice<u16>,   // [2*4608, 1536]
    mm_dn: CudaSlice<u16>,   // [1536, 4608]
    inv_freq: CudaSlice<f32>,
    // scratch
    tok: CudaSlice<u16>, x: CudaSlice<u16>, qkv: CudaSlice<u16>,
    q: CudaSlice<u16>, k: CudaSlice<u16>, att: CudaSlice<u16>, o: CudaSlice<u16>,
    ffu: CudaSlice<u16>, act: CudaSlice<u16>, dno: CudaSlice<u16>,
    merged: CudaSlice<u16>, tmp: CudaSlice<u16>, g: CudaSlice<u16>,
    /// Device-side input pixels / 2D rope positions, kept in fixed buffers so an encode of a given
    /// patch grid can be captured and replayed as a CUDA graph.
    din: CudaSlice<f32>,
    /// Page-locked staging for the pixel upload. `cuMemcpyHtoDAsync` from pageable memory makes the
    /// driver bounce the buffer through its own pinned pool and hold the caller for the whole
    /// transfer - measured 4.3 ms per strip, 275 ms of a 64-image batch. From a pinned slot the copy
    /// is a real async DMA and the host only pays for the write into the slot. Two slots rotate so a
    /// slot is only reused after the encode issued between them.
    stage: Vec<PinnedHostSlice<f32>>,
    stage_ev: Vec<Option<CudaEvent>>,
    stage_i: usize,
    dpos_h: CudaSlice<i32>,
    dpos_w: CudaSlice<i32>,
    graphs: HashMap<(usize, usize), cudarc::driver::CudaGraph>,
    sbuf: CudaSlice<u16>,   // [VIS_NH * QC * max_tok] f16 score tile for the cuBLAS attention path
    max_tok: usize,
    /// fp8 projections (`VFP8=1`): the e4m3 activation staging buffer, the amax/dequant-scale slots,
    /// and the per-tensor weight dequant scales (4 per ViT layer).
    f8: bool,
    a8: CudaSlice<u8>,
    amax: CudaSlice<f32>,
    ascale: CudaSlice<f32>,
    wscales: CudaSlice<f32>,
}

fn bits(v: &[f32]) -> Vec<u16> { v.iter().map(|x| f16::from_f32(*x).to_bits()).collect() }

impl VisionEngine {
    pub fn new(g: &GgufFile, max_tok: usize) -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        unsafe { ctx.disable_event_tracking(); }
        let cuda_inc = std::env::var("CUDA_PATH")
            .map(|p| format!("{}\\include", p))
            .unwrap_or_else(|_| "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2\\include".to_string());
        let opts = CompileOptions { include_paths: vec![cuda_inc], arch: Some("sm_120"), ..Default::default() };
        let ptx = compile_ptx_with_opts(KERNELS, opts).map_err(|e| anyhow::anyhow!("nvrtc: {:?}", e))?;
        let module = ctx.load_module(ptx)?;
        let mut funcs = HashMap::new();
        for n in KERNEL_NAMES { funcs.insert(n.to_string(), module.load_function(n)?); }
        let stream = ctx.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        let s = &stream;

        let upl = |v: &[f32]| -> Result<CudaSlice<u16>> { Ok(s.clone_htod(&bits(v))?) };
        let upi = |name: &str| -> Result<CudaSlice<u16>> { upl(&g.to_f32(name)?) };

        // patch embedding: two 14x14x3->1024 conv kernels, summed, transposed to [588, 1024]
        let w0 = g.to_f32("v.patch_embd.weight")?;
        let w1 = g.to_f32("v.patch_embd.weight.1")?;
        let mut pesum = vec![0f32; 588 * VIS_HIDDEN];
        for oc in 0..VIS_HIDDEN {
            for i in 0..588 {
                pesum[i * VIS_HIDDEN + oc] = w0[i + oc * 588] + w1[i + oc * 588];
            }
        }
        let pe = upl(&pesum)?;
        let peb = upi("v.patch_embd.bias")?;
        let ones: Vec<f32> = vec![1.0; VIS_HIDDEN];
        let ones = upl(&ones)?;

        let f8 = std::env::var("VFP8").map(|v| v != "0").unwrap_or(false)
            && std::env::var("VIS_LT").map(|v| v != "0").unwrap_or(true);
        let f_q8w = module.load_function("k_q8w")?;
        let mut wsd: Vec<f32> = Vec::with_capacity(VIS_NL * 4);
        let mut layers = Vec::with_capacity(VIS_NL);
        for li in 0..VIS_NL {
            let p = |s: &str| format!("v.blk.{}.{}", li, s);
            let qkv = g.to_f32(&p("attn_qkv.weight"))?;
            let ow = g.to_f32(&p("attn_out.weight"))?;
            let gw = g.to_f32(&p("ffn_gate.weight"))?;
            let uw = g.to_f32(&p("ffn_up.weight"))?;
            let mut up = Vec::with_capacity(gw.len() + uw.len());
            up.extend_from_slice(&gw); up.extend_from_slice(&uw);
            let dn = g.to_f32(&p("ffn_down.weight"))?;
            let gb = g.to_f32(&p("ffn_gate.bias"))?;
            let ub = g.to_f32(&p("ffn_up.bias"))?;
            let mut upb = Vec::with_capacity(gb.len() + ub.len());
            upb.extend_from_slice(&gb); upb.extend_from_slice(&ub);
            // e4m3 copies: four tensors per layer, each with one dequant scale, since sm_120's
            // cuBLASLt has no block-scaled fp8 path. Without VFP8 the tensors stay 1 byte.
            let mut q8 = |v: &[f32]| -> Result<(CudaSlice<u8>, usize)> {
                if !f8 { return Ok((stream.alloc_zeros::<u8>(1)?, 0)); }
                let idx = wsd.len();
                let (t, ds) = Self::quant_w(&stream, &f_q8w, v)?;
                wsd.push(ds);
                Ok((t, idx))
            };
            let (qkv_w8, i0) = q8(&qkv)?;
            let (o_w8, i1) = q8(&ow)?;
            let (up_w8, i2) = q8(&up)?;
            let (dn_w8, i3) = q8(&dn)?;
            layers.push(VL {
                ln1: upi(&p("ln1.weight"))?, ln2: upi(&p("ln2.weight"))?,
                qkv_w: upl(&qkv)?, qkv_b: upi(&p("attn_qkv.bias"))?,
                qn: upi(&p("attn_q_norm.weight"))?, kn: upi(&p("attn_k_norm.weight"))?,
                o_w: upl(&ow)?, o_b: upi(&p("attn_out.bias"))?,
                up: upl(&up)?, upb: upl(&upb)?,
                dn: upl(&dn)?, dnb: upi(&p("ffn_down.bias"))?,
                qkv_w8, o_w8, up_w8, dn_w8,
                ws: [i0 as u64, i1 as u64, i2 as u64, i3 as u64],   // slot indices, patched below
            });
        }
        // One upload for all the weight dequant scales, then turn the slot indices into addresses.
        let wsdv: Vec<f32> = if wsd.is_empty() { vec![0.0] } else { wsd.clone() };
        let wscales = stream.clone_htod(&wsdv)?;
        let wbase = wscales.device_ptr(&stream).0 as u64;
        if f8 {
            for L in layers.iter_mut() {
                for j in 0..4 {
                    L.ws[j] = wbase + 4 * L.ws[j];
                }
            }
        }
        let a8 = stream.alloc_zeros::<u8>(if f8 { max_tok * VIS_FF } else { 16 })?;
        let amax = stream.alloc_zeros::<f32>(1)?;
        let ascale = stream.alloc_zeros::<f32>(1)?;
        let post_ln = upi("v.post_ln.weight")?;

        // patch merger [2,2,1024,1536] -> [1536, 4096] with column index p = j*1024 + c
        let mw = g.to_f32("mm.patch_merger.weight")?;
        let mut mt = vec![0f32; VIS_PROJ * 4096];
        for oc in 0..VIS_PROJ {
            for j in 0..4usize {
                for c in 0..VIS_HIDDEN {
                    // source layout (kx,ky,c,oc) with (kx,ky) = (j%2, j/2); dst column p = j*1024 + c
                    mt[oc * 4096 + j * VIS_HIDDEN + c] = mw[(j % 2) + 2 * (j / 2) + c * 4 + oc * 4096];
                }
            }
        }
        let merger = upl(&mt)?;
        let merger_b = upi("mm.patch_merger.bias")?;
        let fc = upi("mm.model.fc.weight")?;
        let ln_w = upi("mm.post_norm.weight")?;
        let ln_b = upi("mm.post_norm.bias")?;
        let gwt = g.to_f32("mm.gate.weight")?;
        let upt = g.to_f32("mm.up.weight")?;
        let mut mmup = Vec::with_capacity(gwt.len() + upt.len());
        mmup.extend_from_slice(&gwt); mmup.extend_from_slice(&upt);
        let mm_up = upl(&mmup)?;
        let mm_dn = upi("mm.down.weight")?;

        let inv: Vec<f32> = (0..VIS_HD / 4).map(|j| VIS_THETA.powf(-(j as f32) / (VIS_HD as f32 / 4.0))).collect();
        let inv_freq = s.clone_htod(&inv)?;

        let z16 = |n: usize| s.alloc_zeros::<u16>(n);
        let e = VIS_HIDDEN;
        let z3 = VIS_HIDDEN * 3;
        Ok(Self {
            lt: if std::env::var("VIS_LT").map(|v| v != "0").unwrap_or(true) {
                LtGemms::new(&stream).ok()
            } else {
                None
            },
            stream: stream.clone(), blas, funcs, pe, peb, ones, layers, post_ln,
            merger, merger_b, fc, ln_w, ln_b, mm_up, mm_dn, inv_freq,
            tok: z16(max_tok * e)?, x: z16(max_tok * e)?, qkv: z16(max_tok * z3)?,
            q: z16(max_tok * e)?, k: z16(max_tok * e)?, att: z16(max_tok * e)?, o: z16(max_tok * e)?,
            ffu: z16(max_tok * 2 * VIS_FF)?, act: z16(max_tok * VIS_FF)?, dno: z16(max_tok * e)?,
            merged: z16(max_tok / 4 * VIS_PROJ.max(1).max(VIS_PROJ) + VIS_PROJ)?,
            tmp: z16(max_tok / 4 * VIS_PROJ + VIS_PROJ)?,
            g: z16(max_tok / 4 * 2 * VIS_MM_FF + 2 * VIS_MM_FF)?,
            sbuf: z16(VIS_NH * QC * max_tok)?,
            din: s.alloc_zeros::<f32>(max_tok * 3 * VIS_PATCH * VIS_PATCH)?,
            stage: Vec::new(),
            stage_ev: Vec::new(),
            stage_i: 0,
            dpos_h: s.alloc_zeros::<i32>(max_tok)?,
            dpos_w: s.alloc_zeros::<i32>(max_tok)?,
            graphs: HashMap::new(),
            max_tok,
            f8, a8, amax, ascale, wscales,
        })
    }

    fn f(&self, n: &str) -> &CudaFunction { self.funcs.get(n).unwrap() }

    /// e4m3 copy of one f32 weight tensor plus its dequant scale. One scale for the whole tensor,
    /// because sm_120's cuBLASLt has no block-scaled fp8 path. SATFINITE clips an outlier rather than
    /// turning it into NaN.
    fn quant_w(stream: &Arc<CudaStream>, f: &CudaFunction, v: &[f32]) -> Result<(CudaSlice<u8>, f32)> {
        let am = v.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let (s, ds) = if am > 0.0 { (448.0 / am, am / 448.0) } else { (1.0, 0.0) };
        let src = stream.clone_htod(v)?;
        let mut out = stream.alloc_zeros::<u8>(v.len())?;
        let n = v.len() as i32;
        let cfg = LaunchConfig { grid_dim: (((v.len() + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { stream.launch_builder(f).arg(&src).arg(&mut out).arg(&n).arg(&s).launch(cfg)? };
        Ok((out, ds))
    }

    /// The fp8 projection with the bias folded in: stage `src` (f16, `ne` values) as e4m3 under a
    /// freshly measured per-tensor scale, then multiply it by an e4m3 weight tensor. The dequant
    /// scales go in as device pointers, so nothing has to come back to the host.
    fn proj_f8(&self, w8p: u64, ws: u64, src: &CudaSlice<u16>, ne: usize,
               bp: u64, op: u64, n: i32, k: i32, t: i32) -> Result<()> {
        let lt = self.lt.as_ref().ok_or_else(|| anyhow::anyhow!("fp8 needs cuBLASLt"))?;
        let zero = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
        let ni = ne as i32;
        let qcfg = LaunchConfig { grid_dim: (((ne + 2047) / 2048) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (a8p, asp) = (
            self.a8.device_ptr(&self.stream).0 as u64,
            self.ascale.device_ptr(&self.stream).0 as u64,
        );
        unsafe {
            self.stream.launch_builder(self.f("k_zero")).arg(&self.amax).launch(zero)?;
            self.stream.launch_builder(self.f("k_amax")).arg(src).arg(&self.amax).arg(&ni).launch(qcfg)?;
            self.stream.launch_builder(self.f("k_q8a")).arg(src).arg(&self.a8).arg(&ni).arg(&self.amax).arg(&self.ascale).launch(qcfg)?;
        }
        lt.gemm_f8(w8p, a8p, bp, op, n, k, t, ws, asp, &self.stream)
    }

    fn dbg(&self, tag: &str, sl: &CudaSlice<u16>, n: usize) {
        if std::env::var("VDBG").is_err() { return; }
        let vals = self.stream.clone_dtoh(sl).unwrap_or_default();
        let m = n.min(vals.len());
        let (mut nan, mut inf) = (0usize, 0usize);
        let mut sum = 0f64;
        for b in &vals[..m] {
            let f = f16::from_bits(*b).to_f32();
            if f.is_nan() { nan += 1; } else if f.is_infinite() { inf += 1; } else { sum += f as f64; }
        }
        let first = vals.iter().position(|b| f16::from_bits(*b).to_f32().is_nan()).unwrap_or(usize::MAX);
        let r0 = (0..1024.min(m)).filter(|c| f16::from_bits(vals[*c]).to_f32().is_nan()).count();
        let clean: Vec<usize> = (0..m / 1024).filter(|r| !f16::from_bits(vals[r * 1024]).to_f32().is_nan()).take(12).collect();
        let badrows: Vec<usize> = (0..m / 1024).filter(|r| f16::from_bits(vals[r * 1024]).to_f32().is_nan()).take(12).collect();
        eprintln!("[vdbg] {:14} n={} nan={} inf={} sum={:.3} firstNaN={} cleanrows={:?} badrows={:?}",
            tag, m, nan, inf, sum, first, clean, badrows);
    }


    fn dump(&self, tag: &str, sl: &CudaSlice<u16>, n: usize) -> Result<()> {
        if std::env::var("VDUMP").is_err() { return Ok(()); }
        use std::io::Write;
        let all = self.stream.clone_dtoh(sl)?;
        let mut f = std::fs::File::create(format!("oracle_data/per/gpu.{}.f32", tag))?;
        let v: Vec<f32> = all[..n.min(all.len())].iter().map(|b| f16::from_bits(*b).to_f32()).collect();
        f.write_all(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }

    fn dbg32(&self, tag: &str, sl: &CudaSlice<f32>, n: usize) {
        if std::env::var("VDBG").is_err() { return; }
        let vals = self.stream.clone_dtoh(sl).unwrap_or_default();
        let m = n.min(vals.len());
        let (mut nan, mut bad) = (0usize, 0usize);
        let mut sum = 0f64;
        for v in &vals[..m] {
            if v.is_nan() { nan += 1; } else if !v.is_finite() { bad += 1; } else { sum += *v as f64; }
        }
        eprintln!("[vdbg] {:14} n={} nan={} nonfinite={} sum={:.3} v0={:.4} v1={:.4}",
            tag, m, nan, bad, sum, vals[0], vals[1]);
    }

    /// Encode `npx*npy` patches of a CHW-normalized image; returns [n_out, 1536] f16 bit patterns.
    /// Run the whole ViT + projector graph for the contents of `din`/`dpos_*`. No host syncs and no
    /// fresh allocations, so it can be captured into a CUDA graph and replayed for images that share
    /// the same patch grid.
    fn encode_body(&self, n_tok: usize, w: usize, h: usize, npx: usize) -> Result<()> {
        let s = &self.stream;
        let n_out = n_tok / 4;
        let e = VIS_HIDDEN as i32;
        let rows = |r: u32, bx: u32| LaunchConfig { grid_dim: (r, 1, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };
        let elem = |n: usize| LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let handle = *self.blas.handle();
        let dp = |sl: &CudaSlice<u16>| -> u64 { let (p, _) = sl.device_ptr(s); p as u64 };
        let dp8 = |sl: &CudaSlice<u8>| -> u64 { let (p, _) = sl.device_ptr(s); p as u64 };
        let pix = &self.din;
        let pos_h = &self.dpos_h;
        let pos_w = &self.dpos_w;
        // Diagnostic mask for attributing encode time to a stage group: 1 leaves the attention out of
        // the graph, 2 the SwiGLU FFN. Timing only - the skipped stage's buffer keeps stale contents.
        let skip = std::env::var("VIS_SKIP")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        let fa = std::env::var("VIS_FA").unwrap_or_else(|_| "2".to_string());

        // 1) patch embed + bias -> tok ; then bare RMS -> h
        unsafe { s.launch_builder(self.f("k_patch_embed"))
            .arg(pix).arg(&self.pe).arg(&self.peb).arg(&self.tok)
            .arg(&(w as i32)).arg(&(h as i32)).arg(&(npx as i32)).arg(&e)
            .launch(rows(n_tok as u32, 256))? };
        self.dbg("PATCH_ONLY", &self.tok, n_tok * VIS_HIDDEN);
        unsafe { s.launch_builder(self.f("k_rmsnorm"))
            .arg(&self.tok).arg(&self.ones).arg(&self.tok).arg(&e).arg(&VIS_EPS)
            .launch(rows(n_tok as u32, 256))? };
        self.dump("rms0", &self.tok, n_tok * VIS_HIDDEN)?;
        self.dbg("AFTER_RMS", &self.tok, n_tok * VIS_HIDDEN);

        self.dbg("after_pe", &self.tok, n_tok * VIS_HIDDEN);
        self.dbg("only_patchemb", &self.tok, n_tok * VIS_HIDDEN);
        // 2) 24 ViT blocks on self.tok as the residual stream
        for li in 0..VIS_NL {
            let L = &self.layers[li];
            unsafe { s.launch_builder(self.f("k_rmsnorm"))
                .arg(&self.tok).arg(&L.ln1).arg(&self.x).arg(&e).arg(&VIS_EPS)
                .launch(rows(n_tok as u32, 256))? };
            let xp = dp(&self.x);
            if skip & 4 == 0 {
                if self.f8 {
                    self.proj_f8(dp8(&L.qkv_w8), L.ws[0], &self.x, n_tok * VIS_HIDDEN,
                                 dp(&L.qkv_b), dp(&self.qkv), (3 * VIS_HIDDEN) as i32, e, n_tok as i32)?;
                } else if let Some(lt) = &self.lt {
                    lt.gemm_bias(dp(&L.qkv_w), xp, dp(&L.qkv_b), dp(&self.qkv),
                                 (3 * VIS_HIDDEN) as i32, e, n_tok as i32, &self.stream)?;
                } else {
                    unsafe { blas_gemm(handle, dp(&L.qkv_w), xp, dp(&self.qkv), (3 * VIS_HIDDEN) as i32, e, n_tok as i32)? };
                    unsafe { s.launch_builder(self.f("k_addbias")).arg(&self.qkv).arg(&L.qkv_b)
                        .arg(&(n_tok as i32)).arg(&(3 * VIS_HIDDEN as i32)).launch(elem(n_tok * 3 * VIS_HIDDEN))? };
                }
            }
            if skip & 8 == 0 {
                unsafe { s.launch_builder(self.f("k_vit_qknorm_rope"))
                    .arg(&self.qkv).arg(&L.qn).arg(&L.kn).arg(&self.inv_freq)
                    .arg(pos_h).arg(pos_w).arg(&self.q).arg(&self.k)
                    .arg(&(n_tok as i32)).arg(&(VIS_NH as i32)).arg(&(VIS_HD as i32)).arg(&VIS_EPS)
                    .launch(rows(n_tok as u32, 256))? };
            }
            let scale = 1.0f32 / (VIS_HD as f32).sqrt();
            let vslice = self.qkv.try_slice(2 * VIS_HIDDEN..).ok_or_else(|| anyhow::anyhow!("v slice"))?;
            if skip & 1 == 0 && fa != "0" {
                // tensor-core flash attention: the score tile never reaches global memory.
                // VIS_FA=2 (the default) is the float4-staged kernel, VIS_FA=1 the first version,
                // VIS_FA=0 falls back to the cuBLAS QK^T -> softmax -> PV chain.
                let fa2 = fa != "1";
                let (fname, rows) = if fa2 { ("k_vit_fa2", 128usize) } else { ("k_vit_fa", 64usize) };
                unsafe {
                    s.launch_builder(self.f(fname))
                        .arg(&self.q).arg(&self.k).arg(&vslice).arg(&self.att)
                        .arg(&(n_tok as i32)).arg(&(3 * VIS_HIDDEN as i32)).arg(&scale)
                        .launch(LaunchConfig {
                            grid_dim: (((n_tok + rows - 1) / rows) as u32, VIS_NH as u32, 1),
                            block_dim: (if fa2 { 256 } else { 128 }, 1, 1),
                            shared_mem_bytes: 0,
                        })?
                };
                self.dbg("att_fa", &self.att, n_tok * VIS_HIDDEN);
            } else if skip & 1 == 0 && std::env::var("VIS_ATT").as_deref() != Ok("naive") {
                let kp0 = dp(&self.k);
                let qp0 = dp(&self.q);
                let vp0 = dp(&self.qkv) + (2 * VIS_HIDDEN * 2) as u64;
                let sp = dp(&self.sbuf);
                let attp0 = dp(&self.att);
                let mut c = 0usize;
                while c < n_tok {
                    let qc = QC.min(n_tok - c);
                    // S[q][kk] per head: col-major C[n_tok(keys), qc] = K_cm[64,n_tok]^T x Q_cm[64,qc]
                    if skip & 16 == 0 {
                        unsafe {
                            blas_gemm_sb_ta(handle, kp0, qp0 + (c * VIS_HIDDEN * 2) as u64, sp,
                                n_tok as i32, qc as i32, VIS_HD as i32,
                                VIS_HIDDEN as i32, VIS_HIDDEN as i32, n_tok as i32,
                                VIS_HD as i64, VIS_HD as i64, (qc * n_tok) as i64,
                                VIS_NH as i32, scale)?
                        };
                    }
                    if skip & 32 == 0 {
                        unsafe {
                            s.launch_builder(self.f("k_softmax_rows")).arg(&self.sbuf)
                                .arg(&((VIS_NH * qc) as i32)).arg(&(n_tok as i32))
                                .launch(rows((VIS_NH * qc) as u32, 256))?
                        };
                    }
                    // att[q][h*64+d] = sum_kk P[q][kk] * V[kk][d]
                    if skip & 64 == 0 {
                        unsafe {
                            blas_gemm_sb(handle, vp0, sp, attp0 + (c * VIS_HIDDEN * 2) as u64,
                                VIS_HD as i32, qc as i32, n_tok as i32,
                                (3 * VIS_HIDDEN) as i32, n_tok as i32, VIS_HIDDEN as i32,
                                VIS_HD as i64, (qc * n_tok) as i64, VIS_HD as i64,
                                VIS_NH as i32, 1.0f32)?
                        };
                    }
                    c += qc;
                }
            } else if skip & 1 == 0 {
                let f_att = self.f(if std::env::var("VIS_TILED").is_ok() { "k_vit_attn_tiled" } else { "k_vit_attn" });
                let nwarps = 8u32;
                let total_warps = (n_tok * VIS_NH) as u32;
                unsafe { s.launch_builder(f_att)
                    .arg(&self.q).arg(&self.k).arg(&vslice).arg(&self.att)
                    .arg(&(n_tok as i32)).arg(&(VIS_NH as i32)).arg(&(VIS_HD as i32))
                    .arg(&scale).arg(&(3 * VIS_HIDDEN as i32))
                    .launch(if std::env::var("VIS_TILED").is_ok() {
                        LaunchConfig { grid_dim: (((n_tok + 7) / 8) as u32, VIS_NH as u32, 1),
                                       block_dim: (256, 1, 1), shared_mem_bytes: 0 }
                    } else {
                        LaunchConfig { grid_dim: ((total_warps + nwarps - 1) / nwarps, 1, 1),
                                       block_dim: (nwarps * 32, 1, 1),
                                       shared_mem_bytes: nwarps as u32 * VIS_HD as u32 * 4 }
                    })? };
            }
            if skip & 4 == 0 {
                if self.f8 {
                    self.proj_f8(dp8(&L.o_w8), L.ws[1], &self.att, n_tok * VIS_HIDDEN,
                                 dp(&L.o_b), dp(&self.o), e, e, n_tok as i32)?;
                } else if self.lt.is_some() {
                    unsafe { self.lt.as_ref().unwrap().gemm_bias(dp(&L.o_w), dp(&self.att), dp(&L.o_b),
                        dp(&self.o), e, e, n_tok as i32, &self.stream)? };
                } else {
                    unsafe { blas_gemm(handle, dp(&L.o_w), dp(&self.att), dp(&self.o), e, e, n_tok as i32)? };
                    unsafe { s.launch_builder(self.f("k_addbias")).arg(&self.o).arg(&L.o_b)
                        .arg(&(n_tok as i32)).arg(&e).launch(elem(n_tok * VIS_HIDDEN))? };
                }
            }
            unsafe { s.launch_builder(self.f("k_add")).arg(&self.tok).arg(&self.o)
                .arg(&((n_tok * VIS_HIDDEN) as i32)).launch(elem(n_tok * VIS_HIDDEN))? };
            unsafe { s.launch_builder(self.f("k_rmsnorm"))
                .arg(&self.tok).arg(&L.ln2).arg(&self.x).arg(&e).arg(&VIS_EPS)
                .launch(rows(n_tok as u32, 256))? };
            if skip & 2 == 0 {
                if self.f8 {
                    self.proj_f8(dp8(&L.up_w8), L.ws[2], &self.x, n_tok * VIS_HIDDEN,
                                 dp(&L.upb), dp(&self.ffu), (2 * VIS_FF) as i32, e, n_tok as i32)?;
                } else if self.lt.is_some() {
                    unsafe { self.lt.as_ref().unwrap().gemm_bias(dp(&L.up), dp(&self.x), dp(&L.upb),
                        dp(&self.ffu), (2 * VIS_FF) as i32, e, n_tok as i32, &self.stream)? };
                } else {
                    unsafe { blas_gemm(handle, dp(&L.up), dp(&self.x), dp(&self.ffu),
                                       (2 * VIS_FF) as i32, e, n_tok as i32)? };
                    unsafe { s.launch_builder(self.f("k_addbias")).arg(&self.ffu).arg(&L.upb)
                        .arg(&(n_tok as i32)).arg(&(2 * VIS_FF as i32)).launch(elem(n_tok * 2 * VIS_FF))? };
                }
                unsafe { s.launch_builder(self.f("k_swiglu")).arg(&self.ffu).arg(&self.act)
                    .arg(&(n_tok as i32)).arg(&(VIS_FF as i32))
                    .launch(LaunchConfig { grid_dim: (((VIS_FF + 255) / 256) as u32, n_tok as u32, 1),
                                           block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                if self.f8 {
                    self.proj_f8(dp8(&L.dn_w8), L.ws[3], &self.act, n_tok * VIS_FF,
                                 dp(&L.dnb), dp(&self.dno), e, VIS_FF as i32, n_tok as i32)?;
                } else if self.lt.is_some() {
                    unsafe { self.lt.as_ref().unwrap().gemm_bias(dp(&L.dn), dp(&self.act), dp(&L.dnb),
                        dp(&self.dno), e, VIS_FF as i32, n_tok as i32, &self.stream)? };
                } else {
                    unsafe { blas_gemm(handle, dp(&L.dn), dp(&self.act), dp(&self.dno),
                                       e, VIS_FF as i32, n_tok as i32)? };
                    unsafe { s.launch_builder(self.f("k_addbias")).arg(&self.dno).arg(&L.dnb)
                        .arg(&(n_tok as i32)).arg(&e).launch(elem(n_tok * VIS_HIDDEN))? };
                }
            }
            if li == 0 { self.dump("L0q", &self.q, n_tok * VIS_HIDDEN)?; self.dump("L0att", &self.att, n_tok * VIS_HIDDEN)?; self.dump("L0o", &self.o, n_tok * VIS_HIDDEN)?; self.dump("L0x", &self.x, n_tok * VIS_HIDDEN)?; self.dump("L0", &self.tok, n_tok * VIS_HIDDEN)?; self.dbg("L0_end", &self.tok, n_tok * VIS_HIDDEN); }
            unsafe { s.launch_builder(self.f("k_add")).arg(&self.tok).arg(&self.dno)
                .arg(&((n_tok * VIS_HIDDEN) as i32)).launch(elem(n_tok * VIS_HIDDEN))? };
        }
        self.dbg("after_L0", &self.tok, n_tok * VIS_HIDDEN);
        self.dbg("after_L23", &self.tok, n_tok * VIS_HIDDEN);
        // 3) post_ln
        unsafe { s.launch_builder(self.f("k_rmsnorm"))
            .arg(&self.tok).arg(&self.post_ln).arg(&self.x).arg(&e).arg(&VIS_EPS)
            .launch(rows(n_tok as u32, 256))? };
        // 4) merger GEMM [n_out, 4096] x [1536, 4096]^T
        self.dump("postln", &self.x, n_tok * VIS_HIDDEN)?;
        self.dbg("after_postln", &self.x, n_tok * VIS_HIDDEN);
        let ni = n_out as i32;
        unsafe { blas_gemm(handle, dp(&self.merger), dp(&self.x), dp(&self.merged),
                           VIS_PROJ as i32, 4096, ni)? };
        unsafe { s.launch_builder(self.f("k_addbias")).arg(&self.merged).arg(&self.merger_b)
            .arg(&ni).arg(&(VIS_PROJ as i32)).launch(elem(n_out * VIS_PROJ))? };
        self.dbg("after_merger", &self.merged, n_out * VIS_PROJ);
        // 5) FC -> LayerNorm -> gelu_erf -> SwiGLU FFN
        unsafe { blas_gemm(handle, dp(&self.fc), dp(&self.merged), dp(&self.tmp),
                           VIS_PROJ as i32, VIS_PROJ as i32, ni)? };
        unsafe { s.launch_builder(self.f("k_layernorm")).arg(&self.tmp).arg(&self.ln_w).arg(&self.ln_b)
            .arg(&self.g).arg(&(VIS_PROJ as i32)).arg(&VIS_EPS)
            .launch(rows(n_out as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_gelu_erf")).arg(&self.g)
            .arg(&((n_out * VIS_PROJ) as i32)).launch(elem(n_out * VIS_PROJ))? };
        self.dump("gelu", &self.g, n_out * VIS_PROJ)?;
        self.dbg("after_fc_ln", &self.g, n_out * VIS_PROJ);
        let gp = {
            let (p, _) = self.g.device_ptr(s); p as u64
        };
        unsafe { blas_gemm(handle, dp(&self.mm_up), gp, dp(&self.ffu),
                           (2 * VIS_MM_FF) as i32, VIS_PROJ as i32, ni)? };
        unsafe { s.launch_builder(self.f("k_swiglu")).arg(&self.ffu).arg(&self.act)
            .arg(&ni).arg(&(VIS_MM_FF as i32))
            .launch(LaunchConfig { grid_dim: (((VIS_MM_FF + 255) / 256) as u32, n_out as u32, 1),
                                   block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        let ap = { let (p, _) = self.act.device_ptr(s); p as u64 };
        let outp = { let (p, _) = self.merged.device_ptr(s); p as u64 };
        unsafe { blas_gemm(handle, dp(&self.mm_dn), ap, outp, VIS_PROJ as i32, VIS_MM_FF as i32, ni)? };
        Ok(())
    }

    /// Encode `npx*npy` patches of a CHW-normalized image; returns [n_out, 1536] f16 bit patterns.
    /// Encodes that share a patch grid are replayed from a cached CUDA graph, because the whole ViT
    /// is ~330 small dependent launches and their issue cost dominates for small images.
    /// Stage one image's pixels and patch positions on the device. Every write is ordered on the
    /// vision stream, so a staged job only lands after the previously queued job consumed its inputs -
    /// which is what lets `encode_async` be called back to back.
    /// Grow the pinned staging ring to hold `n` floats per slot. Slots only ever rotate, so this runs
    /// once per new record size, not once per image.
    fn stage_slots(&mut self, n: usize) -> Result<()> {
        let slots = std::env::var("OCR_STAGE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .max(1);
        const STAGE_GRAIN: usize = 1 << 20;   // 4 MB of f32
        if !self.stage.is_empty() && self.stage[0].len() >= n { return Ok(()); }
        let cap = n.div_ceil(STAGE_GRAIN) * STAGE_GRAIN;
        self.stage = (0..slots)
            .map(|_| unsafe { self.stream.context().alloc_pinned::<f32>(cap) })
            .collect::<Result<Vec<_>, _>>()?;
        self.stage_ev = (0..slots)
            .map(|_| self.stream.context().new_event(None).map(Some))
            .collect::<Result<Vec<_>, _>>()?;
        self.stage_i = 0;
        Ok(())
    }

    /// Write one image into the next pinned slot and queue the DMA. Nothing here waits for the GPU:
    /// the encode launched afterwards is ordered after the copy on the same stream, and the slot is
    /// only recycled after the copy issued in between has been retired.
    fn upload_pixels(&mut self, inp: &[f32]) -> Result<()> {
        let tu = std::time::Instant::now();
        self.stage_slots(inp.len())?;
        let i = self.stage_i;
        self.stage_i = (i + 1) % self.stage.len();
        if let Some(ev) = &self.stage_ev[i] {
            ev.synchronize().map_err(|e| anyhow::anyhow!("stage sync {:?}", e))?;
        }
        {
            let ptr = self.stage[i].as_mut_ptr()?;
            unsafe { std::slice::from_raw_parts_mut(ptr, inp.len()) }.copy_from_slice(inp);
        }
        let src = unsafe { std::slice::from_raw_parts(self.stage[i].as_ptr()?, inp.len()) };
        {
            let mut d = self.din.try_slice_mut(0..inp.len()).ok_or_else(|| anyhow::anyhow!("din"))?;
            self.stream.memcpy_htod(src, &mut d)?;
        }
        self.stage_ev[i] = Some(self.stream.record_event(None)?);
        super::pf_add(5, tu);
        Ok(())
    }

    fn load_inputs(&mut self, inp: &[f32], npx: usize, npy: usize) -> Result<usize> {
        let n_tok = npx * npy;
        if n_tok > self.max_tok { anyhow::bail!("vision: n_tok {} > max {}", n_tok, self.max_tok); }
        self.upload_pixels(inp)?;
        // token positions (patch coords) for the 2D vision rope, in the 2x2-blocked merger order
        let mut ph = vec![0i32; n_tok];
        let mut pw = vec![0i32; n_tok];
        for py in 0..npy {
            for px in 0..npx {
                let t = (px & 1) + 2 * (py & 1) + 4 * (px >> 1) + 2 * npx * (py >> 1);
                ph[t] = py as i32;
                pw[t] = px as i32;
            }
        }
        {
            let mut a = self.dpos_h.try_slice_mut(0..n_tok).ok_or_else(|| anyhow::anyhow!("dpos_h"))?;
            self.stream.memcpy_htod(&ph, &mut a)?;
            let mut b = self.dpos_w.try_slice_mut(0..n_tok).ok_or_else(|| anyhow::anyhow!("dpos_w"))?;
            self.stream.memcpy_htod(&pw, &mut b)?;
        }
        Ok(n_tok)
    }

    pub fn encode(&mut self, inp: &[f32], w: usize, h: usize, npx: usize, npy: usize) -> Result<Vec<u16>> {
        let n_tok = self.load_inputs(inp, npx, npy)?;
        let n_out = n_tok / 4;
        self.run_or_capture(n_tok, w, h, npx)?;
        self.stream.synchronize()?;
        self.dbg("final", &self.merged, n_out * VIS_PROJ);
        let n = n_out * VIS_PROJ;
        let sl = self.merged.try_slice(0..n).ok_or_else(|| anyhow::anyhow!("merged slice"))?;
        Ok(self.stream.clone_dtoh(&sl)?)
    }

    /// Run the encoder for one job and keep the result on the device: `dst` receives the
    /// [n_out, 1536] embeddings and the returned event marks them readable. Nothing here waits for
    /// the GPU, so the host can queue encodes ahead while the decoder stream is running steps.
    pub fn encode_async(&mut self, inp: &[f32], w: usize, h: usize, npx: usize, npy: usize,
                        dst: &mut CudaSlice<u16>) -> Result<CudaEvent> {
        let n_tok = self.load_inputs(inp, npx, npy)?;
        let n = n_tok / 4 * VIS_PROJ;
        let tg = std::time::Instant::now();
        self.run_or_capture(n_tok, w, h, npx)?;
        super::pf_add(6, tg);
        {
            let src = self.merged.try_slice(0..n).ok_or_else(|| anyhow::anyhow!("merged slice"))?;
            let mut d = dst.try_slice_mut(0..n).ok_or_else(|| anyhow::anyhow!("dst slice"))?;
            self.stream.memcpy_dtod(&src, &mut d)
                .map_err(|e| anyhow::anyhow!("vis dtod {:?}", e))?;
        }
        Ok(self.stream.record_event(None).map_err(|e| anyhow::anyhow!("vis event {:?}", e))?)
    }

    /// A device buffer big enough for one job's `rows` merged vision tokens.
    pub fn alloc_vis(&self, rows: usize) -> Result<CudaSlice<u16>> {
        Ok(self.stream.alloc_zeros::<u16>(rows * VIS_PROJ)?)
    }

    /// Run the encode for one patch grid, replaying a cached CUDA graph when the same grid has been
    /// seen before. The first call runs eagerly (so cuBLAS picks its algorithms for these shapes),
    /// then records the same sequence as a graph.
    fn run_or_capture(&mut self, n_tok: usize, w: usize, h: usize, npx: usize) -> Result<()> {
        let key = (npx, n_tok);
        if let Some(graph) = self.graphs.get(&key) {
            graph.launch().map_err(|e| anyhow::anyhow!("vision graph launch {:?}", e))?;
            return Ok(());
        }
        self.encode_body(n_tok, w, h, npx)?;
        self.stream
            .begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("begin_capture {:?}", e))?;
        let captured = self.encode_body(n_tok, w, h, npx);
        let graph = self
            .stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("end_capture returned None"))?;
        captured?;
        graph.upload().map_err(|e| anyhow::anyhow!("graph upload {:?}", e))?;
        if self.graphs.len() >= graph_cap() {
            self.graphs.clear();
        }
        self.graphs.insert(key, graph);
        Ok(())
    }
}

