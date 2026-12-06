// GPU engine: uploads GLM-OCR weights (f16) and runs the text decoder via NVRTC kernels,
// with a persistent KV cache and scratch buffers so it can generate autoregressively.
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use cudarc::cublas::{self, CudaBlas};
use cudarc::cublas::sys as csys;
use cudarc::cublaslt::sys as ltsys;
use half::f16;
use std::os::raw::{c_int, c_void};
use std::sync::atomic::{AtomicI64, Ordering};

/// Accumulators behind `OCR_TIMING=1` that split a batch refill into the parts that can and cannot
/// overlap the decode stream: the encoder-event wait, the device-side prompt assembly, the decoder
/// prefill (cached graph or cold capture), the KV handover into the batch slot, the pixel staging and
/// the vision graph launch.
pub(crate) static PF: [AtomicI64; 7] = [
    AtomicI64::new(0), // 0 vision-event wait
    AtomicI64::new(0), // 1 k_asm_prefill launch
    AtomicI64::new(0), // 2 prefill graph replay
    AtomicI64::new(0), // 3 prefill cold (warm run + capture)
    AtomicI64::new(0), // 4 KV copy + slot seed
    AtomicI64::new(0), // 5 pixel upload host->device
    AtomicI64::new(0), // 6 vision graph launch
];
pub(crate) static PF_COLD: AtomicI64 = AtomicI64::new(0);

pub(crate) fn pf_add(i: usize, t: std::time::Instant) {
    PF[i].fetch_add(t.elapsed().as_micros() as i64, Ordering::Relaxed);
}

use crate::engine::gguf::GgufFile;
use crate::engine::gpu::kernels::{KERNELS, KERNEL_NAMES};

pub mod kernels;
pub mod vision;

/// Default number of sequences decoded in lockstep by the batched path.
pub const B_MAX: usize = 32;
/// Buffer capacity: `OCR_BMAX` may raise the in-flight cap to this without another rebuild, which is
/// how batch width is A/B-measured (a step is dominated by one pass over the weights, so the wider
/// the batch, the cheaper each token).
pub const B_MAX_CAP: usize = 64;

/// `ATTW=0` falls back to the block-wide attention split (two barriers per KV position); the default
/// is the warp-unit online-softmax kernel.
pub fn warp_att() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("ATTW").map(|v| v != "0").unwrap_or(true))
}

/// KV positions handled by one attention warp unit. `ATT_SUB` trades parallelism (more units) against
/// combine work (more partials); 32 measured best on the 6-page suite, 2.74 vs 3.31 ms/token.
pub fn att_sub() -> usize {
    static Z: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *Z.get_or_init(|| {
        if warp_att() {
            std::env::var("ATT_SUB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(32)
                .clamp(8, 128)
        } else {
            128
        }
    })
}

/// Attention partial chunks needed to cover `span` KV positions.
pub fn nch_for(span: usize) -> i32 {
    let sub = att_sub();
    (((span + sub - 1) / sub) as i32).max(1)
}

/// In-flight batch width used by the schedulers, `OCR_BMAX` clamped to `1..=B_MAX_CAP`.
pub fn b_limit() -> usize {
    static L: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("OCR_BMAX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(B_MAX)
            .clamp(1, B_MAX_CAP)
    })
}

/// A ViT pass that never left the device: `buf` holds `[rows, n_embd]` f16 bit patterns and `ev`
/// marks where the vision stream made them readable. This is what makes overlapping the encoder with
/// the decode loop possible - the old hand-off copied up to 12 MB per image into pageable host
/// memory, so the host blocked on the vision stream and the GPU went idle behind it.
pub struct VisBuf {
    /// Shared so the scheduler can keep the buffer alive after handing the job out: a `cudaFree` in
    /// the middle of a batch would synchronize the device.
    pub buf: Arc<CudaSlice<u16>>,
    pub ev: CudaEvent,
    pub rows: usize,
}

/// One image's prefill inputs for the batched OCR path (embeddings + 3D M-RoPE positions).
pub struct BatchEmbeds<'a> {
    pub embeds: &'a [u16],   // [n_cache * E] f16 bits: [text | image | text]; empty when `vis` is set
    pub vis: Option<&'a VisBuf>,   // same data, gathered into `h` on the device instead
    pub pt: &'a [i32],       // [n_cache] M-RoPE t positions
    pub ph: &'a [i32],       // [n_cache] M-RoPE h positions
    pub pw: &'a [i32],       // [n_cache] M-RoPE w positions
    pub n_cache: usize,      // cache slots the prefill fills (== pt.len())
    pub n_rope: usize,       // next scalar rope position after prefill (delta = n_cache - n_rope)
}

/// One job's prefill inputs, owned, so the batch scheduler can ask for them lazily instead of
/// requiring every image to be encoded before the first decode step.
pub struct JobData {
    pub embeds: Vec<u16>,
    pub vis: Option<VisBuf>,
    pub pt: Vec<i32>,
    pub ph: Vec<i32>,
    pub pw: Vec<i32>,
    pub n_cache: usize,
    pub n_rope: usize,
}

impl JobData {
    pub fn refs(&self) -> BatchEmbeds<'_> {
        BatchEmbeds {
            embeds: &self.embeds,
            vis: self.vis.as_ref(),
            pt: &self.pt,
            ph: &self.ph,
            pw: &self.pw,
            n_cache: self.n_cache,
            n_rope: self.n_rope,
        }
    }
}

/// What the batch scheduler asks of its caller. `Lookahead` fires once per decode chunk *after* those
/// steps are queued, so the caller can put the next images' ViT passes on the vision stream and have
/// them overlap the batch; `Provide(pos)` hands over job `pos`, blocking only if the lookahead has not
/// reached it yet.
pub enum JobRequest {
    Lookahead,
    Provide(usize),
}

/// cuBLASLt with heuristic algorithm selection — the path llama.cpp uses for every GEMM. `GemmEx`
/// pins one fixed kernel, which leaves most of the weight stream unused on the skinny decode shapes
/// (n = batch rows); Lt asks for the best algo for the exact (m, n, k) and gets split-K / wider tiles
/// in return. Algos are cached per shape because the heuristic query is host work.
///
/// `ACC16=1` accumulates the f16 GEMMs in f16 instead of f32. `src/bin/mmprobe.rs` measures
/// 145-231 TFLOPS against 94-124 for the same operands, worth ~15% of the batched run and 10% of
/// a ViT encode, and `tools/qcmp.py` finds no change in how close the six pages sit to llama.cpp
/// (4 of 6 identical, mean similarity 0.9987 either way). It is still off by default: an f16
/// accumulator makes a result depend on the GEMM's tiling, so ~2 of 64 batched strips and 1 of 16
/// crops stop matching their own sequential run bit for bit, and the engine's contract is that
/// nothing but the hardware changes a result.
fn acc16() -> bool {
    std::env::var("ACC16").map(|v| v != "0").unwrap_or(false)
}

/// Use the tensor-core causal flash attention for the decoder prefill (`k_dec_pfa2`) instead of the
/// original SIMT kernel. The latter scored lane-per-key through a float shared tile at ~3.5 TFLOPS,
/// so a 4047-token prompt spent ~300 ms on attention against ~70 ms for every GEMM in that prompt.
/// Same arithmetic, same order of accumulation per output element, so the outputs stay what they were.
fn prefill_mma() -> bool {
    std::env::var("PREF_MMA").map(|v| v != "0").unwrap_or(true)
}

pub struct LtGemms {
    handle: ltsys::cublasLtHandle_t,
    pref: ltsys::cublasLtMatmulPreference_t,
    ws_ptr: u64,
    ws_size: usize,
    _ws: CudaSlice<u8>,
    algos: std::cell::RefCell<std::collections::HashMap<(i32, i32, i32, bool, bool, bool), ltsys::cublasLtMatmulAlgo_t>>,
}

impl LtGemms {
    fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        use cudarc::cublaslt::result as lt;
        let handle = lt::create_handle().map_err(|e| anyhow::anyhow!("lt handle {:?}", e))?;
        let ws_size = 32usize * 1024 * 1024;
        let ws = stream.alloc_zeros::<u8>(ws_size)?;
        let (ws_ptr, _) = ws.device_ptr(stream);
        let pref = lt::create_matmul_pref().map_err(|e| anyhow::anyhow!("lt pref {:?}", e))?;
        unsafe {
            lt::set_matmul_pref_attribute(
                pref,
                ltsys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_size) as *const usize as *const c_void,
                std::mem::size_of::<usize>(),
            )
            .map_err(|e| anyhow::anyhow!("lt pref attr {:?}", e))?;
        }
        Ok(Self { handle, pref, ws_ptr: ws_ptr as u64, ws_size, _ws: ws, algos: Default::default() })
    }

    /// Same as [`LtGemms::gemm`] with the bias added inside the epilogue (`CUBLASLT_EPILOGUE_BIAS`),
    /// which is what removes a whole read/write pass over the activation tensor — GemmEx cannot do
    /// this, so the engine currently launches a separate `k_addbias` node after every projection.
    fn gemm_bias(&self, wp: u64, xp: u64, bp: u64, op: u64, n: i32, k: i32, t: i32,
               stream: &Arc<CudaStream>) -> Result<()> {
        use cudarc::cublaslt::result as lt;
        let (a16, f32out) = (acc16(), false);
        let key = (n, k, t, f32out, a16, false);
        let cached = self.algos.borrow().get(&key).copied();
        let desc = lt::create_matmul_desc(
            if a16 { ltsys::cublasComputeType_t::CUBLAS_COMPUTE_16F } else { ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F },
            if a16 { ltsys::cudaDataType_t::CUDA_R_16F } else { ltsys::cudaDataType_t::CUDA_R_32F })
            .map_err(|e| anyhow::anyhow!("lt desc {:?}", e))?;
        // CUBLAS_OP_T / CUBLAS_OP_N and CUBLASLT_EPILOGUE_BIAS as plain ints: the Lt attributes want
        // 4-byte C enums and the two crates bind those types separately.
        let (ta, tb, epi): (i32, i32, i32) = (1, 0, 4);
        unsafe {
            for (attr, val) in [
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const i32 as *const c_void),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const i32 as *const c_void),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE, &epi as *const i32 as *const c_void),
            ] {
                lt::set_matmul_desc_attribute(desc, attr, val, std::mem::size_of::<i32>())
                    .map_err(|e| anyhow::anyhow!("lt desc attr {:?}", e))?;
            }
            lt::set_matmul_desc_attribute(
                desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bp as *const u64 as *const c_void,
                std::mem::size_of::<u64>(),
            )
            .map_err(|e| anyhow::anyhow!("lt bias ptr {:?}", e))?;
        }
        let (la, lb, lc) = unsafe {
            (lt::create_matrix_layout(ltsys::cudaDataType_t::CUDA_R_16F, k as u64, n as u64, k as i64),
             lt::create_matrix_layout(ltsys::cudaDataType_t::CUDA_R_16F, k as u64, t as u64, k as i64),
             lt::create_matrix_layout(ltsys::cudaDataType_t::CUDA_R_16F, n as u64, t as u64, n as i64))
        };
        let (la, lb, lc) = unsafe {
            (la.map_err(|e| anyhow::anyhow!("lt layout {:?}", e))?,
             lb.map_err(|e| anyhow::anyhow!("lt layout {:?}", e))?,
             lc.map_err(|e| anyhow::anyhow!("lt layout {:?}", e))?)
        };
        let algo = match cached {
            Some(a) => a,
            None => {
                let h = unsafe {
                    lt::get_matmul_algo_heuristic(self.handle, desc, la, lb, lc, lc, self.pref)
                        .map_err(|e| anyhow::anyhow!("lt heuristic {:?}", e))?
                };
                self.algos.borrow_mut().insert(key, h.algo);
                h.algo
            }
        };
        let (alpha32, beta32) = (1.0f32, 0.0f32);
        let (alpha16, beta16) = (f16::ONE, f16::ZERO);
        let (sa, sb) = if a16 {
            (&alpha16 as *const f16 as *const c_void, &beta16 as *const f16 as *const c_void)
        } else {
            (&alpha32 as *const f32 as *const c_void, &beta32 as *const f32 as *const c_void)
        };
        let res = unsafe {
            lt::matmul(
                self.handle, desc,
                sa,
                sb,
                wp as *const c_void, la,
                xp as *const c_void, lb,
                op as *const c_void, lc,
                op as *mut c_void, lc,
                &algo as *const _,
                self.ws_ptr as *mut c_void,
                self.ws_size,
                stream.cu_stream() as *mut c_void as *mut ltsys::CUstream_st,
            )
        };
        unsafe {
            let _ = lt::destroy_matrix_layout(la);
            let _ = lt::destroy_matrix_layout(lb);
            let _ = lt::destroy_matrix_layout(lc);
            let _ = lt::destroy_matmul_desc(desc);
        }
        res.map_err(|e| anyhow::anyhow!("lt matmul bias {:?}", e))
    }

    /// out[t][n] = x[t][k] @ w[n][k]^T for f16 in, f16 or f32 out, on the column-major cublas view
    /// (m = n, n = t, k = k, opA = T).
    fn gemm(&self, wp: u64, xp: u64, op: u64, n: i32, k: i32, t: i32, f32out: bool,
            stream: &Arc<CudaStream>) -> Result<()> {
        use cudarc::cublaslt::result as lt;
        let dt_out = if f32out {
            ltsys::cudaDataType_t::CUDA_R_32F
        } else {
            ltsys::cudaDataType_t::CUDA_R_16F
        };
        let a16 = acc16();
        let key = (n, k, t, f32out, a16, false);
        let cached = self.algos.borrow().get(&key).copied();
        let desc = lt::create_matmul_desc(
            if a16 { ltsys::cublasComputeType_t::CUBLAS_COMPUTE_16F } else { ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F },
            if a16 { ltsys::cudaDataType_t::CUDA_R_16F } else { ltsys::cudaDataType_t::CUDA_R_32F })
            .map_err(|e| anyhow::anyhow!("lt desc {:?}", e))?;
        let (la, lb, lc) = unsafe {
            // CUBLAS_OP_T / CUBLAS_OP_N as plain ints: the Lt attribute wants a 4-byte
            // cublasOperation_t and the two crates bind it as different Rust enums.
            let (ta, tb): (i32, i32) = (1, 0);
            for (attr, val) in [
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const _ as *const c_void),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const _ as *const c_void),
            ] {
                lt::set_matmul_desc_attribute(desc, attr, val, std::mem::size_of::<i32>())
                    .map_err(|e| anyhow::anyhow!("lt desc attr {:?}", e))?;
            }
            let a = lt::create_matrix_layout(ltsys::cudaDataType_t::CUDA_R_16F, k as u64, n as u64, k as i64)
                .map_err(|e| anyhow::anyhow!("lt layout {:?}", e))?;
            let b = lt::create_matrix_layout(ltsys::cudaDataType_t::CUDA_R_16F, k as u64, t as u64, k as i64)
                .map_err(|e| anyhow::anyhow!("lt layout {:?}", e))?;
            let c = lt::create_matrix_layout(dt_out, n as u64, t as u64, n as i64)
                .map_err(|e| anyhow::anyhow!("lt layout {:?}", e))?;
            (a, b, c)
        };
        let algo = match cached {
            Some(a) => a,
            None => {
                let h = unsafe {
                    lt::get_matmul_algo_heuristic(self.handle, desc, la, lb, lc, lc, self.pref)
                        .map_err(|e| anyhow::anyhow!("lt heuristic {:?}", e))?
                };
                self.algos.borrow_mut().insert(key, h.algo);
                h.algo
            }
        };
        let (alpha32, beta32) = (1.0f32, 0.0f32);
        let (alpha16, beta16) = (f16::ONE, f16::ZERO);
        let (sa, sb) = if a16 {
            (&alpha16 as *const f16 as *const c_void, &beta16 as *const f16 as *const c_void)
        } else {
            (&alpha32 as *const f32 as *const c_void, &beta32 as *const f32 as *const c_void)
        };
        let res = unsafe {
            lt::matmul(
                self.handle, desc,
                sa,
                sb,
                wp as *const c_void, la,
                xp as *const c_void, lb,
                op as *const c_void, lc,
                op as *mut c_void, lc,
                &algo as *const _,
                self.ws_ptr as *mut c_void,
                self.ws_size,
                stream.cu_stream() as *mut c_void as *mut ltsys::CUstream_st,
            )
        };
        unsafe {
            let _ = lt::destroy_matrix_layout(la);
            let _ = lt::destroy_matrix_layout(lb);
            let _ = lt::destroy_matrix_layout(lc);
            let _ = lt::destroy_matmul_desc(desc);
        }
        res.map_err(|e| anyhow::anyhow!("lt matmul {:?}", e))
    }

    /// The same projection with e4m3 operands: `wp`/`xp` are fp8 code bytes and `wscale`/`ascale` are
    /// device f32 slots holding the *dequant* scales, applied by the kernel through A_SCALE_POINTER /
    /// B_SCALE_POINTER, with the bias folded in. This is the only quantized contract cuBLASLt offers on
    /// sm_120 - `mmprobe` finds no algorithm at all for VEC128 / OUTER_VEC / MXFP8 scaling, so each
    /// operand gets one scale for the whole tensor - and it is worth 271-357 TFLOPS against 112-118
    /// for the f16 version of the same ViT shapes.
    fn gemm_f8(&self, wp: u64, xp: u64, bp: u64, op: u64, n: i32, k: i32, t: i32,
               wscale: u64, ascale: u64, stream: &Arc<CudaStream>) -> Result<()> {
        use cudarc::cublaslt::result as lt;
        let key = (n, k, t, false, false, true);
        let cached = self.algos.borrow().get(&key).copied();
        let desc = lt::create_matmul_desc(ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                                          ltsys::cudaDataType_t::CUDA_R_32F)
            .map_err(|e| anyhow::anyhow!("lt f8 desc {:?}", e))?;
        let (ta, tb, epi): (i32, i32, i32) = (1, 0, 4);
        let (ws, as_) = (wscale, ascale);
        unsafe {
            // (attribute, value pointer, size in bytes) - the enums are 4 bytes and the scale
            // operands are device pointers, so the size cannot be derived from the cast target.
            let attrs: [(ltsys::cublasLtMatmulDescAttributes_t, *const c_void, usize); 5] = [
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const i32 as *const c_void, 4),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const i32 as *const c_void, 4),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE, &epi as *const i32 as *const c_void, 4),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws as *const u64 as *const c_void, 8),
                (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &as_ as *const u64 as *const c_void, 8),
            ];
            for (attr, val, sz) in attrs.iter() {
                lt::set_matmul_desc_attribute(desc, *attr, *val, *sz)
                    .map_err(|e| anyhow::anyhow!("lt f8 attr {:?}", e))?;
            }
            lt::set_matmul_desc_attribute(
                desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bp as *const u64 as *const c_void,
                std::mem::size_of::<u64>(),
            ).map_err(|e| anyhow::anyhow!("lt f8 bias {:?}", e))?;
        }
        let dt8 = ltsys::cudaDataType_t::CUDA_R_8F_E4M3;
        let (la, lb, lc) = unsafe {
            (lt::create_matrix_layout(dt8, k as u64, n as u64, k as i64),
             lt::create_matrix_layout(dt8, k as u64, t as u64, k as i64),
             lt::create_matrix_layout(ltsys::cudaDataType_t::CUDA_R_16F, n as u64, t as u64, n as i64))
        };
        let (la, lb, lc) = unsafe {
            (la.map_err(|e| anyhow::anyhow!("lt f8 la {:?}", e))?,
             lb.map_err(|e| anyhow::anyhow!("lt f8 lb {:?}", e))?,
             lc.map_err(|e| anyhow::anyhow!("lt f8 lc {:?}", e))?)
        };
        let algo = match cached {
            Some(a) => a,
            None => {
                let h = unsafe {
                    lt::get_matmul_algo_heuristic(self.handle, desc, la, lb, lc, lc, self.pref)
                        .map_err(|e| anyhow::anyhow!("lt f8 heuristic {:?}", e))?
                };
                self.algos.borrow_mut().insert(key, h.algo);
                h.algo
            }
        };
        let (alpha32, beta32) = (1.0f32, 0.0f32);
        let res = unsafe {
            lt::matmul(
                self.handle, desc,
                &alpha32 as *const f32 as *const c_void,
                &beta32 as *const f32 as *const c_void,
                wp as *const c_void, la,
                xp as *const c_void, lb,
                op as *const c_void, lc,
                op as *mut c_void, lc,
                &algo as *const _,
                self.ws_ptr as *mut c_void,
                self.ws_size,
                stream.cu_stream() as *mut c_void as *mut ltsys::CUstream_st,
            )
        };
        unsafe {
            let _ = lt::destroy_matrix_layout(la);
            let _ = lt::destroy_matrix_layout(lb);
            let _ = lt::destroy_matrix_layout(lc);
            let _ = lt::destroy_matmul_desc(desc);
        }
        res.map_err(|e| anyhow::anyhow!("lt f8 matmul {:?}", e))
    }
}

/// cuBLAS f16 tensor-core GEMM for prefill: out[T,N] = x[T,K] @ w[N,K]^T via raw device pointers.
/// Row-major x[T,K]/w[N,K]/out[T,N] map to col-major C[N,T]=op(A=w)^T @ op(B=x), lda=ldb=K, ldc=N.
unsafe fn blas_gemm(handle: csys::cublasHandle_t, wp: u64, xp: u64, op: u64, n: i32, k: i32, t: i32) -> Result<()> {
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let (ah, bh) = (f16::ONE, f16::ZERO);
    let a16 = acc16();
    let (sa, sb) = if a16 {
        (&ah as *const f16 as *const c_void, &bh as *const f16 as *const c_void)
    } else {
        (&alpha as *const f32 as *const c_void, &beta as *const f32 as *const c_void)
    };
    cublas::result::gemm_ex(
        handle,
        csys::cublasOperation_t::CUBLAS_OP_T,
        csys::cublasOperation_t::CUBLAS_OP_N,
        n, t, k,
        sa,
        wp as *const c_void, csys::cudaDataType_t::CUDA_R_16F, k,
        xp as *const c_void, csys::cudaDataType_t::CUDA_R_16F, k,
        sb,
        op as *mut c_void, csys::cudaDataType_t::CUDA_R_16F, n,
        if a16 { csys::cublasComputeType_t::CUBLAS_COMPUTE_16F } else { csys::cublasComputeType_t::CUBLAS_COMPUTE_32F },
        csys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
    ).map_err(|e| anyhow::anyhow!("gemm_ex {:?}", e))
}

/// Batched f16 GEMM with explicit leading dims/strides (col-major cublas view):
/// C[b,m,n](ldc, stride_c) = op(A[b])(lda, stride_a) x op(B[b])(ldb, stride_b), reduction dim k.
unsafe fn blas_gemm_sb(handle: csys::cublasHandle_t, ap: u64, bp: u64, cp: u64,
                      m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32,
                      sa: i64, sb: i64, sc: i64, batch: i32, alpha: f32) -> Result<()> {
    let a1 = alpha; let b0 = 0.0f32;
    cublas::result::gemm_strided_batched_ex(
        handle,
        csys::cublasOperation_t::CUBLAS_OP_N, csys::cublasOperation_t::CUBLAS_OP_N,
        m, n, k,
        (&a1) as *const f32 as *const c_void,
        ap as *const c_void, csys::cudaDataType_t::CUDA_R_16F, lda, sa,
        bp as *const c_void, csys::cudaDataType_t::CUDA_R_16F, ldb, sb,
        (&b0) as *const f32 as *const c_void,
        cp as *mut c_void, csys::cudaDataType_t::CUDA_R_16F, ldc, sc,
        batch,
        csys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        csys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
    ).map_err(|e| anyhow::anyhow!("gemm_sb {:?}", e))
}

/// Same but with A transposed (used for S = K^T-ish scores).
unsafe fn blas_gemm_sb_ta(handle: csys::cublasHandle_t, ap: u64, bp: u64, cp: u64,
                        m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32,
                        sa: i64, sb: i64, sc: i64, batch: i32, alpha: f32) -> Result<()> {
    let a1 = alpha; let b0 = 0.0f32;
    cublas::result::gemm_strided_batched_ex(
        handle,
        csys::cublasOperation_t::CUBLAS_OP_T, csys::cublasOperation_t::CUBLAS_OP_N,
        m, n, k,
        (&a1) as *const f32 as *const c_void,
        ap as *const c_void, csys::cudaDataType_t::CUDA_R_16F, lda, sa,
        bp as *const c_void, csys::cudaDataType_t::CUDA_R_16F, ldb, sb,
        (&b0) as *const f32 as *const c_void,
        cp as *mut c_void, csys::cudaDataType_t::CUDA_R_16F, ldc, sc,
        batch,
        csys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        csys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
    ).map_err(|e| anyhow::anyhow!("gemm_sb_ta {:?}", e))
}


/// Batched-free f16-in / f32-out skinny GEMM: out[b,N](f32) = x[b,K] @ w[N,K]^T.
unsafe fn blas_gemm_f32out(handle: csys::cublasHandle_t, wp: u64, xp: u64, op: u64,
                           n: i32, k: i32, t: i32) -> Result<()> {
    let a1 = 1.0f32; let b0 = 0.0f32;
    cublas::result::gemm_ex(
        handle,
        csys::cublasOperation_t::CUBLAS_OP_T, csys::cublasOperation_t::CUBLAS_OP_N,
        n, t, k,
        (&a1) as *const f32 as *const c_void,
        wp as *const c_void, csys::cudaDataType_t::CUDA_R_16F, k,
        xp as *const c_void, csys::cudaDataType_t::CUDA_R_16F, k,
        (&b0) as *const f32 as *const c_void,
        op as *mut c_void, csys::cudaDataType_t::CUDA_R_32F, n,
        csys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        csys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
    ).map_err(|e| anyhow::anyhow!("gemm_ex_f32out {:?}", e))
}


pub struct MtpHead {
    pub enorm: CudaSlice<u16>,
    pub hnorm: CudaSlice<u16>,
    pub eh_proj: CudaSlice<u16>,       // [1536, 3072]
    pub embed_tokens: CudaSlice<u16>,  // [59392, 1536]
    pub shared_head_norm: CudaSlice<u16>,
    pub shared_head_head: CudaSlice<u16>, // [59392, 1536]
    // blk.16 transformer layer
    pub attn_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub ffn_norm: CudaSlice<u16>,
    pub post_ffw_norm: CudaSlice<u16>,
    pub wq: CudaSlice<u16>,   // [2048, 1536]
    pub wk: CudaSlice<u16>,   // [1024, 1536]
    pub wv: CudaSlice<u16>,   // [1024, 1536]
    pub wo: CudaSlice<u16>,   // [1536, 2048]
    pub ffn_up: CudaSlice<u16>,   // [9216, 1536]
    pub ffn_down: CudaSlice<u16>, // [1536, 4608]
}

/// Load one or more Q8_0 tensors (same inner dimension) and upload them as one concatenated
/// [`Q8W`], matching the row order of the fused f16 matrices used by the cuBLAS paths.
fn q8_upload(g: &GgufFile, stream: &Arc<CudaStream>, names: &[String]) -> Result<Q8W> {
    let mut vals: Vec<i8> = Vec::new();
    let mut scales: Vec<u16> = Vec::new();
    let mut rows = 0usize;
    let mut k = 0usize;
    for n in names {
        let d = g.to_q8(n)?;
        if k == 0 {
            k = d.k;
        } else {
            anyhow::ensure!(d.k == k, "q8_upload: {} has k={} expected {}", n, d.k, k);
        }
        vals.extend_from_slice(&d.vals);
        scales.extend_from_slice(&d.scales);
        rows += d.rows;
    }
    Ok(Q8W {
        v: stream.clone_htod(&vals)?,
        s: stream.clone_htod(&scales)?,
        rows,
        k,
    })
}

/// Expand a row range of a Q8_0 matrix back to f16 on the device (one `k_deq_q8` pass).
/// Bit-identical to the host dequantization (`d * q` in f32, then round to f16) but 683M weights are
/// never walked on the CPU.
fn deq_rows(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    v: &CudaView<'_, i8>,
    s: &CudaView<'_, u16>,
    rows: usize,
    k: usize,
) -> Result<CudaSlice<u16>> {
    let n = rows * k;
    let mut out = stream.alloc_zeros::<u16>(n)?;
    let cfg = LaunchConfig {
        grid_dim: (((n / 4 + 255) / 256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(f)
            .arg(v)
            .arg(s)
            .arg(&mut out)
            .arg(&(n as i32))
            .arg(&(k as i32))
            .launch(cfg)?
    };
    Ok(out)
}

fn deq_f16(stream: &Arc<CudaStream>, f: &CudaFunction, q: &Q8W) -> Result<CudaSlice<u16>> {
    let v = q.v.slice(0..q.rows * q.k);
    let s = q.s.slice(0..q.rows * (q.k >> 5));
    deq_rows(stream, f, &v, &s, q.rows, q.k)
}

/// Upload one weight tensor as f16, going through the Q8_0 -> f16 device path when the tensor is
/// quantized (the usual case) and the plain host conversion otherwise (norms are f32).
fn upl_f16(stream: &Arc<CudaStream>, f_deq: &CudaFunction, g: &GgufFile, name: &str) -> Result<CudaSlice<u16>> {
    if let Ok(d) = g.to_q8(name) {
        let q = Q8W {
            v: stream.clone_htod(&d.vals)?,
            s: stream.clone_htod(&d.scales)?,
            rows: d.rows,
            k: d.k,
        };
        return deq_f16(stream, f_deq, &q);
    }
    let v = g.to_f16(name)?;
    let bits: Vec<u16> = v.iter().map(|h| h.to_bits()).collect();
    Ok(stream.clone_htod(&bits)?)
}

pub struct GpuLayer {
    pub attn_norm: CudaSlice<u16>,
    pub post_attn_norm: CudaSlice<u16>,
    pub ffn_norm: CudaSlice<u16>,
    pub post_ffw_norm: CudaSlice<u16>,
    pub wq: CudaSlice<u16>,
    pub wk: CudaSlice<u16>,
    pub wv: CudaSlice<u16>,
    pub wqkv: CudaSlice<u16>,  // [qd+2kd, e] row-major concat of wq||wk||wv (fused decode gemv)
    pub wo: CudaSlice<u16>,
    pub ffn_up: CudaSlice<u16>,
    pub ffn_down: CudaSlice<u16>,
    // Q8_0 copies of the same projections, used by the single-token decode GEMVs: they halve the
    // bytes read per token, which is what that path is limited by.
    pub q8_qkv: Q8W,
    pub q8_o: Q8W,
    pub q8_up: Q8W,
    pub q8_dn: Q8W,
}

/// A Q8_0 matrix on the device: row-major quants plus the per-32-element f16 scales.
pub struct Q8W {
    pub v: CudaSlice<i8>,
    pub s: CudaSlice<u16>,
    pub rows: usize,
    pub k: usize,
}

pub struct Engine {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    blas: CudaBlas,
    funcs: HashMap<String, CudaFunction>,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub theta: f32,
    pub max_seq: usize,
    /// Per-sequence slot stride inside the batched KV caches (smaller than max_seq on purpose).
    pub b_seq: usize,
    /// Number of sequences the batched KV caches are currently sized for.
    pub b_alloc: usize,
    /// Fixed prompt prefix/suffix token ids (`pre` then `post`), on the device, for `k_asm_prefill`.
    asm_ids: CudaSlice<i32>,
    asm_pre: i32,
    /// Captured prefill forwards, keyed by prompt length. Each entry owns the three M-RoPE position
    /// arrays the captured kernels read.
    pgraphs: std::collections::HashMap<usize, (cudarc::driver::CudaGraph, CudaSlice<i32>, CudaSlice<i32>, CudaSlice<i32>)>,
    // weights
    pub embd: CudaSlice<u16>,
    pub out_w: CudaSlice<u16>,
    pub q8_outw: Q8W,
    pub out_norm: CudaSlice<u16>,
    pub layers: Vec<GpuLayer>,
    // kv cache (per layer, [max_seq*kd] f16)
    kcache: Vec<CudaSlice<u16>>,
    vcache: Vec<CudaSlice<u16>>,
    // scratch
    h: CudaSlice<u16>,
    x: CudaSlice<u16>,
    q: CudaSlice<u16>,
    att: CudaSlice<u16>,
    o: CudaSlice<u16>,
    tmp: CudaSlice<u16>,
    up: CudaSlice<u16>,
    act: CudaSlice<u16>,
    down: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    // Q8_0 activation copies for the dp4a decode GEMV: `q*` are int8 quants, `q*s` the per-32-block
    // f32 scales. One buffer per vector the decode step feeds to a GEMV, because `x` is consumed
    // twice (QKV and up) and its copy has to outlive the attention stage.
    qx: CudaSlice<i8>,
    qxs: CudaSlice<f32>,
    qatt: CudaSlice<i8>,
    qatts: CudaSlice<f32>,
    qact: CudaSlice<i8>,
    qacts: CudaSlice<f32>,
    qhn: CudaSlice<i8>,
    /// split-K scratch for the short-and-fat decode GEMVs ([4][n_embd] floats)
    sk: CudaSlice<f32>,
    qhns: CudaSlice<f32>,
    argmax_out: CudaSlice<i32>,
    tok_buf: CudaSlice<i32>,
    // graphed-decode state
    pos_dev: CudaSlice<i32>,     // [1] current position counter
    kscratch: CudaSlice<u16>,    // [kd] this step's k
    vscratch: CudaSlice<u16>,    // [kd] this step's v
    out_tokens: CudaSlice<i32>,  // [max_seq] generated tokens
    // flash-decoding partial buffers
    fd_pout: CudaSlice<f32>,     // [NQ * n_chunks_max * HD]
    fd_pmax: CudaSlice<f32>,     // [NQ * n_chunks_max]
    fd_psum: CudaSlice<f32>,     // [NQ * n_chunks_max]
    // MTP (NEXTN) speculative head
    mtp: MtpHead,
    mtp_emb: CudaSlice<u16>,     // [E]
    mtp_a: CudaSlice<u16>,       // [E] en / hn2
    mtp_b: CudaSlice<u16>,       // [E] hn
    mtp_cat: CudaSlice<u16>,     // [2E]
    mtp_proj: CudaSlice<u16>,    // [E] MTP residual stream
    mtp_argmax: CudaSlice<i32>,  // [1]
    // MTP full-context state
    mtp_kcache: CudaSlice<u16>,  // [max_seq*kd]
    mtp_vcache: CudaSlice<u16>,  // [max_seq*kd]
    mtp_in: CudaSlice<u16>,      // [max_seq*E] MTP residual stream (batch)
    mtp_en: CudaSlice<u16>,      // [max_seq*E]
    mtp_cat_all: CudaSlice<u16>, // [max_seq*2E]
    mtp_emb_all: CudaSlice<u16>, // [max_seq*E]
    // batched decode state (B_MAX sequences in lockstep; separate caches so single-stream is untouched)
    bkcache: Vec<CudaSlice<u16>>,  // per layer [B_MAX*max_seq*kd]
    bvcache: Vec<CudaSlice<u16>>,
    bpos: CudaSlice<i32>,     // [B_MAX] cache index / seq counter per sequence
    bdelta: CudaSlice<i32>,   // [B_MAX] cache_index - rope_position
    bbase: CudaSlice<i32>,    // [B_MAX] prefill length (record index base)
    bdone: CudaSlice<i32>,    // [B_MAX] EOS-frozen flag
    btok: CudaSlice<i32>,     // [B_MAX] next token to embed per sequence
    bargmax: CudaSlice<i32>,  // [B_MAX]
    bout: CudaSlice<i32>,     // [B_MAX*max_seq] generated tokens per sequence
    blogits: CudaSlice<f32>,  // [B_MAX*n_vocab]
    lt: Option<LtGemms>,
    bks: CudaSlice<u16>,      // [B_MAX*kd] this step's k per sequence
    bvs: CudaSlice<u16>,      // [B_MAX*kd]
    bfd_pout: CudaSlice<f32>, // [B_MAX*NQ*nch_max*HD]
    bfd_pmax: CudaSlice<f32>,
    bfd_psum: CudaSlice<f32>,
}

impl Engine {
    /// Grow the batched KV slots to the shape of the batch actually being run. Sizing by the real
    /// batch width matters: a fixed B_MAX-wide cache turns one long document into ~10 GB of slots.
    pub fn ensure_batch_seq(&mut self, need: usize, b: usize) -> Result<()> {
        const BATCH_SEQ_CAP: usize = 8192;
        anyhow::ensure!(
            need <= BATCH_SEQ_CAP,
            "batched prefill {} exceeds the {} slot cap; run this image single-stream",
            need,
            BATCH_SEQ_CAP
        );
        // Exact, not rounded up to a power of two: the window each slot gets is what caps the batch
        // width (`MAX_BATCH_SLOTS / depth`), so rounding 2.4k up to 4k halves it for nothing. Nothing
        // else needs a power of two - the stride only ever indexes rows - and the window only grows,
        // so a second group with a smaller deepest job does not pay for another reallocation.
        let new_seq = self.b_seq.max(need.max(64));
        if new_seq == self.b_seq && b <= self.b_alloc {
            return Ok(());
        }
        let kd = self.n_kv * self.head_dim;
        let s = &self.stream;
        let mut kc = Vec::with_capacity(self.layers.len());
        let mut vc = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            kc.push(s.alloc_zeros::<u16>(b * new_seq * kd)?);
            vc.push(s.alloc_zeros::<u16>(b * new_seq * kd)?);
        }
        self.bkcache = kc; self.bvcache = vc;
        self.bout = s.alloc_zeros::<i32>(b * new_seq)?;
        let nch = (new_seq + att_sub() - 1) / att_sub();
        self.bfd_pout = s.alloc_zeros::<f32>(b * self.n_head * nch * self.head_dim)?;
        self.bfd_pmax = s.alloc_zeros::<f32>(b * self.n_head * nch)?;
        self.bfd_psum = s.alloc_zeros::<f32>(b * self.n_head * nch)?;
        self.b_seq = new_seq;
        self.b_alloc = b;
        eprintln!("[gpu] batched slots: {} sequences x {} ({} bytes KV per sequence, ~{:.1} GB total)",
            b, new_seq, 2 * new_seq * kd * 2 * self.layers.len(),
            (2.0 * b as f64 * new_seq as f64 * kd as f64 * 2.0 * self.layers.len() as f64) / 1e9);
        Ok(())
    }

    pub fn new(g: &GgufFile, max_seq: usize) -> Result<Self> {
        let ctx = CudaContext::new(0).context("CudaContext")?;
        // Single stream + manual sync: disable cross-stream event tracking so kernels carry no
        // inter-stream event deps (which are illegal during CUDA graph capture).
        unsafe { ctx.disable_event_tracking(); }
        let cuda_inc = std::env::var("CUDA_PATH")
            .map(|p| format!("{}\\include", p))
            .unwrap_or_else(|_| "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2\\include".to_string());
        let opts = CompileOptions { include_paths: vec![cuda_inc], arch: Some("sm_120"), ..Default::default() };
        let t_nvrtc = std::time::Instant::now();
        let ptx = compile_ptx_with_opts(KERNELS, opts).map_err(|e| anyhow::anyhow!("nvrtc compile: {:?}", e))?;
        if std::env::var("OCR_TIMING").map(|v| v != "0").unwrap_or(false) {
            eprintln!("[LOAD] nvrtc {:.0}ms", t_nvrtc.elapsed().as_secs_f64() * 1e3);
        }
        let t_ptx = std::time::Instant::now();
        let module = ctx.load_module(ptx)?;
        if std::env::var("OCR_TIMING").map(|v| v != "0").unwrap_or(false) {
            eprintln!("[LOAD] module JIT {:.0}ms", t_ptx.elapsed().as_secs_f64() * 1e3);
        }
        let mut funcs = HashMap::new();
        for name in KERNEL_NAMES { funcs.insert(name.to_string(), module.load_function(name)?); }
        let stream = ctx.new_stream()?;   // non-default stream: required for CUDA graph capture
        let blas = CudaBlas::new(stream.clone()).map_err(|e| anyhow::anyhow!("cublas init {:?}", e))?;

        let n_embd = g.meta_u32("glm4.embedding_length").unwrap() as usize;
        let n_ff = g.meta_u32("glm4.feed_forward_length").unwrap() as usize;
        let n_head = g.meta_u32("glm4.attention.head_count").unwrap() as usize;
        let n_kv = g.meta_u32("glm4.attention.head_count_kv").unwrap() as usize;
        let head_dim = g.meta_u32("glm4.attention.key_length").unwrap() as usize;
        let n_layer = (g.meta_u32("glm4.block_count").unwrap() - g.meta_u32("glm4.nextn_predict_layers").unwrap_or(0)) as usize;
        let eps = g.meta_f32("glm4.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let theta = g.meta_f32("glm4.rope.freq_base").unwrap_or(10000.0);
        let n_vocab = g.tensor("token_embd.weight")?.dims[1] as usize;
        let kd = n_kv * head_dim;
        let qd = n_head * head_dim;

        let f_deq = funcs
            .get("k_deq_q8")
            .ok_or_else(|| anyhow::anyhow!("k_deq_q8"))?
            .clone();
        let upl = |s: &Arc<CudaStream>, name: &str| -> Result<CudaSlice<u16>> {
            let v = g.to_f16(name)?;
            let bits: Vec<u16> = v.iter().map(|h| h.to_bits()).collect();
            Ok(s.clone_htod(&bits)?)
        };
        eprintln!("[gpu] uploading weights (f16)...");
        let embd = upl_f16(&stream, &f_deq, &g, "token_embd.weight")?;
        let out_w = upl_f16(&stream, &f_deq, &g, "output.weight")?;
        let q8_outw = q8_upload(&g, &stream, &["output.weight".to_string()])?;
        let out_norm = upl(&stream, "output_norm.weight")?;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{}.{}", i, s);
            let q8_qkv = q8_upload(&g, &stream, &[p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")])?;
            let q8_o = q8_upload(&g, &stream, &[p("attn_output.weight")])?;
            let q8_up = q8_upload(&g, &stream, &[p("ffn_up.weight")])?;
            let q8_dn = q8_upload(&g, &stream, &[p("ffn_down.weight")])?;
            // Every f16 copy is expanded from the q8 bytes already on the device: the host packs
            // each tensor exactly once (inside q8_upload) and never converts a weight again.
            let wqkv = deq_f16(&stream, &f_deq, &q8_qkv)?;
            let e1 = q8_qkv.k;
            let wq = {
                let v = q8_qkv.v.slice(0..qd * e1);
                let s = q8_qkv.s.slice(0..qd * (e1 >> 5));
                deq_rows(&stream, &f_deq, &v, &s, qd, e1)?
            };
            let wk = {
                let v = q8_qkv.v.slice(qd * e1..(qd + kd) * e1);
                let s = q8_qkv.s.slice(qd * (e1 >> 5)..(qd + kd) * (e1 >> 5));
                deq_rows(&stream, &f_deq, &v, &s, kd, e1)?
            };
            let wv = {
                let v = q8_qkv.v.slice((qd + kd) * e1..(qd + 2 * kd) * e1);
                let s = q8_qkv.s.slice((qd + kd) * (e1 >> 5)..(qd + 2 * kd) * (e1 >> 5));
                deq_rows(&stream, &f_deq, &v, &s, kd, e1)?
            };
            let wo = deq_f16(&stream, &f_deq, &q8_o)?;
            let ffn_up = deq_f16(&stream, &f_deq, &q8_up)?;
            let ffn_down = deq_f16(&stream, &f_deq, &q8_dn)?;
            layers.push(GpuLayer {
                attn_norm: upl(&stream, &p("attn_norm.weight"))?,
                post_attn_norm: upl(&stream, &p("post_attention_norm.weight"))?,
                ffn_norm: upl(&stream, &p("ffn_norm.weight"))?,
                post_ffw_norm: upl(&stream, &p("post_ffw_norm.weight"))?,
                wq,
                wk,
                wv,
                wqkv,
                wo,
                ffn_up,
                ffn_down,
                q8_qkv,
                q8_o,
                q8_up,
                q8_dn,
            });
        }
        let mut kcache = Vec::with_capacity(n_layer);
        let mut vcache = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            kcache.push(stream.alloc_zeros::<u16>(max_seq * kd)?);
            vcache.push(stream.alloc_zeros::<u16>(max_seq * kd)?);
        }
        let h = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let x = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let q = stream.alloc_zeros::<u16>(max_seq * qd)?;
        let att = stream.alloc_zeros::<u16>(max_seq * qd)?;
        let o = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let tmp = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let up = stream.alloc_zeros::<u16>(max_seq * 2 * n_ff)?;
        let act = stream.alloc_zeros::<u16>(max_seq * n_ff)?;
        let down = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let logits = stream.alloc_zeros::<f32>(n_vocab)?;
        let qx = stream.alloc_zeros::<i8>(n_embd)?;
        let qxs = stream.alloc_zeros::<f32>(n_embd / 32)?;
        let qatt = stream.alloc_zeros::<i8>(n_head * head_dim)?;
        let qatts = stream.alloc_zeros::<f32>(n_head * head_dim / 32)?;
        let qact = stream.alloc_zeros::<i8>(n_ff)?;
        let qacts = stream.alloc_zeros::<f32>(n_ff / 32)?;
        let sk = stream.alloc_zeros::<f32>(4 * n_embd)?;
        let qhn = stream.alloc_zeros::<i8>(n_embd)?;
        let qhns = stream.alloc_zeros::<f32>(n_embd / 32)?;
        let argmax_out = stream.alloc_zeros::<i32>(1)?;
        let tok_buf = stream.alloc_zeros::<i32>(max_seq)?;
        let pos_dev = stream.alloc_zeros::<i32>(1)?;
        let kscratch = stream.alloc_zeros::<u16>(kd)?;
        let vscratch = stream.alloc_zeros::<u16>(kd)?;
        let out_tokens = stream.alloc_zeros::<i32>(max_seq)?;
        let n_chunks_max = (max_seq + 7) / 8;   // sized for the narrowest runtime sub-chunk
        let fd_pout = stream.alloc_zeros::<f32>(n_head * n_chunks_max * head_dim)?;
        let fd_pmax = stream.alloc_zeros::<f32>(n_head * n_chunks_max)?;
        let fd_psum = stream.alloc_zeros::<f32>(n_head * n_chunks_max)?;
        // MTP (NEXTN) head at blk.16
        let mtp = MtpHead {
            enorm: upl(&stream, "blk.16.nextn.enorm.weight")?,
            hnorm: upl(&stream, "blk.16.nextn.hnorm.weight")?,
            eh_proj: upl(&stream, "blk.16.nextn.eh_proj.weight")?,
            embed_tokens: upl(&stream, "blk.16.nextn.embed_tokens.weight")?,
            shared_head_norm: upl(&stream, "blk.16.nextn.shared_head_norm.weight")?,
            shared_head_head: upl(&stream, "blk.16.nextn.shared_head_head.weight")?,
            attn_norm: upl(&stream, "blk.16.attn_norm.weight")?,
            post_attn_norm: upl(&stream, "blk.16.post_attention_norm.weight")?,
            ffn_norm: upl(&stream, "blk.16.ffn_norm.weight")?,
            post_ffw_norm: upl(&stream, "blk.16.post_ffw_norm.weight")?,
            wq: upl(&stream, "blk.16.attn_q.weight")?,
            wk: upl(&stream, "blk.16.attn_k.weight")?,
            wv: upl(&stream, "blk.16.attn_v.weight")?,
            wo: upl(&stream, "blk.16.attn_output.weight")?,
            ffn_up: upl(&stream, "blk.16.ffn_up.weight")?,
            ffn_down: upl(&stream, "blk.16.ffn_down.weight")?,
        };
        let mtp_emb = stream.alloc_zeros::<u16>(n_embd)?;
        let mtp_a = stream.alloc_zeros::<u16>(n_embd)?;
        let mtp_b = stream.alloc_zeros::<u16>(n_embd)?;
        let mtp_cat = stream.alloc_zeros::<u16>(2 * n_embd)?;
        let mtp_proj = stream.alloc_zeros::<u16>(n_embd)?;
        let mtp_argmax = stream.alloc_zeros::<i32>(1)?;
        let mtp_kcache = stream.alloc_zeros::<u16>(max_seq * kd)?;
        let mtp_vcache = stream.alloc_zeros::<u16>(max_seq * kd)?;
        let mtp_in = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let mtp_en = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        let mtp_cat_all = stream.alloc_zeros::<u16>(max_seq * 2 * n_embd)?;
        let mtp_emb_all = stream.alloc_zeros::<u16>(max_seq * n_embd)?;
        // batched decode buffers (B_MAX sequences). These are sized by BATCH_MAX_SEQ rather than
        // max_seq so that very long single prefills (paper: 16k image tokens) don't multiply into
        // ~10 GB of batched KV cache.
        let b_max = B_MAX_CAP;
        // Starts deliberately small: `ensure_batch_seq` grows the slots to the shape of the batch
        // actually requested, so a run that never batches pays almost nothing.
        let b_seq = std::env::var("BATCH_MAX_SEQ").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64).min(max_seq);
        let mut bkcache = Vec::with_capacity(n_layer);
        let mut bvcache = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            bkcache.push(stream.alloc_zeros::<u16>(b_max * b_seq * kd)?);
            bvcache.push(stream.alloc_zeros::<u16>(b_max * b_seq * kd)?);
        }
        let lt = match LtGemms::new(&stream) {
            Ok(l) => Some(l),
            Err(e) => { eprintln!("[gpu] cublasLt unavailable ({}), staying on cuBLAS GemmEx", e); None }
        };
        let bpos = stream.alloc_zeros::<i32>(b_max)?;
        let bdelta = stream.alloc_zeros::<i32>(b_max)?;
        let bbase = stream.alloc_zeros::<i32>(b_max)?;
        let bdone = stream.alloc_zeros::<i32>(b_max)?;
        let btok = stream.alloc_zeros::<i32>(b_max)?;
        let bargmax = stream.alloc_zeros::<i32>(b_max)?;
        let bout = stream.alloc_zeros::<i32>(b_max * b_seq)?;
        let blogits = stream.alloc_zeros::<f32>(b_max * n_vocab)?;
        let bks = stream.alloc_zeros::<u16>(b_max * kd)?;
        let bvs = stream.alloc_zeros::<u16>(b_max * kd)?;
        let n_chunks_b = (b_seq + att_sub() - 1) / att_sub();
        let bfd_pout = stream.alloc_zeros::<f32>(b_max * n_head * n_chunks_b * head_dim)?;
        let bfd_pmax = stream.alloc_zeros::<f32>(b_max * n_head * n_chunks_b)?;
        let bfd_psum = stream.alloc_zeros::<f32>(b_max * n_head * n_chunks_b)?;
        eprintln!("[gpu] ready ({} layers, max_seq={})", n_layer, max_seq);
        let asm_ids = stream.alloc_zeros::<i32>(32)?;

        Ok(Self {
            ctx, stream, blas, funcs, n_embd, n_head, n_kv, head_dim, n_ff, n_vocab, eps, theta, max_seq,
            embd, out_w, q8_outw, out_norm, layers, kcache, vcache,
            h, x, q, att, o, tmp, up, act, down, logits, argmax_out, tok_buf,
            qx, qxs, qatt, qatts, qact, qacts, qhn, qhns, sk,
            pos_dev, kscratch, vscratch, out_tokens,
            fd_pout, fd_pmax, fd_psum,
            mtp, mtp_emb, mtp_a, mtp_b, mtp_cat, mtp_proj, mtp_argmax,
            mtp_kcache, mtp_vcache, mtp_in, mtp_en, mtp_cat_all, mtp_emb_all,
            b_seq,
            b_alloc: b_max,
            asm_ids,
            asm_pre: 0,
            pgraphs: std::collections::HashMap::new(),
            bkcache, bvcache, bpos, bdelta, bbase, bdone, btok, bargmax, bout, blogits,
            lt, bks, bvs, bfd_pout, bfd_pmax, bfd_psum,
        })
    }

    /// Standalone throughput probe for the decode GEMV kernels: replays one projection `iters` times
    /// and reports the bytes it streams per second. The step time is a flat ~2.2 ms regardless of
    /// context length, so this is how to tell a slow kernel apart from graph/launch overhead.
    pub fn bench_gemv(&self, iters: usize) -> Result<()> {
        use std::time::Instant;
        let s = &self.stream;
        let e = self.n_embd as i32;
        let ff = self.n_ff;
        let n = self.layers.len();
        let f_g1 = self.f(&format!("k_q8r{}", std::env::var("Q8R").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 8)));
        let cfg = |rows: usize| LaunchConfig {
            grid_dim: (((rows + 7) / 8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // warm the module up, then time a pure weight-streaming loop on the biggest projection
        let mut bytes = 0u64;
        for li in 0..n {
            let L = &self.layers[li];
            unsafe { s.launch_builder(f_g1).arg(&self.x).arg(&L.q8_up.v).arg(&L.q8_up.s).arg(&self.up).arg(&((2 * ff) as i32)).arg(&e).arg(&1i32).launch(cfg(2 * ff))? };
            bytes += (2 * ff * self.n_embd) as u64 + (2 * ff * self.n_embd / 32 * 2) as u64;
        }
        s.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            for li in 0..n {
                let L = &self.layers[li];
                unsafe { s.launch_builder(f_g1).arg(&self.x).arg(&L.q8_up.v).arg(&L.q8_up.s).arg(&self.up).arg(&((2 * ff) as i32)).arg(&e).arg(&1i32).launch(cfg(2 * ff))? };
            }
        }
        s.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gb = (bytes as f64 * iters as f64) / (ms / 1000.0) / 1e9;
        eprintln!("[gpu] gemv probe: {} launches of the up projection (2*FF x E Q8_0), {:.1}ms -> {:.0} GB/s ({:.2}us/kernel)",
            n * iters, ms, gb, ms * 1000.0 / (n * iters) as f64);
        Ok(())
    }

    /// cuBLASLt GEMM when available (see `LtGemms`), else the GemmEx path.
    fn gemm_lt(&self, wp: u64, xp: u64, op: u64, n: i32, k: i32, t: i32, f32out: bool) -> Result<()> {
        match &self.lt {
            Some(l) => l.gemm(wp, xp, op, n, k, t, f32out, &self.stream),
            None => Err(anyhow::anyhow!("no cublasLt handle")),
        }
    }

    fn f(&self, name: &str) -> &CudaFunction {
        self.funcs
            .get(name)
            .unwrap_or_else(|| panic!("kernel '{name}' is not in KERNEL_NAMES, so it was never loaded"))
    }

    /// Run forward for `tokens` starting at absolute position `past`, writing KV into the cache.
    /// Fills self.tmp with the final-normed hidden states; last row is at (T-1)*E.
    /// Core layer stack. `t` tokens already in self.h (if skip_embed) or embedded from tok_buf.
    /// `mrope` = per-token (t,h,w) position device buffers for 3D M-RoPE prefill; None => scalar rope.
    fn run_layers_opts(&mut self, t: usize, cache_past: usize, rope_past: usize, skip_embed: bool,
                       mrope: Option<(&CudaSlice<i32>, &CudaSlice<i32>, &CudaSlice<i32>)>) -> Result<()> {
        let e = self.n_embd;
        let nq = self.n_head as i32;
        let nkv = self.n_kv as i32;
        let hd = self.head_dim as i32;
        let ff = self.n_ff;
        let qd = self.n_head * self.head_dim;
        let kd = self.n_kv * self.head_dim;
        let s = &self.stream;
        let pasti = cache_past as i32;
        let ropei = rope_past as i32;
        let ei = e as i32;
        let eps = self.eps;
        let theta = self.theta;

        // Pre-fetch function handles (borrow only self.funcs) so they can coexist with
        // mutable field borrows of the KV cache below.
        let f_embed = self.funcs.get("k_embed").unwrap();
        let f_gemm = self.funcs.get("k_gemm").unwrap();
        let f_rope = self.funcs.get("k_rope").unwrap();
        let f_rope_mrope = self.funcs.get("k_rope_mrope").unwrap();
        let f_attn = self.funcs.get("k_attn").unwrap();
        let f_attn_prefill = self.funcs.get("k_attn_prefill_fa").unwrap();
        let f_attn_pfa2 = self.funcs.get("k_dec_pfa2").unwrap();
        let f_attn_dec = self.funcs.get("k_attn_decode").unwrap();
        let f_attn_split = self.funcs.get("k_attn_split").unwrap();
        let f_attn_combine = self.funcs.get("k_attn_combine").unwrap();
        let f_rms = self.funcs.get("k_rmsnorm").unwrap();
        let f_add = self.funcs.get("k_add").unwrap();
        let f_swiglu = self.funcs.get("k_swiglu").unwrap();

        // scratch views (immutable borrows reused across launches)
        let h = &self.h; let x = &self.x; let q = &self.q; let att = &self.att;
        let o = &self.o; let up = &self.up; let act = &self.act; let down = &self.down;

        let cfg_rows = |rows: u32, bx: u32| LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };
        let f_gemm_tiled = self.funcs.get("k_gemm_tiled").unwrap();
        let f_g = if t > 1 { f_gemm_tiled } else { f_gemm };
        let cfg_gemm = |n: usize, tt: usize| if tt > 1 {
            LaunchConfig { grid_dim: (((n + 31) / 32) as u32, ((tt + 31) / 32) as u32, 1), block_dim: (32, 32, 1), shared_mem_bytes: 0 }
        } else {
            LaunchConfig { grid_dim: ((((tt * n) + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
        };
        let cfg_rows2 = |gx: u32, gy: u32, bx: u32| LaunchConfig { grid_dim: (gx, gy, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };

        // cuBLAS path for prefill (t>1): tensor-core f16 GEMM beats the handwritten tiled kernel.
        // Extract raw device pointers up front (before any mutable KV-cache borrows) as u64 addresses.
        let use_blas = t > 1;
        let handle = *self.blas.handle();
        let dptr = |sl: &CudaSlice<u16>| -> u64 { let (p, _) = sl.device_ptr(s); p as u64 };
        let xp = dptr(&self.x);
        let qp = dptr(&self.q);
        let op = dptr(&self.o);
        let upp = dptr(&self.up);
        let actp = dptr(&self.act);
        let downp = dptr(&self.down);
        let attp = dptr(&self.att);
        let ti = t as i32;

        if !skip_embed {
            let tb = self.tok_buf.try_slice(0..t).ok_or_else(|| anyhow::anyhow!("tok_buf slice"))?;
            unsafe { s.launch_builder(f_embed).arg(&tb).arg(&self.embd).arg(h).arg(&ei).launch(cfg_rows(t as u32, 256))? };
        }

        for li in 0..self.layers.len() {
            let L = &self.layers[li];
            let wq_p = dptr(&L.wq); let wk_p = dptr(&L.wk); let wv_p = dptr(&L.wv);
            let wo_p = dptr(&L.wo); let wu_p = dptr(&L.ffn_up); let wd_p = dptr(&L.ffn_down);
            let kc_p = dptr(&self.kcache[li]); let vc_p = dptr(&self.vcache[li]);
            let coff = (cache_past * kd * 2) as u64;   // byte offset of this call's KV write region
            unsafe { s.launch_builder(f_rms).arg(h).arg(&L.attn_norm).arg(x).arg(&ei).arg(&eps).launch(cfg_rows(t as u32, 256))? };
            if use_blas {
                unsafe { blas_gemm(handle, wq_p, xp, qp, qd as i32, ei, ti)? };
                unsafe { blas_gemm(handle, wk_p, xp, kc_p + coff, kd as i32, ei, ti)? };
                unsafe { blas_gemm(handle, wv_p, xp, vc_p + coff, kd as i32, ei, ti)? };
            } else {
                unsafe { s.launch_builder(f_g).arg(x).arg(&L.wq).arg(q).arg(&(t as i32)).arg(&(qd as i32)).arg(&ei).launch(cfg_gemm(qd, t))? };
                {
                    let mut kv = self.kcache[li].try_slice_mut(cache_past * kd..(cache_past + t) * kd).ok_or_else(|| anyhow::anyhow!("kcache slice"))?;
                    unsafe { s.launch_builder(f_g).arg(x).arg(&L.wk).arg(&mut kv).arg(&(t as i32)).arg(&(kd as i32)).arg(&ei).launch(cfg_gemm(kd, t))? };
                }
                {
                    let mut vv = self.vcache[li].try_slice_mut(cache_past * kd..(cache_past + t) * kd).ok_or_else(|| anyhow::anyhow!("vcache slice"))?;
                    unsafe { s.launch_builder(f_g).arg(x).arg(&L.wv).arg(&mut vv).arg(&(t as i32)).arg(&(kd as i32)).arg(&ei).launch(cfg_gemm(kd, t))? };
                }
            }
            // rope on q and on the k cache region
            {
                let mut kv = self.kcache[li].try_slice_mut(cache_past * kd..(cache_past + t) * kd).ok_or_else(|| anyhow::anyhow!("kcache rope slice"))?;
                let rcfg = cfg_rows(t as u32, (self.head_dim / 2) as u32);
                if let Some((pt, ph, pw)) = mrope {
                    unsafe { s.launch_builder(f_rope_mrope).arg(q).arg(&mut kv).arg(pt).arg(ph).arg(pw).arg(&16i32).arg(&40i32).arg(&nq).arg(&nkv).arg(&hd).arg(&theta).launch(rcfg)? };
                } else {
                    unsafe { s.launch_builder(f_rope).arg(q).arg(&mut kv).arg(&ropei).arg(&nq).arg(&nkv).arg(&hd).arg(&theta).launch(rcfg)? };
                }
            }
            // attention over cache[0..past+T]
            {
                let kr = self.kcache[li].try_slice(0..(cache_past + t) * kd).ok_or_else(|| anyhow::anyhow!("kcache read"))?;
                let vr = self.vcache[li].try_slice(0..(cache_past + t) * kd).ok_or_else(|| anyhow::anyhow!("vcache read"))?;
                if t == 1 {
                    let seq = cache_past + 1;
                    let nch = ((seq + 127) / 128) as i32;
                    let scfg = LaunchConfig { grid_dim: (self.n_head as u32, nch as u32, 1), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe { s.launch_builder(f_attn_split).arg(q).arg(&kr).arg(&vr).arg(&self.fd_pout).arg(&self.fd_pmax).arg(&self.fd_psum).arg(&(seq as i32)).arg(&nch).arg(&nq).arg(&nkv).arg(&hd).launch(scfg)? };
                    let ccfg = LaunchConfig { grid_dim: (self.n_head as u32, 1, 1), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe { s.launch_builder(f_attn_combine).arg(&self.fd_pout).arg(&self.fd_pmax).arg(&self.fd_psum).arg(att).arg(&nch).arg(&nq).arg(&hd).arg(&self.pos_dev).arg(&(att_sub() as i32)).launch(ccfg)? };
                } else if cache_past == 0 {
                    // Tensor-core causal flash attention (128 queries per block, m16n8k16). The SIMT
                    // kernel it replaces ran the score reduce lane-per-key through a float shared
                    // tile at ~3.5 TFLOPS, which cost a 4047-token prefill ~300 ms against ~70 ms for
                    // all of its GEMMs. `PREF_MMA=0` falls back to it.
                    if prefill_mma() {
                        let pcfg = LaunchConfig { grid_dim: (((t + 127) / 128) as u32, self.n_head as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        unsafe { s.launch_builder(f_attn_pfa2).arg(q).arg(&kr).arg(&vr).arg(att).arg(&(t as i32)).arg(&nq).arg(&nkv).arg(&hd).launch(pcfg)? };
                    } else {
                        let acfg = LaunchConfig { grid_dim: (self.n_head as u32, ((t + 15) / 16) as u32, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
                        unsafe { s.launch_builder(f_attn_prefill).arg(q).arg(&kr).arg(&vr).arg(att).arg(&(t as i32)).arg(&nq).arg(&nkv).arg(&hd).launch(acfg)? };
                    }
                } else {
                    let acfg = LaunchConfig { grid_dim: (self.n_head as u32, t as u32, 1), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe { s.launch_builder(f_attn).arg(q).arg(&kr).arg(&vr).arg(att).arg(&pasti).arg(&nq).arg(&nkv).arg(&hd).launch(acfg)? };
                }
            }
            if use_blas {
                unsafe { blas_gemm(handle, wo_p, attp, op, ei, qd as i32, ti)? };
            } else {
                unsafe { s.launch_builder(f_g).arg(att).arg(&L.wo).arg(o).arg(&(t as i32)).arg(&ei).arg(&(qd as i32)).launch(cfg_gemm(e, t))? };
            }
            unsafe { s.launch_builder(f_rms).arg(o).arg(&L.post_attn_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(cfg_rows(t as u32, 256))? };
            unsafe { s.launch_builder(f_add).arg(h).arg(&self.tmp).arg(&((t * e) as i32)).launch(cfg_rows(((t * e + 255) / 256) as u32, 256))? };

            unsafe { s.launch_builder(f_rms).arg(h).arg(&L.ffn_norm).arg(x).arg(&ei).arg(&eps).launch(cfg_rows(t as u32, 256))? };
            if use_blas {
                unsafe { blas_gemm(handle, wu_p, xp, upp, (2 * ff) as i32, ei, ti)? };
            } else {
                unsafe { s.launch_builder(f_g).arg(x).arg(&L.ffn_up).arg(up).arg(&(t as i32)).arg(&((2 * ff) as i32)).arg(&ei).launch(cfg_gemm(2 * ff, t))? };
            }
            unsafe { s.launch_builder(f_swiglu).arg(up).arg(act).arg(&(t as i32)).arg(&(ff as i32)).launch(cfg_rows2(((ff + 255) / 256) as u32, t as u32, 256))? };
            if use_blas {
                unsafe { blas_gemm(handle, wd_p, actp, downp, ei, ff as i32, ti)? };
            } else {
                unsafe { s.launch_builder(f_g).arg(act).arg(&L.ffn_down).arg(down).arg(&(t as i32)).arg(&ei).arg(&(ff as i32)).launch(cfg_gemm(e, t))? };
            }
            unsafe { s.launch_builder(f_rms).arg(down).arg(&L.post_ffw_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(cfg_rows(t as u32, 256))? };
            unsafe { s.launch_builder(f_add).arg(h).arg(&self.tmp).arg(&((t * e) as i32)).launch(cfg_rows(((t * e + 255) / 256) as u32, 256))? };
        }
        // final norm on last row -> tmp[0..E]
        let last_h = h.try_slice((t - 1) * e..t * e).ok_or_else(|| anyhow::anyhow!("last h"))?;
        let mut tmp0 = self.tmp.try_slice_mut(0..e).ok_or_else(|| anyhow::anyhow!("tmp0"))?;
        unsafe { s.launch_builder(f_rms).arg(&last_h).arg(&self.out_norm).arg(&mut tmp0).arg(&ei).arg(&eps).launch(cfg_rows(1, 256))? };
        Ok(())
    }

    /// Token-driven layer run: uploads tokens to tok_buf then runs the stack (scalar rope).
    fn run_layers(&mut self, tokens: &[i32], past: usize) -> Result<()> {
        let t = tokens.len();
        {
            let mut tb = self.tok_buf.try_slice_mut(0..t).ok_or_else(|| anyhow::anyhow!("tok_buf"))?;
            self.stream.memcpy_htod(tokens, &mut tb)?;
        }
        self.run_layers_opts(t, past, past, false, None)
    }

    /// Prefill from pre-computed input embeddings (f16 bits, [t*E]) with 3D M-RoPE positions.
    /// Returns last-row logits. Validates the text decoder on real images using llama.cpp's
    /// vision embeddings, before CogViT exists.
    pub fn prefill_embeds_logits(&mut self, embeds_u16: &[u16], pos_t: &[i32], pos_h: &[i32], pos_w: &[i32]) -> Result<Vec<f32>> {
        let t = pos_t.len();
        let e = self.n_embd;
        {
            let mut hv = self.h.try_slice_mut(0..t * e).ok_or_else(|| anyhow::anyhow!("h slice"))?;
            self.stream.memcpy_htod(embeds_u16, &mut hv)?;
        }
        let dpt = self.stream.clone_htod(pos_t)?;
        let dph = self.stream.clone_htod(pos_h)?;
        let dpw = self.stream.clone_htod(pos_w)?;
        self.run_layers_opts(t, 0, 0, true, Some((&dpt, &dph, &dpw)))?;
        let vi = self.n_vocab as i32; let ei = e as i32;
        let tmp0 = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("tmp0"))?;
        let lg = LaunchConfig { grid_dim: (((self.n_vocab + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("k_logits")).arg(&tmp0).arg(&self.out_w).arg(&self.logits).arg(&ei).arg(&vi).launch(lg)? };
        Ok(self.stream.clone_dtoh(&self.logits)?)
    }

    /// Logits for the last position (downloads full vocab). For validation.
    pub fn forward_logits(&mut self, tokens: &[i32], past: usize) -> Result<Vec<f32>> {
        self.run_layers(tokens, past)?;
        let e = self.n_embd; let vi = self.n_vocab as i32; let ei = e as i32;
        let tmp0 = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("tmp0"))?;
        let lg = LaunchConfig { grid_dim: (((self.n_vocab + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("k_logits")).arg(&tmp0).arg(&self.out_w).arg(&self.logits).arg(&ei).arg(&vi).launch(lg)? };
        Ok(self.stream.clone_dtoh(&self.logits)?)
    }

    /// Greedy next token (GPU argmax; downloads only 1 int).
    pub fn forward_token(&mut self, tokens: &[i32], past: usize) -> Result<i32> {
        self.run_layers(tokens, past)?;
        let e = self.n_embd; let vi = self.n_vocab as i32; let ei = e as i32;
        let tmp0 = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("tmp0"))?;
        let lg = LaunchConfig { grid_dim: (((self.n_vocab + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("k_logits")).arg(&tmp0).arg(&self.out_w).arg(&self.logits).arg(&ei).arg(&vi).launch(lg)? };
        let acfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("k_argmax")).arg(&self.logits).arg(&self.argmax_out).arg(&vi).launch(acfg)? };
        let r = self.stream.clone_dtoh(&self.argmax_out)?;
        Ok(r[0])
    }

    /// logits(from self.tmp[0..E]) + GPU argmax -> token id.
    /// Launch the vocabulary projection and the argmax. Split out from [`Self::logits_argmax`] so the
    /// captured prefill can end here and leave the blocking read to the caller.
    fn logits_argmax_launch(&mut self) -> Result<()> {
        let e = self.n_embd; let vi = self.n_vocab as i32; let ei = e as i32;
        let tmp0 = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("tmp0"))?;
        let lg = LaunchConfig { grid_dim: (((self.n_vocab + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("k_logits")).arg(&tmp0).arg(&self.out_w).arg(&self.logits).arg(&ei).arg(&vi).launch(lg)? };
        let acfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("k_argmax")).arg(&self.logits).arg(&self.argmax_out).arg(&vi).launch(acfg)? };
        Ok(())
    }

    fn logits_argmax(&mut self) -> Result<i32> {
        self.logits_argmax_launch()?;
        let r = self.stream.clone_dtoh(&self.argmax_out)?;
        Ok(r[0])
    }

    /// The prefill forward for `t` staged tokens, plus the vocabulary projection and the argmax.
    /// This is ~350 dependent launches whose *issue* cost measures 3.7 ms - more than the GEMMs of a
    /// 400-token prompt - and the batched scheduler runs one per refill, so it is captured per prompt
    /// length and replayed. The cache entry owns the three position buffers the captured kernels
    /// read, which is why they cannot be re-allocated per call. Numerically identical to the eager
    /// path: the same kernels, the same order, the same buffers.
    fn prefill_forward(&mut self, inp: &BatchEmbeds) -> Result<()> {
        let t = inp.pt.len();
        let th = std::time::Instant::now();
        if let Some((g, pt, ph, pw)) = self.pgraphs.get_mut(&t) {
            self.stream.memcpy_htod(inp.pt, pt)?;
            self.stream.memcpy_htod(inp.ph, ph)?;
            self.stream.memcpy_htod(inp.pw, pw)?;
            g.launch().map_err(|e| anyhow::anyhow!("prefill graph {:?}", e))?;
            pf_add(2, th);
            return Ok(());
        }
        PF_COLD.fetch_add(1, Ordering::Relaxed);
        let dpt = self.stream.clone_htod(inp.pt)?;
        let dph = self.stream.clone_htod(inp.ph)?;
        let dpw = self.stream.clone_htod(inp.pw)?;
        // Warm run: allocates nothing new, and lets cuBLAS settle on algorithms for this shape before
        // they are baked into the graph. Its results are the real ones, so the graph recorded from the
        // same body is not launched again - replaying it would just repeat the work.
        self.prefill_body(t, &dpt, &dph, &dpw)?;
        self.stream.synchronize().map_err(|er| anyhow::anyhow!("sync warm prefill {:?}", er))?;
        self.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("prefill begin_capture {:?}", e))?;
        let body = self.prefill_body(t, &dpt, &dph, &dpw);
        let graph = self.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("prefill end_capture returned None"))?;
        body?;
        graph.upload().map_err(|e| anyhow::anyhow!("prefill upload {:?}", e))?;
        if self.pgraphs.len() >= 24 {
            self.pgraphs.clear();
        }
        self.pgraphs.insert(t, (graph, dpt, dph, dpw));
        pf_add(3, th);
        Ok(())
    }

    fn prefill_body(&mut self, t: usize, pt: &CudaSlice<i32>, ph: &CudaSlice<i32>, pw: &CudaSlice<i32>) -> Result<()> {
        self.run_layers_opts(t, 0, 0, true, Some((pt, ph, pw)))?;
        self.logits_argmax_launch()
    }

    /// Decode step with SEPARATE cache index and rope position (needed after image prefill,
    /// where cache index = token count but rope position = compressed M-RoPE position).
    pub fn forward_token_at(&mut self, tokens: &[i32], cache_past: usize, rope_past: usize) -> Result<i32> {
        let t = tokens.len();
        { let mut tb = self.tok_buf.try_slice_mut(0..t).ok_or_else(|| anyhow::anyhow!("tb"))?; self.stream.memcpy_htod(tokens, &mut tb)?; }
        self.run_layers_opts(t, cache_past, rope_past, false, None)?;
        self.logits_argmax()
    }

    /// End-to-end generation from pre-computed input embeddings (f16 bits) with 3D M-RoPE
    /// positions. `n_cache` = number of cache slots the prefill filled; `n_rope` = the next
    /// scalar rope position for decode. Used for image OCR (embeddings from vision encoder).
    pub fn generate_from_embeds(&mut self, embeds_u16: &[u16], pt: &[i32], ph: &[i32], pw: &[i32],
                                n_cache: usize, n_rope: usize, max_tokens: usize, eos: &[i32]) -> Result<(Vec<i32>, f64, f64)> {
        use std::time::Instant;
        let t = pt.len();
        let e = self.n_embd;
        { let mut hv = self.h.try_slice_mut(0..t * e).ok_or_else(|| anyhow::anyhow!("h"))?; self.stream.memcpy_htod(embeds_u16, &mut hv)?; }
        let dpt = self.stream.clone_htod(pt)?;
        let dph = self.stream.clone_htod(ph)?;
        let dpw = self.stream.clone_htod(pw)?;
        let tp = Instant::now();
        self.run_layers_opts(t, 0, 0, true, Some((&dpt, &dph, &dpw)))?;
        let mut first = self.logits_argmax()?;
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync {:?}", e))?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

        let td = Instant::now();
        let mut out = vec![first];
        let mut cp = n_cache;
        let mut rp = n_rope;
        let mut steps = 0usize;
        while steps < max_tokens && !eos.contains(&first) {
            let nt = self.forward_token_at(&[first], cp, rp)?;
            cp += 1; rp += 1;
            out.push(nt);
            first = nt;
            steps += 1;
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync2 {:?}", e))?;
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
        Ok((out, prefill_ms, decode_ms))
    }

    /// Graph-captured generation from pre-computed embeddings (image OCR path). Prefill runs
    /// eagerly; the decode step is captured once and replayed with zero per-token host sync.
    /// `n_cache` = cache slots the prefill filled (== first decode cache index / graph base);
    /// `n_rope` = next scalar rope position. rope_delta = n_cache - n_rope is baked into the graph.
    pub fn generate_from_embeds_graphed(&mut self, embeds_u16: &[u16], pt: &[i32], ph: &[i32], pw: &[i32],
                                        n_cache: usize, n_rope: usize, max_tokens: usize, eos: &[i32],
                                        mut cb: Option<&mut dyn FnMut(&[i32])>) -> Result<(Vec<i32>, f64, f64)> {
        use std::time::Instant;
        use cudarc::driver::CudaGraph;
        let t = pt.len();
        let e = self.n_embd;
        { let mut hv = self.h.try_slice_mut(0..t * e).ok_or_else(|| anyhow::anyhow!("h"))?; self.stream.memcpy_htod(embeds_u16, &mut hv)?; }
        let dpt = self.stream.clone_htod(pt)?;
        let dph = self.stream.clone_htod(ph)?;
        let dpw = self.stream.clone_htod(pw)?;
        let tp = Instant::now();
        self.run_layers_opts(t, 0, 0, true, Some((&dpt, &dph, &dpw)))?;
        let first = self.logits_argmax()?;
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync {:?}", e))?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

        // MTP economics probe: time one draft step against one decode step. A draft reads the
        // whole NEXTN layer plus the extra 59392x1536 head, so its cost relative to a full token
        // decides whether speculative decode can pay at all. Diagnostic only; never in the graph.
        if std::env::var("OCR_MTP").is_ok() {
            let _ = self.mtp_draft()?;
            self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync mtp {:?}", e))?;
            let n = 64;
            let t0 = Instant::now();
            for _ in 0..n { let _ = self.mtp_draft()?; }
            self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync mtp2 {:?}", e))?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            // draft bytes: wq 2*E*qd, wk/wv 2*E*kd, wo 2*qd*E, up 2*E*2ff, down 2*ff*E,
            // eh_proj 2*2E*E, head 2*E*V, embed gather 2*E
            let e = self.n_embd as f64; let qd = (self.n_head * self.head_dim) as f64;
            let kd = (self.n_kv * self.head_dim) as f64; let ff = self.n_ff as f64;
            let v = self.n_vocab as f64;
            let bytes = 2.0 * (e * qd + 2.0 * e * kd + qd * e + e * 2.0 * ff + ff * e + 2.0 * e * e + e * v);
            eprintln!("[MTP] draft {:.3} ms/step, {:.0} MB/step, {:.0} GB/s", ms, bytes / 1e6,
                      bytes / 1e6 / ms);
        }

        // seed device state: pos=n_cache, tok_buf[0]=first, out_tokens[0]=first
        self.stream.memcpy_htod(&[n_cache as i32], &mut self.pos_dev.try_slice_mut(0..1).unwrap())?;
        self.stream.memcpy_htod(&[first], &mut self.tok_buf.try_slice_mut(0..1).unwrap())?;
        self.stream.memcpy_htod(&[first], &mut self.out_tokens.try_slice_mut(0..1).unwrap())?;
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync2 {:?}", e))?;

        let base = n_cache as i32;
        let rope_delta = (n_cache as i32) - (n_rope as i32);
        let nch = nch_for(n_cache + max_tokens + 2);
        self.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("begin_capture {:?}", e))?;
        self.decode_step_graphed(base, rope_delta, nch)?;
        let graph: CudaGraph = self.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("end_capture returned None"))?;
        graph.upload().map_err(|e| anyhow::anyhow!("graph upload {:?}", e))?;

        let td = Instant::now();
        // With a streaming callback the loop can no longer run 16 replays blind: the host has to
        // read the produced tokens often enough to feel live. 4 keeps the sync cost (~8 us) under
        // 0.2% and puts a visible piece on screen every ~5 ms; without a callback nothing changes.
        let chunk = if cb.is_some() { 4usize } else { 16usize };
        let mut produced = 1usize;
        let mut emitted = 0usize;
        let mut stop = false;
        while produced < max_tokens + 1 && !stop {
            let n = (max_tokens + 1 - produced).min(chunk);
            for _ in 0..n { graph.launch().map_err(|e| anyhow::anyhow!("graph launch {:?}", e))?; }
            self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync3 {:?}", e))?;
            produced += n;
            let toks = self.stream.clone_dtoh(&self.out_tokens)?;
            for i in 1..produced.min(toks.len()) {
                if eos.contains(&toks[i]) { stop = true; break; }
            }
            if let Some(f) = cb.as_deref_mut() {
                let end = produced.min(toks.len());
                if end > emitted {
                    f(&toks[emitted..end]);
                    emitted = end;
                }
            }
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync4 {:?}", e))?;
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
        let toks = self.stream.clone_dtoh(&self.out_tokens)?;
        let mut out: Vec<i32> = Vec::new();
        for i in 0..produced.min(toks.len()) {
            out.push(toks[i]);
            if i >= 1 && eos.contains(&toks[i]) { break; }
        }
        Ok((out, prefill_ms, decode_ms))
    }
    pub fn generate(&mut self, prompt: &[i32], max_tokens: usize, eos: &[i32]) -> Result<(Vec<i32>, f64, f64)> {
        use std::time::Instant;
        let tp = Instant::now();
        let mut first = self.forward_token(prompt, 0)?;
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync {:?}", e))?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

        let td = Instant::now();
        let mut out = vec![first];
        let mut past = prompt.len();
        let mut steps = 0usize;
        while steps < max_tokens && !eos.contains(&first) {
            let nt = self.forward_token(&[first], past)?;
            past += 1;
            out.push(nt);
            first = nt;
            steps += 1;
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync {:?}", e))?;
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
        Ok((out, prefill_ms, decode_ms))
    }

    /// One device-resident decode step (reads position from pos_dev, feeds token back on-device).
    /// Capturable into a CUDA graph. `base` = prefill length (baked into the record index).
    /// `rope_delta` = cache_index - rope_position (0 for text, n_cache-n_rope after image prefill).
    /// `nch` = flash-decode chunk count for THIS generation (ceil((base+max_tokens)/FD_CHUNK)),
    /// baked into the graph grid so short sequences don't launch empty chunks up to max_seq.
    fn decode_step_graphed(&self, base: i32, rope_delta: i32, nch: i32) -> Result<()> {
        let e = self.n_embd;
        let nq = self.n_head as i32;
        let nkv = self.n_kv as i32;
        let hd = self.head_dim as i32;
        let ff = self.n_ff;
        let qd = self.n_head * self.head_dim;
        let kd = self.n_kv * self.head_dim;
        let vi = self.n_vocab as i32;
        let ei = e as i32;
        let eps = self.eps;
        let theta = self.theta;
        let s = &self.stream;

        let f_embed = self.funcs.get("k_embed").unwrap();
        let f_gemm = self.funcs.get("k_gemm").unwrap();
        let f_rms = self.funcs.get("k_rmsnorm").unwrap();
        let f_rms_add = self.funcs.get("k_rms_add_res").unwrap();
        let f_swiglu = self.funcs.get("k_swiglu").unwrap();
        let f_rope_dev = self.funcs.get("k_rope_dev_off").unwrap();
        let f_scatter = self.funcs.get("k_scatter_kv").unwrap();
        let f_attn_split_dev = self.funcs.get("k_attn_split_dev").unwrap();
        let f_attn_combine = self.funcs.get("k_attn_combine").unwrap();
        let f_logits = self.funcs.get("k_logits").unwrap();
        let f_argmax = self.funcs.get("k_argmax").unwrap();
        let f_record = self.funcs.get("k_record").unwrap();

        let g1 = |bx: u32| LaunchConfig { grid_dim: (1, 1, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };
        let gemv = |n: usize| LaunchConfig { grid_dim: (((n + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let elem = |n: usize| LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        let h = &self.h; let x = &self.x; let q = &self.q; let att = &self.att;
        let o = &self.o; let up = &self.up; let act = &self.act; let down = &self.down;

        let one = 1i32;
        // Single-token Q8_0 GEMM: 16 weights per lane per step instead of one, so the dequantize is
        // paid once per weight and a warp load moves 512B. `Q8R` = output rows per warp: the rows
        // share the activation chunk and put several independent weight loads in flight, which is what
        // a one-row-per-warp GEMV cannot do (the step streams Q8_0 at ~325 GB/s of ~850).
        let rq = std::env::var("Q8R")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 8);
        let rq = if rq >= 8 { 8 } else if rq >= 4 { 4 } else if rq >= 2 { 2 } else { 1 };
        // R=1 (the default) takes the four-chunk-prefetch GEMV, which is what the single-token path
        // is bound by; wider R only exists for the batch paths and keeps the depth-1 kernel.
        let f_g1 = if rq == 1 { self.f("k_q8p1") } else { self.f(&format!("k_q8r{}", rq)) };
        let f_g1f = if rq == 1 { self.f("k_q8pf1") } else { self.f(&format!("k_q8fr{}", if rq == 8 { 4 } else { rq })) };
        // `Q8DP=0` restores the dequantize-to-f32 GEMV for A/B. With it on, every vector a GEMV
        // consumes is first re-quantized to Q8_0 on the same 32-element block grid the weights use,
        // and the dot runs on dp4a: 8 integer MACs per 32 weights instead of 32 converts + 32 fma.
        let dp = std::env::var("Q8DP").map(|v| v == "1").unwrap_or(false);
        let f_q8a = self.f("k_q8_act");
        let f_g1v = self.f("k_q8d1");
        let f_g1vf = self.f("k_q8df1");
        let rpf = 8 * rq;
        // `Q8BLK` sets the thread count of the decode GEMV blocks. The narrow projections (o_proj and
        // ffn_down, N=1536) launch 1536/rq warps, which at 8 warps per block is 1.3 blocks per SM on
        // a 148-SM part: the second wave runs at 30% occupancy and the tail costs ~6% of the step.
        // Splitting the same work into smaller blocks gives the scheduler more independent blocks to
        // spread, at the cost of one extra weight-stream per block head (the activation re-read).
        let blk = std::env::var("Q8BLK").ok().and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(64).clamp(32, 256);
        // `ATTBLK` is the thread count of the per-(head, KV chunk) attention warps. Pure launch-shape
        // knob: each warp owns one (head, chunk) unit, so the arithmetic is untouched.
        let ablk = std::env::var("ATTBLK").ok().and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(128).clamp(32, 256);
        let rpb = (blk / 32) as usize * rq;
        let qcfg = move |n: usize| LaunchConfig {
            grid_dim: ((((n / 32) + 7) / 8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let gemv_r = move |n: usize| LaunchConfig {
            grid_dim: (((n + rpb - 1) / rpb) as u32, 1, 1),
            block_dim: (blk, 1, 1),
            shared_mem_bytes: 0,
        };

        // Two llama.cpp-style fusions, opt-in with `FUSE=1`: (add + next norm) in one node and SwiGLU
        // folded into the down GEMV. They remove 48 of a step's ~200 nodes but measured 0.9% *slower*
        // on the 6-page suite (the fused add+norm serializes two block reductions), so the default is
        // the unfused chain. Kept as a switch because node count is still the lever for the batch path.
        // Diagnostic only: `OCR_SKIP` is a bitmask that leaves whole groups of nodes out of the
        // captured step (1 attention, 2 FFN, 4 QKV+O, 8 norms) so the per-token budget can be
        // attributed. Results are meaningless with any bit set.
        let skip: u32 = std::env::var("OCR_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // `ATTW=0` falls back to the block-wide attention split for A/B.
        let warp_att = warp_att();
        let sa = skip & 1 == 0;
        let sf = skip & 2 == 0;
        let sq = skip & 4 == 0;
        let sn = skip & 8 == 0;
        let fuse = std::env::var("FUSE").map(|v| v != "0").unwrap_or(false);
        // Folds the qkv / ffn_up input norms into those GEMVs (bit-identical, see k_q8pn1): 0.75% of a
        // decode step, measured on an idle GPU with <1 ms run-to-run spread. `Q8NF=0` restores the
        // separate norm launches.
        let nf = std::env::var("Q8NF").map(|v| v != "0").unwrap_or(true) && rq == 1 && !dp && !fuse;
        let f_g1n = self.f("k_q8pn1");
        let gemvn = move |n: usize, k: usize| LaunchConfig {
            grid_dim: (((n + 7) / 8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (k * 2) as u32,
        };
        let f_addrms = self.f("k_add_rms2");
        let f_downglu = self.f("k_q8_g1_silu");
        // Split-K depth for the narrow decode GEMVs (ffn_down N=1536, attn_output N=1536): one warp
        // per row leaves the machine half idle, so each row is cut into 3 (SKD) / 2 (SKO) chunk
        // ranges. `SKD=1` / `SKO=1` restore the plain one-warp-per-row kernel for A/B.
        let skd: i32 = std::env::var("SKD").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let sko: i32 = std::env::var("SKO").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let f_sk = self.f("k_q8sk1");
        let f_red = self.f("k_reduce_sk");

        unsafe { s.launch_builder(f_embed).arg(&self.tok_buf).arg(&self.embd).arg(h).arg(&ei).launch(g1(256))? };
        if fuse {
            let l0 = &self.layers[0];
            unsafe { s.launch_builder(f_rms).arg(h).arg(&l0.attn_norm).arg(x).arg(&ei).arg(&eps).launch(g1(256))? };
        }
        let nl = self.layers.len();
        for li in 0..nl {
            let L = &self.layers[li];
            let kc = &self.kcache[li];
            let vc = &self.vcache[li];
            if !fuse && sn && !nf {
                unsafe { s.launch_builder(f_rms).arg(h).arg(&L.attn_norm).arg(x).arg(&ei).arg(&eps).launch(g1(256))? };
            }
            if dp {
                unsafe { s.launch_builder(f_q8a).arg(x).arg(&self.qx).arg(&self.qxs).arg(&ei).launch(qcfg(e))? };
            }
            // fused QKV gemv: q[0..qd]=Q, q[qd..qd+kd]=K, q[qd+kd..qd+2kd]=V
            let qkvd = (qd + 2 * kd) as i32;
            if sq {
                if dp {
                    unsafe { s.launch_builder(f_g1v).arg(&self.qx).arg(&self.qxs).arg(&L.q8_qkv.v).arg(&L.q8_qkv.s).arg(q).arg(&qkvd).arg(&ei).launch(gemv_r(qd + 2 * kd))? };
                } else if nf {
                    unsafe { s.launch_builder(f_g1n).arg(h).arg(&L.attn_norm).arg(&L.q8_qkv.v).arg(&L.q8_qkv.s).arg(q).arg(&qkvd).arg(&ei).arg(&eps).launch(gemvn(qd + 2 * kd, e))? };
                } else {
                    unsafe { s.launch_builder(f_g1).arg(x).arg(&L.q8_qkv.v).arg(&L.q8_qkv.s).arg(q).arg(&qkvd).arg(&ei).arg(&one).launch(gemv_r(qd + 2 * kd))? };
                }
            }
            let qs = q.try_slice(0..qd).ok_or_else(|| anyhow::anyhow!("qs"))?;
            let ks = q.try_slice(qd..qd + kd).ok_or_else(|| anyhow::anyhow!("ks"))?;
            let vs = q.try_slice(qd + kd..qd + 2 * kd).ok_or_else(|| anyhow::anyhow!("vs"))?;
            unsafe { s.launch_builder(self.f("k_rope_scatter_dev")).arg(&qs).arg(&ks).arg(&vs).arg(kc).arg(vc)
                .arg(&self.pos_dev).arg(&rope_delta).arg(&nq).arg(&nkv).arg(&hd).arg(&(kd as i32)).arg(&theta)
                .launch(g1(1024))? };
            let nchmax = nch;
            if sa {
                if warp_att {
                    // one warp per (q head, KV chunk): 16 heads x nch warps, 8 warps per block
                    let units = (self.n_head as usize) * (nchmax.max(0) as usize);
                    let wpb = (ablk / 32) as usize;
                    let wcfg = LaunchConfig {
                        grid_dim: (((units + wpb - 1) / wpb) as u32, 1, 1),
                        block_dim: (ablk, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let sub = att_sub() as i32;
                    unsafe { s.launch_builder(self.f("k_attn_dec_warp")).arg(&qs).arg(kc).arg(vc).arg(&self.fd_pout).arg(&self.fd_pmax).arg(&self.fd_psum).arg(&self.pos_dev).arg(&nchmax).arg(&sub).arg(&nq).arg(&nkv).arg(&hd).launch(wcfg)? };
                } else {
                    let scfg = LaunchConfig { grid_dim: (self.n_head as u32, nchmax as u32, 1), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
                    unsafe { s.launch_builder(f_attn_split_dev).arg(&qs).arg(kc).arg(vc).arg(&self.fd_pout).arg(&self.fd_pmax).arg(&self.fd_psum).arg(&self.pos_dev).arg(&nchmax).arg(&nq).arg(&nkv).arg(&hd).launch(scfg)? };
                }
                let ccfg = LaunchConfig { grid_dim: (self.n_head as u32, 1, 1), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
                unsafe { s.launch_builder(f_attn_combine).arg(&self.fd_pout).arg(&self.fd_pmax).arg(&self.fd_psum).arg(att).arg(&nchmax).arg(&nq).arg(&hd).arg(&self.pos_dev).arg(&(att_sub() as i32)).launch(ccfg)? };
            }
            if sq {
                if dp {
                    unsafe { s.launch_builder(f_q8a).arg(att).arg(&self.qatt).arg(&self.qatts).arg(&(qd as i32)).launch(qcfg(qd))? };
                    unsafe { s.launch_builder(f_g1v).arg(&self.qatt).arg(&self.qatts).arg(&L.q8_o.v).arg(&L.q8_o.s).arg(o).arg(&ei).arg(&(qd as i32)).launch(gemv_r(e))? };
                } else if sko > 1 {
                    unsafe { s.launch_builder(f_sk).arg(att).arg(&L.q8_o.v).arg(&L.q8_o.s).arg(&self.sk).arg(&ei).arg(&(qd as i32)).arg(&sko).launch(LaunchConfig { grid_dim: ((((e as i32) * sko + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                    unsafe { s.launch_builder(f_red).arg(&self.sk).arg(o).arg(&ei).arg(&sko).launch(elem(e))? };
                } else {
                    unsafe { s.launch_builder(f_g1).arg(att).arg(&L.q8_o.v).arg(&L.q8_o.s).arg(o).arg(&ei).arg(&(qd as i32)).arg(&one).launch(gemv_r(e))? };
                }
            }
            if sn {
                if fuse {
                    unsafe { s.launch_builder(f_addrms).arg(o).arg(&L.post_attn_norm).arg(h).arg(&L.ffn_norm).arg(x).arg(&ei).arg(&eps).launch(g1(256))? };
                } else {
                    unsafe { s.launch_builder(f_rms_add).arg(o).arg(&L.post_attn_norm).arg(h).arg(&ei).arg(&eps).launch(g1(256))? };
                    if !nf {
                        unsafe { s.launch_builder(f_rms).arg(h).arg(&L.ffn_norm).arg(x).arg(&ei).arg(&eps).launch(g1(256))? };
                    }
                }
            }
            if sf {
                if dp {
                    // `x` was overwritten by the FFN norm, so the Q8_0 copy taken at the top of the
                    // layer (attn-norm) is stale here; re-quantize the FFN input.
                    unsafe { s.launch_builder(f_q8a).arg(x).arg(&self.qx).arg(&self.qxs).arg(&ei).launch(qcfg(e))? };
                    unsafe { s.launch_builder(f_g1v).arg(&self.qx).arg(&self.qxs).arg(&L.q8_up.v).arg(&L.q8_up.s).arg(up).arg(&((2 * ff) as i32)).arg(&ei).launch(gemv_r(2 * ff))? };
                } else if nf {
                    unsafe { s.launch_builder(f_g1n).arg(h).arg(&L.ffn_norm).arg(&L.q8_up.v).arg(&L.q8_up.s).arg(up).arg(&((2 * ff) as i32)).arg(&ei).arg(&eps).launch(gemvn(2 * ff, e))? };
                } else {
                    unsafe { s.launch_builder(f_g1).arg(x).arg(&L.q8_up.v).arg(&L.q8_up.s).arg(up).arg(&((2 * ff) as i32)).arg(&ei).arg(&one).launch(gemv_r(2 * ff))? };
                }
            }
            if fuse {
                if sf {
                    unsafe { s.launch_builder(f_downglu).arg(up).arg(&L.q8_dn.v).arg(&L.q8_dn.s).arg(down).arg(&ei).arg(&(ff as i32)).launch(gemv_r(e))? };
                }
            } else {
                unsafe { s.launch_builder(f_swiglu).arg(up).arg(act).arg(&1i32).arg(&(ff as i32)).launch(elem(ff))? };
                if sf {
                    if dp {
                        unsafe { s.launch_builder(f_q8a).arg(act).arg(&self.qact).arg(&self.qacts).arg(&(ff as i32)).launch(qcfg(ff))? };
                        unsafe { s.launch_builder(f_g1v).arg(&self.qact).arg(&self.qacts).arg(&L.q8_dn.v).arg(&L.q8_dn.s).arg(down).arg(&ei).arg(&(ff as i32)).launch(gemv_r(e))? };
                    } else if skd > 1 {
                        unsafe { s.launch_builder(f_sk).arg(act).arg(&L.q8_dn.v).arg(&L.q8_dn.s).arg(&self.sk).arg(&ei).arg(&(ff as i32)).arg(&skd).launch(LaunchConfig { grid_dim: ((((e as i32) * skd + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                        unsafe { s.launch_builder(f_red).arg(&self.sk).arg(down).arg(&ei).arg(&skd).launch(elem(e))? };
                    } else {
                        unsafe { s.launch_builder(f_g1).arg(act).arg(&L.q8_dn.v).arg(&L.q8_dn.s).arg(down).arg(&ei).arg(&(ff as i32)).arg(&one).launch(gemv_r(e))? };
                    }
                }
            }
            // the epilogue node also produces the next layer's input norm (the final layer's is the
            // output norm, into tmp)
            if fuse {
                let w2 = if li + 1 < nl { &self.layers[li + 1].attn_norm } else { &self.out_norm };
                if li + 1 < nl {
                    unsafe { s.launch_builder(f_addrms).arg(down).arg(&L.post_ffw_norm).arg(h).arg(w2).arg(x).arg(&ei).arg(&eps).launch(g1(256))? };
                } else {
                    let trow = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("trow"))?;
                    unsafe { s.launch_builder(f_addrms).arg(down).arg(&L.post_ffw_norm).arg(h).arg(w2).arg(&trow).arg(&ei).arg(&eps).launch(g1(256))? };
                }
            } else {
                unsafe { s.launch_builder(f_rms_add).arg(down).arg(&L.post_ffw_norm).arg(h).arg(&ei).arg(&eps).launch(g1(256))? };
            }
        }
        // `OCR_SKIP` bit 16 = the whole tail (final norm, logits, argmax, record), so the projection
        // budget can be separated from the voc-w sized read.
        if skip & 16 == 0 {
        if !fuse {
            let hrow = self.h.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("hrow"))?;
            let trow = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("trow"))?;
            unsafe { s.launch_builder(f_rms).arg(&hrow).arg(&self.out_norm).arg(&trow).arg(&ei).arg(&eps).launch(g1(256))? };
        }
        // logits from tmp[0..e] (final-normed last row), then argmax, then record+advance
        let hn = self.tmp.try_slice(0..e).ok_or_else(|| anyhow::anyhow!("hn"))?;
        if dp {
            unsafe { s.launch_builder(f_q8a).arg(&hn).arg(&self.qhn).arg(&self.qhns).arg(&ei).launch(qcfg(e))? };
            unsafe { s.launch_builder(f_g1vf).arg(&self.qhn).arg(&self.qhns).arg(&self.q8_outw.v).arg(&self.q8_outw.s).arg(&self.logits).arg(&vi).arg(&ei).launch(gemv_r(self.n_vocab))? };
        } else {
            unsafe { s.launch_builder(f_g1f).arg(&hn).arg(&self.q8_outw.v).arg(&self.q8_outw.s).arg(&self.logits).arg(&vi).arg(&ei).arg(&one).launch(gemv_r(self.n_vocab))? };
        }
        unsafe { s.launch_builder(f_argmax).arg(&self.logits).arg(&self.argmax_out).arg(&vi).launch(g1(256))? };
        unsafe { s.launch_builder(f_record).arg(&self.argmax_out).arg(&self.tok_buf).arg(&self.out_tokens).arg(&self.pos_dev).arg(&base).launch(g1(1))? };
        }
        Ok(())
    }

    /// One batched device-resident decode step for `b` sequences in lockstep. Capturable into a
    /// CUDA graph. Projections use the tiled GEMM (t=b) so all b rows share one weight read;
    /// attention/rope/scatter/record are per-sequence via the bpos/bdelta/bbase/bdone device arrays.
    /// `nch` = flash-decode chunk count (must cover max seq across the batch). `stride` = bout row stride.
    fn decode_step_batched(&self, b: i32, nch: i32, stride: i32, eos: &[i32]) -> Result<()> {
        let e = self.n_embd;
        let nq = self.n_head as i32;
        let nkv = self.n_kv as i32;
        let hd = self.head_dim as i32;
        let ff = self.n_ff;
        let qd = self.n_head * self.head_dim;
        let kd = self.n_kv * self.head_dim;
        let vi = self.n_vocab as i32;
        let ei = e as i32;
        let eps = self.eps;
        let theta = self.theta;
        let ms = self.b_seq as i32;
        let s = &self.stream;
        let e0 = *eos.first().unwrap_or(&-1);
        let e1 = *eos.get(1).unwrap_or(&-1);
        let e2 = *eos.get(2).unwrap_or(&-1);
        let e3 = *eos.get(3).unwrap_or(&-1);

        let f_embed = self.funcs.get("k_embed").unwrap();
        let f_gt = self.funcs.get("k_gemv_batch").unwrap();
        let f_rms = self.funcs.get("k_rmsnorm").unwrap();
        let f_rms_add = self.funcs.get("k_rms_add_res").unwrap();
        let f_swiglu = self.funcs.get("k_swiglu").unwrap();
        let f_rope = self.funcs.get("k_rope_batch").unwrap();
        let f_scatter = self.funcs.get("k_scatter_batch").unwrap();
        let f_split = self.funcs.get("k_attn_split_batch").unwrap();
        let f_comb = self.funcs.get("k_attn_combine_batch").unwrap();
        let f_logits = self.funcs.get("k_logits_batch").unwrap();
        let f_argmax = self.funcs.get("k_argmax_batch").unwrap();
        let f_record = self.funcs.get("k_record_batch").unwrap();

        let rows = |gx: u32, bx: u32| LaunchConfig { grid_dim: (gx, 1, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };
        let elem = |n: usize| LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let gemm = |n: usize| LaunchConfig { grid_dim: (((n + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let bu = b as usize;
        // cuBLAS on the f16 copy is the only projection backend that survives measurement here:
        // with b rows this is a real skinny GEMM, and the hand-rolled batched GEMVs (f16 or Q8) run
        // 3x and 5x slower at b=32, so the tensor-core path stays. `BATCH_BLAS=0` keeps the f16 GEMV
        // for experiments.
        // `BATCH_PROJ=lt` asks cuBLASLt (with its per-shape heuristic) for the skinny decode GEMMs,
        // which is what llama.cpp does; the default keeps the cuBLAS GemmEx path.
        let proj = std::env::var("BATCH_PROJ").unwrap_or_else(|_| "blas".to_string());
        let use_lt = proj == "lt" && self.lt.is_some();
        let use_blas = (proj == "blas" || proj == "lt")
            && std::env::var("BATCH_BLAS").map(|v| v != "0").unwrap_or(true);
        let bhandle = *self.blas.handle();
        let bi = b as i32;
        let dpu = |sl: &CudaSlice<u16>| -> u64 { let (p, _) = sl.device_ptr(s); p as u64 };

        let h = &self.h; let x = &self.x; let q = &self.q; let att = &self.att;
        let o = &self.o; let up = &self.up; let act = &self.act; let down = &self.down;

        unsafe { s.launch_builder(f_embed).arg(&self.btok).arg(&self.embd).arg(h).arg(&ei).launch(rows(bu as u32, 256))? };
        for li in 0..self.layers.len() {
            let L = &self.layers[li];
            let kc = &self.bkcache[li];
            let vc = &self.bvcache[li];
            unsafe { s.launch_builder(f_rms).arg(h).arg(&L.attn_norm).arg(x).arg(&ei).arg(&eps).launch(rows(bu as u32, 256))? };
            if use_lt {
                    unsafe { self.gemm_lt(dpu(&L.wq), dpu(x), dpu(q), qd as i32, ei, bi, false)? };
                } else if use_blas {
                unsafe { blas_gemm(bhandle, dpu(&L.wq), dpu(x), dpu(q), qd as i32, ei, bi)? };
            } else {
                unsafe { s.launch_builder(f_gt).arg(x).arg(&L.wq).arg(q).arg(&b).arg(&(qd as i32)).arg(&ei).launch(gemm(qd))? };
            }
            let (ksp, _) = self.bks.device_ptr(s);
            if use_lt {
                unsafe { self.gemm_lt(dpu(&L.wk), dpu(x), ksp as u64, kd as i32, ei, bi, false)? };
            } else if use_blas {
                unsafe { blas_gemm(bhandle, dpu(&L.wk), dpu(x), ksp as u64, kd as i32, ei, bi)? };
            } else {
                unsafe { s.launch_builder(f_gt).arg(x).arg(&L.wk).arg(&self.bks).arg(&b).arg(&(kd as i32)).arg(&ei).launch(gemm(kd))? };
            }
            let (vsp, _) = self.bvs.device_ptr(s);
            if use_lt {
                unsafe { self.gemm_lt(dpu(&L.wv), dpu(x), vsp as u64, kd as i32, ei, bi, false)? };
            } else if use_blas {
                unsafe { blas_gemm(bhandle, dpu(&L.wv), dpu(x), vsp as u64, kd as i32, ei, bi)? };
            } else {
                unsafe { s.launch_builder(f_gt).arg(x).arg(&L.wv).arg(&self.bvs).arg(&b).arg(&(kd as i32)).arg(&ei).launch(gemm(kd))? };
            }
            unsafe { s.launch_builder(f_rope).arg(q).arg(&self.bks).arg(&self.bpos).arg(&self.bdelta).arg(&self.bdone).arg(&nq).arg(&nkv).arg(&hd).arg(&theta).launch(rows(bu as u32, (self.head_dim / 2) as u32))? };
            let scfg = LaunchConfig { grid_dim: (bu as u32, ((kd + 255) / 256) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(f_scatter).arg(&self.bks).arg(&self.bvs).arg(kc).arg(vc).arg(&self.bpos).arg(&self.bdone).arg(&ms).arg(&(kd as i32)).launch(scfg)? };
            let scfg_spl = if warp_att() {
                // one warp per (q head, KV sub-chunk, slot)
                let units = (self.n_head as usize) * (nch.max(0) as usize);
                LaunchConfig { grid_dim: (((units + 7) / 8) as u32, bu as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
            } else {
                LaunchConfig { grid_dim: (self.n_head as u32, nch as u32, bu as u32), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 }
            };
            let subw = att_sub() as i32;
            let subw = att_sub() as i32;
            if warp_att() {
                unsafe { s.launch_builder(self.f("k_attn_warp_batch")).arg(q).arg(kc).arg(vc).arg(&self.bfd_pout).arg(&self.bfd_pmax).arg(&self.bfd_psum).arg(&self.bpos).arg(&self.bdone).arg(&ms).arg(&nch).arg(&subw).arg(&nq).arg(&nkv).arg(&hd).launch(scfg_spl)? };
            } else {
                unsafe { s.launch_builder(f_split).arg(q).arg(kc).arg(vc).arg(&self.bfd_pout).arg(&self.bfd_pmax).arg(&self.bfd_psum).arg(&self.bpos).arg(&self.bdone).arg(&ms).arg(&nch).arg(&nq).arg(&nkv).arg(&hd).launch(scfg_spl)? };
            }
            let ccfg = LaunchConfig { grid_dim: (self.n_head as u32, 1, bu as u32), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(f_comb).arg(&self.bfd_pout).arg(&self.bfd_pmax).arg(&self.bfd_psum).arg(att).arg(&self.bdone).arg(&nch).arg(&nq).arg(&hd).launch(ccfg)? };
            if use_lt {
                    unsafe { self.gemm_lt(dpu(&L.wo), dpu(att), dpu(o), ei, qd as i32, bi, false)? };
                } else if use_blas {
                unsafe { blas_gemm(bhandle, dpu(&L.wo), dpu(att), dpu(o), ei, qd as i32, bi)? };
            } else {
                unsafe { s.launch_builder(f_gt).arg(att).arg(&L.wo).arg(o).arg(&b).arg(&ei).arg(&(qd as i32)).launch(gemm(e))? };
            }
            unsafe { s.launch_builder(f_rms_add).arg(o).arg(&L.post_attn_norm).arg(h).arg(&ei).arg(&eps).launch(rows(bu as u32, 256))? };
            unsafe { s.launch_builder(f_rms).arg(h).arg(&L.ffn_norm).arg(x).arg(&ei).arg(&eps).launch(rows(bu as u32, 256))? };
            if use_lt {
                    unsafe { self.gemm_lt(dpu(&L.ffn_up), dpu(x), dpu(up), (2 * ff) as i32, ei, bi, false)? };
                } else if use_blas {
                unsafe { blas_gemm(bhandle, dpu(&L.ffn_up), dpu(x), dpu(up), (2 * ff) as i32, ei, bi)? };
            } else {
                unsafe { s.launch_builder(f_gt).arg(x).arg(&L.ffn_up).arg(up).arg(&b).arg(&((2 * ff) as i32)).arg(&ei).launch(gemm(2 * ff))? };
            }
            let swcfg = LaunchConfig { grid_dim: (((ff + 255) / 256) as u32, bu as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(f_swiglu).arg(up).arg(act).arg(&b).arg(&(ff as i32)).launch(swcfg)? };
            if use_lt {
                    unsafe { self.gemm_lt(dpu(&L.ffn_down), dpu(act), dpu(down), ei, ff as i32, bi, false)? };
                } else if use_blas {
                unsafe { blas_gemm(bhandle, dpu(&L.ffn_down), dpu(act), dpu(down), ei, ff as i32, bi)? };
            } else {
                unsafe { s.launch_builder(f_gt).arg(act).arg(&L.ffn_down).arg(down).arg(&b).arg(&ei).arg(&(ff as i32)).launch(gemm(e))? };
            }
            unsafe { s.launch_builder(f_rms_add).arg(down).arg(&L.post_ffw_norm).arg(h).arg(&ei).arg(&eps).launch(rows(bu as u32, 256))? };
        }
        unsafe { s.launch_builder(f_rms).arg(h).arg(&self.out_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(rows(bu as u32, 256))? };
        let (lp, _) = self.blogits.device_ptr(s);
        let (tp2, _) = self.tmp.device_ptr(s);
        if use_lt {
            unsafe { self.gemm_lt(dpu(&self.out_w), tp2, lp as u64, vi, ei, bi, true)? };
        } else if use_blas {
            unsafe { blas_gemm_f32out(bhandle, dpu(&self.out_w), tp2, lp as u64, vi, ei, bi)? };
        } else {
            let lcfg = LaunchConfig { grid_dim: (((self.n_vocab + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(f_logits).arg(&self.tmp).arg(&self.out_w).arg(&self.blogits).arg(&b).arg(&ei).arg(&vi).launch(lcfg)? };
        }
        unsafe { s.launch_builder(f_argmax).arg(&self.blogits).arg(&self.bargmax).arg(&vi).launch(rows(bu as u32, 1024))? };
        unsafe { s.launch_builder(f_record).arg(&self.bargmax).arg(&self.btok).arg(&self.bout).arg(&self.bpos).arg(&self.bbase).arg(&self.bdone).arg(&stride).arg(&e0).arg(&e1).arg(&e2).arg(&e3).launch(rows(1, bu as u32))? };
        Ok(())
    }

    /// Batched greedy generation for `b` text prompts decoded in lockstep (throughput path).
    /// Each prompt is prefilled with the verified single-stream path, its KV copied into batch slot
    /// `i`, then a single CUDA-graph batched decode step is replayed for all sequences at once.
    /// Returns per-sequence generated tokens (excluding prompt) and the batched decode time.
    pub fn generate_batched_text(&mut self, prompts: &[Vec<i32>], max_tokens: usize, eos: &[i32]) -> Result<(Vec<Vec<i32>>, f64)> {
        use std::time::Instant;
        use cudarc::driver::CudaGraph;
        let b = prompts.len();
        if b == 0 || b > B_MAX { anyhow::bail!("batched decode: batch {} outside 1..={}", b, B_MAX); }
        anyhow::ensure!(b >= 1 && b <= B_MAX, "batch size {} out of range 1..={}", b, B_MAX);
        let kd = self.n_kv * self.head_dim;
        let ms = self.b_seq;

        // 1) prefill each sequence single-stream, copy its KV into batch slot i
        let mut firsts = Vec::with_capacity(b);
        let mut prefs = Vec::with_capacity(b);
        for i in 0..b {
            let p = prompts[i].len();
            let first = self.forward_token(&prompts[i], 0)?;   // fills kcache/vcache[li][0..p*kd]
            let n = p * kd;
            let f_copy = self.funcs.get("k_copy").unwrap();
            for li in 0..self.layers.len() {
                let src_k = self.kcache[li].try_slice(0..n).ok_or_else(|| anyhow::anyhow!("src_k"))?;
                let mut dst_k = self.bkcache[li].try_slice_mut(i * ms * kd..i * ms * kd + n).ok_or_else(|| anyhow::anyhow!("dst_k"))?;
                unsafe { self.stream.launch_builder(f_copy).arg(&src_k).arg(&mut dst_k).arg(&(n as i32)).launch(LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                let src_v = self.vcache[li].try_slice(0..n).ok_or_else(|| anyhow::anyhow!("src_v"))?;
                let mut dst_v = self.bvcache[li].try_slice_mut(i * ms * kd..i * ms * kd + n).ok_or_else(|| anyhow::anyhow!("dst_v"))?;
                unsafe { self.stream.launch_builder(f_copy).arg(&src_v).arg(&mut dst_v).arg(&(n as i32)).launch(LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            }
            firsts.push(first);
            prefs.push(p);
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync prefill {:?}", e))?;

        // 2) seed batched device state
        let bpos_h: Vec<i32> = prefs.iter().map(|&p| p as i32).collect();
        let bdone_h: Vec<i32> = firsts.iter().map(|t| if eos.contains(t) { 1 } else { 0 }).collect();
        self.stream.memcpy_htod(&bpos_h, &mut self.bpos.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&bpos_h, &mut self.bbase.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&vec![0i32; b], &mut self.bdelta.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&bdone_h, &mut self.bdone.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&firsts, &mut self.btok.try_slice_mut(0..b).unwrap())?;
        for i in 0..b {
            self.stream.memcpy_htod(&[firsts[i]], &mut self.bout.try_slice_mut(i * ms..i * ms + 1).unwrap())?;
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync seed {:?}", e))?;

        // 3) capture one batched decode step
        let max_p = prefs.iter().copied().max().unwrap_or(0);
        // Every sequence owns exactly `ms` slots; generating past that window would write into the
        // next sequence's KV, so the step budget is capped by the free slots.
        let wanted = max_tokens;
        let max_tokens = wanted.min(ms.saturating_sub(max_p).saturating_sub(1));
        if max_tokens < wanted {
            eprintln!("[gpu] batched generation capped to {} tokens ({} slots - {} prefill), asked for {}", max_tokens, ms, max_p, wanted);
        }
        let nch = (((max_p + max_tokens + 2) + 127) / 128) as i32;
        let stride = ms as i32;
        self.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("begin_capture {:?}", e))?;
        self.decode_step_batched(b as i32, nch, stride, eos)?;
        let graph: CudaGraph = self.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("end_capture returned None"))?;
        graph.upload().map_err(|e| anyhow::anyhow!("graph upload {:?}", e))?;

        // 4) replay until all sequences hit EOS or max_tokens produced
        let td = Instant::now();
        let chunk = 16usize;
        let mut produced = 1usize;   // bout[i*ms+0] already = first_i
        let mut all_done = bdone_h.iter().all(|&d| d == 1);
        while produced < max_tokens + 1 && !all_done {
            let n = (max_tokens + 1 - produced).min(chunk);
            for _ in 0..n { graph.launch().map_err(|e| anyhow::anyhow!("graph launch {:?}", e))?; }
            self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync replay {:?}", e))?;
            produced += n;
            let done = self.stream.clone_dtoh(&self.bdone)?;
            all_done = done.iter().take(b).all(|&d| d == 1);
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync end {:?}", e))?;
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;

        // 5) extract per-sequence tokens (truncate at first EOS)
        let bout_h = self.stream.clone_dtoh(&self.bout)?;
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let base = i * ms;
            let mut seq = Vec::new();
            let lim = produced.min(ms);
            for j in 0..lim {
                let t = bout_h[base + j];
                seq.push(t);
                if j >= 1 && eos.contains(&t) { break; }
            }
            out.push(seq);
        }
        Ok((out, decode_ms))
    }

    /// Batched greedy OCR generation for `b` images decoded in lockstep (throughput path).
    /// Each image's embeddings are prefilled with the verified single-stream M-RoPE path, its KV
    /// copied into batch slot `i` (with per-seq rope_delta = n_cache - n_rope), then one CUDA-graph
    /// batched decode step is replayed for all sequences. Returns per-image tokens + decode time.
    pub fn generate_batched_embeds(&mut self, inputs: &[BatchEmbeds], max_tokens: usize, eos: &[i32]) -> Result<(Vec<Vec<i32>>, f64)> {
        use std::time::Instant;
        use cudarc::driver::CudaGraph;
        let b = inputs.len();
        anyhow::ensure!(b >= 1 && b <= B_MAX, "batch size {} out of range 1..={}", b, B_MAX);
        let e = self.n_embd;
        let kd = self.n_kv * self.head_dim;
        let ms = self.b_seq;
        // Slots have to hold prefill plus everything a sequence may still generate.
        let need = inputs.iter().map(|i| i.n_cache).max().unwrap_or(0) + max_tokens + 1;
        self.ensure_batch_seq(need, b)?;
        let ms = self.b_seq;

        // 1) prefill each image single-stream (verified M-RoPE path), copy KV into batch slot i
        let mut firsts = Vec::with_capacity(b);
        let mut prefs = Vec::with_capacity(b);
        let mut deltas = Vec::with_capacity(b);
        for i in 0..b {
            let inp = &inputs[i];
            let t = inp.pt.len();
            { let mut hv = self.h.try_slice_mut(0..t * e).ok_or_else(|| anyhow::anyhow!("h"))?; self.stream.memcpy_htod(inp.embeds, &mut hv)?; }
            let dpt = self.stream.clone_htod(inp.pt)?;
            let dph = self.stream.clone_htod(inp.ph)?;
            let dpw = self.stream.clone_htod(inp.pw)?;
            self.run_layers_opts(t, 0, 0, true, Some((&dpt, &dph, &dpw)))?;
            let first = self.logits_argmax()?;
            let n = inp.n_cache * kd;
            let f_copy = self.funcs.get("k_copy").unwrap();
            let ccfg = |nn: usize| LaunchConfig { grid_dim: (((nn + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            for li in 0..self.layers.len() {
                let src_k = self.kcache[li].try_slice(0..n).ok_or_else(|| anyhow::anyhow!("src_k"))?;
                let mut dst_k = self.bkcache[li].try_slice_mut(i * ms * kd..i * ms * kd + n).ok_or_else(|| anyhow::anyhow!("dst_k"))?;
                unsafe { self.stream.launch_builder(f_copy).arg(&src_k).arg(&mut dst_k).arg(&(n as i32)).launch(ccfg(n))? };
                let src_v = self.vcache[li].try_slice(0..n).ok_or_else(|| anyhow::anyhow!("src_v"))?;
                let mut dst_v = self.bvcache[li].try_slice_mut(i * ms * kd..i * ms * kd + n).ok_or_else(|| anyhow::anyhow!("dst_v"))?;
                unsafe { self.stream.launch_builder(f_copy).arg(&src_v).arg(&mut dst_v).arg(&(n as i32)).launch(ccfg(n))? };
            }
            firsts.push(first);
            prefs.push(inp.n_cache);
            deltas.push((inp.n_cache as i32) - (inp.n_rope as i32));
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync prefill {:?}", e))?;

        // 2) seed batched device state (per-seq pos/base/delta)
        let bpos_h: Vec<i32> = prefs.iter().map(|&p| p as i32).collect();
        let bdone_h: Vec<i32> = firsts.iter().map(|t| if eos.contains(t) { 1 } else { 0 }).collect();
        self.stream.memcpy_htod(&bpos_h, &mut self.bpos.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&bpos_h, &mut self.bbase.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&deltas, &mut self.bdelta.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&bdone_h, &mut self.bdone.try_slice_mut(0..b).unwrap())?;
        self.stream.memcpy_htod(&firsts, &mut self.btok.try_slice_mut(0..b).unwrap())?;
        for i in 0..b {
            self.stream.memcpy_htod(&[firsts[i]], &mut self.bout.try_slice_mut(i * ms..i * ms + 1).unwrap())?;
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync seed {:?}", e))?;

        // 3) capture one batched decode step
        let max_p = prefs.iter().copied().max().unwrap_or(0);
        // Every sequence owns exactly `ms` slots; generating past that window would write into the
        // next sequence's KV, so the step budget is capped by the free slots.
        let wanted = max_tokens;
        let max_tokens = wanted.min(ms.saturating_sub(max_p).saturating_sub(1));
        if max_tokens < wanted {
            eprintln!("[gpu] batched generation capped to {} tokens ({} slots - {} prefill), asked for {}", max_tokens, ms, max_p, wanted);
        }
        let nch = (((max_p + max_tokens + 2) + 127) / 128) as i32;
        let stride = ms as i32;
        self.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("begin_capture {:?}", e))?;
        self.decode_step_batched(b as i32, nch, stride, eos)?;
        let graph: CudaGraph = self.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("end_capture returned None"))?;
        graph.upload().map_err(|e| anyhow::anyhow!("graph upload {:?}", e))?;

        // 4) replay until all sequences hit EOS or max_tokens produced
        let td = Instant::now();
        let chunk = 16usize;
        let mut produced = 1usize;
        let mut all_done = bdone_h.iter().all(|&d| d == 1);
        while produced < max_tokens + 1 && !all_done {
            let n = (max_tokens + 1 - produced).min(chunk);
            for _ in 0..n { graph.launch().map_err(|e| anyhow::anyhow!("graph launch {:?}", e))?; }
            self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync replay {:?}", e))?;
            produced += n;
            let done = self.stream.clone_dtoh(&self.bdone)?;
            all_done = done.iter().take(b).all(|&d| d == 1);
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync end {:?}", e))?;
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;

        // 5) extract per-image tokens (truncate at first EOS)
        let bout_h = self.stream.clone_dtoh(&self.bout)?;
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let base = i * ms;
            let mut seq = Vec::new();
            let lim = produced.min(ms);
            for j in 0..lim {
                let t = bout_h[base + j];
                seq.push(t);
                if j >= 1 && eos.contains(&t) { break; }
            }
            out.push(seq);
        }
        Ok((out, decode_ms))
    }

    /// Prefill one image with the verified single-stream path and install it into batch slot
    /// `slot`: KV copied in, per-slot position/delta/done/token state reset. Returns the first
    /// generated token. Used by [`Engine::generate_batched_dynamic`] to reuse a freed slot.
    /// Upload the fixed prompt prefix/suffix ids that `k_asm_prefill` gathers. They are identical for
    /// every job, so one 60-byte copy serves the whole batch.
    pub fn set_prompt_ids(&mut self, pre: &[i32], post: &[i32]) -> Result<()> {
        anyhow::ensure!(pre.len() + post.len() <= self.asm_ids.len(), "prompt ids longer than the buffer");
        let mut ids = pre.to_vec();
        ids.extend_from_slice(post);
        {
            let mut d = self.asm_ids.try_slice_mut(0..ids.len()).ok_or_else(|| anyhow::anyhow!("asm_ids"))?;
            self.stream.memcpy_htod(&ids, &mut d)?;
        }
        self.asm_pre = pre.len() as i32;
        Ok(())
    }

    fn prefill_slot(&mut self, inp: &BatchEmbeds, slot: usize) -> Result<()> {
        let e = self.n_embd;
        let kd = self.n_kv * self.head_dim;
        let ms = self.b_seq;
        let t = inp.pt.len();
        match inp.vis {
            // The encoder's output is already on the device; gather the prompt rows here instead of
            // shipping a [t, E] matrix through the host. The stream wait costs the GPU nothing while
            // the vision stream is ahead of this one, which is the whole point.
            Some(v) => {
                let tw = std::time::Instant::now();
                self.stream.wait(&v.ev).map_err(|er| anyhow::anyhow!("wait vis {:?}", er))?;
                pf_add(0, tw);
                let ta = std::time::Instant::now();
                let cfg = LaunchConfig { grid_dim: (t as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                unsafe {
                    self.stream.launch_builder(self.f("k_asm_prefill"))
                        .arg(&self.embd).arg(&*v.buf).arg(&self.asm_ids).arg(&self.h)
                        .arg(&self.asm_pre).arg(&(v.rows as i32)).arg(&(e as i32))
                        .launch(cfg)?
                };
                pf_add(1, ta);
            }
            None => {
                let mut hv = self.h.try_slice_mut(0..t * e).ok_or_else(|| anyhow::anyhow!("h"))?;
                self.stream.memcpy_htod(inp.embeds, &mut hv)?;
            }
        }
        self.prefill_forward(inp)?;

        let tc = std::time::Instant::now();
        let n = inp.n_cache * kd;
        let f_copy = self.funcs.get("k_copy").unwrap();
        let cfg = |nn: usize| LaunchConfig { grid_dim: (((nn + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        for li in 0..self.layers.len() {
            let src_k = self.kcache[li].try_slice(0..n).ok_or_else(|| anyhow::anyhow!("src_k"))?;
            let mut dst_k = self.bkcache[li]
                .try_slice_mut(slot * ms * kd..slot * ms * kd + n)
                .ok_or_else(|| anyhow::anyhow!("dst_k"))?;
            unsafe { self.stream.launch_builder(f_copy).arg(&src_k).arg(&mut dst_k).arg(&(n as i32)).launch(cfg(n))? };
            let src_v = self.vcache[li].try_slice(0..n).ok_or_else(|| anyhow::anyhow!("src_v"))?;
            let mut dst_v = self.bvcache[li]
                .try_slice_mut(slot * ms * kd..slot * ms * kd + n)
                .ok_or_else(|| anyhow::anyhow!("dst_v"))?;
            unsafe { self.stream.launch_builder(f_copy).arg(&src_v).arg(&mut dst_v).arg(&(n as i32)).launch(cfg(n))? };
        }

        // The sampled first token never comes back to the host. Seeding the slot is one more launch on
        // the same stream, so a refill costs the queue its issue time only - which is what lets the
        // encoder and the decoder run ahead of each other instead of meeting at every job.
        let f_seed = self.funcs.get("k_seed_slot").unwrap();
        let cfg1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.stream.launch_builder(f_seed)
                .arg(&self.argmax_out).arg(&mut self.btok).arg(&mut self.bpos).arg(&mut self.bbase)
                .arg(&mut self.bdelta).arg(&mut self.bdone).arg(&mut self.bout)
                .arg(&(slot as i32)).arg(&(ms as i32))
                .arg(&(inp.n_cache as i32)).arg(&(inp.n_rope as i32))
                .launch(cfg1)?
        };
        pf_add(4, tc);
        Ok(())
    }

    /// Continuous batching: keep `b = min(n_cache.len(), OCR_BMAX)` slots busy and prefill the next
    /// queued image into a slot as soon as its sequence finishes, so one long straggler no longer
    /// idles the whole batch. Jobs arrive lazily through `jobs` (`n_cache` is the only thing known up
    /// front, and it comes from the patch grid, not from the encoder), which is what lets the caller
    /// run later images' ViT passes while this batch decodes. Output order matches `n_cache`.
    pub fn generate_batched_dynamic(
        &mut self,
        n_cache: &[usize],
        max_tokens: usize,
        eos: &[i32],
        jobs: &mut dyn FnMut(JobRequest) -> Result<Option<JobData>>,
    ) -> Result<(Vec<Vec<i32>>, f64)> {
        use cudarc::driver::CudaGraph;
        use std::time::Instant;
        anyhow::ensure!(!n_cache.is_empty(), "no jobs");
        let b = n_cache.len().min(b_limit());
        let kd = self.n_kv * self.head_dim;
        let deepest = *n_cache.iter().max().unwrap_or(&0);
        self.ensure_batch_seq(deepest + max_tokens + 1, b)?;
        let ms = self.b_seq;

        let mut out: Vec<Vec<i32>> = (0..n_cache.len()).map(|_| Vec::new()).collect();
        let mut slot_job: Vec<usize> = (0..b).collect();
        let mut slot_start = vec![0usize; b]; // graph steps taken since this slot was filled
        let mut queued: Vec<usize> = (b..n_cache.len()).collect();
        let mut harvested = 0usize;
        // OCR_TIMING=1 splits the batch window into graph steps, eager prefills (initial vs refill)
        // and the host-side harvest (DtoH syncs), plus the batch width actually held in flight.
        let mut prefill0_ms = 0f64;
        let mut prefill_ms = 0f64;
        let mut graph_ms = 0f64;
        let mut pump_ms = 0f64;
        let mut steps = 0usize;
        let mut active_sum = 0usize;

        for s in 0..b {
            let tp = Instant::now();
            let d = jobs(JobRequest::Provide(s))?
                .ok_or_else(|| anyhow::anyhow!("job {} not provided", s))?;
            self.prefill_slot(&d.refs(), s)?;
            prefill0_ms += tp.elapsed().as_secs_f64() * 1000.0;
        }

        let stride = ms as i32;
        let nch = nch_for(deepest + max_tokens + 2);
        self.stream
            .begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|er| anyhow::anyhow!("begin_capture {:?}", er))?;
        self.decode_step_batched(b as i32, nch, stride, eos)?;
        let graph: CudaGraph = self
            .stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("end_capture returned None"))?;
        graph.upload().map_err(|er| anyhow::anyhow!("graph upload {:?}", er))?;

        let td = Instant::now();
        // Steps between two EOS polls. A big chunk amortises the DtoH syncs but leaves finished slots
        // idle until the next poll; `OCR_CHUNK` trades the two off (measured: harvest itself is ~3ms).
        let chunk = std::env::var("OCR_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8).max(1);
        while harvested < n_cache.len() {
            let mut active = 0usize;
            for s in 0..b {
                if slot_job[s] < n_cache.len() && out[slot_job[s]].is_empty() {
                    active += 1;
                }
            }
            if active == 0 && queued.is_empty() {
                break;
            }
            active_sum += active * chunk;
            let t0 = Instant::now();
            for _ in 0..chunk {
                graph.launch().map_err(|er| anyhow::anyhow!("graph launch {:?}", er))?;
            }
            let t1 = Instant::now();
            // Ask for lookahead once the chunk is queued: the caller puts the next images' ViT passes
            // on the vision stream, where they overlap the decode steps already in flight here.
            jobs(JobRequest::Lookahead)?;
            let t2 = Instant::now();
            self.stream.synchronize().map_err(|er| anyhow::anyhow!("sync {:?}", er))?;
            let t3 = Instant::now();
            graph_ms += (t1 - t0).as_secs_f64() * 1000.0 + (t3 - t2).as_secs_f64() * 1000.0;
            pump_ms += (t2 - t1).as_secs_f64() * 1000.0;
            steps += chunk;
            for s in 0..b {
                slot_start[s] += chunk;
            }
            let done = self.stream.clone_dtoh(&self.bdone)?;
            let pos = self.stream.clone_dtoh(&self.bpos)?;
            let base = self.stream.clone_dtoh(&self.bbase)?;
            let mut freed: Vec<usize> = Vec::new();
            for s in 0..b {
                let job = slot_job[s];
                if job >= n_cache.len() {
                    continue;
                }
                let len = (pos[s] - base[s] + 1).max(0) as usize;
                let over_budget = slot_start[s] >= max_tokens + 1;
                if done[s] == 0 && !over_budget {
                    continue;
                }
                let row = self
                    .stream
                    .clone_dtoh(&self.bout.try_slice(s * ms..s * ms + len.min(ms)).ok_or_else(|| anyhow::anyhow!("row"))?)?;
                out[job] = row.to_vec();
                harvested += 1;
                slot_job[s] = n_cache.len(); // parked until refilled
                // Park the slot: the per-slot stages early-exit on this flag, so a harvested
                // sequence stops costing anything until its refill overwrites it.
                {
                    let mut d = self.bdone.try_slice_mut(s..s + 1).ok_or_else(|| anyhow::anyhow!("bdone park"))?;
                    self.stream.memcpy_htod(&[1i32], &mut d)?;
                }
                freed.push(s);
            }
            for s in freed {
                if let Some(job) = queued.pop() {
                    let tp = Instant::now();
                    let d = jobs(JobRequest::Provide(job))?
                        .ok_or_else(|| anyhow::anyhow!("job {} not provided", job))?;
                    self.prefill_slot(&d.refs(), s)?;
                    prefill_ms += tp.elapsed().as_secs_f64() * 1000.0;
                    slot_job[s] = job;
                    slot_start[s] = 0;
                }
            }
        }
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
        if std::env::var("OCR_TIMING").map(|v| v != "0").unwrap_or(false) {
            let toks: usize = out.iter().map(|o| o.len()).sum();
            eprintln!(
                "[gpu] batch b={} jobs={} steps={} avg_active={:.1} | graph {:.1}ms ({:.2}ms/step, {:.0} tok/s in-loop) prefill initial {:.1}ms + refill {:.1}ms ({:.1}ms each) pump(stalled) {:.1}ms harvest {:.1}ms",
                b, n_cache.len(), steps,
                active_sum as f64 / (steps.max(1) as f64),
                graph_ms, graph_ms / (steps.max(1) as f64),
                toks as f64 / (graph_ms / 1000.0).max(1e-6),
                prefill0_ms, prefill_ms,
                (prefill0_ms + prefill_ms) / (n_cache.len().max(1) as f64),
                pump_ms,
                decode_ms - graph_ms - prefill_ms - pump_ms
            );
            let names = ["viswait", "asm", "pgraph", "pcold", "kvcopy", "pixdl", "vgraph"];
            let mut line = String::from("[gpu] prefill split:");
            for (i, nm) in names.iter().enumerate() {
                let v = PF[i].swap(0, Ordering::Relaxed) as f64 / 1000.0;
                line.push_str(&format!(" {} {:.1}ms", nm, v));
            }
            line.push_str(&format!(" | cold {}", PF_COLD.swap(0, Ordering::Relaxed)));
            eprintln!("{}", line);
        }
        let _ = kd;
        Ok((out, decode_ms))
    }

    /// Graph-captured greedy generation. Prefill runs eagerly; the decode step is captured once
    /// and replayed with zero per-token host<->device sync (checked for EOS in chunks).
    pub fn generate_graphed(&mut self, prompt: &[i32], max_tokens: usize, eos: &[i32]) -> Result<(Vec<i32>, f64, f64)> {
        use std::time::Instant;
        use cudarc::driver::CudaGraph;
        let p = prompt.len();
        let tp = Instant::now();
        let first = self.forward_token(prompt, 0)?;   // fills cache[0..p], returns first token
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync {:?}", e))?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

        // seed device state: pos=p, tok_buf[0]=first, out_tokens[0]=first
        self.stream.memcpy_htod(&[p as i32], &mut self.pos_dev.try_slice_mut(0..1).unwrap())?;
        self.stream.memcpy_htod(&[first], &mut self.tok_buf.try_slice_mut(0..1).unwrap())?;
        self.stream.memcpy_htod(&[first], &mut self.out_tokens.try_slice_mut(0..1).unwrap())?;
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync2 {:?}", e))?;

        // capture one decode step
        let base = p as i32;
        let nch = nch_for(p + max_tokens + 2);
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync3 {:?}", e))?;
        self.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| anyhow::anyhow!("begin_capture {:?}", e))?;
        self.decode_step_graphed(base, 0, nch)?;
        let graph: CudaGraph = self.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .ok_or_else(|| anyhow::anyhow!("end_capture returned None"))?;
        graph.upload().map_err(|e| anyhow::anyhow!("graph upload {:?}", e))?;

        let td = Instant::now();
        let chunk = 32usize;
        let mut produced = 1usize; // out_tokens[0] already = first
        let mut stop = false;
        while produced < max_tokens + 1 && !stop {
            let n = (max_tokens + 1 - produced).min(chunk);
            for _ in 0..n { graph.launch().map_err(|e| anyhow::anyhow!("graph launch {:?}", e))?; }
            self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync4 {:?}", e))?;
            produced += n;
            let toks = self.stream.clone_dtoh(&self.out_tokens)?;
            for i in 0..produced.min(toks.len()) {
                if i >= 1 && eos.contains(&toks[i]) { stop = true; break; }
            }
        }
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("sync5 {:?}", e))?;
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
        let toks = self.stream.clone_dtoh(&self.out_tokens)?;
        let mut out: Vec<i32> = Vec::new();
        for i in 0..produced.min(toks.len()) {
            out.push(toks[i]);
            if i >= 1 && eos.contains(&toks[i]) { break; }
        }
        Ok((out, prefill_ms, decode_ms))
    }

    /// MTP (NEXTN) draft: given the main model's last hidden (self.h[0..E]) and the token it
    /// just predicted (self.argmax_out[0]), predict the NEXT token. Self-only attention for the
    /// MTP layer (single position => softmax=1 => attn out = GQA-expanded v). Returns draft token.
    pub fn mtp_draft(&mut self) -> Result<i32> {
        let e = self.n_embd; let ei = e as i32; let eps = self.eps; let vi = self.n_vocab as i32;
        let nq = self.n_head as i32; let nkv = self.n_kv as i32; let hd = self.head_dim as i32;
        let kd = self.n_kv * self.head_dim;
        let qd = self.n_head * self.head_dim;
        let ff = self.n_ff;
        let s = &self.stream;
        let g1 = |bx: u32| LaunchConfig { grid_dim: (1, 1, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };
        let gemv = |n: usize| LaunchConfig { grid_dim: (((n + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let elem = |n: usize| LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe { s.launch_builder(self.f("k_gather")).arg(&self.mtp.embed_tokens).arg(&self.argmax_out).arg(&self.mtp_emb).arg(&ei).launch(elem(e))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_emb).arg(&self.mtp.enorm).arg(&self.mtp_a).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.h).arg(&self.mtp.hnorm).arg(&self.mtp_b).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_concat2")).arg(&self.mtp_a).arg(&self.mtp_b).arg(&self.mtp_cat).arg(&ei).launch(elem(e))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.mtp_cat).arg(&self.mtp.eh_proj).arg(&self.mtp_proj).arg(&1i32).arg(&ei).arg(&((2 * e) as i32)).launch(gemv(e))? };
        // MTP transformer layer (blk.16), self-only attention
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_proj).arg(&self.mtp.attn_norm).arg(&self.x).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.x).arg(&self.mtp.wv).arg(&self.kscratch).arg(&1i32).arg(&(kd as i32)).arg(&ei).launch(gemv(kd))? };
        unsafe { s.launch_builder(self.f("k_gqa_expand")).arg(&self.kscratch).arg(&self.att).arg(&nq).arg(&nkv).arg(&hd).launch(elem(qd))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.att).arg(&self.mtp.wo).arg(&self.o).arg(&1i32).arg(&ei).arg(&(qd as i32)).launch(gemv(e))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.o).arg(&self.mtp.post_attn_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_add")).arg(&self.mtp_proj).arg(&self.tmp).arg(&ei).launch(elem(e))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_proj).arg(&self.mtp.ffn_norm).arg(&self.x).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.x).arg(&self.mtp.ffn_up).arg(&self.up).arg(&1i32).arg(&((2 * ff) as i32)).arg(&ei).launch(gemv(2 * ff))? };
        unsafe { s.launch_builder(self.f("k_swiglu")).arg(&self.up).arg(&self.act).arg(&1i32).arg(&(ff as i32)).launch(elem(ff))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.act).arg(&self.mtp.ffn_down).arg(&self.down).arg(&1i32).arg(&ei).arg(&(ff as i32)).launch(gemv(e))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.down).arg(&self.mtp.post_ffw_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_add")).arg(&self.mtp_proj).arg(&self.tmp).arg(&ei).launch(elem(e))? };
        // shared head
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_proj).arg(&self.mtp.shared_head_norm).arg(&self.mtp_a).arg(&ei).arg(&eps).launch(g1(256))? };
        unsafe { s.launch_builder(self.f("k_logits")).arg(&self.mtp_a).arg(&self.mtp.shared_head_head).arg(&self.logits).arg(&ei).arg(&vi).launch(gemv(self.n_vocab))? };
        unsafe { s.launch_builder(self.f("k_argmax")).arg(&self.logits).arg(&self.mtp_argmax).arg(&vi).launch(g1(256))? };
        let r = s.clone_dtoh(&self.mtp_argmax)?;
        Ok(r[0])
    }

    /// Seed the MTP KV cache over the prompt and produce the first draft.
    /// `stoks[p]` = x_{p+1} (prompt[p+1] for p<P-1, first_gen for p=P-1). `hmain` = self.h[0..P*E].
    /// Runs the MTP layer over P positions (causal, positions 0..P-1), fills mtp_kcache/vcache,
    /// then applies the shared head at position P-1 to draft x_{P+1}.
    pub fn mtp_prefill_seed(&mut self, stoks: &[i32]) -> Result<i32> {
        let p = stoks.len();
        let e = self.n_embd; let ei = e as i32; let eps = self.eps; let vi = self.n_vocab as i32;
        let nq = self.n_head as i32; let nkv = self.n_kv as i32; let hd = self.head_dim as i32;
        let kd = self.n_kv * self.head_dim; let qd = self.n_head * self.head_dim; let ff = self.n_ff;
        let theta = self.theta;
        let s = &self.stream;
        let f_gemm = self.funcs.get("k_gemm").unwrap();
        let f_rope = self.funcs.get("k_rope").unwrap();
        let rows = |n: u32, bx: u32| LaunchConfig { grid_dim: (n, 1, 1), block_dim: (bx, 1, 1), shared_mem_bytes: 0 };
        let gemm = |n: usize, tt: usize| LaunchConfig { grid_dim: (((tt * n + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let elem = |n: usize| LaunchConfig { grid_dim: (((n + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        { let mut tb = self.tok_buf.try_slice_mut(0..p).ok_or_else(|| anyhow::anyhow!("tb"))?; s.memcpy_htod(stoks, &mut tb)?; }
        // gather emb_mtp[stoks] -> mtp_emb_all ; en=rmsnorm(enorm) ; hn=rmsnorm(hmain,hnorm)->mtp_emb_all(reuse)
        unsafe { s.launch_builder(self.f("k_embed")).arg(&self.tok_buf.try_slice(0..p).unwrap()).arg(&self.mtp.embed_tokens).arg(&self.mtp_emb_all).arg(&ei).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_emb_all).arg(&self.mtp.enorm).arg(&self.mtp_en).arg(&ei).arg(&eps).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.h).arg(&self.mtp.hnorm).arg(&self.mtp_emb_all).arg(&ei).arg(&eps).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_concat_batch")).arg(&self.mtp_en).arg(&self.mtp_emb_all).arg(&self.mtp_cat_all).arg(&ei).arg(&((p * e) as i32)).launch(elem(p * e))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.mtp_cat_all).arg(&self.mtp.eh_proj).arg(&self.mtp_in).arg(&(p as i32)).arg(&ei).arg(&((2 * e) as i32)).launch(gemm(e, p))? };
        // MTP transformer layer over P positions, k/v written into mtp cache
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_in).arg(&self.mtp.attn_norm).arg(&self.x).arg(&ei).arg(&eps).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.x).arg(&self.mtp.wq).arg(&self.q).arg(&(p as i32)).arg(&(qd as i32)).arg(&ei).launch(gemm(qd, p))? };
        { let mut kc = self.mtp_kcache.try_slice_mut(0..p * kd).unwrap(); unsafe { s.launch_builder(f_gemm).arg(&self.x).arg(&self.mtp.wk).arg(&mut kc).arg(&(p as i32)).arg(&(kd as i32)).arg(&ei).launch(gemm(kd, p))? }; }
        { let mut vc = self.mtp_vcache.try_slice_mut(0..p * kd).unwrap(); unsafe { s.launch_builder(f_gemm).arg(&self.x).arg(&self.mtp.wv).arg(&mut vc).arg(&(p as i32)).arg(&(kd as i32)).arg(&ei).launch(gemm(kd, p))? }; }
        { let mut kc = self.mtp_kcache.try_slice_mut(0..p * kd).unwrap(); unsafe { s.launch_builder(f_rope).arg(&self.q).arg(&mut kc).arg(&0i32).arg(&nq).arg(&nkv).arg(&hd).arg(&theta).launch(rows(p as u32, (self.head_dim / 2) as u32))? }; }
        {
            let kc = self.mtp_kcache.try_slice(0..p * kd).unwrap();
            let vc = self.mtp_vcache.try_slice(0..p * kd).unwrap();
            let acfg = LaunchConfig { grid_dim: (self.n_head as u32, p as u32, 1), block_dim: (self.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(self.f("k_attn")).arg(&self.q).arg(&kc).arg(&vc).arg(&self.att).arg(&0i32).arg(&nq).arg(&nkv).arg(&hd).launch(acfg)? };
        }
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.att).arg(&self.mtp.wo).arg(&self.o).arg(&(p as i32)).arg(&ei).arg(&(qd as i32)).launch(gemm(e, p))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.o).arg(&self.mtp.post_attn_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_add")).arg(&self.mtp_in).arg(&self.tmp).arg(&((p * e) as i32)).launch(elem(p * e))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.mtp_in).arg(&self.mtp.ffn_norm).arg(&self.x).arg(&ei).arg(&eps).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.x).arg(&self.mtp.ffn_up).arg(&self.up).arg(&(p as i32)).arg(&((2 * ff) as i32)).arg(&ei).launch(gemm(2 * ff, p))? };
        unsafe { s.launch_builder(self.f("k_swiglu")).arg(&self.up).arg(&self.act).arg(&(p as i32)).arg(&(ff as i32)).launch(LaunchConfig { grid_dim: (((ff + 255) / 256) as u32, p as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        unsafe { s.launch_builder(self.f("k_gemm")).arg(&self.act).arg(&self.mtp.ffn_down).arg(&self.down).arg(&(p as i32)).arg(&ei).arg(&(ff as i32)).launch(gemm(e, p))? };
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&self.down).arg(&self.mtp.post_ffw_norm).arg(&self.tmp).arg(&ei).arg(&eps).launch(rows(p as u32, 256))? };
        unsafe { s.launch_builder(self.f("k_add")).arg(&self.mtp_in).arg(&self.tmp).arg(&((p * e) as i32)).launch(elem(p * e))? };
        // head at last position (mtp_in[(P-1)*E..])
        self.mtp_head_at(p - 1)
    }

    /// Run MTP head on mtp_in[row] -> draft token.
    fn mtp_head_at(&mut self, row: usize) -> Result<i32> {
        let e = self.n_embd; let ei = e as i32; let eps = self.eps; let vi = self.n_vocab as i32;
        let s = &self.stream;
        let g1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let gemv = |n: usize| LaunchConfig { grid_dim: (((n + 7) / 8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let hrow = self.mtp_in.try_slice(row * e..(row + 1) * e).ok_or_else(|| anyhow::anyhow!("mtp hrow"))?;
        unsafe { s.launch_builder(self.f("k_rmsnorm")).arg(&hrow).arg(&self.mtp.shared_head_norm).arg(&self.mtp_a).arg(&ei).arg(&eps).launch(g1)? };
        unsafe { s.launch_builder(self.f("k_logits")).arg(&self.mtp_a).arg(&self.mtp.shared_head_head).arg(&self.logits).arg(&ei).arg(&vi).launch(gemv(self.n_vocab))? };
        unsafe { s.launch_builder(self.f("k_argmax")).arg(&self.logits).arg(&self.mtp_argmax).arg(&vi).launch(g1)? };
        let r = s.clone_dtoh(&self.mtp_argmax)?;
        Ok(r[0])
    }
}

