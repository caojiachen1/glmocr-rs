// Peak GEMM probe: what can this card actually do, for the shapes the engine uses, at each
// precision the tensor cores offer? fp16 answers "are our kernels at the ceiling"; fp8/int8 answer
// "what would re-quantizing the weights buy".
//
//   cargo run --release --features rust-cuda --bin mmprobe
use anyhow::Result;
use cudarc::cublas::{result as cres, sys as csys, CudaBlas};
use cudarc::cublaslt::sys as ltsys;
use cudarc::cublaslt::result as lts;
use cudarc::driver::{CudaContext, CudaStream, DevicePtr};
use half::f16;
use std::ffi::{c_int, c_void};
use std::sync::Arc;
use std::time::Instant;

fn one_mode(blas: &CudaBlas, s: &Arc<CudaStream>, m: i32, n: i32, k: i32, reps: i32, acc16: bool) -> Result<f64> {
    let a: Vec<u16> = (0..(m * k).max(1)).map(|i| f16::from_f32(((i % 7) as f32) - 3.0).to_bits()).collect();
    let b: Vec<u16> = (0..(k * n).max(1)).map(|i| f16::from_f32(((i % 5) as f32) - 2.0).to_bits()).collect();
    let da = s.clone_htod(&a)?;
    let db = s.clone_htod(&b)?;
    let dc = s.alloc_zeros::<u16>((m * n).max(1) as usize)?;
    let ap = da.device_ptr(s).0 as *const c_void;
    let bp = db.device_ptr(s).0 as *const c_void;
    let cp = dc.device_ptr(s).0 as *mut c_void;
    let h = *blas.handle();
    let (al, bl) = (1.0f32, 0.0f32);
    let (ah, bh) = (f16::ONE, f16::ZERO);
    let (sa, sb) = if acc16 {
        (&ah as *const f16 as *const c_void, &bh as *const f16 as *const c_void)
    } else {
        (&al as *const f32 as *const c_void, &bl as *const f32 as *const c_void)
    };
    let run = |reps: i32| -> Result<()> {
        for _ in 0..reps {
            // Row-major W[N,K] x X[T,K]^T in cublas' column-major view, like the engine's blas_gemm.
            unsafe {
            cres::gemm_ex(
                h,
                csys::cublasOperation_t::CUBLAS_OP_T,
                csys::cublasOperation_t::CUBLAS_OP_N,
                n, m, k,
                sa,
                bp, csys::cudaDataType_t::CUDA_R_16F, k,
                ap, csys::cudaDataType_t::CUDA_R_16F, k,
                sb,
                cp, csys::cudaDataType_t::CUDA_R_16F, n,
                if acc16 { csys::cublasComputeType_t::CUBLAS_COMPUTE_16F } else { csys::cublasComputeType_t::CUBLAS_COMPUTE_32F },
                csys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .map_err(|e| anyhow::anyhow!("{:?}", e))?;
            }
        }
        Ok(())
    };
    run(3)?;
    s.synchronize()?;
    let t = Instant::now();
    run(reps)?;
    s.synchronize()?;
    let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    Ok(2.0 * m as f64 * n as f64 * k as f64 / (ms / 1000.0) / 1e12)
}

/// One cuBLASLt matmul at a given operand dtype / scale mode, timed with host events.
/// `int8` switches to the CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I contract (i32 alpha/beta,
/// COMPUTE_32I); otherwise this is the fp8 e4m3 path, which requires device scale pointers.
/// Layout matches the engine: C[m,n] = A^T(m x k, lda=k) x B(k x n, ldb=k), ldc=m.
fn lt_mode(s: &Arc<CudaStream>, handle: ltsys::cublasLtHandle_t, pref: ltsys::cublasLtMatmulPreference_t,
           m: i32, n: i32, k: i32, reps: i32, int8: bool, scale_mode: i32) -> Result<f64> {
    let (da, db, dc) = (
        s.alloc_zeros::<u8>((m * k).max(1) as usize)?,
        s.alloc_zeros::<u8>((k * n).max(1) as usize)?,
        s.alloc_zeros::<u8>((m * n).max(1) as usize * if int8 { 4 } else { 2 })?,
    );
    let ws = s.alloc_zeros::<u8>(32 * 1024 * 1024)?;
    let (ap, bp, cp) = (
        da.device_ptr(s).0 as u64, db.device_ptr(s).0 as u64, dc.device_ptr(s).0 as u64,
    );
    let (wsp, _) = ws.device_ptr(s);
    let scales = s.clone_htod(&[1.0f32, 1.0f32, 1.0f32, 1.0f32])?;
    let (sp, _) = scales.device_ptr(s);

    let dt_ab = if int8 { ltsys::cudaDataType_t::CUDA_R_8I } else { ltsys::cudaDataType_t::CUDA_R_8F_E4M3 };
    let dt_c = if int8 { ltsys::cudaDataType_t::CUDA_R_32I } else { ltsys::cudaDataType_t::CUDA_R_16F };
    let desc = lts::create_matmul_desc(
        if int8 { ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32I } else { ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F },
        if int8 { ltsys::cudaDataType_t::CUDA_R_32I } else { ltsys::cudaDataType_t::CUDA_R_32F },
    ).map_err(|e| anyhow::anyhow!("desc {:?}", e))?;
    let (ta, tb): (c_int, c_int) = (1, 0);   // OP_T, OP_N
    let mut attrs: Vec<(ltsys::cublasLtMatmulDescAttributes_t, *const c_void, usize)> = vec![
        (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const _ as *const c_void, std::mem::size_of::<c_int>()),
        (ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const _ as *const c_void, std::mem::size_of::<c_int>()),
    ];
    if !int8 {
        attrs.push((ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sp as *const u64 as *const c_void, 8));
        attrs.push((ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &(sp as u64 + 4) as *const u64 as *const c_void, 8));
    }
    unsafe {
        for (a, p, sz) in attrs.iter() {
            lts::set_matmul_desc_attribute(desc, *a, *p, *sz).map_err(|e| anyhow::anyhow!("attr {:?}", e))?;
        }
        if scale_mode >= 0 {
            let sm = scale_mode;
            for a in [ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                      ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE] {
                lts::set_matmul_desc_attribute(desc, a, &sm as *const _ as *const c_void, 4)
                    .map_err(|e| anyhow::anyhow!("scale mode {:?}", e))?;
            }
        }
    }
    let (la, lb, lc) = unsafe {
        (
            lts::create_matrix_layout(dt_ab, k as u64, m as u64, k as i64),
            lts::create_matrix_layout(dt_ab, k as u64, n as u64, k as i64),
            lts::create_matrix_layout(dt_c, m as u64, n as u64, m as i64),
        )
    };
    let (la, lb, lc) = (la.map_err(|e| anyhow::anyhow!("la {:?}", e))?,
                        lb.map_err(|e| anyhow::anyhow!("lb {:?}", e))?,
                        lc.map_err(|e| anyhow::anyhow!("lc {:?}", e))?);
    let h = unsafe {
        lts::get_matmul_algo_heuristic(handle, desc, la, lb, lc, lc, pref)
            .map_err(|e| anyhow::anyhow!("no algo: {:?}", e))?
    };
    let (ai, bi) = (1i32, 0i32);
    let (af, bf) = (1.0f32, 0.0f32);
    let (alpha, beta) = if int8 {
        (&ai as *const i32 as *const c_void, &bi as *const i32 as *const c_void)
    } else {
        (&af as *const f32 as *const c_void, &bf as *const f32 as *const c_void)
    };
    let run = |reps: i32| -> Result<()> {
        for _ in 0..reps {
            unsafe {
                lts::matmul(handle, desc, alpha, beta,
                            ap as *const c_void, la, bp as *const c_void, lb,
                            cp as *const c_void, lc, cp as *mut c_void, lc,
                            &h.algo as *const _, wsp as *mut c_void, 32 * 1024 * 1024,
                            s.cu_stream() as *mut c_void as *mut ltsys::CUstream_st)
                    .map_err(|e| anyhow::anyhow!("lt matmul {:?}", e))?;
            }
        }
        Ok(())
    };
    run(2)?;
    s.synchronize()?;
    let t = Instant::now();
    run(reps)?;
    s.synchronize()?;
    let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    unsafe {
        let _ = lts::destroy_matrix_layout(la);
        let _ = lts::destroy_matrix_layout(lb);
        let _ = lts::destroy_matrix_layout(lc);
        let _ = lts::destroy_matmul_desc(desc);
    }
    Ok(2.0 * m as f64 * n as f64 * k as f64 / (ms / 1000.0) / 1e12)
}

fn main() -> Result<()> {
    let ctx = CudaContext::new(0).map_err(|e| anyhow::anyhow!("{:?}", e))?;
    let s = ctx.new_stream()?;
    let blas = CudaBlas::new(s.clone())?;
    let shapes = [
        (8192, 8192, 8192),
        (4096, 4096, 4096),
        (16128, 8192, 1024),
        (16128, 3072, 1024),
        (1008, 8192, 1024),
        (1008, 3072, 1024),
        (384, 4608, 1536),
        (384, 1536, 4608),
    ];
    println!("== cublasGemmEx f16 ==");
    for (m, n, k) in shapes {
        let reps = if (m as i64 * n as i64) > 40_000_000 { 10 } else { 50 };
        let a = one_mode(&blas, &s, m, n, k, reps, false);
        let b = one_mode(&blas, &s, m, n, k, reps, true);
        println!("m={m:6} n={n:6} k={k:6}  fp32acc {:>8}  fp16acc {:>8}",
            a.map(|v| format!("{v:.1} TF")).unwrap_or_else(|e| format!("err {}", e.to_string().chars().take(34).collect::<String>())),
            b.map(|v| format!("{v:.1} TF")).unwrap_or_else(|e| format!("err {}", e.to_string().chars().take(34).collect::<String>())),
        );
    }

    let handle = lts::create_handle().map_err(|e| anyhow::anyhow!("lt handle {:?}", e))?;
    let pref = lts::create_matmul_pref().map_err(|e| anyhow::anyhow!("lt pref {:?}", e))?;
    let ws_bytes = 32usize * 1024 * 1024;
    unsafe {
        lts::set_matmul_pref_attribute(
            pref,
            ltsys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            (&ws_bytes) as *const usize as *const c_void,
            std::mem::size_of::<usize>(),
        ).map_err(|e| anyhow::anyhow!("pref {:?}", e))?;
    }
    println!("== cublasLt quantized (scalar scales unless noted) ==");
    for (m, n, k) in [
        (8192, 8192, 8192),
        (16128, 8192, 1024),
        (16128, 3072, 1024),
        (1008, 8192, 1024),
        (384, 4608, 1536),
    ] {
        let reps = if (m as i64 * n as i64) > 40_000_000 { 10 } else { 30 };
        let f8 = lt_mode(&s, handle, pref, m, n, k, reps, false, -1);
        let i8 = lt_mode(&s, handle, pref, m, n, k, reps, true, -1);
        let f8v = lt_mode(&s, handle, pref, m, n, k, reps, false, 4);   // VEC128_32F
        let f8o = lt_mode(&s, handle, pref, m, n, k, reps, false, 3);   // OUTER_VEC_32F (per row)
        let f8b = lt_mode(&s, handle, pref, m, n, k, reps, false, 5);   // BLK128x128_32F
        let f8x = lt_mode(&s, handle, pref, m, n, k, reps, false, 2);   // VEC32_UE8M0 (MXFP8)
        println!("m={m:6} n={n:6} k={k:6}  fp8 {:>8}  int8 {:>8}  vec128 {:>10}  outer-vec {:>10}  blk128 {:>10}  mxfp8 {:>10}",
            fmt(f8), fmt(i8), fmt(f8v), fmt(f8o), fmt(f8b), fmt(f8x));
    }
    Ok(())
}

fn fmt(v: Result<f64>) -> String {
    match v {
        Ok(t) => format!("{:.1} TF", t),
        Err(e) => format!("err({})", e.to_string().lines().next().unwrap_or("").chars().take(28).collect::<String>()),
    }
}
