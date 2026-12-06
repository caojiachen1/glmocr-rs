// CUDA kernels (NVRTC source) for the GLM-OCR text decoder. f16 weights, f32 accumulate.
// Correctness-first implementations; hot paths (GEMM/attention) get optimized later.
pub const KERNELS: &str = r#"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
typedef unsigned short u16;
typedef short i16;
typedef unsigned char u8;
// must stay >= B_MAX (src/engine/gpu/mod.rs): the batched GEMV/logits kernels keep one
// accumulator per in-flight sequence.
#define B_MAX_N 64
// KV chunk width for the flash-decode attention kernels; also the shared-memory tile size, so it is
// defined before the first kernel that uses it.
#define FD_CHUNK 128
// KV sub-chunk for the warp-per-unit flash-decode: 32 positions per warp, so a 128-position block
// chunk becomes four independent warps instead of one serial chain per head.
#define FD_SUB 32
// KV positions one attention warp keeps in flight at a time (prefetch depth).
#define ATTN_P 8
#define HD_HALF(x) (__half2float(*((__half*)&(x))))

extern "C" {

// h[t,:] = embd[tok[t],:]   embd is [V,E] row-major f16
__global__ void k_embed(const int* toks, const u16* embd, u16* h, int E) {
    int t = blockIdx.x;
    int tok = toks[t];
    const u16* src = embd + (size_t)tok * E;
    u16* dst = h + (size_t)t * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) dst[i] = src[i];
}

// Build a batch job's prefill input on the device: the text rows are gathered from the embedding
// table by id, the image rows come straight out of the encoder's per-job output. Pure data movement,
// so it produces exactly the matrix the host-side assembly built - and it is what lets a ViT pass
// finish on the GPU instead of round-tripping ~12 MB through pageable host memory, which was the
// thing that made overlapping the encoder with the decode loop impossible.
__global__ void k_asm_prefill(const u16* __restrict__ embd, const u16* __restrict__ vis,
                              const int* __restrict__ ids, u16* __restrict__ dst,
                              int pre_len, int n_img, int E) {
    int row = blockIdx.x;
    const uint4* s;
    if (row < pre_len) s = (const uint4*)(embd + (size_t)ids[row] * E);
    else if (row < pre_len + n_img) s = (const uint4*)(vis + (size_t)(row - pre_len) * E);
    // the post-image ids follow the pre-image ones in `ids`, so the row index is already the offset
    else s = (const uint4*)(embd + (size_t)ids[row - n_img] * E);
    uint4* d = (uint4*)(dst + (size_t)row * E);
    int nv = E >> 3;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) d[i] = s[i];
}

// RMSNorm per row: out[row] = x[row]*rsqrt(mean(x^2)+eps)*w   (x,out,w f16; f32 accum)
__global__ void k_rmsnorm(const u16* x, const u16* w, u16* out, int n, float eps) {
    int row = blockIdx.x;
    const __half* xr = (const __half*)(x + (size_t)row * n);
    const __half* wr = (const __half*)w;
    __half* orow = (__half*)(out + (size_t)row * n);
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = __half2float(xr[i]); ss += v*v; }
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (warp == 0) { ss = (lane < nw) ? sh[lane] : 0.f; for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o); if (lane == 0) sh[0] = ss; }
    __syncthreads();
    float inv = rsqrtf(sh[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = __float2half(__half2float(xr[i]) * inv * __half2float(wr[i]));
}

// Fused post-norm + residual add: h[row] += rmsnorm(x[row]) * w   (saves a separate add kernel).
__global__ void k_rms_add_res(const u16* x, const u16* w, u16* h, int n, float eps) {
    int row = blockIdx.x;
    const __half* xr = (const __half*)(x + (size_t)row * n);
    const __half* wr = (const __half*)w;
    __half* hr = (__half*)(h + (size_t)row * n);
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = __half2float(xr[i]); ss += v*v; }
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (warp == 0) { ss = (lane < nw) ? sh[lane] : 0.f; for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o); if (lane == 0) sh[0] = ss; }
    __syncthreads();
    float inv = rsqrtf(sh[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        hr[i] = __float2half(__half2float(hr[i]) + __half2float(xr[i]) * inv * __half2float(wr[i]));
}

// C[t,n] = sum_k A[t,k]*W[n,k]  (A[T,K] f16, W[N,K] f16 row-major, C[T,N] f16).
// One warp per output element; half2-vectorized loads => full 128B cache lines per warp.
// Memory-bound optimal for decode (T=1); correct for prefill (cuBLAS/tiled GEMM later).
__global__ void k_gemm(const u16* A, const u16* W, u16* C, int T, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total = T * N;
    if (warp >= total) return;
    int t = warp / N;
    int n = warp - t * N;
    const __half2* a = (const __half2*)((const __half*)A + (size_t)t * K);
    const __half2* wr = (const __half2*)((const __half*)W + (size_t)n * K);
    int K2 = K >> 1;
    float acc = 0.f;
    for (int k = lane; k < K2; k += 32) {
        float2 af = __half22float2(a[k]);
        float2 wf = __half22float2(wr[k]);
        acc += af.x * wf.x + af.y * wf.y;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) ((__half*)C)[(size_t)t * N + n] = __float2half(acc);
}

// Weight-only Q8_0 GEMM for the decode paths, one warp per output row and BB >= b batch rows held in
// registers. Each lane owns 16 consecutive quantized weights per 512-element chunk, so one weight
// load moves 512B per warp and the dequantize (cvt + scale mul) happens once per weight and is
// reused across all b rows; only the activations are re-read per row. f32 accumulate, f16 or f32 out.
// Only BB=1 is instantiated: the batched step stays on cuBLAS, because re-reading the b activation
// rows per output row (N*b*K*2B) costs more than the halved weight bytes — measured 13.6ms per step,
// and 9.43ms with the activations staged in shared memory, against cuBLAS f16 at 3.28ms.
#define Q8_GEMM(NAME, BB, OUT_T, F32OUT)                                                       \
__global__ void __launch_bounds__(256) NAME(const u16* __restrict__ X,                         \
        const signed char* __restrict__ V, const u16* __restrict__ S, OUT_T* __restrict__ C,    \
        int N, int K, int B) {                                                                 \
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                                   \
    int lane = threadIdx.x & 31;                                                               \
    if (warp >= N) return;                                                                     \
    const signed char* vw = V + (size_t)warp * K;                                              \
    const __half* sw = (const __half*)S + (size_t)warp * (K >> 5);                             \
    float acc[BB];                                                                             \
    _Pragma("unroll") for (int r = 0; r < BB; ++r) acc[r] = 0.f;                               \
    const int nchunk = K >> 9;                                                                 \
    for (int c = 0; c < nchunk; ++c) {                                                         \
        const int e = (c << 9) + (lane << 4);                                                  \
        int4 wraw = *reinterpret_cast<const int4*>(vw + e);                                    \
        const signed char* wp = reinterpret_cast<const signed char*>(&wraw);                   \
        const float sc = __half2float(sw[e >> 5]);                                             \
        float wf[16];                                                                          \
        _Pragma("unroll") for (int i = 0; i < 16; ++i) wf[i] = (float)wp[i] * sc;              \
        _Pragma("unroll") for (int r = 0; r < BB; ++r) {                                       \
            if (r < B) {                                                                       \
                const __half2* xp = reinterpret_cast<const __half2*>((const __half*)X           \
                    + (size_t)r * K + e);                                                      \
                _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                \
                    float2 xv = __half22float2(xp[i]);                                         \
                    acc[r] = fmaf(wf[2 * i], xv.x, acc[r]);                                    \
                    acc[r] = fmaf(wf[2 * i + 1], xv.y, acc[r]);                                \
                }                                                                              \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
    for (int bi = nchunk << 4; bi < (K >> 5); ++bi) {                                          \
        const int e = (bi << 5) + lane;                                                        \
        const float wv = (float)vw[e] * __half2float(sw[bi]);                                  \
        _Pragma("unroll") for (int r = 0; r < BB; ++r)                                         \
            if (r < B) acc[r] = fmaf(wv, __half2float(((const __half*)X)[(size_t)r * K + e]), acc[r]); \
    }                                                                                          \
    _Pragma("unroll") for (int r = 0; r < BB; ++r) {                                           \
        if (r < B) {                                                                           \
            float v = acc[r];                                                                  \
            _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                                 \
                v += __shfl_down_sync(0xffffffffu, v, o);                                      \
            if (lane == 0) {                                                                   \
                if (F32OUT) C[(size_t)r * N + warp] = v;                                       \
                else ((__half*)C)[(size_t)r * N + warp] = __float2half_rn(v);                  \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
}
Q8_GEMM(k_q8_g1, 1, u16, 0)
Q8_GEMM(k_q8f_g1, 1, float, 1)

// Residual add with the branch pre-normalized, followed by the next RMS norm, in one node — llama.cpp
// keeps these fused because a decode step is a long chain of tiny dependent kernels and every extra
// node is launch latency plus another round trip through h. `k_rms_add_res` + `k_rmsnorm` did the same
// work in two launches.
__global__ void k_add_rms2(const u16* br, const u16* w1, u16* h, const u16* w2, u16* x,
                           int n, float eps) {
    int row = blockIdx.x;
    const __half* brp = (const __half*)(br + (size_t)row * n);
    const __half* w1p = (const __half*)w1;
    const __half* w2p = (const __half*)w2;
    __half* hp = (__half*)(h + (size_t)row * n);
    __half* xp = (__half*)(x + (size_t)row * n);
    __shared__ float red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float s1 = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = __half2float(brp[i]); s1 += v * v; }
    for (int o = 16; o > 0; o >>= 1) s1 += __shfl_down_sync(0xffffffffu, s1, o);
    if (lane == 0) red[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nw) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    float inv1 = rsqrtf(red[0] / (float)n + eps);
    red[0] = 0.f;
    __syncthreads();
    float s2 = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __half2float(hp[i]) + __half2float(brp[i]) * inv1 * __half2float(w1p[i]);
        xp[i] = __float2half_rn(v);                    // store the updated residual for the read below
        s2 += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_down_sync(0xffffffffu, s2, o);
    if (lane == 0) red[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nw) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    float inv2 = rsqrtf(red[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __half2float(xp[i]);
        hp[i] = __float2half_rn(v);
        xp[i] = __float2half_rn(v * inv2 * __half2float(w2p[i]));
    }
}

// Down projection with the SwiGLU folded into the dot product: reads the gate and up halves of the
// FFN's 2*FF output and forms silu(gate)*up per element while streaming the Q8_0 weight row, so the
// separate `k_swiglu` node (and the act buffer's write+read) disappear. Same f32 accumulation per
// output row as `k_q8_g1`.
__global__ void __launch_bounds__(256) k_q8_g1_silu(const u16* __restrict__ GU,
        const signed char* __restrict__ V, const u16* __restrict__ S, u16* __restrict__ C,
        int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const int nb = K >> 5;
    const signed char* vw = V + (size_t)warp * K;
    const __half* sw = (const __half*)S + (size_t)warp * nb;
    const __half* g = (const __half*)GU;
    const __half* u = (const __half*)GU + K;
    float acc = 0.f;
    const int nchunk = K >> 9;
    for (int c = 0; c < nchunk; ++c) {
        const int e = (c << 9) + (lane << 4);
        int4 wraw = *reinterpret_cast<const int4*>(vw + e);
        const signed char* wp = reinterpret_cast<const signed char*>(&wraw);
        const float sc = __half2float(sw[e >> 5]);
        const __half2* gp = reinterpret_cast<const __half2*>(g + e);
        const __half2* up = reinterpret_cast<const __half2*>(u + e);
        _Pragma("unroll") for (int i = 0; i < 8; ++i) {
            float2 gf = __half22float2(gp[i]);
            float2 uf = __half22float2(up[i]);
            // silu(x) = x / (1 + exp(-x)); rounded through f16 exactly like k_swiglu did, so folding it
            // in here leaves the down projection's inputs bit-identical.
            float s0 = gf.x / (1.0f + __expf(-gf.x));
            float s1 = gf.y / (1.0f + __expf(-gf.y));
            float a0 = __half2float(__float2half_rn(s0 * uf.x));
            float a1 = __half2float(__float2half_rn(s1 * uf.y));
            acc = fmaf(((float)wp[2 * i]) * sc, a0, acc);
            acc = fmaf(((float)wp[2 * i + 1]) * sc, a1, acc);
        }
    }
    for (int bi = nchunk << 4; bi < nb; ++bi) {
        const int e = (bi << 5) + lane;
        float gf = __half2float(g[e]), uf = __half2float(u[e]);
        float av = __half2float(__float2half_rn((gf / (1.0f + __expf(-gf))) * uf));
        acc = fmaf(((float)vw[e]) * __half2float(sw[bi]), av, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) ((__half*)C)[warp] = __float2half_rn(acc);
}

// Single-token decode GEMV, R output rows per warp. One row per warp leaves the memory system
// latency-starved (the decode step streams Q8_0 at only ~325 GB/s of ~850), so each warp interleaves
// R rows: the activation chunk is loaded once and reused R times and R independent 512B weight loads
// are in flight per chunk. The arithmetic per row is unchanged, so results are bit-identical to R=1.
#define Q8_GEMVR(NAME, R, OUT_T, F32OUT)                                                  \
__global__ void __launch_bounds__(256) NAME(const u16* __restrict__ X,                    \
        const signed char* __restrict__ V, const u16* __restrict__ S,                      \
        OUT_T* __restrict__ C, int N, int K) {                                             \
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                              \
    int lane = threadIdx.x & 31;                                                          \
    const int n0 = warp * (R);                                                            \
    if (n0 >= N) return;                                                                  \
    const signed char* vw = V + (size_t)n0 * K;                                           \
    const __half* sw = (const __half*)S + (size_t)n0 * (K >> 5);                          \
    float acc[R];                                                                         \
    _Pragma("unroll") for (int r = 0; r < R; ++r) acc[r] = 0.f;                           \
    const int nb = K >> 5;                                                                \
    const int nchunk = K >> 9;                                                            \
    for (int c = 0; c < nchunk; ++c) {                                                    \
        const int e = (c << 9) + (lane << 4);                                             \
        const __half2* xp = reinterpret_cast<const __half2*>((const __half*)X + e);        \
        float xv[16];                                                                     \
        _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                   \
            float2 f2 = __half22float2(xp[i]);                                            \
            xv[2 * i] = f2.x; xv[2 * i + 1] = f2.y;                                       \
        }                                                                                 \
        int4 wraw[R];                                                                     \
        _Pragma("unroll") for (int r = 0; r < R; ++r)                                     \
            wraw[r] = *reinterpret_cast<const int4*>(vw + (size_t)r * K + e);              \
        _Pragma("unroll") for (int r = 0; r < R; ++r) {                                   \
            if (n0 + r < N) {                                                             \
                const signed char* wp = reinterpret_cast<const signed char*>(&wraw[r]);  \
                const float sc = __half2float(sw[(size_t)r * nb + (e >> 5)]);              \
                _Pragma("unroll") for (int i = 0; i < 16; ++i)                            \
                    acc[r] = fmaf(((float)wp[i]) * sc, xv[i], acc[r]);                    \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
    for (int bi = nchunk << 4; bi < nb; ++bi) {                                           \
        const int e = (bi << 5) + lane;                                                   \
        const float va = __half2float(((const __half*)X)[e]);                             \
        _Pragma("unroll") for (int r = 0; r < R; ++r) {                                   \
            if (n0 + r < N)                                                               \
                acc[r] = fmaf(((float)vw[(size_t)r * K + e])                              \
                    * __half2float(sw[(size_t)r * nb + bi]), va, acc[r]);                 \
        }                                                                                 \
    }                                                                                     \
    _Pragma("unroll") for (int r = 0; r < R; ++r) {                                       \
        if (n0 + r < N) {                                                                 \
            float v = acc[r];                                                             \
            _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                            \
                v += __shfl_down_sync(0xffffffffu, v, o);                                 \
            if (lane == 0) {                                                              \
                if (F32OUT) C[n0 + r] = v;                                                 \
                else ((__half*)C)[n0 + r] = __float2half_rn(v);                            \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
}
Q8_GEMVR(k_q8r1, 1, u16, 0)
Q8_GEMVR(k_q8r2, 2, u16, 0)
Q8_GEMVR(k_q8r4, 4, u16, 0)
Q8_GEMVR(k_q8r8, 8, u16, 0)
Q8_GEMVR(k_q8fr1, 1, float, 1)
Q8_GEMVR(k_q8fr2, 2, float, 1)
Q8_GEMVR(k_q8fr4, 4, float, 1)

// in-place split-half (NeoX) RoPE on q[T,NQ*HD] and k[T,NKV*HD]; absolute position = pos0 + t
__global__ void k_rope(u16* q, u16* k, int pos0, int NQ, int NKV, int HD, float theta) {
    int t = blockIdx.x;
    int pos = pos0 + t;
    int idx = threadIdx.x;          // pair index within a head, 0..HD/2
    int npair = HD / 2;
    if (idx >= npair) return;
    float inv_freq = 1.0f / powf(theta, (float)(2*idx) / (float)HD);
    float ang = (float)pos * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    __half* qr = (__half*)q + (size_t)t * (NQ*HD);
    for (int hh = 0; hh < NQ; hh++) {
        __half* base = qr + hh*HD;
        float a = __half2float(base[idx]);
        float b = __half2float(base[npair+idx]);
        base[idx]       = __float2half(a*cs - b*sn);
        base[npair+idx] = __float2half(b*cs + a*sn);
    }
    __half* kr = (__half*)k + (size_t)t * (NKV*HD);
    for (int hh = 0; hh < NKV; hh++) {
        __half* base = kr + hh*HD;
        float a = __half2float(base[idx]);
        float b = __half2float(base[npair+idx]);
        base[idx]       = __float2half(a*cs - b*sn);
        base[npair+idx] = __float2half(b*cs + a*sn);
    }
}

// Warp-per-(q head, KV chunk) flash-decode. The block-wide version reduced each position's score with
// two __syncthreads, and that made attention ~1.0ms of a 2.2ms single-token step at any context
// length. Here a lane owns 4 head dims, the score reduce is a warp butterfly (every lane ends up with
// it, no barrier), and the online max/sum/output accumulator stays in registers. The partial buffers
// keep the same [head][chunk][HD] layout, so k_attn_combine is unchanged.
__global__ void __launch_bounds__(256) k_attn_dec_warp(const u16* q, const u16* kc, const u16* vc,
        float* pout, float* pmax, float* psum, const int* posdev, int n_chunks, int sub,
        int NQ, int NKV, int HD) {
    int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (unit >= NQ * n_chunks) return;
    int hh = unit / n_chunks, ch = unit - hh * n_chunks;
    int seq = posdev[0] + 1;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int s0 = ch * sub;
    int s1 = min(s0 + sub, seq);
    // The graph is captured for the worst-case span, so at a 500-token context 45 of the 65 chunks
    // are empty. They still wrote a zeroed 128-float partial each (520 KB per layer, 8.5 MB per
    // token, ~9 us) and k_attn_combine then summed all of them. Bail before touching memory.
    if (s1 <= s0) return;
    int d0 = lane * (HD >> 5);              // HD == 128 -> 4 dims per lane
    float qa[4];
    {
        const __half2* p = (const __half2*)((const __half*)q + hh * HD + d0);
        float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
        qa[0] = a.x; qa[1] = a.y; qa[2] = b.x; qa[3] = b.y;
    }
    const __half* kcb = (const __half*)kc + kvh * HD;
    const __half* vcb = (const __half*)vc + kvh * HD;
    const float scale = rsqrtf((float)HD);
    float m = -1e30f, lsum = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    // Four KV positions in flight per iteration: loading a position's K right before its dot and its V
    // right before the accumulator left nothing to overlap, so the loop paid a full DRAM latency per
    // position (256 GB/s of the 769 the card can stream). The prefetch issues four independent 8-byte
    // loads per lane; the reduce and the online-softmax recurrence keep their order, so results are
    // bit-identical.
    for (int sg = s0; sg < s1; sg += ATTN_P) {
        int n = min(ATTN_P, s1 - sg);
        uint2 kr[ATTN_P], vr[ATTN_P];
        #pragma unroll
        for (int j = 0; j < ATTN_P; ++j) {
            if (j < n) {
                kr[j] = *(const uint2*)(kcb + (size_t)(sg + j) * KD + d0);
                vr[j] = *(const uint2*)(vcb + (size_t)(sg + j) * KD + d0);
            } else {
                kr[j] = make_uint2(0u, 0u);
                vr[j] = make_uint2(0u, 0u);
            }
        }
        float dot[ATTN_P];
        #pragma unroll
        for (int j = 0; j < ATTN_P; ++j) {
            float2 k0 = __half22float2(*(__half2*)&kr[j].x), k1 = __half22float2(*(__half2*)&kr[j].y);
            dot[j] = qa[0] * k0.x + qa[1] * k0.y + qa[2] * k1.x + qa[3] * k1.y;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            #pragma unroll
            for (int j = 0; j < ATTN_P; ++j)
                dot[j] += __shfl_xor_sync(0xffffffffu, dot[j], o);
        }
        #pragma unroll
        for (int j = 0; j < ATTN_P; ++j) {
            if (j >= n) break;
            float d = dot[j] * scale;
            float nm = fmaxf(m, d);
            float w = __expf(d - nm), old = __expf(m - nm);
            lsum = lsum * old + w;
            m = nm;
            float2 v0 = __half22float2(*(__half2*)&vr[j].x), v1 = __half22float2(*(__half2*)&vr[j].y);
            a0 = a0 * old + w * v0.x;
            a1 = a1 * old + w * v0.y;
            a2 = a2 * old + w * v1.x;
            a3 = a3 * old + w * v1.y;
        }
    }
    size_t pi = (size_t)hh * n_chunks + ch;
    if (s1 <= s0) {                           // empty chunk: the sentinel k_attn_combine ignores
        ((float4*)pout)[pi * (HD >> 2) + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (lane == 0) { pmax[pi] = -1e30f; psum[pi] = 0.f; }
        return;
    }
    // unnormalized on purpose: k_attn_combine weights each chunk's partial by its own log-sum-exp, so
    // dividing here would double-count it (correct for one chunk, wrong for several).
    ((float4*)pout)[pi * (HD >> 2) + lane] = make_float4(a0, a1, a2, a3);
    if (lane == 0) { pmax[pi] = m; psum[pi] = lsum; }
}

// Tensor-core flash attention for the vision encoder, replacing the cuBLAS QK^T -> softmax -> PV
// chain. That chain touches the 16 x n x n score matrix four times per layer (~800 GB for a 16k-patch
// image, which is what the encoder is actually limited by); here the scores never leave registers.
//
// One block = (head, 64 queries), 4 warps x 16 query rows. One KV tile of 64 keys per iteration:
//   S[16][64] = Q[16][64] * K^T[64][64]      (mma.m16n8k8, row.col; K's natural [kv][dim] layout is
//                                              already the col-major B operand)
//   P = online softmax over tiles, and the S fragment of n-tile j *is* the A fragment of k-step j
//   O[16][64] += P[16][64] * V[64][64]       (so V needs [dim][kv] staging => `vt` is transposed)
// Non-causal, no GQA, head dim fixed at 64 (= VIS_HD).
__global__ void __launch_bounds__(128) k_vit_fa(const u16* __restrict__ Q, const u16* __restrict__ K,
                                                const u16* __restrict__ V, u16* __restrict__ O,
                                                int n_tok, int v_stride, float scale) {
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * 64;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;             // fragment row group / column-in-group
    const int HQ = 64;                                 // VIS_HD
    __shared__ __half kt[64][HQ + 8];                  // [kv][dim], padded off the bank pattern
    __shared__ __half vt[HQ][64 + 8];                  // [dim][kv], transposed

    const int kwarp = warp * 16;                       // this warp's first query row inside the tile
    // A fragments of Q for the 8 k-steps (dim groups of 8)
    __half2 qa[8][2];
    {
        const __half* qb = (const __half*)Q + (size_t)(q0 + kwarp) * 1024 + head * HQ;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r0 = g, r1 = g + 8;
            qa[s][0] = *(const __half2*)(qb + (size_t)r0 * 1024 + s * 8 + t * 2);
            qa[s][1] = *(const __half2*)(qb + (size_t)r1 * 1024 + s * 8 + t * 2);
        }
    }
    float o[8][4];                                     // O accumulator: 8 dim-tiles of m16n8
    #pragma unroll
    for (int n = 0; n < 8; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f; }
    float mrow[2] = { -1e30f, -1e30f };                 // running max for rows g and g+8
    float lsum[2] = { 0.f, 0.f };

    for (int kv0 = 0; kv0 < n_tok; kv0 += 64) {
        __syncthreads();
        // stage the KV tile
        for (int i = threadIdx.x; i < 64 * 64; i += 128) {
            int kv = i & 63, dim = i >> 6;
            int krow = kv0 + kv;
            if (krow < n_tok) {
                kt[kv][dim] = ((const __half*)K)[(size_t)krow * 1024 + head * HQ + dim];
                vt[dim][kv] = ((const __half*)V)[(size_t)krow * v_stride + head * HQ + dim];
            } else {
                kt[kv][dim] = __float2half_rn(0.f);
                vt[dim][kv] = __float2half_rn(0.f);
            }
        }
        __syncthreads();

        float s[8][4];                                  // S = Q K^T for this tile
        #pragma unroll
        for (int n = 0; n < 8; ++n) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f; }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                // B[k=dim][n=kv] col-major => kt[n][k] with two consecutive dims per lane
                __half2 b = *(const __half2*)&kt[n * 8 + g][kk * 8 + t * 2];
                unsigned bb = *(unsigned*)&b;
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                    : "r"(*(unsigned*)&qa[kk][0]), "r"(*(unsigned*)&qa[kk][1]), "r"(bb));
            }
        }
        // mask keys past n_tok, then the row max of this tile
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int c0 = kv0 + n * 8 + t * 2, c1 = c0 + 1;
            if (c0 >= n_tok) { s[n][0] = -1e30f; s[n][2] = -1e30f; }
            if (c1 >= n_tok) { s[n][1] = -1e30f; s[n][3] = -1e30f; }
        }
        float mt[2] = { -1e30f, -1e30f };
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            mt[0] = fmaxf(mt[0], fmaxf(s[n][0], s[n][1]));
            mt[1] = fmaxf(mt[1], fmaxf(s[n][2], s[n][3]));
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
        }
        float alpha[2], psum[2] = { 0.f, 0.f };
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mt[r] *= scale;                            // the running max is kept in scaled units
            float nm = fmaxf(mrow[r], mt[r]);
            alpha[r] = __expf(mrow[r] - nm);
            mrow[r] = nm;
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = __expf(s[n][0] * scale - mrow[0]);
            s[n][1] = __expf(s[n][1] * scale - mrow[0]);
            s[n][2] = __expf(s[n][2] * scale - mrow[1]);
            s[n][3] = __expf(s[n][3] * scale - mrow[1]);
            psum[0] += s[n][0] + s[n][1];
            psum[1] += s[n][2] + s[n][3];
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            lsum[r] = lsum[r] * alpha[r] + psum[r];
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            o[n][0] *= alpha[0]; o[n][1] *= alpha[0];
            o[n][2] *= alpha[1]; o[n][3] *= alpha[1];
        }
        // P * V happens below with the S n-tile j reused as the A fragment of k-step j
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                __half2 pa0 = __floats2half2_rn(s[kk][0], s[kk][1]);
                __half2 pa1 = __floats2half2_rn(s[kk][2], s[kk][3]);
                // B[k=kv][n=dim] col-major => vt[dim][kv], two consecutive kv per lane
                __half2 b = *(__half2*)&vt[d * 8 + g][kk * 8 + t * 2];
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(o[d][0]), "+f"(o[d][1]), "+f"(o[d][2]), "+f"(o[d][3])
                    : "r"(*(unsigned*)&pa0), "r"(*(unsigned*)&pa1), "r"(*(unsigned*)&b));
            }
        }
    }

    // normalise by each row's log-sum-exp and store
    float inv[2] = { 1.f / lsum[0], 1.f / lsum[1] };
    __half* ob = (__half*)O + (size_t)(q0 + kwarp) * 1024 + head * HQ;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (q0 + kwarp + g < n_tok)
            *(__half2*)(ob + (size_t)g * 1024 + d * 8 + t * 2) =
                __floats2half2_rn(o[d][0] * inv[0], o[d][1] * inv[0]);
        if (q0 + kwarp + g + 8 < n_tok)
            *(__half2*)(ob + (size_t)(g + 8) * 1024 + d * 8 + t * 2) =
                __floats2half2_rn(o[d][2] * inv[1], o[d][3] * inv[1]);
    }
}

// Flash attention for the vision encoder, second attempt. Same math as k_vit_fa, staged properly:
// there a 64x64 KV tile was assembled with scalar 2-byte global loads whose addresses walked the row
// stride, so every lane touched a different 32-byte sector (~16x the bytes it needed) and the kernel
// ran at ~1.4 TFLOPS. Here each thread moves 16 bytes of one row: K lands directly in kt[key][dim],
// V in vt[dim][key] (the PV mma wants keys contiguous in its B operand), and the columns are rotated
// by 8*((dim>>3)&7) so a transposed row of 8 halfs hits 16 distinct words instead of one bank.
// 8 warps x 16 query rows = 128 queries per block and m16n8k16, half the mma issues of the first one.
__global__ void __launch_bounds__(256) k_vit_fa2(const u16* __restrict__ Q, const u16* __restrict__ K,
                                                 const u16* __restrict__ V, u16* __restrict__ O,
                                                 int n_tok, int v_stride, float scale) {
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int HO = 64 + 8;                       // 144 B rows: keeps the float4 stores conflict-free
    __shared__ __half kt[64][HO];                // [key][dim]
    __shared__ __half vt[64][HO];                // [dim][key], swizzled columns

    const int kwarp = warp * 16;
    const int rq0 = min(q0 + kwarp + g, n_tok - 1), rq1 = min(q0 + kwarp + g + 8, n_tok - 1);
    __half2 qa[4][4];                            // Q as A fragments of the 4 dim-steps of 16
    {
        const __half* qb = (const __half*)Q + head * 64;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            qa[s][0] = *(const __half2*)(qb + (size_t)rq0 * 1024 + s * 16 + t * 2);
            qa[s][1] = *(const __half2*)(qb + (size_t)rq1 * 1024 + s * 16 + t * 2);
            qa[s][2] = *(const __half2*)(qb + (size_t)rq0 * 1024 + s * 16 + 8 + t * 2);
            qa[s][3] = *(const __half2*)(qb + (size_t)rq1 * 1024 + s * 16 + 8 + t * 2);
        }
    }
    float o[8][4];                               // O accumulator: 8 dim-tiles of m16n8
    #pragma unroll
    for (int n = 0; n < 8; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f; }
    float mrow[2] = { -1e30f, -1e30f };           // running max / sum for rows g and g+8
    float lsum[2] = { 0.f, 0.f };

    for (int kv0 = 0; kv0 < n_tok; kv0 += 64) {
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < 512; i += 256) {   // 512 = 64 keys x 8 dim-chunks
            int kv = i >> 3, d0 = (i & 7) * 8;
            int row = kv0 + kv;
            int live = row < n_tok;
            row = live ? row : n_tok - 1;
            float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
            *(float4*)&kt[kv][d0] = live ? *(const float4*)((const __half*)K + (size_t)row * 1024 + head * 64 + d0) : zero;
            float4 vv = live ? *(const float4*)((const __half*)V + (size_t)row * v_stride + head * 64 + d0) : zero;
            const __half2* vh = (const __half2*)&vv;
            int sw = i & 7;                       // column rotation, shared by all 8 dims of this chunk
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vt[d0 + 2 * j][kv ^ (sw << 3)] = vh[j].x;
                vt[d0 + 2 * j + 1][kv ^ (sw << 3)] = vh[j].y;
            }
        }
        __syncthreads();

        float s[8][4];                            // S = Q K^T for this tile
        #pragma unroll
        for (int n = 0; n < 8; ++n) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f; }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                // B[k=dim][n=key] col-major => kt[key][dim], two consecutive dims per lane
                __half2 b0 = *(const __half2*)&kt[n * 8 + g][kk * 16 + t * 2];
                __half2 b1 = *(const __half2*)&kt[n * 8 + g][kk * 16 + 8 + t * 2];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                    : "r"(*(unsigned*)&qa[kk][0]), "r"(*(unsigned*)&qa[kk][1]),
                      "r"(*(unsigned*)&qa[kk][2]), "r"(*(unsigned*)&qa[kk][3]),
                      "r"(*(unsigned*)&b0), "r"(*(unsigned*)&b1));
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int c0 = kv0 + n * 8 + t * 2, c1 = c0 + 1;
            if (c0 >= n_tok) { s[n][0] = -1e30f; s[n][2] = -1e30f; }
            if (c1 >= n_tok) { s[n][1] = -1e30f; s[n][3] = -1e30f; }
        }
        float mt[2] = { -1e30f, -1e30f };
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            mt[0] = fmaxf(mt[0], fmaxf(s[n][0], s[n][1]));
            mt[1] = fmaxf(mt[1], fmaxf(s[n][2], s[n][3]));
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
        }
        float alpha[2], psum[2] = { 0.f, 0.f };
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mt[r] *= scale;                        // the running max is kept in scaled units
            float nm = fmaxf(mrow[r], mt[r]);
            alpha[r] = __expf(mrow[r] - nm);
            mrow[r] = nm;
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = __expf(s[n][0] * scale - mrow[0]);
            s[n][1] = __expf(s[n][1] * scale - mrow[0]);
            s[n][2] = __expf(s[n][2] * scale - mrow[1]);
            s[n][3] = __expf(s[n][3] * scale - mrow[1]);
            psum[0] += s[n][0] + s[n][1];
            psum[1] += s[n][2] + s[n][3];
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            lsum[r] = lsum[r] * alpha[r] + psum[r];
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            o[n][0] *= alpha[0]; o[n][1] *= alpha[0];
            o[n][2] *= alpha[1]; o[n][3] *= alpha[1];
        }
        // the S n-tile pair (2c, 2c+1) is the A fragment of key-step c, so P needs no staging
        unsigned pa[4][4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            __half2 x0 = __floats2half2_rn(s[2 * kk][0], s[2 * kk][1]);
            __half2 x1 = __floats2half2_rn(s[2 * kk][2], s[2 * kk][3]);
            __half2 x2 = __floats2half2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            __half2 x3 = __floats2half2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            pa[kk][0] = *(unsigned*)&x0; pa[kk][1] = *(unsigned*)&x1;
            pa[kk][2] = *(unsigned*)&x2; pa[kk][3] = *(unsigned*)&x3;
        }
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            int swz = d << 3;                      // (dim>>3)&7 == d for the 8 dims of this tile
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                // B[k=key][n=dim] col-major => vt[dim][key], two consecutive keys per lane
                __half2 b0 = *(const __half2*)&vt[d * 8 + g][(kk * 16 + t * 2) ^ swz];
                __half2 b1 = *(const __half2*)&vt[d * 8 + g][(kk * 16 + 8 + t * 2) ^ swz];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[d][0]), "+f"(o[d][1]), "+f"(o[d][2]), "+f"(o[d][3])
                    : "r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]),
                      "r"(*(unsigned*)&b0), "r"(*(unsigned*)&b1));
            }
        }
    }

    // normalise by each row's log-sum-exp and store
    float inv[2] = { 1.f / lsum[0], 1.f / lsum[1] };
    __half* ob = (__half*)O + (size_t)(q0 + kwarp) * 1024 + head * 64;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (q0 + kwarp + g < n_tok)
            *(__half2*)(ob + (size_t)g * 1024 + d * 8 + t * 2) =
                __floats2half2_rn(o[d][0] * inv[0], o[d][1] * inv[0]);
        if (q0 + kwarp + g + 8 < n_tok)
            *(__half2*)(ob + (size_t)(g + 8) * 1024 + d * 8 + t * 2) =
                __floats2half2_rn(o[d][2] * inv[1], o[d][3] * inv[1]);
    }
}

// Q8_0 -> f16 expansion, run once at load (four weights per thread). The host never touches the
// 683M quant bytes individually, which is what the f16 copy of the weights used to cost at startup.
__global__ void k_deq_q8(const signed char* __restrict__ V, const u16* __restrict__ S,
                         u16* __restrict__ out, int n, int k) {
    int i = (int)(((long)(blockIdx.x * blockDim.x + threadIdx.x)) << 2);
    if (i >= n) return;
    int r = i / k;
    int e = i - r * k;
    float sc = __half2float(((const __half*)S)[(size_t)r * (k >> 5) + (e >> 5)]);
    const signed char* vp = V + i;
    __half2 lo = __halves2half2(__float2half_rn((float)vp[0] * sc), __float2half_rn((float)vp[1] * sc));
    __half2 hi = __halves2half2(__float2half_rn((float)vp[2] * sc), __float2half_rn((float)vp[3] * sc));
    __half2* op = reinterpret_cast<__half2*>(out + i);
    op[0] = lo;
    op[1] = hi;
}

// One warp per output row with four 512-element chunks in flight. The depth-1 loop above issues one
// 16 B weight load per lane and then immediately consumes it, so a warp keeps only 16 B outstanding
// and the whole grid stalls on DRAM latency: measured 543 GB/s on the FFN pair, which is exactly what
// latency x in-flight bytes predicts. Issuing four loads before the FMAs brings the GEMV to the
// streaming limit. The tail group is masked by folding the scale to zero, so 3-chunk tensors (K=1536)
// still get four loads in flight.
#define Q8_GEMVP(NAME, OUT_T, F32OUT)                                                      \
__global__ void __launch_bounds__(256) NAME(const u16* __restrict__ X,                     \
        const signed char* __restrict__ V, const u16* __restrict__ S,                      \
        OUT_T* __restrict__ C, int N, int K) {                                             \
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                                \
    int lane = threadIdx.x & 31;                                                            \
    const int n0 = warp;                                                                    \
    if (n0 >= N) return;                                                                    \
    const signed char* vw = V + (size_t)n0 * K;                                             \
    const __half* sw = (const __half*)S + (size_t)n0 * (K >> 5);                            \
    const int nb = K >> 5;                                                                  \
    const int nchunk = K >> 9;                                                              \
    float acc = 0.f;                                                                        \
    for (int c = 0; c < nchunk; c += 4) {                                                   \
        int4 w[4];                                                                          \
        float xv[4][16];                                                                    \
        bool ok[4];                                                                         \
        _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                     \
            int cc = c + p;                                                                 \
            ok[p] = cc < nchunk;                                                            \
            int idx = ok[p] ? cc : (nchunk - 1);                                            \
            const int e = (idx << 9) + (lane << 4);                                         \
            w[p] = *reinterpret_cast<const int4*>(vw + e);                                  \
            const __half2* xp = reinterpret_cast<const __half2*>((const __half*)X + e);      \
            _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                 \
                float2 f2 = __half22float2(xp[i]);                                          \
                xv[p][2 * i] = f2.x; xv[p][2 * i + 1] = f2.y;                               \
            }                                                                               \
        }                                                                                   \
        _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                     \
            const signed char* wp = reinterpret_cast<const signed char*>(&w[p]);            \
            const float sc = ok[p] ? __half2float(sw[((c + p) << 4) + (lane >> 1)]) : 0.f;  \
            _Pragma("unroll") for (int i = 0; i < 16; ++i) acc = fmaf(((float)wp[i]) * sc, xv[p][i], acc); \
        }                                                                                   \
    }                                                                                       \
    for (int bi = nchunk << 4; bi < nb; ++bi) {                                             \
        const int e = (bi << 5) + lane;                                                     \
        acc = fmaf(((float)vw[e]) * __half2float(sw[bi]), __half2float(((const __half*)X)[e]), acc); \
    }                                                                                       \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o); \
    if (lane == 0) {                                                                        \
        if (F32OUT) C[n0] = acc;                                                            \
        else ((__half*)C)[n0] = __float2half_rn(acc);                                       \
    }                                                                                       \
}
Q8_GEMVP(k_q8p1, u16, 0)
Q8_GEMVP(k_q8pf1, float, 1)
// RMSNorm folded into the quantized GEMV: the block normalizes the residual into shared memory using
// k_rmsnorm's exact reduction order (same stride, same warp tree, same f16 rounding), then each warp
// streams its output row out of shared memory. Output is bit-identical to [k_rmsnorm, k_q8p1].
#define Q8_GEMVPN(NAME, OUT_T, F32OUT)                                                     \
__global__ void __launch_bounds__(256) NAME(const u16* __restrict__ H,                     \
        const u16* __restrict__ NW, const signed char* __restrict__ V,                     \
        const u16* __restrict__ S, OUT_T* __restrict__ C, int N, int K, float eps) {        \
    extern __shared__ u16 xs[];                                                            \
    const __half* hr = (const __half*)H;                                                   \
    float ss = 0.f;                                                                        \
    for (int i = threadIdx.x; i < K; i += blockDim.x) { float v = __half2float(hr[i]); ss += v*v; } \
    __shared__ float sh[32];                                                               \
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;                                  \
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);           \
    if (lane == 0) sh[warp] = ss;                                                          \
    __syncthreads();                                                                       \
    int nw = (blockDim.x + 31) >> 5;                                                       \
    if (warp == 0) { ss = (lane < nw) ? sh[lane] : 0.f;                                    \
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);        \
        if (lane == 0) sh[0] = ss; }                                                       \
    __syncthreads();                                                                       \
    float inv = rsqrtf(sh[0] / (float)K + eps);                                            \
    for (int i = threadIdx.x; i < K; i += blockDim.x)                                      \
        ((__half*)xs)[i] = __float2half(__half2float(hr[i]) * inv                          \
            * __half2float(((const __half*)NW)[i]));                                       \
    __syncthreads();                                                                       \
    int n0 = blockIdx.x * (blockDim.x >> 5) + warp;                                        \
    if (n0 >= N) return;                                                                   \
    const signed char* vw = V + (size_t)n0 * K;                                            \
    const __half* sw = (const __half*)S + (size_t)n0 * (K >> 5);                           \
    const int nb = K >> 5;                                                                 \
    const int nchunk = K >> 9;                                                             \
    float acc = 0.f;                                                                       \
    for (int c = 0; c < nchunk; c += 4) {                                                  \
        int4 w[4];                                                                         \
        float xv[4][16];                                                                   \
        bool ok[4];                                                                        \
        _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                    \
            int cc = c + p;                                                                \
            ok[p] = cc < nchunk;                                                           \
            int idx = ok[p] ? cc : (nchunk - 1);                                           \
            const int e = (idx << 9) + (lane << 4);                                        \
            w[p] = *reinterpret_cast<const int4*>(vw + e);                                 \
            const __half2* xp = reinterpret_cast<const __half2*>(((const __half*)xs) + e);  \
            _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                \
                float2 f2 = __half22float2(xp[i]);                                         \
                xv[p][2 * i] = f2.x; xv[p][2 * i + 1] = f2.y;                              \
            }                                                                              \
        }                                                                                  \
        _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                    \
            const signed char* wp = reinterpret_cast<const signed char*>(&w[p]);           \
            const float sc = ok[p] ? __half2float(sw[((c + p) << 4) + (lane >> 1)]) : 0.f; \
            _Pragma("unroll") for (int i = 0; i < 16; ++i)                                 \
                acc = fmaf(((float)wp[i]) * sc, xv[p][i], acc);                            \
        }                                                                                  \
    }                                                                                      \
    for (int bi = nchunk << 4; bi < nb; ++bi) {                                            \
        const int e = (bi << 5) + lane;                                                    \
        acc = fmaf(((float)vw[e]) * __half2float(sw[bi]),                                  \
            __half2float(((const __half*)xs)[e]), acc);                                    \
    }                                                                                      \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                                    \
        acc += __shfl_down_sync(0xffffffffu, acc, o);                                      \
    if (lane == 0) {                                                                       \
        if (F32OUT) C[n0] = acc;                                                           \
        else ((__half*)C)[n0] = __float2half_rn(acc);                                       \
    }                                                                                      \
}
Q8_GEMVPN(k_q8pn1, u16, 0)
Q8_GEMVPN(k_q8pnf1, float, 1)

// Split-K variant for the short-and-fat projections: ffn_down is [1536, 4608], so one warp per row
// gives 1536 warps for 170 SMs and the kernel runs at half the streaming rate the wide ones reach.
// Each row is split into `nparts` chunk ranges, each warp keeps four chunks in flight, and the
// partial sums land in a float scratch that k_reduce_sk folds back.
__global__ void __launch_bounds__(256) k_q8sk1(const u16* __restrict__ X, const signed char* __restrict__ V,
        const u16* __restrict__ S, float* __restrict__ C, int N, int K, int nparts) {
    int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int row = unit / nparts, part = unit - row * nparts;
    if (row >= N) return;
    const signed char* vw = V + (size_t)row * K;
    const __half* sw = (const __half*)S + (size_t)row * (K >> 5);
    const int nb = K >> 5;
    const int nchunk = K >> 9;
    const int per = (nchunk + nparts - 1) / nparts;
    const int c0 = part * per;
    const int c1 = min(nchunk, c0 + per);
    float acc = 0.f;
    for (int c = c0; c < c1; c += 4) {
        int4 w[4];
        float xv[4][16];
        bool ok[4];
        _Pragma("unroll") for (int p = 0; p < 4; ++p) {
            int cc = c + p;
            ok[p] = cc < c1;
            int idx = ok[p] ? cc : (c1 - 1);
            const int e = (idx << 9) + (lane << 4);
            w[p] = *reinterpret_cast<const int4*>(vw + e);
            const __half2* xp = reinterpret_cast<const __half2*>((const __half*)X + e);
            _Pragma("unroll") for (int i = 0; i < 8; ++i) {
                float2 f2 = __half22float2(xp[i]);
                xv[p][2 * i] = f2.x; xv[p][2 * i + 1] = f2.y;
            }
        }
        _Pragma("unroll") for (int p = 0; p < 4; ++p) {
            const signed char* wp = reinterpret_cast<const signed char*>(&w[p]);
            const float sc = ok[p] ? __half2float(sw[((c + p) << 4) + (lane >> 1)]) : 0.f;
            _Pragma("unroll") for (int i = 0; i < 16; ++i) acc = fmaf(((float)wp[i]) * sc, xv[p][i], acc);
        }
    }
    // K not a multiple of 512: the trailing blocks belong to the last part.
    if (part == nparts - 1) {
        for (int bi = nchunk << 4; bi < nb; ++bi) {
            const int e = (bi << 5) + lane;
            acc = fmaf(((float)vw[e]) * __half2float(sw[bi]), __half2float(((const __half*)X)[e]), acc);
        }
    }
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) C[(size_t)part * N + row] = acc;
}

// Fold the split-K partials ([nparts][N]) into the f16 output row.
__global__ void k_reduce_sk(const float* __restrict__ C, u16* __restrict__ out, int N, int nparts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = 0.f;
    for (int p = 0; p < nparts; ++p) v += C[(size_t)p * N + i];
    ((__half*)out)[i] = __float2half_rn(v);
}

// One weight tensor -> e4m3, once at load: out = e4m3(in * s) with s = 448/amax computed on the host
// from the f32 values. SATFINITE clamps the odd outlier instead of producing NaN.
__global__ void k_q8w(const float* in, u8* out, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __nv_cvt_float_to_fp8(in[i] * s, __NV_SATFINITE, __NV_E4M3);
}

// Largest |value| of an f16 activation tensor, for the dynamic per-tensor activation scale. `amax`
// must be zeroed first (k_zero, because a captured graph cannot contain a memset on a slice we only
// hold immutably). Every value is non-negative, so an int atomicMax on the float bits is safe.
__global__ void k_zero(float* p) { *p = 0.f; }
__global__ void k_amax(const u16* x, float* amax, int n) {
    int i = blockIdx.x * (blockDim.x << 3) + (threadIdx.x << 3);
    float m = 0.f;
    if (i + 8 <= n) {
        const __half2* h = (const __half2*)(x + i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    } else {
        for (int k = i; k < n; ++k) m = fmaxf(m, fabsf(__half2float(*(__half*)&x[k])));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = (lane < (blockDim.x >> 5)) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) atomicMax((int*)amax, __float_as_int(m));
    }
}

// f16 -> e4m3 with the tensor's own max, and the dequant scale (amax/448) the matmul multiplies back
// through A_SCALE/B_SCALE. Written by one thread of the first block: nothing in this kernel reads it
// and the next launch on the stream sees it.
__global__ void k_q8a(const u16* x, u8* out, int n, const float* amax, float* dscale) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *dscale = amax[0] * (1.f / 448.f);
    float inv = 448.f / (amax[0] > 0.f ? amax[0] : 1.f);
    int i = blockIdx.x * (blockDim.x << 3) + (threadIdx.x << 3);
    if (i + 8 <= n) {
        uint4 v = *(const uint4*)(x + i);
        const __half2* h = (const __half2*)&v;
        uint2 o2;
        u8* ob = (u8*)&o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            ob[2 * j] = __nv_cvt_float_to_fp8(f.x * inv, __NV_SATFINITE, __NV_E4M3);
            ob[2 * j + 1] = __nv_cvt_float_to_fp8(f.y * inv, __NV_SATFINITE, __NV_E4M3);
        }
        *(uint2*)(out + i) = o2;
    } else {
        for (int k = i; k < n; ++k)
            out[k] = __nv_cvt_float_to_fp8(__half2float(*(__half*)&x[k]) * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

// Tensor-core causal flash attention for the decoder's prefill, same block shape as k_vit_fa2
// (128 queries x 8 warps, 64-key tiles, m16n8k16) with the two differences the decoder needs:
// head_dim 128 instead of 64, and a causal mask keyed on the absolute query row. GQA is handled the
// way k_attn_prefill_fa does it - each block picks one q head and reads its shared kv head.
//
// The kernel it replaces is SIMT (scores reduced lane-per-key through a float shared tile) and
// measured ~3.5 TFLOPS, which made a 4047-token prefill spend ~300 ms on attention against ~70 ms
// for all its GEMMs combined.
__global__ void __launch_bounds__(256) k_dec_pfa2(const u16* __restrict__ Q, const u16* __restrict__ K,
                                                  const u16* __restrict__ V, u16* __restrict__ O,
                                                  int T, int NQ, int NKV, int HD) {
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * 128;
    const int kvh = head / (NQ / NKV);
    const int KD = NKV * HD;                    // row stride of the cache, in halfs
    const int QS = NQ * HD;                     // row stride of q/o
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    __shared__ __half kt[64][136];              // [key][dim]
    __shared__ __half vs[64][136];              // [key][dim], not transposed - see the note above

    const int kwarp = warp * 16;
    const int r0 = q0 + kwarp + g, r1 = r0 + 8;
    const int c0 = min(r0, T - 1), c1 = min(r1, T - 1);
    const __half* qb = (const __half*)Q + head * HD;
    __half2 qa[8][4];                           // A fragments of the 8 dim-steps of 16
    {
        const __half* s0 = qb + (size_t)c0 * QS;
        const __half* s1 = qb + (size_t)c1 * QS;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            qa[s][0] = *(const __half2*)(s0 + s * 16 + t * 2);
            qa[s][1] = *(const __half2*)(s1 + s * 16 + t * 2);
            qa[s][2] = *(const __half2*)(s0 + s * 16 + 8 + t * 2);
            qa[s][3] = *(const __half2*)(s1 + s * 16 + 8 + t * 2);
        }
    }
    float o[16][4];                             // 16 dim-tiles of m16n8 = the whole head
    #pragma unroll
    for (int n = 0; n < 16; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f; }
    float mrow[2] = { -1e30f, -1e30f }, lsum[2] = { 0.f, 0.f };
    const float scale = rsqrtf((float)HD);
    const int kend = min(q0 + 128, T);          // causal: no key past the last query row here

    for (int kv0 = 0; kv0 < kend; kv0 += 64) {
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < 16 * 64; i += 256) {   // 64 keys x 16 dim-chunks of 8 = 128 dims
            int kv = i >> 4, d0 = (i & 15) * 8;              // one 16 B chunk of one key row
            int row = kv0 + kv;
            int live = row < T;
            row = live ? row : T - 1;
            float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
            const size_t kbase = (size_t)row * KD + kvh * HD + d0;
            *(float4*)&kt[kv][d0] = live ? *(const float4*)((const __half*)K + kbase) : zero;
            *(float4*)&vs[kv][d0] = live ? *(const float4*)((const __half*)V + kbase) : zero;
        }
        __syncthreads();

        float s[8][4];                                          // S = Q K^T for this tile
        #pragma unroll
        for (int n = 0; n < 8; ++n) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f; }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                __half2 b0 = *(const __half2*)&kt[n * 8 + g][kk * 16 + t * 2];
                __half2 b1 = *(const __half2*)&kt[n * 8 + g][kk * 16 + 8 + t * 2];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                    : "r"(*(unsigned*)&qa[kk][0]), "r"(*(unsigned*)&qa[kk][1]),
                      "r"(*(unsigned*)&qa[kk][2]), "r"(*(unsigned*)&qa[kk][3]),
                      "r"(*(unsigned*)&b0), "r"(*(unsigned*)&b1));
            }
        }
        // causal: a key only counts for the rows at or after it. s[n][0..1] belong to row r0 and
        // s[n][2..3] to row r1; a padded row (>= T) is masked out entirely, and its store is skipped.
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int k0 = kv0 + n * 8 + t * 2, k1 = k0 + 1;
            if (k0 > r0 || r0 >= T) { s[n][0] = -1e30f; }
            if (k1 > r0 || r0 >= T) { s[n][1] = -1e30f; }
            if (k0 > r1 || r1 >= T) { s[n][2] = -1e30f; }
            if (k1 > r1 || r1 >= T) { s[n][3] = -1e30f; }
        }
        float mt[2] = { -1e30f, -1e30f };
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            mt[0] = fmaxf(mt[0], fmaxf(s[n][0], s[n][1]));
            mt[1] = fmaxf(mt[1], fmaxf(s[n][2], s[n][3]));
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
        }
        float alpha[2], psum[2] = { 0.f, 0.f };
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mt[r] *= scale;
            float nm = fmaxf(mrow[r], mt[r]);
            alpha[r] = __expf(mrow[r] - nm);
            mrow[r] = nm;
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = __expf(s[n][0] * scale - mrow[0]);
            s[n][1] = __expf(s[n][1] * scale - mrow[0]);
            s[n][2] = __expf(s[n][2] * scale - mrow[1]);
            s[n][3] = __expf(s[n][3] * scale - mrow[1]);
            psum[0] += s[n][0] + s[n][1];
            psum[1] += s[n][2] + s[n][3];
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
            psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
            lsum[r] = lsum[r] * alpha[r] + psum[r];
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o[n][0] *= alpha[0]; o[n][1] *= alpha[0];
            o[n][2] *= alpha[1]; o[n][3] *= alpha[1];
        }
        unsigned pa[4][4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            __half2 x0 = __floats2half2_rn(s[2 * kk][0], s[2 * kk][1]);
            __half2 x1 = __floats2half2_rn(s[2 * kk][2], s[2 * kk][3]);
            __half2 x2 = __floats2half2_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            __half2 x3 = __floats2half2_rn(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            pa[kk][0] = *(unsigned*)&x0; pa[kk][1] = *(unsigned*)&x1;
            pa[kk][2] = *(unsigned*)&x2; pa[kk][3] = *(unsigned*)&x3;
        }
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int dd = d * 8 + g;                  // this lane's dim within the head
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                // B[k=key][n=dim] col-major, keys contiguous: two scalar reads per register pair
                __half2 b0 = __halves2half2(vs[kk * 16 + t * 2][dd], vs[kk * 16 + t * 2 + 1][dd]);
                __half2 b1 = __halves2half2(vs[kk * 16 + 8 + t * 2][dd], vs[kk * 16 + 8 + t * 2 + 1][dd]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[d][0]), "+f"(o[d][1]), "+f"(o[d][2]), "+f"(o[d][3])
                    : "r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]),
                      "r"(*(unsigned*)&b0), "r"(*(unsigned*)&b1));
            }
        }
    }

    float inv[2] = { 1.f / lsum[0], 1.f / lsum[1] };
    __half* ob = (__half*)O + (size_t)(q0 + kwarp) * QS + head * HD;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        if (r0 < T)
            *(__half2*)(ob + (size_t)g * QS + d * 8 + t * 2) =
                __floats2half2_rn(o[d][0] * inv[0], o[d][1] * inv[0]);
        if (r1 < T)
            *(__half2*)(ob + (size_t)(g + 8) * QS + d * 8 + t * 2) =
                __floats2half2_rn(o[d][2] * inv[1], o[d][3] * inv[1]);
    }
}

// causal GQA attention over KV cache. one block per (t, qhead), blockDim.x == HD.
// q is [T,NQ*HD] (this step's queries); kc/vc are the layer cache [seq,KD] with seq = past+T.
// query row t has absolute position past+t and attends cache positions 0..=(past+t).
__global__ void k_attn(const u16* q, const u16* kc, const u16* vc, u16* o,
                       int past, int NQ, int NKV, int HD) {
    int t = blockIdx.y;
    int hh = blockIdx.x;
    int kvh = hh / (NQ / NKV);
    int d = threadIdx.x;                 // 0..HD-1, blockDim.x == HD
    int KD = NKV * HD;
    float scale = rsqrtf((float)HD);
    const __half* qh = (const __half*)q + (size_t)t*(NQ*HD) + hh*HD;
    float qd = __half2float(qh[d]);
    int nsteps = past + t + 1;

    __shared__ float sc[8192];
    __shared__ float red[4];
    int lane = d & 31, warp = d >> 5;    // 128 threads => 4 warps

    for (int s = 0; s < nsteps; s++) {
        const __half* kh = (const __half*)kc + (size_t)s*KD + kvh*HD;
        float dot = qd * __half2float(kh[d]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        if (lane == 0) red[warp] = dot;
        __syncthreads();
        if (d == 0) { float tot = red[0]+red[1]+red[2]+red[3]; sc[s] = tot * scale; }
        __syncthreads();
    }
    if (d == 0) {
        float mx = -1e30f; for (int s=0;s<nsteps;s++) if (sc[s]>mx) mx=sc[s];
        float sum=0.f; for (int s=0;s<nsteps;s++){ sc[s]=__expf(sc[s]-mx); sum+=sc[s]; }
        float inv=1.f/sum; for (int s=0;s<nsteps;s++) sc[s]*=inv;
    }
    __syncthreads();
    float acc = 0.f;
    for (int s = 0; s < nsteps; s++) {
        const __half* vh = (const __half*)vc + (size_t)s*KD + kvh*HD;
        acc += sc[s] * __half2float(vh[d]);
    }
    ((__half*)o)[(size_t)t*(NQ*HD) + hh*HD + d] = __float2half(acc);
}

// Decode-optimized causal GQA attention (single query at position seq-1).
// One block per q-head, blockDim=256. warp-per-position scores (no per-position syncthreads),
// block softmax, then thread-per-d output. q,o are [1,NQ*HD]; kc,vc are cache [seq,KD].
__global__ void k_attn_decode(const u16* q, const u16* kc, const u16* vc, u16* o,
                              int seq, int NQ, int NKV, int HD) {
    int hh = blockIdx.x;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float qsh[128];
    __shared__ float sc[8192];
    __shared__ float red[8];
    const __half* qh = (const __half*)q + hh * HD;
    for (int d = tid; d < HD; d += blockDim.x) qsh[d] = __half2float(qh[d]);
    __syncthreads();
    float scale = rsqrtf((float)HD);
    int per = HD / 32;
    for (int s = warp; s < seq; s += nw) {
        const __half* kh = (const __half*)kc + (size_t)s * KD + kvh * HD;
        float dot = 0.f;
        for (int j = 0; j < per; j++) { int d = lane*per + j; dot += qsh[d] * __half2float(kh[d]); }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        if (lane == 0) sc[s] = dot * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int s = tid; s < seq; s += blockDim.x) mx = fmaxf(mx, sc[s]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) { float m2 = (lane < nw) ? red[lane] : -1e30f; for (int off = 4; off > 0; off >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffff, m2, off)); if (lane == 0) red[0] = m2; }
    __syncthreads();
    float m = red[0];
    float sum = 0.f;
    for (int s = tid; s < seq; s += blockDim.x) { float e = __expf(sc[s] - m); sc[s] = e; sum += e; }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) { float s2 = (lane < nw) ? red[lane] : 0.f; for (int off = 4; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffff, s2, off); if (lane == 0) red[0] = s2; }
    __syncthreads();
    float inv = 1.0f / red[0];
    for (int s = tid; s < seq; s += blockDim.x) sc[s] *= inv;
    __syncthreads();
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.f;
        for (int s = 0; s < seq; s++) { const __half* vh = (const __half*)vc + (size_t)s * KD + kvh * HD; acc += sc[s] * __half2float(vh[d]); }
        ((__half*)o)[hh * HD + d] = __float2half(acc);
    }
}

// 3D M-RoPE for prefill: per-token (t,h,w) positions; sections split the 64 pairs
// [0,sec0)->t, [sec0,sec1)->h, [sec1,npair)->w. split-half (NeoX) rotation. q[T,NQ*HD], k[T,NKV*HD].
__global__ void k_rope_mrope(u16* q, u16* k, const int* pt, const int* ph, const int* pw,
                             int sec0, int sec1, int NQ, int NKV, int HD, float theta) {
    int t = blockIdx.x;
    int idx = threadIdx.x;
    int npair = HD / 2;
    if (idx >= npair) return;
    float posv = (idx < sec0) ? (float)pt[t] : ((idx < sec1) ? (float)ph[t] : (float)pw[t]);
    float inv_freq = 1.0f / powf(theta, (float)(2*idx) / (float)HD);
    float ang = posv * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    __half* qr = (__half*)q + (size_t)t * (NQ*HD);
    for (int hh = 0; hh < NQ; hh++) {
        __half* base = qr + hh*HD;
        float a = __half2float(base[idx]); float b = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - b*sn); base[npair+idx] = __float2half(b*cs + a*sn);
    }
    __half* kr = (__half*)k + (size_t)t * (NKV*HD);
    for (int hh = 0; hh < NKV; hh++) {
        __half* base = kr + hh*HD;
        float a = __half2float(base[idx]); float b = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - b*sn); base[npair+idx] = __float2half(b*cs + a*sn);
    }
}

// h += y (elementwise over n)
__global__ void k_add(u16* h, const u16* y, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) ((__half*)h)[i] = __float2half(__half2float(((const __half*)h)[i]) + __half2float(((const __half*)y)[i]));
}

// SwiGLU: up[T,2FF] (gate first half) -> act[T,FF]
__global__ void k_swiglu(const u16* up, u16* act, int T, int FF) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (j >= FF) return;
    float g = __half2float(((const __half*)up)[(size_t)t*(2*FF) + j]);
    float u = __half2float(((const __half*)up)[(size_t)t*(2*FF) + FF + j]);
    float silu = g / (1.0f + __expf(-g));
    ((__half*)act)[(size_t)t*FF + j] = __float2half(silu * u);
}

// logits: h[E] (last token) x out_w[V,E] -> logits[V] f32. warp-per-row coalesced.
__global__ void k_logits(const u16* h, const u16* out_w, float* logits, int E, int V) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= V) return;
    const __half2* hr = (const __half2*)((const __half*)h);
    const __half2* wr = (const __half2*)((const __half*)out_w + (size_t)warp * E);
    int E2 = E >> 1;
    float acc = 0.f;
    for (int k = lane; k < E2; k += 32) {
        float2 af = __half22float2(hr[k]); float2 wf = __half22float2(wr[k]);
        acc += af.x * wf.x + af.y * wf.y;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) logits[warp] = acc;
}

// parallel argmax over V logits (single block, 256 threads)
__global__ void k_argmax(const float* logits, int* out, int V) {
    __shared__ float s_val[1024];
    __shared__ int s_idx[1024];
    int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        if (logits[i] > bv) { bv = logits[i]; bi = i; }
    }
    s_val[tid] = bv; s_idx[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid+s] > s_val[tid]) { s_val[tid] = s_val[tid+s]; s_idx[tid] = s_idx[tid+s]; }
        }
        __syncthreads();
    }
    if (tid == 0) out[0] = s_idx[0];
}

// ── CUDA-graph decode kernels: position/seq read from a device counter so the whole
//    autoregressive step is device-resident and can be captured+replayed with no host sync. ──

// split-half RoPE for a single decode token; position = posdev[0]. q[NQ*HD], k[NKV*HD].
__global__ void k_rope_dev(u16* q, u16* k, const int* posdev, int NQ, int NKV, int HD, float theta) {
    int pos = posdev[0];
    int idx = threadIdx.x;
    int npair = HD / 2;
    if (idx >= npair) return;
    float inv_freq = 1.0f / powf(theta, (float)(2*idx) / (float)HD);
    float ang = (float)pos * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    __half* qr = (__half*)q;
    for (int hh = 0; hh < NQ; hh++) {
        __half* base = qr + hh*HD;
        float a = __half2float(base[idx]); float b = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - b*sn); base[npair+idx] = __float2half(b*cs + a*sn);
    }
    __half* kr = (__half*)k;
    for (int hh = 0; hh < NKV; hh++) {
        __half* base = kr + hh*HD;
        float a = __half2float(base[idx]); float b = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - b*sn); base[npair+idx] = __float2half(b*cs + a*sn);
    }
}

// Same as k_rope_dev but rope position = posdev[0] - delta (delta baked per-graph). Lets a single
// cache-index counter (pos_dev) drive scatter/attn while rope uses the divergent M-RoPE position.
__global__ void k_rope_dev_off(u16* q, u16* k, const int* posdev, int delta, int NQ, int NKV, int HD, float theta) {
    int pos = posdev[0] - delta;
    int idx = threadIdx.x;
    int npair = HD / 2;
    if (idx >= npair) return;
    float inv_freq = 1.0f / powf(theta, (float)(2*idx) / (float)HD);
    float ang = (float)pos * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    __half* qr = (__half*)q;
    for (int hh = 0; hh < NQ; hh++) {
        __half* base = qr + hh*HD;
        float a = __half2float(base[idx]); float b = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - b*sn); base[npair+idx] = __float2half(b*cs + a*sn);
    }
    __half* kr = (__half*)k;
    for (int hh = 0; hh < NKV; hh++) {
        __half* base = kr + hh*HD;
        float a = __half2float(base[idx]); float b = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - b*sn); base[npair+idx] = __float2half(b*cs + a*sn);
    }
}
// rope for one decode token + scatter of the rotated k and of v into the KV cache row, in a single
// node: the two it replaces were both tiny and ran on one SM. grid=(1), block=(1024).
__global__ void k_rope_scatter_dev(u16* q, u16* k, const u16* vs, u16* kc, u16* vc,
                                   const int* posdev, int delta, int NQ, int NKV, int HD, int KD,
                                   float theta) {
    const int npair = HD >> 1;
    int tid = threadIdx.x;
    int pair = tid & (npair - 1);
    int grp = tid / npair;
    int ng = blockDim.x / npair;
    int pos = posdev[0] - delta;
    float inv_freq = 1.0f / powf(theta, (float)(2 * pair) / (float)HD);
    float ang = (float)pos * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    __half* qr = (__half*)q;
    for (int hh = grp; hh < NQ; hh += ng) {
        __half* base = qr + hh * HD;
        float a = __half2float(base[pair]); float b = __half2float(base[npair + pair]);
        base[pair] = __float2half(a * cs - b * sn);
        base[npair + pair] = __float2half(b * cs + a * sn);
    }
    size_t row = (size_t)posdev[0] * KD;
    __half* kr = (__half*)k;
    __half* kcr = (__half*)kc + row;
    for (int hh = grp; hh < NKV; hh += ng) {
        __half* base = kr + hh * HD;
        float a = __half2float(base[pair]); float b = __half2float(base[npair + pair]);
        __half ra = __float2half(a * cs - b * sn), rb = __float2half(b * cs + a * sn);
        base[pair] = ra; base[npair + pair] = rb;
        kcr[hh * HD + pair] = ra; kcr[hh * HD + npair + pair] = rb;
    }
    __half* vcr = (__half*)vc + row;
    const __half* vv = (const __half*)vs;
    for (int i = tid; i < KD; i += blockDim.x) vcr[i] = vv[i];
}

__global__ void k_scatter_kv(const u16* ks, const u16* vs, u16* kc, u16* vc, const int* posdev, int KD) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= KD) return;
    size_t off = (size_t)posdev[0]*KD + i;
    kc[off] = ks[i]; vc[off] = vs[i];
}

// decode attention with seq = posdev[0]+1 (single query). one block per q-head, 256 threads.
__global__ void k_attn_dec_dev(const u16* q, const u16* kc, const u16* vc, u16* o,
                               const int* posdev, int NQ, int NKV, int HD) {
    int seq = posdev[0] + 1;
    int hh = blockIdx.x;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    __shared__ float qsh[128];
    __shared__ float sc[8192];
    __shared__ float red[8];
    const __half* qh = (const __half*)q + hh * HD;
    for (int d = tid; d < HD; d += blockDim.x) qsh[d] = __half2float(qh[d]);
    __syncthreads();
    float scale = rsqrtf((float)HD);
    int per = HD / 32;
    for (int s = warp; s < seq; s += nw) {
        const __half* kh = (const __half*)kc + (size_t)s * KD + kvh * HD;
        float dot = 0.f;
        for (int j = 0; j < per; j++) { int d = lane*per + j; dot += qsh[d] * __half2float(kh[d]); }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        if (lane == 0) sc[s] = dot * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int s = tid; s < seq; s += blockDim.x) mx = fmaxf(mx, sc[s]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) { float m2 = (lane < nw) ? red[lane] : -1e30f; for (int off = 4; off > 0; off >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffff, m2, off)); if (lane == 0) red[0] = m2; }
    __syncthreads();
    float m = red[0];
    float sum = 0.f;
    for (int s = tid; s < seq; s += blockDim.x) { float e = __expf(sc[s] - m); sc[s] = e; sum += e; }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) { float s2 = (lane < nw) ? red[lane] : 0.f; for (int off = 4; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffff, s2, off); if (lane == 0) red[0] = s2; }
    __syncthreads();
    float inv = 1.0f / red[0];
    for (int s = tid; s < seq; s += blockDim.x) sc[s] *= inv;
    __syncthreads();
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.f;
        for (int s = 0; s < seq; s++) { const __half* vh = (const __half*)vc + (size_t)s * KD + kvh * HD; acc += sc[s] * __half2float(vh[d]); }
        ((__half*)o)[hh * HD + d] = __float2half(acc);
    }
}

// record produced token to out_tokens[posdev-base+1], feed back to tok_buf, advance counter.
__global__ void k_record(const int* argmax_out, int* tok_buf, int* out_tokens, int* posdev, int base) {
    int tok = argmax_out[0];
    out_tokens[posdev[0] - base + 1] = tok;
    tok_buf[0] = tok;
    posdev[0] = posdev[0] + 1;
}

// ── MTP (NEXTN) head kernels ──

// out[0..E] = embd[tok[0]*E ..]   (single-row gather from an embedding table)
__global__ void k_gather(const u16* embd, const int* tok, u16* out, int E) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < E) ((__half*)out)[i] = ((const __half*)embd)[(size_t)tok[0]*E + i];
}

// out[0..2E] = [a[0..E]; b[0..E]]
__global__ void k_concat2(const u16* a, const u16* b, u16* out, int E) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < E) { ((__half*)out)[i] = ((const __half*)a)[i]; ((__half*)out)[E+i] = ((const __half*)b)[i]; }
}

// self-only GQA attention output: att[hh*HD+d] = v[(hh/(NQ/NKV))*HD + d]  (softmax of 1 elem = 1)
__global__ void k_gqa_expand(const u16* v, u16* att, int NQ, int NKV, int HD) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int total = NQ*HD;
    if (i >= total) return;
    int hh = i / HD; int d = i - hh*HD;
    int kvh = hh / (NQ/NKV);
    ((__half*)att)[i] = ((const __half*)v)[kvh*HD + d];
}

// Tiled f16 GEMM for prefill (T>1): C[T,N] = A[T,K] . W[N,K]^T. 32x32 tiles, shared-mem reuse,
// coalesced loads, padded shared to avoid bank conflicts. 10-30x faster than warp-per-output at large T.
__global__ void k_gemm_tiled(const u16* A, const u16* W, u16* C, int T, int N, int K) {
    const int TILE = 32;
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Ws[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int t = blockIdx.y * TILE + ty;
    int n = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int k = k0 + tx;
        int ra = blockIdx.y * TILE + ty;   // A row
        int rw = blockIdx.x * TILE + ty;   // W row
        As[ty][tx] = (ra < T && k < K) ? __half2float(((const __half*)A)[(size_t)ra * K + k]) : 0.f;
        Ws[ty][tx] = (rw < N && k < K) ? __half2float(((const __half*)W)[(size_t)rw * K + k]) : 0.f;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < TILE; j++) acc += As[ty][j] * Ws[tx][j];
        __syncthreads();
    }
    if (t < T && n < N) ((__half*)C)[(size_t)t * N + n] = __float2half(acc);
}

// ── flash-decoding: split seq across blocks for high occupancy on long contexts ──
// partial attention per (head, chunk). grid=(NQ, n_chunks), block=(HD). writes pout/pmax/psum.
__global__ void k_attn_split(const u16* q, const u16* kc, const u16* vc,
                             float* pout, float* pmax, float* psum,
                             int seq, int n_chunks, int NQ, int NKV, int HD) {
    int hh = blockIdx.x, ch = blockIdx.y;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int d = threadIdx.x;                 // 0..HD-1, blockDim.x == HD
    int s0 = ch * FD_CHUNK;
    int s1 = min(s0 + FD_CHUNK, seq);
    int lane = d & 31, warp = d >> 5;
    __shared__ float sc[FD_CHUNK];
    __shared__ float red[4];
    float scale = rsqrtf((float)HD);
    const __half* qh = (const __half*)q + hh * HD;
    float qd = __half2float(qh[d]);
    for (int s = s0; s < s1; s++) {
        const __half* kh = (const __half*)kc + (size_t)s * KD + kvh * HD;
        float dot = qd * __half2float(kh[d]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffff, dot, o);
        if (lane == 0) red[warp] = dot;
        __syncthreads();
        if (d == 0) { sc[s - s0] = (red[0]+red[1]+red[2]+red[3]) * scale; }
        __syncthreads();
    }
    int len = s1 - s0;
    float mx = -1e30f;
    for (int i = d; i < len; i += blockDim.x) mx = fmaxf(mx, sc[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) { float m2 = (lane < 4) ? red[lane] : -1e30f; for (int o = 2; o > 0; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffff, m2, o)); if (lane == 0) red[0] = m2; }
    __syncthreads();
    float m = red[0];
    float sum = 0.f;
    for (int i = d; i < len; i += blockDim.x) { float e = __expf(sc[i] - m); sc[i] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) { float s2 = (lane < 4) ? red[lane] : 0.f; for (int o = 2; o > 0; o >>= 1) s2 += __shfl_down_sync(0xffffffff, s2, o); if (lane == 0) red[0] = s2; }
    __syncthreads();
    float lsum = red[0];
    float acc = 0.f;
    for (int s = s0; s < s1; s++) { const __half* vh = (const __half*)vc + (size_t)s * KD + kvh * HD; acc += sc[s - s0] * __half2float(vh[d]); }
    pout[((size_t)hh * n_chunks + ch) * HD + d] = acc;
    if (d == 0) { pmax[(size_t)hh * n_chunks + ch] = m; psum[(size_t)hh * n_chunks + ch] = lsum; }
}

// Device-seq flash-decode split: seq read from posdev[0]+1 so a single captured graph replays
// correctly as the sequence grows. grid.y is fixed at n_chunks_max; chunks past seq write the
// -1e30/0 sentinel (loop bodies skip when s1<=s0), which k_attn_combine ignores.
__global__ void k_attn_split_dev(const u16* q, const u16* kc, const u16* vc,
                                 float* pout, float* pmax, float* psum,
                                 const int* posdev, int n_chunks, int NQ, int NKV, int HD) {
    int seq = posdev[0] + 1;
    int hh = blockIdx.x, ch = blockIdx.y;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int d = threadIdx.x;                 // 0..HD-1, blockDim.x == HD
    int s0 = ch * FD_CHUNK;
    int s1 = min(s0 + FD_CHUNK, seq);
    int lane = d & 31, warp = d >> 5;
    __shared__ float sc[FD_CHUNK];
    __shared__ float red[4];
    float scale = rsqrtf((float)HD);
    const __half* qh = (const __half*)q + hh * HD;
    float qd = __half2float(qh[d]);
    for (int s = s0; s < s1; s++) {
        const __half* kh = (const __half*)kc + (size_t)s * KD + kvh * HD;
        float dot = qd * __half2float(kh[d]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffff, dot, o);
        if (lane == 0) red[warp] = dot;
        __syncthreads();
        if (d == 0) { sc[s - s0] = (red[0]+red[1]+red[2]+red[3]) * scale; }
        __syncthreads();
    }
    int len = s1 - s0;
    float mx = -1e30f;
    for (int i = d; i < len; i += blockDim.x) mx = fmaxf(mx, sc[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) { float m2 = (lane < 4) ? red[lane] : -1e30f; for (int o = 2; o > 0; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffff, m2, o)); if (lane == 0) red[0] = m2; }
    __syncthreads();
    float m = red[0];
    float sum = 0.f;
    for (int i = d; i < len; i += blockDim.x) { float e = __expf(sc[i] - m); sc[i] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) { float s2 = (lane < 4) ? red[lane] : 0.f; for (int o = 2; o > 0; o >>= 1) s2 += __shfl_down_sync(0xffffffff, s2, o); if (lane == 0) red[0] = s2; }
    __syncthreads();
    float lsum = red[0];
    float acc = 0.f;
    for (int s = s0; s < s1; s++) { const __half* vh = (const __half*)vc + (size_t)s * KD + kvh * HD; acc += sc[s - s0] * __half2float(vh[d]); }
    pout[((size_t)hh * n_chunks + ch) * HD + d] = acc;
    if (d == 0) { pmax[(size_t)hh * n_chunks + ch] = m; psum[(size_t)hh * n_chunks + ch] = lsum; }
}
__global__ void k_attn_combine(const float* pout, const float* pmax, const float* psum,
                               u16* o, int n_chunks, int NQ, int HD, const int* posdev, int sub) {
    int hh = blockIdx.x;
    int d = threadIdx.x;
    if (d >= HD) return;
    // Only the chunks that hold at least one position are read: empty ones are no longer written by
    // the warp kernel, so their partials are stale, and skipping them removes ~75% of the traffic.
    int seq = posdev[0] + 1;
    int nact = min(n_chunks, (seq + sub - 1) / sub);
    float gm = -1e30f;
    for (int c = 0; c < nact; c++) gm = fmaxf(gm, pmax[(size_t)hh * n_chunks + c]);
    float denom = 0.f, acc = 0.f;
    for (int c = 0; c < nact; c++) {
        float w = __expf(pmax[(size_t)hh * n_chunks + c] - gm);
        denom += psum[(size_t)hh * n_chunks + c] * w;
        acc += pout[((size_t)hh * n_chunks + c) * HD + d] * w;
    }
    ((__half*)o)[hh * HD + d] = __float2half(acc / denom);
}

// Prefill causal GQA attention, warp-per-position scoring (high parallelism for large T).
// grid=(NQ, T), block=256. Query row t=blockIdx.y attends cache positions 0..=t.
__global__ void k_attn_prefill(const u16* q, const u16* kc, const u16* vc, u16* o,
                               int NQ, int NKV, int HD) {
    int t = blockIdx.y;
    int hh = blockIdx.x;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    int seq = t + 1;
    __shared__ float qsh[128];
    __shared__ float sc[8192];
    __shared__ float red[8];
    const __half* qh = (const __half*)q + (size_t)t * (NQ*HD) + hh * HD;
    for (int d = tid; d < HD; d += blockDim.x) qsh[d] = __half2float(qh[d]);
    __syncthreads();
    float scale = rsqrtf((float)HD);
    int per = HD / 32;
    for (int s = warp; s < seq; s += nw) {
        const __half* kh = (const __half*)kc + (size_t)s * KD + kvh * HD;
        float dot = 0.f;
        for (int j = 0; j < per; j++) { int d = lane*per + j; dot += qsh[d] * __half2float(kh[d]); }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
        if (lane == 0) sc[s] = dot * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int s = tid; s < seq; s += blockDim.x) mx = fmaxf(mx, sc[s]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) { float m2 = (lane < nw) ? red[lane] : -1e30f; for (int off = 4; off > 0; off >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffff, m2, off)); if (lane == 0) red[0] = m2; }
    __syncthreads();
    float m = red[0];
    float sum = 0.f;
    for (int s = tid; s < seq; s += blockDim.x) { float e = __expf(sc[s] - m); sc[s] = e; sum += e; }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) { float s2 = (lane < nw) ? red[lane] : 0.f; for (int off = 4; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffff, s2, off); if (lane == 0) red[0] = s2; }
    __syncthreads();
    float inv = 1.0f / red[0];
    for (int s = tid; s < seq; s += blockDim.x) sc[s] *= inv;
    __syncthreads();
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.f;
        for (int s = 0; s < seq; s++) { const __half* vh = (const __half*)vc + (size_t)s * KD + kvh * HD; acc += sc[s] * __half2float(vh[d]); }
        ((__half*)o)[(size_t)t * (NQ*HD) + hh * HD + d] = __float2half(acc);
    }
}

// out[p*2E+i]=a[p*E+i]; out[p*2E+E+i]=b[p*E+i]  (batched concat over P rows)
__global__ void k_concat_batch(const u16* a, const u16* b, u16* out, int E, int total) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= total) return;         // total = P*E
    int p = idx / E; int i = idx - p*E;
    ((__half*)out)[(size_t)p*2*E + i] = ((const __half*)a)[idx];
    ((__half*)out)[(size_t)p*2*E + E + i] = ((const __half*)b)[idx];
}

// ─────────────────────── Batched decode (B sequences in lockstep) ───────────────────────
// Layouts: q[B,NQ*HD], ks[B,NKV*HD], vs[B,NKV*HD], caches[B*max_seq*KD], posdev[B], deltav[B].

// Per-row split-half rope. grid=(B), block=(HD/2). q row b at b*NQ*HD, k row b at b*NKV*HD.
// Slots flagged done are finished or parked and get harvested as-is, so their per-slot stages are
// skipped: a dead slot would otherwise re-read its whole KV range every step.
__global__ void k_rope_batch(u16* q, u16* k, const int* posdev, const int* deltav,
                             const int* donev, int NQ, int NKV, int HD, float theta) {
    int b = blockIdx.x;
    if (donev[b]) return;
    int pos = posdev[b] - deltav[b];
    int idx = threadIdx.x;
    int npair = HD / 2;
    if (idx >= npair) return;
    float inv_freq = 1.0f / powf(theta, (float)(2*idx) / (float)HD);
    float ang = (float)pos * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    __half* qr = (__half*)q + (size_t)b * (NQ*HD);
    for (int hh = 0; hh < NQ; hh++) {
        __half* base = qr + hh*HD;
        float a = __half2float(base[idx]); float bb = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - bb*sn); base[npair+idx] = __float2half(bb*cs + a*sn);
    }
    __half* kr = (__half*)k + (size_t)b * (NKV*HD);
    for (int hh = 0; hh < NKV; hh++) {
        __half* base = kr + hh*HD;
        float a = __half2float(base[idx]); float bb = __half2float(base[npair+idx]);
        base[idx] = __float2half(a*cs - bb*sn); base[npair+idx] = __float2half(bb*cs + a*sn);
    }
}

// Scatter B rows' k,v into batched cache slot b at row posdev[b]. grid=(B, ceil(KD/256)), block=256.
__global__ void k_scatter_batch(const u16* ks, const u16* vs, u16* kc, u16* vc,
                                const int* posdev, const int* donev, int max_seq, int KD) {
    int b = blockIdx.x;
    if (donev[b]) return;
    int i = blockIdx.y*blockDim.x + threadIdx.x;
    if (i >= KD) return;
    size_t off = (size_t)b*max_seq*KD + (size_t)posdev[b]*KD + i;
    kc[off] = ks[(size_t)b*KD + i];
    vc[off] = vs[(size_t)b*KD + i];
}

// Batched flash-decode split. grid=(NQ, n_chunks, B), block=(HD). seq=posdev[b]+1.
__global__ void k_attn_split_batch(const u16* q, const u16* kc, const u16* vc,
                                   float* pout, float* pmax, float* psum,
                                   const int* posdev, const int* donev, int max_seq, int n_chunks,
                                   int NQ, int NKV, int HD) {
    int hh = blockIdx.x, ch = blockIdx.y, b = blockIdx.z;
    if (donev[b]) return;
    int seq = posdev[b] + 1;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int d = threadIdx.x;
    int s0 = ch * FD_CHUNK;
    int s1 = min(s0 + FD_CHUNK, seq);
    int lane = d & 31, warp = d >> 5;
    __shared__ float sc[FD_CHUNK];
    __shared__ float red[4];
    float scale = rsqrtf((float)HD);
    const __half* kcb = (const __half*)kc + (size_t)b * max_seq * KD;
    const __half* vcb = (const __half*)vc + (size_t)b * max_seq * KD;
    const __half* qh = (const __half*)q + (size_t)b * (NQ*HD) + hh * HD;
    float qd = __half2float(qh[d]);
    for (int s = s0; s < s1; s++) {
        const __half* kh = kcb + (size_t)s * KD + kvh * HD;
        float dot = qd * __half2float(kh[d]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffff, dot, o);
        if (lane == 0) red[warp] = dot;
        __syncthreads();
        if (d == 0) { sc[s - s0] = (red[0]+red[1]+red[2]+red[3]) * scale; }
        __syncthreads();
    }
    int len = s1 - s0;
    float mx = -1e30f;
    for (int i = d; i < len; i += blockDim.x) mx = fmaxf(mx, sc[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) { float m2 = (lane < 4) ? red[lane] : -1e30f; for (int o = 2; o > 0; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffff, m2, o)); if (lane == 0) red[0] = m2; }
    __syncthreads();
    float m = red[0];
    float sum = 0.f;
    for (int i = d; i < len; i += blockDim.x) { float e = __expf(sc[i] - m); sc[i] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) { float s2 = (lane < 4) ? red[lane] : 0.f; for (int o = 2; o > 0; o >>= 1) s2 += __shfl_down_sync(0xffffffff, s2, o); if (lane == 0) red[0] = s2; }
    __syncthreads();
    float lsum = red[0];
    float acc = 0.f;
    for (int s = s0; s < s1; s++) { const __half* vh = vcb + (size_t)s * KD + kvh * HD; acc += sc[s - s0] * __half2float(vh[d]); }
    size_t pi = ((size_t)b * NQ + hh) * n_chunks + ch;
    pout[pi * HD + d] = acc;
    if (d == 0) { pmax[pi] = m; psum[pi] = lsum; }
}

// Warp-unit flash-decode for the batched step: one warp per (q head, KV sub-chunk, slot). Mirrors
// k_attn_dec_warp (no per-position barrier, online max/sum/accumulator in registers) and keeps the
// [slot][head][chunk][HD] partial layout so k_attn_combine_batch is unchanged. Slots flagged done
// exit immediately, as in the block-wide kernels.
__global__ void __launch_bounds__(256) k_attn_warp_batch(const u16* q, const u16* kc, const u16* vc,
        float* pout, float* pmax, float* psum, const int* posdev, const int* donev,
        int max_seq, int n_chunks, int sub, int NQ, int NKV, int HD) {
    int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (unit >= NQ * n_chunks) return;
    int b = blockIdx.y;
    if (donev[b]) return;
    int hh = unit / n_chunks, ch = unit - hh * n_chunks;
    int seq = posdev[b] + 1;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int s0 = ch * sub;
    int s1 = min(s0 + sub, seq);
    int d0 = lane * (HD >> 5);
    float qa[4];
    {
        const __half2* p = (const __half2*)((const __half*)q + ((size_t)b * NQ + hh) * HD + d0);
        float2 a = __half22float2(p[0]), c = __half22float2(p[1]);
        qa[0] = a.x; qa[1] = a.y; qa[2] = c.x; qa[3] = c.y;
    }
    const __half* kcb = (const __half*)kc + ((size_t)b * max_seq) * KD + kvh * HD;
    const __half* vcb = (const __half*)vc + ((size_t)b * max_seq) * KD + kvh * HD;
    const float scale = rsqrtf((float)HD);
    float m = -1e30f, lsum = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    // Four KV positions in flight per iteration: loading a position's K right before its dot and its V
    // right before the accumulator left nothing to overlap, so the loop paid a full DRAM latency per
    // position (256 GB/s of the 769 the card can stream). The prefetch issues four independent 8-byte
    // loads per lane; the reduce and the online-softmax recurrence keep their order, so results are
    // bit-identical.
    for (int sg = s0; sg < s1; sg += ATTN_P) {
        int n = min(ATTN_P, s1 - sg);
        uint2 kr[ATTN_P], vr[ATTN_P];
        #pragma unroll
        for (int j = 0; j < ATTN_P; ++j) {
            if (j < n) {
                kr[j] = *(const uint2*)(kcb + (size_t)(sg + j) * KD + d0);
                vr[j] = *(const uint2*)(vcb + (size_t)(sg + j) * KD + d0);
            } else {
                kr[j] = make_uint2(0u, 0u);
                vr[j] = make_uint2(0u, 0u);
            }
        }
        float dot[ATTN_P];
        #pragma unroll
        for (int j = 0; j < ATTN_P; ++j) {
            float2 k0 = __half22float2(*(__half2*)&kr[j].x), k1 = __half22float2(*(__half2*)&kr[j].y);
            dot[j] = qa[0] * k0.x + qa[1] * k0.y + qa[2] * k1.x + qa[3] * k1.y;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            #pragma unroll
            for (int j = 0; j < ATTN_P; ++j)
                dot[j] += __shfl_xor_sync(0xffffffffu, dot[j], o);
        }
        #pragma unroll
        for (int j = 0; j < ATTN_P; ++j) {
            if (j >= n) break;
            float d = dot[j] * scale;
            float nm = fmaxf(m, d);
            float w = __expf(d - nm), old = __expf(m - nm);
            lsum = lsum * old + w;
            m = nm;
            float2 v0 = __half22float2(*(__half2*)&vr[j].x), v1 = __half22float2(*(__half2*)&vr[j].y);
            a0 = a0 * old + w * v0.x;
            a1 = a1 * old + w * v0.y;
            a2 = a2 * old + w * v1.x;
            a3 = a3 * old + w * v1.y;
        }
    }
    size_t pi = (((size_t)b * NQ + hh) * n_chunks) + ch;
    if (s1 <= s0) {
        ((float4*)pout)[pi * (HD >> 2) + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (lane == 0) { pmax[pi] = -1e30f; psum[pi] = 0.f; }
        return;
    }
    // unnormalized: k_attn_combine_batch weights each chunk by its own log-sum-exp
    ((float4*)pout)[pi * (HD >> 2) + lane] = make_float4(a0, a1, a2, a3);
    if (lane == 0) { pmax[pi] = m; psum[pi] = lsum; }
}

// Batched flash-decode combine. grid=(NQ, 1, B), block=(HD). o[B, NQ*HD].
__global__ void k_attn_combine_batch(const float* pout, const float* pmax, const float* psum,
                                     u16* o, const int* donev, int n_chunks, int NQ, int HD) {
    int hh = blockIdx.x;
    int b = blockIdx.z;
    if (donev[b]) return;
    int d = threadIdx.x;
    if (d >= HD) return;
    float gm = -1e30f;
    for (int c = 0; c < n_chunks; c++) gm = fmaxf(gm, pmax[((size_t)b*NQ + hh) * n_chunks + c]);
    float denom = 0.f, acc = 0.f;
    for (int c = 0; c < n_chunks; c++) {
        size_t pi = ((size_t)b*NQ + hh) * n_chunks + c;
        float w = __expf(pmax[pi] - gm);
        denom += psum[pi] * w;
        acc += pout[pi * HD + d] * w;
    }
    ((__half*)o)[(size_t)b*(NQ*HD) + hh*HD + d] = __float2half(acc / denom);
}

// Batched logits: h[b,E] @ out_w[V,E]^T -> logits[b,V] f32. warp-per-vocab computes ALL b rows
// while reading out_w[v,:] ONCE (avoids re-reading the 182MB vocab weight per sequence).
// grid=(ceil(V/8)), block=256. b<=8.
__global__ void k_logits_batch(const u16* h, const u16* out_w, float* logits, int b, int E, int V) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= V) return;
    const __half2* wr = (const __half2*)((const __half*)out_w + (size_t)warp * E);
    int E2 = E >> 1;
    float acc[B_MAX_N];   // batch rows; must stay >= B_MAX
    for (int r = 0; r < B_MAX_N; r++) acc[r] = 0.f;
    for (int k = lane; k < E2; k += 32) {
        float2 wf = __half22float2(wr[k]);
        for (int r = 0; r < b; r++) {
            const __half2* hr = (const __half2*)((const __half*)h + (size_t)r * E);
            float2 hf = __half22float2(hr[k]);
            acc[r] += hf.x * wf.x + hf.y * wf.y;
        }
    }
    for (int r = 0; r < b; r++)
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffff, acc[r], o);
    if (lane == 0)
        for (int r = 0; r < b; r++) logits[(size_t)r * V + warp] = acc[r];
}

// Batched argmax: logits[B,V] -> out[B]. grid=(B), block=256.
__global__ void k_argmax_batch(const float* logits, int* out, int V) {
    __shared__ float s_val[1024];
    __shared__ int s_idx[1024];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* lr = logits + (size_t)b * V;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < V; i += blockDim.x) { if (lr[i] > bv) { bv = lr[i]; bi = i; } }
    s_val[tid] = bv; s_idx[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) { if (s_val[tid+s] > s_val[tid]) { s_val[tid] = s_val[tid+s]; s_idx[tid] = s_idx[tid+s]; } }
        __syncthreads();
    }
    if (tid == 0) out[b] = s_idx[0];
}

// Batched record: per-seq feedback + position advance + EOS freeze. grid=(1), block=(B).
// out_tokens[b*stride + (posdev[b]-basev[b]+1)] = tok; tok_buf[b]=tok; posdev[b]++ unless done.
__global__ void k_record_batch(const int* argmax_out, int* tok_buf, int* out_tokens,
                               int* posdev, const int* basev, int* donev, int stride,
                               int e0, int e1, int e2, int e3) {
    int b = threadIdx.x;
    if (donev[b]) return;
    int tok = argmax_out[b];
    out_tokens[(size_t)b*stride + (posdev[b] - basev[b] + 1)] = tok;
    tok_buf[b] = tok;
    posdev[b] = posdev[b] + 1;
    if (tok == e0 || tok == e1 || tok == e2 || tok == e3) donev[b] = 1;
}

// Seed a batch slot from a device-side prefill result: the first sampled token stays on the device,
// so handing a job to the batch never costs the host a round trip. grid=(1), block=(1).
__global__ void k_seed_slot(const int* argmax, int* btok, int* bpos, int* bbase, int* bdelta,
                            int* bdone, int* bout, int slot, int stride, int n_cache, int n_rope) {
    int t = argmax[0];
    btok[slot] = t;
    bpos[slot] = n_cache;
    bbase[slot] = n_cache;
    bdelta[slot] = n_cache - n_rope;
    bdone[slot] = 0;
    bout[(size_t)slot * stride] = t;
}

// Device-to-device copy of n u16 elements (used to move single-stream prefill KV into batch slots).
__global__ void k_copy(const u16* src, u16* dst, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Batched GEMV: out[b,N] = x[b,K] @ w[N,K]^T. warp-per-output-feature computes all b rows while
__global__ void k_gemv_batch(const u16* x, const u16* w, u16* out, int b, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const __half2* wr = (const __half2*)((const __half*)w + (size_t)warp * K);
    int K2 = K >> 1;
    float acc[B_MAX_N];   // batch rows; must stay >= B_MAX
    for (int r = 0; r < B_MAX_N; r++) acc[r] = 0.f;
    for (int k = lane; k < K2; k += 32) {
        float2 wf = __half22float2(wr[k]);
        for (int r = 0; r < b; r++) {
            const __half2* xr = (const __half2*)((const __half*)x + (size_t)r * K);
            float2 xf = __half22float2(xr[k]);
            acc[r] += xf.x * wf.x + xf.y * wf.y;
        }
    }
    for (int r = 0; r < b; r++)
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffff, acc[r], o);
    if (lane == 0)
        for (int r = 0; r < b; r++) ((__half*)out)[(size_t)r * N + warp] = __float2half(acc[r]);
}

// Flash-attention causal prefill: BM query rows per block share K/V tiles in shared memory, cutting
// the O(T^2) global K/V re-read traffic ~BMx vs one-row-per-block. grid=(NQ, ceil(T/BM)), block=512.
// warp w handles query row t=blockIdx.y*BM+w; lane owns output dims d=lane*4+j (j=0..3).
#define FA_BM 16
#define FA_BN 64
__global__ void k_attn_prefill_fa(const u16* q, const u16* kc, const u16* vc, u16* o,
                                  int T, int NQ, int NKV, int HD) {
    int hh = blockIdx.x;
    int kvh = hh / (NQ / NKV);
    int KD = NKV * HD;
    int t0 = blockIdx.y * FA_BM;
    int tid = threadIdx.x;
    int w = tid >> 5, lane = tid & 31;
    int t = t0 + w;
    float scale = rsqrtf((float)HD);
    __shared__ float Qs[FA_BM * 128];
    __shared__ float Ps[FA_BM * FA_BN];
    __shared__ __half Ks[FA_BN * 128];
    __shared__ __half Vs[FA_BN * 128];

    // load this block's query rows (head hh) into Qs
    for (int idx = tid; idx < FA_BM * HD; idx += blockDim.x) {
        int row = idx / HD, d = idx - row * HD;
        int tt = t0 + row;
        Qs[idx] = (tt < T) ? __half2float(((const __half*)q)[(size_t)tt * (NQ*HD) + hh*HD + d]) : 0.f;
    }
    __syncthreads();

    float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    int tmax = min(t0 + FA_BM, T) - 1;   // largest valid query row in this block
    for (int bn0 = 0; bn0 <= tmax; bn0 += FA_BN) {
        // cooperatively load K/V tile [bn0, bn0+FA_BN). Ks is TRANSPOSED to [HD][FA_BN] so that
        // lane-per-key scoring reads Ks[d*FA_BN+lane] with consecutive lanes -> no bank conflict.
        for (int idx = tid; idx < FA_BN * HD; idx += blockDim.x) {
            int sl = idx / HD, d = idx - sl * HD;
            int s = bn0 + sl;
            Ks[d * FA_BN + sl] = (s < T) ? ((const __half*)kc)[(size_t)s * KD + kvh*HD + d] : __float2half(0.f);
            Vs[idx] = (s < T) ? ((const __half*)vc)[(size_t)s * KD + kvh*HD + d] : __float2half(0.f);
        }
        __syncthreads();
        if (t < T) {
            // score this lane's two keys (s_local = lane, lane+32)
            float sv[2]; int sl[2]; sl[0] = lane; sl[1] = lane + 32;
            for (int kk = 0; kk < 2; kk++) {
                int s = bn0 + sl[kk];
                if (s <= t && s < T) {
                    float dot = 0.f;
                    const float* qrow = Qs + w * HD;
                    for (int d = 0; d < HD; d++) dot += qrow[d] * __half2float(Ks[d * FA_BN + sl[kk]]);
                    sv[kk] = dot * scale;
                } else sv[kk] = -1e30f;
            }
            float tm = fmaxf(sv[0], sv[1]);
            for (int off = 16; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, off));
            float new_m = fmaxf(m, tm);
            float corr = __expf(m - new_m);
            m = new_m;
            float p0 = __expf(sv[0] - m), p1 = __expf(sv[1] - m);
            Ps[w * FA_BN + lane] = p0;
            Ps[w * FA_BN + lane + 32] = p1;
            l = l * corr + p0 + p1;
            for (int j = 0; j < 4; j++) acc[j] *= corr;
            __syncwarp();
            // acc[j] += sum_s Ps[s] * Vs[s][d=lane*4+j]
            for (int j = 0; j < 4; j++) {
                int d = lane * 4 + j;
                float a = acc[j];
                for (int s = 0; s < FA_BN; s++) a += Ps[w * FA_BN + s] * __half2float(Vs[s * HD + d]);
                acc[j] = a;
            }
        }
        __syncthreads();
    }
    if (t < T) {
        float ll = l;
        for (int off = 16; off > 0; off >>= 1) ll += __shfl_xor_sync(0xffffffff, ll, off);
        float inv = (ll > 0.f) ? (1.0f / ll) : 0.f;
        for (int j = 0; j < 4; j++) {
            int d = lane * 4 + j;
            ((__half*)o)[(size_t)t * (NQ*HD) + hh*HD + d] = __float2half(acc[j] * inv);
        }
    }
}

// ───────── CogViT / GLM-4V vision encoder (native) ─────────

// Patch embedding: for each 14x14x3 window produce hidden outputs; the two GGUF conv kernels are
// pre-summed host-side into w[588,1024] (k-index kx + 14*ky + 196*c, transposed to oc-fastest).
// inp is ggml's CHW planes [c*W*H + y*W + x]. Output token order is glm4v's 2x2 shuffle:
// t = dx + 2*dy + 4*mx + 2*npx*my  (verified against clip node-by-node).
__global__ void k_patch_embed(const float* inp, const u16* w, const u16* bias, u16* out,
                              int W, int H, int npx, int hidden) {
    int p = blockIdx.x;
    int px = p % npx, py = p / npx;

    __shared__ float xs[588];
    for (int i = threadIdx.x; i < 588; i += blockDim.x) {
        int kx = i % 14, ky = (i / 14) % 14, c = i / 196;
        int xx = px * 14 + kx, yy = py * 14 + ky;
        if (xx >= W) xx = W - 1; if (yy >= H) yy = H - 1; if (xx < 0) xx = 0; if (yy < 0) yy = 0;
        xs[i] = inp[(size_t)c * W * H + (size_t)yy * W + (size_t)xx];
    }
    __syncthreads();
    int dx = px & 1, dy = py & 1;
    int t = dx + 2 * dy + 4 * (px >> 1) + 2 * npx * (py >> 1);
    for (int oc = threadIdx.x; oc < hidden; oc += blockDim.x) {
        float a = 0.f;
        for (int i = 0; i < 588; i++) a += xs[i] * __half2float(((const __half*)w)[(size_t)i * hidden + oc]);
        ((__half*)out)[(size_t)t * hidden + oc] = __float2half(a + __half2float(((const __half*)bias)[oc]));
    }
}

// Per-head RMS norm (over hd) + 2D vision RoPE, fused for q and k.
// qkv: [n_tok, 3*nh*hd] (q||k||v per row); q,k out: [n_tok, nh*hd].
// Pair (lane, lane+hd/2); frequency section: lane < hd/4 uses pos_h, else pos_w (j = lane % hd/4).
__global__ void k_vit_qknorm_rope(const u16* qkv, const u16* qn, const u16* kn,
                                  const float* inv_freq, const int* pos_h, const int* pos_w,
                                  u16* q, u16* k, int n_tok, int nh, int hd, float eps) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5, half = hd >> 1, qtr = hd >> 2;
    size_t rowq = (size_t)t * (3 * nh * hd) + (size_t)wid * hd;
    for (int hh = wid; hh < nh; hh += nw) {
        #pragma unroll 1
        for (int which = 0; which < 2; which++) {
            const __half* src = (const __half*)(qkv + (which ? (size_t)nh * hd : 0) + (size_t)t * (3 * nh * hd) + (size_t)hh * hd);
            __half* dst = (__half*)((which ? k : q) + (size_t)t * (nh * hd) + (size_t)hh * hd);
            const __half* nwt = which ? (const __half*)kn : (const __half*)qn;
            float a = __half2float(src[lane]);
            float b = __half2float(src[lane + half]);
            float ss = a * a + b * b;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float inv = rsqrtf(ss / (float)hd + eps);
            a *= inv * __half2float(nwt[lane]);
            b *= inv * __half2float(nwt[lane + half]);
            float ang = (float)(lane < qtr ? pos_h[t] : pos_w[t]) * inv_freq[lane % qtr];
            float cs = cosf(ang), sn = sinf(ang);
            dst[lane] = __float2half(a * cs - b * sn);
            dst[lane + half] = __float2half(a * sn + b * cs);
        }
    }
    (void)rowq;
}

// Full (unmasked) ViT attention: one warp per (query, head). Online softmax, hd must be 64.
__global__ void k_vit_attn(const u16* q, const u16* k, const u16* v, u16* out,
                           int n_tok, int nh, int hd, float scale, int vrow) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gw = blockIdx.x * (blockDim.x >> 5) + wid;
    extern __shared__ float sh[];
    if (gw >= n_tok * nh) return;
    int t = gw / nh, hh = gw % nh;
    float* qc = sh + (size_t)wid * hd;
    const __half* qp = (const __half*)(q + (size_t)t * nh * hd + (size_t)hh * hd);
    for (int d = lane; d < hd; d += 32) qc[d] = __half2float(qp[d]);
    __syncwarp();
    float o[2] = {0.f, 0.f};
    float m = -1e30f, sum = 0.f;
    int d0 = lane * 2;
    for (int s = 0; s < n_tok; s++) {
        const __half* kp = (const __half*)(k + (size_t)s * nh * hd + (size_t)hh * hd);
        float sc = qc[d0] * __half2float(kp[d0]) + qc[d0 + 1] * __half2float(kp[d0 + 1]);
        #pragma unroll
        for (int r = 16; r > 0; r >>= 1) sc += __shfl_xor_sync(0xffffffff, sc, r);
        sc *= scale;
        float nm = fmaxf(m, sc);
        float decay = __expf(m - nm);
        float pr = __expf(sc - nm);
        sum = sum * decay + pr;
        const __half* vp = (const __half*)(v + (size_t)s * vrow + (size_t)hh * hd);
        o[0] = o[0] * decay + pr * __half2float(vp[d0]);
        o[1] = o[1] * decay + pr * __half2float(vp[d0 + 1]);
        m = nm;
    }
    float inv = 1.0f / sum;
    __half* op = (__half*)(out + (size_t)t * nh * hd + (size_t)hh * hd);
    op[d0] = __float2half(o[0] * inv);
    op[d0 + 1] = __float2half(o[1] * inv);
}

// out[t,:] = x[t,:]/rsqrt(var+eps)*w + b   (mean-subtracting LayerNorm, block per row)
__global__ void k_layernorm(const u16* x, const u16* w, const u16* b, u16* out, int n, float eps) {
    int row = blockIdx.x;
    const __half* xr = (const __half*)(x + (size_t)row * n);
    float s = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float r = __half2float(xr[i]); s += r; ss += r * r; }
    __shared__ float sh[2][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) { s += __shfl_down_sync(0xffffffff, s, o); ss += __shfl_down_sync(0xffffffff, ss, o); }
    if (lane == 0) { sh[0][warp] = s; sh[1][warp] = ss; }
    __syncthreads();
    int nwp = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float a = (lane < nwp) ? sh[0][lane] : 0.f, c = (lane < nwp) ? sh[1][lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) { a += __shfl_down_sync(0xffffffff, a, o); c += __shfl_down_sync(0xffffffff, c, o); }
        if (lane == 0) { sh[0][0] = a; sh[1][0] = c; }
    }
    __syncthreads();
    float mean = sh[0][0] / (float)n;
    float var = sh[1][0] / (float)n - mean * mean;
    float inv = rsqrtf(var + eps);
    __half* orow = (__half*)(out + (size_t)row * n);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        orow[i] = __float2half((__half2float(xr[i]) - mean) * inv * __half2float(((__half*)w)[i]) + __half2float(((__half*)b)[i]));
}

// x[t,i] += bias[i]  (fused into the GEMM output for the vision projections)
__global__ void k_addbias(u16* x, const u16* bias, int T, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * N;
    if (i >= n) return;
    int c = i % N;
    ((__half*)x)[i] = __float2half(__half2float(((const __half*)x)[i]) + __half2float(((const __half*)bias)[c]));
}

__global__ void k_gelu_erf(u16* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(((const __half*)x)[i]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    ((__half*)x)[i] = __float2half(g);

}

// Tiled ViT attention: one block per (query-tile of 8, head); 8 warps = 8 queries sharing a
// 32-key tile. Each lane scores ONE key with a full 64-dim dot (no per-key warp reduce), so the
// online-softmax reductions happen once per 32-key tile instead of once per key.
// hd must be 64. Inactive warps are masked with `if`, never with `continue`, so all threads in the
// block keep hitting the same __syncthreads().
__global__ void k_vit_attn_tiled(const u16* q, const u16* k, const u16* v, u16* out,
                                 int n_tok, int nh, int hd, float scale, int vrow) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + wid;
    int hh = blockIdx.y;
    int d0 = lane * 2;
    __shared__ float qs[8][64];
    __shared__ __half kt[32][64];
    __shared__ __half vt[32][64];
    __shared__ float ps[8][32];
    int active = (t < n_tok) ? 1 : 0;
    if (active) {
        const __half* qp = (const __half*)(q + (size_t)t * nh * hd + (size_t)hh * hd);
        for (int d = lane; d < 64; d += 32) qs[wid][d] = __half2float(qp[d]);
    }
    float o[2] = {0.f, 0.f};
    float m = -1e30f, sum = 0.f;
    for (int kb = 0; kb < n_tok; kb += 32) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * 64; i += blockDim.x) {
            int kk = i >> 6, d = i & 63;
            int ks = kb + kk;
            if (ks < n_tok) {
                kt[kk][d] = ((const __half*)(k + (size_t)ks * nh * hd + (size_t)hh * hd))[d];
                vt[kk][d] = ((const __half*)(v + (size_t)ks * vrow + (size_t)hh * hd))[d];
            } else {
                kt[kk][d] = __float2half(0.f);
                vt[kk][d] = __float2half(0.f);
            }
        }
        __syncthreads();
        if (active) {
            int has = (kb + lane < n_tok) ? 1 : 0;
            float s = -1e30f;
            if (has) {
                float acc = 0.f;
                for (int d = 0; d < 64; d++) acc += qs[wid][d] * __half2float(kt[lane][d]);
                s = acc * scale;
            }
            float tmax = s;
            for (int r = 16; r > 0; r >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, r));
            float nm = fmaxf(m, tmax);
            float decay = __expf(m - nm);
            float pe = (has && s > -1e29f) ? __expf(s - nm) : 0.f;
            ps[wid][lane] = pe;
            float tsum = pe;
            for (int r = 16; r > 0; r >>= 1) tsum += __shfl_xor_sync(0xffffffff, tsum, r);
            sum = sum * decay + tsum;
            o[0] *= decay; o[1] *= decay;
            float a0 = 0.f, a1 = 0.f;
            for (int kk = 0; kk < 32; kk++) {
                float p = ps[wid][kk];
                a0 += p * __half2float(vt[kk][d0]);
                a1 += p * __half2float(vt[kk][d0 + 1]);
            }
            o[0] += a0; o[1] += a1;
            m = nm;
        }
    }
    if (active) {
        float inv = 1.0f / sum;
        __half* op = (__half*)(out + (size_t)t * nh * hd + (size_t)hh * hd);
        op[d0] = __float2half(o[0] * inv);
        op[d0 + 1] = __float2half(o[1] * inv);
    }
}
// In-place row softmax over `cols` elements per row (f16 storage, f32 math), one block per row.
__global__ void k_softmax_rows(u16* s, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __half* row = (__half*)(s + (size_t)r * cols);
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) mx = fmaxf(mx, __half2float(row[i]));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? sh[lane] : -1e30f;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    mx = sh[0];
    float sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float e = __expf(__half2float(row[i]) - mx);
        row[i] = __float2half(e);
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if (lane == 0) sh[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? sh[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    float inv = 1.0f / sh[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        row[i] = __float2half(__half2float(row[i]) * inv);
}
// ── Q8_0 x Q8_0 dp4a GEMV ───────────────────────────────────────────────────────────────────────
// The dequantize-to-f32 GEMV above spends 2 FLOPs and one int->float convert per weight. Both
// operands are already 8-bit, so the dot product can run on the tensor-free integer pipe instead:
// __dp4a does four int8 MACs per instruction and accumulates in int32 (exact), and the block scale
// is folded in once per 32 weights instead of once per weight. The activation side is re-quantized
// to Q8_0 with the same 32-element block grid the weights use, so one scale pair covers one dot.
__global__ void k_q8_act(const u16* __restrict__ x, signed char* __restrict__ q,
                         float* __restrict__ s, int K) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (b >= (K >> 5)) return;
    int e = (b << 5) + lane;
    float v = __half2float(((const __half*)x)[e]);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float inv = a > 0.f ? 127.f / a : 0.f;
    int iv = __float2int_rn(v * inv);
    iv = max(-127, min(127, iv));
    q[e] = (signed char)iv;
    if (lane == 0) s[b] = a / 127.f;
}

// One warp per R output rows, one lane per 32-weight block. A block is two int4 loads of weights
// (32 B) against the matching 32 activation bytes, 8 dp4a, then one fma with da*dw.
#define Q8_DP4A(NAME, R, OUT_T, F32OUT)                                                     \
__global__ void __launch_bounds__(256) NAME(const signed char* __restrict__ XQ,             \
        const float* __restrict__ XS, const signed char* __restrict__ V,                     \
        const u16* __restrict__ S, OUT_T* __restrict__ C, int N, int K) {                    \
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                                 \
    int lane = threadIdx.x & 31;                                                             \
    const int n0 = warp * (R);                                                               \
    if (n0 >= N) return;                                                                     \
    const int nb = K >> 5;                                                                   \
    const signed char* vw = V + (size_t)n0 * K;                                              \
    const __half* sw = (const __half*)S + (size_t)n0 * nb;                                   \
    float acc[R];                                                                            \
    _Pragma("unroll") for (int r = 0; r < R; ++r) acc[r] = 0.f;                              \
    for (int b = lane; b < nb; b += 32) {                                                    \
        const int e = b << 5;                                                                \
        const int4 a0 = *reinterpret_cast<const int4*>(XQ + e);                              \
        const int4 a1 = *reinterpret_cast<const int4*>(XQ + e + 16);                         \
        const float da = XS[b];                                                              \
        _Pragma("unroll") for (int r = 0; r < R; ++r) {                                      \
            if (n0 + r < N) {                                                                \
                const signed char* wp = vw + (size_t)r * K + e;                              \
                const int4 w0 = *reinterpret_cast<const int4*>(wp);                          \
                const int4 w1 = *reinterpret_cast<const int4*>(wp + 16);                     \
                int s32 = __dp4a(w0.x, a0.x, 0);                                             \
                s32 = __dp4a(w0.y, a0.y, s32);                                               \
                s32 = __dp4a(w0.z, a0.z, s32);                                               \
                s32 = __dp4a(w0.w, a0.w, s32);                                               \
                s32 = __dp4a(w1.x, a1.x, s32);                                               \
                s32 = __dp4a(w1.y, a1.y, s32);                                               \
                s32 = __dp4a(w1.z, a1.z, s32);                                               \
                s32 = __dp4a(w1.w, a1.w, s32);                                               \
                acc[r] = fmaf((float)s32, da * __half2float(sw[(size_t)r * nb + b]), acc[r]); \
            }                                                                                \
        }                                                                                    \
    }                                                                                        \
    _Pragma("unroll") for (int r = 0; r < R; ++r) {                                          \
        if (n0 + r < N) {                                                                    \
            float v = acc[r];                                                                \
            _Pragma("unroll") for (int o = 16; o > 0; o >>= 1)                                \
                v += __shfl_down_sync(0xffffffffu, v, o);                                     \
            if (lane == 0) {                                                                  \
                if (F32OUT) C[n0 + r] = v;                                                    \
                else ((__half*)C)[n0 + r] = __float2half_rn(v);                               \
            }                                                                                 \
        }                                                                                     \
    }                                                                                         \
}
Q8_DP4A(k_q8d1, 1, u16, 0)
Q8_DP4A(k_q8d2, 2, u16, 0)
Q8_DP4A(k_q8df1, 1, float, 1)

}
"#;

pub const KERNEL_NAMES: &[&str] = &[
    "k_embed", "k_asm_prefill", "k_deq_q8", "k_q8w", "k_zero", "k_amax", "k_q8a", "k_rmsnorm", "k_gemm", "k_q8_g1", "k_q8f_g1", "k_add_rms2", "k_q8_g1_silu", "k_attn_dec_warp",
    "k_q8r1", "k_q8r2", "k_q8r4", "k_q8r8", "k_q8fr1", "k_q8fr2", "k_q8fr4", "k_rope", "k_attn", "k_attn_decode", "k_add", "k_swiglu", "k_logits", "k_argmax",
    "k_rope_dev", "k_scatter_kv", "k_rope_scatter_dev", "k_attn_dec_dev", "k_record", "k_rope_mrope",
    "k_gather", "k_concat2", "k_gqa_expand", "k_concat_batch", "k_attn_split", "k_attn_combine", "k_gemm_tiled",
    "k_attn_prefill",
    "k_rope_dev_off",
    "k_attn_split_dev", "k_attn_dec_warp", "k_attn_warp_batch", "k_vit_fa", "k_vit_fa2",
    "k_rope_batch", "k_scatter_batch", "k_attn_split_batch", "k_attn_combine_batch",
    "k_logits_batch", "k_argmax_batch", "k_record_batch",
    "k_copy",
    "k_seed_slot",
    "k_gemv_batch",
    "k_attn_prefill_fa", "k_dec_pfa2",
    "k_rms_add_res",
    "k_q8_act", "k_q8d1", "k_q8d2", "k_q8df1", "k_q8p1", "k_q8pf1", "k_q8pn1", "k_q8pnf1", "k_q8sk1", "k_reduce_sk",
    "k_patch_embed", "k_vit_qknorm_rope", "k_vit_attn", "k_vit_attn_tiled", "k_softmax_rows", "k_layernorm", "k_addbias", "k_gelu_erf",
];
