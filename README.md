# GLM OCR Rust

Rust inference for GLM-OCR, powered by [llama.cpp](https://github.com/ggml-org/llama.cpp) GGUF, [aha](https://github.com/jhqxxx/aha), ONNX Runtime, and Candle backends with full CUDA optimization, plus `rust-cuda` — a from-scratch Rust/CUDA engine (CogViT + glm4 decoder on NVRTC kernels and cuBLAS, no llama.cpp at runtime).

## Quick Start

```bash
# Clone with submodule
git clone --recurse-submodules https://github.com/caojiachen1/glmocr_rs.git
cd glmocr_rs

# Place GGUF models in GLM-OCR-GGUF/ (GLM-OCR-Q8_0.gguf + mmproj-GLM-OCR-Q8_0.gguf)
# Or safetensors weights in GLM-OCR/ (model.safetensors, tokenizer.json, config.json)
# Place a test image as test.png

# Run (default: gguf backend, GPU)
cargo run --release

# CPU mode
cargo run --release -- --cpu

# Other backends
cargo run --release -- --backend rust-cuda
cargo run --release -- --backend aha
cargo run --release -- --backend onnx
cargo run --release -- --backend native

# Compare backends (latency, tokens/s and output agreement)
cargo run --release --bin bench -- --model GLM-OCR-GGUF --images examples --runs 3
```

## CLI

```
glmocr_rs [--backend <gguf|rust-cuda|aha|onnx|native>] [--model <path>] [--image <path>]
          [--cpu] [--timing] [--onnx-quantized]
          [--gguf-llama-dll <path>] [--gguf-mtmd-dll <path>]
          [--verbose|--no-verbose]
```

| Flag | Default | Description |
|------|---------|-------------|
| `-b, --backend` | `gguf` | Inference backend |
| `-m, --model` | auto | Model root path |
| `-i, --image` | `test.png` | Input image |
| `--cpu` | off | Force CPU-only inference |
| `--timing` | off | Output `ELAPSED=... TOKENS=...` |
| `--onnx-quantized` | off | Use quantized ONNX model files |
| `--gguf-llama-dll` | auto | Path to `llama.dll` for GGUF backend |
| `--gguf-mtmd-dll` | auto | Path to `mtmd.dll` for GGUF backend |
| `-v, --verbose` | on | Progress and timing logs |

## Environment Variables

### GGUF Backend

| Variable | Description |
|----------|-------------|
| `GGUF_LLAMA_DLL` | Path to `llama.dll` (overridden by `--gguf-llama-dll`) |
| `GGUF_MTMD_DLL` | Path to `mtmd.dll` (overridden by `--gguf-mtmd-dll`) |
| `GGUF_LLAMA_SRC` | Custom path to llama.cpp source directory (build time) |
| `GGUF_SKIP_BUILD` | Set to `1` to skip building llama.cpp from source |
| `GGUF_PREBUILT_DLL_DIR` | Directory containing prebuilt `llama.dll` and `mtmd.dll` (build time) |

### Rust-native CUDA backend (`rust-cuda`)

The engine lives in `src/engine` (GGUF reader + Q8_0 dequant, CogViT, glm4v projector, glm4 M-RoPE
decoder). Kernels are compiled at runtime by
NVRTC, all projections run through cuBLAS on f16 weights, and the decode step is captured once and
replayed as a CUDA graph. It is GPU-only, so `--cpu` is rejected for this backend, and llama.cpp is
not used at runtime.

| Variable | Description |
|----------|-------------|
| `CUDA_PATH` | CUDA toolkit root; its `include` directory is passed to NVRTC (default: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2`) |
| `OCR_MAX_NEW_TOKENS` | Generation cap, shared with the GGUF backend (default: `2048`) |
| `VIS_RESIZE` | Vision resampling kernel; default matches mtmd bilinear, `bicubic`/`center` for experiments |
| `VIS_ATT` | Set to `naive` to use the scalar ViT attention kernel instead of the cuBLAS tensor-core path |
| `BATCH_BLAS` | Set to `0` to keep batched decode on the handwritten GEMV kernels |
| `BATCH_PROJ` | `blas` (default) / `lt` to route the batched projections through cuBLASLt heuristics (measured identical: 2.69 ms/step either way) |
| `VIS_LT` | cuBLASLt with a fused bias epilogue in the ViT (default on; `0` restores cuBLAS + `k_addbias`) |
| `VIS_FA` | ViT attention: `2` (default) = `k_vit_fa2` tensor-core flash attention, `1` = the first version (64 queries/block, 4 warps), `0` = the cuBLAS score->softmax->PV chain |
| `VIS_SKIP` | Diagnostic bitmask dropping stages from the ViT encode (1 attention, 2 FFN, 4 QKV+O, 8 QK-norm/RoPE, and inside the cuBLAS path 16 scores / 32 softmax / 64 PV) |
| `VGRAPHS` | Encode graphs kept per patch grid (default `256`; the old 16 made a batch of differently-sized images re-capture) |
| `PREF_MMA` | Tensor-core causal flash attention for the prompt prefill (default `1`); `0` restores the SIMT kernel, which is 6x slower on a 4k-token prompt but bit-identical to the pre-2026-10-17 outputs on the single-stream path too |
| `ACC16` | f16 GEMMs accumulate in f16 (default `0`): 1.6-1.9x the tensor rate, ~15% of the batch wall, recognition vs llama.cpp unchanged; `1` costs byte-exact batch-vs-sequential agreement (~2 of 64 strips) |
| `VFP8` | Set to `1` to run the ViT projections on e4m3 operands with per-tensor scales. Built and measured: -11% encode for a real quality cost, so it stays off (see the mmprobe paragraph under the batch table) |
| `OCR_VQ` | ViT passes allowed to be in flight on the vision stream (default `4`; 1/2/8/16 measure 1282/1263/1268/1274 ms against 1254 on the 64 strips) |
| `OCR_STAGE` | Page-locked pixel staging slots (default `2`; 4 and 8 measure the same, the ring is flow control not a bottleneck) |
| `OCR_SLOTS` | Batched KV budget in (sequence x slot) units, 64 KB each (default `98304` = ~6 GB) |
| `ATTW` | Set to `0` to fall back to the block-wide attention split (2 barriers per KV position) |
| `ATT_SUB` | KV positions per attention warp (default `32`; 8/16/64 measured worse) |
| `FUSE` | Set to `1` for the add+norm and SwiGLU-into-down-GEMV fusions (measured 0.9% slower) |
| `Q8R` | Output rows per warp in the single-token GEMV (default `1`; 2/4/8 measured slower) |
| `OCR_SKIP` | Diagnostic bitmask dropping node groups from the decode step (1 attn, 2 FFN, 4 QKV/O, 8 norms) |
| `OCR_GEMV_PROBE` | Replay the up projection `N` times after loading and print the achieved GB/s |
| `OCR_BMAX` | Sequences decoded in lockstep, 1..64 (default `32`; buffers are reserved for 64) |
| `OCR_CHUNK` | Decode steps between two EOS polls in the scheduler (default `8`) |
| `OCR_GROUP_K` / `OCR_GROUP_CAP` | Jobs per scheduler call, as a multiple of `OCR_BMAX` or an absolute count (default `2` / `b*2`) |
| `OCR_TIMING` | Print the per-stage breakdown of a batched run (graph steps, prefills, pump, harvest) |

`VDBG`/`VDUMP` additionally dump intermediate vision tensors to `oracle_data/per/` (debug only).

### General

| Variable | Description |
|----------|-------------|
| `OCR_BACKEND` | Backend name (`gguf`, `rust-cuda`, `aha`, `onnx`, `native`) |
| `OCR_MODEL_ROOT` | Model directory path |
| `OCR_IMAGE` | Input image path |
| `OCR_VERBOSE` | `1` (default) / `0` for progress logging |
| `OCR_CPU` | `1` for CPU-only inference |
| `OCR_MIN_PIXELS` | Minimum pixel count (default: `12544`) |
| `OCR_MAX_PIXELS` | Maximum pixel count (default: `1048576`) |
| `OCR_MAX_NEW_TOKENS` | Max tokens to generate (default: `2048`) |
| `OCR_STREAM_DECODE` | `1` (default) / `0` for streaming output |

### Using Custom GGML Libraries

```bash
# Use custom DLLs at runtime
GGUF_LLAMA_DLL=/path/to/custom/llama.dll \
GGUF_MTMD_DLL=/path/to/custom/mtmd.dll \
cargo run --release

# Or via CLI flags
cargo run --release -- --gguf-llama-dll /path/to/custom/llama.dll --gguf-mtmd-dll /path/to/custom/mtmd.dll

# Skip building from source, use prebuilt DLLs
GGUF_SKIP_BUILD=1 \
GGUF_PREBUILT_DLL_DIR=/path/to/prebuilt/dlls \
cargo build --release

# Use custom llama.cpp source location
GGUF_LLAMA_SRC=/path/to/custom/llama.cpp \
cargo build --release
```

## Crate API

```toml
[dependencies]
glmocr_rs = { git = "https://github.com/caojiachen1/glmocr_rs" }
```

### One-Shot Inference

```rust
use glmocr_rs::{recognize, OcrConfig, BackendType};

// Simple — uses gguf GPU backend by default
let result = recognize(&OcrConfig {
    image_path: "scan.png".into(),
    ..Default::default()
})?;
println!("{}", result.text);

// Custom backend
let result = recognize(&OcrConfig {
    model_root: "GLM-OCR".into(),
    image_path: "scan.png".into(),
    backend: BackendType::Aha,
    cpu: false,
    ..Default::default()
})?;
```

### Persistent Model (GGUF)

The GGUF backend keeps the model loaded across calls — ideal for multi-image batches
or server scenarios where you want to avoid reloading the model file each time.

```rust
use std::path::Path;
use std::sync::Arc;
use glmocr_rs::backend::gguf_backend::GgufBackend;
use glmocr_rs::backend::llama_cpp_loader::{LlamaCppLib, GgufLibConfig};

// Load llama.cpp DLLs (once per process)
let lib = Arc::new(LlamaCppLib::load(&GgufLibConfig::default())?);

// Create backend — model is NOT loaded yet
let mut backend = GgufBackend::new(Arc::clone(&lib), false);

// First call — loads model (one-time cost)
let r1 = backend.infer(
    Path::new("GLM-OCR-GGUF"),
    Path::new("scan1.png"),
    12544, 1_048_576,
)?;

// Second call — model reused, only KV cache cleared
let r2 = backend.infer(
    Path::new("GLM-OCR-GGUF"),
    Path::new("scan2.png"),
    12544, 1_048_576,
)?;

// Explicitly unload when done (optional — Drop handles it)
backend.unload();
```

### Custom Library Paths (via API)

```rust
use glmocr_rs::backend::llama_cpp_loader::GgufLibConfig;

let config = GgufLibConfig {
    llama_dll: Some("/custom/path/llama.dll".into()),
    mtmd_dll: Some("/custom/path/mtmd.dll".into()),
};
let lib = Arc::new(LlamaCppLib::load(&config)?);
let mut backend = GgufBackend::new(lib, false);
```

### API Overview

| Export | Description |
|--------|-------------|
| `recognize(config)` | One-shot OCR inference |
| `create_backend(config)` | Create backend instance for reuse |
| `OcrConfig` | Configuration struct (`Default` available) |
| `BackendType` | `Gguf` / `Aha` / `Onnx` / `Native` |
| `OcrBackend` | Trait for custom backends |
| `InferResult` | `{ text, token_count }` |
| `GgufLibConfig` | GGUF library path config (`llama_dll`, `mtmd_dll`) |
| `LlamaCppLib` | Dynamically-loaded llama.cpp function pointers |
| `GgufBackend` | GGUF backend with persistent model (`is_loaded()`, `unload()`) |

## Model Setup

| Backend | Directory | Files |
|---------|-----------|-------|
| gguf (default) | `GLM-OCR-GGUF/` | `GLM-OCR-Q8_0.gguf`, `mmproj-GLM-OCR-Q8_0.gguf` |
| aha | `GLM-OCR/` | `model.safetensors`, `tokenizer.json`, `*.json` |
| onnx | `GLM-OCR-ONNX/` | `onnx/*.onnx`, `tokenizer.json` |
| native | `GLM-OCR/` | `model.safetensors`, `tokenizer.json`, `*.json` |
| rust-cuda | `GLM-OCR-GGUF/` | `GLM-OCR-Q8_0.gguf`, `mmproj-GLM-OCR-Q8_0.gguf` (same files as `gguf`) |

## Features

- **GGUF** — llama.cpp submodule, explicit runtime library loading via `libloading`, persistent model across calls, auto-build via cmake with `GGUF_SKIP_BUILD` / `GGUF_PREBUILT_DLL_DIR` overrides, Flash Attention, KV cache Q8_0, CUDA graph
- **rust-cuda** — from-scratch Rust engine in `src/engine`: GGUF + Q8_0 dequant, CogViT vision encoder, glm4v projector, glm4 M-RoPE decoder; NVRTC kernels compiled at runtime, cuBLAS f16 GEMMs, CUDA-graph decode, no llama.cpp at runtime
- **aha** — [aha](https://github.com/jhqxxx/aha) crate, OpenAI-compatible streaming API, auto device detection with CUDA priority
- **ONNX** — ONNX Runtime with CUDA execution provider
- **Native** — Candle (safetensors) pure Rust backend

## Benchmark

`src/bin/bench.rs` times every selected backend on a set of images (one warmup pass, then `--runs`
timed passes), and reports latency, tokens/s, output agreement with the first backend and the
speedup. Backend stage logs go to stderr, the table goes to stdout.

```bash
cargo build --release --no-default-features --features gguf,rust-cuda --bin bench
./target/release/bench --model GLM-OCR-GGUF --images examples --runs 3 --save-text bench_out
```

`--no-default-features` is needed today because linking Candle's flash-attention objects and the
ONNX Runtime import library into one binary trips an `LNK2038` CRT mismatch.

Run one backend per process when comparing: llama.cpp's CUDA context stays resident in the same
process and inflated the native backend's batch timings by ~1.8x before the runs were separated. The
numbers below are minima over 3 timed runs per image (after a warm-up pass), greedy decoding, RTX
5080 / CUDA 13.2.

Single image, whole `examples/source` pages, `OCR_MAX_NEW_TOKENS=2048`:

| image | gguf | rust-cuda | speedup | output |
|-------|-----:|----------:|--------:|--------|
| code | 953 ms | 702 ms | 1.36x | identical |
| handwritten | 1271 ms | 880 ms | 1.44x | identical |
| page | 1374 ms | 1046 ms | 1.31x | differs at char 53 |
| paper | 4140 ms | 3518 ms | 1.18x | differs at char 713 |
| seal | 96 ms | 74 ms | 1.30x | identical |
| table | 658 ms | 532 ms | 1.24x | identical |
| **total** | **8491 ms** | **6753 ms** | **1.26x** | 4 of 6 identical |

Both columns were measured back-to-back in one window on 2026-10-18, one process per backend. The
native engine is faster than llama.cpp on every image. It got there in four lossless steps: the
decode step stopped being barrier-bound (warp-unit flash-decode), the vision encoder stopped being
score-traffic-bound (tensor-core flash attention), the prefill stopped being launch-bound (captured
per prompt length) and its attention stopped being SIMT (`k_dec_pfa2`, below). The `output` column is
agreement with llama.cpp, which the native engine does not match on the two dense pages for reasons
that predate all of this work (fp16 accumulation order in the projector).

The attention kernel is worth a note because it was not the algorithm but the memory-level
parallelism: one warp per (q head, 32 KV positions) with the online max/sum/accumulator in registers
still only streamed the KV cache at 256 GB/s, because each position's K was loaded immediately
before its dot and its V immediately before the accumulator update, with nothing to overlap.
Loading four positions' K and V up front (one 8-byte load per lane each) took the single-image wall
clock from 7857 to 7385 ms - code 848 -> 708, page 1233 -> 1050 - and the batched step from 2.69 to
2.56 ms, with every output byte-identical, because the reduce and the softmax recurrence keep their
order. `ATT_SUB=32` remains the best positions-per-warp; 64 is 3.4% better on `paper` and 2.6% worse
on `code`, so it stays fixed rather than context-dependent.

The prompt prefill had two problems of its own, and both were invisible until the numbers were split
out per stage. The forward pass is ~350 dependent launches, and their *issue* cost measures 3.7 ms -
more than the GEMMs of a 400-token prompt - so `Engine::prefill_forward` captures it per prompt
length and replays it (the cache entry owns the position arrays the captured kernels read; the
embeddings stay staged outside the graph). And the attention inside a prefill was the SIMT
`k_attn_prefill_fa`, reducing scores lane-per-key through a float shared tile: on a 4047-token prompt
it burned ~300 ms - 3.5 TFLOPS - against ~70 ms for every GEMM in that prompt combined.
`k_dec_pfa2` is `k_vit_fa2` adapted to the decoder (head_dim 128, causal, GQA, 128 queries x 8 warps
per block, m16n8k16), and with the V tile left in its natural `[key][dim]` order - a transposed tile
would put the two tiles past the 48 KB static-shared limit, and the PV B fragment can be assembled
from two scalar loads that land on 16 distinct banks instead. That prefill now costs 58 ms, which is
`handwritten` 1185 -> 878 ms and `paper` 3789 -> 3490 ms. The six pages, the 64-strip batch output
and the 16-crop batch output all stayed byte-identical; on the single-stream path one of the 64
strips flips a late near-tie token (0.995 similarity), because a tensor-core reduction groups the
sum differently. `PREF_MMA=0` puts the SIMT kernel back if bit-exact single-stream output matters
more than the 9%.

Per-token decode, seq ~1.6k: llama.cpp 1.76 ms, this engine 1.51 ms (block-wide attention was 3.31).
`OCR_SKIP` (1 attention, 2 FFN, 4 QKV+O, 8 norms) leaves node groups out of the captured graph and
`OCR_GEMV_PROBE=N` replays the up projection N times on its own. With those the step decomposes
cleanly against the memory roofline: at a 4.6k context the attention is 0.47 ms against a 0.36 ms
floor (76% of the card's streaming rate), the FFN 0.45 ms against 0.40 ms (88%), QKV+O 0.22 against
0.19 (86%), and the remaining 0.45 ms is the latency-bound tail - 32 norm kernels, rope/scatter,
argmax, record. The Q8_0 GEMV alone streams 769 GB/s, so the groups add up instead of overlapping.

The vision encoder needed the same treatment, and `VIS_SKIP` (1 attention, 2 FFN, 4 QKV+O,
8 QK-norm/RoPE, and within the cuBLAS attention path 16 scores / 32 softmax / 64 PV) is what found
it. For a 16128-patch page, before the fused attention:

| part of one encode | ms |
|--------------------|---:|
| softmax over the 16 x n x n score tile | 556 |
| score GEMM (cuBLAS, batched over heads) | 292 |
| PV GEMM | 241 |
| QKV + O projections | 49 |
| QK head-norm + 2D RoPE | 25 |
| patch embed, FFN, norms, merger | 144 |
| **total** | **1221** |

Three quarters of the encoder was paging the score matrix through global memory: written by the
score GEMM, read+written by the softmax, read by PV, twice. `k_vit_fa2` is a flash attention on the
tensor cores (one block = 128 queries x 8 warps, mma.m16n8k16, online max/sum in registers, the score
tile never leaves the warp), so the whole chain costs 259 ms instead of 1089 ms and the encode drops
1226 -> 403 ms. Two things that had to be right: the 64x64 K/V tile is staged as `float4` chunks
(the first version staged it with scalar 2-byte loads whose addresses walked the row stride, ~16x
its own bytes of sector traffic, and ran at 1.4 TFLOPS), and V is staged transposed because the PV
mma wants keys contiguous in its B operand — with the columns rotated by `8*((dim>>3)&7)` so a
transposed row lands on 16 distinct banks instead of one. With f32 accumulation (`ACC16=0`) its output
is byte-identical to the cuBLAS chain on all six pages, on the 64 strips and on the 16 crops.

(A repeat of the whole table in a different window gave 9076 ms vs 13575 ms = 0.67x, and after the
decode-node fusions 8585 ms vs 12778 ms = 0.67x; those were earlier builds. Absolute times follow the
GPU clocks, which drift up to ~9% between windows, so only same-window ratios are meaningful.)

So for a single image the native engine is still behind llama.cpp, at ~430 tok/s vs ~570 tok/s of
decode throughput. Its decode GEMVs read the Q8_0 blocks straight off the GPU (dequantized inside the
kernel, ~0.62 GB per token instead of the 1.2 GB f16 stream), which moved this from 0.60x to 0.65x and
then to 0.71x once each lane owns 16 quantized weights per step instead of one (`k_q8_g*`: a warp load
moves 512 B and the dequantize is paid once per weight); prefill and the batched step still run f16
cuBLAS. `handwritten` at 0.55x is the outlier and points at the real remaining limit: its long context
costs my attention kernels far more than llama.cpp's flash-decode (10 ms/token vs 5.6 ms).

Concurrent batch decoding is reachable through `OcrBackend::infer_batch` (the default implementation
loops; only `rust-cuda` decodes several images at once): every sequence owns a KV slot range and one
CUDA-graph step advances all of them, so a single pass over the weights serves the whole batch. When
there are more images than slots (`B_MAX = 32`), a finished slot is immediately refilled with the
next queued image (`Engine::generate_batched_dynamic`), which removes the straggler stall that plain
lockstep batching suffers from — one 2048-token sequence no longer idles 31 other sequences.

Same 64 document strips (each source image cut into 16 rows), one `infer_batch` call, the default
2048-token cap:

| 64 strips, one call | 7.93 s | **1.26 s** | **6.3x** |
| images/s | 8.1 | 50.8 | 6.3x |
| tokens/s | 435 | 2735 | 6.3x |

Against the same build's own sequential loop (6.20 s for the 64 strips, 1.32x llama.cpp) it is 4.9x.
`OCR_TIMING=1` splits the 1.26 s into 64 encodes, 64 prefills and 192 graph steps, of which the steps
themselves are ~490 ms. The ViT does not appear as an exposed segment because its embeddings stay on
the device and the refill never waits for the host - the sum of the three kinds of work, minus the
seventh of it that now overlaps, is what the wall clock is made of.

The three segments sit at different ceilings:

- **The graph step is at the memory ceiling, not at 50% of it.** A step streams the f16-dequantized
  decoder weights *and* the KV cache: at `b=32` and the strips' ~400-token contexts that is close to
  2 GB per step, so 2.54 ms is ~90% of what the bus can do. There is no kernel work left here; only
  fewer bytes per token would move it, and every way of getting them (f16 accumulation, fp8, int8,
  a quantized KV cache) is forbidden by the no-accuracy-loss rule. `Q8R=2/4/8` (more output rows per
  warp in the single-token GEMV) measures 6888, 7471 and 26249 ms against 6756 at `Q8R=1`, so the
  GEMV issue pattern is already the right one.
- **The encoder is at the tensor ceiling for these grids.** Skipping whole segments of one 1220-patch
  strip encode (`VIS_SKIP`) attributes 7.3 ms of 13.3 to the SwiGLU FFN (101 TFLOPS) and 2.2 ms to
  QKV+O (111 TFLOPS) against mmprobe's 112-119 for the same shapes, 1.8 ms to attention and ~1.8 ms
  to patch embedding, merger, projector and norms.
- **The prefill and the harvest are now nearly free**, which is what this round of work bought:
  871 ms of the old 1411 ms wall was `prefill_slot`, and it is 166 ms now.

That last one turned out to be three host-side stalls pretending to be GPU limits, and each of them
had invalidated an earlier negative conclusion:

- **Every refill took the blocking path.** The lookahead only queues job `q_end`, but the scheduler
  pops refills from the *back* of the queue, so `Provide(pos)` nearly always missed the horizon and
  fell through to the host encode (`vision.encode` + a 2.9 MB download + `assemble_prefill` in RAM) -
  7.5 ms of host time per image, all 32 refills. The horizon now walks the job list in the direction
  the scheduler consumes it, and a job that is not pre-encoded is encoded on the device on the spot.
- **The pixel upload was pageable.** `cuMemcpyHtoDAsync` from pageable memory makes the driver bounce
  it and hold the caller: 4.3 ms per strip once the queue stopped falling through, 275 ms per batch.
  The upload now goes through a two-slot page-locked ring, which costs 0.1 ms per image
  (`OCR_STAGE=N` rotates more slots; 2, 4 and 8 measure the same wall, so the residual wait is the
  encoder queueing, not the staging).
- **Each prefill read its first token back to the host.** `prefill_slot` ended with
  `clone_dtoh(argmax)` plus a `stream.synchronize()`, so the queue could never run ahead of the
  encoder: the decode stream stopped at every job to wait for that job's whole ViT + prefill chain.
  `k_seed_slot` now writes the sampled token, the cache position and the rope delta into the batch
  slot on the device, the redundant sync is gone, and a refill costs the host 0.34 ms instead of
  7.5 ms. The cold capture also stopped launching the graph it had just recorded - the warm run's
  results are already in the buffers, and replaying the same body would only repeat the work.

With those gone, overlap is real but partial: **`OCR_VQ=4` is the new default** (1254 ms against 1282
at depth 1, 1263 at 2, 1268 at 8, 1274 at 16). The earlier note here claimed "two workloads that want
the same SMs at the same time do not add up on this GPU" on the strength of a 1548/1567/1609/1759 ms
sweep - that sweep was measuring the fall-through bug, since no depth could actually keep encodes in
flight. The wall is still 1254 ms against a budget of ~600 ms encoder + ~300 ms prefill + ~490 ms of
graph steps, so roughly a seventh of the encoder rides inside the decode window and the rest of the
SM contention is genuine.

Two more scheduling changes carry their weight at the default cap:

- **Batch width does not pay.** `OCR_BMAX=48` and `64` measured 1647 ms and 1572 ms against 1561 ms at
  b=32 before this round; `avg_active` stays at 19.3/32 (half the sequences are done while the longest
  one still runs) and a step costs nearly the same full or empty - b=1 is 1.98 ms, b=32 is 2.54 ms -
  because the step is one pass over the weights plus one pass over 32 KV windows, and the weights do
  not care how many rows they serve.

- **The KV window is sized exactly, not rounded up to a power of two.** The window per slot is what
  caps the batch width, so rounding a 2399-token need up to 4096 halved it: with the default
  2048-token cap the 64 strips split into 3 groups of 24/24/16 and measured 1765 ms. Sizing exactly
  (and never shrinking, so the second group does not pay for another 5 GB reallocation) gives one
  group of 32 and 1256 ms. `OCR_SLOTS` retunes the 96k-slot (~6 GB) KV budget for another card.
- **Batch output does not depend on the token cap or the queue depth.** Extra attention chunks past
  a sequence's length contribute exactly `+0.0` to the flash-decode combine, so the same 64 strips
  come out byte-identical at cap 192 and at cap 2048, and at every `OCR_VQ`.

`src/bin/mmprobe.rs` measures what this card can do for exactly these shapes: 124.7 TFLOPS at
8192^3 with f32 accumulation, 113-119 for the ViT projections, 94-98 for the prefill shapes. The
encoder runs its GEMMs at ~90 TFLOPS and its fused attention at ~98, so **no further kernel work
moves these segments** - only fewer bytes or fewer FLOPs per token. Two ways to get there were built
and measured:

- **f16 accumulation (`ACC16=1`, off by default).** mmprobe says 145-231 TFLOPS for the same operands
  accumulated in f16; measured on the previous build it took the batch from 1552 to 1318 ms (-15%)
  and a ViT encode from 403 to 361 ms.
  `tools/qcmp.py` measures the recognition cost as nil: against the llama.cpp texts the six pages
  score exactly what the f32 build scored (4 of 6 identical, mean similarity 0.9987 either way). What
  does change is scheduling determinism, because a f16 accumulator makes a result depend on the
  GEMM's tiling: ~2 of 64 batched strips and 1 of 16 crops come out a few characters different from
  their own sequential run. Left off, because the engine's contract is that nothing but the hardware
  changes a result.
- **fp8 weights and activations in the ViT (`VFP8=1`, off - measured, not worth it).** mmprobe
  promises 271-357 TFLOPS for e4m3 against 112-118 for f16 on the ViT shapes, but in situ an encode
  only falls 402 -> 356 ms: sm_120's cuBLASLt has no block-scaled fp8 mode at all (VEC128, OUTER_VEC,
  BLK128x128 and MXFP8 all come back with no algorithm), so each operand gets one scale for the whole
  tensor, and the amax+convert passes needed to produce those scales eat part of the gain. What is
  left costs real quality - 2 of 6 pages still identical to llama.cpp, mean similarity 0.9937 against
  0.9987 - for 4% of the batch wall clock.

Exactness contract, as of this build (defaults `ACC16=0`, `PREF_MMA=1`, `VFP8=0`, `OCR_VQ=4`): all six
pages and the 64-strip *sequential* output are byte-identical to the pre-2026-10-17 engine, and the
batch is now byte-identical to its own sequential run on all 64 strips and all 16 crops - the
63/64 and 15/16 of the last contract are gone. Two of its clauses are superseded: one sequential strip
(`s07_paper`) used to flip a late near-tie space token when it was batched, because the first prefill
of a prompt length kept the *graph replay*'s answer while every other path in the engine keeps the
eager one, and the two are not bit-identical. Keeping the warm run's result fixed that, and removed a
third of the cost of a cold capture; the residual difference between an eager and a replayed prefill is
still there for jobs whose length was already captured, and it has not been chased down.

The long-context shape is the honest limit of this design: the 16 quadrant crops (`cap 2048`, one
1024-token prefill each, b=16) need 568 steps and hold only 6.2 of 16 slots live, so a step costs
the same whether or not the batch is full — 2.59 s wall (16 of 16 identical to sequential), 2.30x
over sequential. A step's fixed cost is one pass over the decoder weights, so throughput scales with
how many *live* sequences share it, and workloads with few long jobs (or few jobs at all) are where
this engine loses. 797 ms of that wall is the ViT (each crop is a 4096-patch image) and 1722 ms is
the decode window.

Three things measured out on the decode side and are recorded as not-the-answer, in the order they
were tried: pairing two query heads per KV head inside the block-wide split changed the batched step by
0.4% at b=32 and nothing at 568 long-context steps (a step's KV footprint lives in L2); giving one warp
2, 4 or 8 output rows to put more weight loads in flight was 2%, 6% and 3x *worse* (fewer warps, and
the kernel already streams 769 GB/s alone); and the two node fusions — add+norm in one kernel, SwiGLU
folded into the down GEMV, i.e. 48 fewer nodes in the graph — came out 0.9% slower, so they stay behind
`FUSE=1`. What *did* work was removing the barriers: one warp per (q head, 32-position KV sub-chunk)
with the max/sum/output accumulator in registers cut attention from 1.04 ms to 0.41 ms per step, 17% off
single-image wall clock and 18% off the batched step. Batch width past 32 stays flat: `OCR_BMAX=64`
reaches 1.730 s against 1.715 s at b=32, and with the new attention kernel it no longer flips a token.

Two attempts to shrink the remaining vision share (0.77 s of the 1.72 s wall) measured out and were
reverted, so they are recorded here as not-the-answer:

* encoding images on a worker thread with its own CUDA stream, to overlap vision with decoding,
  ended up slower (2.68 s) and unstable when CUDA work was issued from a thread that did not create
  the context. The overlap is now done without a thread: `generate_batched_dynamic` takes a `pump`
  callback that `infer_batch` uses to issue the next group's ViT pass right after each decode chunk is
  queued, so the two streams overlap on their own. On this 64-image workload it is neutral (one group
  means no lookahead; `OCR_GROUP_CAP` splits into groups and a 40/48/56 sweep measured *worse*, because
  the last group is small and has no lookahead to hide behind). It pays off once there are several
  groups, i.e. a few hundred images per call.
* replacing the batched cuBLAS projections with a Q8_0 GEMM measured 13.6 ms per step against cuBLAS'
  3.28 ms at b=32, because every output row re-read all b activation rows (`N*b*K*2B` ≈ 24 GB per step
  from L2). Staging the activations once per block in shared memory brought that to 9.43 ms — still
  2.9x off, so the whole branch was deleted. The SIMT route cannot win here: the dequantize is one
  convert plus one FMA per weight-times-activation, which puts the step at the instruction-issue roof
  line while cuBLAS runs the same shapes on tensor cores. Fewer bytes per step needs int8/fp8 tensor
  cores, not a hand-rolled GEMV. The same kernel at b=1 has no activation re-read at all, which is why
  it *is* a win in the single-stream path.
* packing several same-grid images into one ViT forward (`encode_multi` over a tiled token stream,
  with attention still per image) bought ~1% of wall time and changed cuBLAS accumulation order
  enough to flip one token in one of the 64 images, so it cost the exact guarantee above.

What actually limits the batch now is per-token decode latency (a step is ~200 dependent graph nodes
and the cost is flat against context length: 2.8 ms/token at 180 positions, 2.5 ms at 4900), and the
same effect caps single-image speed. Landed so far: rope and the KV scatter are one node per layer
(`k_rope_scatter_dev`), both argmax kernels run on 1024 threads instead of a single 256-thread block
scanning 59392 logits, and the batched KV caches start small and grow to the batch actually requested
(`BATCH_MAX_SEQ` default 64 rather than 4096, so a run that never batches no longer reserves ~4 GB).
That took single-image from 13575 ms to 12778 ms and the batch decode loop from 1105 ms to 1046 ms.
Landed since: each lane of the decode GEMV owns 16 quantized weights per step (`k_q8_g*`, 0.65x →
0.71x single-image), and the per-slot stages of the batched step — rope, KV scatter, attention split
and combine — early-exit on the done/parked flag, so a sequence that reached EOS stops re-reading its
whole KV range every step (batch step 4.00 ms → 3.28 ms, wall 1.95 s → 1.82 s; at b=64 the same fix
took the step from 4.99 ms to 3.51 ms). Fusing more nodes per layer (swiglu into the down-GEMV,
one-node attention for short contexts, add+norm pairs) is still open work.

The in-flight width stays at `B_MAX = 32` deliberately (`OCR_BMAX` can raise it to 64 in one build to
check): after the early exit b=64 reaches the same wall clock as b=32 (1.834 s vs 1.824 s) but changed
the batched cuBLAS shapes enough to flip one near-tie token in one of the 64 images, which costs the
"batch output is byte-identical to sequential" property above. A sweep of narrower batches says the
same from the other side — the step is nearly flat in width (3.06 ms at b=8, 3.12 ms at b=16, 3.28 ms
at b=32) because one pass over the weights dominates, so wider is better right up to the point where
the workload runs out of jobs to keep the slots fed.

Legacy per-backend timing loop (also covers `aha`/`onnx`/`native`):

```bash
# Test all backends
benchmark.bat

# Single backend
benchmark.bat --backend gguf --runs 10
```
