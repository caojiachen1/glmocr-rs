//! Rust-native CUDA backend: the from-scratch GLM-OCR engine in `src/engine` (GGUF + Q8_0 dequant,
//! CogViT vision encoder, glm4v projector, glm4 M-RoPE decoder). It runs on its own NVRTC kernels
//! and cuBLAS GEMMs, so llama.cpp is not used at runtime at all.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use cudarc::driver::CudaSlice;

use crate::engine::consts::EOS_TOKEN_IDS;
use crate::engine::gguf::{GgufFile, MetaValue};
use crate::engine::gpu::vision::{preprocess, VisionEngine};
use crate::engine::gpu::{Engine, JobData, JobRequest, VisBuf, B_MAX};

use super::{log_info, log_stage_end, log_stage_start, InferResult, OcrBackend};

const TAG: &str = "CUDA";

/// Whether the machine can run this backend at all. Cheap enough to call from a model catalog
/// listing: it only initialises the driver, it does not create a context or load the weights.
pub fn cuda_available() -> bool {
    cudarc::driver::CudaContext::device_count()
        .map(|n| n > 0)
        .unwrap_or(false)
}

/// Decoder context / KV capacity, matching the gguf backend's `n_ctx`.
const N_CTX: usize = 8192;
/// Vision patch budget: `max_pixels / patch^2` of the mtmd dynamic-size rule.
const MAX_VIS_PATCHES: usize = 16384;
/// Batched KV costs 64 KB per (sequence x slot): 16 layers x 2 (K,V) x 1024 dims x 2 bytes. Groups
/// are packed so that `in-flight sequences x slot depth` stays inside this budget (~6 GB).
/// `OCR_SLOTS` retunes the budget for a card with a different frame buffer.
fn max_batch_slots() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("OCR_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(96 * 1024)
            .max(1024)
    })
}
/// Longest KV window (prefill + generation) the engine will batch; images needing more run
/// single-stream, whose cache is sized by `N_CTX`.
const MAX_BATCH_DEPTH: usize = 8192;
/// Images handed to one scheduler call. It keeps `B_MAX` of them in flight and uses the remainder as
/// a refill queue, which is what stops one long sequence from idling the whole batch.
const MAX_GROUP_JOBS: usize = B_MAX * 4;

/// The fixed OCR prompt, tokenised. llama.cpp's mtmd tokenizer produces these ids for every image
/// (they are the `[gMASK]<sop><|user|>\n<|begin_of_image|>` prefix and the
/// `<|end_of_image|>\nText Recognition:\n<|assistant|>\n` suffix); the engine has no BPE tokenizer,
/// so the ids are inlined instead of re-tokenising a constant string.
const PROMPT_PRE: [i32; 6] = [59248, 59250, 59253, 10, 59256, 59256];
const PROMPT_POST: [i32; 9] = [59257, 59257, 10, 3649, 7404, 49600, 922, 59254, 10];

const TOKEN_TYPE_CONTROL: i32 = 3;

fn max_new_tokens() -> usize {
    std::env::var("OCR_MAX_NEW_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048)
}

/// GPT-2/`chatglm-bpe` visible-character decoding table: code point -> byte, `-1` for
/// "not a byte token" (pass the character through as UTF-8). Mirrors llama.cpp's
/// `llama_decode_text`.
fn build_byte_decoder() -> Vec<i16> {
    let mut table = vec![-1i16; 512];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cpt = if printable { b } else { n += 1; 255 + n };
        table[cpt as usize] = b as i16;
    }
    table
}

/// One image's decoder prefill: embeddings plus the 3D M-RoPE positions that go with them.
struct Prefill {
    embeds: Vec<u16>,
    pt: Vec<i32>,
    ph: Vec<i32>,
    pw: Vec<i32>,
    /// KV slots filled by the prefill (== `pt.len()`).
    n_cache: usize,
    /// Next scalar rope position after the prefill; `n_cache - n_rope` is the M-RoPE compression.
    n_rope: usize,
}

/// Encode one image into the embeddings + positions the decoder needs.
/// Prepared pixels waiting for the GPU, plus the patch grid they were produced for.
struct Prepared {
    inp: Vec<f32>,
    w: usize,
    h: usize,
    npx: usize,
    npy: usize,
    sw: usize,
    sh: usize,
}

/// Decode a file and produce the CHW-normalized pixels CogViT expects. Purely CPU work, so a batch
/// of images prepares in parallel.
fn prepare_image(image_path: &Path) -> Result<Prepared> {
    let rgb = image::ImageReader::open(image_path)?
        .with_guessed_format()?
        .decode()?
        .to_rgb8();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    let (inp, w, h) = preprocess(rgb.as_raw(), sw, sh);
    Ok(Prepared { inp, w, h, npx: w / 14, npy: h / 14, sw, sh })
}

/// Encode one image and assemble its prefill tensors.
fn encode_prefill(
    vision: &mut VisionEngine,
    temb: &[u16],
    n_embd: usize,
    image_path: &Path,
) -> Result<Prefill> {
    let t0 = Instant::now();
    let p = prepare_image(image_path)?;
    let preproc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let img_embd = vision.encode(&p.inp, p.w, p.h, p.npx, p.npy)?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (gh, gw) = (p.npy / 2, p.npx / 2);
    log_info(
        TAG,
        format!(
            "{}: {}x{} -> {}x{}, merged grid {}x{}, {} vision tokens | rescale+normalize {:.1}ms encode {:.1}ms",
            image_path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            p.sw, p.sh, p.w, p.h, gh, gw, gh * gw, preproc_ms, encode_ms - preproc_ms
        ),
    );
    assemble_prefill(temb, n_embd, &img_embd, gh, gw)
}

/// Wrap vision embeddings in the fixed prompt's embeddings and their 3D M-RoPE positions.
/// M-RoPE positions of the OCR prompt `[pre | image(gh x gw) | post]`. The KV cache advances one
/// slot per token while the rope position advances by the largest grid side (mtmd's `n_pos`), so the
/// two diverge inside the image span.
fn prompt_positions(gh: usize, gw: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let n_img = gh * gw;
    let mut pt: Vec<i32> = Vec::with_capacity(PROMPT_PRE.len() + n_img + PROMPT_POST.len());
    let mut ph: Vec<i32> = Vec::with_capacity(pt.capacity());
    let mut pw: Vec<i32> = Vec::with_capacity(pt.capacity());
    for i in 0..PROMPT_PRE.len() {
        pt.push(i as i32);
        ph.push(i as i32);
        pw.push(i as i32);
    }
    let img_pos = PROMPT_PRE.len() as i32;
    for j in 0..n_img {
        pt.push(img_pos);
        ph.push(img_pos + (j / gw) as i32);
        pw.push(img_pos + (j % gw) as i32);
    }
    let post_pos = img_pos + gh.max(gw) as i32;
    for i in 0..PROMPT_POST.len() {
        let p = post_pos + i as i32;
        pt.push(p);
        ph.push(p);
        pw.push(p);
    }
    (pt, ph, pw)
}

fn prompt_lens(gh: usize, gw: usize) -> (usize, usize) {
    (
        PROMPT_PRE.len() + gh * gw + PROMPT_POST.len(),
        PROMPT_PRE.len() + gh.max(gw) + PROMPT_POST.len(),
    )
}

fn assemble_prefill(
    temb: &[u16],
    n_embd: usize,
    img_embd: &[u16],
    gh: usize,
    gw: usize,
) -> Result<Prefill> {
    let e = n_embd;
    let n_img = gh * gw;
    if img_embd.len() != n_img * e {
        bail!("vision returned {} elements, expected {}", img_embd.len(), n_img * e);
    }
    let (pt, ph, pw) = prompt_positions(gh, gw);
    let mut embeds: Vec<u16> = Vec::with_capacity(pt.len() * e);
    for &tok in PROMPT_PRE.iter() {
        embeds.extend_from_slice(&temb[tok as usize * e..(tok as usize + 1) * e]);
    }
    embeds.extend_from_slice(img_embd);
    for &tok in PROMPT_POST.iter() {
        embeds.extend_from_slice(&temb[tok as usize * e..(tok as usize + 1) * e]);
    }
    let (n_cache, n_rope) = prompt_lens(gh, gw);
    Ok(Prefill {
        embeds,
        pt,
        ph,
        pw,
        n_cache,
        n_rope,
    })
}

/// Generated token ids -> text, following llama.cpp's BPE detokenization (byte tokens are stored in
/// GPT-2 visible form, so bytes accumulate and are decoded once at the end).
fn decode_bytes(vocab: &[String], tok_type: &[i32], byte_decoder: &[i16], tokens: &[i32]) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    for &tok in tokens {
        if EOS_TOKEN_IDS.contains(&tok) {
            break;
        }
        let idx = tok as usize;
        let Some(piece) = vocab.get(idx) else { continue };
        if tok_type.get(idx).copied().unwrap_or(1) == TOKEN_TYPE_CONTROL {
            continue;
        }
        for ch in piece.chars() {
            let cpt = ch as u32;
            match byte_decoder.get(cpt as usize).copied() {
                Some(b) if b >= 0 => bytes.push(b as u8),
                _ => bytes.extend_from_slice(ch.to_string().as_bytes()),
            }
        }
    }
    bytes
}

/// Full detokenization; lossy only at the very end, where nothing downstream needs the bytes.
fn decode_tokens(vocab: &[String], tok_type: &[i32], byte_decoder: &[i16], tokens: &[i32]) -> String {
    String::from_utf8_lossy(&decode_bytes(vocab, tok_type, byte_decoder, tokens)).into_owned()
}

pub struct RustCudaBackend {
    engine: Option<Engine>,
    vision: Option<VisionEngine>,
    /// `token_embd.weight` dequantized to f16 bit patterns.
    temb: Vec<u16>,
    n_embd: usize,
    vocab: Vec<String>,
    tok_type: Vec<i32>,
    byte_decoder: Vec<i16>,
    loaded_root: Option<PathBuf>,
}

impl RustCudaBackend {
    pub fn new() -> Self {
        Self {
            engine: None,
            vision: None,
            temb: Vec::new(),
            n_embd: 0,
            vocab: Vec::new(),
            tok_type: Vec::new(),
            byte_decoder: build_byte_decoder(),
            loaded_root: None,
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.engine.is_some()
    }

    /// Load the weights and compile the kernels ahead of the first image. The first call costs a
    /// few seconds (GGUF parse + NVRTC), which a host would rather pay while the user is picking a
    /// model than on their first crop.
    pub fn preload(&mut self, model_root: &Path) -> Result<()> {
        self.ensure_loaded(model_root)
    }

    fn str_array(g: &GgufFile, key: &str) -> Result<Vec<String>> {
        let MetaValue::Arr(items) = g
            .meta
            .get(key)
            .ok_or_else(|| anyhow!("missing metadata {}", key))?
        else {
            bail!("metadata {} is not an array", key);
        };
        items
            .iter()
            .map(|v| match v {
                MetaValue::Str(s) => Ok(s.clone()),
                _ => bail!("metadata {} has a non-string element", key),
            })
            .collect()
    }

    fn ensure_loaded(&mut self, model_root: &Path) -> Result<()> {
        if self.loaded_root.as_deref() == Some(model_root) {
            return Ok(());
        }
        if self.engine.is_some() {
            log_info(TAG, "Model root changed, reloading...");
            self.engine = None;
            self.vision = None;
            self.loaded_root = None;
        }

        let text_model = model_root.join("GLM-OCR-Q8_0.gguf");
        let mmproj = model_root.join("mmproj-GLM-OCR-Q8_0.gguf");
        for p in [&text_model, &mmproj] {
            if !p.exists() {
                bail!("Missing file: {}", p.display());
            }
        }

        let stage = "Load model (persistent)";
        let stage_t = Instant::now();
        log_stage_start(TAG, stage);

        log_info(TAG, format!("Loading text model: {}", text_model.display()));
        let t_open = Instant::now();
        let g = GgufFile::open(&text_model)?;
        let t_openms = t_open.elapsed().as_secs_f64() * 1e3;
        self.n_embd = g
            .meta_u32("glm4.embedding_length")
            .ok_or_else(|| anyhow!("glm4.embedding_length missing"))? as usize;
        self.vocab = Self::str_array(&g, "tokenizer.ggml.tokens")?;
        self.tok_type = g
            .meta_arr_i32("tokenizer.ggml.token_type")
            .ok_or_else(|| anyhow!("tokenizer.ggml.token_type missing"))?;
        let t0 = Instant::now();
        self.temb = g
            .to_f16("token_embd.weight")?
            .iter()
            .map(|h| h.to_bits())
            .collect();
        let t1 = Instant::now();
        let engine = Engine::new(&g, N_CTX)?;
        let t2 = Instant::now();
        drop(g);

        log_info(TAG, format!("Loading mmproj: {}", mmproj.display()));
        let mg = GgufFile::open(&mmproj)?;
        let vision = VisionEngine::new(&mg, MAX_VIS_PATCHES)?;
        let t3 = Instant::now();
        drop(mg);
        if std::env::var("OCR_TIMING").map(|v| v != "0").unwrap_or(false) {
            eprintln!(
                "[LOAD] temb {:.0}ms, text-engine {:.0}ms, vision {:.0}ms",
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3
            );
            eprintln!("[LOAD] gguf open {:.0}ms", t_openms);
        }

        self.engine = Some(engine);
        self.vision = Some(vision);
        self.loaded_root = Some(model_root.to_path_buf());
        if let Ok(n) = std::env::var("OCR_GEMV_PROBE") {
            if let Some(eng) = self.engine.as_mut() {
                eng.bench_gemv(n.parse().unwrap_or(50))?;
            }
        }
        log_stage_end(TAG, stage, stage_t);
        log_info(TAG, "Model loaded — will persist across infer() calls");
        Ok(())
    }

    fn text(&self, tokens: &[i32]) -> String {
        decode_tokens(&self.vocab, &self.tok_type, &self.byte_decoder, tokens)
    }
}

/// One image's ViT pass plus its prefill tensors. Runs on the vision engine's own stream, so the
/// scheduler can keep issuing these while a batch of decode steps is already in flight.
fn encode_job(
    vision: &mut VisionEngine,
    prepared: &[Prepared],
    temb: &[u16],
    n_embd: usize,
    j: usize,
) -> Result<JobData> {
    let p = &prepared[j];
    let img = vision.encode(&p.inp, p.w, p.h, p.npx, p.npy)?;
    let pre = assemble_prefill(temb, n_embd, &img, p.npy / 2, p.npx / 2)?;
    Ok(JobData {
        embeds: pre.embeds,
        vis: None,
        pt: pre.pt,
        ph: pre.ph,
        pw: pre.pw,
        n_cache: pre.n_cache,
        n_rope: pre.n_rope,
    })
}

/// The same, but the encoder output stays on the device: launching one of these costs the host the
/// input staging only, and the prefill waits on the returned event rather than the host waiting on
/// the vision stream. That is what lets the encoder overlap the decode loop at all.
fn encode_job_dev(
    vision: &mut VisionEngine,
    prepared: &[Prepared],
    n_embd: usize,
    j: usize,
) -> Result<JobData> {
    let p = &prepared[j];
    let (gh, gw) = (p.npy / 2, p.npx / 2);
    let n_img = gh * gw;
    let mut buf = vision.alloc_vis(n_img)?;
    let ev = vision.encode_async(&p.inp, p.w, p.h, p.npx, p.npy, &mut buf)?;
    let buf = Arc::new(buf);
    let (pt, ph, pw) = prompt_positions(gh, gw);
    let (n_cache, n_rope) = prompt_lens(gh, gw);
    Ok(JobData {
        embeds: Vec::new(),
        vis: Some(VisBuf { buf, ev, rows: n_img }),
        pt,
        ph,
        pw,
        n_cache,
        n_rope,
    })
}

/// Decode one group of images, pulling each job through `jobs` only when it is actually needed — that
/// is what lets the scheduler's lookahead keep the vision stream busy while this group decodes. Jobs
/// that fit the batched KV window go through the continuous-batching scheduler; the rest run
/// single-stream. `ids[i]` is the image the result belongs to, `nca[i]` its cache length.
#[allow(clippy::too_many_arguments)]
fn run_group(
    engine: &mut Engine,
    decode: &dyn Fn(&[i32]) -> String,
    ids: &[usize],
    nca: &[usize],
    max_new: usize,
    results: &mut [Option<InferResult>],
    decode_ms: &mut f64,
    token_total: &mut usize,
    jobs: &mut dyn FnMut(JobRequest) -> Result<Option<JobData>>,
) -> Result<()> {
    let batchable: Vec<usize> = (0..ids.len())
        .filter(|&i| nca[i] + max_new <= MAX_BATCH_DEPTH)
        .collect();

    if !batchable.is_empty() {
        let sel: Vec<usize> = batchable.iter().map(|&i| nca[i]).collect();
        let mut cb = |req: JobRequest| -> Result<Option<JobData>> {
            jobs(match req {
                JobRequest::Lookahead => JobRequest::Lookahead,
                JobRequest::Provide(p) => JobRequest::Provide(batchable[p]),
            })
        };
        let (out, dec) = engine.generate_batched_dynamic(&sel, max_new, &EOS_TOKEN_IDS, &mut cb)?;
        *decode_ms += dec;
        for (&i, tokens) in batchable.iter().zip(out) {
            *token_total += tokens.len().saturating_sub(1);
            let text = decode(&tokens);
            results[ids[i]] = Some(InferResult {
                text,
                token_count: tokens.len(),
            });
        }
    }

    for i in 0..ids.len() {
        if nca[i] + max_new <= MAX_BATCH_DEPTH {
            continue;
        }
        let d = jobs(JobRequest::Provide(i))?.ok_or_else(|| anyhow!("job {} not provided", i))?;
        let (tokens, _pre, dec) = engine.generate_from_embeds_graphed(
            &d.embeds, &d.pt, &d.ph, &d.pw, d.n_cache, d.n_rope, max_new, &EOS_TOKEN_IDS, None,
        )?;
        *decode_ms += dec;
        *token_total += tokens.len().saturating_sub(1);
        let text = decode(&tokens);
        results[ids[i]] = Some(InferResult {
            text,
            token_count: tokens.len(),
        });
    }
    Ok(())
}

impl OcrBackend for RustCudaBackend {
    fn name(&self) -> &'static str {
        "rust-cuda"
    }

    fn infer(
        &mut self,
        model_root: &Path,
        image_path: &Path,
        _min_pixels: usize,
        _max_pixels: usize,
    ) -> Result<InferResult> {
        self.infer_streaming(model_root, image_path, &mut |piece: &str| {
            print!("{}", piece);
            let _ = std::io::Write::flush(&mut std::io::stdout());
        })
    }

    fn infer_batch(
        &mut self,
        model_root: &Path,
        images: &[PathBuf],
        _min_pixels: usize,
        _max_pixels: usize,
    ) -> Result<Vec<InferResult>> {
        self.infer_batch_impl(model_root, images)
    }
}

impl RustCudaBackend {
    /// Single-image inference that hands complete UTF-8 increments to `on_piece` as they are
    /// decoded. `infer` is this with a stdout sink, so hosts that need to mirror the text into a UI
    /// do not have to capture the process's stdout.
    pub fn infer_streaming(
        &mut self,
        model_root: &Path,
        image_path: &Path,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<InferResult> {
        // The engine implements llama.cpp's mtmd dynamic-size rule (3136..3211264 pixels), which is
        // what produced the reference outputs, so the per-call pixel bounds are not threaded through
        // here — exactly like the gguf backend, which also ignores them.
        let total_t = Instant::now();
        log_stage_start(TAG, "Rust-native CUDA OCR inference");
        self.ensure_loaded(model_root)?;

        let prefill = {
            let Self { temb, n_embd, vision, .. } = self;
            let vision = vision.as_mut().ok_or_else(|| anyhow!("vision engine missing"))?;
            encode_prefill(vision, temb, *n_embd, image_path)?
        };
        let (tokens, prefill_ms, decode_ms) = {
            let Self { engine, vocab, tok_type, byte_decoder, .. } = self;
            let engine = engine.as_mut().ok_or_else(|| anyhow!("engine missing"))?;
            let stream_decode = std::env::var("OCR_STREAM_DECODE")
                .ok()
                .map(|v| { let v = v.trim().to_ascii_lowercase(); !(v == "0" || v == "false" || v == "off" || v == "no") })
                .unwrap_or(true);
            let (vr, tr, br) = (&vocab[..], &tok_type[..], &byte_decoder[..]);
            // Byte-level sink: a byte-level BPE splits multi-byte chars across token boundaries, so
            // decode each callback's tokens to raw bytes, append to the running stream, and emit
            // only the complete-UTF-8 prefix. Decoding a per-chunk lossy string instead would
            // poison the resume point the first time a chunk ends mid-char, which mangles and
            // silently drops everything after it.
            let mut acc: Vec<u8> = Vec::new();
            let mut printed = 0usize;
            let mut sink = |toks: &[i32]| {
                acc.extend_from_slice(&decode_bytes(vr, tr, br, toks));
                let valid = utf8_ok_len(&acc);
                if valid > printed {
                    if let Ok(s) = std::str::from_utf8(&acc[printed..valid]) {
                        on_piece(s);
                    }
                    printed = valid;
                }
            };
            engine.generate_from_embeds_graphed(
                &prefill.embeds,
                &prefill.pt,
                &prefill.ph,
                &prefill.pw,
                prefill.n_cache,
                prefill.n_rope,
                max_new_tokens(),
                &EOS_TOKEN_IDS,
                if stream_decode { Some(&mut sink) } else { None },
            )?
        };
        if std::env::var("OCR_TIMING").map(|v| v != "0").unwrap_or(false) {
            eprintln!(
                "[TIMING] prefill {:.1}ms ({} tokens), decode {:.1}ms ({} tokens, {:.1} tok/s)",
                prefill_ms,
                prefill.n_cache,
                decode_ms,
                tokens.len(),
                tokens.len() as f64 / (decode_ms / 1000.0)
            );
        }
        log_info(
            TAG,
            format!(
                "prefill {:.1}ms ({} tokens), decode {:.1}ms ({} tokens)",
                prefill_ms, prefill.n_cache, decode_ms, tokens.len()
            ),
        );
        log_stage_end(TAG, "Rust-native CUDA OCR inference", total_t);

        let text = self.text(&tokens);
        log_info(
            TAG,
            format!(
                "Inference finished, elapsed {:.3}s, {} tokens",
                total_t.elapsed().as_secs_f64(),
                tokens.len()
            ),
        );

        Ok(InferResult {
            text,
            token_count: tokens.len(),
        })
    }

    /// Recognize many images concurrently: all of them are encoded, then handed to the batched
    /// decoder, which keeps `B_MAX` sequences in flight and refills a slot as soon as its sequence
    /// reaches EOS. The trait's `infer_batch` forwards here.
    fn infer_batch_impl(
        &mut self,
        model_root: &Path,
        images: &[PathBuf],
    ) -> Result<Vec<InferResult>> {
        if images.len() == 1 {
            return self.infer(model_root, &images[0], 0, 0).map(|r| vec![r]);
        }
        let total_t = Instant::now();
        self.ensure_loaded(model_root)?;
        let max_new = max_new_tokens();

        // CPU: decode + rescale + normalize every image, in parallel.
        use rayon::prelude::*;
        let prepared: Vec<Prepared> = images
            .par_iter()
            .map(|p| prepare_image(p))
            .collect::<Result<Vec<_>, _>>()?;

        // Shortest prefill first, both for the vision queue and for the scheduler groups. A group's
        // span is known from the patch grid alone (no vision needed), so the ViT passes of group g+1
        // can be issued on the vision stream while group g decodes.
        let ncache: Vec<usize> = prepared
            .iter()
            .map(|p| PROMPT_PRE.len() + (p.npy / 2) * (p.npx / 2) + PROMPT_POST.len())
            .collect();
        let mut order: Vec<usize> = (0..prepared.len()).collect();
        order.sort_by_key(|&k| ncache[k]);

        // `OCR_GROUP_K` is how many batch widths one group holds and `OCR_GROUP_CAP` overrides that
        // with an absolute job count. A group needs more jobs than `b` to keep a refill queue (else
        // one straggler idles the batch), and there must be a next group for the lookahead to hide
        // behind, so the useful range is `b+1 .. n/2`.
        let k_mul = std::env::var("OCR_GROUP_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .max(1);
        let cap_group = std::env::var("OCR_GROUP_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| crate::engine::gpu::b_limit() * k_mul)
            .min(MAX_GROUP_JOBS)
            .max(1);
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < order.len() {
            let mut end = start;
            while end < order.len() && end - start < cap_group {
                let depth = (ncache[order[end]] + max_new).max(64);
                if (end - start + 1).min(crate::engine::gpu::b_limit()) * depth > max_batch_slots() {
                    break;
                }
                end += 1;
            }
            end = end.max(start + 1);
            groups.push((start, end));
            start = end;
        }

        let mut results: Vec<Option<InferResult>> = (0..images.len()).map(|_| None).collect();
        let mut decode_ms = 0f64;
        let mut token_total = 0usize;
        let mut exposed_vision_ms = 0f64;

        let Self { engine, vision, temb, n_embd, vocab, tok_type, byte_decoder, .. } = self;
        let engine = engine.as_mut().ok_or_else(|| anyhow!("engine missing"))?;
        let vision = vision.as_mut().ok_or_else(|| anyhow!("vision engine missing"))?;
        let temb: &[u16] = temb;
        let vocab: &[String] = vocab;
        let tok_type: &[i32] = tok_type;
        let byte_decoder: &[i16] = byte_decoder;
        let n_embd: usize = *n_embd;
        let decode = {
            let (v, t, b) = (vocab, tok_type, byte_decoder);
            move |toks: &[i32]| decode_tokens(v, t, b, toks)
        };

        for gi in 0..groups.len() {
            let (gs, ge) = groups[gi];
            let gl = ge - gs;
            // The device-side gather in `k_asm_prefill` needs the prompt ids on the device; they are
            // the same for every image, so one upload covers the group.
            engine.set_prompt_ids(&PROMPT_PRE, &PROMPT_POST)?;

            let ids: Vec<usize> = order[gs..ge].to_vec();
            let nca: Vec<usize> = ids.iter().map(|&j| ncache[j]).collect();
            // Jobs that do not fit the batched KV window run single-stream and still want their prompt
            // assembled on the host; everything else keeps the encoder output on the device.
            let on_dev: Vec<bool> = (0..gl).map(|i| nca[i] + max_new <= MAX_BATCH_DEPTH).collect();
            // A depth-bounded async queue of ViT passes: launching an encode costs the host the input
            // staging only, and the prefill waits on an event instead of the host waiting on the
            // vision stream. `OCR_VQ=N` sets how many may be in flight.
            //
            // Four is the default: it measures 1254 ms against 1282 at N=1, 1263 at 2, 1268 at 8 and
            // 1274 at 16 on the 64 strips (same window, same build). The first round of these
            // measurements - taken while every refill silently fell through to the blocking host
            // encode - found depth 4 *slower* than depth 1, and the conclusion "the encoder and the
            // graph replay contend for the same SMs one-for-one" was recorded here. With the queue
            // actually working the contention is real but partial: the wall is 1254 ms against a
            // 600 ms encoder + 300 ms prefill + 500 ms graph budget, so about a seventh of the
            // encoder now rides inside the decode window.
            let depth = std::env::var("OCR_VQ")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4)
                .max(1);
            let mut slots: Vec<Option<JobData>> = (0..gl).map(|_| None).collect();
            let mut keepalive: Vec<Arc<CudaSlice<u16>>> = Vec::with_capacity(gl);
            let mut done = vec![false; gl];
            let mut q_dn = gl;
            let mut q_live = 0usize;
            let tv = Instant::now();
            // A macro rather than a closure: the queue loop has to hold `slots`/`vision` mutably and
            // the arms below touch them again right afterwards.
            macro_rules! enc_to {
                ($pos:expr) => {{
                    let p: usize = $pos;
                    let jj = order[gs + p];
                    slots[p] = Some(if on_dev[p] {
                        encode_job_dev(vision, &prepared, n_embd, jj)?
                    } else {
                        encode_job(vision, &prepared, temb, n_embd, jj)?
                    });
                    if on_dev[p] { q_live += 1; }
                }};
            }
            // The scheduler pops the longest prefill first, so refills arrive in DESCENDING job order
            // and that is the direction the horizon has to run in. Encoding ahead only queues work on
            // the vision stream; nothing here waits for the GPU.
            macro_rules! queue_ahead {
                () => {{
                    while q_live < depth && q_dn > 0 {
                        q_dn -= 1;
                        if !done[q_dn] && slots[q_dn].is_none() {
                            enc_to!(q_dn);
                        }
                    }
                }};
            }
            let mut jobs_cb = |req: JobRequest| -> Result<Option<JobData>> {
                match req {
                    JobRequest::Lookahead => {
                        queue_ahead!();
                        Ok(None)
                    }
                    JobRequest::Provide(pos) => {
                        if slots[pos].is_none() {
                            enc_to!(pos);
                        }
                        if on_dev[pos] {
                            q_live = q_live.saturating_sub(1);
                        }
                        done[pos] = true;
                        let d = slots[pos].take().ok_or_else(|| anyhow!("job {} not provided", pos))?;
                        if let Some(v) = &d.vis {
                            keepalive.push(v.buf.clone());
                        }
                        Ok(Some(d))
                    }
                }
            };
            exposed_vision_ms += tv.elapsed().as_secs_f64() * 1000.0;
            run_group(
                engine,
                &decode,
                &ids,
                &nca,
                max_new,
                &mut results,
                &mut decode_ms,
                &mut token_total,
                &mut jobs_cb,
            )?;
        }

        let wall_ms = total_t.elapsed().as_secs_f64() * 1000.0;
        log_info(
            TAG,
            format!(
                "batch: {} images | {} groups | exposed vision {:.1}ms, decode window {:.1}ms, wall {:.1}ms -> {:.0} tok/s aggregate, {:.2} img/s",
                images.len(),
                groups.len(),
                exposed_vision_ms,
                decode_ms,
                wall_ms,
                token_total as f64 / (wall_ms / 1000.0).max(1e-6),
                images.len() as f64 * 1000.0 / wall_ms.max(1e-6)
            ),
        );

        results
            .into_iter()
            .map(|r| r.ok_or_else(|| anyhow!("missing result")))
            .collect()
    }
}

/// Length of the longest prefix of `b` that is valid UTF-8 (streaming must never split a char).
fn utf8_ok_len(b: &[u8]) -> usize {
    match std::str::from_utf8(b) {
        Ok(_) => b.len(),
        Err(e) => e.valid_up_to(),
    }
}
