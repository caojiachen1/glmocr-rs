// CPU reference implementation of the GLM-OCR (glm4) text decoder.
// Purpose: (1) prove the architecture understanding is exactly right by matching the
// llama.cpp oracle logits; (2) serve as the numerical reference/oracle for every CUDA kernel.
//
// Weight layout: GGUF dims are [ne0=in, ne1=out]; `to_f32` yields row-major [out rows, in cols].
// All math in f32. Text-only path (scalar positions => M-RoPE reduces to standard RoPE).

use anyhow::Result;

use crate::engine::gguf::GgufFile;

pub struct W2 {
    pub d: Vec<f32>,
    pub r: usize, // out rows
    pub c: usize, // in cols
}

impl W2 {
    fn load(g: &GgufFile, name: &str) -> Result<Self> {
        let t = g.tensor(name)?;
        let d = g.to_f32(name)?;
        // dims = [in, out] => r = dims[1], c = dims[0]
        let c = t.dims[0] as usize;
        let r = t.dims[1] as usize;
        debug_assert_eq!(r * c, d.len(), "{}: {}x{} != {}", name, r, c, d.len());
        Ok(Self { d, r, c })
    }
}

pub struct LayerW {
    pub attn_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub post_ffw_norm: Vec<f32>,
    pub wq: W2, // [n_head*head_dim, n_embd]
    pub wk: W2, // [n_kv*head_dim, n_embd]
    pub wv: W2, // [n_kv*head_dim, n_embd]
    pub wo: W2, // [n_embd, n_head*head_dim]
    pub ffn_up: W2,   // [2*n_ff, n_embd] (gate || up)
    pub ffn_down: W2, // [n_embd, n_ff]
}

pub struct TextModel {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub emb: W2,      // [n_vocab, n_embd]
    pub out: W2,      // [n_vocab, n_embd]
    pub out_norm: Vec<f32>,
    pub layers: Vec<LayerW>,
}

impl TextModel {
    pub fn load(g: &GgufFile) -> Result<Self> {
        let n_embd = g.meta_u32("glm4.embedding_length").unwrap() as usize;
        let n_ff = g.meta_u32("glm4.feed_forward_length").unwrap() as usize;
        let n_head = g.meta_u32("glm4.attention.head_count").unwrap() as usize;
        let n_kv = g.meta_u32("glm4.attention.head_count_kv").unwrap() as usize;
        let head_dim = g.meta_u32("glm4.attention.key_length").unwrap() as usize;
        let n_layer = g.meta_u32("glm4.block_count").unwrap() as usize
            - g.meta_u32("glm4.nextn_predict_layers").unwrap_or(0) as usize;
        let rope_theta = g.meta_f32("glm4.rope.freq_base").unwrap_or(10000.0);
        let eps = g.meta_f32("glm4.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let n_vocab = g.tensor("token_embd.weight")?.dims[1] as usize;

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{}.{}", i, s);
            layers.push(LayerW {
                attn_norm: g.to_f32(&p("attn_norm.weight"))?,
                post_attn_norm: g.to_f32(&p("post_attention_norm.weight"))?,
                ffn_norm: g.to_f32(&p("ffn_norm.weight"))?,
                post_ffw_norm: g.to_f32(&p("post_ffw_norm.weight"))?,
                wq: W2::load(g, &p("attn_q.weight"))?,
                wk: W2::load(g, &p("attn_k.weight"))?,
                wv: W2::load(g, &p("attn_v.weight"))?,
                wo: W2::load(g, &p("attn_output.weight"))?,
                ffn_up: W2::load(g, &p("ffn_up.weight"))?,
                ffn_down: W2::load(g, &p("ffn_down.weight"))?,
            });
        }

        Ok(Self {
            n_embd, n_head, n_kv, head_dim, n_ff, n_layer, n_vocab, rope_theta, eps,
            emb: W2::load(g, "token_embd.weight")?,
            out: W2::load(g, "output.weight")?,
            out_norm: g.to_f32("output_norm.weight")?,
            layers,
        })
    }

    /// Y[t, o] = sum_i X[t, i] * W[o, i]   (W is [r=out, c=in] row-major)
    fn matmul(x: &[f32], t: usize, w: &W2, y: &mut [f32]) {
        debug_assert_eq!(x.len(), t * w.c);
        for ti in 0..t {
            let xr = &x[ti * w.c..(ti + 1) * w.c];
            let yr = &mut y[ti * w.r..(ti + 1) * w.r];
            for o in 0..w.r {
                let wr = &w.d[o * w.c..(o + 1) * w.c];
                let mut acc = 0f32;
                for i in 0..w.c { acc += xr[i] * wr[i]; }
                yr[o] = acc;
            }
        }
    }

    fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len();
        let mut ss = 0f32;
        for &v in x { ss += v * v; }
        let inv = 1.0 / ((ss / n as f32) + eps).sqrt();
        for i in 0..n { out[i] = x[i] * inv * w[i]; }
    }

    fn rope_pair(cos: f32, sin: f32, a: f32, b: f32) -> (f32, f32) {
        (a * cos - b * sin, b * cos + a * sin)
    }

    /// Full forward over `tokens` (positions 0..T-1). Returns logits for the LAST position [n_vocab].
    pub fn forward_last(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let t = tokens.len();
        let e = self.n_embd;
        let mut h = vec![0f32; t * e];
        for (ti, &tok) in tokens.iter().enumerate() {
            let row = &self.emb.d[tok as usize * e..(tok as usize + 1) * e];
            h[ti * e..(ti + 1) * e].copy_from_slice(row);
        }

        let qd = self.n_head * self.head_dim; // 2048
        let kd = self.n_kv * self.head_dim;   // 1024
        let hd = self.head_dim;               // 128
        let npair = hd / 2;                   // 64
        let mut inv_freq = vec![0f32; npair];
        for i in 0..npair { inv_freq[i] = 1.0 / self.rope_theta.powf((2 * i) as f32 / hd as f32); }

        let mut x = vec![0f32; t * e];
        let mut q = vec![0f32; t * qd];
        let mut k = vec![0f32; t * kd];
        let mut v = vec![0f32; t * kd];
        let mut att = vec![0f32; t * qd];
        let mut o = vec![0f32; t * e];
        let mut up = vec![0f32; t * 2 * self.n_ff];
        let mut act = vec![0f32; t * self.n_ff];
        let mut down = vec![0f32; t * e];

        for L in &self.layers {
            // attn_norm
            for ti in 0..t {
                Self::rmsnorm(&h[ti * e..(ti + 1) * e], &L.attn_norm, self.eps, &mut x[ti * e..(ti + 1) * e]);
            }
            Self::matmul(&x, t, &L.wq, &mut q);
            Self::matmul(&x, t, &L.wk, &mut k);
            Self::matmul(&x, t, &L.wv, &mut v);

            // rope on q,k (interleaved pairs, text => standard rope)
            for ti in 0..t {
                let pos = ti as f32;
                for hh in 0..self.n_head {
                    let base = ti * qd + hh * hd;
                    for p in 0..npair {
                        let ang = pos * inv_freq[p];
                        let (c, s) = (ang.cos(), ang.sin());
                        let a = q[base + p]; let b = q[base + npair + p];
                        q[base + p] = a * c - b * s;
                        q[base + npair + p] = b * c + a * s;
                    }
                }
                for hh in 0..self.n_kv {
                    let base = ti * kd + hh * hd;
                    for p in 0..npair {
                        let ang = pos * inv_freq[p];
                        let (c, s) = (ang.cos(), ang.sin());
                        let a = k[base + p]; let b = k[base + npair + p];
                        k[base + p] = a * c - b * s;
                        k[base + npair + p] = b * c + a * s;
                    }
                }
            }

            // GQA causal attention
            let kv_rep = self.n_head / self.n_kv;
            let scale = 1.0 / (hd as f32).sqrt();
            for ti in 0..t {
                for hh in 0..self.n_head {
                    let kvh = hh / kv_rep;
                    // scores over 0..=ti
                    let mut scores = vec![f32::NEG_INFINITY; t];
                    let mut max = f32::NEG_INFINITY;
                    for sj in 0..=ti {
                        let qb = &q[ti * qd + hh * hd..ti * qd + hh * hd + hd];
                        let kb = &k[sj * kd + kvh * hd..sj * kd + kvh * hd + hd];
                        let mut dot = 0f32;
                        for d in 0..hd { dot += qb[d] * kb[d]; }
                        let sc = dot * scale;
                        scores[sj] = sc;
                        if sc > max { max = sc; }
                    }
                    let mut sum = 0f32;
                    for sj in 0..=ti { scores[sj] = (scores[sj] - max).exp(); sum += scores[sj]; }
                    let inv = 1.0 / sum;
                    let ob = &mut att[ti * qd + hh * hd..ti * qd + hh * hd + hd];
                    for d in 0..hd { ob[d] = 0.0; }
                    for sj in 0..=ti {
                        let w = scores[sj] * inv;
                        let vb = &v[sj * kd + kvh * hd..sj * kd + kvh * hd + hd];
                        for d in 0..hd { ob[d] += w * vb[d]; }
                    }
                }
            }

            Self::matmul(&att, t, &L.wo, &mut o);
            // GLM-4 post-sublayer norm on the attention output, then residual add.
            let mut nr = vec![0f32; e];
            for ti in 0..t {
                Self::rmsnorm(&o[ti * e..(ti + 1) * e], &L.post_attn_norm, self.eps, &mut nr);
                for j in 0..e { h[ti * e + j] += nr[j]; }
            }

            // ffn_norm
            for ti in 0..t {
                Self::rmsnorm(&h[ti * e..(ti + 1) * e], &L.ffn_norm, self.eps, &mut x[ti * e..(ti + 1) * e]);
            }
            Self::matmul(&x, t, &L.ffn_up, &mut up);
            // SwiGLU: gate = up[:, :n_ff], up2 = up[:, n_ff:], act = silu(gate)*up2
            for ti in 0..t {
                for j in 0..self.n_ff {
                    let gate = up[ti * 2 * self.n_ff + j];
                    let upv = up[ti * 2 * self.n_ff + self.n_ff + j];
                    act[ti * self.n_ff + j] = (gate / (1.0 + (-gate).exp())) * upv;
                }
            }
            Self::matmul(&act, t, &L.ffn_down, &mut down);
            // GLM-4 post-sublayer norm on the MLP output, then residual add.
            for ti in 0..t {
                Self::rmsnorm(&down[ti * e..(ti + 1) * e], &L.post_ffw_norm, self.eps, &mut nr);
                for j in 0..e { h[ti * e + j] += nr[j]; }
            }
        }

        // final norm + logits for last token
        let mut hn = vec![0f32; e];
        Self::rmsnorm(&h[(t - 1) * e..t * e], &self.out_norm, self.eps, &mut hn);
        let mut logits = vec![0f32; self.n_vocab];
        for vv in 0..self.n_vocab {
            let wr = &self.out.d[vv * e..(vv + 1) * e];
            let mut acc = 0f32;
            for i in 0..e { acc += hn[i] * wr[i]; }
            logits[vv] = acc;
        }
        Ok(logits)
    }
}
