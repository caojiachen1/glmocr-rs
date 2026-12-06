//! Rust-native CUDA inference engine for GLM-OCR, built into this crate.
//!
//! Everything here is written from scratch (no llama.cpp at runtime): a minimal GGUF v3 reader with
//! Q8_0 dequantization, the CogViT vision encoder + glm4v projector, and the glm4 M-RoPE decoder.
//! GPU work runs on NVRTC-compiled kernels plus cuBLAS GEMMs, with the decode step replayed from a
//! CUDA graph. `model.rs` is the CPU f32 reference implementation used to validate the kernels.
//!
//! Enabled by the `rust-cuda` feature; exposed through `backend::rust_cuda_backend`.

pub mod gguf;
pub mod gpu;
pub mod model;

/// GLM-OCR (glm4) model constants, read from the GGUF metadata.
pub mod consts {
    /// Text decoder trunk layers: blk.0..blk.15
    pub const N_LAYER: usize = 16;
    /// blk.16 is the NEXTN/MTP head (a full extra decoder layer + nextn projection).
    pub const N_LAYER_TOTAL: usize = 17;
    pub const N_EMBD: usize = 1536;
    pub const N_FF: usize = 4608;
    pub const N_HEAD: usize = 16;
    pub const N_HEAD_KV: usize = 8;
    pub const HEAD_DIM: usize = 128;
    pub const N_VOCAB: usize = 59392;
    pub const ROPE_SECTIONS: [i32; 4] = [16, 24, 24, 0];
    pub const ROPE_FREQ_BASE: f32 = 10000.0;
    pub const RMS_EPS: f32 = 1e-5;

    // Vision (mmproj, arch=clip, projector=glm4v)
    pub const VIS_N_LAYER: usize = 24;
    pub const VIS_EMBD: usize = 1024;
    pub const VIS_N_FF: usize = 4096;
    pub const VIS_N_HEAD: usize = 16;
    pub const VIS_PATCH: usize = 14;
    pub const VIS_PROJ_DIM: usize = 1536;

    /// Greedy stop tokens (matches llama.cpp / the gguf backend).
    pub const EOS_TOKEN_IDS: [i32; 4] = [59246, 59253, 59252, 59251];
    pub const IMAGE_TOKEN_ID: i32 = 59280;
}
