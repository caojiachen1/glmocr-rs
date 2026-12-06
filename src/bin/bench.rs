//! Benchmark the OCR backends against each other on a set of images.
//!
//! For every (backend, image) pair it warms up once (which also absorbs model loading), then runs
//! `--runs` timed passes, and reports min/avg latency, token count, tokens/s, output agreement
//! with the reference backend and the resulting speedup.
//!
//! Example:
//!   cargo run --release --bin bench -- --model ../xDoc/model/GLM-OCR-GGUF --runs 3
//!   cargo run --release --bin bench -- --backends gguf,rust-cuda --images a.png,b.png

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};

use glmocr_rs::{create_backend, BackendType, OcrBackend, OcrConfig};
#[cfg(feature = "gguf")]
use glmocr_rs::GgufLibConfig;

struct BenchOpts {
    backends: Vec<BackendType>,
    model_root: PathBuf,
    images: Vec<PathBuf>,
    runs: usize,
    save_text: Option<PathBuf>,
    batch: bool,
}

fn backend_by_name(name: &str) -> Result<BackendType> {
    Ok(match name {
        #[cfg(feature = "gguf")]
        "gguf" | "llama" | "llamacpp" => BackendType::Gguf,
        #[cfg(not(feature = "gguf"))]
        "gguf" | "llama" | "llamacpp" => bail!("the gguf backend is not built (missing feature 'gguf')"),
        #[cfg(feature = "rust-cuda")]
        "rust-cuda" | "cuda-native" | "cudarc" => BackendType::RustCuda,
        #[cfg(not(feature = "rust-cuda"))]
        "rust-cuda" | "cuda-native" | "cudarc" => bail!("the rust-cuda backend is not built (missing feature 'rust-cuda')"),
        #[cfg(feature = "aha")]
        "aha" => BackendType::Aha,
        #[cfg(not(feature = "aha"))]
        "aha" => bail!("the aha backend is not built (missing feature 'aha')"),
        "onnx" => BackendType::Onnx,
        "native" => BackendType::Native,
        other => bail!("unknown backend '{}'", other),
    })
}

fn parse_backends(spec: &str) -> Result<Vec<BackendType>> {
    let mut out = Vec::new();
    for name in spec.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        out.push(backend_by_name(name)?);
    }
    if out.is_empty() {
        bail!("no backends selected");
    }
    Ok(out)
}

fn default_backends() -> Result<Vec<BackendType>> {
    let mut v = Vec::new();
    #[cfg(feature = "gguf")]
    v.push(BackendType::Gguf);
    #[cfg(feature = "rust-cuda")]
    v.push(BackendType::RustCuda);
    if v.is_empty() {
        bail!("no benchmarkable backend built; pass --backends onnx,native");
    }
    Ok(v)
}

fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .map(|x| ["png", "jpg", "jpeg", "bmp", "webp"].contains(&x.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn collect_images(arg: &str) -> Result<Vec<PathBuf>> {
    let mut imgs = Vec::new();
    for part in arg.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(part);
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(&p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|e| is_image(e))
                .collect();
            entries.sort();
            imgs.extend(entries);
        } else if p.is_file() {
            imgs.push(p);
        } else {
            bail!("image not found: {}", p.display());
        }
    }
    if imgs.is_empty() {
        bail!("no images selected");
    }
    Ok(imgs)
}

fn value_of(argv: &[String], i: &mut usize) -> Result<String> {
    *i += 1;
    argv.get(*i)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing value for {}", argv[*i - 2]))
}

fn parse_args() -> Result<BenchOpts> {
    let argv: Vec<String> = std::env::args().collect();
    let mut spec: Option<String> = None;
    let mut model: Option<PathBuf> = None;
    let mut images: Option<String> = None;
    let mut runs = 3usize;
    let mut save_text = None;
    let mut batch = false;

    let mut i = 1usize;
    while i < argv.len() {
        match argv[i].as_str() {
            "--backends" => spec = Some(value_of(&argv, &mut i)?),
            "--model" => model = Some(PathBuf::from(value_of(&argv, &mut i)?)),
            "--images" => images = Some(value_of(&argv, &mut i)?),
            "--runs" => runs = value_of(&argv, &mut i)?.parse()?,
            "--save-text" => save_text = Some(PathBuf::from(value_of(&argv, &mut i)?)),
            "--batch" => batch = true,
            "-h" | "--help" => {
                println!("usage: bench [--backends gguf,rust-cuda] [--model <dir>] [--images <dir|a.png,b.png>]");
                println!("             [--runs N] [--save-text <dir>] [--batch]");
                println!("--batch also times one multi-image concurrent call per backend (infer_batch)");
                println!("backend stage logs go to stderr; the table below goes to stdout");
                std::process::exit(0);
            }
            other => bail!("unknown argument '{}'", other),
        }
        i += 1;
    }

    // llama.dll / mtmd.dll live next to the ggml backends; prepend that directory to PATH so the
    // dependent ggml-*.dll files resolve.
    #[cfg(feature = "gguf")]
    {
        let dir = PathBuf::from("third-party/llama.cpp/build-cuda/bin");
        if dir.join("llama.dll").exists() && std::env::var("GGUF_LLAMA_DLL").is_err() {
            let dir = dir.canonicalize()?;
            std::env::set_var("GGUF_LLAMA_DLL", dir.join("llama.dll"));
            std::env::set_var("GGUF_MTMD_DLL", dir.join("mtmd.dll"));
            let path = std::env::var("PATH").unwrap_or_default();
            std::env::set_var("PATH", format!("{};{}", dir.display(), path));
        }
    }

    let backends = match spec {
        Some(s) => parse_backends(&s)?,
        None => default_backends()?,
    };

    let model_root = model.unwrap_or_else(|| {
        std::env::var("GLMOCR_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("GLM-OCR-GGUF"))
    });

    let images = match images {
        Some(s) => collect_images(&s)?,
        None => {
            let dir = [PathBuf::from("examples"), PathBuf::from("../GLM-OCR/examples/source")]
                .into_iter()
                .find(|d| d.is_dir())
                .ok_or_else(|| anyhow::anyhow!("no --images given and no examples dir found"))?;
            collect_images(&dir.to_string_lossy())?
        }
    };

    Ok(BenchOpts {
        backends,
        model_root,
        images,
        runs,
        save_text,
        batch,
    })
}

fn make_config(opts: &BenchOpts, backend: BackendType) -> OcrConfig {
    OcrConfig {
        model_root: opts.model_root.clone(),
        image_path: PathBuf::new(),
        backend,
        cpu: false,
        onnx_quantized: false,
        min_pixels: 12_544,
        max_pixels: 1_048_576,
        // Backend logs go to stderr; keeping them on makes the stdout table machine-readable
        // (in quiet mode the gguf backend streams the recognized text to stdout).
        verbose: true,
        #[cfg(feature = "gguf")]
        gguf_lib: (backend == BackendType::Gguf).then(GgufLibConfig::default),
    }
}

struct Sample {
    min_ms: f64,
    avg_ms: f64,
    tokens: usize,
    text: String,
}

fn bench_one(
    backend: &mut Box<dyn OcrBackend>,
    cfg: &OcrConfig,
    image: &Path,
    runs: usize,
) -> Result<Sample> {
    // Warmup: absorbs model load, first-call CUDA graph capture and page-cache misses.
    let mut res = backend.infer(&cfg.model_root, image, cfg.min_pixels, cfg.max_pixels)?;

    let mut total = 0f64;
    let mut min = f64::INFINITY;
    for _ in 0..runs {
        let t = Instant::now();
        res = backend.infer(&cfg.model_root, image, cfg.min_pixels, cfg.max_pixels)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        total += ms;
        min = min.min(ms);
    }
    Ok(Sample {
        min_ms: min,
        avg_ms: total / runs.max(1) as f64,
        tokens: res.token_count,
        text: res.text,
    })
}

/// Index of the first differing char, or `None` when the two texts are identical.
fn first_diff(a: &str, b: &str) -> Option<usize> {
    a.chars().zip(b.chars()).position(|(x, y)| x != y)
}

fn label(path: &Path, stem: bool) -> String {
    let name = if stem {
        path.file_stem()
    } else {
        path.file_name()
    };
    name.and_then(|s| s.to_str()).unwrap_or("?").to_string()
}

fn main() -> Result<()> {
    let opts = parse_args()?;
    std::env::set_var("OCR_VERBOSE", "1");

    println!(
        "model: {}   images: {}   runs: {}   backends: {}",
        opts.model_root.display(),
        opts.images.len(),
        opts.runs,
        opts.backends.iter().map(|b| b.as_str()).collect::<Vec<_>>().join(",")
    );
    println!();
    println!("{:<26} {:<10} {:>9} {:>9} {:>7} {:>9}", "image", "backend", "min_ms", "avg_ms", "tokens", "tok/s");

    let mut results: Vec<Vec<Sample>> = Vec::new();
    for &backend in &opts.backends {
        let cfg = make_config(&opts, backend);
        let mut be = create_backend(&cfg)
            .map_err(|e| anyhow::anyhow!("failed to create backend '{}': {}", backend.as_str(), e))?;
        let mut per_image = Vec::new();
        for image in &opts.images {
            let s = bench_one(&mut be, &cfg, image, opts.runs)?;
            println!(
                "{:<26} {:<10} {:>9.1} {:>9.1} {:>7} {:>9.1}",
                label(image, false),
                backend.as_str(),
                s.min_ms,
                s.avg_ms,
                s.tokens,
                s.tokens as f64 / (s.avg_ms / 1000.0).max(1e-6)
            );
            per_image.push(s);
        }
        if let Some(dir) = &opts.save_text {
            std::fs::create_dir_all(dir)?;
            for (image, s) in opts.images.iter().zip(&per_image) {
                std::fs::write(dir.join(format!("{}.{}.md", label(image, true), backend.as_str())), s.text.trim())?;
            }
        }
        results.push(per_image);
        println!();
    }

    if opts.batch {
        println!(
            "=== concurrent batch: one infer_batch() call for all {} images ===",
            opts.images.len()
        );
        println!(
            "{:<12} {:>9} {:>9} {:>8} {:>9} {:>8} {}",
            "backend", "min_ms", "avg_ms", "tokens", "tok/s", "vs_seq", "agreement_with_sequential"
        );
        for (bi, &backend) in opts.backends.iter().enumerate() {
            let cfg = make_config(&opts, backend);
            let mut be = create_backend(&cfg)
                .map_err(|e| anyhow::anyhow!("failed to create backend '{}': {}", backend.as_str(), e))?;
            // Warmup: model load, KV slot growth and CUDA graph capture.
            be.infer_batch(&cfg.model_root, &opts.images, cfg.min_pixels, cfg.max_pixels)?;
            let (mut total, mut min) = (0f64, f64::INFINITY);
            let mut last = None;
            for _ in 0..opts.runs {
                let t = Instant::now();
                let out = be.infer_batch(&cfg.model_root, &opts.images, cfg.min_pixels, cfg.max_pixels)?;
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                total += ms;
                min = min.min(ms);
                last = Some(out);
            }
            let out = last.unwrap_or_default();
            if let Some(dir) = &opts.save_text {
                // Batch results go in a sibling directory: they are the same images as the
                // sequential run above and the comparison of the two is the point of --batch.
                let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("out");
                let bdir = dir.with_file_name(format!("{}_batch", name));
                std::fs::create_dir_all(&bdir)?;
                for (image, b) in opts.images.iter().zip(&out) {
                    std::fs::write(bdir.join(format!("{}.{}.md", label(image, true), backend.as_str())), b.text.trim())?;
                }
            }
            let tokens: usize = out.iter().map(|r| r.token_count.saturating_sub(1)).sum();
            let avg = total / opts.runs.max(1) as f64;
            let seq_total: f64 = results[bi].iter().map(|s| s.avg_ms).sum();
            let agree = out.iter().zip(&results[bi]).filter(|(b, s)| b.text == s.text).count();
            println!(
                "{:<12} {:>9.1} {:>9.1} {:>8} {:>9.1} {:>7.2}x {} of {}",
                backend.as_str(),
                min,
                avg,
                tokens,
                tokens as f64 / (avg / 1000.0).max(1e-6),
                seq_total / avg.max(1e-6),
                agree,
                opts.images.len()
            );
        }
        println!();
    }

    let ref_be = opts.backends[0].as_str();
    for (bi, &backend) in opts.backends.iter().enumerate().skip(1) {
        println!("=== {} vs {} ===", backend.as_str(), ref_be);
        println!("{:<26} {:>10} {:>10} {:>9} {:>12}", "image", "ref_avg", "avg", "speedup", "output");
        let (mut ref_sum, mut b_sum, mut agree) = (0f64, 0f64, 0usize);
        for (image, (r, b)) in opts.images.iter().zip(results[0].iter().zip(&results[bi])) {
            let name = label(image, true);
            ref_sum += r.avg_ms;
            b_sum += b.avg_ms;
            let verdict = match first_diff(&r.text, &b.text) {
                None => {
                    agree += 1;
                    "identical".to_string()
                }
                Some(i) => format!("DIFF at char {}", i),
            };
            println!(
                "{:<26} {:>9.1}m {:>9.1}m {:>8.2}x {:>12}",
                name, r.avg_ms, b.avg_ms, r.avg_ms / b.avg_ms.max(1e-6), verdict
            );
        }
        println!(
            "{:<26} {:>9.1}m {:>9.1}m {:>8.2}x {:>12}",
            "TOTAL",
            ref_sum,
            b_sum,
            ref_sum / b_sum.max(1e-6),
            format!("{} of {}", agree, opts.images.len())
        );
        println!();
    }

    Ok(())
}
