use std::fs;
use std::path::Path;
use std::time::Instant;

use anima_cuda_ops::{compile_fmha_bhsd_aot_cubin, compile_fmha_bshd_aot_cubin};

type BoxResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn compile_one(
    target_sm: &str,
    layout: &str,
    d: usize,
    is_causal: bool,
    even_k: bool,
) -> BoxResult<Vec<u8>> {
    let (bm, bn, occ) = (64usize, 64usize, Some(2i32));
    let cubin = match layout {
        "bshd" => compile_fmha_bshd_aot_cubin(bm, bn, d, is_causal, even_k, occ, target_sm)?,
        "bhsd" => compile_fmha_bhsd_aot_cubin(bm, bn, d, is_causal, even_k, occ, target_sm)?,
        _ => unreachable!(),
    };
    Ok(cubin)
}

fn generate_for_target(base_dir: &Path, target_sm: &str) -> BoxResult<()> {
    let out_dir = base_dir.join(target_sm);
    fs::create_dir_all(&out_dir)?;
    let t_all = Instant::now();
    let mut total_bytes = 0usize;
    let mut count = 0usize;
    for layout in ["bshd", "bhsd"] {
        for d in [64usize, 128usize] {
            for is_causal in [false, true] {
                for even_k in [false, true] {
                    let name = format!(
                        "{layout}_d{d}_c{}_e{}.cubin",
                        u8::from(is_causal),
                        u8::from(even_k)
                    );
                    let t0 = Instant::now();
                    let cubin = compile_one(target_sm, layout, d, is_causal, even_k)?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    fs::write(out_dir.join(&name), &cubin)?;
                    total_bytes += cubin.len();
                    count += 1;
                    println!(
                        "[{target_sm}] generated {name:<24} {:>7} bytes ({ms:.1} ms)",
                        cubin.len()
                    );
                }
            }
        }
    }
    println!(
        "[{target_sm}] done: {count} cubins, {total_bytes} bytes ({:.1} KiB) in {:.2}s -> {}",
        total_bytes as f64 / 1024.0,
        t_all.elapsed().as_secs_f64(),
        out_dir.display()
    );
    Ok(())
}

fn main() -> BoxResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let targets = if args.is_empty() {
        vec![
            "sm_80".to_string(),
            "sm_89".to_string(),
            "sm_120".to_string(),
        ]
    } else {
        args
    };
    let base_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("cubins");

    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || -> BoxResult<()> {
            for target_sm in &targets {
                generate_for_target(&base_dir, target_sm)?;
            }
            Ok(())
        })?
        .join()
        .expect("generator thread panicked")
}
