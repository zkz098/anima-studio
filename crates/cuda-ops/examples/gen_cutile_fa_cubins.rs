use std::fs;
use std::path::Path;
use std::time::Instant;

use anima_cuda_ops::{compile_fmha_bhsd_aot_cubin, compile_fmha_bshd_aot_cubin};

type BoxResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn main() -> BoxResult<()> {
    let target_sm = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "sm_120".to_string());
    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("cubins")
        .join(&target_sm);
    fs::create_dir_all(&out_dir)?;

    let bm = 64usize;
    let bn = 64usize;
    let occ = Some(2i32);

    let sm_for_thread = target_sm.clone();
    let out_for_thread = out_dir.clone();
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || -> BoxResult<()> {
            let t_all = Instant::now();
            let mut total_bytes = 0usize;
            let mut count = 0usize;
            for layout in ["bshd", "bhsd"] {
                for d in [64usize, 128usize] {
                    for is_causal in [false, true] {
                        for even_k in [false, true] {
                            let c = u8::from(is_causal);
                            let e = u8::from(even_k);
                            let name = format!("{layout}_d{d}_c{c}_e{e}.cubin");
                            let t0 = Instant::now();
                            let cubin = match layout {
                                "bshd" => compile_fmha_bshd_aot_cubin(
                                    bm,
                                    bn,
                                    d,
                                    is_causal,
                                    even_k,
                                    occ,
                                    &sm_for_thread,
                                )?,
                                "bhsd" => compile_fmha_bhsd_aot_cubin(
                                    bm,
                                    bn,
                                    d,
                                    is_causal,
                                    even_k,
                                    occ,
                                    &sm_for_thread,
                                )?,
                                _ => unreachable!(),
                            };
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            let path = out_for_thread.join(&name);
                            fs::write(&path, &cubin)?;
                            total_bytes += cubin.len();
                            count += 1;
                            println!("generated {name:<24} {:>7} bytes ({ms:.1} ms)", cubin.len());
                        }
                    }
                }
            }
            println!(
                "done: {count} cubins, {total_bytes} bytes ({:.1} KiB) in {:.2}s -> {}",
                total_bytes as f64 / 1024.0,
                t_all.elapsed().as_secs_f64(),
                out_for_thread.display()
            );
            Ok(())
        })?
        .join()
        .expect("generator thread panicked")
}
