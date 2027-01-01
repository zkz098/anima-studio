use std::fs;
use std::path::Path;
use std::time::Instant;

use anima_cuda_ops::{compile_fmha_bhsd_aot_cubin_for_host, compile_fmha_bshd_aot_cubin_for_host};

type BoxResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn compile_one(
    target_sm: &str,
    host_os: &str,
    layout: &str,
    d: usize,
    is_causal: bool,
    even_k: bool,
) -> BoxResult<Vec<u8>> {
    let (bm, bn, occ) = (64usize, 64usize, Some(2i32));
    let cubin = match layout {
        "bshd" => compile_fmha_bshd_aot_cubin_for_host(
            bm, bn, d, is_causal, even_k, occ, target_sm, host_os, "x86_64",
        )?,
        "bhsd" => compile_fmha_bhsd_aot_cubin_for_host(
            bm, bn, d, is_causal, even_k, occ, target_sm, host_os, "x86_64",
        )?,
        _ => unreachable!(),
    };
    Ok(cubin)
}

fn generate_for_target(base_dir: &Path, target_sm: &str, host_os: &str) -> BoxResult<()> {
    let out_dir = match host_os {
        "windows" => base_dir.join("win_x64").join(target_sm),
        "linux" => base_dir.join(target_sm),
        other => return Err(format!("unsupported host_os: {other}").into()),
    };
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
                    let cubin = compile_one(target_sm, host_os, layout, d, is_causal, even_k)?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    fs::write(out_dir.join(&name), &cubin)?;
                    total_bytes += cubin.len();
                    count += 1;
                    println!(
                        "[{host_os}/{target_sm}] generated {name:<24} {:>7} bytes ({ms:.1} ms)",
                        cubin.len()
                    );
                }
            }
        }
    }
    println!(
        "[{host_os}/{target_sm}] done: {count} cubins, {total_bytes} bytes ({:.1} KiB) in {:.2}s -> {}",
        total_bytes as f64 / 1024.0,
        t_all.elapsed().as_secs_f64(),
        out_dir.display()
    );
    Ok(())
}

fn parse_args() -> (Vec<String>, Vec<String>) {
    let mut host_os_list: Vec<String> = Vec::new();
    let mut targets: Vec<String> = Vec::new();
    for arg in std::env::args().skip(1) {
        if let Some(val) = arg.strip_prefix("--host-os=") {
            match val {
                "all" => {
                    host_os_list.push("linux".to_string());
                    host_os_list.push("windows".to_string());
                }
                other => host_os_list.push(other.to_string()),
            }
        } else {
            targets.push(arg);
        }
    }
    if host_os_list.is_empty() {
        host_os_list = vec!["linux".to_string(), "windows".to_string()];
    }
    if targets.is_empty() {
        targets = vec![
            "sm_80".to_string(),
            "sm_89".to_string(),
            "sm_120".to_string(),
        ];
    }
    (host_os_list, targets)
}

fn main() -> BoxResult<()> {
    let (host_os_list, targets) = parse_args();
    let base_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("cubins");

    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || -> BoxResult<()> {
            for host_os in &host_os_list {
                for target_sm in &targets {
                    generate_for_target(&base_dir, target_sm, host_os)?;
                }
            }
            Ok(())
        })?
        .join()
        .expect("generator thread panicked")
}
