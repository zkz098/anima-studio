use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const FA2_SOURCES: [&str; 5] = [
    "csrc/fa2/flash_api_bf16.cu",
    "csrc/fa2/flash_fwd_hdim64_bf16_sm80.cu",
    "csrc/fa2/flash_fwd_hdim128_bf16_sm80.cu",
    "csrc/fa2/flash_fwd_hdim64_bf16_causal_sm80.cu",
    "csrc/fa2/flash_fwd_hdim128_bf16_causal_sm80.cu",
];

const FA2_HEADERS: [&str; 18] = [
    "csrc/fa2/alibi.h",
    "csrc/fa2/block_info.h",
    "csrc/fa2/dropout.h",
    "csrc/fa2/error.h",
    "csrc/fa2/flash.h",
    "csrc/fa2/flash_fwd_kernel.h",
    "csrc/fa2/flash_fwd_launch_template.h",
    "csrc/fa2/hardware_info.h",
    "csrc/fa2/kernel_helpers.h",
    "csrc/fa2/kernel_traits.h",
    "csrc/fa2/kernel_traits_sm90.h",
    "csrc/fa2/kernels.h",
    "csrc/fa2/mask.h",
    "csrc/fa2/philox.cuh",
    "csrc/fa2/rotary.h",
    "csrc/fa2/softmax.h",
    "csrc/fa2/static_switch.h",
    "csrc/fa2/utils.h",
];

fn main() {
    println!("cargo:rerun-if-changed=csrc/blackwell_ops.cu");
    for src in FA2_SOURCES {
        println!("cargo:rerun-if-changed={src}");
    }
    for hdr in FA2_HEADERS {
        println!("cargo:rerun-if-changed={hdr}");
    }
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=ANIMA_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=ANIMA_FA2_ARCH");
    println!("cargo:rerun-if-env-changed=ANIMA_CUTLASS_DIR");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc_candidate = Path::new(&cuda_home).join("bin/nvcc");
    let nvcc = if nvcc_candidate.exists() {
        nvcc_candidate
    } else {
        PathBuf::from("nvcc")
    };

    let ccbin = env::var("NVCC_CCBIN").ok().or_else(|| {
        if Path::new("/usr/bin/g++-15").exists() {
            Some("/usr/bin/g++-15".to_string())
        } else {
            None
        }
    });

    let arch = env::var("ANIMA_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let fa2_arch = env::var("ANIMA_FA2_ARCH").unwrap_or_else(|_| arch.clone());
    let cutlass_include = env::var("ANIMA_CUTLASS_DIR").unwrap_or_else(|_| {
        "/home/zkz098/.cudaforge/git/checkouts/cutlass-7d49e6c7e2f8896c/include".to_string()
    });
    if !Path::new(&cutlass_include).join("cutlass").exists() {
        panic!(
            "CUTLASS include directory not found at '{cutlass_include}'. Set ANIMA_CUTLASS_DIR to a valid CUTLASS include path."
        );
    }

    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(1 + FA2_SOURCES.len());

    // 1. Compile blackwell_ops.cu
    let bw_obj = out_dir.join("blackwell_ops.o");
    {
        let mut cmd = Command::new(&nvcc);
        cmd.arg(format!("-arch={arch}"))
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-std=c++17")
            .arg("--compiler-options")
            .arg("-fPIC")
            .arg("-c")
            .arg("csrc/blackwell_ops.cu")
            .arg("-o")
            .arg(&bw_obj);
        if let Some(ref cc) = ccbin {
            cmd.arg("-ccbin").arg(cc);
        }
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", nvcc.display()));
        if !status.success() {
            panic!("nvcc failed compiling csrc/blackwell_ops.cu with status {status}");
        }
    }
    obj_paths.push(bw_obj);

    // 2. Compile the 5 FA2 BF16 files with max concurrency = 2 to stay comfortably under 5 GiB RAM.
    let fa2_objs: Vec<(&str, PathBuf)> = FA2_SOURCES
        .iter()
        .map(|src| {
            let stem = Path::new(src)
                .file_stem()
                .expect("valid filename")
                .to_string_lossy();
            (*src, out_dir.join(format!("{stem}.o")))
        })
        .collect();

    for chunk in fa2_objs.chunks(2) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|(src, obj_path)| {
                    let nvcc = &nvcc;
                    let ccbin = &ccbin;
                    let fa2_arch = &fa2_arch;
                    let cutlass_include = &cutlass_include;
                    scope.spawn(move || {
                        let mut cmd = Command::new(nvcc);
                        cmd.arg(format!("-arch={fa2_arch}"))
                            .arg("-O3")
                            .arg("--use_fast_math")
                            .arg("-std=c++17")
                            .arg("-U__CUDA_NO_HALF_OPERATORS__")
                            .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
                            .arg("-U__CUDA_NO_HALF2_OPERATORS__")
                            .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                            .arg("--expt-relaxed-constexpr")
                            .arg("--expt-extended-lambda")
                            .arg("-Xcompiler")
                            .arg("-fPIC")
                            .arg("-Icsrc/fa2")
                            .arg(format!("-I{cutlass_include}"))
                            .arg("-c")
                            .arg(src)
                            .arg("-o")
                            .arg(obj_path);
                        if let Some(ref cc) = *ccbin {
                            cmd.arg("-ccbin").arg(cc);
                        }
                        let status = cmd.status().unwrap_or_else(|e| {
                            panic!("failed to invoke nvcc ({}): {e}", nvcc.display())
                        });
                        if !status.success() {
                            panic!("nvcc failed compiling {src} with status {status}");
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle.join().expect("nvcc worker thread panicked");
            }
        });
    }

    for (_, obj_path) in fa2_objs {
        obj_paths.push(obj_path);
    }

    let lib_path = out_dir.join("libanima_blackwell_ops.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in &obj_paths {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to invoke ar");
    if !ar_status.success() {
        panic!("ar failed creating libanima_blackwell_ops.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    println!("cargo:rustc-link-lib=static=anima_blackwell_ops");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
