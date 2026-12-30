use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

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

const SAGE_SOURCE: &str = "csrc/sage/sage_api_bf16.cu";
const SAGE_HEADERS: [&str; 10] = [
    "csrc/sage/attn_utils.cuh",
    "csrc/sage/cp_async.cuh",
    "csrc/sage/math.cuh",
    "csrc/sage/mma.cuh",
    "csrc/sage/numeric_conversion.cuh",
    "csrc/sage/permuted_smem.cuh",
    "csrc/sage/qk_int_sv_f8_cuda_sm89.cuh",
    "csrc/sage/reduction_utils.cuh",
    "csrc/sage/sage_quant.cuh",
    "csrc/sage/sage_api_bf16.cu",
];

fn mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

fn needs_rebuild(obj: &Path, deps: &[&Path], force: bool) -> bool {
    if force {
        return true;
    }
    let Some(obj_mtime) = mtime(obj) else {
        return true;
    };
    deps.iter().any(|dep| match mtime(dep) {
        Some(dep_mtime) => dep_mtime > obj_mtime,
        None => true,
    })
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/blackwell_ops.cu");
    for src in FA2_SOURCES {
        println!("cargo:rerun-if-changed={src}");
    }
    for hdr in FA2_HEADERS {
        println!("cargo:rerun-if-changed={hdr}");
    }
    for f in SAGE_HEADERS {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=ANIMA_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=ANIMA_BW_ARCH");
    println!("cargo:rerun-if-env-changed=ANIMA_FA2_ARCH");
    println!("cargo:rerun-if-env-changed=ANIMA_CUTLASS_DIR");
    println!("cargo:rerun-if-env-changed=ANIMA_NVCC_WERROR");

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
    let bw_arch = env::var("ANIMA_BW_ARCH").unwrap_or_else(|_| {
        if arch == "sm_120" {
            "sm_120a".to_string()
        } else {
            arch.clone()
        }
    });
    let fa2_arch = env::var("ANIMA_FA2_ARCH").unwrap_or_else(|_| arch.clone());
    let cutlass_include = env::var("ANIMA_CUTLASS_DIR").unwrap_or_else(|_| {
        "/home/zkz098/.cudaforge/git/checkouts/cutlass-7d49e6c7e2f8896c/include".to_string()
    });
    if !Path::new(&cutlass_include).join("cutlass").exists() {
        panic!(
            "CUTLASS include directory not found at '{cutlass_include}'. Set ANIMA_CUTLASS_DIR to a valid CUTLASS include path."
        );
    }

    let werror = matches!(
        env::var("ANIMA_NVCC_WERROR").as_deref(),
        Ok("1" | "true" | "yes")
    );

    // Track build configuration changes in a stamp file to force rebuild only when flags change.
    let stamp_path = out_dir.join("build_stamp.txt");
    let stamp_val = format!("v2|{arch}|{bw_arch}|{fa2_arch}|{ccbin:?}|{cutlass_include}|{werror}");
    let prev_stamp = fs::read_to_string(&stamp_path).ok();
    let force_all = prev_stamp.as_deref() != Some(stamp_val.as_str());
    if force_all {
        fs::write(&stamp_path, &stamp_val).expect("failed to write build_stamp.txt");
    }

    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(1 + FA2_SOURCES.len());
    let mut any_rebuilt = false;

    // 1. Compile blackwell_ops.cu incrementally.
    let bw_obj = out_dir.join("blackwell_ops.o");
    if needs_rebuild(
        &bw_obj,
        &[Path::new("csrc/blackwell_ops.cu"), Path::new("build.rs")],
        force_all,
    ) {
        any_rebuilt = true;
        let bw_host_flags = if werror {
            "-fPIC,-Wall,-Wextra,-Wno-unused-parameter,-Wreorder,-Wformat=2,-Werror"
        } else {
            "-fPIC,-Wall,-Wextra,-Wno-unused-parameter,-Wreorder,-Wformat=2"
        };
        let mut cmd = Command::new(&nvcc);
        cmd.arg(format!("-arch={bw_arch}"))
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-std=c++17")
            .arg("-Xcompiler")
            .arg(bw_host_flags)
            .arg("-Xcudafe")
            .arg("--display_error_number")
            .arg("-Wext-lambda-captures-this")
            .arg("-Wdefault-stream-launch")
            .arg("-c")
            .arg("csrc/blackwell_ops.cu")
            .arg("-o")
            .arg(&bw_obj);
        if werror {
            cmd.arg("-Werror")
                .arg("default-stream-launch,ext-lambda-captures-this");
        }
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

    // 2. Compile only stale FA2 BF16 files with max concurrency = 2 to stay under 5 GiB RAM.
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

    let mut fa2_stale: Vec<(&str, PathBuf)> = Vec::new();
    for (src, obj_path) in &fa2_objs {
        let mut deps: Vec<&Path> = Vec::with_capacity(2 + FA2_HEADERS.len());
        deps.push(Path::new(src));
        deps.push(Path::new("build.rs"));
        for hdr in FA2_HEADERS {
            deps.push(Path::new(hdr));
        }
        if needs_rebuild(obj_path, &deps, force_all) {
            fa2_stale.push((*src, obj_path.clone()));
        }
    }

    if !fa2_stale.is_empty() {
        any_rebuilt = true;
        for chunk in fa2_stale.chunks(2) {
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
                                .arg("-fPIC,-Wall,-Wno-unused-parameter,-Wno-sign-compare")
                                .arg("-Xcudafe")
                                .arg("--display_error_number")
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
    }

    for (_, obj_path) in fa2_objs {
        obj_paths.push(obj_path);
    }

    // 3. Compile SageAttention 2++ (sm89/sm120 pure CUDA) incrementally.
    let sage_obj = out_dir.join("sage_api_bf16.o");
    {
        let mut deps: Vec<&Path> = Vec::with_capacity(1 + SAGE_HEADERS.len());
        deps.push(Path::new("build.rs"));
        for f in SAGE_HEADERS {
            deps.push(Path::new(f));
        }
        if needs_rebuild(&sage_obj, &deps, force_all) {
            any_rebuilt = true;
            let mut cmd = Command::new(&nvcc);
            cmd.arg(format!("-arch={arch}"))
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
                .arg("-fPIC,-Wall,-Wno-unused-parameter,-Wno-sign-compare")
                .arg("-Xcudafe")
                .arg("--display_error_number")
                .arg("-diag-suppress=174")
                .arg("-Icsrc/sage")
                .arg("-c")
                .arg(SAGE_SOURCE)
                .arg("-o")
                .arg(&sage_obj);
            if let Some(ref cc) = ccbin {
                cmd.arg("-ccbin").arg(cc);
            }
            let status = cmd
                .status()
                .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", nvcc.display()));
            if !status.success() {
                panic!("nvcc failed compiling {SAGE_SOURCE} with status {status}");
            }
        }
    }
    obj_paths.push(sage_obj);

    let lib_path = out_dir.join("libanima_blackwell_ops.a");
    if any_rebuilt || !lib_path.exists() {
        let mut ar_cmd = Command::new("ar");
        ar_cmd.arg("rcs").arg(&lib_path);
        for obj in &obj_paths {
            ar_cmd.arg(obj);
        }
        let ar_status = ar_cmd.status().expect("failed to invoke ar");
        if !ar_status.success() {
            panic!("ar failed creating libanima_blackwell_ops.a");
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    println!("cargo:rustc-link-lib=static=anima_blackwell_ops");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=stdc++");
}
