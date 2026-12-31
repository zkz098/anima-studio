use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const BW_SOURCES: [&str; 10] = [
    "csrc/bw/bw_attn.cu",
    "csrc/bw/bw_common.cu",
    "csrc/bw/bw_cudnn.cu",
    "csrc/bw/bw_fbcache.cu",
    "csrc/bw/bw_fused_norm.cu",
    "csrc/bw/bw_mxfp8.cu",
    "csrc/bw/bw_nvfp4_adaln.cu",
    "csrc/bw/bw_nvfp4_gelu.cu",
    "csrc/bw/bw_runtime.cu",
    "csrc/bw/bw_vae.cu",
];
const BW_HEADERS: [&str; 2] = ["csrc/bw/bw_common.cuh", "csrc/anima_ops_api.h"];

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

struct BuildConfig {
    out_dir: PathBuf,
    cuda_home: String,
    nvcc: PathBuf,
    ccbin: Option<String>,
    arch: String,
    bw_arch: String,
    fa2_arch: String,
    cutlass_include: String,
    werror: bool,
    ptxas_v: bool,
    force_all: bool,
}

impl BuildConfig {
    fn from_env() -> Self {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
        let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
        let nvcc_candidate = Path::new(&cuda_home).join("bin/nvcc");
        let nvcc = if nvcc_candidate.exists() {
            nvcc_candidate
        } else {
            PathBuf::from("nvcc")
        };

        let ccbin = env::var("NVCC_CCBIN").ok().or_else(|| {
            Path::new("/usr/bin/g++-15")
                .exists()
                .then(|| "/usr/bin/g++-15".to_string())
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
        let ptxas_v = matches!(
            env::var("ANIMA_NVCC_PTXAS_V").as_deref(),
            Ok("1" | "true" | "yes")
        );

        // Track build configuration changes in a stamp file to force rebuild only when flags change.
        let stamp_path = out_dir.join("build_stamp.txt");
        let stamp_val = format!(
            "v2|{arch}|{bw_arch}|{fa2_arch}|{ccbin:?}|{cutlass_include}|{werror}|{ptxas_v}"
        );
        let prev_stamp = fs::read_to_string(&stamp_path).ok();
        let force_all = prev_stamp.as_deref() != Some(stamp_val.as_str());
        if force_all {
            fs::write(&stamp_path, &stamp_val).expect("failed to write build_stamp.txt");
        }

        Self {
            out_dir,
            cuda_home,
            nvcc,
            ccbin,
            arch,
            bw_arch,
            fa2_arch,
            cutlass_include,
            werror,
            ptxas_v,
            force_all,
        }
    }
}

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

fn emit_rerun_directives() {
    for src in BW_SOURCES {
        println!("cargo:rerun-if-changed={src}");
    }
    for hdr in BW_HEADERS {
        println!("cargo:rerun-if-changed={hdr}");
    }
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
    for var in [
        "NVCC_CCBIN",
        "CUDA_HOME",
        "ANIMA_CUDA_ARCH",
        "ANIMA_BW_ARCH",
        "ANIMA_FA2_ARCH",
        "ANIMA_CUTLASS_DIR",
        "ANIMA_NVCC_WERROR",
        "ANIMA_NVCC_PTXAS_V",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
}

fn run_nvcc(cfg: &BuildConfig, mut cmd: Command, src: &str) {
    if let Some(ref cc) = cfg.ccbin {
        cmd.arg("-ccbin").arg(cc);
    }
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", cfg.nvcc.display()));
    if !status.success() {
        panic!("nvcc failed compiling {src} with status {status}");
    }
}

fn compile_single_bw(cfg: &BuildConfig, src: &str, obj_path: &Path) {
    let bw_host_flags = if cfg.werror {
        "-fPIC,-Wall,-Wextra,-Wno-unused-parameter,-Wreorder,-Wformat=2,-Werror"
    } else {
        "-fPIC,-Wall,-Wextra,-Wno-unused-parameter,-Wreorder,-Wformat=2"
    };
    let mut cmd = Command::new(&cfg.nvcc);
    cmd.arg(format!("-arch={}", cfg.bw_arch))
        .arg("-O3")
        .arg("--use_fast_math")
        .arg("-std=c++17")
        .arg("-Xcompiler")
        .arg(bw_host_flags)
        .arg("-Xcudafe")
        .arg("--display_error_number")
        .arg("-Wext-lambda-captures-this")
        .arg("-Wdefault-stream-launch")
        .arg("-Icsrc/bw")
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(obj_path);
    if cfg.werror {
        cmd.arg("-Werror")
            .arg("default-stream-launch,ext-lambda-captures-this");
    }
    if cfg.ptxas_v {
        cmd.arg("-Xptxas=-v");
    }
    run_nvcc(cfg, cmd, src);
}

fn compile_blackwell_ops(cfg: &BuildConfig) -> (Vec<PathBuf>, bool) {
    let bw_objs: Vec<(&str, PathBuf)> = BW_SOURCES
        .iter()
        .map(|src| {
            let stem = Path::new(src)
                .file_stem()
                .expect("valid filename")
                .to_string_lossy();
            (*src, cfg.out_dir.join(format!("{stem}.o")))
        })
        .collect();

    let bw_stale: Vec<(&str, PathBuf)> = bw_objs
        .iter()
        .filter(|(src, obj_path)| {
            let mut deps: Vec<&Path> = Vec::with_capacity(2 + BW_HEADERS.len());
            deps.push(Path::new(src));
            deps.push(Path::new("build.rs"));
            deps.extend(BW_HEADERS.iter().map(Path::new));
            needs_rebuild(obj_path, &deps, cfg.force_all)
        })
        .map(|(src, obj_path)| (*src, obj_path.clone()))
        .collect();

    let rebuilt = !bw_stale.is_empty();
    for chunk in bw_stale.chunks(4) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|(src, obj_path)| scope.spawn(move || compile_single_bw(cfg, src, obj_path)))
                .collect();
            for handle in handles {
                handle.join().expect("nvcc worker thread panicked");
            }
        });
    }

    (bw_objs.into_iter().map(|(_, obj)| obj).collect(), rebuilt)
}

fn compile_single_fa2(cfg: &BuildConfig, src: &str, obj_path: &Path) {
    let mut cmd = Command::new(&cfg.nvcc);
    cmd.arg(format!("-arch={}", cfg.fa2_arch))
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
        .arg(format!("-I{}", cfg.cutlass_include))
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(obj_path);
    run_nvcc(cfg, cmd, src);
}

fn compile_fa2_sources(cfg: &BuildConfig) -> (Vec<PathBuf>, bool) {
    let fa2_objs: Vec<(&str, PathBuf)> = FA2_SOURCES
        .iter()
        .map(|src| {
            let stem = Path::new(src)
                .file_stem()
                .expect("valid filename")
                .to_string_lossy();
            (*src, cfg.out_dir.join(format!("{stem}.o")))
        })
        .collect();

    let fa2_stale: Vec<(&str, PathBuf)> = fa2_objs
        .iter()
        .filter(|(src, obj_path)| {
            let mut deps: Vec<&Path> = Vec::with_capacity(2 + FA2_HEADERS.len());
            deps.push(Path::new(src));
            deps.push(Path::new("build.rs"));
            deps.extend(FA2_HEADERS.iter().map(Path::new));
            needs_rebuild(obj_path, &deps, cfg.force_all)
        })
        .map(|(src, obj_path)| (*src, obj_path.clone()))
        .collect();

    let rebuilt = !fa2_stale.is_empty();
    // Compile only stale FA2 BF16 files with max concurrency = 2 to stay under 5 GiB RAM.
    for chunk in fa2_stale.chunks(2) {
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|(src, obj_path)| scope.spawn(move || compile_single_fa2(cfg, src, obj_path)))
                .collect();
            for handle in handles {
                handle.join().expect("nvcc worker thread panicked");
            }
        });
    }

    (fa2_objs.into_iter().map(|(_, obj)| obj).collect(), rebuilt)
}

fn compile_sage_source(cfg: &BuildConfig) -> (PathBuf, bool) {
    let sage_obj = cfg.out_dir.join("sage_api_bf16.o");
    let mut deps: Vec<&Path> = Vec::with_capacity(1 + SAGE_HEADERS.len());
    deps.push(Path::new("build.rs"));
    deps.extend(SAGE_HEADERS.iter().map(Path::new));
    if !needs_rebuild(&sage_obj, &deps, cfg.force_all) {
        return (sage_obj, false);
    }

    let mut cmd = Command::new(&cfg.nvcc);
    cmd.arg(format!("-arch={}", cfg.arch))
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
    run_nvcc(cfg, cmd, SAGE_SOURCE);
    (sage_obj, true)
}

fn archive_static_lib(out_dir: &Path, obj_paths: &[PathBuf]) {
    let lib_path = out_dir.join("libanima_blackwell_ops.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in obj_paths {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to invoke ar");
    if !ar_status.success() {
        panic!("ar failed creating libanima_blackwell_ops.a");
    }
}

fn emit_link_directives(out_dir: &Path, cuda_home: &str) {
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    println!("cargo:rustc-link-lib=static=anima_blackwell_ops");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=stdc++");
}

fn generate_ffi_bindings(out_dir: &Path) {
    let bindings = bindgen::Builder::default()
        .header("csrc/anima_ops_api.h")
        .allowlist_function("anima_.*")
        .layout_tests(false)
        .generate_comments(false)
        .rust_target(
            bindgen::RustTarget::stable(85, 0).unwrap_or_else(|_| panic!("invalid rust target")),
        )
        .rust_edition(bindgen::RustEdition::Edition2024)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("failed to generate bindgen FFI bindings from csrc/anima_ops_api.h");
    bindings
        .write_to_file(out_dir.join("anima_ops_bindings.rs"))
        .expect("failed to write anima_ops_bindings.rs");
}

fn main() {
    emit_rerun_directives();
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let cfg = BuildConfig::from_env();
    generate_ffi_bindings(&cfg.out_dir);
    let (bw_objs, bw_rebuilt) = compile_blackwell_ops(&cfg);
    let (fa2_objs, fa2_rebuilt) = compile_fa2_sources(&cfg);
    let (sage_obj, sage_rebuilt) = compile_sage_source(&cfg);

    let mut obj_paths = Vec::with_capacity(1 + bw_objs.len() + fa2_objs.len());
    obj_paths.extend(bw_objs);
    obj_paths.extend(fa2_objs);
    obj_paths.push(sage_obj);

    let lib_path = cfg.out_dir.join("libanima_blackwell_ops.a");
    if bw_rebuilt || fa2_rebuilt || sage_rebuilt || !lib_path.exists() {
        archive_static_lib(&cfg.out_dir, &obj_paths);
    }

    emit_link_directives(&cfg.out_dir, &cfg.cuda_home);
}
