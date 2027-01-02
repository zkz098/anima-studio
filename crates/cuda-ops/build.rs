use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const BW_SOURCES: [&str; 15] = [
    "csrc/bw/bw_attn.cu",
    "csrc/bw/bw_common.cu",
    "csrc/bw/bw_cudnn.cu",
    "csrc/bw/bw_dit_fused.cu",
    "csrc/bw/bw_fbcache.cu",
    "csrc/bw/bw_fused_norm.cu",
    "csrc/bw/bw_moss.cu",
    "csrc/bw/bw_moss_fused.cu",
    "csrc/bw/bw_mxfp8.cu",
    "csrc/bw/bw_nvfp4_adaln.cu",
    "csrc/bw/bw_nvfp4_gelu.cu",
    "csrc/bw/bw_quantize.cu",
    "csrc/bw/bw_runtime.cu",
    "csrc/bw/bw_vae.cu",
    "csrc/bw/bw_vae_nhwc.cu",
];
const BW_HEADERS: [&str; 3] = [
    "csrc/bw/bw_common.cuh",
    "csrc/bw/bw_moss.cuh",
    "csrc/anima_ops_api.h",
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
    is_windows: bool,
    out_dir: PathBuf,
    cuda_home: String,
    nvcc: PathBuf,
    ccbin: Option<String>,
    arch: String,
    bw_arch: String,
    werror: bool,
    ptxas_v: bool,
    force_all: bool,
}

impl BuildConfig {
    fn from_env() -> Self {
        let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
        let cuda_home = env::var("CUDA_HOME")
            .or_else(|_| env::var("CUDA_PATH"))
            .unwrap_or_else(|_| {
                if is_windows {
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5".to_string()
                } else {
                    "/usr/local/cuda".to_string()
                }
            });
        let nvcc = resolve_nvcc(&cuda_home, is_windows);

        let ccbin = env::var("NVCC_CCBIN").ok().or_else(|| {
            if is_windows {
                None
            } else {
                Path::new("/usr/bin/g++-15")
                    .exists()
                    .then(|| "/usr/bin/g++-15".to_string())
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
        let stamp_val = format!("v5|{is_windows}|{arch}|{bw_arch}|{ccbin:?}|{werror}|{ptxas_v}");
        let prev_stamp = fs::read_to_string(&stamp_path).ok();
        let force_all = prev_stamp.as_deref() != Some(stamp_val.as_str());
        if force_all {
            fs::write(&stamp_path, &stamp_val).expect("failed to write build_stamp.txt");
        }

        Self {
            is_windows,
            out_dir,
            cuda_home,
            nvcc,
            ccbin,
            arch,
            bw_arch,
            werror,
            ptxas_v,
            force_all,
        }
    }

    fn obj_ext(&self) -> &'static str {
        if self.is_windows { "obj" } else { "o" }
    }

    fn static_lib_name(&self) -> &'static str {
        if self.is_windows {
            "anima_blackwell_ops.lib"
        } else {
            "libanima_blackwell_ops.a"
        }
    }
}

fn resolve_nvcc(cuda_home: &str, is_windows: bool) -> PathBuf {
    let nvcc_name = if is_windows { "nvcc.exe" } else { "nvcc" };
    let primary = Path::new(cuda_home).join("bin").join(nvcc_name);
    if primary.exists() {
        return primary;
    }
    if is_windows {
        let x64 = Path::new(cuda_home).join("bin").join("x64").join(nvcc_name);
        if x64.exists() {
            return x64;
        }
    }
    PathBuf::from(nvcc_name)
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
    for f in SAGE_HEADERS {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    for var in [
        "NVCC_CCBIN",
        "CUDA_HOME",
        "CUDA_PATH",
        "ANIMA_CUDA_ARCH",
        "ANIMA_BW_ARCH",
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
    let bw_host_flags = if cfg.is_windows {
        if cfg.werror {
            "/MD,/W3,/Zc:preprocessor,/WX"
        } else {
            "/MD,/W3,/Zc:preprocessor"
        }
    } else if cfg.werror {
        "-fPIC,-Wall,-Wextra,-Wno-unused-parameter,-Wreorder,-Wformat=2,-Werror"
    } else {
        "-fPIC,-Wall,-Wextra,-Wno-unused-parameter,-Wreorder,-Wformat=2"
    };
    let mut cmd = Command::new(&cfg.nvcc);
    if cfg.is_windows {
        cmd.arg("-allow-unsupported-compiler");
    }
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
    let ext = cfg.obj_ext();
    let bw_objs: Vec<(&str, PathBuf)> = BW_SOURCES
        .iter()
        .map(|src| {
            let stem = Path::new(src)
                .file_stem()
                .expect("valid filename")
                .to_string_lossy();
            (*src, cfg.out_dir.join(format!("{stem}.{ext}")))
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

fn compile_sage_source(cfg: &BuildConfig) -> (PathBuf, bool) {
    let sage_obj = cfg.out_dir.join(format!("sage_api_bf16.{}", cfg.obj_ext()));
    let mut deps: Vec<&Path> = Vec::with_capacity(1 + SAGE_HEADERS.len());
    deps.push(Path::new("build.rs"));
    deps.extend(SAGE_HEADERS.iter().map(Path::new));
    if !needs_rebuild(&sage_obj, &deps, cfg.force_all) {
        return (sage_obj, false);
    }

    let sage_host_flags = if cfg.is_windows {
        "/MD,/W3,/Zc:preprocessor"
    } else {
        "-fPIC,-Wall,-Wno-unused-parameter,-Wno-sign-compare"
    };

    let mut cmd = Command::new(&cfg.nvcc);
    if cfg.is_windows {
        cmd.arg("-allow-unsupported-compiler");
    }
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
        .arg(sage_host_flags)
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

fn archive_static_lib(cfg: &BuildConfig, obj_paths: &[PathBuf]) {
    let lib_path = cfg.out_dir.join(cfg.static_lib_name());
    if cfg.is_windows {
        let mut cmd = Command::new("lib.exe");
        cmd.arg("/NOLOGO")
            .arg(format!("/OUT:{}", lib_path.display()));
        for obj in obj_paths {
            cmd.arg(obj);
        }
        let status = match cmd.status() {
            Ok(status) => status,
            Err(_) => {
                let mut fallback = Command::new("llvm-lib");
                fallback
                    .arg("/NOLOGO")
                    .arg(format!("/OUT:{}", lib_path.display()));
                for obj in obj_paths {
                    fallback.arg(obj);
                }
                fallback
                    .status()
                    .expect("failed to invoke lib.exe or llvm-lib")
            }
        };
        if !status.success() {
            panic!("archiver failed creating {}", lib_path.display());
        }
        return;
    }

    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in obj_paths {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to invoke ar");
    if !ar_status.success() {
        panic!("ar failed creating {}", lib_path.display());
    }
}

fn emit_link_directives(cfg: &BuildConfig) {
    println!("cargo:rustc-link-search=native={}", cfg.out_dir.display());
    if cfg.is_windows {
        println!("cargo:rustc-link-search=native={}/lib/x64", cfg.cuda_home);
        let lib_dir = Path::new(&cfg.cuda_home).join("lib");
        if lib_dir.exists() {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        }
        println!("cargo:rustc-link-lib=static=anima_blackwell_ops");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cuda");
        println!("cargo:rustc-link-lib=kernel32");
    } else {
        println!("cargo:rustc-link-search=native={}/lib64", cfg.cuda_home);
        let stubs_dir = format!("{}/lib64/stubs", cfg.cuda_home);
        if Path::new(&stubs_dir).join("libcuda.so").exists() {
            println!("cargo:rustc-link-search=native={stubs_dir}");
        }
        println!("cargo:rustc-link-lib=static=anima_blackwell_ops");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cuda");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=stdc++");
    }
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
    let (sage_obj, sage_rebuilt) = compile_sage_source(&cfg);

    let mut obj_paths = Vec::with_capacity(1 + bw_objs.len());
    obj_paths.extend(bw_objs);
    obj_paths.push(sage_obj);

    let lib_path = cfg.out_dir.join(cfg.static_lib_name());
    if bw_rebuilt || sage_rebuilt || !lib_path.exists() {
        archive_static_lib(&cfg, &obj_paths);
    }

    emit_link_directives(&cfg);
}
