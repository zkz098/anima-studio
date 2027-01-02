use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const CUDA_SOURCES: [&str; 3] = [
    "csrc/tensor_rt.cu",
    "csrc/tensor_ops.cu",
    "csrc/tensor_ops_nn.cu",
];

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

fn compile_cuda_source(
    src: &str,
    out_dir: &Path,
    nvcc: &Path,
    ccbin: Option<&str>,
    gencode: &str,
    is_windows: bool,
) -> PathBuf {
    let stem = Path::new(src)
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("valid cuda source stem");
    let obj_ext = if is_windows { "obj" } else { "o" };
    let obj_path = out_dir.join(format!("{stem}.{obj_ext}"));

    let mut cmd = Command::new(nvcc);
    cmd.arg("-c").arg(src).arg("-o").arg(&obj_path);
    cmd.arg("-std=c++17")
        .arg("-O3")
        .arg("--ftz=true")
        .arg("--prec-div=false")
        .arg("--prec-sqrt=false")
        .arg("-Icsrc");
    cmd.arg("-gencode").arg(gencode);
    if let Some(cc) = ccbin {
        cmd.arg("-ccbin").arg(cc);
    }
    if is_windows {
        let crt_flag = env::var("CARGO_CFG_TARGET_FEATURE")
            .ok()
            .filter(|f| f.split(',').any(|item| item == "crt-static"))
            .map_or("/MD", |_| "/MT");
        cmd.arg("-Xcompiler").arg(crt_flag);
    } else {
        cmd.arg("-Xcompiler").arg("-fPIC");
    }

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc ({}): {e}", nvcc.display()));
    if !status.success() {
        panic!("nvcc failed compiling {src}");
    }
    obj_path
}

fn archive_static_lib(out_dir: &Path, obj_paths: &[PathBuf], is_windows: bool) {
    let lib_name = if is_windows {
        "anima_tensor_rt.lib"
    } else {
        "libanima_tensor_rt.a"
    };
    let lib_path = out_dir.join(lib_name);

    if is_windows {
        let mut cmd = Command::new("lib.exe");
        cmd.arg(format!("/OUT:{}", lib_path.display()));
        for obj in obj_paths {
            cmd.arg(obj);
        }
        let status = match cmd.status() {
            Ok(s) => s,
            Err(_) => {
                let mut lcmd = Command::new("llvm-lib");
                lcmd.arg(format!("/OUT:{}", lib_path.display()));
                for obj in obj_paths {
                    lcmd.arg(obj);
                }
                lcmd.status().expect("failed to invoke lib.exe or llvm-lib")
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
    let status = ar_cmd.status().expect("failed to invoke ar");
    if !status.success() {
        panic!("ar failed creating {}", lib_path.display());
    }
}

fn emit_link_directives(out_dir: &Path, cuda_home: &str, is_windows: bool) {
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if is_windows {
        println!("cargo:rustc-link-search=native={cuda_home}/lib/x64");
        let lib_dir = Path::new(cuda_home).join("lib");
        if lib_dir.exists() {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        }
        println!("cargo:rustc-link-lib=static=anima_tensor_rt");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cudart");
    } else {
        println!("cargo:rustc-link-search=native={cuda_home}/lib64");
        println!("cargo:rustc-link-lib=static=anima_tensor_rt");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=stdc++");
    }
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/tensor_rt.cu");
    println!("cargo:rerun-if-changed=csrc/tensor_rt.h");
    println!("cargo:rerun-if-changed=csrc/tensor_ops.cu");
    println!("cargo:rerun-if-changed=csrc/tensor_ops_nn.cu");
    println!("cargo:rerun-if-changed=csrc/tensor_ops_common.cuh");
    println!("cargo:rerun-if-changed=csrc/tensor_ops.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=ANIMA_CUDA_ARCH");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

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
    let arch = env::var("ANIMA_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let num = arch.trim_start_matches("sm_").trim_end_matches('a');
    let gencode = format!("arch=compute_{num},code={arch}");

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

    let objs: Vec<PathBuf> = CUDA_SOURCES
        .iter()
        .map(|src| {
            compile_cuda_source(src, &out_dir, &nvcc, ccbin.as_deref(), &gencode, is_windows)
        })
        .collect();
    archive_static_lib(&out_dir, &objs, is_windows);
    emit_link_directives(&out_dir, &cuda_home, is_windows);
}
