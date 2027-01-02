#include "bw_common.cuh"

// ============================================================================
// VAE GPU Postprocess: NCHW BF16 [-1, 1] -> NHWC U8 [0, 255]
// ============================================================================
__global__ void vae_nchw_bf16_to_nhwc_u8_kernel(const __nv_bfloat16* __restrict__ in_nchw,
                                                uint8_t* __restrict__ out_nhwc, int B, int H, int W) {
    int hw = H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * hw;
    if (idx >= total) return;
    int b = idx / hw;
    int p = idx % hw;
    size_t base = static_cast<size_t>(b) * 3 * hw + p;
    size_t out_base = static_cast<size_t>(idx) * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = (__bfloat162float(in_nchw[base + static_cast<size_t>(c) * hw]) + 1.0f) * 0.5f;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        out_nhwc[out_base + c] = static_cast<uint8_t>(__float2int_rn(v * 255.0f));
    }
}

extern "C" int anima_vae_nchw_to_rgb_u8(const void* in_nchw_bf16, void* out_nhwc_u8, int B, int H, int W,
                                        void* stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total = B * H * W;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    vae_nchw_bf16_to_nhwc_u8_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(in_nchw_bf16), reinterpret_cast<uint8_t*>(out_nhwc_u8), B, H, W);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Vectorized GPU FP8 E4M3 scale rescaling (zero DtoH/HtoD sync on NVFP4 QKV fusion)

// ============================================================================
// Dynamic cuDNN 9 Loader & Full-NHWC Wan2.1 VAE Fast Path
// ============================================================================
namespace {

static constexpr int ANIMA_CUDNN_DATA_FLOAT = 0;
static constexpr int ANIMA_CUDNN_DATA_BFLOAT16 = 9;
static constexpr int ANIMA_CUDNN_TENSOR_NHWC = 1;
static constexpr int ANIMA_CUDNN_CROSS_CORRELATION = 1;
static constexpr int ANIMA_CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION = 2;
static constexpr int ANIMA_CUDNN_ALGO_IMPLICIT_PRECOMP_GEMM = 1;
static constexpr size_t ANIMA_CUDNN_WORKSPACE_BYTES = 64ULL * 1024 * 1024;

using cudnnHandle_t = void*;
using cudnnTensorDescriptor_t = void*;
using cudnnFilterDescriptor_t = void*;
using cudnnConvolutionDescriptor_t = void*;

struct AnimaCudnnFwdAlgoPerf {
    int algo;
    int status;
    float time;
    size_t memory;
    int determinism;
    int mathType;
    int reserved[3];
};

struct CudnnState {
    std::mutex mu;
    bool attempted = false;
    bool ready = false;

    void* lib_ops = nullptr;
    void* lib_cnn = nullptr;
    cudnnHandle_t handle = nullptr;
    void* workspace = nullptr;

    // Function pointers resolved from cuDNN 9
    int (*fn_create)(cudnnHandle_t*) = nullptr;
    int (*fn_set_stream)(cudnnHandle_t, cudaStream_t) = nullptr;
    int (*fn_create_tensor_desc)(cudnnTensorDescriptor_t*) = nullptr;
    int (*fn_destroy_tensor_desc)(cudnnTensorDescriptor_t) = nullptr;
    int (*fn_set_tensor_4d_desc)(cudnnTensorDescriptor_t, int, int, int, int, int, int) = nullptr;
    int (*fn_create_filter_desc)(cudnnFilterDescriptor_t*) = nullptr;
    int (*fn_destroy_filter_desc)(cudnnFilterDescriptor_t) = nullptr;
    int (*fn_set_filter_4d_desc)(cudnnFilterDescriptor_t, int, int, int, int, int, int) = nullptr;
    int (*fn_create_conv_desc)(cudnnConvolutionDescriptor_t*) = nullptr;
    int (*fn_destroy_conv_desc)(cudnnConvolutionDescriptor_t) = nullptr;
    int (*fn_set_conv_2d_desc)(cudnnConvolutionDescriptor_t, int, int, int, int, int, int, int, int) = nullptr;
    int (*fn_set_conv_math_type)(cudnnConvolutionDescriptor_t, int) = nullptr;
    int (*fn_get_fwd_algo_v7)(cudnnHandle_t, cudnnTensorDescriptor_t, cudnnFilterDescriptor_t,
                              cudnnConvolutionDescriptor_t, cudnnTensorDescriptor_t, int, int*,
                              AnimaCudnnFwdAlgoPerf*) = nullptr;
    int (*fn_get_fwd_workspace_size)(cudnnHandle_t, cudnnTensorDescriptor_t, cudnnFilterDescriptor_t,
                                     cudnnConvolutionDescriptor_t, cudnnTensorDescriptor_t, int, size_t*) = nullptr;
    int (*fn_conv_forward)(cudnnHandle_t, const void*, cudnnTensorDescriptor_t, const void*, cudnnFilterDescriptor_t,
                           const void*, cudnnConvolutionDescriptor_t, int, void*, size_t, const void*,
                           cudnnTensorDescriptor_t, void*) = nullptr;

    struct AlgoEntry {
        cudnnTensorDescriptor_t x_desc = nullptr;
        cudnnTensorDescriptor_t y_desc = nullptr;
        cudnnFilterDescriptor_t w_desc = nullptr;
        cudnnConvolutionDescriptor_t c_desc = nullptr;
        int algo = ANIMA_CUDNN_ALGO_IMPLICIT_PRECOMP_GEMM;
        size_t ws_needed = 0;
    };
    std::map<std::tuple<int, int, int, int, int, int, int>, AlgoEntry> algo_cache;

    void destroy_entry(AlgoEntry& e) const {
        if (e.c_desc) fn_destroy_conv_desc(e.c_desc);
        if (e.w_desc) fn_destroy_filter_desc(e.w_desc);
        if (e.y_desc) fn_destroy_tensor_desc(e.y_desc);
        if (e.x_desc) fn_destroy_tensor_desc(e.x_desc);
        e.c_desc = nullptr;
        e.w_desc = nullptr;
        e.y_desc = nullptr;
        e.x_desc = nullptr;
    }

    bool try_load_dir(const std::string& dir) {
#ifdef _WIN32
        std::string p_prefix = dir.empty() ? "" : (dir + "\\");
        if (!dir.empty()) {
            const char* siblings[] = {
                "cudnn_graph64_9.dll",
                "cudnn_ops64_9.dll",
                "cudnn_heuristic64_9.dll",
                "cudnn_engines_precompiled64_9.dll",
                "cudnn_engines_runtime_compiled64_9.dll",
                "cudnn_cnn64_9.dll",
                "cudnn64_9.dll",
            };
            for (const char* name : siblings) {
                std::string full = p_prefix + name;
                LoadLibraryA(full.c_str());
            }
        }
        HMODULE ops = LoadLibraryA((p_prefix + "cudnn_ops64_9.dll").c_str());
        HMODULE cnn = LoadLibraryA((p_prefix + "cudnn_cnn64_9.dll").c_str());
        if (!ops || !cnn) {
            HMODULE umbrella = LoadLibraryA((p_prefix + "cudnn64_9.dll").c_str());
            if (!ops) ops = umbrella;
            if (!cnn) cnn = umbrella;
        }
        if (!ops || !cnn) return false;
        lib_ops = static_cast<void*>(ops);
        lib_cnn = static_cast<void*>(cnn);
        return true;
#else
        std::string p_prefix = dir.empty() ? "" : (dir + "/");
        if (!dir.empty()) {
            // Preload sibling cuDNN 9 sub-libraries so dlopen resolves transitive symbols without LD_LIBRARY_PATH.
            const char* siblings[] = {
                "libcudnn_graph.so.9",
                "libcudnn_ops.so.9",
                "libcudnn_heuristic.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_engines_runtime_compiled.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn.so.9",
            };
            for (const char* name : siblings) {
                std::string full = p_prefix + name;
                dlopen(full.c_str(), RTLD_LAZY | RTLD_GLOBAL);
            }
        }
        void* ops = dlopen((p_prefix + "libcudnn_ops.so.9").c_str(), RTLD_NOW | RTLD_GLOBAL);
        void* cnn = dlopen((p_prefix + "libcudnn_cnn.so.9").c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!ops || !cnn) {
            void* umbrella = dlopen((p_prefix + "libcudnn.so.9").c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (!ops) ops = umbrella;
            if (!cnn) cnn = umbrella;
        }
        if (!ops || !cnn) return false;
        lib_ops = ops;
        lib_cnn = cnn;
        return true;
#endif
    }

    template <typename T> static bool load_sym(void* lib_a, void* lib_b, const char* name, T* out) {
#ifdef _WIN32
        FARPROC sym = GetProcAddress(static_cast<HMODULE>(lib_a), name);
        if (!sym && lib_b != lib_a) sym = GetProcAddress(static_cast<HMODULE>(lib_b), name);
        if (!sym) return false;
        *out = reinterpret_cast<T>(sym);
        return true;
#else
        void* sym = dlsym(lib_a, name);
        if (!sym && lib_b != lib_a) sym = dlsym(lib_b, name);
        if (!sym) sym = dlsym(RTLD_DEFAULT, name);
        if (!sym) return false;
        *out = reinterpret_cast<T>(sym);
        return true;
#endif
    }

    bool try_load_env_bin(const char* env_name) {
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return false;
#ifdef _WIN32
        return try_load_dir(std::string(val) + "\\bin");
#else
        return try_load_dir(val);
#endif
    }

    bool try_load_cudnn_library() {
        if (const char* env_dir = std::getenv("CUDNN_LIB_DIR")) {
            if (env_dir[0] != '\0' && try_load_dir(env_dir)) return true;
        }
        if (try_load_dir("")) return true;
#ifdef _WIN32
        return try_load_env_bin("CUDA_PATH") || try_load_env_bin("CUDNN_PATH");
#else
        const char* env_vars[] = {"CUDNN_PATH", "CUDA_PATH", "CUDA_HOME"};
        for (const char* var : env_vars) {
            const char* val = std::getenv(var);
            if (!val || val[0] == '\0') continue;
            std::string base(val);
            if (try_load_dir(base + "/lib64") || try_load_dir(base + "/lib")) return true;
        }
        const char* std_dirs[] = {"/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"};
        for (const char* dir : std_dirs) {
            if (try_load_dir(dir)) return true;
        }
        return false;
#endif
    }

    bool ensure_init() {
        if (ready) return ensure_workspace();
        if (attempted) return false;
        attempted = true;
        if (!try_load_cudnn_library()) return false;

        bool ok = load_sym(lib_ops, lib_cnn, "cudnnCreate", &fn_create) &&
                  load_sym(lib_ops, lib_cnn, "cudnnSetStream", &fn_set_stream) &&
                  load_sym(lib_ops, lib_cnn, "cudnnCreateTensorDescriptor", &fn_create_tensor_desc) &&
                  load_sym(lib_ops, lib_cnn, "cudnnDestroyTensorDescriptor", &fn_destroy_tensor_desc) &&
                  load_sym(lib_ops, lib_cnn, "cudnnSetTensor4dDescriptor", &fn_set_tensor_4d_desc) &&
                  load_sym(lib_ops, lib_cnn, "cudnnCreateFilterDescriptor", &fn_create_filter_desc) &&
                  load_sym(lib_ops, lib_cnn, "cudnnDestroyFilterDescriptor", &fn_destroy_filter_desc) &&
                  load_sym(lib_ops, lib_cnn, "cudnnSetFilter4dDescriptor", &fn_set_filter_4d_desc) &&
                  load_sym(lib_cnn, lib_ops, "cudnnCreateConvolutionDescriptor", &fn_create_conv_desc) &&
                  load_sym(lib_cnn, lib_ops, "cudnnDestroyConvolutionDescriptor", &fn_destroy_conv_desc) &&
                  load_sym(lib_cnn, lib_ops, "cudnnSetConvolution2dDescriptor", &fn_set_conv_2d_desc) &&
                  load_sym(lib_cnn, lib_ops, "cudnnSetConvolutionMathType", &fn_set_conv_math_type) &&
                  load_sym(lib_cnn, lib_ops, "cudnnGetConvolutionForwardAlgorithm_v7", &fn_get_fwd_algo_v7) &&
                  load_sym(lib_cnn, lib_ops, "cudnnGetConvolutionForwardWorkspaceSize", &fn_get_fwd_workspace_size) &&
                  load_sym(lib_cnn, lib_ops, "cudnnConvolutionForward", &fn_conv_forward);
        if (!ok) return false;

        if (fn_create(&handle) != 0 || !handle) return false;
        if (!ensure_workspace()) {
            return false;
        }
        ready = true;
        return true;
    }

    bool ensure_workspace() {
        if (workspace) return true;
        if (cudaMalloc(&workspace, ANIMA_CUDNN_WORKSPACE_BYTES) != cudaSuccess) {
            workspace = nullptr;
            return false;
        }
        return true;
    }

    void release_workspace() {
        if (workspace) {
            cudaFree(workspace);
            workspace = nullptr;
        }
    }
};

CudnnState& get_cudnn_state() {
    static CudnnState s;
    return s;
}

} // namespace

extern "C" void anima_cudnn_release_workspace() {
    CudnnState& cs = get_cudnn_state();
    std::lock_guard<std::mutex> lock(cs.mu);
    cs.release_workspace();
}

extern "C" int anima_cudnn_available() {
    CudnnState& cs = get_cudnn_state();
    std::lock_guard<std::mutex> lock(cs.mu);
    return cs.ensure_init() ? 1 : 0;
}

__global__ void add_bias_skip_nhwc_bf16_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
                                               const __nv_bfloat16* __restrict__ skip, int B_HW, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_HW) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = __bfloat162float(out[idx]) + __bfloat162float(bias[c]);
    if (skip) v += __bfloat162float(skip[idx]);
    out[idx] = __float2bfloat16(v);
}

__global__ void add_bias_skip_nhwc_bf16_vec_kernel(__nv_bfloat16* __restrict__ out,
                                                   const __nv_bfloat16* __restrict__ bias,
                                                   const __nv_bfloat16* __restrict__ skip, int B_HW, int C8) {
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int total8 = B_HW * C8;
    if (idx8 >= total8) return;
    int c8 = idx8 % C8;
    uint4 vo = reinterpret_cast<uint4*>(out)[idx8];
    uint4 vb = reinterpret_cast<const uint4*>(bias)[c8];
    const __nv_bfloat16* op = reinterpret_cast<const __nv_bfloat16*>(&vo);
    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&vb);
    uint4 vr;
    __nv_bfloat16* rp = reinterpret_cast<__nv_bfloat16*>(&vr);
    if (skip) {
        uint4 vs = reinterpret_cast<const uint4*>(skip)[idx8];
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(&vs);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            rp[k] = __float2bfloat16(__bfloat162float(op[k]) + __bfloat162float(bp[k]) + __bfloat162float(sp[k]));
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            rp[k] = __float2bfloat16(__bfloat162float(op[k]) + __bfloat162float(bp[k]));
        }
    }
    reinterpret_cast<uint4*>(out)[idx8] = vr;
}

extern "C" int anima_cudnn_conv2d_nhwc_bf16(const void* x, const void* w_nhwc, const void* bias,
                                            const void* skip_or_null, void* out, int B, int H, int W, int C_in,
                                            int C_out, int kh, int pad, void* stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0 || C_in <= 0 || C_out <= 0 || kh <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    CudnnState& cs = get_cudnn_state();
    std::lock_guard<std::mutex> lock(cs.mu);
    if (!cs.ensure_init()) return -2;

    int H_out = H + 2 * pad - kh + 1;
    int W_out = W + 2 * pad - kh + 1;
    if (H_out <= 0 || W_out <= 0) return -3;

    int rc = cs.fn_set_stream(cs.handle, stream);
    if (rc != 0) return rc;

    auto key = std::make_tuple(B, H, W, C_in, C_out, kh, pad);
    auto it = cs.algo_cache.find(key);
    if (it == cs.algo_cache.end()) {
        CudnnState::AlgoEntry entry;
        rc = cs.fn_create_tensor_desc(&entry.x_desc);
        if (rc == 0) rc = cs.fn_create_tensor_desc(&entry.y_desc);
        if (rc == 0) rc = cs.fn_create_filter_desc(&entry.w_desc);
        if (rc == 0) rc = cs.fn_create_conv_desc(&entry.c_desc);
        // Note: cuDNN NHWC descriptor APIs still take (N, C, H, W) / (K, C, R, S) ordering.
        if (rc == 0)
            rc = cs.fn_set_tensor_4d_desc(entry.x_desc, ANIMA_CUDNN_TENSOR_NHWC, ANIMA_CUDNN_DATA_BFLOAT16, B, C_in, H,
                                          W);
        if (rc == 0)
            rc = cs.fn_set_tensor_4d_desc(entry.y_desc, ANIMA_CUDNN_TENSOR_NHWC, ANIMA_CUDNN_DATA_BFLOAT16, B, C_out,
                                          H_out, W_out);
        if (rc == 0)
            rc = cs.fn_set_filter_4d_desc(entry.w_desc, ANIMA_CUDNN_DATA_BFLOAT16, ANIMA_CUDNN_TENSOR_NHWC, C_out, C_in,
                                          kh, kh);
        if (rc == 0)
            rc = cs.fn_set_conv_2d_desc(entry.c_desc, pad, pad, 1, 1, 1, 1, ANIMA_CUDNN_CROSS_CORRELATION,
                                        ANIMA_CUDNN_DATA_FLOAT);
        if (rc == 0) rc = cs.fn_set_conv_math_type(entry.c_desc, ANIMA_CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION);
        if (rc != 0) {
            cs.destroy_entry(entry);
            return rc;
        }

        int math_type = ANIMA_CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
        AnimaCudnnFwdAlgoPerf perfs[8];
        int returned = 0;
        int alg_rc = cs.fn_get_fwd_algo_v7(cs.handle, entry.x_desc, entry.w_desc, entry.c_desc, entry.y_desc, 8,
                                           &returned, perfs);
        if (alg_rc == 0 && returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (perfs[i].status == 0 && perfs[i].memory <= ANIMA_CUDNN_WORKSPACE_BYTES) {
                    entry.algo = perfs[i].algo;
                    math_type = perfs[i].mathType;
                    break;
                }
            }
        }
        cs.fn_set_conv_math_type(entry.c_desc, math_type);

        rc = cs.fn_get_fwd_workspace_size(cs.handle, entry.x_desc, entry.w_desc, entry.c_desc, entry.y_desc, entry.algo,
                                          &entry.ws_needed);
        if (rc != 0 || entry.ws_needed > ANIMA_CUDNN_WORKSPACE_BYTES) {
            entry.algo = ANIMA_CUDNN_ALGO_IMPLICIT_PRECOMP_GEMM;
            entry.ws_needed = 0;
            rc = cs.fn_get_fwd_workspace_size(cs.handle, entry.x_desc, entry.w_desc, entry.c_desc, entry.y_desc,
                                              entry.algo, &entry.ws_needed);
        }
        if (rc != 0) {
            cs.destroy_entry(entry);
            return rc;
        }
        it = cs.algo_cache.emplace(key, entry).first;
    }

    const CudnnState::AlgoEntry& entry = it->second;
    float alpha = 1.0f;
    float beta = 0.0f;
    rc = cs.fn_conv_forward(cs.handle, &alpha, entry.x_desc, x, entry.w_desc, w_nhwc, entry.c_desc, entry.algo,
                            (entry.ws_needed > 0) ? cs.workspace : nullptr,
                            (entry.ws_needed > 0) ? ANIMA_CUDNN_WORKSPACE_BYTES : 0, &beta, entry.y_desc, out);
    if (rc != 0) return rc;

    int b_hw = B * H_out * W_out;
    bool aligned = (C_out & 7) == 0 && ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(bias) |
                                         reinterpret_cast<uintptr_t>(skip_or_null)) &
                                        15) == 0;
    if (aligned) {
        int c8 = C_out >> 3;
        int total8 = b_hw * c8;
        int threads = 256;
        int blocks = (total8 + threads - 1) / threads;
        add_bias_skip_nhwc_bf16_vec_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<const __nv_bfloat16*>(skip_or_null), b_hw, c8);
    } else {
        size_t total = static_cast<size_t>(b_hw) * C_out;
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        add_bias_skip_nhwc_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<const __nv_bfloat16*>(skip_or_null), b_hw, C_out);
    }
    return static_cast<int>(cudaGetLastError());
}

// 1 warp (32 threads) per spatial pixel, 8 warps (256 threads) per block.
// Vectorized uint4 register-resident specialization for C <= 384, C % 8 == 0 (Wan2.1 VAE: 96/192/384).
__global__ void fused_nhwc_rmsnorm_bf16_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ gamma,
                                                   __nv_bfloat16* __restrict__ out, int B_HW, int C8, float scale_c,
                                                   int apply_silu) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int p = blockIdx.x * 8 + warp;
    if (p >= B_HW) return;

    const uint4* xp = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(p) * C8;
    const uint4* gp = reinterpret_cast<const uint4*>(gamma);
    uint4* op = reinterpret_cast<uint4*>(out) + static_cast<size_t>(p) * C8;

    float vals[16];
    float sum_sq = 0.0f;
    int count = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int c8 = lane + i * 32;
        if (c8 < C8) {
            uint4 xv = xp[c8];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(x2[k]);
                vals[i * 8 + k * 2] = f.x;
                vals[i * 8 + k * 2 + 1] = f.y;
                sum_sq = fmaf(f.x, f.x, sum_sq);
                sum_sq = fmaf(f.y, f.y, sum_sq);
            }
            count += 1;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }
    float inv_norm = rsqrtf(fmaxf(sum_sq, 1e-24f)) * scale_c;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int c8 = lane + i * 32;
        if (i < count) {
            uint4 gv = gp[c8];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            uint4 ov;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 gf = __bfloat1622float2(g2[k]);
                float y0 = vals[i * 8 + k * 2] * inv_norm * gf.x;
                float y1 = vals[i * 8 + k * 2 + 1] * inv_norm * gf.y;
                if (apply_silu) {
                    y0 = y0 / (1.0f + __expf(-y0));
                    y1 = y1 / (1.0f + __expf(-y1));
                }
                o2[k] = __floats2bfloat162_rn(y0, y1);
            }
            op[c8] = ov;
        }
    }
}

__global__ void fused_nhwc_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ gamma, __nv_bfloat16* __restrict__ out,
                                               int B_HW, int C, int apply_silu) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int p = blockIdx.x * 8 + warp;
    if (p >= B_HW) return;

    const __nv_bfloat16* xp = x + static_cast<size_t>(p) * C;
    __nv_bfloat16* op = out + static_cast<size_t>(p) * C;

    float sum_sq = 0.0f;
    for (int c = lane; c < C; c += 32) {
        float v = __bfloat162float(xp[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }
    float inv_norm = rsqrtf(fmaxf(sum_sq, 1e-24f)) * sqrtf(static_cast<float>(C));

    for (int c = lane; c < C; c += 32) {
        float v = __bfloat162float(xp[c]) * inv_norm * __bfloat162float(gamma[c]);
        if (apply_silu) {
            v = v / (1.0f + __expf(-v));
        }
        op[c] = __float2bfloat16(v);
    }
}

extern "C" int anima_fused_nhwc_rmsnorm_bf16(const void* x, const void* gamma, void* out, int B_HW, int C,
                                             int apply_silu, void* stream_ptr) {
    if (B_HW <= 0 || C <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blocks = (B_HW + 7) / 8;
    bool aligned =
        C <= 384 && (C & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(out)) &
         15) == 0;
    if (aligned) {
        fused_nhwc_rmsnorm_bf16_vec_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
            reinterpret_cast<__nv_bfloat16*>(out), B_HW, C >> 3, sqrtf(static_cast<float>(C)), apply_silu);
    } else {
        fused_nhwc_rmsnorm_bf16_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
            reinterpret_cast<__nv_bfloat16*>(out), B_HW, C, apply_silu);
    }
    return static_cast<int>(cudaGetLastError());
}

__global__ void upsample_nearest2d_nhwc_bf16_vec_kernel(const uint4* __restrict__ x, uint4* __restrict__ out, int B,
                                                        int H, int W, int C8) {
    int out_h = H * 2;
    int out_w = W * 2;
    int total = B * out_h * out_w * C8;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c8 = idx % C8;
    int p = idx / C8;
    int ox = p % out_w;
    int tmp = p / out_w;
    int oy = tmp % out_h;
    int b = tmp / out_h;
    int src_p = ((b * H + (oy >> 1)) * W) + (ox >> 1);
    out[idx] = x[static_cast<size_t>(src_p) * C8 + c8];
}

__global__ void upsample_nearest2d_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out, int B, int H, int W, int C) {
    int out_h = H * 2;
    int out_w = W * 2;
    size_t total = static_cast<size_t>(B) * out_h * out_w * C;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    size_t p = idx / C;
    int ox = static_cast<int>(p % out_w);
    size_t tmp = p / out_w;
    int oy = static_cast<int>(tmp % out_h);
    int b = static_cast<int>(tmp / out_h);
    size_t src_p = (static_cast<size_t>(b) * H + (oy >> 1)) * W + (ox >> 1);
    out[idx] = x[src_p * C + c];
}

extern "C" int anima_upsample_nearest2d_nhwc_bf16(const void* x, void* out, int B, int H, int W, int C,
                                                  void* stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0 || C <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if ((C & 7) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15) == 0) {
        int c8 = C >> 3;
        int total = B * (H * 2) * (W * 2) * c8;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        upsample_nearest2d_nhwc_bf16_vec_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(out), B, H, W, c8);
    } else {
        size_t total = static_cast<size_t>(B) * (H * 2) * (W * 2) * C;
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        upsample_nearest2d_nhwc_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out), B, H, W, C);
    }
    return static_cast<int>(cudaGetLastError());
}

__global__ void vae_nhwc_bf16_to_rgb_u8_kernel(const __nv_bfloat16* __restrict__ in_nhwc, uint8_t* __restrict__ out_u8,
                                               size_t total_elems) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float v = (__bfloat162float(in_nhwc[idx]) + 1.0f) * 0.5f;
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    out_u8[idx] = static_cast<uint8_t>(__float2int_rn(v * 255.0f));
}

extern "C" int anima_vae_nhwc_to_rgb_u8(const void* in_nhwc_bf16, void* out_nhwc_u8, int B, int H, int W,
                                        void* stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total = static_cast<size_t>(B) * H * W * 3;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vae_nhwc_bf16_to_rgb_u8_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(in_nhwc_bf16),
                                                                   reinterpret_cast<uint8_t*>(out_nhwc_u8), total);
    return static_cast<int>(cudaGetLastError());
}
