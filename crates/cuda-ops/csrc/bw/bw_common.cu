#include "bw_common.cuh"

namespace {

constexpr uint32_t ANIMA_LT_CACHE_MAGIC = 0x414E4C54u;
constexpr uint32_t ANIMA_LT_CACHE_VERSION = 1u;

struct LtCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t algo_bytes;
    uint32_t reserved;
};

struct LtCacheRecord {
    int32_t k0, k1, k2, k3, k4, k5;
    cublasLtMatmulAlgo_t algo;
};

void ensure_dir_recursive(const std::string& path) {
#ifdef _WIN32
    std::string cur;
    for (char ch : path) {
        cur.push_back(ch);
        if ((ch == '\\' || ch == '/') && cur.size() > 3) {
            CreateDirectoryA(cur.c_str(), nullptr);
        }
    }
    CreateDirectoryA(path.c_str(), nullptr);
#else
    std::string cur;
    for (char ch : path) {
        cur.push_back(ch);
        if (ch == '/' && cur.size() > 1) {
            mkdir(cur.c_str(), 0755);
        }
    }
    mkdir(path.c_str(), 0755);
#endif
}

std::string resolve_autotune_cache_path() {
    std::string dir;
    if (const char* env_dir = std::getenv("ANIMA_AUTOTUNE_CACHE_DIR")) {
        if (env_dir[0] != '\0') dir = env_dir;
    }
#ifdef _WIN32
    if (dir.empty()) {
        if (const char* local = std::getenv("LOCALAPPDATA")) {
            if (local[0] != '\0') dir = std::string(local) + "\\anima-studio\\cache";
        }
    }
    const char sep = '\\';
#else
    if (dir.empty()) {
        if (const char* xdg = std::getenv("XDG_CACHE_HOME")) {
            if (xdg[0] != '\0') dir = std::string(xdg) + "/anima-studio";
        } else if (const char* home = std::getenv("HOME")) {
            if (home[0] != '\0') dir = std::string(home) + "/.cache/anima-studio";
        }
    }
    const char sep = '/';
#endif
    if (dir.empty()) return {};
    ensure_dir_recursive(dir);

    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return {};
    size_t lt_ver = cublasLtGetVersion();
    size_t ws_mb = WORKSPACE_BYTES / (1024ULL * 1024ULL);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "cublaslt_v1_sm%d%d_lt%zu_ws%zu.bin", prop.major, prop.minor, lt_ver, ws_mb);
    return dir + sep + fname;
}

void ensure_disk_autotune_loaded(DeviceState& st) {
    if (st.disk_cache_loaded) return;
    st.disk_cache_loaded = true;
    st.autotune_cache_path = resolve_autotune_cache_path();
    if (st.autotune_cache_path.empty()) return;

    FILE* fp = std::fopen(st.autotune_cache_path.c_str(), "rb");
    if (!fp) return;
    LtCacheHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == ANIMA_LT_CACHE_MAGIC &&
        hdr.version == ANIMA_LT_CACHE_VERSION && hdr.algo_bytes == sizeof(cublasLtMatmulAlgo_t)) {
        LtCacheRecord rec{};
        while (std::fread(&rec, sizeof(rec), 1, fp) == 1) {
            st.disk_algo_cache[std::make_tuple(rec.k0, rec.k1, rec.k2, rec.k3, rec.k4, rec.k5)] = rec.algo;
        }
    }
    std::fclose(fp);
}

void append_disk_autotune_entry(const DeviceState& st, const DeviceState::PlanKey& key,
                                const cublasLtMatmulAlgo_t& algo) {
    if (st.autotune_cache_path.empty()) return;
    FILE* check = std::fopen(st.autotune_cache_path.c_str(), "rb");
    bool need_hdr = true;
    if (check) {
        LtCacheHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, check) == 1 && hdr.magic == ANIMA_LT_CACHE_MAGIC &&
            hdr.version == ANIMA_LT_CACHE_VERSION && hdr.algo_bytes == sizeof(cublasLtMatmulAlgo_t)) {
            need_hdr = false;
        }
        std::fclose(check);
    }
    FILE* fp = std::fopen(st.autotune_cache_path.c_str(), need_hdr ? "wb" : "ab");
    if (!fp) return;
    if (need_hdr) {
        LtCacheHeader hdr{ANIMA_LT_CACHE_MAGIC, ANIMA_LT_CACHE_VERSION,
                          static_cast<uint32_t>(sizeof(cublasLtMatmulAlgo_t)), 0u};
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
    }
    LtCacheRecord rec{std::get<0>(key),
                      std::get<1>(key),
                      std::get<2>(key),
                      std::get<3>(key),
                      std::get<4>(key),
                      std::get<5>(key),
                      algo};
    std::fwrite(&rec, sizeof(rec), 1, fp);
    std::fclose(fp);
}

bool try_load_cached_algo(DeviceState& st, const DeviceState::PlanKey& key, const DeviceState::CachedPlan& plan,
                          cublasLtMatmulAlgo_t* out_algo) {
    ensure_disk_autotune_loaded(st);
    auto disk_it = st.disk_algo_cache.find(key);
    if (disk_it == st.disk_algo_cache.end()) return false;
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(st.handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                                &disk_it->second, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.workspaceSize <= WORKSPACE_BYTES) {
        *out_algo = disk_it->second;
        return true;
    }
    return false;
}

void autotune_block_scaled_algo(DeviceState& st, const DeviceState::PlanKey& key, DeviceState::CachedPlan& plan,
                                const cublasLtMatmulHeuristicResult_t* heuristics, int returned, const void* alpha_ptr,
                                const void* w_ptr, const void* x_q_ptr, const void* beta_ptr, void* d_out, int M_pad,
                                int N, int has_beta, cudaStream_t stream) {
    void* tune_out = d_out;
    if (has_beta) {
        if (!st.ensure_y_pad(static_cast<size_t>(M_pad) * N)) return;
        tune_out = st.y_pad;
    }
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return;
    }
    float best_ms = 1e30f;
    int best_idx = 0;
    for (int i = 0; i < returned; ++i) {
        if (cublasLtMatmul(st.handle, plan.op_desc, alpha_ptr, w_ptr, plan.a_desc, x_q_ptr, plan.b_desc, beta_ptr,
                           tune_out, plan.c_desc, tune_out, plan.c_desc, &heuristics[i].algo, st.workspace,
                           WORKSPACE_BYTES, stream) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        cudaEventRecord(ev_start, stream);
        bool ok = true;
        for (int rep = 0; rep < 2; ++rep) {
            if (cublasLtMatmul(st.handle, plan.op_desc, alpha_ptr, w_ptr, plan.a_desc, x_q_ptr, plan.b_desc, beta_ptr,
                               tune_out, plan.c_desc, tune_out, plan.c_desc, &heuristics[i].algo, st.workspace,
                               WORKSPACE_BYTES, stream) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
        }
        cudaEventRecord(ev_stop, stream);
        if (!ok || cudaEventSynchronize(ev_stop) != cudaSuccess) continue;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess && ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }
    plan.algo = heuristics[best_idx].algo;
    st.disk_algo_cache[key] = plan.algo;
    append_disk_autotune_entry(st, key, plan.algo);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
}

} // namespace

DeviceState& anima_bw_get_state() {
    static DeviceState s;
    return s;
}

// Each thread handles 1 group of 32 BF16 elements (one MXFP8 scale block).
__global__ void quantize_bf16_to_mxfp8_blocked_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                                                      uint8_t* __restrict__ out_scale, int M, int M_pad, int K,
                                                      int scale_cols, int scale_cols_pad, int n_cb) {
    int total_groups = M_pad * scale_cols_pad;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    int r = gid / scale_cols_pad;
    int sc = gid % scale_cols_pad;
    size_t s_idx = blocked_index(r, sc, n_cb);

    if (r >= M || sc >= scale_cols) {
        out_scale[s_idx] = 0;
        if (r < M_pad && sc < scale_cols) {
            uint8_t* dst = out_q + static_cast<size_t>(r) * K + sc * 32;
            uint4 zero = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(dst)[0] = zero;
            reinterpret_cast<uint4*>(dst)[1] = zero;
        }
        return;
    }

    const __nv_bfloat16* src = x + static_cast<size_t>(r) * K + sc * 32;
    float vals[32];
    float amax = 0.0f;
    const uint4* sv = reinterpret_cast<const uint4*>(src);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        uint4 pack = sv[v];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            vals[v * 8 + i * 2] = f.x;
            vals[v * 8 + i * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    uint8_t sb = f32_to_e8m0_scale(amax);
    float inv_s = 1.0f / e8m0_to_f32(sb);
    out_scale[s_idx] = sb;

    uint8_t* dst = out_q + static_cast<size_t>(r) * K + sc * 32;
    uint8_t packed[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        packed[i] = f32_to_e4m3_byte(vals[i] * inv_s);
    }
    reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(packed)[0];
    reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(packed)[1];
}

__global__ void compute_amax_bf16_kernel(const __nv_bfloat16* __restrict__ x, size_t n_elems,
                                         float* __restrict__ out_amax) {
    __shared__ float smem[256];
    float local = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
        size_t n_vec = n_elems >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        for (size_t v = tid; v < n_vec; v += stride) {
            uint4 pack = xv[v];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                local = fmaxf(local, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        for (size_t idx = (n_vec << 3) + tid; idx < n_elems; idx += stride) {
            local = fmaxf(local, fabsf(__bfloat162float(x[idx])));
        }
    } else {
        for (size_t idx = tid; idx < n_elems; idx += stride) {
            local = fmaxf(local, fabsf(__bfloat162float(x[idx])));
        }
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            if (smem[threadIdx.x + offset] > smem[threadIdx.x]) {
                smem[threadIdx.x] = smem[threadIdx.x + offset];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMaxFloat(out_amax, smem[0]);
    }
}

__global__ void compute_nvfp4_alpha_kernel(const float* __restrict__ x_amax, float w_scale_2,
                                           float* __restrict__ out_alpha) {
    float x_scale_2 = fmaxf((*x_amax) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    *out_alpha = x_scale_2 * w_scale_2;
}

// and update `next_amax` via atomicMaxFloat for delayed single-pass scaling.
__global__ void quantize_bf16_to_nvfp4_blocked_kernel(const __nv_bfloat16* __restrict__ x,
                                                      const float* __restrict__ x_amax, uint8_t* __restrict__ out_q,
                                                      uint8_t* __restrict__ out_scale, float w_scale_2,
                                                      float* __restrict__ out_alpha, float headroom,
                                                      float* __restrict__ next_amax, int M, int M_pad, int K,
                                                      int scale_cols, int scale_cols_pad, int n_cb) {
    __shared__ float smem[8];
    int total_groups = M_pad * scale_cols_pad;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    float amax = 0.0f;

    if (gid < total_groups) {
        float x_scale_2 = fmaxf(((*x_amax) * headroom) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
        if (gid == 0 && out_alpha != nullptr) {
            *out_alpha = x_scale_2 * w_scale_2;
        }

        int r = gid / scale_cols_pad;
        int sc = gid % scale_cols_pad;
        size_t s_idx = blocked_index(r, sc, n_cb);
        int packed_cols = K >> 1;

        if (r >= M || sc >= scale_cols) {
            out_scale[s_idx] = 0;
            if (r < M_pad && sc < scale_cols) {
                uint8_t* dst = out_q + static_cast<size_t>(r) * packed_cols + sc * 8;
                *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
            }
        } else {
            const __nv_bfloat16* src = x + static_cast<size_t>(r) * K + sc * 16;

            float vals[16];
            const uint4 v0 = *reinterpret_cast<const uint4*>(src);
            const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(p0[i]);
                vals[2 * i] = f0.x;
                vals[2 * i + 1] = f0.y;
                amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                float2 f1 = __bfloat1622float2(p1[i]);
                vals[8 + 2 * i] = f1.x;
                vals[8 + 2 * i + 1] = f1.y;
                amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }

            float bs_f = fminf((amax / FP4_E2M1_MAX) / x_scale_2, FP8_E4M3_MAX);
            uint8_t bs_byte = f32_to_e4m3_byte(bs_f);
            __nv_fp8_e4m3 bs_q;
            *reinterpret_cast<uint8_t*>(&bs_q) = bs_byte;
            float eff_scale = x_scale_2 * static_cast<float>(bs_q);
            float inv_s = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
            out_scale[s_idx] = bs_byte;

            uint8_t* dst = out_q + static_cast<size_t>(r) * packed_cols + sc * 8;
            // Matches ComfyUI/cuBLASLt NVFP4 byte packing:
            // high nibble = even element (2*k), low nibble = odd element (2*k+1).
            uint8_t packed[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                packed[k] = f32x2_to_nvfp4_byte(vals[2 * k] * inv_s, vals[2 * k + 1] * inv_s);
            }
            *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(packed);
        }
    }

    if (next_amax != nullptr) {
        float bmax = block_reduce_max_256(amax, smem);
        if (threadIdx.x == 0 && bmax > 0.0f) {
            atomicMaxFloat(next_amax, bmax);
        }
    }
}

// ============================================================================
// Fused BF16 Elementwise / Norm / RoPE / AdaLN Kernels
// ============================================================================

int run_block_scaled_matmul(DeviceState& st, cudaDataType_t ab_type, cublasLtMatmulMatrixScale_t scale_mode,
                            const void* w_ptr, const void* w_scale_ptr, const void* x_q_ptr, const void* x_scale_ptr,
                            void* y_ptr, int M, int M_pad, int N, int K, const void* alpha_ptr,
                            cublasLtPointerMode_t ptr_mode, cudaStream_t stream, float beta_val, bool y_is_padded) {
    int has_beta = (beta_val != 0.0f) ? 1 : 0;
    auto key = std::make_tuple(static_cast<int>(ab_type), static_cast<int>(ptr_mode), M_pad, N, K, has_beta);

    const void* beta_ptr = (ptr_mode == CUBLASLT_POINTER_MODE_DEVICE)
                               ? static_cast<const void*>(has_beta ? st.beta_one : st.beta_zero)
                               : &beta_val;
    void* d_out = y_ptr;
    if (M_pad != M && !y_is_padded) {
        if (!st.ensure_y_pad(static_cast<size_t>(M_pad) * N)) {
            return -14;
        }
        d_out = st.y_pad;
        if (has_beta) {
            cudaMemcpyAsync(d_out, y_ptr, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                            stream);
        }
    }

    auto it = st.plan_cache.find(key);
    if (it == st.plan_cache.end()) {
        DeviceState::CachedPlan plan;
        if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return -10;
        }
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode,
                                       sizeof(scale_mode));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode,
                                       sizeof(scale_mode));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr,
                                       sizeof(w_scale_ptr));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr,
                                       sizeof(x_scale_ptr));

        if (cublasLtMatrixLayoutCreate(&plan.a_desc, ab_type, K, N, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.b_desc, ab_type, K, M_pad, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M_pad, N) != CUBLAS_STATUS_SUCCESS) {
            return -11;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            return -12;
        }
        size_t ws = WORKSPACE_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

        constexpr int MAX_ALGOS = 24;
        cublasLtMatmulHeuristicResult_t heuristics[MAX_ALGOS];
        int returned = 0;
        cublasStatus_t h_st =
            cublasLtMatmulAlgoGetHeuristic(st.handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                                           pref, MAX_ALGOS, heuristics, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (h_st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            fprintf(stderr, "cublasLtMatmulAlgoGetHeuristic failed: status=%d returned=%d (M_pad=%d N=%d K=%d)\n",
                    static_cast<int>(h_st), returned, M_pad, N, K);
            fflush(stderr);
            return -13;
        }

        plan.algo = heuristics[0].algo;
        static const bool no_autotune = (std::getenv("ANIMA_NO_AUTOTUNE") != nullptr);
        bool disk_hit = !no_autotune && try_load_cached_algo(st, key, plan, &plan.algo);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        if (!disk_hit && returned > 1 && cap_status == cudaStreamCaptureStatusNone && !no_autotune) {
            autotune_block_scaled_algo(st, key, plan, heuristics, returned, alpha_ptr, w_ptr, x_q_ptr, beta_ptr, d_out,
                                       M_pad, N, has_beta, stream);
        }
        it = st.plan_cache.emplace(key, plan).first;
    }

    DeviceState::CachedPlan& plan = it->second;
    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr,
                                   sizeof(w_scale_ptr));
    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr,
                                   sizeof(x_scale_ptr));

    cublasStatus_t m_st =
        cublasLtMatmul(st.handle, plan.op_desc, alpha_ptr, w_ptr, plan.a_desc, x_q_ptr, plan.b_desc, beta_ptr, d_out,
                       plan.c_desc, d_out, plan.c_desc, &plan.algo, st.workspace, WORKSPACE_BYTES, stream);
    if (m_st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasLtMatmul failed: status=%d (M_pad=%d N=%d K=%d)\n", static_cast<int>(m_st), M_pad, N, K);
        fflush(stderr);
        return -15;
    }

    if (M_pad != M && !y_is_padded) {
        cudaMemcpyAsync(y_ptr, d_out, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                        stream);
    }

    return 0;
}

extern "C" {

int anima_mxfp8_linear_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked, void* y_bf16, int M,
                            int N, int K, int y_padded, void* stream_ptr) {
    if ((K % 32) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 32;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * K)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;
    quantize_bf16_to_mxfp8_blocked_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), st.x_q, st.x_scale, M, M_pad, K, scale_cols, scale_cols_pad,
        n_cb);

    float alpha = 1.0f;
    return run_block_scaled_matmul(st, CUDA_R_8F_E4M3, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, w_fp8, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, &alpha, CUBLASLT_POINTER_MODE_HOST,
                                   stream, 0.0f, y_padded != 0);
}

int anima_nvfp4_linear_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                            void* y_bf16, int M, int N, int K, int y_padded, void* stream_ptr) {
    if ((K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 16;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;
    int packed_cols = K / 2;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * packed_cols)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;

    static const bool exact_amax = (std::getenv("ANIMA_NVFP4_EXACT_AMAX") != nullptr);
    constexpr float DELAYED_HEADROOM = 1.15f;
    bool is_first = true;
    float* d_pair = exact_amax ? nullptr : st.get_or_create_delayed_amax(w_fp4, w_scale_2, &is_first);

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;

    if (d_pair && !is_first) {
        cudaMemsetAsync(d_pair + 1, 0, sizeof(float), stream);
        quantize_bf16_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), d_pair, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            DELAYED_HEADROOM, d_pair + 1, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
        size_t n_elems = static_cast<size_t>(M) * K;
        int amax_blocks = static_cast<int>(std::min(static_cast<size_t>(256), (n_elems + 255) / 256));
        compute_amax_bf16_kernel<<<amax_blocks, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                                                  n_elems, st.amax_buf);
        quantize_bf16_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), st.amax_buf, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            1.0f, nullptr, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        if (d_pair) {
            cudaMemcpyAsync(d_pair, st.amax_buf, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    }

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream, 0.0f, y_padded != 0);
}

} // extern "C"

extern "C" int anima_mxfp8_linear_add_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked,
                                           void* y_inout_bf16, int M, int N, int K, void* stream_ptr) {
    if ((K % 32) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 32;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * K)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;
    quantize_bf16_to_mxfp8_blocked_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), st.x_q, st.x_scale, M, M_pad, K, scale_cols, scale_cols_pad,
        n_cb);

    float alpha = 1.0f;
    return run_block_scaled_matmul(st, CUDA_R_8F_E4M3, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, w_fp8, w_scale_blocked,
                                   st.x_q, st.x_scale, y_inout_bf16, M, M_pad, N, K, &alpha, CUBLASLT_POINTER_MODE_HOST,
                                   stream, 1.0f);
}

extern "C" int anima_nvfp4_linear_add_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked,
                                           float w_scale_2, void* y_inout_bf16, int M, int N, int K, void* stream_ptr) {
    if ((K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 16;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;
    int packed_cols = K / 2;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * packed_cols)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;

    static const bool exact_amax = (std::getenv("ANIMA_NVFP4_EXACT_AMAX") != nullptr);
    constexpr float DELAYED_HEADROOM = 1.15f;
    bool is_first = true;
    float* d_pair = exact_amax ? nullptr : st.get_or_create_delayed_amax(w_fp4, w_scale_2, &is_first);

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;

    if (d_pair && !is_first) {
        cudaMemsetAsync(d_pair + 1, 0, sizeof(float), stream);
        quantize_bf16_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), d_pair, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            DELAYED_HEADROOM, d_pair + 1, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
        size_t n_elems = static_cast<size_t>(M) * K;
        int amax_blocks = static_cast<int>(std::min(static_cast<size_t>(256), (n_elems + 255) / 256));
        compute_amax_bf16_kernel<<<amax_blocks, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                                                  n_elems, st.amax_buf);
        quantize_bf16_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), st.amax_buf, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            1.0f, nullptr, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        if (d_pair) {
            cudaMemcpyAsync(d_pair, st.amax_buf, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    }

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, y_inout_bf16, M, M_pad, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream, 1.0f);
}

extern "C" void anima_nvfp4_clear_delayed_amax_cache() {
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    for (auto& kv : st.delayed_amax_cache) {
        if (kv.second) cudaFree(kv.second);
    }
    st.delayed_amax_cache.clear();
}

__global__ void dequant_int8_rowwise_bf16_kernel(const int8_t* __restrict__ w_i8,
                                                 const float* __restrict__ w_scale_f32,
                                                 __nv_bfloat16* __restrict__ out_bf16, int N, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (idx >= total) return;
    int row = static_cast<int>(idx / static_cast<size_t>(K));
    float val = static_cast<float>(w_i8[idx]) * w_scale_f32[row];
    out_bf16[idx] = __float2bfloat16(val);
}

extern "C" int anima_dequant_int8_rowwise_bf16(const void* w_i8, const void* w_scale_f32, void* out_bf16, int N, int K,
                                               void* stream_ptr) {
    if (N <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    dequant_int8_rowwise_bf16_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const int8_t*>(w_i8),
                                                                     reinterpret_cast<const float*>(w_scale_f32),
                                                                     reinterpret_cast<__nv_bfloat16*>(out_bf16), N, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
