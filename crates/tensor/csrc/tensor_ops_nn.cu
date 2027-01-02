#include "tensor_ops.h"
#include "tensor_ops_common.cuh"

#include <cstdio>
#include <cstdlib>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace {

constexpr size_t LT_WORKSPACE_BYTES = 32ULL * 1024ULL * 1024ULL;

template <typename T>
__global__ void add_row_bias_kernel(T* __restrict__ c, const T* __restrict__ bias, int64_t total, int n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        c[idx] = from_f32<T>(to_f32(c[idx]) + to_f32(bias[idx % n]));
    }
}

template <typename T>
__global__ void rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ out, int d,
                               float eps) {
    int row = blockIdx.x;
    const T* xr = x + static_cast<size_t>(row) * d;
    T* outr = out + static_cast<size_t>(row) * d;
    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float v = to_f32(xr[c]);
        sum_sq += v * v;
    }
    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(d) + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        outr[c] = from_f32<T>(to_f32(xr[c]) * rstd * to_f32(w[c]));
    }
}

template <typename T>
__global__ void layernorm_kernel(const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ b,
                                 T* __restrict__ out, int d, float eps) {
    int row = blockIdx.x;
    const T* xr = x + static_cast<size_t>(row) * d;
    T* outr = out + static_cast<size_t>(row) * d;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        sum += to_f32(xr[c]);
    }
    float mean = block_reduce_sum(sum) / static_cast<float>(d);
    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float diff = to_f32(xr[c]) - mean;
        var_sum += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum(var_sum) / static_cast<float>(d) + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float v = (to_f32(xr[c]) - mean) * rstd;
        if (w) {
            v *= to_f32(w[c]);
        }
        if (b) {
            v += to_f32(b[c]);
        }
        outr[c] = from_f32<T>(v);
    }
}

template <typename T>
__global__ void groupnorm_nchw_kernel(const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ b,
                                      T* __restrict__ out, int c, int hw, int groups, float eps) {
    int bg = blockIdx.x;
    int bi = bg / groups;
    int gi = bg % groups;
    int c_per_g = c / groups;
    int c_start = gi * c_per_g;
    int g_elems = c_per_g * hw;
    size_t base = static_cast<size_t>(bi) * c * hw + static_cast<size_t>(c_start) * hw;
    const T* xg = x + base;
    T* og = out + base;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < g_elems; i += blockDim.x) {
        sum += to_f32(xg[i]);
    }
    float mean = block_reduce_sum(sum) / static_cast<float>(g_elems);
    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < g_elems; i += blockDim.x) {
        float diff = to_f32(xg[i]) - mean;
        var_sum += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum(var_sum) / static_cast<float>(g_elems) + eps);
    for (int i = threadIdx.x; i < g_elems; i += blockDim.x) {
        int ch = c_start + (i / hw);
        float v = (to_f32(xg[i]) - mean) * rstd;
        if (w) {
            v *= to_f32(w[ch]);
        }
        if (b) {
            v += to_f32(b[ch]);
        }
        og[i] = from_f32<T>(v);
    }
}

constexpr uint32_t ANIMA_LT_GEMM_CACHE_MAGIC = 0x414E474Du;
constexpr uint32_t ANIMA_LT_GEMM_CACHE_VERSION = 1u;

struct LtGemmCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t algo_bytes;
    uint32_t reserved;
};

struct LtGemmCacheRecord {
    int32_t k0, k1, k2, k3, k4, k5;
    int64_t k6, k7, k8;
    cublasLtMatmulAlgo_t algo;
};

using LtPlanKey = std::tuple<int, int, int, int, int, int, int64_t, int64_t, int64_t>;

struct CachedLtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct LtState {
    std::mutex mu;
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    std::map<LtPlanKey, CachedLtPlan> plan_cache;
    bool disk_cache_loaded = false;
    std::string autotune_cache_path;
    std::map<LtPlanKey, cublasLtMatmulAlgo_t> disk_algo_cache;

    bool ensure() {
        if (!handle && cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if (!workspace && cudaMalloc(&workspace, LT_WORKSPACE_BYTES) != cudaSuccess) {
            workspace = nullptr;
            return false;
        }
        return true;
    }
};

LtState& get_lt_state() {
    static LtState st;
    return st;
}

void ensure_dir_recursive_lt(const std::string& path) {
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

std::string resolve_lt_gemm_cache_path() {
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
    ensure_dir_recursive_lt(dir);

    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return {};
    size_t lt_ver = cublasLtGetVersion();
    size_t ws_mb = LT_WORKSPACE_BYTES / (1024ULL * 1024ULL);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "cublaslt_gemm_v1_sm%d%d_lt%zu_ws%zu.bin", prop.major, prop.minor, lt_ver,
                  ws_mb);
    return dir + sep + fname;
}

void ensure_disk_autotune_loaded(LtState& st) {
    if (st.disk_cache_loaded) return;
    st.disk_cache_loaded = true;
    st.autotune_cache_path = resolve_lt_gemm_cache_path();
    if (st.autotune_cache_path.empty()) return;

    FILE* fp = std::fopen(st.autotune_cache_path.c_str(), "rb");
    if (!fp) return;
    LtGemmCacheHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == ANIMA_LT_GEMM_CACHE_MAGIC &&
        hdr.version == ANIMA_LT_GEMM_CACHE_VERSION && hdr.algo_bytes == sizeof(cublasLtMatmulAlgo_t)) {
        LtGemmCacheRecord rec{};
        while (std::fread(&rec, sizeof(rec), 1, fp) == 1) {
            LtPlanKey k =
                std::make_tuple(rec.k0, rec.k1, rec.k2, rec.k3, rec.k4, rec.k5, rec.k6, rec.k7, rec.k8);
            st.disk_algo_cache[k] = rec.algo;
        }
    }
    std::fclose(fp);
}

void append_disk_autotune_entry(const LtState& st, const LtPlanKey& key, const cublasLtMatmulAlgo_t& algo) {
    if (st.autotune_cache_path.empty()) return;
    FILE* check = std::fopen(st.autotune_cache_path.c_str(), "rb");
    bool need_header = (check == nullptr);
    if (check) {
        LtGemmCacheHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, check) != 1 || hdr.magic != ANIMA_LT_GEMM_CACHE_MAGIC ||
            hdr.version != ANIMA_LT_GEMM_CACHE_VERSION || hdr.algo_bytes != sizeof(cublasLtMatmulAlgo_t)) {
            need_header = true;
        }
        std::fclose(check);
    }
    FILE* fp = std::fopen(st.autotune_cache_path.c_str(), need_header ? "wb" : "ab");
    if (!fp) return;
    if (need_header) {
        LtGemmCacheHeader hdr{ANIMA_LT_GEMM_CACHE_MAGIC, ANIMA_LT_GEMM_CACHE_VERSION,
                              static_cast<uint32_t>(sizeof(cublasLtMatmulAlgo_t)), 0u};
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
    }
    LtGemmCacheRecord rec{};
    rec.k0 = std::get<0>(key);
    rec.k1 = std::get<1>(key);
    rec.k2 = std::get<2>(key);
    rec.k3 = std::get<3>(key);
    rec.k4 = std::get<4>(key);
    rec.k5 = std::get<5>(key);
    rec.k6 = std::get<6>(key);
    rec.k7 = std::get<7>(key);
    rec.k8 = std::get<8>(key);
    rec.algo = algo;
    std::fwrite(&rec, sizeof(rec), 1, fp);
    std::fclose(fp);
}

void destroy_lt_plan(CachedLtPlan& p) {
    if (p.c) cublasLtMatrixLayoutDestroy(p.c);
    if (p.b) cublasLtMatrixLayoutDestroy(p.b);
    if (p.a) cublasLtMatrixLayoutDestroy(p.a);
    if (p.op) cublasLtMatmulDescDestroy(p.op);
    p = CachedLtPlan{};
}

void set_batch_attrs(cublasLtMatrixLayout_t desc, int32_t batch, int64_t stride) {
    cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
}

int init_gemm_plan(CachedLtPlan& p, cudaDataType_t dtype, int batch, int m, int n, int k, int trans_b,
                   int64_t stride_a, int64_t stride_b, int64_t stride_c, cublasLtMatmulPreference_t* out_pref) {
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return -2;
    }
    cublasOperation_t op_a = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));

    uint64_t a_rows = trans_b ? static_cast<uint64_t>(k) : static_cast<uint64_t>(n);
    uint64_t a_cols = trans_b ? static_cast<uint64_t>(n) : static_cast<uint64_t>(k);
    if (cublasLtMatrixLayoutCreate(&p.a, dtype, a_rows, a_cols, static_cast<int64_t>(a_rows)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.b, dtype, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.c, dtype, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        return -3;
    }
    if (batch > 1) {
        set_batch_attrs(p.a, batch, stride_b);
        set_batch_attrs(p.b, batch, stride_a);
        set_batch_attrs(p.c, batch, stride_c);
    }
    if (cublasLtMatmulPreferenceCreate(out_pref) != CUBLAS_STATUS_SUCCESS) {
        return -4;
    }
    size_t ws_bytes = LT_WORKSPACE_BYTES;
    cublasLtMatmulPreferenceSetAttribute(*out_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                         sizeof(ws_bytes));
    return 0;
}

void autotune_lt_algo(LtState& st, CachedLtPlan& plan, const cublasLtMatmulHeuristicResult_t* heurs, int returned,
                      const void* a, const void* b, void* c, cudaStream_t stream) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess) {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        return;
    }
    float alpha = 1.0f;
    float beta = 0.0f;
    float best_ms = 1e30f;
    for (int i = 0; i < returned; ++i) {
        cublasStatus_t warm = cublasLtMatmul(st.handle, plan.op, &alpha, b, plan.a, a, plan.b, &beta, c, plan.c, c,
                                             plan.c, &heurs[i].algo, st.workspace, LT_WORKSPACE_BYTES, stream);
        if (warm != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        cudaEventRecord(start, stream);
        cublasStatus_t r0 = cublasLtMatmul(st.handle, plan.op, &alpha, b, plan.a, a, plan.b, &beta, c, plan.c, c,
                                           plan.c, &heurs[i].algo, st.workspace, LT_WORKSPACE_BYTES, stream);
        cublasStatus_t r1 = cublasLtMatmul(st.handle, plan.op, &alpha, b, plan.a, a, plan.b, &beta, c, plan.c, c,
                                           plan.c, &heurs[i].algo, st.workspace, LT_WORKSPACE_BYTES, stream);
        cudaEventRecord(stop, stream);
        if (r0 != CUBLAS_STATUS_SUCCESS || r1 != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        if (cudaEventSynchronize(stop) != cudaSuccess) {
            continue;
        }
        float ms = 1e30f;
        if (cudaEventElapsedTime(&ms, start, stop) == cudaSuccess && ms < best_ms) {
            best_ms = ms;
            plan.algo = heurs[i].algo;
        }
    }
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
}

int create_and_tune_lt_plan(LtState& st, const LtPlanKey& key, CachedLtPlan& plan, cudaDataType_t dtype, int batch,
                            int m, int n, int k, int trans_b, int64_t stride_a, int64_t stride_b, int64_t stride_c,
                            const void* a, const void* b, void* c, cudaStream_t stream) {
    cublasLtMatmulPreference_t pref = nullptr;
    int init_rc = init_gemm_plan(plan, dtype, batch, m, n, k, trans_b, stride_a, stride_b, stride_c, &pref);
    if (init_rc != 0) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        destroy_lt_plan(plan);
        return init_rc;
    }
    constexpr int MAX_ALGOS = 16;
    cublasLtMatmulHeuristicResult_t heurs[MAX_ALGOS];
    int returned = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(st.handle, plan.op, plan.a, plan.b, plan.c, plan.c, pref,
                                                       MAX_ALGOS, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
        destroy_lt_plan(plan);
        return hs != CUBLAS_STATUS_SUCCESS ? static_cast<int>(hs) : -5;
    }
    plan.algo = heurs[0].algo;
    static const bool no_autotune = (std::getenv("ANIMA_NO_AUTOTUNE") != nullptr);
    if (no_autotune) {
        return 0;
    }
    ensure_disk_autotune_loaded(st);
    auto dit = st.disk_algo_cache.find(key);
    if (dit != st.disk_algo_cache.end()) {
        cublasLtMatmulHeuristicResult_t check_res{};
        if (cublasLtMatmulAlgoCheck(st.handle, plan.op, plan.a, plan.b, plan.c, plan.c, &dit->second, &check_res) ==
                CUBLAS_STATUS_SUCCESS &&
            check_res.workspaceSize <= LT_WORKSPACE_BYTES) {
            plan.algo = dit->second;
            return 0;
        }
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (returned > 1 && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
        autotune_lt_algo(st, plan, heurs, returned, a, b, c, stream);
        st.disk_algo_cache[key] = plan.algo;
        append_disk_autotune_entry(st, key, plan.algo);
    }
    return 0;
}

template <typename T>
int run_gemm_lt(cudaDataType_t dtype, const void* a, const void* b, const void* bias_or_null, void* c, int batch, int m,
                int n, int k, int trans_b, int64_t stride_a, int64_t stride_b, int64_t stride_c, void* stream_ptr) {
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    LtState& st = get_lt_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure()) {
        return -1;
    }
    LtPlanKey key =
        std::make_tuple(static_cast<int>(dtype), batch, m, n, k, trans_b, stride_a, stride_b, stride_c);
    auto it = st.plan_cache.find(key);
    if (it == st.plan_cache.end()) {
        CachedLtPlan plan;
        int rc = create_and_tune_lt_plan(st, key, plan, dtype, batch, m, n, k, trans_b, stride_a, stride_b, stride_c,
                                         a, b, c, stream);
        if (rc != 0) {
            return rc;
        }
        it = st.plan_cache.emplace(key, plan).first;
    }
    const CachedLtPlan& plan = it->second;
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasStatus_t ms = cublasLtMatmul(st.handle, plan.op, &alpha, b, plan.a, a, plan.b, &beta, c, plan.c, c, plan.c,
                                       &plan.algo, st.workspace, LT_WORKSPACE_BYTES, stream);
    if (ms != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(ms);
    }
    if (!bias_or_null) {
        return 0;
    }
    int64_t total = static_cast<int64_t>(batch) * m * n;
    int blocks = static_cast<int>((total + 255) / 256);
    add_row_bias_kernel<T>
        <<<blocks, 256, 0, stream>>>(static_cast<T*>(c), static_cast<const T*>(bias_or_null), total, n);
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

int anima_op_gemm_bf16(const void* a, const void* b, const void* bias_or_null, void* c, int batch, int m, int n, int k,
                       int trans_b, int64_t stride_a, int64_t stride_b, int64_t stride_c, void* stream_ptr) {
    return run_gemm_lt<__nv_bfloat16>(CUDA_R_16BF, a, b, bias_or_null, c, batch, m, n, k, trans_b, stride_a, stride_b,
                                      stride_c, stream_ptr);
}

int anima_op_gemm_f32(const void* a, const void* b, const void* bias_or_null, void* c, int batch, int m, int n, int k,
                      int trans_b, int64_t stride_a, int64_t stride_b, int64_t stride_c, void* stream_ptr) {
    return run_gemm_lt<float>(CUDA_R_32F, a, b, bias_or_null, c, batch, m, n, k, trans_b, stride_a, stride_b, stride_c,
                              stream_ptr);
}

int anima_op_rmsnorm_bf16(const void* x, const void* weight, void* out, int rows, int d, float eps, void* stream_ptr) {
    if (rows <= 0 || d <= 0) {
        return 0;
    }
    int threads = pick_block_threads(d);
    rmsnorm_kernel<__nv_bfloat16><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(out), d, eps);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_rmsnorm_f32(const void* x, const void* weight, void* out, int rows, int d, float eps, void* stream_ptr) {
    if (rows <= 0 || d <= 0) {
        return 0;
    }
    int threads = pick_block_threads(d);
    rmsnorm_kernel<float><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<const float*>(weight), static_cast<float*>(out), d, eps);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_layernorm_bf16(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int rows,
                            int d, float eps, void* stream_ptr) {
    if (rows <= 0 || d <= 0) {
        return 0;
    }
    int threads = pick_block_threads(d);
    layernorm_kernel<__nv_bfloat16><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight_or_null),
        static_cast<const __nv_bfloat16*>(bias_or_null), static_cast<__nv_bfloat16*>(out), d, eps);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_layernorm_f32(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int rows,
                           int d, float eps, void* stream_ptr) {
    if (rows <= 0 || d <= 0) {
        return 0;
    }
    int threads = pick_block_threads(d);
    layernorm_kernel<float><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<const float*>(weight_or_null),
        static_cast<const float*>(bias_or_null), static_cast<float*>(out), d, eps);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_groupnorm_nchw_bf16(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int b,
                                 int c, int hw, int groups, float eps, void* stream_ptr) {
    if (b <= 0 || c <= 0 || hw <= 0 || groups <= 0) {
        return 0;
    }
    int threads = pick_block_threads((c / groups) * hw);
    groupnorm_nchw_kernel<__nv_bfloat16><<<b * groups, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight_or_null),
        static_cast<const __nv_bfloat16*>(bias_or_null), static_cast<__nv_bfloat16*>(out), c, hw, groups, eps);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_groupnorm_nchw_f32(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int b,
                                int c, int hw, int groups, float eps, void* stream_ptr) {
    if (b <= 0 || c <= 0 || hw <= 0 || groups <= 0) {
        return 0;
    }
    int threads = pick_block_threads((c / groups) * hw);
    groupnorm_nchw_kernel<float><<<b * groups, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<const float*>(weight_or_null),
        static_cast<const float*>(bias_or_null), static_cast<float*>(out), c, hw, groups, eps);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
