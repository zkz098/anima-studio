#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "../anima_ops_api.h"

static constexpr size_t WORKSPACE_BYTES = 32ULL * 1024 * 1024;
static constexpr float FP8_E4M3_MAX = 448.0f;
static constexpr float FP4_E2M1_MAX = 6.0f;

struct DeviceState {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;

    uint8_t* x_q = nullptr;
    size_t x_q_cap = 0;

    uint8_t* x_scale = nullptr;
    size_t x_scale_cap = 0;

    __nv_bfloat16* y_pad = nullptr;
    size_t y_pad_cap = 0;

    int32_t* y_i32 = nullptr;
    size_t y_i32_cap = 0;

    float* amax_buf = nullptr;
    float* alpha_buf = nullptr;
    float* beta_zero = nullptr;
    float* beta_one = nullptr;

    float* adaln_stats = nullptr;
    size_t adaln_stats_cap = 0;

    float* rel_l1_pair = nullptr;

    // Dedicated non-blocking copy stream + events for pinned async HtoD streaming.
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_alloc_done = nullptr;
    cudaEvent_t ev_copy_done = nullptr;
    cudaEvent_t ev_slot_free[2] = {nullptr, nullptr};

    // Cached 2D TMA descriptors (8-entry ring cache) for adaln_mxfp8_tma_ws_kernel.
    struct TmapEntry {
        const void* ptr = nullptr;
        int m = 0;
        CUtensorMap map{};
    };
    TmapEntry tmap_cache[8]{};
    int tmap_next = 0;

    using PlanKey = std::tuple<int, int, int, int, int, int>;
    struct CachedPlan {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::map<PlanKey, CachedPlan> plan_cache;
    std::map<PlanKey, cublasLtMatmulAlgo_t> disk_algo_cache;
    std::string autotune_cache_path;
    bool disk_cache_loaded = false;

    // Per-layer delayed amax buffers for single-pass NVFP4 activation quantization.
    // Keyed by (w_ptr, float_bits(w_scale_2)) so layers sharing ping-pong slab addresses remain distinct.
    // Each value points to 2 floats on device: [0] = cur_amax, [1] = next_amax.
    std::map<std::pair<const void*, uint32_t>, float*> delayed_amax_cache;

    float* get_or_create_delayed_amax(const void* w_ptr, float w_scale_2, bool* is_first) {
        uint32_t bits = 0;
        std::memcpy(&bits, &w_scale_2, sizeof(bits));
        auto key = std::make_pair(w_ptr, bits);
        auto it = delayed_amax_cache.find(key);
        if (it != delayed_amax_cache.end()) {
            *is_first = false;
            return it->second;
        }
        float* pair = nullptr;
        if (cudaMalloc(&pair, 2 * sizeof(float)) != cudaSuccess) {
            *is_first = true;
            return nullptr;
        }
        cudaMemset(pair, 0, 2 * sizeof(float));
        delayed_amax_cache.emplace(key, pair);
        *is_first = true;
        return pair;
    }

    std::mutex mu;

    bool ensure_init() {
        if (!handle) {
            if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
        }
        if (!workspace) {
            if (cudaMalloc(&workspace, WORKSPACE_BYTES) != cudaSuccess) {
                return false;
            }
        }
        if (!amax_buf) {
            if (cudaMalloc(&amax_buf, sizeof(float)) != cudaSuccess) return false;
        }
        if (!alpha_buf) {
            if (cudaMalloc(&alpha_buf, sizeof(float)) != cudaSuccess) return false;
        }
        if (!beta_zero) {
            if (cudaMalloc(&beta_zero, sizeof(float)) != cudaSuccess) return false;
            cudaMemset(beta_zero, 0, sizeof(float));
        }
        if (!beta_one) {
            if (cudaMalloc(&beta_one, sizeof(float)) != cudaSuccess) return false;
            float one = 1.0f;
            cudaMemcpy(beta_one, &one, sizeof(float), cudaMemcpyHostToDevice);
        }
        if (!rel_l1_pair) {
            if (cudaMalloc(&rel_l1_pair, 2 * sizeof(float)) != cudaSuccess) return false;
        }
        return true;
    }

    bool ensure_copy_stream() {
        if (!copy_stream) {
            if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
                return false;
            }
        }
        if (!ev_alloc_done) {
            if (cudaEventCreateWithFlags(&ev_alloc_done, cudaEventDisableTiming) != cudaSuccess) {
                return false;
            }
        }
        if (!ev_copy_done) {
            if (cudaEventCreateWithFlags(&ev_copy_done, cudaEventDisableTiming) != cudaSuccess) {
                return false;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (!ev_slot_free[i]) {
                if (cudaEventCreateWithFlags(&ev_slot_free[i], cudaEventDisableTiming) != cudaSuccess) {
                    return false;
                }
            }
        }
        return true;
    }

    bool ensure_x_q(size_t bytes) {
        if (bytes <= x_q_cap) return true;
        if (x_q) cudaFree(x_q);
        size_t alloc = bytes + (bytes >> 2);
        if (cudaMalloc(&x_q, alloc) != cudaSuccess) {
            x_q = nullptr;
            x_q_cap = 0;
            return false;
        }
        x_q_cap = alloc;
        return true;
    }

    bool ensure_x_scale(size_t bytes) {
        if (bytes <= x_scale_cap) return true;
        if (x_scale) cudaFree(x_scale);
        size_t alloc = bytes + (bytes >> 2);
        if (cudaMalloc(&x_scale, alloc) != cudaSuccess) {
            x_scale = nullptr;
            x_scale_cap = 0;
            return false;
        }
        x_scale_cap = alloc;
        return true;
    }

    bool ensure_y_pad(size_t elems) {
        size_t bytes = elems * sizeof(__nv_bfloat16);
        if (bytes <= y_pad_cap) return true;
        if (y_pad) cudaFree(y_pad);
        size_t alloc = bytes + (bytes >> 2);
        if (cudaMalloc(&y_pad, alloc) != cudaSuccess) {
            y_pad = nullptr;
            y_pad_cap = 0;
            return false;
        }
        y_pad_cap = alloc;
        return true;
    }

    bool ensure_y_i32(size_t elems) {
        size_t bytes = elems * sizeof(int32_t);
        if (bytes <= y_i32_cap) return true;
        if (y_i32) cudaFree(y_i32);
        size_t alloc = bytes + (bytes >> 2);
        if (cudaMalloc(&y_i32, alloc) != cudaSuccess) {
            y_i32 = nullptr;
            y_i32_cap = 0;
            return false;
        }
        y_i32_cap = alloc;
        return true;
    }

    bool ensure_adaln_stats(size_t floats) {
        size_t bytes = floats * sizeof(float);
        if (bytes <= adaln_stats_cap) return true;
        if (adaln_stats) cudaFree(adaln_stats);
        size_t alloc = bytes + (bytes >> 2);
        if (cudaMalloc(&adaln_stats, alloc) != cudaSuccess) {
            adaln_stats = nullptr;
            adaln_stats_cap = 0;
            return false;
        }
        adaln_stats_cap = alloc;
        return true;
    }

    // Caller must hold `mu`. Frees transient scratchpads and workspace;
    // `ensure_init()` / `ensure_*()` lazily re-allocate them on next use.
    void release_scratch() {
        if (workspace) {
            cudaFree(workspace);
            workspace = nullptr;
        }
        if (x_q) {
            cudaFree(x_q);
            x_q = nullptr;
            x_q_cap = 0;
        }
        if (x_scale) {
            cudaFree(x_scale);
            x_scale = nullptr;
            x_scale_cap = 0;
        }
        if (y_pad) {
            cudaFree(y_pad);
            y_pad = nullptr;
            y_pad_cap = 0;
        }
        if (y_i32) {
            cudaFree(y_i32);
            y_i32 = nullptr;
            y_i32_cap = 0;
        }
        if (adaln_stats) {
            cudaFree(adaln_stats);
            adaln_stats = nullptr;
            adaln_stats_cap = 0;
        }
    }
};

// Singleton device state defined once in bw_common.cu.
DeviceState& anima_bw_get_state();

// Shared host helper defined in bw_common.cu.
int run_block_scaled_matmul(DeviceState& st, cudaDataType_t ab_type, cublasLtMatmulMatrixScale_t scale_mode,
                            const void* w_ptr, const void* w_scale_ptr, const void* x_q_ptr, const void* x_scale_ptr,
                            void* y_ptr, int M, int M_pad, int N, int K, const void* alpha_ptr,
                            cublasLtPointerMode_t ptr_mode, cudaStream_t stream, float beta_val = 0.0f,
                            bool y_is_padded = false);

// Shared NVFP4 quantization kernels defined in bw_common.cu.
__global__ void compute_amax_bf16_kernel(const __nv_bfloat16* __restrict__ x, size_t n_elems,
                                         float* __restrict__ out_amax);
__global__ void compute_nvfp4_alpha_kernel(const float* __restrict__ x_amax, float w_scale_2,
                                           float* __restrict__ out_alpha);
__global__ void quantize_bf16_to_nvfp4_blocked_kernel(const __nv_bfloat16* __restrict__ x,
                                                      const float* __restrict__ x_amax, uint8_t* __restrict__ out_q,
                                                      uint8_t* __restrict__ out_scale, float w_scale_2,
                                                      float* __restrict__ out_alpha, float headroom,
                                                      float* __restrict__ next_amax, int M, int M_pad, int K,
                                                      int scale_cols, int scale_cols_pad, int n_cb);

__global__ void adaln_to_nvfp4_blocked_kernel(const __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ scale,
                                              const __nv_bfloat16* __restrict__ shift,
                                              const float* __restrict__ stats_buf, const float* __restrict__ x_amax,
                                              uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale,
                                              float w_scale_2, float* __restrict__ out_alpha, int M, int M_pad, int S,
                                              int D, int mod_stride, int scale_cols, int scale_cols_pad, int n_cb);

// Shared device helpers (inlined identically across all translation units).
__device__ __forceinline__ size_t blocked_index(int r, int c, int n_cb) {
    int rb = r >> 7;
    int r_local = r & 127;
    int g = r_local >> 5;
    int r_in = r_local & 31;
    int cb = c >> 2;
    int c_in = c & 3;
    return (static_cast<size_t>(((rb * n_cb + cb) * 32 + r_in) * 4 + g) << 2) + c_in;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_byte(float v) {
    __nv_fp8_e4m3 q(v);
    return *reinterpret_cast<const uint8_t*>(&q);
}

__device__ __forceinline__ uint8_t f32_to_e8m0_scale(float amax) {
    if (amax <= 0.0f || !isfinite(amax)) {
        return 127;
    }
    float ratio = amax * (1.0f / FP8_E4M3_MAX);
    uint32_t bits = __float_as_uint(ratio);
    int exp_val = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & 0x007FFFFFu) {
        exp_val += 1;
    }
    if (exp_val < 1) exp_val = 1;
    if (exp_val > 254) exp_val = 254;
    return static_cast<uint8_t>(exp_val);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t b) { return ldexpf(1.0f, static_cast<int>(b) - 127); }

__device__ __forceinline__ uint8_t f32x2_to_nvfp4_byte(float even_val, float odd_val) {
    // cuBLASLt/ComfyUI NVFP4 byte layout: high nibble = even, low nibble = odd.
    // __nv_cvt_float2_to_fp4x2 places .y in high nibble and .x in low nibble.
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(odd_val, even_val), __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i, assumed;
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
    return __int_as_float(old);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem) {
    v = warp_reduce_max(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? smem[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// Each thread handles 1 group of 16 BF16 elements (one NVFP4 scale block, 8 packed bytes).
// When `next_amax != nullptr`, all 256 threads participate in a block-wide max reduction

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    v = warp_reduce_sum(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float gelu_erf_f32(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f)); }
