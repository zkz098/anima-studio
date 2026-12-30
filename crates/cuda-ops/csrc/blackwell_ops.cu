#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <glob.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <tuple>
#include <vector>

namespace {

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

    struct CachedPlan {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::map<std::tuple<int, int, int, int, int, int>, CachedPlan> plan_cache;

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
};

DeviceState& get_state() {
    static DeviceState s;
    return s;
}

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
    return smem[0];
}

// Each thread handles 1 group of 16 BF16 elements (one NVFP4 scale block, 8 packed bytes).
// When `next_amax != nullptr`, all 256 threads participate in a block-wide max reduction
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
    return smem[0];
}

// 1. Fused RMSNorm BF16 — 4 warps/block when D <= 256 (zero __syncthreads()).
__global__ void fused_rmsnorm_warp_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                               __nv_bfloat16* __restrict__ out, int rows, int D, float eps) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * D;

    if ((D & 7) == 0 && D <= 256) {
        int n_vec = D >> 3;
        float sum_sq = 0.0f;
        uint4 pack;
        bool active = (lane < n_vec);
        if (active) {
            pack = reinterpret_cast<const uint4*>(xr)[lane];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);
        if (active) {
            uint4 wp = reinterpret_cast<const uint4*>(w)[lane];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&pack);
            const __nv_bfloat162* wptr = reinterpret_cast<const __nv_bfloat162*>(&wp);
            uint4 op;
            __nv_bfloat162* optr = reinterpret_cast<__nv_bfloat162*>(&op);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xp[i]);
                float2 wf = __bfloat1622float2(wptr[i]);
                optr[i] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
            }
            reinterpret_cast<uint4*>(orow)[lane] = op;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int c = lane; c < D; c += 32) {
        float f = __bfloat162float(xr[c]);
        sum_sq += f * f;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    for (int c = lane; c < D; c += 32) {
        float f = __bfloat162float(xr[c]) * inv_rms * __bfloat162float(w[c]);
        orow[c] = __float2bfloat16(f);
    }
}

__global__ void fused_rmsnorm_block_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                int rows, int D, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * D;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float f = __bfloat162float(xr[c]);
        sum_sq += f * f;
    }
    sum_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float f = __bfloat162float(xr[c]) * inv_rms * __bfloat162float(w[c]);
        orow[c] = __float2bfloat16(f);
    }
}

// 2. Fused AdaLN LayerNorm (affine-free LayerNorm + (1+scale)*x + shift) BF16.
// Fast register-resident specialization for D == 2048 (8 BF16s per thread, 256 threads).
__global__ void fused_adaln_layernorm_d2048_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ scale,
                                                        const __nv_bfloat16* __restrict__ shift,
                                                        __nv_bfloat16* __restrict__ out, int S, int mod_stride,
                                                        float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    int v = threadIdx.x;

    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 2048)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        sum += f.x + f.y;
    }
    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);

    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    const uint4 scv = reinterpret_cast<const uint4*>(scale + static_cast<size_t>(g) * mod_stride)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(shift + static_cast<size_t>(g) * mod_stride)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        op[i] = __floats2bfloat162_rn(y0, y1);
    }
    reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * 2048)[v] = ov;
}

__global__ void fused_adaln_layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                  const __nv_bfloat16* __restrict__ scale,
                                                  const __nv_bfloat16* __restrict__ shift,
                                                  __nv_bfloat16* __restrict__ out, int S, int D, int mod_stride,
                                                  float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    const __nv_bfloat16* scr = scale + static_cast<size_t>(g) * mod_stride;
    const __nv_bfloat16* shr = shift + static_cast<size_t>(g) * mod_stride;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        sum += __bfloat162float(xr[c]);
    }
    float mean = block_reduce_sum_256(sum, smem) / static_cast<float>(D);

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float diff = __bfloat162float(xr[c]) - mean;
        sum_sq += diff * diff;
    }
    float var = block_reduce_sum_256(sum_sq, smem) / static_cast<float>(D);
    float inv_std = rsqrtf(var + eps);

    if ((D & 7) == 0) {
        int n_vec = D >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* scv = reinterpret_cast<const uint4*>(scr);
        const uint4* shv = reinterpret_cast<const uint4*>(shr);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (int v = threadIdx.x; v < n_vec; v += blockDim.x) {
            uint4 xp = xv[v];
            uint4 scp = scv[v];
            uint4 shp = shv[v];
            uint4 op;
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
            const __nv_bfloat162* sc2 = reinterpret_cast<const __nv_bfloat162*>(&scp);
            const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&shp);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(x2[i]);
                float2 scf = __bfloat1622float2(sc2[i]);
                float2 shf = __bfloat1622float2(sh2[i]);
                float y0 = (xf.x - mean) * inv_std * (1.0f + scf.x) + shf.x;
                float y1 = (xf.y - mean) * inv_std * (1.0f + scf.y) + shf.y;
                o2[i] = __floats2bfloat162_rn(y0, y1);
            }
            ov[v] = op;
        }
    } else {
        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            float y = (__bfloat162float(xr[c]) - mean) * inv_std * (1.0f + __bfloat162float(scr[c])) +
                      __bfloat162float(shr[c]);
            orow[c] = __float2bfloat16(y);
        }
    }
}

// 3. Fused 3D split-half RoPE in [B, S, H, D] layout (matches FA2 directly with zero transpose).
__global__ void fused_rope_3d_bshd_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ cos_ptr,
                                               const __nv_bfloat16* __restrict__ sin_ptr,
                                               __nv_bfloat16* __restrict__ out, int total_pairs, int S, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    int half = D >> 1;
    int j = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int s = tmp % S;
    int b = tmp / S;

    size_t x_base = ((static_cast<size_t>(b) * S + s) * H + h) * D;
    size_t cs_base = static_cast<size_t>(s) * D;

    float x0 = __bfloat162float(x[x_base + j]);
    float x1 = __bfloat162float(x[x_base + j + half]);
    float c0 = __bfloat162float(cos_ptr[cs_base + j]);
    float s0 = __bfloat162float(sin_ptr[cs_base + j]);
    float c1 = __bfloat162float(cos_ptr[cs_base + j + half]);
    float s1 = __bfloat162float(sin_ptr[cs_base + j + half]);

    out[x_base + j] = __float2bfloat16(x0 * c0 - x1 * s0);
    out[x_base + j + half] = __float2bfloat16(x1 * c1 + x0 * s1);
}

// 4. Fused residual gate: out = x + y * gate (x,y: [G, S, D], gate: [G, gate_stride]).
__global__ void fused_residual_gate_vec_bf16_kernel(const uint4* __restrict__ x, const uint4* __restrict__ y,
                                                    const uint4* __restrict__ gate, uint4* __restrict__ out,
                                                    size_t total_vec, int S, int D_vec, int gate_stride_vec) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    size_t row = idx / D_vec;
    int c = static_cast<int>(idx % D_vec);
    int g = static_cast<int>(row / S);

    uint4 xv = x[idx];
    uint4 yv = y[idx];
    uint4 gv = gate[static_cast<size_t>(g) * gate_stride_vec + c];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xp[i]);
        float2 yf = __bfloat1622float2(yp[i]);
        float2 gf = __bfloat1622float2(gp[i]);
        op[i] = __floats2bfloat162_rn(xf.x + yf.x * gf.x, xf.y + yf.y * gf.y);
    }
    out[idx] = ov;
}

__global__ void fused_residual_gate_scalar_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                       const __nv_bfloat16* __restrict__ y,
                                                       const __nv_bfloat16* __restrict__ gate,
                                                       __nv_bfloat16* __restrict__ out, size_t total_elems, int S,
                                                       int D, int gate_stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    size_t row = idx / D;
    int c = static_cast<int>(idx % D);
    int g = static_cast<int>(row / S);
    float v = __bfloat162float(x[idx]) +
              __bfloat162float(y[idx]) * __bfloat162float(gate[static_cast<size_t>(g) * gate_stride + c]);
    out[idx] = __float2bfloat16(v);
}

// 5. Fused AdaLN LayerNorm -> NVFP4 blocked quantization (zero BF16 intermediate roundtrip!).
__global__ void adaln_stats_and_amax_d2048_kernel(const __nv_bfloat16* __restrict__ x,
                                                  const __nv_bfloat16* __restrict__ scale,
                                                  const __nv_bfloat16* __restrict__ shift, float* __restrict__ stats,
                                                  float* __restrict__ out_amax, int S, int mod_stride, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    int v = threadIdx.x;

    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 2048)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        sum += f.x + f.y;
    }
    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);

    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    if (v == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = inv_std;
    }

    const uint4 scv = reinterpret_cast<const uint4*>(scale + static_cast<size_t>(g) * mod_stride)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(shift + static_cast<size_t>(g) * mod_stride)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }
    float row_max = block_reduce_max_256(local_max, smem);
    if (v == 0) {
        atomicMaxFloat(out_amax, row_max);
    }
}

__global__ void adaln_stats_and_amax_kernel(const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ scale,
                                            const __nv_bfloat16* __restrict__ shift, float* __restrict__ stats,
                                            float* __restrict__ out_amax, int S, int D, int mod_stride, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    const __nv_bfloat16* scr = scale + static_cast<size_t>(g) * mod_stride;
    const __nv_bfloat16* shr = shift + static_cast<size_t>(g) * mod_stride;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        sum += __bfloat162float(xr[c]);
    }
    float mean = block_reduce_sum_256(sum, smem) / static_cast<float>(D);

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float diff = __bfloat162float(xr[c]) - mean;
        sum_sq += diff * diff;
    }
    float var = block_reduce_sum_256(sum_sq, smem) / static_cast<float>(D);
    float inv_std = rsqrtf(var + eps);

    if (threadIdx.x == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = inv_std;
    }

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float y =
            (__bfloat162float(xr[c]) - mean) * inv_std * (1.0f + __bfloat162float(scr[c])) + __bfloat162float(shr[c]);
        local_max = fmaxf(local_max, fabsf(y));
    }
    float row_max = block_reduce_max_256(local_max, smem);
    if (threadIdx.x == 0) {
        atomicMaxFloat(out_amax, row_max);
    }
}

__global__ void adaln_to_nvfp4_blocked_kernel(const __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ scale,
                                              const __nv_bfloat16* __restrict__ shift, const float* __restrict__ stats,
                                              const float* __restrict__ x_amax, uint8_t* __restrict__ out_q,
                                              uint8_t* __restrict__ out_scale, float w_scale_2,
                                              float* __restrict__ out_alpha, int M, int M_pad, int S, int D,
                                              int mod_stride, int scale_cols, int scale_cols_pad, int n_cb) {
    int total_groups = M_pad * scale_cols_pad;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    float x_scale_2 = fmaxf((*x_amax) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    if (gid == 0 && out_alpha != nullptr) {
        *out_alpha = x_scale_2 * w_scale_2;
    }

    int r = gid / scale_cols_pad;
    int sc = gid % scale_cols_pad;
    size_t s_idx = blocked_index(r, sc, n_cb);
    int packed_cols = D >> 1;

    if (r >= M || sc >= scale_cols) {
        out_scale[s_idx] = 0;
        if (r < M_pad && sc < scale_cols) {
            uint8_t* dst = out_q + static_cast<size_t>(r) * packed_cols + sc * 8;
            *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
        }
        return;
    }

    int g = r / S;
    float mean = stats[2 * r];
    float inv_std = stats[2 * r + 1];

    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * D + sc * 16;
    const __nv_bfloat16* scr = scale + static_cast<size_t>(g) * mod_stride + sc * 16;
    const __nv_bfloat16* shr = shift + static_cast<size_t>(g) * mod_stride + sc * 16;

    float vals[16];
    float amax = 0.0f;
    const uint4 x0 = *reinterpret_cast<const uint4*>(xr);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xr + 8);
    const uint4 s0 = *reinterpret_cast<const uint4*>(scr);
    const uint4 s1 = *reinterpret_cast<const uint4*>(scr + 8);
    const uint4 h0 = *reinterpret_cast<const uint4*>(shr);
    const uint4 h1 = *reinterpret_cast<const uint4*>(shr + 8);
    const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const __nv_bfloat162* s0p = reinterpret_cast<const __nv_bfloat162*>(&s0);
    const __nv_bfloat162* s1p = reinterpret_cast<const __nv_bfloat162*>(&s1);
    const __nv_bfloat162* h0p = reinterpret_cast<const __nv_bfloat162*>(&h0);
    const __nv_bfloat162* h1p = reinterpret_cast<const __nv_bfloat162*>(&h1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf0 = __bfloat1622float2(x0p[i]);
        float2 sf0 = __bfloat1622float2(s0p[i]);
        float2 hf0 = __bfloat1622float2(h0p[i]);
        float y0 = (xf0.x - mean) * inv_std * (1.0f + sf0.x) + hf0.x;
        float y1 = (xf0.y - mean) * inv_std * (1.0f + sf0.y) + hf0.y;
        vals[2 * i] = y0;
        vals[2 * i + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));

        float2 xf1 = __bfloat1622float2(x1p[i]);
        float2 sf1 = __bfloat1622float2(s1p[i]);
        float2 hf1 = __bfloat1622float2(h1p[i]);
        float y2 = (xf1.x - mean) * inv_std * (1.0f + sf1.x) + hf1.x;
        float y3 = (xf1.y - mean) * inv_std * (1.0f + sf1.y) + hf1.y;
        vals[8 + 2 * i] = y2;
        vals[8 + 2 * i + 1] = y3;
        amax = fmaxf(amax, fmaxf(fabsf(y2), fabsf(y3)));
    }

    float bs_f = fminf((amax / FP4_E2M1_MAX) / x_scale_2, FP8_E4M3_MAX);
    uint8_t bs_byte = f32_to_e4m3_byte(bs_f);
    __nv_fp8_e4m3 bs_q;
    *reinterpret_cast<uint8_t*>(&bs_q) = bs_byte;
    float eff_scale = x_scale_2 * static_cast<float>(bs_q);
    float inv_s = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
    out_scale[s_idx] = bs_byte;

    uint8_t* dst = out_q + static_cast<size_t>(r) * packed_cols + sc * 8;
    uint8_t packed[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        packed[k] = f32x2_to_nvfp4_byte(vals[2 * k] * inv_s, vals[2 * k + 1] * inv_s);
    }
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(packed);
}

// Warp-Tiled WMMA Tensor Core FlashAttention-2 (register-resident O accumulator, O(S) memory).
// Geometry: 4 warps = 128 threads, Br = 64 (16 query rows per warp), Bc = 32 (2 WMMA tiles).
// Dynamic SMEM: ONLY s_q (16 KB) + s_k (8 KB) + s_v (8 KB) + s_scores/s_p (8 KB) = 40 KB at D=128!
// Keeping o_frag[K_STEPS] in registers eliminates s_o (32 KB) and 4 MB/block of SMEM round-trips.
template <int HEAD_DIM>
__global__ void flash_attn_wmma_bf16_kernel(const __nv_bfloat16* __restrict__ q_ptr,
                                            const __nv_bfloat16* __restrict__ k_ptr,
                                            const __nv_bfloat16* __restrict__ v_ptr, __nv_bfloat16* __restrict__ o_ptr,
                                            int Sq, int Sk, float scale, int is_causal) {
    using namespace nvcuda;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int N_WARPS = 4;
    constexpr int THREADS = N_WARPS * 32;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int BC_TILES = BC / 16;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_k = s_q + BR * HEAD_DIM;
    __nv_bfloat16* s_v = s_k + BC * HEAD_DIM;
    float* s_scores = reinterpret_cast<float*>(s_v + BC * HEAD_DIM);
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_scores + BR * BC);
    float* s_m = reinterpret_cast<float*>(s_p + BR * BC);
    float* s_l = s_m + BR;
    float* s_alpha = s_l + BR;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int q_block_start = q_tile * BR;
    size_t q_base = (static_cast<size_t>(bh) * Sq) * HEAD_DIM;
    size_t kv_base = (static_cast<size_t>(bh) * Sk) * HEAD_DIM;

    // 1. Vectorized load of Q tile [BR, HEAD_DIM] into shared memory.
    constexpr int Q_VEC = (BR * HEAD_DIM) / 8;
    for (int i = tid; i < Q_VEC; i += THREADS) {
        int elem = i * 8;
        int r = elem / HEAD_DIM;
        int c = elem % HEAD_DIM;
        int gr = q_block_start + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (gr < Sq) {
            val = *reinterpret_cast<const uint4*>(q_ptr + q_base + gr * HEAD_DIM + c);
        }
        *reinterpret_cast<uint4*>(s_q + elem) = val;
    }

    if (tid < BR) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    int warp_row = warp_id * 16;

    // Register-resident Q and O fragments for this warp (16 rows x HEAD_DIM).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[K_STEPS];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[K_STEPS];
#pragma unroll
    for (int k_step = 0; k_step < K_STEPS; ++k_step) {
        wmma::fill_fragment(o_frag[k_step], 0.0f);
        wmma::load_matrix_sync(q_frag[k_step], s_q + warp_row * HEAD_DIM + k_step * 16, HEAD_DIM);
    }

    int max_kv = is_causal ? min(Sk, q_block_start + BR) : Sk;

    for (int kv_start = 0; kv_start < max_kv; kv_start += BC) {
        // 2. Vectorized load of K and V tiles [BC, HEAD_DIM].
        constexpr int KV_VEC = (BC * HEAD_DIM) / 8;
        for (int i = tid; i < KV_VEC; i += THREADS) {
            int elem = i * 8;
            int r = elem / HEAD_DIM;
            int c = elem % HEAD_DIM;
            int gr = kv_start + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gr < Sk) {
                kv = *reinterpret_cast<const uint4*>(k_ptr + kv_base + gr * HEAD_DIM + c);
                vv = *reinterpret_cast<const uint4*>(v_ptr + kv_base + gr * HEAD_DIM + c);
            }
            *reinterpret_cast<uint4*>(s_k + elem) = kv;
            *reinterpret_cast<uint4*>(s_v + elem) = vv;
        }
        __syncthreads();

// 3. Tensor Core Q @ K^T -> s_scores[warp_row..+16, 0..BC]
#pragma unroll
        for (int j_tile = 0; j_tile < BC_TILES; ++j_tile) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k_step = 0; k_step < K_STEPS; ++k_step) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, s_k + (j_tile * 16) * HEAD_DIM + k_step * 16, HEAD_DIM);
                wmma::mma_sync(acc, q_frag[k_step], b_frag, acc);
            }
            wmma::store_matrix_sync(s_scores + warp_row * BC + j_tile * 16, acc, BC, wmma::mem_row_major);
        }
        __syncwarp();

        // 4. Warp-parallel online softmax (reads s_scores[warp], writes s_p[warp] safely after reading).
        int r_in_warp = lane >> 1;
        int half = lane & 1;
        int r_blk = warp_row + r_in_warp;
        int g_q = q_block_start + r_blk;
        int col_start = half * 16;

        float row_max = -INFINITY;
        float vals[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            int col = col_start + c;
            int g_k = kv_start + col;
            if (g_q >= Sq || g_k >= Sk || (is_causal && g_k > g_q)) {
                vals[c] = -INFINITY;
            } else {
                float s = s_scores[r_blk * BC + col] * scale;
                vals[c] = s;
                if (s > row_max) row_max = s;
            }
        }
        __syncwarp(); // ensure all threads in warp finished reading s_scores before writing aliased s_p!

        float other_max = __shfl_xor_sync(0xffffffff, row_max, 1);
        float m_tile = fmaxf(row_max, other_max);

        float m_old = s_m[r_blk];
        float m_new = fmaxf(m_old, m_tile);
        float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);

        float row_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            float p = (vals[c] == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(vals[c] - m_new);
            row_sum += p;
            s_p[r_blk * BC + col_start + c] = __float2bfloat16(p);
        }
        float other_sum = __shfl_xor_sync(0xffffffff, row_sum, 1);
        float l_tile = row_sum + other_sum;

        if (half == 0) {
            s_m[r_blk] = m_new;
            s_l[r_blk] = s_l[r_blk] * alpha + l_tile;
            s_alpha[r_blk] = alpha;
        }
        __syncwarp();

        // Rescale register-resident O accumulator via exact WMMA fragment row mapping!
        // For accumulator 16x16x16 on Volta/Ampere/Hopper/Blackwell:
        // group_id = lane >> 2 (rows group_id and group_id+8):
        //   elem 0,1,4,5 belong to row group_id; elem 2,3,6,7 belong to row group_id+8.
        int group_id = lane >> 2;
        float a0 = s_alpha[warp_row + group_id];
        float a1 = s_alpha[warp_row + group_id + 8];
#pragma unroll
        for (int d_tile = 0; d_tile < K_STEPS; ++d_tile) {
            o_frag[d_tile].x[0] *= a0;
            o_frag[d_tile].x[1] *= a0;
            o_frag[d_tile].x[4] *= a0;
            o_frag[d_tile].x[5] *= a0;
            o_frag[d_tile].x[2] *= a1;
            o_frag[d_tile].x[3] *= a1;
            o_frag[d_tile].x[6] *= a1;
            o_frag[d_tile].x[7] *= a1;
        }

// 5. Tensor Core O += P @ V directly into register-resident o_frag!
#pragma unroll
        for (int bc_t = 0; bc_t < BC_TILES; ++bc_t) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag;
            wmma::load_matrix_sync(p_frag, s_p + warp_row * BC + bc_t * 16, BC);
#pragma unroll
            for (int d_tile = 0; d_tile < K_STEPS; ++d_tile) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
                wmma::load_matrix_sync(v_frag, s_v + (bc_t * 16) * HEAD_DIM + d_tile * 16, HEAD_DIM);
                wmma::mma_sync(o_frag[d_tile], p_frag, v_frag, o_frag[d_tile]);
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: divide register-resident O by l and reuse s_q as staging buffer for coalesced BF16 store.
    int group_id = lane >> 2;
    float l0 = s_l[warp_row + group_id];
    float l1 = s_l[warp_row + group_id + 8];
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float* s_out =
        reinterpret_cast<float*>(s_q); // reuse s_q (16/32 KB) only wait: s_q is 16KB for D=128 (BF16) -> 64*128*2=16KB!
    // Use s_q (16 KB) in two halves or write elementwise via o_frag -> BF16 directly using s_scores (8KB) per warp?
    // Even simpler: store per-tile 16x16 float into s_scores[warp_id*256] (only 1KB per warp!) and write BF16 to global!
    float* s_tile_out = s_scores + warp_id * 256;
#pragma unroll
    for (int d_tile = 0; d_tile < K_STEPS; ++d_tile) {
        o_frag[d_tile].x[0] *= inv0;
        o_frag[d_tile].x[1] *= inv0;
        o_frag[d_tile].x[4] *= inv0;
        o_frag[d_tile].x[5] *= inv0;
        o_frag[d_tile].x[2] *= inv1;
        o_frag[d_tile].x[3] *= inv1;
        o_frag[d_tile].x[6] *= inv1;
        o_frag[d_tile].x[7] *= inv1;
        wmma::store_matrix_sync(s_tile_out, o_frag[d_tile], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int rr = idx >> 4;
            int cc = idx & 15;
            int gr = q_block_start + warp_row + rr;
            if (gr < Sq) {
                o_ptr[q_base + gr * HEAD_DIM + d_tile * 16 + cc] = __float2bfloat16(s_tile_out[idx]);
            }
        }
        __syncwarp();
    }
    (void)s_out;
}

int run_block_scaled_matmul(DeviceState& st, cudaDataType_t ab_type, cublasLtMatmulMatrixScale_t scale_mode,
                            const void* w_ptr, const void* w_scale_ptr, const void* x_q_ptr, const void* x_scale_ptr,
                            void* y_ptr, int M, int M_pad, int N, int K, const void* alpha_ptr,
                            cublasLtPointerMode_t ptr_mode, cudaStream_t stream, float beta_val = 0.0f) {
    int has_beta = (beta_val != 0.0f) ? 1 : 0;
    auto key = std::make_tuple(static_cast<int>(ab_type), static_cast<int>(ptr_mode), M_pad, N, K, has_beta);

    const void* beta_ptr = (ptr_mode == CUBLASLT_POINTER_MODE_DEVICE)
                               ? static_cast<const void*>(has_beta ? st.beta_one : st.beta_zero)
                               : &beta_val;
    void* d_out = y_ptr;
    if (M_pad != M) {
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
            return -13;
        }

        plan.algo = heuristics[0].algo;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        if (returned > 1 && cap_status == cudaStreamCaptureStatusNone && std::getenv("ANIMA_NO_AUTOTUNE") == nullptr) {
            void* tune_out = d_out;
            bool can_tune = true;
            if (has_beta) {
                if (st.ensure_y_pad(static_cast<size_t>(M_pad) * N)) {
                    tune_out = st.y_pad;
                } else {
                    can_tune = false;
                }
            }
            cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
            if (can_tune && cudaEventCreate(&ev_start) == cudaSuccess && cudaEventCreate(&ev_stop) == cudaSuccess) {
                float best_ms = 1e30f;
                int best_idx = 0;
                for (int i = 0; i < returned; ++i) {
                    cublasStatus_t w_st =
                        cublasLtMatmul(st.handle, plan.op_desc, alpha_ptr, w_ptr, plan.a_desc, x_q_ptr, plan.b_desc,
                                       beta_ptr, tune_out, plan.c_desc, tune_out, plan.c_desc, &heuristics[i].algo,
                                       st.workspace, WORKSPACE_BYTES, stream);
                    if (w_st != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(ev_start, stream);
                    bool ok = true;
                    for (int rep = 0; rep < 2; ++rep) {
                        if (cublasLtMatmul(st.handle, plan.op_desc, alpha_ptr, w_ptr, plan.a_desc, x_q_ptr, plan.b_desc,
                                           beta_ptr, tune_out, plan.c_desc, tune_out, plan.c_desc, &heuristics[i].algo,
                                           st.workspace, WORKSPACE_BYTES, stream) != CUBLAS_STATUS_SUCCESS) {
                            ok = false;
                            break;
                        }
                    }
                    cudaEventRecord(ev_stop, stream);
                    if (!ok) continue;
                    if (cudaEventSynchronize(ev_stop) != cudaSuccess) continue;
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
                plan.algo = heuristics[best_idx].algo;
                cudaEventDestroy(ev_start);
                cudaEventDestroy(ev_stop);
            }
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
        return -15;
    }

    if (M_pad != M) {
        cudaMemcpyAsync(y_ptr, d_out, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                        stream);
    }

    return 0;
}

} // namespace

extern "C" {

int anima_mxfp8_linear_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked, void* y_bf16, int M,
                            int N, int K, void* stream_ptr) {
    if ((K % 32) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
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
                                   stream);
}

int anima_nvfp4_linear_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                            void* y_bf16, int M, int N, int K, void* stream_ptr) {
    if ((K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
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
        int amax_blocks = static_cast<int>(min(static_cast<size_t>(256), (n_elems + 255) / 256));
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
                                   CUBLASLT_POINTER_MODE_DEVICE, stream);
}

int anima_flash_attn_bf16(const void* q_ptr, const void* k_ptr, const void* v_ptr, void* o_ptr, int B, int H, int Sq,
                          int Sk, int D, float scale, int is_causal, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BR = 64;
    constexpr int BC = 32;
    int grid_x = (Sq + BR - 1) / BR;
    dim3 grid(grid_x, B * H);
    dim3 block(128);

    if (D == 128) {
        static bool attr_set_128 = false;
        size_t smem = (BR * 128 + 2 * BC * 128 + BR * BC) * sizeof(__nv_bfloat16) + (BR * BC + 3 * BR) * sizeof(float);
        if (!attr_set_128) {
            cudaFuncSetAttribute(flash_attn_wmma_bf16_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
            attr_set_128 = true;
        }
        flash_attn_wmma_bf16_kernel<128><<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr), reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr), reinterpret_cast<__nv_bfloat16*>(o_ptr), Sq, Sk, scale,
            is_causal);
        return 0;
    }
    if (D == 64) {
        static bool attr_set_64 = false;
        size_t smem = (BR * 64 + 2 * BC * 64 + BR * BC) * sizeof(__nv_bfloat16) + (BR * BC + 3 * BR) * sizeof(float);
        if (!attr_set_64) {
            cudaFuncSetAttribute(flash_attn_wmma_bf16_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
            attr_set_64 = true;
        }
        flash_attn_wmma_bf16_kernel<64><<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr), reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr), reinterpret_cast<__nv_bfloat16*>(o_ptr), Sq, Sk, scale,
            is_causal);
        return 0;
    }
    return -1;
}

int anima_cuda_graph_begin_capture(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaStreamBeginCapture failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    return 0;
}

int anima_cuda_graph_end_capture(void* stream_ptr, void** out_exec) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess || !graph) {
        fprintf(stderr, "cudaStreamEndCapture failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return err != cudaSuccess ? static_cast<int>(err) : -1;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess || !exec) {
        fprintf(stderr, "cudaGraphInstantiate failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return err != cudaSuccess ? static_cast<int>(err) : -2;
    }
    *out_exec = exec;
    return 0;
}

int anima_cuda_graph_abort_capture(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
    return static_cast<int>(err);
}

int anima_cuda_graph_launch(void* exec_ptr, void* stream_ptr) {
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(exec_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaGraphLaunch(exec, stream);
    return static_cast<int>(err);
}

int anima_cuda_graph_destroy(void* exec_ptr) {
    if (!exec_ptr) return 0;
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(exec_ptr);
    cudaError_t err = cudaGraphExecDestroy(exec);
    return static_cast<int>(err);
}

int anima_cuda_memcpy_dtod_async(void* dst, const void* src, size_t bytes, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    return static_cast<int>(err);
}

int anima_cuda_stream_sync(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(cudaStreamSynchronize(stream));
}

int anima_fused_rmsnorm_bf16(const void* x, const void* w, void* out, int rows, int D, float eps, void* stream_ptr) {
    if (rows <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (D <= 256) {
        int blocks = (rows + 3) / 4;
        fused_rmsnorm_warp_bf16_kernel<<<blocks, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x),
                                                                   reinterpret_cast<const __nv_bfloat16*>(w),
                                                                   reinterpret_cast<__nv_bfloat16*>(out), rows, D, eps);
    } else {
        fused_rmsnorm_block_bf16_kernel<<<rows, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x),
                                                                  reinterpret_cast<const __nv_bfloat16*>(w),
                                                                  reinterpret_cast<__nv_bfloat16*>(out), rows, D, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_fused_adaln_layernorm_bf16(const void* x, const void* scale, const void* shift, void* out, int G, int S,
                                     int D, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int rows = G * S;
    if (D == 2048) {
        fused_adaln_layernorm_d2048_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift), reinterpret_cast<__nv_bfloat16*>(out), S, D, eps);
    } else {
        fused_adaln_layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift), reinterpret_cast<__nv_bfloat16*>(out), S, D, D, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_fused_adaln_layernorm_packed_bf16(const void* x, const void* mod_sum, void* out, int G, int S, int D,
                                            int mod_stride, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0 || mod_stride < 2 * D) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int rows = G * S;
    const auto* shift = reinterpret_cast<const __nv_bfloat16*>(mod_sum);
    const auto* scale = shift + D;
    if (D == 2048 && (mod_stride & 7) == 0) {
        fused_adaln_layernorm_d2048_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), scale, shift, reinterpret_cast<__nv_bfloat16*>(out), S,
            mod_stride, eps);
    } else {
        fused_adaln_layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), scale,
                                                                    shift, reinterpret_cast<__nv_bfloat16*>(out), S, D,
                                                                    mod_stride, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_fused_rope_3d_bshd_bf16(const void* x, const void* cos_ptr, const void* sin_ptr, void* out, int B, int S,
                                  int H, int D, void* stream_ptr) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0 || (D & 1) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_pairs = B * S * H * (D >> 1);
    int threads = 256;
    int blocks = (total_pairs + threads - 1) / threads;
    fused_rope_3d_bshd_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(cos_ptr),
        reinterpret_cast<const __nv_bfloat16*>(sin_ptr), reinterpret_cast<__nv_bfloat16*>(out), total_pairs, S, H, D);
    return static_cast<int>(cudaGetLastError());
}

int anima_fused_residual_gate_bf16(const void* x, const void* y, const void* gate, void* out, int G, int S, int D,
                                   void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if ((D & 7) == 0) {
        int d_vec = D >> 3;
        size_t total_vec = static_cast<size_t>(G) * S * d_vec;
        int threads = 256;
        int blocks = static_cast<int>((total_vec + threads - 1) / threads);
        fused_residual_gate_vec_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(gate),
            reinterpret_cast<uint4*>(out), total_vec, S, d_vec, d_vec);
    } else {
        size_t total_elems = static_cast<size_t>(G) * S * D;
        int threads = 256;
        int blocks = static_cast<int>((total_elems + threads - 1) / threads);
        fused_residual_gate_scalar_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<__nv_bfloat16*>(out), total_elems, S, D, D);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_fused_residual_gate_packed_bf16(const void* x, const void* y, const void* mod_sum, void* out, int G, int S,
                                          int D, int mod_stride, void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0 || mod_stride < 3 * D) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* gate = reinterpret_cast<const __nv_bfloat16*>(mod_sum) + 2 * D;
    if ((D & 7) == 0 && (mod_stride & 7) == 0) {
        int d_vec = D >> 3;
        int stride_vec = mod_stride >> 3;
        size_t total_vec = static_cast<size_t>(G) * S * d_vec;
        int threads = 256;
        int blocks = static_cast<int>((total_vec + threads - 1) / threads);
        fused_residual_gate_vec_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(gate),
            reinterpret_cast<uint4*>(out), total_vec, S, d_vec, stride_vec);
    } else {
        size_t total_elems = static_cast<size_t>(G) * S * D;
        int threads = 256;
        int blocks = static_cast<int>((total_elems + threads - 1) / threads);
        fused_residual_gate_scalar_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y), gate,
            reinterpret_cast<__nv_bfloat16*>(out), total_elems, S, D, mod_stride);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_adaln_quantize_nvfp4_bf16(const void* x, const void* scale, const void* shift, void* out_q, void* out_scale,
                                    void* out_amax, int G, int S, int D, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0 || (D % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = G * S;
    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = D / 16;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;

    if (!st.ensure_adaln_stats(static_cast<size_t>(M) * 2)) return -3;

    cudaMemsetAsync(out_amax, 0, sizeof(float), stream);
    if (D == 2048) {
        adaln_stats_and_amax_d2048_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift), st.adaln_stats, reinterpret_cast<float*>(out_amax), S, D,
            eps);
    } else {
        adaln_stats_and_amax_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift), st.adaln_stats, reinterpret_cast<float*>(out_amax), S, D, D,
            eps);
    }

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;
    adaln_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
        reinterpret_cast<const __nv_bfloat16*>(shift), st.adaln_stats, reinterpret_cast<const float*>(out_amax),
        reinterpret_cast<uint8_t*>(out_q), reinterpret_cast<uint8_t*>(out_scale), 1.0f, nullptr, M, M_pad, S, D, D,
        scale_cols, scale_cols_pad, n_cb);
    return static_cast<int>(cudaGetLastError());
}

int anima_nvfp4_linear_prequant_bf16(const void* x_q, const void* x_scale, const void* x_amax, const void* w_fp4,
                                     const void* w_scale_blocked, float w_scale_2, void* y_bf16, int M, int N, int K,
                                     void* stream_ptr) {
    if ((K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M_pad = ((M + 127) / 128) * 128;
    compute_nvfp4_alpha_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const float*>(x_amax), w_scale_2, st.alpha_buf);

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   x_q, x_scale, y_bf16, M, M_pad, N, K, st.alpha_buf, CUBLASLT_POINTER_MODE_DEVICE,
                                   stream);
}

// ============================================================================
// Additional Lossless Fused Kernels (RMSNorm+3D RoPE, GELU->NVFP4, Scratch AdaLN->NVFP4/QKV)
// ============================================================================

__global__ void fused_rmsnorm_rope_3d_bshd_d128_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                            const __nv_bfloat16* __restrict__ w,
                                                            const __nv_bfloat16* __restrict__ cos_ptr,
                                                            const __nv_bfloat16* __restrict__ sin_ptr,
                                                            __nv_bfloat16* __restrict__ out, int total_rows, int S,
                                                            int H, int x_row_stride, int x_col_offset, float eps) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= total_rows) return;

    int h = row % H;
    int bs = row / H;
    int s = bs % S;

    size_t x_base = static_cast<size_t>(bs) * x_row_stride + x_col_offset + static_cast<size_t>(h) * 128;
    size_t out_base = static_cast<size_t>(row) * 128;
    size_t cs_base = static_cast<size_t>(s) * 128;

    int j0 = lane;
    int j1 = lane + 32;

    float x0a = __bfloat162float(x[x_base + j0]);
    float x1a = __bfloat162float(x[x_base + j0 + 64]);
    float x0b = __bfloat162float(x[x_base + j1]);
    float x1b = __bfloat162float(x[x_base + j1 + 64]);

    float sum_sq = x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b;
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    float q0a = x0a * inv_rms * __bfloat162float(w[j0]);
    float q1a = x1a * inv_rms * __bfloat162float(w[j0 + 64]);
    float q0b = x0b * inv_rms * __bfloat162float(w[j1]);
    float q1b = x1b * inv_rms * __bfloat162float(w[j1 + 64]);

    float c0a = __bfloat162float(cos_ptr[cs_base + j0]);
    float s0a = __bfloat162float(sin_ptr[cs_base + j0]);
    float c0b = __bfloat162float(cos_ptr[cs_base + j1]);
    float s0b = __bfloat162float(sin_ptr[cs_base + j1]);

    out[out_base + j0] = __float2bfloat16(q0a * c0a - q1a * s0a);
    out[out_base + j0 + 64] = __float2bfloat16(q1a * c0a + q0a * s0a);
    out[out_base + j1] = __float2bfloat16(q0b * c0b - q1b * s0b);
    out[out_base + j1 + 64] = __float2bfloat16(q1b * c0b + q0b * s0b);
}

__global__ void fused_rmsnorm_rope_3d_bshd_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr, __nv_bfloat16* __restrict__ out, int total_rows, int S, int H, int D,
    int x_row_stride, int x_col_offset, float eps) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= total_rows) return;

    int h = row % H;
    int bs = row / H;
    int s = bs % S;
    int half = D >> 1;

    size_t x_base = static_cast<size_t>(bs) * x_row_stride + x_col_offset + static_cast<size_t>(h) * D;
    size_t out_base = static_cast<size_t>(row) * D;
    size_t cs_base = static_cast<size_t>(s) * D;

    float sum_sq = 0.0f;
    for (int c = lane; c < D; c += 32) {
        float v = __bfloat162float(x[x_base + c]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    for (int j = lane; j < half; j += 32) {
        float q0 = __bfloat162float(x[x_base + j]) * inv_rms * __bfloat162float(w[j]);
        float q1 = __bfloat162float(x[x_base + j + half]) * inv_rms * __bfloat162float(w[j + half]);
        float c0 = __bfloat162float(cos_ptr[cs_base + j]);
        float s0 = __bfloat162float(sin_ptr[cs_base + j]);
        float c1 = __bfloat162float(cos_ptr[cs_base + j + half]);
        float s1 = __bfloat162float(sin_ptr[cs_base + j + half]);
        out[out_base + j] = __float2bfloat16(q0 * c0 - q1 * s0);
        out[out_base + j + half] = __float2bfloat16(q1 * c1 + q0 * s1);
    }
}

__device__ __forceinline__ float gelu_erf_f32(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f)); }

__global__ void compute_gelu_amax_bf16_kernel(const __nv_bfloat16* __restrict__ x, size_t n_elems,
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
                local = fmaxf(local, fmaxf(f.x, f.y));
            }
        }
        for (size_t idx = (n_vec << 3) + tid; idx < n_elems; idx += stride) {
            local = fmaxf(local, __bfloat162float(x[idx]));
        }
    } else {
        for (size_t idx = tid; idx < n_elems; idx += stride) {
            local = fmaxf(local, __bfloat162float(x[idx]));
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

__global__ void finalize_gelu_amax_and_alpha_kernel(float* __restrict__ inout_amax, float w_scale_2,
                                                    float* __restrict__ out_alpha) {
    float max_x = *inout_amax;
    // GELU_erf(x) is strictly increasing for x >= 0 and has global min ~ -0.1700404 at x ~ -0.7518.
    float gelu_amax = fmaxf(gelu_erf_f32(max_x), 0.1700404f);
    *inout_amax = gelu_amax;
    float x_scale_2 = fmaxf(gelu_amax / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    *out_alpha = x_scale_2 * w_scale_2;
}

__global__ void gelu_to_nvfp4_blocked_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ x_amax,
                                             uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale,
                                             float w_scale_2, float* __restrict__ out_alpha, float headroom,
                                             int use_direct_amax, float* __restrict__ next_amax, int M, int M_pad,
                                             int K, int scale_cols, int scale_cols_pad, int n_cb) {
    __shared__ float smem[8];
    int total_groups = M_pad * scale_cols_pad;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    float amax = 0.0f;

    if (gid < total_groups) {
        float gelu_amax =
            use_direct_amax ? fmaxf((*x_amax) * headroom, 0.1700404f) : fmaxf(gelu_erf_f32(*x_amax), 0.1700404f);
        float x_scale_2 = fmaxf(gelu_amax / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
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
                float g0 = gelu_erf_f32(f0.x);
                float g1 = gelu_erf_f32(f0.y);
                vals[2 * i] = g0;
                vals[2 * i + 1] = g1;
                amax = fmaxf(amax, fmaxf(fabsf(g0), fabsf(g1)));

                float2 f1 = __bfloat1622float2(p1[i]);
                float g2 = gelu_erf_f32(f1.x);
                float g3 = gelu_erf_f32(f1.y);
                vals[8 + 2 * i] = g2;
                vals[8 + 2 * i + 1] = g3;
                amax = fmaxf(amax, fmaxf(fabsf(g2), fabsf(g3)));
            }

            float bs_f = fminf((amax / FP4_E2M1_MAX) / x_scale_2, FP8_E4M3_MAX);
            uint8_t bs_byte = f32_to_e4m3_byte(bs_f);
            __nv_fp8_e4m3 bs_q;
            *reinterpret_cast<uint8_t*>(&bs_q) = bs_byte;
            float eff_scale = x_scale_2 * static_cast<float>(bs_q);
            float inv_s = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
            out_scale[s_idx] = bs_byte;

            uint8_t* dst = out_q + static_cast<size_t>(r) * packed_cols + sc * 8;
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

// Single-pass AdaLN(D=2048) -> NVFP4 blocked quantization with delayed amax scaling.
// Grid: M_pad, Block: 256 (8 elems/thread). 2 adjacent threads form 1 NVFP4 group of 16 elems.
__global__ void adaln_to_nvfp4_d2048_singlepass_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ mod_sum, const float* __restrict__ cur_amax,
    float* __restrict__ next_amax, uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale, float w_scale_2,
    float* __restrict__ out_alpha, float headroom, int M, int S, int mod_stride, int n_cb, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int v = threadIdx.x;
    const size_t q_row_off = static_cast<size_t>(row) * 1024;

    float x_scale_2 = fmaxf(((*cur_amax) * headroom) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    if (row == 0 && v == 0 && out_alpha != nullptr) {
        *out_alpha = x_scale_2 * w_scale_2;
    }

    if (row >= M) {
        if (v < 128) {
            out_scale[blocked_index(row, v, n_cb)] = 0;
        }
        reinterpret_cast<uint32_t*>(out_q + q_row_off)[v] = 0u;
        return;
    }

    int g = row / S;
    const size_t row_off = static_cast<size_t>(row) * 2048;
    const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        sum += f.x + f.y;
    }
    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    const __nv_bfloat16* sh_ptr = mod_sum + static_cast<size_t>(g) * mod_stride;
    const __nv_bfloat16* sc_ptr = sh_ptr + 2048;
    const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        vals[2 * i] = y0;
        vals[2 * i + 1] = y1;
        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }

    // Reduce amax across 2 consecutive threads (16 elements = 1 NVFP4 scale block).
    float gmax = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
    float bs_f = fminf((gmax / FP4_E2M1_MAX) / x_scale_2, FP8_E4M3_MAX);
    uint8_t bs_byte = f32_to_e4m3_byte(bs_f);
    __nv_fp8_e4m3 bs_q;
    *reinterpret_cast<uint8_t*>(&bs_q) = bs_byte;
    float eff_scale = x_scale_2 * static_cast<float>(bs_q);
    float inv_s = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
    if ((v & 1) == 0) {
        out_scale[blocked_index(row, v >> 1, n_cb)] = bs_byte;
    }

    uint8_t packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        packed[k] = f32x2_to_nvfp4_byte(vals[2 * k] * inv_s, vals[2 * k + 1] * inv_s);
    }
    reinterpret_cast<uint32_t*>(out_q + q_row_off)[v] = *reinterpret_cast<const uint32_t*>(packed);

    float row_max = block_reduce_max_256(local_max, smem);
    if (v == 0 && row_max > 0.0f) {
        atomicMaxFloat(next_amax, row_max);
    }
}

// Single-pass ResidualGate + AdaLN(D=2048) -> NVFP4 blocked quantization with delayed amax scaling.
__global__ void residual_gate_adaln_to_nvfp4_d2048_singlepass_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ mod_prev, const __nv_bfloat16* __restrict__ mod_next,
    const float* __restrict__ cur_amax, float* __restrict__ next_amax, __nv_bfloat16* __restrict__ out_x,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale, float w_scale_2, float* __restrict__ out_alpha,
    float headroom, int M, int S, int mod_prev_stride, int mod_next_stride, int n_cb, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int v = threadIdx.x;
    const size_t q_row_off = static_cast<size_t>(row) * 1024;

    float x_scale_2 = fmaxf(((*cur_amax) * headroom) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    if (row == 0 && v == 0 && out_alpha != nullptr) {
        *out_alpha = x_scale_2 * w_scale_2;
    }

    if (row >= M) {
        if (v < 128) {
            out_scale[blocked_index(row, v, n_cb)] = 0;
        }
        reinterpret_cast<uint32_t*>(out_q + q_row_off)[v] = 0u;
        return;
    }

    int g = row / S;
    const size_t row_off = static_cast<size_t>(row) * 2048;
    const __nv_bfloat16* gate_ptr = mod_prev + static_cast<size_t>(g) * mod_prev_stride + 4096;
    const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[v];
    const uint4 yv = reinterpret_cast<const uint4*>(y + row_off)[v];
    const uint4 gv = reinterpret_cast<const uint4*>(gate_ptr)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);

    uint4 oxv;
    __nv_bfloat162* oxp = reinterpret_cast<__nv_bfloat162*>(&oxv);
    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xp[i]);
        float2 yf = __bfloat1622float2(yp[i]);
        float2 gf = __bfloat1622float2(gp[i]);
        float z0 = xf.x + yf.x * gf.x;
        float z1 = xf.y + yf.y * gf.y;
        __nv_bfloat162 z2 = __float22bfloat162_rn(make_float2(z0, z1));
        oxp[i] = z2;
        float2 zr = __bfloat1622float2(z2);
        vals[2 * i] = zr.x;
        vals[2 * i + 1] = zr.y;
        sum += zr.x + zr.y;
    }
    reinterpret_cast<uint4*>(out_x + row_off)[v] = oxv;

    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    const __nv_bfloat16* sh_ptr = mod_next + static_cast<size_t>(g) * mod_next_stride;
    const __nv_bfloat16* sc_ptr = sh_ptr + 2048;
    const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        vals[2 * i] = y0;
        vals[2 * i + 1] = y1;
        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }

    float gmax = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
    float bs_f = fminf((gmax / FP4_E2M1_MAX) / x_scale_2, FP8_E4M3_MAX);
    uint8_t bs_byte = f32_to_e4m3_byte(bs_f);
    __nv_fp8_e4m3 bs_q;
    *reinterpret_cast<uint8_t*>(&bs_q) = bs_byte;
    float eff_scale = x_scale_2 * static_cast<float>(bs_q);
    float inv_s = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
    if ((v & 1) == 0) {
        out_scale[blocked_index(row, v >> 1, n_cb)] = bs_byte;
    }

    uint8_t packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        packed[k] = f32x2_to_nvfp4_byte(vals[2 * k] * inv_s, vals[2 * k + 1] * inv_s);
    }
    reinterpret_cast<uint32_t*>(out_q + q_row_off)[v] = *reinterpret_cast<const uint32_t*>(packed);

    float row_max = block_reduce_max_256(local_max, smem);
    if (v == 0 && row_max > 0.0f) {
        atomicMaxFloat(next_amax, row_max);
    }
}

int anima_fused_rmsnorm_rope_3d_bshd_bf16(const void* x, const void* w, const void* cos_ptr, const void* sin_ptr,
                                          void* out, int B, int S, int H, int D, int x_row_stride, int x_col_offset,
                                          float eps, void* stream_ptr) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0 || (D & 1) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_rows = B * S * H;
    int blocks = (total_rows + 3) / 4;
    if (D == 128) {
        fused_rmsnorm_rope_3d_bshd_d128_bf16_kernel<<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(w),
            reinterpret_cast<const __nv_bfloat16*>(cos_ptr), reinterpret_cast<const __nv_bfloat16*>(sin_ptr),
            reinterpret_cast<__nv_bfloat16*>(out), total_rows, S, H, x_row_stride, x_col_offset, eps);
    } else {
        fused_rmsnorm_rope_3d_bshd_generic_bf16_kernel<<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(w),
            reinterpret_cast<const __nv_bfloat16*>(cos_ptr), reinterpret_cast<const __nv_bfloat16*>(sin_ptr),
            reinterpret_cast<__nv_bfloat16*>(out), total_rows, S, H, D, x_row_stride, x_col_offset, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_gelu_nvfp4_linear_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                                 void* y_bf16, int M, int N, int K, void* stream_ptr) {
    if ((K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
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
        gelu_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), d_pair, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            DELAYED_HEADROOM, 1, d_pair + 1, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
        size_t n_elems = static_cast<size_t>(M) * K;
        int amax_blocks = static_cast<int>(min(static_cast<size_t>(256), ((n_elems >> 3) + 255) / 256));
        if (amax_blocks < 1) amax_blocks = 1;
        compute_gelu_amax_bf16_kernel<<<amax_blocks, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                                                                       n_elems, st.amax_buf);
        gelu_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), st.amax_buf, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            1.0f, 0, d_pair ? (d_pair + 1) : nullptr, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        if (d_pair) {
            // Note: next_amax already holds exact post-GELU amax from the full pass above.
            cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    }

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream);
}

static int run_adaln_to_scratch_nvfp4(DeviceState& st, const void* x, const void* scale, const void* shift, int G,
                                      int S, int K, int mod_stride, float eps, float w_scale_2, float* out_alpha,
                                      int* out_M, int* out_M_pad, cudaStream_t stream) {
    int M = G * S;
    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 16;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;
    int packed_cols = K / 2;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * packed_cols)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;
    if (!st.ensure_adaln_stats(static_cast<size_t>(M) * 2)) return -5;

    cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
    if (K == 2048 && (mod_stride & 7) == 0) {
        adaln_stats_and_amax_d2048_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift), st.adaln_stats, st.amax_buf, S, mod_stride, eps);
    } else {
        adaln_stats_and_amax_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift), st.adaln_stats, st.amax_buf, S, K, mod_stride, eps);
    }

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;
    adaln_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
        reinterpret_cast<const __nv_bfloat16*>(shift), st.adaln_stats, st.amax_buf, st.x_q, st.x_scale, w_scale_2,
        out_alpha, M, M_pad, S, K, mod_stride, scale_cols, scale_cols_pad, n_cb);

    *out_M = M;
    *out_M_pad = M_pad;
    return 0;
}

int anima_adaln_nvfp4_linear_bf16(const void* x, const void* scale, const void* shift, const void* w_fp4,
                                  const void* w_scale_blocked, float w_scale_2, void* y_bf16, int G, int S, int N,
                                  int K, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || (K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = 0, M_pad = 0;
    int rc =
        run_adaln_to_scratch_nvfp4(st, x, scale, shift, G, S, K, K, eps, w_scale_2, st.alpha_buf, &M, &M_pad, stream);
    if (rc != 0) return rc;

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream);
}

int anima_adaln_nvfp4_linear_packed_bf16(const void* x, const void* mod_sum, const void* w_fp4,
                                         const void* w_scale_blocked, float w_scale_2, void* y_bf16, int G, int S,
                                         int N, int K, int mod_stride, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || (K % 16) != 0 || (N % 16) != 0 || mod_stride < 2 * K) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = G * S;
    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 16;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;
    int packed_cols = K / 2;

    static const bool exact_amax = (std::getenv("ANIMA_NVFP4_EXACT_AMAX") != nullptr);
    constexpr float DELAYED_HEADROOM = 1.15f;
    if (!exact_amax && K == 2048 && (mod_stride & 7) == 0) {
        if (!st.ensure_x_q(static_cast<size_t>(M_pad) * packed_cols)) return -3;
        if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;
        bool is_first = true;
        float* d_pair = st.get_or_create_delayed_amax(w_fp4, w_scale_2, &is_first);
        if (d_pair && !is_first) {
            cudaMemsetAsync(d_pair + 1, 0, sizeof(float), stream);
            adaln_to_nvfp4_d2048_singlepass_kernel<<<M_pad, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(mod_sum), d_pair,
                d_pair + 1, st.x_q, st.x_scale, w_scale_2, st.alpha_buf, DELAYED_HEADROOM, M, S, mod_stride, n_cb, eps);
            cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
            return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4,
                                           w_scale_blocked, st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, st.alpha_buf,
                                           CUBLASLT_POINTER_MODE_DEVICE, stream);
        }
        const auto* shift = reinterpret_cast<const __nv_bfloat16*>(mod_sum);
        const auto* scale = shift + K;
        int m_out = 0, mp_out = 0;
        int rc = run_adaln_to_scratch_nvfp4(st, x, scale, shift, G, S, K, mod_stride, eps, w_scale_2, st.alpha_buf,
                                            &m_out, &mp_out, stream);
        if (rc != 0) return rc;
        if (d_pair) {
            cudaMemcpyAsync(d_pair, st.amax_buf, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4,
                                       w_scale_blocked, st.x_q, st.x_scale, y_bf16, m_out, mp_out, N, K, st.alpha_buf,
                                       CUBLASLT_POINTER_MODE_DEVICE, stream);
    }

    const auto* shift = reinterpret_cast<const __nv_bfloat16*>(mod_sum);
    const auto* scale = shift + K;
    int m_out = 0, mp_out = 0;
    int rc = run_adaln_to_scratch_nvfp4(st, x, scale, shift, G, S, K, mod_stride, eps, w_scale_2, st.alpha_buf, &m_out,
                                        &mp_out, stream);
    if (rc != 0) return rc;

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, m_out, mp_out, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream);
}

int anima_adaln_nvfp4_qkv_bf16(const void* x, const void* scale, const void* shift, const void* wq, const void* wqs,
                               float s2q, const void* wk, const void* wks, float s2k, const void* wv, const void* wvs,
                               float s2v, void* out_q, void* out_k, void* out_v, int G, int S, int N, int K, float eps,
                               void* stream_ptr) {
    if (G <= 0 || S <= 0 || (K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = 0, M_pad = 0;
    int rc = run_adaln_to_scratch_nvfp4(st, x, scale, shift, G, S, K, K, eps, 1.0f, nullptr, &M, &M_pad, stream);
    if (rc != 0) return rc;

    const void* ws[3] = {wq, wk, wv};
    const void* wss[3] = {wqs, wks, wvs};
    const float s2s[3] = {s2q, s2k, s2v};
    void* outs[3] = {out_q, out_k, out_v};
    for (int i = 0; i < 3; ++i) {
        compute_nvfp4_alpha_kernel<<<1, 1, 0, stream>>>(st.amax_buf, s2s[i], st.alpha_buf);
        rc = run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, ws[i], wss[i],
                                     st.x_q, st.x_scale, outs[i], M, M_pad, N, K, st.alpha_buf,
                                     CUBLASLT_POINTER_MODE_DEVICE, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int anima_adaln_nvfp4_qkv_packed_bf16(const void* x, const void* mod_sum, const void* wq, const void* wqs, float s2q,
                                      const void* wk, const void* wks, float s2k, const void* wv, const void* wvs,
                                      float s2v, void* out_q, void* out_k, void* out_v, int G, int S, int N, int K,
                                      int mod_stride, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || (K % 16) != 0 || (N % 16) != 0 || mod_stride < 2 * K) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    const auto* shift = reinterpret_cast<const __nv_bfloat16*>(mod_sum);
    const auto* scale = shift + K;
    int M = 0, M_pad = 0;
    int rc =
        run_adaln_to_scratch_nvfp4(st, x, scale, shift, G, S, K, mod_stride, eps, 1.0f, nullptr, &M, &M_pad, stream);
    if (rc != 0) return rc;

    const void* ws[3] = {wq, wk, wv};
    const void* wss[3] = {wqs, wks, wvs};
    const float s2s[3] = {s2q, s2k, s2v};
    void* outs[3] = {out_q, out_k, out_v};
    for (int i = 0; i < 3; ++i) {
        compute_nvfp4_alpha_kernel<<<1, 1, 0, stream>>>(st.amax_buf, s2s[i], st.alpha_buf);
        rc = run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, ws[i], wss[i],
                                     st.x_q, st.x_scale, outs[i], M, M_pad, N, K, st.alpha_buf,
                                     CUBLASLT_POINTER_MODE_DEVICE, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

} // extern "C"

// ============================================================================
// Fused VAE Channel-first RMSNorm (+ optional SiLU):
//   out = F.normalize(x, dim=1) * sqrt(C) * gamma   (optionally followed by SiLU)
// Coalesced NCHW layout: x, out [B, C, HW], gamma [C].
// ============================================================================
template <bool APPLY_SILU>
__global__ void
fused_channel_rmsnorm_bf16_vec_kernel(const __nv_bfloat162* __restrict__ x, const __nv_bfloat16* __restrict__ gamma,
                                      __nv_bfloat162* __restrict__ out, int B, int C, int HW2, float scale_c) {
    __shared__ float s_gamma[512];
    const bool use_smem = (C <= 512);
    if (use_smem) {
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            s_gamma[c] = __bfloat162float(gamma[c]);
        }
        __syncthreads();
    }

    int hw2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || hw2 >= HW2) return;

    const size_t batch_offset = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(HW2);
    const __nv_bfloat162* xb = x + batch_offset + hw2;
    __nv_bfloat162* ob = out + batch_offset + hw2;

    float sum_sq0 = 0.0f;
    float sum_sq1 = 0.0f;
    for (int c = 0; c < C; ++c) {
        float2 f = __bfloat1622float2(xb[static_cast<size_t>(c) * HW2]);
        sum_sq0 += f.x * f.x;
        sum_sq1 += f.y * f.y;
    }

    float inv0 = scale_c / fmaxf(sqrtf(sum_sq0), 1e-12f);
    float inv1 = scale_c / fmaxf(sqrtf(sum_sq1), 1e-12f);

    for (int c = 0; c < C; ++c) {
        float g = use_smem ? s_gamma[c] : __bfloat162float(gamma[c]);
        float2 f = __bfloat1622float2(xb[static_cast<size_t>(c) * HW2]);
        float y0 = f.x * inv0 * g;
        float y1 = f.y * inv1 * g;
        if constexpr (APPLY_SILU) {
            y0 = y0 / (1.0f + expf(-y0));
            y1 = y1 / (1.0f + expf(-y1));
        }
        ob[static_cast<size_t>(c) * HW2] = __floats2bfloat162_rn(y0, y1);
    }
}

template <bool APPLY_SILU>
__global__ void
fused_channel_rmsnorm_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gamma,
                                         __nv_bfloat16* __restrict__ out, int B, int C, int HW, float scale_c) {
    __shared__ float s_gamma[512];
    const bool use_smem = (C <= 512);
    if (use_smem) {
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            s_gamma[c] = __bfloat162float(gamma[c]);
        }
        __syncthreads();
    }

    int hw = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || hw >= HW) return;

    const size_t batch_offset = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(HW);
    const __nv_bfloat16* xb = x + batch_offset + hw;
    __nv_bfloat16* ob = out + batch_offset + hw;

    float sum_sq = 0.0f;
    for (int c = 0; c < C; ++c) {
        float v = __bfloat162float(xb[static_cast<size_t>(c) * HW]);
        sum_sq += v * v;
    }

    float inv = scale_c / fmaxf(sqrtf(sum_sq), 1e-12f);

    for (int c = 0; c < C; ++c) {
        float g = use_smem ? s_gamma[c] : __bfloat162float(gamma[c]);
        float v = __bfloat162float(xb[static_cast<size_t>(c) * HW]);
        float y = v * inv * g;
        if constexpr (APPLY_SILU) {
            y = y / (1.0f + expf(-y));
        }
        ob[static_cast<size_t>(c) * HW] = __float2bfloat16(y);
    }
}

extern "C" int anima_fused_channel_rmsnorm_bf16(const void* x, const void* gamma, void* out, int B, int C, int HW,
                                                int apply_silu, void* stream_ptr) {
    if (B <= 0 || C <= 0 || HW <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float scale_c = sqrtf(static_cast<float>(C));
    const int threads = 256;

    if ((HW & 1) == 0) {
        int HW2 = HW >> 1;
        dim3 grid((HW2 + threads - 1) / threads, B);
        if (apply_silu) {
            fused_channel_rmsnorm_bf16_vec_kernel<true><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
                reinterpret_cast<__nv_bfloat162*>(out), B, C, HW2, scale_c);
        } else {
            fused_channel_rmsnorm_bf16_vec_kernel<false><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
                reinterpret_cast<__nv_bfloat162*>(out), B, C, HW2, scale_c);
        }
    } else {
        dim3 grid((HW + threads - 1) / threads, B);
        if (apply_silu) {
            fused_channel_rmsnorm_bf16_scalar_kernel<true><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
                reinterpret_cast<__nv_bfloat16*>(out), B, C, HW, scale_c);
        } else {
            fused_channel_rmsnorm_bf16_scalar_kernel<false><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
                reinterpret_cast<__nv_bfloat16*>(out), B, C, HW, scale_c);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Fused ResidualGate + Next AdaLN (eliminates [B, S, D] HBM round-trip)
// ============================================================================
__global__ void fused_residual_gate_adaln_d2048_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                            const __nv_bfloat16* __restrict__ y,
                                                            const __nv_bfloat16* __restrict__ mod_prev,
                                                            const __nv_bfloat16* __restrict__ mod_next,
                                                            __nv_bfloat16* __restrict__ out_x,
                                                            __nv_bfloat16* __restrict__ out_norm, int S,
                                                            int mod_prev_stride, int mod_next_stride, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    int v = threadIdx.x;

    const size_t row_off = static_cast<size_t>(row) * 2048;
    const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[v];
    const uint4 yv = reinterpret_cast<const uint4*>(y + row_off)[v];
    const uint4 gv = reinterpret_cast<const uint4*>(mod_prev + static_cast<size_t>(g) * mod_prev_stride + 2 * 2048)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);

    float vals[8];
    float sum = 0.0f;
    uint4 oxv;
    __nv_bfloat162* oxp = reinterpret_cast<__nv_bfloat162*>(&oxv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xp[i]);
        float2 yf = __bfloat1622float2(yp[i]);
        float2 gf = __bfloat1622float2(gp[i]);
        float z0 = xf.x + yf.x * gf.x;
        float z1 = xf.y + yf.y * gf.y;
        oxp[i] = __floats2bfloat162_rn(z0, z1);
        float2 zr = __bfloat1622float2(oxp[i]);
        vals[2 * i] = zr.x;
        vals[2 * i + 1] = zr.y;
        sum += zr.x + zr.y;
    }
    reinterpret_cast<uint4*>(out_x + row_off)[v] = oxv;

    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    const __nv_bfloat16* sh_ptr = mod_next + static_cast<size_t>(g) * mod_next_stride;
    const __nv_bfloat16* sc_ptr = sh_ptr + 2048;
    const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        op[i] = __floats2bfloat162_rn(y0, y1);
    }
    reinterpret_cast<uint4*>(out_norm + row_off)[v] = ov;
}

__global__ void fused_residual_gate_adaln_generic_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                              const __nv_bfloat16* __restrict__ y,
                                                              const __nv_bfloat16* __restrict__ mod_prev,
                                                              const __nv_bfloat16* __restrict__ mod_next,
                                                              __nv_bfloat16* __restrict__ out_x,
                                                              __nv_bfloat16* __restrict__ out_norm, int S, int D,
                                                              int mod_prev_stride, int mod_next_stride, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    const size_t row_off = static_cast<size_t>(row) * D;
    const __nv_bfloat16* gate = mod_prev + static_cast<size_t>(g) * mod_prev_stride + 2 * D;
    const __nv_bfloat16* shift = mod_next + static_cast<size_t>(g) * mod_next_stride;
    const __nv_bfloat16* scale = shift + D;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float z = __bfloat162float(x[row_off + c]) + __bfloat162float(y[row_off + c]) * __bfloat162float(gate[c]);
        __nv_bfloat16 zb = __float2bfloat16(z);
        out_x[row_off + c] = zb;
        sum += __bfloat162float(zb);
    }
    float mean = block_reduce_sum_256(sum, smem) / static_cast<float>(D);

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float diff = __bfloat162float(out_x[row_off + c]) - mean;
        sum_sq += diff * diff;
    }
    float var = block_reduce_sum_256(sum_sq, smem) / static_cast<float>(D);
    float inv_std = rsqrtf(var + eps);

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float z = __bfloat162float(out_x[row_off + c]);
        float n = (z - mean) * inv_std * (1.0f + __bfloat162float(scale[c])) + __bfloat162float(shift[c]);
        out_norm[row_off + c] = __float2bfloat16(n);
    }
}

__global__ void residual_gate_adaln_stats_amax_d2048_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ mod_prev, const __nv_bfloat16* __restrict__ mod_next,
    __nv_bfloat16* __restrict__ out_x, float* __restrict__ stats, float* __restrict__ out_amax, int S,
    int mod_prev_stride, int mod_next_stride, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    int v = threadIdx.x;

    const size_t row_off = static_cast<size_t>(row) * 2048;
    const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[v];
    const uint4 yv = reinterpret_cast<const uint4*>(y + row_off)[v];
    const uint4 gv = reinterpret_cast<const uint4*>(mod_prev + static_cast<size_t>(g) * mod_prev_stride + 2 * 2048)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);

    float vals[8];
    float sum = 0.0f;
    uint4 oxv;
    __nv_bfloat162* oxp = reinterpret_cast<__nv_bfloat162*>(&oxv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xp[i]);
        float2 yf = __bfloat1622float2(yp[i]);
        float2 gf = __bfloat1622float2(gp[i]);
        oxp[i] = __floats2bfloat162_rn(xf.x + yf.x * gf.x, xf.y + yf.y * gf.y);
        float2 zr = __bfloat1622float2(oxp[i]);
        vals[2 * i] = zr.x;
        vals[2 * i + 1] = zr.y;
        sum += zr.x + zr.y;
    }
    reinterpret_cast<uint4*>(out_x + row_off)[v] = oxv;

    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    if (v == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = inv_std;
    }

    const __nv_bfloat16* sh_ptr = mod_next + static_cast<size_t>(g) * mod_next_stride;
    const __nv_bfloat16* sc_ptr = sh_ptr + 2048;
    const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }
    float row_max = block_reduce_max_256(local_max, smem);
    if (v == 0) {
        atomicMaxFloat(out_amax, row_max);
    }
}

__global__ void residual_gate_adaln_stats_amax_generic_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ mod_prev, const __nv_bfloat16* __restrict__ mod_next,
    __nv_bfloat16* __restrict__ out_x, float* __restrict__ stats, float* __restrict__ out_amax, int S, int D,
    int mod_prev_stride, int mod_next_stride, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int g = row / S;
    const size_t row_off = static_cast<size_t>(row) * D;
    const __nv_bfloat16* gate = mod_prev + static_cast<size_t>(g) * mod_prev_stride + 2 * D;
    const __nv_bfloat16* shift = mod_next + static_cast<size_t>(g) * mod_next_stride;
    const __nv_bfloat16* scale = shift + D;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float z = __bfloat162float(x[row_off + c]) + __bfloat162float(y[row_off + c]) * __bfloat162float(gate[c]);
        __nv_bfloat16 zb = __float2bfloat16(z);
        out_x[row_off + c] = zb;
        sum += __bfloat162float(zb);
    }
    float mean = block_reduce_sum_256(sum, smem) / static_cast<float>(D);

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float diff = __bfloat162float(out_x[row_off + c]) - mean;
        sum_sq += diff * diff;
    }
    float var = block_reduce_sum_256(sum_sq, smem) / static_cast<float>(D);
    float inv_std = rsqrtf(var + eps);

    if (threadIdx.x == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = inv_std;
    }

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float z = __bfloat162float(out_x[row_off + c]);
        float n = (z - mean) * inv_std * (1.0f + __bfloat162float(scale[c])) + __bfloat162float(shift[c]);
        local_max = fmaxf(local_max, fabsf(n));
    }
    float row_max = block_reduce_max_256(local_max, smem);
    if (threadIdx.x == 0) {
        atomicMaxFloat(out_amax, row_max);
    }
}

extern "C" int anima_residual_gate_adaln_layernorm_packed_bf16(const void* x, const void* y, const void* mod_prev,
                                                               const void* mod_next, void* out_x, void* out_norm, int G,
                                                               int S, int D, int mod_prev_stride, int mod_next_stride,
                                                               float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0 || mod_prev_stride < 3 * D || mod_next_stride < 2 * D) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int rows = G * S;
    if (D == 2048 && (mod_prev_stride & 7) == 0 && (mod_next_stride & 7) == 0) {
        fused_residual_gate_adaln_d2048_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(mod_prev), reinterpret_cast<const __nv_bfloat16*>(mod_next),
            reinterpret_cast<__nv_bfloat16*>(out_x), reinterpret_cast<__nv_bfloat16*>(out_norm), S, mod_prev_stride,
            mod_next_stride, eps);
    } else {
        fused_residual_gate_adaln_generic_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(mod_prev), reinterpret_cast<const __nv_bfloat16*>(mod_next),
            reinterpret_cast<__nv_bfloat16*>(out_x), reinterpret_cast<__nv_bfloat16*>(out_norm), S, D, mod_prev_stride,
            mod_next_stride, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int anima_residual_gate_adaln_nvfp4_linear_packed_bf16(const void* x, const void* y, const void* mod_prev,
                                                                  const void* mod_next, const void* w_fp4,
                                                                  const void* w_scale_blocked, float w_scale_2,
                                                                  void* out_x, void* out_lin, int G, int S, int N,
                                                                  int K, int mod_prev_stride, int mod_next_stride,
                                                                  float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || (K % 16) != 0 || (N % 16) != 0 || mod_prev_stride < 3 * K || mod_next_stride < 2 * K) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = G * S;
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
    float* d_pair = (!exact_amax && K == 2048 && (mod_prev_stride & 7) == 0 && (mod_next_stride & 7) == 0)
                        ? st.get_or_create_delayed_amax(w_fp4, w_scale_2, &is_first)
                        : nullptr;

    if (d_pair && !is_first) {
        cudaMemsetAsync(d_pair + 1, 0, sizeof(float), stream);
        residual_gate_adaln_to_nvfp4_d2048_singlepass_kernel<<<M_pad, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(mod_prev), reinterpret_cast<const __nv_bfloat16*>(mod_next), d_pair,
            d_pair + 1, reinterpret_cast<__nv_bfloat16*>(out_x), st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            DELAYED_HEADROOM, M, S, mod_prev_stride, mod_next_stride, n_cb, eps);
        cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4,
                                       w_scale_blocked, st.x_q, st.x_scale, out_lin, M, M_pad, N, K, st.alpha_buf,
                                       CUBLASLT_POINTER_MODE_DEVICE, stream);
    }

    if (!st.ensure_adaln_stats(static_cast<size_t>(M) * 2)) return -5;

    cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
    if (K == 2048 && (mod_prev_stride & 7) == 0 && (mod_next_stride & 7) == 0) {
        residual_gate_adaln_stats_amax_d2048_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(mod_prev), reinterpret_cast<const __nv_bfloat16*>(mod_next),
            reinterpret_cast<__nv_bfloat16*>(out_x), st.adaln_stats, st.amax_buf, S, mod_prev_stride, mod_next_stride,
            eps);
    } else {
        residual_gate_adaln_stats_amax_generic_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(mod_prev), reinterpret_cast<const __nv_bfloat16*>(mod_next),
            reinterpret_cast<__nv_bfloat16*>(out_x), st.adaln_stats, st.amax_buf, S, K, mod_prev_stride,
            mod_next_stride, eps);
    }

    const auto* shift = reinterpret_cast<const __nv_bfloat16*>(mod_next);
    const auto* scale = shift + K;
    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;
    adaln_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(out_x), scale, shift, st.adaln_stats, st.amax_buf, st.x_q, st.x_scale,
        w_scale_2, st.alpha_buf, M, M_pad, S, K, mod_next_stride, scale_cols, scale_cols_pad, n_cb);
    if (d_pair) {
        cudaMemcpyAsync(d_pair, st.amax_buf, sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, out_lin, M, M_pad, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream);
}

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
__global__ void rescale_fp8_e4m3_u8_kernel(const uint8_t* __restrict__ in_u8, uint8_t* __restrict__ out_u8, float ratio,
                                           size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t n_vec = n >> 4;
    if ((reinterpret_cast<uintptr_t>(in_u8) & 15) == 0 && (reinterpret_cast<uintptr_t>(out_u8) & 15) == 0) {
        const uint4* iv = reinterpret_cast<const uint4*>(in_u8);
        uint4* ov = reinterpret_cast<uint4*>(out_u8);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 pack = iv[i];
            const uint8_t* ib = reinterpret_cast<const uint8_t*>(&pack);
            uint8_t ob[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint8_t b = ib[k];
                if (b == 0 || b == 0x80 || (b & 0x7F) == 0x7F) {
                    ob[k] = b;
                } else {
                    __nv_fp8_e4m3 q;
                    *reinterpret_cast<uint8_t*>(&q) = b;
                    float scaled = static_cast<float>(q) * ratio;
                    __nv_fp8_e4m3 qo(scaled);
                    ob[k] = *reinterpret_cast<const uint8_t*>(&qo);
                }
            }
            ov[i] = *reinterpret_cast<const uint4*>(ob);
        }
        for (size_t idx = (n_vec << 4) + tid; idx < n; idx += stride) {
            uint8_t b = in_u8[idx];
            if (b == 0 || b == 0x80 || (b & 0x7F) == 0x7F) {
                out_u8[idx] = b;
            } else {
                __nv_fp8_e4m3 q;
                *reinterpret_cast<uint8_t*>(&q) = b;
                __nv_fp8_e4m3 qo(static_cast<float>(q) * ratio);
                out_u8[idx] = *reinterpret_cast<const uint8_t*>(&qo);
            }
        }
    } else {
        for (size_t idx = tid; idx < n; idx += stride) {
            uint8_t b = in_u8[idx];
            if (b == 0 || b == 0x80 || (b & 0x7F) == 0x7F) {
                out_u8[idx] = b;
            } else {
                __nv_fp8_e4m3 q;
                *reinterpret_cast<uint8_t*>(&q) = b;
                __nv_fp8_e4m3 qo(static_cast<float>(q) * ratio);
                out_u8[idx] = *reinterpret_cast<const uint8_t*>(&qo);
            }
        }
    }
}

extern "C" int anima_rescale_fp8_e4m3_u8(const void* in_u8, void* out_u8, float ratio, size_t n, void* stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n_vec = (n + 15) >> 4;
    int threads = 256;
    int blocks = static_cast<int>(min(static_cast<size_t>(4096), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    rescale_fp8_e4m3_u8_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const uint8_t*>(in_u8),
                                                               reinterpret_cast<uint8_t*>(out_u8), ratio, n);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// FBCache helpers: relative L1 diff reduction & static-buffer add/sub
// ============================================================================
__global__ void rel_l1_diff_bf16_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                        float* __restrict__ out_pair, size_t n) {
    float diff_sum = 0.0f;
    float denom_sum = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 7) == 0) {
        size_t n_vec = n >> 2;
        const uint2* av = reinterpret_cast<const uint2*>(a);
        const uint2* bv = reinterpret_cast<const uint2*>(b);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint2 pa = av[i];
            uint2 pb = bv[i];
            const __nv_bfloat16* ah = reinterpret_cast<const __nv_bfloat16*>(&pa);
            const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&pb);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float fa = __bfloat162float(ah[k]);
                float fb = __bfloat162float(bh[k]);
                diff_sum += fabsf(fa - fb);
                denom_sum += fabsf(fb);
            }
        }
        for (size_t i = (n_vec << 2) + tid; i < n; i += stride) {
            float fa = __bfloat162float(a[i]);
            float fb = __bfloat162float(b[i]);
            diff_sum += fabsf(fa - fb);
            denom_sum += fabsf(fb);
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            float fa = __bfloat162float(a[i]);
            float fb = __bfloat162float(b[i]);
            diff_sum += fabsf(fa - fb);
            denom_sum += fabsf(fb);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        diff_sum += __shfl_down_sync(0xffffffff, diff_sum, offset);
        denom_sum += __shfl_down_sync(0xffffffff, denom_sum, offset);
    }

    __shared__ float s_diff[8];
    __shared__ float s_denom[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_diff[warp] = diff_sum;
        s_denom[warp] = denom_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float bd = (lane < 8) ? s_diff[lane] : 0.0f;
        float bn = (lane < 8) ? s_denom[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            bd += __shfl_down_sync(0xffffffff, bd, offset);
            bn += __shfl_down_sync(0xffffffff, bn, offset);
        }
        if (lane == 0) {
            atomicAdd(&out_pair[0], bd);
            atomicAdd(&out_pair[1], bn);
        }
    }
}

extern "C" int anima_rel_l1_diff_bf16(const void* a, const void* b, float* out_pair_host, size_t n, void* stream_ptr) {
    if (n == 0) {
        out_pair_host[0] = 0.0f;
        out_pair_host[1] = 1.0f;
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    cudaError_t err = cudaMemsetAsync(st.rel_l1_pair, 0, 2 * sizeof(float), stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t n_vec = (n + 3) >> 2;
    int threads = 256;
    int blocks = static_cast<int>(min(static_cast<size_t>(512), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    rel_l1_diff_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a), reinterpret_cast<const __nv_bfloat16*>(b), st.rel_l1_pair, n);
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    err = cudaMemcpyAsync(out_pair_host, st.rel_l1_pair, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    return static_cast<int>(err);
}

template <bool IS_ADD>
__global__ void elemwise_into_bf16_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                          __nv_bfloat16* __restrict__ out, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) & 15) ==
        0) {
        size_t n_vec = n >> 3;
        const uint4* av = reinterpret_cast<const uint4*>(a);
        const uint4* bv = reinterpret_cast<const uint4*>(b);
        uint4* ov = reinterpret_cast<uint4*>(out);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 pa = av[i];
            uint4 pb = bv[i];
            uint4 po;
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&pa);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pb);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&po);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                o2[k] = IS_ADD ? __hadd2(a2[k], b2[k]) : __hsub2(a2[k], b2[k]);
            }
            ov[i] = po;
        }
        for (size_t i = (n_vec << 3) + tid; i < n; i += stride) {
            out[i] = IS_ADD ? __hadd(a[i], b[i]) : __hsub(a[i], b[i]);
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            out[i] = IS_ADD ? __hadd(a[i], b[i]) : __hsub(a[i], b[i]);
        }
    }
}

extern "C" int anima_sub_into_bf16(const void* a, const void* b, void* out, size_t n, void* stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n_vec = (n + 7) >> 3;
    int threads = 256;
    int blocks = static_cast<int>(min(static_cast<size_t>(4096), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    elemwise_into_bf16_kernel<false><<<blocks, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(a),
                                                                     reinterpret_cast<const __nv_bfloat16*>(b),
                                                                     reinterpret_cast<__nv_bfloat16*>(out), n);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int anima_add_into_bf16(const void* a, const void* b, void* out, size_t n, void* stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n_vec = (n + 7) >> 3;
    int threads = 256;
    int blocks = static_cast<int>(min(static_cast<size_t>(4096), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    elemwise_into_bf16_kernel<true><<<blocks, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(a),
                                                                    reinterpret_cast<const __nv_bfloat16*>(b),
                                                                    reinterpret_cast<__nv_bfloat16*>(out), n);
    return static_cast<int>(cudaGetLastError());
}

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
        int algo;
        int math_type;
    };
    std::map<std::tuple<int, int, int, int, int, int, int>, AlgoEntry> algo_cache;

    bool try_load_dir(const std::string& dir) {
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
    }

    template <typename T> static bool load_sym(void* lib_a, void* lib_b, const char* name, T* out) {
        void* sym = dlsym(lib_a, name);
        if (!sym && lib_b != lib_a) sym = dlsym(lib_b, name);
        if (!sym) sym = dlsym(RTLD_DEFAULT, name);
        if (!sym) return false;
        *out = reinterpret_cast<T>(sym);
        return true;
    }

    bool ensure_init() {
        if (ready) return true;
        if (attempted) return false;
        attempted = true;

        bool loaded = false;
        if (const char* env_dir = std::getenv("CUDNN_LIB_DIR")) {
            if (env_dir[0] != '\0') {
                loaded = try_load_dir(env_dir);
            }
        }
        if (!loaded) {
            loaded = try_load_dir("");
        }
        if (!loaded) {
            if (const char* home = std::getenv("HOME")) {
                std::string pattern = std::string(home) + "/ComfyUI/.venv/lib/python*/site-packages/nvidia/cudnn/lib";
                glob_t g{};
                if (glob(pattern.c_str(), 0, nullptr, &g) == 0) {
                    for (size_t i = 0; i < g.gl_pathc && !loaded; ++i) {
                        loaded = try_load_dir(g.gl_pathv[i]);
                    }
                    globfree(&g);
                }
            }
        }
        if (!loaded) return false;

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
        if (cudaMalloc(&workspace, ANIMA_CUDNN_WORKSPACE_BYTES) != cudaSuccess) {
            workspace = nullptr;
            return false;
        }
        ready = true;
        return true;
    }
};

CudnnState& get_cudnn_state() {
    static CudnnState s;
    return s;
}

} // namespace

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

    cudnnTensorDescriptor_t x_desc = nullptr, y_desc = nullptr;
    cudnnFilterDescriptor_t w_desc = nullptr;
    cudnnConvolutionDescriptor_t c_desc = nullptr;

    int rc = 0;
    if ((rc = cs.fn_set_stream(cs.handle, stream)) != 0) return rc;
    if ((rc = cs.fn_create_tensor_desc(&x_desc)) != 0) return rc;
    if ((rc = cs.fn_create_tensor_desc(&y_desc)) != 0) {
        cs.fn_destroy_tensor_desc(x_desc);
        return rc;
    }
    if ((rc = cs.fn_create_filter_desc(&w_desc)) != 0) {
        cs.fn_destroy_tensor_desc(x_desc);
        cs.fn_destroy_tensor_desc(y_desc);
        return rc;
    }
    if ((rc = cs.fn_create_conv_desc(&c_desc)) != 0) {
        cs.fn_destroy_tensor_desc(x_desc);
        cs.fn_destroy_tensor_desc(y_desc);
        cs.fn_destroy_filter_desc(w_desc);
        return rc;
    }

    // Note: cuDNN NHWC descriptor APIs still take (N, C, H, W) / (K, C, R, S) ordering.
    rc = cs.fn_set_tensor_4d_desc(x_desc, ANIMA_CUDNN_TENSOR_NHWC, ANIMA_CUDNN_DATA_BFLOAT16, B, C_in, H, W);
    if (rc == 0)
        rc = cs.fn_set_tensor_4d_desc(y_desc, ANIMA_CUDNN_TENSOR_NHWC, ANIMA_CUDNN_DATA_BFLOAT16, B, C_out, H_out,
                                      W_out);
    if (rc == 0)
        rc = cs.fn_set_filter_4d_desc(w_desc, ANIMA_CUDNN_DATA_BFLOAT16, ANIMA_CUDNN_TENSOR_NHWC, C_out, C_in, kh, kh);
    if (rc == 0)
        rc =
            cs.fn_set_conv_2d_desc(c_desc, pad, pad, 1, 1, 1, 1, ANIMA_CUDNN_CROSS_CORRELATION, ANIMA_CUDNN_DATA_FLOAT);
    if (rc == 0) rc = cs.fn_set_conv_math_type(c_desc, ANIMA_CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION);

    if (rc == 0) {
        auto key = std::make_tuple(B, H, W, C_in, C_out, kh, pad);
        auto it = cs.algo_cache.find(key);
        int algo = ANIMA_CUDNN_ALGO_IMPLICIT_PRECOMP_GEMM;
        int math_type = ANIMA_CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
        if (it != cs.algo_cache.end()) {
            algo = it->second.algo;
            math_type = it->second.math_type;
        } else {
            AnimaCudnnFwdAlgoPerf perfs[8];
            int returned = 0;
            int alg_rc = cs.fn_get_fwd_algo_v7(cs.handle, x_desc, w_desc, c_desc, y_desc, 8, &returned, perfs);
            if (alg_rc == 0 && returned > 0) {
                for (int i = 0; i < returned; ++i) {
                    if (perfs[i].status == 0 && perfs[i].memory <= ANIMA_CUDNN_WORKSPACE_BYTES) {
                        algo = perfs[i].algo;
                        math_type = perfs[i].mathType;
                        break;
                    }
                }
            }
            cs.algo_cache[key] = CudnnState::AlgoEntry{algo, math_type};
        }
        cs.fn_set_conv_math_type(c_desc, math_type);

        size_t ws_needed = 0;
        rc = cs.fn_get_fwd_workspace_size(cs.handle, x_desc, w_desc, c_desc, y_desc, algo, &ws_needed);
        if (rc != 0 || ws_needed > ANIMA_CUDNN_WORKSPACE_BYTES) {
            algo = ANIMA_CUDNN_ALGO_IMPLICIT_PRECOMP_GEMM;
            ws_needed = 0;
            rc = cs.fn_get_fwd_workspace_size(cs.handle, x_desc, w_desc, c_desc, y_desc, algo, &ws_needed);
        }
        if (rc == 0) {
            float alpha = 1.0f;
            float beta = 0.0f;
            rc = cs.fn_conv_forward(cs.handle, &alpha, x_desc, x, w_desc, w_nhwc, c_desc, algo,
                                    (ws_needed > 0) ? cs.workspace : nullptr,
                                    (ws_needed > 0) ? ANIMA_CUDNN_WORKSPACE_BYTES : 0, &beta, y_desc, out);
        }
    }

    cs.fn_destroy_conv_desc(c_desc);
    cs.fn_destroy_filter_desc(w_desc);
    cs.fn_destroy_tensor_desc(y_desc);
    cs.fn_destroy_tensor_desc(x_desc);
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
// Coalesced reads/writes along C for NHWC [B*H*W, C].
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
    fused_nhwc_rmsnorm_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(gamma),
        reinterpret_cast<__nv_bfloat16*>(out), B_HW, C, apply_silu);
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

// ============================================================================
// Single-Pass Fused MXFP8 Kernels (no global amax pass needed for UE8M0!)
// ============================================================================

// 1 thread handles 1 group of 32 BF16 elements (one MXFP8 scale block).
__global__ void gelu_to_mxfp8_blocked_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                                             uint8_t* __restrict__ out_scale, int M, int M_pad, int K, int scale_cols,
                                             int scale_cols_pad, int n_cb) {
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
            float g0 = gelu_erf_f32(f.x);
            float g1 = gelu_erf_f32(f.y);
            vals[v * 8 + i * 2] = g0;
            vals[v * 8 + i * 2 + 1] = g1;
            amax = fmaxf(amax, fmaxf(fabsf(g0), fabsf(g1)));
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

// Single-pass AdaLN(D=2048) -> MXFP8 blocked quantization (256 threads/row, 8 elems/thread).
// 4 consecutive threads inside the same warp form 1 MXFP8 group of 32 elements.
__global__ void adaln_to_mxfp8_d2048_blocked_kernel(const __nv_bfloat16* __restrict__ x,
                                                    const __nv_bfloat16* __restrict__ mod_sum,
                                                    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale, int M,
                                                    int S, int mod_stride, int n_cb, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int v = threadIdx.x;
    const size_t q_row_off = static_cast<size_t>(row) * 2048;

    if (row >= M) {
        if (v < 64) {
            out_scale[blocked_index(row, v, n_cb)] = 0;
        }
        reinterpret_cast<uint2*>(out_q + q_row_off)[v] = make_uint2(0, 0);
        return;
    }

    int g = row / S;
    const size_t row_off = static_cast<size_t>(row) * 2048;
    const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        sum += f.x + f.y;
    }
    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    const __nv_bfloat16* sh_ptr = mod_sum + static_cast<size_t>(g) * mod_stride;
    const __nv_bfloat16* sc_ptr = sh_ptr + 2048;
    const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        vals[2 * i] = y0;
        vals[2 * i + 1] = y1;
        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }

    // Reduce amax across 4 consecutive threads (32 elements = 1 MXFP8 scale block).
    float gmax = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 2));

    uint8_t sb = f32_to_e8m0_scale(gmax);
    float inv_s = 1.0f / e8m0_to_f32(sb);
    if ((v & 3) == 0) {
        out_scale[blocked_index(row, v >> 2, n_cb)] = sb;
    }

    uint8_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed[i] = f32_to_e4m3_byte(vals[i] * inv_s);
    }
    reinterpret_cast<uint2*>(out_q + q_row_off)[v] = *reinterpret_cast<const uint2*>(packed);
}

// Single-pass ResidualGate + AdaLN(D=2048) -> MXFP8 blocked quantization.
__global__ void residual_gate_adaln_to_mxfp8_d2048_blocked_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ mod_prev, const __nv_bfloat16* __restrict__ mod_next,
    __nv_bfloat16* __restrict__ out_x, uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale, int M, int S,
    int mod_prev_stride, int mod_next_stride, int n_cb, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int v = threadIdx.x;
    const size_t q_row_off = static_cast<size_t>(row) * 2048;

    if (row >= M) {
        if (v < 64) {
            out_scale[blocked_index(row, v, n_cb)] = 0;
        }
        reinterpret_cast<uint2*>(out_q + q_row_off)[v] = make_uint2(0, 0);
        return;
    }

    int g = row / S;
    const size_t row_off = static_cast<size_t>(row) * 2048;
    const __nv_bfloat16* gate_ptr = mod_prev + static_cast<size_t>(g) * mod_prev_stride + 4096;
    const uint4 xv = reinterpret_cast<const uint4*>(x + row_off)[v];
    const uint4 yv = reinterpret_cast<const uint4*>(y + row_off)[v];
    const uint4 gv = reinterpret_cast<const uint4*>(gate_ptr)[v];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);

    uint4 oxv;
    __nv_bfloat162* oxp = reinterpret_cast<__nv_bfloat162*>(&oxv);
    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xp[i]);
        float2 yf = __bfloat1622float2(yp[i]);
        float2 gf = __bfloat1622float2(gp[i]);
        float z0 = xf.x + yf.x * gf.x;
        float z1 = xf.y + yf.y * gf.y;
        __nv_bfloat162 z2 = __float22bfloat162_rn(make_float2(z0, z1));
        oxp[i] = z2;
        float2 zr = __bfloat1622float2(z2);
        vals[2 * i] = zr.x;
        vals[2 * i + 1] = zr.y;
        sum += zr.x + zr.y;
    }
    reinterpret_cast<uint4*>(out_x + row_off)[v] = oxv;

    float mean = block_reduce_sum_256(sum, smem) * (1.0f / 2048.0f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = vals[i] - mean;
        vals[i] = c;
        sum_sq += c * c;
    }
    float var = block_reduce_sum_256(sum_sq, smem) * (1.0f / 2048.0f);
    float inv_std = rsqrtf(var + eps);

    const __nv_bfloat16* sh_ptr = mod_next + static_cast<size_t>(g) * mod_next_stride;
    const __nv_bfloat16* sc_ptr = sh_ptr + 2048;
    const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[v];
    const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[v];
    const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
    const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 scf = __bfloat1622float2(scp[i]);
        float2 shf = __bfloat1622float2(shp[i]);
        float y0 = vals[2 * i] * inv_std * (1.0f + scf.x) + shf.x;
        float y1 = vals[2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
        vals[2 * i] = y0;
        vals[2 * i + 1] = y1;
        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
    }

    float gmax = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 2));

    uint8_t sb = f32_to_e8m0_scale(gmax);
    float inv_s = 1.0f / e8m0_to_f32(sb);
    if ((v & 3) == 0) {
        out_scale[blocked_index(row, v >> 2, n_cb)] = sb;
    }

    uint8_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed[i] = f32_to_e4m3_byte(vals[i] * inv_s);
    }
    reinterpret_cast<uint2*>(out_q + q_row_off)[v] = *reinterpret_cast<const uint2*>(packed);
}

extern "C" int anima_gelu_mxfp8_linear_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked,
                                            void* y_bf16, int M, int N, int K, void* stream_ptr) {
    if ((K % 32) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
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
    gelu_to_mxfp8_blocked_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_bf16), st.x_q,
                                                                 st.x_scale, M, M_pad, K, scale_cols, scale_cols_pad,
                                                                 n_cb);

    float alpha = 1.0f;
    return run_block_scaled_matmul(st, CUDA_R_8F_E4M3, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, w_fp8, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, &alpha, CUBLASLT_POINTER_MODE_HOST,
                                   stream);
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define ANIMA_HAS_TMA 1
#else
#define ANIMA_HAS_TMA 0
#endif

__device__ __forceinline__ void anima_mbarrier_init(uint64_t* mbar, uint32_t count) {
#if ANIMA_HAS_TMA
    uint32_t addr = __cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count));
#else
    (void)mbar;
    (void)count;
#endif
}

__device__ __forceinline__ void anima_mbarrier_expect_tx(uint64_t* mbar, uint32_t bytes) {
#if ANIMA_HAS_TMA
    uint32_t addr = __cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes));
#else
    (void)mbar;
    (void)bytes;
#endif
}

__device__ __forceinline__ void anima_mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
#if ANIMA_HAS_TMA
    uint32_t addr = __cvta_generic_to_shared(mbar);
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "WAIT_LOOP_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra WAIT_LOOP_%=;\n"
                 "}\n" ::"r"(addr),
                 "r"(phase));
#else
    (void)mbar;
    (void)phase;
#endif
}

__device__ __forceinline__ void anima_tma_load_2d(void* smem_ptr, const CUtensorMap* tmap, uint64_t* mbar, int col,
                                                  int row) {
#if ANIMA_HAS_TMA
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    uint32_t mbar_addr = __cvta_generic_to_shared(mbar);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(smem_addr),
                 "l"(tmap), "r"(col), "r"(row), "r"(mbar_addr)
                 : "memory");
#else
    (void)smem_ptr;
    (void)tmap;
    (void)mbar;
    (void)col;
    (void)row;
#endif
}

// SM120 TMA + Warp-Specialized Producer/Consumer AdaLN->MXFP8 (D=2048).
// 1 Producer warp (warp 0) double-buffers 2D TMA loads of [ROWS=8, TILE_K=256] BF16 tiles.
// 8 Consumer warps (warps 1..8), each owning 1 full row (256 elems/tile * 8 tiles = 2048).
__global__ void adaln_mxfp8_tma_ws_kernel(const __grid_constant__ CUtensorMap tmap,
                                          const __nv_bfloat16* __restrict__ mod_sum, uint8_t* __restrict__ out_q,
                                          uint8_t* __restrict__ out_scale, int M, int S, int mod_stride, int n_cb,
                                          float eps) {
#if ANIMA_HAS_TMA
    constexpr int ROWS = 8;
    constexpr int TILE_K = 256;
    constexpr int TILES = 2048 / TILE_K;
    constexpr uint32_t TILE_BYTES = ROWS * TILE_K * sizeof(__nv_bfloat16);

    __shared__ alignas(128) __nv_bfloat16 smem_x[2][ROWS * TILE_K];
    __shared__ alignas(8) uint64_t full_bar[2];
    __shared__ alignas(8) uint64_t empty_bar[2];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * ROWS;

    if (tid == 0) {
        anima_mbarrier_init(&full_bar[0], 1);
        anima_mbarrier_init(&full_bar[1], 1);
        anima_mbarrier_init(&empty_bar[0], ROWS);
        anima_mbarrier_init(&empty_bar[1], ROWS);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (warp == 0) {
        if (lane == 0) {
            uint32_t empty_phase[2] = {0, 0};
            for (int t = 0; t < TILES; ++t) {
                int st = t & 1;
                if (t >= 2) {
                    anima_mbarrier_wait_parity(&empty_bar[st], empty_phase[st]);
                    empty_phase[st] ^= 1;
                }
                anima_mbarrier_expect_tx(&full_bar[st], TILE_BYTES);
                anima_tma_load_2d(smem_x[st], &tmap, &full_bar[st], t * TILE_K, row_base);
            }
        }
    } else {
        int r_local = warp - 1;
        int row = row_base + r_local;
        int g = row / S;
        const __nv_bfloat16* sh_ptr = mod_sum + static_cast<size_t>(g) * mod_stride;
        const __nv_bfloat16* sc_ptr = sh_ptr + 2048;

        float vals[TILES][8];
        float sum = 0.0f;
        uint32_t full_phase[2] = {0, 0};

        for (int t = 0; t < TILES; ++t) {
            int st = t & 1;
            anima_mbarrier_wait_parity(&full_bar[st], full_phase[st]);
            full_phase[st] ^= 1;

            const uint4 xv = reinterpret_cast<const uint4*>(smem_x[st] + r_local * TILE_K)[lane];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(xp[i]);
                vals[t][2 * i] = f.x;
                vals[t][2 * i + 1] = f.y;
                sum += f.x + f.y;
            }
            if (lane == 0) {
                uint32_t addr = __cvta_generic_to_shared(&empty_bar[st]);
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr));
            }
        }

        float mean = warp_reduce_sum(sum) * (1.0f / 2048.0f);
        float sum_sq = 0.0f;
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float c = vals[t][i] - mean;
                vals[t][i] = c;
                sum_sq += c * c;
            }
        }
        float inv_std = rsqrtf(warp_reduce_sum(sum_sq) * (1.0f / 2048.0f) + eps);

        const size_t row_off = static_cast<size_t>(row) * 2048;
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
            int col_vec = t * 32 + lane;
            const uint4 scv = reinterpret_cast<const uint4*>(sc_ptr)[col_vec];
            const uint4 shv = reinterpret_cast<const uint4*>(sh_ptr)[col_vec];
            const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
            const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
            float local_max = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 scf = __bfloat1622float2(scp[i]);
                float2 shf = __bfloat1622float2(shp[i]);
                float y0 = vals[t][2 * i] * inv_std * (1.0f + scf.x) + shf.x;
                float y1 = vals[t][2 * i + 1] * inv_std * (1.0f + scf.y) + shf.y;
                vals[t][2 * i] = y0;
                vals[t][2 * i + 1] = y1;
                local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
            }
            float gmax = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, 2));
            uint8_t sb = f32_to_e8m0_scale(gmax);
            float inv_s = 1.0f / e8m0_to_f32(sb);
            if ((lane & 3) == 0) {
                out_scale[blocked_index(row, col_vec >> 2, n_cb)] = sb;
            }
            uint8_t packed[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                packed[i] = f32_to_e4m3_byte(vals[t][i] * inv_s);
            }
            reinterpret_cast<uint2*>(out_q + row_off)[col_vec] = *reinterpret_cast<const uint2*>(packed);
        }
    }
#else
    (void)tmap;
    (void)mod_sum;
    (void)out_q;
    (void)out_scale;
    (void)M;
    (void)S;
    (void)mod_stride;
    (void)n_cb;
    (void)eps;
#endif
}

__global__ void zero_mxfp8_tail_rows_kernel(uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale, int M,
                                            int M_pad, int n_cb) {
    int row = M + blockIdx.x;
    int v = threadIdx.x;
    if (row >= M_pad) return;
    if (v < 64) {
        out_scale[blocked_index(row, v, n_cb)] = 0;
    }
    reinterpret_cast<uint2*>(out_q + static_cast<size_t>(row) * 2048)[v] = make_uint2(0, 0);
}

extern "C" int anima_adaln_mxfp8_linear_packed_bf16(const void* x, const void* mod_sum, const void* w_fp8,
                                                    const void* w_scale_blocked, void* y_bf16, int G, int S, int N,
                                                    int K, int mod_stride, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || K != 2048 || (N % 16) != 0 || mod_stride < 2 * K || (mod_stride & 7) != 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = G * S;
    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 32;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * K)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;

    static const bool disable_tma = (std::getenv("ANIMA_NO_TMA") != nullptr);
    static const bool is_tma_gpu = []() {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 9;
    }();
    bool launched_tma = false;
    if (!disable_tma && is_tma_gpu && M >= 8 && (M % 8) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
        const CUtensorMap* hit_map = nullptr;
        for (int i = 0; i < 8; ++i) {
            if (st.tmap_cache[i].ptr == x && st.tmap_cache[i].m == M) {
                hit_map = &st.tmap_cache[i].map;
                break;
            }
        }
        if (!hit_map) {
            int slot = st.tmap_next & 7;
            uint64_t gdim[2] = {static_cast<uint64_t>(K), static_cast<uint64_t>(M)};
            uint64_t gstr[1] = {static_cast<uint64_t>(K) * sizeof(__nv_bfloat16)};
            uint32_t bdim[2] = {256, 8};
            uint32_t estr[2] = {1, 1};
            if (cuTensorMapEncodeTiled(&st.tmap_cache[slot].map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                                       const_cast<void*>(x), gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                       CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
                st.tmap_cache[slot].ptr = x;
                st.tmap_cache[slot].m = M;
                hit_map = &st.tmap_cache[slot].map;
                st.tmap_next = (slot + 1) & 7;
            }
        }
        if (hit_map) {
            adaln_mxfp8_tma_ws_kernel<<<M / 8, 288, 0, stream>>>(*hit_map,
                                                                 reinterpret_cast<const __nv_bfloat16*>(mod_sum),
                                                                 st.x_q, st.x_scale, M, S, mod_stride, n_cb, eps);
            if (M_pad > M) {
                zero_mxfp8_tail_rows_kernel<<<M_pad - M, 256, 0, stream>>>(st.x_q, st.x_scale, M, M_pad, n_cb);
            }
            launched_tma = true;
        }
    }
    if (!launched_tma) {
        adaln_to_mxfp8_d2048_blocked_kernel<<<M_pad, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x),
                                                                       reinterpret_cast<const __nv_bfloat16*>(mod_sum),
                                                                       st.x_q, st.x_scale, M, S, mod_stride, n_cb, eps);
    }

    float alpha = 1.0f;
    return run_block_scaled_matmul(st, CUDA_R_8F_E4M3, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, w_fp8, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, &alpha, CUBLASLT_POINTER_MODE_HOST,
                                   stream);
}

extern "C" int anima_residual_gate_adaln_mxfp8_linear_packed_bf16(const void* x, const void* y, const void* mod_prev,
                                                                  const void* mod_next, const void* w_fp8,
                                                                  const void* w_scale_blocked, void* out_x,
                                                                  void* out_lin, int G, int S, int N, int K,
                                                                  int mod_prev_stride, int mod_next_stride, float eps,
                                                                  void* stream_ptr) {
    if (G <= 0 || S <= 0 || K != 2048 || (N % 16) != 0 || mod_prev_stride < 3 * K || mod_next_stride < 2 * K ||
        ((mod_prev_stride | mod_next_stride) & 7) != 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    int M = G * S;
    int M_pad = ((M + 127) / 128) * 128;
    int scale_cols = K / 32;
    int n_cb = (scale_cols + 3) / 4;
    int scale_cols_pad = n_cb * 4;

    if (!st.ensure_x_q(static_cast<size_t>(M_pad) * K)) return -3;
    if (!st.ensure_x_scale(static_cast<size_t>(M_pad) * scale_cols_pad)) return -4;

    residual_gate_adaln_to_mxfp8_d2048_blocked_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(y),
        reinterpret_cast<const __nv_bfloat16*>(mod_prev), reinterpret_cast<const __nv_bfloat16*>(mod_next),
        reinterpret_cast<__nv_bfloat16*>(out_x), st.x_q, st.x_scale, M, S, mod_prev_stride, mod_next_stride, n_cb, eps);

    float alpha = 1.0f;
    return run_block_scaled_matmul(st, CUDA_R_8F_E4M3, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, w_fp8, w_scale_blocked,
                                   st.x_q, st.x_scale, out_lin, M, M_pad, N, K, &alpha, CUBLASLT_POINTER_MODE_HOST,
                                   stream);
}

extern "C" int anima_mxfp8_linear_add_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked,
                                           void* y_inout_bf16, int M, int N, int K, void* stream_ptr) {
    if ((K % 32) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = get_state();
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
    DeviceState& st = get_state();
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
        int amax_blocks = static_cast<int>(min(static_cast<size_t>(256), (n_elems + 255) / 256));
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

extern "C" int anima_cuda_host_register(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return -1;
    return static_cast<int>(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault));
}

extern "C" int anima_cuda_host_unregister(void* ptr) {
    if (!ptr) return 0;
    return static_cast<int>(cudaHostUnregister(ptr));
}

extern "C" int anima_cuda_copy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* compute_stream_ptr) {
    if (!dst_dev || !src_host || bytes == 0) return 0;
    cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    cudaError_t e = cudaEventRecord(st.ev_alloc_done, compute_stream);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaStreamWaitEvent(st.copy_stream, st.ev_alloc_done, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, st.copy_stream);
    return static_cast<int>(e);
}

extern "C" int anima_cuda_copy_stream_commit() {
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    return static_cast<int>(cudaEventRecord(st.ev_copy_done, st.copy_stream));
}

extern "C" int anima_cuda_copy_stream_wait(void* compute_stream_ptr) {
    cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    return static_cast<int>(cudaStreamWaitEvent(compute_stream, st.ev_copy_done, 0));
}

extern "C" int anima_cuda_slot_mark_done(int slot, void* compute_stream_ptr) {
    if (slot < 0 || slot > 1) return -1;
    cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    return static_cast<int>(cudaEventRecord(st.ev_slot_free[slot], compute_stream));
}

extern "C" int anima_cuda_copy_h2d_slot_async(int slot, int wait_slot_event, void* dst_dev, const void* src_host,
                                              size_t bytes) {
    if (!dst_dev || !src_host || bytes == 0) return 0;
    if (slot < 0 || slot > 1) return -1;
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    if (wait_slot_event) {
        cudaError_t e = cudaStreamWaitEvent(st.copy_stream, st.ev_slot_free[slot], 0);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    return static_cast<int>(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, st.copy_stream));
}

extern "C" int anima_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    if (!free_bytes || !total_bytes) return -1;
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

extern "C" int anima_cuda_mempool_set_threshold(uint64_t threshold) {
    cudaMemPool_t pool = nullptr;
    cudaError_t e = cudaDeviceGetDefaultMemPool(&pool, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
    return static_cast<int>(e);
}

extern "C" int anima_cuda_mempool_trim(size_t min_bytes_to_keep) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return static_cast<int>(e);
    cudaMemPool_t pool = nullptr;
    e = cudaDeviceGetDefaultMemPool(&pool, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaMemPoolTrimTo(pool, min_bytes_to_keep);
    return static_cast<int>(e);
}

extern "C" int anima_madvise_willneed(const void* ptr, size_t len) {
    if (!ptr || len == 0) return 0;
    return madvise(const_cast<void*>(ptr), len, MADV_WILLNEED);
}

struct AnimaUploadPool {
    int n_workers = 0;
    size_t stage_bytes = 0;
    std::vector<uint8_t*> stage;
    std::vector<cudaStream_t> streams;
    cudaEvent_t ev_alloc_done = nullptr;
};

extern "C" void* anima_upload_pool_create(int n_workers, size_t stage_bytes) {
    if (n_workers <= 0 || stage_bytes == 0) return nullptr;
    auto* p = new AnimaUploadPool();
    p->n_workers = n_workers;
    p->stage_bytes = stage_bytes;
    p->stage.assign(n_workers, nullptr);
    p->streams.assign(n_workers, nullptr);
    if (cudaEventCreateWithFlags(&p->ev_alloc_done, cudaEventDisableTiming) != cudaSuccess) {
        delete p;
        return nullptr;
    }
    for (int i = 0; i < n_workers; ++i) {
        if (cudaHostAlloc(&p->stage[i], stage_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaStreamCreateWithFlags(&p->streams[i], cudaStreamNonBlocking) != cudaSuccess) {
            for (int j = 0; j <= i; ++j) {
                if (p->streams[j]) cudaStreamDestroy(p->streams[j]);
                if (p->stage[j]) cudaFreeHost(p->stage[j]);
            }
            cudaEventDestroy(p->ev_alloc_done);
            delete p;
            return nullptr;
        }
    }
    return p;
}

extern "C" int anima_upload_pool_mark_allocs(void* pool_ptr, void* compute_stream_ptr) {
    if (!pool_ptr) return -1;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    cudaError_t e = cudaEventRecord(p->ev_alloc_done, cs);
    if (e != cudaSuccess) return static_cast<int>(e);
    for (int i = 0; i < p->n_workers; ++i) {
        e = cudaStreamWaitEvent(p->streams[i], p->ev_alloc_done, 0);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    return 0;
}

extern "C" int anima_upload_pool_copy_h2d(void* pool_ptr, int worker_id, void* dst_dev, const void* src_host,
                                          size_t bytes) {
    if (!pool_ptr || worker_id < 0 || !dst_dev || !src_host) return -1;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    if (worker_id >= p->n_workers) return -2;
    if (bytes == 0) return 0;
    uint8_t* stg = p->stage[worker_id];
    cudaStream_t s = p->streams[worker_id];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_host);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = std::min(bytes - off, p->stage_bytes);
        std::memcpy(stg, src + off, chunk);
        cudaError_t e = cudaMemcpyAsync(dst + off, stg, chunk, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return static_cast<int>(e);
        e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return static_cast<int>(e);
        off += chunk;
    }
    return 0;
}

extern "C" int anima_upload_pool_sync(void* pool_ptr) {
    if (!pool_ptr) return -1;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    for (int i = 0; i < p->n_workers; ++i) {
        cudaError_t e = cudaStreamSynchronize(p->streams[i]);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    return 0;
}

extern "C" void anima_upload_pool_destroy(void* pool_ptr) {
    if (!pool_ptr) return;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    for (int i = 0; i < p->n_workers; ++i) {
        if (p->streams[i]) cudaStreamDestroy(p->streams[i]);
        if (p->stage[i]) cudaFreeHost(p->stage[i]);
    }
    if (p->ev_alloc_done) cudaEventDestroy(p->ev_alloc_done);
    delete p;
}

// ============================================================================
// Phase 2.1: Zero-Alloc Sampler Helpers & Fused CFG + Euler / DPM++ 2M Kernels
// ============================================================================

__global__ void copy_broadcast_b2_bf16_kernel(__nv_bfloat16* __restrict__ dst_b2,
                                              const __nv_bfloat16* __restrict__ src_b1, size_t n_elems) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (((reinterpret_cast<uintptr_t>(dst_b2) | reinterpret_cast<uintptr_t>(src_b1)) & 15) == 0 && (n_elems & 7) == 0) {
        size_t n_vec = n_elems >> 3;
        if (tid < n_vec) {
            uint4 val = reinterpret_cast<const uint4*>(src_b1)[tid];
            reinterpret_cast<uint4*>(dst_b2)[tid] = val;
            reinterpret_cast<uint4*>(dst_b2)[tid + n_vec] = val;
        }
    } else if (tid < n_elems) {
        __nv_bfloat16 val = src_b1[tid];
        dst_b2[tid] = val;
        dst_b2[tid + n_elems] = val;
    }
}

extern "C" int anima_copy_broadcast_b2_bf16(void* dst_b2, const void* src_b1, size_t n_elems, void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    bool vec =
        (((reinterpret_cast<uintptr_t>(dst_b2) | reinterpret_cast<uintptr_t>(src_b1)) & 15) == 0 && (n_elems & 7) == 0);
    size_t work = vec ? (n_elems >> 3) : n_elems;
    int threads = 256;
    int blocks = static_cast<int>((work + threads - 1) / threads);
    copy_broadcast_b2_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_b2), reinterpret_cast<const __nv_bfloat16*>(src_b1), n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void fill_scalar_bf16_kernel(__nv_bfloat16* __restrict__ dst, float val, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2bfloat16_rn(val);
    }
}

extern "C" int anima_fill_scalar_bf16(void* dst, float val, int count, void* stream_ptr) {
    if (count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fill_scalar_bf16_kernel<<<(count + 31) / 32, 32, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(dst), val, count);
    return static_cast<int>(cudaGetLastError());
}

__global__ void cfg_euler_step_bf16_kernel(__nv_bfloat16* __restrict__ x_inout, const __nv_bfloat16* __restrict__ v_b,
                                           int batch, float cfg, float dt, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(v_b[i]);
    if (batch == 2) {
        float vu = __bfloat162float(v_b[i + n_elems]);
        v = vu + (v - vu) * cfg;
    }
    float x = __bfloat162float(x_inout[i]);
    x_inout[i] = __float2bfloat16_rn(x + v * dt);
}

extern "C" int anima_cfg_euler_step_bf16(void* x_inout, const void* v_b, int batch, float cfg, float dt, size_t n_elems,
                                         void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    cfg_euler_step_bf16_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(x_inout),
                                                               reinterpret_cast<const __nv_bfloat16*>(v_b), batch, cfg,
                                                               dt, n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void cfg_dpmpp2m_step_bf16_kernel(__nv_bfloat16* __restrict__ x_inout, const __nv_bfloat16* __restrict__ v_b,
                                             __nv_bfloat16* __restrict__ prev_x0_inout, int has_prev, int batch,
                                             float cfg, float sigma, float ratio, float corr_coeff, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(v_b[i]);
    if (batch == 2) {
        float vu = __bfloat162float(v_b[i + n_elems]);
        v = vu + (v - vu) * cfg;
    }
    float x = __bfloat162float(x_inout[i]);
    float x0 = x - sigma * v;
    float x0_bf = __bfloat162float(__float2bfloat16_rn(x0));
    float d_eff = x0_bf;
    if (has_prev) {
        float last_x0 = __bfloat162float(prev_x0_inout[i]);
        d_eff = x0_bf + (x0_bf - last_x0) * corr_coeff;
    }
    prev_x0_inout[i] = __float2bfloat16_rn(x0_bf);
    x_inout[i] = __float2bfloat16_rn(x * ratio + d_eff * (1.0f - ratio));
}

extern "C" int anima_cfg_dpmpp2m_step_bf16(void* x_inout, const void* v_b, void* prev_x0_inout, int has_prev, int batch,
                                           float cfg, float sigma, float ratio, float corr_coeff, size_t n_elems,
                                           void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    cfg_dpmpp2m_step_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_inout), reinterpret_cast<const __nv_bfloat16*>(v_b),
        reinterpret_cast<__nv_bfloat16*>(prev_x0_inout), has_prev, batch, cfg, sigma, ratio, corr_coeff, n_elems);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Phase 2.2: CUDA 12.4+/13.1 Conditional Graph Node for Zero-Sync FBCache
// ============================================================================

struct FbCacheDevState {
    int has_cache;
    int consecutive_skips;
    int hits;
    int total_evals;
    int eligible;
    int max_skips;
    float threshold;
};

__global__ void fbcache_decide_kernel(const float* __restrict__ pair_sum, FbCacheDevState* __restrict__ st,
                                      cudaGraphConditionalHandle handle) {
    st->total_evals += 1;
    bool is_hit = false;
    if (st->eligible && st->has_cache && st->consecutive_skips < st->max_skips) {
        float diff = pair_sum[0];
        float denom = pair_sum[1];
        float rel_l1 = (denom > 1e-6f) ? (diff / denom) : (diff > 0.0f ? 1e30f : 0.0f);
        if (rel_l1 < st->threshold) {
            is_hit = true;
        }
    }
    if (is_hit) {
        st->consecutive_skips += 1;
        st->hits += 1;
        // cond == 0 executes ELSE branch (skip body, add cached delta).
        cudaGraphSetConditional(handle, 0);
    } else {
        st->has_cache = 1;
        st->consecutive_skips = 0;
        // cond == 1 executes IF branch (run body, update cached delta).
        cudaGraphSetConditional(handle, 1);
    }
}

__global__ void fbcache_zero_pair_kernel(float* __restrict__ pair_sum) {
    pair_sum[0] = 0.0f;
    pair_sum[1] = 0.0f;
}

__global__ void fbcache_set_step_params_kernel(FbCacheDevState* __restrict__ st, int eligible, int max_skips,
                                               float threshold, int reset_state, int seed_has_cache) {
    if (reset_state) {
        st->has_cache = seed_has_cache;
        st->consecutive_skips = 0;
        st->hits = 0;
        st->total_evals = 0;
    }
    st->eligible = eligible;
    st->max_skips = max_skips;
    st->threshold = threshold;
}

struct FbCacheCondGraph {
    cudaGraph_t root = nullptr;
    cudaGraphExec_t exec = nullptr;
    FbCacheDevState* d_state = nullptr;
    float* d_pair = nullptr;
    cudaGraphConditionalHandle handle{};
};

extern "C" int anima_fbcache_cond_graph_begin_child(void* stream_ptr, void* child_graph_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t child = reinterpret_cast<cudaGraph_t>(child_graph_ptr);
    return static_cast<int>(
        cudaStreamBeginCaptureToGraph(stream, child, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
}

extern "C" int anima_fbcache_cond_graph_end_child(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t unused = nullptr;
    return static_cast<int>(cudaStreamEndCapture(stream, &unused));
}

extern "C" int anima_fbcache_cond_graph_create_root(void** out_ctx, void** out_head_graph, void** out_tail_graph) {
    auto* ctx = new FbCacheCondGraph();
    cudaError_t err = cudaMalloc(&ctx->d_state, sizeof(FbCacheDevState));
    if (err == cudaSuccess) err = cudaMalloc(&ctx->d_pair, 2 * sizeof(float));
    if (err == cudaSuccess) err = cudaMemset(ctx->d_state, 0, sizeof(FbCacheDevState));
    if (err == cudaSuccess) err = cudaMemset(ctx->d_pair, 0, 2 * sizeof(float));
    if (err == cudaSuccess) err = cudaGraphCreate(&ctx->root, 0);
    if (err == cudaSuccess) {
        err = cudaGraphConditionalHandleCreate(&ctx->handle, ctx->root, 1, cudaGraphCondAssignDefault);
    }
    cudaGraph_t head_g = nullptr;
    cudaGraph_t tail_g = nullptr;
    if (err == cudaSuccess) err = cudaGraphCreate(&head_g, 0);
    if (err == cudaSuccess) err = cudaGraphCreate(&tail_g, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "fbcache cond graph create_root failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        if (head_g) cudaGraphDestroy(head_g);
        if (tail_g) cudaGraphDestroy(tail_g);
        if (ctx->root) cudaGraphDestroy(ctx->root);
        if (ctx->d_pair) cudaFree(ctx->d_pair);
        if (ctx->d_state) cudaFree(ctx->d_state);
        delete ctx;
        return static_cast<int>(err);
    }
    *out_ctx = ctx;
    *out_head_graph = head_g;
    *out_tail_graph = tail_g;
    return 0;
}

extern "C" int anima_fbcache_cond_graph_add_topology(void* ctx_ptr, void* head_graph_ptr, void* tail_graph_ptr,
                                                     void** out_body_graph, void** out_skip_graph, const void* s_r0,
                                                     const void* prev_r0, size_t r0_elems) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaGraph_t head_g = reinterpret_cast<cudaGraph_t>(head_graph_ptr);
    cudaGraph_t tail_g = reinterpret_cast<cudaGraph_t>(tail_graph_ptr);

    cudaGraphNode_t n_head = nullptr, n_zero = nullptr, n_rel = nullptr, n_dec = nullptr, n_if = nullptr,
                    n_tail = nullptr;
    cudaGraph_t if_graphs[2] = {nullptr, nullptr};

    cudaError_t err = cudaGraphAddChildGraphNode(&n_head, ctx->root, nullptr, 0, head_g);
    cudaGraphDestroy(head_g);

    if (err == cudaSuccess) {
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(fbcache_zero_pair_kernel);
        kp.gridDim = dim3(1);
        kp.blockDim = dim3(1);
        void* args[1] = {&ctx->d_pair};
        kp.kernelParams = args;
        err = cudaGraphAddKernelNode(&n_zero, ctx->root, &n_head, 1, &kp);
    }
    if (err == cudaSuccess) {
        size_t n_vec = (r0_elems + 3) >> 2;
        int blocks = static_cast<int>(min(static_cast<size_t>(512), (n_vec + 255) / 256));
        if (blocks < 1) blocks = 1;
        void* a_p = const_cast<void*>(s_r0);
        void* b_p = const_cast<void*>(prev_r0);
        size_t n_val = r0_elems;
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(rel_l1_diff_bf16_kernel);
        kp.gridDim = dim3(blocks);
        kp.blockDim = dim3(256);
        void* args[4] = {&a_p, &b_p, &ctx->d_pair, &n_val};
        kp.kernelParams = args;
        err = cudaGraphAddKernelNode(&n_rel, ctx->root, &n_zero, 1, &kp);
    }
    if (err == cudaSuccess) {
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(fbcache_decide_kernel);
        kp.gridDim = dim3(1);
        kp.blockDim = dim3(1);
        void* args[3] = {&ctx->d_pair, &ctx->d_state, &ctx->handle};
        kp.kernelParams = args;
        err = cudaGraphAddKernelNode(&n_dec, ctx->root, &n_rel, 1, &kp);
    }
    if (err == cudaSuccess) {
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = ctx->handle;
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 2;
        np.conditional.phGraph_out = if_graphs;
        err = cudaGraphAddNode(&n_if, ctx->root, &n_dec, nullptr, 1, &np);
    }
    if (err == cudaSuccess) {
        err = cudaGraphAddChildGraphNode(&n_tail, ctx->root, &n_if, 1, tail_g);
    }
    cudaGraphDestroy(tail_g);

    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "fbcache cond graph topology failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    *out_body_graph = if_graphs[0];
    *out_skip_graph = if_graphs[1];
    return 0;
}

extern "C" int anima_fbcache_cond_graph_instantiate(void* ctx_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaError_t err = cudaGraphInstantiate(&ctx->exec, ctx->root, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "fbcache cond graph instantiate failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    return 0;
}

extern "C" int anima_fbcache_cond_graph_set_params(void* ctx_ptr, int eligible, int max_skips, float threshold,
                                                   int reset_state, int seed_has_cache, void* stream_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fbcache_set_step_params_kernel<<<1, 1, 0, stream>>>(ctx->d_state, eligible, max_skips, threshold, reset_state,
                                                        seed_has_cache);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int anima_fbcache_cond_graph_launch(void* ctx_ptr, void* stream_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx || !ctx->exec) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(cudaGraphLaunch(ctx->exec, stream));
}

extern "C" int anima_fbcache_cond_graph_read_stats(void* ctx_ptr, int* out_hits, int* out_evals, void* stream_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    FbCacheDevState h{};
    cudaError_t err = cudaMemcpyAsync(&h, ctx->d_state, sizeof(h), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_hits) *out_hits = h.hits;
    if (out_evals) *out_evals = h.total_evals;
    return 0;
}

extern "C" void anima_fbcache_cond_graph_destroy(void* ctx_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return;
    if (ctx->exec) cudaGraphExecDestroy(ctx->exec);
    if (ctx->root) cudaGraphDestroy(ctx->root);
    if (ctx->d_pair) cudaFree(ctx->d_pair);
    if (ctx->d_state) cudaFree(ctx->d_state);
    delete ctx;
}

// ============================================================================
// High-Resolution Tiled VAE: In-Place NHWC Scatter-Add & Finalize Kernels
// ============================================================================

__global__ void vae_tile_scatter_add_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ tile_nhwc,
                                                      float* __restrict__ accum_nhwc, float* __restrict__ weight_sum,
                                                      int B, int oh, int ow, int out_h, int out_w, int gy, int gx,
                                                      int feather, int has_top, int has_bottom, int has_left,
                                                      int has_right) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t hw = static_cast<size_t>(oh) * ow;
    size_t total = static_cast<size_t>(B) * hw;
    if (idx >= total) return;

    int b = static_cast<int>(idx / hw);
    size_t rem = idx - static_cast<size_t>(b) * hw;
    int dy = static_cast<int>(rem / ow);
    int dx = static_cast<int>(rem - static_cast<size_t>(dy) * ow);

    float wy = 1.0f;
    if (has_top && dy < feather) {
        wy = (static_cast<float>(dy) + 0.5f) / static_cast<float>(feather);
    } else if (has_bottom && dy >= oh - feather) {
        wy = (static_cast<float>(oh - 1 - dy) + 0.5f) / static_cast<float>(feather);
    }
    float wx = 1.0f;
    if (has_left && dx < feather) {
        wx = (static_cast<float>(dx) + 0.5f) / static_cast<float>(feather);
    } else if (has_right && dx >= ow - feather) {
        wx = (static_cast<float>(ow - 1 - dx) + 0.5f) / static_cast<float>(feather);
    }
    float w = wy * wx;

    size_t src = idx * 3;
    size_t out_px = (static_cast<size_t>(b) * out_h + (gy + dy)) * out_w + (gx + dx);
    size_t dst = out_px * 3;
    accum_nhwc[dst + 0] += __bfloat162float(tile_nhwc[src + 0]) * w;
    accum_nhwc[dst + 1] += __bfloat162float(tile_nhwc[src + 1]) * w;
    accum_nhwc[dst + 2] += __bfloat162float(tile_nhwc[src + 2]) * w;
    if (b == 0) {
        weight_sum[static_cast<size_t>(gy + dy) * out_w + (gx + dx)] += w;
    }
}

extern "C" int anima_vae_tile_scatter_add_nhwc_bf16(const void* tile_nhwc, void* accum_nhwc, void* weight_sum, int B,
                                                    int oh, int ow, int out_h, int out_w, int gy, int gx, int feather,
                                                    int has_top, int has_bottom, int has_left, int has_right,
                                                    void* stream_ptr) {
    if (B <= 0 || oh <= 0 || ow <= 0 || out_h <= 0 || out_w <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total = static_cast<size_t>(B) * oh * ow;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vae_tile_scatter_add_nhwc_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(tile_nhwc), reinterpret_cast<float*>(accum_nhwc),
        reinterpret_cast<float*>(weight_sum), B, oh, ow, out_h, out_w, gy, gx, feather, has_top, has_bottom, has_left,
        has_right);
    return static_cast<int>(cudaGetLastError());
}

__global__ void vae_accum_nhwc_f32_to_rgb_u8_kernel(const float* __restrict__ accum_nhwc,
                                                    const float* __restrict__ weight_sum, uint8_t* __restrict__ out_u8,
                                                    size_t hw) {
    size_t px = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (px >= hw) return;
    float inv_w = 1.0f / fmaxf(weight_sum[px], 1e-6f);
    size_t base = px * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = (accum_nhwc[base + c] * inv_w + 1.0f) * 0.5f;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
        out_u8[base + c] = static_cast<uint8_t>(__float2int_rn(v * 255.0f));
    }
}

extern "C" int anima_vae_accum_nhwc_f32_to_rgb_u8(const void* accum_nhwc, const void* weight_sum, void* out_u8, int H,
                                                  int W, void* stream_ptr) {
    if (H <= 0 || W <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t hw = static_cast<size_t>(H) * W;
    int threads = 256;
    int blocks = static_cast<int>((hw + threads - 1) / threads);
    vae_accum_nhwc_f32_to_rgb_u8_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const float*>(accum_nhwc),
                                                                        reinterpret_cast<const float*>(weight_sum),
                                                                        reinterpret_cast<uint8_t*>(out_u8), hw);
    return static_cast<int>(cudaGetLastError());
}

__global__ void vae_accum_nhwc_f32_to_image_f32_kernel(float* __restrict__ accum_nhwc,
                                                       const float* __restrict__ weight_sum, int B, size_t hw) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * hw;
    if (idx >= total) return;
    size_t px = idx % hw;
    float inv_w = 1.0f / fmaxf(weight_sum[px], 1e-6f);
    size_t base = idx * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = (accum_nhwc[base + c] * inv_w + 1.0f) * 0.5f;
        accum_nhwc[base + c] = fminf(fmaxf(v, 0.0f), 1.0f);
    }
}

extern "C" int anima_vae_accum_nhwc_f32_to_image_f32(void* accum_nhwc, const void* weight_sum, int B, int H, int W,
                                                     void* stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t hw = static_cast<size_t>(H) * W;
    size_t total = static_cast<size_t>(B) * hw;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vae_accum_nhwc_f32_to_image_f32_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<float*>(accum_nhwc), reinterpret_cast<const float*>(weight_sum), B, hw);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Zero-Copy Strided cuBLASLt + Fused In-Place Vectorized Softmax for WanAttnBlock
// (H=1, D=384, BF16->F32 accum->BF16).
// Reads Q/K/V directly from packed qkv [B, HW, 1152] (ld=1152), folds alpha=scale
// into GEMM 1, runs in-place exp2f softmax (SMEM-cached vectorized fast path),
// and writes directly to out [B, HW, 384] with zero Tensor::cat or extra copies.
// ============================================================================
__global__ void vae_row_softmax_smem_inplace_bf16_kernel(__nv_bfloat16* __restrict__ data, int N) {
    constexpr float LOG2E = 1.4426950408889634f;
    extern __shared__ __nv_bfloat16 s_row[];
    int row = blockIdx.x;
    __nv_bfloat16* row_ptr = data + static_cast<size_t>(row) * N;
    int tid = threadIdx.x;
    int nvec = N >> 3; // 8 bf16 per uint4
    uint4* g_vec = reinterpret_cast<uint4*>(row_ptr);
    uint4* s_vec = reinterpret_cast<uint4*>(s_row);

    float local_max = -1e30f;
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 v = g_vec[i];
        s_vec[i] = v;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            local_max = fmaxf(local_max, fmaxf(f.x, f.y));
        }
    }

    __shared__ float s_buf[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? s_buf[lane] : -1e30f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
        }
        s_buf[0] = v;
    }
    __syncthreads();
    float gmax = s_buf[0] * LOG2E;

    float local_sum = 0.0f;
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 v = s_vec[i];
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            float ex = exp2f(f.x * LOG2E - gmax);
            float ey = exp2f(f.y * LOG2E - gmax);
            local_sum += ex + ey;
            p[j] = __floats2bfloat162_rn(ex, ey);
        }
        s_vec[i] = v;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    }
    if (lane == 0) s_buf[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, off);
        }
        s_buf[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    float inv = s_buf[0];

    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 v = s_vec[i];
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            p[j] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
        }
        g_vec[i] = v;
    }
}

__global__ void vae_row_softmax_generic_inplace_bf16_kernel(__nv_bfloat16* __restrict__ data, int N) {
    constexpr float LOG2E = 1.4426950408889634f;
    int row = blockIdx.x;
    __nv_bfloat16* row_ptr = data + static_cast<size_t>(row) * N;
    int tid = threadIdx.x;

    float local_max = -1e30f;
    for (int i = tid; i < N; i += blockDim.x) {
        local_max = fmaxf(local_max, __bfloat162float(row_ptr[i]));
    }

    __shared__ float s_buf[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? s_buf[lane] : -1e30f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
        }
        s_buf[0] = v;
    }
    __syncthreads();
    float gmax = s_buf[0];

    float local_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float ev = exp2f((__bfloat162float(row_ptr[i]) - gmax) * LOG2E);
        local_sum += ev;
        row_ptr[i] = __float2bfloat16_rn(ev);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    }
    if (lane == 0) s_buf[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, off);
        }
        s_buf[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    float inv = s_buf[0];

    for (int i = tid; i < N; i += blockDim.x) {
        row_ptr[i] = __float2bfloat16_rn(__bfloat162float(row_ptr[i]) * inv);
    }
}

extern "C" int anima_vae_attn_d384_qkv_bf16(const void* qkv_ptr, void* out_ptr, int B, int HW, float scale,
                                            void* stream_ptr) {
    if (B <= 0 || HW <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int D = 384;
    constexpr int ROW_STRIDE = 3 * D; // 1152
    int chunk = (HW > 4096) ? 2048 : HW;

    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -1;

    size_t s_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(HW) * sizeof(__nv_bfloat16);
    void* d_s = nullptr;
    bool used_async = false;
    cudaError_t alloc_err = cudaMallocAsync(&d_s, s_bytes, stream);
    if (alloc_err == cudaSuccess && d_s != nullptr) {
        used_async = true;
    } else {
        (void)cudaGetLastError();
        alloc_err = cudaMalloc(&d_s, s_bytes);
        if (alloc_err != cudaSuccess || d_s == nullptr) {
            (void)cudaGetLastError();
            return static_cast<int>(alloc_err == cudaSuccess ? cudaErrorMemoryAllocation : alloc_err);
        }
    }

    auto free_scratch = [&]() {
        if (d_s) {
            if (used_async) {
                cudaFreeAsync(d_s, stream);
            } else {
                cudaFree(d_s);
            }
            d_s = nullptr;
        }
    };

    const bool use_smem_softmax = ((HW & 7) == 0) && (static_cast<size_t>(HW) * sizeof(__nv_bfloat16) <= 80ULL * 1024);
    const size_t smem_bytes = static_cast<size_t>(HW) * sizeof(__nv_bfloat16);
    if (use_smem_softmax && smem_bytes > 48ULL * 1024) {
        static size_t max_configured_smem = 48ULL * 1024;
        if (smem_bytes > max_configured_smem) {
            cudaError_t aerr =
                cudaFuncSetAttribute(vae_row_softmax_smem_inplace_bf16_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
            if (aerr != cudaSuccess) {
                (void)cudaGetLastError();
                free_scratch();
                return static_cast<int>(aerr);
            }
            max_configured_smem = smem_bytes;
        }
    }

    struct GemmPlan {
        int len = 0;
        cublasLtMatmulDesc_t op1 = nullptr, op2 = nullptr;
        cublasLtMatrixLayout_t a1 = nullptr, b1 = nullptr, c1 = nullptr;
        cublasLtMatrixLayout_t a2 = nullptr, b2 = nullptr, c2 = nullptr;
        cublasLtMatmulAlgo_t algo1{}, algo2{};
        bool has_algo1 = false, has_algo2 = false;

        void destroy() {
            if (c2) {
                cublasLtMatrixLayoutDestroy(c2);
                c2 = nullptr;
            }
            if (b2) {
                cublasLtMatrixLayoutDestroy(b2);
                b2 = nullptr;
            }
            if (a2) {
                cublasLtMatrixLayoutDestroy(a2);
                a2 = nullptr;
            }
            if (c1) {
                cublasLtMatrixLayoutDestroy(c1);
                c1 = nullptr;
            }
            if (b1) {
                cublasLtMatrixLayoutDestroy(b1);
                b1 = nullptr;
            }
            if (a1) {
                cublasLtMatrixLayoutDestroy(a1);
                a1 = nullptr;
            }
            if (op2) {
                cublasLtMatmulDescDestroy(op2);
                op2 = nullptr;
            }
            if (op1) {
                cublasLtMatmulDescDestroy(op1);
                op1 = nullptr;
            }
            has_algo1 = false;
            has_algo2 = false;
            len = 0;
        }

        bool init(DeviceState& st, int hw, int cur_len) {
            destroy();
            cublasOperation_t trans_t = CUBLAS_OP_T;
            cublasOperation_t trans_n = CUBLAS_OP_N;
            cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_HOST;

            if (cublasLtMatmulDescCreate(&op1, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
            cublasLtMatmulDescSetAttribute(op1, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
            cublasLtMatmulDescSetAttribute(op1, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));
            cublasLtMatmulDescSetAttribute(op1, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode));

            if (cublasLtMatrixLayoutCreate(&a1, CUDA_R_16BF, D, hw, ROW_STRIDE) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&b1, CUDA_R_16BF, D, cur_len, ROW_STRIDE) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&c1, CUDA_R_16BF, hw, cur_len, hw) != CUBLAS_STATUS_SUCCESS) {
                destroy();
                return false;
            }

            if (cublasLtMatmulDescCreate(&op2, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                destroy();
                return false;
            }
            cublasLtMatmulDescSetAttribute(op2, CUBLASLT_MATMUL_DESC_TRANSA, &trans_n, sizeof(trans_n));
            cublasLtMatmulDescSetAttribute(op2, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));
            cublasLtMatmulDescSetAttribute(op2, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode));

            if (cublasLtMatrixLayoutCreate(&a2, CUDA_R_16BF, D, hw, ROW_STRIDE) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&b2, CUDA_R_16BF, hw, cur_len, hw) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&c2, CUDA_R_16BF, D, cur_len, D) != CUBLAS_STATUS_SUCCESS) {
                destroy();
                return false;
            }

            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                size_t ws = WORKSPACE_BYTES;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
                cublasLtMatmulHeuristicResult_t heur{};
                int returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(st.handle, op1, a1, b1, c1, c1, pref, 1, &heur, &returned) ==
                        CUBLAS_STATUS_SUCCESS &&
                    returned > 0) {
                    algo1 = heur.algo;
                    has_algo1 = true;
                }
                returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(st.handle, op2, a2, b2, c2, c2, pref, 1, &heur, &returned) ==
                        CUBLAS_STATUS_SUCCESS &&
                    returned > 0) {
                    algo2 = heur.algo;
                    has_algo2 = true;
                }
                cublasLtMatmulPreferenceDestroy(pref);
            }
            len = cur_len;
            return true;
        }
    };

    GemmPlan full_plan, tail_plan;
    const __nv_bfloat16* qkv_base = reinterpret_cast<const __nv_bfloat16*>(qkv_ptr);
    __nv_bfloat16* out_base = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    const float alpha1 = scale;
    const float alpha2 = 1.0f;
    const float beta = 0.0f;
    int rc = 0;

    for (int b = 0; b < B && rc == 0; ++b) {
        const __nv_bfloat16* qkv_b = qkv_base + static_cast<size_t>(b) * HW * ROW_STRIDE;
        const __nv_bfloat16* k_b = qkv_b + D;
        const __nv_bfloat16* v_b = qkv_b + 2 * D;
        __nv_bfloat16* out_b = out_base + static_cast<size_t>(b) * HW * D;

        for (int s = 0; s < HW; s += chunk) {
            int len = (s + chunk <= HW) ? chunk : (HW - s);
            GemmPlan& plan = (len == chunk) ? full_plan : tail_plan;
            if (plan.len != len) {
                if (!plan.init(st, HW, len)) {
                    rc = -2;
                    break;
                }
            }

            const __nv_bfloat16* q_chunk = qkv_b + static_cast<size_t>(s) * ROW_STRIDE;
            __nv_bfloat16* o_chunk = out_b + static_cast<size_t>(s) * D;

            cublasStatus_t st1 =
                cublasLtMatmul(st.handle, plan.op1, &alpha1, k_b, plan.a1, q_chunk, plan.b1, &beta, d_s, plan.c1, d_s,
                               plan.c1, plan.has_algo1 ? &plan.algo1 : nullptr, st.workspace, WORKSPACE_BYTES, stream);
            if (st1 != CUBLAS_STATUS_SUCCESS) {
                rc = 1000 + static_cast<int>(st1);
                break;
            }

            if (use_smem_softmax) {
                vae_row_softmax_smem_inplace_bf16_kernel<<<len, 512, smem_bytes, stream>>>(
                    reinterpret_cast<__nv_bfloat16*>(d_s), HW);
            } else {
                vae_row_softmax_generic_inplace_bf16_kernel<<<len, 256, 0, stream>>>(
                    reinterpret_cast<__nv_bfloat16*>(d_s), HW);
            }
            cudaError_t serr = cudaGetLastError();
            if (serr != cudaSuccess) {
                rc = static_cast<int>(serr);
                break;
            }

            cublasStatus_t st2 = cublasLtMatmul(
                st.handle, plan.op2, &alpha2, v_b, plan.a2, d_s, plan.b2, &beta, o_chunk, plan.c2, o_chunk, plan.c2,
                plan.has_algo2 ? &plan.algo2 : nullptr, st.workspace, WORKSPACE_BYTES, stream);
            if (st2 != CUBLAS_STATUS_SUCCESS) {
                rc = 2000 + static_cast<int>(st2);
                break;
            }
        }
    }

    full_plan.destroy();
    tail_plan.destroy();
    free_scratch();
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

extern "C" void anima_nvfp4_clear_delayed_amax_cache() {
    DeviceState& st = get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    for (auto& kv : st.delayed_amax_cache) {
        if (kv.second) cudaFree(kv.second);
    }
    st.delayed_amax_cache.clear();
}
