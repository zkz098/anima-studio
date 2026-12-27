#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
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

    struct CachedPlan {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::map<std::tuple<int, int, int, int, int>, CachedPlan> plan_cache;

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
    float ratio = amax / FP8_E4M3_MAX;
    int exp_val = static_cast<int>(ceilf(log2f(ratio))) + 127;
    if (exp_val < 1) exp_val = 1;
    if (exp_val > 254) exp_val = 254;
    return static_cast<uint8_t>(exp_val);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t b) {
    return ldexpf(1.0f, static_cast<int>(b) - 127);
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1_nibble(float v) {
    uint8_t sign = signbit(v) ? 0x8 : 0x0;
    float a = fabsf(v);
    uint8_t mag;
    if (a < 0.25f) mag = 0;
    else if (a < 0.75f) mag = 1;
    else if (a < 1.25f) mag = 2;
    else if (a < 1.75f) mag = 3;
    else if (a < 2.5f) mag = 4;
    else if (a < 3.5f) mag = 5;
    else if (a < 5.0f) mag = 6;
    else mag = 7;
    return sign | mag;
}

// Each thread handles 1 group of 32 BF16 elements (one MXFP8 scale block).
__global__ void quantize_bf16_to_mxfp8_blocked_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_scale,
    int M,
    int M_pad,
    int K,
    int scale_cols,
    int scale_cols_pad,
    int n_cb
) {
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
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float f = __bfloat162float(src[i]);
        vals[i] = f;
        float af = fabsf(f);
        if (af > amax) amax = af;
    }

    uint8_t sb = f32_to_e8m0_scale(amax);
    float inv_s = 1.0f / e8m0_to_f32(sb);
    out_scale[s_idx] = sb;

    uint8_t* dst = out_q + static_cast<size_t>(r) * K + sc * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dst[i] = f32_to_e4m3_byte(vals[i] * inv_s);
    }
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

__global__ void compute_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    size_t n_elems,
    float* __restrict__ out_amax
) {
    __shared__ float smem[256];
    float local = 0.0f;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float a = fabsf(__bfloat162float(x[idx]));
        if (a > local) local = a;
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

__global__ void compute_nvfp4_alpha_kernel(
    const float* __restrict__ x_amax,
    float w_scale_2,
    float* __restrict__ out_alpha
) {
    float x_scale_2 = fmaxf((*x_amax) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    *out_alpha = x_scale_2 * w_scale_2;
}

// Each thread handles 1 group of 16 BF16 elements (one NVFP4 scale block, 8 packed bytes).
__global__ void quantize_bf16_to_nvfp4_blocked_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ x_amax,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_scale,
    int M,
    int M_pad,
    int K,
    int scale_cols,
    int scale_cols_pad,
    int n_cb
) {
    int total_groups = M_pad * scale_cols_pad;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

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
        return;
    }

    float x_scale_2 = fmaxf((*x_amax) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    const __nv_bfloat16* src = x + static_cast<size_t>(r) * K + sc * 16;

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float f = __bfloat162float(src[i]);
        vals[i] = f;
        float af = fabsf(f);
        if (af > amax) amax = af;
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
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint8_t hi = f32_to_fp4_e2m1_nibble(vals[2 * k] * inv_s);
        uint8_t lo = f32_to_fp4_e2m1_nibble(vals[2 * k + 1] * inv_s);
        dst[k] = (hi << 4) | lo;
    }
}

// Warp-Tiled WMMA Tensor Core FlashAttention-2 (register-resident O accumulator, O(S) memory).
// Geometry: 4 warps = 128 threads, Br = 64 (16 query rows per warp), Bc = 32 (2 WMMA tiles).
// Dynamic SMEM: ONLY s_q (16 KB) + s_k (8 KB) + s_v (8 KB) + s_scores/s_p (8 KB) = 40 KB at D=128!
// Keeping o_frag[K_STEPS] in registers eliminates s_o (32 KB) and 4 MB/block of SMEM round-trips.
template <int HEAD_DIM>
__global__ void flash_attn_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    int Sq,
    int Sk,
    float scale,
    int is_causal
) {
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
            wmma::store_matrix_sync(
                s_scores + warp_row * BC + j_tile * 16,
                acc,
                BC,
                wmma::mem_row_major
            );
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
    float* s_out = reinterpret_cast<float*>(s_q); // reuse s_q (16/32 KB) only wait: s_q is 16KB for D=128 (BF16) -> 64*128*2=16KB!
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

int run_block_scaled_matmul(
    DeviceState& st,
    cudaDataType_t ab_type,
    cublasLtMatmulMatrixScale_t scale_mode,
    const void* w_ptr,
    const void* w_scale_ptr,
    const void* x_q_ptr,
    const void* x_scale_ptr,
    void* y_ptr,
    int M,
    int M_pad,
    int N,
    int K,
    const void* alpha_ptr,
    cublasLtPointerMode_t ptr_mode,
    cudaStream_t stream
) {
    auto key = std::make_tuple(
        static_cast<int>(ab_type),
        static_cast<int>(ptr_mode),
        M_pad,
        N,
        K
    );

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
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr, sizeof(w_scale_ptr));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr, sizeof(x_scale_ptr));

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

        cublasLtMatmulHeuristicResult_t heuristic;
        int returned = 0;
        cublasStatus_t h_st = cublasLtMatmulAlgoGetHeuristic(
            st.handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc, pref, 1, &heuristic, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);
        if (h_st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            fprintf(stderr, "cublasLtMatmulAlgoGetHeuristic failed: status=%d returned=%d (M_pad=%d N=%d K=%d)\n",
                    static_cast<int>(h_st), returned, M_pad, N, K);
            return -13;
        }
        plan.algo = heuristic.algo;
        it = st.plan_cache.emplace(key, plan).first;
    }

    DeviceState::CachedPlan& plan = it->second;
    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr, sizeof(w_scale_ptr));
    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr, sizeof(x_scale_ptr));

    float beta_val = 0.0f;
    const void* beta_ptr = (ptr_mode == CUBLASLT_POINTER_MODE_DEVICE) ? static_cast<const void*>(st.beta_zero) : &beta_val;
    void* d_out = y_ptr;
    if (M_pad != M) {
        if (!st.ensure_y_pad(static_cast<size_t>(M_pad) * N)) {
            return -14;
        }
        d_out = st.y_pad;
    }

    cublasStatus_t m_st = cublasLtMatmul(
        st.handle,
        plan.op_desc,
        alpha_ptr,
        w_ptr, plan.a_desc,
        x_q_ptr, plan.b_desc,
        beta_ptr,
        d_out, plan.c_desc,
        d_out, plan.c_desc,
        &plan.algo,
        st.workspace,
        WORKSPACE_BYTES,
        stream
    );
    if (m_st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasLtMatmul failed: status=%d (M_pad=%d N=%d K=%d)\n",
                static_cast<int>(m_st), M_pad, N, K);
        return -15;
    }

    if (M_pad != M) {
        cudaMemcpyAsync(
            y_ptr,
            d_out,
            static_cast<size_t>(M) * N * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice,
            stream
        );
    }

    return 0;
}

} // namespace

extern "C" {

int anima_mxfp8_linear_bf16(
    const void* x_bf16,
    const void* w_fp8,
    const void* w_scale_blocked,
    void* y_bf16,
    int M,
    int N,
    int K,
    void* stream_ptr
) {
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
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        st.x_q,
        st.x_scale,
        M,
        M_pad,
        K,
        scale_cols,
        scale_cols_pad,
        n_cb
    );

    float alpha = 1.0f;
    return run_block_scaled_matmul(
        st,
        CUDA_R_8F_E4M3,
        CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
        w_fp8,
        w_scale_blocked,
        st.x_q,
        st.x_scale,
        y_bf16,
        M,
        M_pad,
        N,
        K,
        &alpha,
        CUBLASLT_POINTER_MODE_HOST,
        stream
    );
}

int anima_nvfp4_linear_bf16(
    const void* x_bf16,
    const void* w_fp4,
    const void* w_scale_blocked,
    float w_scale_2,
    void* y_bf16,
    int M,
    int N,
    int K,
    void* stream_ptr
) {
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

    cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
    size_t n_elems = static_cast<size_t>(M) * K;
    int amax_blocks = static_cast<int>(min(static_cast<size_t>(256), (n_elems + 255) / 256));
    compute_amax_bf16_kernel<<<amax_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        n_elems,
        st.amax_buf
    );
    compute_nvfp4_alpha_kernel<<<1, 1, 0, stream>>>(st.amax_buf, w_scale_2, st.alpha_buf);

    int total_groups = M_pad * scale_cols_pad;
    int threads = 256;
    int blocks = (total_groups + threads - 1) / threads;
    quantize_bf16_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        st.amax_buf,
        st.x_q,
        st.x_scale,
        M,
        M_pad,
        K,
        scale_cols,
        scale_cols_pad,
        n_cb
    );

    return run_block_scaled_matmul(
        st,
        CUDA_R_4F_E2M1,
        CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3,
        w_fp4,
        w_scale_blocked,
        st.x_q,
        st.x_scale,
        y_bf16,
        M,
        M_pad,
        N,
        K,
        st.alpha_buf,
        CUBLASLT_POINTER_MODE_DEVICE,
        stream
    );
}

int anima_flash_attn_bf16(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    void* o_ptr,
    int B,
    int H,
    int Sq,
    int Sk,
    int D,
    float scale,
    int is_causal,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BR = 64;
    constexpr int BC = 32;
    int grid_x = (Sq + BR - 1) / BR;
    dim3 grid(grid_x, B * H);
    dim3 block(128);

    if (D == 128) {
        static bool attr_set_128 = false;
        size_t smem = (BR * 128 + 2 * BC * 128 + BR * BC) * sizeof(__nv_bfloat16)
                    + (BR * BC + 3 * BR) * sizeof(float);
        if (!attr_set_128) {
            cudaFuncSetAttribute(
                flash_attn_wmma_bf16_kernel<128>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem)
            );
            attr_set_128 = true;
        }
        flash_attn_wmma_bf16_kernel<128><<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr),
            reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr),
            reinterpret_cast<__nv_bfloat16*>(o_ptr),
            Sq, Sk, scale, is_causal
        );
        return 0;
    }
    if (D == 64) {
        static bool attr_set_64 = false;
        size_t smem = (BR * 64 + 2 * BC * 64 + BR * BC) * sizeof(__nv_bfloat16)
                    + (BR * BC + 3 * BR) * sizeof(float);
        if (!attr_set_64) {
            cudaFuncSetAttribute(
                flash_attn_wmma_bf16_kernel<64>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem)
            );
            attr_set_64 = true;
        }
        flash_attn_wmma_bf16_kernel<64><<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr),
            reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr),
            reinterpret_cast<__nv_bfloat16*>(o_ptr),
            Sq, Sk, scale, is_causal
        );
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

} // extern "C"
