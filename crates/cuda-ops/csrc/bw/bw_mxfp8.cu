#include "bw_common.cuh"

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
    DeviceState& st = anima_bw_get_state();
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
    DeviceState& st = anima_bw_get_state();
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
