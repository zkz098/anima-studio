#include "bw_common.cuh"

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

extern "C" {

int anima_adaln_quantize_nvfp4_bf16(const void* x, const void* scale, const void* shift, void* out_q, void* out_scale,
                                    void* out_amax, int G, int S, int D, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || D <= 0 || (D % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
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
    DeviceState& st = anima_bw_get_state();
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

} // extern "C"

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

extern "C" {

int anima_adaln_nvfp4_linear_bf16(const void* x, const void* scale, const void* shift, const void* w_fp4,
                                  const void* w_scale_blocked, float w_scale_2, void* y_bf16, int G, int S, int N,
                                  int K, float eps, void* stream_ptr) {
    if (G <= 0 || S <= 0 || (K % 16) != 0 || (N % 16) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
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
    DeviceState& st = anima_bw_get_state();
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
    DeviceState& st = anima_bw_get_state();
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
    DeviceState& st = anima_bw_get_state();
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
