#include "bw_moss.cuh"

namespace {

__device__ __forceinline__ float compute_row_inv_rms(const __nv_bfloat16* __restrict__ x_row, int D, float eps,
                                                     float* red_smem) {
    float sum_sq = 0.0f;
    if ((D & 7) == 0 && ((reinterpret_cast<uintptr_t>(x_row) & 15) == 0)) {
        int n_vec = D >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        for (int v = threadIdx.x; v < n_vec; v += blockDim.x) {
            uint4 pack = xv[v];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            float f = __bfloat162float(x_row[c]);
            sum_sq += f * f;
        }
    }
    sum_sq = block_reduce_sum_256(sum_sq, red_smem);
    return rsqrtf(sum_sq / static_cast<float>(D) + eps);
}

__device__ __forceinline__ void load_adaln_convrot_group(const __nv_bfloat16* __restrict__ x_row,
                                                         const __nv_bfloat16* __restrict__ norm_w,
                                                         const __nv_bfloat16* __restrict__ sc_b,
                                                         const __nv_bfloat16* __restrict__ sh_b, float* smem_row,
                                                         int col_base, int lane, float inv_rms) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col_base + j * 64;
        float xv = __bfloat162float(x_row[c]);
        float wv = __bfloat162float(norm_w[c]);
        float scv = __bfloat162float(sc_b[c]);
        float shv = __bfloat162float(sh_b[c]);
        smem_row[lane + j * 64] = (xv * inv_rms * wv) * (1.0f + scv) + shv;
    }
}

// Fused Modulated RMSNorm + ConvRot-256 (radix-4 FWHT) + per-row INT8 quant.
__global__ void adaln_convrot256_quant_i8_kernel(const __nv_bfloat16* __restrict__ x,
                                                 const __nv_bfloat16* __restrict__ norm_w,
                                                 const __nv_bfloat16* __restrict__ scale,
                                                 const __nv_bfloat16* __restrict__ shift, int8_t* __restrict__ out_q,
                                                 float* __restrict__ out_scale, int S, int D, float eps) {
    static constexpr int MAX_ITERS = 12; // 12 * 4 * 256 = 12288
    __shared__ float smem[4][256];
    __shared__ float red_smem[8];

    int row = blockIdx.x;
    int b = row / S;
    int tid = threadIdx.x;
    int sb = tid >> 6;
    int lane = tid & 63;
    int n_groups = D >> 8;
    int n_iters = (n_groups + 3) >> 2;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * D;
    const __nv_bfloat16* sc_b = scale + static_cast<size_t>(b) * D;
    const __nv_bfloat16* sh_b = shift + static_cast<size_t>(b) * D;

    float inv_rms = compute_row_inv_rms(x_row, D, eps, red_smem);
    float vals[MAX_ITERS * 4];
    float local_amax = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        bool active = (g < n_groups);
        if (active) {
            load_adaln_convrot_group(x_row, norm_w, sc_b, sh_b, smem[sb], g * 256 + lane, lane, inv_rms);
        }
        __syncthreads();
        moss_fwht256_regular_inplace(smem[sb], lane, active);
        if (active) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = smem[sb][lane + j * 64] * 0.0625f;
                vals[it * 4 + j] = v;
                local_amax = fmaxf(local_amax, fabsf(v));
            }
        }
        __syncthreads();
    }

    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) out_scale[row] = row_scale;

    int8_t* q_row = out_q + static_cast<size_t>(row) * D;
    float inv_scale = 1.0f / row_scale;
    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        if (g < n_groups) {
            moss_store_i8_group(q_row, &vals[it * 4], g * 256 + lane, inv_scale);
        }
    }
}

// Non-rotated variant for convrot_groupsize == 0.
__global__ void adaln_quant_i8_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w,
                                      const __nv_bfloat16* __restrict__ scale, const __nv_bfloat16* __restrict__ shift,
                                      int8_t* __restrict__ out_q, float* __restrict__ out_scale, int S, int D,
                                      float eps) {
    __shared__ float red_smem[8];
    int row = blockIdx.x;
    int b = row / S;
    int tid = threadIdx.x;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * D;
    const __nv_bfloat16* sc_b = scale + static_cast<size_t>(b) * D;
    const __nv_bfloat16* sh_b = shift + static_cast<size_t>(b) * D;
    float inv_rms = compute_row_inv_rms(x_row, D, eps, red_smem);

    float local_amax = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = (__bfloat162float(x_row[c]) * inv_rms * __bfloat162float(norm_w[c])) *
                      (1.0f + __bfloat162float(sc_b[c])) +
                  __bfloat162float(sh_b[c]);
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) out_scale[row] = row_scale;

    int8_t* q_row = out_q + static_cast<size_t>(row) * D;
    float inv_scale = 1.0f / row_scale;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = (__bfloat162float(x_row[c]) * inv_rms * __bfloat162float(norm_w[c])) *
                      (1.0f + __bfloat162float(sc_b[c])) +
                  __bfloat162float(sh_b[c]);
        q_row[c] = moss_f32_to_i8_rn(v * inv_scale);
    }
}

__device__ __forceinline__ void load_situ_i32_convrot_group(const int32_t* __restrict__ acc_row,
                                                            const float* __restrict__ w_up_scale, int w_up_scale_len,
                                                            float xs_in, float* smem_row, int col_base, int lane,
                                                            int ffn_dim) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col_base + j * 64;
        float ws_h = (w_up_scale_len == 1) ? w_up_scale[0] : w_up_scale[c];
        float ws_g = (w_up_scale_len == 1) ? w_up_scale[0] : w_up_scale[c + ffn_dim];
        float h = static_cast<float>(acc_row[c]) * xs_in * ws_h;
        float g = static_cast<float>(acc_row[c + ffn_dim]) * xs_in * ws_g;
        smem_row[lane + j * 64] = moss_eval_situ(h, g);
    }
}

// Reads INT32 [M, 2*ffn_dim] directly from ffn_up_gate (no BF16 intermediate!),
// applies dual scaling + SiTU + radix-4 FWHT-256 + dynamic per-row INT8 quant.
__global__ void convrot256_situ_from_i32_quant_i8_kernel(const int32_t* __restrict__ acc_up,
                                                         const float* __restrict__ w_up_scale, int w_up_scale_len,
                                                         int8_t* __restrict__ out_q, float* __restrict__ x_scale,
                                                         int ffn_dim) {
    static constexpr int MAX_ITERS = 12; // 12 * 4 * 256 = 12288
    __shared__ float smem[4][256];
    __shared__ float red_smem[8];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int sb = tid >> 6;
    int lane = tid & 63;
    int n_groups = ffn_dim >> 8;
    int n_iters = (n_groups + 3) >> 2;

    // Safe in-place update of x_scale[row]: every thread caches xs_in before any block write.
    const float xs_in = x_scale[row];
    const int32_t* acc_row = acc_up + static_cast<size_t>(row) * (static_cast<size_t>(ffn_dim) * 2);

    float vals[MAX_ITERS * 4];
    float local_amax = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        bool active = (g < n_groups);
        if (active) {
            load_situ_i32_convrot_group(acc_row, w_up_scale, w_up_scale_len, xs_in, smem[sb], g * 256 + lane, lane,
                                        ffn_dim);
        }
        __syncthreads();
        moss_fwht256_regular_inplace(smem[sb], lane, active);
        if (active) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = smem[sb][lane + j * 64] * 0.0625f;
                vals[it * 4 + j] = v;
                local_amax = fmaxf(local_amax, fabsf(v));
            }
        }
        __syncthreads();
    }

    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) x_scale[row] = row_scale;

    int8_t* q_row = out_q + static_cast<size_t>(row) * ffn_dim;
    float inv_scale = 1.0f / row_scale;
    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        if (g < n_groups) {
            moss_store_i8_group(q_row, &vals[it * 4], g * 256 + lane, inv_scale);
        }
    }
}

__global__ void situ_from_i32_quant_i8_kernel(const int32_t* __restrict__ acc_up,
                                              const float* __restrict__ w_up_scale, int w_up_scale_len,
                                              int8_t* __restrict__ out_q, float* __restrict__ x_scale, int ffn_dim) {
    __shared__ float red_smem[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float xs_in = x_scale[row];
    const int32_t* acc_row = acc_up + static_cast<size_t>(row) * (static_cast<size_t>(ffn_dim) * 2);

    float local_amax = 0.0f;
    for (int c = tid; c < ffn_dim; c += blockDim.x) {
        float ws_h = (w_up_scale_len == 1) ? w_up_scale[0] : w_up_scale[c];
        float ws_g = (w_up_scale_len == 1) ? w_up_scale[0] : w_up_scale[c + ffn_dim];
        float v = moss_eval_situ(static_cast<float>(acc_row[c]) * xs_in * ws_h,
                                 static_cast<float>(acc_row[c + ffn_dim]) * xs_in * ws_g);
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) x_scale[row] = row_scale;

    int8_t* q_row = out_q + static_cast<size_t>(row) * ffn_dim;
    float inv_scale = 1.0f / row_scale;
    for (int c = tid; c < ffn_dim; c += blockDim.x) {
        float ws_h = (w_up_scale_len == 1) ? w_up_scale[0] : w_up_scale[c];
        float ws_g = (w_up_scale_len == 1) ? w_up_scale[0] : w_up_scale[c + ffn_dim];
        float v = moss_eval_situ(static_cast<float>(acc_row[c]) * xs_in * ws_h,
                                 static_cast<float>(acc_row[c + ffn_dim]) * xs_in * ws_g);
        q_row[c] = moss_f32_to_i8_rn(v * inv_scale);
    }
}

// Re-quantizes BF16 [M, K] with ConvRot-256 (for o_proj + residual_gate fused op).
__global__ void convrot256_quant_i8_simple_kernel(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ out_q,
                                                  float* __restrict__ out_scale, int K) {
    static constexpr int MAX_ITERS = 12;
    __shared__ float smem[4][256];
    __shared__ float red_smem[8];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int sb = tid >> 6;
    int lane = tid & 63;
    int n_groups = K >> 8;
    int n_iters = (n_groups + 3) >> 2;
    const __nv_bfloat16* x_row = src + static_cast<size_t>(row) * K;

    float vals[MAX_ITERS * 4];
    float local_amax = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        bool active = (g < n_groups);
        if (active) {
            int col_base = g * 256 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                smem[sb][lane + j * 64] = __bfloat162float(x_row[col_base + j * 64]);
            }
        }
        __syncthreads();
        moss_fwht256_regular_inplace(smem[sb], lane, active);
        if (active) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = smem[sb][lane + j * 64] * 0.0625f;
                vals[it * 4 + j] = v;
                local_amax = fmaxf(local_amax, fabsf(v));
            }
        }
        __syncthreads();
    }
    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) out_scale[row] = row_scale;
    int8_t* q_row = out_q + static_cast<size_t>(row) * K;
    float inv_scale = 1.0f / row_scale;
    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        if (g < n_groups) {
            moss_store_i8_group(q_row, &vals[it * 4], g * 256 + lane, inv_scale);
        }
    }
}

__global__ void quant_i8_simple_kernel(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ out_q,
                                       float* __restrict__ out_scale, int K) {
    __shared__ float red_smem[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* x_row = src + static_cast<size_t>(row) * K;
    float local_amax = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        local_amax = fmaxf(local_amax, fabsf(__bfloat162float(x_row[c])));
    }
    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) out_scale[row] = row_scale;
    int8_t* q_row = out_q + static_cast<size_t>(row) * K;
    float inv_scale = 1.0f / row_scale;
    for (int c = tid; c < K; c += blockDim.x) {
        q_row[c] = moss_f32_to_i8_rn(__bfloat162float(x_row[c]) * inv_scale);
    }
}

// Fused dual-scale INT32 -> BF16 + residual_gate:
// out[b, s, n] = res[b, s, n] + (acc[m, n] * x_scale[m] * w_scale[n]) * gate[b, n].
__global__ void int32_dual_scale_res_gate_vec_kernel(const int4* __restrict__ acc, const float* __restrict__ x_scale,
                                                     const float* __restrict__ w_scale, const uint2* __restrict__ res,
                                                     const uint2* __restrict__ gate, uint2* __restrict__ out,
                                                     size_t total_vec, int S, int N_vec, int w_scale_len) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int m = static_cast<int>(idx / N_vec);
    int nv = static_cast<int>(idx % N_vec);
    int b = m / S;

    float xs = x_scale[m];
    float ws0, ws1, ws2, ws3;
    if (w_scale_len == 1) {
        ws0 = ws1 = ws2 = ws3 = w_scale[0];
    } else {
        float4 ws = reinterpret_cast<const float4*>(w_scale)[nv];
        ws0 = ws.x;
        ws1 = ws.y;
        ws2 = ws.z;
        ws3 = ws.w;
    }

    int4 a = acc[idx];
    uint2 rv = res[idx];
    uint2 gv = gate[static_cast<size_t>(b) * N_vec + nv];
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    float2 rf0 = __bfloat1622float2(r2[0]);
    float2 rf1 = __bfloat1622float2(r2[1]);
    float2 gf0 = __bfloat1622float2(g2[0]);
    float2 gf1 = __bfloat1622float2(g2[1]);

    uint2 op_pack;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&op_pack);
    op[0] = __floats2bfloat162_rn(rf0.x + (static_cast<float>(a.x) * xs * ws0) * gf0.x,
                                  rf0.y + (static_cast<float>(a.y) * xs * ws1) * gf0.y);
    op[1] = __floats2bfloat162_rn(rf1.x + (static_cast<float>(a.z) * xs * ws2) * gf1.x,
                                  rf1.y + (static_cast<float>(a.w) * xs * ws3) * gf1.y);
    out[idx] = op_pack;
}

__global__ void int32_dual_scale_res_gate_scalar_kernel(const int32_t* __restrict__ acc,
                                                        const float* __restrict__ x_scale,
                                                        const float* __restrict__ w_scale,
                                                        const __nv_bfloat16* __restrict__ res,
                                                        const __nv_bfloat16* __restrict__ gate,
                                                        __nv_bfloat16* __restrict__ out, size_t total, int S, int N,
                                                        int w_scale_len) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = static_cast<int>(idx / N);
    int n = static_cast<int>(idx % N);
    int b = m / S;
    float ws = (w_scale_len == 1) ? w_scale[0] : w_scale[n];
    float y = static_cast<float>(acc[idx]) * x_scale[m] * ws;
    float rv = __bfloat162float(res[idx]);
    float gv = __bfloat162float(gate[static_cast<size_t>(b) * N + n]);
    out[idx] = __float2bfloat16(rv + y * gv);
}

int launch_res_gate_epilogue(const int32_t* y_i32, const float* x_scale_f32, const float* w_scale_ptr,
                             const void* res_bf16, const void* gate_bf16, void* out_bf16, int B, int S, int N,
                             int w_scale_len, cudaStream_t stream) {
    size_t total = static_cast<size_t>(B) * S * N;
    bool aligned = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(res_bf16) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(gate_bf16) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out_bf16) & 7) == 0) &&
                   (((reinterpret_cast<uintptr_t>(w_scale_ptr) & 15) == 0) || w_scale_len == 1);
    if (aligned) {
        size_t total_vec = total >> 2;
        int grid = static_cast<int>((total_vec + 255) / 256);
        int32_dual_scale_res_gate_vec_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int4*>(y_i32), x_scale_f32, w_scale_ptr, reinterpret_cast<const uint2*>(res_bf16),
            reinterpret_cast<const uint2*>(gate_bf16), reinterpret_cast<uint2*>(out_bf16), total_vec, S, N >> 2,
            w_scale_len);
    } else {
        int grid = static_cast<int>((total + 255) / 256);
        int32_dual_scale_res_gate_scalar_kernel<<<grid, 256, 0, stream>>>(
            y_i32, x_scale_f32, w_scale_ptr, reinterpret_cast<const __nv_bfloat16*>(res_bf16),
            reinterpret_cast<const __nv_bfloat16*>(gate_bf16), reinterpret_cast<__nv_bfloat16*>(out_bf16), total, S, N,
            w_scale_len);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -27;
}

bool valid_convrot_dim(int dim, int gs) {
    return gs == 0 || (gs == 256 && (dim & 255) == 0 && dim <= 12288);
}

void launch_adaln_quant(const void* x_bf16, const void* norm_w_bf16, const void* scale_bf16, const void* shift_bf16,
                        int8_t* x_q, float* x_scale, int M, int S, int D, int gs, float eps, cudaStream_t stream) {
    if (gs == 256) {
        adaln_convrot256_quant_i8_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<const __nv_bfloat16*>(scale_bf16), reinterpret_cast<const __nv_bfloat16*>(shift_bf16), x_q,
            x_scale, S, D, eps);
    } else {
        adaln_quant_i8_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<const __nv_bfloat16*>(scale_bf16), reinterpret_cast<const __nv_bfloat16*>(shift_bf16), x_q,
            x_scale, S, D, eps);
    }
}

} // namespace

extern "C" {

int anima_moss_adaln_int8_convrot_linear_bf16(const void* x_bf16, const void* norm_w_bf16, const void* scale_bf16,
                                              const void* shift_bf16, const void* w_i8, const void* w_scale_f32,
                                              void* y_bf16, int B, int S, int D, int N, int w_scale_len,
                                              int convrot_groupsize, float eps, void* stream_ptr) {
    int M = B * S;
    if (M <= 0 || D <= 0 || N <= 0) return 0;
    if ((D & 3) != 0 || (N & 3) != 0) return -1;
    if (w_scale_len != 1 && w_scale_len != N) return -2;
    if (!valid_convrot_dim(D, convrot_groupsize)) return -3;

    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init() || !st.ensure_x_q(static_cast<size_t>(M) * D) ||
        !st.ensure_x_scale(static_cast<size_t>(M) * sizeof(float)) ||
        !st.ensure_y_i32(static_cast<size_t>(M) * N)) {
        return -10;
    }
    launch_adaln_quant(x_bf16, norm_w_bf16, scale_bf16, shift_bf16, reinterpret_cast<int8_t*>(st.x_q),
                       reinterpret_cast<float*>(st.x_scale), M, S, D, convrot_groupsize, eps, stream);
    if (cudaGetLastError() != cudaSuccess) return -14;

    int rc = anima_bw_run_int8_rowwise_gemm_only(st, w_i8, M, N, D, stream);
    if (rc != 0) return rc;
    return anima_bw_launch_int32_dual_scale_epilogue(st.y_i32, reinterpret_cast<const float*>(st.x_scale),
                                                     reinterpret_cast<const float*>(w_scale_f32), y_bf16, M, N,
                                                     w_scale_len, stream);
}

int anima_moss_int8_convrot_linear_res_gate_bf16(const void* x_in_bf16, const void* res_bf16, const void* gate_bf16,
                                                 const void* w_i8, const void* w_scale_f32, void* out_bf16, int B,
                                                 int S, int K, int N, int w_scale_len, int convrot_groupsize,
                                                 void* stream_ptr) {
    int M = B * S;
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    if ((K & 3) != 0 || (N & 3) != 0) return -1;
    if (w_scale_len != 1 && w_scale_len != N) return -2;
    if (!valid_convrot_dim(K, convrot_groupsize)) return -3;

    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init() || !st.ensure_x_q(static_cast<size_t>(M) * K) ||
        !st.ensure_x_scale(static_cast<size_t>(M) * sizeof(float)) ||
        !st.ensure_y_i32(static_cast<size_t>(M) * N)) {
        return -10;
    }
    if (convrot_groupsize == 256) {
        convrot256_quant_i8_simple_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in_bf16), reinterpret_cast<int8_t*>(st.x_q),
            reinterpret_cast<float*>(st.x_scale), K);
    } else {
        quant_i8_simple_kernel<<<M, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
                                                      reinterpret_cast<int8_t*>(st.x_q),
                                                      reinterpret_cast<float*>(st.x_scale), K);
    }
    if (cudaGetLastError() != cudaSuccess) return -14;

    int rc = anima_bw_run_int8_rowwise_gemm_only(st, w_i8, M, N, K, stream);
    if (rc != 0) return rc;
    return launch_res_gate_epilogue(st.y_i32, reinterpret_cast<const float*>(st.x_scale),
                                    reinterpret_cast<const float*>(w_scale_f32), res_bf16, gate_bf16, out_bf16, B, S, N,
                                    w_scale_len, stream);
}

int anima_moss_ffn_int8_res_gate_bf16(const void* x_bf16, const void* norm_w_bf16, const void* scale_bf16,
                                      const void* shift_bf16, const void* gate_bf16, const void* w_up_i8,
                                      const void* w_up_scale_f32, int w_up_scale_len, int up_convrot_groupsize,
                                      const void* w_down_i8, const void* w_down_scale_f32, int w_down_scale_len,
                                      int down_convrot_groupsize, void* out_bf16, int B, int S, int D, int ffn_dim,
                                      float eps, void* stream_ptr) {
    int M = B * S;
    if (M <= 0 || D <= 0 || ffn_dim <= 0) return 0;
    int two_ffn = 2 * ffn_dim;
    if ((D & 3) != 0 || (ffn_dim & 3) != 0) return -1;
    if ((w_up_scale_len != 1 && w_up_scale_len != two_ffn) || (w_down_scale_len != 1 && w_down_scale_len != D)) {
        return -2;
    }
    if (!valid_convrot_dim(D, up_convrot_groupsize) || !valid_convrot_dim(ffn_dim, down_convrot_groupsize)) {
        return -3;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    size_t max_xq = std::max(static_cast<size_t>(M) * D, static_cast<size_t>(M) * ffn_dim);
    if (!st.ensure_init() || !st.ensure_x_q(max_xq) || !st.ensure_x_scale(static_cast<size_t>(M) * sizeof(float)) ||
        !st.ensure_y_i32(static_cast<size_t>(M) * two_ffn)) {
        return -10;
    }

    int8_t* x_q = reinterpret_cast<int8_t*>(st.x_q);
    float* x_scale = reinterpret_cast<float*>(st.x_scale);
    launch_adaln_quant(x_bf16, norm_w_bf16, scale_bf16, shift_bf16, x_q, x_scale, M, S, D, up_convrot_groupsize, eps,
                       stream);
    if (cudaGetLastError() != cudaSuccess) return -14;

    int rc = anima_bw_run_int8_rowwise_gemm_only(st, w_up_i8, M, two_ffn, D, stream);
    if (rc != 0) return rc;

    const float* w_up_s = reinterpret_cast<const float*>(w_up_scale_f32);
    if (down_convrot_groupsize == 256) {
        convrot256_situ_from_i32_quant_i8_kernel<<<M, 256, 0, stream>>>(st.y_i32, w_up_s, w_up_scale_len, x_q, x_scale,
                                                                        ffn_dim);
    } else {
        situ_from_i32_quant_i8_kernel<<<M, 256, 0, stream>>>(st.y_i32, w_up_s, w_up_scale_len, x_q, x_scale, ffn_dim);
    }
    if (cudaGetLastError() != cudaSuccess) return -15;

    rc = anima_bw_run_int8_rowwise_gemm_only(st, w_down_i8, M, D, ffn_dim, stream);
    if (rc != 0) return rc;

    return launch_res_gate_epilogue(st.y_i32, x_scale, reinterpret_cast<const float*>(w_down_scale_f32), x_bf16,
                                    gate_bf16, out_bf16, B, S, D, w_down_scale_len, stream);
}

} // extern "C"
