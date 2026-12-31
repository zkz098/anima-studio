#include "bw_common.cuh"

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

extern "C" {

int anima_gelu_nvfp4_linear_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                                 void* y_bf16, int M, int N, int K, void* stream_ptr) {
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
        gelu_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), d_pair, st.x_q, st.x_scale, w_scale_2, st.alpha_buf,
            DELAYED_HEADROOM, 1, d_pair + 1, M, M_pad, K, scale_cols, scale_cols_pad, n_cb);
        cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
        size_t n_elems = static_cast<size_t>(M) * K;
        int amax_blocks = static_cast<int>(std::min(static_cast<size_t>(256), ((n_elems >> 3) + 255) / 256));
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

} // extern "C"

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
    int blocks = static_cast<int>(std::min(static_cast<size_t>(4096), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    rescale_fp8_e4m3_u8_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const uint8_t*>(in_u8),
                                                               reinterpret_cast<uint8_t*>(out_u8), ratio, n);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// FBCache helpers: relative L1 diff reduction & static-buffer add/sub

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
    DeviceState& st = anima_bw_get_state();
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
