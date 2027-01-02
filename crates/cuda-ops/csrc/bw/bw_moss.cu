#include "bw_moss.cuh"

namespace {

// 1. Fused Modulated RMSNorm: rms_norm(x, weight, eps) * (1 + scale) + shift
// `scale` and `shift` may be nullptr for plain RMSNorm.
__global__ void fused_modulated_rmsnorm_vec_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ weight,
                                                        const __nv_bfloat16* __restrict__ scale,
                                                        const __nv_bfloat16* __restrict__ shift,
                                                        __nv_bfloat16* __restrict__ out, int S, int D, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int b = row / S;
    int n_vec = D >> 3;

    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * D);
    const uint4* wv = reinterpret_cast<const uint4*>(weight);
    uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * D);

    float sum_sq = 0.0f;
    for (int v = threadIdx.x; v < n_vec; v += blockDim.x) {
        uint4 pack = xv[v];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    sum_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    const uint4* scv =
        (scale != nullptr) ? reinterpret_cast<const uint4*>(scale + static_cast<size_t>(b) * D) : nullptr;
    const uint4* shv =
        (shift != nullptr) ? reinterpret_cast<const uint4*>(shift + static_cast<size_t>(b) * D) : nullptr;

    for (int v = threadIdx.x; v < n_vec; v += blockDim.x) {
        uint4 xp = xv[v];
        uint4 wp = wv[v];
        uint4 op;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);
        if (scv != nullptr) {
            uint4 scp = scv[v];
            const __nv_bfloat162* sc2 = reinterpret_cast<const __nv_bfloat162*>(&scp);
            if (shv != nullptr) {
                uint4 shp = shv[v];
                const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&shp);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf = __bfloat1622float2(x2[i]);
                    float2 wf = __bfloat1622float2(w2[i]);
                    float2 scf = __bfloat1622float2(sc2[i]);
                    float2 shf = __bfloat1622float2(sh2[i]);
                    float y0 = (xf.x * inv_rms * wf.x) * (1.0f + scf.x) + shf.x;
                    float y1 = (xf.y * inv_rms * wf.y) * (1.0f + scf.y) + shf.y;
                    o2[i] = __floats2bfloat162_rn(y0, y1);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf = __bfloat1622float2(x2[i]);
                    float2 wf = __bfloat1622float2(w2[i]);
                    float2 scf = __bfloat1622float2(sc2[i]);
                    float y0 = (xf.x * inv_rms * wf.x) * (1.0f + scf.x);
                    float y1 = (xf.y * inv_rms * wf.y) * (1.0f + scf.y);
                    o2[i] = __floats2bfloat162_rn(y0, y1);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(x2[i]);
                float2 wf = __bfloat1622float2(w2[i]);
                o2[i] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
            }
        }
        ov[v] = op;
    }
}

__global__ void fused_modulated_rmsnorm_scalar_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                           const __nv_bfloat16* __restrict__ weight,
                                                           const __nv_bfloat16* __restrict__ scale,
                                                           const __nv_bfloat16* __restrict__ shift,
                                                           __nv_bfloat16* __restrict__ out, int S, int D, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int b = row / S;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * D;
    const __nv_bfloat16* scr = (scale != nullptr) ? (scale + static_cast<size_t>(b) * D) : nullptr;
    const __nv_bfloat16* shr = (shift != nullptr) ? (shift + static_cast<size_t>(b) * D) : nullptr;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float f = __bfloat162float(xr[c]);
        sum_sq += f * f;
    }
    sum_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = __bfloat162float(xr[c]) * inv_rms * __bfloat162float(weight[c]);
        if (scr != nullptr) {
            float sh = (shr != nullptr) ? __bfloat162float(shr[c]) : 0.0f;
            v = v * (1.0f + __bfloat162float(scr[c])) + sh;
        }
        orow[c] = __float2bfloat16(v);
    }
}

// 2. Fused RMSNorm + split-half RoPE in BSHD layout (cos/sin are F32 [S, D/2]).
// Fast path for D == 128: 4 warps/block, 1 warp per (b, s, h).
__global__ void fused_rmsnorm_rope_split_half_d128_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                               const __nv_bfloat16* __restrict__ weight,
                                                               const float* __restrict__ cos_ptr,
                                                               const float* __restrict__ sin_ptr,
                                                               __nv_bfloat16* __restrict__ out, int total_heads, int S,
                                                               int H, int x_row_stride, int x_col_offset, float eps) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp_id;
    if (idx >= total_heads) return;

    int h = idx % H;
    int bs = idx / H;
    int s = bs % S;

    const __nv_bfloat16* xr = x + static_cast<size_t>(bs) * x_row_stride + x_col_offset + h * 128;
    __nv_bfloat16* orow = out + static_cast<size_t>(idx) * 128;
    const float* cr = cos_ptr + static_cast<size_t>(s) * 64;
    const float* sr = sin_ptr + static_cast<size_t>(s) * 64;

    float a0 = __bfloat162float(xr[lane]);
    float a1 = __bfloat162float(xr[lane + 32]);
    float b0 = __bfloat162float(xr[lane + 64]);
    float b1 = __bfloat162float(xr[lane + 96]);

    float sum_sq = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    a0 = a0 * inv_rms * __bfloat162float(weight[lane]);
    a1 = a1 * inv_rms * __bfloat162float(weight[lane + 32]);
    b0 = b0 * inv_rms * __bfloat162float(weight[lane + 64]);
    b1 = b1 * inv_rms * __bfloat162float(weight[lane + 96]);

    float c0 = cr[lane];
    float s0 = sr[lane];
    float c1 = cr[lane + 32];
    float s1 = sr[lane + 32];

    orow[lane] = __float2bfloat16(a0 * c0 - b0 * s0);
    orow[lane + 64] = __float2bfloat16(a0 * s0 + b0 * c0);
    orow[lane + 32] = __float2bfloat16(a1 * c1 - b1 * s1);
    orow[lane + 96] = __float2bfloat16(a1 * s1 + b1 * c1);
}

__global__ void fused_rmsnorm_rope_split_half_gen_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight, const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr, __nv_bfloat16* __restrict__ out, int total_heads, int S, int H, int D,
    int x_row_stride, int x_col_offset, float eps) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp_id;
    if (idx >= total_heads) return;

    int h = idx % H;
    int bs = idx / H;
    int s = bs % S;
    int half = D >> 1;

    const __nv_bfloat16* xr = x + static_cast<size_t>(bs) * x_row_stride + x_col_offset + h * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(idx) * D;
    const float* cr = cos_ptr + static_cast<size_t>(s) * half;
    const float* sr = sin_ptr + static_cast<size_t>(s) * half;

    float sum_sq = 0.0f;
    for (int j = lane; j < half; j += 32) {
        float a = __bfloat162float(xr[j]);
        float b = __bfloat162float(xr[j + half]);
        sum_sq += a * a + b * b;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    for (int j = lane; j < half; j += 32) {
        float a = __bfloat162float(xr[j]) * inv_rms * __bfloat162float(weight[j]);
        float b = __bfloat162float(xr[j + half]) * inv_rms * __bfloat162float(weight[j + half]);
        float c = cr[j];
        float sv = sr[j];
        orow[j] = __float2bfloat16(a * c - b * sv);
        orow[j + half] = __float2bfloat16(a * sv + b * c);
    }
}

// 3. Fused SiTU on packed [rows, 2 * ffn_dim] -> [rows, ffn_dim].
__global__ void fused_situ_bf16_kernel(const __nv_bfloat16* __restrict__ up_gate, __nv_bfloat16* __restrict__ out,
                                       size_t total, int ffn_dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t row = idx / ffn_dim;
    size_t col = idx % ffn_dim;
    const __nv_bfloat16* base = up_gate + row * static_cast<size_t>(ffn_dim) * 2;
    float h = __bfloat162float(base[col]);
    float g = __bfloat162float(base[col + ffn_dim]);
    out[idx] = __float2bfloat16(moss_eval_situ(h, g));
}

// 4. Fused MOSS residual gate: out[b, s, d] = x[b, s, d] + y[b, s, d] * gate[b, d].
__global__ void moss_residual_gate_vec_bf16_kernel(const uint4* __restrict__ x, const uint4* __restrict__ y,
                                                   const uint4* __restrict__ gate, uint4* __restrict__ out,
                                                   size_t total_vec, int S, int D_vec) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    size_t row = idx / D_vec;
    int c = static_cast<int>(idx % D_vec);
    int b = static_cast<int>(row / S);

    uint4 xv = x[idx];
    uint4 yv = y[idx];
    uint4 gv = gate[static_cast<size_t>(b) * D_vec + c];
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

__global__ void moss_residual_gate_scalar_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ y,
                                                      const __nv_bfloat16* __restrict__ gate,
                                                      __nv_bfloat16* __restrict__ out, size_t total, int S, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t row = idx / D;
    int c = static_cast<int>(idx % D);
    int b = static_cast<int>(row / S);
    float xv = __bfloat162float(x[idx]);
    float yv = __bfloat162float(y[idx]);
    float gv = __bfloat162float(gate[static_cast<size_t>(b) * D + c]);
    out[idx] = __float2bfloat16(xv + yv * gv);
}

// 5. Fused (optional SiTU) + Regular Radix-4 FWHT-256 + per-row INT8 quantization.
// Grid: M blocks of 256 threads. Supports K <= 12288 and K % 256 == 0.
template <bool FuseSitu>
__device__ __forceinline__ void load_convrot_group(const __nv_bfloat16* __restrict__ x_row, float* smem_row,
                                                   int col_base, int lane, int K) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col_base + j * 64;
        float v = FuseSitu ? moss_eval_situ(__bfloat162float(x_row[c]), __bfloat162float(x_row[c + K]))
                           : __bfloat162float(x_row[c]);
        smem_row[lane + j * 64] = v;
    }
}

template <bool FuseSitu>
__global__ void convrot256_quant_i8_rowwise_kernel(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ out_q,
                                                   float* __restrict__ out_scale, int K) {
    static constexpr int MAX_ITERS = 12; // 12 * 4 * 256 = 12288
    __shared__ float smem[4][256];
    __shared__ float red_smem[8];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int sb = tid >> 6;   // 0..3
    int lane = tid & 63; // 0..63
    int n_groups = K >> 8;
    int n_iters = (n_groups + 3) >> 2;
    size_t row_stride = FuseSitu ? (static_cast<size_t>(K) * 2) : static_cast<size_t>(K);
    const __nv_bfloat16* x_row = src + static_cast<size_t>(row) * row_stride;

    float vals[MAX_ITERS * 4];
    float local_amax = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        int g = it * 4 + sb;
        bool active = (g < n_groups);
        if (active) {
            load_convrot_group<FuseSitu>(x_row, smem[sb], g * 256 + lane, lane, K);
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

// 6. Per-row INT8 quantization without rotation (optional fused SiTU).
template <bool FuseSitu>
__global__ void quant_i8_rowwise_kernel(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ out_q,
                                        float* __restrict__ out_scale, int K) {
    __shared__ float red_smem[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* x_row = FuseSitu ? (src + static_cast<size_t>(row) * (static_cast<size_t>(K) * 2))
                                          : (src + static_cast<size_t>(row) * K);

    float local_amax = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        float v;
        if constexpr (FuseSitu) {
            v = moss_eval_situ(__bfloat162float(x_row[c]), __bfloat162float(x_row[c + K]));
        } else {
            v = __bfloat162float(x_row[c]);
        }
        local_amax = fmaxf(local_amax, fabsf(v));
    }
    float row_amax = block_reduce_max_256(local_amax, red_smem);
    float row_scale = fmaxf(row_amax * (1.0f / 127.0f), 1e-12f);
    float inv_scale = 1.0f / row_scale;
    if (tid == 0) {
        out_scale[row] = row_scale;
    }

    int8_t* q_row = out_q + static_cast<size_t>(row) * K;
    for (int c = tid; c < K; c += blockDim.x) {
        float v;
        if constexpr (FuseSitu) {
            v = moss_eval_situ(__bfloat162float(x_row[c]), __bfloat162float(x_row[c + K]));
        } else {
            v = __bfloat162float(x_row[c]);
        }
        q_row[c] = moss_f32_to_i8_rn(v * inv_scale);
    }
}

// 7. Dual-scale INT32 -> BF16 epilogue kernel: y[m, n] = acc[m, n] * x_scale[m] * w_scale[n].
__global__ void int32_dual_scale_to_bf16_vec_kernel(const int4* __restrict__ acc, const float* __restrict__ x_scale,
                                                    const float* __restrict__ w_scale, uint2* __restrict__ y,
                                                    size_t total_vec, int N_vec, int w_scale_len) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int m = static_cast<int>(idx / N_vec);
    int nv = static_cast<int>(idx % N_vec);
    int n = nv << 2;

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
    uint2 out_pack;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_pack);
    op[0] = __floats2bfloat162_rn(static_cast<float>(a.x) * xs * ws0, static_cast<float>(a.y) * xs * ws1);
    op[1] = __floats2bfloat162_rn(static_cast<float>(a.z) * xs * ws2, static_cast<float>(a.w) * xs * ws3);
    (void)n;
    y[idx] = out_pack;
}

__global__ void int32_dual_scale_to_bf16_scalar_kernel(const int32_t* __restrict__ acc,
                                                       const float* __restrict__ x_scale,
                                                       const float* __restrict__ w_scale, __nv_bfloat16* __restrict__ y,
                                                       size_t total, int N, int w_scale_len) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = static_cast<int>(idx / N);
    int n = static_cast<int>(idx % N);
    float ws = (w_scale_len == 1) ? w_scale[0] : w_scale[n];
    y[idx] = __float2bfloat16(static_cast<float>(acc[idx]) * x_scale[m] * ws);
}

void destroy_cached_plan(DeviceState::CachedPlan& plan) {
    if (plan.a_desc) cublasLtMatrixLayoutDestroy(plan.a_desc);
    if (plan.b_desc) cublasLtMatrixLayoutDestroy(plan.b_desc);
    if (plan.c_desc) cublasLtMatrixLayoutDestroy(plan.c_desc);
    if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
    plan = DeviceState::CachedPlan{};
}

void autotune_int8_algo(DeviceState& st, DeviceState::CachedPlan& plan,
                        const cublasLtMatmulHeuristicResult_t* heuristics, int returned, const void* w_i8,
                        cudaStream_t stream) {
    plan.algo = heuristics[0].algo;
    if (returned <= 1) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return;
    }
    int32_t alpha = 1;
    int32_t beta = 0;
    float best_ms = 1e30f;
    for (int i = 0; i < returned; ++i) {
        cublasStatus_t ws = cublasLtMatmul(st.handle, plan.op_desc, &alpha, w_i8, plan.a_desc, st.x_q, plan.b_desc,
                                           &beta, st.y_i32, plan.c_desc, st.y_i32, plan.c_desc, &heuristics[i].algo,
                                           st.workspace, WORKSPACE_BYTES, stream);
        if (ws != CUBLAS_STATUS_SUCCESS) continue;
        cudaEventRecord(ev_start, stream);
        cublasStatus_t r1 = cublasLtMatmul(st.handle, plan.op_desc, &alpha, w_i8, plan.a_desc, st.x_q, plan.b_desc,
                                           &beta, st.y_i32, plan.c_desc, st.y_i32, plan.c_desc, &heuristics[i].algo,
                                           st.workspace, WORKSPACE_BYTES, stream);
        cublasStatus_t r2 = (r1 == CUBLAS_STATUS_SUCCESS)
                                ? cublasLtMatmul(st.handle, plan.op_desc, &alpha, w_i8, plan.a_desc, st.x_q,
                                                 plan.b_desc, &beta, st.y_i32, plan.c_desc, st.y_i32, plan.c_desc,
                                                 &heuristics[i].algo, st.workspace, WORKSPACE_BYTES, stream)
                                : r1;
        cudaEventRecord(ev_stop, stream);
        if (r2 != CUBLAS_STATUS_SUCCESS || cudaEventSynchronize(ev_stop) != cudaSuccess) continue;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess && ms < best_ms) {
            best_ms = ms;
            plan.algo = heuristics[i].algo;
        }
    }
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
}

int create_int8_rowwise_plan(DeviceState& st, int M, int N, int K, const void* w_i8, cudaStream_t stream,
                             DeviceState::CachedPlan& plan) {
    if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS) {
        return -20;
    }
    cublasOperation_t op_a = CUBLAS_OP_T;
    cublasOperation_t op_b = CUBLAS_OP_N;
    cublasStatus_t sa = cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    cublasStatus_t sb = cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    if (sa != CUBLAS_STATUS_SUCCESS || sb != CUBLAS_STATUS_SUCCESS) {
        destroy_cached_plan(plan);
        return -21;
    }
    if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8I, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8I, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_32I, N, M, N) != CUBLAS_STATUS_SUCCESS) {
        destroy_cached_plan(plan);
        return -22;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        destroy_cached_plan(plan);
        return -23;
    }
    size_t ws_bytes = WORKSPACE_BYTES;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heuristics[16];
    int returned = 0;
    cublasStatus_t hstat = cublasLtMatmulAlgoGetHeuristic(st.handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                                          plan.c_desc, plan.c_desc, pref, 16, heuristics, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hstat != CUBLAS_STATUS_SUCCESS || returned == 0) {
        destroy_cached_plan(plan);
        return -24;
    }
    autotune_int8_algo(st, plan, heuristics, returned, w_i8, stream);
    return 0;
}

int run_int8_rowwise_gemm_and_epilogue(DeviceState& st, const void* w_i8, const void* w_scale_f32, void* y_bf16, int M,
                                       int N, int K, int w_scale_len, cudaStream_t stream) {
    int rc = anima_bw_run_int8_rowwise_gemm_only(st, w_i8, M, N, K, stream);
    if (rc != 0) return rc;
    return anima_bw_launch_int32_dual_scale_epilogue(st.y_i32, reinterpret_cast<const float*>(st.x_scale),
                                                     reinterpret_cast<const float*>(w_scale_f32), y_bf16, M, N,
                                                     w_scale_len, stream);
}

template <bool FuseSitu>
int int8_convrot_linear_impl(const void* x_bf16, const void* w_i8, const void* w_scale_f32, void* y_bf16, int M, int N,
                             int K, int w_scale_len, int convrot_groupsize, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 3) != 0 || (N & 3) != 0) return -1;
    if (w_scale_len != 1 && w_scale_len != N) return -2;
    if (convrot_groupsize != 0 && (convrot_groupsize != 256 || (K & 255) != 0 || K > 12288)) {
        return -3;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -10;
    if (!st.ensure_x_q(static_cast<size_t>(M) * K)) return -11;
    if (!st.ensure_x_scale(static_cast<size_t>(M) * sizeof(float))) return -12;
    if (!st.ensure_y_i32(static_cast<size_t>(M) * N)) return -13;

    int8_t* x_q = reinterpret_cast<int8_t*>(st.x_q);
    float* x_scale = reinterpret_cast<float*>(st.x_scale);
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16);

    if (convrot_groupsize == 256) {
        convrot256_quant_i8_rowwise_kernel<FuseSitu><<<M, 256, 0, stream>>>(x_ptr, x_q, x_scale, K);
    } else {
        quant_i8_rowwise_kernel<FuseSitu><<<M, 256, 0, stream>>>(x_ptr, x_q, x_scale, K);
    }
    if (cudaGetLastError() != cudaSuccess) return -14;

    return run_int8_rowwise_gemm_and_epilogue(st, w_i8, w_scale_f32, y_bf16, M, N, K, w_scale_len, stream);
}

} // namespace

int anima_bw_run_int8_rowwise_gemm_only(DeviceState& st, const void* w_i8, int M, int N, int K, cudaStream_t stream) {
    DeviceState::PlanKey key(99, M, N, K, 0, 0);
    auto it = st.plan_cache.find(key);
    if (it == st.plan_cache.end()) {
        DeviceState::CachedPlan plan{};
        int rc = create_int8_rowwise_plan(st, M, N, K, w_i8, stream, plan);
        if (rc != 0) return rc;
        it = st.plan_cache.emplace(key, plan).first;
    }
    const DeviceState::CachedPlan& plan = it->second;
    int32_t alpha = 1;
    int32_t beta = 0;
    cublasStatus_t st_mm =
        cublasLtMatmul(st.handle, plan.op_desc, &alpha, w_i8, plan.a_desc, st.x_q, plan.b_desc, &beta, st.y_i32,
                       plan.c_desc, st.y_i32, plan.c_desc, &plan.algo, st.workspace, WORKSPACE_BYTES, stream);
    return (st_mm == CUBLAS_STATUS_SUCCESS) ? 0 : -25;
}

int anima_bw_launch_int32_dual_scale_epilogue(const int32_t* y_i32, const float* x_scale_f32, const float* w_scale_ptr,
                                              void* y_bf16, int M, int N, int w_scale_len, cudaStream_t stream) {
    size_t total = static_cast<size_t>(M) * N;
    bool aligned = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(y_bf16) & 7) == 0) &&
                   (((reinterpret_cast<uintptr_t>(w_scale_ptr) & 15) == 0) || w_scale_len == 1);
    if (aligned) {
        size_t total_vec = total >> 2;
        int grid = static_cast<int>((total_vec + 255) / 256);
        int32_dual_scale_to_bf16_vec_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<const int4*>(y_i32), x_scale_f32,
                                                                      w_scale_ptr, reinterpret_cast<uint2*>(y_bf16),
                                                                      total_vec, N >> 2, w_scale_len);
    } else {
        int grid = static_cast<int>((total + 255) / 256);
        int32_dual_scale_to_bf16_scalar_kernel<<<grid, 256, 0, stream>>>(
            y_i32, x_scale_f32, w_scale_ptr, reinterpret_cast<__nv_bfloat16*>(y_bf16), total, N, w_scale_len);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -26;
}

extern "C" {

int anima_fused_modulated_rmsnorm_bf16(const void* x_ptr, const void* weight_ptr, const void* scale_ptr,
                                       const void* shift_ptr, void* out_ptr, int B, int S, int D, float eps,
                                       void* stream_ptr) {
    if (B <= 0 || S <= 0 || D <= 0) return 0;
    if (scale_ptr == nullptr && shift_ptr != nullptr) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int rows = B * S;
    bool vec = ((D & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(weight_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
               (scale_ptr == nullptr || (reinterpret_cast<uintptr_t>(scale_ptr) & 15) == 0) &&
               (shift_ptr == nullptr || (reinterpret_cast<uintptr_t>(shift_ptr) & 15) == 0);
    if (vec) {
        fused_modulated_rmsnorm_vec_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<const __nv_bfloat16*>(scale_ptr), reinterpret_cast<const __nv_bfloat16*>(shift_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), S, D, eps);
    } else {
        fused_modulated_rmsnorm_scalar_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<const __nv_bfloat16*>(scale_ptr), reinterpret_cast<const __nv_bfloat16*>(shift_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), S, D, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int anima_fused_rmsnorm_rope_split_half_bshd_bf16(const void* x_ptr, const void* weight_ptr, const void* cos_ptr,
                                                  const void* sin_ptr, void* out_ptr, int B, int S, int H, int D,
                                                  int x_row_stride, int x_col_offset, float eps, void* stream_ptr) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0) return 0;
    if ((D & 1) != 0) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int total_heads = B * S * H;
    int grid = (total_heads + 3) / 4;
    if (D == 128) {
        fused_rmsnorm_rope_split_half_d128_bf16_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<const float*>(cos_ptr), reinterpret_cast<const float*>(sin_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), total_heads, S, H, x_row_stride, x_col_offset, eps);
    } else {
        fused_rmsnorm_rope_split_half_gen_bf16_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<const float*>(cos_ptr), reinterpret_cast<const float*>(sin_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), total_heads, S, H, D, x_row_stride, x_col_offset, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int anima_fused_situ_bf16(const void* up_gate_ptr, void* out_ptr, int rows, int ffn_dim, void* stream_ptr) {
    if (rows <= 0 || ffn_dim <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    size_t total = static_cast<size_t>(rows) * ffn_dim;
    int grid = static_cast<int>((total + 255) / 256);
    fused_situ_bf16_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(up_gate_ptr),
                                                     reinterpret_cast<__nv_bfloat16*>(out_ptr), total, ffn_dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int anima_moss_residual_gate_bf16(const void* x_ptr, const void* y_ptr, const void* gate_ptr, void* out_ptr, int B,
                                  int S, int D, void* stream_ptr) {
    if (B <= 0 || S <= 0 || D <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    size_t total = static_cast<size_t>(B) * S * D;
    bool vec = ((D & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(y_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(gate_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);
    if (vec) {
        size_t total_vec = total >> 3;
        int grid = static_cast<int>((total_vec + 255) / 256);
        moss_residual_gate_vec_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_ptr), reinterpret_cast<const uint4*>(y_ptr),
            reinterpret_cast<const uint4*>(gate_ptr), reinterpret_cast<uint4*>(out_ptr), total_vec, S, D >> 3);
    } else {
        int grid = static_cast<int>((total + 255) / 256);
        moss_residual_gate_scalar_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(y_ptr),
            reinterpret_cast<const __nv_bfloat16*>(gate_ptr), reinterpret_cast<__nv_bfloat16*>(out_ptr), total, S, D);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int anima_int8_convrot_linear_bf16(const void* x_bf16, const void* w_i8, const void* w_scale_f32, void* y_bf16, int M,
                                   int N, int K, int w_scale_len, int convrot_groupsize, void* stream_ptr) {
    return int8_convrot_linear_impl<false>(x_bf16, w_i8, w_scale_f32, y_bf16, M, N, K, w_scale_len, convrot_groupsize,
                                           stream_ptr);
}

int anima_situ_int8_convrot_linear_bf16(const void* up_gate_bf16, const void* w_i8, const void* w_scale_f32,
                                        void* y_bf16, int M, int N, int K, int w_scale_len, int convrot_groupsize,
                                        void* stream_ptr) {
    return int8_convrot_linear_impl<true>(up_gate_bf16, w_i8, w_scale_f32, y_bf16, M, N, K, w_scale_len,
                                          convrot_groupsize, stream_ptr);
}

} // extern "C"
