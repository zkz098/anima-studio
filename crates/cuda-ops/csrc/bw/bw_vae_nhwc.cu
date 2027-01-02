#include "bw_common.cuh"

namespace {

static constexpr size_t VAE_IM2COL_MAX_BYTES = 64ULL * 1024 * 1024;
static constexpr int VAE_PLAN_TAG_BF16 = 201;

__device__ __forceinline__ float vae_nhwc_silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ double gn_block_reduce_sum_256(double val, double* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? smem[lane] : 0.0;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffff, val, offset);
        }
    }
    return val;
}

__global__ void im2col_3x3_pad1_nhwc_bf16_vec_kernel(const uint4* __restrict__ x, uint4* __restrict__ col, int H, int W,
                                                     int C8, int r0, int chunk_rows) {
    size_t row_k8 = static_cast<size_t>(9) * C8;
    size_t total = static_cast<size_t>(chunk_rows) * W * row_k8;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    size_t m = idx / row_k8;
    size_t rem = idx - m * row_k8;
    int c8 = static_cast<int>(rem % C8);
    int k_idx = static_cast<int>(rem / C8);
    int dy = k_idx / 3;
    int dx = k_idx - dy * 3;
    int y_out = r0 + static_cast<int>(m / W);
    int x_out = static_cast<int>(m % W);
    int y_in = y_out + dy - 1;
    int x_in = x_out + dx - 1;

    uint4 val = make_uint4(0, 0, 0, 0);
    if (y_in >= 0 && y_in < H && x_in >= 0 && x_in < W) {
        val = x[(static_cast<size_t>(y_in) * W + x_in) * C8 + c8];
    }
    col[idx] = val;
}

__global__ void im2col_3x3_pad1_nhwc_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ x,
                                                        __nv_bfloat16* __restrict__ col, int H, int W, int C, int r0,
                                                        int chunk_rows) {
    size_t row_k = static_cast<size_t>(9) * C;
    size_t total = static_cast<size_t>(chunk_rows) * W * row_k;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    size_t m = idx / row_k;
    size_t rem = idx - m * row_k;
    int c = static_cast<int>(rem % C);
    int k_idx = static_cast<int>(rem / C);
    int dy = k_idx / 3;
    int dx = k_idx - dy * 3;
    int y_out = r0 + static_cast<int>(m / W);
    int x_out = static_cast<int>(m % W);
    int y_in = y_out + dy - 1;
    int x_in = x_out + dx - 1;

    __nv_bfloat16 val = __float2bfloat16(0.0f);
    if (y_in >= 0 && y_in < H && x_in >= 0 && x_in < W) {
        val = x[(static_cast<size_t>(y_in) * W + x_in) * C + c];
    }
    col[idx] = val;
}

__global__ void direct_conv_nhwc_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ w_nhwc,
                                             const __nv_bfloat16* __restrict__ bias,
                                             const __nv_bfloat16* __restrict__ skip, __nv_bfloat16* __restrict__ out,
                                             int B, int H, int W, int C_in, int C_out, int kh, int pad) {
    size_t hw = static_cast<size_t>(H) * W;
    size_t total = static_cast<size_t>(B) * hw * C_out;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int co = static_cast<int>(idx % C_out);
    size_t p = idx / C_out;
    int xo = static_cast<int>(p % W);
    size_t tmp = p / W;
    int yo = static_cast<int>(tmp % H);
    int b = static_cast<int>(tmp / H);

    size_t w_base = static_cast<size_t>(co) * kh * kh * C_in;
    float acc = bias ? __bfloat162float(bias[co]) : 0.0f;
    for (int dy = 0; dy < kh; ++dy) {
        int yi = yo + dy - pad;
        if (yi < 0 || yi >= H) continue;
        for (int dx = 0; dx < kh; ++dx) {
            int xi = xo + dx - pad;
            if (xi < 0 || xi >= W) continue;
            const __nv_bfloat16* xp = x + ((static_cast<size_t>(b) * H + yi) * W + xi) * C_in;
            const __nv_bfloat16* wp = w_nhwc + w_base + static_cast<size_t>(dy * kh + dx) * C_in;
            for (int ci = 0; ci < C_in; ++ci) {
                acc = fmaf(__bfloat162float(xp[ci]), __bfloat162float(wp[ci]), acc);
            }
        }
    }
    if (skip) acc += __bfloat162float(skip[idx]);
    out[idx] = __float2bfloat16(acc);
}

__global__ void vae_add_bias_skip_nhwc_vec_kernel(__nv_bfloat16* __restrict__ out,
                                                  const __nv_bfloat16* __restrict__ bias,
                                                  const __nv_bfloat16* __restrict__ skip, size_t total8, int C8) {
    size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx8 >= total8) return;
    int c8 = static_cast<int>(idx8 % C8);

    uint4 vo = reinterpret_cast<uint4*>(out)[idx8];
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vo);
    if (bias) {
        uint4 vb = reinterpret_cast<const uint4*>(bias)[c8];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 of = __bfloat1622float2(o2[k]);
            float2 bf = __bfloat1622float2(b2[k]);
            o2[k] = __floats2bfloat162_rn(of.x + bf.x, of.y + bf.y);
        }
    }
    if (skip) {
        uint4 vs = reinterpret_cast<const uint4*>(skip)[idx8];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&vs);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 of = __bfloat1622float2(o2[k]);
            float2 sf = __bfloat1622float2(s2[k]);
            o2[k] = __floats2bfloat162_rn(of.x + sf.x, of.y + sf.y);
        }
    }
    reinterpret_cast<uint4*>(out)[idx8] = vo;
}

__global__ void vae_add_bias_skip_nhwc_scalar_kernel(__nv_bfloat16* __restrict__ out,
                                                     const __nv_bfloat16* __restrict__ bias,
                                                     const __nv_bfloat16* __restrict__ skip, size_t total, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = __bfloat162float(out[idx]);
    if (bias) v += __bfloat162float(bias[c]);
    if (skip) v += __bfloat162float(skip[idx]);
    out[idx] = __float2bfloat16(v);
}

void destroy_plan(DeviceState::CachedPlan& p) {
    if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
    if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
    if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
    if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
    p = DeviceState::CachedPlan{};
}

int get_or_create_bf16_plan(DeviceState& st, int M, int N, int K, DeviceState::CachedPlan** out_plan) {
    DeviceState::PlanKey key(VAE_PLAN_TAG_BF16, M, N, K, 0, 0);
    auto it = st.plan_cache.find(key);
    if (it != st.plan_cache.end()) {
        *out_plan = &it->second;
        return 0;
    }
    DeviceState::CachedPlan plan{};
    if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return -20;
    }
    cublasOperation_t op_a = CUBLAS_OP_T;
    cublasOperation_t op_b = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    if (cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) {
        destroy_plan(plan);
        return -21;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        destroy_plan(plan);
        return -22;
    }
    size_t ws_bytes = WORKSPACE_BYTES;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur[1];
    int returned = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(st.handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc,
                                                       plan.c_desc, pref, 1, heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
        destroy_plan(plan);
        return -23;
    }
    plan.algo = heur[0].algo;
    auto inserted = st.plan_cache.emplace(key, plan);
    *out_plan = &inserted.first->second;
    return 0;
}

int launch_bias_skip_epilogue(void* out, const void* bias_or_null, const void* skip_or_null, size_t b_hw, int C_out,
                              cudaStream_t stream) {
    if (bias_or_null == nullptr && skip_or_null == nullptr) return 0;
    uintptr_t mask = reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(bias_or_null) |
                     reinterpret_cast<uintptr_t>(skip_or_null);
    bool vec = ((C_out & 7) == 0) && ((mask & 15) == 0);
    if (vec) {
        int c8 = C_out >> 3;
        size_t total8 = b_hw * c8;
        int blocks = static_cast<int>((total8 + 255) / 256);
        vae_add_bias_skip_nhwc_vec_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const __nv_bfloat16*>(bias_or_null),
            reinterpret_cast<const __nv_bfloat16*>(skip_or_null), total8, c8);
    } else {
        size_t total = b_hw * C_out;
        int blocks = static_cast<int>((total + 255) / 256);
        vae_add_bias_skip_nhwc_scalar_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const __nv_bfloat16*>(bias_or_null),
            reinterpret_cast<const __nv_bfloat16*>(skip_or_null), total, C_out);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -24;
}

int launch_direct_conv(const void* x, const void* w_nhwc, const void* bias_or_null, const void* skip_or_null, void* out,
                       int B, int H, int W, int C_in, int C_out, int kh, int pad, cudaStream_t stream) {
    size_t total = static_cast<size_t>(B) * H * W * C_out;
    int blocks = static_cast<int>((total + 255) / 256);
    direct_conv_nhwc_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(w_nhwc),
        reinterpret_cast<const __nv_bfloat16*>(bias_or_null), reinterpret_cast<const __nv_bfloat16*>(skip_or_null),
        reinterpret_cast<__nv_bfloat16*>(out), B, H, W, C_in, C_out, kh, pad);
    return cudaGetLastError() == cudaSuccess ? 0 : -25;
}

int launch_im2col_3x3(const __nv_bfloat16* x_b, __nv_bfloat16* col, int H, int W, int C_in, int r0, int chunk_rows,
                      cudaStream_t stream) {
    uintptr_t x_align = reinterpret_cast<uintptr_t>(x_b) & 15;
    uintptr_t c_align = reinterpret_cast<uintptr_t>(col) & 15;
    if ((C_in & 7) == 0 && x_align == 0 && c_align == 0) {
        int c8 = C_in >> 3;
        size_t total8 = static_cast<size_t>(chunk_rows) * W * 9 * c8;
        int blocks = static_cast<int>((total8 + 255) / 256);
        im2col_3x3_pad1_nhwc_bf16_vec_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_b), reinterpret_cast<uint4*>(col), H, W, c8, r0, chunk_rows);
    } else {
        size_t total = static_cast<size_t>(chunk_rows) * W * 9 * C_in;
        int blocks = static_cast<int>((total + 255) / 256);
        im2col_3x3_pad1_nhwc_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(x_b, col, H, W, C_in, r0, chunk_rows);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -26;
}

__global__ void nhwc_gn_stats_vec_kernel(const __nv_bfloat16* __restrict__ x, double* __restrict__ stats, int HW,
                                         int C8, int G, int gs8) {
    __shared__ double smem_s[8];
    __shared__ double smem_q[8];
    int bg = blockIdx.y;
    int b = bg / G;
    int g = bg - b * G;
    int c8_base = g * gs8;
    const uint4* xb = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(b) * HW * C8;

    size_t total_vec = static_cast<size_t>(HW) * gs8;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = start; i < total_vec; i += stride) {
        size_t p = i / gs8;
        int gc8 = static_cast<int>(i - p * gs8);
        uint4 v = xb[p * C8 + c8_base + gc8];
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(v2[k]);
            double d0 = static_cast<double>(f.x);
            double d1 = static_cast<double>(f.y);
            sum += d0 + d1;
            sum_sq += d0 * d0 + d1 * d1;
        }
    }
    sum = gn_block_reduce_sum_256(sum, smem_s);
    sum_sq = gn_block_reduce_sum_256(sum_sq, smem_q);
    if (threadIdx.x == 0) {
        atomicAdd(stats + static_cast<size_t>(bg) * 2, sum);
        atomicAdd(stats + static_cast<size_t>(bg) * 2 + 1, sum_sq);
    }
}

__global__ void nhwc_gn_stats_scalar_kernel(const __nv_bfloat16* __restrict__ x, double* __restrict__ stats, int HW,
                                            int C, int G, int gs) {
    __shared__ double smem_s[8];
    __shared__ double smem_q[8];
    int bg = blockIdx.y;
    int b = bg / G;
    int g = bg - b * G;
    int c_base = g * gs;
    const __nv_bfloat16* xb = x + static_cast<size_t>(b) * HW * C;

    size_t total = static_cast<size_t>(HW) * gs;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = start; i < total; i += stride) {
        size_t p = i / gs;
        int gc = static_cast<int>(i - p * gs);
        double d = static_cast<double>(__bfloat162float(xb[p * C + c_base + gc]));
        sum += d;
        sum_sq += d * d;
    }
    sum = gn_block_reduce_sum_256(sum, smem_s);
    sum_sq = gn_block_reduce_sum_256(sum_sq, smem_q);
    if (threadIdx.x == 0) {
        atomicAdd(stats + static_cast<size_t>(bg) * 2, sum);
        atomicAdd(stats + static_cast<size_t>(bg) * 2 + 1, sum_sq);
    }
}

__global__ void nhwc_gn_apply_vec_kernel(const uint4* __restrict__ x, const uint4* __restrict__ w,
                                         const uint4* __restrict__ bias, const double* __restrict__ stats,
                                         uint4* __restrict__ out, int B, int HW, int C8, int G, int gs8, double inv_n,
                                         float eps, int apply_silu) {
    size_t total8 = static_cast<size_t>(B) * HW * C8;
    size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx8 >= total8) return;

    int c8 = static_cast<int>(idx8 % C8);
    size_t bp = idx8 / C8;
    int b = static_cast<int>(bp / HW);
    int g = c8 / gs8;
    int bg = b * G + g;

    double mean = stats[static_cast<size_t>(bg) * 2] * inv_n;
    double var = fmax(stats[static_cast<size_t>(bg) * 2 + 1] * inv_n - mean * mean, 0.0);
    float inv_std = rsqrtf(static_cast<float>(var) + eps);
    float mean_f = static_cast<float>(mean);

    uint4 xv = x[idx8];
    uint4 wv = w[c8];
    uint4 bv = bias[c8];
    uint4 ov;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 xf = __bfloat1622float2(x2[k]);
        float2 wf = __bfloat1622float2(w2[k]);
        float2 bf = __bfloat1622float2(b2[k]);
        float y0 = (xf.x - mean_f) * inv_std * wf.x + bf.x;
        float y1 = (xf.y - mean_f) * inv_std * wf.y + bf.y;
        if (apply_silu) {
            y0 = vae_nhwc_silu(y0);
            y1 = vae_nhwc_silu(y1);
        }
        o2[k] = __floats2bfloat162_rn(y0, y1);
    }
    out[idx8] = ov;
}

__global__ void nhwc_gn_apply_scalar_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                            const __nv_bfloat16* __restrict__ bias, const double* __restrict__ stats,
                                            __nv_bfloat16* __restrict__ out, int B, int HW, int C, int G, int gs,
                                            double inv_n, float eps, int apply_silu) {
    size_t total = static_cast<size_t>(B) * HW * C;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = static_cast<int>(idx % C);
    size_t bp = idx / C;
    int b = static_cast<int>(bp / HW);
    int g = c / gs;
    int bg = b * G + g;

    double mean = stats[static_cast<size_t>(bg) * 2] * inv_n;
    double var = fmax(stats[static_cast<size_t>(bg) * 2 + 1] * inv_n - mean * mean, 0.0);
    float inv_std = rsqrtf(static_cast<float>(var) + eps);
    float y = (__bfloat162float(x[idx]) - static_cast<float>(mean)) * inv_std * __bfloat162float(w[c]) +
              __bfloat162float(bias[c]);
    if (apply_silu) y = vae_nhwc_silu(y);
    out[idx] = __float2bfloat16(y);
}

int run_conv1x1_bf16(DeviceState& st, const void* x, const void* w_nhwc, const void* bias_or_null,
                     const void* skip_or_null, void* out, int B, int H, int W, int C_in, int C_out,
                     cudaStream_t stream) {
    int M = B * H * W;
    DeviceState::CachedPlan* plan = nullptr;
    int rc = get_or_create_bf16_plan(st, M, C_out, C_in, &plan);
    if (rc != 0) {
        return launch_direct_conv(x, w_nhwc, bias_or_null, skip_or_null, out, B, H, W, C_in, C_out, 1, 0, stream);
    }
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasStatus_t ms =
        cublasLtMatmul(st.handle, plan->op_desc, &alpha, w_nhwc, plan->a_desc, x, plan->b_desc, &beta, out,
                       plan->c_desc, out, plan->c_desc, &plan->algo, st.workspace, WORKSPACE_BYTES, stream);
    if (ms != CUBLAS_STATUS_SUCCESS) return -27;
    return launch_bias_skip_epilogue(out, bias_or_null, skip_or_null, static_cast<size_t>(M), C_out, stream);
}

int run_conv3x3_chunked_bf16(DeviceState& st, const void* x, const void* w_nhwc, const void* bias_or_null,
                             const void* skip_or_null, void* out, int B, int H, int W, int C_in, int C_out,
                             cudaStream_t stream) {
    int K = 9 * C_in;
    size_t row_bytes = static_cast<size_t>(W) * K * sizeof(__nv_bfloat16);
    int max_rows = static_cast<int>(VAE_IM2COL_MAX_BYTES / (row_bytes > 0 ? row_bytes : 1));
    int chunk_rows = std::max(1, std::min(H, max_rows));
    size_t buf_bytes = static_cast<size_t>(chunk_rows) * row_bytes;
    if (!st.ensure_x_q(buf_bytes)) return -11;

    __nv_bfloat16* col = reinterpret_cast<__nv_bfloat16*>(st.x_q);
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x);
    __nv_bfloat16* o_ptr = reinterpret_cast<__nv_bfloat16*>(out);
    float alpha = 1.0f;
    float beta = 0.0f;

    for (int bi = 0; bi < B; ++bi) {
        const __nv_bfloat16* x_b = x_ptr + static_cast<size_t>(bi) * H * W * C_in;
        for (int r0 = 0; r0 < H; r0 += chunk_rows) {
            int cr = std::min(chunk_rows, H - r0);
            int rc = launch_im2col_3x3(x_b, col, H, W, C_in, r0, cr, stream);
            if (rc != 0) return rc;

            DeviceState::CachedPlan* plan = nullptr;
            rc = get_or_create_bf16_plan(st, cr * W, C_out, K, &plan);
            if (rc != 0) {
                return launch_direct_conv(x, w_nhwc, bias_or_null, skip_or_null, out, B, H, W, C_in, C_out, 3, 1,
                                          stream);
            }
            __nv_bfloat16* o_chunk = o_ptr + (static_cast<size_t>(bi) * H + r0) * W * C_out;
            cublasStatus_t ms = cublasLtMatmul(st.handle, plan->op_desc, &alpha, w_nhwc, plan->a_desc, col,
                                               plan->b_desc, &beta, o_chunk, plan->c_desc, o_chunk, plan->c_desc,
                                               &plan->algo, st.workspace, WORKSPACE_BYTES, stream);
            if (ms != CUBLAS_STATUS_SUCCESS) return -28;
        }
    }
    return launch_bias_skip_epilogue(out, bias_or_null, skip_or_null, static_cast<size_t>(B) * H * W, C_out, stream);
}

} // namespace

extern "C" {

int anima_conv2d_nhwc_bf16(const void* x, const void* w_nhwc, const void* bias_or_null, const void* skip_or_null,
                           void* out, int B, int H, int W, int C_in, int C_out, int kh, int pad, void* stream_ptr) {
    if (B <= 0 || H <= 0 || W <= 0 || C_in <= 0 || C_out <= 0) return -1;
    if (!((kh == 1 && pad == 0) || (kh == 3 && pad == 1))) return -2;

    if (bias_or_null != nullptr && anima_cudnn_available() != 0) {
        return anima_cudnn_conv2d_nhwc_bf16(x, w_nhwc, bias_or_null, skip_or_null, out, B, H, W, C_in, C_out, kh, pad,
                                            stream_ptr);
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (C_out < 8) {
        return launch_direct_conv(x, w_nhwc, bias_or_null, skip_or_null, out, B, H, W, C_in, C_out, kh, pad, stream);
    }

    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -10;

    if (kh == 1) {
        return run_conv1x1_bf16(st, x, w_nhwc, bias_or_null, skip_or_null, out, B, H, W, C_in, C_out, stream);
    }
    return run_conv3x3_chunked_bf16(st, x, w_nhwc, bias_or_null, skip_or_null, out, B, H, W, C_in, C_out, stream);
}

int anima_fused_nhwc_groupnorm_bf16(const void* x, const void* weight, const void* bias, void* out, int B, int HW,
                                    int C, int G, float eps, int apply_silu, void* stream_ptr) {
    if (B <= 0 || HW <= 0 || C <= 0 || G <= 0 || (C % G) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -10;

    int gs = C / G;
    size_t stats_bytes = static_cast<size_t>(B) * G * 2 * sizeof(double);
    if (!st.ensure_x_q(stats_bytes)) return -11;
    double* stats = reinterpret_cast<double*>(st.x_q);
    cudaMemsetAsync(stats, 0, stats_bytes, stream);

    int num_ctas = std::min(64, std::max(1, (HW + 63) / 64));
    dim3 grid1(num_ctas, B * G);
    uintptr_t mask = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight) |
                     reinterpret_cast<uintptr_t>(bias) | reinterpret_cast<uintptr_t>(out);
    bool vec = ((C & 7) == 0) && ((gs & 7) == 0) && ((mask & 15) == 0);
    double inv_n = 1.0 / static_cast<double>(static_cast<size_t>(HW) * gs);

    if (vec) {
        int c8 = C >> 3;
        int gs8 = gs >> 3;
        nhwc_gn_stats_vec_kernel<<<grid1, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), stats, HW, c8, G,
                                                            gs8);
        size_t total8 = static_cast<size_t>(B) * HW * c8;
        int blocks2 = static_cast<int>((total8 + 255) / 256);
        nhwc_gn_apply_vec_kernel<<<blocks2, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(weight),
            reinterpret_cast<const uint4*>(bias), stats, reinterpret_cast<uint4*>(out), B, HW, c8, G, gs8, inv_n, eps,
            apply_silu);
    } else {
        nhwc_gn_stats_scalar_kernel<<<grid1, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), stats, HW, C,
                                                               G, gs);
        size_t total = static_cast<size_t>(B) * HW * C;
        int blocks2 = static_cast<int>((total + 255) / 256);
        nhwc_gn_apply_scalar_kernel<<<blocks2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(weight),
            reinterpret_cast<const __nv_bfloat16*>(bias), stats, reinterpret_cast<__nv_bfloat16*>(out), B, HW, C, G, gs,
            inv_n, eps, apply_silu);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -29;
}

} // extern "C"
