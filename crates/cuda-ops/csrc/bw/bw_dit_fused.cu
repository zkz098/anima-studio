#include "bw_common.cuh"

namespace {

__device__ __forceinline__ float dit_silu(float x) { return x / (1.0f + __expf(-x)); }

// 1. Fused RMSNorm + interleaved 2x2 RoPE in [B, S, H, D] layout (cos/sin are F32 [S, D/2]).
// Fast path for D == 128: 4 warps/block, 1 warp per (b, s, h).
__global__ void fused_rmsnorm_rope_interleaved_d128_bf16_kernel(const __nv_bfloat16* __restrict__ x,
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

    int p0 = lane * 2;
    int p1 = 64 + lane * 2;
    float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + p0));
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + p1));

    float sum_sq = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(weight + p0));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(weight + p1));
    float a0 = x0.x * inv_rms * w0.x;
    float b0 = x0.y * inv_rms * w0.y;
    float a1 = x1.x * inv_rms * w1.x;
    float b1 = x1.y * inv_rms * w1.y;

    float c0 = cr[lane];
    float s0 = sr[lane];
    float c1 = cr[lane + 32];
    float s1 = sr[lane + 32];

    *reinterpret_cast<__nv_bfloat162*>(orow + p0) = __floats2bfloat162_rn(a0 * c0 - b0 * s0, a0 * s0 + b0 * c0);
    *reinterpret_cast<__nv_bfloat162*>(orow + p1) = __floats2bfloat162_rn(a1 * c1 - b1 * s1, a1 * s1 + b1 * c1);
}

__global__ void fused_rmsnorm_rope_interleaved_gen_bf16_kernel(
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
        float a = __bfloat162float(xr[2 * j]);
        float b = __bfloat162float(xr[2 * j + 1]);
        sum_sq += a * a + b * b;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    for (int j = lane; j < half; j += 32) {
        float a = __bfloat162float(xr[2 * j]) * inv_rms * __bfloat162float(weight[2 * j]);
        float b = __bfloat162float(xr[2 * j + 1]) * inv_rms * __bfloat162float(weight[2 * j + 1]);
        float c = cr[j];
        float sv = sr[j];
        orow[2 * j] = __float2bfloat16(a * c - b * sv);
        orow[2 * j + 1] = __float2bfloat16(a * sv + b * c);
    }
}

// 2. Fused RMSNorm + tanh(gate) residual: out = x + tanhf(gate[b, c]) * rms_norm(y, norm_w, eps)
__global__ void fused_rmsnorm_tanh_gate_res_vec_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                            const __nv_bfloat16* __restrict__ y,
                                                            const __nv_bfloat16* __restrict__ norm_w,
                                                            const __nv_bfloat16* __restrict__ gate,
                                                            __nv_bfloat16* __restrict__ out, int S, int D, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int b = row / S;
    int n_vec = D >> 3;

    const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * D);
    const uint4* yv = reinterpret_cast<const uint4*>(y + static_cast<size_t>(row) * D);
    const uint4* wv = reinterpret_cast<const uint4*>(norm_w);
    const uint4* gv = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(b) * D);
    uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * D);

    float sum_sq = 0.0f;
    for (int v = threadIdx.x; v < n_vec; v += blockDim.x) {
        uint4 pack = yv[v];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    sum_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    for (int v = threadIdx.x; v < n_vec; v += blockDim.x) {
        uint4 xp = xv[v];
        uint4 yp = yv[v];
        uint4 wp = wv[v];
        uint4 gp = gv[v];
        uint4 op;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yp);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gp);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(x2[i]);
            float2 yf = __bfloat1622float2(y2[i]);
            float2 wf = __bfloat1622float2(w2[i]);
            float2 gf = __bfloat1622float2(g2[i]);
            float r0 = xf.x + tanhf(gf.x) * (yf.x * inv_rms * wf.x);
            float r1 = xf.y + tanhf(gf.y) * (yf.y * inv_rms * wf.y);
            o2[i] = __floats2bfloat162_rn(r0, r1);
        }
        ov[v] = op;
    }
}

__global__ void fused_rmsnorm_tanh_gate_res_scalar_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out, int S, int D, float eps) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    int b = row / S;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    const __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;
    const __nv_bfloat16* gr = gate + static_cast<size_t>(b) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * D;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float f = __bfloat162float(yr[c]);
        sum_sq += f * f;
    }
    sum_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = __bfloat162float(xr[c]) +
                  tanhf(__bfloat162float(gr[c])) * (__bfloat162float(yr[c]) * inv_rms * __bfloat162float(norm_w[c]));
        orow[c] = __float2bfloat16(v);
    }
}

// 3a. Fused SwiGLU on packed [M, 2 * K] -> [M, K] BF16.
__global__ void fused_swiglu_vec_bf16_kernel(const __nv_bfloat16* __restrict__ up_gate, __nv_bfloat16* __restrict__ out,
                                             size_t total_vec, int K_vec) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    size_t row = idx / K_vec;
    size_t col = idx % K_vec;
    const uint4* base = reinterpret_cast<const uint4*>(up_gate) + row * static_cast<size_t>(K_vec) * 2;
    uint4 gv = base[col];
    uint4 uv = base[col + K_vec];
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);
        o2[i] = __floats2bfloat162_rn(dit_silu(gf.x) * uf.x, dit_silu(gf.y) * uf.y);
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

__global__ void fused_swiglu_scalar_bf16_kernel(const __nv_bfloat16* __restrict__ up_gate,
                                                __nv_bfloat16* __restrict__ out, size_t total, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t row = idx / K;
    size_t col = idx % K;
    const __nv_bfloat16* base = up_gate + row * static_cast<size_t>(K) * 2;
    out[idx] = __float2bfloat16(dit_silu(__bfloat162float(base[col])) * __bfloat162float(base[col + K]));
}

// 3b. Fused split SwiGLU: out = silu(x1) * x3.
__global__ void fused_swiglu_split_vec_bf16_kernel(const uint4* __restrict__ x1, const uint4* __restrict__ x3,
                                                   uint4* __restrict__ out, size_t total_vec) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    uint4 a = x1[idx];
    uint4 b = x3[idx];
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 af = __bfloat1622float2(a2[i]);
        float2 bf = __bfloat1622float2(b2[i]);
        o2[i] = __floats2bfloat162_rn(dit_silu(af.x) * bf.x, dit_silu(af.y) * bf.y);
    }
    out[idx] = ov;
}

__global__ void fused_swiglu_split_scalar_bf16_kernel(const __nv_bfloat16* __restrict__ x1,
                                                      const __nv_bfloat16* __restrict__ x3,
                                                      __nv_bfloat16* __restrict__ out, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = __float2bfloat16(dit_silu(__bfloat162float(x1[idx])) * __bfloat162float(x3[idx]));
}

// 4. Shared helper: compute amax of silu(g) * u (supports packed [M, 2*K] when x3_or_null == nullptr,
//    or split [M, K] x1, x3 when x3_or_null != nullptr).
__global__ void compute_swiglu_amax_bf16_kernel(const __nv_bfloat16* __restrict__ x1,
                                                const __nv_bfloat16* __restrict__ x3_or_null, int M, int K,
                                                float* __restrict__ out_amax) {
    __shared__ float smem[256];
    float local = 0.0f;
    size_t n_vec = (static_cast<size_t>(M) * K) >> 3;
    int K_vec = K >> 3;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t v = tid; v < n_vec; v += stride) {
        uint4 gv, uv;
        if (x3_or_null == nullptr) {
            size_t row = v / K_vec;
            size_t col = v % K_vec;
            const uint4* base = reinterpret_cast<const uint4*>(x1) + row * static_cast<size_t>(K_vec) * 2;
            gv = base[col];
            uv = base[col + K_vec];
        } else {
            gv = reinterpret_cast<const uint4*>(x1)[v];
            uv = reinterpret_cast<const uint4*>(x3_or_null)[v];
        }
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(g2[i]);
            float2 uf = __bfloat1622float2(u2[i]);
            local = fmaxf(local, fabsf(dit_silu(gf.x) * uf.x));
            local = fmaxf(local, fabsf(dit_silu(gf.y) * uf.y));
        }
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset && smem[threadIdx.x + offset] > smem[threadIdx.x]) {
            smem[threadIdx.x] = smem[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMaxFloat(out_amax, smem[0]);
    }
}

__device__ __forceinline__ float swiglu_quant_group_16(const __nv_bfloat16* __restrict__ x1,
                                                       const __nv_bfloat16* __restrict__ x3_or_null, int r, int sc,
                                                       int K, float x_scale_2, uint8_t* __restrict__ out_q,
                                                       uint8_t* __restrict__ out_scale, size_t s_idx) {
    const __nv_bfloat16* g_src = (x3_or_null == nullptr) ? (x1 + static_cast<size_t>(r) * K * 2 + sc * 16)
                                                         : (x1 + static_cast<size_t>(r) * K + sc * 16);
    const __nv_bfloat16* u_src = (x3_or_null == nullptr) ? (x1 + static_cast<size_t>(r) * K * 2 + K + sc * 16)
                                                         : (x3_or_null + static_cast<size_t>(r) * K + sc * 16);

    float vals[16];
    float amax = 0.0f;
    const uint4 g0 = *reinterpret_cast<const uint4*>(g_src);
    const uint4 g1 = *reinterpret_cast<const uint4*>(g_src + 8);
    const uint4 u0 = *reinterpret_cast<const uint4*>(u_src);
    const uint4 u1 = *reinterpret_cast<const uint4*>(u_src + 8);
    const __nv_bfloat162* g0p = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* g1p = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const __nv_bfloat162* u0p = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* u1p = reinterpret_cast<const __nv_bfloat162*>(&u1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf0 = __bfloat1622float2(g0p[i]);
        float2 uf0 = __bfloat1622float2(u0p[i]);
        float v0 = dit_silu(gf0.x) * uf0.x;
        float v1 = dit_silu(gf0.y) * uf0.y;
        vals[2 * i] = v0;
        vals[2 * i + 1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));

        float2 gf1 = __bfloat1622float2(g1p[i]);
        float2 uf1 = __bfloat1622float2(u1p[i]);
        float v2 = dit_silu(gf1.x) * uf1.x;
        float v3 = dit_silu(gf1.y) * uf1.y;
        vals[8 + 2 * i] = v2;
        vals[8 + 2 * i + 1] = v3;
        amax = fmaxf(amax, fmaxf(fabsf(v2), fabsf(v3)));
    }

    float bs_f = fminf((amax / FP4_E2M1_MAX) / x_scale_2, FP8_E4M3_MAX);
    uint8_t bs_byte = f32_to_e4m3_byte(bs_f);
    __nv_fp8_e4m3 bs_q;
    *reinterpret_cast<uint8_t*>(&bs_q) = bs_byte;
    float eff_scale = x_scale_2 * static_cast<float>(bs_q);
    float inv_s = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
    out_scale[s_idx] = bs_byte;

    int packed_cols = K >> 1;
    uint8_t* dst = out_q + static_cast<size_t>(r) * packed_cols + sc * 8;
    uint8_t packed[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        packed[k] = f32x2_to_nvfp4_byte(vals[2 * k] * inv_s, vals[2 * k + 1] * inv_s);
    }
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(packed);
    return amax;
}

__global__ void swiglu_to_nvfp4_blocked_kernel(const __nv_bfloat16* __restrict__ x1,
                                               const __nv_bfloat16* __restrict__ x3_or_null,
                                               const float* __restrict__ x_amax, uint8_t* __restrict__ out_q,
                                               uint8_t* __restrict__ out_scale, float w_scale_2,
                                               float* __restrict__ out_alpha, float headroom,
                                               float* __restrict__ next_amax, int M, int M_pad, int K, int scale_cols,
                                               int scale_cols_pad, int n_cb) {
    __shared__ float smem[8];
    int total_groups = M_pad * scale_cols_pad;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    float amax = 0.0f;

    if (gid < total_groups) {
        float act_amax = fmaxf((*x_amax) * headroom, 1e-6f);
        float x_scale_2 = fmaxf(act_amax / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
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
            amax = swiglu_quant_group_16(x1, x3_or_null, r, sc, K, x_scale_2, out_q, out_scale, s_idx);
        }
    }

    if (next_amax != nullptr) {
        float bmax = block_reduce_max_256(amax, smem);
        if (threadIdx.x == 0 && bmax > 0.0f) {
            atomicMaxFloat(next_amax, bmax);
        }
    }
}

int run_swiglu_nvfp4_linear_impl(const void* x1_bf16, const void* x3_or_null, const void* w_fp4,
                                 const void* w_scale_blocked, float w_scale_2, void* y_bf16, int M, int N, int K,
                                 int y_padded, void* stream_ptr) {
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
        swiglu_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x1_bf16), reinterpret_cast<const __nv_bfloat16*>(x3_or_null), d_pair,
            st.x_q, st.x_scale, w_scale_2, st.alpha_buf, DELAYED_HEADROOM, d_pair + 1, M, M_pad, K, scale_cols,
            scale_cols_pad, n_cb);
        cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemsetAsync(st.amax_buf, 0, sizeof(float), stream);
        size_t n_vec = (static_cast<size_t>(M) * K) >> 3;
        int amax_blocks = static_cast<int>(std::min(static_cast<size_t>(256), (n_vec + 255) / 256));
        if (amax_blocks < 1) amax_blocks = 1;
        compute_swiglu_amax_bf16_kernel<<<amax_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x1_bf16), reinterpret_cast<const __nv_bfloat16*>(x3_or_null), M, K,
            st.amax_buf);
        swiglu_to_nvfp4_blocked_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x1_bf16), reinterpret_cast<const __nv_bfloat16*>(x3_or_null),
            st.amax_buf, st.x_q, st.x_scale, w_scale_2, st.alpha_buf, 1.0f, d_pair ? (d_pair + 1) : nullptr, M, M_pad,
            K, scale_cols, scale_cols_pad, n_cb);
        if (d_pair) {
            cudaMemcpyAsync(d_pair, d_pair + 1, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    }

    return run_block_scaled_matmul(st, CUDA_R_4F_E2M1, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, w_fp4, w_scale_blocked,
                                   st.x_q, st.x_scale, y_bf16, M, M_pad, N, K, st.alpha_buf,
                                   CUBLASLT_POINTER_MODE_DEVICE, stream, 0.0f, y_padded != 0);
}

} // namespace

extern "C" {

int anima_fused_rmsnorm_rope_interleaved_bshd_bf16(const void* x_ptr, const void* weight_ptr, const void* cos_ptr,
                                                   const void* sin_ptr, void* out_ptr, int B, int S, int H, int D,
                                                   int x_row_stride, int x_col_offset, float eps, void* stream_ptr) {
    if ((D & 1) != 0 || B <= 0 || S <= 0 || H <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_heads = B * S * H;
    int blocks = (total_heads + 3) / 4;
    if (D == 128 && (x_row_stride & 1) == 0 && (x_col_offset & 1) == 0) {
        fused_rmsnorm_rope_interleaved_d128_bf16_kernel<<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<const float*>(cos_ptr), reinterpret_cast<const float*>(sin_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), total_heads, S, H, x_row_stride, x_col_offset, eps);
    } else {
        fused_rmsnorm_rope_interleaved_gen_bf16_kernel<<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
            reinterpret_cast<const float*>(cos_ptr), reinterpret_cast<const float*>(sin_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), total_heads, S, H, D, x_row_stride, x_col_offset, eps);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int anima_fused_rmsnorm_tanh_gate_res_bf16(const void* x_ptr, const void* y_ptr, const void* norm_w_ptr,
                                           const void* gate_ptr, void* out_ptr, int B, int S, int D, float eps,
                                           void* stream_ptr) {
    if (B <= 0 || S <= 0 || D <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int rows = B * S;
    bool vec =
        ((D & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(y_ptr) & 15) == 0) && ((reinterpret_cast<uintptr_t>(norm_w_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_ptr) & 15) == 0) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);
    if (vec) {
        fused_rmsnorm_tanh_gate_res_vec_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(y_ptr),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr), reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), S, D, eps);
    } else {
        fused_rmsnorm_tanh_gate_res_scalar_bf16_kernel<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr), reinterpret_cast<const __nv_bfloat16*>(y_ptr),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr), reinterpret_cast<const __nv_bfloat16*>(gate_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), S, D, eps);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int anima_fused_swiglu_bf16(const void* up_gate_ptr, void* out_ptr, int M, int K, void* stream_ptr) {
    if (M <= 0 || K <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    bool vec = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(up_gate_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);
    if (vec) {
        size_t total_vec = static_cast<size_t>(M) * (K >> 3);
        int blocks = static_cast<int>((total_vec + 255) / 256);
        fused_swiglu_vec_bf16_kernel<<<blocks, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(up_gate_ptr),
                                                                 reinterpret_cast<__nv_bfloat16*>(out_ptr), total_vec,
                                                                 K >> 3);
    } else {
        size_t total = static_cast<size_t>(M) * K;
        int blocks = static_cast<int>((total + 255) / 256);
        fused_swiglu_scalar_bf16_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(up_gate_ptr), reinterpret_cast<__nv_bfloat16*>(out_ptr), total, K);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int anima_fused_swiglu_split_bf16(const void* x1_ptr, const void* x3_ptr, void* out_ptr, size_t n_elems,
                                  void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    bool vec = ((n_elems & 7) == 0) && ((reinterpret_cast<uintptr_t>(x1_ptr) & 15) == 0) &&
               ((reinterpret_cast<uintptr_t>(x3_ptr) & 15) == 0) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);
    if (vec) {
        size_t total_vec = n_elems >> 3;
        int blocks = static_cast<int>((total_vec + 255) / 256);
        fused_swiglu_split_vec_bf16_kernel<<<blocks, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x1_ptr),
                                                                       reinterpret_cast<const uint4*>(x3_ptr),
                                                                       reinterpret_cast<uint4*>(out_ptr), total_vec);
    } else {
        int blocks = static_cast<int>((n_elems + 255) / 256);
        fused_swiglu_split_scalar_bf16_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x1_ptr), reinterpret_cast<const __nv_bfloat16*>(x3_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr), n_elems);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int anima_swiglu_nvfp4_linear_bf16(const void* up_gate_bf16, const void* w_fp4, const void* w_scale_blocked,
                                   float w_scale_2, void* y_bf16, int M, int N, int K, int y_padded, void* stream_ptr) {
    return run_swiglu_nvfp4_linear_impl(up_gate_bf16, nullptr, w_fp4, w_scale_blocked, w_scale_2, y_bf16, M, N, K,
                                        y_padded, stream_ptr);
}

int anima_swiglu_split_nvfp4_linear_bf16(const void* x1_bf16, const void* x3_bf16, const void* w_fp4,
                                         const void* w_scale_blocked, float w_scale_2, void* y_bf16, int M, int N,
                                         int K, int y_padded, void* stream_ptr) {
    return run_swiglu_nvfp4_linear_impl(x1_bf16, x3_bf16, w_fp4, w_scale_blocked, w_scale_2, y_bf16, M, N, K, y_padded,
                                        stream_ptr);
}

} // extern "C"
