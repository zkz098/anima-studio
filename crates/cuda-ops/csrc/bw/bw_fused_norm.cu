#include "bw_common.cuh"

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

extern "C" {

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

} // extern "C"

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

extern "C" {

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

} // extern "C"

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
