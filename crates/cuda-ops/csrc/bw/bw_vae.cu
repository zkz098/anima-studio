#include "bw_common.cuh"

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

__global__ void vae_tile_scatter_add_nchw_bf16_kernel(const __nv_bfloat16* __restrict__ tile_nchw,
                                                      float* __restrict__ accum_nchw, float* __restrict__ weight_sum,
                                                      int B, int C, int oh, int ow, int out_h, int out_w, int gy,
                                                      int gx, int feather, int has_top, int has_bottom, int has_left,
                                                      int has_right) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t hw = static_cast<size_t>(oh) * ow;
    size_t total = static_cast<size_t>(B) * C * hw;
    if (idx >= total) return;

    size_t bc = idx / hw;
    size_t rem = idx - bc * hw;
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

    size_t out_hw = static_cast<size_t>(out_h) * out_w;
    size_t out_px = static_cast<size_t>(gy + dy) * out_w + (gx + dx);
    accum_nchw[bc * out_hw + out_px] += __bfloat162float(tile_nchw[idx]) * w;
    if (bc == 0) {
        weight_sum[out_px] += w;
    }
}

extern "C" int anima_vae_tile_scatter_add_nchw_bf16(const void* tile_nchw, void* accum_nchw, void* weight_sum, int B,
                                                    int C, int oh, int ow, int out_h, int out_w, int gy, int gx,
                                                    int feather, int has_top, int has_bottom, int has_left,
                                                    int has_right, void* stream_ptr) {
    if (B <= 0 || C <= 0 || oh <= 0 || ow <= 0 || out_h <= 0 || out_w <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total = static_cast<size_t>(B) * C * oh * ow;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vae_tile_scatter_add_nchw_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(tile_nchw), reinterpret_cast<float*>(accum_nchw),
        reinterpret_cast<float*>(weight_sum), B, C, oh, ow, out_h, out_w, gy, gx, feather, has_top, has_bottom,
        has_left, has_right);
    return static_cast<int>(cudaGetLastError());
}

__global__ void vae_accum_nchw_f32_normalize_kernel(float* __restrict__ accum_nchw,
                                                    const float* __restrict__ weight_sum, int BC, size_t hw) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(BC) * hw;
    if (idx >= total) return;
    size_t px = idx % hw;
    float inv_w = 1.0f / fmaxf(weight_sum[px], 1e-6f);
    accum_nchw[idx] *= inv_w;
}

extern "C" int anima_vae_accum_nchw_f32_normalize(void* accum_nchw, const void* weight_sum, int B, int C, int H, int W,
                                                  void* stream_ptr) {
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t hw = static_cast<size_t>(H) * W;
    int bc = B * C;
    size_t total = static_cast<size_t>(bc) * hw;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vae_accum_nchw_f32_normalize_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<float*>(accum_nchw), reinterpret_cast<const float*>(weight_sum), bc, hw);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Zero-Copy Strided cuBLASLt + Fused In-Place Vectorized Softmax for WanAttnBlock
// (H=1, D=384, BF16->F32 accum->BF16).
// Reads Q/K/V directly from packed qkv [B, HW, 1152] (ld=1152), folds alpha=scale
// into GEMM 1, runs in-place exp2f softmax (SMEM-cached vectorized fast path),
// and writes directly to out [B, HW, 384] with zero Tensor::cat or extra copies.
// ============================================================================
__device__ __forceinline__ float vae_block_reduce_max(float v, float* s_buf) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < nwarps) ? s_buf[lane] : -1e30f;
        w = warp_reduce_max(w);
        if (lane == 0) s_buf[0] = w;
    }
    __syncthreads();
    float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float vae_block_reduce_sum(float v, float* s_buf) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < nwarps) ? s_buf[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) s_buf[0] = w;
    }
    __syncthreads();
    float res = s_buf[0];
    __syncthreads();
    return res;
}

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
    float gmax = vae_block_reduce_max(local_max, s_buf) * LOG2E;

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

    float gsum = vae_block_reduce_sum(local_sum, s_buf);
    float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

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
    float gmax = vae_block_reduce_max(local_max, s_buf);

    float local_sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float ev = exp2f((__bfloat162float(row_ptr[i]) - gmax) * LOG2E);
        local_sum += ev;
        row_ptr[i] = __float2bfloat16_rn(ev);
    }

    float gsum = vae_block_reduce_sum(local_sum, s_buf);
    float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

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

    DeviceState& st = anima_bw_get_state();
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
