#pragma once

#include "bw_common.cuh"

__device__ __forceinline__ float moss_eval_situ(float h, float g) {
    float g_sig = 1.0f / (1.0f + expf(-g));
    float g_cap = 4.0f * tanhf(g * 0.25f) * g_sig;
    float h_cap = 25.0f * tanhf(h * 0.04f);
    return g_cap * h_cap;
}

__device__ __forceinline__ int8_t moss_f32_to_i8_rn(float v) {
    int q = __float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f));
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ void moss_fwht256_regular_inplace(float* smem_row, int lane, bool active) {
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (active) {
            int stride = 1 << (st * 2);
            int low = lane & (stride - 1);
            int high = lane & ~(stride - 1);
            int base = (high << 2) | low;
            float a = smem_row[base];
            float b = smem_row[base + stride];
            float c = smem_row[base + 2 * stride];
            float d = smem_row[base + 3 * stride];
            float s = a + b + c + d;
            smem_row[base] = s - 2.0f * d;
            smem_row[base + stride] = s - 2.0f * c;
            smem_row[base + 2 * stride] = s - 2.0f * b;
            smem_row[base + 3 * stride] = s - 2.0f * a;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void moss_store_i8_group(int8_t* __restrict__ q_row, const float* vals, int col_base,
                                                    float inv_scale) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q_row[col_base + j * 64] = moss_f32_to_i8_rn(vals[j] * inv_scale);
    }
}

// Shared autotuned INT8xINT8->INT32 GEMM engine (implemented in bw_moss.cu).
int anima_bw_run_int8_rowwise_gemm_only(DeviceState& st, const void* w_i8, int M, int N, int K, cudaStream_t stream);
int anima_bw_launch_int32_dual_scale_epilogue(const int32_t* y_i32, const float* x_scale_f32,
                                              const float* w_scale_ptr, void* y_bf16, int M, int N, int w_scale_len,
                                              cudaStream_t stream);
