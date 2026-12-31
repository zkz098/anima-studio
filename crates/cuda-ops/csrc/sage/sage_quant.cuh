#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "cp_async.cuh"
#include "numeric_conversion.cuh"
#include "reduction_utils.cuh"

namespace sage_quant {

template <typename T>
__device__ __forceinline__ float convert_to_float(T val) {
    if constexpr (std::is_same<T, half>::value) {
        return __half2float(val);
    } else {
        return __bfloat162float(val);
    }
}

// Parallel per-(batch, kv_head) sequence mean km[b, h_k, d] = mean_s(k[b, s, h_k, d]).
// Block: (HEAD_DIM, 4) -> 4 threads cooperatively reduce across S per (h, d).
template <uint32_t HEAD_DIM>
__global__ void compute_k_mean_bshd_bf16_kernel(
    const nv_bfloat16* __restrict__ k,
    nv_bfloat16* __restrict__ km,
    int S,
    int H_k
) {
    __shared__ float smem[4][HEAD_DIM];
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    int ty = threadIdx.y;
    if (d >= static_cast<int>(HEAD_DIM)) return;

    const size_t base = static_cast<size_t>(b) * S * H_k * HEAD_DIM + h * HEAD_DIM + d;
    const size_t stride = static_cast<size_t>(H_k) * HEAD_DIM;

    float sum = 0.0f;
    for (int s = ty; s < S; s += 4) {
        sum += __bfloat162float(k[base + static_cast<size_t>(s) * stride]);
    }
    smem[ty][d] = sum;
    __syncthreads();
    if (ty == 0) {
        float total = smem[0][d] + smem[1][d] + smem[2][d] + smem[3][d];
        km[(static_cast<size_t>(b) * H_k + h) * HEAD_DIM + d] =
            __float2bfloat16_rn(total / static_cast<float>(S));
    }
}

// Compute per-(batch, kv_head, dim) FP8 quantization scale directly from BSHD V (with optional strided QKV offset).
// Block: (HEAD_DIM, 4) -> coalesced reads along d, parallel reduction over Sk.
template <uint32_t HEAD_DIM>
__global__ void compute_v_scale_bshd_bf16_kernel(
    const nv_bfloat16* __restrict__ v,
    float* __restrict__ v_scale,
    int Sk,
    int H_k,
    uint32_t v_row_stride,
    float scale_max
) {
    __shared__ float smem[4][HEAD_DIM];
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    int ty = threadIdx.y;
    if (d >= static_cast<int>(HEAD_DIM)) return;

    const size_t base = static_cast<size_t>(b) * Sk * v_row_stride + static_cast<size_t>(h) * HEAD_DIM + d;
    float amax = 0.0f;
    for (int s = ty; s < Sk; s += 4) {
        amax = fmaxf(amax, fabsf(__bfloat162float(v[base + static_cast<size_t>(s) * v_row_stride])));
    }
    smem[ty][d] = amax;
    __syncthreads();
    if (ty == 0) {
        float m = fmaxf(fmaxf(smem[0][d], smem[1][d]), fmaxf(smem[2][d], smem[3][d]));
        m = fmaxf(m, 1e-6f);
        v_scale[(static_cast<size_t>(b) * H_k + h) * HEAD_DIM + d] = m / scale_max;
    }
}

// Fused transpose + pad64 + permute + FP8 E4M3 quantization directly from BSHD V -> v_fp8.
// Eliminates intermediate BF16 v_t buffer and ScaleFuseQuantKernel global round-trip.
template <uint32_t head_dim, uint32_t CTA_SIZE, bool pad_zero = true, typename T>
__global__ void TransposePadPermuteQuantFp8Kernel(
    const T* __restrict__ input,
    const float* __restrict__ v_scale,
    int8_t* __restrict__ output,
    uint32_t num_tokens,
    uint32_t stride_bz_input,
    uint32_t stride_seq_input,
    uint32_t stride_h_input,
    uint32_t stride_bz_output,
    uint32_t stride_d_output,
    uint32_t stride_h_output,
    uint32_t H_k
) {
    constexpr uint32_t pack_size = 8;
    uint32_t num_threads_per_token = head_dim / pack_size;
    uint32_t num_threads_per_cta = CTA_SIZE / pack_size;

    uint32_t bx = blockIdx.x;
    uint32_t head_id = blockIdx.y;
    uint32_t batch_id = blockIdx.z;
    uint32_t thread_id = threadIdx.x;

    uint32_t thread_base_token = bx * CTA_SIZE + thread_id / num_threads_per_token;

    const T* input_ptr_base = input + static_cast<size_t>(batch_id) * stride_bz_input
                            + static_cast<size_t>(head_id) * stride_h_input
                            + static_cast<size_t>(thread_base_token) * stride_seq_input
                            + (thread_id % num_threads_per_token) * pack_size;

    __shared__ T shared_load[CTA_SIZE][head_dim];
    __shared__ T shared_store[head_dim][CTA_SIZE];

    uint32_t smem_load_row_base = ((thread_id / num_threads_per_token) / 16) * 16;
    uint32_t smem_load_row_mod = (thread_id / num_threads_per_token) % 16;
    uint32_t smem_load_row = smem_load_row_base
                           + (smem_load_row_mod / 8) * 2
                           + ((smem_load_row_mod / 2) % 4) * 4
                           + (smem_load_row_mod % 2);

    constexpr cp_async::SharedMemFillMode fill_mode =
        pad_zero ? cp_async::SharedMemFillMode::kFillZero : cp_async::SharedMemFillMode::kNoFill;
    cp_async::pred_load_128b<cp_async::PrefetchMode::kNoPrefetch, fill_mode>(
        shared_load[smem_load_row] + (thread_id % num_threads_per_token) * pack_size,
        const_cast<T*>(input_ptr_base),
        thread_base_token < num_tokens
    );
    cp_async::commit_group();
    cp_async::wait_group<0>();
    __syncthreads();

    uint32_t smem_row_base = thread_id % CTA_SIZE;
    uint32_t smem_col_base = thread_id / CTA_SIZE;
    uint32_t smem_col_stride = head_dim / 8;

    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        shared_store[smem_col_base + i * smem_col_stride][smem_row_base] =
            shared_load[smem_row_base][smem_col_base + i * smem_col_stride];
    }
    __syncthreads();

    uint32_t d_id = thread_id / num_threads_per_cta;
    uint32_t s_col = (thread_id % num_threads_per_cta) * pack_size;
    float recp_scale = 1.0f / v_scale[(static_cast<size_t>(batch_id) * H_k + head_id) * head_dim + d_id];

    float x_f[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        x_f[i] = convert_to_float(shared_store[d_id][s_col + i]) * recp_scale;
    }
    uint32_t x_fp8[2];
    floatx4_to_e4m3x4(x_fp8, x_f, x_f + 2);
    floatx4_to_e4m3x4(x_fp8 + 1, x_f + 4, x_f + 6);

    int8_t* output_ptr_base = output + static_cast<size_t>(batch_id) * stride_bz_output
                            + static_cast<size_t>(head_id) * stride_h_output
                            + bx * CTA_SIZE + s_col
                            + static_cast<size_t>(d_id) * stride_d_output;
    *reinterpret_cast<uint2*>(output_ptr_base) = *reinterpret_cast<uint2*>(x_fp8);
}

template <uint32_t head_dim, uint32_t BLOCK_SIZE, uint32_t num_pack_per_thread = 1, bool sub_mean = false, typename T>
__global__ void QuantInt8Kernel(
    const T* __restrict__ input,
    const T* __restrict__ mean,
    int8_t* __restrict__ output,
    float* __restrict__ scale,
    uint32_t num_tokens,
    uint32_t stride_bz_input,
    uint32_t stride_seq_input,
    uint32_t stride_h_input,
    uint32_t stride_bz_mean,
    uint32_t stride_h_mean,
    uint32_t stride_bz_output,
    uint32_t stride_seq_output,
    uint32_t stride_h_output,
    uint32_t stride_bz_scale,
    uint32_t stride_h_scale
) {
    constexpr uint32_t pack_size = 8;
    constexpr uint32_t num_threads_per_token = head_dim / pack_size;

    T x_val[num_pack_per_thread][8];
    T mean_val[8];
    float x_val_float[num_pack_per_thread][8];
    float mean_val_float[8];

    uint32_t bx = blockIdx.x;
    uint32_t head_id = blockIdx.y;
    uint32_t batch_id = blockIdx.z;
    uint32_t thread_id = threadIdx.x;

    uint32_t thread_base_token = bx * BLOCK_SIZE + thread_id / num_threads_per_token;
    const T* input_ptr_base = input + static_cast<size_t>(batch_id) * stride_bz_input
                            + static_cast<size_t>(head_id) * stride_h_input
                            + static_cast<size_t>(thread_base_token) * stride_seq_input
                            + (thread_id % num_threads_per_token) * pack_size;
    const T* mean_ptr_base = mean + static_cast<size_t>(batch_id) * stride_bz_mean
                           + static_cast<size_t>(head_id) * stride_h_mean
                           + (thread_id % num_threads_per_token) * pack_size;
    int8_t* output_ptr_base = output + static_cast<size_t>(batch_id) * stride_bz_output
                            + static_cast<size_t>(head_id) * stride_h_output
                            + static_cast<size_t>(thread_base_token) * stride_seq_output
                            + (thread_id % num_threads_per_token) * pack_size;
    float* scale_ptr_base = scale + static_cast<size_t>(batch_id) * stride_bz_scale
                          + static_cast<size_t>(head_id) * stride_h_scale + bx;

    if constexpr (sub_mean) {
        *reinterpret_cast<float4*>(&mean_val[0]) = *reinterpret_cast<const float4*>(mean_ptr_base);
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            mean_val_float[j] = convert_to_float(mean_val[j]);
        }
    }

    constexpr uint32_t iter_stride = BLOCK_SIZE / num_pack_per_thread;
    for (uint32_t i = 0; i < num_pack_per_thread; ++i) {
        if (thread_base_token + i * iter_stride < num_tokens) {
            *reinterpret_cast<float4*>(&x_val[i][0]) =
                *reinterpret_cast<const float4*>(input_ptr_base + static_cast<size_t>(i * iter_stride) * stride_seq_input);
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                x_val_float[i][j] = convert_to_float(x_val[i][j]);
            }
            if constexpr (sub_mean) {
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    x_val_float[i][j] -= mean_val_float[j];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                x_val_float[i][j] = 0.0f;
            }
        }
    }

    float amax_val = 1e-7f;
    #pragma unroll
    for (uint32_t i = 0; i < num_pack_per_thread; ++i) {
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            amax_val = fmaxf(amax_val, fabsf(x_val_float[i][j]));
        }
    }

    __shared__ float s_amax;
    const float block_amax_val = vllm::blockReduceMax(amax_val);
    if (thread_id == 0) {
        s_amax = block_amax_val;
        scale_ptr_base[0] = s_amax / 127.0f;
    }
    __syncthreads();

    float tmp_scale = 127.0f / s_amax;
    char4 o_val[num_pack_per_thread][2];
    #pragma unroll
    for (uint32_t i = 0; i < num_pack_per_thread; ++i) {
        #pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            o_val[i][j] = make_char4(
                float_to_int8_rn(x_val_float[i][j * 4 + 0] * tmp_scale),
                float_to_int8_rn(x_val_float[i][j * 4 + 1] * tmp_scale),
                float_to_int8_rn(x_val_float[i][j * 4 + 2] * tmp_scale),
                float_to_int8_rn(x_val_float[i][j * 4 + 3] * tmp_scale)
            );
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < num_pack_per_thread; ++i) {
        if (thread_base_token + i * iter_stride < num_tokens) {
            *reinterpret_cast<float2*>(output_ptr_base + static_cast<size_t>(i * iter_stride) * stride_seq_output) =
                *reinterpret_cast<float2*>(&o_val[i][0]);
        }
    }
}

template <uint32_t head_dim, uint32_t CTA_SIZE, bool pad_zero = true, typename T>
__global__ void TransposePadPermuteKernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    uint32_t num_tokens,
    uint32_t stride_bz_input,
    uint32_t stride_seq_input,
    uint32_t stride_h_input,
    uint32_t stride_bz_output,
    uint32_t stride_d_output,
    uint32_t stride_h_output
) {
    constexpr uint32_t pack_size = 8;
    uint32_t num_threads_per_token = head_dim / pack_size;
    uint32_t num_threads_per_cta = CTA_SIZE / pack_size;

    uint32_t bx = blockIdx.x;
    uint32_t head_id = blockIdx.y;
    uint32_t batch_id = blockIdx.z;
    uint32_t thread_id = threadIdx.x;

    uint32_t thread_base_token = bx * CTA_SIZE + thread_id / num_threads_per_token;

    const T* input_ptr_base = input + static_cast<size_t>(batch_id) * stride_bz_input
                            + static_cast<size_t>(head_id) * stride_h_input
                            + static_cast<size_t>(thread_base_token) * stride_seq_input
                            + (thread_id % num_threads_per_token) * pack_size;
    T* output_ptr_base = output + static_cast<size_t>(batch_id) * stride_bz_output
                       + static_cast<size_t>(head_id) * stride_h_output
                       + bx * CTA_SIZE
                       + (thread_id % num_threads_per_cta) * pack_size
                       + static_cast<size_t>(thread_id / num_threads_per_cta) * stride_d_output;

    __shared__ T shared_load[CTA_SIZE][head_dim];
    __shared__ T shared_store[head_dim][CTA_SIZE];

    uint32_t smem_load_row_base = ((thread_id / num_threads_per_token) / 16) * 16;
    uint32_t smem_load_row_mod = (thread_id / num_threads_per_token) % 16;
    uint32_t smem_load_row = smem_load_row_base
                           + (smem_load_row_mod / 8) * 2
                           + ((smem_load_row_mod / 2) % 4) * 4
                           + (smem_load_row_mod % 2);

    constexpr cp_async::SharedMemFillMode fill_mode =
        pad_zero ? cp_async::SharedMemFillMode::kFillZero : cp_async::SharedMemFillMode::kNoFill;
    cp_async::pred_load_128b<cp_async::PrefetchMode::kNoPrefetch, fill_mode>(
        shared_load[smem_load_row] + (thread_id % num_threads_per_token) * pack_size,
        const_cast<T*>(input_ptr_base),
        thread_base_token < num_tokens
    );
    cp_async::commit_group();
    cp_async::wait_group<0>();
    __syncthreads();

    uint32_t smem_row_base = thread_id % CTA_SIZE;
    uint32_t smem_col_base = thread_id / CTA_SIZE;
    uint32_t smem_col_stride = head_dim / 8;

    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        shared_store[smem_col_base + i * smem_col_stride][smem_row_base] =
            shared_load[smem_row_base][smem_col_base + i * smem_col_stride];
    }
    __syncthreads();

    *reinterpret_cast<float4*>(output_ptr_base) =
        *reinterpret_cast<float4*>(&shared_store[thread_id / num_threads_per_cta][(thread_id % num_threads_per_cta) * pack_size]);
}

template <uint32_t pad_size, typename T>
__global__ void ScaleFuseQuantKernel(
    const T* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scale,
    float scale_max,
    uint32_t num_tokens,
    uint32_t stride_bz_input,
    uint32_t stride_d_input,
    uint32_t stride_h_input,
    uint32_t stride_bz_output,
    uint32_t stride_d_output,
    uint32_t stride_h_output,
    uint32_t stride_bz_scale,
    uint32_t stride_h_scale
) {
    constexpr uint32_t pack_size = 8;

    uint32_t head_id = blockIdx.x;
    uint32_t batch_id = blockIdx.y;
    uint32_t d_id = blockIdx.z;
    uint32_t thread_id = threadIdx.x;

    uint32_t num_threads = blockDim.x;
    uint32_t gmem_stride = num_threads * pack_size;
    uint32_t fp8_padded_num_tokens = (num_tokens + 15) / 16 * 16;
    uint32_t num_iters = fp8_padded_num_tokens / gmem_stride
                       + ((fp8_padded_num_tokens % gmem_stride) > thread_id * pack_size);

    const T* input_ptr_base = input + static_cast<size_t>(batch_id) * stride_bz_input
                            + static_cast<size_t>(head_id) * stride_h_input
                            + static_cast<size_t>(d_id) * stride_d_input
                            + thread_id * pack_size;
    int8_t* output_ptr_base = output + static_cast<size_t>(batch_id) * stride_bz_output
                            + static_cast<size_t>(head_id) * stride_h_output
                            + static_cast<size_t>(d_id) * stride_d_output
                            + thread_id * pack_size;

    T x_val[8];
    float x_val_float[8];
    uint32_t x_val_fp8[2];

    float max_val = -1e20f;
    float min_val = 1e20f;
    for (uint32_t i = 0; i < num_iters; ++i) {
        *reinterpret_cast<float4*>(&x_val[0]) =
            *reinterpret_cast<const float4*>(input_ptr_base + static_cast<size_t>(i) * gmem_stride);
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            float t = convert_to_float(x_val[j]);
            max_val = fmaxf(max_val, t);
            min_val = fminf(min_val, t);
        }
    }

    __shared__ float s_amax_val;
    float block_max = vllm::blockReduceMax(max_val);
    float block_min = vllm::blockReduceMin(min_val);
    if (thread_id == 0) {
        s_amax_val = fmaxf(fmaxf(fabsf(block_max), fabsf(block_min)), 1e-6f);
        scale[static_cast<size_t>(batch_id) * stride_bz_scale
            + static_cast<size_t>(head_id) * stride_h_scale + d_id] = s_amax_val / scale_max;
    }
    __syncthreads();

    float recp_scale = scale_max / s_amax_val;
    uint32_t padded_num_tokens = (num_tokens + pad_size - 1) / pad_size * pad_size;
    num_iters = padded_num_tokens / gmem_stride
              + ((padded_num_tokens % gmem_stride) > thread_id * pack_size);

    for (uint32_t i = 0; i < num_iters; ++i) {
        *reinterpret_cast<float4*>(&x_val[0]) =
            *reinterpret_cast<const float4*>(input_ptr_base + static_cast<size_t>(i) * gmem_stride);
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            x_val_float[j] = convert_to_float(x_val[j]) * recp_scale;
        }
        floatx4_to_e4m3x4(x_val_fp8, x_val_float, x_val_float + 2);
        floatx4_to_e4m3x4(x_val_fp8 + 1, x_val_float + 4, x_val_float + 6);
        *reinterpret_cast<uint2*>(output_ptr_base + static_cast<size_t>(i) * gmem_stride) =
            *reinterpret_cast<uint2*>(&x_val_fp8[0]);
    }
}

// Fused RMSNorm + 3D Split-Half RoPE + Per-Warp INT8 Quantize for Q (HEAD_DIM=128, WARP_Q=32).
// Grid: (n_q_scales, H, B), Block: 256 (8 warps, 4 tokens/warp).
// Reads Q directly from packed QKV (row_stride = 3 * H * 128, col_offset = 0) and writes
// directly to q_int8 + q_scale with zero BF16 q allocation or global round-trip!
__global__ void fused_rmsnorm_rope_quant_q_int8_d128_kernel(
    const nv_bfloat16* __restrict__ qkv,
    const nv_bfloat16* __restrict__ q_norm_w,
    const nv_bfloat16* __restrict__ cos_ptr,
    const nv_bfloat16* __restrict__ sin_ptr,
    int8_t* __restrict__ q_int8,
    float* __restrict__ q_scale,
    uint32_t S,
    uint32_t H,
    uint32_t qkv_row_stride,
    uint32_t n_q_scales,
    float eps
) {
    __shared__ float s_warp_max[8];
    __shared__ float s_amax;

    uint32_t bx = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;

    uint32_t j0 = lane;
    uint32_t j1 = lane + 32;
    float w0a = __bfloat162float(q_norm_w[j0]);
    float w1a = __bfloat162float(q_norm_w[j0 + 64]);
    float w0b = __bfloat162float(q_norm_w[j1]);
    float w1b = __bfloat162float(q_norm_w[j1 + 64]);

    float r0a[4], r1a[4], r0b[4], r1b[4];
    float local_max = 1e-7f;

    uint32_t base_tok = bx * 32 + warp * 4;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        uint32_t s = base_tok + it;
        if (s < S) {
            size_t x_base = (static_cast<size_t>(b) * S + s) * qkv_row_stride + static_cast<size_t>(h) * 128;
            size_t cs_base = static_cast<size_t>(s) * 128;
            float x0a = __bfloat162float(qkv[x_base + j0]);
            float x1a = __bfloat162float(qkv[x_base + j0 + 64]);
            float x0b = __bfloat162float(qkv[x_base + j1]);
            float x1b = __bfloat162float(qkv[x_base + j1 + 64]);

            float sum_sq = x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
            }
            float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

            float q0a = x0a * inv_rms * w0a;
            float q1a = x1a * inv_rms * w1a;
            float q0b = x0b * inv_rms * w0b;
            float q1b = x1b * inv_rms * w1b;

            float c0a = __bfloat162float(cos_ptr[cs_base + j0]);
            float s0a = __bfloat162float(sin_ptr[cs_base + j0]);
            float c0b = __bfloat162float(cos_ptr[cs_base + j1]);
            float s0b = __bfloat162float(sin_ptr[cs_base + j1]);

            r0a[it] = q0a * c0a - q1a * s0a;
            r1a[it] = q1a * c0a + q0a * s0a;
            r0b[it] = q0b * c0b - q1b * s0b;
            r1b[it] = q1b * c0b + q0b * s0b;

            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(r0a[it]), fabsf(r1a[it])),
                                               fmaxf(fabsf(r0b[it]), fabsf(r1b[it]))));
        } else {
            r0a[it] = 0.0f;
            r1a[it] = 0.0f;
            r0b[it] = 0.0f;
            r1b[it] = 0.0f;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    if (lane == 0) {
        s_warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_warp_max[lane] : 1e-7f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            w = fmaxf(w, __shfl_xor_sync(0xffffffff, w, off));
        }
        if (lane == 0) {
            s_amax = w;
            q_scale[(static_cast<size_t>(b) * H + h) * n_q_scales + bx] = w / 127.0f;
        }
    }
    __syncthreads();

    float inv_scale = 127.0f / s_amax;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        uint32_t s = base_tok + it;
        if (s < S) {
            size_t o_base = ((static_cast<size_t>(b) * S + s) * H + h) * 128;
            q_int8[o_base + j0] = float_to_int8_rn(r0a[it] * inv_scale);
            q_int8[o_base + j0 + 64] = float_to_int8_rn(r1a[it] * inv_scale);
            q_int8[o_base + j1] = float_to_int8_rn(r0b[it] * inv_scale);
            q_int8[o_base + j1 + 64] = float_to_int8_rn(r1b[it] * inv_scale);
        }
    }
}

// Fused RMSNorm + 3D Split-Half RoPE + Partial K-mean reduction for K (HEAD_DIM=128).
// Reads K directly from packed QKV (row_stride = 3 * H * 128, col_offset = H * 128),
// writes rotated BF16 K to sc.k_rot, and stores deterministic per-CTA partial sums in km_f32.
__global__ void fused_rmsnorm_rope_k_and_mean_d128_kernel(
    const nv_bfloat16* __restrict__ qkv,
    const nv_bfloat16* __restrict__ k_norm_w,
    const nv_bfloat16* __restrict__ cos_ptr,
    const nv_bfloat16* __restrict__ sin_ptr,
    nv_bfloat16* __restrict__ k_rot,
    float* __restrict__ km_f32,
    uint32_t S,
    uint32_t H,
    uint32_t n_k_tiles,
    uint32_t qkv_row_stride,
    uint32_t k_col_offset,
    float eps
) {
    __shared__ float s_sum[8][128];

    uint32_t bx = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;

    uint32_t j0 = lane;
    uint32_t j1 = lane + 32;
    float w0a = __bfloat162float(k_norm_w[j0]);
    float w1a = __bfloat162float(k_norm_w[j0 + 64]);
    float w0b = __bfloat162float(k_norm_w[j1]);
    float w1b = __bfloat162float(k_norm_w[j1 + 64]);

    float sum0a = 0.0f, sum1a = 0.0f, sum0b = 0.0f, sum1b = 0.0f;
    uint32_t base_tok = bx * 32 + warp * 4;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        uint32_t s = base_tok + it;
        if (s < S) {
            size_t x_base = (static_cast<size_t>(b) * S + s) * qkv_row_stride + k_col_offset + static_cast<size_t>(h) * 128;
            size_t o_base = ((static_cast<size_t>(b) * S + s) * H + h) * 128;
            size_t cs_base = static_cast<size_t>(s) * 128;

            float x0a = __bfloat162float(qkv[x_base + j0]);
            float x1a = __bfloat162float(qkv[x_base + j0 + 64]);
            float x0b = __bfloat162float(qkv[x_base + j1]);
            float x1b = __bfloat162float(qkv[x_base + j1 + 64]);

            float sum_sq = x0a * x0a + x1a * x1a + x0b * x0b + x1b * x1b;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
            }
            float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

            float q0a = x0a * inv_rms * w0a;
            float q1a = x1a * inv_rms * w1a;
            float q0b = x0b * inv_rms * w0b;
            float q1b = x1b * inv_rms * w1b;

            float c0a = __bfloat162float(cos_ptr[cs_base + j0]);
            float s0a = __bfloat162float(sin_ptr[cs_base + j0]);
            float c0b = __bfloat162float(cos_ptr[cs_base + j1]);
            float s0b = __bfloat162float(sin_ptr[cs_base + j1]);

            nv_bfloat16 y0a = __float2bfloat16(q0a * c0a - q1a * s0a);
            nv_bfloat16 y1a = __float2bfloat16(q1a * c0a + q0a * s0a);
            nv_bfloat16 y0b = __float2bfloat16(q0b * c0b - q1b * s0b);
            nv_bfloat16 y1b = __float2bfloat16(q1b * c0b + q0b * s0b);

            k_rot[o_base + j0] = y0a;
            k_rot[o_base + j0 + 64] = y1a;
            k_rot[o_base + j1] = y0b;
            k_rot[o_base + j1 + 64] = y1b;

            sum0a += __bfloat162float(y0a);
            sum1a += __bfloat162float(y1a);
            sum0b += __bfloat162float(y0b);
            sum1b += __bfloat162float(y1b);
        }
    }

    s_sum[warp][j0] = sum0a;
    s_sum[warp][j0 + 64] = sum1a;
    s_sum[warp][j1] = sum0b;
    s_sum[warp][j1 + 64] = sum1b;
    __syncthreads();

    if (warp < 4) {
        uint32_t d = warp * 32 + lane;
        float total = s_sum[0][d] + s_sum[1][d] + s_sum[2][d] + s_sum[3][d]
                    + s_sum[4][d] + s_sum[5][d] + s_sum[6][d] + s_sum[7][d];
        km_f32[((static_cast<size_t>(b) * H + h) * n_k_tiles + bx) * 128 + d] = total;
    }
}

__global__ void finalize_k_mean_bf16_kernel(
    const float* __restrict__ km_f32,
    nv_bfloat16* __restrict__ km_bf16,
    int n_elems,
    int n_k_tiles,
    float inv_s
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        int d = i & 127;
        int bh = i >> 7;
        float sum = 0.0f;
        size_t base = static_cast<size_t>(bh) * n_k_tiles * 128 + d;
        for (int t = 0; t < n_k_tiles; ++t) {
            sum += km_f32[base + static_cast<size_t>(t) * 128];
        }
        km_bf16[i] = __float2bfloat16_rn(sum * inv_s);
    }
}

}  // namespace sage_quant
