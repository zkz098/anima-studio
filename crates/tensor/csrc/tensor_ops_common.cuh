#ifndef ANIMA_TENSOR_OPS_COMMON_CUH
#define ANIMA_TENSOR_OPS_COMMON_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <float.h>

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (lane < num_warps) ? smem[lane] : 0.0f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffff, val, offset);
        }
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    return smem[0];
}

inline int pick_block_threads(int cols) {
    if (cols <= 64) {
        return 64;
    }
    if (cols <= 128) {
        return 128;
    }
    return 256;
}

#endif // ANIMA_TENSOR_OPS_COMMON_CUH
