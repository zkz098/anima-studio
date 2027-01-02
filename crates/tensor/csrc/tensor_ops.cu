#include "tensor_ops.h"
#include "tensor_ops_common.cuh"

#include <math.h>

namespace {

constexpr int MAX_RANK = 8;

struct StridedDesc {
    int64_t dims[MAX_RANK];
    int64_t strides[MAX_RANK];
    int64_t offset;
    int rank;
};

struct BcastDesc {
    int64_t dims[MAX_RANK];
    int64_t a_strides[MAX_RANK];
    int64_t b_strides[MAX_RANK];
    int rank;
};

__device__ __forceinline__ float apply_unary(float x, int op) {
    switch (op) {
    case 0: // SiLU
        return x / (1.0f + __expf(-x));
    case 1: // Sigmoid
        return 1.0f / (1.0f + __expf(-x));
    case 2: // GeLU (tanh approximation)
    {
        constexpr float kBeta = 0.7978845608028654f;
        float inner = kBeta * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanhf(inner));
    }
    case 3: // Tanh
        return tanhf(x);
    case 4: // ReLU
        return x > 0.0f ? x : 0.0f;
    case 5: // Exp
        return expf(x);
    case 6: // Sqrt
        return sqrtf(x);
    case 7: // Abs
        return fabsf(x);
    case 8: // Neg
        return -x;
    default:
        return x;
    }
}

__device__ __forceinline__ float apply_binary(float a, float b, int op) {
    switch (op) {
    case 0:
        return a + b;
    case 1:
        return a - b;
    case 2:
        return a * b;
    case 3:
        return a / b;
    default:
        return a;
    }
}

__global__ void contiguous_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int elem_bytes,
                                  StridedDesc desc, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    size_t rem = idx;
    int64_t src_elem = desc.offset;
    for (int d = desc.rank - 1; d >= 0; --d) {
        int64_t dim = desc.dims[d];
        int64_t coord = static_cast<int64_t>(rem % static_cast<size_t>(dim));
        rem /= static_cast<size_t>(dim);
        src_elem += coord * desc.strides[d];
    }
    const uint8_t* sp = src + src_elem * elem_bytes;
    uint8_t* dp = dst + idx * elem_bytes;
    if (elem_bytes == 4) {
        *reinterpret_cast<uint32_t*>(dp) = *reinterpret_cast<const uint32_t*>(sp);
    } else if (elem_bytes == 2) {
        *reinterpret_cast<uint16_t*>(dp) = *reinterpret_cast<const uint16_t*>(sp);
    } else if (elem_bytes == 8) {
        *reinterpret_cast<uint64_t*>(dp) = *reinterpret_cast<const uint64_t*>(sp);
    } else {
        for (int i = 0; i < elem_bytes; ++i) {
            dp[i] = sp[i];
        }
    }
}

template <typename SrcT, typename DstT>
__global__ void cast_kernel(const SrcT* __restrict__ src, DstT* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_f32<DstT>(to_f32(src[idx]));
    }
}

__global__ void cat_copy_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t outer,
                                int64_t src_inner_bytes, int64_t dst_inner_bytes, int64_t dst_offset_bytes) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(outer) * static_cast<size_t>(src_inner_bytes);
    if (idx >= total) {
        return;
    }
    int64_t o = static_cast<int64_t>(idx) / src_inner_bytes;
    int64_t i = static_cast<int64_t>(idx) % src_inner_bytes;
    dst[o * dst_inner_bytes + dst_offset_bytes + i] = src[idx];
}

__global__ void index_select_kernel(const uint8_t* __restrict__ table, const void* __restrict__ indices,
                                    uint8_t* __restrict__ out, int idx_dtype, int elem_bytes, int64_t num_indices,
                                    int64_t row_bytes, int64_t vocab_size) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_elems = static_cast<size_t>(num_indices) * static_cast<size_t>(row_bytes);
    if (tid >= total_elems) {
        return;
    }
    (void)elem_bytes;
    int64_t out_row = static_cast<int64_t>(tid) / row_bytes;
    int64_t col_byte = static_cast<int64_t>(tid) % row_bytes;
    int64_t src_row = 0;
    if (idx_dtype == 0) {
        src_row = static_cast<int64_t>(static_cast<const int32_t*>(indices)[out_row]);
    } else if (idx_dtype == 1) {
        src_row = static_cast<int64_t>(static_cast<const uint32_t*>(indices)[out_row]);
    } else {
        src_row = static_cast<const int64_t*>(indices)[out_row];
    }
    if (src_row < 0) {
        src_row += vocab_size;
    }
    out[tid] = (src_row >= 0 && src_row < vocab_size) ? table[src_row * row_bytes + col_byte] : 0;
}

template <typename T>
__global__ void binary_bcast_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, int op,
                                    BcastDesc desc, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    size_t rem = idx;
    int64_t oa = 0;
    int64_t ob = 0;
    for (int d = desc.rank - 1; d >= 0; --d) {
        int64_t dim = desc.dims[d];
        int64_t coord = static_cast<int64_t>(rem % static_cast<size_t>(dim));
        rem /= static_cast<size_t>(dim);
        oa += coord * desc.a_strides[d];
        ob += coord * desc.b_strides[d];
    }
    out[idx] = from_f32<T>(apply_binary(to_f32(a[oa]), to_f32(b[ob]), op));
}

template <typename T>
__global__ void affine_kernel(const T* __restrict__ x, T* __restrict__ out, float scale, float bias, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = from_f32<T>(to_f32(x[idx]) * scale + bias);
    }
}

template <typename T> __global__ void unary_kernel(const T* __restrict__ x, T* __restrict__ out, int op, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = from_f32<T>(apply_unary(to_f32(x[idx]), op));
    }
}

template <typename T>
__global__ void clamp_kernel(const T* __restrict__ x, T* __restrict__ out, float min_v, float max_v, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = to_f32(x[idx]);
        v = v < min_v ? min_v : (v > max_v ? max_v : v);
        out[idx] = from_f32<T>(v);
    }
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (lane < num_warps) ? smem[lane] : -FLT_MAX;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
        }
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (lane < num_warps) ? smem[lane] : FLT_MAX;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fminf(val, __shfl_xor_sync(0xffffffff, val, offset));
        }
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    return smem[0];
}

template <typename T> __global__ void softmax_last_dim_kernel(const T* __restrict__ x, T* __restrict__ out, int cols) {
    int row = blockIdx.x;
    const T* xr = x + static_cast<size_t>(row) * cols;
    T* outr = out + static_cast<size_t>(row) * cols;
    float local_max = -FLT_MAX;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, to_f32(xr[c]));
    }
    float row_max = block_reduce_max(local_max);
    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_sum += __expf(to_f32(xr[c]) - row_max);
    }
    float inv_sum = 1.0f / block_reduce_sum(local_sum);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        outr[c] = from_f32<T>(__expf(to_f32(xr[c]) - row_max) * inv_sum);
    }
}

template <typename T>
__global__ void reduce_last_dim_kernel(const T* __restrict__ x, T* __restrict__ out, int op, int cols) {
    int row = blockIdx.x;
    const T* xr = x + static_cast<size_t>(row) * cols;
    float acc = (op == 2) ? -FLT_MAX : (op == 3 ? FLT_MAX : 0.0f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32(xr[c]);
        if (op == 2) {
            acc = fmaxf(acc, v);
        } else if (op == 3) {
            acc = fminf(acc, v);
        } else {
            acc += v;
        }
    }
    float res = 0.0f;
    if (op == 2) {
        res = block_reduce_max(acc);
    } else if (op == 3) {
        res = block_reduce_min(acc);
    } else {
        res = block_reduce_sum(acc);
        if (op == 1) {
            res /= static_cast<float>(cols);
        }
    }
    if (threadIdx.x == 0) {
        out[row] = from_f32<T>(res);
    }
}

} // namespace

extern "C" {

int anima_op_contiguous(const void* src, void* dst, int elem_bytes, int rank, const int64_t* dims,
                        const int64_t* strides, int64_t offset_elems, size_t total_elems, void* stream_ptr) {
    if (total_elems == 0) {
        return 0;
    }
    if (rank < 0 || rank > MAX_RANK || elem_bytes <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    StridedDesc desc{};
    desc.rank = rank;
    desc.offset = offset_elems;
    for (int i = 0; i < rank; ++i) {
        desc.dims[i] = dims[i];
        desc.strides[i] = strides[i];
    }
    int blocks = static_cast<int>((total_elems + 255) / 256);
    contiguous_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), elem_bytes, desc, total_elems);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_cast(const void* src, void* dst, int src_dtype, int dst_dtype, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blocks = static_cast<int>((n + 255) / 256);
    if (src_dtype == 0 && dst_dtype == 1) {
        cast_kernel<float, __half>
            <<<blocks, 256, 0, stream>>>(static_cast<const float*>(src), static_cast<__half*>(dst), n);
    } else if (src_dtype == 0 && dst_dtype == 2) {
        cast_kernel<float, __nv_bfloat16>
            <<<blocks, 256, 0, stream>>>(static_cast<const float*>(src), static_cast<__nv_bfloat16*>(dst), n);
    } else if (src_dtype == 1 && dst_dtype == 0) {
        cast_kernel<__half, float>
            <<<blocks, 256, 0, stream>>>(static_cast<const __half*>(src), static_cast<float*>(dst), n);
    } else if (src_dtype == 1 && dst_dtype == 2) {
        cast_kernel<__half, __nv_bfloat16>
            <<<blocks, 256, 0, stream>>>(static_cast<const __half*>(src), static_cast<__nv_bfloat16*>(dst), n);
    } else if (src_dtype == 2 && dst_dtype == 0) {
        cast_kernel<__nv_bfloat16, float>
            <<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(src), static_cast<float*>(dst), n);
    } else if (src_dtype == 2 && dst_dtype == 1) {
        cast_kernel<__nv_bfloat16, __half>
            <<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), n);
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

int anima_op_cat_copy(const void* src, void* dst, int64_t outer, int64_t src_inner_bytes, int64_t dst_inner_bytes,
                      int64_t dst_offset_bytes, void* stream_ptr) {
    size_t total = static_cast<size_t>(outer) * static_cast<size_t>(src_inner_bytes);
    if (total == 0) {
        return 0;
    }
    int blocks = static_cast<int>((total + 255) / 256);
    cat_copy_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), outer, src_inner_bytes, dst_inner_bytes,
        dst_offset_bytes);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_index_select(const void* table, const void* indices, void* out, int idx_dtype, int elem_bytes,
                          int64_t num_indices, int64_t row_elems, int64_t vocab_size, void* stream_ptr) {
    int64_t row_bytes = row_elems * elem_bytes;
    size_t total = static_cast<size_t>(num_indices) * static_cast<size_t>(row_bytes);
    if (total == 0) {
        return 0;
    }
    int blocks = static_cast<int>((total + 255) / 256);
    index_select_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const uint8_t*>(table), indices, static_cast<uint8_t*>(out), idx_dtype, elem_bytes, num_indices,
        row_bytes, vocab_size);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_binary_bf16(const void* a, const void* b, void* out, int opcode, int rank, const int64_t* out_dims,
                         const int64_t* a_strides, const int64_t* b_strides, size_t total_elems, void* stream_ptr) {
    if (total_elems == 0) {
        return 0;
    }
    if (rank < 0 || rank > MAX_RANK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    BcastDesc desc{};
    desc.rank = rank;
    for (int i = 0; i < rank; ++i) {
        desc.dims[i] = out_dims[i];
        desc.a_strides[i] = a_strides[i];
        desc.b_strides[i] = b_strides[i];
    }
    int blocks = static_cast<int>((total_elems + 255) / 256);
    binary_bcast_kernel<__nv_bfloat16><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(out),
        opcode, desc, total_elems);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_binary_f32(const void* a, const void* b, void* out, int opcode, int rank, const int64_t* out_dims,
                        const int64_t* a_strides, const int64_t* b_strides, size_t total_elems, void* stream_ptr) {
    if (total_elems == 0) {
        return 0;
    }
    if (rank < 0 || rank > MAX_RANK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    BcastDesc desc{};
    desc.rank = rank;
    for (int i = 0; i < rank; ++i) {
        desc.dims[i] = out_dims[i];
        desc.a_strides[i] = a_strides[i];
        desc.b_strides[i] = b_strides[i];
    }
    int blocks = static_cast<int>((total_elems + 255) / 256);
    binary_bcast_kernel<float><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out), opcode, desc,
        total_elems);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_affine_bf16(const void* x, void* out, float scale, float bias, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    int blocks = static_cast<int>((n + 255) / 256);
    affine_kernel<__nv_bfloat16><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), scale, bias, n);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_affine_f32(const void* x, void* out, float scale, float bias, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    int blocks = static_cast<int>((n + 255) / 256);
    affine_kernel<float><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<float*>(out), scale, bias, n);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_unary_bf16(const void* x, void* out, int opcode, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    int blocks = static_cast<int>((n + 255) / 256);
    unary_kernel<__nv_bfloat16><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), opcode, n);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_unary_f32(const void* x, void* out, int opcode, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    int blocks = static_cast<int>((n + 255) / 256);
    unary_kernel<float><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<float*>(out), opcode, n);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_clamp_bf16(const void* x, void* out, float min_v, float max_v, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    int blocks = static_cast<int>((n + 255) / 256);
    clamp_kernel<__nv_bfloat16><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), min_v, max_v, n);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_clamp_f32(const void* x, void* out, float min_v, float max_v, size_t n, void* stream_ptr) {
    if (n == 0) {
        return 0;
    }
    int blocks = static_cast<int>((n + 255) / 256);
    clamp_kernel<float><<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<float*>(out), min_v, max_v, n);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_softmax_last_dim_bf16(const void* x, void* out, int rows, int cols, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    int threads = pick_block_threads(cols);
    softmax_last_dim_kernel<__nv_bfloat16><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), cols);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_softmax_last_dim_f32(const void* x, void* out, int rows, int cols, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    int threads = pick_block_threads(cols);
    softmax_last_dim_kernel<float><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<float*>(out), cols);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_reduce_last_dim_bf16(const void* x, void* out, int opcode, int rows, int cols, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    int threads = pick_block_threads(cols);
    reduce_last_dim_kernel<__nv_bfloat16><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), opcode, cols);
    return static_cast<int>(cudaGetLastError());
}

int anima_op_reduce_last_dim_f32(const void* x, void* out, int opcode, int rows, int cols, void* stream_ptr) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    int threads = pick_block_threads(cols);
    reduce_last_dim_kernel<float><<<rows, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const float*>(x), static_cast<float*>(out), opcode, cols);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
