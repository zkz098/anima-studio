#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>

#include "flash.h"
#include "static_switch.h"
#include "../anima_ops_api.h"

namespace {

inline int round_multiple(int x, int m) { return ((x + m - 1) / m) * m; }

std::mutex g_lse_mutex;
void* g_lse_buf = nullptr;
size_t g_lse_cap = 0;

void* ensure_lse_buffer(size_t required_bytes, cudaError_t* out_err) {
    std::lock_guard<std::mutex> lock(g_lse_mutex);
    if (required_bytes <= g_lse_cap && g_lse_buf != nullptr) {
        *out_err = cudaSuccess;
        return g_lse_buf;
    }
    void* new_buf = nullptr;
    size_t alloc_bytes = required_bytes < (1 << 20) ? (1 << 20) : required_bytes;
    cudaError_t err = cudaMalloc(&new_buf, alloc_bytes);
    if (err != cudaSuccess) {
        *out_err = err;
        return nullptr;
    }
    if (g_lse_buf != nullptr) {
        cudaFree(g_lse_buf);
    }
    g_lse_buf = new_buf;
    g_lse_cap = alloc_bytes;
    *out_err = cudaSuccess;
    return g_lse_buf;
}

} // namespace

extern "C" int anima_fa2_bf16(const void* q_ptr, const void* k_ptr, const void* v_ptr, void* o_ptr, int b, int h,
                              int h_k, int seqlen_q, int seqlen_k, int d, uint32_t q_batch_stride,
                              uint32_t k_batch_stride, uint32_t v_batch_stride, uint32_t o_batch_stride,
                              uint32_t q_row_stride, uint32_t k_row_stride, uint32_t v_row_stride,
                              uint32_t o_row_stride, uint32_t q_head_stride, uint32_t k_head_stride,
                              uint32_t v_head_stride, uint32_t o_head_stride, float softmax_scale, int is_causal,
                              void* stream_ptr) {
    if ((d != 64 && d != 128) || b <= 0 || h <= 0 || h_k <= 0 || (h % h_k) != 0) {
        return -1;
    }

    const int seqlen_q_rounded = round_multiple(seqlen_q, 128);
    const int seqlen_k_rounded = round_multiple(seqlen_k, 128);
    const int d_rounded = round_multiple(d, 8);

    const size_t lse_bytes =
        static_cast<size_t>(b) * static_cast<size_t>(h) * static_cast<size_t>(seqlen_q_rounded) * sizeof(float);
    cudaError_t alloc_err = cudaSuccess;
    void* lse_ptr = ensure_lse_buffer(lse_bytes, &alloc_err);
    if (alloc_err != cudaSuccess || lse_ptr == nullptr) {
        return static_cast<int>(alloc_err);
    }

    Flash_fwd_params params;
    std::memset(&params, 0, sizeof(params));

    params.q_ptr = const_cast<void*>(q_ptr);
    params.k_ptr = const_cast<void*>(k_ptr);
    params.v_ptr = const_cast<void*>(v_ptr);
    params.o_ptr = o_ptr;

    params.softmax_lse_ptr = lse_ptr;
    params.alibi_slopes_ptr = nullptr;
    params.alibi_slopes_batch_stride = 0;

    // All strides are in elements, not bytes.
    params.q_batch_stride = q_batch_stride;
    params.k_batch_stride = k_batch_stride;
    params.v_batch_stride = v_batch_stride;
    params.o_batch_stride = o_batch_stride;

    params.q_row_stride = q_row_stride;
    params.k_row_stride = k_row_stride;
    params.v_row_stride = v_row_stride;
    params.o_row_stride = o_row_stride;

    params.q_head_stride = q_head_stride;
    params.k_head_stride = k_head_stride;
    params.v_head_stride = v_head_stride;
    params.o_head_stride = o_head_stride;

    params.b = b;
    params.h = h;
    params.h_k = h_k;
    params.h_h_k_ratio = h / h_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = seqlen_q_rounded;
    params.seqlen_k_rounded = seqlen_k_rounded;
    params.d = d;
    params.d_rounded = d_rounded;

    params.softcap = 0.0f;
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = softmax_scale * static_cast<float>(M_LOG2E);

    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    params.scale_softmax_rp_dropout = softmax_scale;

    params.is_bf16 = true;
    params.is_causal = (is_causal != 0);
    params.window_size_left = -1;
    params.window_size_right = (is_causal != 0) ? 0 : -1;

    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;
    params.unpadded_lse = false;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (d == 64 && !params.is_causal) {
        run_mha_fwd_<cutlass::bfloat16_t, 64, false>(params, stream);
    } else if (d == 64 && params.is_causal) {
        run_mha_fwd_<cutlass::bfloat16_t, 64, true>(params, stream);
    } else if (d == 128 && !params.is_causal) {
        run_mha_fwd_<cutlass::bfloat16_t, 128, false>(params, stream);
    } else if (d == 128 && params.is_causal) {
        run_mha_fwd_<cutlass::bfloat16_t, 128, true>(params, stream);
    } else {
        return -1;
    }

    return static_cast<int>(cudaGetLastError());
}
