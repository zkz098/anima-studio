#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>

#include "sage_quant.cuh"
#include "qk_int_sv_f8_cuda_sm89.cuh"
#include "../anima_ops_api.h"

namespace {

struct SageScratch {
    std::mutex mu;
    nv_bfloat16* km = nullptr;
    size_t km_cap = 0;

    float* km_f32 = nullptr;
    size_t km_f32_cap = 0;

    nv_bfloat16* k_rot = nullptr;
    size_t k_rot_cap = 0;

    int8_t* q_int8 = nullptr;
    size_t q_int8_cap = 0;

    float* q_scale = nullptr;
    size_t q_scale_cap = 0;

    int8_t* k_int8 = nullptr;
    size_t k_int8_cap = 0;

    float* k_scale = nullptr;
    size_t k_scale_cap = 0;

    int8_t* v_fp8 = nullptr;
    size_t v_fp8_cap = 0;

    float* v_scale = nullptr;
    size_t v_scale_cap = 0;

    template <typename T> static bool ensure_buf(T** ptr, size_t* cap, size_t needed) {
        if (needed <= *cap && *ptr != nullptr) return true;
        if (*ptr != nullptr) {
            cudaFree(*ptr);
            *ptr = nullptr;
            *cap = 0;
        }
        size_t alloc = needed + (needed >> 2);
        if (cudaMalloc(reinterpret_cast<void**>(ptr), alloc * sizeof(T)) != cudaSuccess) {
            *ptr = nullptr;
            *cap = 0;
            return false;
        }
        *cap = alloc;
        return true;
    }

    bool ensure_all(size_t n_km, size_t n_q, size_t n_qs, size_t n_k, size_t n_ks, size_t n_vt, size_t n_vs) {
        return ensure_buf(&km, &km_cap, n_km) && ensure_buf(&q_int8, &q_int8_cap, n_q) &&
               ensure_buf(&q_scale, &q_scale_cap, n_qs) && ensure_buf(&k_int8, &k_int8_cap, n_k) &&
               ensure_buf(&k_scale, &k_scale_cap, n_ks) && ensure_buf(&v_fp8, &v_fp8_cap, n_vt) &&
               ensure_buf(&v_scale, &v_scale_cap, n_vs);
    }

    bool ensure_qkv_rope_extra(size_t n_km, size_t n_k) {
        return ensure_buf(&km_f32, &km_f32_cap, n_km) && ensure_buf(&k_rot, &k_rot_cap, n_k);
    }

    template <typename T> static void free_buf(T** ptr, size_t* cap) {
        if (*ptr != nullptr) {
            cudaFree(*ptr);
            *ptr = nullptr;
        }
        *cap = 0;
    }

    void release() {
        std::lock_guard<std::mutex> lock(mu);
        free_buf(&km, &km_cap);
        free_buf(&km_f32, &km_f32_cap);
        free_buf(&k_rot, &k_rot_cap);
        free_buf(&q_int8, &q_int8_cap);
        free_buf(&q_scale, &q_scale_cap);
        free_buf(&k_int8, &k_int8_cap);
        free_buf(&k_scale, &k_scale_cap);
        free_buf(&v_fp8, &v_fp8_cap);
        free_buf(&v_scale, &v_scale_cap);
    }
};

SageScratch& get_sage_scratch() {
    static SageScratch s;
    return s;
}

extern "C" void anima_sage_release_scratch() { get_sage_scratch().release(); }

template <uint32_t HEAD_DIM, bool IS_CAUSAL>
void launch_sage2pp_impl(const nv_bfloat16* q_ptr, const nv_bfloat16* k_ptr, const nv_bfloat16* v_ptr,
                         nv_bfloat16* o_ptr, SageScratch& sc, int B, int Sq, int Sk, int H, int H_k, int v_row_stride,
                         int v_col_offset, float sm_scale, cudaStream_t stream) {
    constexpr uint32_t CTA_Q = 128;
    constexpr uint32_t CTA_K = 64;
    constexpr uint32_t WARP_Q = 32;
    constexpr uint32_t WARP_K = 64;
    constexpr uint32_t Q_PACK = (WARP_Q * (HEAD_DIM / 8) + 1023) / 1024;
    constexpr uint32_t K_PACK = (CTA_K * (HEAD_DIM / 8) + 1023) / 1024;

    const uint32_t padded_k = (static_cast<uint32_t>(Sk) + CTA_K - 1) / CTA_K * CTA_K;
    const uint32_t n_q_scales = (static_cast<uint32_t>(Sq) + CTA_Q - 1) / CTA_Q * (CTA_Q / WARP_Q);
    const uint32_t n_k_scales = (static_cast<uint32_t>(Sk) + CTA_K - 1) / CTA_K;
    const uint32_t num_kv_groups = static_cast<uint32_t>(H / H_k);

    // 1. Parallel K mean for smooth_k: km[B, H_k, D]
    {
        dim3 grid(H_k, B);
        dim3 block(HEAD_DIM, 4);
        sage_quant::compute_k_mean_bshd_bf16_kernel<HEAD_DIM><<<grid, block, 0, stream>>>(k_ptr, sc.km, Sk, H_k);
    }

    // 2. Per-warp INT8 quantize Q (BLKQ=128, WARPQ=32) in NHD [B, Sq, H, D]
    {
        dim3 grid(n_q_scales, H, B);
        dim3 block(WARP_Q * (HEAD_DIM / 8) / Q_PACK);
        const uint32_t stride_h = HEAD_DIM;
        const uint32_t stride_seq = static_cast<uint32_t>(H) * HEAD_DIM;
        const uint32_t stride_bz = static_cast<uint32_t>(Sq) * stride_seq;
        sage_quant::QuantInt8Kernel<HEAD_DIM, WARP_Q, Q_PACK, false, nv_bfloat16><<<grid, block, 0, stream>>>(
            q_ptr, nullptr, sc.q_int8, sc.q_scale, static_cast<uint32_t>(Sq), stride_bz, stride_seq, stride_h, 0, 0,
            stride_bz, stride_seq, stride_h, static_cast<uint32_t>(H) * n_q_scales, n_q_scales);
    }

    // 3. Per-block INT8 quantize K with fused sub-mean (BLKK=64) in NHD [B, Sk, H_k, D]
    {
        dim3 grid(n_k_scales, H_k, B);
        dim3 block(CTA_K * (HEAD_DIM / 8) / K_PACK);
        const uint32_t stride_h = HEAD_DIM;
        const uint32_t stride_seq = static_cast<uint32_t>(H_k) * HEAD_DIM;
        const uint32_t stride_bz = static_cast<uint32_t>(Sk) * stride_seq;
        sage_quant::QuantInt8Kernel<HEAD_DIM, CTA_K, K_PACK, true, nv_bfloat16><<<grid, block, 0, stream>>>(
            k_ptr, sc.km, sc.k_int8, sc.k_scale, static_cast<uint32_t>(Sk), stride_bz, stride_seq, stride_h,
            static_cast<uint32_t>(H_k) * HEAD_DIM, HEAD_DIM, stride_bz, stride_seq, stride_h,
            static_cast<uint32_t>(H_k) * n_k_scales, n_k_scales);
    }

    // 4. Per-channel V scale directly from BSHD (scale_max = 2.25f for fp32+fp16 PV accumulator)
    {
        dim3 grid(H_k, B);
        dim3 block(HEAD_DIM, 4);
        sage_quant::compute_v_scale_bshd_bf16_kernel<HEAD_DIM><<<grid, block, 0, stream>>>(
            v_ptr + v_col_offset, sc.v_scale, Sk, H_k, static_cast<uint32_t>(v_row_stride), 2.25f);
    }

    // 5. Fused transpose + pad64 + permute + FP8 quantize V directly into sc.v_fp8 (zero BF16 v_t round-trip!)
    {
        dim3 grid(padded_k / CTA_K, H_k, B);
        dim3 block(CTA_K * (HEAD_DIM / 8));
        const uint32_t in_stride_seq = static_cast<uint32_t>(v_row_stride);
        const uint32_t in_stride_bz = static_cast<uint32_t>(Sk) * in_stride_seq;
        const uint32_t in_stride_h = HEAD_DIM;
        const uint32_t out_stride_h = padded_k;
        const uint32_t out_stride_d = static_cast<uint32_t>(H_k) * padded_k;
        const uint32_t out_stride_bz = HEAD_DIM * out_stride_d;
        sage_quant::TransposePadPermuteQuantFp8Kernel<HEAD_DIM, CTA_K, true, nv_bfloat16><<<grid, block, 0, stream>>>(
            v_ptr + v_col_offset, sc.v_scale, sc.v_fp8, static_cast<uint32_t>(Sk), in_stride_bz, in_stride_seq,
            in_stride_h, out_stride_bz, out_stride_d, out_stride_h, static_cast<uint32_t>(H_k));
    }

    // 6. SageAttention 2++ SM89/SM120 kernel: QK INT8 + PV FP8 with FP16 accumulator (inst_buf + fuse_v_scale)
    {
        constexpr MaskMode mask_mode = IS_CAUSAL ? MaskMode::kCausal : MaskMode::kNone;
        constexpr size_t smem_max =
            (CTA_Q * HEAD_DIM + CTA_K * HEAD_DIM + CTA_K * HEAD_DIM) > (CTA_Q * HEAD_DIM * sizeof(half))
                ? (CTA_Q * HEAD_DIM + CTA_K * HEAD_DIM + CTA_K * HEAD_DIM)
                : (CTA_Q * HEAD_DIM * sizeof(half));

        auto kernel_func =
            qk_int_sv_f8_attn_kernel<CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM, DataType::kInt8,
                                     QuantGranularity::kPerWarp, QuantGranularity::kPerWarp, float, true, nv_bfloat16,
                                     ComputeUnit::kCudaCore, mask_mode, false, true, false, true>;
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_max));
            attr_set = true;
        }

        dim3 grid((static_cast<uint32_t>(Sq) + CTA_Q - 1) / CTA_Q, H, B);
        dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));

        const uint32_t q_stride_h = HEAD_DIM;
        const uint32_t q_stride_seq = static_cast<uint32_t>(H) * HEAD_DIM;
        const uint32_t q_stride_bz = static_cast<uint32_t>(Sq) * q_stride_seq;
        const uint32_t k_stride_h = HEAD_DIM;
        const uint32_t k_stride_seq = static_cast<uint32_t>(H_k) * HEAD_DIM;
        const uint32_t k_stride_bz = static_cast<uint32_t>(Sk) * k_stride_seq;
        const uint32_t v_stride_h = padded_k;
        const uint32_t v_stride_d = static_cast<uint32_t>(H_k) * padded_k;
        const uint32_t v_stride_bz = HEAD_DIM * v_stride_d;

        kernel_func<<<grid, block, smem_max, stream>>>(
            sc.q_int8, sc.k_int8, sc.v_fp8, o_ptr, nullptr, sc.q_scale, sc.k_scale, sc.v_scale, nullptr,
            static_cast<uint32_t>(Sq), static_cast<uint32_t>(Sk), num_kv_groups, q_stride_bz, q_stride_seq, q_stride_h,
            k_stride_bz, k_stride_seq, k_stride_h, v_stride_bz, v_stride_h, v_stride_d, q_stride_bz, q_stride_seq,
            q_stride_h, sm_scale);
    }
}

} // namespace

extern "C" int anima_sage2pp_bshd_bf16(const void* q_ptr, const void* k_ptr, const void* v_ptr, void* o_ptr, int B,
                                       int Sq, int Sk, int H, int H_k, int D, int v_row_stride, int v_col_offset,
                                       float sm_scale, int is_causal, void* stream_ptr) {
    if ((D != 64 && D != 128) || B <= 0 || Sq <= 0 || Sk <= 0 || H <= 0 || H_k <= 0 || (H % H_k) != 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    SageScratch& sc = get_sage_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);

    const size_t padded_k = (static_cast<size_t>(Sk) + 63) / 64 * 64;
    const size_t n_q_scales = (static_cast<size_t>(Sq) + 127) / 128 * 4;
    const size_t n_k_scales = (static_cast<size_t>(Sk) + 63) / 64;

    if (!sc.ensure_all(static_cast<size_t>(B) * H_k * D, static_cast<size_t>(B) * Sq * H * D,
                       static_cast<size_t>(B) * H * n_q_scales, static_cast<size_t>(B) * Sk * H_k * D,
                       static_cast<size_t>(B) * H_k * n_k_scales, static_cast<size_t>(B) * H_k * D * padded_k,
                       static_cast<size_t>(B) * H_k * D)) {
        return -2;
    }

    const auto* qp = reinterpret_cast<const nv_bfloat16*>(q_ptr);
    const auto* kp = reinterpret_cast<const nv_bfloat16*>(k_ptr);
    const auto* vp = reinterpret_cast<const nv_bfloat16*>(v_ptr);
    auto* op = reinterpret_cast<nv_bfloat16*>(o_ptr);

    if (D == 128 && !is_causal) {
        launch_sage2pp_impl<128, false>(qp, kp, vp, op, sc, B, Sq, Sk, H, H_k, v_row_stride, v_col_offset, sm_scale,
                                        stream);
    } else if (D == 128 && is_causal) {
        launch_sage2pp_impl<128, true>(qp, kp, vp, op, sc, B, Sq, Sk, H, H_k, v_row_stride, v_col_offset, sm_scale,
                                       stream);
    } else if (D == 64 && !is_causal) {
        launch_sage2pp_impl<64, false>(qp, kp, vp, op, sc, B, Sq, Sk, H, H_k, v_row_stride, v_col_offset, sm_scale,
                                       stream);
    } else {
        launch_sage2pp_impl<64, true>(qp, kp, vp, op, sc, B, Sq, Sk, H, H_k, v_row_stride, v_col_offset, sm_scale,
                                      stream);
    }

    return static_cast<int>(cudaGetLastError());
}

extern "C" int anima_sage2pp_qkv_rope_bshd_bf16(const void* qkv_ptr, const void* q_norm_w, const void* k_norm_w,
                                                const void* cos_ptr, const void* sin_ptr, void* o_ptr, int B, int S,
                                                int H, int D, float eps, float sm_scale, void* stream_ptr) {
    if (D != 128 || B <= 0 || S <= 0 || H <= 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    SageScratch& sc = get_sage_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);

    const size_t padded_k = (static_cast<size_t>(S) + 63) / 64 * 64;
    const size_t n_q_scales = (static_cast<size_t>(S) + 127) / 128 * 4;
    const size_t n_k_scales = (static_cast<size_t>(S) + 63) / 64;
    const size_t n_km = static_cast<size_t>(B) * H * 128;
    const size_t n_tok = static_cast<size_t>(B) * S * H * 128;
    const uint32_t n_k_tiles = (static_cast<uint32_t>(S) + 31) / 32;

    if (!sc.ensure_all(n_km, n_tok, static_cast<size_t>(B) * H * n_q_scales, n_tok,
                       static_cast<size_t>(B) * H * n_k_scales, static_cast<size_t>(B) * H * 128 * padded_k, n_km) ||
        !sc.ensure_qkv_rope_extra(n_km * n_k_tiles, n_tok)) {
        return -2;
    }

    constexpr uint32_t CTA_Q = 128;
    constexpr uint32_t CTA_K = 64;
    constexpr uint32_t WARP_Q = 32;
    constexpr uint32_t WARP_K = 64;
    constexpr uint32_t HEAD_DIM = 128;
    constexpr uint32_t K_PACK = (CTA_K * (HEAD_DIM / 8) + 1023) / 1024;

    const uint32_t inner = static_cast<uint32_t>(H) * HEAD_DIM;
    const uint32_t qkv_row_stride = 3 * inner;

    const auto* qkvp = reinterpret_cast<const nv_bfloat16*>(qkv_ptr);
    const auto* qnw = reinterpret_cast<const nv_bfloat16*>(q_norm_w);
    const auto* knw = reinterpret_cast<const nv_bfloat16*>(k_norm_w);
    const auto* cp = reinterpret_cast<const nv_bfloat16*>(cos_ptr);
    const auto* sp = reinterpret_cast<const nv_bfloat16*>(sin_ptr);
    auto* op = reinterpret_cast<nv_bfloat16*>(o_ptr);

    // 1. Fused RMSNorm + RoPE + Per-Warp INT8 Quantize for Q directly from packed QKV
    {
        dim3 grid(static_cast<uint32_t>(n_q_scales), H, B);
        sage_quant::fused_rmsnorm_rope_quant_q_int8_d128_kernel<<<grid, 256, 0, stream>>>(
            qkvp, qnw, cp, sp, sc.q_int8, sc.q_scale, static_cast<uint32_t>(S), static_cast<uint32_t>(H),
            qkv_row_stride, static_cast<uint32_t>(n_q_scales), eps);
    }

    // 2. Fused RMSNorm + RoPE + Deterministic per-CTA partial K-mean reduction for K directly from packed QKV
    {
        dim3 grid(n_k_tiles, H, B);
        sage_quant::fused_rmsnorm_rope_k_and_mean_d128_kernel<<<grid, 256, 0, stream>>>(
            qkvp, knw, cp, sp, sc.k_rot, sc.km_f32, static_cast<uint32_t>(S), static_cast<uint32_t>(H), n_k_tiles,
            qkv_row_stride, inner, eps);
    }

    // 3. Deterministically sum partial K means -> sc.km BF16
    {
        int n = static_cast<int>(n_km);
        int blocks = (n + 255) / 256;
        sage_quant::finalize_k_mean_bf16_kernel<<<blocks, 256, 0, stream>>>(
            sc.km_f32, sc.km, n, static_cast<int>(n_k_tiles), 1.0f / static_cast<float>(S));
    }

    // 5. Quantize K from sc.k_rot using sc.km
    {
        dim3 grid(static_cast<uint32_t>(n_k_scales), H, B);
        dim3 block(CTA_K * (HEAD_DIM / 8) / K_PACK);
        const uint32_t stride_h = HEAD_DIM;
        const uint32_t stride_seq = inner;
        const uint32_t stride_bz = static_cast<uint32_t>(S) * stride_seq;
        sage_quant::QuantInt8Kernel<HEAD_DIM, CTA_K, K_PACK, true, nv_bfloat16><<<grid, block, 0, stream>>>(
            sc.k_rot, sc.km, sc.k_int8, sc.k_scale, static_cast<uint32_t>(S), stride_bz, stride_seq, stride_h, inner,
            HEAD_DIM, stride_bz, stride_seq, stride_h, static_cast<uint32_t>(H) * static_cast<uint32_t>(n_k_scales),
            static_cast<uint32_t>(n_k_scales));
    }

    // 6. Per-channel V scale directly from packed QKV
    {
        dim3 grid(H, B);
        dim3 block(HEAD_DIM, 4);
        sage_quant::compute_v_scale_bshd_bf16_kernel<HEAD_DIM>
            <<<grid, block, 0, stream>>>(qkvp + 2 * inner, sc.v_scale, S, H, qkv_row_stride, 2.25f);
    }

    // 7. Fused transpose + pad64 + permute + FP8 quantize V directly from packed QKV
    {
        dim3 grid(static_cast<uint32_t>(padded_k) / CTA_K, H, B);
        dim3 block(CTA_K * (HEAD_DIM / 8));
        const uint32_t in_stride_seq = qkv_row_stride;
        const uint32_t in_stride_bz = static_cast<uint32_t>(S) * in_stride_seq;
        const uint32_t in_stride_h = HEAD_DIM;
        const uint32_t out_stride_h = static_cast<uint32_t>(padded_k);
        const uint32_t out_stride_d = static_cast<uint32_t>(H) * static_cast<uint32_t>(padded_k);
        const uint32_t out_stride_bz = HEAD_DIM * out_stride_d;
        sage_quant::TransposePadPermuteQuantFp8Kernel<HEAD_DIM, CTA_K, true, nv_bfloat16><<<grid, block, 0, stream>>>(
            qkvp + 2 * inner, sc.v_scale, sc.v_fp8, static_cast<uint32_t>(S), in_stride_bz, in_stride_seq, in_stride_h,
            out_stride_bz, out_stride_d, out_stride_h, static_cast<uint32_t>(H));
    }

    // 8. SageAttention 2++ SM89/SM120 kernel
    {
        constexpr size_t smem_max =
            (CTA_Q * HEAD_DIM + CTA_K * HEAD_DIM + CTA_K * HEAD_DIM) > (CTA_Q * HEAD_DIM * sizeof(half))
                ? (CTA_Q * HEAD_DIM + CTA_K * HEAD_DIM + CTA_K * HEAD_DIM)
                : (CTA_Q * HEAD_DIM * sizeof(half));

        auto kernel_func =
            qk_int_sv_f8_attn_kernel<CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM, DataType::kInt8,
                                     QuantGranularity::kPerWarp, QuantGranularity::kPerWarp, float, true, nv_bfloat16,
                                     ComputeUnit::kCudaCore, MaskMode::kNone, false, true, false, true>;
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_max));
            attr_set = true;
        }

        dim3 grid((static_cast<uint32_t>(S) + CTA_Q - 1) / CTA_Q, H, B);
        dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));

        const uint32_t q_stride_h = HEAD_DIM;
        const uint32_t q_stride_seq = inner;
        const uint32_t q_stride_bz = static_cast<uint32_t>(S) * q_stride_seq;
        const uint32_t v_stride_h = static_cast<uint32_t>(padded_k);
        const uint32_t v_stride_d = static_cast<uint32_t>(H) * static_cast<uint32_t>(padded_k);
        const uint32_t v_stride_bz = HEAD_DIM * v_stride_d;

        kernel_func<<<grid, block, smem_max, stream>>>(
            sc.q_int8, sc.k_int8, sc.v_fp8, op, nullptr, sc.q_scale, sc.k_scale, sc.v_scale, nullptr,
            static_cast<uint32_t>(S), static_cast<uint32_t>(S), 1, q_stride_bz, q_stride_seq, q_stride_h, q_stride_bz,
            q_stride_seq, q_stride_h, v_stride_bz, v_stride_h, v_stride_d, q_stride_bz, q_stride_seq, q_stride_h,
            sm_scale);
    }

    return static_cast<int>(cudaGetLastError());
}
