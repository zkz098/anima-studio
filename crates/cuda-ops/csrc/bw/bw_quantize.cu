#include "bw_common.cuh"

namespace {

__constant__ float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__constant__ float kScale2Mults[5] = {0.85f, 0.92f, 1.00f, 1.06f, 1.12f};

struct QuantScratch {
    std::mutex mu;
    float* amax_buf = nullptr;
    double* s2_sse = nullptr;

    bool ensure_init() {
        if (!amax_buf && cudaMalloc(&amax_buf, sizeof(float)) != cudaSuccess) {
            amax_buf = nullptr;
            return false;
        }
        if (!s2_sse && cudaMalloc(&s2_sse, 5 * sizeof(double)) != cudaSuccess) {
            s2_sse = nullptr;
            return false;
        }
        return true;
    }
};

QuantScratch& quant_scratch() {
    static QuantScratch s;
    return s;
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f;
    *reinterpret_cast<uint8_t*>(&f) = b;
    return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1_code(float v) {
    if (isnan(v)) return 0u;
    float a = fabsf(v);
    uint8_t mag = static_cast<uint8_t>(a > 0.25f) + static_cast<uint8_t>(a >= 0.75f) + static_cast<uint8_t>(a > 1.25f) +
                  static_cast<uint8_t>(a >= 1.75f) + static_cast<uint8_t>(a > 2.5f) + static_cast<uint8_t>(a >= 3.5f) +
                  static_cast<uint8_t>(a > 5.0f);
    return (signbit(v) && mag != 0u) ? static_cast<uint8_t>(0x08u | mag) : mag;
}

__device__ __forceinline__ unsigned int half_warp_mask() {
    return ((threadIdx.x & 16) == 0) ? 0x0000ffffu : 0xffff0000u;
}

__device__ __forceinline__ float half_warp_reduce_max(float v) {
    unsigned int mask = half_warp_mask();
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, offset));
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    unsigned int mask = half_warp_mask();
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void atomic_max_f64_nonneg(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long val_ull = static_cast<unsigned long long>(__double_as_longlong(val));
    atomicMax(addr_ull, val_ull);
}

__device__ __forceinline__ void emit_warp_metrics(double* out_metrics3, double sig, double noise, float max_err) {
    sig = warp_reduce_sum_f64(sig);
    noise = warp_reduce_sum_f64(noise);
    max_err = warp_reduce_max(max_err);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&out_metrics3[0], sig);
        atomicAdd(&out_metrics3[1], noise);
        atomic_max_f64_nonneg(&out_metrics3[2], static_cast<double>(max_err));
    }
}

__device__ __forceinline__ uint8_t select_mxfp8_scale_warp(float v, float imp, float amax, int mode) {
    uint8_t sb_amax = f32_to_e8m0_scale(amax);
    if (mode == 0 || amax <= 0.0f || sb_amax <= 1u) {
        return sb_amax;
    }
    float s0 = e8m0_to_f32(sb_amax);
    float d0 = v - e4m3_byte_to_f32(f32_to_e4m3_byte(v / s0)) * s0;
    float sse0 = warp_reduce_sum(imp * d0 * d0);

    uint8_t sb1 = static_cast<uint8_t>(sb_amax - 1u);
    float s1 = e8m0_to_f32(sb1);
    float d1 = v - e4m3_byte_to_f32(f32_to_e4m3_byte(v / s1)) * s1;
    float sse1 = warp_reduce_sum(imp * d1 * d1);

    return (sse1 < sse0) ? sb1 : sb_amax;
}

__device__ __forceinline__ uint8_t select_nvfp4_scale_halfwarp(float v, float imp, float amax, float scale_2,
                                                               int mode) {
    float raw = fminf((amax / FP4_E2M1_MAX) / scale_2, FP8_E4M3_MAX);
    uint8_t bs_amax = f32_to_e4m3_byte(raw);
    if (mode == 0 || amax <= 0.0f || bs_amax == 0u) {
        return bs_amax;
    }
    int lo = static_cast<int>(bs_amax) - 6;
    if (lo < 1) lo = 1;
    int hi = static_cast<int>(bs_amax) + 1;
    if (hi > 126) hi = 126;

    uint8_t best_bs = bs_amax;
    float best_sse = 1e38f;
    for (int cand = lo; cand <= hi; ++cand) {
        float eff = scale_2 * e4m3_byte_to_f32(static_cast<uint8_t>(cand));
        if (eff <= 0.0f || !isfinite(eff)) continue;
        float inv_s = 1.0f / eff;
        uint8_t q = f32_to_fp4_e2m1_code(v * inv_s);
        float diff = v - kFp4Lut[q] * eff;
        float sse = half_warp_reduce_sum(imp * diff * diff);
        if (sse < best_sse) {
            best_sse = sse;
            best_bs = static_cast<uint8_t>(cand);
        }
    }
    return best_bs;
}

__global__ void compute_amax_f32_kernel(const float* __restrict__ x, size_t n_elems, float* __restrict__ out_amax) {
    __shared__ float smem[8];
    float local = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_elems; i += stride) {
        float v = x[i];
        if (isfinite(v)) {
            local = fmaxf(local, fabsf(v));
        }
    }
    float bmax = block_reduce_max_256(local, smem);
    if (threadIdx.x == 0) {
        atomicMaxFloat(out_amax, bmax);
    }
}

__global__ void nvfp4_set_amax_scale2_kernel(const float* __restrict__ amax_buf, float* __restrict__ out_scale_2) {
    float s2 = (*amax_buf) / (FP8_E4M3_MAX * FP4_E2M1_MAX);
    *out_scale_2 = fmaxf(s2, 1e-12f);
}

__global__ void nvfp4_search_scale2_kernel(const float* __restrict__ w_f32, const float* __restrict__ amax_buf,
                                           double* __restrict__ s2_sse, int rows, int cols, int step) {
    int mult_idx = static_cast<int>(blockIdx.y);
    float base_s2 = fmaxf((*amax_buf) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    float s2 = fmaxf(base_s2 * kScale2Mults[mult_idx], 1e-12f);

    int scale_cols = cols >> 4;
    int n_sampled_rows = (rows + step - 1) / step;
    int total_groups = n_sampled_rows * scale_cols;

    int hw_global =
        (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 4)) + (static_cast<int>(threadIdx.x) >> 4);
    int hlane = static_cast<int>(threadIdx.x) & 15;

    double err_sq = 0.0;
    if (hw_global < total_groups) {
        int sr = hw_global / scale_cols;
        int sc = hw_global % scale_cols;
        int r = sr * step;
        float v = w_f32[static_cast<size_t>(r) * cols + sc * 16 + hlane];
        float amax = half_warp_reduce_max(fabsf(v));
        uint8_t bs = select_nvfp4_scale_halfwarp(v, 1.0f, amax, s2, 1);
        float eff = s2 * e4m3_byte_to_f32(bs);
        float inv_s = (eff > 0.0f && isfinite(eff)) ? (1.0f / eff) : 0.0f;
        uint8_t q = f32_to_fp4_e2m1_code(v * inv_s);
        double diff = static_cast<double>(v) - static_cast<double>(kFp4Lut[q] * eff);
        err_sq = diff * diff;
    }
    double w_sum = warp_reduce_sum_f64(err_sq);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&s2_sse[mult_idx], w_sum);
    }
}

__global__ void nvfp4_pick_scale2_kernel(const float* __restrict__ amax_buf, const double* __restrict__ s2_sse,
                                         float* __restrict__ out_scale_2) {
    float base_s2 = fmaxf((*amax_buf) / (FP8_E4M3_MAX * FP4_E2M1_MAX), 1e-12f);
    int best_i = 0;
    double best_sse = s2_sse[0];
    for (int i = 1; i < 5; ++i) {
        if (s2_sse[i] < best_sse) {
            best_sse = s2_sse[i];
            best_i = i;
        }
    }
    *out_scale_2 = fmaxf(base_s2 * kScale2Mults[best_i], 1e-12f);
}

__global__ void quantize_weight_mxfp8_f32_kernel(const float* __restrict__ w_f32, const float* __restrict__ imp_f32,
                                                 uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_scale_blocked,
                                                 double* __restrict__ out_metrics3, int rows, int cols, int scale_cols,
                                                 int n_cb, int mode) {
    int warp_global =
        (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)) + (static_cast<int>(threadIdx.x) >> 5);
    int lane = static_cast<int>(threadIdx.x) & 31;
    int total_groups = rows * scale_cols;

    double sig = 0.0;
    double noise = 0.0;
    float max_err = 0.0f;

    if (warp_global < total_groups) {
        int r = warp_global / scale_cols;
        int sc = warp_global % scale_cols;
        int c = sc * 32 + lane;
        size_t idx = static_cast<size_t>(r) * cols + c;
        float v = w_f32[idx];
        float imp = (imp_f32 != nullptr && mode == 2) ? imp_f32[c] : 1.0f;

        float amax = warp_reduce_max(fabsf(v));
        uint8_t sb = select_mxfp8_scale_warp(v, imp, amax, mode);
        float s = e8m0_to_f32(sb);
        uint8_t q = f32_to_e4m3_byte(v / s);
        out_q[idx] = q;
        if (lane == 0) {
            out_scale_blocked[blocked_index(r, sc, n_cb)] = sb;
        }
        if (out_metrics3 != nullptr) {
            float d = e4m3_byte_to_f32(q) * s;
            double diff = static_cast<double>(v) - static_cast<double>(d);
            sig = static_cast<double>(v) * static_cast<double>(v);
            noise = diff * diff;
            max_err = fabsf(v - d);
        }
    }

    if (out_metrics3 != nullptr) {
        emit_warp_metrics(out_metrics3, sig, noise, max_err);
    }
}

__global__ void quantize_weight_nvfp4_f32_kernel(const float* __restrict__ w_f32, const float* __restrict__ imp_f32,
                                                 const float* __restrict__ scale_2_ptr, uint8_t* __restrict__ out_q,
                                                 uint8_t* __restrict__ out_scale_blocked, float* __restrict__ out_deq,
                                                 double* __restrict__ out_metrics3, int rows, int cols, int scale_cols,
                                                 int n_cb, int mode) {
    int hw_global =
        (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 4)) + (static_cast<int>(threadIdx.x) >> 4);
    int hlane = static_cast<int>(threadIdx.x) & 15;
    int total_groups = rows * scale_cols;
    float scale_2 = *scale_2_ptr;

    double sig = 0.0;
    double noise = 0.0;
    float max_err = 0.0f;

    if (hw_global < total_groups) {
        int r = hw_global / scale_cols;
        int sc = hw_global % scale_cols;
        int c = sc * 16 + hlane;
        size_t idx = static_cast<size_t>(r) * cols + c;
        float v = w_f32[idx];
        float imp = (imp_f32 != nullptr && mode == 2) ? imp_f32[c] : 1.0f;

        float amax = half_warp_reduce_max(fabsf(v));
        uint8_t bs = select_nvfp4_scale_halfwarp(v, imp, amax, scale_2, mode);
        float eff = scale_2 * e4m3_byte_to_f32(bs);
        float inv_s = (eff > 0.0f && isfinite(eff)) ? (1.0f / eff) : 0.0f;
        uint8_t q = f32_to_fp4_e2m1_code(v * inv_s);

        uint8_t q_odd = static_cast<uint8_t>(__shfl_down_sync(half_warp_mask(), static_cast<unsigned int>(q), 1));
        if ((hlane & 1) == 0) {
            size_t p_idx = static_cast<size_t>(r) * (cols >> 1) + sc * 8 + (hlane >> 1);
            out_q[p_idx] = static_cast<uint8_t>((q << 4) | (q_odd & 0x0Fu));
        }
        if (hlane == 0) {
            out_scale_blocked[blocked_index(r, sc, n_cb)] = bs;
        }
        if (out_deq != nullptr || out_metrics3 != nullptr) {
            float d = kFp4Lut[q] * eff;
            if (out_deq != nullptr) {
                out_deq[idx] = d;
            }
            if (out_metrics3 != nullptr) {
                double diff = static_cast<double>(v) - static_cast<double>(d);
                sig = static_cast<double>(v) * static_cast<double>(v);
                noise = diff * diff;
                max_err = fabsf(v - d);
            }
        }
    }

    if (out_metrics3 != nullptr) {
        emit_warp_metrics(out_metrics3, sig, noise, max_err);
    }
}

__global__ void eval_quant_metrics_f32_kernel(const float* __restrict__ orig, const float* __restrict__ recon_a,
                                              const float* __restrict__ recon_b, double* __restrict__ out_metrics3,
                                              size_t n_elems) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    double sig = 0.0;
    double noise = 0.0;
    float max_err = 0.0f;
    for (size_t i = tid; i < n_elems; i += stride) {
        float o = orig[i];
        float r = recon_a[i] + ((recon_b != nullptr) ? recon_b[i] : 0.0f);
        double diff = static_cast<double>(o) - static_cast<double>(r);
        sig += static_cast<double>(o) * static_cast<double>(o);
        noise += diff * diff;
        max_err = fmaxf(max_err, fabsf(o - r));
    }
    emit_warp_metrics(out_metrics3, sig, noise, max_err);
}

__device__ __forceinline__ void gptq_propagate_error_warp(float* s_row, const float* u_tile, int col, int tile_size,
                                                          int lane, float diff) {
    float u_diag = u_tile[col * tile_size + col];
    if (u_diag <= 1e-12f || !isfinite(diff)) return;
    float err = diff / u_diag;
    float max_step = 2.0f * fabsf(diff);
    for (int k = col + 1 + lane; k < tile_size; k += 32) {
        float delta = fminf(fmaxf(err * u_tile[col * tile_size + k], -max_step), max_step);
        s_row[k] -= delta;
    }
}

__device__ __forceinline__ void gptq_mxfp8_quantize_group(float* s_row, const float* s_imp, const float* u_tile,
                                                          bool u_valid, uint8_t* out_q, uint8_t* out_scale_blocked,
                                                          size_t row_off, int r, int c0, int gs, int tile_size,
                                                          int n_cb, int lane, float& out_s) {
    float v = s_row[gs + lane];
    float imp = s_imp[gs + lane];
    float amax = warp_reduce_max(fabsf(v));
    uint8_t sb = select_mxfp8_scale_warp(v, imp, amax, 2);
    float s = e8m0_to_f32(sb);
    float inv_s = 1.0f / s;
    out_s = s;
    if (lane == 0) {
        out_scale_blocked[blocked_index(r, (c0 + gs) >> 5, n_cb)] = sb;
    }
    if (!u_valid) {
        out_q[row_off + c0 + gs + lane] = f32_to_e4m3_byte(v * inv_s);
        return;
    }
    for (int j = 0; j < 32; ++j) {
        int col = gs + j;
        float orig = s_row[col];
        uint8_t q = f32_to_e4m3_byte(orig * inv_s);
        if (lane == 0) {
            out_q[row_off + c0 + col] = q;
        }
        gptq_propagate_error_warp(s_row, u_tile, col, tile_size, lane, orig - e4m3_byte_to_f32(q) * s);
        __syncwarp();
    }
}

__device__ __forceinline__ void gptq_nvfp4_quantize_group(float* s_row, const float* s_imp, uint8_t* s_codes_row,
                                                          const float* u_tile, bool u_valid, float scale_2,
                                                          uint8_t* out_scale_blocked, int r, int c0, int gs,
                                                          int tile_size, int n_cb, int lane, float& out_eff) {
    uint8_t bs_half = 0u;
    if (lane < 16) {
        float v = s_row[gs + lane];
        float imp = s_imp[gs + lane];
        bs_half = select_nvfp4_scale_halfwarp(v, imp, half_warp_reduce_max(fabsf(v)), scale_2, 2);
    }
    uint8_t bs = static_cast<uint8_t>(__shfl_sync(0xffffffffu, static_cast<unsigned int>(bs_half), 0));
    float eff = scale_2 * e4m3_byte_to_f32(bs);
    float inv_s = (eff > 0.0f && isfinite(eff)) ? (1.0f / eff) : 0.0f;
    out_eff = eff;
    if (lane == 0) {
        out_scale_blocked[blocked_index(r, (c0 + gs) >> 4, n_cb)] = bs;
    }
    if (!u_valid) {
        if (lane < 16) {
            s_codes_row[lane] = f32_to_fp4_e2m1_code(s_row[gs + lane] * inv_s);
        }
        __syncwarp();
        return;
    }
    for (int j = 0; j < 16; ++j) {
        int col = gs + j;
        float orig = s_row[col];
        uint8_t q = f32_to_fp4_e2m1_code(orig * inv_s);
        if (lane == 0) {
            s_codes_row[j] = q;
        }
        gptq_propagate_error_warp(s_row, u_tile, col, tile_size, lane, orig - kFp4Lut[q] * eff);
        __syncwarp();
    }
}

__device__ __forceinline__ void gptq_nvfp4_emit_group(const float* w_f32, const uint8_t* s_codes_row, float eff,
                                                      uint8_t* out_q, float* out_deq, double* out_metrics3,
                                                      size_t row_off, size_t p_row_off, int c0, int gs, int lane,
                                                      double& sig, double& noise, float& max_err) {
    if (lane < 8) {
        uint8_t hi = s_codes_row[2 * lane] & 0x0Fu;
        uint8_t lo = s_codes_row[2 * lane + 1] & 0x0Fu;
        out_q[p_row_off + ((c0 + gs) >> 1) + lane] = static_cast<uint8_t>((hi << 4) | lo);
    }
    if (lane >= 16 || (out_deq == nullptr && out_metrics3 == nullptr)) return;
    size_t idx = row_off + c0 + gs + lane;
    float d = kFp4Lut[s_codes_row[lane]] * eff;
    if (out_deq != nullptr) {
        out_deq[idx] = d;
    }
    if (out_metrics3 != nullptr) {
        float o = w_f32[idx];
        double diff = static_cast<double>(o) - static_cast<double>(d);
        sig += static_cast<double>(o) * static_cast<double>(o);
        noise += diff * diff;
        max_err = fmaxf(max_err, fabsf(o - d));
    }
}

__global__ void quantize_weight_mxfp8_gptq_kernel(const float* __restrict__ w_f32, const float* __restrict__ imp_f32,
                                                  const float* __restrict__ u_tiles_f32,
                                                  const uint8_t* __restrict__ u_valid_u8, uint8_t* __restrict__ out_q,
                                                  uint8_t* __restrict__ out_scale_blocked,
                                                  double* __restrict__ out_metrics3, int rows, int cols, int tile_size,
                                                  int n_cb) {
    __shared__ float s_buf[4][128];
    __shared__ float s_imp[128];

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
    int ti = static_cast<int>(blockIdx.y);
    int c0 = ti * tile_size;

    if (static_cast<int>(threadIdx.x) < tile_size) {
        s_imp[threadIdx.x] = imp_f32[c0 + threadIdx.x];
    }
    __syncthreads();

    double sig = 0.0;
    double noise = 0.0;
    float max_err = 0.0f;

    if (r < rows) {
        size_t row_off = static_cast<size_t>(r) * cols;
        for (int k = lane; k < tile_size; k += 32) {
            s_buf[warp_id][k] = w_f32[row_off + c0 + k];
        }
        __syncwarp();

        bool u_valid = (u_valid_u8[ti] != 0u);
        const float* u_tile = u_tiles_f32 + static_cast<size_t>(ti) * tile_size * tile_size;
        int groups = tile_size >> 5;

        for (int g = 0; g < groups; ++g) {
            int gs = g * 32;
            float s = 1.0f;
            gptq_mxfp8_quantize_group(s_buf[warp_id], s_imp, u_tile, u_valid, out_q, out_scale_blocked, row_off, r, c0,
                                      gs, tile_size, n_cb, lane, s);
            if (out_metrics3 != nullptr) {
                size_t idx = row_off + c0 + gs + lane;
                float o = w_f32[idx];
                float d = e4m3_byte_to_f32(out_q[idx]) * s;
                double diff = static_cast<double>(o) - static_cast<double>(d);
                sig += static_cast<double>(o) * static_cast<double>(o);
                noise += diff * diff;
                max_err = fmaxf(max_err, fabsf(o - d));
            }
        }
    }

    if (out_metrics3 != nullptr) {
        emit_warp_metrics(out_metrics3, sig, noise, max_err);
    }
}

__global__ void quantize_weight_nvfp4_gptq_kernel(const float* __restrict__ w_f32, const float* __restrict__ imp_f32,
                                                  const float* __restrict__ scale_2_ptr,
                                                  const float* __restrict__ u_tiles_f32,
                                                  const uint8_t* __restrict__ u_valid_u8, uint8_t* __restrict__ out_q,
                                                  uint8_t* __restrict__ out_scale_blocked, float* __restrict__ out_deq,
                                                  double* __restrict__ out_metrics3, int rows, int cols, int tile_size,
                                                  int n_cb) {
    __shared__ float s_buf[4][128];
    __shared__ float s_imp[128];
    __shared__ uint8_t s_codes[4][16];

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
    int ti = static_cast<int>(blockIdx.y);
    int c0 = ti * tile_size;
    float scale_2 = *scale_2_ptr;

    if (static_cast<int>(threadIdx.x) < tile_size) {
        s_imp[threadIdx.x] = imp_f32[c0 + threadIdx.x];
    }
    __syncthreads();

    double sig = 0.0;
    double noise = 0.0;
    float max_err = 0.0f;

    if (r < rows) {
        size_t row_off = static_cast<size_t>(r) * cols;
        size_t p_row_off = static_cast<size_t>(r) * (cols >> 1);
        for (int k = lane; k < tile_size; k += 32) {
            s_buf[warp_id][k] = w_f32[row_off + c0 + k];
        }
        __syncwarp();

        bool u_valid = (u_valid_u8[ti] != 0u);
        const float* u_tile = u_tiles_f32 + static_cast<size_t>(ti) * tile_size * tile_size;
        int groups = tile_size >> 4;

        for (int g = 0; g < groups; ++g) {
            int gs = g * 16;
            float eff = 0.0f;
            gptq_nvfp4_quantize_group(s_buf[warp_id], s_imp, s_codes[warp_id], u_tile, u_valid, scale_2,
                                      out_scale_blocked, r, c0, gs, tile_size, n_cb, lane, eff);
            gptq_nvfp4_emit_group(w_f32, s_codes[warp_id], eff, out_q, out_deq, out_metrics3, row_off, p_row_off, c0,
                                  gs, lane, sig, noise, max_err);
            __syncwarp();
        }
    }

    if (out_metrics3 != nullptr) {
        emit_warp_metrics(out_metrics3, sig, noise, max_err);
    }
}

int prepare_nvfp4_scale2(const float* w_f32, float scale_2, float* out_scale_2_dev, int rows, int cols, bool search_mse,
                         cudaStream_t stream) {
    if (scale_2 > 0.0f) {
        if (cudaMemcpyAsync(out_scale_2_dev, &scale_2, sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -2;
        }
        return 0;
    }
    QuantScratch& sc = quant_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);
    if (!sc.ensure_init()) return -3;

    if (cudaMemsetAsync(sc.amax_buf, 0, sizeof(float), stream) != cudaSuccess) return -4;
    size_t n_elems = static_cast<size_t>(rows) * cols;
    int blocks = static_cast<int>((n_elems + 1023) / 1024);
    if (blocks > 1024) blocks = 1024;
    if (blocks < 1) blocks = 1;
    compute_amax_f32_kernel<<<blocks, 256, 0, stream>>>(w_f32, n_elems, sc.amax_buf);

    if (search_mse) {
        if (cudaMemsetAsync(sc.s2_sse, 0, 5 * sizeof(double), stream) != cudaSuccess) return -5;
        int step = rows / 32;
        if (step < 1) step = 1;
        int n_sampled_rows = (rows + step - 1) / step;
        int total_groups = n_sampled_rows * (cols >> 4);
        int gblocks = (total_groups + 15) / 16;
        if (gblocks < 1) gblocks = 1;
        dim3 grid(static_cast<unsigned int>(gblocks), 5u);
        nvfp4_search_scale2_kernel<<<grid, 256, 0, stream>>>(w_f32, sc.amax_buf, sc.s2_sse, rows, cols, step);
        nvfp4_pick_scale2_kernel<<<1, 1, 0, stream>>>(sc.amax_buf, sc.s2_sse, out_scale_2_dev);
    } else {
        nvfp4_set_amax_scale2_kernel<<<1, 1, 0, stream>>>(sc.amax_buf, out_scale_2_dev);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -6;
}

} // namespace

extern "C" {

int anima_quantize_weight_mxfp8_f32(const float* w_f32, const float* imp_or_null, uint8_t* out_q,
                                    uint8_t* out_scale_blocked, double* out_metrics3_or_null, int rows, int cols,
                                    int mode, void* stream_ptr) {
    if (!w_f32 || !out_q || !out_scale_blocked || rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int scale_cols = cols >> 5;
    int rows_pad = ((rows + 127) / 128) * 128;
    int n_cb = (scale_cols + 3) / 4;
    size_t scale_bytes = static_cast<size_t>(rows_pad) * n_cb * 4;
    if (cudaMemsetAsync(out_scale_blocked, 0, scale_bytes, stream) != cudaSuccess) return -2;
    if (out_metrics3_or_null != nullptr &&
        cudaMemsetAsync(out_metrics3_or_null, 0, 3 * sizeof(double), stream) != cudaSuccess) {
        return -3;
    }
    int total_groups = rows * scale_cols;
    int blocks = (total_groups + 7) / 8;
    quantize_weight_mxfp8_f32_kernel<<<blocks, 256, 0, stream>>>(
        w_f32, imp_or_null, out_q, out_scale_blocked, out_metrics3_or_null, rows, cols, scale_cols, n_cb, mode);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int anima_quantize_weight_nvfp4_f32(const float* w_f32, const float* imp_or_null, uint8_t* out_q,
                                    uint8_t* out_scale_blocked, float* out_deq_or_null, double* out_metrics3_or_null,
                                    float scale_2, float* out_scale_2_dev, int rows, int cols, int mode,
                                    void* stream_ptr) {
    if (!w_f32 || !out_q || !out_scale_blocked || !out_scale_2_dev || rows <= 0 || cols <= 0 || (cols % 16) != 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int rc = prepare_nvfp4_scale2(w_f32, scale_2, out_scale_2_dev, rows, cols, mode == 1, stream);
    if (rc != 0) return rc;

    int scale_cols = cols >> 4;
    int rows_pad = ((rows + 127) / 128) * 128;
    int n_cb = (scale_cols + 3) / 4;
    size_t scale_bytes = static_cast<size_t>(rows_pad) * n_cb * 4;
    if (cudaMemsetAsync(out_scale_blocked, 0, scale_bytes, stream) != cudaSuccess) return -7;
    if (out_metrics3_or_null != nullptr &&
        cudaMemsetAsync(out_metrics3_or_null, 0, 3 * sizeof(double), stream) != cudaSuccess) {
        return -8;
    }
    int total_groups = rows * scale_cols;
    int blocks = (total_groups + 15) / 16;
    quantize_weight_nvfp4_f32_kernel<<<blocks, 256, 0, stream>>>(
        w_f32, imp_or_null, out_scale_2_dev, out_q, out_scale_blocked, out_deq_or_null, out_metrics3_or_null, rows,
        cols, scale_cols, n_cb, mode);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

int anima_eval_quant_metrics_f32(const float* orig_f32, const float* recon_a_f32, const float* recon_b_or_null,
                                 double* out_metrics3, size_t n_elems, void* stream_ptr) {
    if (!orig_f32 || !recon_a_f32 || !out_metrics3 || n_elems == 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (cudaMemsetAsync(out_metrics3, 0, 3 * sizeof(double), stream) != cudaSuccess) return -2;
    int blocks = static_cast<int>((n_elems + 1023) / 1024);
    if (blocks > 1024) blocks = 1024;
    if (blocks < 1) blocks = 1;
    eval_quant_metrics_f32_kernel<<<blocks, 256, 0, stream>>>(orig_f32, recon_a_f32, recon_b_or_null, out_metrics3,
                                                              n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int anima_quantize_weight_mxfp8_gptq_f32(const float* w_f32, const float* imp_f32, const float* u_tiles_f32,
                                         const uint8_t* u_valid_u8, uint8_t* out_q, uint8_t* out_scale_blocked,
                                         double* out_metrics3_or_null, int rows, int cols, int tile_size,
                                         void* stream_ptr) {
    if (!w_f32 || !imp_f32 || !u_tiles_f32 || !u_valid_u8 || !out_q || !out_scale_blocked || rows <= 0 || cols <= 0 ||
        (cols % 32) != 0 || tile_size <= 0 || tile_size > 128 || (tile_size % 32) != 0 || (cols % tile_size) != 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int scale_cols = cols >> 5;
    int rows_pad = ((rows + 127) / 128) * 128;
    int n_cb = (scale_cols + 3) / 4;
    size_t scale_bytes = static_cast<size_t>(rows_pad) * n_cb * 4;
    if (cudaMemsetAsync(out_scale_blocked, 0, scale_bytes, stream) != cudaSuccess) return -2;
    if (out_metrics3_or_null != nullptr &&
        cudaMemsetAsync(out_metrics3_or_null, 0, 3 * sizeof(double), stream) != cudaSuccess) {
        return -3;
    }
    int n_tiles = cols / tile_size;
    dim3 grid(static_cast<unsigned int>((rows + 3) / 4), static_cast<unsigned int>(n_tiles));
    quantize_weight_mxfp8_gptq_kernel<<<grid, 128, 0, stream>>>(w_f32, imp_f32, u_tiles_f32, u_valid_u8, out_q,
                                                                out_scale_blocked, out_metrics3_or_null, rows, cols,
                                                                tile_size, n_cb);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

int anima_quantize_weight_nvfp4_gptq_f32(const float* w_f32, const float* imp_f32, const float* u_tiles_f32,
                                         const uint8_t* u_valid_u8, uint8_t* out_q, uint8_t* out_scale_blocked,
                                         float* out_deq_or_null, double* out_metrics3_or_null, float scale_2,
                                         float* out_scale_2_dev, int rows, int cols, int tile_size, void* stream_ptr) {
    if (!w_f32 || !imp_f32 || !u_tiles_f32 || !u_valid_u8 || !out_q || !out_scale_blocked || !out_scale_2_dev ||
        rows <= 0 || cols <= 0 || (cols % 16) != 0 || tile_size <= 0 || tile_size > 128 || (tile_size % 16) != 0 ||
        (cols % tile_size) != 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int rc = prepare_nvfp4_scale2(w_f32, scale_2, out_scale_2_dev, rows, cols, false, stream);
    if (rc != 0) return rc;

    int scale_cols = cols >> 4;
    int rows_pad = ((rows + 127) / 128) * 128;
    int n_cb = (scale_cols + 3) / 4;
    size_t scale_bytes = static_cast<size_t>(rows_pad) * n_cb * 4;
    if (cudaMemsetAsync(out_scale_blocked, 0, scale_bytes, stream) != cudaSuccess) return -7;
    if (out_metrics3_or_null != nullptr &&
        cudaMemsetAsync(out_metrics3_or_null, 0, 3 * sizeof(double), stream) != cudaSuccess) {
        return -8;
    }
    int n_tiles = cols / tile_size;
    dim3 grid(static_cast<unsigned int>((rows + 3) / 4), static_cast<unsigned int>(n_tiles));
    quantize_weight_nvfp4_gptq_kernel<<<grid, 128, 0, stream>>>(w_f32, imp_f32, out_scale_2_dev, u_tiles_f32,
                                                                u_valid_u8, out_q, out_scale_blocked, out_deq_or_null,
                                                                out_metrics3_or_null, rows, cols, tile_size, n_cb);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

} // extern "C"
