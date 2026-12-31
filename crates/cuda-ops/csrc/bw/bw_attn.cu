#include "bw_common.cuh"

template <int HEAD_DIM>
__global__ void flash_attn_wmma_bf16_kernel(const __nv_bfloat16* __restrict__ q_ptr,
                                            const __nv_bfloat16* __restrict__ k_ptr,
                                            const __nv_bfloat16* __restrict__ v_ptr, __nv_bfloat16* __restrict__ o_ptr,
                                            int Sq, int Sk, float scale, int is_causal) {
    using namespace nvcuda;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int N_WARPS = 4;
    constexpr int THREADS = N_WARPS * 32;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int BC_TILES = BC / 16;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_k = s_q + BR * HEAD_DIM;
    __nv_bfloat16* s_v = s_k + BC * HEAD_DIM;
    float* s_scores = reinterpret_cast<float*>(s_v + BC * HEAD_DIM);
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_scores + BR * BC);
    float* s_m = reinterpret_cast<float*>(s_p + BR * BC);
    float* s_l = s_m + BR;
    float* s_alpha = s_l + BR;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int q_block_start = q_tile * BR;
    size_t q_base = (static_cast<size_t>(bh) * Sq) * HEAD_DIM;
    size_t kv_base = (static_cast<size_t>(bh) * Sk) * HEAD_DIM;

    // 1. Vectorized load of Q tile [BR, HEAD_DIM] into shared memory.
    constexpr int Q_VEC = (BR * HEAD_DIM) / 8;
    for (int i = tid; i < Q_VEC; i += THREADS) {
        int elem = i * 8;
        int r = elem / HEAD_DIM;
        int c = elem % HEAD_DIM;
        int gr = q_block_start + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (gr < Sq) {
            val = *reinterpret_cast<const uint4*>(q_ptr + q_base + gr * HEAD_DIM + c);
        }
        *reinterpret_cast<uint4*>(s_q + elem) = val;
    }

    if (tid < BR) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    int warp_row = warp_id * 16;

    // Register-resident Q and O fragments for this warp (16 rows x HEAD_DIM).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[K_STEPS];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[K_STEPS];
#pragma unroll
    for (int k_step = 0; k_step < K_STEPS; ++k_step) {
        wmma::fill_fragment(o_frag[k_step], 0.0f);
        wmma::load_matrix_sync(q_frag[k_step], s_q + warp_row * HEAD_DIM + k_step * 16, HEAD_DIM);
    }

    int max_kv = is_causal ? min(Sk, q_block_start + BR) : Sk;

    for (int kv_start = 0; kv_start < max_kv; kv_start += BC) {
        // 2. Vectorized load of K and V tiles [BC, HEAD_DIM].
        constexpr int KV_VEC = (BC * HEAD_DIM) / 8;
        for (int i = tid; i < KV_VEC; i += THREADS) {
            int elem = i * 8;
            int r = elem / HEAD_DIM;
            int c = elem % HEAD_DIM;
            int gr = kv_start + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gr < Sk) {
                kv = *reinterpret_cast<const uint4*>(k_ptr + kv_base + gr * HEAD_DIM + c);
                vv = *reinterpret_cast<const uint4*>(v_ptr + kv_base + gr * HEAD_DIM + c);
            }
            *reinterpret_cast<uint4*>(s_k + elem) = kv;
            *reinterpret_cast<uint4*>(s_v + elem) = vv;
        }
        __syncthreads();

// 3. Tensor Core Q @ K^T -> s_scores[warp_row..+16, 0..BC]
#pragma unroll
        for (int j_tile = 0; j_tile < BC_TILES; ++j_tile) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k_step = 0; k_step < K_STEPS; ++k_step) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, s_k + (j_tile * 16) * HEAD_DIM + k_step * 16, HEAD_DIM);
                wmma::mma_sync(acc, q_frag[k_step], b_frag, acc);
            }
            wmma::store_matrix_sync(s_scores + warp_row * BC + j_tile * 16, acc, BC, wmma::mem_row_major);
        }
        __syncwarp();

        // 4. Warp-parallel online softmax (reads s_scores[warp], writes s_p[warp] safely after reading).
        int r_in_warp = lane >> 1;
        int half = lane & 1;
        int r_blk = warp_row + r_in_warp;
        int g_q = q_block_start + r_blk;
        int col_start = half * 16;

        float row_max = -INFINITY;
        float vals[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            int col = col_start + c;
            int g_k = kv_start + col;
            if (g_q >= Sq || g_k >= Sk || (is_causal && g_k > g_q)) {
                vals[c] = -INFINITY;
            } else {
                float s = s_scores[r_blk * BC + col] * scale;
                vals[c] = s;
                if (s > row_max) row_max = s;
            }
        }
        __syncwarp(); // ensure all threads in warp finished reading s_scores before writing aliased s_p!

        float other_max = __shfl_xor_sync(0xffffffff, row_max, 1);
        float m_tile = fmaxf(row_max, other_max);

        float m_old = s_m[r_blk];
        float m_new = fmaxf(m_old, m_tile);
        float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);

        float row_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            float p = (vals[c] == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(vals[c] - m_new);
            row_sum += p;
            s_p[r_blk * BC + col_start + c] = __float2bfloat16(p);
        }
        float other_sum = __shfl_xor_sync(0xffffffff, row_sum, 1);
        float l_tile = row_sum + other_sum;

        // Order half==1's read of s_m[r_blk] before half==0 overwrites it.
        __syncwarp();
        if (half == 0) {
            s_m[r_blk] = m_new;
            s_l[r_blk] = s_l[r_blk] * alpha + l_tile;
            s_alpha[r_blk] = alpha;
        }
        __syncwarp();

        // Rescale register-resident O accumulator via exact WMMA fragment row mapping!
        // For accumulator 16x16x16 on Volta/Ampere/Hopper/Blackwell:
        // group_id = lane >> 2 (rows group_id and group_id+8):
        //   elem 0,1,4,5 belong to row group_id; elem 2,3,6,7 belong to row group_id+8.
        int group_id = lane >> 2;
        float a0 = s_alpha[warp_row + group_id];
        float a1 = s_alpha[warp_row + group_id + 8];
#pragma unroll
        for (int d_tile = 0; d_tile < K_STEPS; ++d_tile) {
            o_frag[d_tile].x[0] *= a0;
            o_frag[d_tile].x[1] *= a0;
            o_frag[d_tile].x[4] *= a0;
            o_frag[d_tile].x[5] *= a0;
            o_frag[d_tile].x[2] *= a1;
            o_frag[d_tile].x[3] *= a1;
            o_frag[d_tile].x[6] *= a1;
            o_frag[d_tile].x[7] *= a1;
        }

// 5. Tensor Core O += P @ V directly into register-resident o_frag!
#pragma unroll
        for (int bc_t = 0; bc_t < BC_TILES; ++bc_t) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag;
            wmma::load_matrix_sync(p_frag, s_p + warp_row * BC + bc_t * 16, BC);
#pragma unroll
            for (int d_tile = 0; d_tile < K_STEPS; ++d_tile) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
                wmma::load_matrix_sync(v_frag, s_v + (bc_t * 16) * HEAD_DIM + d_tile * 16, HEAD_DIM);
                wmma::mma_sync(o_frag[d_tile], p_frag, v_frag, o_frag[d_tile]);
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: divide register-resident O by l and reuse s_q as staging buffer for coalesced BF16 store.
    int group_id = lane >> 2;
    float l0 = s_l[warp_row + group_id];
    float l1 = s_l[warp_row + group_id + 8];
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float* s_out =
        reinterpret_cast<float*>(s_q); // reuse s_q (16/32 KB) only wait: s_q is 16KB for D=128 (BF16) -> 64*128*2=16KB!
    // Use s_q (16 KB) in two halves or write elementwise via o_frag -> BF16 directly using s_scores (8KB) per warp?
    // Even simpler: store per-tile 16x16 float into s_scores[warp_id*256] (only 1KB per warp!) and write BF16 to global!
    float* s_tile_out = s_scores + warp_id * 256;
#pragma unroll
    for (int d_tile = 0; d_tile < K_STEPS; ++d_tile) {
        o_frag[d_tile].x[0] *= inv0;
        o_frag[d_tile].x[1] *= inv0;
        o_frag[d_tile].x[4] *= inv0;
        o_frag[d_tile].x[5] *= inv0;
        o_frag[d_tile].x[2] *= inv1;
        o_frag[d_tile].x[3] *= inv1;
        o_frag[d_tile].x[6] *= inv1;
        o_frag[d_tile].x[7] *= inv1;
        wmma::store_matrix_sync(s_tile_out, o_frag[d_tile], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int rr = idx >> 4;
            int cc = idx & 15;
            int gr = q_block_start + warp_row + rr;
            if (gr < Sq) {
                o_ptr[q_base + gr * HEAD_DIM + d_tile * 16 + cc] = __float2bfloat16(s_tile_out[idx]);
            }
        }
        __syncwarp();
    }
    (void)s_out;
}

extern "C" {

int anima_flash_attn_bf16(const void* q_ptr, const void* k_ptr, const void* v_ptr, void* o_ptr, int B, int H, int Sq,
                          int Sk, int D, float scale, int is_causal, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BR = 64;
    constexpr int BC = 32;
    int grid_x = (Sq + BR - 1) / BR;
    dim3 grid(grid_x, B * H);
    dim3 block(128);

    if (D == 128) {
        static bool attr_set_128 = false;
        size_t smem = (BR * 128 + 2 * BC * 128 + BR * BC) * sizeof(__nv_bfloat16) + (BR * BC + 3 * BR) * sizeof(float);
        if (!attr_set_128) {
            cudaFuncSetAttribute(flash_attn_wmma_bf16_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
            attr_set_128 = true;
        }
        flash_attn_wmma_bf16_kernel<128><<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr), reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr), reinterpret_cast<__nv_bfloat16*>(o_ptr), Sq, Sk, scale,
            is_causal);
        return 0;
    }
    if (D == 64) {
        static bool attr_set_64 = false;
        size_t smem = (BR * 64 + 2 * BC * 64 + BR * BC) * sizeof(__nv_bfloat16) + (BR * BC + 3 * BR) * sizeof(float);
        if (!attr_set_64) {
            cudaFuncSetAttribute(flash_attn_wmma_bf16_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
            attr_set_64 = true;
        }
        flash_attn_wmma_bf16_kernel<64><<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr), reinterpret_cast<const __nv_bfloat16*>(k_ptr),
            reinterpret_cast<const __nv_bfloat16*>(v_ptr), reinterpret_cast<__nv_bfloat16*>(o_ptr), Sq, Sk, scale,
            is_causal);
        return 0;
    }
    return -1;
}

} // extern "C"
