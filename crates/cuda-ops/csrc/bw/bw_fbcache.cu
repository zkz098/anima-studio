#include "bw_common.cuh"

// ============================================================================
__global__ void rel_l1_diff_bf16_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                        float* __restrict__ out_pair, size_t n) {
    float diff_sum = 0.0f;
    float denom_sum = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 7) == 0) {
        size_t n_vec = n >> 2;
        const uint2* av = reinterpret_cast<const uint2*>(a);
        const uint2* bv = reinterpret_cast<const uint2*>(b);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint2 pa = av[i];
            uint2 pb = bv[i];
            __nv_bfloat16 ah[4];
            __nv_bfloat16 bh[4];
            std::memcpy(ah, &pa, sizeof(pa));
            std::memcpy(bh, &pb, sizeof(pb));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float fa = __bfloat162float(ah[k]);
                float fb = __bfloat162float(bh[k]);
                diff_sum += fabsf(fa - fb);
                denom_sum += fabsf(fb);
            }
        }
        for (size_t i = (n_vec << 2) + tid; i < n; i += stride) {
            float fa = __bfloat162float(a[i]);
            float fb = __bfloat162float(b[i]);
            diff_sum += fabsf(fa - fb);
            denom_sum += fabsf(fb);
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            float fa = __bfloat162float(a[i]);
            float fb = __bfloat162float(b[i]);
            diff_sum += fabsf(fa - fb);
            denom_sum += fabsf(fb);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        diff_sum += __shfl_down_sync(0xffffffff, diff_sum, offset);
        denom_sum += __shfl_down_sync(0xffffffff, denom_sum, offset);
    }

    __shared__ float s_diff[8];
    __shared__ float s_denom[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_diff[warp] = diff_sum;
        s_denom[warp] = denom_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float bd = (lane < 8) ? s_diff[lane] : 0.0f;
        float bn = (lane < 8) ? s_denom[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            bd += __shfl_down_sync(0xffffffff, bd, offset);
            bn += __shfl_down_sync(0xffffffff, bn, offset);
        }
        if (lane == 0) {
            atomicAdd(&out_pair[0], bd);
            atomicAdd(&out_pair[1], bn);
        }
    }
}

extern "C" int anima_rel_l1_diff_bf16(const void* a, const void* b, float* out_pair_host, size_t n, void* stream_ptr) {
    if (n == 0) {
        out_pair_host[0] = 0.0f;
        out_pair_host[1] = 1.0f;
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_init()) return -2;

    cudaError_t err = cudaMemsetAsync(st.rel_l1_pair, 0, 2 * sizeof(float), stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t n_vec = (n + 3) >> 2;
    int threads = 256;
    int blocks = static_cast<int>(std::min(static_cast<size_t>(512), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    rel_l1_diff_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a), reinterpret_cast<const __nv_bfloat16*>(b), st.rel_l1_pair, n);
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    err = cudaMemcpyAsync(out_pair_host, st.rel_l1_pair, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    return static_cast<int>(err);
}

template <bool IS_ADD>
__global__ void elemwise_into_bf16_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                          __nv_bfloat16* __restrict__ out, size_t n) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) & 15) ==
        0) {
        size_t n_vec = n >> 3;
        const uint4* av = reinterpret_cast<const uint4*>(a);
        const uint4* bv = reinterpret_cast<const uint4*>(b);
        uint4* ov = reinterpret_cast<uint4*>(out);
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 pa = av[i];
            uint4 pb = bv[i];
            uint4 po;
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&pa);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pb);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&po);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                o2[k] = IS_ADD ? __hadd2(a2[k], b2[k]) : __hsub2(a2[k], b2[k]);
            }
            ov[i] = po;
        }
        for (size_t i = (n_vec << 3) + tid; i < n; i += stride) {
            out[i] = IS_ADD ? __hadd(a[i], b[i]) : __hsub(a[i], b[i]);
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            out[i] = IS_ADD ? __hadd(a[i], b[i]) : __hsub(a[i], b[i]);
        }
    }
}

extern "C" int anima_sub_into_bf16(const void* a, const void* b, void* out, size_t n, void* stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n_vec = (n + 7) >> 3;
    int threads = 256;
    int blocks = static_cast<int>(std::min(static_cast<size_t>(4096), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    elemwise_into_bf16_kernel<false><<<blocks, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(a),
                                                                     reinterpret_cast<const __nv_bfloat16*>(b),
                                                                     reinterpret_cast<__nv_bfloat16*>(out), n);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int anima_add_into_bf16(const void* a, const void* b, void* out, size_t n, void* stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n_vec = (n + 7) >> 3;
    int threads = 256;
    int blocks = static_cast<int>(std::min(static_cast<size_t>(4096), (n_vec + threads - 1) / threads));
    if (blocks < 1) blocks = 1;
    elemwise_into_bf16_kernel<true><<<blocks, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(a),
                                                                    reinterpret_cast<const __nv_bfloat16*>(b),
                                                                    reinterpret_cast<__nv_bfloat16*>(out), n);
    return static_cast<int>(cudaGetLastError());
}

struct FbCacheDevState {
    int has_cache;
    int consecutive_skips;
    int hits;
    int total_evals;
    int eligible;
    int max_skips;
    float threshold;
};

__global__ void fbcache_decide_kernel(const float* __restrict__ pair_sum, FbCacheDevState* __restrict__ st,
                                      cudaGraphConditionalHandle handle) {
    st->total_evals += 1;
    bool is_hit = false;
    if (st->eligible && st->has_cache && st->consecutive_skips < st->max_skips) {
        float diff = pair_sum[0];
        float denom = pair_sum[1];
        float rel_l1 = (denom > 1e-6f) ? (diff / denom) : (diff > 0.0f ? 1e30f : 0.0f);
        if (rel_l1 < st->threshold) {
            is_hit = true;
        }
    }
    if (is_hit) {
        st->consecutive_skips += 1;
        st->hits += 1;
        // cond == 0 executes ELSE branch (skip body, add cached delta).
        cudaGraphSetConditional(handle, 0);
    } else {
        st->has_cache = 1;
        st->consecutive_skips = 0;
        // cond == 1 executes IF branch (run body, update cached delta).
        cudaGraphSetConditional(handle, 1);
    }
}

__global__ void fbcache_zero_pair_kernel(float* __restrict__ pair_sum) {
    pair_sum[0] = 0.0f;
    pair_sum[1] = 0.0f;
}

__global__ void fbcache_set_step_params_kernel(FbCacheDevState* __restrict__ st, int eligible, int max_skips,
                                               float threshold, int reset_state, int seed_has_cache) {
    if (reset_state) {
        st->has_cache = seed_has_cache;
        st->consecutive_skips = 0;
        st->hits = 0;
        st->total_evals = 0;
    }
    st->eligible = eligible;
    st->max_skips = max_skips;
    st->threshold = threshold;
}

struct FbCacheCondGraph {
    cudaGraph_t root = nullptr;
    cudaGraphExec_t exec = nullptr;
    FbCacheDevState* d_state = nullptr;
    float* d_pair = nullptr;
    cudaGraphConditionalHandle handle{};
};

extern "C" int anima_fbcache_cond_graph_begin_child(void* stream_ptr, void* child_graph_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t child = reinterpret_cast<cudaGraph_t>(child_graph_ptr);
    return static_cast<int>(
        cudaStreamBeginCaptureToGraph(stream, child, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
}

extern "C" int anima_fbcache_cond_graph_end_child(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t unused = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &unused);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return static_cast<int>(err);
}

extern "C" int anima_fbcache_cond_graph_create_root(void** out_ctx, void** out_head_graph, void** out_tail_graph) {
    auto* ctx = new FbCacheCondGraph();
    cudaError_t err = cudaMalloc(&ctx->d_state, sizeof(FbCacheDevState));
    if (err == cudaSuccess) err = cudaMalloc(&ctx->d_pair, 2 * sizeof(float));
    if (err == cudaSuccess) err = cudaMemset(ctx->d_state, 0, sizeof(FbCacheDevState));
    if (err == cudaSuccess) err = cudaMemset(ctx->d_pair, 0, 2 * sizeof(float));
    if (err == cudaSuccess) err = cudaGraphCreate(&ctx->root, 0);
    if (err == cudaSuccess) {
        err = cudaGraphConditionalHandleCreate(&ctx->handle, ctx->root, 1, cudaGraphCondAssignDefault);
    }
    cudaGraph_t head_g = nullptr;
    cudaGraph_t tail_g = nullptr;
    if (err == cudaSuccess) err = cudaGraphCreate(&head_g, 0);
    if (err == cudaSuccess) err = cudaGraphCreate(&tail_g, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "fbcache cond graph create_root failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        if (head_g) cudaGraphDestroy(head_g);
        if (tail_g) cudaGraphDestroy(tail_g);
        if (ctx->root) cudaGraphDestroy(ctx->root);
        if (ctx->d_pair) cudaFree(ctx->d_pair);
        if (ctx->d_state) cudaFree(ctx->d_state);
        delete ctx;
        return static_cast<int>(err);
    }
    *out_ctx = ctx;
    *out_head_graph = head_g;
    *out_tail_graph = tail_g;
    return 0;
}

extern "C" int anima_fbcache_cond_graph_add_topology(void* ctx_ptr, void* head_graph_ptr, void* tail_graph_ptr,
                                                     void** out_body_graph, void** out_skip_graph, const void* s_r0,
                                                     const void* prev_r0, size_t r0_elems) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaGraph_t head_g = reinterpret_cast<cudaGraph_t>(head_graph_ptr);
    cudaGraph_t tail_g = reinterpret_cast<cudaGraph_t>(tail_graph_ptr);

    cudaGraphNode_t n_head = nullptr, n_zero = nullptr, n_rel = nullptr, n_dec = nullptr, n_if = nullptr,
                    n_tail = nullptr;
    cudaGraph_t if_graphs[2] = {nullptr, nullptr};

    cudaError_t err = cudaGraphAddChildGraphNode(&n_head, ctx->root, nullptr, 0, head_g);
    cudaGraphDestroy(head_g);

    if (err == cudaSuccess) {
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(fbcache_zero_pair_kernel);
        kp.gridDim = dim3(1);
        kp.blockDim = dim3(1);
        void* args[1] = {&ctx->d_pair};
        kp.kernelParams = args;
        err = cudaGraphAddKernelNode(&n_zero, ctx->root, &n_head, 1, &kp);
    }
    if (err == cudaSuccess) {
        size_t n_vec = (r0_elems + 3) >> 2;
        int blocks = static_cast<int>(std::min(static_cast<size_t>(512), (n_vec + 255) / 256));
        if (blocks < 1) blocks = 1;
        void* a_p = const_cast<void*>(s_r0);
        void* b_p = const_cast<void*>(prev_r0);
        size_t n_val = r0_elems;
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(rel_l1_diff_bf16_kernel);
        kp.gridDim = dim3(blocks);
        kp.blockDim = dim3(256);
        void* args[4] = {&a_p, &b_p, &ctx->d_pair, &n_val};
        kp.kernelParams = args;
        err = cudaGraphAddKernelNode(&n_rel, ctx->root, &n_zero, 1, &kp);
    }
    if (err == cudaSuccess) {
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(fbcache_decide_kernel);
        kp.gridDim = dim3(1);
        kp.blockDim = dim3(1);
        void* args[3] = {&ctx->d_pair, &ctx->d_state, &ctx->handle};
        kp.kernelParams = args;
        err = cudaGraphAddKernelNode(&n_dec, ctx->root, &n_rel, 1, &kp);
    }
    if (err == cudaSuccess) {
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = ctx->handle;
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 2;
        np.conditional.phGraph_out = if_graphs;
        err = cudaGraphAddNode(&n_if, ctx->root, &n_dec, nullptr, 1, &np);
    }
    if (err == cudaSuccess) {
        err = cudaGraphAddChildGraphNode(&n_tail, ctx->root, &n_if, 1, tail_g);
    }
    cudaGraphDestroy(tail_g);

    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "fbcache cond graph topology failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    *out_body_graph = if_graphs[0];
    *out_skip_graph = if_graphs[1];
    return 0;
}

extern "C" int anima_fbcache_cond_graph_instantiate(void* ctx_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaError_t err = cudaGraphInstantiate(&ctx->exec, ctx->root, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "fbcache cond graph instantiate failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    return 0;
}

extern "C" int anima_fbcache_cond_graph_set_params(void* ctx_ptr, int eligible, int max_skips, float threshold,
                                                   int reset_state, int seed_has_cache, void* stream_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fbcache_set_step_params_kernel<<<1, 1, 0, stream>>>(ctx->d_state, eligible, max_skips, threshold, reset_state,
                                                        seed_has_cache);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int anima_fbcache_cond_graph_launch(void* ctx_ptr, void* stream_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx || !ctx->exec) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(cudaGraphLaunch(ctx->exec, stream));
}

extern "C" int anima_fbcache_cond_graph_read_stats(void* ctx_ptr, int* out_hits, int* out_evals, void* stream_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    FbCacheDevState h{};
    cudaError_t err = cudaMemcpyAsync(&h, ctx->d_state, sizeof(h), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_hits) *out_hits = h.hits;
    if (out_evals) *out_evals = h.total_evals;
    return 0;
}

extern "C" void anima_fbcache_cond_graph_destroy(void* ctx_ptr) {
    auto* ctx = reinterpret_cast<FbCacheCondGraph*>(ctx_ptr);
    if (!ctx) return;
    if (ctx->exec) cudaGraphExecDestroy(ctx->exec);
    if (ctx->root) cudaGraphDestroy(ctx->root);
    if (ctx->d_pair) cudaFree(ctx->d_pair);
    if (ctx->d_state) cudaFree(ctx->d_state);
    delete ctx;
}

struct RelL1Probe {
    float* d_pair = nullptr;
    float* h_pair = nullptr;
};

extern "C" void* anima_rel_l1_probe_create(void) {
    auto* p = new RelL1Probe();
    cudaError_t err = cudaMalloc(&p->d_pair, 2 * sizeof(float));
    if (err == cudaSuccess) {
        err = cudaHostAlloc(&p->h_pair, 2 * sizeof(float), cudaHostAllocDefault);
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        if (p->h_pair) cudaFreeHost(p->h_pair);
        if (p->d_pair) cudaFree(p->d_pair);
        delete p;
        return nullptr;
    }
    p->h_pair[0] = 0.0f;
    p->h_pair[1] = 1.0f;
    return p;
}

extern "C" void anima_rel_l1_probe_destroy(void* probe_ptr) {
    auto* p = reinterpret_cast<RelL1Probe*>(probe_ptr);
    if (!p) return;
    if (p->h_pair) cudaFreeHost(p->h_pair);
    if (p->d_pair) cudaFree(p->d_pair);
    delete p;
}

extern "C" int anima_rel_l1_probe_record(void* probe_ptr, const void* a, const void* b, size_t n, void* stream_ptr) {
    auto* p = reinterpret_cast<RelL1Probe*>(probe_ptr);
    if (!p || !p->d_pair || !p->h_pair) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fbcache_zero_pair_kernel<<<1, 1, 0, stream>>>(p->d_pair);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    if (n > 0) {
        size_t n_vec = (n + 3) >> 2;
        int threads = 256;
        int blocks = static_cast<int>(std::min(static_cast<size_t>(512), (n_vec + threads - 1) / threads));
        if (blocks < 1) blocks = 1;
        rel_l1_diff_bf16_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(a), reinterpret_cast<const __nv_bfloat16*>(b), p->d_pair, n);
        err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    err = cudaMemcpyAsync(p->h_pair, p->d_pair, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
    return static_cast<int>(err);
}

extern "C" int anima_rel_l1_probe_read(void* probe_ptr, float* out_pair_host, void* stream_ptr) {
    auto* p = reinterpret_cast<RelL1Probe*>(probe_ptr);
    if (!p || !p->h_pair || !out_pair_host) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    out_pair_host[0] = p->h_pair[0];
    out_pair_host[1] = p->h_pair[1];
    return 0;
}
