#include "bw_common.cuh"
#include <array>

extern "C" {

int anima_cuda_graph_begin_capture(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaStreamBeginCapture failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        fflush(stderr);
        return static_cast<int>(err);
    }
    return 0;
}

int anima_cuda_graph_end_capture(void* stream_ptr, void** out_exec) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess || !graph) {
        (void)cudaGetLastError();
        fprintf(stderr, "cudaStreamEndCapture failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        fflush(stderr);
        return err != cudaSuccess ? static_cast<int>(err) : -1;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess || !exec) {
        (void)cudaGetLastError();
        fprintf(stderr, "cudaGraphInstantiate failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        fflush(stderr);
        return err != cudaSuccess ? static_cast<int>(err) : -2;
    }
    *out_exec = exec;
    return 0;
}

int anima_cuda_graph_abort_capture(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
    // Clear any sticky runtime per-thread error left by the invalidated capture.
    (void)cudaGetLastError();
    return static_cast<int>(err);
}

int anima_cuda_graph_launch(void* exec_ptr, void* stream_ptr) {
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(exec_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaGraphLaunch(exec, stream);
    return static_cast<int>(err);
}

int anima_cuda_graph_destroy(void* exec_ptr) {
    if (!exec_ptr) return 0;
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(exec_ptr);
    cudaError_t err = cudaGraphExecDestroy(exec);
    return static_cast<int>(err);
}

int anima_cuda_memcpy_dtod_async(void* dst, const void* src, size_t bytes, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    return static_cast<int>(err);
}

int anima_cuda_stream_sync(void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(cudaStreamSynchronize(stream));
}

} // extern "C"

extern "C" int anima_cuda_host_register(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return -1;
    return static_cast<int>(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault));
}

extern "C" int anima_cuda_host_unregister(void* ptr) {
    if (!ptr) return 0;
    return static_cast<int>(cudaHostUnregister(ptr));
}

extern "C" int anima_cuda_copy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* compute_stream_ptr) {
    if (!dst_dev || !src_host || bytes == 0) return 0;
    cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    cudaError_t e = cudaEventRecord(st.ev_alloc_done, compute_stream);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaStreamWaitEvent(st.copy_stream, st.ev_alloc_done, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, st.copy_stream);
    return static_cast<int>(e);
}

extern "C" int anima_cuda_copy_stream_commit() {
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    return static_cast<int>(cudaEventRecord(st.ev_copy_done, st.copy_stream));
}

extern "C" int anima_cuda_copy_stream_wait(void* compute_stream_ptr) {
    cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    return static_cast<int>(cudaStreamWaitEvent(compute_stream, st.ev_copy_done, 0));
}

extern "C" int anima_cuda_slot_mark_done(int slot, void* compute_stream_ptr) {
    if (slot < 0 || slot > 1) return -1;
    cudaStream_t compute_stream = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    return static_cast<int>(cudaEventRecord(st.ev_slot_free[slot], compute_stream));
}

extern "C" int anima_cuda_copy_h2d_slot_async(int slot, int wait_slot_event, void* dst_dev, const void* src_host,
                                              size_t bytes) {
    if (!dst_dev || !src_host || bytes == 0) return 0;
    if (slot < 0 || slot > 1) return -1;
    DeviceState& st = anima_bw_get_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.ensure_copy_stream()) return -2;
    if (wait_slot_event) {
        cudaError_t e = cudaStreamWaitEvent(st.copy_stream, st.ev_slot_free[slot], 0);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    return static_cast<int>(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, st.copy_stream));
}

extern "C" int anima_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    if (!free_bytes || !total_bytes) return -1;
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

extern "C" int anima_cuda_mempool_set_threshold(uint64_t threshold) {
    cudaMemPool_t pool = nullptr;
    cudaError_t e = cudaDeviceGetDefaultMemPool(&pool, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
    return static_cast<int>(e);
}

extern "C" int anima_cuda_mempool_trim(size_t min_bytes_to_keep) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return static_cast<int>(e);
    cudaMemPool_t pool = nullptr;
    e = cudaDeviceGetDefaultMemPool(&pool, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaMemPoolTrimTo(pool, min_bytes_to_keep);
    return static_cast<int>(e);
}

extern "C" int anima_madvise_willneed(const void* ptr, size_t len) {
    if (!ptr || len == 0) return 0;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY range = {const_cast<void*>(ptr), len};
    return PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) ? 0 : -1;
#else
    return madvise(const_cast<void*>(ptr), len, MADV_WILLNEED);
#endif
}

struct AnimaUploadPool {
    int n_workers = 0;
    size_t half_stage_bytes = 0;
    std::vector<std::array<uint8_t*, 2>> stage;
    std::vector<std::array<cudaEvent_t, 2>> ev_buf_done;
    std::vector<std::array<bool, 2>> buf_in_flight;
    std::vector<int> cur_buf;
    std::vector<cudaStream_t> streams;
    cudaEvent_t ev_alloc_done = nullptr;
};

static void destroy_upload_pool_worker(AnimaUploadPool* p, int i) {
    if (p->streams[i]) cudaStreamDestroy(p->streams[i]);
    for (int k = 0; k < 2; ++k) {
        if (p->ev_buf_done[i][k]) cudaEventDestroy(p->ev_buf_done[i][k]);
        if (p->stage[i][k]) cudaFreeHost(p->stage[i][k]);
    }
}

extern "C" void* anima_upload_pool_create(int n_workers, size_t stage_bytes) {
    if (n_workers <= 0 || stage_bytes == 0) return nullptr;
    auto* p = new AnimaUploadPool();
    p->n_workers = n_workers;
    p->half_stage_bytes = std::max(stage_bytes / 2, static_cast<size_t>(64 * 1024));
    p->stage.assign(n_workers, {nullptr, nullptr});
    p->ev_buf_done.assign(n_workers, {nullptr, nullptr});
    p->buf_in_flight.assign(n_workers, {false, false});
    p->cur_buf.assign(n_workers, 0);
    p->streams.assign(n_workers, nullptr);
    if (cudaEventCreateWithFlags(&p->ev_alloc_done, cudaEventDisableTiming) != cudaSuccess) {
        delete p;
        return nullptr;
    }
    for (int i = 0; i < n_workers; ++i) {
        bool ok = cudaHostAlloc(&p->stage[i][0], p->half_stage_bytes, cudaHostAllocDefault) == cudaSuccess &&
                  cudaHostAlloc(&p->stage[i][1], p->half_stage_bytes, cudaHostAllocDefault) == cudaSuccess &&
                  cudaEventCreateWithFlags(&p->ev_buf_done[i][0], cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&p->ev_buf_done[i][1], cudaEventDisableTiming) == cudaSuccess &&
                  cudaStreamCreateWithFlags(&p->streams[i], cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) {
            for (int j = 0; j <= i; ++j) {
                destroy_upload_pool_worker(p, j);
            }
            cudaEventDestroy(p->ev_alloc_done);
            delete p;
            return nullptr;
        }
    }
    return p;
}

extern "C" int anima_upload_pool_mark_allocs(void* pool_ptr, void* compute_stream_ptr) {
    if (!pool_ptr) return -1;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    cudaError_t e = cudaEventRecord(p->ev_alloc_done, cs);
    if (e != cudaSuccess) return static_cast<int>(e);
    for (int i = 0; i < p->n_workers; ++i) {
        e = cudaStreamWaitEvent(p->streams[i], p->ev_alloc_done, 0);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    return 0;
}

extern "C" int anima_upload_pool_copy_h2d(void* pool_ptr, int worker_id, void* dst_dev, const void* src_host,
                                          size_t bytes) {
    if (!pool_ptr || worker_id < 0 || !dst_dev || !src_host) return -1;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    if (worker_id >= p->n_workers) return -2;
    if (bytes == 0) return 0;
    cudaStream_t s = p->streams[worker_id];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_host);
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_dev);
    int cur = p->cur_buf[worker_id];
    size_t off = 0;
    while (off < bytes) {
        if (p->buf_in_flight[worker_id][cur]) {
            cudaError_t e = cudaEventSynchronize(p->ev_buf_done[worker_id][cur]);
            if (e != cudaSuccess) return static_cast<int>(e);
            p->buf_in_flight[worker_id][cur] = false;
        }
        size_t chunk = std::min(bytes - off, p->half_stage_bytes);
        uint8_t* stg = p->stage[worker_id][cur];
        std::memcpy(stg, src + off, chunk);
        cudaError_t e = cudaMemcpyAsync(dst + off, stg, chunk, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return static_cast<int>(e);
        e = cudaEventRecord(p->ev_buf_done[worker_id][cur], s);
        if (e != cudaSuccess) return static_cast<int>(e);
        p->buf_in_flight[worker_id][cur] = true;
        off += chunk;
        cur ^= 1;
    }
    p->cur_buf[worker_id] = cur;
    return 0;
}

extern "C" int anima_upload_pool_sync(void* pool_ptr) {
    if (!pool_ptr) return -1;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    for (int i = 0; i < p->n_workers; ++i) {
        cudaError_t e = cudaStreamSynchronize(p->streams[i]);
        if (e != cudaSuccess) return static_cast<int>(e);
        p->buf_in_flight[i][0] = false;
        p->buf_in_flight[i][1] = false;
    }
    return 0;
}

extern "C" void anima_upload_pool_destroy(void* pool_ptr) {
    if (!pool_ptr) return;
    auto* p = reinterpret_cast<AnimaUploadPool*>(pool_ptr);
    for (int i = 0; i < p->n_workers; ++i) {
        destroy_upload_pool_worker(p, i);
    }
    if (p->ev_alloc_done) cudaEventDestroy(p->ev_alloc_done);
    delete p;
}

// ============================================================================
// Phase 2.1: Zero-Alloc Sampler Helpers & Fused CFG + Euler / DPM++ 2M Kernels
// ============================================================================

__global__ void copy_broadcast_b2_bf16_kernel(__nv_bfloat16* __restrict__ dst_b2,
                                              const __nv_bfloat16* __restrict__ src_b1, size_t n_elems) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (((reinterpret_cast<uintptr_t>(dst_b2) | reinterpret_cast<uintptr_t>(src_b1)) & 15) == 0 && (n_elems & 7) == 0) {
        size_t n_vec = n_elems >> 3;
        if (tid < n_vec) {
            uint4 val = reinterpret_cast<const uint4*>(src_b1)[tid];
            reinterpret_cast<uint4*>(dst_b2)[tid] = val;
            reinterpret_cast<uint4*>(dst_b2)[tid + n_vec] = val;
        }
    } else if (tid < n_elems) {
        __nv_bfloat16 val = src_b1[tid];
        dst_b2[tid] = val;
        dst_b2[tid + n_elems] = val;
    }
}

extern "C" int anima_copy_broadcast_b2_bf16(void* dst_b2, const void* src_b1, size_t n_elems, void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    bool vec =
        (((reinterpret_cast<uintptr_t>(dst_b2) | reinterpret_cast<uintptr_t>(src_b1)) & 15) == 0 && (n_elems & 7) == 0);
    size_t work = vec ? (n_elems >> 3) : n_elems;
    int threads = 256;
    int blocks = static_cast<int>((work + threads - 1) / threads);
    copy_broadcast_b2_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_b2), reinterpret_cast<const __nv_bfloat16*>(src_b1), n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void fill_scalar_bf16_kernel(__nv_bfloat16* __restrict__ dst, float val, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2bfloat16_rn(val);
    }
}

extern "C" int anima_fill_scalar_bf16(void* dst, float val, int count, void* stream_ptr) {
    if (count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fill_scalar_bf16_kernel<<<(count + 31) / 32, 32, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(dst), val, count);
    return static_cast<int>(cudaGetLastError());
}

__global__ void cfg_euler_step_bf16_kernel(__nv_bfloat16* __restrict__ x_inout, const __nv_bfloat16* __restrict__ v_b,
                                           int batch, float cfg, float dt, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(v_b[i]);
    if (batch == 2) {
        float vu = __bfloat162float(v_b[i + n_elems]);
        v = vu + (v - vu) * cfg;
    }
    float x = __bfloat162float(x_inout[i]);
    x_inout[i] = __float2bfloat16_rn(x + v * dt);
}

extern "C" int anima_cfg_euler_step_bf16(void* x_inout, const void* v_b, int batch, float cfg, float dt, size_t n_elems,
                                         void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    cfg_euler_step_bf16_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(x_inout),
                                                               reinterpret_cast<const __nv_bfloat16*>(v_b), batch, cfg,
                                                               dt, n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void cfg_dpmpp2m_step_bf16_kernel(__nv_bfloat16* __restrict__ x_inout, const __nv_bfloat16* __restrict__ v_b,
                                             __nv_bfloat16* __restrict__ prev_x0_inout, int has_prev, int batch,
                                             float cfg, float sigma, float ratio, float corr_coeff, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(v_b[i]);
    if (batch == 2) {
        float vu = __bfloat162float(v_b[i + n_elems]);
        v = vu + (v - vu) * cfg;
    }
    float x = __bfloat162float(x_inout[i]);
    float x0 = x - sigma * v;
    float x0_bf = __bfloat162float(__float2bfloat16_rn(x0));
    float d_eff = x0_bf;
    if (has_prev) {
        float last_x0 = __bfloat162float(prev_x0_inout[i]);
        d_eff = x0_bf + (x0_bf - last_x0) * corr_coeff;
    }
    prev_x0_inout[i] = __float2bfloat16_rn(x0_bf);
    x_inout[i] = __float2bfloat16_rn(x * ratio + d_eff * (1.0f - ratio));
}

extern "C" int anima_cfg_dpmpp2m_step_bf16(void* x_inout, const void* v_b, void* prev_x0_inout, int has_prev, int batch,
                                           float cfg, float sigma, float ratio, float corr_coeff, size_t n_elems,
                                           void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    cfg_dpmpp2m_step_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_inout), reinterpret_cast<const __nv_bfloat16*>(v_b),
        reinterpret_cast<__nv_bfloat16*>(prev_x0_inout), has_prev, batch, cfg, sigma, ratio, corr_coeff, n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void fill_scalar_f32_kernel(float* __restrict__ dst, float val, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = val;
    }
}

extern "C" int anima_fill_scalar_f32(void* dst, float val, int count, void* stream_ptr) {
    if (count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    fill_scalar_f32_kernel<<<(count + 31) / 32, 32, 0, stream>>>(reinterpret_cast<float*>(dst), val, count);
    return static_cast<int>(cudaGetLastError());
}

__global__ void copy_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst_bf16, const float* __restrict__ src_f32,
                                        size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        dst_bf16[i] = __float2bfloat16_rn(src_f32[i]);
    }
}

extern "C" int anima_copy_f32_to_bf16(void* dst_bf16, const void* src_f32, size_t n_elems, void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    copy_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(dst_bf16),
                                                            reinterpret_cast<const float*>(src_f32), n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void copy_f32_to_b2_bf16_kernel(__nv_bfloat16* __restrict__ dst_b2_bf16,
                                           const float* __restrict__ src_b1_f32, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        __nv_bfloat16 val = __float2bfloat16_rn(src_b1_f32[i]);
        dst_b2_bf16[i] = val;
        dst_b2_bf16[i + n_elems] = val;
    }
}

extern "C" int anima_copy_f32_to_b2_bf16(void* dst_b2_bf16, const void* src_b1_f32, size_t n_elems, void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    copy_f32_to_b2_bf16_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(dst_b2_bf16),
                                                               reinterpret_cast<const float*>(src_b1_f32), n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void cfg_euler_step_f32_kernel(float* __restrict__ x_f32_inout, const __nv_bfloat16* __restrict__ v_b_bf16,
                                          int batch, float cfg, float dt, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(v_b_bf16[i]);
    if (batch == 2) {
        float vu = __bfloat162float(v_b_bf16[i + n_elems]);
        v = vu + (v - vu) * cfg;
    }
    x_f32_inout[i] += v * dt;
}

extern "C" int anima_cfg_euler_step_f32(void* x_f32_inout, const void* v_b_bf16, int batch, float cfg, float dt,
                                        size_t n_elems, void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    cfg_euler_step_f32_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<float*>(x_f32_inout),
                                                              reinterpret_cast<const __nv_bfloat16*>(v_b_bf16), batch,
                                                              cfg, dt, n_elems);
    return static_cast<int>(cudaGetLastError());
}

__global__ void cfg_dpmpp2m_step_f32_kernel(float* __restrict__ x_f32_inout, const __nv_bfloat16* __restrict__ v_b_bf16,
                                            float* __restrict__ prev_x0_f32_inout, int has_prev, int batch, float cfg,
                                            float sigma, float ratio, float corr_coeff, size_t n_elems) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(v_b_bf16[i]);
    if (batch == 2) {
        float vu = __bfloat162float(v_b_bf16[i + n_elems]);
        v = vu + (v - vu) * cfg;
    }
    float x = x_f32_inout[i];
    float x0 = x - sigma * v;
    float d_eff = x0;
    if (has_prev) {
        float last_x0 = prev_x0_f32_inout[i];
        d_eff = x0 + (x0 - last_x0) * corr_coeff;
    }
    prev_x0_f32_inout[i] = x0;
    x_f32_inout[i] = x * ratio + d_eff * (1.0f - ratio);
}

extern "C" int anima_cfg_dpmpp2m_step_f32(void* x_f32_inout, const void* v_b_bf16, void* prev_x0_f32_inout,
                                          int has_prev, int batch, float cfg, float sigma, float ratio,
                                          float corr_coeff, size_t n_elems, void* stream_ptr) {
    if (n_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((n_elems + threads - 1) / threads);
    cfg_dpmpp2m_step_f32_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<float*>(x_f32_inout), reinterpret_cast<const __nv_bfloat16*>(v_b_bf16),
        reinterpret_cast<float*>(prev_x0_f32_inout), has_prev, batch, cfg, sigma, ratio, corr_coeff, n_elems);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Phase 2.2: CUDA 12.4+/13.1 Conditional Graph Node for Zero-Sync FBCache
// ============================================================================
