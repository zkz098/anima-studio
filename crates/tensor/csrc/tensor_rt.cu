#include "tensor_rt.h"

#include <cuda_runtime_api.h>

extern "C" {

int anima_rt_device_count(int* out_count) {
    if (!out_count) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetDeviceCount(out_count));
}

int anima_rt_set_device(int ordinal) { return static_cast<int>(cudaSetDevice(ordinal)); }

int anima_rt_stream_create(void** out_stream) {
    if (!out_stream) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    *out_stream = static_cast<void*>(stream);
    return 0;
}

int anima_rt_stream_destroy(void* stream_ptr) {
    if (!stream_ptr) {
        return 0;
    }
    return static_cast<int>(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_stream_sync(void* stream_ptr) {
    return static_cast<int>(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_event_create(void** out_event) {
    if (!out_event) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaEvent_t event = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    *out_event = static_cast<void*>(event);
    return 0;
}

int anima_rt_event_destroy(void* event_ptr) {
    if (!event_ptr) {
        return 0;
    }
    return static_cast<int>(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event_ptr)));
}

int anima_rt_event_record(void* event_ptr, void* stream_ptr) {
    if (!event_ptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(
        cudaEventRecord(reinterpret_cast<cudaEvent_t>(event_ptr), reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_stream_wait_event(void* stream_ptr, void* event_ptr) {
    if (!event_ptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(
        cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream_ptr), reinterpret_cast<cudaEvent_t>(event_ptr), 0));
}

int anima_rt_malloc_async(void** out_ptr, size_t bytes, void* stream_ptr) {
    if (!out_ptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (bytes == 0) {
        *out_ptr = nullptr;
        return 0;
    }
    return static_cast<int>(cudaMallocAsync(out_ptr, bytes, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_free_async(void* ptr, void* stream_ptr) {
    if (!ptr) {
        return 0;
    }
    return static_cast<int>(cudaFreeAsync(ptr, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_memset_async(void* dst_dev, int value, size_t bytes, void* stream_ptr) {
    if (!dst_dev || bytes == 0) {
        return 0;
    }
    return static_cast<int>(cudaMemsetAsync(dst_dev, value, bytes, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_malloc_host(void** out_ptr, size_t bytes) {
    if (!out_ptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (bytes == 0) {
        *out_ptr = nullptr;
        return 0;
    }
    return static_cast<int>(cudaMallocHost(out_ptr, bytes));
}

int anima_rt_free_host(void* ptr) {
    if (!ptr) {
        return 0;
    }
    return static_cast<int>(cudaFreeHost(ptr));
}

int anima_rt_memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* stream_ptr) {
    if (!dst_dev || !src_host || bytes == 0) {
        return 0;
    }
    return static_cast<int>(
        cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, void* stream_ptr) {
    if (!dst_host || !src_dev || bytes == 0) {
        return 0;
    }
    return static_cast<int>(
        cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_memcpy_dtod_async(void* dst_dev, const void* src_dev, size_t bytes, void* stream_ptr) {
    if (!dst_dev || !src_dev || bytes == 0) {
        return 0;
    }
    return static_cast<int>(
        cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int anima_rt_mem_info(size_t* free_bytes, size_t* total_bytes) {
    if (!free_bytes || !total_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

int anima_rt_mempool_trim(int ordinal, size_t min_bytes_to_keep) {
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    cudaMemPool_t pool = nullptr;
    err = cudaDeviceGetDefaultMemPool(&pool, ordinal);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    err = cudaMemPoolTrimTo(pool, min_bytes_to_keep);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    return static_cast<int>(cudaDeviceGraphMemTrim(ordinal));
}

int anima_rt_mempool_set_threshold(int ordinal, uint64_t threshold) {
    cudaMemPool_t pool = nullptr;
    cudaError_t err = cudaDeviceGetDefaultMemPool(&pool, ordinal);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    return static_cast<int>(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
}

int anima_rt_mempool_stats(int ordinal, uint64_t* out_used, uint64_t* out_reserved) {
    cudaMemPool_t pool = nullptr;
    cudaError_t err = cudaDeviceGetDefaultMemPool(&pool, ordinal);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    if (out_used) {
        uint64_t used = 0;
        err = cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used);
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
        *out_used = used;
    }
    if (out_reserved) {
        uint64_t reserved = 0;
        err = cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved);
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
        *out_reserved = reserved;
    }
    return 0;
}

const char* anima_rt_error_string(int code) { return cudaGetErrorString(static_cast<cudaError_t>(code)); }

} // extern "C"
