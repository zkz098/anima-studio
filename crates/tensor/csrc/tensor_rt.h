#ifndef ANIMA_TENSOR_RT_H
#define ANIMA_TENSOR_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int anima_rt_device_count(int* out_count);
int anima_rt_set_device(int ordinal);

int anima_rt_stream_create(void** out_stream);
int anima_rt_stream_destroy(void* stream);
int anima_rt_stream_sync(void* stream);

int anima_rt_event_create(void** out_event);
int anima_rt_event_destroy(void* event);
int anima_rt_event_record(void* event, void* stream);
int anima_rt_stream_wait_event(void* stream, void* event);

int anima_rt_malloc_async(void** out_ptr, size_t bytes, void* stream);
int anima_rt_free_async(void* ptr, void* stream);
int anima_rt_memset_async(void* dst_dev, int value, size_t bytes, void* stream);

int anima_rt_malloc_host(void** out_ptr, size_t bytes);
int anima_rt_free_host(void* ptr);

int anima_rt_memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* stream);
int anima_rt_memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, void* stream);
int anima_rt_memcpy_dtod_async(void* dst_dev, const void* src_dev, size_t bytes, void* stream);

int anima_rt_mem_info(size_t* free_bytes, size_t* total_bytes);
int anima_rt_mempool_trim(int ordinal, size_t min_bytes_to_keep);
int anima_rt_mempool_set_threshold(int ordinal, uint64_t threshold);
int anima_rt_mempool_stats(int ordinal, uint64_t* out_used, uint64_t* out_reserved);

const char* anima_rt_error_string(int code);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // ANIMA_TENSOR_RT_H
