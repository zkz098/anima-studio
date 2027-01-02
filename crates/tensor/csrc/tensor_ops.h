#ifndef ANIMA_TENSOR_OPS_H
#define ANIMA_TENSOR_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int anima_op_contiguous(const void* src, void* dst, int elem_bytes, int rank, const int64_t* dims,
                        const int64_t* strides, int64_t offset_elems, size_t total_elems, void* stream);

int anima_op_cast(const void* src, void* dst, int src_dtype, int dst_dtype, size_t n, void* stream);

int anima_op_cat_copy(const void* src, void* dst, int64_t outer, int64_t src_inner_bytes, int64_t dst_inner_bytes,
                      int64_t dst_offset_bytes, void* stream);

int anima_op_index_select(const void* table, const void* indices, void* out, int idx_dtype, int elem_bytes,
                          int64_t num_indices, int64_t row_elems, int64_t vocab_size, void* stream);

int anima_op_binary_bf16(const void* a, const void* b, void* out, int opcode, int rank, const int64_t* out_dims,
                         const int64_t* a_strides, const int64_t* b_strides, size_t total_elems, void* stream);
int anima_op_binary_f32(const void* a, const void* b, void* out, int opcode, int rank, const int64_t* out_dims,
                        const int64_t* a_strides, const int64_t* b_strides, size_t total_elems, void* stream);

int anima_op_affine_bf16(const void* x, void* out, float scale, float bias, size_t n, void* stream);
int anima_op_affine_f32(const void* x, void* out, float scale, float bias, size_t n, void* stream);

int anima_op_unary_bf16(const void* x, void* out, int opcode, size_t n, void* stream);
int anima_op_unary_f32(const void* x, void* out, int opcode, size_t n, void* stream);

int anima_op_clamp_bf16(const void* x, void* out, float min_v, float max_v, size_t n, void* stream);
int anima_op_clamp_f32(const void* x, void* out, float min_v, float max_v, size_t n, void* stream);

int anima_op_softmax_last_dim_bf16(const void* x, void* out, int rows, int cols, void* stream);
int anima_op_softmax_last_dim_f32(const void* x, void* out, int rows, int cols, void* stream);

int anima_op_reduce_last_dim_bf16(const void* x, void* out, int opcode, int rows, int cols, void* stream);
int anima_op_reduce_last_dim_f32(const void* x, void* out, int opcode, int rows, int cols, void* stream);

int anima_op_gemm_bf16(const void* a, const void* b, const void* bias_or_null, void* c, int batch, int m, int n, int k,
                       int trans_b, int64_t stride_a, int64_t stride_b, int64_t stride_c, void* stream);
int anima_op_gemm_f32(const void* a, const void* b, const void* bias_or_null, void* c, int batch, int m, int n, int k,
                      int trans_b, int64_t stride_a, int64_t stride_b, int64_t stride_c, void* stream);

int anima_op_rmsnorm_bf16(const void* x, const void* weight, void* out, int rows, int d, float eps, void* stream);
int anima_op_rmsnorm_f32(const void* x, const void* weight, void* out, int rows, int d, float eps, void* stream);

int anima_op_layernorm_bf16(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int rows,
                            int d, float eps, void* stream);
int anima_op_layernorm_f32(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int rows,
                           int d, float eps, void* stream);

int anima_op_groupnorm_nchw_bf16(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int b,
                                 int c, int hw, int groups, float eps, void* stream);
int anima_op_groupnorm_nchw_f32(const void* x, const void* weight_or_null, const void* bias_or_null, void* out, int b,
                                int c, int hw, int groups, float eps, void* stream);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // ANIMA_TENSOR_OPS_H
