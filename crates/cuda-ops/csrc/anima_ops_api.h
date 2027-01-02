#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* bw_attn.cu */
int anima_flash_attn_bf16(const void* q_ptr, const void* k_ptr, const void* v_ptr, void* o_ptr, int B, int H, int Sq,
                          int Sk, int D, float scale, int is_causal, void* stream_ptr);

/* bw_common.cu */
int anima_mxfp8_linear_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked, void* y_bf16, int M,
                            int N, int K, int y_padded, void* stream_ptr);
int anima_nvfp4_linear_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                            void* y_bf16, int M, int N, int K, int y_padded, void* stream_ptr);
int anima_mxfp8_linear_add_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked, void* y_inout_bf16,
                                int M, int N, int K, void* stream_ptr);
int anima_nvfp4_linear_add_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                                void* y_inout_bf16, int M, int N, int K, void* stream_ptr);
int anima_dequant_int8_rowwise_bf16(const void* w_i8, const void* w_scale_f32, void* out_bf16, int N, int K,
                                    void* stream_ptr);
void anima_nvfp4_clear_delayed_amax_cache(void);

/* bw_cudnn.cu */
int anima_vae_nchw_to_rgb_u8(const void* in_nchw_bf16, void* out_nhwc_u8, int B, int H, int W, void* stream_ptr);
int anima_cudnn_available(void);
int anima_cudnn_conv2d_nhwc_bf16(const void* x, const void* w_nhwc, const void* bias, const void* skip_or_null,
                                 void* out, int B, int H, int W, int C_in, int C_out, int kh, int pad,
                                 void* stream_ptr);
int anima_fused_nhwc_rmsnorm_bf16(const void* x, const void* gamma, void* out, int B_HW, int C, int apply_silu,
                                  void* stream_ptr);
int anima_upsample_nearest2d_nhwc_bf16(const void* x, void* out, int B, int H, int W, int C, void* stream_ptr);
int anima_vae_nhwc_to_rgb_u8(const void* in_nhwc_bf16, void* out_nhwc_u8, int B, int H, int W, void* stream_ptr);

/* bw_fbcache.cu */
int anima_rel_l1_diff_bf16(const void* a, const void* b, float* out_pair_host, size_t n, void* stream_ptr);
void* anima_rel_l1_probe_create(void);
void anima_rel_l1_probe_destroy(void* probe_ptr);
int anima_rel_l1_probe_record(void* probe_ptr, const void* a, const void* b, size_t n, void* stream_ptr);
int anima_rel_l1_probe_read(void* probe_ptr, float* out_pair_host, void* stream_ptr);
int anima_sub_into_bf16(const void* a, const void* b, void* out, size_t n, void* stream_ptr);
int anima_add_into_bf16(const void* a, const void* b, void* out, size_t n, void* stream_ptr);
int anima_fbcache_cond_graph_begin_child(void* stream_ptr, void* child_graph_ptr);
int anima_fbcache_cond_graph_end_child(void* stream_ptr);
int anima_fbcache_cond_graph_create_root(void** out_ctx, void** out_head_graph, void** out_tail_graph);
int anima_fbcache_cond_graph_add_topology(void* ctx_ptr, void* head_graph_ptr, void* tail_graph_ptr,
                                          void** out_body_graph, void** out_skip_graph, const void* s_r0,
                                          const void* prev_r0, size_t r0_elems);
int anima_fbcache_cond_graph_instantiate(void* ctx_ptr);
int anima_fbcache_cond_graph_set_params(void* ctx_ptr, int eligible, int max_skips, float threshold, int reset_state,
                                        int seed_has_cache, void* stream_ptr);
int anima_fbcache_cond_graph_launch(void* ctx_ptr, void* stream_ptr);
int anima_fbcache_cond_graph_read_stats(void* ctx_ptr, int* out_hits, int* out_evals, void* stream_ptr);
void anima_fbcache_cond_graph_destroy(void* ctx_ptr);

/* bw_fused_norm.cu */
int anima_fused_rmsnorm_bf16(const void* x, const void* w, void* out, int rows, int D, float eps, void* stream_ptr);
int anima_fused_adaln_layernorm_bf16(const void* x, const void* scale, const void* shift, void* out, int G, int S,
                                     int D, float eps, void* stream_ptr);
int anima_fused_adaln_layernorm_packed_bf16(const void* x, const void* mod_sum, void* out, int G, int S, int D,
                                            int mod_stride, float eps, void* stream_ptr);
int anima_fused_rope_3d_bshd_bf16(const void* x, const void* cos_ptr, const void* sin_ptr, void* out, int B, int S,
                                  int H, int D, void* stream_ptr);
int anima_fused_residual_gate_bf16(const void* x, const void* y, const void* gate, void* out, int G, int S, int D,
                                   void* stream_ptr);
int anima_fused_residual_gate_packed_bf16(const void* x, const void* y, const void* mod_sum, void* out, int G, int S,
                                          int D, int mod_stride, void* stream_ptr);
int anima_fused_rmsnorm_rope_3d_bshd_bf16(const void* x, const void* w, const void* cos_ptr, const void* sin_ptr,
                                          void* out, int B, int S, int H, int D, int x_row_stride, int x_col_offset,
                                          float eps, void* stream_ptr);
int anima_fused_channel_rmsnorm_bf16(const void* x, const void* gamma, void* out, int B, int C, int HW, int apply_silu,
                                     void* stream_ptr);
int anima_residual_gate_adaln_layernorm_packed_bf16(const void* x, const void* y, const void* mod_prev,
                                                    const void* mod_next, void* out_x, void* out_norm, int G, int S,
                                                    int D, int mod_prev_stride, int mod_next_stride, float eps,
                                                    void* stream_ptr);

/* bw_mxfp8.cu */
int anima_gelu_mxfp8_linear_bf16(const void* x_bf16, const void* w_fp8, const void* w_scale_blocked, void* y_bf16,
                                 int M, int N, int K, void* stream_ptr);
int anima_adaln_mxfp8_linear_packed_bf16(const void* x, const void* mod_sum, const void* w_fp8,
                                         const void* w_scale_blocked, void* y_bf16, int G, int S, int N, int K,
                                         int mod_stride, float eps, void* stream_ptr);
int anima_residual_gate_adaln_mxfp8_linear_packed_bf16(const void* x, const void* y, const void* mod_prev,
                                                       const void* mod_next, const void* w_fp8,
                                                       const void* w_scale_blocked, void* out_x, void* out_lin, int G,
                                                       int S, int N, int K, int mod_prev_stride, int mod_next_stride,
                                                       float eps, void* stream_ptr);

/* bw_nvfp4_adaln.cu */
int anima_adaln_quantize_nvfp4_bf16(const void* x, const void* scale, const void* shift, void* out_q, void* out_scale,
                                    void* out_amax, int G, int S, int D, float eps, void* stream_ptr);
int anima_nvfp4_linear_prequant_bf16(const void* x_q, const void* x_scale, const void* x_amax, const void* w_fp4,
                                     const void* w_scale_blocked, float w_scale_2, void* y_bf16, int M, int N, int K,
                                     void* stream_ptr);
int anima_adaln_nvfp4_linear_bf16(const void* x, const void* scale, const void* shift, const void* w_fp4,
                                  const void* w_scale_blocked, float w_scale_2, void* y_bf16, int G, int S, int N,
                                  int K, float eps, void* stream_ptr);
int anima_adaln_nvfp4_linear_packed_bf16(const void* x, const void* mod_sum, const void* w_fp4,
                                         const void* w_scale_blocked, float w_scale_2, void* y_bf16, int G, int S,
                                         int N, int K, int mod_stride, float eps, void* stream_ptr);
int anima_adaln_nvfp4_qkv_bf16(const void* x, const void* scale, const void* shift, const void* wq, const void* wqs,
                               float s2q, const void* wk, const void* wks, float s2k, const void* wv, const void* wvs,
                               float s2v, void* out_q, void* out_k, void* out_v, int G, int S, int N, int K, float eps,
                               void* stream_ptr);
int anima_adaln_nvfp4_qkv_packed_bf16(const void* x, const void* mod_sum, const void* wq, const void* wqs, float s2q,
                                      const void* wk, const void* wks, float s2k, const void* wv, const void* wvs,
                                      float s2v, void* out_q, void* out_k, void* out_v, int G, int S, int N, int K,
                                      int mod_stride, float eps, void* stream_ptr);

/* bw_nvfp4_gelu.cu */
int anima_gelu_nvfp4_linear_bf16(const void* x_bf16, const void* w_fp4, const void* w_scale_blocked, float w_scale_2,
                                 void* y_bf16, int M, int N, int K, void* stream_ptr);
int anima_rescale_fp8_e4m3_u8(const void* in_u8, void* out_u8, float ratio, size_t n, void* stream_ptr);
int anima_residual_gate_adaln_nvfp4_linear_packed_bf16(const void* x, const void* y, const void* mod_prev,
                                                       const void* mod_next, const void* w_fp4,
                                                       const void* w_scale_blocked, float w_scale_2, void* out_x,
                                                       void* out_lin, int G, int S, int N, int K, int mod_prev_stride,
                                                       int mod_next_stride, float eps, void* stream_ptr);

/* bw_quantize.cu */
int anima_quantize_weight_mxfp8_f32(const float* w_f32, const float* imp_or_null, uint8_t* out_q,
                                    uint8_t* out_scale_blocked, double* out_metrics3_or_null, int rows, int cols,
                                    int mode, void* stream_ptr);
int anima_quantize_weight_nvfp4_f32(const float* w_f32, const float* imp_or_null, uint8_t* out_q,
                                    uint8_t* out_scale_blocked, float* out_deq_or_null, double* out_metrics3_or_null,
                                    float scale_2, float* out_scale_2_dev, int rows, int cols, int mode,
                                    void* stream_ptr);
int anima_eval_quant_metrics_f32(const float* orig_f32, const float* recon_a_f32, const float* recon_b_or_null,
                                 double* out_metrics3, size_t n_elems, void* stream_ptr);
int anima_quantize_weight_mxfp8_gptq_f32(const float* w_f32, const float* imp_f32, const float* u_tiles_f32,
                                         const uint8_t* u_valid_u8, uint8_t* out_q, uint8_t* out_scale_blocked,
                                         double* out_metrics3_or_null, int rows, int cols, int tile_size,
                                         void* stream_ptr);
int anima_quantize_weight_nvfp4_gptq_f32(const float* w_f32, const float* imp_f32, const float* u_tiles_f32,
                                         const uint8_t* u_valid_u8, uint8_t* out_q, uint8_t* out_scale_blocked,
                                         float* out_deq_or_null, double* out_metrics3_or_null, float scale_2,
                                         float* out_scale_2_dev, int rows, int cols, int tile_size, void* stream_ptr);

/* bw_runtime.cu */
int anima_cuda_graph_begin_capture(void* stream_ptr);
int anima_cuda_graph_end_capture(void* stream_ptr, void** out_exec);
int anima_cuda_graph_abort_capture(void* stream_ptr);
int anima_cuda_graph_launch(void* exec_ptr, void* stream_ptr);
int anima_cuda_graph_destroy(void* exec_ptr);
int anima_cuda_memcpy_dtod_async(void* dst, const void* src, size_t bytes, void* stream_ptr);
int anima_cuda_stream_sync(void* stream_ptr);
int anima_cuda_host_register(void* ptr, size_t bytes);
int anima_cuda_host_unregister(void* ptr);
int anima_cuda_copy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* compute_stream_ptr);
int anima_cuda_copy_stream_commit(void);
int anima_cuda_copy_stream_wait(void* compute_stream_ptr);
int anima_cuda_slot_mark_done(int slot, void* compute_stream_ptr);
int anima_cuda_copy_h2d_slot_async(int slot, int wait_slot_event, void* dst_dev, const void* src_host, size_t bytes);
int anima_cuda_mem_info(size_t* free_bytes, size_t* total_bytes);
int anima_cuda_mempool_set_threshold(uint64_t threshold);
int anima_cuda_mempool_trim(size_t min_bytes_to_keep);
void anima_cuda_release_scratch(void);
int anima_madvise_willneed(const void* ptr, size_t len);
void* anima_upload_pool_create(int n_workers, size_t stage_bytes);
int anima_upload_pool_mark_allocs(void* pool_ptr, void* compute_stream_ptr);
int anima_upload_pool_copy_h2d(void* pool_ptr, int worker_id, void* dst_dev, const void* src_host, size_t bytes);
int anima_upload_pool_sync(void* pool_ptr);
void anima_upload_pool_destroy(void* pool_ptr);
int anima_copy_broadcast_b2_bf16(void* dst_b2, const void* src_b1, size_t n_elems, void* stream_ptr);
int anima_copy_f32_to_bf16(void* dst_bf16, const void* src_f32, size_t n_elems, void* stream_ptr);
int anima_copy_f32_to_b2_bf16(void* dst_b2_bf16, const void* src_b1_f32, size_t n_elems, void* stream_ptr);
int anima_fill_scalar_bf16(void* dst, float val, int count, void* stream_ptr);
int anima_fill_scalar_f32(void* dst, float val, int count, void* stream_ptr);
int anima_cfg_euler_step_bf16(void* x_inout, const void* v_b, int batch, float cfg, float dt, size_t n_elems,
                              void* stream_ptr);
int anima_cfg_dpmpp2m_step_bf16(void* x_inout, const void* v_b, void* prev_x0_inout, int has_prev, int batch, float cfg,
                                float sigma, float ratio, float corr_coeff, size_t n_elems, void* stream_ptr);
int anima_cfg_euler_step_f32(void* x_f32_inout, const void* v_b_bf16, int batch, float cfg, float dt, size_t n_elems,
                             void* stream_ptr);
int anima_cfg_dpmpp2m_step_f32(void* x_f32_inout, const void* v_b_bf16, void* prev_x0_f32_inout, int has_prev,
                               int batch, float cfg, float sigma, float ratio, float corr_coeff, size_t n_elems,
                               void* stream_ptr);
int anima_philox_randn_f32(void* out_f32, size_t n_elems, uint64_t seed, uint64_t offset, void* stream_ptr);
int anima_euler_step_f32_v(void* x_f32_inout, const void* v_f32, float dt, size_t n_elems, void* stream_ptr);
int anima_dpmpp2m_step_f32_v(void* x_f32_inout, const void* v_f32, void* prev_x0_f32_inout, int has_prev, float sigma,
                             float ratio, float corr_coeff, size_t n_elems, void* stream_ptr);
int anima_euler_ancestral_step_f32(void* x_f32_inout, const void* v_f32, float sigma, float sigma_next, float s_down,
                                   float s_up, uint64_t seed, uint64_t offset, size_t n_elems, void* stream_ptr);
int anima_dpmpp2m_sde_step_f32(void* x_f32_inout, const void* v_f32, void* prev_x0_f32_inout, int has_prev, float sigma,
                               float sigma_next, float corr_coeff, float s_down, float s_up, uint64_t seed,
                               uint64_t offset, size_t n_elems, void* stream_ptr);
int anima_unipc_step_f32(void* x_f32_inout, const void* v_f32, void* prev_x_f32_inout, void* prev_x0_f32_inout,
                         int has_prev_corr, int has_prev_pred, float sigma, float ratio, float prev_ratio,
                         float pred_corr_coeff, size_t n_elems, void* stream_ptr);

/* bw_vae.cu */
int anima_vae_tile_scatter_add_nhwc_bf16(const void* tile_nhwc, void* accum_nhwc, void* weight_sum, int B, int oh,
                                         int ow, int out_h, int out_w, int gy, int gx, int feather, int has_top,
                                         int has_bottom, int has_left, int has_right, void* stream_ptr);
int anima_vae_tile_scatter_add_nchw_bf16(const void* tile_nchw, void* accum_nchw, void* weight_sum, int B, int C,
                                         int oh, int ow, int out_h, int out_w, int gy, int gx, int feather, int has_top,
                                         int has_bottom, int has_left, int has_right, void* stream_ptr);
int anima_vae_accum_nchw_f32_normalize(void* accum_nchw, const void* weight_sum, int B, int C, int H, int W,
                                       void* stream_ptr);
int anima_vae_accum_nhwc_f32_to_rgb_u8(const void* accum_nhwc, const void* weight_sum, void* out_u8, int H, int W,
                                       void* stream_ptr);
int anima_vae_accum_nhwc_f32_to_image_f32(void* accum_nhwc, const void* weight_sum, int B, int H, int W,
                                          void* stream_ptr);
int anima_vae_attn_d384_qkv_bf16(const void* qkv_ptr, void* out_ptr, int B, int HW, float scale, void* stream_ptr);

/* sage_api_bf16.cu */
int anima_sage2pp_bshd_bf16(const void* q_ptr, const void* k_ptr, const void* v_ptr, void* o_ptr, int B, int Sq, int Sk,
                            int H, int H_k, int D, int v_row_stride, int v_col_offset, float sm_scale, int is_causal,
                            void* stream_ptr);
int anima_sage2pp_qkv_rope_bshd_bf16(const void* qkv_ptr, const void* q_norm_w, const void* k_norm_w,
                                     const void* cos_ptr, const void* sin_ptr, void* o_ptr, int B, int S, int H, int D,
                                     float eps, float sm_scale, void* stream_ptr);

/* bw_moss.cu */
int anima_fused_modulated_rmsnorm_bf16(const void* x_ptr, const void* weight_ptr, const void* scale_ptr,
                                       const void* shift_ptr, void* out_ptr, int B, int S, int D, float eps,
                                       void* stream_ptr);
int anima_fused_rmsnorm_rope_split_half_bshd_bf16(const void* x_ptr, const void* weight_ptr, const void* cos_ptr,
                                                  const void* sin_ptr, void* out_ptr, int B, int S, int H, int D,
                                                  int x_row_stride, int x_col_offset, float eps, void* stream_ptr);
int anima_fused_situ_bf16(const void* up_gate_ptr, void* out_ptr, int rows, int ffn_dim, void* stream_ptr);
int anima_moss_residual_gate_bf16(const void* x_ptr, const void* y_ptr, const void* gate_ptr, void* out_ptr, int B,
                                  int S, int D, void* stream_ptr);
int anima_int8_convrot_linear_bf16(const void* x_bf16, const void* w_i8, const void* w_scale_f32, void* y_bf16, int M,
                                   int N, int K, int w_scale_len, int convrot_groupsize, void* stream_ptr);
int anima_situ_int8_convrot_linear_bf16(const void* up_gate_bf16, const void* w_i8, const void* w_scale_f32,
                                        void* y_bf16, int M, int N, int K, int w_scale_len, int convrot_groupsize,
                                        void* stream_ptr);

/* bw_moss_fused.cu */
int anima_moss_adaln_int8_convrot_linear_bf16(const void* x_bf16, const void* norm_w_bf16, const void* scale_bf16,
                                              const void* shift_bf16, const void* w_i8, const void* w_scale_f32,
                                              void* y_bf16, int B, int S, int D, int N, int w_scale_len,
                                              int convrot_groupsize, float eps, void* stream_ptr);
int anima_moss_int8_convrot_linear_res_gate_bf16(const void* x_in_bf16, const void* res_bf16, const void* gate_bf16,
                                                 const void* w_i8, const void* w_scale_f32, void* out_bf16, int B,
                                                 int S, int K, int N, int w_scale_len, int convrot_groupsize,
                                                 void* stream_ptr);
int anima_moss_ffn_int8_res_gate_bf16(const void* x_bf16, const void* norm_w_bf16, const void* scale_bf16,
                                      const void* shift_bf16, const void* gate_bf16, const void* w_up_i8,
                                      const void* w_up_scale_f32, int w_up_scale_len, int up_convrot_groupsize,
                                      const void* w_down_i8, const void* w_down_scale_f32, int w_down_scale_len,
                                      int down_convrot_groupsize, void* out_bf16, int B, int S, int D, int ffn_dim,
                                      float eps, void* stream_ptr);

/* bw_dit_fused.cu */
int anima_fused_rmsnorm_rope_interleaved_bshd_bf16(const void* x_ptr, const void* weight_ptr, const void* cos_ptr,
                                                   const void* sin_ptr, void* out_ptr, int B, int S, int H, int D,
                                                   int x_row_stride, int x_col_offset, float eps, void* stream_ptr);
int anima_fused_rmsnorm_tanh_gate_res_bf16(const void* x_ptr, const void* y_ptr, const void* norm_w_ptr,
                                           const void* gate_ptr, void* out_ptr, int B, int S, int D, float eps,
                                           void* stream_ptr);
int anima_fused_swiglu_bf16(const void* up_gate_ptr, void* out_ptr, int M, int K, void* stream_ptr);
int anima_fused_swiglu_split_bf16(const void* x1_ptr, const void* x3_ptr, void* out_ptr, size_t n_elems,
                                  void* stream_ptr);
int anima_swiglu_nvfp4_linear_bf16(const void* up_gate_bf16, const void* w_fp4, const void* w_scale_blocked,
                                   float w_scale_2, void* y_bf16, int M, int N, int K, int y_padded, void* stream_ptr);
int anima_swiglu_split_nvfp4_linear_bf16(const void* x1_bf16, const void* x3_bf16, const void* w_fp4,
                                         const void* w_scale_blocked, float w_scale_2, void* y_bf16, int M, int N,
                                         int K, int y_padded, void* stream_ptr);

/* bw_vae_nhwc.cu */
int anima_conv2d_nhwc_bf16(const void* x, const void* w_nhwc, const void* bias_or_null, const void* skip_or_null,
                           void* out, int B, int H, int W, int C_in, int C_out, int kh, int pad, void* stream_ptr);
int anima_fused_nhwc_groupnorm_bf16(const void* x, const void* weight, const void* bias, void* out, int B, int HW,
                                    int C, int G, float eps, int apply_silu, void* stream_ptr);

#ifdef __cplusplus
}
#endif
