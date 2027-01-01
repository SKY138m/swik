#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Runtime & Memory Management (C ABI boundary between Rust and HIP C++)
//
// Convention for EVERY function in this header:
//   - Returns `int32_t` HIP error code (`0 == hipSuccess`).
//   - All pointers are opaque `void*` / typed raw pointers; ownership & RAII
//     live on the Rust side (`src/gpu/mod.rs`).
//   - Every kernel takes `void* stream` (`NULL` = default stream) and checks
//     `hipGetLastError()` before returning.
// ============================================================================

const char* my_hip_error_string(int32_t err);

int32_t my_hip_device_count(int32_t* count_out);
int32_t my_hip_set_device(int32_t device_id);
int32_t my_hip_mem_free(size_t* free_bytes_out);
int32_t my_hip_pci_bus_id(int32_t device_id, char* buf, int32_t len);
int32_t my_hip_device_info(
    int32_t device_id,
    char*   name_buf,
    size_t  name_buf_len,
    char*   arch_buf,
    size_t  arch_buf_len,
    size_t* total_mem_bytes_out,
    int32_t* warp_size_out
);

/// Number of compute units (works on both RX 9070 and RX 9070 XT).
int32_t my_hip_device_cu_count(int32_t device_id, int32_t* cu_out);
/// HIP runtime and driver versions (integer `MAJOR*10000000 + ...`).
int32_t my_hip_versions(int32_t* runtime_out, int32_t* driver_out);

int32_t my_hip_malloc(void** ptr_out, size_t bytes);
int32_t my_hip_free(void* ptr);
int32_t my_hip_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, void* stream);
int32_t my_hip_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, void* stream);
int32_t my_hip_memcpy_d2d(void* dst_dev, const void* src_dev, size_t bytes, void* stream);
int32_t my_hip_wmma_gfx12_supported();

int32_t my_hip_stream_create(void** stream_out);
int32_t my_hip_stream_destroy(void* stream);
int32_t my_hip_stream_sync(void* stream);

int32_t my_hip_event_create(void** event_out);
int32_t my_hip_event_destroy(void* event);
int32_t my_hip_event_record(void* event, void* stream);
int32_t my_hip_stream_wait_event(void* stream, void* event);
int32_t my_hip_event_elapsed_ms(float* ms_out, void* start_event, void* end_event);
int32_t my_hip_event_synchronize(void* event);

/// Pinned host memory for the PC probe. `mapped != 0` asks for
/// host-mapped memory so the GPU can read it through a device pointer.
int32_t my_hip_host_malloc(void** ptr_out, size_t bytes, int32_t mapped);
int32_t my_hip_host_free(void* ptr);
int32_t my_hip_host_get_device_pointer(void** dev_ptr_out, void* host_ptr);

/// Launch the GPU -> CPU -> GPU flag round-trip probe kernel.
int32_t my_hip_probe_roundtrip_launch(void* flags_dev, int32_t iters, void* stream);

// HIP Graph capture/replay for zero-launch-overhead Decode (M == 1).
int32_t my_hip_stream_begin_capture(void* stream);
int32_t my_hip_stream_end_capture_instantiate(void* stream, void** graph_exec_out);
int32_t my_hip_graph_launch(void* graph_exec, void* stream);
int32_t my_hip_graph_exec_destroy(void* graph_exec);

// ============================================================================
// Multi-Token Matrix Multiplication Kernels
//
// Shape convention (matches GGUF linear weights directly):
//   X : [M, K] row-major  (M = number of tokens >= 1, K = in_features)
//   W : [N, K] row-major  (N = out_features,          K = in_features)
//   Y : [M, N] row-major  (Y[m, n] = sum_{k=0..K-1} X[m, k] * W[n, k])
// ============================================================================

/// Pure F32: W(f32) * X(f32) -> Y(f32), F32 accumulation.
int32_t my_hip_matmul_f32(
    const float* x,
    const float* w,
    float*       y,
    int32_t      m,
    int32_t      n,
    int32_t      k,
    void*        stream
);

/// F16 weights (native GGUF) * F32 activations -> Y(f32), F32 accumulation.
int32_t my_hip_matmul_w16a32(
    const float*    x,
    const uint16_t* w_f16,
    float*          y,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Pure F16 I/O: W(f16) * X(f16) -> Y(f16), F32 accumulation.
int32_t my_hip_matmul_f16(
    const uint16_t* x_f16,
    const uint16_t* w_f16,
    uint16_t*       y_f16,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Convert F32 array to F16 on GPU.
int32_t my_hip_f32_to_f16(
    const float* src,
    uint16_t*    dst_f16,
    int64_t      n_elems,
    void*        stream
);

/// Double-buffered 128x128x64 RDNA4 WMMA GEMM: X(f16) * W(f16)^T -> Y(f32).
int32_t my_hip_matmul_wmma_f16_f32(
    const uint16_t* x_f16,
    const uint16_t* w_f16,
    float*          y,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Quantize F16 array to per-256-block signed int8 + float32 scales on GPU.
int32_t my_hip_quantize_f16_to_i8_blk256(
    const uint16_t* src_f16,
    int8_t*         dst_i8,
    float*          dst_scales,
    int64_t         n_elems,
    void*           stream
);

/// RDNA4 IU8 WMMA GEMM (128x128x128 / 128x64x128, per-256-block scales): X(i8) * W(i8)^T -> Y(f32).
int32_t my_hip_matmul_wmma_i8_blk256_f32(
    const int8_t* x_i8,
    const float*  x_scales,
    const int8_t* w_i8,
    const float*  w_scales,
    float*        y,
    int32_t       m,
    int32_t       n,
    int32_t       k,
    void*         stream
);

/// Fused SwiGLU directly to per-256-block signed int8 + float32 scales (+ optional per-16-elem float sums).
int32_t my_hip_swiglu_to_i8_blk256(
    const float* gate,
    const float* up,
    int8_t*      out_i8,
    float*       out_scales,
    float*       out_sum16,
    int64_t      n,
    void*        stream
);

/// Fused sigmoid elementwise gate directly to per-256-block signed int8 + float32 scales (+ optional per-16-elem float sums).
int32_t my_hip_sigmoid_elem_gate_to_i8_blk256(
    const float* attn_out,
    const float* gate,
    int8_t*      out_i8,
    float*       out_scales,
    float*       out_sum16,
    int64_t      n,
    void*        stream
);

/// Fused post-norm + residual add + next RMSNorm directly to per-256-block int8 + float32 scales (+ optional per-16-elem float sums).
int32_t my_hip_post_norm_add_rms_norm_eps_to_i8_blk256(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    int8_t*      norm_out_i8,
    float*       norm_out_scales,
    float*       norm_out_sum16,
    int32_t      n_rows,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
);

/// RDNA4 WMMA (gfx1200/gfx1201): casts X(f32)->fp16 in LDS, W(f16) -> Y(f32), F32 acc.
int32_t my_hip_matmul_wmma(
    const float*    x,
    const uint16_t* w_f16,
    float*          y,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Fused M==1 FFN gate + up + SwiGLU GEMV: out[n] = silu(dot(w_gate[n], x)) * dot(w_up[n], x).
int32_t my_hip_ffn_gate_up_swiglu_gemv_w16a32(
    const float*    x,
    const uint16_t* w_gate_f16,
    const uint16_t* w_up_f16,
    float*          out,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Fused multi-token FFN gate + up + SwiGLU WMMA (RDNA4 gfx12).
int32_t my_hip_ffn_gate_up_swiglu_wmma(
    const float*    x,
    const uint16_t* w_gate_f16,
    const uint16_t* w_up_f16,
    float*          out,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Quantized block dequantization to F32 (supports all 13 GGML quant types in Glimmer 1.5).
int32_t my_hip_dequantize_row_f32(
    const uint8_t* src,
    float*         dst,
    int32_t        ggml_type,
    int32_t        n_elems,
    void*          stream
);

/// Quantized matmul with F32 activations & F32 accumulation: Y[m, n] = X[m, k] * dequant(W[n, k])^T.
int32_t my_hip_matmul_quant_f32(
    const float*   x,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// Quantize F32 activation vector [n_elems] into Q8_1 blocks (40 bytes per 32 floats).
int32_t my_hip_quantize_q8_1_f32(
    const float* x,
    uint8_t*     out_q8_1,
    int32_t      n_elems,
    void*        stream
);

/// Lossless GPU weight repacker: converts IQ1_S/IQ1_M -> RP2 (50), Q3_K -> RP3_Q3K (51),
/// IQ2_XXS/IQ2_XS -> RP3_IQ2 (52) on load for zero-LUT peak-bandwidth RDNA4 GEMV.
int32_t my_hip_repack_quant(
    const uint8_t* src,
    uint8_t*       dst,
    int32_t        src_type,
    int32_t        dst_type,
    int32_t        n_rows,
    int32_t        k,
    void*          stream
);

/// Fast M==1 Q8_1 + RDNA4 sudot4 + LDS-LUT quantized GEMV for all 13 GGML types.
int32_t my_hip_matmul_quant_q8_1_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// Fused Q8_0 KV projection (attn_k + attn_v in 1 launch).
int32_t my_hip_matmul_quant_q8_1_kv_q8_0_f32(
    const uint8_t* x_q8_1,
    const uint8_t* wk,
    const uint8_t* wv,
    float*         yk,
    float*         yv,
    int32_t        kv_dim,
    int32_t        k,
    void*          stream
);

/// Single-launch fused Q + K + V + Gate GEMV (mixed quant types).
int32_t my_hip_glimmer_gemv_qkvg_q8_1_f32(
    const uint8_t* x_q8_1,
    const uint8_t* wq, int32_t qt_q, int32_t n_q, float* yq,
    const uint8_t* wk, int32_t qt_k, int32_t n_k, float* yk,
    const uint8_t* wv, int32_t qt_v, int32_t n_v, float* yv,
    const uint8_t* wg, int32_t qt_g, int32_t n_g, float* yg,
    int32_t        k,
    void*          stream
);

/// Single-launch (homo) or 2-launch (mixed) specialized FFN Gate + Up + SwiGLU -> Q8_1.
int32_t my_hip_glimmer_gemv_ffn_swiglu_q8_1_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w_gate, int32_t qt_gate,
    const uint8_t* w_up,   int32_t qt_up,
    float*         gate_tmp_f32,
    uint8_t*       out_q8_1,
    int32_t        n_ff,
    int32_t        k,
    void*          stream
);

/// Fused M==1 post_norm(post_eps) + residual_add + next_rms_norm(next_eps) + Q8_1 quantize.
int32_t my_hip_post_norm_add_rms_norm_eps_q8_1_f32(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    uint8_t*     out_q8_1,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
);

/// Fused elementwise sigmoid gate + Q8_1 quantize: `out_q8_1 = quant_q8_1(attn_out * sigmoid(gate))`.
int32_t my_hip_sigmoid_elem_gate_q8_1_f32(
    const float* attn_out,
    const float* gate,
    uint8_t*     out_q8_1,
    int32_t      n,
    void*        stream
);

/// Fused SwiGLU + Q8_1 quantize: `out_q8_1 = quant_q8_1(silu(gate) * up)`.
int32_t my_hip_swiglu_q8_1_f32(
    const float* gate,
    const float* up,
    uint8_t*     out_q8_1,
    int32_t      n,
    void*        stream
);

/// Fused M==1 Glimmer QK-Norm + optional Interleaved RoPE + KV cache write (head_dim == 128).
int32_t my_hip_glimmer_qk_norm_rope_kv_dev_f32(
    float*         q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        is_swa,
    float          freq_base,
    float          eps,
    void*          stream
);

// ============================================================================
// RMSNorm Kernel (multi-row: full hidden [M, D] or per-head [M * H, head_dim])
// ============================================================================

int32_t my_hip_rms_norm_f32(
    const float* x,
    const float* weight,
    float*       out,
    int32_t      n_rows,
    int32_t      dim,
    float        eps,
    void*        stream
);

/// Fused residual add + RMSNorm: `x[i] += delta[i]; norm_out[i] = rms_norm(x, weight)[i]`.
int32_t my_hip_add_rms_norm_f32(
    float*       x,
    const float* delta,
    const float* weight,
    float*       norm_out,
    int32_t      n_rows,
    int32_t      dim,
    float        eps,
    void*        stream
);

/// Fused post-norm + residual add + optional next RMSNorm.
int32_t my_hip_post_norm_add_rms_norm_f32(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    float*       norm_out,
    int32_t      n_rows,
    int32_t      dim,
    float        eps,
    void*        stream
);

// ============================================================================
// NeoX Rotary Position Embedding (in-place on [M, n_heads, head_dim])
// ============================================================================

int32_t my_hip_rope_neox_f32(
    float*       x,
    const float* freq_factors, // NULL for standard RoPE (SWA layers)
    int32_t      m,
    int32_t      n_heads,
    int32_t      head_dim,
    int32_t      n_dims,
    int32_t      pos_start,
    float        freq_base,
    void*        stream
);

/// Interleaved (NORM) RoPE: rotates pairs (2*i, 2*i + 1) for Glimmer SWA layers.
int32_t my_hip_rope_norm_f32(
    float*       x,
    const float* freq_factors,
    int32_t      m,
    int32_t      n_heads,
    int32_t      head_dim,
    int32_t      n_dims,
    int32_t      pos_start,
    float        freq_base,
    void*        stream
);

/// Fused Q+K+V+gate post-processing (head_dim == 128):
/// Splits qkvg[m, q_dim + 2*kv_dim + n_heads], applies QK-Norm + NeoX RoPE to Q and K,
/// writes Q to q_out, K/V directly to k_cache/v_cache at pos_start..pos_start+m, and gate to gate_out.
int32_t my_hip_qkvg_post_f32(
    const float* qkvg,
    const float* q_norm,
    const float* k_norm,
    const float* freq_factors, // NULL for standard RoPE
    float*       q_out,
    float*       k_cache,
    float*       v_cache,
    float*       gate_out,
    int32_t      m,
    int32_t      pos_start,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      n_dims,
    float        freq_base,
    float        eps,
    void*        stream
);

/// Device-pos variant of `my_hip_qkvg_post_f32` for M == 1 HIP Graph capture (`*d_pos`).
int32_t my_hip_qkvg_post_dev_f32(
    const float*   qkvg,
    const float*   q_norm,
    const float*   k_norm,
    const float*   freq_factors,
    float*         q_out,
    float*         k_cache,
    float*         v_cache,
    float*         gate_out,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    float          freq_base,
    float          eps,
    void*          stream
);

// ============================================================================
// ShortConv1D Step (causal depthwise conv + B/C/X gating + state shift)
// ============================================================================

int32_t my_hip_shortconv_step_f32(
    const float* bcx,
    const float* conv_weight,
    float*       state,
    float*       out,
    int32_t      n_embd,
    int32_t      l_cache,
    void*        stream
);

int32_t my_hip_shortconv_batch_f32(
    const float* bcx,         // [m, 3 * n_embd]
    const float* conv_weight, // [n_embd, l_cache]
    float*       state,       // [n_embd, l_cache - 1]
    float*       out,         // [m, n_embd]
    int32_t      m,
    int32_t      n_embd,
    int32_t      l_cache,
    void*        stream
);

// ============================================================================
// KV Cache Write, GQA/SWA Attention Step, and Per-Head Sigmoid Gate
// ============================================================================

int32_t my_hip_kv_cache_write_f32(
    const float* k_in,
    const float* v_in,
    float*       k_cache,
    float*       v_cache,
    int32_t      pos,
    int32_t      kv_dim,
    void*        stream
);

int32_t my_hip_attention_step_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float*       out,
    int32_t      pos,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window, // 0 = full causal attention
    void*        stream
);

int32_t my_hip_sigmoid_head_gate_f32(
    float*       attn_out,
    const float* gate_logits,
    int32_t      n_heads,
    int32_t      head_dim,
    void*        stream
);

int32_t my_hip_kv_cache_write_batch_f32(
    const float* k_in,    // [m, kv_dim]
    const float* v_in,    // [m, kv_dim]
    float*       k_cache,
    float*       v_cache,
    int32_t      pos_start,
    int32_t      m,
    int32_t      kv_dim,
    void*        stream
);

int32_t my_hip_attention_batch_f32(
    const float* q,       // [m, n_heads, head_dim]
    const float* k_cache,
    const float* v_cache,
    float*       out,     // [m, n_heads, head_dim]
    int32_t      pos_start,
    int32_t      m,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
);

/// Fused decode attention + per-head sigmoid gate (head_dim == 128).
int32_t my_hip_attention_step_gated_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const float* gate_logits,
    float*       out,
    int32_t      pos,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
);

/// Device-pos variant of `my_hip_attention_step_gated_f32` for HIP Graph capture (`*d_pos`).
int32_t my_hip_attention_step_gated_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    const float*   gate_logits,
    float*         out,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

/// Fused prefill Q4-tiled attention + per-head sigmoid gate (head_dim == 128).
int32_t my_hip_attention_batch_gated_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const float* gate_logits,
    float*       out,
    int32_t      pos_start,
    int32_t      m,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
);

int32_t my_hip_sigmoid_head_gate_batch_f32(
    float*       attn_out,    // [m, n_heads, head_dim]
    const float* gate_logits, // [m, n_heads]
    int32_t      m,
    int32_t      n_heads,
    int32_t      head_dim,
    void*        stream
);

// ============================================================================
// Elementwise & Utility Kernels (Embedding Lookup, SwiGLU, Residual Add, Argmax)
// ============================================================================

int32_t my_hip_embed_lookup_f16(
    const uint16_t* table_f16,
    float*          out_f32,
    int32_t         token_id,
    int32_t         n_embd,
    void*           stream
);

int32_t my_hip_embed_lookup_batch_f16(
    const uint16_t* table_f16,
    const int32_t*  token_ids, // [m] on device
    float*          out_f32,   // [m, n_embd]
    int32_t         m,
    int32_t         n_embd,
    void*           stream
);

int32_t my_hip_copy_f32(
    const float* src,
    float*       dst,
    int32_t      src_offset,
    int32_t      n,
    void*        stream
);

int32_t my_hip_swiglu_f32(
    const float* gate,
    const float* up,
    float*       out,
    int32_t      n,
    void*        stream
);

int32_t my_hip_add_inplace_f32(
    float*       dst,
    const float* src,
    int32_t      n,
    void*        stream
);

int32_t my_hip_argmax_f32(
    const float* data,
    int32_t*     out_idx,
    int32_t      n,
    void*        stream
);

/// Elementwise sigmoid gate: `out[i] *= sigmoid(gate[i])`.
int32_t my_hip_sigmoid_elem_gate_f32(
    float*       out,
    const float* gate,
    int32_t      n,
    void*        stream
);

/// Fused post-norm + residual add + optional next RMSNorm with separate epsilons.
int32_t my_hip_post_norm_add_rms_norm_eps_f32(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    float*       norm_out,
    int32_t      n_rows,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
);

/// Interleaved (NORM) RoPE with device pos pointer (`*d_pos`) for HIP Graph capture.
int32_t my_hip_rope_norm_dev_f32(
    float*         x,
    const float*   freq_factors,
    int32_t        m,
    int32_t        n_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    const int32_t* d_pos,
    float          freq_base,
    void*          stream
);

/// Device-pos KV cache write for M == 1 HIP Graph capture.
int32_t my_hip_kv_cache_write_dev_f32(
    const float*   k_in,
    const float*   v_in,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        kv_dim,
    void*          stream
);

/// Device-pos decode attention (no head gate) for M == 1 HIP Graph capture.
int32_t my_hip_attention_step_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

/// Fused Glimmer M==1 attention + elementwise sigmoid gate -> Q8_1 (head_dim == 128).
int32_t my_hip_glimmer_attention_step_gate_q8_1_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    const float*   elem_gate,
    uint8_t*       out_q8_1,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

/// Fast wave32 parallel dequantization to F16 (for RDNA4 WMMA prefill).
int32_t my_hip_dequantize_row_f16(
    const uint8_t* src,
    uint16_t*      dst_f16,
    int32_t        ggml_type,
    int64_t        n_elems,
    void*          stream
);

/// Fused SwiGLU -> F16 output for prefill WMMA (eliminates F32 ffn_hidden traffic).
int32_t my_hip_swiglu_to_f16(
    const float* gate,
    const float* up,
    uint16_t*    out_f16,
    int32_t      n,
    void*        stream
);

/// Fused elementwise sigmoid attention gate -> F16 output for prefill WMMA.
int32_t my_hip_sigmoid_elem_gate_to_f16(
    const float* attn_out,
    const float* gate,
    uint16_t*    out_f16,
    int32_t      n,
    void*        stream
);

/// Fused post_norm(post_eps) + residual_add + next_rms_norm(next_eps) -> F16 output (for WMMA prefill).
int32_t my_hip_post_norm_add_rms_norm_eps_to_f16(
    float*       x,
    const float* delta,
    const float* post_weight,
    const float* next_weight,
    uint16_t*    norm_out_f16,
    int32_t      n_rows,
    int32_t      dim,
    float        post_eps,
    float        next_eps,
    void*        stream
);

/// Small-batch (M = 1..64) Q8_1 quantized GEMM sharing W across M tokens in registers.
int32_t my_hip_matmul_quant_q8_1_batch_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// Same Q8_1 batch GEMM, but m=1 also uses the batch reduction order.  The
/// result for one token is bitwise identical whether it is evaluated alone or
/// as row m of a larger batch.
int32_t my_hip_matmul_quant_q8_1_batch_consistent_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// NemoChonk hyper-connection streams use [tokens][streams][dim].
int32_t my_hip_nano_read_streams_f32(
    const float* streams,
    const float* read_w,
    float*       out,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    void*        stream
);

/// Fused weighted stream read + RMSNorm.  The unfused path is
/// my_hip_nano_read_streams_f32 followed by my_hip_rms_norm_f32.
int32_t my_hip_nano_read_streams_rmsnorm_f32(
    const float* streams,
    const float* read_w,
    const float* weight,
    float*       out,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    float        eps,
    void*        stream
);

/// Three-stream write: out[t,o,i] = sum_s mix[o,s]*streams[t,s,i]
///                                  + write_w[o]*update[t,i].
int32_t my_hip_nano_write_streams_f32(
    const float* streams,
    const float* mix,
    const float* write_w,
    const float* update,
    float*       out,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    void*        stream
);

/// In-place variant for the prompt path.  n_streams must be <= 8.
int32_t my_hip_nano_write_streams_inplace_f32(
    float*       streams,
    const float* mix,
    const float* write_w,
    const float* update,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    void*        stream
);

/// NanoChonk activation: relu(16*tanh(x/16))^2.
int32_t my_hip_nano_relu_sqr_f32(
    const float* x,
    float*       out,
    int32_t      n,
    void*        stream
);

/// Fused relu-square + Q8_1 quantization (40-byte blocks, 32 values/block).
int32_t my_hip_nano_relu_sqr_q8_1_f32(
    const float* x,
    uint8_t*     out_q8_1,
    int32_t      n_elems,
    void*        stream
);

/// GDP conv/silu/L2-normalization preparation for a chunk of tokens.
int32_t my_hip_nano_gdp_prep_f32(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* beta_lin,
    const float* alpha_lin,
    const float* conv_w,
    const float* conv_in,
    const float* a,
    const float* dt_b,
    float*       q_norm,
    float*       k_norm,
    float*       v_out,
    float*       beta_out,
    float*       g_out,
    float*       conv_out,
    int32_t      T,
    int32_t      h,
    float        l2_eps,
    float        decay_min,
    int32_t      parallel,
    void*        stream
);

/// GDP state update.  state_in and state_out may alias.
int32_t my_hip_nano_gdp_apply_f32(
    const float* q_norm,
    const float* k_norm,
    const float* v,
    const float* beta,
    const float* g,
    const float* state_in,
    float*       state_out,
    float*       out,
    int32_t      T,
    int32_t      h,
    float        scale,
    void*        stream
);

/// GDP output gate and per-head RMSNorm.
int32_t my_hip_nano_gdp_post_f32(
    const float* out,
    const float* gate,
    const float* ssm_norm,
    float*       gated,
    int32_t      T,
    int32_t      h,
    float        eps,
    void*        stream
);

/// Sparse-attention indexer LayerNorm for [rows, n] F32 rows.
int32_t my_hip_nano_sparse_layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float*       out,
    int32_t      rows,
    int32_t      n,
    float        eps,
    void*        stream
);

/// Convert K/V/indexer-key rows to FP16 and store them at absolute token
/// positions through the supplied chunk-pointer tables.
int32_t my_hip_nano_sparse_store_kv_f16(
    const float* k,
    const float* v,
    const float* idx_k,
    const uint64_t* k_table,
    const uint64_t* v_table,
    const uint64_t* idx_table,
    int32_t      token_start,
    int32_t      T,
    int32_t      chunk_size,
    void*        stream
);

/// Exact top-k over one score row per query, followed by an ascending cell sort.
/// `n_allowed` may be NULL to use `fixed_n` for every query.  `k` must be a
/// power of two.  The result for each query is `k` cell indices in ascending
/// cell order.
int32_t my_hip_nano_sparse_topk_f32(
    const float*   scores,
    const int32_t* n_allowed,
    int32_t        fixed_n,
    uint32_t*      out_indices,
    int32_t        queries,
    int32_t        score_stride,
    int32_t        k,
    void*          stream
);

/// Sampled lower-bound exact top-k for long contexts.  Candidate keys are
/// temporary 64-bit slots of length queries * candidate_capacity.  The result
/// is sorted by cell index.  candidate_counts may be NULL.
int32_t my_hip_nano_sparse_topk_prefilter_f32(
    const float* scores,
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint64_t* candidate_keys,
    int32_t candidate_capacity,
    uint32_t* out_indices,
    int32_t queries,
    int32_t score_stride,
    int32_t k,
    int32_t sample_stride,
    uint32_t* candidate_counts,
    void* stream
);

/// Four-head lightning indexer scores for up to eight query tokens, sharing
/// each indexer-key row across the queries in the batch.
int32_t my_hip_nano_sparse_indexer_scores_f32(
    const float* q,
    const float* weights,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    float weight_scale,
    void* stream
);

/// Fill dense query rows with 0..n_allowed-1.  Rows with n_allowed > k are
/// left to the top-k kernel.
int32_t my_hip_nano_sparse_fill_dense_indices_u32(
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint32_t* out,
    int32_t queries,
    int32_t stride,
    int32_t k,
    void* stream
);

/// Sparse/dense attention over selected cache cells for one query per row and
/// 16 query heads.  The selected cell list is expected in ascending order.
int32_t my_hip_nano_sparse_attention_f32(
    const float* q,
    const uint32_t* indices,
    const int32_t* n_selected,
    int32_t fixed_n_selected,
    const uint64_t* k_table,
    const uint64_t* v_table,
    float* out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    float scale,
    void* stream
);

/// Read-only prompt attention over the selected cells (RDNA4 WMMA, 16 query
/// heads, one 256-wide KV head).  `indices` is [queries][index_stride] and
/// `n_selected[queries]` gives each query's selected-cell count.
int32_t my_hip_nano_sparse_prompt_attention_f32(
    const float* q,
    const uint32_t* indices,
    const int32_t* n_selected,
    const uint64_t* k_table,
    const uint64_t* v_table,
    float* out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    float scale_log2,
    void* stream
);

/// Read-only WMMA indexer scores for one 16-query tile.  `scores` is
/// [queries][score_stride]; `idx_table` is the FP16 indexer-key chunk table.
int32_t my_hip_nano_sparse_indexer_scores_prompt_wmma_f32(
    const float* iq,
    const float* iw,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    float indexer_scale,
    void* stream
);

/// Fused routed activation: relu-square then Q8_K quantization of `n_blocks`
/// 256-element blocks.  Bitwise identical to the separate F32 activation plus
/// Q8_K quantization kernels.
int32_t my_hip_nano_moe_relu_sqr_q8k_f32(
    const float* x,
    uint8_t* out,
    int32_t n_blocks,
    void* stream
);

/// Quantize F32 rows into Q8_K blocks (256 int8 values plus one f32 scale,
/// stored as 260 bytes: scale at offset 0, signed codes at offset 4).
int32_t my_hip_nano_moe_quantize_q8k_f32(
    const float* x,
    uint8_t* out,
    int32_t n_blocks,
    void* stream
);

/// Routed-expert dot products.  `table` maps expert ids to VRAM slot
/// addresses; `ids` are the top-k expert ids for one token.  `down_offset` is
/// 0 for the up matrix and the aligned up-matrix byte offset for the down
/// matrix.
int32_t my_hip_nano_moe_expert_dot_f32(
    const uint8_t* q8_blocks,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t weight_type,
    int32_t block_bytes,
    int32_t down_offset,
    int32_t q8_choice_stride_blocks,
    void* stream
);

/// Masked routed-expert dot products.  Only choices whose bit is set in
/// `choice_mask` are computed; their outputs are packed in increasing choice
/// order.  `used` is still the full top-k count used to index `ids`.
int32_t my_hip_nano_moe_expert_dot_masked_f32(
    const uint8_t* q8_blocks,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t weight_type,
    int32_t block_bytes,
    int32_t down_offset,
    int32_t q8_choice_stride_blocks,
    uint64_t choice_mask,
    void* stream
);

/// Router: F32 gate matvec, sigmoid, deterministic top-k (higher score, lower
/// expert id).  `logits_out` and `probs_out` may be NULL when only the top-k
/// rows are needed.
int32_t my_hip_nano_moe_router_f32(
    const float* x,
    const float* gate,
    const float* bias,
    float* topk_probs,
    uint32_t* topk_ids,
    float* logits_out,
    float* probs_out,
    int32_t n_embd,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits,
    void* stream
);

/// Split router stages: a multi-block F32 gate matvec and a deterministic
/// top-k over the resulting logits/probabilities.
int32_t my_hip_nano_moe_router_logits_f32(
    const float* x,
    const float* gate,
    float* logits,
    float* probs,
    int32_t n_embd,
    int32_t n_expert,
    void* stream
);

int32_t my_hip_nano_moe_router_topk_f32(
    const float* logits,
    const float* probs,
    const float* bias,
    float* topk_probs,
    uint32_t* topk_ids,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits,
    void* stream
);

/// Combine top-k expert down outputs in top-k order.
int32_t my_hip_nano_moe_combine_f32(
    const float* down,
    const float* weights,
    float* out,
    int32_t used,
    int32_t d,
    void* stream
);

/// Combine packed GPU down outputs and CPU down outputs from mapped pinned
/// memory in the original top-k order.  `gpu_mask` selects the GPU choices
/// (packed in increasing choice order); the other choices come from
/// `cpu_down` at their original choice index.  When any CPU choice is used,
/// the kernel acquires `cpu_flag` (system scope) and waits for
/// `expected_flag`.  `status` is optional mapped host memory for a timeout
/// error (-1).
int32_t my_hip_nano_moe_combine_split_f32(
    const float* gpu_down,
    const float* cpu_down,
    const float* weights,
    float* out,
    uint64_t gpu_mask,
    int32_t used,
    int32_t d,
    int32_t* cpu_flag,
    int32_t expected_flag,
    int32_t max_spins,
    int32_t* status,
    void* stream
);

/// Publish a completed ring-buffer slot to the host.  The kernel issues a
/// system-scope release store after a system fence.
int32_t my_hip_nano_moe_flag_release(
    int32_t* flag,
    int32_t value,
    void* stream
);

/// Batch argmax over [m, n_vocab] F32 logits -> [m] int32 token IDs.
int32_t my_hip_argmax_batch_fast_f32(
    const float* logits,
    void*        scratch,
    int32_t*     out_ids,
    int32_t      m,
    int32_t      n_vocab,
    void*        stream
);

int32_t my_hip_argmax_batch_f32(
    const float* logits,
    int32_t*     out_ids,
    int32_t      m,
    int32_t      n_vocab,
    void*        stream
);

/// 2-pass parallel per-row Top-16 over [m, n_vocab] logits.
/// `scratch` must hold at least `m * 32 * 16 * 8` bytes.
int32_t my_hip_topk16_logits_fast_f32(
    const float* logits,
    void*        scratch,
    int32_t*     out_ids,
    float*       out_scores,
    int32_t      m,
    int32_t      n_vocab,
    float        scale,
    float        softcap,
    void*        stream
);

/// Per-row Top-16 over [m, n_vocab] logits with logit_scale + softcap applied to winners.
int32_t my_hip_topk16_logits_f32(
    const float* logits,
    int32_t*     out_ids,
    float*       out_scores,
    int32_t      m,
    int32_t      n_vocab,
    float        scale,
    float        softcap,
    void*        stream
);

/// Copy hidden state [m, dim] into tap buffer [m, n_taps * dim] at slice `tap_idx`.
int32_t my_hip_copy_tap_f32(
    const float* src,
    float*       taps,
    int32_t      m,
    int32_t      dim,
    int32_t      tap_idx,
    int32_t      n_taps,
    void*        stream
);

/// DFlash-2 grouped causal-in-block conv (side = 0).
int32_t my_hip_dflash_conv_f32(
    const float* x,
    const float* delta,
    const float* base,
    float*       out,
    int32_t      rows,
    int32_t      H,
    int32_t      side,
    void*        stream
);

/// DFlash-2 grouped conv (side = 1) + residual add + optional RMSNorm (rows >= norm_start).
int32_t my_hip_dflash_conv_add_rms_norm_f32(
    float*       res_io,
    const float* branch,
    const float* delta,
    const float* base,
    const float* norm_w,
    float*       out_norm,
    int32_t      rows,
    int32_t      H,
    int32_t      side,
    float        eps,
    int32_t      norm_start,
    void*        stream
);

/// Non-causal DFlash-2 GQA attention over [start_pos .. kv_len - 1] (head_dim == 128).
int32_t my_hip_attention_dflash_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float*       out,
    int32_t      kv_len,
    int32_t      m,
    int32_t      n_heads,
    int32_t      n_kv_heads,
    int32_t      head_dim,
    int32_t      swa_window,
    void*        stream
);

/// Logit scaling + softcap: `logits[i] = softcap * tanh((logits[i] * scale) / softcap)`.
int32_t my_hip_logit_scale_softcap_f32(
    float*  logits,
    int32_t n,
    float   scale,
    float   softcap,
    void*   stream
);

/// Repack quantized weights from row-major to Tile16 (+0 B VRAM, 16-row coalesced).
int32_t my_hip_repack_tile16(
    const uint8_t* src,
    uint8_t*       dst,
    int32_t        quant_type,
    int32_t        rows,
    int32_t        cols,
    void*          stream
);

/// RDNA4 FP16 WMMA quantized GEMM for M = 1..16 tokens over Tile16 weights (optional Split-K).
int32_t my_hip_matmul_quant_wmma16_f16(
    const uint16_t* x_f16,
    const uint8_t*  w_t16,
    float*          y,
    float*          splitk_scratch,
    int32_t         quant_type,
    int32_t         m,
    int32_t         n,
    int32_t         k,
    void*           stream
);

/// Dequantize Tile16 weights to row-major F16 (for Prefill WMMA in Tile16 mode).
int32_t my_hip_dequantize_tile16_row_f16(
    const uint8_t* w_t16,
    uint16_t*      dst_f16,
    int32_t        quant_type,
    int32_t        rows,
    int32_t        cols,
    void*          stream
);

/// Dequantize row-major quantized weights to per-256-block int8 + float32 scales (for IU8 WMMA prefill).
int32_t my_hip_dequantize_row_i8_blk256(
    const uint8_t* src,
    int8_t*        dst_i8,
    float*         dst_scales,
    int32_t        ggml_type,
    int64_t        n_elems,
    void*          stream
);

/// Dequantize Tile16 weights to row-major per-256-block int8 + float32 scales (for IU8 WMMA prefill).
int32_t my_hip_dequantize_tile16_row_i8_blk256(
    const uint8_t* w_t16,
    int8_t*        dst_i8,
    float*         dst_scales,
    int32_t        quant_type,
    int32_t        rows,
    int32_t        cols,
    void*          stream
);

/// Quantize F32 [m, k] to per-256-block signed int8 + float32 scales + per-16-elem float sums (for IU8 Verify-16).
int32_t my_hip_quantize_f32_to_i8_blk256_sum16(
    const float* src,
    int8_t*      dst_i8,
    float*       dst_scales,
    float*       dst_sum16,
    int64_t      n_elems,
    void*        stream
);

/// RDNA4 IU8 WMMA Verify-16 kernel (1..16 tokens, Tile16 weights, Split-K).
/// RDNA4 IU8 WMMA Verify-32 (1..32 tokens) over lane-contiguous IL weights (100% bit-exact with Verify-16).
int32_t my_hip_matmul_quant_wmma32_i8_il(
    const int8_t*  x_i8,
    const float*   x_scales,
    const float*   x_sum16,
    const uint8_t* w_il,
    float*         y,
    float*         splitk_scratch,
    int32_t        quant_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// Fused multi-op RDNA4 IU8 WMMA Verify-32 over lane-contiguous IL weights.
int32_t my_hip_matmul_quant_wmma32_i8_il_fused(
    const int8_t*  x_i8,
    const float*   x_scales,
    const float*   x_sum16,
    const uint8_t* w0, float* y0, int32_t n0, int32_t qt0,
    const uint8_t* w1, float* y1, int32_t n1, int32_t qt1,
    const uint8_t* w2, float* y2, int32_t n2, int32_t qt2,
    const uint8_t* w3, float* y3, int32_t n3, int32_t qt3,
    int32_t        n_ops,
    int32_t        m,
    int32_t        k,
    void*          stream
);

int32_t my_hip_matmul_quant_wmma16_i8(
    const int8_t*  x_i8,
    const float*   x_scales,
    const float*   x_sum16,
    const uint8_t* w_t16,
    float*         y,
    float*         splitk_scratch,
    int32_t        quant_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

int32_t my_hip_rope_neox_dev_f32(
    float*         x,
    const float*   freq_factors,
    int32_t        m,
    int32_t        n_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    const int32_t* d_pos,
    float          freq_base,
    void*          stream
);

int32_t my_hip_kv_cache_write_batch_dev_f32(
    const float*   k_in,
    const float*   v_in,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        kv_dim,
    void*          stream
);

int32_t my_hip_attention_batch_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

int32_t my_hip_attention_dflash_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

int32_t my_hip_glimmer_verify_qk_norm_rope_kv_tree_dev_f32(
    float*         q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    const int32_t* d_depths,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        is_swa,
    float          freq_base,
    float          eps,
    void*          stream
);

/// Fused DFlash QK-Norm + NeoX RoPE + KV cache write (head_dim == 128; q == nullptr for K+V only).
int32_t my_hip_dflash_qk_norm_rope_kv_dev_f32(
    float*         q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    float          freq_base,
    float          eps,
    void*          stream
);

/// Interleaved (NORM) RoPE with per-token tree depth offsets `d_depths[m]`.
int32_t my_hip_rope_norm_tree_dev_f32(
    float*         x,
    const float*   freq_factors,
    int32_t        m,
    int32_t        n_heads,
    int32_t        head_dim,
    int32_t        n_dims,
    const int32_t* d_pos,
    const int32_t* d_depths,
    float          freq_base,
    void*          stream
);

/// Tree-masked GQA attention for speculative tree verification (`m <= 16`).
int32_t my_hip_attention_tree_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    const int32_t* d_pos,
    const int32_t* d_depths,
    const int32_t* d_tree_mask,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

int32_t my_hip_attention_tree_sig_gate_i8_dev_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    const float*   elem_gate,
    int8_t*        out_i8,
    float*         out_scales,
    float*         out_sum16,
    const int32_t* d_pos,
    const int32_t* d_depths,
    const int32_t* d_tree_mask,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    void*          stream
);

/// In-place topological KV compaction for accepted tree path (`src_idx[k] >= k`, `k = 0..n_keep-1`).
int32_t my_hip_compact_kv_rows_f32(
    float*         k_cache,
    float*         v_cache,
    int32_t        pos_start,
    const int32_t* host_src_idx,
    int32_t        n_keep,
    int32_t        kv_dim,
    void*          stream
);

/// In-place topological row compaction (e.g. DFlash taps buffer, `src_idx[k] >= k`).
int32_t my_hip_compact_rows_f32(
    float*         buf,
    const int32_t* host_src_idx,
    int32_t        n_keep,
    int32_t        row_len,
    void*          stream
);

/// Batch router for prompt chunks.  One block per token; exact
/// per-token accumulation order matches my_hip_nano_moe_router_f32.
int32_t my_hip_nano_moe_router_batch_f32(
    const float* x,
    const float* gate,
    const float* bias,
    float* topk_probs,
    uint32_t* topk_ids,
    int32_t tokens,
    int32_t n_embd,
    int32_t n_expert,
    int32_t used,
    int32_t bias_on_logits,
    void* stream
);

/// Gather rows selected by indices: dst[row] = src[indices[row]].
int32_t my_hip_nano_moe_gather_rows_f32(
    const float* src,
    const uint32_t* indices,
    float* dst,
    int32_t rows,
    int32_t cols,
    void* stream
);

/// Add scaled rows into token-major output: dst[index[row]] += src[row]*weight[row].
int32_t my_hip_nano_moe_scatter_add_scaled_rows_f32(
    const float* src,
    const uint32_t* indices,
    const float* weights,
    float* dst,
    int32_t rows,
    int32_t cols,
    void* stream
);

/// Zero an F32 buffer.
int32_t my_hip_nano_moe_zero_f32(
    float* out,
    int32_t n,
    void* stream
);

/// MXFP4 expert matrix-vector multiply for the MTP draft block.
/// `x` is F32 [n_blocks*32]; each selected expert has `rows` rows of
/// `n_blocks` 17-byte MXFP4 blocks.  When `relu_sqr` is nonzero the result is
/// clamped at zero and squared.  The input row of expert `e` starts at
/// `x + e * x_expert_stride` (0 means all experts share one activation row).
/// Output is [used, rows].
int32_t my_hip_nano_mtp_mxfp4_expert_dot_f32(
    const float* x,
    const uint64_t* table,
    const uint32_t* ids,
    float* out,
    int32_t used,
    int32_t rows,
    int32_t n_blocks,
    int32_t relu_sqr,
    int32_t x_expert_stride,
    void* stream
);

// Bit-exact fused split-K sum + post_norm + add + next RMSNorm + blk256 INT8 quantize (dim == 6656)
int32_t my_hip_post_norm_add_rms_norm_splitk_eps_to_i8_blk256(
    float*       x,
    const float* delta_parts,
    const float* post_weight,
    const float* next_weight,
    int8_t*      norm_out_i8,
    float*       norm_out_scales,
    float*       norm_out_sum16,
    int32_t      n_rows,
    int32_t      dim,
    int32_t      nsk,
    float        post_eps,
    float        next_eps,
    void*        stream
);
int32_t my_hip_matmul_quant_wmma16_i8_il_nosum(
    const int8_t*  x_i8,
    const float*   x_scales,
    const float*   x_sum16,
    const uint8_t* w_il,
    float*         y,
    float*         splitk_scratch,
    int32_t        quant_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    int32_t*       out_nsk,
    void*          stream
);
int32_t my_hip_matmul_quant_wmma32_i8_il_nosum(
    const int8_t*  x_i8,
    const float*   x_scales,
    const float*   x_sum16,
    const uint8_t* w_il,
    float*         y,
    float*         splitk_scratch,
    int32_t        quant_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    int32_t*       out_nsk,
    void*          stream
);

// Fast native FP16/BF16 WMMA DFlash-2 kernels (hip/dflash_fast.hip)
int32_t my_hip_dflash_repack_q4_k(
    const uint8_t* src, uint8_t* dst, int32_t rows, int32_t cols, void* stream
);
int32_t my_hip_dflash_repack_bf16(
    const uint16_t* src, uint8_t* dst, int32_t rows, int32_t cols, void* stream
);
int32_t my_hip_dflash_rms_bf16(
    const float* x, const float* w, float* y_f32, uint16_t* y_bf16, float eps, void* stream
);
int32_t my_hip_dflash_output_norm_15(
    const float* x, const float* w, float* y_f32, uint16_t* y_f16, float eps, void* stream
);
int32_t my_hip_dflash_bf16_conv_proj(
    const uint16_t* x_bf16, const uint8_t* w_packed, float* parts, float* out, void* stream
);
int32_t my_hip_dflash_conv_half(
    const float* x, const float* dyn, const float* base, uint16_t* y_f16, void* stream
);
int32_t my_hip_dflash_qkv16_fused(
    const uint16_t* x_f16,
    const uint8_t* w_q, const uint8_t* w_k, const uint8_t* w_v,
    const float* q_norm, const float* k_norm,
    float* q_out, uint16_t* k_ring_f16, uint16_t* v_ring_f16,
    const int32_t* d_pos, float* parts, float freq_base, float eps, void* stream
);
int32_t my_hip_dflash_att_half(
    const float* q, const uint16_t* k_ring_f16, const uint16_t* v_ring_f16,
    uint16_t* out_f16, const int32_t* d_pos, void* stream
);
int32_t my_hip_dflash_out16_conv_add(
    const uint16_t* x_f16, const uint8_t* w_q4k,
    const float* dyn, const float* base, float* residual,
    float* parts, int32_t k_dim, void* stream
);
int32_t my_hip_dflash_gate_up16(
    const uint16_t* x_f16, const uint8_t* w_gate, const uint8_t* w_up,
    uint16_t* out_f16, void* stream
);
int32_t my_hip_dflash_fc_v16_q4_k(
    const uint16_t* x_f16, const uint8_t* w_fc,
    float* parts, float* out, int32_t t_rows, int32_t k_dim, void* stream
);
int32_t my_hip_dflash_inject_kv_grouped(
    const uint16_t* x_f16,
    const uint8_t* const* w_k_ptrs,
    const uint8_t* const* w_v_ptrs,
    const float* const*   k_norm_ptrs,
    uint16_t* const*      k_ring_ptrs,
    uint16_t* const*      v_ring_ptrs,
    float*                parts,
    const int32_t*        d_pos,
    int32_t               t_rows,
    float                 freq_base,
    float                 eps,
    void*                 stream
);

#ifdef __cplusplus
} // extern "C"
#endif
