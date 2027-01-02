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
int32_t my_hip_trim_default_pool(size_t keep, size_t* reserved_before_out);
int32_t my_hip_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes, void* stream);
int32_t my_hip_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes, void* stream);
int32_t my_hip_memcpy_d2d(void* dst_dev, const void* src_dev, size_t bytes, void* stream);
int32_t my_hip_wmma_gfx12_supported();

int32_t my_hip_stream_create(void** stream_out);
/// A stream that never shares a hardware queue with the ones above.
int32_t my_hip_stream_create_apart(void** stream_out);
int32_t my_hip_stream_destroy(void* stream);
int32_t my_hip_stream_sync(void* stream);
/// 0 when `stream` is idle, 1 when it still works, negative on an error.
int32_t my_hip_stream_query(void* stream);
/// The next launch on `stream` (from a file that includes launch.h) does not
/// wait for the launches queued since the last ordinary one.
void my_hip_beside_next(void* stream);
void my_hip_beside_cancel();
/// Ordinary launches of the calling thread on `stream`.
uint64_t my_hip_ordered_launches(void* stream);

int32_t my_hip_event_create(void** event_out);
int32_t my_hip_event_destroy(void* event);
int32_t my_hip_event_record(void* event, void* stream);
int32_t my_hip_stream_wait_event(void* stream, void* event);
int32_t my_hip_event_elapsed_ms(float* ms_out, void* start_event, void* end_event);
int32_t my_hip_event_synchronize(void* event);

/// Pinned host memory for the PC probe. `mapped != 0` asks for
/// host-mapped memory so the GPU can read it through `dev_ptr_out`, which stays
/// null when the system grants only plain pinned memory.
int32_t my_hip_host_malloc(void** ptr_out, void** dev_ptr_out, size_t bytes, int32_t mapped);
int32_t my_hip_host_free(void* ptr);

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

/// One matrix of my_hip_glimmer_gemv_q8_1_f32: y[n] = w[n, k] * x[k].
typedef struct {
    const uint8_t* w;
    float*         y;
    int32_t        qt;
    int32_t        n;
    uint64_t       at; // weight bytes that decode reads before this matrix
} SwikGemvPart;

/// The matrices of one launch, for my_hip_glimmer_warm.
typedef struct {
    uint64_t       at;       // weight bytes that decode reads before this launch
    uint64_t       bytes;    // of all its matrices
    const uint8_t* w[4];
    uint64_t       size[4];
} SwikWarmLaunch;

/// Up to four matrices times the same Q8_1 activations, in one launch.
/// lanes8 picks the lane layout of Q4_K and IQ4_XS, which decides the last bits.
int32_t my_hip_glimmer_gemv_q8_1_f32(
    const uint8_t*      x_q8_1,
    const SwikGemvPart* parts,
    int32_t             count,
    int32_t             lanes8,
    int32_t             k,
    uint64_t*           progress, // receives how far decode has read; may be null
    void*               stream
);

/// Up to four interleaved matrices times the same 16 activation vectors (X16
/// blocks of hip/glimmer_gemm_rows.h).  `slices` waves share the columns of a row.
int32_t my_hip_glimmer_gemm_x16(
    const void* x, const SwikGemvPart* parts, int32_t count, int32_t k, int32_t slices, uint64_t* progress, void* stream
);

/// The high two bits of the codes of an interleaved IQ4_XS matrix (n rows, k
/// columns): 72 bytes for 136.
int32_t my_hip_glimmer_high_bits(const uint8_t* w, uint8_t* high, int32_t n, int32_t k, void* stream);

/// The best rows of an interleaved IQ4_XS matrix for each of the first `rows` of
/// 16 vectors.  `high` (see above) finds tiles of 16 rows, at most 1024 in all;
/// those are multiplied in full.  best: 16 * n / 16 floats.  list: 1025 + n / 16
/// words.  host_list: 1024 words, the tiles.  y: 16 rows of 1024 * 16 floats, in
/// the order of the tiles, and -FLT_MAX after the last one.
int32_t my_hip_glimmer_short_head(
    const void* x, const uint8_t* w, const uint8_t* high, int32_t n, int32_t k, int32_t rows, float* best, int32_t* list,
    int32_t* host_list, float* y, uint64_t* progress, uint64_t at, void* stream
);

/// Between the weight products of attention, for 16 tokens of a draft tree: norms,
/// RoPE, KV cache rows, attention and gate, into X16 blocks.  window 0: attend to
/// everything, without RoPE.  head_dim is 128.  Null gate: none.  Null depths and
/// mask: consecutive tokens that all see each other, and RoPE on columns 64 apart.
int32_t my_hip_glimmer_tree_attention(
    const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, float* k_cache, float* v_cache,
    const float* gate, void* out, const int32_t* d_pos, const int32_t* d_depths, const int32_t* d_mask, int32_t n_heads,
    int32_t n_kv_heads, int32_t window, float freq_base, float eps, void* stream
);

/// Between the weight products of the drafter, for 16 tokens of 6656 floats: the
/// convolution before a branch, and the one after it with the add and the norm.
int32_t my_hip_glimmer_draft_conv(
    const float* x, const float* delta, const float* base, void* out, int32_t dim, void* stream
);
int32_t my_hip_glimmer_draft_post(
    float* x, const float* branch, const float* delta, const float* base, const float* weight, float* out_f32, void* out,
    int32_t dim, float eps, int32_t skip, void* stream
);

/// Norm, RoPE (columns 64 apart, from position *d_pos) and KV cache rows of 16 keys
/// and values.  head_dim is 128.
int32_t my_hip_glimmer_context_kv(
    const float* k, const float* v, const float* k_norm, float* k_cache, float* v_cache, const int32_t* d_pos,
    int32_t n_kv_heads, float freq_base, float eps, void* stream
);

/// The kernels that make X16 blocks of 16 vectors of k floats: a copy (of the 16
/// given rows, or with null rows of the first 16), silu(a) * b
/// (mode 0) or a * sigmoid(b) (mode 1), and the norms after a branch.
int32_t my_hip_glimmer_to_x16(const float* src, const int32_t* rows, void* x, int32_t k, void* stream);
int32_t my_hip_glimmer_mul_to_x16(const float* a, const float* b, void* x, int32_t k, int32_t mode, void* stream);
int32_t my_hip_glimmer_post_norm_x16(
    float* x, const float* delta, const float* post_weight, const float* next_weight, void* out, int32_t dim, float post_eps,
    float next_eps, void* stream
);

/// Input of a Glimmer step from mapped host memory: the position, then (unless
/// d_depths is null) 16 depths and 16 masks, and embedding rows (n floats, a
/// multiple of 4).
int32_t my_hip_glimmer_step_input(
    const int32_t* host_ints, const float* host_x, int32_t* d_pos, int32_t* d_depths, int32_t* d_masks, float* x, int32_t n,
    void* stream
);

/// Reads the start of the next launch's matrices into the last-level cache while
/// decode is between weight products.  Runs on its own stream next to one token.
/// state: 8 + count 64-bit words; the first is `progress` of the products.
/// groups: how many workgroups read.
int32_t my_hip_glimmer_warm(
    const SwikWarmLaunch* plan,
    int32_t               count,
    uint64_t*             state,
    int32_t               groups,
    void*                 stream
);

/// *yes = 1 when each of the two streams can run a kernel while the other one
/// runs one.  Takes about 10 ms.  scratch: two 64-bit words on the GPU.
int32_t my_hip_streams_side_by_side(void* first, void* second, uint64_t* scratch, int32_t* yes);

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

/// Glimmer M==1 between two weight products (head_dim == 128): QK norm, RoPE when
/// swa_window > 0, the KV cache row, attention, elementwise sigmoid gate -> Q8_1.
int32_t my_hip_glimmer_attention_decode_q8_1_f32(
    const float*   q,
    const float*   k_in,
    const float*   v_in,
    const float*   q_norm,
    const float*   k_norm,
    float*         k_cache,
    float*         v_cache,
    const float*   elem_gate,
    uint8_t*       out_q8_1,
    const int32_t* d_pos,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        swa_window,
    float          freq_base,
    float          eps,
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

/// The same LayerNorm that also writes its rows as Q8_1 blocks.  `out` may be
/// NULL and `n` must be a multiple of 32.
int32_t my_hip_nano_sparse_layernorm_q8_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float*       out,
    uint8_t*     out_q8,
    int32_t      rows,
    int32_t      n,
    float        eps,
    void*        stream
);

/// LayerNorm of the raw indexer keys and `my_hip_nano_sparse_store_kv` in
/// one launch.  `idx_out` receives the F32 normalized keys and may be NULL.
int32_t my_hip_nano_sparse_norm_store_kv(
    const float* k,
    const float* v,
    const float* idx_k_raw,
    const float* norm_w,
    const float* norm_b,
    const uint64_t* k_table,
    const uint64_t* v_table,
    const uint64_t* idx_table,
    float*       idx_out,
    int32_t      token_start,
    int32_t      T,
    int32_t      chunk_size,
    int32_t      kv_fp8,
    float        eps,
    void*        stream
);

/// Convert K/V/indexer-key rows to FP16, or to FP8 with `kv_fp8` = 1, and store
/// them at absolute token positions through the supplied chunk-pointer tables.
/// The readers below take the same `kv_fp8`.
int32_t my_hip_nano_sparse_store_kv(
    const float* k,
    const float* v,
    const float* idx_k,
    const uint64_t* k_table,
    const uint64_t* v_table,
    const uint64_t* idx_table,
    int32_t      token_start,
    int32_t      T,
    int32_t      chunk_size,
    int32_t      kv_fp8,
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

/// Allocate and zero the multi-block top-k scratch.  Call once before the
/// first decode that can use it and outside any graph capture.  The scratch is
/// bound to this stream; a later call on another stream falls back to the
/// single-block kernel.
int32_t my_hip_nano_sparse_topk_multi_prepare(void* stream);

/// Multi-block exact top-k for one query.  It falls back to the single-block
/// path when queries != 1, n_allowed != NULL, fixed_n <= k, the scratch was
/// not prepared, or the call is on a different stream.
int32_t my_hip_nano_sparse_topk_multi_f32(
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
    int32_t kv_fp8,
    float weight_scale,
    void* stream
);

/// Fill dense query rows with 0..n_allowed-1.  Rows with n_allowed > k are
/// left to the top-k kernel.
// Candidate reuse: score the cells `list[0..m)` and `first_new ..` up to
// `n_cand` candidates for one query, exactly as the full scan scores them.
int32_t my_hip_nano_sparse_indexer_scores_list_f32(
    const float* q,
    const float* weights,
    const uint64_t* idx_table,
    const uint32_t* list,
    int32_t m,
    int32_t first_new,
    int32_t n_cand,
    float* scores,
    int32_t chunk_size,
    int32_t kv_fp8,
    float weight_scale,
    void* stream
);
int32_t my_hip_nano_sparse_candidates_to_cells_u32(
    uint32_t* selected,
    const uint32_t* list,
    int32_t m,
    int32_t first_new,
    int32_t k,
    void* stream
);
int32_t my_hip_nano_sparse_count_common_u32(
    const uint32_t* a,
    const uint32_t* b,
    int32_t k,
    uint32_t* count,
    void* stream
);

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
    int32_t kv_fp8,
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
    int32_t kv_fp8,
    float scale_log2,
    void* stream
);

/// Read-only WMMA indexer scores for one 16-query tile.  `scores` is
/// [queries][score_stride]; `idx_table` is the indexer-key chunk table.
int32_t my_hip_nano_sparse_indexer_scores_prompt_wmma_f32(
    const float* iq,
    const float* iw,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    int32_t kv_fp8,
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

/// Combine top-k expert down outputs in top-k order.
int32_t my_hip_nano_moe_combine_f32(
    const float* down,
    const float* weights,
    float* out,
    int32_t used,
    int32_t d,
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
int32_t my_hip_argmax_batch_f32(
    const float* logits,
    int32_t*     out_ids,
    int32_t      m,
    int32_t      n_vocab,
    void*        stream
);

/// Per-row ids and logits of the tokens at most `window` below token best[row].
int32_t my_hip_shortlist_f32(
    const float*   logits,
    const int32_t* best,
    uint32_t*      out,
    int32_t        m,
    int32_t        n_vocab,
    int32_t        cap,
    float          window,
    void*          stream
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

/// Per-row Top-`top_k` (<= 32) over [m, n_vocab] logits with logit_scale +
/// softcap applied to winners.
int32_t my_hip_topk_logits_f32(
    const float* logits,
    int32_t*     out_ids,
    float*       out_scores,
    int32_t      m,
    int32_t      n_vocab,
    int32_t      top_k,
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
    int32_t      ck,
    int32_t      cg,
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
    int32_t      ck,
    int32_t      cg,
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

/// K/V write for DFlash-2 caches: position `p` goes to slot `p & ring_mask`.
/// `d_pos` (nullable) replaces `pos_start` for captured graphs.
int32_t my_hip_dflash_ring_write_f32(
    const float*   k_in,
    const float*   v_in,
    float*         k_cache,
    float*         v_cache,
    int32_t        pos_start,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        kv_dim,
    int32_t        ring_mask,
    void*          stream
);

/// Causal DFlash-2 GQA attention: row `t` (position `block_pos + t`) sees the
/// keys `(pos - window, pos]` of a ring cache (head_dim == 128).
int32_t my_hip_attention_dflash_causal_f32(
    const float*   q,
    const float*   k_cache,
    const float*   v_cache,
    float*         out,
    int32_t        block_pos,
    const int32_t* d_pos,
    int32_t        m,
    int32_t        n_heads,
    int32_t        n_kv_heads,
    int32_t        head_dim,
    int32_t        window,
    int32_t        ring_mask,
    void*          stream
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

/// In-place topological KV compaction for accepted tree path (`src_idx[k] >= k`, `k = 0..n_keep-1`).
int32_t my_hip_compact_kv_rows_f32(
    float* const*  caches, // on the device
    int32_t        n_caches,
    int32_t        pos_start,
    const int32_t* host_src_idx,
    int32_t        n_keep,
    int32_t        kv_dim,
    void*          stream
);

/// One K or V cache of my_hip_compact_kv_layout.
typedef struct {
    uint32_t* data;
    uint16_t* scale; // null for F32
    int32_t   words; // of `data` per position
    int32_t   cap;   // ring positions, 0 = one slot per position
} SwikKvRows;

/// my_hip_compact_kv_rows_f32 for caches that are rings or quantized.
int32_t my_hip_compact_kv_layout(
    const SwikKvRows* caches, // on the device
    int32_t           n_caches,
    int32_t           pos_start,
    const int32_t*    host_src_idx,
    int32_t           n_keep,
    int32_t           kv_dim,
    void*             stream
);

/// How the KV kernels launched next by this thread store a layer (see
/// hip/kv_store.h).  Null scales, fmt 0 and cap 0: F32, one slot per position.
/// Only the batch writers, the batch and tree attention, and the Glimmer
/// attention and context kernels follow it.
void my_hip_set_kv_layout(uint16_t* k_scale, uint16_t* v_scale, int32_t fmt, int32_t cap);

/// In-place topological row compaction (e.g. DFlash taps buffer, `src_idx[k] >= k`).
int32_t my_hip_compact_rows_f32(
    float*         buf,
    const int32_t* host_src_idx,
    int32_t        n_keep,
    int32_t        row_len,
    void*          stream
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

/// Grouped, warp-coalesced, bitwise-exact Q8_K expert dot for 1..=8 verify
/// tokens sharing unique experts.
int32_t my_hip_nano_moe_expert_dot_grouped_f32(
    const uint8_t* q8_blocks,
    const uint64_t* table,
    const uint32_t* group_expert_ids,
    const uint32_t* group_offsets,
    const uint32_t* group_counts,
    const uint32_t* item_q8_row,
    const uint32_t* item_out_slot,
    float* out,
    int32_t n_groups,
    int32_t rows,
    int32_t n_blocks,
    int32_t weight_type,
    int32_t block_bytes,
    int32_t down_offset,
    void* stream
);

/// Batched top-k expert combine over `tokens` rows in exact choice order.
int32_t my_hip_nano_moe_combine_batch_f32(
    const float* down,
    const float* weights,
    float* out,
    int32_t tokens,
    int32_t used,
    int32_t d,
    void* stream
);

/// MXFP4 expert matrix-vector multiply for the MTP draft block.
/// `x` is F32 [n_blocks*32]; each selected expert has `rows` rows of
/// `n_blocks` 17-byte MXFP4 blocks.  When `relu_sqr` is nonzero, applies
/// `relu(16 * tanh(x / 16))^2` to match NemoChonk's clamped activation.
/// The input row of expert `e` starts at `x + e * x_expert_stride` (0 means
/// all experts share one activation row).  Output is [used, rows].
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

/// Compute normalized/scaled MoE combine weights on GPU directly from router
/// `probs[used]` without a mid-step host round-trip.
int32_t my_hip_nano_mtp_combine_weights_f32(
    const float* probs,
    float* weights,
    int32_t used,
    int32_t do_norm,
    float scale,
    void* stream
);

/// Single-block GPU argmax + top-2 logit margin (`best1 - best2`).
int32_t my_hip_nano_mtp_argmax_top2_f32(
    const float* logits,
    int32_t n,
    int32_t* out_id,
    float* out_margin,
    void* stream
);

// Fused Nano kernels.  Each file explains its layout and memory traffic.

/// y[m, n] = X[m, k] * W[n, k]^T.  A token's row has the same bits for every m.
int32_t my_hip_quant_gemv_f32(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    float*         y,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// `count` independent products in one launch: y[i][m, n[i]] = x[i] * w[i]^T.
int32_t my_hip_quant_gemv_multi_f32(
    const uint8_t* const* x_q8_1,
    const uint8_t* const* w,
    float* const*         y,
    const int32_t*        ggml_type,
    const int32_t*        n,
    const int32_t*        k,
    int32_t               count,
    int32_t               m,
    void*                 stream
);

/// Experts whose bit is set in `choice_mask`; outputs and activation rows are
/// packed in choice order.  `q8_stride_blocks` 0 shares one activation row.
int32_t my_hip_nano_expert_f32(
    const uint8_t*  q8_blocks,
    const uint64_t* table,
    const uint32_t* ids,
    float*          out,
    int32_t         used,
    int32_t         rows,
    int32_t         n_blocks,
    int32_t         weight_type,
    int32_t         down_offset,
    int32_t         q8_stride_blocks,
    uint64_t        choice_mask,
    void*           stream
);

int32_t my_hip_nano_expert_grouped_f32(
    const uint8_t*  q8_blocks,
    const uint64_t* table,
    const uint32_t* group_expert_ids,
    const uint32_t* group_offsets,
    const uint32_t* group_counts,
    const uint32_t* item_q8_row,
    const uint32_t* item_out_slot,
    float*          out,
    int32_t         n_groups,
    int32_t         rows,
    int32_t         n_blocks,
    int32_t         weight_type,
    int32_t         block_bytes_arg,
    int32_t         down_offset,
    void*           stream
);

/// Optional write (`update_a` not null) followed by 0..2 reads (`readN_w` not
/// null) of the written streams, for `m` tokens.
int32_t my_hip_nano_step_f32(
    const float* streams,
    float*       out,
    const float* mix,
    const float* write_w,
    const float* update_a,
    const float* update_b,
    const float* read0_w,
    const float* read0_norm,
    uint8_t*     read0_q8,
    float*       read0_f32,
    const float* read1_w,
    const float* read1_norm,
    uint8_t*     read1_q8,
    float*       read1_f32,
    int32_t      m,
    int32_t      n_streams,
    int32_t      dim,
    float        eps,
    void*        stream
);

int32_t my_hip_nano_gdp_core_f32(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* gate,
    const float* beta_lin,
    const float* alpha_lin,
    const float* conv_w,
    const float* conv_in,
    float*       conv_out,
    const float* a,
    const float* dt_b,
    const float* ssm_norm,
    const float* state_in,
    float*       state_out,
    uint8_t*     out_q8,
    int32_t      T,
    int32_t      h,
    float        l2_eps,
    float        decay_min,
    float        scale,
    float        rms_eps,
    void*        stream
);

int32_t my_hip_nano_router_f32(
    const float* x,
    const void*  gate,
    int32_t      gate_bf16,
    const float* bias,
    float*       scratch_sel,
    float*       scratch_prob,
    uint32_t*    scratch_done,
    float*       topk_probs,
    uint32_t*    topk_ids,
    float*       host_probs,
    uint32_t*    host_ids,
    uint32_t*    host_flag,
    uint32_t     flag_value,
    uint32_t*    picked,
    uint32_t     pass,
    int32_t      tokens,
    int32_t      n_embd,
    int32_t      n_expert,
    int32_t      used,
    int32_t      bias_on_logits,
    void*        stream
);

/// y[m, n] = Q8_1(relu(16 tanh(x * w^T / 16))^2), one Q8_1 block per 32 rows.
int32_t my_hip_quant_gemv_act_q8_1(
    const uint8_t* x_q8_1,
    const uint8_t* w,
    uint8_t*       out_q8_1,
    int32_t        ggml_type,
    int32_t        m,
    int32_t        n,
    int32_t        k,
    void*          stream
);

/// Up to 160 experts at host-supplied addresses.  Item i of the launch reads
/// activation row `item_row[i]` and writes slot `item_slot[i]`; the items of a
/// group are consecutive.  `up_act` 1 writes relu-square Q8_K blocks, 0 f32.
int32_t my_hip_nano_expert_batch(
    const uint8_t*  q8_blocks,
    void*           out,
    const uint64_t* group_base,
    const uint32_t* group_counts,
    const uint32_t* item_row,
    const uint32_t* item_slot,
    int32_t         n_groups,
    int32_t         rows,
    int32_t         n_blocks,
    int32_t         weight_type,
    int32_t         block_bytes_arg,
    int32_t         down_offset,
    int32_t         up_act,
    void*           stream
);

/// How a verify batch treats the missed experts of its speculative rows (token
/// >= 1); see nano_expert_plan.h.  `mode` 0 is off.  `sel` and `prob_all` are
/// the router's scores and probabilities of every expert, [tokens][n_expert];
/// `down_out` ([tokens * used][d]) gets zero rows for dropped picks.
typedef struct {
    const float* sel;
    const float* prob_all;
    float*       down_out;
    float        min_weight;
    int32_t      mode;
    int32_t      n_expert;
    int32_t      d;
} NanoSpecMiss;

/// Group the router's picks by expert into `plan` (8 KB) and compute the
/// combine weights.  `table` has the address of every expert of the layer, with
/// bit 0 set for host memory.  `spec` may be null (off).
int32_t my_hip_nano_expert_plan(
    const uint32_t* ids, const float* probs, const uint64_t* table, float* weights, void* plan,
    uint64_t scratch, uint64_t scratch_stride, int32_t scratch_slots, uint32_t down_offset,
    uint32_t host_down_offset, int32_t tokens, int32_t used, int32_t norm, float scale,
    const NanoSpecMiss* spec, void* stream
);

/// Copy one matrix of the plan's host-resident experts into its scratch slots: the
/// `bytes` at `host_offset` of an expert go to `offset` of its slot.
int32_t my_hip_nano_expert_fetch(
    const void* plan, uint32_t bytes, uint32_t offset, uint32_t host_offset, void* stream
);

/// my_hip_nano_expert_batch for the experts of a plan.  `up_act` 1 writes the
/// activations of item i to slot i, 0 reads them there.  With `copied`, missed
/// experts are there once that word has reached `want`; `late` gets 1 if never.
int32_t my_hip_nano_expert_planned(
    const uint8_t* q8_blocks, void* out, const void* plan, int32_t max_groups, int32_t rows,
    int32_t n_blocks, int32_t weight_type, int32_t block_bytes_arg, int32_t up_act,
    const uint32_t* copied, uint32_t* lost, uint32_t* late, uint32_t want, uint32_t host_offset,
    void* stream
);

/// Copy the missed experts of all layers of a pass, on a stream of its own.  A
/// layer starts when the router has raised its word of `board` to `pass`; `late`
/// gets 1 if that takes too long.
/// `tables[l]` as above, null without experts; `shapes[4 l ..]`: bytes of the up
/// and the down matrix, offset of the down matrix in VRAM slots and in host memory.
/// `scratch_bases[l]` and `scratch_slots[l]` give the scratch region of layer l.
/// With `spec_mode` != 0, `probs` ([items] router probabilities, rows of `used`)
/// selects which missed experts of speculative rows are copied, as in
/// NanoSpecMiss.
/// With `pre_k` > 0, bit l of `pre_layers` says that a prediction of `pre_k`
/// experts is launched for layer l; those outside VRAM are copied into the
/// `pre_slots` slots at `pre_region` until the router of layer l has its picks.
/// `stats_on`: the kernels record what they waited for.
int32_t my_hip_nano_pass_fetch(
    void* board, uint32_t* late, const uint32_t* ids, uint64_t scratch_stride,
    int32_t items, uint32_t pass, int32_t n_layers,
    const uint64_t* const* tables, const uint32_t* shapes,
    const uint64_t* scratch_bases, const int32_t* scratch_slots,
    const float* probs, int32_t used, int32_t spec_mode, float min_weight, uint64_t pre_region,
    uint64_t pre_layers, int32_t pre_slots, int32_t pre_k, uint32_t stats_on, void* stream
);

/// The `used` experts that `gate` (plus `offset` on the logits, may be null)
/// expects for one router input row: ids into `topk_ids`, then `pass` into
/// `picked`.  Scores are sigmoid(logit) + bias.
int32_t my_hip_nano_router_predict(
    const float* x, const void* gate, int32_t gate_bf16, const float* bias, const float* offset,
    float* scratch_sel, float* scratch_prob, uint32_t* scratch_done, float* topk_probs,
    uint32_t* topk_ids, uint32_t* picked, uint32_t pass, int32_t n_expert, int32_t used,
    void* stream
);

/// With `seen`: wait for the first word of `board`, then set `seen`.  Without:
/// write that word.
int32_t my_hip_nano_fetch_probe(void* board, uint32_t* seen, void* stream);

/// Copy `n` floats into host-visible memory, then store `flag_value` there.
int32_t my_hip_nano_publish_f32(
    const float* src,
    float*       host_dst,
    int32_t      n,
    uint32_t*    host_flag,
    uint32_t     flag_value,
    void*        stream
);

/// Either job may be empty (`n_shared` or `q8k_blocks` 0).
int32_t my_hip_nano_act_f32(
    const float* x_shared,
    uint8_t*     out_q81,
    int32_t      n_shared,
    const float* x_routed,
    uint8_t*     out_q8k,
    int32_t      q8k_blocks,
    int32_t      relu_routed,
    void*        stream
);

/// Exactly one of `weights` (VRAM) and `host_weights` (read during the call,
/// at most 512) is set.  `cpu_down` null: every choice of every token is in `down`.  Otherwise one
/// token whose choices outside `gpu_mask` come from host memory once `cpu_flag`
/// holds `expected_flag`.
int32_t my_hip_nano_combine_norm_f32(
    const float*   down,
    const float*   cpu_down,
    const float*   weights,
    const float*   host_weights,
    const float*   norm,
    uint8_t*       out_q8,
    int32_t        tokens,
    int32_t        used,
    int32_t        d,
    float          eps,
    uint64_t       gpu_mask,
    const int32_t* cpu_flag,
    int32_t        expected_flag,
    int32_t        max_spins,
    int32_t*       status,
    void*          stream
);

#ifdef __cplusplus
} // extern "C"
#endif
