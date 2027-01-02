//! Raw `extern "C"` FFI declarations matching `hip/kernels.h` 1:1.
//!
//! No caller outside `src/gpu/mod.rs` should ever touch these unsafe functions directly.

use std::ffi::{c_char, c_void};

/// One matrix of `my_hip_glimmer_gemv_q8_1_f32`; same fields as in `hip/kernels.h`.
#[repr(C)]
pub struct SwikGemvPart {
    pub w: *const u8,
    pub y: *mut f32,
    pub qt: i32,
    pub n: i32,
    pub at: u64,
}

/// One entry of the plan of `my_hip_glimmer_warm`; same fields as in `hip/kernels.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SwikWarmLaunch {
    pub at: u64,
    pub bytes: u64,
    pub w: [*const u8; 4],
    pub size: [u64; 4],
}

/// `NanoSpecMiss` of `hip/kernels.h`: how a verify batch treats the missed
/// experts of its speculative rows.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NanoSpecMiss {
    pub sel: *const f32,
    pub prob_all: *const f32,
    pub down_out: *mut f32,
    pub min_weight: f32,
    pub mode: i32,
    pub n_expert: i32,
    pub d: i32,
}

/// One cache of `my_hip_compact_kv_layout`; same fields as in `hip/kernels.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SwikKvRows {
    pub data: *mut f32,
    pub scale: *mut u16,
    pub words: i32,
    pub cap: i32,
}

unsafe extern "C" {
    pub fn my_hip_error_string(err: i32) -> *const c_char;

    pub fn my_hip_device_count(count_out: *mut i32) -> i32;
    pub fn my_hip_set_device(device_id: i32) -> i32;
    pub fn my_hip_mem_free(free_bytes_out: *mut usize) -> i32;
    pub fn my_hip_pci_bus_id(device_id: i32, buf: *mut c_char, len: i32) -> i32;
    pub fn my_hip_device_info(
        device_id: i32,
        name_buf: *mut c_char,
        name_buf_len: usize,
        arch_buf: *mut c_char,
        arch_buf_len: usize,
        total_mem_bytes_out: *mut usize,
        warp_size_out: *mut i32,
    ) -> i32;

    pub fn my_hip_device_cu_count(device_id: i32, cu_out: *mut i32) -> i32;
    pub fn my_hip_versions(runtime_out: *mut i32, driver_out: *mut i32) -> i32;

    pub fn my_hip_malloc(ptr_out: *mut *mut c_void, bytes: usize) -> i32;
    pub fn my_hip_free(ptr: *mut c_void) -> i32;
    pub fn my_hip_trim_default_pool(keep: usize, reserved_before_out: *mut usize) -> i32;
    pub fn my_hip_memcpy_h2d(
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_memcpy_d2h(
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_wmma_gfx12_supported() -> i32;

    pub fn my_hip_memcpy_d2d(
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_stream_create(stream_out: *mut *mut c_void) -> i32;
    pub fn my_hip_stream_create_apart(stream_out: *mut *mut c_void) -> i32;
    pub fn my_hip_stream_destroy(stream: *mut c_void) -> i32;
    pub fn my_hip_stream_sync(stream: *mut c_void) -> i32;
    pub fn my_hip_stream_query(stream: *mut c_void) -> i32;
    pub fn my_hip_beside_next(stream: *mut c_void);
    pub fn my_hip_beside_cancel();
    pub fn my_hip_ordered_launches(stream: *mut c_void) -> u64;

    pub fn my_hip_event_create(event_out: *mut *mut c_void) -> i32;
    pub fn my_hip_event_destroy(event: *mut c_void) -> i32;
    pub fn my_hip_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn my_hip_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;
    pub fn my_hip_event_elapsed_ms(
        ms_out: *mut f32,
        start_event: *mut c_void,
        end_event: *mut c_void,
    ) -> i32;
    pub fn my_hip_event_synchronize(event: *mut c_void) -> i32;
    pub fn my_hip_event_query(event: *mut c_void) -> i32;

    pub fn my_hip_host_malloc(
        ptr_out: *mut *mut c_void,
        dev_ptr_out: *mut *mut c_void,
        bytes: usize,
        mapped: i32,
    ) -> i32;
    pub fn my_hip_host_free(ptr: *mut c_void) -> i32;
    pub fn my_hip_probe_roundtrip_launch(
        flags_dev: *mut c_void,
        iters: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_stream_begin_capture(stream: *mut c_void) -> i32;
    pub fn my_hip_stream_end_capture_instantiate(
        stream: *mut c_void,
        graph_exec_out: *mut *mut c_void,
    ) -> i32;
    pub fn my_hip_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
    pub fn my_hip_graph_exec_destroy(graph_exec: *mut c_void) -> i32;

    pub fn my_hip_matmul_f32(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_w16a32(
        x: *const f32,
        w_f16: *const u16,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_f16(
        x_f16: *const u16,
        w_f16: *const u16,
        y_f16: *mut u16,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_f32_to_f16(
        src: *const f32,
        dst_f16: *mut u16,
        n_elems: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_wmma_f16_f32(
        x_f16: *const u16,
        w_f16: *const u16,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_quantize_f16_to_i8_blk256(
        src_f16: *const u16,
        dst_i8: *mut i8,
        dst_scales: *mut f32,
        n_elems: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_wmma_i8_blk256_f32(
        x_i8: *const i8,
        x_scales: *const f32,
        w_i8: *const i8,
        w_scales: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_swiglu_to_i8_blk256(
        gate: *const f32,
        up: *const f32,
        out_i8: *mut i8,
        out_scales: *mut f32,
        out_sum16: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_sigmoid_elem_gate_to_i8_blk256(
        attn_out: *const f32,
        gate: *const f32,
        out_i8: *mut i8,
        out_scales: *mut f32,
        out_sum16: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_post_norm_add_rms_norm_eps_to_i8_blk256(
        x: *mut f32,
        delta: *const f32,
        post_weight: *const f32,
        next_weight: *const f32,
        norm_out_i8: *mut i8,
        norm_out_scales: *mut f32,
        norm_out_sum16: *mut f32,
        n_rows: i32,
        dim: i32,
        post_eps: f32,
        next_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_wmma(
        x: *const f32,
        w_f16: *const u16,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_ffn_gate_up_swiglu_gemv_w16a32(
        x: *const f32,
        w_gate_f16: *const u16,
        w_up_f16: *const u16,
        out: *mut f32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_ffn_gate_up_swiglu_wmma(
        x: *const f32,
        w_gate_f16: *const u16,
        w_up_f16: *const u16,
        out: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dequantize_row_f32(
        src: *const u8,
        dst: *mut f32,
        ggml_type: i32,
        n_elems: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dequantize_row_f16(
        src: *const u8,
        dst_f16: *mut u16,
        ggml_type: i32,
        n_elems: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dequantize_row_i8_blk256(
        src: *const u8,
        dst_i8: *mut i8,
        dst_scales: *mut f32,
        ggml_type: i32,
        n_elems: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_f32(
        x: *const f32,
        w: *const u8,
        y: *mut f32,
        ggml_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_quantize_q8_1_f32(
        x: *const f32,
        out_q8_1: *mut u8,
        n_elems: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_repack_quant(
        src: *const u8,
        dst: *mut u8,
        src_type: i32,
        dst_type: i32,
        n_rows: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_q8_1_f32(
        x_q8_1: *const u8,
        w: *const u8,
        y: *mut f32,
        ggml_type: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_q8_1_kv_q8_0_f32(
        x_q8_1: *const u8,
        wk: *const u8,
        wv: *const u8,
        yk: *mut f32,
        yv: *mut f32,
        kv_dim: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_glimmer_gemv_q8_1_f32(
        x_q8_1: *const u8,
        parts: *const SwikGemvPart,
        count: i32,
        lanes8: i32,
        k: i32,
        progress: *mut u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_glimmer_gemm_x16(
        x: *const c_void,
        parts: *const SwikGemvPart,
        count: i32,
        k: i32,
        slices: i32,
        progress: *mut u64,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_high_bits(w: *const u8, high: *mut u8, n: i32, k: i32, stream: *mut c_void) -> i32;
    pub fn my_hip_glimmer_short_head(
        x: *const c_void,
        w: *const u8,
        high: *const u8,
        n: i32,
        k: i32,
        rows: i32,
        best: *mut f32,
        list: *mut i32,
        host_list: *mut i32,
        y: *mut f32,
        progress: *mut u64,
        at: u64,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_tree_attention(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        gate: *const f32,
        out: *mut c_void,
        d_pos: *const i32,
        d_depths: *const i32,
        d_mask: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        window: i32,
        freq_base: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_draft_conv(
        x: *const f32,
        delta: *const f32,
        base: *const f32,
        out: *mut c_void,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_draft_post(
        x: *mut f32,
        branch: *const f32,
        delta: *const f32,
        base: *const f32,
        weight: *const f32,
        out_f32: *mut f32,
        out: *mut c_void,
        dim: i32,
        eps: f32,
        skip: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_context_kv(
        k: *const f32,
        v: *const f32,
        k_norm: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        d_pos: *const i32,
        n_kv_heads: i32,
        freq_base: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_to_x16(src: *const f32, rows: *const i32, x: *mut c_void, k: i32, stream: *mut c_void) -> i32;
    pub fn my_hip_glimmer_mul_to_x16(
        a: *const f32,
        b: *const f32,
        x: *mut c_void,
        k: i32,
        mode: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_glimmer_post_norm_x16(
        x: *mut f32,
        delta: *const f32,
        post_weight: *const f32,
        next_weight: *const f32,
        out: *mut c_void,
        dim: i32,
        post_eps: f32,
        next_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_glimmer_step_input(
        host_ints: *const i32,
        host_x: *const f32,
        d_pos: *mut i32,
        d_depths: *mut i32,
        d_masks: *mut i32,
        x: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_glimmer_warm(
        plan: *const SwikWarmLaunch,
        count: i32,
        state: *mut u64,
        groups: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_streams_side_by_side(
        first: *mut c_void,
        second: *mut c_void,
        scratch: *mut u64,
        yes: *mut i32,
    ) -> i32;

    pub fn my_hip_post_norm_add_rms_norm_eps_q8_1_f32(
        x: *mut f32,
        delta: *const f32,
        post_weight: *const f32,
        next_weight: *const f32,
        out_q8_1: *mut u8,
        dim: i32,
        post_eps: f32,
        next_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_sigmoid_elem_gate_q8_1_f32(
        attn_out: *const f32,
        gate: *const f32,
        out_q8_1: *mut u8,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_swiglu_q8_1_f32(
        gate: *const f32,
        up: *const f32,
        out_q8_1: *mut u8,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_glimmer_qk_norm_rope_kv_dev_f32(
        q: *mut f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        d_pos: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        is_swa: i32,
        freq_base: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_rms_norm_f32(
        x: *const f32,
        weight: *const f32,
        out: *mut f32,
        n_rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_add_rms_norm_f32(
        x: *mut f32,
        delta: *const f32,
        weight: *const f32,
        norm_out: *mut f32,
        n_rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_post_norm_add_rms_norm_f32(
        x: *mut f32,
        delta: *const f32,
        post_weight: *const f32,
        next_weight: *const f32,
        norm_out: *mut f32,
        n_rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_rope_neox_f32(
        x: *mut f32,
        freq_factors: *const f32,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        n_dims: i32,
        pos_start: i32,
        freq_base: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_rope_norm_f32(
        x: *mut f32,
        freq_factors: *const f32,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        n_dims: i32,
        pos_start: i32,
        freq_base: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_qkvg_post_f32(
        qkvg: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        freq_factors: *const f32,
        q_out: *mut f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        gate_out: *mut f32,
        m: i32,
        pos_start: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        n_dims: i32,
        freq_base: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_qkvg_post_dev_f32(
        qkvg: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        freq_factors: *const f32,
        q_out: *mut f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        gate_out: *mut f32,
        d_pos: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        n_dims: i32,
        freq_base: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_shortconv_step_f32(
        bcx: *const f32,
        conv_weight: *const f32,
        state: *mut f32,
        out: *mut f32,
        n_embd: i32,
        l_cache: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_kv_cache_write_f32(
        k_in: *const f32,
        v_in: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        pos: i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_step_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        pos: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_sigmoid_head_gate_f32(
        attn_out: *mut f32,
        gate_logits: *const f32,
        n_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_embed_lookup_f16(
        table_f16: *const u16,
        out_f32: *mut f32,
        token_id: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_swiglu_f32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_add_inplace_f32(
        dst: *mut f32,
        src: *const f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_argmax_f32(
        data: *const f32,
        out_idx: *mut i32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_sigmoid_elem_gate_f32(
        out: *mut f32,
        gate: *const f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_swiglu_to_f16(
        gate: *const f32,
        up: *const f32,
        out_f16: *mut u16,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_sigmoid_elem_gate_to_f16(
        attn_out: *const f32,
        gate: *const f32,
        out_f16: *mut u16,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_post_norm_add_rms_norm_eps_to_f16(
        x: *mut f32,
        delta: *const f32,
        post_weight: *const f32,
        next_weight: *const f32,
        norm_out_f16: *mut u16,
        n_rows: i32,
        dim: i32,
        post_eps: f32,
        next_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_q8_1_batch_f32(
        x_q8_1: *const u8,
        w: *const u8,
        y: *mut f32,
        ggml_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_q8_1_batch_consistent_f32(
        x_q8_1: *const u8,
        w: *const u8,
        y: *mut f32,
        ggml_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_read_streams_f32(
        streams: *const f32,
        read_w: *const f32,
        out: *mut f32,
        m: i32,
        n_streams: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_read_streams_rmsnorm_f32(
        streams: *const f32,
        read_w: *const f32,
        weight: *const f32,
        out: *mut f32,
        m: i32,
        n_streams: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_write_streams_f32(
        streams: *const f32,
        mix: *const f32,
        write_w: *const f32,
        update: *const f32,
        out: *mut f32,
        m: i32,
        n_streams: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_write_streams_inplace_f32(
        streams: *mut f32,
        mix: *const f32,
        write_w: *const f32,
        update: *const f32,
        m: i32,
        n_streams: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_relu_sqr_f32(
        x: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_relu_sqr_q8_1_f32(
        x: *const f32,
        out_q8_1: *mut u8,
        n_elems: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_gdp_prep_f32(
        q_raw: *const f32,
        k_raw: *const f32,
        v_raw: *const f32,
        beta_lin: *const f32,
        alpha_lin: *const f32,
        conv_w: *const f32,
        conv_in: *const f32,
        a: *const f32,
        dt_b: *const f32,
        q_norm: *mut f32,
        k_norm: *mut f32,
        v_out: *mut f32,
        beta_out: *mut f32,
        g_out: *mut f32,
        conv_out: *mut f32,
        t: i32,
        h: i32,
        l2_eps: f32,
        decay_min: f32,
        parallel: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_gdp_apply_f32(
        q_norm: *const f32,
        k_norm: *const f32,
        v: *const f32,
        beta: *const f32,
        g: *const f32,
        state_in: *const f32,
        state_out: *mut f32,
        out: *mut f32,
        t: i32,
        h: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_gdp_post_f32(
        out: *const f32,
        gate: *const f32,
        ssm_norm: *const f32,
        gated: *mut f32,
        t: i32,
        h: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_layernorm_f32(
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        rows: i32,
        n: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_layernorm_q8_f32(
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        out_q8: *mut u8,
        rows: i32,
        n: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_norm_store_kv(
        k: *const f32,
        v: *const f32,
        idx_k_raw: *const f32,
        norm_w: *const f32,
        norm_b: *const f32,
        k_table: *const u64,
        v_table: *const u64,
        idx_table: *const u64,
        idx_out: *mut f32,
        token_start: i32,
        t: i32,
        chunk_size: i32,
        kv_fp8: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_store_kv(
        k: *const f32,
        v: *const f32,
        idx_k: *const f32,
        k_table: *const u64,
        v_table: *const u64,
        idx_table: *const u64,
        token_start: i32,
        t: i32,
        chunk_size: i32,
        kv_fp8: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_topk_f32(
        scores: *const f32,
        n_allowed: *const i32,
        fixed_n: i32,
        out_indices: *mut u32,
        queries: i32,
        score_stride: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_topk_multi_prepare(stream: *mut c_void) -> i32;

    pub fn my_hip_nano_sparse_topk_multi_f32(
        scores: *const f32,
        n_allowed: *const i32,
        fixed_n: i32,
        out_indices: *mut u32,
        queries: i32,
        score_stride: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_topk_prefilter_f32(
        scores: *const f32,
        n_allowed: *const i32,
        fixed_n: i32,
        candidate_keys: *mut u64,
        candidate_capacity: i32,
        out_indices: *mut u32,
        queries: i32,
        score_stride: i32,
        k: i32,
        sample_stride: i32,
        candidate_counts: *mut u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_indexer_scores_f32(
        q: *const f32,
        weights: *const f32,
        idx_table: *const u64,
        scores: *mut f32,
        queries: i32,
        score_stride: i32,
        n_total: i32,
        chunk_size: i32,
        kv_fp8: i32,
        weight_scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_indexer_scores_list_f32(
        q: *const f32,
        weights: *const f32,
        idx_table: *const u64,
        list: *const u32,
        m: i32,
        first_new: i32,
        n_cand: i32,
        scores: *mut f32,
        chunk_size: i32,
        kv_fp8: i32,
        weight_scale: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_nano_sparse_candidates_to_cells_u32(
        selected: *mut u32,
        list: *const u32,
        m: i32,
        first_new: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_nano_sparse_count_common_u32(
        a: *const u32,
        b: *const u32,
        k: i32,
        count: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    pub fn my_hip_nano_sparse_fill_dense_indices_u32(
        n_allowed: *const i32,
        fixed_n: i32,
        out: *mut u32,
        queries: i32,
        stride: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_attention_f32(
        q: *const f32,
        indices: *const u32,
        n_selected: *const i32,
        fixed_n_selected: i32,
        k_table: *const u64,
        v_table: *const u64,
        out: *mut f32,
        queries: i32,
        n_head: i32,
        index_stride: i32,
        chunk_size: i32,
        kv_fp8: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_prompt_attention_f32(
        q: *const f32,
        indices: *const u32,
        n_selected: *const i32,
        k_table: *const u64,
        v_table: *const u64,
        out: *mut f32,
        queries: i32,
        n_head: i32,
        index_stride: i32,
        chunk_size: i32,
        kv_fp8: i32,
        scale_log2: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_sparse_indexer_scores_prompt_wmma_f32(
        iq: *const f32,
        iw: *const f32,
        idx_table: *const u64,
        scores: *mut f32,
        queries: i32,
        score_stride: i32,
        n_total: i32,
        chunk_size: i32,
        kv_fp8: i32,
        indexer_scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_quantize_q8k_f32(
        x: *const f32,
        out: *mut u8,
        n_blocks: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_relu_sqr_q8k_f32(
        x: *const f32,
        out: *mut u8,
        n_blocks: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_expert_dot_f32(
        q8_blocks: *const u8,
        table: *const u64,
        ids: *const u32,
        out: *mut f32,
        used: i32,
        rows: i32,
        n_blocks: i32,
        weight_type: i32,
        block_bytes: i32,
        down_offset: i32,
        q8_choice_stride_blocks: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_router_f32(
        x: *const f32,
        gate: *const f32,
        bias: *const f32,
        topk_probs: *mut f32,
        topk_ids: *mut u32,
        logits_out: *mut f32,
        probs_out: *mut f32,
        n_embd: i32,
        n_expert: i32,
        used: i32,
        bias_on_logits: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_gather_rows_f32(
        src: *const f32,
        indices: *const u32,
        dst: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_scatter_add_scaled_rows_f32(
        src: *const f32,
        indices: *const u32,
        weights: *const f32,
        dst: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_zero_f32(
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_mtp_mxfp4_expert_dot_f32(
        x: *const f32,
        table: *const u64,
        ids: *const u32,
        out: *mut f32,
        used: i32,
        rows: i32,
        n_blocks: i32,
        relu_sqr: i32,
        x_expert_stride: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_mtp_combine_weights_f32(
        probs: *const f32,
        weights: *mut f32,
        used: i32,
        do_norm: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_mtp_argmax_top2_f32(
        logits: *const f32,
        n: i32,
        out_id: *mut i32,
        out_margin: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_combine_f32(
        down: *const f32,
        weights: *const f32,
        out: *mut f32,
        used: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_expert_dot_grouped_f32(
        q8_blocks: *const u8,
        table: *const u64,
        group_expert_ids: *const u32,
        group_offsets: *const u32,
        group_counts: *const u32,
        item_q8_row: *const u32,
        item_out_slot: *const u32,
        out: *mut f32,
        n_groups: i32,
        rows: i32,
        n_blocks: i32,
        weight_type: i32,
        block_bytes: i32,
        down_offset: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_combine_batch_f32(
        down: *const f32,
        weights: *const f32,
        out: *mut f32,
        tokens: i32,
        used: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_moe_flag_release(
        flag: *mut i32,
        value: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_argmax_batch_f32(
        logits: *const f32,
        out_ids: *mut i32,
        m: i32,
        n_vocab: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_shortlist_f32(
        logits: *const f32,
        best: *const i32,
        out: *mut u32,
        m: i32,
        n_vocab: i32,
        cap: i32,
        window: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_topk16_logits_f32(
        logits: *const f32,
        out_ids: *mut i32,
        out_scores: *mut f32,
        m: i32,
        n_vocab: i32,
        scale: f32,
        softcap: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_topk_logits_f32(
        logits: *const f32,
        out_ids: *mut i32,
        out_scores: *mut f32,
        m: i32,
        n_vocab: i32,
        top_k: i32,
        scale: f32,
        softcap: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_copy_tap_f32(
        src: *const f32,
        taps: *mut f32,
        m: i32,
        dim: i32,
        tap_idx: i32,
        n_taps: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dflash_conv_f32(
        x: *const f32,
        delta: *const f32,
        base: *const f32,
        out: *mut f32,
        rows: i32,
        h: i32,
        side: i32,
        ck: i32,
        cg: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dflash_conv_add_rms_norm_f32(
        res_io: *mut f32,
        branch: *const f32,
        delta: *const f32,
        base: *const f32,
        norm_w: *const f32,
        out_norm: *mut f32,
        rows: i32,
        h: i32,
        side: i32,
        eps: f32,
        norm_start: i32,
        ck: i32,
        cg: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_dflash_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        kv_len: i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_logit_scale_softcap_f32(
        logits: *mut f32,
        n: i32,
        scale: f32,
        softcap: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_post_norm_add_rms_norm_eps_f32(
        x: *mut f32,
        delta: *const f32,
        post_weight: *const f32,
        next_weight: *const f32,
        norm_out: *mut f32,
        n_rows: i32,
        dim: i32,
        post_eps: f32,
        next_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_rope_norm_dev_f32(
        x: *mut f32,
        freq_factors: *const f32,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        n_dims: i32,
        d_pos: *const i32,
        freq_base: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_kv_cache_write_dev_f32(
        k_in: *const f32,
        v_in: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        d_pos: *const i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_glimmer_attention_decode_q8_1_f32(
        q: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        elem_gate: *const f32,
        out_q8_1: *mut u8,
        d_pos: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        freq_base: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_step_dev_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        d_pos: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_shortconv_batch_f32(
        bcx: *const f32,
        conv_weight: *const f32,
        state: *mut f32,
        out: *mut f32,
        m: i32,
        n_embd: i32,
        l_cache: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_set_kv_layout(k_scale: *mut u16, v_scale: *mut u16, fmt: i32, cap: i32);

    pub fn my_hip_kv_cache_write_batch_f32(
        k_in: *const f32,
        v_in: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        pos_start: i32,
        m: i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_batch_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        pos_start: i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_step_gated_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        gate_logits: *const f32,
        out: *mut f32,
        pos: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_step_gated_dev_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        gate_logits: *const f32,
        out: *mut f32,
        d_pos: *const i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_batch_gated_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        gate_logits: *const f32,
        out: *mut f32,
        pos_start: i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_sigmoid_head_gate_batch_f32(
        attn_out: *mut f32,
        gate_logits: *const f32,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_embed_lookup_batch_f16(
        table_f16: *const u16,
        token_ids: *const i32,
        out_f32: *mut f32,
        m: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_copy_f32(
        src: *const f32,
        dst: *mut f32,
        src_offset: i32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_repack_tile16(
        src: *const u8,
        dst: *mut u8,
        quant_type: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_repack_il(
        src: *const u8,
        dst: *mut u8,
        quant_type: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_unpack_il_tile16(
        src_il: *const u8,
        dst_t16: *mut u16,
        quant_type: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_wmma16_f16(
        x_f16: *const u16,
        w_t16: *const u8,
        y: *mut f32,
        splitk_scratch: *mut f32,
        quant_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dequantize_tile16_row_f16(
        w_t16: *const u8,
        dst_f16: *mut u16,
        quant_type: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dequantize_tile16_row_i8_blk256(
        w_t16: *const u8,
        dst_i8: *mut i8,
        dst_scales: *mut f32,
        quant_type: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_quantize_f32_to_i8_blk256_sum16(
        src: *const f32,
        dst_i8: *mut i8,
        dst_scales: *mut f32,
        dst_sum16: *mut f32,
        n_elems: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_wmma16_i8(
        x_i8: *const i8,
        x_scales: *const f32,
        x_sum16: *const f32,
        w_t16: *const u8,
        y: *mut f32,
        splitk_scratch: *mut f32,
        quant_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_wmma16_i8_il(
        x_i8: *const i8,
        x_scales: *const f32,
        x_sum16: *const f32,
        w_il: *const u8,
        y: *mut f32,
        splitk_scratch: *mut f32,
        quant_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_matmul_quant_wmma16_f16_il(
        x_f16: *const u16,
        w_il: *const u8,
        y: *mut f32,
        splitk_scratch: *mut f32,
        quant_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_rope_neox_dev_f32(
        x: *mut f32,
        freq_factors: *const f32,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        n_dims: i32,
        d_pos: *const i32,
        freq_base: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_kv_cache_write_batch_dev_f32(
        k_in: *const f32,
        v_in: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        d_pos: *const i32,
        m: i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_batch_dev_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        d_pos: *const i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_dflash_dev_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        d_pos: *const i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_dflash_ring_write_f32(
        k_in: *const f32,
        v_in: *const f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        pos_start: i32,
        d_pos: *const i32,
        m: i32,
        kv_dim: i32,
        ring_mask: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_dflash_causal_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        block_pos: i32,
        d_pos: *const i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        window: i32,
        ring_mask: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_rope_norm_tree_dev_f32(
        x: *mut f32,
        freq_factors: *const f32,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        n_dims: i32,
        d_pos: *const i32,
        d_depths: *const i32,
        freq_base: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_attention_tree_dev_f32(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out: *mut f32,
        d_pos: *const i32,
        d_depths: *const i32,
        d_tree_mask: *const i32,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        swa_window: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_compact_kv_rows_f32(
        caches: *const *mut f32,
        n_caches: i32,
        pos_start: i32,
        host_src_idx: *const i32,
        n_keep: i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_compact_kv_layout(
        caches: *const SwikKvRows,
        n_caches: i32,
        pos_start: i32,
        host_src_idx: *const i32,
        n_keep: i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_compact_rows_f32(
        buf: *mut f32,
        host_src_idx: *const i32,
        n_keep: i32,
        row_len: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_quant_gemv_f32(
        x_q8_1: *const u8,
        w: *const u8,
        y: *mut f32,
        ggml_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_quant_gemv_multi_f32(
        x_q8_1: *const *const u8,
        w: *const *const u8,
        y: *const *mut f32,
        ggml_type: *const i32,
        n: *const i32,
        k: *const i32,
        count: i32,
        m: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_step_f32(
        streams: *const f32,
        out: *mut f32,
        mix: *const f32,
        write_w: *const f32,
        update_a: *const f32,
        update_b: *const f32,
        read0_w: *const f32,
        read0_norm: *const f32,
        read0_q8: *mut u8,
        read0_f32: *mut f32,
        read1_w: *const f32,
        read1_norm: *const f32,
        read1_q8: *mut u8,
        read1_f32: *mut f32,
        m: i32,
        n_streams: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_gdp_core_f32(
        q_raw: *const f32,
        k_raw: *const f32,
        v_raw: *const f32,
        gate: *const f32,
        beta_lin: *const f32,
        alpha_lin: *const f32,
        conv_w: *const f32,
        conv_in: *const f32,
        conv_out: *mut f32,
        a: *const f32,
        dt_b: *const f32,
        ssm_norm: *const f32,
        state_in: *const f32,
        state_out: *mut f32,
        out_q8: *mut u8,
        t: i32,
        h: i32,
        l2_eps: f32,
        decay_min: f32,
        scale: f32,
        rms_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_router_f32(
        x: *const f32,
        gate: *const c_void,
        gate_bf16: i32,
        bias: *const f32,
        scratch_sel: *mut f32,
        scratch_prob: *mut f32,
        scratch_done: *mut u32,
        topk_probs: *mut f32,
        topk_ids: *mut u32,
        host_probs: *mut f32,
        host_ids: *mut u32,
        host_flag: *mut u32,
        flag_value: u32,
        picked: *mut u32,
        pass: u32,
        tokens: i32,
        n_embd: i32,
        n_expert: i32,
        used: i32,
        bias_on_logits: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_expert_f32(
        q8_blocks: *const u8,
        table: *const u64,
        ids: *const u32,
        out: *mut f32,
        used: i32,
        rows: i32,
        n_blocks: i32,
        weight_type: i32,
        down_offset: i32,
        q8_stride_blocks: i32,
        choice_mask: u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_expert_grouped_f32(
        q8_blocks: *const u8,
        table: *const u64,
        group_expert_ids: *const u32,
        group_offsets: *const u32,
        group_counts: *const u32,
        item_q8_row: *const u32,
        item_out_slot: *const u32,
        out: *mut f32,
        n_groups: i32,
        rows: i32,
        n_blocks: i32,
        weight_type: i32,
        block_bytes: i32,
        down_offset: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_quant_gemv_act_q8_1(
        x_q8_1: *const u8,
        w: *const u8,
        out_q8_1: *mut u8,
        ggml_type: i32,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_expert_batch(
        q8_blocks: *const u8,
        out: *mut c_void,
        group_base: *const u64,
        group_counts: *const u32,
        item_row: *const u32,
        item_slot: *const u32,
        n_groups: i32,
        rows: i32,
        n_blocks: i32,
        weight_type: i32,
        block_bytes: i32,
        down_offset: i32,
        up_act: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_expert_plan(
        ids: *const u32,
        probs: *const f32,
        table: *const u64,
        weights: *mut f32,
        plan: *mut c_void,
        scratch: u64,
        scratch_stride: u64,
        scratch_slots: i32,
        down_offset: u32,
        host_down_offset: u32,
        tokens: i32,
        used: i32,
        norm: i32,
        scale: f32,
        spec: *const NanoSpecMiss,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_expert_fetch(
        plan: *const c_void,
        bytes: u32,
        offset: u32,
        host_offset: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_pass_fetch(
        board: *mut c_void,
        late: *mut u32,
        ids: *const u32,
        scratch_stride: u64,
        items: i32,
        pass: u32,
        n_layers: i32,
        tables: *const *const u64,
        shapes: *const u32,
        scratch_bases: *const u64,
        scratch_slots: *const i32,
        probs: *const f32,
        used: i32,
        spec_mode: i32,
        min_weight: f32,
        pre_region: u64,
        pre_layers: u64,
        pre_slots: i32,
        pre_k: i32,
        stats_on: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_router_predict(
        x: *const f32,
        gate: *const c_void,
        gate_bf16: i32,
        bias: *const f32,
        offset: *const f32,
        scratch_sel: *mut f32,
        scratch_prob: *mut f32,
        scratch_done: *mut u32,
        topk_probs: *mut f32,
        topk_ids: *mut u32,
        picked: *mut u32,
        pass: u32,
        n_expert: i32,
        used: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_fetch_probe(board: *mut c_void, seen: *mut u32, stream: *mut c_void) -> i32;

    pub fn my_hip_nano_expert_planned(
        q8_blocks: *const u8,
        out: *mut c_void,
        plan: *const c_void,
        max_groups: i32,
        rows: i32,
        n_blocks: i32,
        weight_type: i32,
        block_bytes: i32,
        up_act: i32,
        copied: *const u32,
        lost: *mut u32,
        late: *mut u32,
        want: u32,
        host_offset: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_publish_f32(
        src: *const f32,
        host_dst: *mut f32,
        n: i32,
        host_flag: *mut u32,
        flag_value: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_act_f32(
        x_shared: *const f32,
        out_q81: *mut u8,
        n_shared: i32,
        x_routed: *const f32,
        out_q8k: *mut u8,
        q8k_blocks: i32,
        relu_routed: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn my_hip_nano_combine_norm_f32(
        down: *const f32,
        cpu_down: *const f32,
        weights: *const f32,
        host_weights: *const f32,
        norm: *const f32,
        out_q8: *mut u8,
        tokens: i32,
        used: i32,
        d: i32,
        eps: f32,
        gpu_mask: u64,
        cpu_flag: *const i32,
        expected_flag: i32,
        max_spins: i32,
        status: *mut i32,
        stream: *mut c_void,
    ) -> i32;
}
