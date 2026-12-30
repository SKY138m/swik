//! The kernels that `quant_gemv.hip`, `nano_expert.hip` and `nano_ffn.hip`
//! replaced.  Only `nano_kernel_check` calls them, to compare both on a GPU.
//! Arguments are not checked beyond what the kernels check themselves.

use super::{DeviceBuf, GpuStream, check_hip, ffi, stream_ptr};

#[allow(clippy::too_many_arguments)]
pub fn quant_gemv(
    x_q8: &DeviceBuf<u8>,
    w: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    exec_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_q8_1_batch_consistent_f32(
                x_q8.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                exec_type as i32,
                m as i32,
                n as i32,
                k as i32,
                stream_ptr(Some(stream)),
            )
        },
        "reference quant_gemv",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn expert_dot(
    q8_blocks: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    ids: &DeviceBuf<u32>,
    out: &mut DeviceBuf<f32>,
    used: usize,
    rows: usize,
    n_blocks: usize,
    weight_type: u32,
    block_bytes: usize,
    q8_choice_stride_blocks: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_expert_dot_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                ids.as_ptr(),
                out.as_mut_ptr(),
                used as i32,
                rows as i32,
                n_blocks as i32,
                weight_type as i32,
                block_bytes as i32,
                0,
                q8_choice_stride_blocks as i32,
                stream_ptr(Some(stream)),
            )
        },
        "reference expert_dot",
    )
}

/// `groups` holds expert ids, offsets and counts, `items` rows and slots.
#[allow(clippy::too_many_arguments)]
pub fn expert_dot_grouped(
    q8_blocks: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    groups: [&DeviceBuf<u32>; 3],
    items: [&DeviceBuf<u32>; 2],
    out: &mut DeviceBuf<f32>,
    rows: usize,
    n_blocks: usize,
    weight_type: u32,
    block_bytes: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_expert_dot_grouped_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                groups[0].as_ptr(),
                groups[1].as_ptr(),
                groups[2].as_ptr(),
                items[0].as_ptr(),
                items[1].as_ptr(),
                out.as_mut_ptr(),
                groups[0].len() as i32,
                rows as i32,
                n_blocks as i32,
                weight_type as i32,
                block_bytes as i32,
                0,
                stream_ptr(Some(stream)),
            )
        },
        "reference expert_dot_grouped",
    )
}

/// Q8_K of `x`, after relu-square when `relu_sqr` is set.
pub fn q8k(
    x: &DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    n_blocks: usize,
    relu_sqr: bool,
    stream: &GpuStream,
) -> Result<(), String> {
    let f = if relu_sqr {
        ffi::my_hip_nano_moe_relu_sqr_q8k_f32
    } else {
        ffi::my_hip_nano_moe_quantize_q8k_f32
    };
    check_hip(
        unsafe { f(x.as_ptr(), out.as_mut_ptr(), n_blocks as i32, stream_ptr(Some(stream))) },
        "reference q8k",
    )
}
