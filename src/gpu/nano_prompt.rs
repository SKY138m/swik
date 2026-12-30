//! Nano prompt kernels (`hip/nano_prompt.hip`, `hip/matmul.hip`): the dense
//! WMMA product with its input cut into cache-sized slices, and the routed
//! experts of a chunk, several experts per launch.

use super::{DeviceBuf, GpuEvent, GpuStream, HostPinnedBuf, check_hip, ffi, stream_ptr};
use std::ffi::c_void;

unsafe extern "C" {
    fn my_hip_nano_prompt_decode_i8(
        experts: *const u64,
        offset: i64,
        ggml_type: i32,
        dst: *mut i8,
        dst_scales: *mut f32,
        n_experts: i32,
        blocks_per_expert: i32,
        stream: *mut c_void,
    ) -> i32;
    fn my_hip_nano_prompt_quant_i8(
        src: *const f32,
        dst: *mut i8,
        dst_scales: *mut f32,
        n_blocks: i32,
        stream: *mut c_void,
    ) -> i32;
    fn my_hip_nano_prompt_expert_gemm_i8(
        up: i32,
        x: *const i8,
        x_scales: *const f32,
        x_rows: *const u32,
        w: *const i8,
        w_scales: *const f32,
        tiles: *const u32,
        n_tiles: i32,
        y: *mut c_void,
        y_scales: *mut f32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    fn my_hip_nano_prompt_combine(
        down: *const f32,
        weights: *const f32,
        tokens: *const u32,
        starts: *const u32,
        order: *const u32,
        out: *mut f32,
        n_tokens: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;
}

fn dim(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{name} overflow"))
}

/// `y[m, n] = x[m, k] * w[n, k]^T` for a prompt chunk, with the same bits as
/// [`super::matmul_wmma`].
///
/// X goes to fp16 one slice at a time, and a slice is multiplied with all of W
/// before the next one. A slice fits the last-level cache, so X is read from
/// VRAM once instead of once per 128 output columns.
pub fn matmul_prompt_f32(
    x: &DeviceBuf<f32>,
    w_f16: &DeviceBuf<u16>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    const SLICE_BYTES: usize = 16 << 20;
    if m == 0 || n == 0 || k == 0 {
        return Err("matmul_prompt_f32 dims must be > 0".into());
    }
    if x.len() < m * k || w_f16.len() < n * k || y.len() < m * n {
        return Err(format!(
            "matmul_prompt_f32 buffer too small: x={}, w={}, y={}, need m={m}, n={n}, k={k}",
            x.len(),
            w_f16.len(),
            y.len()
        ));
    }
    if k % 64 != 0 {
        return super::matmul_wmma(x, w_f16, y, m, n, k, Some(stream));
    }
    // Whole 256-row tiles, so that only the last slice has a partial tile.
    let slice = ((SLICE_BYTES / (2 * k)) & !255).max(256);
    let Ok(mut x_f16) = DeviceBuf::<u16>::alloc(slice.min(m) * k) else {
        return super::matmul_wmma(x, w_f16, y, m, n, k, Some(stream));
    };
    let mut first = 0;
    while first < m {
        let rows = slice.min(m - first);
        // SAFETY: rows first..first + rows are inside x and y (checked above).
        check_hip(
            unsafe {
                ffi::my_hip_f32_to_f16(
                    x.as_ptr().add(first * k),
                    x_f16.as_mut_ptr(),
                    (rows * k) as i64,
                    stream_ptr(Some(stream)),
                )
            },
            "matmul_prompt_f32: f32_to_f16",
        )?;
        check_hip(
            unsafe {
                ffi::my_hip_matmul_wmma_f16_f32(
                    x_f16.as_ptr(),
                    w_f16.as_ptr(),
                    y.as_mut_ptr().add(first * n),
                    dim(rows, "m")?,
                    dim(n, "n")?,
                    dim(k, "k")?,
                    stream_ptr(Some(stream)),
                )
            },
            "matmul_prompt_f32",
        )?;
        first += rows;
    }
    Ok(())
}

/// Shape of the routed experts of one layer.
#[derive(Clone, Copy, Debug)]
pub struct ExpertShape {
    /// Latent size (input and output of an expert).
    pub d: usize,
    /// Hidden size.
    pub f: usize,
    pub up_type: u32,
    pub down_type: u32,
    /// Byte offset of the down weights inside an expert.
    pub down_offset: usize,
}

/// One expert with the tokens that picked it: (token, combine weight).
#[derive(Clone, Copy)]
pub struct ExpertRows<'a> {
    pub address: u64,
    pub rows: &'a [(u32, f32)],
}

/// Pinned host copies of the batch lists.  Pinned memory takes milliseconds to
/// allocate and free, more than the experts of a short prompt, so the model
/// keeps one of these for all layers and chunks.
#[derive(Default)]
pub struct PromptLists {
    /// Buffer, event after its upload, and whether that event is pending.
    copies: Vec<(HostPinnedBuf, GpuEvent, bool)>,
    turn: usize,
}

impl PromptLists {
    /// The oldest copy, once the GPU has read it.
    fn next(&mut self) -> Result<&mut (HostPinnedBuf, GpuEvent, bool), String> {
        if self.copies.is_empty() {
            let bytes = list_words(MAX_EXPERTS, MAX_ITEMS) * 4;
            self.copies = (0..HOST_COPIES)
                .map(|_| Ok((HostPinnedBuf::alloc(bytes, false)?, GpuEvent::new()?, false)))
                .collect::<Result<Vec<_>, String>>()?;
        }
        self.turn = (self.turn + 1) % self.copies.len();
        let copy = &mut self.copies[self.turn];
        if std::mem::take(&mut copy.2) {
            copy.1.synchronize()?;
        }
        Ok(copy)
    }
}

impl Drop for PromptLists {
    fn drop(&mut self) {
        // The GPU may still be reading them.
        for (_, event, pending) in &self.copies {
            if *pending {
                let _ = event.synchronize();
            }
        }
    }
}

/// Runs the routed experts of a prompt chunk in batches of several experts.
///
/// A batch takes five launches: decode the up weights, up product with
/// activation, decode the down weights, down product, and the sum into the
/// token rows. The result has the same bits as running the experts one by one.
pub struct ExpertPrompt<'a> {
    shape: ExpertShape,
    tokens: usize,
    max_experts: usize,
    max_items: usize,
    x_i8: DeviceBuf<i8>,
    x_scales: DeviceBuf<f32>,
    /// Up weights, then down weights, of the current batch.
    w_i8: DeviceBuf<i8>,
    w_scales: DeviceBuf<f32>,
    act_i8: DeviceBuf<i8>,
    act_scales: DeviceBuf<f32>,
    down: DeviceBuf<f32>,
    /// Addresses, tiles and item lists of the current batch. Stream order
    /// protects the device copy; each host copy waits for its own event.
    lists: DeviceBuf<u32>,
    host_lists: &'a mut PromptLists,
    /// Per token: its slot in the batch's token list, valid if `seen` matches.
    slot: Vec<u32>,
    seen: Vec<u32>,
    round: u32,
}

const MAX_EXPERTS: usize = 8;
const MAX_ITEMS: usize = 4096;
const TILE_ITEMS: usize = 64;
const HOST_COPIES: usize = 3;

fn list_words(experts: usize, items: usize) -> usize {
    // Two per address, four per tile, five lists of at most `items` + 1.
    2 * experts + 4 * (items / TILE_ITEMS + experts) + 5 * items + 1
}

impl<'a> ExpertPrompt<'a> {
    /// Allocate the buffers and convert the latent rows, shared by all experts,
    /// to int8. `items` is the number of (expert, token) pairs of the chunk.
    pub fn new(
        latent: &DeviceBuf<f32>,
        tokens: usize,
        items: usize,
        shape: ExpertShape,
        host_lists: &'a mut PromptLists,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let ExpertShape { d, f, .. } = shape;
        if tokens == 0 || items == 0 || d == 0 || f == 0 || d % 256 != 0 || f % 256 != 0 {
            return Err(format!("ExpertPrompt: bad shape {f}x{d}, {tokens} tokens"));
        }
        let elems = tokens.checked_mul(d).ok_or("ExpertPrompt: size overflow")?;
        if latent.len() < elems {
            return Err("ExpertPrompt: latent buffer too small".into());
        }
        // The kernels address int8 rows with 32-bit offsets.
        if elems > u32::MAX as usize || MAX_ITEMS * f.max(d) > u32::MAX as usize {
            return Err("ExpertPrompt: chunk too large".into());
        }
        let mut x_i8 = DeviceBuf::<i8>::alloc(elems)?;
        let mut x_scales = DeviceBuf::<f32>::alloc(elems / 256)?;
        check_hip(
            unsafe {
                my_hip_nano_prompt_quant_i8(
                    latent.as_ptr(),
                    x_i8.as_mut_ptr(),
                    x_scales.as_mut_ptr(),
                    dim(elems / 256, "latent blocks")?,
                    stream_ptr(Some(stream)),
                )
            },
            "nano_prompt_quant_i8",
        )?;

        let mut max_items = MAX_ITEMS.min(items);
        let mut max_experts = MAX_EXPERTS;
        let (w_i8, w_scales, act_i8, act_scales, down) = loop {
            let work = (|| {
                Ok::<_, String>((
                    DeviceBuf::<i8>::alloc(max_experts * f * d)?,
                    DeviceBuf::<f32>::alloc(max_experts * f * d / 256)?,
                    DeviceBuf::<i8>::alloc(max_items * f)?,
                    DeviceBuf::<f32>::alloc(max_items * f / 256)?,
                    DeviceBuf::<f32>::alloc(max_items * d)?,
                ))
            })();
            match work {
                Ok(buffers) => break buffers,
                Err(e) if max_experts == 1 && max_items <= TILE_ITEMS => return Err(e),
                Err(_) => {
                    max_experts = (max_experts / 2).max(1);
                    max_items = (max_items / 2).max(TILE_ITEMS.min(items));
                }
            }
        };
        let words = list_words(max_experts, max_items);
        Ok(Self {
            shape,
            tokens,
            max_experts,
            max_items,
            x_i8,
            x_scales,
            w_i8,
            w_scales,
            act_i8,
            act_scales,
            down,
            lists: DeviceBuf::alloc(words)?,
            host_lists,
            slot: vec![0; tokens],
            seen: vec![0; tokens],
            round: 0,
        })
    }

    /// Add the results of `experts`, in the given order, to `out` [tokens, d].
    pub fn run(
        &mut self,
        experts: &[ExpertRows<'_>],
        out: &mut DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if out.len() < self.tokens * self.shape.d {
            return Err("ExpertPrompt: output buffer too small".into());
        }
        let mut batch: Vec<ExpertRows<'_>> = Vec::with_capacity(self.max_experts);
        let mut items = 0;
        for e in experts {
            if e.address == 0 {
                return Err("ExpertPrompt: expert without a VRAM slot".into());
            }
            for rows in e.rows.chunks(self.max_items) {
                if batch.len() == self.max_experts || items + rows.len() > self.max_items {
                    self.run_batch(&batch, items, out, stream)?;
                    batch.clear();
                    items = 0;
                }
                batch.push(ExpertRows { address: e.address, rows });
                items += rows.len();
            }
        }
        self.run_batch(&batch, items, out, stream)
    }

    fn run_batch(
        &mut self,
        batch: &[ExpertRows<'_>],
        items: usize,
        out: &mut DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if items == 0 {
            return Ok(());
        }
        let ExpertShape { d, f, up_type, down_type, down_offset } = self.shape;

        let (host, event, pending) = self.host_lists.next()?;
        let n_tiles: usize = batch.iter().map(|e| e.rows.len().div_ceil(TILE_ITEMS)).sum();
        let tiles_at = 2 * batch.len();
        let rows_at = tiles_at + 4 * n_tiles;
        let weights_at = rows_at + items;
        let order_at = weights_at + items;
        let tokens_at = order_at + items;

        // SAFETY: the buffer holds `list_words` u32 values and is 4-aligned.
        let list = unsafe {
            std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u32, host.len() / 4)
        };
        self.round = self.round.wrapping_add(1);
        if self.round == 0 {
            self.seen.fill(0);
            self.round = 1;
        }
        let (mut item, mut tile, mut n_tokens) = (0usize, tiles_at, 0usize);
        // Items per token, counted at order_at for the moment.
        for (i, e) in batch.iter().enumerate() {
            list[2 * i] = e.address as u32;
            list[2 * i + 1] = (e.address >> 32) as u32;
            for part in e.rows.chunks(TILE_ITEMS) {
                list[tile..tile + 4].copy_from_slice(&[i as u32, item as u32, part.len() as u32, 0]);
                tile += 4;
                for &(token, weight) in part {
                    let t = token as usize;
                    if t >= self.tokens {
                        return Err(format!("ExpertPrompt: token {t} out of range"));
                    }
                    list[rows_at + item] = token;
                    list[weights_at + item] = weight.to_bits();
                    if self.seen[t] != self.round {
                        self.seen[t] = self.round;
                        self.slot[t] = n_tokens as u32;
                        list[order_at + n_tokens] = 0;
                        list[tokens_at + n_tokens] = token;
                        n_tokens += 1;
                    }
                    list[order_at + self.slot[t] as usize] += 1;
                    item += 1;
                }
            }
        }
        // starts[t + 1] first holds the write position of token t. After the
        // items are placed in order, it holds the end of token t.
        let starts_at = tokens_at + n_tokens;
        let mut sum = 0;
        list[starts_at] = 0;
        for t in 0..n_tokens {
            list[starts_at + 1 + t] = sum;
            sum += list[order_at + t];
        }
        for i in 0..items {
            let s = starts_at + 1 + self.slot[list[rows_at + i] as usize] as usize;
            list[order_at + list[s] as usize] = i as u32;
            list[s] += 1;
        }
        let words = starts_at + n_tokens + 1;

        super::memcpy_h2d_async(
            self.lists.as_mut_ptr() as *mut c_void,
            host.as_ptr() as *const c_void,
            words * 4,
            Some(stream),
        )?;
        event.record(Some(stream))?;
        *pending = true;

        let s = stream_ptr(Some(stream));
        let lists = self.lists.as_ptr();
        let n_tiles = dim(n_tiles, "tiles")?;
        let (f32_, d32) = (dim(f, "f")?, dim(d, "d")?);
        // SAFETY: every list lies inside `lists`, and the work buffers hold
        // `max_experts` experts and `max_items` items.
        unsafe {
            self.decode(batch, 0, up_type, stream)?;
            check_hip(
                my_hip_nano_prompt_expert_gemm_i8(
                    1,
                    self.x_i8.as_ptr(),
                    self.x_scales.as_ptr(),
                    lists.add(rows_at),
                    self.w_i8.as_ptr(),
                    self.w_scales.as_ptr(),
                    lists.add(tiles_at),
                    n_tiles,
                    self.act_i8.as_mut_ptr() as *mut c_void,
                    self.act_scales.as_mut_ptr(),
                    f32_,
                    d32,
                    s,
                ),
                "nano_prompt_expert_gemm_i8 up",
            )?;
            self.decode(batch, down_offset, down_type, stream)?;
            check_hip(
                my_hip_nano_prompt_expert_gemm_i8(
                    0,
                    self.act_i8.as_ptr(),
                    self.act_scales.as_ptr(),
                    std::ptr::null(),
                    self.w_i8.as_ptr(),
                    self.w_scales.as_ptr(),
                    lists.add(tiles_at),
                    n_tiles,
                    self.down.as_mut_ptr() as *mut c_void,
                    std::ptr::null_mut(),
                    d32,
                    f32_,
                    s,
                ),
                "nano_prompt_expert_gemm_i8 down",
            )?;
            check_hip(
                my_hip_nano_prompt_combine(
                    self.down.as_ptr(),
                    lists.add(weights_at) as *const f32,
                    lists.add(tokens_at),
                    lists.add(starts_at),
                    lists.add(order_at),
                    out.as_mut_ptr(),
                    dim(n_tokens, "tokens")?,
                    d32,
                    s,
                ),
                "nano_prompt_combine",
            )
        }
    }

    /// Weights of one matrix of every expert in the batch, as int8.
    fn decode(
        &mut self,
        batch: &[ExpertRows<'_>],
        offset: usize,
        ggml_type: u32,
        stream: &GpuStream,
    ) -> Result<(), String> {
        // IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M: see nano_prompt.hip.
        const BATCHED: [u32; 6] = [16, 17, 18, 21, 22, 29];
        let elems = self.shape.f * self.shape.d;
        let s = stream_ptr(Some(stream));
        if BATCHED.contains(&ggml_type) {
            // SAFETY: the list starts with the address of every expert.
            return check_hip(
                unsafe {
                    my_hip_nano_prompt_decode_i8(
                        self.lists.as_ptr() as *const u64,
                        offset as i64,
                        ggml_type as i32,
                        self.w_i8.as_mut_ptr(),
                        self.w_scales.as_mut_ptr(),
                        dim(batch.len(), "experts")?,
                        dim(elems / 256, "expert blocks")?,
                        s,
                    )
                },
                "nano_prompt_decode_i8",
            );
        }
        for (i, e) in batch.iter().enumerate() {
            // SAFETY: the work buffers hold `max_experts` experts.
            check_hip(
                unsafe {
                    ffi::my_hip_dequantize_row_i8_blk256(
                        (e.address as usize + offset) as *const u8,
                        self.w_i8.as_mut_ptr().add(i * elems),
                        self.w_scales.as_mut_ptr().add(i * elems / 256),
                        ggml_type as i32,
                        elems as i64,
                        s,
                    )
                },
                "dequantize_row_i8_blk256",
            )?;
        }
        Ok(())
    }
}
