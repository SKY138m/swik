//! Routed experts that the GPU groups and fetches itself, without the host.

use super::{DeviceBuf, ExpertMatrix, GpuStream, NANO_MOE_Q8K_BLOCK_BYTES, check_hip, ffi};
use std::ffi::c_void;

/// `struct ExpertPlan` of `hip/nano_expert_plan.h`.
const PLAN_BYTES: usize = 8192;
/// Most picks of one plan.
pub const PLAN_ITEMS: usize = 320;
/// Most scratch slots of one plan.
pub const PLAN_COPIES: usize = 64;

/// Where the experts of a layer are.
#[derive(Clone, Copy)]
pub struct ExpertHomes {
    /// GPU address of a table with the address of every expert; bit 0 marks
    /// host memory.
    pub table: *const u64,
    pub up_bytes: usize,
    pub down_bytes: usize,
    /// Start of the down matrix in a VRAM slot and in host memory.
    pub down_offset: usize,
    pub host_down_offset: usize,
}

/// VRAM slots for the missed experts of one layer at a time.
#[derive(Clone, Copy)]
pub struct ScratchSlots {
    pub base: u64,
    pub stride: usize,
    pub count: usize,
}

/// The picks of one layer, grouped by expert, in VRAM.
pub struct ExpertPlan {
    buf: DeviceBuf<u8>,
    /// Combine weights `[tokens][used]`.
    pub weights: DeviceBuf<f32>,
    items: usize,
    homes: ExpertHomes,
}

fn small(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{name} overflow"))
}

impl ExpertPlan {
    /// Group `tokens * used` picks.  `norm` and `scale` turn the router's
    /// probabilities into combine weights.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        ids: &DeviceBuf<u32>,
        probs: &DeviceBuf<f32>,
        homes: ExpertHomes,
        scratch: ScratchSlots,
        tokens: usize,
        used: usize,
        norm: bool,
        scale: f32,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let items = tokens * used;
        if items == 0 || items > PLAN_ITEMS || ids.len() < items || probs.len() < items {
            return Err(format!("expert plan: {tokens} tokens with {used} experts"));
        }
        let mut buf = DeviceBuf::<u8>::alloc(PLAN_BYTES)?;
        let mut weights = DeviceBuf::<f32>::alloc(items)?;
        check_hip(
            unsafe {
                ffi::my_hip_nano_expert_plan(
                    ids.as_ptr(),
                    probs.as_ptr(),
                    homes.table,
                    weights.as_mut_ptr(),
                    buf.device_ptr_mut(),
                    scratch.base,
                    scratch.stride as u64,
                    small(scratch.count.min(PLAN_COPIES), "scratch slots")?,
                    small(homes.down_offset, "down offset")? as u32,
                    small(homes.host_down_offset, "down offset")? as u32,
                    small(tokens, "tokens")?,
                    small(used, "used")?,
                    norm as i32,
                    scale,
                    stream.as_ptr(),
                )
            },
            "nano_expert_plan",
        )?;
        Ok(Self { buf, weights, items, homes })
    }

    /// Copy one matrix of the missed experts from host memory into the scratch
    /// slots: the down matrices or the up matrices.
    pub fn fetch(&self, down: bool, stream: &GpuStream) -> Result<(), String> {
        let h = &self.homes;
        let (bytes, offset, host_offset) = if down {
            (h.down_bytes, h.down_offset, h.host_down_offset)
        } else {
            (h.up_bytes, 0, 0)
        };
        check_hip(
            unsafe {
                ffi::my_hip_nano_expert_fetch(
                    self.buf.device_ptr(),
                    small(bytes, "expert bytes")? as u32,
                    small(offset, "down offset")? as u32,
                    small(host_offset, "down offset")? as u32,
                    stream.as_ptr(),
                )
            },
            "nano_expert_fetch",
        )
    }

    /// Up projection, activation and Q8_K of every pick.
    pub fn up_act(
        &self,
        q8: &DeviceBuf<u8>,
        w: ExpertMatrix,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<u8>, String> {
        let mut act = DeviceBuf::alloc(self.items * w.rows / 256 * NANO_MOE_Q8K_BLOCK_BYTES)?;
        self.compute(q8, act.device_ptr_mut(), w, true, stream)?;
        Ok(act)
    }

    /// Down projection of the result of [`Self::up_act`]; pick `i` fills row
    /// `i` of `out`.
    pub fn down(
        &self,
        act: &DeviceBuf<u8>,
        out: &mut DeviceBuf<f32>,
        w: ExpertMatrix,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let need = self.items * w.cols / 256 * NANO_MOE_Q8K_BLOCK_BYTES;
        if out.len() < self.items * w.rows || act.len() < need {
            return Err(format!("expert plan: {} picks do not fit the output", self.items));
        }
        self.compute(act, out.device_ptr_mut(), w, false, stream)
    }

    fn compute(
        &self,
        q8: &DeviceBuf<u8>,
        out: *mut c_void,
        w: ExpertMatrix,
        up_act: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        check_hip(
            unsafe {
                ffi::my_hip_nano_expert_planned(
                    q8.as_ptr(),
                    out,
                    self.buf.device_ptr(),
                    small(self.items, "items")?,
                    small(w.rows, "rows")?,
                    small(w.cols / 256, "blocks")?,
                    small(w.ggml_type as usize, "type")?,
                    small(w.block_bytes, "block bytes")?,
                    up_act as i32,
                    stream.as_ptr(),
                )
            },
            "nano_expert_planned",
        )
    }
}
