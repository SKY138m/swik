//! Routed experts that the GPU groups and fetches itself, without the host.

use super::{
    DeviceBuf, ExpertMatrix, GpuStream, HostPinnedBuf, NANO_MOE_Q8K_BLOCK_BYTES, check_hip, ffi,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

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

/// `struct FetchBoard` of `hip/nano_expert_plan.h`.
const BOARD_BYTES: usize = 1024;
const BOARD_LAYERS: usize = 64;
const FETCH_GROUPS: u32 = 16;
/// Passes between two syncs of the copy stream.  ROCm 7.2 hung after 120
/// launches with 2 KB of arguments on a stream that nobody synchronized.
const FETCH_SYNC: u32 = 16;
/// Most picks per layer that [`PassFetch`] handles.
const FETCH_ITEMS: usize = 256;

/// Copies the missed experts of a whole pass with one launch on its own stream.
/// The copies of a layer start with the router's picks, and the other kernels of
/// the layer run beside them.
pub struct PassFetch {
    stream: GpuStream,
    board: DeviceBuf<u8>,
    late: HostPinnedBuf,
    pass: u32,
}

/// How the kernels of one layer talk to [`PassFetch`].
#[derive(Clone, Copy)]
pub struct FetchMarks {
    /// The router raises this word to `pass`.
    pub picked: *mut u32,
    pub pass: u32,
    /// Counts for the up and the down matrices.
    copied: [*const u32; 2],
    late: *mut u32,
}

impl PassFetch {
    /// None where launches of two streams do not run at the same time.
    pub fn new(stream: &GpuStream) -> Result<Option<Self>, String> {
        let mut late = HostPinnedBuf::alloc(64, true)?;
        late.as_mut_slice().fill(0);
        let Ok(seen) = late.device_ptr() else {
            return Ok(None);
        };
        let Some(apart) = GpuStream::apart() else {
            return Ok(None);
        };
        let mut new = Self {
            stream: apart,
            board: DeviceBuf::alloc(BOARD_BYTES)?,
            late,
            pass: 0,
        };
        new.board.copy_from_host(&[0u8; BOARD_BYTES], None)?;
        let board = new.board.device_ptr_mut();
        for (seen, stream) in [(seen as *mut u32, &new.stream), (ptr::null_mut(), stream)] {
            check_hip(
                unsafe { ffi::my_hip_nano_fetch_probe(board, seen, stream.as_ptr()) },
                "nano_fetch_probe",
            )?;
        }
        stream.sync()?;
        new.stream.sync()?;
        let together = new.take_late();
        new.board.copy_from_host(&[0u8; BOARD_BYTES], None)?;
        Ok(together.then_some(new))
    }

    fn take_late(&self) -> bool {
        let late = unsafe { AtomicU32::from_ptr(self.late.as_ptr() as *mut u32) };
        late.swap(0, Ordering::AcqRel) != 0
    }

    /// Launch the copies of the next pass, before the pass itself.  `ids` is
    /// where the router leaves the picks of the layer that runs.  False if the
    /// pass does not fit.
    pub fn launch(
        &mut self,
        ids: &DeviceBuf<u32>,
        items: usize,
        homes: &[Option<ExpertHomes>],
        scratch: ScratchSlots,
    ) -> Result<bool, String> {
        if items > FETCH_ITEMS || homes.len() > BOARD_LAYERS || scratch.count == 0 {
            return Ok(false);
        }
        self.pass += 1;
        let tables: Vec<*const u64> = homes.iter().map(|h| h.map_or(ptr::null(), |h| h.table)).collect();
        let mut shapes = vec![0u32; 4 * homes.len()];
        for (shape, h) in shapes.chunks_mut(4).zip(homes) {
            let Some(h) = h else { continue };
            for (to, from) in shape.iter_mut().zip([h.up_bytes, h.down_bytes, h.down_offset, h.host_down_offset]) {
                *to = small(from, "expert bytes")? as u32;
            }
        }
        check_hip(
            unsafe {
                ffi::my_hip_nano_pass_fetch(
                    self.board.device_ptr_mut(),
                    ids.as_ptr(),
                    scratch.base,
                    scratch.stride as u64,
                    small(scratch.count.min(PLAN_COPIES), "scratch slots")?,
                    small(items, "items")?,
                    self.pass,
                    small(homes.len(), "layers")?,
                    tables.as_ptr(),
                    shapes.as_ptr(),
                    self.stream.as_ptr(),
                )
            },
            "nano_pass_fetch",
        )?;
        Ok(true)
    }

    pub fn marks(&mut self, layer: usize) -> Result<FetchMarks, String> {
        let board = self.board.device_ptr_mut() as *mut u32;
        assert!(layer < BOARD_LAYERS);
        let word = |row: usize| unsafe { board.add(row * BOARD_LAYERS + layer) };
        Ok(FetchMarks {
            picked: word(0),
            pass: self.pass,
            copied: [word(1), word(2)],
            late: self.late.device_ptr()? as *mut u32,
        })
    }

    /// After the pass has ended: did every expert arrive?
    pub fn check(&self) -> Result<(), String> {
        if self.pass % FETCH_SYNC == 0 {
            self.stream.sync()?;
        }
        if self.take_late() {
            self.stream.sync()?;
            let mut bytes = vec![0u8; BOARD_BYTES];
            self.board.copy_to_host(&mut bytes, None)?;
            return Err(format!(
                "the copies of missed experts did not run beside the pass: {}",
                board_state(&bytes, self.pass)
            ));
        }
        Ok(())
    }
}

/// Which layers of `pass` have picks and copies: runs of layers with the same
/// passes behind for the picks and the same missing groups for the copies.
fn board_state(bytes: &[u8], pass: u32) -> String {
    let word = |row: usize, layer: usize| {
        let at = 4 * (row * BOARD_LAYERS + layer);
        u32::from_ne_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    };
    let mut out = format!("pass {pass}");
    let mut last = None;
    for layer in 0..BOARD_LAYERS {
        let behind = |row: usize, unit: u32| i64::from(pass) * i64::from(unit) - i64::from(word(row, layer));
        let state = [behind(0, 1), behind(1, FETCH_GROUPS), behind(2, FETCH_GROUPS)];
        // Layers without experts never move.
        if word(0, layer) == 0 && word(1, layer) == 0 || last == Some(state) {
            continue;
        }
        out += &format!("; from layer {layer}: {} passes, {} and {} groups behind", state[0], state[1], state[2]);
        last = Some(state);
    }
    out
}

/// The picks of one layer, grouped by expert, in VRAM.
pub struct ExpertPlan {
    buf: DeviceBuf<u8>,
    /// Combine weights `[tokens][used]`.
    pub weights: DeviceBuf<f32>,
    items: usize,
    homes: ExpertHomes,
    /// Set while [`PassFetch`] copies the missed experts.
    marks: Option<FetchMarks>,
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
        marks: Option<FetchMarks>,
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
        Ok(Self { buf, weights, items, homes, marks })
    }

    /// Does [`PassFetch`] copy the missed experts?
    pub fn fetches_itself(&self) -> bool {
        self.marks.is_some()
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
        let (copied, late, want) = self.marks.map_or((ptr::null(), ptr::null_mut(), 0), |m| {
            (m.copied[usize::from(!up_act)], m.late, m.pass.wrapping_mul(FETCH_GROUPS))
        });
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
                    copied,
                    late,
                    want,
                    stream.as_ptr(),
                )
            },
            "nano_expert_planned",
        )
    }
}
