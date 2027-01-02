//! Routed experts that the GPU groups and fetches itself, without the host.

use super::{
    DeviceBuf, ExpertMatrix, GpuEvent, GpuStream, HostPinnedBuf, NANO_MOE_Q8K_BLOCK_BYTES, check_hip,
    ffi,
};
use crate::mtp_profile;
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

/// What a verify batch does with a missed expert that only its speculative
/// rows (token >= 1) pick with a small combine weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecMissMode {
    /// Fetch every missed expert (exact).
    Off,
    /// Drop the pick; the other weights of the row stay as they are.
    Skip,
    /// Drop the pick and renormalize the weights of the row.
    Renorm,
    /// Use the best-scoring expert that is resident or fetched anyway.
    Substitute,
}

impl SpecMissMode {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "off" => Some(Self::Off),
            "skip" => Some(Self::Skip),
            "renorm" => Some(Self::Renorm),
            "sub" => Some(Self::Substitute),
            _ => None,
        }
    }

    fn code(self) -> i32 {
        match self {
            Self::Off => 0,
            Self::Skip => 1,
            Self::Renorm => 2,
            Self::Substitute => 3,
        }
    }
}

/// A missed expert is still fetched when token 0 picks it or one of its picks
/// has a combine weight (probability over its row's sum) of at least
/// `min_weight`.
#[derive(Clone, Copy, Debug)]
pub struct SpecMiss {
    pub mode: SpecMissMode,
    pub min_weight: f32,
}

impl SpecMiss {
    pub const OFF: Self = Self { mode: SpecMissMode::Off, min_weight: 0.0 };

    pub fn on(&self) -> bool {
        self.mode != SpecMissMode::Off
    }

    /// Whether a verify batch of `tokens` tokens uses the rule.  Only 2-token
    /// batches (one draft token) passed the accuracy check; wider batches,
    /// such as suffix drafts, stay exact.
    pub fn applies(&self, tokens: usize) -> bool {
        self.on() && tokens == 2
    }
}

/// [`SpecMiss`] with the buffers the plan of one verify layer needs.
#[derive(Clone, Copy)]
pub struct SpecPlan {
    pub rule: SpecMiss,
    /// Router scores and probabilities of every expert, `[tokens][n_expert]`.
    pub sel: *const f32,
    pub prob_all: *const f32,
    /// Expert outputs `[tokens * used][d]`; dropped picks get zero rows.
    pub down_out: *mut f32,
    pub n_expert: usize,
    pub d: usize,
}

/// VRAM slots for the missed experts of one layer at a time.
#[derive(Clone, Copy)]
pub struct ScratchSlots {
    pub base: u64,
    pub stride: usize,
    pub count: usize,
}

/// `struct FetchBoard` of `hip/nano_expert_plan.h`, and the offsets in it.
const BOARD_BYTES: usize = 16384;
const BOARD_LAYERS: usize = 64;
/// Most predicted experts of one layer.
pub const PRED_MAX: usize = 16;
const BOARD_PREDICTED: usize = 776;
const BOARD_PRED_IDS: usize = 1288;
const BOARD_STATS: usize = 5896;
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
    /// Number of the pass on the board.
    pass: u32,
    /// All passes, and those that read missed experts from host memory because
    /// the copies did not run.
    passes: u32,
    lost: u32,
    /// Whether the last pass set `late`, leaving its scratch incomplete.
    last_lost: bool,
    /// Counters read before a lost pass cleared the board.
    kept: Option<PrefetchStats>,
}

/// Copies of predicted experts ahead of the router, into VRAM slots of their
/// own.  `k` 0 predicts nothing.
#[derive(Clone, Copy, Default)]
pub struct Prefetch {
    /// `slots` expert slots of the scratch stride.
    pub region: u64,
    pub slots: usize,
    pub k: usize,
    /// Bit l: a prediction is launched for layer l in this pass.
    pub layers: u64,
    /// The kernels record what they waited for.
    pub stats: bool,
}

/// Where a prediction for one layer goes.
#[derive(Clone, Copy)]
pub struct PredictMarks {
    pub ids: *mut u32,
    pub predicted: *mut u32,
    pub pass: u32,
}

/// What the prefetch did since the board was last cleared.
pub struct PrefetchStats {
    pub real_layers: u64,
    pub real_misses: u64,
    pub served: u64,
    pub listed: u64,
    pub ready: u64,
    /// Per layer, 100 MHz ticks and count: from the picks to the last copy.
    pub pick: Vec<(u64, u64)>,
    /// Per layer: expert workgroups that waited for a copy.
    pub wait: Vec<(u64, u64)>,
}

impl PrefetchStats {
    fn add(&mut self, other: &Self) {
        self.real_layers += other.real_layers;
        self.real_misses += other.real_misses;
        self.served += other.served;
        self.listed += other.listed;
        self.ready += other.ready;
        for (mine, theirs) in [(&mut self.pick, &other.pick), (&mut self.wait, &other.wait)] {
            for (a, b) in mine.iter_mut().zip(theirs) {
                (a.0, a.1) = (a.0 + b.0, a.1 + b.1);
            }
        }
    }
}

/// How the kernels of one layer talk to [`PassFetch`].
#[derive(Clone, Copy)]
pub struct FetchMarks {
    /// The router raises this word to `pass`.
    pub picked: *mut u32,
    pub pass: u32,
    /// Counts for the up and the down matrices.
    copied: [*const u32; 2],
    lost: *mut u32,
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
            passes: 0,
            lost: 0,
            last_lost: false,
            kept: None,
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
    /// where the router leaves the picks of the layer that runs.  They start
    /// after `after`.  False if the pass does not fit.
    pub fn launch(
        &mut self,
        ids: &DeviceBuf<u32>,
        items: usize,
        homes: &[Option<ExpertHomes>],
        scratch: &[ScratchSlots],
        after: Option<&GpuEvent>,
        spec: Option<(&DeviceBuf<f32>, usize, SpecMiss)>,
        pre: Prefetch,
    ) -> Result<bool, String> {
        let spec = spec.filter(|(_, used, rule)| rule.on() && *used > 0 && items > *used);
        if let Some((probs, used, _)) = spec {
            if probs.len() < items || items % used != 0 {
                return Err("expert fetch: router probabilities do not match the picks".into());
            }
        }
        if items > FETCH_ITEMS || homes.len() > BOARD_LAYERS || scratch.len() != homes.len() {
            return Ok(false);
        }
        let mut stride = 0usize;
        let mut bases = Vec::with_capacity(homes.len());
        let mut counts = Vec::with_capacity(homes.len());
        for (home, slots) in homes.iter().zip(scratch) {
            if home.is_some() {
                if slots.count == 0 || slots.base == 0 {
                    return Ok(false);
                }
                if slots.count > PLAN_COPIES {
                    return Err("expert fetch: too many scratch slots".into());
                }
                if stride == 0 {
                    stride = slots.stride;
                } else if slots.stride != stride {
                    return Err("expert fetch: scratch strides differ between layers".into());
                }
                bases.push(slots.base);
                counts.push(small(slots.count, "scratch slots")?);
            } else {
                bases.push(0);
                counts.push(0);
            }
        }
        if stride == 0 {
            return Ok(false);
        }
        let late = self.late.device_ptr()? as *mut u32;
        self.pass += 1;
        let tables: Vec<*const u64> = homes.iter().map(|h| h.map_or(ptr::null(), |h| h.table)).collect();
        let mut shapes = vec![0u32; 4 * homes.len()];
        for (shape, h) in shapes.chunks_mut(4).zip(homes) {
            let Some(h) = h else { continue };
            for (to, from) in shape.iter_mut().zip([h.up_bytes, h.down_bytes, h.down_offset, h.host_down_offset]) {
                *to = small(from, "expert bytes")? as u32;
            }
        }
        if let Some(event) = after {
            event.wait_on_stream(&self.stream)?;
        }
        let profile = mtp_profile::pass_copy_begin(&self.stream);
        let launched = check_hip(
            unsafe {
                ffi::my_hip_nano_pass_fetch(
                    self.board.device_ptr_mut(),
                    late,
                    ids.as_ptr(),
                    stride as u64,
                    small(items, "items")?,
                    self.pass,
                    small(homes.len(), "layers")?,
                    tables.as_ptr(),
                    shapes.as_ptr(),
                    bases.as_ptr(),
                    counts.as_ptr(),
                    spec.map_or(ptr::null(), |(p, _, _)| p.as_ptr()),
                    spec.map_or(0, |(_, used, _)| used as i32),
                    spec.map_or(0, |(_, _, rule)| rule.mode.code()),
                    spec.map_or(0.0, |(_, _, rule)| rule.min_weight),
                    pre.region,
                    pre.layers,
                    small(pre.slots, "prefetch slots")?,
                    small(pre.k, "predicted experts")?,
                    pre.stats as u32,
                    self.stream.as_ptr(),
                )
            },
            "nano_pass_fetch",
        );
        if profile && launched.is_ok() {
            mtp_profile::pass_copy_end(&self.stream);
        }
        launched?;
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
            lost: unsafe { board.add(3 * BOARD_LAYERS) },
            late: self.late.device_ptr()? as *mut u32,
        })
    }

    /// Where the prediction of `layer` for the pass last launched goes.
    pub fn predict_marks(&mut self, layer: usize) -> PredictMarks {
        assert!(layer < BOARD_LAYERS);
        let board = self.board.device_ptr_mut() as *mut u8;
        // SAFETY: both offsets lie inside the board.
        unsafe {
            PredictMarks {
                ids: board.add(BOARD_PRED_IDS + layer * PRED_MAX * 4) as *mut u32,
                predicted: board.add(BOARD_PREDICTED + layer * 4) as *mut u32,
                pass: self.pass,
            }
        }
    }

    /// Passes launched, and how often their copies were lost.
    pub fn pass_counts(&self) -> (u64, u64) {
        (u64::from(self.passes), u64::from(self.lost))
    }

    /// Read the counters of the whole run.  Waits for the copy stream.
    pub fn stats(&self) -> Result<PrefetchStats, String> {
        let mut now = self.board_stats()?;
        if let Some(kept) = &self.kept {
            now.add(kept);
        }
        Ok(now)
    }

    fn board_stats(&self) -> Result<PrefetchStats, String> {
        self.stream.sync()?;
        let mut bytes = vec![0u8; BOARD_BYTES];
        self.board.copy_to_host(&mut bytes, None)?;
        let word = |at: usize| {
            let from = BOARD_STATS + 8 * at;
            u64::from_le_bytes(bytes[from..from + 8].try_into().expect("8 bytes"))
        };
        let pairs = |ticks: usize, count: usize| (0..BOARD_LAYERS).map(|l| (word(ticks + l), word(count + l))).collect();
        let pick: Vec<(u64, u64)> = pairs(5, 5 + BOARD_LAYERS);
        // Up and down matrices waits, one after the other in the board.
        let waits = 5 + 2 * BOARD_LAYERS;
        let up: Vec<(u64, u64)> = pairs(waits, waits + 2 * BOARD_LAYERS);
        let down: Vec<(u64, u64)> = pairs(waits + BOARD_LAYERS, waits + 3 * BOARD_LAYERS);
        Ok(PrefetchStats {
            real_layers: word(0),
            real_misses: word(1),
            served: word(2),
            listed: word(3),
            ready: word(4),
            pick,
            wait: up.iter().zip(&down).map(|(a, b)| (a.0 + b.0, a.1 + b.1)).collect(),
        })
    }

    /// After the pass has ended.  False once the copies were lost too often to
    /// be worth it.
    pub fn end_pass(&mut self) -> Result<bool, String> {
        self.passes += 1;
        let lost = self.take_late();
        self.last_lost = lost;
        if lost || self.pass % FETCH_SYNC == 0 {
            self.stream.sync()?;
        }
        if lost {
            if std::env::var_os("SWIK_NANO_PREFETCH_STATS").is_some() {
                eprintln!("[prefetch] copies lost at pass {}", self.passes);
                self.kept = Some(self.stats()?);
            }
            // The copies may have stopped halfway, so count from zero again.
            self.take_late();
            self.board.copy_from_host(&[0u8; BOARD_BYTES], None)?;
            self.pass = 0;
            self.lost += 1;
        }
        Ok(self.lost < 8 || self.lost * 16 < self.passes)
    }

    /// Did the last pass set `late`, leaving its scratch incomplete?
    pub fn lost_this_pass(&self) -> bool {
        self.last_lost
    }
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
        spec: Option<SpecPlan>,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let items = tokens * used;
        let spec = spec.filter(|s| s.rule.on() && tokens > 1).map(|s| ffi::NanoSpecMiss {
            sel: s.sel,
            prob_all: s.prob_all,
            down_out: s.down_out,
            min_weight: s.rule.min_weight,
            mode: s.rule.mode.code(),
            n_expert: s.n_expert as i32,
            d: s.d as i32,
        });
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
                    spec.as_ref().map_or(ptr::null(), |s| s as *const ffi::NanoSpecMiss),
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
        let (copied, lost, late, want) =
            self.marks.map_or((ptr::null(), ptr::null_mut(), ptr::null_mut(), 0), |m| {
                let want = m.pass.wrapping_mul(FETCH_GROUPS);
                (m.copied[usize::from(!up_act)], m.lost, m.late, want)
            });
        let host_offset = if up_act { 0 } else { self.homes.host_down_offset };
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
                    lost,
                    late,
                    want,
                    small(host_offset, "down offset")? as u32,
                    stream.as_ptr(),
                )
            },
            "nano_expert_planned",
        )
    }
}
