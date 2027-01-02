//! Experts of the next MoE layer copied before its router runs.
//!
//! At each MoE layer a second, small router launch predicts the picks of the
//! next MoE layer from this layer's router input.  The copy kernel of the pass
//! starts on those that are not in VRAM while the layer computes, and gives
//! way as soon as the real picks are out (`hip/nano_expert_plan.hip`).  The
//! model's own router still decides, so the output does not change.
//!
//! Off unless `SWIK_NANO_PREFETCH` is set: to a predictor file, or to `next`
//! for the next layer's router without training.  `SWIK_NANO_PREFETCH_K` is the
//! number of predicted experts (default 10), `SWIK_NANO_PREFETCH_STATS=1`
//! reports what the kernels waited for, with or without prefetch.  Decode
//! passes of one token only.

use super::*;
use crate::gpu::{self, DeviceBuf};

const MAGIC: &[u8; 8] = b"SWKRPRED";

/// A layer's learned gate and the offsets added to its logits.
type Predictor = (gpu::RouterGate, DeviceBuf<f32>);

pub(super) struct Prefetch {
    /// Per model layer; empty without a file.
    learned: Vec<Option<Predictor>>,
    /// Per model layer: the MoE layer after it.
    next: Vec<Option<usize>>,
    /// Bit l: layer l's experts are predicted.
    mask: u64,
    k: usize,
    stats: bool,
    scratch: gpu::RouterScratch,
    probs: DeviceBuf<f32>,
    region: Option<DeviceBuf<u8>>,
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty() && v != "0")
}

/// The nearest value with a zero low half, so that the gate uploads as bf16.
fn round_bf16(v: f32) -> f32 {
    f32::from_bits(v.to_bits().wrapping_add(0x7fff) & 0xffff_0000)
}

fn load(
    path: &str,
    moe: &[usize],
    layers: usize,
    n_expert: usize,
    d: usize,
    stream: &GpuStream,
) -> Result<Vec<Option<Predictor>>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("prefetch predictor {path}: {e}"))?;
    let bad = |what: &str| format!("prefetch predictor {path}: {what}");
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
            .ok_or_else(|| bad("truncated"))
    };
    if bytes.get(..8) != Some(MAGIC.as_slice()) || word(8)? != 1 {
        return Err(bad("not a version 1 predictor"));
    }
    let predicted = moe.get(1..).unwrap_or_default();
    if word(12)? != predicted.len() || word(16)? != n_expert || word(20)? != d {
        return Err(bad("made for another model"));
    }
    let entry = 4 + 4 * (n_expert * d + n_expert);
    if bytes.len() != 24 + predicted.len() * entry {
        return Err(bad("wrong size"));
    }
    let mut out: Vec<Option<Predictor>> = (0..layers).map(|_| None).collect();
    for (i, &layer) in predicted.iter().enumerate() {
        let at = 24 + i * entry;
        if word(at)? != layer {
            return Err(bad("layers do not match the model"));
        }
        let values: Vec<f32> = bytes[at + 4..at + entry]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect();
        let (weights, offsets) = values.split_at(n_expert * d);
        let weights: Vec<f32> = weights.iter().map(|&v| round_bf16(v)).collect();
        out[layer] = Some((
            gpu::RouterGate::upload(&weights, n_expert, d, Some(stream))?,
            DeviceBuf::from_slice(offsets, Some(stream))?,
        ));
    }
    stream.sync()?;
    Ok(out)
}

impl Prefetch {
    /// The arguments of one decode pass; `stride` is that of the expert slots.
    pub(super) fn pass_args(&mut self, stride: usize) -> Result<gpu::Prefetch, String> {
        if self.k == 0 {
            return Ok(gpu::Prefetch { stats: self.stats, ..Default::default() });
        }
        let bytes = self.k.checked_mul(stride).ok_or("prefetch slots overflow")?;
        if self.region.as_ref().is_none_or(|r| r.len() != bytes) {
            self.region = Some(DeviceBuf::alloc(bytes)?);
        }
        let region = self.region.as_mut().ok_or("prefetch slots are missing")?;
        Ok(gpu::Prefetch {
            region: region.device_ptr_mut() as u64,
            slots: self.k,
            k: self.k,
            layers: self.mask,
            stats: self.stats,
        })
    }

    /// At `layer`'s router: predict the MoE layer after it.
    pub(super) fn predict(
        &mut self,
        layer: usize,
        shortcut: &NanoNormed,
        layers: &[Option<NanoMoeLayer>],
        fetch: &mut gpu::PassFetch,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let Some(&Some(next)) = self.next.get(layer) else {
            return Ok(());
        };
        if self.k == 0 {
            return Ok(());
        }
        let l = layers
            .get(next)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("prefetch: layer {next} is not a MoE layer"))?;
        let (gate, offset) = match self.learned.get(next).and_then(Option::as_ref) {
            Some((gate, offset)) => (gate, Some(offset)),
            None => (&l.gate, None),
        };
        let marks = fetch.predict_marks(next);
        gpu::beside_next(stream);
        // SAFETY: both pointers lie in the board of `fetch`, which outlives the
        // pass, and the board holds `k <= PRED_MAX` ids per layer.
        unsafe {
            gpu::nano_router_predict(
                shortcut.f32()?,
                gate,
                &l.bias,
                offset,
                &mut self.scratch,
                &mut self.probs,
                marks.ids,
                marks.predicted,
                marks.pass,
                self.k,
                stream,
            )
        }
    }
}

impl NanoMoeModel {
    /// Read the environment and set up the prefetch for decode.
    pub fn prefetch_start(&mut self, stream: &GpuStream) -> Result<(), String> {
        let source = env("SWIK_NANO_PREFETCH");
        let stats = env("SWIK_NANO_PREFETCH_STATS").is_some();
        if source.is_none() && !stats {
            return Ok(());
        }
        let k = match &source {
            None => 0,
            Some(_) => match env("SWIK_NANO_PREFETCH_K") {
                None => self.cfg.n_expert_used,
                Some(v) => v.parse().map_err(|_| format!("SWIK_NANO_PREFETCH_K={v}"))?,
            },
        };
        let (n_expert, d) = (self.cfg.n_expert, self.cfg.n_embd);
        if k > gpu::PRED_MAX.min(n_expert) {
            return Err(format!("SWIK_NANO_PREFETCH_K: at most {}", gpu::PRED_MAX));
        }
        if source.is_some() && self.cfg.router_bias_on_logits {
            return Err("SWIK_NANO_PREFETCH: this model adds the router bias to the logits".into());
        }
        let moe: Vec<usize> =
            (0..self.layers.len()).filter(|&l| self.layers[l].is_some()).collect();
        if self.layers.len() > 64 {
            return Err("SWIK_NANO_PREFETCH: more than 64 layers".into());
        }
        let mut next = vec![None; self.layers.len()];
        let mut mask = 0u64;
        for pair in moe.windows(2) {
            next[pair[0]] = Some(pair[1]);
            mask |= 1 << pair[1];
        }
        let learned = match source.as_deref() {
            Some(path) if path != "next" => {
                load(path, &moe, self.layers.len(), n_expert, d, stream)?
            }
            _ => Vec::new(),
        };
        eprintln!(
            "[prefetch] {} k={k} stats={stats}",
            source.as_deref().unwrap_or("off"),
        );
        self.prefetch = Some(Prefetch {
            learned,
            next,
            mask,
            k,
            stats,
            scratch: gpu::RouterScratch::new(1, n_expert, Some(stream))?,
            probs: DeviceBuf::alloc(k.max(1))?,
            region: None,
        });
        Ok(())
    }

    /// Print what the copy and expert kernels recorded during decode.
    pub fn prefetch_report(&self) -> Result<(), String> {
        if !self.prefetch.as_ref().is_some_and(|p| p.stats) {
            return Ok(());
        }
        let Some(s) = self.gpu_pass_stats()? else {
            eprintln!("[prefetch] no copy stream ran, nothing recorded");
            return Ok(());
        };
        let (passes, lost) = self.gpu_pass_counts();
        eprintln!("[prefetch] copy passes {passes}, lost {lost}");
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        eprintln!(
            "[prefetch] missed experts {} in {} layer passes, {} ({:.1}%) from prefetch slots; \
             predicted outside VRAM {}, prefetched completely {} ({:.1}%)",
            s.real_misses,
            s.real_layers,
            s.served,
            pct(s.served, s.real_misses),
            s.listed,
            s.ready,
            pct(s.ready, s.listed),
        );
        // 100 MHz ticks
        let us = |(ticks, n): (u64, u64)| ticks as f64 / 100.0 / n.max(1) as f64;
        let sum = |v: &[(u64, u64)]| v.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let (pick, wait) = (sum(&s.pick), sum(&s.wait));
        eprintln!(
            "[prefetch] picks to last copy: {:.1} us mean, {:.1} ms total ({} layer passes); \
             expert workgroup wait: {:.1} us mean ({} waits)",
            us(pick),
            pick.0 as f64 / 1e5,
            pick.1,
            us(wait),
            wait.1,
        );
        for l in 0..self.layers.len() {
            if self.layers[l].is_some() {
                eprintln!(
                    "[prefetch] layer {l:2}: picks to last copy {:6.1} us ({}), expert wait {:6.1} us ({})",
                    us(s.pick[l]),
                    s.pick[l].1,
                    us(s.wait[l]),
                    s.wait[l].1,
                );
            }
        }
        Ok(())
    }
}
