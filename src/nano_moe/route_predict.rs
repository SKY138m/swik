//! Instrumentation for Stage 2b-0: can the next MoE layer's experts be
//! predicted from the router input of the previous MoE layer?
//!
//! Everything here is dormant unless `SWIK_NANO_ROUTE_PREDICT` is set.  With
//! the variable off no buffers are allocated, no kernels are launched and no
//! stream is synchronized.

use super::*;
use crate::gpu::{self, DeviceBuf, HostPinnedBuf};
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub fn route_predict_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SWIK_NANO_ROUTE_PREDICT")
            .is_some_and(|value| !value.is_empty() && value != "0")
    })
}

/// `SWIK_NANO_ROUTE_DUMP=<dir>` (with `SWIK_NANO_ROUTE_PREDICT`): write each
/// decode token's router inputs and picks for offline predictor training.
struct RouteDump {
    /// Router inputs as BF16 bits, `[records][n_embd]`.
    inputs: BufWriter<File>,
    /// `u32` records: token index, token id, layer ordinal, layer,
    /// `used` selected experts (sorted), `used` "not in VRAM" flags.
    picks: BufWriter<File>,
    /// `u32` token id followed by its F32 embedding, one per decode token.
    embeddings: BufWriter<File>,
    host: HostPinnedBuf,
    n_embd: usize,
}

impl RouteDump {
    fn open(n_embd: usize, used: usize, n_expert: usize, moe_layers: &[usize]) -> Result<Option<Self>, String> {
        let Some(dir) = std::env::var_os("SWIK_NANO_ROUTE_DUMP") else {
            return Ok(None);
        };
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("route dump dir: {e}"))?;
        let meta = json!({"n_embd": n_embd, "used": used, "n_expert": n_expert, "moe_layers": moe_layers});
        std::fs::write(dir.join("meta.json"), meta.to_string()).map_err(|e| format!("route dump meta: {e}"))?;
        let create = |name: &str| {
            File::create(dir.join(name))
                .map(|f| BufWriter::with_capacity(1 << 20, f))
                .map_err(|e| format!("route dump {name}: {e}"))
        };
        Ok(Some(Self {
            inputs: create("inputs.bf16")?,
            picks: create("picks.u32")?,
            embeddings: create("embeddings.bin")?,
            host: HostPinnedBuf::alloc(n_embd * std::mem::size_of::<f32>(), false)?,
            n_embd,
        }))
    }

    fn layer(
        &mut self,
        head: [u32; 4],
        x: &DeviceBuf<f32>,
        selected: &[u32],
        misses: &[u32],
        used: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        gpu::memcpy_d2h_async(
            self.host.as_mut_ptr() as *mut c_void,
            x.as_ptr() as *const c_void,
            self.n_embd * std::mem::size_of::<f32>(),
            Some(stream),
        )?;
        stream.sync()?;
        // SAFETY: the pinned buffer holds `n_embd` floats and the copy is done.
        let values = unsafe { std::slice::from_raw_parts(self.host.as_ptr() as *const f32, self.n_embd) };
        let half: Vec<u8> = values
            .iter()
            .flat_map(|v| (((v.to_bits().wrapping_add(0x7fff)) >> 16) as u16).to_le_bytes())
            .collect();
        let mut record = Vec::with_capacity(4 + 2 * used);
        record.extend_from_slice(&head);
        for i in 0..used {
            record.push(selected.get(i).copied().unwrap_or(u32::MAX));
        }
        for i in 0..used {
            record.push(selected.get(i).is_some_and(|id| misses.contains(id)) as u32);
        }
        let bytes: Vec<u8> = record.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.inputs.write_all(&half).and_then(|()| self.picks.write_all(&bytes)).map_err(|e| format!("route dump write: {e}"))
    }

    fn embedding(&mut self, token: u32, values: &[f32]) -> Result<(), String> {
        let mut bytes = Vec::with_capacity(4 + 4 * values.len());
        bytes.extend_from_slice(&token.to_le_bytes());
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.embeddings.write_all(&bytes).map_err(|e| format!("route dump write: {e}"))
    }

    fn flush(&mut self) -> Result<(), String> {
        self.inputs
            .flush()
            .and_then(|()| self.picks.flush())
            .and_then(|()| self.embeddings.flush())
            .map_err(|e| format!("route dump flush: {e}"))
    }
}

/// One MoE layer's candidate sets and the rate counters behind them.
#[derive(Clone, Default)]
pub(super) struct ModeStats {
    pub evals: u64,
    pub misses: u64,
    pub miss_hits: u64,
    pub selected: u64,
    pub selected_hits: u64,
    pub predicted: u64,
    /// Predicted experts that were not actually selected (any residency).
    pub extra_any: u64,
    /// Predicted experts that were not selected and were not in VRAM, so
    /// fetching them would have been a wasted copy.
    pub extra: u64,
    pub extra_bytes: u64,
    /// Bytes of real misses (not in VRAM) that the prediction named.
    pub useful_bytes: u64,
}

#[derive(Clone, Default)]
pub(super) struct LayerStats {
    /// `[P1-k, P1-2k, P2-k, P2-2k]`.
    pub modes: [ModeStats; 4],
}

struct PendingPrediction {
    layer: usize,
    k: Vec<u32>,
    two_k: Vec<u32>,
}

pub(super) struct RoutePredict {
    pub(super) active: bool,
    pub(super) tokens: u64,
    used: usize,
    moe_layers: Vec<usize>,
    layer_ord: Vec<usize>,
    bias_on_logits: bool,
    scratch: gpu::RouterScratch,
    probs: DeviceBuf<f32>,
    ids: DeviceBuf<u32>,
    host_k: HostPinnedBuf,
    host_2k: HostPinnedBuf,
    pending: Option<PendingPrediction>,
    stats: Vec<LayerStats>,
    subset_checks: u64,
    subset_failures: u64,
    prev_token: Option<u32>,
    current_token: Option<u32>,
    p2_k: Vec<Vec<u32>>,
    p2_2k: Vec<Vec<u32>>,
    token_selected: Vec<Vec<u32>>,
    token_misses: Vec<Vec<u32>>,
    dump: Option<RouteDump>,
}

fn read_u32(ptr: *const u8, n: usize) -> Vec<u32> {
    // SAFETY: `ptr` is a pinned host allocation of at least `n * 4` bytes that
    // the caller synchronized before reading.
    unsafe { std::slice::from_raw_parts(ptr as *const u32, n).to_vec() }
}

fn normalize(values: &mut Vec<u32>) {
    values.sort_unstable();
    values.dedup();
}

fn has(sorted: &[u32], id: u32) -> bool {
    sorted.binary_search(&id).is_ok()
}

fn record_candidates(
    stat: &mut ModeStats,
    raw: &[u32],
    selected: &[u32],
    misses: &[u32],
    warehouse: &ExpertWarehouse,
    layer: usize,
) {
    let mut candidates = raw.to_vec();
    normalize(&mut candidates);
    stat.evals += 1;
    stat.selected += selected.len() as u64;
    stat.misses += misses.len() as u64;
    stat.predicted += candidates.len() as u64;
    for &id in &candidates {
        let in_selected = has(selected, id);
        if in_selected {
            stat.selected_hits += 1;
        }
        if has(misses, id) {
            stat.miss_hits += 1;
            if let Some(bytes) = warehouse.expert_total_bytes(layer as u32, id) {
                stat.useful_bytes += bytes as u64;
            }
        }
        if !in_selected {
            stat.extra_any += 1;
            if warehouse.is_vram_resident(layer as u32, id) == Some(false) {
                stat.extra += 1;
                if let Some(bytes) = warehouse.expert_total_bytes(layer as u32, id) {
                    stat.extra_bytes += bytes as u64;
                }
            }
        }
    }
}

impl RoutePredict {
    pub(super) fn new(
        cfg: &NanoConfig,
        layers: &[Option<NanoMoeLayer>],
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let used = cfg.n_expert_used;
        let mut moe_layers = Vec::new();
        let mut layer_ord = vec![usize::MAX; layers.len()];
        for (layer, entry) in layers.iter().enumerate() {
            if entry.is_some() {
                layer_ord[layer] = moe_layers.len();
                moe_layers.push(layer);
            }
        }
        let scratch = gpu::RouterScratch::new(1, cfg.n_expert, Some(stream))?;
        let probs = DeviceBuf::<f32>::alloc(2 * used)?;
        let ids = DeviceBuf::<u32>::alloc(2 * used)?;
        let host_k = HostPinnedBuf::alloc(used * std::mem::size_of::<u32>(), false)?;
        let host_2k = HostPinnedBuf::alloc(2 * used * std::mem::size_of::<u32>(), false)?;
        let n_moe = moe_layers.len();
        let stats = (0..n_moe).map(|_| LayerStats::default()).collect();
        let dump = RouteDump::open(cfg.n_embd, used, cfg.n_expert, &moe_layers)?;
        Ok(Self {
            dump,
            active: false,
            tokens: 0,
            used,
            moe_layers,
            layer_ord,
            bias_on_logits: cfg.router_bias_on_logits,
            scratch,
            probs,
            ids,
            host_k,
            host_2k,
            pending: None,
            stats,
            subset_checks: 0,
            subset_failures: 0,
            prev_token: None,
            current_token: None,
            p2_k: vec![Vec::new(); n_moe],
            p2_2k: vec![Vec::new(); n_moe],
            token_selected: vec![Vec::new(); n_moe],
            token_misses: vec![Vec::new(); n_moe],
        })
    }

    fn ordinal(&self, layer: usize) -> Option<usize> {
        let ord = *self.layer_ord.get(layer)?;
        (ord != usize::MAX).then_some(ord)
    }

    fn next_moe(&self, layer: usize) -> Option<usize> {
        let ord = self.ordinal(layer)?;
        self.moe_layers.get(ord + 1).copied()
    }

    /// Run the next MoE layer's router on `x` (the current layer's router
    /// input), read the top-k and top-2k ids back to the host and synchronize.
    fn predict_for(
        &mut self,
        layer: usize,
        x: &DeviceBuf<f32>,
        gate: &gpu::RouterGate,
        bias: &DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<PendingPrediction, String> {
        let used = self.used;
        let two_k = 2 * used;
        let bias_on_logits = self.bias_on_logits;
        gpu::nano_router_f32(
            x,
            gate,
            bias,
            &mut self.scratch,
            &mut self.probs,
            &mut self.ids,
            None,
            1,
            used,
            bias_on_logits,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.host_k.as_mut_ptr() as *mut c_void,
            self.ids.as_ptr() as *const c_void,
            used * std::mem::size_of::<u32>(),
            Some(stream),
        )?;
        gpu::nano_router_f32(
            x,
            gate,
            bias,
            &mut self.scratch,
            &mut self.probs,
            &mut self.ids,
            None,
            1,
            two_k,
            bias_on_logits,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.host_2k.as_mut_ptr() as *mut c_void,
            self.ids.as_ptr() as *const c_void,
            two_k * std::mem::size_of::<u32>(),
            Some(stream),
        )?;
        stream.sync()?;
        let k = read_u32(self.host_k.as_ptr(), used);
        let two_k = read_u32(self.host_2k.as_ptr(), two_k);
        // The kernel's top-k loop is deterministic; the top-k set must be a
        // subset of the top-2k set produced by the same router and input.
        let mut k_set = k.clone();
        normalize(&mut k_set);
        let mut two_k_set = two_k.clone();
        normalize(&mut two_k_set);
        self.subset_checks += 1;
        if k_set.iter().any(|id| !has(&two_k_set, *id)) {
            self.subset_failures += 1;
        }
        Ok(PendingPrediction { layer, k, two_k })
    }

    fn record(
        &mut self,
        layer: usize,
        ord: usize,
        pred: &PendingPrediction,
        selected: &[u32],
        misses: &[u32],
        warehouse: &ExpertWarehouse,
    ) {
        for (mode, raw) in [&pred.k, &pred.two_k].into_iter().enumerate() {
            record_candidates(
                &mut self.stats[ord].modes[mode],
                raw,
                selected,
                misses,
                warehouse,
                layer,
            );
        }
    }

    fn begin_token(&mut self, token: u32, warehouse: &ExpertWarehouse) {
        self.tokens += 1;
        self.current_token = Some(token);
        self.pending = None;
        for values in self
            .p2_k
            .iter_mut()
            .chain(self.p2_2k.iter_mut())
            .chain(self.token_selected.iter_mut())
            .chain(self.token_misses.iter_mut())
        {
            values.clear();
        }
        let Some(prev) = self.prev_token else {
            return;
        };
        if let Some(choices) = warehouse.route_predict_choices(prev, token, false) {
            for (layer, expert) in choices {
                if let Some(&ord) = self.layer_ord.get(layer as usize)
                    && ord != usize::MAX
                {
                    self.p2_k[ord].push(expert);
                }
            }
        }
        if let Some(choices) = warehouse.route_predict_choices(prev, token, true) {
            for (layer, expert) in choices {
                if let Some(&ord) = self.layer_ord.get(layer as usize)
                    && ord != usize::MAX
                {
                    self.p2_2k[ord].push(expert);
                }
            }
        }
    }

    fn finish_token(&mut self, warehouse: &ExpertWarehouse) {
        for ord in 0..self.moe_layers.len() {
            let layer = self.moe_layers[ord];
            let selected = self.token_selected[ord].clone();
            let misses = self.token_misses[ord].clone();
            if selected.is_empty() {
                continue;
            }
            let k = self.p2_k[ord].clone();
            let two_k = self.p2_2k[ord].clone();
            record_candidates(
                &mut self.stats[ord].modes[2],
                &k,
                &selected,
                &misses,
                warehouse,
                layer,
            );
            record_candidates(
                &mut self.stats[ord].modes[3],
                &two_k,
                &selected,
                &misses,
                warehouse,
                layer,
            );
        }
    }

    fn total(&self, mode: usize) -> ModeStats {
        let mut total = ModeStats::default();
        for layer in &self.stats {
            let s = &layer.modes[mode];
            total.evals += s.evals;
            total.misses += s.misses;
            total.miss_hits += s.miss_hits;
            total.selected += s.selected;
            total.selected_hits += s.selected_hits;
            total.predicted += s.predicted;
            total.extra_any += s.extra_any;
            total.extra += s.extra;
            total.extra_bytes += s.extra_bytes;
            total.useful_bytes += s.useful_bytes;
        }
        total
    }

    fn mode_json(&self, mode: usize, layer: Option<usize>) -> serde_json::Value {
        let s = match layer {
            Some(ord) => &self.stats[ord].modes[mode],
            None => {
                let total = self.total(mode);
                return json!({
                    "evals": total.evals,
                    "misses": total.misses,
                    "miss_hits": total.miss_hits,
                    "recall_misses": rate(total.miss_hits, total.misses),
                    "selected": total.selected,
                    "selected_hits": total.selected_hits,
                    "recall_selected": rate(total.selected_hits, total.selected),
                    "predicted": total.predicted,
                    "precision": rate(total.selected_hits, total.predicted),
                    "extra_any": total.extra_any,
                    "extra": total.extra,
                    "extra_bytes": total.extra_bytes,
                    "useful_bytes": total.useful_bytes,
                });
            }
        };
        json!({
            "evals": s.evals,
            "misses": s.misses,
            "miss_hits": s.miss_hits,
            "recall_misses": rate(s.miss_hits, s.misses),
            "selected": s.selected,
            "selected_hits": s.selected_hits,
            "recall_selected": rate(s.selected_hits, s.selected),
            "predicted": s.predicted,
            "precision": rate(s.selected_hits, s.predicted),
            "extra_any": s.extra_any,
            "extra": s.extra,
            "extra_bytes": s.extra_bytes,
            "useful_bytes": s.useful_bytes,
        })
    }

    fn report(&self) -> Result<(), String> {
        let used = self.used;
        let two_k = 2 * used;
        println!(
            "[route-predict] tokens={} moe_layers={} k={} two_k={} k_subset_2k_checks={} k_subset_2k_failures={}",
            self.tokens,
            self.moe_layers.len(),
            used,
            two_k,
            self.subset_checks,
            self.subset_failures
        );
        for (mode, name, label) in [
            (0, "P1-k", used),
            (1, "P1-2k", two_k),
            (2, "P2-k", used),
            (3, "P2-2k", two_k),
        ] {
            let total = self.total(mode);
            println!(
                "[route-predict] {} candidates={} total evals={} misses={} miss_hits={} recall_misses={:.4} selected={} selected_hits={} recall_selected={:.4} predicted={} precision={:.4} extra_any={} extra={} extra_bytes={} useful_bytes={}",
                name,
                label,
                total.evals,
                total.misses,
                total.miss_hits,
                rate(total.miss_hits, total.misses),
                total.selected,
                total.selected_hits,
                rate(total.selected_hits, total.selected),
                total.predicted,
                rate(total.selected_hits, total.predicted),
                total.extra_any,
                total.extra,
                total.extra_bytes,
                total.useful_bytes,
            );
            for (ord, layer) in self.moe_layers.iter().enumerate() {
                let s = &self.stats[ord].modes[mode];
                println!(
                    "[route-predict] {} layer={} candidates={} evals={} miss_hit={}/{} selected_hit={}/{} pred={} precision={:.4} extra_any={} extra={} extra_bytes={} useful_bytes={}",
                    name,
                    layer,
                    label,
                    s.evals,
                    s.miss_hits,
                    s.misses,
                    s.selected_hits,
                    s.selected,
                    s.predicted,
                    rate(s.selected_hits, s.predicted),
                    s.extra_any,
                    s.extra,
                    s.extra_bytes,
                    s.useful_bytes,
                );
            }
        }
        if let Some(path) = std::env::var_os("SWIK_NANO_ROUTE_PREDICT_OUT") {
            let path = PathBuf::from(path);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("route-predict output dir {}: {e}", parent.display()))?;
            }
            let predictor_json = |name: &str,
                                  first: usize,
                                  second: usize,
                                  description: &str| {
                let layers: Vec<serde_json::Value> = self
                    .moe_layers
                    .iter()
                    .enumerate()
                    .map(|(ord, &layer)| {
                        json!({
                            "layer": layer,
                            "ordinal": ord,
                            "k": self.mode_json(first, Some(ord)),
                            "two_k": self.mode_json(second, Some(ord)),
                        })
                    })
                    .collect();
                json!({
                    "predictor": name,
                    "description": description,
                    "k": self.mode_json(first, None),
                    "two_k": self.mode_json(second, None),
                    "layers": layers,
                })
            };
            let doc = json!({
                "tokens": self.tokens,
                "moe_layers": self.moe_layers,
                "k": used,
                "two_k": two_k,
                "k_subset_2k_checks": self.subset_checks,
                "k_subset_2k_failures": self.subset_failures,
                "predictors": {
                    "P1_early_router": predictor_json(
                        "P1_early_router",
                        0,
                        1,
                        "next MoE layer router run on the previous MoE layer router input (routed-norm shortcut)",
                    ),
                    "P2_route_memory": predictor_json(
                        "P2_route_memory",
                        2,
                        3,
                        "ExpertPredictor.predict(prev, token); 2k is the union of its pair and singleton memories",
                    ),
                },
            });
            let text = serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("route-predict json: {e}"))?;
            std::fs::write(&path, text)
                .map_err(|e| format!("route-predict output {}: {e}", path.display()))?;
            println!("[route-predict] wrote {}", path.display());
        }
        Ok(())
    }
}

fn rate(hit: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        hit as f64 / total as f64
    }
}

impl NanoMoeModel {
    /// Enable the prediction counters.  Off unless the environment asks for it.
    pub fn route_predict_start(
        &mut self,
        prev_token: Option<u32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if !route_predict_enabled() {
            return Ok(());
        }
        if self.route_predict.is_none() {
            let runtime = RoutePredict::new(&self.cfg, &self.layers, stream)?;
            self.route_predict = Some(runtime);
        }
        if let Some(runtime) = self.route_predict.as_mut() {
            runtime.active = true;
            runtime.prev_token = prev_token;
        }
        Ok(())
    }

    /// One decode token is starting.
    pub(crate) fn route_predict_begin_token(&mut self, token: u32) {
        let NanoMoeModel {
            route_predict,
            warehouse,
            ..
        } = self;
        if let Some(runtime) = route_predict.as_mut()
            && runtime.active
        {
            runtime.begin_token(token, warehouse);
        }
    }

    pub(crate) fn route_dump_active(&self) -> bool {
        self.route_predict
            .as_ref()
            .is_some_and(|runtime| runtime.active && runtime.dump.is_some())
    }

    pub(crate) fn route_dump_embedding(&mut self, token: u32, values: &[f32]) -> Result<(), String> {
        match self.route_predict.as_mut().and_then(|runtime| runtime.dump.as_mut()) {
            Some(dump) => dump.embedding(token, values),
            None => Ok(()),
        }
    }

    /// One decode token ended: score P2 and update the route memory.
    pub(crate) fn route_predict_end_token(&mut self) {
        let NanoMoeModel {
            route_predict,
            warehouse,
            ..
        } = self;
        let Some(runtime) = route_predict.as_mut() else {
            return;
        };
        if !runtime.active {
            return;
        }
        runtime.finish_token(warehouse);
        let Some(current) = runtime.current_token else {
            return;
        };
        if !runtime.token_selected.iter().all(|selected| selected.is_empty()) {
            warehouse.learn_experts(
                runtime.prev_token,
                current,
                runtime
                    .moe_layers
                    .iter()
                    .enumerate()
                    .map(|(ord, &layer)| (layer as u32, runtime.token_selected[ord].as_slice())),
            );
        }
        runtime.prev_token = Some(current);
        runtime.current_token = None;
    }

    /// After layer `layer`'s router was launched, account for the prediction
    /// made for this layer and make the one for the next MoE layer.
    pub(crate) fn route_predict_after_router(
        &mut self,
        layer: usize,
        shortcut: &NanoNormed,
        tokens: usize,
        verify: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let NanoMoeModel {
            cfg,
            layers,
            gpu_pass,
            decode_picks,
            route_predict,
            warehouse,
            ..
        } = self;
        let Some(runtime) = route_predict.as_mut() else {
            return Ok(());
        };
        if !runtime.active || verify || tokens != 1 {
            return Ok(());
        }
        let Some(ord) = runtime.ordinal(layer) else {
            return Ok(());
        };
        let used = cfg.n_expert_used;
        let actual: Vec<u32> = if gpu_pass.on {
            gpu_pass.route_router_ids(layer, used, stream)?
        } else {
            decode_picks.route_router_ids(used, stream)?
        };
        let mut selected = actual;
        normalize(&mut selected);
        let misses: Vec<u32> = selected
            .iter()
            .copied()
            .filter(|&id| warehouse.vram_addr(layer as u32, id).is_none())
            .collect();
        if let (Some(dump), Some(token)) = (runtime.dump.as_mut(), runtime.current_token) {
            dump.layer(
                [runtime.tokens as u32, token, ord as u32, layer as u32],
                shortcut.f32()?,
                &selected,
                &misses,
                used,
                stream,
            )?;
        }
        runtime.token_selected[ord] = selected.clone();
        runtime.token_misses[ord] = misses.clone();
        if runtime
            .pending
            .as_ref()
            .is_some_and(|pending| pending.layer == layer)
        {
            let prediction = runtime.pending.take().expect("checked pending prediction");
            runtime.record(
                layer,
                ord,
                &prediction,
                &selected,
                &misses,
                warehouse,
            );
        } else if let Some(pending) = runtime.pending.take() {
            return Err(format!(
                "route-predict: prediction for layer {} reached layer {layer}",
                pending.layer
            ));
        }
        if let Some(next) = runtime.next_moe(layer) {
            let next_layer = layers
                .get(next)
                .and_then(|entry| entry.as_ref())
                .ok_or_else(|| format!("route-predict: next layer {next} is missing"))?;
            let input = shortcut.f32()?;
            let prediction = runtime.predict_for(
                next,
                input,
                &next_layer.gate,
                &next_layer.bias,
                stream,
            )?;
            runtime.pending = Some(prediction);
        }
        Ok(())
    }

    /// Print the accumulated P1 counts and optionally write the JSON artifact.
    pub fn route_predict_report(&mut self) -> Result<(), String> {
        if let Some(runtime) = self.route_predict.as_mut()
            && runtime.active
        {
            if let Some(dump) = runtime.dump.as_mut() {
                dump.flush()?;
            }
            runtime.report()?;
        }
        Ok(())
    }
}
