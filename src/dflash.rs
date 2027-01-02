//! DFlash-2 speculative drafter + SuffixDrafter for Glimmer 1.5 30B on RDNA4.
//!
//! Architecture:
//!   - 5 bidirectional (non-causal) transformer layers with dynamic grouped
//!     depthwise conv (`kernel=2, group=16`) before & after attention and FFN.
//!   - Ingests 5 target hidden-state taps (`target_layers = [2, 14, 26, 38, 50]`),
//!     projects `[T, 5*6656] -> [T, 6656]` via `fc.weight` + `enc.output_norm`,
//!     and writes their K/V into DFlash's 2048-window KV cache.
//!   - Proposes 15 candidate tokens in 1 parallel `M=16` pass (`[anchor, 15 masks]`),
//!     scores against the target's `output.weight` (`IQ4_XS`), and runs the rank-256
//!     Markov selector (`selector_hidden`, `selector_predecessor`, `selector_successor`)
//!     in host RAM (0 extra VRAM for the 206 MiB selector tables, < 0.2 ms on CPU).
//!   - `SuffixDrafter` provides 0-ms CPU n-gram continuation lookup ahead of DFlash-2.

use std::collections::HashMap;

use crate::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::glimmer_gpu::{GlimmerGpuModel, GpuQuantMatrix};
use crate::gpu::{self, DeviceBuf, GpuGraphExec, GpuStream};
pub use crate::engine::DraftTree;

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub swa_window: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub selector_rank: usize,
    pub mask_id: usize,
    pub target_layers: Vec<usize>,
}

impl DFlashConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let get_u = |k: &str| -> Result<usize, String> { gguf.get_usize(k) };
        let target_layers = match gguf.metadata.get("dflash.target_layers") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "bad target_layers elem".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            _ => vec![2, 14, 26, 38, 50],
        };
        Ok(Self {
            n_layer: get_u("dflash.block_count")?,
            n_embd: get_u("dflash.embedding_length")?,
            n_ff: get_u("dflash.feed_forward_length")?,
            n_head: get_u("dflash.attention.head_count")?,
            n_head_kv: get_u("dflash.attention.head_count_kv")?,
            head_dim: get_u("dflash.attention.key_length").unwrap_or(128),
            block_size: get_u("dflash.block_size").unwrap_or(16),
            swa_window: get_u("dflash.attention.sliding_window").unwrap_or(2048),
            rope_freq_base: gguf.get_f32("dflash.rope.freq_base").unwrap_or(500_000.0),
            rms_eps: gguf
                .get_f32("dflash.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            selector_rank: get_u("dflash.selector_rank").unwrap_or(256),
            mask_id: gguf
                .get_usize("dflash.mask_token_id")
                .unwrap_or(201_818),
            target_layers,
        })
    }
}

pub struct DFlashLayer {
    pub attn_norm: DeviceBuf<f32>,
    pub attn_conv_base: DeviceBuf<f32>,
    pub attn_conv_proj: GpuQuantMatrix,
    pub attn_q: GpuQuantMatrix,
    pub attn_k: GpuQuantMatrix,
    pub attn_v: GpuQuantMatrix,
    pub attn_q_norm: DeviceBuf<f32>,
    pub attn_k_norm: DeviceBuf<f32>,
    pub attn_output: GpuQuantMatrix,
    pub ffn_norm: DeviceBuf<f32>,
    pub ffn_conv_base: DeviceBuf<f32>,
    pub ffn_conv_proj: GpuQuantMatrix,
    pub ffn_gate: GpuQuantMatrix,
    pub ffn_up: GpuQuantMatrix,
    pub ffn_down: GpuQuantMatrix,
}

pub struct DFlashModel {
    pub cfg: DFlashConfig,
    pub fc_weight: GpuQuantMatrix,
    pub enc_output_norm: DeviceBuf<f32>,
    pub output_norm: DeviceBuf<f32>,
    pub layers: Vec<DFlashLayer>,
    /// Precomputed raw BF16->F32 mask embedding (`mask_id = 200018`) from target `token_embd`.
    /// 16 embedding rows of the mask token; the anchor's replaces the first one.
    block_input: DeviceBuf<f32>,
    /// `selector_hidden` ([rank, n_embd]), multiplied together with the LM head.
    pub sel_hidden: GpuQuantMatrix,
    /// Host-RAM selector tables (`selector_pred`/`selector_succ`: [n_vocab, rank] BF16 raw u16).
    pub sel_pred_bf16: Vec<u16>,
    pub sel_succ_bf16: Vec<u16>,
    pub n_vocab: usize,
}

fn upload_f32(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::F32 {
        return Err(format!("expected F32 for {name}, got {:?}", info.dtype));
    }
    let raw = gguf.tensor_bytes(info);
    let mut vals = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    DeviceBuf::from_slice(&vals, Some(stream))
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn read_bf16_vec(gguf: &GgufFile, name: &str) -> Result<Vec<u16>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::BF16 {
        return Err(format!("expected BF16 for {name}, got {:?}", info.dtype));
    }
    let raw = gguf.tensor_bytes(info);
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        out.push(u16::from_le_bytes([c[0], c[1]]));
    }
    Ok(out)
}

impl DFlashModel {
    pub fn load(
        gguf: &GgufFile,
        target: &GlimmerGpuModel,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = DFlashConfig::from_gguf(gguf)?;
        target.prepare_short_head(stream)?;
        // The extra IQ-repack budget belongs to the target model. The draft keeps
        // its existing lossless RP2_IQ1 layout so its VRAM stays predictable.
        let mut no_extra_budget = 0usize;
        let fc_weight = GpuQuantMatrix::upload_with_layout(gguf, "fc.weight", true, true, &mut no_extra_budget, stream)?;
        let enc_output_norm = upload_f32(gguf, "enc.output_norm.weight", stream)?;
        let output_norm = upload_f32(gguf, "output_norm.weight", stream)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            layers.push(DFlashLayer {
                attn_norm: upload_f32(gguf, &format!("{p}.attn_norm.weight"), stream)?,
                attn_conv_base: upload_f32(gguf, &format!("{p}.attn_conv_base"), stream)?,
                attn_conv_proj: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_conv_proj.weight"), true, true, &mut no_extra_budget, stream)?,
                attn_q: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_q.weight"), true, true, &mut no_extra_budget, stream)?,
                attn_k: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_k.weight"), true, true, &mut no_extra_budget, stream)?,
                attn_v: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_v.weight"), true, true, &mut no_extra_budget, stream)?,
                attn_q_norm: upload_f32(gguf, &format!("{p}.attn_q_norm.weight"), stream)?,
                attn_k_norm: upload_f32(gguf, &format!("{p}.attn_k_norm.weight"), stream)?,
                attn_output: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_output.weight"), true, true, &mut no_extra_budget, stream)?,
                ffn_norm: upload_f32(gguf, &format!("{p}.ffn_norm.weight"), stream)?,
                ffn_conv_base: upload_f32(gguf, &format!("{p}.ffn_conv_base"), stream)?,
                ffn_conv_proj: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_conv_proj.weight"), true, true, &mut no_extra_budget, stream)?,
                ffn_gate: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_gate.weight"), true, true, &mut no_extra_budget, stream)?,
                ffn_up: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_up.weight"), true, true, &mut no_extra_budget, stream)?,
                ffn_down: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_down.weight"), true, true, &mut no_extra_budget, stream)?,
            });
        }

        let mut masks = Vec::new();
        target.lookup_embeddings_host(&vec![cfg.mask_id; cfg.block_size], &mut masks);
        let block_input = DeviceBuf::from_slice(&masks, Some(stream))?;

        let sel_hidden = {
            let info = gguf.tensor_info("selector_hidden.weight")?;
            if info.dtype != GgmlType::BF16 {
                return Err(format!("expected BF16 for selector_hidden.weight, got {:?}", info.dtype));
            }
            GpuQuantMatrix::from_bf16(gguf.tensor_bytes(info), cfg.selector_rank, cfg.n_embd, stream)?
        };
        let sel_pred_bf16 = read_bf16_vec(gguf, "selector_predecessor.weight")?;
        let sel_succ_bf16 = read_bf16_vec(gguf, "selector_successor.weight")?;

        stream.sync()?;
        Ok(Self {
            cfg,
            fc_weight,
            enc_output_norm,
            output_norm,
            layers,
            block_input,
            sel_hidden,
            sel_pred_bf16,
            sel_succ_bf16,
            n_vocab: target.cfg.n_vocab,
        })
    }

    /// Project captured target taps `[n_tok, 5 * n_embd]` and write their K/V into DFlash KV cache
    /// at positions `[pos0 .. pos0 + n_tok)`.
    pub fn ingest_taps(
        &self,
        taps: &DeviceBuf<f32>,
        n_tok: usize,
        pos0: usize,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let s = Some(stream);
        let tap_dim = self.cfg.target_layers.len() * self.cfg.n_embd;
        for done in (0..n_tok).step_by(16) {
            state.context_pos.copy_from_host(&[(pos0 + done) as i32; 16], s)?;
            state.unplanned.clear(stream)?;
            if done == 0 && taps.len() >= 16 * tap_dim {
                self.ingest_rows(Some(taps), false, state, stream)?;
            } else {
                let m = (n_tok - done).min(16);
                gpu::copy_f32(taps, &mut state.taps_chunk, done * tap_dim, m * tap_dim, s)?;
                self.ingest_rows(None, false, state, stream)?;
            }
        }
        Ok(())
    }

    /// K/V of 16 rows of `taps` (or of `state.taps_chunk`) for the positions from
    /// `state.context_pos` on.  Rows past the last token do no harm: the next
    /// proposal starts at the position after it.  `planned`: as part of the proposal
    /// graph, with the rows of `state.context_rows`.
    fn ingest_rows(
        &self,
        taps: Option<&DeviceBuf<f32>>,
        planned: bool,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let (st, s, h) = (state, Some(stream), self.cfg.n_embd);
        let _kv = gpu::KvLayout::f32(st.ring).bind();
        let tap_dim = self.cfg.target_layers.len() * h;
        let warmer = if planned { &mut st.warmer } else { &mut st.unplanned };
        gpu::glimmer_to_x16(taps.unwrap_or(&st.taps_chunk), planned.then_some(&st.context_rows), &mut st.x16, tap_dim, s)?;
        gpu::glimmer_gemm_x16(&st.x16, &mut [self.fc_weight.part(&mut st.df_ctx)], tap_dim, warmer, s)?;
        gpu::rms_norm_f32_inplace(&mut st.df_ctx, &self.enc_output_norm, 16, h, self.cfg.rms_eps, s)?;
        gpu::glimmer_to_x16(&st.df_ctx, None, &mut st.x16, h, s)?;
        for (il, layer) in self.layers.iter().enumerate() {
            let mut kv = [layer.attn_k.part(&mut st.k), layer.attn_v.part(&mut st.v)];
            gpu::glimmer_gemm_x16(&st.x16, &mut kv, h, warmer, s)?;
            gpu::glimmer_context_kv(
                [&st.k, &st.v],
                &layer.attn_k_norm,
                &mut st.k_caches[il],
                &mut st.v_caches[il],
                &st.context_pos,
                self.cfg.n_head_kv,
                self.cfg.rope_freq_base,
                self.cfg.rms_eps,
                s,
            )?;
        }
        Ok(())
    }

    /// Take in the accepted tokens now, if no proposal has done it.
    pub fn flush_accepted(&self, taps: &mut DeviceBuf<f32>, state: &mut DFlashState, stream: &GpuStream) -> Result<(), String> {
        let Some((pos, path)) = state.accepted.take() else { return Ok(()) };
        gpu::compact_rows_f32(taps, &path, self.cfg.target_layers.len() * self.cfg.n_embd, Some(stream))?;
        self.ingest_taps(taps, path.len(), pos, state, stream)
    }

    /// Record the graph that proposes, unless it is there.
    pub fn prepare(
        &self,
        target: &GlimmerGpuModel,
        taps: &DeviceBuf<f32>,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if !target.output_weight.is_interleaved {
            return Err("the target model is not loaded for drafts".into());
        }
        let key = (self as *const Self as usize, target.output_weight.data.as_ptr() as usize, taps.as_ptr() as usize);
        if state.propose_graph.is_some() && state.propose_graph_key == key {
            return Ok(());
        }
        let m = self.cfg.block_size; // 16
        let h = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let q_dim = n_head * self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        let s = Some(stream);

        stream.sync()?;
        state.propose_graph = None;
        state.warmer.clear(stream)?;
        state.short_head = target.new_short_head()?;
        if state.short_head.is_none() && state.logits.is_none() {
            state.logits = Some(DeviceBuf::alloc(m * self.n_vocab)?);
        }
        stream.begin_capture()?;
        let st = &mut *state;

        gpu::copy_f32(&self.block_input, &mut st.df_x, 0, m * h, s)?;
        st.io.record_input(&mut st.propose_pos, Some([&mut st.context_rows, &mut st.context_pos]), &mut st.df_x, s)?;
        self.ingest_rows(Some(taps), true, st, stream)?;
        gpu::rms_norm_f32(&st.df_x, &self.layers[0].attn_norm, &mut st.df_norm, m, h, eps, s)?;
        gpu::glimmer_to_x16(&st.df_norm, None, &mut st.x16, h, s)?;
        for (il, layer) in self.layers.iter().enumerate() {
            gpu::glimmer_gemm_x16(&st.x16, &mut [layer.attn_conv_proj.part(&mut st.df_delta)], h, &mut st.warmer, s)?;
            gpu::glimmer_draft_conv(&st.df_norm, &st.df_delta, &layer.attn_conv_base, &mut st.x16, h, s)?;
            let mut qkv = [layer.attn_q.part(&mut st.q), layer.attn_k.part(&mut st.k), layer.attn_v.part(&mut st.v)];
            gpu::glimmer_gemm_x16(&st.x16, &mut qkv, h, &mut st.warmer, s)?;
            let _kv = gpu::KvLayout::f32(st.ring).bind();
            gpu::glimmer_tree_attention(
                [&st.q, &st.k, &st.v],
                None,
                &layer.attn_q_norm,
                &layer.attn_k_norm,
                &mut st.k_caches[il],
                &mut st.v_caches[il],
                &mut st.x16,
                &st.propose_pos,
                None,
                n_head,
                n_kv,
                Some(self.cfg.swa_window),
                self.cfg.rope_freq_base,
                eps,
                s,
            )?;
            gpu::glimmer_gemm_x16(&st.x16, &mut [layer.attn_output.part(&mut st.branch)], q_dim, &mut st.warmer, s)?;
            gpu::glimmer_draft_post(
                &mut st.df_x, &st.branch, &st.df_delta, &layer.attn_conv_base, &layer.ffn_norm, &mut st.df_norm,
                &mut st.x16, h, eps, 0, s,
            )?;

            gpu::glimmer_gemm_x16(&st.x16, &mut [layer.ffn_conv_proj.part(&mut st.df_delta)], h, &mut st.warmer, s)?;
            gpu::glimmer_draft_conv(&st.df_norm, &st.df_delta, &layer.ffn_conv_base, &mut st.x16, h, s)?;
            let mut ffn = [layer.ffn_gate.part(&mut st.ffn_gate), layer.ffn_up.part(&mut st.ffn_up)];
            gpu::glimmer_gemm_x16(&st.x16, &mut ffn, h, &mut st.warmer, s)?;
            gpu::glimmer_mul_to_x16(&st.ffn_gate, &st.ffn_up, &mut st.x16, n_ff, false, s)?;
            gpu::glimmer_gemm_x16(&st.x16, &mut [layer.ffn_down.part(&mut st.branch)], n_ff, &mut st.warmer, s)?;
            // The anchor needs no candidates: the last norm starts at the first mask.
            let next = self.layers.get(il + 1);
            gpu::glimmer_draft_post(
                &mut st.df_x, &st.branch, &st.df_delta, &layer.ffn_conv_base,
                next.map_or(&self.output_norm, |l| &l.attn_norm), &mut st.df_norm, &mut st.x16, h, eps,
                usize::from(next.is_none()), s,
            )?;
        }
        let (rows, rank) = (m - 1, self.cfg.selector_rank);
        gpu::glimmer_gemm_x16(&st.x16, &mut [self.sel_hidden.part(&mut st.sel_gates)], h, &mut st.warmer, s)?;
        st.io.record_copy(&st.sel_gates, rows * rank, rows * 32, s)?;
        let list_at = rows * (32 + rank);
        let short = target.record_short_head(&st.x16, rows, &mut st.short_head, &st.io, list_at, &mut st.warmer, stream)?;
        st.short = short.is_some();
        if let Some(y) = short {
            st.io.record_top16(y, rows, gpu::GlimmerShortHead::row_len(), s)?;
        } else {
            let logits = st.logits.as_mut().ok_or("no logits")?;
            gpu::glimmer_gemm_x16(&st.x16, &mut [target.output_weight.part(logits)], h, &mut st.warmer, s)?;
            st.io.record_top16(logits, rows, self.n_vocab, s)?;
        }
        state.propose_graph = Some(stream.end_capture_instantiate()?);
        state.propose_graph_key = key;
        Ok(())
    }

    /// Run the drafter on `anchor_id` at position `df_pos`.  Returns for each of the
    /// 15 positions after it 16 candidates, their logits and the selector's gates.
    fn run_propose_gpu(
        &self,
        anchor_id: usize,
        df_pos: usize,
        target: &GlimmerGpuModel,
        taps: &DeviceBuf<f32>,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>), String> {
        self.prepare(target, taps, state, stream)?;
        target.lookup_embeddings_host(&[anchor_id], &mut state.host_x_tmp);
        // With nothing to take in, the rows go where this proposal writes its own.
        let (pos, path) = state.accepted.take().unwrap_or((df_pos, Vec::new()));
        let rows: Vec<i32> = (0..16).map(|i| path.get(i).copied().unwrap_or(0)).collect();
        state.io.set_input(df_pos as i32, Some([&rows, &[pos as i32; 16]]), &state.host_x_tmp)?;
        let graph = state.propose_graph.as_ref().ok_or("propose graph was not captured")?;
        graph.launch(stream)?;
        state.warmer.launch()?;
        let out = state.io.results(stream)?;
        let n = (self.cfg.block_size - 1) * 16;
        let list_at = 2 * n + (self.cfg.block_size - 1) * self.cfg.selector_rank;
        let list = &out[list_at..];
        let token = |v: u32| if state.short { gpu::GlimmerStepIo::short_token(list, v as usize) as i32 } else { v as i32 };
        let floats = |r: &[u32]| r.iter().map(|&v| f32::from_bits(v)).collect::<Vec<_>>();
        Ok((out[..n].iter().map(|&v| token(v)).collect(), floats(&out[n..2 * n]), floats(&out[2 * n..list_at])))
    }

    pub fn propose(
        &self,
        anchor_id: usize,
        df_pos: usize,
        k_draft: usize,
        target: &GlimmerGpuModel,
        taps: &DeviceBuf<f32>,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<Vec<usize>, String> {
        let n_rows = k_draft.min(self.cfg.block_size - 1).max(1);
        let (cand_ids, cand_scores, gates_host) = self.run_propose_gpu(anchor_id, df_pos, target, taps, state, stream)?;

        let rank = self.cfg.selector_rank;
        let mut pred_id = anchor_id.min(self.n_vocab - 1);
        let mut chosen = Vec::with_capacity(n_rows);

        for r in 0..n_rows {
            let gate = &gates_host[r * rank..(r + 1) * rank];
            let pred_row = &self.sel_pred_bf16[pred_id * rank..(pred_id + 1) * rank];
            let mut best_id = cand_ids[r * 16] as usize;
            let mut best_sc = f32::NEG_INFINITY;
            for c in 0..16 {
                let cid = cand_ids[r * 16 + c] as usize;
                let base_sc = cand_scores[r * 16 + c];
                if cid >= self.n_vocab || !base_sc.is_finite() {
                    continue;
                }
                let succ_row = &self.sel_succ_bf16[cid * rank..(cid + 1) * rank];
                let mut bonus = 0.0f32;
                for k in 0..rank {
                    bonus += bf16_to_f32(pred_row[k]) * gate[k] * bf16_to_f32(succ_row[k]);
                }
                let tot = base_sc + bonus;
                if tot > best_sc {
                    best_sc = tot;
                    best_id = cid;
                }
            }
            chosen.push(best_id);
            pred_id = best_id;
        }
        Ok(chosen)
    }

    /// Build a best-first 15-node draft tree (Root + up to `max_nodes <= 15` tree nodes)
    /// using DFlash-2's Top-16 logits + Markov chain transition log-probabilities.
    pub fn propose_tree(
        &self,
        anchor_id: usize,
        df_pos: usize,
        max_depth: usize,
        target: &GlimmerGpuModel,
        taps: &DeviceBuf<f32>,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<DraftTree, String> {
        let max_d = max_depth.min(self.cfg.block_size - 1).max(1);
        let (cand_ids, cand_scores, gates_host) = self.run_propose_gpu(anchor_id, df_pos, target, taps, state, stream)?;
        let rank = self.cfg.selector_rank;
        let checked = state.checked.as_ref();

        let mut tokens = Vec::with_capacity(16);
        let mut parents = Vec::with_capacity(16);
        let mut depths = Vec::with_capacity(16);
        let mut masks = Vec::with_capacity(16);

        tokens.push(anchor_id);
        parents.push(-1);
        depths.push(0);
        masks.push(1i32);

        // Frontier entries: (cum_log_prob, parent_idx, token_id, depth)
        let mut frontier: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(128);

        let expand_node = |parent_idx: usize,
                           parent_tok: usize,
                           parent_depth: usize,
                           parent_lp: f32,
                           frontier: &mut Vec<(f32, usize, usize, usize)>| {
            let r = parent_depth;
            if r >= max_d {
                return;
            }
            let gate = &gates_host[r * rank..(r + 1) * rank];
            let pid = parent_tok.min(self.n_vocab - 1);
            let pred_row = &self.sel_pred_bf16[pid * rank..(pid + 1) * rank];

            let (mut ids, mut alone, mut both) = (Vec::with_capacity(16), Vec::with_capacity(16), Vec::with_capacity(16));
            for c in 0..16 {
                let cid = cand_ids[r * 16 + c] as usize;
                let base_sc = cand_scores[r * 16 + c];
                if cid >= self.n_vocab || !base_sc.is_finite() {
                    continue;
                }
                let succ_row = &self.sel_succ_bf16[cid * rank..(cid + 1) * rank];
                let mut bonus = 0.0f32;
                for k in 0..rank {
                    bonus += bf16_to_f32(pred_row[k]) * gate[k] * bf16_to_f32(succ_row[k]);
                }
                ids.push(cid);
                alone.push(base_sc);
                both.push(base_sc + bonus);
            }
            let lps = accept_lps(&ids, &log_softmax(&both), &log_softmax(&alone), parent_tok, df_pos, r + 1, checked);
            for (&id, lp) in ids.iter().zip(lps) {
                frontier.push((parent_lp + lp, parent_idx, id, parent_depth + 1));
            }
        };

        expand_node(0, anchor_id, 0, 0.0, &mut frontier);

        while tokens.len() < 16 && !frontier.is_empty() {
            // Pop highest cumulative log-prob candidate
            let mut best_pos = 0usize;
            for i in 1..frontier.len() {
                if frontier[i].0 > frontier[best_pos].0 {
                    best_pos = i;
                }
            }
            let (clp, p_idx, tok, dep) = frontier.swap_remove(best_pos);
            if dep > max_d {
                continue;
            }
            // Skip duplicate (parent, token)
            let dup = (1..tokens.len()).any(|j| parents[j] == p_idx as i32 && tokens[j] == tok);
            if dup {
                continue;
            }
            let idx = tokens.len();
            tokens.push(tok);
            parents.push(p_idx as i32);
            depths.push(dep as i32);
            masks.push(masks[p_idx] | (1i32 << idx));
            expand_node(idx, tok, dep, clp, &mut frontier);
        }

        Ok(DraftTree {
            tokens,
            parents,
            depths,
            masks,
        })
    }
}

/// The last draft tree that the target checked, with its token after every node.
/// Where the draft went wrong, those answers still tell what comes later.
struct CheckedTree {
    pos: usize,
    tokens: Vec<usize>,
    depths: Vec<i32>,
    answers: Vec<usize>,
}

/// Logs of the chances that the target takes each of the candidates `ids` after
/// `parent`, at `depth` tokens past position `pos`.  `lp` are the drafter's log
/// probabilities with the selector, `lp_alone` those without it.  The numbers are
/// a multinomial fit over the rounds of `benchmarks/tokens`, in which none of the
/// candidates is an outcome too.
fn accept_lps(
    ids: &[usize],
    lp: &[f32],
    lp_alone: &[f32],
    parent: usize,
    pos: usize,
    depth: usize,
    checked: Option<&CheckedTree>,
) -> Vec<f32> {
    let mut score: Vec<f32> = lp.iter().zip(lp_alone).map(|(a, b)| 0.702 * a.max(-12.0) + 0.128 * b.max(-12.0)).collect();
    if let Some(c) = checked {
        let after = |i: usize| c.pos + c.depths[i] as usize + 1;
        for (score, &id) in score.iter_mut().zip(ids) {
            let said = |i: &usize| c.answers[*i] == id;
            if (0..c.answers.len()).filter(said).any(|i| after(i) == pos + depth) {
                *score += 0.574;
            }
            if (0..c.answers.len()).filter(said).any(|i| c.tokens[i] == parent) {
                *score += 2.124;
            }
        }
    }
    let none = -2.012 - 1.828 * lp.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let sum = score.iter().fold(none.exp(), |s, v| s + v.exp()).ln();
    score.iter().map(|v| v - sum).collect()
}

fn log_softmax(v: &[f32]) -> Vec<f32> {
    let most = v.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
    let sum = v.iter().map(|x| (x - most).exp()).sum::<f32>().ln();
    v.iter().map(|x| x - most - sum).collect()
}

pub struct DFlashState {
    checked: Option<CheckedTree>,
    /// Position and tree nodes of tokens that the next proposal takes in first.
    accepted: Option<(usize, Vec<i32>)>,
    context_rows: DeviceBuf<i32>,
    context_pos: DeviceBuf<i32>,
    pub max_ingest_batch: usize,
    pub host_x_tmp: Vec<f32>,
    pub taps_chunk: DeviceBuf<f32>,
    pub df_ctx: DeviceBuf<f32>,
    pub df_x: DeviceBuf<f32>,
    pub df_norm: DeviceBuf<f32>,
    pub df_delta: DeviceBuf<f32>,
    pub branch: DeviceBuf<f32>,
    pub q: DeviceBuf<f32>,
    pub k: DeviceBuf<f32>,
    pub v: DeviceBuf<f32>,
    pub ffn_gate: DeviceBuf<f32>,
    pub ffn_up: DeviceBuf<f32>,
    /// The input of the next weight product.
    pub x16: DeviceBuf<u8>,
    /// Without the high bits of the output matrix, its whole product.
    logits: Option<DeviceBuf<f32>>,
    short_head: Option<gpu::GlimmerShortHead>,
    short: bool,
    pub sel_gates: DeviceBuf<f32>,
    pub propose_pos: DeviceBuf<i32>,
    pub propose_graph: Option<GpuGraphExec>,
    warmer: gpu::GlimmerWarmer,
    io: gpu::GlimmerStepIo,
    unplanned: gpu::GlimmerWarmer,
    pub propose_graph_key: (usize, usize, usize),
    /// Positions of the KV caches when they are rings, else 0.
    ring: usize,
    pub k_caches: Vec<DeviceBuf<f32>>,
    pub v_caches: Vec<DeviceBuf<f32>>,
}

impl DFlashState {
    /// The nodes `path` of the tree at `pos` are the text now.  Their taps have to
    /// stay until the next proposal, or [`DFlashModel::flush_accepted`].
    pub fn note_accepted(&mut self, pos: usize, path: &[i32]) {
        self.accepted = Some((pos, path.to_vec()));
    }

    /// Remember what the target says after every node of the draft at `pos`.
    pub fn note_checked(&mut self, tree: &DraftTree, pos: usize, answers: &[usize]) {
        self.checked = Some(CheckedTree {
            pos,
            tokens: tree.tokens.clone(),
            depths: tree.depths.clone(),
            answers: answers.to_vec(),
        });
    }

    /// Before text that does not follow on the last round.
    pub fn forget_round(&mut self) {
        self.accepted = None;
        self.checked = None;
    }

    pub fn new(cfg: &DFlashConfig, max_seq_len: usize) -> Result<Self, String> {
        Self::build(cfg, max_seq_len + cfg.block_size, 0)
    }

    /// For text of any length: the KV caches are rings of the window and `spare`
    /// positions, at least 32.
    pub fn new_ring(cfg: &DFlashConfig, spare: usize) -> Result<Self, String> {
        let ring = cfg.swa_window + spare.max(2 * cfg.block_size);
        Self::build(cfg, ring, ring)
    }

    /// The KV caches of a ring, to go back to with [`Self::load_ring`].
    pub fn save_ring(&self, stream: &GpuStream) -> Result<Vec<Vec<f32>>, String> {
        self.k_caches.iter().chain(&self.v_caches).map(|c| c.to_vec(Some(stream))).collect()
    }

    pub fn load_ring(&mut self, saved: &[Vec<f32>], stream: &GpuStream) -> Result<(), String> {
        for (c, saved) in self.k_caches.iter_mut().chain(&mut self.v_caches).zip(saved) {
            gpu::copy_prefix_h2d(c, saved, Some(stream))?;
        }
        stream.sync()
    }

    fn build(cfg: &DFlashConfig, positions: usize, ring: usize) -> Result<Self, String> {
        let m = cfg.block_size; // 16
        let h = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_ingest_batch = 64usize;
        let tap_dim = cfg.target_layers.len() * h;

        let mut k_caches = Vec::with_capacity(cfg.n_layer);
        let mut v_caches = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            k_caches.push(DeviceBuf::alloc(positions * kv_dim)?);
            v_caches.push(DeviceBuf::alloc(positions * kv_dim)?);
        }

        Ok(Self {
            checked: None,
            accepted: None,
            context_rows: DeviceBuf::alloc(16)?,
            context_pos: DeviceBuf::alloc(16)?,
            max_ingest_batch,
            host_x_tmp: Vec::with_capacity(h),
            taps_chunk: DeviceBuf::alloc(max_ingest_batch * tap_dim)?,
            df_ctx: DeviceBuf::alloc(max_ingest_batch * h)?,
            df_x: DeviceBuf::alloc(m * h)?,
            df_norm: DeviceBuf::alloc(m * h)?,
            df_delta: DeviceBuf::alloc(m * 1664)?,
            branch: DeviceBuf::alloc(m * h)?,
            q: DeviceBuf::alloc(m * q_dim)?,
            k: DeviceBuf::alloc(max_ingest_batch.max(m) * kv_dim)?,
            v: DeviceBuf::alloc(max_ingest_batch.max(m) * kv_dim)?,
            ffn_gate: DeviceBuf::alloc(m * cfg.n_ff)?,
            ffn_up: DeviceBuf::alloc(m * cfg.n_ff)?,
            x16: DeviceBuf::alloc(tap_dim.max(cfg.n_ff).max(q_dim) / 256 * gpu::X16_BYTES)?,
            logits: None,
            short_head: None,
            short: false,
            sel_gates: DeviceBuf::alloc(m * cfg.selector_rank)?,
            propose_pos: DeviceBuf::alloc(1)?,
            propose_graph: None,
            warmer: gpu::GlimmerWarmer::new(7 * cfg.n_layer + 3, 4)?,
            io: gpu::GlimmerStepIo::new(h, (m - 1) * (32 + cfg.selector_rank) + gpu::GlimmerShortHead::WORDS)?,
            unplanned: gpu::GlimmerWarmer::new(cfg.n_layer + 1, 1)?,
            propose_graph_key: (0, 0, 0),
            ring,
            k_caches,
            v_caches,
        })
    }
}

/// Standalone lossless n-gram SuffixDrafter (0-ms CPU lookup ahead of DFlash-2).
pub struct SuffixDrafter {
    hist: Vec<usize>,
    gen_start: usize,
    prompt_idx4: HashMap<[usize; 4], Vec<usize>>,
    gen_idx4: HashMap<[usize; 4], Vec<usize>>,
    gen_idx3: HashMap<[usize; 3], Vec<usize>>,
    miss_cooldown: usize,
}

impl SuffixDrafter {
    pub fn new(prompt: &[usize]) -> Self {
        let mut s = Self {
            hist: Vec::with_capacity(prompt.len() + 512),
            gen_start: prompt.len(),
            prompt_idx4: HashMap::new(),
            gen_idx4: HashMap::new(),
            gen_idx3: HashMap::new(),
            miss_cooldown: 0,
        };
        for &t in prompt {
            s.push(t, false);
        }
        s
    }

    pub fn push(&mut self, tok: usize, is_gen: bool) {
        let idx = self.hist.len();
        self.hist.push(tok);
        if idx >= 3 {
            let key4 = [self.hist[idx - 3], self.hist[idx - 2], self.hist[idx - 1], tok];
            let map = if is_gen { &mut self.gen_idx4 } else { &mut self.prompt_idx4 };
            let v = map.entry(key4).or_default();
            if v.len() >= 16 {
                v.remove(0);
            }
            v.push(idx);
        }
        if is_gen && idx >= 2 && idx >= self.gen_start + 2 {
            let key3 = [self.hist[idx - 2], self.hist[idx - 1], tok];
            let v = self.gen_idx3.entry(key3).or_default();
            if v.len() >= 16 {
                v.remove(0);
            }
            v.push(idx);
        }
    }

    pub fn note_outcome(&mut self, accepted: usize) {
        if accepted >= 1 {
            self.miss_cooldown = 0;
        } else {
            self.miss_cooldown = 2;
        }
    }

    pub fn tick_dflash(&mut self) {
        if self.miss_cooldown > 0 {
            self.miss_cooldown -= 1;
        }
    }

    /// Look up the most recent matching 4-gram (or 3-gram in generated text) and return
    /// up to `max_draft` continuation tokens.
    pub fn peek(&self, max_draft: usize) -> Option<Vec<usize>> {
        let n = self.hist.len();
        if n < 4 || max_draft == 0 {
            return None;
        }
        let key4 = [self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]];
        // Prefer generated 4-gram, then prompt 4-gram, then generated 3-gram (if not in cooldown)
        let min_len = max_draft.min(5);
        for occs in [self.gen_idx4.get(&key4), self.prompt_idx4.get(&key4)].into_iter().flatten() {
            for &pos in occs.iter().rev() {
                if pos + 1 < n {
                    let end = (pos + 1 + max_draft).min(n - 1);
                    if end >= pos + 1 + min_len {
                        return Some(self.hist[pos + 1..end].to_vec());
                    }
                }
            }
        }
        if self.miss_cooldown == 0 {
            let key3 = [self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]];
            if let Some(occs) = self.gen_idx3.get(&key3) {
                for &pos in occs.iter().rev() {
                    if pos + 1 < n {
                        let end = (pos + 1 + max_draft).min(n - 1);
                        if end >= pos + 1 + min_len {
                            return Some(self.hist[pos + 1..end].to_vec());
                        }
                    }
                }
            }
        }
        None
    }

    /// Look up the most recent earlier occurrence of the last `key_len`
    /// history tokens and return up to `max_draft` continuation tokens.  At
    /// least `min_draft` continuation tokens must be available before the
    /// current token.  Unlike `peek`, this has no generated 3-gram fallback;
    /// the Nano MTP path uses it to require a genuinely long suffix match.
    pub fn peek_long(
        &self,
        max_draft: usize,
        min_draft: usize,
        key_len: usize,
    ) -> Option<Vec<usize>> {
        self.find_long(max_draft, min_draft, key_len)
            .map(|r| self.hist[r].to_vec())
    }

    /// The history range that [`Self::peek_long`] would copy.
    pub fn find_long(
        &self,
        max_draft: usize,
        min_draft: usize,
        key_len: usize,
    ) -> Option<std::ops::Range<usize>> {
        let n = self.hist.len();
        if max_draft == 0 || min_draft == 0 || min_draft > max_draft || key_len < 2 {
            return None;
        }
        let max_pos = n.checked_sub(2 + min_draft)?;
        if n < key_len + 1 || max_pos < key_len - 1 {
            return None;
        }
        let key = &self.hist[n - key_len..n];
        (key_len - 1..=max_pos)
            .rev()
            .find(|&pos| &self.hist[pos + 1 - key_len..=pos] == key)
            .map(|pos| pos + 1..(pos + 1 + max_draft).min(n - 1))
    }

    /// Prompt tokens followed by generated tokens.
    pub fn history(&self) -> &[usize] {
        &self.hist
    }
}


#[cfg(test)]
mod tree_tests {
    use super::*;

    #[test]
    fn answers_of_the_last_check_raise_a_candidate() {
        let lp = log_softmax(&[2.0, 1.0, 0.0]);
        let plain = accept_lps(&[7, 8, 9], &lp, &lp, 5, 100, 2, None);
        assert!(plain[0] > plain[1] && plain[1] > plain[2]);
        assert!(plain.iter().map(|v| v.exp()).sum::<f32>() < 1.0);
        // The target said 9 after the token 5, and for position 102.
        let checked = CheckedTree { pos: 98, tokens: vec![4, 6, 3, 5], depths: vec![0, 1, 2, 3], answers: vec![1, 2, 3, 9] };
        let told = accept_lps(&[7, 8, 9], &lp, &lp, 5, 100, 2, Some(&checked));
        assert!(told[2] > told[0] && told[0] < plain[0]);
    }
}

#[cfg(test)]
mod suffix_tests {
    use super::SuffixDrafter;

    #[test]
    fn long_suffix_requires_the_full_key() {
        let mut s = SuffixDrafter::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(s.peek_long(3, 3, 8), Some(vec![9, 10, 11]));
        let mut short = SuffixDrafter::new(&[1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(short.peek_long(3, 3, 8), None);
    }
}
