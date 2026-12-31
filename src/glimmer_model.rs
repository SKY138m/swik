//! Glimmer adapter for the model-independent `engine::Model` interface.

use crate::engine::{DraftTree, Model, Out, Select, VerifyBatch};
use crate::glimmer_gpu::{
    GlimmerGpuModel, GlimmerGpuRun, GlimmerGpuSession, GlimmerGpuWorkspace,
};
use crate::glimmer_spec::DFlashRuntime;
use crate::gpu::{self, DeviceBuf, GpuStream};

/// A borrowed Glimmer model, its stream, the prefill chunk size, and the
/// reusable workspace.  The workspace is independent of the conversation and
/// can serve several sessions created by `new_session`.
pub struct GlimmerModel<'m, 'g> {
    pub model: &'m GlimmerGpuModel<'g>,
    pub stream: &'m GpuStream,
    pub chunk: usize,
    pub work: GlimmerGpuWorkspace,
}

impl<'m, 'g> GlimmerModel<'m, 'g> {
    pub fn new(
        model: &'m GlimmerGpuModel<'g>,
        stream: &'m GpuStream,
        chunk: usize,
        work: GlimmerGpuWorkspace,
    ) -> Self {
        Self { model, stream, chunk: chunk.max(1), work }
    }

    /// Borrow one session together with this model's shared workspace.
    pub fn run<'s>(&'s mut self, session: &'s mut GlimmerGpuSession) -> GlimmerGpuRun<'s> {
        GlimmerGpuRun { session, work: &mut self.work }
    }

    /// Record what the session's first steps need, so that they are as fast as the
    /// later ones: the decode step, or with a drafter its rounds.
    pub fn prepare(&mut self, session: &mut GlimmerGpuSession, draft: Option<&mut DFlashRuntime>) -> Result<(), String> {
        let (model, stream) = (self.model, self.stream);
        let mut run = GlimmerGpuRun { session, work: &mut self.work };
        match draft {
            Some(d) => {
                model.prepare_verify(&mut run, Some((&mut d.taps, &d.model.cfg.target_layers)), stream)?;
                d.model.prepare(model, &d.taps, &mut d.state, stream)?;
                if run.session.pos == 0 {
                    // The first launch of a graph is slow; the prompt overwrites its rows.
                    let layers = &d.model.cfg.target_layers;
                    let tree = d.model.propose_tree(0, 0, 15, model, &d.taps, &mut d.state, stream)?;
                    model.forward_verify_tree(
                        &tree.tokens, &tree.depths, &tree.masks, 0, &mut run, stream, Some((&mut d.taps, layers)),
                    )?;
                }
                Ok(())
            }
            None if model.output_weight.for_draft() => model.prepare_verify(&mut run, None, stream),
            None => model.prepare_decode(&mut run, stream),
        }
    }

    /// Run one prefill chunk.  Used by callers that need DFlash taps,
    /// `max_layers`, or other GPU-specific prefill options.
    pub fn forward_chunk(
        &mut self,
        session: &mut GlimmerGpuSession,
        tokens: &[usize],
        pos: usize,
        compute_logits: bool,
        max_layers: Option<usize>,
        taps: Option<(&mut DeviceBuf<f32>, &[usize])>,
    ) -> Result<Option<usize>, String> {
        let model = self.model;
        let stream = self.stream;
        let mut run = GlimmerGpuRun { session, work: &mut self.work };
        model.forward_batch_with_taps(
            tokens,
            pos,
            &mut run,
            stream,
            compute_logits,
            max_layers,
            taps,
        )
    }

    /// Verify a draft tree while capturing target hidden states for DFlash.
    pub fn verify_tree_with_taps(
        &mut self,
        session: &mut GlimmerGpuSession,
        tree: &DraftTree,
        pos: usize,
        taps_buf: &mut DeviceBuf<f32>,
        tap_layers: &[usize],
    ) -> Result<Vec<usize>, String> {
        self.verify_tree_core(
            session,
            &tree.tokens,
            &tree.depths,
            &tree.masks,
            pos,
            Some((taps_buf, tap_layers)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_tree_core(
        &mut self,
        session: &mut GlimmerGpuSession,
        tokens: &[usize],
        depths: &[i32],
        masks: &[i32],
        pos: usize,
        taps: Option<(&mut DeviceBuf<f32>, &[usize])>,
    ) -> Result<Vec<usize>, String> {
        let model = self.model;
        let stream = self.stream;
        let mut run = GlimmerGpuRun { session, work: &mut self.work };
        model.forward_verify_tree(tokens, depths, masks, pos, &mut run, stream, taps)
    }

    /// Read `rows` rows from the logits buffer, applying the model's logit
    /// scale/softcap only when the producing path left it to the caller (the
    /// verify path and the decode graph both argue that softcap is monotonic).
    fn read_logits_rows(
        &mut self,
        rows: usize,
        from_verify: bool,
        apply_softcap: bool,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        if apply_softcap {
            let n = rows
                .checked_mul(cfg.n_vocab)
                .ok_or("logits row count overflow")?;
            if from_verify {
                gpu::logit_scale_softcap_f32(
                    &mut self.work.verify_logits,
                    n,
                    cfg.logit_scale,
                    cfg.logit_softcap,
                    Some(self.stream),
                )?;
            } else {
                gpu::logit_scale_softcap_f32(
                    &mut self.work.logits,
                    n,
                    cfg.logit_scale,
                    cfg.logit_softcap,
                    Some(self.stream),
                )?;
            }
        }
        if from_verify {
            let n = rows
                .checked_mul(cfg.n_vocab)
                .ok_or("logits row count overflow")?;
            self.work.verify_logits.to_vec_prefix(n, Some(self.stream))
        } else if rows == 1 {
            self.work.logits.to_vec(Some(self.stream))
        } else {
            Err("logits buffer holds only one prefill/decode row".into())
        }
    }
}

impl<'m, 'g> Model for GlimmerModel<'m, 'g> {
    type Session = GlimmerGpuSession;

    fn new_session(&mut self, max_seq: usize) -> Result<Self::Session, String> {
        GlimmerGpuSession::new(&self.model.cfg, max_seq)
    }

    fn position(&self, session: &Self::Session) -> usize {
        session.pos
    }

    fn prefill(
        &mut self,
        session: &mut Self::Session,
        tokens: &[usize],
        select: Select,
    ) -> Result<Out, String> {
        if tokens.is_empty() {
            return Err("prefill needs at least one token".into());
        }
        let mut pos = session.pos;
        let mut offset = 0usize;
        let mut next = None;
        let mut last_chunk_len = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.chunk).min(tokens.len());
            let is_last = end == tokens.len();
            let chunk_len = end - offset;
            if let Some(t) = self.forward_chunk(
                session,
                &tokens[offset..end],
                pos,
                is_last,
                None,
                None,
            )? {
                next = Some(t);
            }
            if is_last {
                last_chunk_len = chunk_len;
            }
            pos += chunk_len;
            offset = end;
        }
        session.pos = pos;
        match select {
            Select::Greedy => {
                let t = next.ok_or_else(|| "prefill produced no logits".to_string())?;
                Ok(Out::Ids(vec![t as u32]))
            }
            Select::Logits => {
                // A one-token chunk goes through verify (Tile16 path) or the
                // decode graph, both of which leave softcap to the caller.  A
                // multi-token chunk softcaps inside the batch path.
                let from_verify = last_chunk_len == 1 && self.model.output_weight.for_draft();
                let apply_softcap = last_chunk_len == 1;
                Ok(Out::Logits(self.read_logits_rows(1, from_verify, apply_softcap)?))
            }
        }
    }

    fn decode(
        &mut self,
        session: &mut Self::Session,
        token: usize,
        select: Select,
    ) -> Result<Out, String> {
        let pos = session.pos;
        let from_verify = self.model.output_weight.for_draft();
        let t = self
            .forward_chunk(session, &[token], pos, true, None, None)?
            .ok_or_else(|| "decode produced no logits".to_string())?;
        session.pos = pos + 1;
        match select {
            Select::Greedy => Ok(Out::Ids(vec![t as u32])),
            Select::Logits => Ok(Out::Logits(self.read_logits_rows(1, from_verify, true)?)),
        }
    }

    fn verify(
        &mut self,
        session: &mut Self::Session,
        batch: &VerifyBatch,
        select: Select,
    ) -> Result<Vec<Out>, String> {
        let m = batch.tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let (depths, masks) = match (&batch.depths, &batch.masks) {
            (Some(d), Some(k)) => (d.clone(), k.clone()),
            _ => (
                (0..m as i32).collect(),
                (0..m).map(|i| (1i32 << (i + 1)) - 1).collect(),
            ),
        };
        let preds = self.verify_tree_core(session, &batch.tokens, &depths, &masks, batch.pos, None)?;
        match select {
            Select::Greedy => Ok(preds.into_iter().map(|p| Out::Ids(vec![p as u32])).collect()),
            Select::Logits => {
                let flat = self.read_logits_rows(m, true, true)?;
                let nv = self.model.cfg.n_vocab;
                Ok((0..m)
                    .map(|i| Out::Logits(flat[i * nv..(i + 1) * nv].to_vec()))
                    .collect())
            }
        }
    }

    fn commit(
        &mut self,
        session: &mut Self::Session,
        pos: usize,
        n_commit: usize,
        path: &[i32],
    ) -> Result<(), String> {
        let model = self.model;
        let stream = self.stream;
        let mut run = GlimmerGpuRun { session, work: &mut self.work };
        model.compact_kv_path(pos, path, &mut run, stream)?;
        session.pos = pos + n_commit;
        Ok(())
    }
}
