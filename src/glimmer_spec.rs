//! Glimmer-1.5 speculative draft handling: DFlash-2 proposals plus the n-gram
//! suffix cache.  The token loop lives in `engine::spec_decode`; this module
//! only implements the `Drafter` hooks and the GPU-specific target side
//! channel (DFlash taps).

use std::time::Instant;

use crate::dflash::{DFlashModel, DFlashState, SuffixDrafter};
use crate::engine::{pick_one, DraftTree, Drafter, Model, Select, SpecStats, VerifyBatch};
use crate::glimmer_gpu::GlimmerGpuSession;
use crate::glimmer_model::GlimmerModel;
use crate::gpu::{DeviceBuf, GpuStream};

/// The DFlash model, its per-conversation state, and the target-tap buffer.
pub struct DFlashRuntime {
    pub model: DFlashModel,
    pub state: DFlashState,
    pub taps: DeviceBuf<f32>,
}

/// Glimmer's `Drafter` implementation.  It owns the suffix cache, the DFlash
/// runtime, teacher-forcing state, and the optional per-phase profiler.
pub struct GlimmerDrafter {
    use_suffix: bool,
    suffix: SuffixDrafter,
    dflash: Option<DFlashRuntime>,
    teacher_force: Option<Vec<usize>>,
    suffix_rounds: usize,
    from_suffix: bool,
    tf_idx: usize,
    tf_target_accepted: usize,
    profile: bool,
    t_prop_s: f64,
    t_ver_s: f64,
    t_commit_s: f64,
    last_root_only: bool,
}

impl GlimmerDrafter {
    pub fn new(
        prompt: &[usize],
        use_suffix: bool,
        dflash: Option<DFlashRuntime>,
        teacher_force: Option<Vec<usize>>,
        profile: bool,
    ) -> Self {
        Self {
            use_suffix,
            suffix: SuffixDrafter::new(prompt),
            dflash,
            teacher_force,
            suffix_rounds: 0,
            from_suffix: false,
            tf_idx: 0,
            tf_target_accepted: 0,
            profile,
            t_prop_s: 0.0,
            t_ver_s: 0.0,
            t_commit_s: 0.0,
            last_root_only: false,
        }
    }

    /// Bring the KV cache of the DFlash model up to the last accepted token.
    pub fn flush(&mut self, stream: &GpuStream) -> Result<(), String> {
        let Some(df) = self.dflash.as_mut() else { return Ok(()) };
        df.model.flush_accepted(&mut df.taps, &mut df.state, stream)
    }

    /// Hand the DFlash runtime back for the next request.
    pub fn take_dflash(&mut self) -> Option<DFlashRuntime> {
        self.dflash.take()
    }

    pub fn suffix_rounds(&self) -> usize {
        self.suffix_rounds
    }

    fn propose_dflash<'m, 'g>(
        &mut self,
        model: &mut GlimmerModel<'m, 'g>,
        cur: usize,
        pos: usize,
        max_draft: usize,
        use_tree: bool,
    ) -> Result<DraftTree, String> {
        let target = model.model;
        let stream = model.stream;
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| "dflash runtime missing".to_string())?;
        if use_tree {
            df.model.propose_tree(cur, pos, max_draft, target, &df.taps, &mut df.state, stream)
        } else {
            let toks = df.model.propose(cur, pos, max_draft, target, &df.taps, &mut df.state, stream)?;
            Ok(DraftTree::from_linear(cur, &toks))
        }
    }

    /// Print the teacher-forcing debug counters (no-op when not forcing).
    pub fn print_teacher_force(&self, stats: &SpecStats, generated_len: usize) {
        if generated_len <= 1 || self.teacher_force.is_none() {
            return;
        }
        let avg_mtp = if stats.rounds > 0 {
            (stats.accepted + stats.rounds) as f32 / stats.rounds as f32
        } else {
            1.0
        };
        let tgt_mtp = if stats.rounds > 0 {
            (self.tf_target_accepted + stats.rounds) as f32 / stats.rounds as f32
        } else {
            1.0
        };
        eprintln!(
            "[teacher_force] rounds={} gt_acc={}/{} (gt_mtp={:.2}) tgt_acc={}/{} (tgt_mtp={:.2})",
            stats.rounds,
            stats.accepted,
            stats.drafted,
            avg_mtp,
            self.tf_target_accepted,
            stats.drafted,
            tgt_mtp
        );
    }

    /// Print per-round draft phase times (no-op unless SWIK_SPEC_PROF was set).
    pub fn print_profile(&self, stats: &SpecStats) {
        if !self.profile || stats.rounds == 0 {
            return;
        }
        let r = stats.rounds as f64;
        eprintln!(
            "[spec prof] avg/round: propose={:.2}ms verify={:.2}ms ingest={:.2}ms total={:.2}ms",
            self.t_prop_s * 1000.0 / r,
            self.t_ver_s * 1000.0 / r,
            self.t_commit_s * 1000.0 / r,
            (self.t_prop_s + self.t_ver_s + self.t_commit_s) * 1000.0 / r,
        );
    }
}

impl<'m, 'g> Drafter<GlimmerModel<'m, 'g>> for GlimmerDrafter {
    fn on_token(&mut self, token: usize) {
        self.suffix.push(token, true);
    }

    fn initial_token(&mut self, first: usize) -> usize {
        if let Some(ref tf) = self.teacher_force {
            if !tf.is_empty() {
                return tf[0];
            }
        }
        first
    }

    fn propose(
        &mut self,
        model: &mut GlimmerModel<'m, 'g>,
        _session: &mut GlimmerGpuSession,
        cur: usize,
        pos: usize,
        max_draft: usize,
        linear_only: bool,
    ) -> Result<DraftTree, String> {
        let t0 = Instant::now();
        self.from_suffix = false;
        self.last_root_only = false;
        let use_tree = !linear_only && self.teacher_force.is_none();

        let tree = if self.use_suffix {
            if let Some(stoks) = self.suffix.peek(max_draft) {
                self.from_suffix = true;
                self.suffix_rounds += 1;
                DraftTree::from_linear(cur, &stoks)
            } else if self.dflash.is_some() {
                self.suffix.tick_dflash();
                self.propose_dflash(model, cur, pos, max_draft, use_tree)?
            } else {
                DraftTree::from_linear(cur, &[])
            }
        } else if self.dflash.is_some() {
            self.propose_dflash(model, cur, pos, max_draft, use_tree)?
        } else {
            DraftTree::from_linear(cur, &[])
        };

        if self.profile {
            model.stream.sync()?;
            self.t_prop_s += t0.elapsed().as_secs_f64();
        }
        self.last_root_only = tree.tokens.len() <= 1;
        Ok(tree)
    }

    fn verify(
        &mut self,
        model: &mut GlimmerModel<'m, 'g>,
        session: &mut GlimmerGpuSession,
        tree: &DraftTree,
        pos: usize,
    ) -> Result<Vec<usize>, String> {
        let t0 = Instant::now();
        let root_only = tree.tokens.len() <= 1;
        let result = if let Some(df) = self.dflash.as_mut() {
            let tap_layers = df.model.cfg.target_layers.clone();
            df.model.flush_accepted(&mut df.taps, &mut df.state, model.stream)?;
            model.verify_tree_with_taps(session, tree, pos, &mut df.taps, &tap_layers)
        } else {
            let batch = VerifyBatch::from_tree(tree, pos);
            let outs = model.verify(session, &batch, Select::Greedy)?;
            outs.into_iter().map(pick_one).collect()
        };
        if let (Some(df), Ok(answers)) = (self.dflash.as_mut(), &result) {
            df.state.note_checked(tree, pos, answers);
        }
        if self.profile && !root_only {
            model.stream.sync()?;
            self.t_ver_s += t0.elapsed().as_secs_f64();
        }
        result
    }

    fn commit(
        &mut self,
        model: &mut GlimmerModel<'m, 'g>,
        session: &mut GlimmerGpuSession,
        pos: usize,
        n_commit: usize,
        path: &[i32],
    ) -> Result<(), String> {
        let t0 = Instant::now();
        model.commit(session, pos, n_commit, path)?;
        if let Some(df) = self.dflash.as_mut() {
            debug_assert_eq!(path.len(), n_commit);
            df.state.note_accepted(pos, path);
        }
        if self.profile && !self.last_root_only {
            model.stream.sync()?;
            self.t_commit_s += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    fn accept(&mut self, tree: &DraftTree, preds: &[usize]) -> (Vec<usize>, Vec<i32>, usize) {
        if let Some(ref tf) = self.teacher_force {
            let draft_toks = &tree.tokens[1..];
            let mut n_acc = 0usize;
            for i in 0..draft_toks.len() {
                if self.tf_idx + 1 + i < tf.len() && draft_toks[i] == tf[self.tf_idx + 1 + i] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            for i in 0..draft_toks.len() {
                if preds[i] == draft_toks[i] {
                    self.tf_target_accepted += 1;
                } else {
                    break;
                }
            }
            let path: Vec<i32> = (0..=(n_acc as i32)).collect();
            let acc = draft_toks[..n_acc].to_vec();
            let n_commit = n_acc + 1;
            let bonus = if self.tf_idx + n_commit < tf.len() {
                tf[self.tf_idx + n_commit]
            } else {
                preds[n_acc]
            };
            self.tf_idx += n_commit;
            (acc, path, bonus)
        } else {
            tree.walk_greedy(preds)
        }
    }

    fn note_outcome(&mut self, n_accepted: usize) {
        if self.from_suffix {
            self.suffix.note_outcome(n_accepted);
        }
    }
}
