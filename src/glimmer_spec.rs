//! Glimmer-1.5 speculative draft handling: DFlash-2 proposals plus the n-gram
//! suffix cache.  The token loop lives in `engine::spec_decode`; this module
//! only implements the `Drafter` hooks and the GPU-specific target side
//! channel (DFlash taps).

use std::time::Instant;

use crate::dflash::{DFlashModel, DFlashState, SamProposal, SpecRoute, SpeculationGate, SuffixAutomaton};
use crate::engine::{pick_one, DraftTree, Drafter, Model, Select, SpecStats, VerifyBatch};
use crate::glimmer_gpu::GlimmerGpuSession;
use crate::glimmer_model::GlimmerModel;
use crate::gpu::{self, DeviceBuf};

/// The DFlash model, its per-conversation state, and the target-tap buffer.
pub struct DFlashRuntime {
    pub model: DFlashModel,
    pub state: DFlashState,
    pub taps: DeviceBuf<f32>,
}

/// Glimmer's `Drafter` implementation.  It owns the O(N) Suffix Automaton (SAM),
/// adaptive `SpeculationGate` (verify16 / verify32), the DFlash runtime,
/// teacher-forcing state, and the optional per-phase profiler.
pub struct GlimmerDrafter {
    use_suffix: bool,
    sam: SuffixAutomaton,
    gate: SpeculationGate,
    dflash: Option<DFlashRuntime>,
    teacher_force: Option<Vec<usize>>,
    suffix_rounds: usize,
    verify32_rounds: usize,
    last_route: SpecRoute,
    last_width: usize,
    last_match_len: usize,
    last_unanimous: bool,
    last_draft_len: usize,
    last_prop_ms: f64,
    last_ver_ms: f64,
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
        let sam_enabled = use_suffix
            || (dflash.is_some()
                && teacher_force.is_none()
                && std::env::var("SWIK_NO_SAM").map_or(true, |v| v != "1"));
        let sam = if sam_enabled {
            SuffixAutomaton::new(prompt, 16384)
        } else {
            SuffixAutomaton::new(&[], 0)
        };
        Self {
            use_suffix: sam_enabled,
            sam,
            gate: SpeculationGate::new(),
            dflash,
            teacher_force,
            suffix_rounds: 0,
            verify32_rounds: 0,
            last_route: SpecRoute::DFlash,
            last_width: 16,
            last_match_len: 0,
            last_unanimous: false,
            last_draft_len: 0,
            last_prop_ms: 0.0,
            last_ver_ms: 0.0,
            tf_idx: 0,
            tf_target_accepted: 0,
            profile,
            t_prop_s: 0.0,
            t_ver_s: 0.0,
            t_commit_s: 0.0,
            last_root_only: false,
        }
    }

    /// Hand the DFlash runtime back for the next request.
    pub fn take_dflash(&mut self) -> Option<DFlashRuntime> {
        self.dflash.take()
    }

    pub fn suffix_rounds(&self) -> usize {
        self.suffix_rounds
    }

    fn propose_dflash_maybe_extend<'m, 'g>(
        &mut self,
        model: &mut GlimmerModel<'m, 'g>,
        cur: usize,
        pos: usize,
        max_draft: usize,
        use_tree: bool,
        allow_wide: bool,
    ) -> Result<DraftTree, String> {
        let target = model.model;
        let stream = model.stream;
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| "dflash runtime missing".to_string())?;
        if !use_tree {
            let mut toks = df.model.propose(cur, pos, max_draft.min(15), target, &mut df.state, stream)?;
            if allow_wide && self.use_suffix && toks.len() == 15 && max_draft > 15 {
                let tail = self.sam.extend_prefix(&toks, (max_draft - 15).min(16));
                if !tail.tokens.is_empty() {
                    toks.extend_from_slice(&tail.tokens);
                    self.last_route = SpecRoute::DFlashExtended;
                    self.last_match_len = tail.match_len;
                    self.last_unanimous = true;
                }
            }
            return Ok(DraftTree::from_linear(cur, &toks));
        }

        let (mut tree, node_lps) =
            df.model.propose_tree_with_lps(cur, pos, max_draft.min(15), target, &mut df.state, stream)?;

        // Try extending the highest-probability deep leaf (depth >= 8) with a zero-cost
        // unanimous SAM tail up to 32 nodes (`verify32`).
        if allow_wide && self.use_suffix && max_draft > 15 && tree.tokens.len() == 16 {
            let expected_commits_16: f64 = node_lps.iter().map(|&lp| (lp as f64).exp()).sum();
            let mut best_leaf: Option<(usize, f64)> = None;
            for i in 1..tree.tokens.len() {
                if tree.depths[i] >= 8 {
                    let is_leaf = !(1..tree.tokens.len()).any(|j| tree.parents[j] == i as i32);
                    if is_leaf {
                        let p = (node_lps[i] as f64).exp();
                        if best_leaf.map_or(true, |(_, bp)| p > bp) {
                            best_leaf = Some((i, p));
                        }
                    }
                }
            }
            if let Some((leaf_idx, leaf_prob)) = best_leaf {
                let mut rev_path = Vec::with_capacity(16);
                let mut c = leaf_idx;
                while c > 0 {
                    rev_path.push(tree.tokens[c]);
                    c = tree.parents[c] as usize;
                }
                rev_path.reverse();
                let max_extra = (32 - tree.tokens.len()).min(max_draft.saturating_sub(tree.depths[leaf_idx] as usize));
                if max_extra > 0 {
                    let tail = self.sam.extend_prefix(&rev_path, max_extra);
                    if !tail.tokens.is_empty()
                        && self.gate.should_extend_tree_to_32(
                            expected_commits_16,
                            leaf_prob,
                            tail.tokens.len(),
                            allow_wide,
                        )
                    {
                        let mut parent = leaf_idx;
                        let mut depth = tree.depths[leaf_idx];
                        let mut mask = tree.masks[leaf_idx];
                        for &tok in &tail.tokens {
                            let idx = tree.tokens.len();
                            if idx >= 32 {
                                break;
                            }
                            depth += 1;
                            mask |= (1u32 << idx) as i32;
                            tree.tokens.push(tok);
                            tree.parents.push(parent as i32);
                            tree.depths.push(depth);
                            tree.masks.push(mask);
                            parent = idx;
                        }
                        self.last_route = SpecRoute::DFlashExtended;
                        self.last_match_len = tail.match_len;
                        self.last_unanimous = true;
                    }
                }
            }
        }
        Ok(tree)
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
            "[spec prof] avg/round: propose={:.2}ms verify={:.2}ms ingest={:.2}ms total={:.2}ms (v32={})",
            self.t_prop_s * 1000.0 / r,
            self.t_ver_s * 1000.0 / r,
            self.t_commit_s * 1000.0 / r,
            (self.t_prop_s + self.t_ver_s + self.t_commit_s) * 1000.0 / r,
            self.verify32_rounds,
        );
    }
}

impl<'m, 'g> Drafter<GlimmerModel<'m, 'g>> for GlimmerDrafter {
    fn on_token(&mut self, token: usize) {
        if self.use_suffix {
            self.sam.append(token);
        }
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
        session: &mut GlimmerGpuSession,
        cur: usize,
        pos: usize,
        max_draft: usize,
        linear_only: bool,
    ) -> Result<DraftTree, String> {
        let t0 = Instant::now();
        self.last_route = SpecRoute::DFlash;
        self.last_width = 16;
        self.last_match_len = 0;
        self.last_unanimous = false;
        self.last_root_only = false;
        let use_tree = !linear_only && self.teacher_force.is_none();

        let kv_cap = session.max_seq;
        let allow_wide = max_draft > 15
            && pos + 32 <= kv_cap
            && model.model.output_weight.is_interleaved
            && std::env::var_os("SWIK_VERIFY_FP16").is_none()
            && std::env::var("SWIK_NO_V32").map_or(true, |v| v != "1");
        let remaining = max_draft + 1;

        let sam_prop: SamProposal = if self.use_suffix {
            self.sam.propose(max_draft)
        } else {
            SamProposal::default()
        };

        let tree = if self.use_suffix
            && self.gate.prefer_sam(&sam_prop, self.dflash.is_some(), remaining, allow_wide)
        {
            let w = self.gate.choose_sam_width(&sam_prop, remaining, allow_wide);
            let take = sam_prop.tokens.len().min(w - 1).min(max_draft);
            self.last_route = SpecRoute::Sam;
            self.last_width = w;
            self.last_match_len = sam_prop.match_len;
            self.last_unanimous = sam_prop.support == sam_prop.total && sam_prop.total > 0;
            self.suffix_rounds += 1;
            let mut t = DraftTree::from_linear(cur, &sam_prop.tokens[..take]);
            // Pad SAM drafts up to 16 nodes when rem > 16 so they always hit the fast IU8 verify16 graph.
            if remaining > 16 && t.tokens.len() < 16 {
                while t.tokens.len() < 16 {
                    t.tokens.push(cur);
                    t.parents.push(-1);
                    t.depths.push(0);
                    t.masks.push(1);
                }
            }
            t
        } else if self.dflash.is_some() {
            self.propose_dflash_maybe_extend(model, cur, pos, max_draft, use_tree, allow_wide)?
        } else {
            DraftTree::from_linear(cur, &[])
        };

        self.last_draft_len = tree.tokens.len().saturating_sub(1);
        self.last_width = if tree.tokens.len() > 16 { 32 } else { 16 };
        if self.last_width == 32 {
            self.verify32_rounds += 1;
        }

        if self.profile {
            model.stream.sync()?;
        }
        let prop_s = t0.elapsed().as_secs_f64();
        self.last_prop_ms = prop_s * 1000.0;
        if self.profile {
            self.t_prop_s += prop_s;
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
            model.verify_tree_with_taps(session, tree, pos, &mut df.taps, &tap_layers)
        } else {
            let batch = VerifyBatch::from_tree(tree, pos);
            let outs = model.verify(session, &batch, Select::Greedy)?;
            outs.into_iter().map(pick_one).collect()
        };
        if self.profile && !root_only {
            model.stream.sync()?;
        }
        let ver_s = t0.elapsed().as_secs_f64();
        self.last_ver_ms = if root_only { 0.0 } else { ver_s * 1000.0 };
        if self.profile && !root_only {
            self.t_ver_s += ver_s;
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
            let is_contig = path.iter().enumerate().all(|(k, &s)| s == k as i32);
            if !is_contig {
                let tap_row_len = df.model.cfg.target_layers.len() * model.model.cfg.n_embd;
                gpu::compact_rows_f32(&mut df.taps, path, tap_row_len, Some(model.stream))?;
            }
            df.model
                .ingest_taps(&df.taps, n_commit, pos, &mut df.state, model.stream)?;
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
        if !self.last_root_only {
            self.gate.observe(
                self.last_route,
                self.last_width,
                self.last_match_len,
                self.last_unanimous,
                self.last_draft_len,
                n_accepted + 1,
                self.last_ver_ms,
                self.last_prop_ms,
            );
        }
    }
}
