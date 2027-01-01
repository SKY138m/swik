//! Model-independent interfaces and the greedy token loop.
//!
//! The GPU implementation lives in a separate feature-gated module; this
//! module is compiled without the `hip` feature so a fake model can exercise
//! the loop on a CPU-only machine.

/// Model families supported by the CLI, selected from the GGUF
/// `general.architecture` field.  Glimmer is the only family currently; the
/// enum is the single selection point for future models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Glimmer,
}

impl Architecture {
    pub fn from_name(arch: &str) -> Result<Self, String> {
        match arch {
            "muse-glimmer" | "muse_glimmer" => Ok(Self::Glimmer),
            _ => Err(format!("unsupported model architecture \"{arch}\": swik runs Muse Glimmer 1.5")),
        }
    }
}

/// What the caller wants back from a model step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    /// Return the greedy next token id; implementations may use a fused GPU
    /// argmax instead of materializing logits on the host.
    Greedy,
    /// Return full logits through `Out::Logits`.
    Logits,
}

/// Result of one model step.
#[derive(Clone, Debug)]
pub enum Out {
    Ids(Vec<u32>),
    Logits(Vec<f32>),
}

/// A model verifies a batch of candidate tokens: most often a draft tree.
#[derive(Clone, Debug)]
pub struct VerifyBatch {
    pub tokens: Vec<usize>,
    pub pos: usize,
    /// Optional per-token tree depth (for RoPE/causal masks).  `None` is a
    /// linear batch.
    pub depths: Option<Vec<i32>>,
    /// Optional ancestor bit masks for tree attention.
    pub masks: Option<Vec<i32>>,
}

impl VerifyBatch {
    /// A linear batch over the nodes of `tree` in tree order.
    pub fn from_tree(tree: &DraftTree, pos: usize) -> Self {
        Self {
            tokens: tree.tokens.clone(),
            pos,
            depths: Some(tree.depths.clone()),
            masks: Some(tree.masks.clone()),
        }
    }
}

/// A draft tree: node 0 is the current token and every other node names a
/// parent, so a model can build per-node positions and causal masks.  The
/// tree itself has no model-specific data.
#[derive(Clone, Debug)]
pub struct DraftTree {
    pub tokens: Vec<usize>,
    pub parents: Vec<i32>,
    pub depths: Vec<i32>,
    pub masks: Vec<i32>,
}

impl DraftTree {
    /// Root plus a linear chain of draft tokens.
    pub fn from_linear(anchor: usize, draft_toks: &[usize]) -> Self {
        let m = 1 + draft_toks.len();
        let mut tokens = Vec::with_capacity(m);
        let mut parents = Vec::with_capacity(m);
        let mut depths = Vec::with_capacity(m);
        let mut masks = Vec::with_capacity(m);
        tokens.push(anchor);
        parents.push(-1);
        depths.push(0);
        masks.push(1i32);
        for (i, &t) in draft_toks.iter().enumerate() {
            let idx = i + 1;
            tokens.push(t);
            parents.push(i as i32);
            depths.push(idx as i32);
            masks.push(masks[i] | ((1u32 << idx) as i32));
        }
        Self { tokens, parents, depths, masks }
    }

    /// Walk the tree greedily against target predictions `preds[0..M]`.
    /// Returns `(accepted_draft_tokens, accepted_node_indices_incl_root,
    /// bonus_token)`.
    pub fn walk_greedy(&self, preds: &[usize]) -> (Vec<usize>, Vec<i32>, usize) {
        let mut cur = 0usize;
        let mut acc_toks = Vec::new();
        let mut path = vec![0i32];
        loop {
            let want = preds[cur];
            let next_child = (1..self.tokens.len())
                .find(|&j| self.parents[j] == cur as i32 && self.tokens[j] == want);
            if let Some(child) = next_child {
                acc_toks.push(want);
                path.push(child as i32);
                cur = child;
            } else {
                return (acc_toks, path, want);
            }
        }
    }
}

/// Chooses tokens from a model result.  Greedy is the only sampler needed by
/// the trait keeps sampling out of the model.
pub trait Sampler {
    fn select(&self) -> Select;
    fn pick(&mut self, out: Out) -> Result<u32, String>;
}

#[derive(Default, Clone, Copy, Debug)]
pub struct GreedySampler;

impl Sampler for GreedySampler {
    fn select(&self) -> Select {
        Select::Greedy
    }

    fn pick(&mut self, out: Out) -> Result<u32, String> {
        match out {
            Out::Ids(ids) => ids.first().copied().ok_or_else(|| "model returned no ids".to_string()),
            Out::Logits(logits) => {
                let (idx, _) = logits
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .ok_or_else(|| "model returned no logits".to_string())?;
                Ok(idx as u32)
            }
        }
    }
}

/// A model owns its layer order and returns a new opaque session.  Session
/// state (KV and the current position) is kept by the caller; batches and
/// token loops are model independent.
pub trait Model {
    type Session;

    /// Create a new conversation.  The model owns the reusable workspace; a
    /// session holds only per-conversation state (KV and position).
    fn new_session(&mut self, max_seq: usize) -> Result<Self::Session, String>;

    /// Current KV length / next write position of a session.
    fn position(&self, session: &Self::Session) -> usize;

    /// Read prompt tokens (possibly in internally chosen chunks) and return
    /// the next-token distribution/id.
    fn prefill(
        &mut self,
        session: &mut Self::Session,
        tokens: &[usize],
        select: Select,
    ) -> Result<Out, String>;

    /// Run one token for decode.
    fn decode(
        &mut self,
        session: &mut Self::Session,
        token: usize,
        select: Select,
    ) -> Result<Out, String>;

    /// Verify several candidate tokens (a linear batch or a draft tree) and
    /// return one result per token, in order.
    fn verify(
        &mut self,
        session: &mut Self::Session,
        batch: &VerifyBatch,
        select: Select,
    ) -> Result<Vec<Out>, String>;

    /// Commit `n_commit` tokens; `path` is the accepted tree path.  The model
    /// decides how the KV cache is compacted.
    fn commit(
        &mut self,
        session: &mut Self::Session,
        pos: usize,
        n_commit: usize,
        path: &[i32],
    ) -> Result<(), String>;
}

/// Pick one token from a step result.
pub fn pick_one(out: Out) -> Result<usize, String> {
    let mut sampler = GreedySampler;
    sampler.pick(out).map(|v| v as usize)
}

/// A drafter proposes speculative trees for a model.  The generic loop only
/// calls these hooks; all target- or draft-specific machinery (suffix tables,
/// DFlash taps, teacher forcing) stays inside the implementation.
pub trait Drafter<M: Model> {
    /// Called for every token added to the generated output, in order.
    fn on_token(&mut self, _token: usize) {}

    /// Token used to anchor the first round.  Normal drafters return `first`;
    /// a teacher-forcing debug drafter may override it.
    fn initial_token(&mut self, first: usize) -> usize {
        first
    }

    /// Propose a tree anchored at `cur`; `tokens[0]` must equal `cur`.
    fn propose(
        &mut self,
        model: &mut M,
        session: &mut M::Session,
        cur: usize,
        pos: usize,
        max_draft: usize,
        linear_only: bool,
    ) -> Result<DraftTree, String>;

    /// Verify every tree node and return one greedy next-token id per node.
    fn verify(
        &mut self,
        model: &mut M,
        session: &mut M::Session,
        tree: &DraftTree,
        pos: usize,
    ) -> Result<Vec<usize>, String> {
        let batch = VerifyBatch::from_tree(tree, pos);
        let outs = model.verify(session, &batch, Select::Greedy)?;
        outs.into_iter().map(pick_one).collect()
    }

    /// Commit `n_commit` tokens along the accepted tree path.  The default goes
    /// through `Model::commit`; a drafter with a side-channel can compact it
    /// too.
    fn commit(
        &mut self,
        model: &mut M,
        session: &mut M::Session,
        pos: usize,
        n_commit: usize,
        path: &[i32],
    ) -> Result<(), String> {
        model.commit(session, pos, n_commit, path)
    }

    /// Choose accepted draft tokens and the bonus token from target ids.
    fn accept(&mut self, tree: &DraftTree, preds: &[usize]) -> (Vec<usize>, Vec<i32>, usize) {
        tree.walk_greedy(preds)
    }

    /// Called after a round with the number of accepted draft tokens.
    fn note_outcome(&mut self, _n_accepted: usize) {}
}

/// Counters shared by all drafters; target-specific counters stay in the
/// drafter.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    pub rounds: usize,
    pub accepted: usize,
    pub drafted: usize,
}

/// Generic speculative decode loop.  `first` is the token produced by the last
/// prefill step and is already part of the output.  The loop owns `generated`
/// and calls `on_token` for every token after `first`.
pub fn spec_decode<M: Model, D: Drafter<M>>(
    model: &mut M,
    session: &mut M::Session,
    drafter: &mut D,
    first: usize,
    max_tokens: usize,
    draft_k: usize,
    linear_only: bool,
    mut is_stop: impl FnMut(usize) -> bool,
    mut on_token: impl FnMut(usize),
) -> Result<(Vec<usize>, SpecStats), String> {
    let mut generated = Vec::with_capacity(max_tokens);
    if max_tokens == 0 {
        return Ok((generated, SpecStats::default()));
    }
    generated.push(first);
    drafter.on_token(first);
    let mut cur = drafter.initial_token(first);
    let mut stats = SpecStats::default();
    let mut pos = model.position(session);

    while generated.len() < max_tokens {
        let rem = max_tokens - generated.len();
        let max_d = rem.saturating_sub(1).min(draft_k).min(31);
        if max_d == 0 {
            // No room for drafts.  Verify the root alone, exactly like the old
            // loops; no commit is needed because generation ends here.
            let batch = VerifyBatch {
                tokens: vec![cur],
                pos,
                depths: None,
                masks: None,
            };
            let outs = model.verify(session, &batch, Select::Greedy)?;
            cur = pick_one(outs.into_iter().next().ok_or("verify returned no rows")?)?;
            generated.push(cur);
            on_token(cur);
            drafter.on_token(cur);
            break;
        }

        let tree = drafter.propose(model, session, cur, pos, max_d, linear_only)?;
        if tree.tokens.len() <= 1 {
            // The drafter found nothing.  Verify/commit the root alone and
            // continue; this is not counted as a draft round.
            let preds = drafter.verify(model, session, &tree, pos)?;
            let next = *preds.first().ok_or("verify returned no rows")?;
            drafter.commit(model, session, pos, 1, &[0])?;
            pos += 1;
            generated.push(next);
            cur = next;
            on_token(cur);
            drafter.on_token(cur);
            if is_stop(cur) {
                break;
            }
            continue;
        }

        let preds = drafter.verify(model, session, &tree, pos)?;
        let (acc_toks, acc_path, bonus) = drafter.accept(&tree, &preds);
        let n_acc = acc_toks.len();
        let n_commit = n_acc + 1;
        drafter.commit(model, session, pos, n_commit, &acc_path)?;
        drafter.note_outcome(n_acc);
        stats.rounds += 1;
        stats.accepted += n_acc;
        stats.drafted += tree.tokens.len() - 1;

        let mut hit_eos = false;
        for &t in &acc_toks {
            if generated.len() < max_tokens {
                generated.push(t);
                on_token(t);
                drafter.on_token(t);
                if is_stop(t) {
                    hit_eos = true;
                    break;
                }
            }
        }
        if !hit_eos && generated.len() < max_tokens {
            generated.push(bonus);
            on_token(bonus);
            drafter.on_token(bonus);
            if is_stop(bonus) {
                hit_eos = true;
            }
        }
        cur = bonus;
        pos += n_commit;
        if hit_eos {
            break;
        }
    }
    Ok((generated, stats))
}

/// Generic greedy decode loop.  `first` is the token produced by the last
/// prefill step and is already in `generated`; the callback is called for each
/// newly decoded token.  Stopping is decided by the caller's `is_stop`
/// closure and the maximum token count.
pub fn greedy_decode<M: Model>(
    model: &mut M,
    session: &mut M::Session,
    first: usize,
    max_tokens: usize,
    mut is_stop: impl FnMut(usize) -> bool,
    mut on_token: impl FnMut(usize),
) -> Result<Vec<usize>, String> {
    let mut generated = Vec::with_capacity(max_tokens);
    if max_tokens == 0 {
        return Ok(generated);
    }
    generated.push(first);
    // The caller decides whether a first token that is already EOS should stop
    // (main and glimmer_run historically differ for `--stop-eos`).  The loop
    // checks stopping on decoded tokens, matching the old decode loops.
    let mut cur = first;
    while generated.len() < max_tokens {
        let out = model.decode(session, cur, Select::Greedy)?;
        cur = pick_one(out)?;
        generated.push(cur);
        on_token(cur);
        if is_stop(cur) {
            break;
        }
    }
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU-only fake model: every token is `token + 1` and the KV/position is
    /// just a counter.  It proves the loop is independent of Glimmer/HIP.
    struct FakeModel {
        vocab: usize,
    }

    struct FakeSession {
        pos: usize,
        history: Vec<usize>,
    }

    impl Model for FakeModel {
        type Session = FakeSession;

        fn new_session(&mut self, max_seq: usize) -> Result<Self::Session, String> {
            Ok(FakeSession { pos: 0, history: Vec::with_capacity(max_seq) })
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
            session.history.extend_from_slice(tokens);
            session.pos += tokens.len();
            let next = tokens.last().copied().unwrap_or(0) + 1;
            self.emit(next, select)
        }

        fn decode(
            &mut self,
            session: &mut Self::Session,
            token: usize,
            select: Select,
        ) -> Result<Out, String> {
            session.history.push(token);
            session.pos += 1;
            self.emit(token + 1, select)
        }

        fn verify(
            &mut self,
            session: &mut Self::Session,
            batch: &VerifyBatch,
            select: Select,
        ) -> Result<Vec<Out>, String> {
            let mut out = Vec::with_capacity(batch.tokens.len());
            for &token in &batch.tokens {
                out.push(self.emit(token + 1, select)?);
            }
            // The fake model has no real KV to compact; advance only by the
            // caller's committed length.
            let _ = session;
            Ok(out)
        }

        fn commit(
            &mut self,
            session: &mut Self::Session,
            _pos: usize,
            n_commit: usize,
            _path: &[i32],
        ) -> Result<(), String> {
            session.history.truncate(session.history.len().saturating_sub(n_commit));
            Ok(())
        }
    }

    impl FakeModel {
        fn emit(&self, token: usize, select: Select) -> Result<Out, String> {
            match select {
                Select::Greedy => Ok(Out::Ids(vec![(token % self.vocab) as u32])),
                Select::Logits => {
                    let mut logits = vec![0.0f32; self.vocab];
                    logits[token % self.vocab] = 1.0;
                    Ok(Out::Logits(logits))
                }
            }
        }
    }

    #[test]
    fn fake_model_greedy_loop_is_gpu_free() {
        let mut model = FakeModel { vocab: 32 };
        let mut session = model.new_session(16).unwrap();
        let out = model.prefill(&mut session, &[1, 2, 3], Select::Greedy).unwrap();
        let first = pick_one(out).unwrap();
        assert_eq!(first, 4);
        let tokens = greedy_decode(&mut model, &mut session, first, 6, |t| t == 20, |_| {})
            .unwrap();
        assert_eq!(tokens, vec![4, 5, 6, 7, 8, 9]);
        assert_eq!(session.pos, 8);
        assert_eq!(session.history.len(), 8);
    }

    #[test]
    fn fake_model_stops_on_eos_and_limit() {
        let mut model = FakeModel { vocab: 32 };
        let mut session = model.new_session(16).unwrap();
        let first = pick_one(model.prefill(&mut session, &[9], Select::Greedy).unwrap()).unwrap();
        let tokens = greedy_decode(&mut model, &mut session, first, 10, |t| t == 12, |_| {})
            .unwrap();
        assert_eq!(tokens, vec![10, 11, 12]);
        let first = pick_one(model.prefill(&mut session, &[10], Select::Greedy).unwrap()).unwrap();
        let tokens = greedy_decode(&mut model, &mut session, first, 2, |_| false, |_| {})
            .unwrap();
        assert_eq!(tokens.len(), 2);
    }

    #[test]
    fn architecture_selection_uses_gguf_name() {
        assert_eq!(Architecture::from_name("muse-glimmer").unwrap(), Architecture::Glimmer);
        assert_eq!(Architecture::from_name("muse_glimmer").unwrap(), Architecture::Glimmer);
        assert!(Architecture::from_name("nemochonk").is_err());
    }

    #[test]
    fn greedy_sampler_reads_logits_too() {
        let mut sampler = GreedySampler;
        let picked = sampler.pick(Out::Logits(vec![0.1, 0.9, 0.2])).unwrap();
        assert_eq!(picked, 1);
    }

    // ---- GPU-free speculative-loop tests ---------------------------------

    /// Deterministic target: next token is `token + 1`, with a real position
    /// and history so verify/commit wiring can be observed without a GPU.
    struct FakeSpecModel {
        vocab: usize,
        verify_calls: usize,
        commit_calls: usize,
    }

    struct FakeSpecSession {
        pos: usize,
        history: Vec<usize>,
        pending: Vec<usize>,
        pending_pos: usize,
    }

    impl FakeSpecModel {
        fn new(vocab: usize) -> Self {
            Self { vocab, verify_calls: 0, commit_calls: 0 }
        }

        fn next(&self, token: usize) -> usize {
            (token + 1) % self.vocab
        }
    }

    impl Model for FakeSpecModel {
        type Session = FakeSpecSession;

        fn new_session(&mut self, max_seq: usize) -> Result<Self::Session, String> {
            Ok(FakeSpecSession {
                pos: 0,
                history: Vec::with_capacity(max_seq),
                pending: Vec::new(),
                pending_pos: 0,
            })
        }

        fn position(&self, session: &Self::Session) -> usize {
            session.pos
        }

        fn prefill(
            &mut self,
            session: &mut Self::Session,
            tokens: &[usize],
            _select: Select,
        ) -> Result<Out, String> {
            if tokens.is_empty() {
                return Err("prefill needs tokens".into());
            }
            session.history.extend_from_slice(tokens);
            session.pos += tokens.len();
            Ok(Out::Ids(vec![self.next(*tokens.last().unwrap()) as u32]))
        }

        fn decode(
            &mut self,
            session: &mut Self::Session,
            token: usize,
            _select: Select,
        ) -> Result<Out, String> {
            session.history.push(token);
            session.pos += 1;
            Ok(Out::Ids(vec![self.next(token) as u32]))
        }

        fn verify(
            &mut self,
            session: &mut Self::Session,
            batch: &VerifyBatch,
            _select: Select,
        ) -> Result<Vec<Out>, String> {
            self.verify_calls += 1;
            session.pending = batch.tokens.clone();
            session.pending_pos = batch.pos;
            Ok(batch
                .tokens
                .iter()
                .map(|&t| Out::Ids(vec![self.next(t) as u32]))
                .collect())
        }

        fn commit(
            &mut self,
            session: &mut Self::Session,
            pos: usize,
            n_commit: usize,
            path: &[i32],
        ) -> Result<(), String> {
            self.commit_calls += 1;
            if pos != session.pending_pos || n_commit != path.len() {
                return Err("fake commit does not match the verified batch".into());
            }
            for &idx in path {
                let tok = *session
                    .pending
                    .get(idx as usize)
                    .ok_or("fake commit path out of range")?;
                session.history.push(tok);
            }
            session.pos = pos + n_commit;
            Ok(())
        }
    }

    #[derive(Default)]
    struct FakeDrafter {
        plans: Vec<Vec<usize>>,
        next_plan: usize,
        tokens_seen: Vec<usize>,
        outcomes: Vec<usize>,
        linear_calls: Vec<bool>,
        initial_override: Option<usize>,
    }

    impl Drafter<FakeSpecModel> for FakeDrafter {
        fn on_token(&mut self, token: usize) {
            self.tokens_seen.push(token);
        }

        fn initial_token(&mut self, first: usize) -> usize {
            self.initial_override.unwrap_or(first)
        }

        fn propose(
            &mut self,
            _model: &mut FakeSpecModel,
            _session: &mut FakeSpecSession,
            cur: usize,
            _pos: usize,
            max_draft: usize,
            linear_only: bool,
        ) -> Result<DraftTree, String> {
            self.linear_calls.push(linear_only);
            let plan = self.plans.get(self.next_plan).cloned().unwrap_or_default();
            self.next_plan += 1;
            let plan: Vec<usize> = plan.into_iter().take(max_draft).collect();
            Ok(DraftTree::from_linear(cur, &plan))
        }

        fn note_outcome(&mut self, n_accepted: usize) {
            self.outcomes.push(n_accepted);
        }
    }

    fn fake_prompt() -> (FakeSpecModel, FakeSpecSession, usize) {
        let mut model = FakeSpecModel::new(100);
        let mut session = model.new_session(64).unwrap();
        let first = pick_one(model.prefill(&mut session, &[1, 2, 3], Select::Greedy).unwrap()).unwrap();
        assert_eq!(first, 4);
        (model, session, first)
    }

    #[test]
    fn fake_spec_loop_accepts_drafts_and_uses_verify_commit() {
        let (mut model, mut session, first) = fake_prompt();
        let mut drafter = FakeDrafter {
            plans: vec![vec![5, 6, 7], vec![9, 10, 11]],
            ..Default::default()
        };
        let (generated, stats) = spec_decode(
            &mut model,
            &mut session,
            &mut drafter,
            first,
            9,
            3,
            false,
            |_| false,
            |_| {},
        )
        .unwrap();
        assert_eq!(generated, vec![4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(stats.rounds, 2);
        assert_eq!(stats.accepted, 6);
        assert_eq!(stats.drafted, 6);
        // One tree verify and one commit per round, through the Model trait.
        assert_eq!(model.verify_calls, 2);
        assert_eq!(model.commit_calls, 2);
        assert_eq!(session.pos, 11);
        assert_eq!(session.history, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(drafter.outcomes, vec![3, 3]);
        assert_eq!(drafter.tokens_seen, generated);
        assert_eq!(drafter.linear_calls, vec![false, false]);
    }

    #[test]
    fn fake_spec_loop_counts_rejection_and_finishes_with_root_verify() {
        let (mut model, mut session, first) = fake_prompt();
        let mut drafter = FakeDrafter {
            plans: vec![vec![6]],
            ..Default::default()
        };
        let (generated, stats) = spec_decode(
            &mut model,
            &mut session,
            &mut drafter,
            first,
            3,
            2,
            false,
            |_| false,
            |_| {},
        )
        .unwrap();
        // The draft is rejected; the bonus token and one final root verify
        // produce the remaining output.
        assert_eq!(generated, vec![4, 5, 6]);
        assert_eq!(stats.rounds, 1);
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.drafted, 1);
        assert_eq!(drafter.outcomes, vec![0]);
        assert_eq!(model.verify_calls, 2);
        assert_eq!(model.commit_calls, 1);
        assert_eq!(session.pos, 4);
    }

    #[test]
    fn fake_spec_loop_fallback_root_does_not_count_a_round() {
        let (mut model, mut session, first) = fake_prompt();
        let mut drafter = FakeDrafter::default();
        let (generated, stats) = spec_decode(
            &mut model,
            &mut session,
            &mut drafter,
            first,
            3,
            2,
            true,
            |_| false,
            |_| {},
        )
        .unwrap();
        assert_eq!(generated, vec![4, 5, 6]);
        assert_eq!(stats.rounds, 0);
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.drafted, 0);
        assert!(drafter.outcomes.is_empty());
        assert_eq!(drafter.linear_calls, vec![true]);
        assert_eq!(model.verify_calls, 2);
        assert_eq!(model.commit_calls, 1);
    }

    #[test]
    fn fake_spec_loop_stops_on_eos_inside_accepted_tokens() {
        let (mut model, mut session, first) = fake_prompt();
        let mut drafter = FakeDrafter {
            plans: vec![vec![5, 6, 7]],
            ..Default::default()
        };
        let (generated, stats) = spec_decode(
            &mut model,
            &mut session,
            &mut drafter,
            first,
            20,
            3,
            false,
            |t| t == 6,
            |_| {},
        )
        .unwrap();
        assert_eq!(generated, vec![4, 5, 6]);
        assert_eq!(drafter.tokens_seen, vec![4, 5, 6]);
        assert_eq!(stats.rounds, 1);
        assert_eq!(stats.accepted, 3);
        assert_eq!(stats.drafted, 3);
        assert_eq!(model.commit_calls, 1);
        // All accepted nodes were committed even though emission stopped at EOS.
        assert_eq!(session.pos, 7);
    }

    #[test]
    fn fake_drafter_can_override_the_initial_anchor() {
        let (mut model, mut session, first) = fake_prompt();
        let mut drafter = FakeDrafter {
            initial_override: Some(10),
            ..Default::default()
        };
        let (generated, stats) = spec_decode(
            &mut model,
            &mut session,
            &mut drafter,
            first,
            2,
            3,
            false,
            |_| false,
            |_| {},
        )
        .unwrap();
        // The output still starts with the prefill token, but the root verify
        // used the drafter's anchor (10 -> 11).
        assert_eq!(generated, vec![4, 11]);
        assert_eq!(stats.rounds, 0);
        assert_eq!(drafter.tokens_seen, vec![4, 11]);
    }
}
