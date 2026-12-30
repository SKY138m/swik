//! Adaptive PCIe share controller for CPU/GPU expert overlap.
//!
//! A token layer routes `missed` router-selected experts that are not in
//! VRAM to either the CPU or the GPU (over PCIe). [`PcieShareController`]
//! starts from a stored or explicit percentage, converts that percentage to
//! an integer number of experts per layer with a fractional accumulator,
//! and moves the share by one expert per layer according to which side
//! finished late. Every 64th layer with at least one miss is a probe layer
//! that forces one expert to the opposite side so both placements keep
//! being observed; probe feedback is not used for control.
//!
//! An optional per-missed-count mode keeps the four candidate shares (0,
//! 1/3, 2/3 and all) separately for each number of missed experts.  It
//! learns the layer time observed for each candidate, clamps scheduling
//! spikes to 0.5x..2x of the running mean, and switches only when another
//! candidate is more than 3% faster.  It also explores another candidate
//! periodically so a change in CPU load is eventually noticed.
//!
//! That mode is experimental.  Changing the CPU/GPU split can change greedy
//! answers because the current CPU and GPU expert paths are not bitwise
//! identical on every input, so the default stays the single adaptive share.
//!
//! The module is pure Rust with no external dependencies.

/// Number of layers with at least one miss between probe layers.
const PROBE_EVERY: u64 = 64;
/// Tolerance used when flooring the fractional accumulator.
const CREDIT_EPSILON: f64 = 1e-9;
/// Candidate PCIe shares tried for each missed-expert count.
pub const PCIE_MISS_SHARE_PCT: [f64; 4] = [0.0, 100.0 / 3.0, 200.0 / 3.0, 100.0];
/// Samples required before a missed-count bucket switches its candidate.
const MISS_MIN_SAMPLES: u64 = 4;
/// A candidate must be more than 3% faster than the current one to win.
const MISS_SWITCH_FACTOR: f64 = 0.97;
/// One non-current candidate is explored every this many bucket layers.
const MISS_EXPLORE_EVERY: u64 = 32;

/// One candidate's observations for a missed-expert count.
#[derive(Clone, Copy, Debug, Default)]
struct MissCandidate {
    samples: u64,
    mean_s: f64,
}

/// Per-missed-count choice state.
#[derive(Clone, Debug)]
struct MissBucket {
    chosen: usize,
    layers: u64,
    explore_cursor: usize,
    candidates: [MissCandidate; PCIE_MISS_SHARE_PCT.len()],
    credit: [f64; PCIE_MISS_SHARE_PCT.len()],
}

impl MissBucket {
    fn new(initial_pct: f64) -> Self {
        let chosen = PCIE_MISS_SHARE_PCT
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (initial_pct - **a)
                    .abs()
                    .partial_cmp(&(initial_pct - **b).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(index, _)| index)
            .unwrap_or(0);
        Self {
            chosen,
            layers: 0,
            explore_cursor: (chosen + 1) % PCIE_MISS_SHARE_PCT.len(),
            candidates: [MissCandidate::default(); PCIE_MISS_SHARE_PCT.len()],
            credit: [0.0; PCIE_MISS_SHARE_PCT.len()],
        }
    }

    fn under_sampled(&self) -> Option<usize> {
        let minimum = self.candidates.iter().map(|candidate| candidate.samples).min()?;
        if minimum >= MISS_MIN_SAMPLES {
            return None;
        }
        self.candidates
            .iter()
            .position(|candidate| candidate.samples == minimum)
    }

    /// Fastest candidate once every candidate has enough samples.
    fn best_candidate(&self) -> Option<usize> {
        if self.under_sampled().is_some() {
            return None;
        }
        let mut best = 0usize;
        for index in 1..self.candidates.len() {
            if self.candidates[index].mean_s < self.candidates[best].mean_s {
                best = index;
            }
        }
        Some(best)
    }
}

/// One missed-expert-count row of the learned share table.
#[derive(Clone, Debug)]
pub struct PcieMissRow {
    pub missed: usize,
    pub layers: u64,
    pub chosen: usize,
    /// `(samples, mean milliseconds)` for each candidate in
    /// [`PCIE_MISS_SHARE_PCT`] order.
    pub candidates: [(u64, Option<f64>); PCIE_MISS_SHARE_PCT.len()],
}

/// Counters describing a controller's decisions and feedback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcieShareStats {
    /// Number of `choose` calls, including layers with no miss.
    pub layers: u64,
    /// Total router-selected experts not already in VRAM.
    pub misses: u64,
    /// Experts sent to the GPU over PCIe.
    pub pcie_experts: u64,
    /// Experts kept on the CPU.
    pub cpu_experts: u64,
    /// Probe layers executed.
    pub probes: u64,
    /// Feedback updates that increased the PCIe share.
    pub increases: u64,
    /// Feedback updates that decreased the PCIe share.
    pub decreases: u64,
}

/// Adaptive PCIe/CPU split controller.
#[derive(Clone, Debug)]
pub struct PcieShareController {
    /// Current PCIe share in percent, always within 0.0..=100.0.
    share_pct: f64,
    /// When true, the share never moves and no probe layers are used.
    fixed: bool,
    /// Fractional expert credit carried to the next layer.
    credit: f64,
    /// Layers with at least one miss seen so far; drives probing.
    eligible_layers: u64,
    /// Whether the most recent `choose` call was a probe layer.
    last_was_probe: bool,
    /// Whether the optional per-missed-count mode is active.
    per_miss: bool,
    /// Per-missed-count buckets, indexed by the number of missed experts.
    buckets: Vec<MissBucket>,
    /// Candidate index selected by the most recent per-miss `choose`.
    last_candidate: usize,
    /// Missed count of the most recent per-miss `choose`.
    last_missed: usize,
    /// Temporary override while another process is using much of the CPU.
    /// The base adaptive share is frozen in this state.
    contended: bool,
    stats: PcieShareStats,
}

impl PcieShareController {
    /// Create a controller from the stored first-run value or an explicit
    /// override, clamped to 0..=100. `fixed` freezes the percentage (no
    /// adaptation and no exploration). In adaptive mode the value is the
    /// starting share.
    pub fn new(initial_pct: u32, fixed: bool) -> Self {
        PcieShareController {
            share_pct: initial_pct.min(100) as f64,
            fixed,
            credit: 0.0,
            eligible_layers: 0,
            last_was_probe: false,
            per_miss: false,
            buckets: Vec::new(),
            last_candidate: 0,
            last_missed: 0,
            contended: false,
            stats: PcieShareStats::default(),
        }
    }

    /// Create a controller that learns one of the four candidate shares for
    /// every missed-expert count up to `max_missed`.
    pub fn new_per_miss(initial_pct: u32, max_missed: usize) -> Self {
        let initial = initial_pct.min(100) as f64;
        let mut controller = Self::new(initial_pct, false);
        controller.per_miss = true;
        controller.buckets = (0..=max_missed)
            .map(|_| MissBucket::new(initial))
            .collect();
        controller
    }

    /// Whether the per-missed-count mode is active.
    pub fn is_per_miss(&self) -> bool {
        self.per_miss
    }

    /// Candidate index chosen by the most recent per-miss `choose` call.
    pub fn last_candidate(&self) -> usize {
        self.last_candidate
    }

    /// Missed count passed to the most recent per-miss `choose` call.
    pub fn last_missed(&self) -> usize {
        self.last_missed
    }

    /// Current PCIe share in percent.  In per-missed-count mode this is the
    /// layer-weighted share of the chosen candidates.
    pub fn share_pct(&self) -> f64 {
        if self.per_miss {
            let total: u64 = self.buckets.iter().map(|bucket| bucket.layers).sum();
            if total > 0 {
                let weighted: f64 = self
                    .buckets
                    .iter()
                    .map(|bucket| {
                        bucket.layers as f64 * PCIE_MISS_SHARE_PCT[bucket.chosen]
                    })
                    .sum();
                return weighted / total as f64;
            }
        }
        self.share_pct
    }

    /// Whether the percentage is frozen.
    pub fn is_fixed(&self) -> bool {
        self.fixed
    }

    /// Enable or disable the temporary "all misses to PCIe" override used
    /// while other programs are busy on the CPU.  The adaptive base share is
    /// not changed, so disabling the override returns to it.  Fixed mode
    /// ignores the override.
    pub fn set_contended(&mut self, contended: bool) {
        self.contended = !self.fixed && contended;
    }

    pub fn is_contended(&self) -> bool {
        self.contended
    }

    /// Whether the most recent [`Self::choose`] was a probe layer. A layer
    /// with `missed == 0` or a fixed controller never probes. `observe`
    /// does not change this flag.
    pub fn last_was_probe(&self) -> bool {
        self.last_was_probe
    }

    /// Choose how many of this layer's `missed` router-selected experts go
    /// to the GPU over PCIe; the rest stay on the CPU. The result is in
    /// `0..=missed`.
    ///
    /// The share is applied through a fractional accumulator that persists
    /// across calls, so 50% with one miss per layer sends one expert every
    /// other layer. In adaptive mode every 64th layer with at least one
    /// miss is a probe layer: the normal split is nudged by one expert to
    /// the opposite side (one fewer PCIe if it had at least one, otherwise
    /// one more). A probe changes only that layer's split; the accumulator
    /// still tracks the requested share, so probes do not bias it. Layers
    /// with `missed == 0` neither probe nor advance the probe clock.
    ///
    /// Updates the `layers`, `misses`, `pcie_experts`, `cpu_experts`, and
    /// `probes` counters. The probe flag for the matching [`Self::observe`]
    /// call is returned by [`Self::last_was_probe`].
    pub fn choose(&mut self, missed: usize) -> usize {
        if self.per_miss {
            return self.choose_per_miss(missed);
        }
        self.stats.layers += 1;
        self.stats.misses += missed as u64;
        if missed == 0 {
            self.last_was_probe = false;
            return 0;
        }

        self.eligible_layers += 1;
        let is_probe = !self.fixed
            && !self.contended
            && self.eligible_layers % PROBE_EVERY == 0;
        let normal = if self.contended {
            self.credit = 0.0;
            missed
        } else {
            self.normal_share(missed)
        };
        let pcie = if is_probe {
            Self::probe_split(normal, missed)
        } else {
            normal
        };

        if is_probe {
            self.stats.probes += 1;
        }
        self.stats.pcie_experts += pcie as u64;
        self.stats.cpu_experts += (missed - pcie) as u64;
        self.last_was_probe = is_probe;
        pcie
    }

    /// Feed back whether the CPU side finished after the GPU side for the
    /// layer just chosen: `cpu_late == true` means the CPU was late, so one
    /// expert moves from the CPU side to PCIe (`share += 100 / missed`).
    /// Otherwise, when at least one expert used PCIe, one expert moves the
    /// other way (`share -= 100 / missed`). The share is clamped to
    /// 0..=100.
    ///
    /// `was_probe` must be true for a probe layer; pass
    /// [`Self::last_was_probe`] from the preceding `choose`. Fixed mode,
    /// probe layers, and layers with `missed == 0` leave the share
    /// unchanged. Only an actual share move counts as an increase or
    /// decrease.
    pub fn observe(&mut self, missed: usize, pcie: usize, cpu_late: bool, was_probe: bool) {
        if self.fixed || self.contended || was_probe || missed == 0 || self.per_miss {
            return;
        }
        let step = 100.0 / missed as f64;
        if cpu_late {
            if pcie < missed {
                let new = (self.share_pct + step).min(100.0);
                if new > self.share_pct {
                    self.share_pct = new;
                    self.stats.increases += 1;
                    self.reset_credit_at_boundary();
                }
            }
        } else if pcie > 0 {
            let new = (self.share_pct - step).max(0.0);
            if new < self.share_pct {
                self.share_pct = new;
                self.stats.decreases += 1;
                self.reset_credit_at_boundary();
            }
        }
    }

    /// Per-missed-count selection.  Each bucket tries every candidate for
    /// `MISS_MIN_SAMPLES` layers, then uses the current winner and explores
    /// one other candidate every `MISS_EXPLORE_EVERY` layers.
    fn choose_per_miss(&mut self, missed: usize) -> usize {
        self.stats.layers += 1;
        self.stats.misses += missed as u64;
        self.last_missed = missed;
        if missed == 0 {
            self.last_candidate = 0;
            self.last_was_probe = false;
            return 0;
        }
        if self.buckets.len() <= missed {
            let initial = self.share_pct;
            while self.buckets.len() <= missed {
                self.buckets.push(MissBucket::new(initial));
            }
        }
        if self.contended {
            // The temporary all-PCIe override is not a learned candidate.
            self.last_candidate = PCIE_MISS_SHARE_PCT.len() - 1;
            self.last_was_probe = false;
            self.stats.pcie_experts += missed as u64;
            return missed;
        }
        let bucket = &mut self.buckets[missed];
        let next_layer = bucket.layers + 1;
        let (candidate, explore) = if let Some(index) = bucket.under_sampled() {
            (index, index != bucket.chosen)
        } else if next_layer % MISS_EXPLORE_EVERY == 0 {
            let mut index = bucket.explore_cursor;
            if index == bucket.chosen {
                index = (index + 1) % PCIE_MISS_SHARE_PCT.len();
            }
            bucket.explore_cursor = (index + 1) % PCIE_MISS_SHARE_PCT.len();
            (index, true)
        } else {
            (bucket.chosen, false)
        };
        bucket.layers = next_layer;
        let pcie = Self::take_candidate_share(
            PCIE_MISS_SHARE_PCT[candidate],
            missed,
            &mut bucket.credit[candidate],
        );
        self.last_candidate = candidate;
        self.last_was_probe = explore;
        if explore {
            self.stats.probes += 1;
        }
        self.stats.pcie_experts += pcie as u64;
        self.stats.cpu_experts += (missed - pcie) as u64;
        pcie
    }

    /// Record the layer time observed for one per-miss candidate.  The
    /// caller excludes layers whose interval includes token selection or a
    /// request wait.  Outliers are clamped to half or twice the candidate's
    /// running mean before the mean is updated.
    pub fn observe_time(&mut self, missed: usize, candidate: usize, time_s: f64) {
        if !self.per_miss
            || self.fixed
            || self.contended
            || missed == 0
            || candidate >= PCIE_MISS_SHARE_PCT.len()
            || !time_s.is_finite()
            || time_s <= 0.0
        {
            return;
        }
        if self.buckets.len() <= missed {
            let initial = self.share_pct;
            while self.buckets.len() <= missed {
                self.buckets.push(MissBucket::new(initial));
            }
        }
        let bucket = &mut self.buckets[missed];
        let entry = &mut bucket.candidates[candidate];
        if entry.samples == 0 {
            entry.mean_s = time_s;
        } else {
            let mean = entry.mean_s;
            let clamped = time_s.clamp(0.5 * mean, 2.0 * mean);
            entry.mean_s += (clamped - mean) / (entry.samples + 1) as f64;
        }
        entry.samples += 1;
        if let Some(best) = bucket.best_candidate() {
            let chosen = bucket.chosen;
            if best != chosen {
                let current = bucket.candidates[chosen];
                let best_mean = bucket.candidates[best].mean_s;
                if current.samples >= MISS_MIN_SAMPLES
                    && best_mean < current.mean_s * MISS_SWITCH_FACTOR
                {
                    let old_share = PCIE_MISS_SHARE_PCT[chosen];
                    bucket.chosen = best;
                    if PCIE_MISS_SHARE_PCT[best] > old_share {
                        self.stats.increases += 1;
                    } else {
                        self.stats.decreases += 1;
                    }
                }
            }
        }
    }

    /// Snapshot of the learned per-miss share table for diagnostics.
    pub fn miss_rows(&self) -> Vec<PcieMissRow> {
        self.buckets
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, bucket)| {
                bucket.layers > 0
                    || bucket
                        .candidates
                        .iter()
                        .any(|candidate| candidate.samples > 0)
            })
            .map(|(missed, bucket)| {
                let mut candidates = [(0u64, None); PCIE_MISS_SHARE_PCT.len()];
                for (index, candidate) in bucket.candidates.iter().enumerate() {
                    candidates[index] = (
                        candidate.samples,
                        (candidate.samples > 0).then_some(candidate.mean_s * 1e3),
                    );
                }
                PcieMissRow {
                    missed,
                    layers: bucket.layers,
                    chosen: bucket.chosen,
                    candidates,
                }
            })
            .collect()
    }

    fn take_candidate_share(share_pct: f64, missed: usize, credit: &mut f64) -> usize {
        if share_pct <= 0.0 {
            *credit = 0.0;
            return 0;
        }
        if share_pct >= 100.0 {
            *credit = 0.0;
            return missed;
        }
        *credit += share_pct / 100.0 * missed as f64;
        let mut take = (*credit + CREDIT_EPSILON).floor();
        if take < 0.0 {
            take = 0.0;
        }
        if take > missed as f64 {
            take = missed as f64;
        }
        *credit -= take;
        if credit.abs() < CREDIT_EPSILON {
            *credit = 0.0;
        }
        take as usize
    }

    /// Snapshot of the decision and feedback counters.
    pub fn stats(&self) -> PcieShareStats {
        self.stats
    }

    /// Convert the current share into an integer expert count, carrying the
    /// fractional remainder to the next layer. The accumulator is cleared
    /// at the 0/100 boundaries, where the count is exact every layer.
    fn normal_share(&mut self, missed: usize) -> usize {
        if self.share_pct <= 0.0 {
            self.credit = 0.0;
            return 0;
        }
        if self.share_pct >= 100.0 {
            self.credit = 0.0;
            return missed;
        }

        self.credit += self.share_pct / 100.0 * missed as f64;
        let mut take = (self.credit + CREDIT_EPSILON).floor();
        if take < 0.0 {
            take = 0.0;
        }
        if take > missed as f64 {
            take = missed as f64;
        }
        self.credit -= take;
        if self.credit.abs() < CREDIT_EPSILON {
            self.credit = 0.0;
        }
        take as usize
    }

    /// Drop stale fractional credit once the share reaches an exact
    /// boundary.
    fn reset_credit_at_boundary(&mut self) {
        if self.share_pct <= 0.0 || self.share_pct >= 100.0 {
            self.credit = 0.0;
        }
    }

    /// Move one expert to the opposite side of the normal split.
    fn probe_split(normal: usize, missed: usize) -> usize {
        if normal > 0 {
            normal - 1
        } else if normal < missed {
            normal + 1
        } else {
            normal
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_zero_never_sends_experts_over_pcie() {
        let mut c = PcieShareController::new(0, true);
        assert_eq!(c.share_pct(), 0.0);
        assert!(c.is_fixed());
        for missed in 0..=4 {
            assert_eq!(c.choose(missed), 0);
        }
        let s = c.stats();
        assert_eq!(s.layers, 5);
        assert_eq!(s.misses, 10);
        assert_eq!(s.pcie_experts, 0);
        assert_eq!(s.cpu_experts, 10);
        assert_eq!(s.probes, 0);

        // Feedback never moves a fixed controller.
        c.observe(4, 0, true, false);
        c.observe(4, 0, false, false);
        assert_eq!(c.share_pct(), 0.0);
        assert_eq!(c.stats().increases, 0);
        assert_eq!(c.stats().decreases, 0);
    }

    #[test]
    fn fixed_hundred_sends_every_missed_expert_over_pcie() {
        let mut c = PcieShareController::new(100, true);
        assert_eq!(c.share_pct(), 100.0);
        for missed in 0..=4 {
            assert_eq!(c.choose(missed), missed);
        }
        let s = c.stats();
        assert_eq!(s.layers, 5);
        assert_eq!(s.misses, 10);
        assert_eq!(s.pcie_experts, 10);
        assert_eq!(s.cpu_experts, 0);
        assert_eq!(s.probes, 0);

        c.observe(4, 4, false, false);
        assert_eq!(c.share_pct(), 100.0);
        assert_eq!(c.stats().decreases, 0);
    }

    #[test]
    fn fixed_fifty_alternates_the_split() {
        let mut c = PcieShareController::new(50, true);
        let mut total = 0;
        for i in 0..10 {
            let pcie = c.choose(1);
            // 50% with one miss per layer: 0, 1, 0, 1, ...
            assert_eq!(pcie, i % 2);
            total += pcie;
        }
        assert_eq!(total, 5);
        let s = c.stats();
        assert_eq!(s.layers, 10);
        assert_eq!(s.misses, 10);
        assert_eq!(s.pcie_experts, 5);
        assert_eq!(s.cpu_experts, 5);
        assert_eq!(s.probes, 0);
        assert!(!c.last_was_probe());
    }

    #[test]
    fn fractional_ratio_holds_over_many_layers() {
        // 33% of one expert per layer: 33 experts per 100 layers.
        let mut c = PcieShareController::new(33, true);
        let mut total = 0;
        for _ in 0..300 {
            total += c.choose(1);
        }
        assert_eq!(total, 99);
        assert_eq!(c.stats().pcie_experts, 99);
        assert_eq!(c.stats().cpu_experts, 201);

        // 25% of two experts per layer: 0.5 experts per layer.
        let mut c = PcieShareController::new(25, true);
        let mut total = 0;
        for _ in 0..40 {
            total += c.choose(2);
        }
        assert_eq!(total, 20);
    }

    #[test]
    fn adaptive_increases_one_expert_step_when_cpu_is_late() {
        // missed = 2: one expert is 50 percentage points.
        let mut c = PcieShareController::new(25, false);
        assert!(!c.is_fixed());
        assert_eq!(c.choose(2), 0);
        c.observe(2, 0, true, false);
        assert_eq!(c.share_pct(), 75.0);
        assert_eq!(c.stats().increases, 1);
        assert_eq!(c.stats().decreases, 0);

        // missed = 4: one expert is 25 percentage points.
        let mut c = PcieShareController::new(25, false);
        assert_eq!(c.choose(4), 1);
        c.observe(4, 1, true, false);
        assert_eq!(c.share_pct(), 50.0);
        assert_eq!(c.stats().increases, 1);
    }

    #[test]
    fn adaptive_decreases_one_expert_step_when_gpu_is_late() {
        // missed = 2: one expert is 50 percentage points.
        let mut c = PcieShareController::new(75, false);
        assert_eq!(c.choose(2), 1);
        c.observe(2, 1, false, false);
        assert_eq!(c.share_pct(), 25.0);
        assert_eq!(c.stats().increases, 0);
        assert_eq!(c.stats().decreases, 1);

        // missed = 4: one expert is 25 percentage points.
        let mut c = PcieShareController::new(75, false);
        assert_eq!(c.choose(4), 3);
        c.observe(4, 3, false, false);
        assert_eq!(c.share_pct(), 50.0);
        assert_eq!(c.stats().decreases, 1);
    }

    #[test]
    fn adaptive_share_clamps_at_zero_and_hundred() {
        // Increase clamps at 100: 90 + 25 -> 100, not 115.
        let mut c = PcieShareController::new(90, false);
        assert_eq!(c.choose(4), 3);
        c.observe(4, 3, true, false);
        assert_eq!(c.share_pct(), 100.0);
        assert_eq!(c.stats().increases, 1);
        // At 100% every expert goes to PCIe; there is no room to increase.
        assert_eq!(c.choose(4), 4);
        c.observe(4, 4, true, false);
        assert_eq!(c.share_pct(), 100.0);
        assert_eq!(c.stats().increases, 1);

        // Decrease clamps at 0: 10 - 25 -> 0, not -15. Accumulate credit
        // until the layer has one expert on PCIe and can be decreased.
        let mut c = PcieShareController::new(10, false);
        assert_eq!(c.choose(4), 0);
        assert_eq!(c.choose(4), 0);
        let pcie = c.choose(4);
        assert_eq!(pcie, 1);
        c.observe(4, pcie, false, false);
        assert_eq!(c.share_pct(), 0.0);
        assert_eq!(c.stats().decreases, 1);
        // At 0% nothing is on PCIe; there is no room to decrease.
        assert_eq!(c.choose(4), 0);
        c.observe(4, 0, false, false);
        assert_eq!(c.share_pct(), 0.0);
        assert_eq!(c.stats().decreases, 1);
    }

    #[test]
    fn observe_ignores_zero_miss_and_probe_layers() {
        let mut c = PcieShareController::new(50, false);
        c.observe(0, 0, true, false);
        assert_eq!(c.share_pct(), 50.0);
        assert_eq!(c.stats(), PcieShareStats::default());

        // A probe is for measurement, not control.
        c.observe(2, 0, true, true);
        assert_eq!(c.share_pct(), 50.0);
        assert_eq!(c.stats(), PcieShareStats::default());
    }

    #[test]
    fn probe_occurs_every_64th_layer_with_misses() {
        let mut c = PcieShareController::new(50, false);
        for layer in 1..=128 {
            // At 50% of two misses the normal split is one PCIe expert.
            let pcie = c.choose(2);
            let probe = c.last_was_probe();
            if layer % 64 == 0 {
                assert!(probe, "layer {layer} should be a probe");
                assert_eq!(pcie, 0, "probe takes one expert off PCIe");
            } else {
                assert!(!probe, "layer {layer} should not be a probe");
                assert_eq!(pcie, 1, "normal split at 50% of 2");
            }
        }
        let s = c.stats();
        assert_eq!(s.layers, 128);
        assert_eq!(s.misses, 256);
        assert_eq!(s.probes, 2);
        // Two probes moved one expert each from PCIe to the CPU.
        assert_eq!(s.pcie_experts, 126);
        assert_eq!(s.cpu_experts, 130);
    }

    #[test]
    fn probe_forces_one_expert_to_the_opposite_side() {
        // Normal split 0: the probe moves one expert to PCIe.
        let mut c = PcieShareController::new(0, false);
        for _ in 0..63 {
            assert_eq!(c.choose(2), 0);
            assert!(!c.last_was_probe());
        }
        assert_eq!(c.choose(2), 1);
        assert!(c.last_was_probe());
        assert_eq!(c.stats().probes, 1);
        assert_eq!(c.stats().pcie_experts, 1);

        // Normal split == missed: the probe moves one expert back to CPU.
        let mut c = PcieShareController::new(100, false);
        for _ in 0..63 {
            assert_eq!(c.choose(2), 2);
            assert!(!c.last_was_probe());
        }
        assert_eq!(c.choose(2), 1);
        assert!(c.last_was_probe());
        assert_eq!(c.stats().probes, 1);
        assert_eq!(c.stats().pcie_experts, 63 * 2 + 1);
        assert_eq!(c.stats().cpu_experts, 1);
    }

    #[test]
    fn zero_miss_layers_do_not_trigger_or_advance_probing() {
        let mut c = PcieShareController::new(50, false);
        // Only 63 layers with a miss so far.
        for _ in 0..63 {
            c.choose(1);
        }
        // Any number of miss-free layers must not probe or shift the count
        // of eligible layers.
        for _ in 0..10 {
            assert_eq!(c.choose(0), 0);
            assert!(!c.last_was_probe());
        }
        assert_eq!(c.stats().probes, 0);

        // The 64th layer with a miss is still the probe layer.
        let pcie = c.choose(1);
        assert!(c.last_was_probe());
        assert_eq!(pcie, 0);
        assert_eq!(c.stats().probes, 1);
        assert_eq!(c.stats().layers, 74);
        assert_eq!(c.stats().misses, 64);
    }

    #[test]
    fn probe_feedback_does_not_move_the_share() {
        let mut c = PcieShareController::new(50, false);
        for _ in 0..63 {
            c.choose(2);
        }
        let pcie = c.choose(2);
        let probe = c.last_was_probe();
        assert!(probe);
        assert_eq!(pcie, 0);
        // Even though the CPU was late, probe feedback is ignored.
        c.observe(2, pcie, true, probe);
        assert_eq!(c.share_pct(), 50.0);
        assert_eq!(c.stats().increases, 0);
        assert_eq!(c.stats().decreases, 0);
    }

    #[test]
    fn fixed_mode_does_not_probe_or_adapt() {
        let mut c = PcieShareController::new(50, true);
        let mut total = 0;
        for layer in 1..=200 {
            let pcie = c.choose(2);
            assert!(!c.last_was_probe(), "layer {layer}");
            assert_eq!(pcie, 1, "layer {layer}");
            total += pcie;
            c.observe(2, pcie, true, false);
            c.observe(2, pcie, false, false);
        }
        assert_eq!(total, 200);
        assert_eq!(c.share_pct(), 50.0);
        let s = c.stats();
        assert_eq!(s.probes, 0);
        assert_eq!(s.increases, 0);
        assert_eq!(s.decreases, 0);
        assert_eq!(s.layers, 200);
        assert_eq!(s.misses, 400);
    }

    #[test]
    fn stats_track_layers_experts_and_updates() {
        let mut c = PcieShareController::new(50, false);
        // Two layers with 2 misses: 1 PCIe and 1 CPU expert each.
        assert_eq!(c.choose(2), 1);
        assert_eq!(c.choose(2), 1);
        c.observe(2, 1, true, false); // 50 -> 100
        // A layer without misses still counts as a layer.
        assert_eq!(c.choose(0), 0);
        let s = c.stats();
        assert_eq!(s.layers, 3);
        assert_eq!(s.misses, 4);
        assert_eq!(s.pcie_experts, 2);
        assert_eq!(s.cpu_experts, 2);
        assert_eq!(s.probes, 0);
        assert_eq!(s.increases, 1);
        assert_eq!(s.decreases, 0);

        // At 100% a layer with 2 misses sends both experts over PCIe.
        assert_eq!(c.choose(2), 2);
        c.observe(2, 2, false, false); // 100 -> 50
        let s = c.stats();
        assert_eq!(s.layers, 4);
        assert_eq!(s.misses, 6);
        assert_eq!(s.pcie_experts, 4);
        assert_eq!(s.cpu_experts, 2);
        assert_eq!(s.probes, 0);
        assert_eq!(s.increases, 1);
        assert_eq!(s.decreases, 1);
        assert_eq!(c.share_pct(), 50.0);
    }

    #[test]
    fn initial_percentage_is_clamped_to_valid_range() {
        assert_eq!(PcieShareController::new(0, false).share_pct(), 0.0);
        assert_eq!(PcieShareController::new(150, false).share_pct(), 100.0);
        assert_eq!(PcieShareController::new(250, true).share_pct(), 100.0);
        assert_eq!(PcieShareController::new(42, true).share_pct(), 42.0);

        let mut c = PcieShareController::new(150, false);
        assert_eq!(c.choose(3), 3);
        let mut c = PcieShareController::new(150, true);
        assert_eq!(c.choose(3), 3);
    }

    #[test]
    fn contention_overrides_then_returns_to_the_base_share() {
        let mut c = PcieShareController::new(35, false);
        c.set_contended(true);
        assert!(c.is_contended());
        for missed in [1, 2, 4] {
            assert_eq!(c.choose(missed), missed);
        }
        // Feedback during contention must not move the base share.
        c.observe(4, 4, false, false);
        c.observe(4, 4, true, false);
        assert_eq!(c.share_pct(), 35.0);
        assert_eq!(c.stats().pcie_experts, 7);
        assert_eq!(c.stats().probes, 0);

        c.set_contended(false);
        assert!(!c.is_contended());
        // 35% of two misses is 0.7 -> this layer gets 0, credit carries 0.7.
        assert_eq!(c.choose(2), 0);
        assert_eq!(c.choose(2), 1);
        assert_eq!(c.share_pct(), 35.0);

        let mut fixed = PcieShareController::new(50, true);
        fixed.set_contended(true);
        assert!(!fixed.is_contended());
        assert_eq!(fixed.choose(2), 1);
    }

    #[test]
    fn per_miss_screening_then_switches_to_a_three_percent_faster_share() {
        let mut c = PcieShareController::new_per_miss(0, 5);
        let means = [1.0, 0.9, 0.8, 0.7];
        for step in 0..(MISS_MIN_SAMPLES as usize * PCIE_MISS_SHARE_PCT.len()) {
            c.choose(5);
            let candidate = c.last_candidate();
            assert_eq!(candidate, step % PCIE_MISS_SHARE_PCT.len());
            c.observe_time(5, candidate, means[candidate]);
        }
        let rows = c.miss_rows();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.missed, 5);
        assert_eq!(row.layers, 16);
        assert_eq!(row.chosen, 3);
        for candidate in 0..PCIE_MISS_SHARE_PCT.len() {
            assert_eq!(row.candidates[candidate].0, MISS_MIN_SAMPLES);
            let mean_ms = row.candidates[candidate].1.unwrap();
            assert!((mean_ms - means[candidate] * 1e3).abs() < 1e-9);
        }
        // The winner is 30% faster than the initial 0% choice.
        assert_eq!(c.choose(5), 5);
        assert_eq!(c.last_candidate(), 3);
        assert!(!c.last_was_probe());
        assert_eq!(c.stats().increases, 1);
    }

    #[test]
    fn per_miss_keeps_the_current_share_within_three_percent() {
        let mut c = PcieShareController::new_per_miss(0, 2);
        let means = [1.0, 0.975, 1.2, 1.1];
        for _ in 0..(MISS_MIN_SAMPLES as usize * PCIE_MISS_SHARE_PCT.len()) {
            c.choose(2);
            let candidate = c.last_candidate();
            c.observe_time(2, candidate, means[candidate]);
        }
        let row = &c.miss_rows()[0];
        assert_eq!(row.chosen, 0);
        assert_eq!(c.choose(2), 0);
        assert_eq!(c.last_candidate(), 0);
        assert_eq!(c.stats().increases, 0);
        assert_eq!(c.stats().decreases, 0);
    }

    #[test]
    fn per_miss_clamps_spikes_to_half_and_twice_the_running_mean() {
        let mut c = PcieShareController::new_per_miss(0, 1);
        c.observe_time(1, 0, 1.0);
        c.observe_time(1, 0, 10.0);
        // 10 s is clamped to 2 s: mean = (1 + 2) / 2 = 1.5 s.
        let mean_ms = c.miss_rows()[0].candidates[0].1.unwrap();
        assert!((mean_ms - 1_500.0).abs() < 1e-9);
        c.observe_time(1, 0, 0.001);
        // 0.001 s is clamped to 0.75 s: mean = 1.5 + (0.75 - 1.5) / 3.
        let mean_ms = c.miss_rows()[0].candidates[0].1.unwrap();
        assert!((mean_ms - 1_250.0).abs() < 1e-9);
        assert_eq!(c.miss_rows()[0].candidates[0].0, 3);
    }

    #[test]
    fn per_miss_explores_another_candidate_after_screening() {
        let mut c = PcieShareController::new_per_miss(0, 1);
        let means = [0.5, 1.0, 1.2, 1.3];
        for _ in 0..(MISS_MIN_SAMPLES as usize * PCIE_MISS_SHARE_PCT.len()) {
            c.choose(1);
            let candidate = c.last_candidate();
            c.observe_time(1, candidate, means[candidate]);
        }
        assert_eq!(c.miss_rows()[0].chosen, 0);
        for _ in 0..15 {
            assert_eq!(c.choose(1), 0);
            assert!(!c.last_was_probe());
        }
        assert_eq!(c.choose(1), 0);
        assert_eq!(c.last_candidate(), 1);
        assert!(c.last_was_probe());
    }

    #[test]
    fn per_miss_contention_does_not_count_or_train_a_candidate() {
        let mut c = PcieShareController::new_per_miss(0, 5);
        assert_eq!(c.choose(5), 0);
        c.observe_time(5, 0, 1.0);
        c.set_contended(true);
        assert_eq!(c.choose(5), 5);
        assert_eq!(c.last_candidate(), 3);
        assert_eq!(c.stats().probes, 0);
        c.observe_time(5, 3, 0.1);
        let row = &c.miss_rows()[0];
        assert_eq!(row.layers, 1);
        assert_eq!(row.candidates[0].0, 1);
        assert_eq!(row.candidates[3].0, 0);
        c.set_contended(false);
        // Candidate 1 (1/3 of five misses) sends one expert over PCIe first.
        assert_eq!(c.choose(5), 1);
        assert_eq!(c.last_candidate(), 1);
        assert_eq!(c.miss_rows()[0].layers, 2);
    }
}
