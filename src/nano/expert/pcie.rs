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
//! The module is pure Rust with no external dependencies.

/// Number of layers with at least one miss between probe layers.
const PROBE_EVERY: u64 = 64;
/// Tolerance used when flooring the fractional accumulator.
const CREDIT_EPSILON: f64 = 1e-9;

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
            contended: false,
            stats: PcieShareStats::default(),
        }
    }

    /// Current PCIe share in percent.
    pub fn share_pct(&self) -> f64 {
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
        if self.fixed || self.contended || was_probe || missed == 0 {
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
}
