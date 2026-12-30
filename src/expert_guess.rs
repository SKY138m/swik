//! Copies experts to VRAM before the target model asks for them.
//!
//! The experts that a drafted token will probably use are known from its last
//! appearance.  Those that are only in RAM are copied into spare slots on a
//! stream of their own while the MTP block drafts and while earlier layers are
//! verified.  A verification that needs such an expert reads it from the slot
//! instead of waiting for PCIe.  Wrong guesses cost only copies.

use std::collections::{BTreeSet, HashMap};

use crate::gpu::{DeviceBuf, GpuEvent, GpuStream};

struct Held {
    expert: usize,
    layer: u32,
    /// Last round that copied, expected or used it.
    round: u64,
    used: bool,
}

/// Which expert goes into which slot, and when.
pub struct GuessPlan {
    slots: Vec<Option<Held>>,
    held: HashMap<usize, usize>,
    /// Experts to copy, first layer first.
    wanted: BTreeSet<(u32, usize)>,
    round: u64,
    /// Decayed counts of copies and of those that were used.
    recent: (f64, f64),
    pub copied: u64,
    pub used: u64,
}

impl GuessPlan {
    const DECAY: f64 = 0.998;

    pub fn new(slots: usize) -> Self {
        Self {
            slots: (0..slots).map(|_| None).collect(),
            held: HashMap::new(),
            wanted: BTreeSet::new(),
            round: 0,
            recent: (0.0, 0.0),
            copied: 0,
            used: 0,
        }
    }

    /// A new round starts.  All GPU work of earlier rounds has ended.
    pub fn next_round(&mut self) {
        self.round += 1;
        self.wanted.clear();
    }

    pub fn want(&mut self, layer: u32, expert: usize) {
        match self.held.get(&expert) {
            Some(&slot) => {
                if let Some(h) = self.slots[slot].as_mut() {
                    h.round = self.round;
                }
            }
            None => {
                self.wanted.insert((layer, expert));
            }
        }
    }

    /// Enough copies are used to let them compete with those of known misses.
    pub fn trusted(&self) -> bool {
        self.recent.0 < 32.0 || self.recent.1 >= 0.4 * self.recent.0
    }

    /// The next copy, as (expert, slot).  `verifying` is the running layer:
    /// copies for it come too late, and slots of earlier layers are free again.
    pub fn next(
        &mut self,
        verifying: Option<u32>,
        copyable: impl Fn(usize) -> bool,
    ) -> Option<(usize, usize)> {
        while let Some(&(layer, expert)) = self.wanted.first() {
            if verifying.is_some_and(|v| layer <= v) || !copyable(expert) {
                self.wanted.pop_first();
                continue;
            }
            let round = self.round;
            let slot = (0..self.slots.len())
                .filter(|&i| {
                    self.slots[i].as_ref().is_none_or(|h| {
                        h.round < round || verifying.is_some_and(|v| h.layer < v)
                    })
                })
                .min_by_key(|&i| self.slots[i].as_ref().map_or((0, 0), |h| (h.round, h.layer)))?;
            self.wanted.pop_first();
            if let Some(old) = self.slots[slot].take() {
                self.held.remove(&old.expert);
            }
            self.slots[slot] = Some(Held { expert, layer, round, used: false });
            self.held.insert(expert, slot);
            self.recent = (self.recent.0 * Self::DECAY + 1.0, self.recent.1 * Self::DECAY);
            self.copied += 1;
            return Some((expert, slot));
        }
        None
    }

    pub fn holds(&self, expert: usize) -> Option<usize> {
        self.held.get(&expert).copied()
    }

    /// The slot of `expert`, which the running layer now reads.
    pub fn take(&mut self, expert: usize) -> Option<usize> {
        let slot = self.holds(expert)?;
        let h = self.slots[slot].as_mut()?;
        h.round = self.round;
        if !std::mem::replace(&mut h.used, true) {
            self.recent.1 += 1.0;
            self.used += 1;
        }
        Some(slot)
    }
}

/// VRAM slots for guessed experts and the stream that fills them.
pub struct GuessPool {
    pub plan: GuessPlan,
    pub stream: GpuStream,
    slots: DeviceBuf<u8>,
    stride: usize,
    done: Vec<GpuEvent>,
    copying: Vec<bool>,
}

impl GuessPool {
    pub fn new(slots: usize, stride: usize) -> Result<Self, String> {
        Ok(Self {
            plan: GuessPlan::new(slots),
            stream: GpuStream::new()?,
            slots: DeviceBuf::alloc(slots * stride)?,
            stride,
            done: (0..slots).map(|_| GpuEvent::new()).collect::<Result<_, _>>()?,
            copying: vec![false; slots],
        })
    }

    pub fn addr(&self, slot: usize) -> u64 {
        self.slots.device_ptr() as u64 + (slot * self.stride) as u64
    }

    /// The copy into `slot` was queued on [`Self::stream`].
    pub fn queued(&mut self, slot: usize) -> Result<(), String> {
        self.copying[slot] = true;
        self.done[slot].record(Some(&self.stream))
    }

    /// Copies that have not ended.
    pub fn running(&mut self) -> Result<usize, String> {
        let mut n = 0;
        for (copying, done) in self.copying.iter_mut().zip(&self.done) {
            *copying = *copying && !done.is_complete()?;
            n += usize::from(*copying);
        }
        Ok(n)
    }

    /// Address of a guessed expert.  Work queued on `stream` after this call
    /// starts when the copy has ended.
    pub fn take(&mut self, expert: usize, stream: &GpuStream) -> Result<Option<u64>, String> {
        let Some(slot) = self.plan.take(expert) else {
            return Ok(None);
        };
        if self.copying[slot] {
            self.done[slot].wait_on_stream(stream)?;
        }
        Ok(Some(self.addr(slot)))
    }

    /// Wait until no copy reads the RAM of `expert`.
    pub fn release_source(&mut self, expert: usize) {
        if let Some(slot) = self.plan.holds(expert)
            && self.copying[slot]
            && self.stream.sync().is_ok()
        {
            self.copying.fill(false);
        }
    }
}

impl Drop for GuessPool {
    fn drop(&mut self) {
        let _ = self.stream.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_go_in_layer_order_and_skip_what_is_too_late() {
        let mut p = GuessPlan::new(3);
        p.next_round();
        for (layer, expert) in [(5, 50), (2, 20), (3, 30), (3, 31), (6, 60)] {
            p.want(layer, expert);
        }
        assert_eq!(p.next(None, |_| true), Some((20, 0)));
        // Expert 30 is in VRAM by now, and layer 3 is running.
        assert_eq!(p.next(None, |e| e != 30), Some((31, 1)));
        assert_eq!(p.next(Some(3), |_| true), Some((50, 2)));
        // The slot of layer 2 may be reused, that of layer 3 may not.
        assert_eq!(p.take(31), Some(1));
        assert_eq!(p.next(Some(3), |_| true), Some((60, 0)));
        assert_eq!(p.holds(20), None);
        assert_eq!((p.copied, p.used), (4, 1));
    }

    #[test]
    fn slots_of_a_round_are_kept_until_the_next() {
        let mut p = GuessPlan::new(2);
        p.next_round();
        for expert in 1..=3 {
            p.want(1, expert);
        }
        assert_eq!(p.next(None, |_| true), Some((1, 0)));
        assert_eq!(p.next(None, |_| true), Some((2, 1)));
        assert_eq!(p.next(None, |_| true), None);
        p.next_round();
        // Expected again, so expert 2 goes first.
        p.want(1, 1);
        p.want(1, 4);
        assert_eq!(p.next(None, |_| true), Some((4, 1)));
        assert_eq!(p.take(1), Some(0));
        assert_eq!(p.take(2), None);
    }

    #[test]
    fn useless_guesses_lose_trust() {
        let mut p = GuessPlan::new(1);
        for expert in 0..40 {
            // A few copies say too little.
            assert!(p.trusted() || expert > 30);
            p.next_round();
            p.want(0, expert);
            assert!(p.next(None, |_| true).is_some());
        }
        assert!(!p.trusted());
        for expert in 100..200 {
            p.next_round();
            p.want(0, expert);
            p.next(None, |_| true);
            p.take(expert);
        }
        assert!(p.trusted());
    }
}
