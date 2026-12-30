//! Tokens that the sampler may still pick, chosen on the GPU.
//!
//! With min-p only tokens within a fixed distance of the best logit can be
//! drawn.  Sending just those replaces a copy and a scan of all 262,144 logits
//! per sampled row.

use std::ffi::c_void;

use crate::gpu::{self, DeviceBuf, GpuStream, HostPinnedBuf};

/// Most tokens listed per row.
const CAP: usize = 511;
/// `u32` words per row: the number found, their ids, an unused word, and their
/// logits as bits.
const ROW: usize = 2 * (CAP + 1);

pub struct Shortlist {
    dev: DeviceBuf<u32>,
    host: HostPinnedBuf,
}

impl Shortlist {
    pub fn new(rows: usize) -> Result<Self, String> {
        Ok(Self {
            dev: DeviceBuf::alloc(rows * ROW)?,
            host: HostPinnedBuf::alloc(rows * ROW * 4, false)?,
        })
    }

    /// List the tokens of each row that are at most `window` below its best
    /// token `best`, and queue their copy to the host.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &mut self,
        logits: &DeviceBuf<f32>,
        best: &DeviceBuf<i32>,
        rows: usize,
        n_vocab: usize,
        window: f32,
        stream: &GpuStream,
    ) -> Result<(), String> {
        gpu::shortlist_f32(logits, best, &mut self.dev, rows, n_vocab, CAP, window, Some(stream))?;
        gpu::memcpy_d2h_async(
            self.host.as_mut_ptr() as *mut c_void,
            self.dev.device_ptr(),
            rows * ROW * 4,
            Some(stream),
        )
    }

    /// Tokens and logits of a row, in no order.  `None` when there were more
    /// than fit.  The stream of the last `launch` must be synchronized.
    pub fn row(&self, row: usize) -> Option<Vec<(u32, f32)>> {
        if (row + 1) * ROW * 4 > self.host.len() {
            return None;
        }
        // SAFETY: the row lies inside the buffer, which is page-aligned, and
        // the caller has waited for the copy.
        parse(unsafe {
            std::slice::from_raw_parts((self.host.as_ptr() as *const u32).add(row * ROW), ROW)
        })
    }
}

fn parse(words: &[u32]) -> Option<Vec<(u32, f32)>> {
    let n = words[0] as usize;
    if n == 0 || n > CAP {
        return None;
    }
    let (ids, logits) = (&words[1..=n], &words[CAP + 1..]);
    Some(ids.iter().zip(logits).map(|(&id, &bits)| (id, f32::from_bits(bits))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_read_back_unless_they_overflowed() {
        let mut words = vec![0u32; ROW];
        assert_eq!(parse(&words), None);
        words[0] = 2;
        words[1..3].copy_from_slice(&[7, 9]);
        words[CAP + 1..CAP + 3].copy_from_slice(&[1.5f32.to_bits(), (-2.0f32).to_bits()]);
        assert_eq!(parse(&words), Some(vec![(7, 1.5), (9, -2.0)]));
        words[0] = CAP as u32;
        assert_eq!(parse(&words).unwrap().len(), CAP);
        words[0] += 1;
        assert_eq!(parse(&words), None);
    }

    #[test]
    fn gpu_lists_what_a_scan_finds() {
        let Ok(stream) = GpuStream::new() else {
            eprintln!("skipped: no GPU");
            return;
        };
        const N: usize = 5000;
        let mut values: Vec<f32> = (0..2 * N).map(|i| (i * 7919 % 4001) as f32 * 0.01).collect();
        // The second row has more candidates than fit.
        values[N..].fill(1.0);
        let mut logits = DeviceBuf::<f32>::alloc(2 * N).unwrap();
        logits.copy_from_host(&values, Some(&stream)).unwrap();
        let mut best = DeviceBuf::<i32>::alloc(2).unwrap();
        gpu::argmax_batch_f32(&logits, &mut best, 2, N, Some(&stream)).unwrap();
        let mut list = Shortlist::new(2).unwrap();
        list.launch(&logits, &best, 2, N, 0.5, &stream).unwrap();
        stream.sync().unwrap();
        let max = values[..N].iter().copied().fold(f32::MIN, f32::max);
        let want: Vec<(u32, f32)> = (0..N as u32)
            .map(|i| (i, values[i as usize]))
            .filter(|&(_, v)| v >= max - 0.5)
            .collect();
        let mut got = list.row(0).unwrap();
        got.sort_by_key(|&(id, _)| id);
        assert_eq!(got, want);
        assert_eq!(list.row(1), None);
    }
}
