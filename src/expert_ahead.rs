//! Reads experts from the SSD before the target model asks for them.
//!
//! While the MTP block drafts, the tokens that the target will verify are
//! already known.  [`ExpertPredictor`] remembers which experts a token used
//! earlier in the conversation, and [`ReadAhead`] reads those that are neither
//! in RAM nor in VRAM on its own threads.  The verification copies finished
//! reads from memory.  Guesses never change which experts are used or kept.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// A map that forgets its oldest keys.
struct Recent<K, V> {
    map: HashMap<K, V>,
    order: VecDeque<K>,
    cap: usize,
}

impl<K: Hash + Eq + Copy, V> Recent<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap,
        }
    }

    fn insert(&mut self, key: K, value: V) {
        if self.map.insert(key, value).is_none() {
            self.order.push_back(key);
            if self.order.len() > self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
        }
    }
}

/// Experts used the last time a token was seen, looked up with the token
/// before it first and by the token alone otherwise.
pub struct ExpertPredictor {
    pairs: Recent<(u32, u32), Arc<[u32]>>,
    singles: Recent<u32, Arc<[u32]>>,
}

impl ExpertPredictor {
    /// About 1 KiB per remembered token.
    pub fn new(cap: usize) -> Self {
        Self {
            pairs: Recent::new(cap),
            singles: Recent::new(cap),
        }
    }

    pub fn learn(&mut self, prev: Option<u32>, token: u32, experts: Vec<u32>) {
        let experts: Arc<[u32]> = experts.into();
        if let Some(prev) = prev {
            self.pairs.insert((prev, token), Arc::clone(&experts));
        }
        self.singles.insert(token, experts);
    }

    pub fn predict(&self, prev: u32, token: u32) -> Option<Arc<[u32]>> {
        self.pairs
            .map
            .get(&(prev, token))
            .or_else(|| self.singles.map.get(&token))
            .cloned()
    }

    /// Wider candidate set for the env-gated route-prediction measurement:
    /// the union of the pair and singleton memories.  The predictor itself
    /// has no scores to expand a single prediction to 2k candidates.
    pub fn predict_wide(&self, prev: u32, token: u32) -> Option<Arc<[u32]>> {
        let mut out: Vec<u32> = Vec::new();
        if let Some(pair) = self.pairs.map.get(&(prev, token)) {
            out.extend_from_slice(pair);
        }
        if let Some(single) = self.singles.map.get(&token) {
            out.extend_from_slice(single);
        }
        if out.is_empty() {
            return None;
        }
        out.sort_unstable();
        out.dedup();
        Some(out.into())
    }
}

/// Reads `bytes` at a file offset; `None` when the read failed.
pub type ReadFn = Box<dyn FnMut(u64, usize) -> Option<Vec<u8>> + Send>;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AheadStats {
    /// Parts read ahead, and parts the verification then took.
    pub read: u64,
    pub used: u64,
}

#[derive(Default)]
struct State {
    queue: VecDeque<(u64, usize)>,
    queued_bytes: usize,
    reading: HashSet<u64>,
    ready: HashMap<u64, Vec<u8>>,
    /// Ready offsets, oldest first.
    order: VecDeque<u64>,
    ready_bytes: usize,
    shutdown: bool,
    stats: AheadStats,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
    budget: usize,
}

pub struct ReadAhead {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl ReadAhead {
    /// One thread per reader; at most about `budget` bytes are kept.
    pub fn new(readers: Vec<ReadFn>, budget: usize) -> Result<Self, String> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            done: Condvar::new(),
            budget,
        });
        let mut out = Self {
            shared: Arc::clone(&shared),
            workers: Vec::new(),
        };
        for reader in readers {
            let shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name("swik-ahead".into())
                .spawn(move || worker(&shared, reader))
                .map_err(|e| format!("spawn read-ahead worker: {e}"))?;
            out.workers.push(handle);
        }
        Ok(out)
    }

    /// Forget reads that have not started; they belonged to an older guess.
    pub fn cancel_queued(&self) {
        let mut st = self.shared.state.lock().unwrap();
        st.queue.clear();
        st.queued_bytes = 0;
    }

    /// Queue a part unless it is already here or on its way.
    pub fn submit(&self, offset: u64, bytes: usize) {
        let mut st = self.shared.state.lock().unwrap();
        if bytes == 0
            || st.queued_bytes + bytes > self.shared.budget
            || st.ready.contains_key(&offset)
            || st.reading.contains(&offset)
            || st.queue.iter().any(|&(o, _)| o == offset)
        {
            return;
        }
        st.queue.push_back((offset, bytes));
        st.queued_bytes += bytes;
        self.shared.wake.notify_one();
    }

    /// Copy the part at `offset` into `dst` if it was read ahead.  A read that
    /// is running is waited for; one that has not started is left to the caller.
    pub fn take(&self, offset: u64, dst: &mut [u8]) -> bool {
        let mut st = self.shared.state.lock().unwrap();
        while st.reading.contains(&offset) {
            st = self.shared.done.wait(st).unwrap();
        }
        if let Some(i) = st.queue.iter().position(|&(o, _)| o == offset) {
            if let Some((_, bytes)) = st.queue.remove(i) {
                st.queued_bytes -= bytes;
            }
        }
        let Some(data) = st.ready.remove(&offset) else {
            return false;
        };
        st.order.retain(|&o| o != offset);
        st.ready_bytes -= data.len();
        if data.len() != dst.len() {
            return false;
        }
        st.stats.used += 1;
        drop(st);
        dst.copy_from_slice(&data);
        true
    }

    pub fn stats(&self) -> AheadStats {
        self.shared.state.lock().unwrap().stats
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.state.lock() {
            st.shutdown = true;
        }
        self.shared.wake.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker(shared: &Shared, mut read: ReadFn) {
    let mut st = shared.state.lock().unwrap();
    loop {
        if st.shutdown {
            return;
        }
        let Some((offset, bytes)) = st.queue.pop_front() else {
            st = shared.wake.wait(st).unwrap();
            continue;
        };
        st.queued_bytes -= bytes;
        st.reading.insert(offset);
        while st.ready_bytes + bytes > shared.budget {
            let Some(old) = st.order.pop_front() else {
                break;
            };
            if let Some(data) = st.ready.remove(&old) {
                st.ready_bytes -= data.len();
            }
        }
        drop(st);
        let data = read(offset, bytes);
        st = shared.state.lock().unwrap();
        st.reading.remove(&offset);
        if let Some(data) = data {
            st.stats.read += 1;
            st.ready_bytes += data.len();
            st.order.push_back(offset);
            st.ready.insert(offset, data);
        }
        shared.done.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn predictor_prefers_the_pair_and_forgets_old_tokens() {
        let mut p = ExpertPredictor::new(2);
        p.learn(Some(1), 5, vec![10]);
        p.learn(Some(2), 5, vec![20]);
        assert_eq!(&p.predict(1, 5).unwrap()[..], [10]);
        assert_eq!(&p.predict(9, 5).unwrap()[..], [20]);
        assert!(p.predict(1, 6).is_none());
        p.learn(None, 6, vec![30]);
        p.learn(None, 7, vec![40]);
        // Only the pair still knows token 5.
        assert!(p.predict(9, 5).is_none());
        assert!(p.predict(2, 5).is_some());
    }

    /// A reader that waits for a permit before every read.
    fn gated() -> (mpsc::Sender<()>, mpsc::Receiver<u64>, ReadFn) {
        let (go, wait) = mpsc::channel::<()>();
        let (started, seen) = mpsc::channel();
        let read: ReadFn = Box::new(move |offset, bytes| {
            let _ = started.send(offset);
            wait.recv().ok()?;
            Some(vec![offset as u8; bytes])
        });
        (go, seen, read)
    }

    #[test]
    fn running_reads_are_waited_for_and_queued_ones_left_to_the_caller() {
        let (go, seen, read) = gated();
        let ahead = ReadAhead::new(vec![read], 1 << 20).unwrap();
        ahead.submit(7, 4);
        assert_eq!(seen.recv().unwrap(), 7);
        ahead.submit(8, 4);
        let mut dst = [0u8; 4];
        assert!(!ahead.take(8, &mut dst));
        go.send(()).unwrap();
        assert!(ahead.take(7, &mut dst));
        assert_eq!(dst, [7; 4]);
        assert!(!ahead.take(7, &mut dst));
        assert_eq!(ahead.stats(), AheadStats { read: 1, used: 1 });
        // Dropping the permits ends the reader even if a read is waiting.
        drop(go);
    }

    #[test]
    fn budget_and_cancel_limit_the_work() {
        let (go, seen, read) = gated();
        let ahead = ReadAhead::new(vec![read], 10).unwrap();
        ahead.submit(1, 6);
        assert_eq!(seen.recv().unwrap(), 1);
        ahead.submit(2, 6);
        ahead.submit(3, 6);
        go.send(()).unwrap();
        // Reading 2 pushes 1 out; 3 did not fit into the queue.
        assert_eq!(seen.recv().unwrap(), 2);
        go.send(()).unwrap();
        let mut dst = [0u8; 6];
        assert!(ahead.take(2, &mut dst));
        assert!(!ahead.take(1, &mut dst));
        assert!(!ahead.take(3, &mut dst));
        ahead.submit(4, 6);
        assert_eq!(seen.recv().unwrap(), 4);
        ahead.submit(5, 6);
        ahead.cancel_queued();
        go.send(()).unwrap();
        assert!(ahead.take(4, &mut dst));
        assert!(seen.try_recv().is_err());
        drop(go);
    }
}
