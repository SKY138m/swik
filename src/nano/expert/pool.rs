//! CPU worker pool and topology for expert compute.
//!
//! The topology reader groups the online logical CPUs by the L3 cache they
//! share (one group per CCD on a Ryzen 5000) and orders each group so that
//! every physical core is represented once before any SMT sibling is used.
//! [`ExpertPool`] spawns a fixed set of persistent worker threads, pins each
//! one to a selected logical CPU, and hands out whole work items claimed from
//! a single atomic index (work stealing). An item is never split between
//! workers.
//!
//! The module has no external dependencies. OS-specific topology and affinity
//! calls live in `crate::platform`; Linux reads sysfs, Windows uses
//! `GetLogicalProcessorInformation` and `SetThreadGroupAffinity`.

use std::collections::HashSet;
#[cfg(not(windows))]
use std::collections::BTreeMap;
#[cfg(not(windows))]
use std::fs;
#[cfg(not(windows))]
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// How long a worker spins checking for a new generation after finishing a job
/// before it blocks on the condvar. Keeps short back-to-back jobs cheap without
/// burning a core while idle.
const SPIN_AFTER_JOB: Duration = Duration::from_micros(200);

/// One logical CPU group that shares an L3 cache (a CCD on a Ryzen 5000).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L3Group {
    /// Logical CPU ids (Linux sysfs ids or Windows processor numbers), in the
    /// order workers should prefer: one logical CPU per physical core first,
    /// then the SMT siblings of those cores. Sorted within each phase.
    pub cpus: Vec<usize>,
    /// Number of distinct physical cores represented by `cpus`.
    pub physical_cores: usize,
}

/// Detected CPU topology grouped by shared L3 cache.
#[derive(Clone, Debug)]
pub struct CpuTopology {
    /// Number of online logical CPUs.
    pub logical_cpus: usize,
    /// Number of distinct physical cores (distinct thread-sibling groups).
    pub physical_cores: usize,
    /// L3 groups ordered by their lowest logical CPU id.
    pub groups: Vec<L3Group>,
    /// `group_of_cpu[cpu]` is the index into `groups` that owns logical CPU
    /// `cpu`. This is a direct map indexed by logical CPU number, so its
    /// length is one past the highest online CPU id. On the usual dense
    /// `0..N` layout that equals `logical_cpus`; holes for offline ids are
    /// filled with `0` and must not be looked up.
    pub group_of_cpu: Vec<usize>,
}

impl CpuTopology {
    /// Detect the topology. Linux reads `/sys/devices/system/cpu`; Windows
    /// uses `crate::platform::cpu_topology_info`.
    ///
    /// Graceful fallback: if the OS topology is missing or unreadable, the CPU
    /// count comes from `available_parallelism` and all CPUs form one group.
    /// On Linux, if any online CPU lacks a level-3 cache description, all CPUs
    /// are placed in one group. A CPU without a readable
    /// `thread_siblings_list` is treated as its own physical core.
    pub fn detect() -> Self {
        #[cfg(windows)]
        {
            if let Some(info) = crate::platform::cpu_topology_info() {
                let mut groups: Vec<L3Group> = info
                    .groups
                    .into_iter()
                    .filter_map(|group| {
                        let mut cpus = group.cpus;
                        // Keep the platform's primary-core-first order; only
                        // remove duplicates.
                        let mut seen = HashSet::new();
                        cpus.retain(|&cpu| seen.insert(cpu));
                        if cpus.is_empty() {
                            return None;
                        }
                        Some(L3Group {
                            cpus,
                            physical_cores: group.physical_cores.max(1),
                        })
                    })
                    .collect();
                if groups.is_empty() {
                    let cpus: Vec<usize> = (0..info.logical_cpus).collect();
                    groups.push(L3Group {
                        cpus,
                        physical_cores: info.physical_cores.max(1),
                    });
                }
                let max_cpu = groups
                    .iter()
                    .flat_map(|group| group.cpus.iter().copied())
                    .max()
                    .unwrap_or(0);
                let mut group_of_cpu = vec![0usize; max_cpu.saturating_add(1)];
                for (group_index, group) in groups.iter().enumerate() {
                    for &cpu in &group.cpus {
                        if cpu < group_of_cpu.len() {
                            group_of_cpu[cpu] = group_index;
                        }
                    }
                }
                return Self {
                    logical_cpus: info.logical_cpus.max(1),
                    physical_cores: info.physical_cores.max(1),
                    groups,
                    group_of_cpu,
                };
            }
            return Self::fallback();
        }
        #[cfg(not(windows))]
        {
            Self::detect_sysfs()
        }
    }

    #[cfg(windows)]
    fn fallback() -> Self {
        let count = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let cpus: Vec<usize> = (0..count).collect();
        let groups = vec![L3Group {
            cpus: cpus.clone(),
            physical_cores: count,
        }];
        let group_of_cpu = vec![0usize; count];
        Self {
            logical_cpus: count,
            physical_cores: count,
            groups,
            group_of_cpu,
        }
    }

    #[cfg(not(windows))]
    fn detect_sysfs() -> Self {
        let mut online = read_cpu_list("/sys/devices/system/cpu/online");
        let sysfs_online = !online.is_empty();
        if !sysfs_online {
            let count = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .max(1);
            online = (0..count).collect();
        }
        let online_set: HashSet<usize> = online.iter().copied().collect();

        // Canonical physical-core id for every online logical CPU: the lowest
        // logical CPU in its thread-siblings list.
        let mut core_of: BTreeMap<usize, usize> = BTreeMap::new();
        for &cpu in &online {
            let core = match read_thread_siblings(cpu) {
                Some(siblings) => siblings.into_iter().min().unwrap_or(cpu),
                None => cpu,
            };
            core_of.insert(cpu, core);
        }
        let physical_cores = core_of
            .values()
            .copied()
            .collect::<HashSet<_>>()
            .len()
            .max(1);

        // L3 sharing per CPU. If any online CPU is missing its level-3 cache
        // description, collapse everything into one group rather than invent a
        // partial partition.
        let l3_sets: Vec<Option<Vec<usize>>> = if sysfs_online {
            online
                .iter()
                .map(|&cpu| {
                    read_l3_shared(cpu).map(|shared| {
                        let mut set: Vec<usize> = shared
                            .into_iter()
                            .filter(|c| online_set.contains(c))
                            .collect();
                        set.sort_unstable();
                        set.dedup();
                        set
                    })
                })
                .collect()
        } else {
            vec![None; online.len()]
        };
        let have_all_l3 = sysfs_online && l3_sets.iter().all(Option::is_some);

        let mut group_sets: Vec<Vec<usize>> = if have_all_l3 {
            let mut assigned: HashSet<usize> = HashSet::new();
            let mut sets: Vec<Vec<usize>> = Vec::new();
            for (idx, &cpu) in online.iter().enumerate() {
                if assigned.contains(&cpu) {
                    continue;
                }
                let mut members: Vec<usize> = l3_sets[idx]
                    .as_ref()
                    .map(|set| {
                        set.iter()
                            .copied()
                            .filter(|c| online_set.contains(c) && !assigned.contains(c))
                            .collect()
                    })
                    .unwrap_or_default();
                if !members.contains(&cpu) {
                    members.push(cpu);
                }
                members.sort_unstable();
                members.dedup();
                for &member in &members {
                    assigned.insert(member);
                }
                sets.push(members);
            }
            sets.sort_by_key(|members| members.first().copied().unwrap_or(usize::MAX));
            sets
        } else {
            vec![online.clone()]
        };
        if group_sets.is_empty() {
            group_sets.push(online.clone());
        }

        let mut groups: Vec<L3Group> = Vec::with_capacity(group_sets.len());
        for members in &group_sets {
            if members.is_empty() {
                continue;
            }
            let mut by_core: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for &cpu in members {
                let core = core_of.get(&cpu).copied().unwrap_or(cpu);
                by_core.entry(core).or_default().push(cpu);
            }
            let group_cores = by_core.len();
            let mut primary: Vec<usize> = Vec::with_capacity(group_cores);
            let mut smt: Vec<usize> = Vec::new();
            for cpus in by_core.values_mut() {
                cpus.sort_unstable();
                // The lowest logical CPU of the core is its primary phase.
                primary.push(cpus[0]);
                smt.extend_from_slice(&cpus[1..]);
            }
            primary.sort_unstable();
            smt.sort_unstable();
            primary.extend(smt);
            groups.push(L3Group {
                cpus: primary,
                physical_cores: group_cores,
            });
        }
        if groups.is_empty() {
            // `online` is non-empty, so this is only a defensive fallback.
            groups.push(L3Group {
                cpus: online.clone(),
                physical_cores: physical_cores.max(1),
            });
        }

        let max_cpu = online.iter().copied().max().unwrap_or(0);
        let mut group_of_cpu = vec![0usize; max_cpu.saturating_add(1)];
        for (group_index, group) in groups.iter().enumerate() {
            for &cpu in &group.cpus {
                if cpu < group_of_cpu.len() {
                    group_of_cpu[cpu] = group_index;
                }
            }
        }

        Self {
            logical_cpus: online.len(),
            physical_cores,
            groups,
            group_of_cpu,
        }
    }

    /// Return the logical CPUs for `threads` workers, spread evenly over L3
    /// groups and preferring one worker per physical core before SMT siblings.
    ///
    /// The result is a deterministic order: group 0's selected CPUs followed
    /// by group 1's, and so on, each group in its [`L3Group::cpus`] order.
    /// No logical CPU is returned twice; if `threads` exceeds `logical_cpus`
    /// only the existing logical CPUs are returned (`ExpertPool::new` rejects
    /// such a request).
    pub fn select_cpus(&self, threads: usize) -> Vec<usize> {
        if threads == 0 || self.groups.is_empty() {
            return Vec::new();
        }
        let capacity: usize = self.groups.iter().map(|group| group.cpus.len()).sum();
        let wanted = threads.min(capacity);
        let counts = allocate_group_slots(wanted, &self.groups);
        let mut selected = Vec::with_capacity(wanted);
        for (group, &count) in self.groups.iter().zip(counts.iter()) {
            let count = count.min(group.cpus.len());
            selected.extend_from_slice(&group.cpus[..count]);
        }
        selected
    }
}

/// Allocate `threads` worker slots over the groups proportionally to each
/// group's physical core count (D'Hondt style, deterministic).
///
/// A group receives its next slot when `weight / (assigned + 1)` is largest,
/// with ties going to the lower group index. This keeps equal-core groups
/// within one worker of each other and gives no group more than its physical
/// core count while `threads <= physical_cores`, so SMT siblings are only used
/// once every core has a worker. Groups never get more slots than CPUs.
fn allocate_group_slots(threads: usize, groups: &[L3Group]) -> Vec<usize> {
    let mut counts = vec![0usize; groups.len()];
    let weights: Vec<usize> = groups
        .iter()
        .map(|group| group.physical_cores.max(1))
        .collect();
    let capacity: usize = groups.iter().map(|group| group.cpus.len()).sum();
    let mut remaining = threads.min(capacity);
    while remaining > 0 {
        let mut best: Option<usize> = None;
        for index in 0..groups.len() {
            if counts[index] >= groups[index].cpus.len() {
                continue;
            }
            best = Some(match best {
                None => index,
                Some(current) => {
                    // weights[index] / (counts[index] + 1) compared without
                    // floating point; strict `>` keeps the lower index on ties.
                    let lhs = weights[index] * (counts[current] + 1);
                    let rhs = weights[current] * (counts[index] + 1);
                    if lhs > rhs { index } else { current }
                }
            });
        }
        let Some(best) = best else { break };
        counts[best] += 1;
        remaining -= 1;
    }
    counts
}

// ---------------------------------------------------------------------------
// sysfs parsing
// ---------------------------------------------------------------------------

#[cfg(not(windows))]
fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

/// Parse a Linux CPU list such as `0-5,12-17` into sorted, unique CPU ids.
/// Unparsable entries are ignored.
#[cfg(not(windows))]
fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            let (Ok(start), Ok(end)) = (
                start.trim().parse::<usize>(),
                end.trim().parse::<usize>(),
            ) else {
                continue;
            };
            // Guard against a garbage range in a corrupt sysfs file.
            if start > end || end - start > 1_000_000 {
                continue;
            }
            cpus.extend(start..=end);
        } else if let Ok(cpu) = part.parse::<usize>() {
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

#[cfg(not(windows))]
fn read_cpu_list(path: impl AsRef<Path>) -> Vec<usize> {
    read_trimmed(path)
        .map(|text| parse_cpu_list(&text))
        .unwrap_or_default()
}

#[cfg(not(windows))]
fn read_thread_siblings(cpu: usize) -> Option<Vec<usize>> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    let siblings = read_cpu_list(path);
    if siblings.is_empty() {
        None
    } else {
        Some(siblings)
    }
}

/// Read the shared-CPU list of `cpu`'s level-3 cache. The cache directory is
/// scanned rather than hardcoding `index3`, because the index can differ
/// between machines; a Unified level-3 cache is preferred when there are
/// several candidates.
#[cfg(not(windows))]
fn read_l3_shared(cpu: usize) -> Option<Vec<usize>> {
    let cache_dir = format!("/sys/devices/system/cpu/cpu{cpu}/cache");
    let entries = fs::read_dir(&cache_dir).ok()?;
    let mut candidates: Vec<(u8, String)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("index") {
            continue;
        }
        let dir = entry.path();
        if read_trimmed(dir.join("level")).as_deref() != Some("3") {
            continue;
        }
        let unified = read_trimmed(dir.join("type"))
            .map(|kind| kind.eq_ignore_ascii_case("Unified"))
            .unwrap_or(false);
        let priority = if unified { 0 } else { 1 };
        candidates.push((priority, dir.to_string_lossy().into_owned()));
    }
    candidates.sort();
    for (_, dir) in candidates {
        let shared = read_cpu_list(format!("{dir}/shared_cpu_list"));
        if !shared.is_empty() {
            return Some(shared);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Worker pool
// ---------------------------------------------------------------------------

/// One unit of work handed to the pool. A worker executes a whole item; items
/// are never split between workers. `worker` is the pool's worker index in
/// `0..threads`.
pub trait WorkItem: Sync {
    fn run(&self, worker: usize);
}

/// Type-erased job descriptor for one `ExpertPool::run` call.
struct Job {
    /// Pointer to the first element of the borrowed `&[W]` slice.
    items: *const (),
    len: usize,
    /// Monomorphized trampoline: items pointer, item index, worker index.
    run_one: unsafe fn(*const (), usize, usize),
    /// Next unclaimed item; workers claim with `fetch_add`.
    next: AtomicUsize,
}

// SAFETY: `items` points at a slice of `W: WorkItem` values that the caller
// keeps alive until `run` returns, and `run` blocks until every worker has
// finished the job. `W: Sync` makes shared references to items safe.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

unsafe fn run_item<W: WorkItem>(data: *const (), index: usize, worker: usize) {
    // SAFETY: `run` builds this trampoline from `items.as_ptr()` for the same
    // `W` and only calls it with `index < items.len()` while the slice is
    // alive (workers are joined before `run` returns).
    let item = unsafe { &*(data as *const W).add(index) };
    item.run(worker);
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "work item panicked".to_string()
    }
}

struct State {
    generation: u64,
    /// Workers that have not yet finished the current job.
    running: usize,
    job: Option<Arc<Job>>,
    shutdown: bool,
    panics: Vec<String>,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    /// Fast-path copy of `State::generation` for workers that spin briefly.
    generation: AtomicU64,
    shutdown: AtomicBool,
}

impl Shared {
    fn lock_state(&self) -> MutexGuard<'_, State> {
        // Work-item panics are caught before they can reach the state mutex;
        // recover from poisoning anyway instead of taking the pool down.
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

fn worker_main(
    shared: Arc<Shared>,
    worker: usize,
    cpu: usize,
    ready: std::sync::mpsc::Sender<bool>,
) {
    // Pin before reporting ready so `ExpertPool::new` only returns once every
    // worker has attempted to pin itself.
    let pinned = crate::platform::pin_current_thread(cpu).is_ok();
    let _ = ready.send(pinned);

    let mut seen_generation: u64 = 0;
    loop {
        // Wait for a job generation newer than the last one this worker ran.
        let job = {
            let mut state = shared.lock_state();
            loop {
                if state.shutdown {
                    return;
                }
                if state.generation != seen_generation {
                    seen_generation = state.generation;
                    break;
                }
                state = shared
                    .cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            state.job.clone()
        };
        let Some(job) = job else {
            // `run` installs the job before bumping the generation, so a
            // missing job means the generation is stale; wait again.
            continue;
        };

        let mut panics: Vec<String> = Vec::new();
        loop {
            let index = job.next.fetch_add(1, Ordering::Relaxed);
            if index >= job.len {
                break;
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: the job pointer and `run_one` came from the live
                // `&[W]` slice passed to `run`, which waits for this worker.
                unsafe { (job.run_one)(job.items, index, worker) }
            }));
            if let Err(payload) = outcome {
                panics.push(panic_payload_message(payload));
            }
        }

        // Publish completion under the same mutex `run` waits on. Locking
        // after all item writes gives `run` a happens-before edge.
        {
            let mut state = shared.lock_state();
            state.running = state.running.saturating_sub(1);
            state.panics.extend(panics);
            if state.running == 0 {
                shared.cv.notify_all();
            }
        }

        // Spin briefly so back-to-back jobs avoid a condvar wakeup, then block
        // in the wait loop above.
        let spin_start = Instant::now();
        while shared.generation.load(Ordering::Acquire) == seen_generation
            && !shared.shutdown.load(Ordering::Acquire)
            && spin_start.elapsed() < SPIN_AFTER_JOB
        {
            std::hint::spin_loop();
        }
    }
}

/// A persistent pool of CPU workers pinned to logical CPUs selected from the
/// detected topology.
///
/// Pinning is best effort: a platform affinity failure does not fail
/// [`ExpertPool::new`], the affected worker simply runs unpinned. Use
/// [`ExpertPool::pinned`] to check whether every worker pinned successfully.
pub struct ExpertPool {
    threads: usize,
    topology: CpuTopology,
    cpus: Vec<usize>,
    pinned: bool,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    /// Serializes `run`; only one job may be in flight at a time.
    submission: Mutex<()>,
}

impl ExpertPool {
    /// Spawn `threads` persistent worker threads, each pinned to one logical
    /// CPU chosen by the topology. Rejects 0 threads and more threads than
    /// online logical CPUs.
    pub fn new(threads: usize) -> Result<Self, String> {
        if threads == 0 {
            return Err("expert pool needs at least one worker".to_string());
        }
        let topology = CpuTopology::detect();
        if threads > topology.logical_cpus {
            return Err(format!(
                "expert pool requested {threads} threads but only {} logical CPUs are online",
                topology.logical_cpus
            ));
        }
        let cpus = topology.select_cpus(threads);
        if cpus.len() != threads {
            return Err(format!(
                "topology selected {} CPUs for {threads} workers",
                cpus.len()
            ));
        }

        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                generation: 0,
                running: 0,
                job: None,
                shutdown: false,
                panics: Vec::new(),
            }),
            cv: Condvar::new(),
            generation: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        });
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<bool>();
        let mut handles: Vec<JoinHandle<()>> = Vec::with_capacity(threads);
        for (worker, &cpu) in cpus.iter().enumerate() {
            let worker_shared = Arc::clone(&shared);
            let ready = ready_tx.clone();
            let spawned = thread::Builder::new()
                .name(format!("expert-pool-{worker}"))
                .spawn(move || worker_main(worker_shared, worker, cpu, ready));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    // Tear down the workers that did start before reporting.
                    shared.shutdown.store(true, Ordering::Release);
                    {
                        let mut state = shared.lock_state();
                        state.shutdown = true;
                    }
                    shared.cv.notify_all();
                    for handle in handles.drain(..) {
                        let _ = handle.join();
                    }
                    return Err(format!(
                        "failed to spawn expert pool worker {worker}: {error}"
                    ));
                }
            }
        }
        drop(ready_tx);

        let mut pinned = true;
        for _ in 0..threads {
            match ready_rx.recv() {
                Ok(true) => {}
                Ok(false) => pinned = false,
                Err(_) => {
                    // A worker exited before reporting ready.
                    shared.shutdown.store(true, Ordering::Release);
                    {
                        let mut state = shared.lock_state();
                        state.shutdown = true;
                    }
                    shared.cv.notify_all();
                    for handle in handles.drain(..) {
                        let _ = handle.join();
                    }
                    return Err("expert pool worker exited during startup".to_string());
                }
            }
        }

        Ok(Self {
            threads,
            topology,
            cpus,
            pinned,
            shared,
            handles,
            submission: Mutex::new(()),
        })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn topology(&self) -> &CpuTopology {
        &self.topology
    }

    /// Logical CPU each worker was asked to pin to, in worker-index order.
    pub fn worker_cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// True if every worker's platform affinity call succeeded. If false,
    /// the pool still works but at least one worker is not pinned.
    pub fn pinned(&self) -> bool {
        self.pinned
    }

    /// Run all items, each claimed whole by one worker (work stealing), and
    /// block until every item has completed. Returns an error if a work item
    /// panicked, or if another `run` call is already in progress on this pool
    /// (concurrent calls are rejected, not queued).
    ///
    /// All writes performed by items happen-before this method returns.
    pub fn run<W: WorkItem>(&self, items: &[W]) -> Result<(), String> {
        let submission = match self.submission.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return Err("expert pool run() is already in progress".to_string());
            }
        };
        if items.is_empty() {
            return Ok(());
        }

        let job = Arc::new(Job {
            items: items.as_ptr() as *const (),
            len: items.len(),
            run_one: run_item::<W>,
            next: AtomicUsize::new(0),
        });

        let mut state = self.shared.lock_state();
        if state.running != 0 || state.job.is_some() {
            return Err("expert pool has an active job".to_string());
        }
        state.panics.clear();
        state.job = Some(job);
        state.running = self.threads;
        state.generation = state.generation.wrapping_add(1);
        let generation = state.generation;
        self.shared.generation.store(generation, Ordering::Release);
        self.shared.cv.notify_all();

        while state.running > 0 {
            state = self
                .shared
                .cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        let panics = std::mem::take(&mut state.panics);
        state.job = None;
        drop(state);
        drop(submission);

        if panics.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "expert pool work item panicked: {}",
                panics.join("; ")
            ))
        }
    }
}

impl Drop for ExpertPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut state = self.shared.lock_state();
            state.shutdown = true;
        }
        self.shared.cv.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Keep tests usable on machines with fewer than four logical CPUs.
    fn test_threads() -> usize {
        CpuTopology::detect().logical_cpus.clamp(1, 4)
    }

    struct CounterItem<'a> {
        counts: &'a [AtomicUsize],
        index: usize,
    }

    impl WorkItem for CounterItem<'_> {
        fn run(&self, _worker: usize) {
            self.counts[self.index].fetch_add(1, Ordering::Relaxed);
        }
    }

    struct WorkerItem<'a> {
        worker_slots: &'a [AtomicU64],
        worker_counts: &'a [AtomicU64],
        outputs: &'a [AtomicU64],
        index: usize,
        value: u64,
    }

    impl WorkItem for WorkerItem<'_> {
        fn run(&self, worker: usize) {
            // 0 means "not run yet"; store worker + 1.
            self.worker_slots[self.index].store(worker as u64 + 1, Ordering::Relaxed);
            self.worker_counts[worker].fetch_add(1, Ordering::Relaxed);
            self.outputs[self.index].store(self.value, Ordering::Relaxed);
        }
    }

    struct NoopItem;

    impl WorkItem for NoopItem {
        fn run(&self, _worker: usize) {}
    }

    #[test]
    fn detects_host_topology_invariants() {
        let topology = CpuTopology::detect();
        println!(
            "detected topology: logical_cpus={}, physical_cores={}, group_of_cpu_len={}, groups={:?}",
            topology.logical_cpus,
            topology.physical_cores,
            topology.group_of_cpu.len(),
            topology.groups
        );

        assert!(topology.logical_cpus >= 1);
        assert!(topology.physical_cores >= 1);
        assert!(topology.physical_cores <= topology.logical_cpus);
        assert!(!topology.groups.is_empty());
        assert_eq!(
            topology.groups.iter().map(|g| g.cpus.len()).sum::<usize>(),
            topology.logical_cpus,
            "groups must partition the online logical CPUs"
        );
        // On real hardware a core's siblings share the same L3, so each core
        // is counted in exactly one group.
        assert_eq!(
            topology
                .groups
                .iter()
                .map(|g| g.physical_cores)
                .sum::<usize>(),
            topology.physical_cores,
            "sum of group core counts must equal the total core count"
        );

        let mut all: Vec<usize> = topology
            .groups
            .iter()
            .flat_map(|g| g.cpus.iter().copied())
            .collect();
        all.sort_unstable();
        let max_cpu = *all.last().expect("at least one CPU");
        let mut unique = all.clone();
        unique.dedup();
        assert_eq!(
            unique.len(),
            topology.logical_cpus,
            "every online logical CPU must appear exactly once"
        );
        assert!(
            topology.group_of_cpu.len() > max_cpu,
            "group_of_cpu must be a direct map covering the highest CPU id"
        );

        for (group_index, group) in topology.groups.iter().enumerate() {
            assert!(group.physical_cores >= 1);
            assert!(group.physical_cores <= group.cpus.len());
            let split = group.physical_cores.min(group.cpus.len());
            let primary = &group.cpus[..split];
            let smt = &group.cpus[split..];
            assert!(
                primary.windows(2).all(|pair| pair[0] < pair[1]),
                "primary CPUs sorted: {primary:?}"
            );
            assert!(
                smt.windows(2).all(|pair| pair[0] < pair[1]),
                "SMT CPUs sorted: {smt:?}"
            );
            for &cpu in &group.cpus {
                assert_eq!(
                    topology.group_of_cpu[cpu], group_index,
                    "group_of_cpu[{cpu}]"
                );
            }
        }

        if topology.logical_cpus == 24 && topology.physical_cores == 12 {
            assert_eq!(topology.groups.len(), 2);
            for group in &topology.groups {
                assert_eq!(group.physical_cores, 6);
                assert_eq!(group.cpus.len(), 12);
            }
            println!("host matches 2 L3 groups with 6 cores / 12 threads each");
        }
    }

    #[test]
    fn select_cpus_spreads_over_groups_and_cores() {
        let topology = CpuTopology::detect();
        let logical = topology.logical_cpus;
        let physical = topology.physical_cores;
        println!(
            "select_cpus over {} logical / {} physical cores, {} groups",
            logical,
            physical,
            topology.groups.len()
        );

        assert!(topology.select_cpus(0).is_empty());

        for threads in 1..=logical {
            let selected = topology.select_cpus(threads);
            assert_eq!(selected.len(), threads, "threads={threads}");
            let mut sorted = selected.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(
                sorted.len(),
                threads,
                "threads={threads} selected duplicate CPU: {selected:?}"
            );
            assert_eq!(
                selected,
                topology.select_cpus(threads),
                "deterministic for threads={threads}"
            );

            let mut counts = vec![0usize; topology.groups.len()];
            for &cpu in &selected {
                let group_index = topology.group_of_cpu[cpu];
                counts[group_index] += 1;
            }
            for (group_index, group) in topology.groups.iter().enumerate() {
                let count = counts[group_index];
                assert!(count <= group.cpus.len());
                // Each group must pick a prefix of its preference order.
                let taken: Vec<usize> = selected
                    .iter()
                    .copied()
                    .filter(|&cpu| topology.group_of_cpu[cpu] == group_index)
                    .collect();
                assert_eq!(
                    taken,
                    group.cpus[..count].to_vec(),
                    "threads={threads} group {group_index} must take its preference prefix"
                );
            }

            if threads <= physical {
                // SMT siblings must not be used while physical cores remain.
                for (group_index, group) in topology.groups.iter().enumerate() {
                    assert!(
                        counts[group_index] <= group.physical_cores,
                        "threads={threads} group {group_index} used SMT siblings before all cores: {counts:?}"
                    );
                }
            }

            let equal_weights = topology
                .groups
                .windows(2)
                .all(|pair| pair[0].physical_cores == pair[1].physical_cores);
            if equal_weights && !counts.is_empty() {
                let max = counts.iter().copied().max().unwrap_or(0);
                let min = counts.iter().copied().min().unwrap_or(0);
                assert!(
                    max - min <= 1,
                    "threads={threads} groups not evenly balanced: {counts:?}"
                );
            }
        }

        // More threads than logical CPUs: return what exists, without repeats.
        let overflow = topology.select_cpus(logical + 17);
        assert_eq!(overflow.len(), logical);
        let mut sorted = overflow.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), logical);

        if logical == 24 && physical == 12 && topology.groups.len() == 2 {
            let eleven = topology.select_cpus(11);
            let eight = topology.select_cpus(8);
            println!("select_cpus(11) = {eleven:?}");
            println!("select_cpus(8)  = {eight:?}");
            let per_group = |selection: &[usize]| -> Vec<usize> {
                topology
                    .groups
                    .iter()
                    .enumerate()
                    .map(|(group_index, _)| {
                        selection
                            .iter()
                            .filter(|&&cpu| topology.group_of_cpu[cpu] == group_index)
                            .count()
                    })
                    .collect()
            };
            assert_eq!(per_group(&eleven), vec![6, 5]);
            assert_eq!(per_group(&eight), vec![4, 4]);
            // All 11 workers are on distinct physical cores (no SMT).
            for &cpu in &eleven {
                let group = &topology.groups[topology.group_of_cpu[cpu]];
                let position = group
                    .cpus
                    .iter()
                    .position(|&candidate| candidate == cpu)
                    .unwrap();
                assert!(
                    position < group.physical_cores,
                    "select_cpus(11) used an SMT sibling on cpu {cpu}: {eleven:?}"
                );
            }
        }
    }

    #[test]
    fn run_executes_each_item_once_across_repeated_jobs() {
        let threads = test_threads();
        let pool = ExpertPool::new(threads).unwrap();
        assert_eq!(pool.threads(), threads);
        const ITEMS: usize = 200;

        for round in 0..20 {
            let counts: Vec<AtomicUsize> = (0..ITEMS).map(|_| AtomicUsize::new(0)).collect();
            let items: Vec<CounterItem<'_>> = (0..ITEMS)
                .map(|index| CounterItem {
                    counts: &counts,
                    index,
                })
                .collect();
            pool.run(&items).unwrap();
            for (index, count) in counts.iter().enumerate() {
                assert_eq!(
                    count.load(Ordering::Relaxed),
                    1,
                    "round {round}: item {index} executed wrong number of times"
                );
            }
            let total: usize = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum();
            assert_eq!(total, ITEMS, "round {round}: total executions");
        }
    }

    #[test]
    fn run_records_worker_ids_and_u64_outputs() {
        let threads = test_threads();
        let pool = ExpertPool::new(threads).unwrap();
        const ITEMS: usize = 1000;
        let worker_slots: Vec<AtomicU64> = (0..ITEMS).map(|_| AtomicU64::new(0)).collect();
        let worker_counts: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
        let outputs: Vec<AtomicU64> = (0..ITEMS).map(|_| AtomicU64::new(0)).collect();
        let items: Vec<WorkerItem<'_>> = (0..ITEMS)
            .map(|index| WorkerItem {
                worker_slots: &worker_slots,
                worker_counts: &worker_counts,
                outputs: &outputs,
                index,
                value: index as u64 * 3 + 7,
            })
            .collect();
        pool.run(&items).unwrap();

        for index in 0..ITEMS {
            let worker = worker_slots[index].load(Ordering::Relaxed);
            assert!(
                worker >= 1 && worker <= threads as u64,
                "item {index} recorded invalid worker {worker}"
            );
            assert_eq!(
                outputs[index].load(Ordering::Relaxed),
                index as u64 * 3 + 7,
                "item {index} output"
            );
        }
        for (worker, count) in worker_counts.iter().enumerate() {
            let recorded = (0..ITEMS)
                .filter(|&index| worker_slots[index].load(Ordering::Relaxed) == worker as u64 + 1)
                .count() as u64;
            assert_eq!(
                count.load(Ordering::Relaxed),
                recorded,
                "worker {worker} count disagrees with recorded ids"
            );
        }
        let total: u64 = worker_counts
            .iter()
            .map(|count| count.load(Ordering::Relaxed))
            .sum();
        assert_eq!(total, ITEMS as u64);
        let distribution: Vec<u64> = worker_counts
            .iter()
            .map(|count| count.load(Ordering::Relaxed))
            .collect();
        println!("per-worker item counts: {distribution:?}");
    }

    #[test]
    fn run_empty_slice_is_ok() {
        let pool = ExpertPool::new(test_threads()).unwrap();
        let empty: [NoopItem; 0] = [];
        pool.run(&empty).unwrap();
        pool.run(&[] as &[NoopItem]).unwrap();

        // The pool must still work after empty runs.
        let counts: Vec<AtomicUsize> = (0..8).map(|_| AtomicUsize::new(0)).collect();
        let items: Vec<CounterItem<'_>> = (0..8)
            .map(|index| CounterItem {
                counts: &counts,
                index,
            })
            .collect();
        pool.run(&items).unwrap();
        assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn new_rejects_invalid_thread_counts() {
        assert!(ExpertPool::new(0).is_err());
        let topology = CpuTopology::detect();
        let error = ExpertPool::new(topology.logical_cpus + 1)
            .err()
            .expect("more workers than logical CPUs must be rejected");
        assert!(
            error.contains("logical CPUs"),
            "unexpected error message: {error}"
        );

        let pool = ExpertPool::new(1).unwrap();
        assert_eq!(pool.threads(), 1);
        assert_eq!(pool.worker_cpus().len(), 1);
        assert_eq!(pool.topology().logical_cpus, topology.logical_cpus);
        let counts = [AtomicUsize::new(0)];
        let item = CounterItem {
            counts: &counts,
            index: 0,
        };
        pool.run(&[item]).unwrap();
        assert_eq!(counts[0].load(Ordering::Relaxed), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn workers_run_on_selected_cpus() {
        unsafe extern "C" {
            fn sched_getcpu() -> i32;
        }

        let pool = ExpertPool::new(test_threads()).unwrap();
        let selected = pool.worker_cpus().to_vec();
        println!("pinned={} selected worker CPUs={selected:?}", pool.pinned());
        if !pool.pinned() {
            println!("skipping affinity assertion: pinning failed on this host");
            return;
        }

        // A tiny sleep per item gives every worker time to wake up and claim
        // work, so the check actually observes all pinned workers instead of
        // letting one worker drain a slice of very short items.
        const ITEMS: usize = 64;
        const UNSET: usize = usize::MAX;
        const FAILED: usize = usize::MAX - 1;
        struct CpuItem<'a> {
            observed: &'a [AtomicUsize],
            index: usize,
        }
        impl WorkItem for CpuItem<'_> {
            fn run(&self, _worker: usize) {
                thread::sleep(Duration::from_millis(1));
                // SAFETY: sched_getcpu has no preconditions and returns the
                // CPU the calling thread is running on (or -1 on failure).
                let cpu = unsafe { sched_getcpu() };
                let encoded = if cpu < 0 { FAILED } else { cpu as usize };
                self.observed[self.index].store(encoded, Ordering::Relaxed);
            }
        }

        let observed: Vec<AtomicUsize> = (0..ITEMS).map(|_| AtomicUsize::new(UNSET)).collect();
        let items: Vec<CpuItem<'_>> = (0..ITEMS)
            .map(|index| CpuItem {
                observed: &observed,
                index,
            })
            .collect();
        pool.run(&items).unwrap();

        let mut seen: BTreeSet<usize> = BTreeSet::new();
        let mut bad: Vec<(usize, usize)> = Vec::new();
        let mut unavailable = false;
        for (index, slot) in observed.iter().enumerate() {
            let cpu = slot.load(Ordering::Relaxed);
            assert_ne!(cpu, UNSET, "item {index} did not run");
            if cpu == FAILED {
                unavailable = true;
                continue;
            }
            seen.insert(cpu);
            if !selected.contains(&cpu) {
                bad.push((index, cpu));
            }
        }
        if unavailable {
            println!("sched_getcpu unavailable; skipping affinity assertion");
            return;
        }
        println!("observed CPUs: {seen:?}");
        assert!(
            bad.is_empty(),
            "items ran on CPUs outside selected {selected:?}: {bad:?}"
        );
    }

    enum MixedItem<'a> {
        Long {
            done: &'a AtomicUsize,
            millis: u64,
        },
        Short {
            counts: &'a [AtomicUsize],
            index: usize,
        },
    }

    impl WorkItem for MixedItem<'_> {
        fn run(&self, _worker: usize) {
            match self {
                MixedItem::Long { done, millis } => {
                    thread::sleep(Duration::from_millis(*millis));
                    done.fetch_add(1, Ordering::Release);
                }
                MixedItem::Short { counts, index } => {
                    counts[*index].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    #[test]
    fn long_and_short_items_all_complete() {
        let pool = ExpertPool::new(test_threads()).unwrap();
        const SHORT: usize = 2000;
        let counts: Vec<AtomicUsize> = (0..SHORT).map(|_| AtomicUsize::new(0)).collect();
        let long_done = AtomicUsize::new(0);

        let mut items: Vec<MixedItem<'_>> = Vec::with_capacity(SHORT + 1);
        items.push(MixedItem::Long {
            done: &long_done,
            millis: 40,
        });
        for index in 0..SHORT {
            items.push(MixedItem::Short {
                counts: &counts,
                index,
            });
        }
        pool.run(&items).unwrap();
        assert_eq!(
            long_done.load(Ordering::Acquire),
            1,
            "long item must complete exactly once"
        );
        let total: usize = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum();
        assert_eq!(total, SHORT, "all short items must complete");
        for (index, count) in counts.iter().enumerate() {
            assert_eq!(
                count.load(Ordering::Relaxed),
                1,
                "short item {index} executed wrong number of times"
            );
        }

        // Back-to-back jobs right after the mixed job: if any worker got lost
        // or a wakeup was missed, a later `run` would hang or under-execute.
        for round in 0..10 {
            let round_counts: Vec<AtomicUsize> =
                (0..64).map(|_| AtomicUsize::new(0)).collect();
            let round_items: Vec<CounterItem<'_>> = (0..64)
                .map(|index| CounterItem {
                    counts: &round_counts,
                    index,
                })
                .collect();
            pool.run(&round_items).unwrap();
            assert!(
                round_counts
                    .iter()
                    .all(|count| count.load(Ordering::Relaxed) == 1),
                "round {round} after long job"
            );
        }
    }

    struct BlockingItem<'a> {
        started: &'a AtomicBool,
        release: &'a AtomicBool,
    }

    impl WorkItem for BlockingItem<'_> {
        fn run(&self, _worker: usize) {
            self.started.store(true, Ordering::Release);
            while !self.release.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
        }
    }

    #[test]
    fn concurrent_run_is_rejected() {
        let pool = ExpertPool::new(test_threads()).unwrap();
        let started = AtomicBool::new(false);
        let release = AtomicBool::new(false);

        thread::scope(|scope| {
            let first_run = scope.spawn(|| {
                let items = [BlockingItem {
                    started: &started,
                    release: &release,
                }];
                pool.run(&items)
            });

            while !started.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }

            // While the first run is in flight, another run must be rejected
            // promptly (not block and not corrupt the first job).
            let empty: [NoopItem; 0] = [];
            let error = pool.run(&empty).unwrap_err();
            assert!(
                error.contains("already in progress"),
                "unexpected error: {error}"
            );

            let quick = [BlockingItem {
                started: &started,
                release: &release,
            }];
            let error = pool.run(&quick).unwrap_err();
            assert!(
                error.contains("already in progress"),
                "unexpected error: {error}"
            );

            release.store(true, Ordering::Release);
            first_run.join().unwrap().unwrap();
        });

        // After the blocked job finishes the pool is usable again.
        let counts: Vec<AtomicUsize> = (0..32).map(|_| AtomicUsize::new(0)).collect();
        let items: Vec<CounterItem<'_>> = (0..32)
            .map(|index| CounterItem {
                counts: &counts,
                index,
            })
            .collect();
        pool.run(&items).unwrap();
        assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1));
    }
}
