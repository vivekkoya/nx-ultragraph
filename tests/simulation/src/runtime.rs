use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// FoundationDB two-tier BUGGIFY registry:
/// Tier 1 (startup): flips a coin per source site to arm/disarm it for the entire seed.
/// Tier 2 (runtime): armed sites fire probabilistically to bias execution toward edge cases.
pub struct BuggifyRegistry {
    enabled: bool,
    rng: ChaCha8Rng,
    armed_sites: HashMap<&'static str, bool>,
}

impl BuggifyRegistry {
    pub fn new(seed: u64, enabled: bool) -> Self {
        Self {
            enabled,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0xB066_1F70_0000_0001),
            armed_sites: HashMap::new(),
        }
    }

    pub fn check(&mut self, site: &'static str, fire_prob: f64) -> bool {
        if !self.enabled {
            return false;
        }
        let armed = *self
            .armed_sites
            .entry(site)
            .or_insert_with(|| self.rng.gen_bool(0.25));
        armed && self.rng.gen_bool(fire_prob)
    }
}

thread_local! {
    pub static BUGGIFY_CTX: RefCell<BuggifyRegistry> =
        RefCell::new(BuggifyRegistry::new(0, false));
}

pub fn init_buggify(seed: u64, enabled: bool) {
    BUGGIFY_CTX.with(|ctx| {
        *ctx.borrow_mut() = BuggifyRegistry::new(seed, enabled);
    });
}

#[macro_export]
macro_rules! buggify {
    () => {
        $crate::buggify!(0.05)
    };
    ($prob:expr) => {{
        #[cfg(feature = "dst")]
        {
            const SITE: &str = concat!(file!(), ":", line!(), ":", column!());
            $crate::runtime::BUGGIFY_CTX.with(|ctx| ctx.borrow_mut().check(SITE, $prob))
        }
        #[cfg(not(feature = "dst"))]
        {
            let _ = $prob;
            false
        }
    }};
}

#[derive(Debug, Clone)]
pub enum SimEvent {
    ClientMutation { worker_id: usize },
    ClientQuery { worker_id: usize },
    TriggerCompaction,
    PowerLossCrash,
    GrayFailureToggle { device_id: u16, degraded: bool },
}

#[derive(Debug)]
struct ScheduledItem {
    ts: u64,
    seq: u64,
    event: SimEvent,
}

impl Eq for ScheduledItem {}
impl PartialEq for ScheduledItem {
    fn eq(&self, other: &Self) -> bool {
        (self.ts, self.seq) == (other.ts, other.seq)
    }
}
impl Ord for ScheduledItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.ts, self.seq).cmp(&(other.ts, other.seq))
    }
}
impl PartialOrd for ScheduledItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic discrete-event scheduler driving virtual time across NVMe I/O,
/// background LSM compaction, MVCC commits, and power-loss crash/reboot cycles.
pub struct EventScheduler {
    now_ns: u64,
    next_seq: u64,
    queue: BinaryHeap<Reverse<ScheduledItem>>,
}

impl EventScheduler {
    pub fn new() -> Self {
        Self {
            now_ns: 0,
            next_seq: 0,
            queue: BinaryHeap::new(),
        }
    }

    pub fn schedule_after(&mut self, delay_ns: u64, event: SimEvent) {
        let ts = self.now_ns.saturating_add(delay_ns);
        let seq = self.next_seq;
        self.next_seq += 1;
        self.queue.push(Reverse(ScheduledItem { ts, seq, event }));
    }

    pub fn pop_next(&mut self) -> Option<(u64, SimEvent)> {
        self.queue.pop().map(|Reverse(item)| {
            self.now_ns = item.ts;
            (item.ts, item.event)
        })
    }

    pub fn now_ns(&self) -> u64 {
        self.now_ns
    }
}
