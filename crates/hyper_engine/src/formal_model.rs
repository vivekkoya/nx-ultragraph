//! Executable Exhaustive State-Space Model Checker (Stateright-style BFS).
//!
//! Exhaustively explores 100% of reachable interleavings of:
//! 1. Copy-on-Write Ping-Pong 2D-Grid Compaction + Power-Loss Crash + Bit-Rot + Mirror Failover
//!    (matching `tests/specs/tla/HyperMvccCow.tla`).
//! 2. Multi-Threaded `AtomicPhaseGates` + `StrictZeroAlloc` protocol
//!    (matching `tests/specs/tla/StaticZeroAllocProtocol.tla`).

use std::collections::{HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotStatus {
    Empty,
    Valid { epoch: u8, logical_ver: u8 },
    TornOrCorrupt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompactionStep {
    Idle,
    WritingPrimary { target_region: u8, next_epoch: u8, target_ver: u8 },
    WritingMirror { target_region: u8, next_epoch: u8, target_ver: u8 },
    ReadyToPublish { target_region: u8, next_epoch: u8, target_ver: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CowStorageState {
    pub live_epoch: u8,
    pub active_region: u8,
    pub live_logical_ver: u8,
    pub base_logical_ver: u8,
    pub delta_pending: bool,
    pub primary_durable: [SlotStatus; 2],
    pub primary_volatile: [Option<SlotStatus>; 2],
    pub mirror_durable: [SlotStatus; 2],
    pub mirror_volatile: [Option<SlotStatus>; 2],
    pub compaction: CompactionStep,
    pub primary_bitrot_used: bool,
}

impl CowStorageState {
    pub fn initial() -> Self {
        let init_slot = SlotStatus::Valid { epoch: 0, logical_ver: 0 };
        Self {
            live_epoch: 0,
            active_region: 0,
            live_logical_ver: 0,
            base_logical_ver: 0,
            delta_pending: false,
            primary_durable: [init_slot, SlotStatus::Empty],
            primary_volatile: [None, None],
            mirror_durable: [init_slot, SlotStatus::Empty],
            mirror_volatile: [None, None],
            compaction: CompactionStep::Idle,
            primary_bitrot_used: false,
        }
    }

    fn visible_primary(&self, region: usize) -> SlotStatus {
        self.primary_volatile[region].unwrap_or(self.primary_durable[region])
    }

    fn visible_mirror(&self, region: usize) -> SlotStatus {
        self.mirror_volatile[region].unwrap_or(self.mirror_durable[region])
    }

    /// Safety invariants checked on EVERY reachable state in the BFS graph.
    pub fn check_invariants(&self) -> Result<(), String> {
        // Invariant 1: Region Isolation — in-flight compaction NEVER targets active_region.
        match self.compaction {
            CompactionStep::Idle => {}
            CompactionStep::WritingPrimary { target_region, .. }
            | CompactionStep::WritingMirror { target_region, .. }
            | CompactionStep::ReadyToPublish { target_region, .. } => {
                if target_region == self.active_region {
                    return Err(format!(
                        "REGION ISOLATION VIOLATED: compacting into active_region={} in {:?}",
                        self.active_region, self
                    ));
                }
            }
        }

        // Invariant 2: Readable Durability — for the active region, at least one of
        // primary or mirror holds valid, uncorrupted data matching `base_logical_ver`.
        let r = self.active_region as usize;
        let expected_ver = self.base_logical_ver;
        let prim_ok = matches!(
            self.visible_primary(r),
            SlotStatus::Valid { logical_ver, .. } if logical_ver == expected_ver
        );
        let mirr_ok = matches!(
            self.visible_mirror(r),
            SlotStatus::Valid { logical_ver, .. } if logical_ver == expected_ver
        );
        if !prim_ok && !mirr_ok {
            return Err(format!(
                "DURABILITY VIOLATED: active region {r} unreadable on both primary ({:?}) and mirror ({:?}); expected ver {expected_ver}",
                self.visible_primary(r),
                self.visible_mirror(r)
            ));
        }

        // Invariant 3: Monotonic logical version progression.
        if self.base_logical_ver > self.live_logical_ver {
            return Err(format!(
                "VERSION ORDERING VIOLATED: base_ver={} > live_ver={}",
                self.base_logical_ver, self.live_logical_ver
            ));
        }

        Ok(())
    }

    pub fn next_states(&self, max_epoch: u8) -> Vec<Self> {
        let mut out = Vec::new();

        // Action 1: CommitDelta (advances epoch & logical version without touching active_region)
        if self.compaction == CompactionStep::Idle && self.live_epoch < max_epoch {
            let mut s = *self;
            s.live_epoch += 1;
            s.live_logical_ver += 1;
            s.delta_pending = true;
            out.push(s);
        }

        // Action 2: StartCompaction (targets inactive region 1 - active_region)
        if self.compaction == CompactionStep::Idle && self.live_epoch < max_epoch {
            let mut s = *self;
            s.compaction = CompactionStep::WritingPrimary {
                target_region: 1 - s.active_region,
                next_epoch: s.live_epoch + 1,
                target_ver: s.live_logical_ver,
            };
            out.push(s);
        }

        // Action 3: WritePrimaryTile (enters volatile cache; OR fails with EIO abort)
        if let CompactionStep::WritingPrimary {
            target_region,
            next_epoch,
            target_ver,
        } = self.compaction
        {
            // 3a. Success write to primary volatile cache
            let mut ok = *self;
            ok.primary_volatile[target_region as usize] = Some(SlotStatus::Valid {
                epoch: next_epoch,
                logical_ver: target_ver,
            });
            ok.compaction = CompactionStep::WritingMirror {
                target_region,
                next_epoch,
                target_ver,
            };
            out.push(ok);

            // 3b. Mid-write EIO leaves torn/corrupt bytes in inactive slot and aborts compaction
            let mut eio = *self;
            eio.primary_volatile[target_region as usize] = Some(SlotStatus::TornOrCorrupt);
            eio.compaction = CompactionStep::Idle;
            out.push(eio);
        }

        // Action 4: WriteMirrorTile (enters mirror volatile cache; OR EIO abort)
        if let CompactionStep::WritingMirror {
            target_region,
            next_epoch,
            target_ver,
        } = self.compaction
        {
            let mut ok = *self;
            ok.mirror_volatile[target_region as usize] = Some(SlotStatus::Valid {
                epoch: next_epoch,
                logical_ver: target_ver,
            });
            ok.compaction = CompactionStep::ReadyToPublish {
                target_region,
                next_epoch,
                target_ver,
            };
            out.push(ok);

            let mut eio = *self;
            eio.compaction = CompactionStep::Idle;
            out.push(eio);
        }

        // Action 5: FsyncAndPublish (flushes both devices to durable flash, flips active_region)
        if let CompactionStep::ReadyToPublish {
            target_region,
            next_epoch,
            target_ver,
        } = self.compaction
        {
            // 5a. Normal dual-fsync + atomic manifest swap
            let mut ok = *self;
            for r in 0..2 {
                if let Some(v) = ok.primary_volatile[r].take() {
                    ok.primary_durable[r] = v;
                }
                if let Some(v) = ok.mirror_volatile[r].take() {
                    ok.mirror_durable[r] = v;
                }
            }
            ok.live_epoch = next_epoch;
            ok.active_region = target_region;
            ok.base_logical_ver = target_ver;
            ok.delta_pending = false;
            ok.compaction = CompactionStep::Idle;
            out.push(ok);

            // 5b. Phantom fsync on primary (primary silently drops write, mirror persists)
            let mut phantom = *self;
            phantom.primary_volatile = [None, None];
            for r in 0..2 {
                if let Some(v) = phantom.mirror_volatile[r].take() {
                    phantom.mirror_durable[r] = v;
                }
            }
            phantom.live_epoch = next_epoch;
            phantom.active_region = target_region;
            phantom.base_logical_ver = target_ver;
            phantom.delta_pending = false;
            phantom.compaction = CompactionStep::Idle;
            out.push(phantom);
        }

        // Action 6: PowerLossCrash (aborts in-flight compaction; volatile writes tear or drop)
        {
            let mut drop_crash = *self;
            drop_crash.primary_volatile = [None, None];
            drop_crash.mirror_volatile = [None, None];
            drop_crash.compaction = CompactionStep::Idle;
            out.push(drop_crash);

            // Torn-write crash on any pending primary volatile slot
            for r in 0..2 {
                if self.primary_volatile[r].is_some() {
                    let mut torn = *self;
                    torn.primary_durable[r] = SlotStatus::TornOrCorrupt;
                    torn.primary_volatile = [None, None];
                    torn.mirror_volatile = [None, None];
                    torn.compaction = CompactionStep::Idle;
                    out.push(torn);
                }
            }
        }

        // Action 7: Silent NAND bit-rot on primary durable flash (at most once per trace,
        // modeling single-drive fault tolerance with intact mirror).
        if !self.primary_bitrot_used {
            let r = self.active_region as usize;
            if matches!(self.mirror_durable[r], SlotStatus::Valid { logical_ver, .. } if logical_ver == self.base_logical_ver) {
                let mut rot = *self;
                rot.primary_durable[r] = SlotStatus::TornOrCorrupt;
                rot.primary_bitrot_used = true;
                out.push(rot);
            }
        }

        out
    }
}

/// Exhaustively verifies all reachable states up to `max_epoch` via BFS.
/// Returns total distinct reachable states verified.
pub fn verify_cow_protocol_exhaustively(max_epoch: u8) -> Result<usize, String> {
    let init = CowStorageState::initial();
    let mut visited: HashSet<CowStorageState> = HashSet::new();
    let mut queue: VecDeque<CowStorageState> = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    while let Some(state) = queue.pop_front() {
        state.check_invariants()?;
        for next in state.next_states(max_epoch) {
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
    }
    Ok(visited.len())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkerPc {
    Spawned,
    ReadySignaled,
    HotZone,
    DoneSignaled,
    Exited,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MainPc {
    WaitingReady,
    ArmedAndGo,
    DisarmedAndRelease,
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GateProtocolState {
    pub main_pc: MainPc,
    pub workers: [WorkerPc; 2],
    pub ready_count: u8,
    pub go: bool,
    pub done_count: u8,
    pub release: bool,
    pub alloc_armed: bool,
}

impl GateProtocolState {
    pub fn initial() -> Self {
        Self {
            main_pc: MainPc::WaitingReady,
            workers: [WorkerPc::Spawned; 2],
            ready_count: 0,
            go: false,
            done_count: 0,
            release: false,
            alloc_armed: false,
        }
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        for (idx, &w) in self.workers.iter().enumerate() {
            // Worker NEVER runs hot zone unless allocator guard is armed
            if w == WorkerPc::HotZone && !self.alloc_armed {
                return Err(format!("Worker {idx} entered HotZone while alloc guard unarmed: {self:?}"));
            }
            // Worker NEVER exits/tears down TLS while allocator guard is still armed
            if w == WorkerPc::Exited && self.alloc_armed {
                return Err(format!("Worker {idx} exited while alloc guard still armed: {self:?}"));
            }
        }
        Ok(())
    }

    pub fn is_terminal(&self) -> bool {
        self.main_pc == MainPc::Finished
            && self.workers.iter().all(|&w| w == WorkerPc::Exited)
    }

    pub fn next_states(&self) -> Vec<Self> {
        let mut out = Vec::new();

        // Main thread transitions
        match self.main_pc {
            MainPc::WaitingReady if self.ready_count == 2 => {
                let mut s = *self;
                s.alloc_armed = true;
                s.go = true;
                s.main_pc = MainPc::ArmedAndGo;
                out.push(s);
            }
            MainPc::ArmedAndGo if self.done_count == 2 => {
                let mut s = *self;
                s.alloc_armed = false;
                s.release = true;
                s.main_pc = MainPc::DisarmedAndRelease;
                out.push(s);
            }
            MainPc::DisarmedAndRelease if self.workers.iter().all(|&w| w == WorkerPc::Exited) => {
                let mut s = *self;
                s.main_pc = MainPc::Finished;
                out.push(s);
            }
            _ => {}
        }

        // Worker transitions (non-deterministic interleaving)
        for i in 0..2 {
            let mut s = *self;
            match self.workers[i] {
                WorkerPc::Spawned => {
                    s.ready_count += 1;
                    s.workers[i] = WorkerPc::ReadySignaled;
                    out.push(s);
                }
                WorkerPc::ReadySignaled if self.go => {
                    s.workers[i] = WorkerPc::HotZone;
                    out.push(s);
                }
                WorkerPc::HotZone => {
                    s.done_count += 1;
                    s.workers[i] = WorkerPc::DoneSignaled;
                    out.push(s);
                }
                WorkerPc::DoneSignaled if self.release => {
                    s.workers[i] = WorkerPc::Exited;
                    out.push(s);
                }
                _ => {}
            }
        }

        out
    }
}

/// Exhaustively verifies safety + deadlock-freedom of `AtomicPhaseGates`.
pub fn verify_phase_gates_exhaustively() -> Result<usize, String> {
    let init = GateProtocolState::initial();
    let mut visited: HashSet<GateProtocolState> = HashSet::new();
    let mut queue: VecDeque<GateProtocolState> = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    while let Some(state) = queue.pop_front() {
        state.check_invariants()?;
        let nexts = state.next_states();
        if nexts.is_empty() && !state.is_terminal() {
            return Err(format!("DEADLOCK DETECTED in AtomicPhaseGates: {state:?}"));
        }
        for n in nexts {
            if visited.insert(n) {
                queue.push_back(n);
            }
        }
    }
    Ok(visited.len())
}


// ============================================================================
// 3. Exhaustive BFS Model Checker: LSMGraph Tiered CoW Compaction (L0 -> L1 -> L2)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeRec {
    Absent,
    Live(u8),
    Tombstone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LsmTieredModelState {
    pub truth: EdgeRec,
    pub l0: EdgeRec,
    pub l1_region: u8,
    pub l1_slots: [EdgeRec; 2],
    pub l2_region: u8,
    pub l2_slots: [EdgeRec; 2],
    pub steps: u8,
}

impl LsmTieredModelState {
    pub fn initial() -> Self {
        Self {
            truth: EdgeRec::Absent,
            l0: EdgeRec::Absent,
            l1_region: 0,
            l1_slots: [EdgeRec::Absent; 2],
            l2_region: 0,
            l2_slots: [EdgeRec::Absent; 2],
            steps: 0,
        }
    }

    pub fn resolved_read(&self) -> EdgeRec {
        if self.l0 != EdgeRec::Absent {
            return self.l0;
        }
        let l1 = self.l1_slots[self.l1_region as usize];
        if l1 != EdgeRec::Absent {
            return l1;
        }
        self.l2_slots[self.l2_region as usize]
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        let obs = match self.resolved_read() {
            EdgeRec::Live(v) => EdgeRec::Live(v),
            EdgeRec::Absent | EdgeRec::Tombstone => EdgeRec::Absent,
        };
        let exp = match self.truth {
            EdgeRec::Live(v) => EdgeRec::Live(v),
            EdgeRec::Absent | EdgeRec::Tombstone => EdgeRec::Absent,
        };
        if obs != exp {
            return Err(format!("LSM TIERED LINEARIZABILITY VIOLATED: obs={obs:?} != truth={exp:?} in {self:?}"));
        }
        Ok(())
    }

    pub fn next_states(&self, max_steps: u8) -> Vec<Self> {
        let mut out = Vec::new();
        if self.steps >= max_steps {
            return out;
        }

        // 1. Put live edge into L0
        {
            let mut s = *self;
            let next_v = s.steps + 1;
            s.l0 = EdgeRec::Live(next_v);
            s.truth = EdgeRec::Live(next_v);
            s.steps += 1;
            out.push(s);
        }

        // 2. Delete (insert tombstone into L0)
        {
            let mut s = *self;
            s.l0 = EdgeRec::Tombstone;
            s.truth = EdgeRec::Absent;
            s.steps += 1;
            out.push(s);
        }

        // 3. CoW Flush L0 -> L1 (into inactive L1 region)
        if self.l0 != EdgeRec::Absent {
            let mut s = *self;
            let target = 1 - s.l1_region;
            s.l1_slots[target as usize] = s.l0;
            s.l1_region = target;
            s.l0 = EdgeRec::Absent;
            s.steps += 1;
            out.push(s);

            // Failed flush (crash mid-write to inactive L1 region): L1 active_region & L0 unchanged
            let mut fail = *self;
            fail.l1_slots[(1 - fail.l1_region) as usize] = EdgeRec::Absent;
            fail.steps += 1;
            out.push(fail);
        }

        // 4. CoW Compact L1 -> L2 (bottom tier drops tombstones!)
        let l1_cur = self.l1_slots[self.l1_region as usize];
        if l1_cur != EdgeRec::Absent {
            let mut s = *self;
            let target = 1 - s.l2_region;
            s.l2_slots[target as usize] = match l1_cur {
                EdgeRec::Live(v) => EdgeRec::Live(v),
                EdgeRec::Tombstone | EdgeRec::Absent => EdgeRec::Absent,
            };
            s.l2_region = target;
            s.l1_slots[s.l1_region as usize] = EdgeRec::Absent;
            s.steps += 1;
            out.push(s);
        }

        out
    }
}

pub fn verify_lsm_tiered_cow_exhaustively(max_steps: u8) -> Result<usize, String> {
    let init = LsmTieredModelState::initial();
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    while let Some(st) = queue.pop_front() {
        st.check_invariants()?;
        for n in st.next_states(max_steps) {
            if visited.insert(n) {
                queue.push_back(n);
            }
        }
    }
    Ok(visited.len())
}

// ============================================================================
// 4. Exhaustive BFS Model Checker: VMCache Optimistic Lock Coupling (OLC)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OlcReaderPc {
    Idle,
    ReadStart { start_ver: u8 },
    ReadPayload { start_ver: u8, observed_tag: u8, observed_data: u8 },
    Validated { observed_tag: u8, observed_data: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OlcWriterPc {
    Idle,
    LockedWritingTag { next_tile: u8 },
    LockedWritingData { next_tile: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VmCacheOlcState {
    pub version: u8,
    pub frame_tag: u8,
    pub frame_data: u8,
    pub reader: OlcReaderPc,
    pub writer: OlcWriterPc,
    pub evictions_done: u8,
}

impl VmCacheOlcState {
    pub fn initial() -> Self {
        Self {
            version: 0,
            frame_tag: 1,
            frame_data: 1,
            reader: OlcReaderPc::Idle,
            writer: OlcWriterPc::Idle,
            evictions_done: 0,
        }
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        // Safety: A validated OLC read NEVER observes a torn (tag != data) tile!
        if let OlcReaderPc::Validated { observed_tag, observed_data } = self.reader {
            if observed_tag != observed_data {
                return Err(format!(
                    "VMCACHE OLC TORN READ DETECTED: tag={observed_tag} != data={observed_data} in {self:?}"
                ));
            }
        }
        // Lock consistency: when writer is idle, version is even; when active, version is odd.
        let expected_odd = self.writer != OlcWriterPc::Idle;
        if ((self.version & 1) == 1) != expected_odd {
            return Err(format!("OLC VERSION PARITY VIOLATED in {self:?}"));
        }
        Ok(())
    }

    pub fn next_states(&self, max_evictions: u8) -> Vec<Self> {
        let mut out = Vec::new();

        // Writer eviction transitions
        match self.writer {
            OlcWriterPc::Idle if self.evictions_done < max_evictions => {
                let mut s = *self;
                s.version = s.version.wrapping_add(1); // becomes odd (locked)
                s.writer = OlcWriterPc::LockedWritingTag { next_tile: s.frame_tag + 1 };
                out.push(s);
            }
            OlcWriterPc::LockedWritingTag { next_tile } => {
                let mut s = *self;
                s.frame_tag = next_tile; // temporarily torn: tag != data!
                s.writer = OlcWriterPc::LockedWritingData { next_tile };
                out.push(s);
            }
            OlcWriterPc::LockedWritingData { next_tile } => {
                let mut s = *self;
                s.frame_data = next_tile;
                s.version = s.version.wrapping_add(1); // becomes even (unlocked)
                s.writer = OlcWriterPc::Idle;
                s.evictions_done += 1;
                out.push(s);
            }
            _ => {}
        }

        // Reader OLC transitions
        match self.reader {
            OlcReaderPc::Idle => {
                if (self.version & 1) == 0 {
                    let mut s = *self;
                    s.reader = OlcReaderPc::ReadStart { start_ver: self.version };
                    out.push(s);
                }
            }
            OlcReaderPc::ReadStart { start_ver } => {
                let mut s = *self;
                s.reader = OlcReaderPc::ReadPayload {
                    start_ver,
                    observed_tag: self.frame_tag,
                    observed_data: self.frame_data,
                };
                out.push(s);
            }
            OlcReaderPc::ReadPayload {
                start_ver,
                observed_tag,
                observed_data,
            } => {
                let mut s = *self;
                if self.version == start_ver {
                    s.reader = OlcReaderPc::Validated {
                        observed_tag,
                        observed_data,
                    };
                } else {
                    // OLC validation failed -> restart cleanly
                    s.reader = OlcReaderPc::Idle;
                }
                out.push(s);
            }
            OlcReaderPc::Validated { .. } => {
                let mut s = *self;
                s.reader = OlcReaderPc::Idle;
                out.push(s);
            }
        }

        out
    }
}

pub fn verify_vmcache_olc_exhaustively(max_evictions: u8) -> Result<usize, String> {
    let init = VmCacheOlcState::initial();
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    while let Some(st) = queue.pop_front() {
        st.check_invariants()?;
        for n in st.next_states(max_evictions) {
            if visited.insert(n) {
                queue.push_back(n);
            }
        }
    }
    Ok(visited.len())
}


// ============================================================================
// 5. Exhaustive BFS Model Checker: Pure Shared-Nothing TPC SPSC Frontier Mesh
// ============================================================================

/// 3-vertex, 2-core Pure Shared-Nothing TPC diamond model (`v % 2` ownership):
/// - Core 0 exclusively owns vertex 0 (source, `d0 = 0`) and vertex 2 (`d2 = MAX`),
///   with local edge `0 -> 2` and cross-core SPSC edges `0 -> 1`, `2 -> 1` via `q01`.
/// - Core 1 exclusively owns vertex 1 (`d1 = MAX`), with cross-core SPSC edge `1 -> 2` via `q10`.
/// Exercises full 2-slot SPSC ring saturation and out-of-order distance re-relaxation (`d1: 2 -> 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PureTpcSpscState {
    pub d0: u8,
    pub d1: u8,
    pub d2: u8,
    pub v0_sent_1: bool,
    pub v0_sent_2: bool,
    pub v2_sent_1: bool,
    pub v1_sent_2: bool,
    pub q01_len: u8,
    pub q01_buf: [u8; 2],
    pub q10_len: u8,
    pub q10_buf: [u8; 2],
}

impl PureTpcSpscState {
    pub fn initial() -> Self {
        Self {
            d0: 0,
            d1: u8::MAX,
            d2: u8::MAX,
            v0_sent_1: false,
            v0_sent_2: false,
            v2_sent_1: true,
            v1_sent_2: true,
            q01_len: 0,
            q01_buf: [u8::MAX; 2],
            q10_len: 0,
            q10_buf: [u8::MAX; 2],
        }
    }

    pub fn is_quiescent(&self) -> bool {
        self.v0_sent_1
            && self.v0_sent_2
            && self.v2_sent_1
            && self.v1_sent_2
            && self.q01_len == 0
            && self.q10_len == 0
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        if self.q01_len > 2 || self.q10_len > 2 {
            return Err(format!("SPSC RING CAPACITY EXCEEDED in {self:?}"));
        }
        if self.is_quiescent() && (self.d0 != 0 || self.d1 != 1 || self.d2 != 1) {
            return Err(format!("PURE TPC QUIESCENCE DISTANCE VIOLATED in {self:?}"));
        }
        Ok(())
    }

    pub fn next_states(&self) -> Vec<Self> {
        let mut out = Vec::new();

        // 1. Core 0 local edge 0 -> 2
        if !self.v0_sent_2 && self.d0 < u8::MAX {
            let mut s = *self;
            if s.d0 + 1 < s.d2 {
                s.d2 = s.d0 + 1;
                s.v2_sent_1 = false;
            }
            s.v0_sent_2 = true;
            out.push(s);
        }

        // 2. Core 0 cross-core edge 0 -> 1 via SPSC ring `q01`
        if !self.v0_sent_1 && self.d0 < u8::MAX && self.q01_len < 2 {
            let mut s = *self;
            s.q01_buf[s.q01_len as usize] = s.d0 + 1;
            s.q01_len += 1;
            s.v0_sent_1 = true;
            out.push(s);
        }

        // 3. Core 0 cross-core edge 2 -> 1 via SPSC ring `q01`
        if !self.v2_sent_1 && self.d2 < u8::MAX && self.q01_len < 2 {
            let mut s = *self;
            s.q01_buf[s.q01_len as usize] = s.d2 + 1;
            s.q01_len += 1;
            s.v2_sent_1 = true;
            out.push(s);
        }

        // 4. Core 1 pops FIFO head from SPSC ring `q01` -> relaxes v1
        if self.q01_len > 0 {
            let mut s = *self;
            let msg = s.q01_buf[0];
            s.q01_buf[0] = s.q01_buf[1];
            s.q01_buf[1] = u8::MAX;
            s.q01_len -= 1;
            if msg < s.d1 {
                s.d1 = msg;
                s.v1_sent_2 = false;
            }
            out.push(s);
        }

        // 5. Core 1 cross-core edge 1 -> 2 via SPSC ring `q10`
        if !self.v1_sent_2 && self.d1 < u8::MAX && self.q10_len < 2 {
            let mut s = *self;
            s.q10_buf[s.q10_len as usize] = s.d1 + 1;
            s.q10_len += 1;
            s.v1_sent_2 = true;
            out.push(s);
        }

        // 6. Core 0 pops FIFO head from SPSC ring `q10` -> relaxes v2
        if self.q10_len > 0 {
            let mut s = *self;
            let msg = s.q10_buf[0];
            s.q10_buf[0] = s.q10_buf[1];
            s.q10_buf[1] = u8::MAX;
            s.q10_len -= 1;
            if msg < s.d2 {
                s.d2 = msg;
                s.v2_sent_1 = false;
            }
            out.push(s);
        }

        out
    }
}

pub fn verify_pure_tpc_spsc_exhaustively() -> Result<usize, String> {
    let init = PureTpcSpscState::initial();
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);
    let mut quiescent_count = 0usize;

    while let Some(st) = queue.pop_front() {
        st.check_invariants()?;
        let nexts = st.next_states();
        if st.is_quiescent() {
            quiescent_count += 1;
        } else if nexts.is_empty() {
            return Err(format!("PURE TPC SPSC DEADLOCK DETECTED in {st:?}"));
        }
        for n in nexts {
            if visited.insert(n) {
                queue.push_back(n);
            }
        }
    }
    if quiescent_count == 0 {
        return Err("No quiescent terminal state reached".to_string());
    }
    Ok(visited.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_bfs_cow_storage_protocol_is_safe() {
        let states = verify_cow_protocol_exhaustively(4).expect("CoW protocol must satisfy all safety invariants");
        assert!(states > 50, "Expected non-trivial state space, checked {states}");
    }

    #[test]
    fn exhaustive_bfs_atomic_phase_gates_safe_and_deadlock_free() {
        let states = verify_phase_gates_exhaustively().expect("Phase gates must be safe and deadlock-free");
        assert!(states > 10, "Expected non-trivial interleaving space, checked {states}");
    }

    #[test]
    fn exhaustive_bfs_lsm_tiered_cow_is_linearizable() {
        let states = verify_lsm_tiered_cow_exhaustively(5).expect("LSM tiered CoW must preserve exact edge visibility");
        assert!(states > 50, "Expected non-trivial LSM state space, checked {states}");
    }

    #[test]
    fn exhaustive_bfs_vmcache_olc_zero_torn_reads() {
        let states = verify_vmcache_olc_exhaustively(4).expect("VMCache OLC must reject all torn reads");
        assert!(states > 20, "Expected non-trivial OLC interleaving space, checked {states}");
    }

    #[test]
    fn exhaustive_bfs_pure_tpc_spsc_mesh_is_safe_and_quiescent() {
        let states = verify_pure_tpc_spsc_exhaustively().expect("Pure TPC SPSC mesh must reach exact quiescence");
        assert!(states >= 20, "Expected non-trivial SPSC interleaving space, checked {states}");
    }
}
