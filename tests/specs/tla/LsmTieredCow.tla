---------------------------- MODULE LsmTieredCow ----------------------------
(*
 * Formal TLA+ specification for `hyper_engine::lsm_tiers::LsmTieredEngine`
 * Multi-level tiered Copy-on-Write compaction (L0 -> L1 -> L2) with tombstones
 * and mid-flush crash resilience.
 *)
EXTENDS Naturals

CONSTANT MaxSteps

VARIABLES truth, l0, l1Region, l1Slots, l2Region, l2Slots, steps

vars == <<truth, l0, l1Region, l1Slots, l2Region, l2Slots, steps>>

Regions == {0, 1}

Init ==
    /\ truth = "Absent"
    /\ l0 = "Absent"
    /\ l1Region = 0
    /\ l1Slots = [r \in Regions |-> "Absent"]
    /\ l2Region = 0
    /\ l2Slots = [r \in Regions |-> "Absent"]
    /\ steps = 0

ResolvedRead ==
    IF l0 /= "Absent" THEN l0
    ELSE IF l1Slots[l1Region] /= "Absent" THEN l1Slots[l1Region]
    ELSE l2Slots[l2Region]

PutEdge ==
    /\ steps < MaxSteps
    /\ l0' = steps + 1
    /\ truth' = steps + 1
    /\ steps' = steps + 1
    /\ UNCHANGED <<l1Region, l1Slots, l2Region, l2Slots>>

DeleteEdge ==
    /\ steps < MaxSteps
    /\ l0' = "Tombstone"
    /\ truth' = "Absent"
    /\ steps' = steps + 1
    /\ UNCHANGED <<l1Region, l1Slots, l2Region, l2Slots>>

FlushL0ToL1 ==
    /\ steps < MaxSteps
    /\ l0 /= "Absent"
    /\ LET target == 1 - l1Region IN
       /\ l1Slots' = [l1Slots EXCEPT ![target] = l0]
       /\ l1Region' = target
       /\ l0' = "Absent"
       /\ steps' = steps + 1
       /\ UNCHANGED <<truth, l2Region, l2Slots>>

FlushL0Crash ==
    /\ steps < MaxSteps
    /\ l0 /= "Absent"
    /\ l1Slots' = [l1Slots EXCEPT ![1 - l1Region] = "Absent"]
    /\ steps' = steps + 1
    /\ UNCHANGED <<truth, l0, l1Region, l2Region, l2Slots>>

CompactL1ToL2 ==
    /\ steps < MaxSteps
    /\ l1Slots[l1Region] /= "Absent"
    /\ LET target == 1 - l2Region
           val == IF l1Slots[l1Region] = "Tombstone" THEN "Absent" ELSE l1Slots[l1Region]
       IN
       /\ l2Slots' = [l2Slots EXCEPT ![target] = val]
       /\ l2Region' = target
       /\ l1Slots' = [l1Slots EXCEPT ![l1Region] = "Absent"]
       /\ steps' = steps + 1
       /\ UNCHANGED <<truth, l0, l1Region>>

Next == PutEdge \/ DeleteEdge \/ FlushL0ToL1 \/ FlushL0Crash \/ CompactL1ToL2
Spec == Init /\ [][Next]_vars

LinearizableVisibility ==
    (IF ResolvedRead = "Tombstone" THEN "Absent" ELSE ResolvedRead) = truth

=============================================================================
