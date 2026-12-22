---------------------------- MODULE HyperMvccCow ----------------------------
(*
 * Formal TLA+ specification for `hyper_engine::HyperGraphEngine`
 * Copy-on-Write Ping-Pong 2D-Grid NVMe Compaction + MVCC Epoch Transitions
 * under power-loss crashes, mid-write EIO, phantom fsync, and primary bit-rot.
 *
 * Run with TLC:
 *   tlc -config HyperMvccCow.cfg HyperMvccCow.tla
 *)
EXTENDS Naturals, FiniteSets

CONSTANT MaxEpoch

VARIABLES
    liveEpoch,          \* Current MVCC epoch visible to readers
    activeRegion,       \* Active NVMe half in {0, 1} holding committed base tiles
    liveLogicalVer,     \* Latest committed logical graph version (base + delta)
    baseLogicalVer,     \* Logical graph version materialized in activeRegion tiles
    primaryDurable,     \* Function [0..1 -> {"Empty", "Corrupt", ver}]
    primaryVolatile,    \* Function [0..1 -> {"None", "Corrupt", ver}]
    mirrorDurable,      \* Function [0..1 -> {"Empty", "Corrupt", ver}]
    mirrorVolatile,     \* Function [0..1 -> {"None", "Corrupt", ver}]
    compacting,         \* "Idle" | "WritingPrimary" | "WritingMirror" | "ReadyToPublish"
    targetRegion,       \* Region targeted by current compaction (always 1 - activeRegion)
    targetVer,          \* Logical version snapshot captured at compaction start
    bitrotUsed          \* Single-drive bit-rot fault budget (primary-only failure model)

vars == <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
          primaryDurable, primaryVolatile, mirrorDurable, mirrorVolatile,
          compacting, targetRegion, targetVer, bitrotUsed>>

Regions == {0, 1}

VisiblePrimary(r) ==
    IF primaryVolatile[r] /= "None" THEN primaryVolatile[r] ELSE primaryDurable[r]

VisibleMirror(r) ==
    IF mirrorVolatile[r] /= "None" THEN mirrorVolatile[r] ELSE mirrorDurable[r]

Init ==
    /\ liveEpoch = 0
    /\ activeRegion = 0
    /\ liveLogicalVer = 0
    /\ baseLogicalVer = 0
    /\ primaryDurable = [r \in Regions |-> IF r = 0 THEN 0 ELSE "Empty"]
    /\ primaryVolatile = [r \in Regions |-> "None"]
    /\ mirrorDurable = [r \in Regions |-> IF r = 0 THEN 0 ELSE "Empty"]
    /\ mirrorVolatile = [r \in Regions |-> "None"]
    /\ compacting = "Idle"
    /\ targetRegion = 1
    /\ targetVer = 0
    /\ bitrotUsed = FALSE

CommitDelta ==
    /\ compacting = "Idle"
    /\ liveEpoch < MaxEpoch
    /\ liveEpoch' = liveEpoch + 1
    /\ liveLogicalVer' = liveLogicalVer + 1
    /\ UNCHANGED <<activeRegion, baseLogicalVer, primaryDurable, primaryVolatile,
                   mirrorDurable, mirrorVolatile, compacting, targetRegion, targetVer, bitrotUsed>>

StartCompaction ==
    /\ compacting = "Idle"
    /\ liveEpoch < MaxEpoch
    /\ compacting' = "WritingPrimary"
    /\ targetRegion' = 1 - activeRegion
    /\ targetVer' = liveLogicalVer
    /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                   primaryDurable, primaryVolatile, mirrorDurable, mirrorVolatile, bitrotUsed>>

WritePrimaryOk ==
    /\ compacting = "WritingPrimary"
    /\ primaryVolatile' = [primaryVolatile EXCEPT ![targetRegion] = targetVer]
    /\ compacting' = "WritingMirror"
    /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                   primaryDurable, mirrorDurable, mirrorVolatile, targetRegion, targetVer, bitrotUsed>>

WritePrimaryEIO ==
    /\ compacting = "WritingPrimary"
    /\ primaryVolatile' = [primaryVolatile EXCEPT ![targetRegion] = "Corrupt"]
    /\ compacting' = "Idle"
    /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                   primaryDurable, mirrorDurable, mirrorVolatile, targetRegion, targetVer, bitrotUsed>>

WriteMirrorOk ==
    /\ compacting = "WritingMirror"
    /\ mirrorVolatile' = [mirrorVolatile EXCEPT ![targetRegion] = targetVer]
    /\ compacting' = "ReadyToPublish"
    /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                   primaryDurable, primaryVolatile, mirrorDurable, targetRegion, targetVer, bitrotUsed>>

FsyncAndPublishOk ==
    /\ compacting = "ReadyToPublish"
    /\ primaryDurable' = [r \in Regions |-> VisiblePrimary(r)]
    /\ mirrorDurable' = [r \in Regions |-> VisibleMirror(r)]
    /\ primaryVolatile' = [r \in Regions |-> "None"]
    /\ mirrorVolatile' = [r \in Regions |-> "None"]
    /\ liveEpoch' = liveEpoch + 1
    /\ activeRegion' = targetRegion
    /\ baseLogicalVer' = targetVer
    /\ compacting' = "Idle"
    /\ UNCHANGED <<liveLogicalVer, targetRegion, targetVer, bitrotUsed>>

FsyncPhantomPrimary ==
    /\ compacting = "ReadyToPublish"
    /\ mirrorDurable' = [r \in Regions |-> VisibleMirror(r)]
    /\ primaryVolatile' = [r \in Regions |-> "None"]
    /\ mirrorVolatile' = [r \in Regions |-> "None"]
    /\ liveEpoch' = liveEpoch + 1
    /\ activeRegion' = targetRegion
    /\ baseLogicalVer' = targetVer
    /\ compacting' = "Idle"
    /\ UNCHANGED <<liveLogicalVer, primaryDurable, targetRegion, targetVer, bitrotUsed>>

PowerLossDropCrash ==
    /\ primaryVolatile' = [r \in Regions |-> "None"]
    /\ mirrorVolatile' = [r \in Regions |-> "None"]
    /\ compacting' = "Idle"
    /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                   primaryDurable, mirrorDurable, targetRegion, targetVer, bitrotUsed>>

PowerLossTornPrimaryCrash ==
    /\ \E r \in Regions :
        /\ primaryVolatile[r] /= "None"
        /\ primaryDurable' = [primaryDurable EXCEPT ![r] = "Corrupt"]
        /\ primaryVolatile' = [x \in Regions |-> "None"]
        /\ mirrorVolatile' = [x \in Regions |-> "None"]
        /\ compacting' = "Idle"
        /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                       mirrorDurable, targetRegion, targetVer, bitrotUsed>>

PrimaryBitRot ==
    /\ bitrotUsed = FALSE
    /\ mirrorDurable[activeRegion] = baseLogicalVer
    /\ primaryDurable' = [primaryDurable EXCEPT ![activeRegion] = "Corrupt"]
    /\ bitrotUsed' = TRUE
    /\ UNCHANGED <<liveEpoch, activeRegion, liveLogicalVer, baseLogicalVer,
                   primaryVolatile, mirrorDurable, mirrorVolatile,
                   compacting, targetRegion, targetVer>>

Next ==
    \/ CommitDelta
    \/ StartCompaction
    \/ WritePrimaryOk
    \/ WritePrimaryEIO
    \/ WriteMirrorOk
    \/ FsyncAndPublishOk
    \/ FsyncPhantomPrimary
    \/ PowerLossDropCrash
    \/ PowerLossTornPrimaryCrash
    \/ PrimaryBitRot

Spec == Init /\ [][Next]_vars

(* ---- Formal Safety Invariants ---- *)

RegionIsolationInvariant ==
    compacting /= "Idle" => targetRegion /= activeRegion

ReadableDurabilityInvariant ==
    \/ VisiblePrimary(activeRegion) = baseLogicalVer
    \/ VisibleMirror(activeRegion) = baseLogicalVer

VersionMonotonicityInvariant ==
    baseLogicalVer <= liveLogicalVer

=============================================================================
