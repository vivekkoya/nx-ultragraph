------------------------ MODULE StaticZeroAllocProtocol ------------------------
(*
 * Formal TLA+ specification of `AtomicPhaseGates` + `StrictZeroAlloc` in
 * `crates/hyper_static_stress/src/bin/static_stress.rs`.
 * Proves zero allocation-guard teardown races and deadlock freedom across N workers.
 *)
EXTENDS Naturals, FiniteSets

CONSTANT Workers

VARIABLES mainPc, workerPc, readyCount, go, doneCount, release, allocArmed

vars == <<mainPc, workerPc, readyCount, go, doneCount, release, allocArmed>>

Init ==
    /\ mainPc = "WaitingReady"
    /\ workerPc = [w \in Workers |-> "Spawned"]
    /\ readyCount = 0
    /\ go = FALSE
    /\ doneCount = 0
    /\ release = FALSE
    /\ allocArmed = FALSE

WorkerReady(w) ==
    /\ workerPc[w] = "Spawned"
    /\ readyCount' = readyCount + 1
    /\ workerPc' = [workerPc EXCEPT ![w] = "Ready"]
    /\ UNCHANGED <<mainPc, go, doneCount, release, allocArmed>>

MainArmAndGo ==
    /\ mainPc = "WaitingReady"
    /\ readyCount = Cardinality(Workers)
    /\ allocArmed' = TRUE
    /\ go' = TRUE
    /\ mainPc' = "ArmedAndGo"
    /\ UNCHANGED <<workerPc, readyCount, doneCount, release>>

WorkerEnterHot(w) ==
    /\ workerPc[w] = "Ready"
    /\ go = TRUE
    /\ workerPc' = [workerPc EXCEPT ![w] = "HotZone"]
    /\ UNCHANGED <<mainPc, readyCount, go, doneCount, release, allocArmed>>

WorkerFinishHot(w) ==
    /\ workerPc[w] = "HotZone"
    /\ doneCount' = doneCount + 1
    /\ workerPc' = [workerPc EXCEPT ![w] = "Done"]
    /\ UNCHANGED <<mainPc, readyCount, go, release, allocArmed>>

MainDisarmAndRelease ==
    /\ mainPc = "ArmedAndGo"
    /\ doneCount = Cardinality(Workers)
    /\ allocArmed' = FALSE
    /\ release' = TRUE
    /\ mainPc' = "Disarmed"
    /\ UNCHANGED <<workerPc, readyCount, go, doneCount>>

WorkerExit(w) ==
    /\ workerPc[w] = "Done"
    /\ release = TRUE
    /\ workerPc' = [workerPc EXCEPT ![w] = "Exited"]
    /\ UNCHANGED <<mainPc, readyCount, go, doneCount, release, allocArmed>>

MainFinish ==
    /\ mainPc = "Disarmed"
    /\ \A w \in Workers : workerPc[w] = "Exited"
    /\ mainPc' = "Finished"
    /\ UNCHANGED <<workerPc, readyCount, go, doneCount, release, allocArmed>>

Terminated ==
    /\ mainPc = "Finished"
    /\ UNCHANGED vars

Next ==
    \/ MainArmAndGo
    \/ MainDisarmAndRelease
    \/ MainFinish
    \/ Terminated
    \/ \E w \in Workers :
        \/ WorkerReady(w)
        \/ WorkerEnterHot(w)
        \/ WorkerFinishHot(w)
        \/ WorkerExit(w)

Spec == Init /\ [][Next]_vars

HotZoneRequiresArmedGuard ==
    \A w \in Workers : workerPc[w] = "HotZone" => allocArmed = TRUE

NoWorkerExitsWhileArmed ==
    \A w \in Workers : workerPc[w] = "Exited" => allocArmed = FALSE

=============================================================================
