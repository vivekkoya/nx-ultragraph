--------------------------- MODULE PureTpcSpscMesh ---------------------------
(*
 * Formal TLA+ specification for `hyper_engine::tpc_runtime::PureTpcGraphEngine`
 * Pure Shared-Nothing Thread-Per-Core (TPC) 3-vertex diamond over 2 cores and
 * bounded 2-slot lock-free SPSC rings (`q01`, `q10`):
 *   - Core 0 owns vertex 0 (source, d0 = 0) and vertex 2 (edges 0->2 local, 0->1 & 2->1 via q01).
 *   - Core 1 owns vertex 1 (edge 1->2 via q10).
 * Verifies SPSC capacity bounds, out-of-order re-relaxation (d1: 2 -> 1), and exact quiescence.
 *)
EXTENDS Naturals, Sequences

CONSTANT Inf

VARIABLES d0, d1, d2, v0Sent1, v0Sent2, v2Sent1, v1Sent2, q01, q10

vars == <<d0, d1, d2, v0Sent1, v0Sent2, v2Sent1, v1Sent2, q01, q10>>

Init ==
    /\ d0 = 0
    /\ d1 = Inf
    /\ d2 = Inf
    /\ v0Sent1 = FALSE
    /\ v0Sent2 = FALSE
    /\ v2Sent1 = TRUE
    /\ v1Sent2 = TRUE
    /\ q01 = <<>>
    /\ q10 = <<>>

Core0Local0To2 ==
    /\ ~v0Sent2
    /\ d0 < Inf
    /\ v0Sent2' = TRUE
    /\ IF d0 + 1 < d2 THEN
          /\ d2' = d0 + 1
          /\ v2Sent1' = FALSE
       ELSE
          /\ UNCHANGED <<d2, v2Sent1>>
    /\ UNCHANGED <<d0, d1, v0Sent1, v1Sent2, q01, q10>>

Core0Send0To1 ==
    /\ ~v0Sent1
    /\ d0 < Inf
    /\ Len(q01) < 2
    /\ q01' = Append(q01, d0 + 1)
    /\ v0Sent1' = TRUE
    /\ UNCHANGED <<d0, d1, d2, v0Sent2, v2Sent1, v1Sent2, q10>>

Core0Send2To1 ==
    /\ ~v2Sent1
    /\ d2 < Inf
    /\ Len(q01) < 2
    /\ q01' = Append(q01, d2 + 1)
    /\ v2Sent1' = TRUE
    /\ UNCHANGED <<d0, d1, d2, v0Sent1, v0Sent2, v1Sent2, q10>>

Core1ConsumeQ01 ==
    /\ Len(q01) > 0
    /\ LET msg == Head(q01) IN
       /\ q01' = Tail(q01)
       /\ IF msg < d1 THEN
             /\ d1' = msg
             /\ v1Sent2' = FALSE
          ELSE
             /\ UNCHANGED <<d1, v1Sent2>>
       /\ UNCHANGED <<d0, d2, v0Sent1, v0Sent2, v2Sent1, q10>>

Core1Send1To2 ==
    /\ ~v1Sent2
    /\ d1 < Inf
    /\ Len(q10) < 2
    /\ q10' = Append(q10, d1 + 1)
    /\ v1Sent2' = TRUE
    /\ UNCHANGED <<d0, d1, d2, v0Sent1, v0Sent2, v2Sent1, q01>>

Core0ConsumeQ10 ==
    /\ Len(q10) > 0
    /\ LET msg == Head(q10) IN
       /\ q10' = Tail(q10)
       /\ IF msg < d2 THEN
             /\ d2' = msg
             /\ v2Sent1' = FALSE
          ELSE
             /\ UNCHANGED <<d2, v2Sent1>>
       /\ UNCHANGED <<d0, d1, v0Sent1, v0Sent2, v1Sent2, q01>>

QuiescentStutter ==
    /\ v0Sent1 /\ v0Sent2 /\ v2Sent1 /\ v1Sent2
    /\ Len(q01) = 0 /\ Len(q10) = 0
    /\ UNCHANGED vars

Next ==
    \/ Core0Local0To2 \/ Core0Send0To1 \/ Core0Send2To1
    \/ Core1ConsumeQ01 \/ Core1Send1To2 \/ Core0ConsumeQ10
    \/ QuiescentStutter

Spec == Init /\ [][Next]_vars

SpscBoundedCapacity ==
    /\ Len(q01) <= 2
    /\ Len(q10) <= 2

QuiescenceExactShortestPaths ==
    (v0Sent1 /\ v0Sent2 /\ v2Sent1 /\ v1Sent2 /\ Len(q01) = 0 /\ Len(q10) = 0)
        => (d0 = 0 /\ d1 = 1 /\ d2 = 1)

=============================================================================
