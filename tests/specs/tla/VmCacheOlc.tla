---------------------------- MODULE VmCacheOlc ----------------------------
(*
 * Formal TLA+ specification for `hyper_engine::vmcache::VmCachePool`
 * Optimistic Lock Coupling (OLC) odd/even version validation under concurrent eviction.
 *)
EXTENDS Naturals

CONSTANT MaxEvictions

VARIABLES version, frameTag, frameData, readerPc, rStartVer, rObsTag, rObsData, writerPc, evictions

vars == <<version, frameTag, frameData, readerPc, rStartVer, rObsTag, rObsData, writerPc, evictions>>

Init ==
    /\ version = 0
    /\ frameTag = 1
    /\ frameData = 1
    /\ readerPc = "Idle"
    /\ rStartVer = 0
    /\ rObsTag = 1
    /\ rObsData = 1
    /\ writerPc = "Idle"
    /\ evictions = 0

WriterAcquire ==
    /\ writerPc = "Idle"
    /\ evictions < MaxEvictions
    /\ version' = version + 1
    /\ writerPc' = "WriteTag"
    /\ UNCHANGED <<frameTag, frameData, readerPc, rStartVer, rObsTag, rObsData, evictions>>

WriterUpdateTag ==
    /\ writerPc = "WriteTag"
    /\ frameTag' = frameTag + 1
    /\ writerPc' = "WriteData"
    /\ UNCHANGED <<version, frameData, readerPc, rStartVer, rObsTag, rObsData, evictions>>

WriterFinishAndUnlock ==
    /\ writerPc = "WriteData"
    /\ frameData' = frameTag
    /\ version' = version + 1
    /\ writerPc' = "Idle"
    /\ evictions' = evictions + 1
    /\ UNCHANGED <<frameTag, readerPc, rStartVer, rObsTag, rObsData>>

ReaderBegin ==
    /\ readerPc = "Idle"
    /\ (version % 2) = 0
    /\ rStartVer' = version
    /\ readerPc' = "ReadPayload"
    /\ UNCHANGED <<version, frameTag, frameData, rObsTag, rObsData, writerPc, evictions>>

ReaderRead ==
    /\ readerPc = "ReadPayload"
    /\ rObsTag' = frameTag
    /\ rObsData' = frameData
    /\ readerPc' = "Validate"
    /\ UNCHANGED <<version, frameTag, frameData, rStartVer, writerPc, evictions>>

ReaderValidate ==
    /\ readerPc = "Validate"
    /\ readerPc' = IF version = rStartVer THEN "Validated" ELSE "Idle"
    /\ UNCHANGED <<version, frameTag, frameData, rStartVer, rObsTag, rObsData, writerPc, evictions>>

ReaderReset ==
    /\ readerPc = "Validated"
    /\ readerPc' = "Idle"
    /\ UNCHANGED <<version, frameTag, frameData, rStartVer, rObsTag, rObsData, writerPc, evictions>>

Next ==
    \/ WriterAcquire \/ WriterUpdateTag \/ WriterFinishAndUnlock
    \/ ReaderBegin \/ ReaderRead \/ ReaderValidate \/ ReaderReset

Spec == Init /\ [][Next]_vars

NoTornValidatedRead ==
    readerPc = "Validated" => (rObsTag = rObsData)

VersionParityMatchesWriter ==
    ((version % 2) = 1) <=> (writerPc /= "Idle")

=============================================================================
