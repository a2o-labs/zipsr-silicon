\* SPDX-License-Identifier: Apache-2.0
\* Copyright 2026 A2O Labs (ZipSR-Silicon Authors)
-------------------------- MODULE ZipSRSilicon --------------------------
EXTENDS Naturals, Integers, FiniteSets

CONSTANTS
    MODE,            \* "pipeline" | "sr"
    MUTANT,          \* "none" | 10 unshadowed mutant IDs (incl. replay_counter_desync)
    MAX_BLOCKS,
    WORDS_PER_BLOCK

VARIABLES
    blockId, txIdx, rxCount, seenBeats, ready,
    packedOk, scaleShiftOk,
    tagIn, tagOut,
    prevScaleBlk, committedScaleBlk, committedNibbleBlk, commitCount,
    srPhase, remBucket, lanesShared, srSum, replayMatch, srStep,
    \* Non-reflexive dual-trace replay state
    srCounter, firstTraceSum, retryTraceSum

pipeVars == <<blockId, txIdx, rxCount, seenBeats, ready, packedOk, scaleShiftOk,
              tagIn, tagOut, prevScaleBlk, committedScaleBlk, committedNibbleBlk, commitCount>>
srVars   == <<srPhase, remBucket, lanesShared, srSum, replayMatch, srStep,
              srCounter, firstTraceSum, retryTraceSum>>
allVars  == <<pipeVars, srVars>>

TagsIn     == {"normal", "subnormal", "neg_nan"}
TagsOut    == {"none", "normal", "subnormal", "neg_nan", "pos_zero", "neg_inf"}
RemBuckets == {"zero", "half", "high"}

\* Deterministic counter-hashed SR output over (counter, remBucket).
CounterSRSum(ctr, rb) ==
    IF rb = "zero" THEN 0
    ELSE IF rb = "high" THEN 2
    ELSE 1 + (ctr % 2)

TypeOK ==
    /\ blockId \in 0..MAX_BLOCKS
    /\ txIdx \in 0..WORDS_PER_BLOCK
    /\ rxCount \in 0..(WORDS_PER_BLOCK + 1)
    /\ seenBeats \subseteq 0..(WORDS_PER_BLOCK - 1)
    /\ ready \in BOOLEAN
    /\ packedOk \in BOOLEAN
    /\ scaleShiftOk \in BOOLEAN
    /\ tagIn \in TagsIn
    /\ tagOut \in TagsOut
    /\ prevScaleBlk \in -1..(MAX_BLOCKS - 1)
    /\ committedScaleBlk \in -1..(MAX_BLOCKS - 1)
    /\ committedNibbleBlk \in -1..(MAX_BLOCKS - 1)
    /\ commitCount \in 0..MAX_BLOCKS
    /\ srPhase \in 0..2
    /\ remBucket \in RemBuckets
    /\ lanesShared \in BOOLEAN
    /\ srSum \in 0..2
    /\ replayMatch \in BOOLEAN
    /\ srStep \in 0..5
    /\ srCounter \in 0..3
    /\ firstTraceSum \in 0..2
    /\ retryTraceSum \in 0..2

InitPipeline ==
    /\ blockId = 0 /\ txIdx = 0 /\ rxCount = 0 /\ seenBeats = {}
    /\ ready \in BOOLEAN /\ packedOk = TRUE /\ scaleShiftOk = TRUE
    /\ tagIn \in TagsIn /\ tagOut = "none"
    /\ prevScaleBlk = -1 /\ committedScaleBlk = -1 /\ committedNibbleBlk = -1
    /\ commitCount = 0
    /\ srPhase = 0 /\ remBucket = "zero" /\ lanesShared = FALSE
    /\ srSum = 0 /\ replayMatch = TRUE /\ srStep = 0
    /\ srCounter = 0 /\ firstTraceSum = 0 /\ retryTraceSum = 0

InitSR ==
    /\ blockId = 0 /\ txIdx = 0 /\ rxCount = 0 /\ seenBeats = {}
    /\ ready = TRUE /\ packedOk = TRUE /\ scaleShiftOk = TRUE
    /\ tagIn = "normal" /\ tagOut = "none"
    /\ prevScaleBlk = -1 /\ committedScaleBlk = -1 /\ committedNibbleBlk = -1
    /\ commitCount = 0
    /\ srPhase = 0 /\ remBucket \in RemBuckets /\ lanesShared = FALSE
    /\ srSum = 0 /\ replayMatch = TRUE /\ srStep = 0
    /\ srCounter \in 0..1 /\ firstTraceSum = 0 /\ retryTraceSum = 0

Init ==
    IF MODE = "pipeline" THEN InitPipeline ELSE InitSR

ToggleBackpressure ==
    /\ MODE = "pipeline" /\ blockId < MAX_BLOCKS /\ txIdx < WORDS_PER_BLOCK
    /\ ready' = ~ready
    /\ UNCHANGED <<blockId, txIdx, rxCount, seenBeats, packedOk, scaleShiftOk,
                   tagIn, tagOut, prevScaleBlk, committedScaleBlk, committedNibbleBlk, commitCount>>
    /\ UNCHANGED srVars

AcceptBeat ==
    /\ MODE = "pipeline" /\ blockId < MAX_BLOCKS /\ txIdx < WORDS_PER_BLOCK /\ ready = TRUE
    /\ txIdx' = txIdx + 1 /\ rxCount' = rxCount + 1
    /\ seenBeats' = seenBeats \cup {txIdx}
    /\ ready' \in BOOLEAN
    /\ packedOk' = IF MUTANT = "word392_cross_align" /\ txIdx = (WORDS_PER_BLOCK - 1) THEN FALSE ELSE packedOk
    /\ scaleShiftOk' = IF MUTANT = "scale_shift_offby1" /\ txIdx = 4 THEN FALSE ELSE scaleShiftOk
    /\ UNCHANGED <<blockId, tagIn, tagOut, prevScaleBlk, committedScaleBlk, committedNibbleBlk, commitCount>>
    /\ UNCHANGED srVars

MutantDropBeat ==
    /\ MODE = "pipeline" /\ MUTANT = "handshake_drop"
    /\ blockId < MAX_BLOCKS /\ txIdx < WORDS_PER_BLOCK /\ ready = FALSE
    /\ txIdx' = txIdx + 1
    /\ UNCHANGED <<blockId, rxCount, seenBeats, ready, packedOk, scaleShiftOk,
                   tagIn, tagOut, prevScaleBlk, committedScaleBlk, committedNibbleBlk, commitCount>>
    /\ UNCHANGED srVars

MutantDuplicateBeat ==
    /\ MODE = "pipeline" /\ MUTANT = "duplicate_beat"
    /\ blockId < MAX_BLOCKS /\ txIdx < WORDS_PER_BLOCK
    /\ rxCount < WORDS_PER_BLOCK + 1 /\ seenBeats # {} /\ ready = TRUE
    /\ rxCount' = rxCount + 1
    /\ UNCHANGED <<blockId, txIdx, seenBeats, ready, packedOk, scaleShiftOk,
                   tagIn, tagOut, prevScaleBlk, committedScaleBlk, committedNibbleBlk, commitCount>>
    /\ UNCHANGED srVars

CommitBlock ==
    /\ MODE = "pipeline" /\ blockId < MAX_BLOCKS
    /\ txIdx = WORDS_PER_BLOCK /\ rxCount = WORDS_PER_BLOCK
    /\ tagOut' =
        IF MUTANT = "subnormal_flush" /\ tagIn = "subnormal" THEN "pos_zero"
        ELSE IF MUTANT = "nan_sign_flip" /\ tagIn = "neg_nan" THEN "neg_inf"
        ELSE tagIn
    /\ committedNibbleBlk' = blockId
    /\ committedScaleBlk' = IF MUTANT = "stale_scale_tear" /\ blockId >= 1 THEN prevScaleBlk ELSE blockId
    /\ prevScaleBlk' = blockId /\ commitCount' = commitCount + 1
    /\ blockId' = blockId + 1 /\ txIdx' = 0 /\ rxCount' = 0 /\ seenBeats' = {}
    /\ ready' \in BOOLEAN
    /\ UNCHANGED <<packedOk, scaleShiftOk, tagIn>>
    /\ UNCHANGED srVars

SRDecide ==
    /\ MODE = "sr" /\ srPhase = 0
    /\ srPhase' = 1 /\ srStep' = srStep + 1
    /\ lanesShared' = (MUTANT = "lfsr_lane_alias")
    /\ srSum' =
        IF remBucket = "zero" THEN 0
        ELSE IF remBucket = "high" THEN 2
        ELSE IF MUTANT = "carry_truncation" THEN 0
        ELSE 1
    /\ firstTraceSum' = CounterSRSum(srCounter, remBucket)
    /\ retryTraceSum' = 0
    /\ replayMatch' = TRUE
    /\ UNCHANGED <<remBucket, srCounter>>
    /\ UNCHANGED pipeVars

\* Non-reflexive dual-trace retry replay: re-evaluates CounterSRSum from counter tuple!
SRReplay ==
    /\ MODE = "sr" /\ srPhase = 1
    /\ srPhase' = 2 /\ srStep' = srStep + 1
    /\ LET retryCtr == IF MUTANT = "replay_counter_desync" THEN srCounter + 1 ELSE srCounter
       IN /\ retryTraceSum' = CounterSRSum(retryCtr, remBucket)
          /\ replayMatch' = (CounterSRSum(retryCtr, remBucket) = firstTraceSum)
    /\ UNCHANGED <<remBucket, lanesShared, srSum, srCounter, firstTraceSum>>
    /\ UNCHANGED pipeVars

SRResetNext ==
    /\ MODE = "sr" /\ srPhase = 2 /\ srStep = 2
    /\ srPhase' = 0 /\ remBucket' \in RemBuckets /\ lanesShared' = FALSE
    /\ srSum' = 0 /\ replayMatch' = TRUE /\ srStep' = srStep + 1
    /\ srCounter' = (srCounter + 1) % 2
    /\ firstTraceSum' = 0 /\ retryTraceSum' = 0
    /\ UNCHANGED pipeVars

DoneStutter ==
    /\ ((MODE = "pipeline" /\ blockId = MAX_BLOCKS) \/ (MODE = "sr" /\ srPhase = 2 /\ srStep = 5))
    /\ UNCHANGED allVars

Next ==
    \/ ToggleBackpressure \/ AcceptBeat \/ MutantDropBeat \/ MutantDuplicateBeat
    \/ CommitBlock \/ SRDecide \/ SRReplay \/ SRResetNext \/ DoneStutter

Spec == Init /\ [][Next]_allVars

NoBeatDrop            == txIdx <= rxCount
NoBeatDuplicate       == rxCount = Cardinality(seenBeats)
ExactWord392Packing   == packedOk = TRUE
ExactScaleAlignment   == scaleShiftOk = TRUE
SpecialValuePreserved == (tagOut = "none") \/ (tagOut = tagIn)
AtomicBlockCommit     == committedNibbleBlk = committedScaleBlk
CrossLaneIndependence == ~lanesShared
UnbiasedCarryDecision == (srPhase = 0) \/ (remBucket # "half") \/ (srSum = 1)
DeterministicReplay   == (srPhase # 2) \/ (retryTraceSum = firstTraceSum /\ replayMatch = TRUE)
=============================================================================
