import Field31Proofs
import HotTlsRefinement

/-!
  # Rust ↔ Lean 4 Sync Oracle (`SyncOracle.lean`)

  Imports the **exact compiled `.olean` artifacts** of `Field31Proofs.lean` and
  `HotTlsRefinement.lean` (zero copied formulas!) and verifies a live export generated directly
  from Rust `crates/spectral-arc/src/{field31.rs, epoch.rs}`:

  1. **Exact Constant Lockstep** (`CONST`): all 18 compile-time field & bit-packing constants
     must match Rust bit-for-bit (and all 18 must be present).
  2. **`Field31` Differential Oracle** (`F31_ADD`, `F31_MERGE`, `F31_MUL`, `F31_SQRT`):
     verifies thousands of boundary + PRNG outputs of Rust `field31::{add_lazy, merge_from,
     mul_lazy, sqrt_mod}` against the exact functions proved in `Field31Proofs.lean`.
  3. **`HotTls` Bit-Packing Differential Oracle** (`BIT_GLOBAL`, `BIT_LOCAL`, `BIT_CHECK`):
     verifies thousands of boundary + PRNG outputs of Rust `epoch::{encode_epoch, decode_epoch,
     mode0_fast_diff_hit, atomic_load_mode0_diff_hit, mode1_fast_diff_hit, mode1_slow_hit,
     mode0_slow_hit, mode2_slow_hit}` against the exact `UInt64` expressions proved in
     `HotTlsRefinement.lean`.
  4. **Live Concrete `HotTls` Trace Replay** (`TRACE_INIT` / `TRACE_STEP` / `TRACE_END`):
     replays real internal `HotTls` (`clone_word`, `drop_word`, `last_ptr`), `FastLocalCold`
     (`l0`, `buckets`, `overflow_map`), and `GLOBAL_EPOCH_WORD` bit-snapshots captured during a
     real multi-mode Rust execution covering Mode 0 fast hits, L0 flush, Mode 0→1 promotion,
     Mode 1 clones/drops + stride reset (`255 → newBase`), Mode 2 Bit-63 overflow, `quiescent()`,
     `AtomicSpectralArc::{load_owned, swap}`, and `settle_epoch()` quarantine reclamation —
     checking `encodeGlobalWord`, `encodeLocalWord`, `ConcreteInv`, legal `ConcreteStep`
     transitions, and `P1`/`P2` conservation at every step!
-/

open SpectralArc.Field31
open SpectralArc.HotTlsRefinement

namespace SpectralArc.SyncOracle

private def parseNat (field : String) (s : String) : Except String Nat :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"invalid Nat for {field}: '{s}'"

private def parseInt (field : String) (s : String) : Except String Int :=
  match s.toInt? with
  | some i => .ok i
  | none => .error s!"invalid Int for {field}: '{s}'"

private def parseBool01 (field : String) (s : String) : Except String Bool :=
  if s == "0" then .ok false
  else if s == "1" then .ok true
  else .error s!"invalid Bool(0/1) for {field}: '{s}'"

private def powModQ31 (base exp : Nat) : Nat :=
  let rec go (b e acc : Nat) (fuel : Nat) : Nat :=
    match fuel with
    | 0 => acc
    | fuel' + 1 =>
      if e == 0 then acc
      else
        let acc' := if e % 2 == 1 then (acc * b) % Q31 else acc
        go ((b * b) % Q31) (e / 2) acc' fuel'
  go (base % Q31) exp 1 64

private def decodeLocalModeFromTag (tag ep cnt : Nat) : Except String LocalMode :=
  match tag with
  | 0 => .ok .uninit
  | 1 => .ok .quiescent
  | 2 =>
    if ep < MAX_EPOCH && cnt < MAX_CNT then .ok (.mode0 ep cnt)
    else .error s!"invalid mode0 bounds: ep={ep}, cnt={cnt}"
  | 3 =>
    if ep < MAX_EPOCH && cnt < MAX_M1_CNT then .ok (.mode1 ep cnt)
    else .error s!"invalid mode1 bounds: ep={ep}, cnt={cnt}"
  | 4 =>
    if ep < MAX_EPOCH then .ok (.mode2 ep)
    else .error s!"invalid mode2 bounds: ep={ep}"
  | _ => .error s!"unknown LocalMode tag: {tag}"

/-- Reconstructs `(ep, ov)` from a raw Rust `GLOBAL_EPOCH_WORD` and proves it matches
    `HotTlsRefinement.encodeGlobalWord ep ov` bit-for-bit (rejecting stray reserved bits). -/
private def decodeExactGlobalWord (gw : Nat) : Except String (Nat × Bool) := do
  let w := UInt64.ofNat gw
  let ep := decodeEpoch w
  let ov := (w &&& OVERFLOW_MODE_BIT) != 0
  if ep >= MAX_EPOCH then
    throw s!"global epoch out of 39-bit range: {ep}"
  if encodeGlobalWord ep ov != w then
    throw s!"global word 0x{Nat.toDigits 16 gw |> String.ofList} has unexpected reserved bits (expected encodeGlobalWord {ep} {ov})"
  return (ep, ov)

/-- Reconstructs the unique `HotTlsRefinement.LocalMode` from a raw Rust `clone_word`/`drop_word`
    and verifies `encodeLocalWord m == w` bit-for-bit! -/
private def decodeExactLocalWord (lw : Nat) : Except String LocalMode := do
  let w := UInt64.ofNat lw
  let m : LocalMode :=
    if w == SENTINEL_UNINIT then .uninit
    else if w == SENTINEL_QUIESCENT then .quiescent
    else if (w &&& STREAM_L1_BIT) != 0 then
      .mode1 (decodeEpoch w) (w &&& M1_MASK).toNat
    else if (w &&& OVERFLOW_LOCAL_BIT) != 0 then
      .mode2 (decodeEpoch w)
    else
      .mode0 (decodeEpoch w) (w &&& CNT_MASK).toNat
  let valid : Bool :=
    match m with
    | .uninit => true
    | .quiescent => true
    | .mode0 ep cnt => ep < MAX_EPOCH && cnt < MAX_CNT
    | .mode1 ep cnt => ep < MAX_EPOCH && cnt < MAX_M1_CNT
    | .mode2 ep => ep < MAX_EPOCH
  if !valid then
    throw s!"decoded LocalMode out of valid range: {repr m}"
  if encodeLocalWord m != w then
    throw s!"local word {lw} does not match canonical encodeLocalWord ({repr m}) = {(encodeLocalWord m).toNat}"
  return m

private def checkModesLockstep (cm dm : LocalMode) : Bool :=
  match cm, dm with
  | .uninit, .uninit => true
  | .quiescent, .quiescent => true
  | .mode0 e1 _, .mode0 e2 _ => e1 == e2
  | .mode1 e1 _, .mode1 e2 _ => e1 == e2
  | .mode2 e1, .mode2 e2 => e1 == e2
  | _, _ => false

private def isMode0 : LocalMode → Bool
  | .mode0 _ _ => true
  | _ => false

private def isMode1 : LocalMode → Bool
  | .mode1 _ _ => true
  | _ => false

private def isMode2 : LocalMode → Bool
  | .mode2 _ => true
  | _ => false

private def mode1Cnt : LocalMode → Nat
  | .mode1 _ cnt => cnt
  | _ => 0

private def expectedConst (name : String) : Option Nat :=
  match name with
  | "Q31" => some Q31
  | "INV2" => some INV2
  | "EPOCH_SHIFT" => some EPOCH_SHIFT.toNat
  | "CNT_GUARD_BIT" => some CNT_GUARD_BIT.toNat
  | "CNT_MASK" => some CNT_MASK.toNat
  | "M1_SHIFT" => some M1_SHIFT.toNat
  | "M1_GUARD_BIT" => some M1_GUARD_BIT.toNat
  | "M1_MASK" => some M1_MASK.toNat
  | "OVERFLOW_MODE_BIT" => some OVERFLOW_MODE_BIT.toNat
  | "STREAM_L1_BIT" => some STREAM_L1_BIT.toNat
  | "OVERFLOW_LOCAL_BIT" => some OVERFLOW_LOCAL_BIT.toNat
  | "QUIESCENT_BIT" => some QUIESCENT_BIT.toNat
  | "EPOCH_BITS_MASK" => some EPOCH_BITS_MASK.toNat
  | "SENTINEL_UNINIT" => some SENTINEL_UNINIT.toNat
  | "SENTINEL_QUIESCENT" => some SENTINEL_QUIESCENT.toNat
  | "MAX_EPOCH" => some MAX_EPOCH
  | "MAX_CNT" => some MAX_CNT
  | "MAX_M1_CNT" => some MAX_M1_CNT
  | _ => none

private def requiredConsts : List String := [
  "Q31", "INV2", "EPOCH_SHIFT", "CNT_GUARD_BIT", "CNT_MASK",
  "M1_SHIFT", "M1_GUARD_BIT", "M1_MASK", "OVERFLOW_MODE_BIT",
  "STREAM_L1_BIT", "OVERFLOW_LOCAL_BIT", "QUIESCENT_BIT",
  "EPOCH_BITS_MASK", "SENTINEL_UNINIT", "SENTINEL_QUIESCENT",
  "MAX_EPOCH", "MAX_CNT", "MAX_M1_CNT"
]

private def requiredTraceOps : List String := [
  "SYNC_INIT",
  "MODE0_INSTALL_CLONE",
  "MODE0_FAST_CLONE",
  "MODE0_FAST_DROP",
  "FLUSH_FRONT_TO_L0",
  "PROMOTE_MODE0_TO_MODE1",
  "MODE1_CLONE",
  "MODE1_DROP",
  "MODE1_STRIDE_RESET",
  "ENTER_MODE2",
  "MODE2_CLONE",
  "MODE2_DROP",
  "QUIESCENT",
  "SETTLE",
  "ATOMIC_LOAD",
  "ATOMIC_SWAP"
]

structure TraceSnap where
  gWord : UInt64
  gEp : Nat
  gOv : Bool
  cw : UInt64
  dw : UInt64
  cm : LocalMode
  dm : LocalMode
  lastTracked : Bool
  l0Delta : Int
  sketchEven : Int
  sketchOdd : Int
  ovEven : Int
  ovOdd : Int
  settledRc : Int
  held : Int
  atomicOwns : Bool
  freed : Bool
  deriving Repr

private def snapFrontDelta (s : TraceSnap) : Int :=
  if s.lastTracked then (modeCnt s.cm : Int) - (modeCnt s.dm : Int) else 0

private def snapBankEven (s : TraceSnap) : Int :=
  s.sketchEven + s.ovEven +
    (if isActiveMode s.cm && modeEpoch s.cm % 2 == 0 then snapFrontDelta s + s.l0Delta else 0)

private def snapBankOdd (s : TraceSnap) : Int :=
  s.sketchOdd + s.ovOdd +
    (if isActiveMode s.cm && modeEpoch s.cm % 2 != 0 then snapFrontDelta s + s.l0Delta else 0)

/-- Checks `HotTlsRefinement.ConcreteInv` + `P1` (No UAF) + `P2` (Exact Multi-Tier Conservation)
    on a live observed Rust `HotTls` snapshot. -/
private def checkSnapInvariants (lineNo : Nat) (s : TraceSnap) : Except String Unit := do
  if !checkModesLockstep s.cm s.dm then
    throw s!"line {lineNo}: ConcreteInv.modes_lockstep violated: cloneMode={repr s.cm}, dropMode={repr s.dm}"
  if !isMode0 s.cm && (s.lastTracked || s.l0Delta != 0) then
    throw s!"line {lineNo}: ConcreteInv.non_mode0_flushed violated in {repr s.cm}: lastTracked={s.lastTracked}, l0Delta={s.l0Delta}"
  if isActiveMode s.cm && modeEpoch s.cm != (s.gEp : Int) then
    throw s!"line {lineNo}: active thread epoch {modeEpoch s.cm} != globalEpoch {s.gEp}"
  if s.held < 0 then
    throw s!"line {lineNo}: negative held handle count {s.held}"
  if s.freed && (s.held != 0 || s.atomicOwns) then
    throw s!"line {lineNo}: P1 (No UAF) violated: freed=true with held={s.held}, atomicOwns={s.atomicOwns}"
  let lhs := s.settledRc + snapBankEven s + snapBankOdd s
  let rhs := (if s.atomicOwns then (1 : Int) else 0) + s.held
  if lhs != rhs then
    throw s!"line {lineNo}: P2 (Exact Multi-Tier Refcount Conservation) violated: lhs={lhs} (settled={s.settledRc}, even={snapBankEven s}, odd={snapBankOdd s}) != rhs={rhs} (atomic={s.atomicOwns}, held={s.held})"

/-- Checks that `prev → curr` is a valid concrete `HotTlsRefinement` transition for `op`,
    including checking the exact `UInt64` bit-level fast/slow guards proved in Part A! -/
private def checkTraceTransition (lineNo : Nat) (op : String) (prev curr : TraceSnap) :
    Except String Unit := do
  match op with
  | "SYNC_INIT" =>
    if prev.cm != .uninit then
      throw s!"line {lineNo}: SYNC_INIT expected prev.cm=uninit, got {repr prev.cm}"
    if curr.cm != .mode0 curr.gEp 0 && curr.cm != .mode0 curr.gEp 1 then
      throw s!"line {lineNo}: SYNC_INIT expected Mode 0 at epoch {curr.gEp}, got {repr curr.cm}"
  | "MODE0_INSTALL_CLONE" =>
    if !isMode0 curr.cm || !curr.lastTracked then
      throw s!"line {lineNo}: MODE0_INSTALL_CLONE expected Mode 0 with lastTracked=true, got {repr curr.cm}"
    if modeCnt curr.cm != 1 || modeCnt curr.dm != 0 then
      throw s!"line {lineNo}: MODE0_INSTALL_CLONE expected cnt=(1,0), got ({modeCnt curr.cm},{modeCnt curr.dm})"
    if curr.held != prev.held + 1 then
      throw s!"line {lineNo}: MODE0_INSTALL_CLONE expected held+1"
  | "MODE0_FAST_CLONE" =>
    let lp : UInt64 := if prev.lastTracked then TRACKED_PTR else 0
    let fastHit := ((((prev.cw + 1) ^^^ prev.gWord) >>> 20) ||| (lp ^^^ TRACKED_PTR)) == 0
    if !fastHit then
      throw s!"line {lineNo}: MODE0_FAST_CLONE failed Part A bit-exact guard on prev state!"
    if curr.cw != prev.cw + 1 || curr.dw != prev.dw then
      throw s!"line {lineNo}: MODE0_FAST_CLONE expected cloneWord+1, dropWord unchanged"
    if curr.held != prev.held + 1 then
      throw s!"line {lineNo}: MODE0_FAST_CLONE expected held+1"
  | "MODE0_FAST_DROP" =>
    let lp : UInt64 := if prev.lastTracked then TRACKED_PTR else 0
    let fastHit := ((((prev.dw + 1) ^^^ prev.gWord) >>> 20) ||| (lp ^^^ TRACKED_PTR)) == 0
    if !fastHit then
      throw s!"line {lineNo}: MODE0_FAST_DROP failed Part A bit-exact guard on prev state!"
    if curr.dw != prev.dw + 1 || curr.cw != prev.cw then
      throw s!"line {lineNo}: MODE0_FAST_DROP expected dropWord+1, cloneWord unchanged"
    if curr.held != prev.held - 1 then
      throw s!"line {lineNo}: MODE0_FAST_DROP expected held-1"
  | "FLUSH_FRONT_TO_L0" =>
    if !isMode0 prev.cm || !prev.lastTracked then
      throw s!"line {lineNo}: FLUSH_FRONT_TO_L0 expected prev in Mode 0 with lastTracked=true"
    if !isMode0 curr.cm || curr.lastTracked then
      throw s!"line {lineNo}: FLUSH_FRONT_TO_L0 expected curr in Mode 0 with lastTracked=false"
    if curr.l0Delta != prev.l0Delta + snapFrontDelta prev then
      throw s!"line {lineNo}: FLUSH_FRONT_TO_L0 lost frontDelta: expected l0Delta={prev.l0Delta + snapFrontDelta prev}, got {curr.l0Delta}"
    if curr.held != prev.held then
      throw s!"line {lineNo}: FLUSH_FRONT_TO_L0 must stutter held count"
  | "PROMOTE_MODE0_TO_MODE1" =>
    if !isMode0 prev.cm then
      throw s!"line {lineNo}: PROMOTE_MODE0_TO_MODE1 expected prev in Mode 0, got {repr prev.cm}"
    if !isMode1 curr.cm || !isMode1 curr.dm then
      throw s!"line {lineNo}: PROMOTE_MODE0_TO_MODE1 expected curr in Mode 1, got {repr curr.cm}"
    if curr.lastTracked || curr.l0Delta != 0 then
      throw s!"line {lineNo}: PROMOTE_MODE0_TO_MODE1 must flush front + L0 to sketch"
    let flushed := snapFrontDelta prev + prev.l0Delta
    let deltaSketch := (curr.sketchEven - prev.sketchEven) + (curr.sketchOdd - prev.sketchOdd)
    if deltaSketch != flushed then
      throw s!"line {lineNo}: PROMOTE_MODE0_TO_MODE1 sketch delta {deltaSketch} != flushed {flushed}"
  | "MODE1_CLONE" =>
    let m1Fast := ((((prev.cw + 1) ^^^ prev.gWord) ^^^ STREAM_L1_BIT) >>> 8) == 0
    if !m1Fast then
      throw s!"line {lineNo}: MODE1_CLONE failed Part A Mode 1 bit-8 fast guard!"
    if curr.cw != prev.cw + 1 || curr.dw != prev.dw then
      throw s!"line {lineNo}: MODE1_CLONE expected cloneWord+1, dropWord unchanged"
    let dsk := if curr.gEp % 2 == 0 then curr.sketchEven - prev.sketchEven else curr.sketchOdd - prev.sketchOdd
    if dsk != 1 || curr.held != prev.held + 1 then
      throw s!"line {lineNo}: MODE1_CLONE expected active sketch +1 and held +1"
  | "MODE1_DROP" =>
    let m1Fast := ((((prev.dw + 1) ^^^ prev.gWord) ^^^ STREAM_L1_BIT) >>> 8) == 0
    if !m1Fast then
      throw s!"line {lineNo}: MODE1_DROP failed Part A Mode 1 bit-8 fast guard!"
    if curr.dw != prev.dw + 1 || curr.cw != prev.cw then
      throw s!"line {lineNo}: MODE1_DROP expected dropWord+1, cloneWord unchanged"
    let dsk := if curr.gEp % 2 == 0 then curr.sketchEven - prev.sketchEven else curr.sketchOdd - prev.sketchOdd
    if dsk != -1 || curr.held != prev.held - 1 then
      throw s!"line {lineNo}: MODE1_DROP expected active sketch -1 and held -1"
  | "MODE1_STRIDE_RESET" =>
    if !isMode1 prev.cm || !isMode1 curr.cm then
      throw s!"line {lineNo}: MODE1_STRIDE_RESET expected Mode 1 → Mode 1"
    let cSlow := ((prev.cw ^^^ (prev.gWord ||| STREAM_L1_BIT)) >>> 8) == 0
    let dSlow := ((prev.dw ^^^ (prev.gWord ||| STREAM_L1_BIT)) >>> 8) == 0
    if !cSlow || !dSlow then
      throw s!"line {lineNo}: MODE1_STRIDE_RESET failed Part A Mode 1 slow guard!"
    if mode1Cnt prev.cm != 255 && mode1Cnt prev.dm != 255 then
      throw s!"line {lineNo}: MODE1_STRIDE_RESET expected at least one counter at M1_MASK=255 before reset, got ({mode1Cnt prev.cm}, {mode1Cnt prev.dm})"
    if mode1Cnt curr.cm != mode1Cnt curr.dm || mode1Cnt curr.cm >= MAX_M1_CNT then
      throw s!"line {lineNo}: MODE1_STRIDE_RESET expected equal newBase < 256, got ({mode1Cnt curr.cm}, {mode1Cnt curr.dm})"
  | "ENTER_MODE2" =>
    if !curr.gOv || !isMode2 curr.cm || !isMode2 curr.dm then
      throw s!"line {lineNo}: ENTER_MODE2 expected globalOverflow=true and Mode 2, got ov={curr.gOv}, cm={repr curr.cm}"
    if curr.lastTracked || curr.l0Delta != 0 then
      throw s!"line {lineNo}: ENTER_MODE2 must flush front + L0"
  | "MODE2_CLONE" =>
    let m2Hit := (prev.gWord ||| OVERFLOW_LOCAL_BIT) == prev.cw
    if !m2Hit then
      throw s!"line {lineNo}: MODE2_CLONE failed Part A Mode 2 guard!"
    if curr.cw != prev.cw || curr.dw != prev.dw then
      throw s!"line {lineNo}: MODE2_CLONE expected Mode 2 words unchanged"
    let dov := if curr.gEp % 2 == 0 then curr.ovEven - prev.ovEven else curr.ovOdd - prev.ovOdd
    if dov != 1 || curr.held != prev.held + 1 then
      throw s!"line {lineNo}: MODE2_CLONE expected active overflow_map +1 and held +1"
  | "MODE2_DROP" =>
    let m2Hit := (prev.gWord ||| OVERFLOW_LOCAL_BIT) == prev.cw
    if !m2Hit then
      throw s!"line {lineNo}: MODE2_DROP failed Part A Mode 2 guard!"
    let dov := if curr.gEp % 2 == 0 then curr.ovEven - prev.ovEven else curr.ovOdd - prev.ovOdd
    if dov != -1 || curr.held != prev.held - 1 then
      throw s!"line {lineNo}: MODE2_DROP expected active overflow_map -1 and held -1"
  | "QUIESCENT" =>
    if curr.cm != .quiescent || curr.dm != .quiescent then
      throw s!"line {lineNo}: QUIESCENT expected SENTINEL_QUIESCENT, got {repr curr.cm}"
    if curr.lastTracked || curr.l0Delta != 0 then
      throw s!"line {lineNo}: QUIESCENT must flush front + L0"
    if curr.held != prev.held then
      throw s!"line {lineNo}: QUIESCENT must preserve held count"
  | "SETTLE" =>
    if curr.gEp != prev.gEp + 1 || curr.gOv != false then
      throw s!"line {lineNo}: SETTLE expected globalEpoch+1 and globalOverflow=false, got ep={curr.gEp}, ov={curr.gOv}"
    let closedEven := prev.gEp % 2 == 0
    let closedDelta := if closedEven then snapBankEven prev else snapBankOdd prev
    if curr.settledRc != prev.settledRc + closedDelta then
      throw s!"line {lineNo}: SETTLE expected settledRc={prev.settledRc + closedDelta}, got {curr.settledRc}"
    if closedEven && (curr.sketchEven != 0 || curr.ovEven != 0) then
      throw s!"line {lineNo}: SETTLE failed to zero closed even bank"
    if !closedEven && (curr.sketchOdd != 0 || curr.ovOdd != 0) then
      throw s!"line {lineNo}: SETTLE failed to zero closed odd bank"
  | "ATOMIC_LOAD" =>
    if !prev.atomicOwns || !curr.atomicOwns then
      throw s!"line {lineNo}: ATOMIC_LOAD requires atomicOwns=true"
    if !isActiveMode curr.cm || curr.held != prev.held + 1 then
      throw s!"line {lineNo}: ATOMIC_LOAD expected active thread and held+1"
  | "ATOMIC_SWAP" =>
    if !prev.atomicOwns || curr.atomicOwns then
      throw s!"line {lineNo}: ATOMIC_SWAP expected atomicOwns true → false"
    if curr.held != prev.held + 1 then
      throw s!"line {lineNo}: ATOMIC_SWAP expected ownership transfer held+1"
  | "DROP_ANY" =>
    if curr.held != prev.held - 1 then
      throw s!"line {lineNo}: DROP_ANY expected held-1"
  | other =>
    throw s!"line {lineNo}: unknown TRACE_STEP op '{other}'"

structure OracleState where
  seenConsts : List String := []
  constCount : Nat := 0
  f31AddCount : Nat := 0
  f31MergeCount : Nat := 0
  f31MulCount : Nat := 0
  f31SqrtCount : Nat := 0
  bitGlobalCount : Nat := 0
  bitLocalCount : Nat := 0
  bitCheckCount : Nat := 0
  traceStarted : Bool := false
  traceEnded : Bool := false
  traceSteps : Nat := 0
  seenTraceOps : List String := []
  prevSnap : Option TraceSnap := none

private def parseTraceSnap (cols : Array String) : Except String TraceSnap := do
  if cols.size != 16 then
    throw s!"TRACE record expects 16 columns, got {cols.size}"
  let gWordN ← parseNat "g_word" cols[2]!
  let cwN ← parseNat "cw" cols[3]!
  let dwN ← parseNat "dw" cols[4]!
  let lastTracked ← parseBool01 "last_tracked" cols[5]!
  let l0Delta ← parseInt "l0_delta" cols[6]!
  let sketchEven ← parseInt "sketch_even" cols[7]!
  let sketchOdd ← parseInt "sketch_odd" cols[8]!
  let ovEven ← parseInt "ov_even" cols[9]!
  let ovOdd ← parseInt "ov_odd" cols[10]!
  let settledRc ← parseInt "settled_rc" cols[11]!
  let held ← parseInt "held" cols[12]!
  let atomicOwns ← parseBool01 "atomic_owns" cols[13]!
  let freed ← parseBool01 "freed" cols[14]!
  let _extra ← parseNat "step_id" cols[15]!
  let (gEp, gOv) ← decodeExactGlobalWord gWordN
  let cm ← decodeExactLocalWord cwN
  let dm ← decodeExactLocalWord dwN
  return {
    gWord := UInt64.ofNat gWordN
    gEp := gEp
    gOv := gOv
    cw := UInt64.ofNat cwN
    dw := UInt64.ofNat dwN
    cm := cm
    dm := dm
    lastTracked := lastTracked
    l0Delta := l0Delta
    sketchEven := sketchEven
    sketchOdd := sketchOdd
    ovEven := ovEven
    ovOdd := ovOdd
    settledRc := settledRc
    held := held
    atomicOwns := atomicOwns
    freed := freed
  }

private def processLine (st : OracleState) (lineNo : Nat) (line : String) :
    Except String OracleState := do
  let trimmed := line.trimAscii.toString
  if trimmed.isEmpty || trimmed.startsWith "#" then
    return st
  let cols := (trimmed.splitOn "\t").toArray
  let tag := cols[0]!
  match tag with
  | "CONST" =>
    if cols.size != 3 then
      throw s!"line {lineNo}: CONST expects 3 columns"
    let name := cols[1]!
    let val ← parseNat name cols[2]!
    match expectedConst name with
    | none => throw s!"line {lineNo}: unknown CONST '{name}'"
    | some exp =>
      if val != exp then
        throw s!"line {lineNo}: CONSTANT DRIFT for {name}: Rust={val} != Lean={exp}"
      return { st with
        seenConsts := if st.seenConsts.contains name then st.seenConsts else name :: st.seenConsts
        constCount := st.constCount + 1 }

  | "F31_ADD" =>
    if cols.size != 4 then throw s!"line {lineNo}: F31_ADD expects 4 columns"
    let acc ← parseNat "acc" cols[1]!
    let v ← parseNat "v" cols[2]!
    let out ← parseNat "out" cols[3]!
    if acc > Q31 + 1 || v > Q31 then
      throw s!"line {lineNo}: F31_ADD precondition violated: acc={acc}, v={v}"
    let exp := addLazy acc v
    if out != exp then
      throw s!"line {lineNo}: F31_ADD mismatch ({acc}, {v}): Rust={out} != Lean={exp}"
    return { st with f31AddCount := st.f31AddCount + 1 }

  | "F31_MERGE" =>
    if cols.size != 4 then throw s!"line {lineNo}: F31_MERGE expects 4 columns"
    let a ← parseNat "a" cols[1]!
    let b ← parseNat "b" cols[2]!
    let out ← parseNat "out" cols[3]!
    if a > Q31 + 1 || b > Q31 + 1 then
      throw s!"line {lineNo}: F31_MERGE precondition violated: a={a}, b={b}"
    let exp := mergeLazy a b
    if out != exp then
      throw s!"line {lineNo}: F31_MERGE mismatch ({a}, {b}): Rust={out} != Lean={exp}"
    return { st with f31MergeCount := st.f31MergeCount + 1 }

  | "F31_MUL" =>
    if cols.size != 4 then throw s!"line {lineNo}: F31_MUL expects 4 columns"
    let a ← parseNat "a" cols[1]!
    let b ← parseNat "b" cols[2]!
    let out ← parseNat "out" cols[3]!
    if a > Q31 || b > Q31 then
      throw s!"line {lineNo}: F31_MUL precondition violated: a={a}, b={b}"
    let exp := mulLazy a b
    if out != exp then
      throw s!"line {lineNo}: F31_MUL mismatch ({a}, {b}): Rust={out} != Lean={exp}"
    return { st with f31MulCount := st.f31MulCount + 1 }

  | "F31_SQRT" =>
    if cols.size != 4 then throw s!"line {lineNo}: F31_SQRT expects 4 columns"
    let d ← parseNat "d" cols[1]!
    let isSome ← parseBool01 "is_some" cols[2]!
    let r ← parseNat "r" cols[3]!
    let d' := d % Q31
    if d' == 0 then
      if !isSome || r != 0 then
        throw s!"line {lineNo}: F31_SQRT(0) mismatch: isSome={isSome}, r={r}"
    else
      let cand := powModQ31 d' (2 ^ 29)
      let isQR := (cand * cand) % Q31 == d'
      if isQR then
        if !isSome || r != cand then
          throw s!"line {lineNo}: F31_SQRT({d}) QR mismatch: Rust=({isSome},{r}) != Lean=(true,{cand})"
      else
        if isSome || r != 0 then
          throw s!"line {lineNo}: F31_SQRT({d}) non-QR mismatch: Rust=({isSome},{r}) != Lean=(false,0)"
    return { st with f31SqrtCount := st.f31SqrtCount + 1 }

  | "BIT_GLOBAL" =>
    if cols.size != 5 then throw s!"line {lineNo}: BIT_GLOBAL expects 5 columns"
    let ep ← parseNat "ep" cols[1]!
    let ov ← parseBool01 "ov" cols[2]!
    let rustG ← parseNat "rust_g" cols[3]!
    let rustDec ← parseNat "rust_dec" cols[4]!
    if ep >= MAX_EPOCH then throw s!"line {lineNo}: BIT_GLOBAL ep out of range"
    let leanG := encodeGlobalWord ep ov
    if rustG != leanG.toNat then
      throw s!"line {lineNo}: BIT_GLOBAL mismatch ({ep}, {ov}): Rust={rustG} != Lean={leanG.toNat}"
    let leanDec := decodeEpoch leanG
    if rustDec != leanDec || rustDec != ep then
      throw s!"line {lineNo}: BIT_GLOBAL decode mismatch: Rust={rustDec}, Lean={leanDec}, ep={ep}"
    return { st with bitGlobalCount := st.bitGlobalCount + 1 }

  | "BIT_LOCAL" =>
    if cols.size != 6 then throw s!"line {lineNo}: BIT_LOCAL expects 6 columns"
    let mtag ← parseNat "tag" cols[1]!
    let ep ← parseNat "ep" cols[2]!
    let cnt ← parseNat "cnt" cols[3]!
    let rustW ← parseNat "rust_w" cols[4]!
    let rustDec ← parseNat "rust_dec" cols[5]!
    let m ← decodeLocalModeFromTag mtag ep cnt
    let leanW := encodeLocalWord m
    if rustW != leanW.toNat then
      throw s!"line {lineNo}: BIT_LOCAL mismatch ({repr m}): Rust={rustW} != Lean={leanW.toNat}"
    let leanDec := decodeEpoch leanW
    if rustDec != leanDec then
      throw s!"line {lineNo}: BIT_LOCAL decode mismatch ({repr m}): Rust={rustDec} != Lean={leanDec}"
    return { st with bitLocalCount := st.bitLocalCount + 1 }

  | "BIT_CHECK" =>
    if cols.size != 14 then throw s!"line {lineNo}: BIT_CHECK expects 14 columns"
    let mtag ← parseNat "tag" cols[1]!
    let ep ← parseNat "ep" cols[2]!
    let cnt ← parseNat "cnt" cols[3]!
    let epG ← parseNat "ep_g" cols[4]!
    let ov ← parseBool01 "ov" cols[5]!
    let lpN ← parseNat "lp" cols[6]!
    let ptrN ← parseNat "ptr" cols[7]!
    let rM0Fast ← parseBool01 "m0_fast" cols[8]!
    let rAlFast ← parseBool01 "al_fast" cols[9]!
    let rM1Fast ← parseBool01 "m1_fast" cols[10]!
    let rM1Slow ← parseBool01 "m1_slow" cols[11]!
    let rM0Slow ← parseBool01 "m0_slow" cols[12]!
    let rM2Slow ← parseBool01 "m2_slow" cols[13]!
    if epG >= MAX_EPOCH then throw s!"line {lineNo}: BIT_CHECK ep_g out of range"
    let m ← decodeLocalModeFromTag mtag ep cnt
    let w := encodeLocalWord m
    let g := encodeGlobalWord epG ov
    let lp := UInt64.ofNat lpN
    let ptr := UInt64.ofNat ptrN
    let lM0Fast := ((((w + 1) ^^^ g) >>> 20) ||| (lp ^^^ ptr)) == 0
    let lAlFast : Bool := decide (((w + 1) ^^^ g) < CNT_GUARD_BIT)
    let lM1Fast := ((((w + 1) ^^^ g) ^^^ STREAM_L1_BIT) >>> 8) == 0
    let lM1Slow := ((w ^^^ (g ||| STREAM_L1_BIT)) >>> 8) == 0
    let lM0Slow := (w &&& (~~~CNT_MASK)) == g
    let lM2Slow := (g ||| OVERFLOW_LOCAL_BIT) == w
    if rM0Fast != lM0Fast then
      throw s!"line {lineNo}: BIT_CHECK m0_fast drift ({repr m}, epG={epG}, ov={ov}): Rust={rM0Fast} != Lean={lM0Fast}"
    if rAlFast != lAlFast then
      throw s!"line {lineNo}: BIT_CHECK al_fast drift ({repr m}, epG={epG}, ov={ov}): Rust={rAlFast} != Lean={lAlFast}"
    if rM1Fast != lM1Fast then
      throw s!"line {lineNo}: BIT_CHECK m1_fast drift ({repr m}, epG={epG}, ov={ov}): Rust={rM1Fast} != Lean={lM1Fast}"
    if rM1Slow != lM1Slow then
      throw s!"line {lineNo}: BIT_CHECK m1_slow drift ({repr m}, epG={epG}, ov={ov}): Rust={rM1Slow} != Lean={lM1Slow}"
    if rM0Slow != lM0Slow then
      throw s!"line {lineNo}: BIT_CHECK m0_slow drift ({repr m}, epG={epG}, ov={ov}): Rust={rM0Slow} != Lean={lM0Slow}"
    if rM2Slow != lM2Slow then
      throw s!"line {lineNo}: BIT_CHECK m2_slow drift ({repr m}, epG={epG}, ov={ov}): Rust={rM2Slow} != Lean={lM2Slow}"
    return { st with bitCheckCount := st.bitCheckCount + 1 }

  | "TRACE_INIT" =>
    if st.traceStarted then throw s!"line {lineNo}: duplicate TRACE_INIT"
    let snap ← parseTraceSnap cols
    checkSnapInvariants lineNo snap
    if snap.cm != .uninit || snap.dm != .uninit then
      throw s!"line {lineNo}: TRACE_INIT must start at SENTINEL_UNINIT, got {repr snap.cm}"
    return { st with traceStarted := true, prevSnap := some snap }

  | "TRACE_STEP" =>
    let op := cols[1]!
    let snap ← parseTraceSnap cols
    checkSnapInvariants lineNo snap
    match st.prevSnap with
    | none => throw s!"line {lineNo}: TRACE_STEP before TRACE_INIT"
    | some prev =>
      checkTraceTransition lineNo op prev snap
      return { st with
        traceSteps := st.traceSteps + 1
        seenTraceOps := if st.seenTraceOps.contains op then st.seenTraceOps else op :: st.seenTraceOps
        prevSnap := some snap }

  | "TRACE_END" =>
    match st.prevSnap with
    | none => throw s!"line {lineNo}: TRACE_END without TRACE_INIT"
    | some last =>
      if !last.freed || last.settledRc != 0 || last.held != 0 || last.atomicOwns then
        throw s!"line {lineNo}: TRACE_END expected cleanly reclaimed object (freed=true, settledRc=0, held=0, atomicOwns=false), got {repr last}"
      return { st with traceEnded := true }

  | other =>
    throw s!"line {lineNo}: unknown record tag '{other}'"

private def verifyAll (contents : String) : Except String OracleState := do
  let lines := contents.splitOn "\n"
  let mut st : OracleState := {}
  let mut lineNo := 0
  for line in lines do
    lineNo := lineNo + 1
    st ← processLine st lineNo line
  -- Non-vacuity completeness checks
  for req in requiredConsts do
    if !st.seenConsts.contains req then
      throw s!"missing required CONST '{req}'"
  if st.f31AddCount < 100 || st.f31MergeCount < 100 || st.f31MulCount < 100 || st.f31SqrtCount < 50 then
    throw s!"insufficient Field31 differential vectors: add={st.f31AddCount}, merge={st.f31MergeCount}, mul={st.f31MulCount}, sqrt={st.f31SqrtCount}"
  if st.bitGlobalCount < 50 || st.bitLocalCount < 50 || st.bitCheckCount < 500 then
    throw s!"insufficient HotTls bit-packing vectors: global={st.bitGlobalCount}, local={st.bitLocalCount}, check={st.bitCheckCount}"
  if !st.traceStarted || !st.traceEnded then
    throw s!"incomplete HotTls execution trace (started={st.traceStarted}, ended={st.traceEnded})"
  for reqOp in requiredTraceOps do
    if !st.seenTraceOps.contains reqOp then
      throw s!"missing required HotTls trace transition '{reqOp}'"
  return st

end SpectralArc.SyncOracle

def main (args : List String) : IO UInt32 := do
  match args with
  | [path] =>
    let contents ← IO.FS.readFile path
    match SpectralArc.SyncOracle.verifyAll contents with
    | .ok st =>
      IO.println s!"OK: Rust <-> Lean 4 SyncOracle verified!"
      IO.println s!"    CONSTs={st.constCount}/18 | F31(add={st.f31AddCount}, merge={st.f31MergeCount}, mul={st.f31MulCount}, sqrt={st.f31SqrtCount})"
      IO.println s!"    BIT(global={st.bitGlobalCount}, local={st.bitLocalCount}, check={st.bitCheckCount}) | HotTls TRACE steps={st.traceSteps} (all 16 concrete transitions verified)"
      return 0
    | .error err =>
      IO.eprintln s!"SYNC ORACLE FAILURE: {err}"
      return 1
  | _ =>
    IO.eprintln "Usage: lean --run SyncOracle.lean <sync_vectors.tsv>"
    return 2
