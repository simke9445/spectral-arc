/-!
  # Lean 4 Bit-Exact & Forward-Simulation Refinement Proof for `spectral-arc`'s 3-Mode `HotTls` Engine

  Closes the gap between the abstract double-buffered epoch protocol (`spectral_epoch.qnt`)
  and the concrete Round 1–6 sub-nanosecond implementation in `crates/spectral-arc/src/epoch.rs`:

  - **Part A (Bit-Exact `UInt64` Hot-Path Soundness)**:
    Proves bit-for-bit on `UInt64` that the packed `[flags(4) | epoch(39) | guard(1) | cnt(20)]`
    fast-path check `(((w + 1) ^^^ g) >>> 20) ||| (lp ^^^ ptr) = 0`, the `atomic_load_owned_fast`
    check `(w + 1) ^^^ g < CNT_GUARD_BIT`, the packed 8-bit Mode 1 stride check
    `(((w + 1) ^^^ g) ^^^ STREAM_L1_BIT) >>> 8 = 0`, and the Mode 1 / Mode 0 / Mode 2 cold dispatch
    checks are exact — AND proves by concrete counterexamples (`non_vacuity_missing_guard_bit_collision`,
    `non_vacuity_mode1_guard_stops_at_255`) that removing the bit-20 guard bit causes an epoch-carry
    collision while the bit-8 Mode 1 guard stops cleanly at `M1_MASK = 255`.

  - **Part B (Multi-Thread Concrete 3-Mode → Abstract Protocol Refinement)**:
    Defines the concrete multi-thread state machine (`HotTls` `cloneWord`/`dropWord`/`lastPtr`,
    L0 filter, Mode 1 `sketchEven`/`sketchOdd`, Mode 2 `overflowEven`/`overflowOdd`, Bit-63 global
    overflow, `AtomicSpectralArc::load_owned`/`swap`, 1-epoch quarantine) and proves a complete
    forward-simulation refinement `refine : ConcreteState → AbstractState` for arbitrary finite
    thread sets `ts : List String`. Transfers `P1` (No Use-After-Free) and `P2` (Exact Multi-Tier
    Refcount Conservation) to every reachable concrete execution trace.

  All theorems depend ONLY on Lean 4's standard axioms `[propext, Classical.choice, Quot.sound]`
  (zero `sorry`, zero `Lean.ofReduceBool`, zero external SMT trust).
-/

namespace SpectralArc.HotTlsRefinement

set_option linter.unusedSimpArgs false

private theorem ite_pos {α : Type} {p : Prop} [Decidable p] (h : p) {a b : α} :
    (if p then a else b) = a := by
  split; rfl; contradiction

private theorem ite_neg {α : Type} {p : Prop} [Decidable p] (h : ¬p) {a b : α} :
    (if p then a else b) = b := by
  split; contradiction; rfl

/-! ## Part A: Exact 64-Bit Packed Epoch Word & Mode 0/1/2 Dispatch Proofs -/

def EPOCH_SHIFT : UInt64 := 21
def CNT_GUARD_BIT : UInt64 := (1 : UInt64) <<< 20
def CNT_MASK : UInt64 := CNT_GUARD_BIT - 1
def OVERFLOW_MODE_BIT : UInt64 := (1 : UInt64) <<< 63
def STREAM_L1_BIT : UInt64 := (1 : UInt64) <<< 62
def OVERFLOW_LOCAL_BIT : UInt64 := (1 : UInt64) <<< 61
def QUIESCENT_BIT : UInt64 := (1 : UInt64) <<< 60
def EPOCH_BITS_MASK : UInt64 := (((1 : UInt64) <<< 39) - 1) <<< 21

def SENTINEL_UNINIT : UInt64 := STREAM_L1_BIT ||| OVERFLOW_LOCAL_BIT
def SENTINEL_QUIESCENT : UInt64 := STREAM_L1_BIT ||| OVERFLOW_LOCAL_BIT ||| QUIESCENT_BIT

def MAX_EPOCH : Nat := 2 ^ 39
def MAX_CNT : Nat := 2 ^ 20
def M1_SHIFT : UInt64 := 8
def M1_GUARD_BIT : UInt64 := (1 : UInt64) <<< 8
def M1_MASK : UInt64 := M1_GUARD_BIT - 1
def MAX_M1_CNT : Nat := 2 ^ 8

def encodeEpoch (ep : Nat) : UInt64 := UInt64.ofNat ep <<< 21
def decodeEpoch (w : UInt64) : Nat := ((w &&& EPOCH_BITS_MASK) >>> 21).toNat

def encodeGlobalWord (ep : Nat) (ov : Bool) : UInt64 :=
  encodeEpoch ep ||| (if ov then OVERFLOW_MODE_BIT else 0)

inductive LocalMode where
  | uninit
  | quiescent
  | mode0 (ep : Nat) (cnt : Nat)
  | mode1 (ep : Nat) (cnt : Nat)
  | mode2 (ep : Nat)
  deriving DecidableEq, Repr

def LocalMode.valid : LocalMode → Prop
  | .uninit => True
  | .quiescent => True
  | .mode0 ep cnt => ep < MAX_EPOCH ∧ cnt < MAX_CNT
  | .mode1 ep cnt => ep < MAX_EPOCH ∧ cnt < MAX_M1_CNT
  | .mode2 ep => ep < MAX_EPOCH

def encodeLocalWord : LocalMode → UInt64
  | .uninit => SENTINEL_UNINIT
  | .quiescent => SENTINEL_QUIESCENT
  | .mode0 ep cnt => encodeEpoch ep ||| UInt64.ofNat cnt
  | .mode1 ep cnt => encodeEpoch ep ||| STREAM_L1_BIT ||| UInt64.ofNat cnt
  | .mode2 ep => encodeEpoch ep ||| OVERFLOW_MODE_BIT ||| OVERFLOW_LOCAL_BIT

def localWordNat : LocalMode → Nat
  | .uninit => 2 ^ 62 + 2 ^ 61
  | .quiescent => 2 ^ 62 + 2 ^ 61 + 2 ^ 60
  | .mode0 ep cnt => 2 ^ 21 * ep + cnt
  | .mode1 ep cnt => 2 ^ 62 + 2 ^ 21 * ep + cnt
  | .mode2 ep => 2 ^ 63 + 2 ^ 61 + 2 ^ 21 * ep

private theorem toNat_const_vals :
    CNT_GUARD_BIT.toNat = 2 ^ 20 ∧
    CNT_MASK.toNat = 2 ^ 20 - 1 ∧
    OVERFLOW_MODE_BIT.toNat = 2 ^ 63 ∧
    STREAM_L1_BIT.toNat = 2 ^ 62 ∧
    OVERFLOW_LOCAL_BIT.toNat = 2 ^ 61 ∧
    QUIESCENT_BIT.toNat = 2 ^ 60 ∧
    EPOCH_BITS_MASK.toNat = (2 ^ 39 - 1) * 2 ^ 21 ∧
    SENTINEL_UNINIT.toNat = 2 ^ 62 + 2 ^ 61 ∧
    SENTINEL_QUIESCENT.toNat = 2 ^ 62 + 2 ^ 61 + 2 ^ 60 := by
  decide

private theorem nat_testBit_zero_of_lt (k i : Nat) {x : Nat} (hx : x < 2 ^ k) (hi : k ≤ i) :
    x.testBit i = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hi))

private theorem nat_xor_eq_zero_iff (a b : Nat) : (a ^^^ b = 0) ↔ a = b := by
  constructor
  · intro h
    apply Nat.eq_of_testBit_eq
    intro i
    have hi := congrArg (fun n => n.testBit i) h
    rw [Nat.testBit_xor, Nat.zero_testBit] at hi
    cases ha : a.testBit i <;> cases hb : b.testBit i <;> simp_all
  · intro h; subst h
    apply Nat.eq_of_testBit_eq
    intro i; simp

private theorem nat_or_disjoint_pow {a b k : Nat} (hb : b < 2 ^ k) :
    (2 ^ k * a) ||| b = 2 ^ k * a + b := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_or, Nat.testBit_two_pow_mul_add a hb j]
  have h2 := Nat.testBit_two_pow_mul_add a (Nat.two_pow_pos k) j
  simp only [Nat.add_zero] at h2
  rw [h2]
  by_cases hj : j < k
  · simp [hj]
  · simp [hj, nat_testBit_zero_of_lt k j hb (by omega)]

private theorem nat_or_high_bits {a b c k : Nat} (hc : c < 2 ^ k) (hdisj : a ||| b = a + b) :
    (2 ^ k * a + c) ||| (2 ^ k * b) = 2 ^ k * (a + b) + c := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_or, Nat.testBit_two_pow_mul_add a hc j, Nat.testBit_two_pow_mul_add (a + b) hc j]
  have hb := Nat.testBit_two_pow_mul_add b (Nat.two_pow_pos k) j
  simp only [Nat.add_zero] at hb
  rw [hb]
  by_cases hj : j < k
  · simp [hj]
  · simp only [hj, ↓reduceIte]
    have := congrArg (fun n => n.testBit (j - k)) hdisj
    simpa [Nat.testBit_or] using this

private theorem encodeEpoch_toNat {ep : Nat} (hep : ep < MAX_EPOCH) :
    (encodeEpoch ep).toNat = 2 ^ 21 * ep := by
  unfold encodeEpoch MAX_EPOCH at *
  have hsh : ((UInt64.ofNat ep) <<< 21).toNat = (ep % 2 ^ 64 * 2 ^ 21) % 2 ^ 64 := by
    simp [UInt64.toNat_shiftLeft, UInt64.toNat_ofNat', Nat.shiftLeft_eq]
  rw [hsh, Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  omega

private theorem encodeGlobalWord_toNat {ep : Nat} (hep : ep < MAX_EPOCH) (ov : Bool) :
    (encodeGlobalWord ep ov).toNat = 2 ^ 21 * ep + (if ov then 2 ^ 63 else 0) := by
  unfold encodeGlobalWord
  have he := encodeEpoch_toNat hep
  have hc := toNat_const_vals
  cases ov
  · simp [he]
  · simp only [↓reduceIte, UInt64.toNat_or, he, hc.2.2.1]
    rw [Nat.or_comm]
    have hlt : 2 ^ 21 * ep < 2 ^ 63 := by unfold MAX_EPOCH at hep; omega
    have h := nat_or_disjoint_pow (a := 1) (b := 2 ^ 21 * ep) (k := 63) hlt
    simpa [Nat.mul_one, Nat.add_comm] using h

private theorem encodeLocalWord_toNat {m : LocalMode} (hm : m.valid) :
    (encodeLocalWord m).toNat = localWordNat m := by
  have hc := toNat_const_vals
  cases m with
  | uninit => exact hc.2.2.2.2.2.2.2.1
  | quiescent => exact hc.2.2.2.2.2.2.2.2
  | mode0 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    have he := encodeEpoch_toNat hep
    simp only [encodeLocalWord, localWordNat, UInt64.toNat_or, he, UInt64.toNat_ofNat']
    rw [Nat.mod_eq_of_lt (by unfold MAX_CNT at hcnt; omega)]
    exact nat_or_disjoint_pow (k := 21) (by unfold MAX_CNT at hcnt; omega)
  | mode1 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    have he := encodeEpoch_toNat hep
    simp only [encodeLocalWord, localWordNat, UInt64.toNat_or, he, hc.2.2.2.1, UInt64.toNat_ofNat']
    rw [Nat.mod_eq_of_lt (by unfold MAX_M1_CNT at hcnt; omega)]
    have h1 : (2 ^ 21 * ep) ||| 2 ^ 62 = 2 ^ 62 + 2 ^ 21 * ep := by
      rw [Nat.or_comm]
      have h := nat_or_disjoint_pow (a := 1) (b := 2 ^ 21 * ep) (k := 62)
        (by unfold MAX_EPOCH at hep; omega)
      simpa [Nat.mul_one] using h
    rw [h1]
    have h2 : 2 ^ 62 + 2 ^ 21 * ep = 2 ^ 21 * (2 ^ 41 + ep) := by omega
    rw [h2]
    have h3 := nat_or_disjoint_pow (a := 2 ^ 41 + ep) (b := cnt) (k := 21)
      (by unfold MAX_M1_CNT at hcnt; omega)
    omega
  | mode2 ep =>
    have hep : ep < MAX_EPOCH := hm
    have he := encodeEpoch_toNat hep
    simp only [encodeLocalWord, localWordNat, UInt64.toNat_or, he, hc.2.2.1, hc.2.2.2.2.1]
    have hlt61 : 2 ^ 21 * ep < 2 ^ 61 := by unfold MAX_EPOCH at hep; omega
    have h1 : (2 ^ 21 * ep) ||| 2 ^ 63 = 2 ^ 61 * 4 + 2 ^ 21 * ep := by
      rw [Nat.or_comm]
      have := nat_or_disjoint_pow (a := 1) (b := 2 ^ 21 * ep) (k := 63) (by omega)
      omega
    rw [h1]
    have h2 := nat_or_high_bits (a := 4) (b := 1) (c := 2 ^ 21 * ep) (k := 61) hlt61 (by decide)
    omega

private theorem nat_xor_lt_pow_iff {a b k : Nat} :
    (a ^^^ b) < 2 ^ k ↔ a / 2 ^ k = b / 2 ^ k := by
  constructor
  · intro hlt
    apply Nat.eq_of_testBit_eq
    intro i
    have htb : (a ^^^ b).testBit (i + k) = false := nat_testBit_zero_of_lt k (i + k) hlt (by omega)
    rw [Nat.testBit_xor] at htb
    rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow]
    cases ha : a.testBit (i + k) <;> cases hb : b.testBit (i + k) <;> simp_all
  · intro hdiv
    have hq : (a ^^^ b) / 2 ^ k = 0 := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_div_two_pow, Nat.testBit_xor, Nat.zero_testBit]
      have heq : a.testBit (i + k) = b.testBit (i + k) := by
        have := congrArg (fun n => n.testBit i) hdiv
        simpa [Nat.testBit_div_two_pow] using this
      simp [heq]
    have hpos := Nat.two_pow_pos k
    have hdm := Nat.div_add_mod (a ^^^ b) (2 ^ k)
    rw [hq, Nat.mul_zero, Nat.zero_add] at hdm
    have hmlt := Nat.mod_lt (a ^^^ b) hpos
    omega

private theorem u64_or_eq_zero_iff (x y : UInt64) :
    (x ||| y = 0) ↔ (x = 0 ∧ y = 0) := by
  rw [← UInt64.toNat_inj, ← UInt64.toNat_inj, ← UInt64.toNat_inj]
  simp only [UInt64.toNat_or, UInt64.toNat_zero, Nat.or_eq_zero_iff]

private theorem u64_xor_eq_zero_iff (x y : UInt64) :
    (x ^^^ y = 0) ↔ x = y := by
  rw [← UInt64.toNat_inj, ← UInt64.toNat_inj]
  simp only [UInt64.toNat_xor, UInt64.toNat_zero, nat_xor_eq_zero_iff]

theorem u64_xor_shr20_iff_lt_guard (x y : UInt64) :
    ((x ^^^ y) >>> 20 = 0) ↔ (x ^^^ y) < CNT_GUARD_BIT := by
  have h0 : ((x ^^^ y) >>> 20).toNat = (x ^^^ y).toNat / 2 ^ 20 := by
    simp [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
  have h1 : CNT_GUARD_BIT.toNat = 2 ^ 20 := toNat_const_vals.1
  rw [UInt64.lt_iff_toNat_lt, ← UInt64.toNat_inj]
  simp only [UInt64.toNat_zero, h0, h1]
  omega

/-- Theorem A1: `decodeEpoch` recovers the exact 39-bit epoch from `encodeGlobalWord`. -/
theorem decode_encode_global {ep : Nat} (hep : ep < MAX_EPOCH) (ov : Bool) :
    decodeEpoch (encodeGlobalWord ep ov) = ep := by
  unfold decodeEpoch
  rw [UInt64.toNat_shiftRight, UInt64.toNat_and, Nat.shiftRight_eq_div_pow]
  rw [encodeGlobalWord_toNat hep ov, toNat_const_vals.2.2.2.2.2.2.1]
  have hlt_ep : 2 ^ 21 * ep < 2 ^ 60 := by unfold MAX_EPOCH at hep; omega
  have hmask : (2 ^ 21 * ep + if ov then 2 ^ 63 else 0) &&& ((2 ^ 39 - 1) * 2 ^ 21) = 2 ^ 21 * ep := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and]
    have hlow : ∀ j, j < 21 → (2 ^ 21 * ep).testBit j = false := fun j hj => by
      have := Nat.testBit_two_pow_mul_add ep (Nat.two_pow_pos 21) j
      simpa [hj] using this
    have hm_val : ((2 ^ 39 - 1) * 2 ^ 21).testBit i = (decide (21 ≤ i) && decide (i < 60)) := by
      have hm_eq : (2 ^ 39 - 1) * 2 ^ 21 = 2 ^ 21 * (2 ^ 39 - 1) := by omega
      rw [hm_eq]
      have ht := Nat.testBit_two_pow_mul_add (2 ^ 39 - 1) (Nat.two_pow_pos 21) i
      simp only [Nat.add_zero] at ht
      rw [ht]
      by_cases h1 : i < 21
      · simp [h1, show ¬(21 ≤ i) by omega]
      · simp only [h1, ↓reduceIte, show 21 ≤ i by omega, decide_true, Bool.true_and]
        rw [Nat.testBit_two_pow_sub_one]
        by_cases h2 : i < 60 <;> simp [h2, show (i - 21 < 39) ↔ (i < 60) by omega]
    rw [hm_val]
    by_cases h1 : i < 21
    · simp [show ¬(21 ≤ i) by omega, hlow i h1]
    · by_cases h2 : i < 60
      · simp only [show 21 ≤ i by omega, h2, decide_true, Bool.and_self, Bool.and_true]
        cases ov
        · simp
        · simp only [↓reduceIte]
          rw [Nat.add_comm]
          have h := Nat.testBit_two_pow_mul_add 1 (b := 2 ^ 21 * ep) (i := 63) (by omega) i
          simpa [Nat.mul_one, show i < 63 by omega] using h
      · have hz := nat_testBit_zero_of_lt 60 i hlt_ep (by omega)
        simp [h2, hz]
  rw [hmask, Nat.mul_comm]
  exact Nat.mul_div_cancel ep (Nat.two_pow_pos 21)

/-- Theorem A1b: `decodeEpoch` recovers the exact 39-bit epoch from any active `encodeLocalWord`. -/
theorem decode_encode_local_active {m : LocalMode} (hm : m.valid) :
    match m with
    | .mode0 ep _ => decodeEpoch (encodeLocalWord m) = ep
    | .mode1 ep _ => decodeEpoch (encodeLocalWord m) = ep
    | .mode2 ep => decodeEpoch (encodeLocalWord m) = ep
    | .uninit => True
    | .quiescent => True := by
  have hgen : ∀ (hi_bits ep low_bits : Nat), ep < MAX_EPOCH → low_bits < 2 ^ 21 →
      ((2 ^ 60 * hi_bits + 2 ^ 21 * ep + low_bits) &&& ((2 ^ 39 - 1) * 2 ^ 21)) / 2 ^ 21 = ep := by
    intro hi_bits ep low_bits hep hlow
    have hlt_ep : 2 ^ 21 * ep < 2 ^ 60 := by unfold MAX_EPOCH at hep; omega
    have hmask : (2 ^ 60 * hi_bits + 2 ^ 21 * ep + low_bits) &&& ((2 ^ 39 - 1) * 2 ^ 21) = 2 ^ 21 * ep := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and]
      have hm_val : ((2 ^ 39 - 1) * 2 ^ 21).testBit i = (decide (21 ≤ i) && decide (i < 60)) := by
        have hm_eq : (2 ^ 39 - 1) * 2 ^ 21 = 2 ^ 21 * (2 ^ 39 - 1) := by omega
        rw [hm_eq]
        have ht := Nat.testBit_two_pow_mul_add (2 ^ 39 - 1) (Nat.two_pow_pos 21) i
        simp only [Nat.add_zero] at ht
        rw [ht]
        by_cases h1 : i < 21
        · simp [h1, show ¬(21 ≤ i) by omega]
        · simp only [h1, ↓reduceIte, show 21 ≤ i by omega, decide_true, Bool.true_and]
          rw [Nat.testBit_two_pow_sub_one]
          by_cases h2 : i < 60 <;> simp [h2, show (i - 21 < 39) ↔ (i < 60) by omega]
      rw [hm_val]
      by_cases h1 : i < 21
      · have hzero : (2 ^ 21 * ep).testBit i = false := by
          have := Nat.testBit_two_pow_mul_add ep (Nat.two_pow_pos 21) i
          simpa [h1] using this
        simp [show ¬(21 ≤ i) by omega, hzero]
      · by_cases h2 : i < 60
        · simp only [show 21 ≤ i by omega, h2, decide_true, Bool.and_self, Bool.and_true]
          have hsub : 2 ^ 60 * hi_bits + 2 ^ 21 * ep + low_bits =
              2 ^ 60 * hi_bits + (2 ^ 21 * ep + low_bits) := by omega
          rw [hsub]
          have ht1 := Nat.testBit_two_pow_mul_add hi_bits (b := 2 ^ 21 * ep + low_bits) (i := 60) (by omega) i
          rw [ht1]
          simp only [h2, ↓reduceIte]
          have ht2 := Nat.testBit_two_pow_mul_add ep hlow i
          have ht3 := Nat.testBit_two_pow_mul_add ep (Nat.two_pow_pos 21) i
          simp only [Nat.add_zero] at ht3
          rw [ht2, ht3]
          simp [h1]
        · have hz := nat_testBit_zero_of_lt 60 i hlt_ep (by omega)
          simp [h2, hz]
    rw [hmask, Nat.mul_comm]
    exact Nat.mul_div_cancel ep (Nat.two_pow_pos 21)
  cases m with
  | uninit => trivial
  | quiescent => trivial
  | mode0 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    unfold decodeEpoch
    rw [UInt64.toNat_shiftRight, UInt64.toNat_and, Nat.shiftRight_eq_div_pow,
        encodeLocalWord_toNat (m := .mode0 ep cnt) ⟨hep, hcnt⟩, toNat_const_vals.2.2.2.2.2.2.1]
    have := hgen 0 ep cnt hep (by unfold MAX_CNT at hcnt; omega)
    simpa [localWordNat] using this
  | mode1 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    unfold decodeEpoch
    rw [UInt64.toNat_shiftRight, UInt64.toNat_and, Nat.shiftRight_eq_div_pow,
        encodeLocalWord_toNat (m := .mode1 ep cnt) ⟨hep, hcnt⟩, toNat_const_vals.2.2.2.2.2.2.1]
    have := hgen 4 ep cnt hep (by unfold MAX_M1_CNT at hcnt; omega)
    have heq : 2 ^ 60 * 4 + 2 ^ 21 * ep + cnt = localWordNat (.mode1 ep cnt) := by
      simp [localWordNat]
    rw [← heq]; exact this
  | mode2 ep =>
    have hep : ep < MAX_EPOCH := hm
    unfold decodeEpoch
    rw [UInt64.toNat_shiftRight, UInt64.toNat_and, Nat.shiftRight_eq_div_pow,
        encodeLocalWord_toNat (m := .mode2 ep) hep, toNat_const_vals.2.2.2.2.2.2.1]
    have := hgen 10 ep 0 hep (by omega)
    have heq : 2 ^ 60 * 10 + 2 ^ 21 * ep + 0 = localWordNat (.mode2 ep) := by simp [localWordNat]
    rw [← heq]; exact this

/-- Theorem A2 (Exact `atomic_load_owned_fast` bit-packing soundness):
    `(w + 1) ^^^ g < CNT_GUARD_BIT` holds IFF the thread is in Mode 0 at the exact same epoch
    as `g`, global bit-63 overflow is NOT active, AND the 20-bit counter has NOT saturated. -/
theorem atomic_load_fast_check_iff {m : LocalMode} {ep_g : Nat} {ov : Bool}
    (hm : m.valid) (hg : ep_g < MAX_EPOCH) :
    ((encodeLocalWord m + 1) ^^^ encodeGlobalWord ep_g ov) < CNT_GUARD_BIT ↔
      ∃ cnt, m = .mode0 ep_g cnt ∧ ov = false ∧ cnt < MAX_CNT - 1 := by
  have hlt_guard : CNT_GUARD_BIT.toNat = 2 ^ 20 := toNat_const_vals.1
  rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_xor, hlt_guard, nat_xor_lt_pow_iff]
  have hgn := encodeGlobalWord_toNat hg ov
  have hln := encodeLocalWord_toNat hm
  have hadd : (encodeLocalWord m + 1).toNat = localWordNat m + 1 := by
    rw [UInt64.toNat_add, UInt64.toNat_one, hln]
    cases m with
    | uninit => simp [localWordNat]
    | quiescent => simp [localWordNat]
    | mode0 ep cnt => rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_CNT at *; simp [localWordNat]; omega
    | mode1 ep cnt => rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_M1_CNT at *; simp [localWordNat]; omega
    | mode2 ep => have hep : ep < MAX_EPOCH := hm; unfold MAX_EPOCH at hep; simp [localWordNat]; omega
  rw [hadd, hgn]
  cases m with
  | uninit =>
    unfold MAX_EPOCH MAX_CNT at *
    simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | quiescent =>
    unfold MAX_EPOCH MAX_CNT at *
    simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode1 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    unfold MAX_EPOCH MAX_CNT MAX_M1_CNT at *
    simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode2 ep =>
    have hep : ep < MAX_EPOCH := hm
    unfold MAX_EPOCH MAX_CNT at *
    simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode0 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    unfold MAX_EPOCH MAX_CNT at *
    simp only [localWordNat]
    constructor
    · intro h
      have hov : ov = false := by cases ov <;> simp_all <;> omega
      subst hov
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h
      have hep_eq : ep = ep_g := by omega
      have hcnt_lt : cnt < 2 ^ 20 - 1 := by omega
      exact ⟨cnt, by simp [hep_eq], rfl, hcnt_lt⟩
    · intro ⟨cnt', hmeq, hov, hlt⟩
      cases hmeq
      subst hov
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      omega

/-- Theorem A3 (Exact `record_unit_fast` 9-instruction hot-path soundness):
    The exact ARM64 single-`cbnz` check `(((w + 1) ^^^ g) >>> 20) ||| (lp ^^^ ptr) = 0` holds
    IFF the thread is in Mode 0 at the exact same epoch, no global overflow, `cnt < 2^20 - 1`,
    AND `lp = ptr`. -/
theorem fast_path_bit_check_iff {m : LocalMode} {ep_g : Nat} {ov : Bool} {lp ptr : UInt64}
    (hm : m.valid) (hg : ep_g < MAX_EPOCH) :
    ((((encodeLocalWord m + 1) ^^^ encodeGlobalWord ep_g ov) >>> 20) ||| (lp ^^^ ptr) = 0) ↔
      ∃ cnt, m = .mode0 ep_g cnt ∧ ov = false ∧ cnt < MAX_CNT - 1 ∧ lp = ptr := by
  rw [u64_or_eq_zero_iff, u64_xor_shr20_iff_lt_guard, u64_xor_eq_zero_iff]
  rw [atomic_load_fast_check_iff hm hg]
  constructor
  · intro ⟨⟨cnt, hm', hov, hlt⟩, hlp⟩
    exact ⟨cnt, hm', hov, hlt, hlp⟩
  · intro ⟨cnt, hm', hov, hlt, hlp⟩
    exact ⟨⟨cnt, hm', hov, hlt⟩, hlp⟩

theorem fast_path_increment_eq {ep cnt : Nat} (hep : ep < MAX_EPOCH) (hcnt : cnt < MAX_CNT - 1) :
    encodeLocalWord (.mode0 ep cnt) + 1 = encodeLocalWord (.mode0 ep (cnt + 1)) := by
  rw [← UInt64.toNat_inj]
  have h1 := encodeLocalWord_toNat (m := .mode0 ep cnt) ⟨hep, by unfold MAX_CNT at *; omega⟩
  have h2 := encodeLocalWord_toNat (m := .mode0 ep (cnt + 1)) ⟨hep, by unfold MAX_CNT at *; omega⟩
  rw [UInt64.toNat_add, UInt64.toNat_one, h1, h2]
  simp only [localWordNat]
  unfold MAX_EPOCH MAX_CNT at *
  omega

private theorem u64_xor_shr8_iff_div {x y : UInt64} :
    ((x ^^^ y) >>> 8 = 0) ↔ x.toNat / 2 ^ 8 = y.toNat / 2 ^ 8 := by
  have h0 : ((x ^^^ y) >>> 8).toNat = (x ^^^ y).toNat / 2 ^ 8 := by
    simp [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
  rw [← UInt64.toNat_inj, UInt64.toNat_zero, h0]
  have hlt : (x ^^^ y).toNat / 2 ^ 8 = 0 ↔ (x ^^^ y).toNat < 2 ^ 8 := by omega
  rw [hlt, UInt64.toNat_xor]
  exact nat_xor_lt_pow_iff

private theorem u64_xor_stream_eq_or {ep_g : Nat} (hg : ep_g < MAX_EPOCH) (ov : Bool) :
    (encodeGlobalWord ep_g ov ^^^ STREAM_L1_BIT).toNat =
      2 ^ 21 * ep_g + (if ov then 2 ^ 63 else 0) + 2 ^ 62 := by
  have hgn := encodeGlobalWord_toNat hg ov
  have hs := toNat_const_vals.2.2.2.1
  rw [UInt64.toNat_xor, hgn, hs]
  have hlt62 : 2 ^ 21 * ep_g < 2 ^ 62 := by unfold MAX_EPOCH at hg; omega
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor]
  cases ov
  · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [Nat.add_comm]
    have h1 := Nat.testBit_two_pow_mul_add 1 hlt62 i
    simp only [Nat.mul_one] at h1
    rw [h1]
    have h2 : (2 ^ 62 : Nat).testBit i = decide (i = 62) := by
      have := Nat.testBit_two_pow_mul_add 1 (b := 0) (i := 62) (by omega) i
      simp only [Nat.mul_one, Nat.add_zero] at this
      rw [this]
      by_cases hi : i < 62
      · simp [hi, show i ≠ 62 by omega]
      · simp only [hi, ↓reduceIte]
        by_cases he : i = 62
        · subst he; decide
        · have hge : 1 ≤ i - 62 := by omega
          have hz := nat_testBit_zero_of_lt 1 (i - 62) (by decide : 1 < 2 ^ 1) hge
          simp [he, hz]
    rw [h2]
    by_cases hi : i < 62
    · simp [hi, show i ≠ 62 by omega]
    · have hz := nat_testBit_zero_of_lt 62 i hlt62 (by omega)
      by_cases he : i = 62
      · subst he; simp [hz]
      · simp [hi, he, hz]
        exact nat_testBit_zero_of_lt 1 (i - 62) (by decide : 1 < 2 ^ 1) (by omega)
  · simp only [↓reduceIte]
    have h2 : (2 ^ 62 : Nat).testBit i = decide (i = 62) := by
      have := Nat.testBit_two_pow_mul_add 1 (b := 0) (i := 62) (by omega) i
      simp only [Nat.mul_one, Nat.add_zero] at this
      rw [this]
      by_cases hi : i < 62
      · simp [hi, show i ≠ 62 by omega]
      · simp only [hi, ↓reduceIte]
        by_cases he : i = 62
        · subst he; decide
        · have hz := nat_testBit_zero_of_lt 1 (i - 62) (by decide : 1 < 2 ^ 1) (by omega)
          simp [he, hz]
    rw [h2]
    have ha : 2 ^ 21 * ep_g + 2 ^ 63 = 2 ^ 62 * 2 + 2 ^ 21 * ep_g := by omega
    have hb : 2 ^ 62 * 2 + 2 ^ 21 * ep_g + 2 ^ 62 = 2 ^ 62 * 3 + 2 ^ 21 * ep_g := by omega
    rw [ha, hb, Nat.testBit_two_pow_mul_add 2 hlt62 i, Nat.testBit_two_pow_mul_add 3 hlt62 i]
    by_cases hi : i < 62
    · simp [hi, show i ≠ 62 by omega]
    · simp only [hi, ↓reduceIte]
      by_cases he : i = 62
      · subst he; decide
      · by_cases he3 : i = 63
        · subst he3; decide
        · have hz2 := nat_testBit_zero_of_lt 2 (i - 62) (by decide : 2 < 2 ^ 2) (by omega)
          have hz3 := nat_testBit_zero_of_lt 2 (i - 62) (by decide : 3 < 2 ^ 2) (by omega)
          simp [he, hz2, hz3]

/-- Theorem A4a (Exact inline Mode 1 fast-path bit-packing soundness in `record_unit_fast` and
    `atomic_load_owned_fast`):
    `(((w + 1) ^^^ g) ^^^ STREAM_L1_BIT) >>> 8 = 0` holds IFF the thread is in Mode 1 at the exact
    same epoch as `g`, global bit-63 overflow is NOT active, AND the packed 8-bit Mode-1 stride
    counter has NOT reached `M1_MASK = 255` (guard bit 8 remains 0). -/
theorem mode1_fast_check_iff {m : LocalMode} {ep_g : Nat} {ov : Bool}
    (hm : m.valid) (hg : ep_g < MAX_EPOCH) :
    ((((encodeLocalWord m + 1) ^^^ encodeGlobalWord ep_g ov) ^^^ STREAM_L1_BIT) >>> 8 = 0) ↔
      ∃ cnt, m = .mode1 ep_g cnt ∧ ov = false ∧ cnt < MAX_M1_CNT - 1 := by
  have hassoc :
      (((encodeLocalWord m + 1) ^^^ encodeGlobalWord ep_g ov) ^^^ STREAM_L1_BIT) =
        ((encodeLocalWord m + 1) ^^^ (encodeGlobalWord ep_g ov ^^^ STREAM_L1_BIT)) := by
    rw [← UInt64.toNat_inj]
    simp only [UInt64.toNat_xor, Nat.xor_assoc]
  rw [hassoc, u64_xor_shr8_iff_div, u64_xor_stream_eq_or hg ov]
  have hln := encodeLocalWord_toNat hm
  have hadd : (encodeLocalWord m + 1).toNat = localWordNat m + 1 := by
    rw [UInt64.toNat_add, UInt64.toNat_one, hln]
    cases m with
    | uninit => simp [localWordNat]
    | quiescent => simp [localWordNat]
    | mode0 ep cnt => rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_CNT at *; simp [localWordNat]; omega
    | mode1 ep cnt => rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_M1_CNT at *; simp [localWordNat]; omega
    | mode2 ep => have hep : ep < MAX_EPOCH := hm; unfold MAX_EPOCH at hep; simp [localWordNat]; omega
  rw [hadd]
  cases m with
  | uninit =>
    unfold MAX_EPOCH MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | quiescent =>
    unfold MAX_EPOCH MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode0 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_CNT MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode2 ep =>
    have hep : ep < MAX_EPOCH := hm; unfold MAX_EPOCH MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode1 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h
      have hov : ov = false := by cases ov <;> simp_all <;> omega
      subst hov
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h
      have hep_eq : ep = ep_g := by omega
      have hcnt_lt : cnt < 2 ^ 8 - 1 := by omega
      exact ⟨cnt, by simp [hep_eq], rfl, hcnt_lt⟩
    · intro ⟨cnt', hmeq, hov, hlt⟩
      cases hmeq; subst hov
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      omega

theorem mode1_fast_increment_eq {ep cnt : Nat} (hep : ep < MAX_EPOCH) (hcnt : cnt < MAX_M1_CNT - 1) :
    encodeLocalWord (.mode1 ep cnt) + 1 = encodeLocalWord (.mode1 ep (cnt + 1)) := by
  rw [← UInt64.toNat_inj]
  have h1 := encodeLocalWord_toNat (m := .mode1 ep cnt) ⟨hep, by unfold MAX_M1_CNT at *; omega⟩
  have h2 := encodeLocalWord_toNat (m := .mode1 ep (cnt + 1)) ⟨hep, by unfold MAX_M1_CNT at *; omega⟩
  rw [UInt64.toNat_add, UInt64.toNat_one, h1, h2]
  simp only [localWordNat]
  unfold MAX_EPOCH MAX_M1_CNT at *
  omega

/-- Theorem A4b (Exact `record_slow_cold` / `atomic_load_owned_cold` Mode 1 stride-boundary check):
    `((w ^^^ (g ||| STREAM_L1_BIT)) >>> 8) = 0` holds IFF `∃ cnt, m = .mode1 ep_g cnt ∧ ov = false`. -/
theorem mode1_slow_check_iff {m : LocalMode} {ep_g : Nat} {ov : Bool}
    (hm : m.valid) (hg : ep_g < MAX_EPOCH) :
    (((encodeLocalWord m ^^^ (encodeGlobalWord ep_g ov ||| STREAM_L1_BIT)) >>> 8) = 0) ↔
      ∃ cnt, m = .mode1 ep_g cnt ∧ ov = false := by
  rw [u64_xor_shr8_iff_div]
  have hgn := encodeGlobalWord_toNat hg ov
  have hln := encodeLocalWord_toNat hm
  have hs := toNat_const_vals.2.2.2.1
  have hor : (encodeGlobalWord ep_g ov ||| STREAM_L1_BIT).toNat =
      2 ^ 21 * ep_g + (if ov then 2 ^ 63 else 0) + 2 ^ 62 := by
    rw [UInt64.toNat_or, hgn, hs]
    have hlt62 : 2 ^ 21 * ep_g < 2 ^ 62 := by unfold MAX_EPOCH at hg; omega
    cases ov
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      rw [Nat.or_comm]
      have h := nat_or_disjoint_pow (a := 1) (b := 2 ^ 21 * ep_g) (k := 62) hlt62
      rw [Nat.mul_one] at h; omega
    · simp only [↓reduceIte]
      have h := nat_or_high_bits (a := 2) (b := 1) (c := 2 ^ 21 * ep_g) (k := 62) hlt62 (by decide)
      calc (2 ^ 21 * ep_g + 2 ^ 63) ||| 2 ^ 62
          = (2 ^ 62 * 2 + 2 ^ 21 * ep_g) ||| (2 ^ 62 * 1) := by congr 1 <;> omega
        _ = 2 ^ 62 * (2 + 1) + 2 ^ 21 * ep_g := h
        _ = 2 ^ 21 * ep_g + 2 ^ 63 + 2 ^ 62 := by omega
  rw [hln, hor]
  cases m with
  | uninit =>
    unfold MAX_EPOCH at hg; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | quiescent =>
    unfold MAX_EPOCH at hg; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode0 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode2 ep =>
    have hep : ep < MAX_EPOCH := hm; unfold MAX_EPOCH at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp_all <;> omega
    · intro ⟨_, h, _⟩; cases h
  | mode1 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩; unfold MAX_EPOCH MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h
      have hov : ov = false := by cases ov <;> simp_all <;> omega
      subst hov
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h
      exact ⟨cnt, by congr 1; omega, rfl⟩
    · intro ⟨cnt', hmeq, hov⟩
      cases hmeq; subst hov
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      omega

/-- Theorem A5 (Exact `record_slow_cold` Mode 2 check):
    `(g ||| OVERFLOW_LOCAL_BIT) = w` holds IFF `m = .mode2 ep_g ∧ ov = true`. -/
theorem mode2_slow_check_iff {m : LocalMode} {ep_g : Nat} {ov : Bool}
    (hm : m.valid) (hg : ep_g < MAX_EPOCH) :
    (encodeGlobalWord ep_g ov ||| OVERFLOW_LOCAL_BIT = encodeLocalWord m) ↔
      (m = .mode2 ep_g ∧ ov = true) := by
  rw [← UInt64.toNat_inj, UInt64.toNat_or]
  have hgn := encodeGlobalWord_toNat hg ov
  have hln := encodeLocalWord_toNat hm
  have ho := toNat_const_vals.2.2.2.2.1
  rw [hgn, hln, ho]
  have hlt61 : 2 ^ 21 * ep_g < 2 ^ 61 := by unfold MAX_EPOCH at hg; omega
  have hdisj : (2 ^ 21 * ep_g + if ov then 2 ^ 63 else 0) ||| 2 ^ 61 =
      2 ^ 21 * ep_g + (if ov then 2 ^ 63 else 0) + 2 ^ 61 := by
    cases ov
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      rw [Nat.or_comm]
      have h := nat_or_disjoint_pow (a := 1) (b := 2 ^ 21 * ep_g) (k := 61) hlt61
      rw [Nat.mul_one] at h
      omega
    · simp only [↓reduceIte]
      have h := nat_or_high_bits (a := 4) (b := 1) (c := 2 ^ 21 * ep_g) (k := 61) hlt61 (by decide)
      calc (2 ^ 21 * ep_g + 2 ^ 63) ||| 2 ^ 61
          = (2 ^ 61 * 4 + 2 ^ 21 * ep_g) ||| (2 ^ 61 * 1) := by congr 1 <;> omega
        _ = 2 ^ 61 * (4 + 1) + 2 ^ 21 * ep_g := h
        _ = 2 ^ 21 * ep_g + 2 ^ 63 + 2 ^ 61 := by omega
  rw [hdisj]
  cases m with
  | uninit =>
    unfold MAX_EPOCH at hg; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h <;> omega
    · intro ⟨h, _⟩; cases h
  | quiescent =>
    unfold MAX_EPOCH at hg; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h <;> omega
    · intro ⟨h, _⟩; cases h
  | mode0 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    unfold MAX_EPOCH MAX_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h <;> omega
    · intro ⟨h, _⟩; cases h
  | mode1 ep cnt =>
    rcases hm with ⟨hep, hcnt⟩
    unfold MAX_EPOCH MAX_M1_CNT at *; simp only [localWordNat]
    constructor
    · intro h; cases ov <;> simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h <;> omega
    · intro ⟨h, _⟩; cases h
  | mode2 ep =>
    have hep : ep < MAX_EPOCH := hm
    unfold MAX_EPOCH at *; simp only [localWordNat]
    constructor
    · intro h
      have hov : ov = true := by
        cases ov
        · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h; omega
        · rfl
      subst hov
      simp only [↓reduceIte] at h
      exact ⟨by congr 1; omega, rfl⟩
    · intro ⟨hmeq, hov⟩
      cases hmeq; subst hov; simp only [↓reduceIte]; omega

/-- Non-Vacuity Theorem A7 (Why the Bit-20 Guard Bit Is Essential):
    Without the 1-bit guard at bit 20 (packing epoch directly at bit 20 above a 20-bit counter),
    a thread lagging at epoch 5 with saturated counter `2^20 - 1` wraps on `+ 1` directly into
    global epoch 6, falsely passing the fast-path epoch check! -/
theorem non_vacuity_missing_guard_bit_collision :
    let buggy_local_ep5_sat : UInt64 := ((5 : UInt64) <<< 20) ||| (((1 : UInt64) <<< 20) - 1)
    let buggy_global_ep6 : UInt64 := (6 : UInt64) <<< 20
    (buggy_local_ep5_sat + 1) ^^^ buggy_global_ep6 = 0 := by
  decide

/-- Non-Vacuity Theorem A7b (Mode 1 Bit-8 Guard Stops at `M1_MASK = 255`):
    At `cnt = 255` (`M1_MASK`), incrementing `encodeLocalWord (.mode1 ep 255)` sets bit 8
    (`M1_GUARD_BIT`), rejecting the inline Mode-1 fast check (forcing a cold stride flush into
    the Linear-Counting `SnapSlot`) while never corrupting epoch bit 21. -/
theorem non_vacuity_mode1_guard_stops_at_255 {ep : Nat} (hep : ep < MAX_EPOCH) :
    ((((encodeLocalWord (.mode1 ep 255) + 1) ^^^ encodeGlobalWord ep false) ^^^ STREAM_L1_BIT) >>> 8 ≠ 0) ∧
    decodeEpoch (encodeLocalWord (.mode1 ep 255) + 1) = ep := by
  constructor
  · intro h
    have ⟨cnt, hmeq, _, hlt⟩ :=
      (mode1_fast_check_iff (m := .mode1 ep 255) (ep_g := ep) (ov := false)
        ⟨hep, by unfold MAX_M1_CNT; omega⟩ hep).mp h
    cases hmeq
    unfold MAX_M1_CNT at hlt; omega
  · have hln := encodeLocalWord_toNat (m := .mode1 ep 255) ⟨hep, by unfold MAX_M1_CNT; omega⟩
    unfold decodeEpoch
    rw [UInt64.toNat_shiftRight, UInt64.toNat_and, Nat.shiftRight_eq_div_pow,
        UInt64.toNat_add, UInt64.toNat_one, hln, toNat_const_vals.2.2.2.2.2.2.1]
    simp only [localWordNat]
    have hlt_ep : 2 ^ 21 * ep < 2 ^ 60 := by unfold MAX_EPOCH at hep; omega
    have hmod : (2 ^ 62 + 2 ^ 21 * ep + 255 + 1) % 2 ^ 64 = 2 ^ 60 * 4 + 2 ^ 21 * ep + 256 := by
      unfold MAX_EPOCH at hep; omega
    rw [hmod]
    have hmask : (2 ^ 60 * 4 + 2 ^ 21 * ep + 256) &&& ((2 ^ 39 - 1) * 2 ^ 21) = 2 ^ 21 * ep := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and]
      have hm_val : ((2 ^ 39 - 1) * 2 ^ 21).testBit i = (decide (21 ≤ i) && decide (i < 60)) := by
        have hm_eq : (2 ^ 39 - 1) * 2 ^ 21 = 2 ^ 21 * (2 ^ 39 - 1) := by omega
        rw [hm_eq]
        have ht := Nat.testBit_two_pow_mul_add (2 ^ 39 - 1) (Nat.two_pow_pos 21) i
        simp only [Nat.add_zero] at ht
        rw [ht]
        by_cases h1 : i < 21
        · simp [h1, show ¬(21 ≤ i) by omega]
        · simp only [h1, ↓reduceIte, show 21 ≤ i by omega, decide_true, Bool.true_and]
          rw [Nat.testBit_two_pow_sub_one]
          by_cases h2 : i < 60 <;> simp [h2, show (i - 21 < 39) ↔ (i < 60) by omega]
      rw [hm_val]
      by_cases h1 : i < 21
      · have hzero : (2 ^ 21 * ep).testBit i = false := by
          have := Nat.testBit_two_pow_mul_add ep (Nat.two_pow_pos 21) i
          simpa [h1] using this
        simp [show ¬(21 ≤ i) by omega, hzero]
      · by_cases h2 : i < 60
        · simp only [show 21 ≤ i by omega, h2, decide_true, Bool.and_self, Bool.and_true]
          have hsub : 2 ^ 60 * 4 + 2 ^ 21 * ep + 256 = 2 ^ 60 * 4 + (2 ^ 21 * ep + 256) := by omega
          rw [hsub]
          have ht1 := Nat.testBit_two_pow_mul_add 4 (b := 2 ^ 21 * ep + 256) (i := 60) (by omega) i
          rw [ht1]; simp only [h2, ↓reduceIte]
          have ht2 := Nat.testBit_two_pow_mul_add ep (b := 256) (i := 21) (by omega) i
          have ht3 := Nat.testBit_two_pow_mul_add ep (Nat.two_pow_pos 21) i
          simp only [Nat.add_zero] at ht3
          rw [ht2, ht3]; simp [h1]
        · have hz := nat_testBit_zero_of_lt 60 i hlt_ep (by omega)
          simp [h2, hz]
    rw [hmask, Nat.mul_comm]
    exact Nat.mul_div_cancel ep (Nat.two_pow_pos 21)

#print axioms decode_encode_global
#print axioms decode_encode_local_active
#print axioms atomic_load_fast_check_iff
#print axioms fast_path_bit_check_iff
#print axioms fast_path_increment_eq
#print axioms mode1_fast_check_iff
#print axioms mode1_fast_increment_eq
#print axioms mode1_slow_check_iff
#print axioms mode2_slow_check_iff
#print axioms non_vacuity_missing_guard_bit_collision
#print axioms non_vacuity_mode1_guard_stops_at_255

end SpectralArc.HotTlsRefinement

/-! ## Part B: Multi-Thread Concrete 3-Mode `HotTls` → Abstract Protocol Refinement Proof -/

namespace SpectralArc.HotTlsRefinement

set_option linter.unusedSimpArgs false

/-- Non-zero sentinel pointer address representing the tracked `ArcBox<T>` allocation within an epoch. -/
def TRACKED_PTR : UInt64 := 0x1000

/-- Functional map update helper (`String → α`). -/
def upd {α : Type} (f : String → α) (k : String) (v : α) : String → α :=
  fun x => if x = k then v else f x

@[simp] theorem upd_same {α : Type} (f : String → α) (k : String) (v : α) :
    upd f k v k = v := by simp [upd]

@[simp] theorem upd_ne {α : Type} (f : String → α) (k x : String) (v : α) (h : x ≠ k) :
    upd f k v x = f x := by simp [upd, h]

def sumOver (ts : List String) (f : String → Int) : Int :=
  ts.foldl (fun acc t => acc + f t) 0

private theorem foldl_shift (l : List String) (f : String → Int) (init : Int) :
    l.foldl (fun acc t => acc + f t) init = init + sumOver l f := by
  induction l generalizing init with
  | nil => simp [sumOver]
  | cons x xs ih =>
    unfold sumOver
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + f x), ih (f x)]
    omega

private theorem sumOver_cons (x : String) (xs : List String) (f : String → Int) :
    sumOver (x :: xs) f = f x + sumOver xs f := by
  unfold sumOver
  simp only [List.foldl_cons, Int.zero_add]
  exact foldl_shift xs f (f x)

private theorem sumOver_zero (l : List String) (f : String → Int) (h : ∀ t ∈ l, f t = 0) :
    sumOver l f = 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [sumOver_cons, h x (by simp), ih (fun t ht => h t (by simp [ht]))]
    omega

private theorem sumOver_congr (l : List String) (f g : String → Int) (h : ∀ t ∈ l, f t = g t) :
    sumOver l f = sumOver l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [sumOver_cons, sumOver_cons, h x (by simp), ih (fun t ht => h t (by simp [ht]))]

private theorem sumOver_add (l : List String) (f g : String → Int) :
    sumOver l (fun t => f t + g t) = sumOver l f + sumOver l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [sumOver_cons, sumOver_cons, sumOver_cons, ih]
    omega

private theorem sumOver_nonneg (l : List String) (f : String → Int) (h : ∀ t ∈ l, 0 ≤ f t) :
    0 ≤ sumOver l f := by
  induction l with
  | nil => simp [sumOver]
  | cons x xs ih =>
    rw [sumOver_cons]
    have hx := h x (by simp)
    have hxs := ih (fun t ht => h t (by simp [ht]))
    omega

private theorem sumOver_le (l : List String) (f g : String → Int) (h : ∀ t ∈ l, f t ≤ g t) :
    sumOver l f ≤ sumOver l g := by
  induction l with
  | nil => simp [sumOver]
  | cons x xs ih =>
    rw [sumOver_cons, sumOver_cons]
    have hx := h x (by simp)
    have hxs := ih (fun t ht => h t (by simp [ht]))
    omega

private theorem sumOver_ge_elem (l : List String) (f : String → Int)
    (h0 : ∀ t ∈ l, 0 ≤ f t) {x : String} (hx : x ∈ l) : f x ≤ sumOver l f := by
  induction l with
  | nil => cases hx
  | cons y ys ih =>
    rw [sumOver_cons]
    rcases List.mem_cons.mp hx with rfl | hmem
    · have hys := sumOver_nonneg ys f (fun t ht => h0 t (by simp [ht]))
      omega
    · have hy := h0 y (by simp)
      have hys := ih (fun t ht => h0 t (by simp [ht])) hmem
      omega

private theorem sumOver_upd (l : List String) (f : String → Int) (hnd : l.Nodup)
    {x : String} (v : Int) (hx : x ∈ l) :
    sumOver l (upd f x v) = sumOver l f + (v - f x) := by
  induction l with
  | nil => cases hx
  | cons y ys ih =>
    rw [List.nodup_cons] at hnd
    rw [sumOver_cons, sumOver_cons]
    rcases List.mem_cons.mp hx with rfl | hmem
    · simp only [upd_same]
      have hcongr : sumOver ys (upd f x v) = sumOver ys f := by
        apply sumOver_congr
        intro t ht
        have hne : t ≠ x := fun heq => hnd.1 (heq ▸ ht)
        exact upd_ne f x t v hne
      rw [hcongr]
      omega
    · have hne : y ≠ x := fun heq => hnd.1 (heq ▸ hmem)
      rw [upd_ne f x y v hne, ih hnd.2 hmem]
      omega

/-! ### Abstract Protocol Model (1-to-1 Mirror of `spectral_epoch.qnt`) -/

structure AbstractState where
  globalEpoch : Int
  settling : Bool
  settledRc : Int
  zeroSince : Int
  freed : Bool
  atomicOwns : Bool
  maxLoaderEpoch : Int
  active : String → Bool
  localEpoch : String → Int
  syncedToGlobal : String → Bool
  heldClosed : String → Int
  heldNext : String → Int
  loadPinned : String → Int
  bankEven : String → Int
  bankOdd : String → Int

def absClosedBankSum (ts : List String) (s : AbstractState) : Int :=
  if (s.globalEpoch - 1) % 2 = 0 then sumOver ts s.bankEven else sumOver ts s.bankOdd

def absNextBankSum (ts : List String) (s : AbstractState) : Int :=
  if s.globalEpoch % 2 = 0 then sumOver ts s.bankEven else sumOver ts s.bankOdd

def absOtherBankSum (ts : List String) (s : AbstractState) : Int :=
  if s.globalEpoch % 2 = 0 then sumOver ts s.bankOdd else sumOver ts s.bankEven

def absSyncedSum (ts : List String) (sync : String → Bool) (m : String → Int) : Int :=
  sumOver ts (fun t => if sync t = true then m t else 0)

def absAtomicSyncedVal (ao : Bool) (ml ep : Int) : Int :=
  if ao = true ∧ ml = ep then 1 else 0

def absDVal (ts : List String) (s : AbstractState) : Int :=
  absSyncedSum ts s.syncedToGlobal s.heldClosed +
  absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch +
  sumOver ts s.heldNext -
  absNextBankSum ts s

def AbstractInit (s : AbstractState) : Prop :=
  s = {
    globalEpoch := 0
    settling := false
    settledRc := 1
    zeroSince := -1
    freed := false
    atomicOwns := true
    maxLoaderEpoch := 0
    active := fun _ => true
    localEpoch := fun _ => 0
    syncedToGlobal := fun _ => true
    heldClosed := fun _ => 0
    heldNext := fun _ => 0
    loadPinned := fun _ => -1
    bankEven := fun _ => 0
    bankOdd := fun _ => 0
  }

inductive AbstractStep (ts : List String) : AbstractState → AbstractState → Prop where
  | beginSettle {s : AbstractState} (hns : s.settling = false) :
      AbstractStep ts s { s with
        globalEpoch := s.globalEpoch + 1
        settling := true
        syncedToGlobal := fun _ => false }
  | syncEpoch {s : AbstractState} (t : String) (ht : t ∈ ts) (hlp : s.loadPinned t = -1) :
      AbstractStep ts s { s with
        active := upd s.active t true
        localEpoch := upd s.localEpoch t s.globalEpoch
        syncedToGlobal := upd s.syncedToGlobal t true }
  | goQuiescent {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hact : s.active t = true) (hlp : s.loadPinned t = -1) :
      AbstractStep ts s { s with
        active := upd s.active t false
        localEpoch := upd s.localEpoch t (-1) }
  | cloneAndSend {s : AbstractState} (src dst : String) (hsrc : src ∈ ts) (hdst : dst ∈ ts)
      (hact : s.active src = true) (hlp : s.loadPinned src = -1)
      (hheld : if s.settling = true ∧ s.localEpoch src = s.globalEpoch
               then s.heldClosed src + s.heldNext src ≥ 1
               else s.heldClosed src ≥ 1) :
      AbstractStep ts s (
        let ep := s.localEpoch src
        let inNext := decide (s.settling = true ∧ ep = s.globalEpoch)
        { s with
          bankEven := if ep % 2 = 0 then upd s.bankEven src (s.bankEven src + 1) else s.bankEven
          bankOdd := if ep % 2 ≠ 0 then upd s.bankOdd src (s.bankOdd src + 1) else s.bankOdd
          heldClosed := if inNext = true then s.heldClosed else upd s.heldClosed dst (s.heldClosed dst + 1)
          heldNext := if inNext = true then upd s.heldNext dst (s.heldNext dst + 1) else s.heldNext })
  | dropClosed {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hact : s.active t = true) (hlp : s.loadPinned t = -1) (hhc : s.heldClosed t ≥ 1) :
      AbstractStep ts s (
        let ep := s.localEpoch t
        { s with
          bankEven := if ep % 2 = 0 then upd s.bankEven t (s.bankEven t - 1) else s.bankEven
          bankOdd := if ep % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t - 1) else s.bankOdd
          heldClosed := upd s.heldClosed t (s.heldClosed t - 1) })
  | dropNext {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hact : s.active t = true) (hset : s.settling = true) (heq : s.localEpoch t = s.globalEpoch)
      (hlp : s.loadPinned t = -1) (hhn : s.heldNext t ≥ 1) :
      AbstractStep ts s (
        let ep := s.localEpoch t
        { s with
          bankEven := if ep % 2 = 0 then upd s.bankEven t (s.bankEven t - 1) else s.bankEven
          bankOdd := if ep % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t - 1) else s.bankOdd
          heldNext := upd s.heldNext t (s.heldNext t - 1) })
  | atomicLoadBegin {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hact : s.active t = true) (hao : s.atomicOwns = true) (hlp : s.loadPinned t = -1) :
      AbstractStep ts s (
        let ep := s.localEpoch t
        { s with
          loadPinned := upd s.loadPinned t ep
          maxLoaderEpoch := if ep > s.maxLoaderEpoch then ep else s.maxLoaderEpoch })
  | atomicLoadCommit {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hact : s.active t = true) (hep : s.loadPinned t ≥ 0) :
      AbstractStep ts s (
        let ep := s.loadPinned t
        let inNext := decide (s.settling = true ∧ ep = s.globalEpoch)
        { s with
          bankEven := if ep % 2 = 0 then upd s.bankEven t (s.bankEven t + 1) else s.bankEven
          bankOdd := if ep % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t + 1) else s.bankOdd
          heldClosed := if inNext = true then s.heldClosed else upd s.heldClosed t (s.heldClosed t + 1)
          heldNext := if inNext = true then upd s.heldNext t (s.heldNext t + 1) else s.heldNext
          loadPinned := upd s.loadPinned t (-1) })
  | atomicSwapOut {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hao : s.atomicOwns = true) (hlp : s.loadPinned t = -1) :
      AbstractStep ts s (
        let mustSyncNext := decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch)
        { s with
          atomicOwns := false
          active := if mustSyncNext = true then upd s.active t true else s.active
          localEpoch := if mustSyncNext = true then upd s.localEpoch t s.globalEpoch else s.localEpoch
          syncedToGlobal := if mustSyncNext = true then upd s.syncedToGlobal t true else s.syncedToGlobal
          heldClosed := if mustSyncNext = true then s.heldClosed else upd s.heldClosed t (s.heldClosed t + 1)
          heldNext := if mustSyncNext = true then upd s.heldNext t (s.heldNext t + 1) else s.heldNext })
  | atomicStoreBack {s : AbstractState} (t : String) (ht : t ∈ ts)
      (hact : s.active t = true) (hnao : s.atomicOwns = false) (hlp : s.loadPinned t = -1)
      (hheld : if s.settling = true ∧ s.localEpoch t = s.globalEpoch
               then s.heldClosed t + s.heldNext t ≥ 1
               else s.heldClosed t ≥ 1) :
      AbstractStep ts s (
        let useClosed := decide (s.heldClosed t ≥ 1)
        { s with
          atomicOwns := true
          maxLoaderEpoch := s.localEpoch t
          heldClosed := if useClosed = true then upd s.heldClosed t (s.heldClosed t - 1) else s.heldClosed
          heldNext := if useClosed = true then s.heldNext else upd s.heldNext t (s.heldNext t - 1) })
  | finishSettle {s : AbstractState} (hset : s.settling = true)
      (hall : ∀ t ∈ ts, s.active t = false ∨ s.localEpoch t = s.globalEpoch) :
      AbstractStep ts s (
        let closed := s.globalEpoch - 1
        let delta := absClosedBankSum ts s
        let newRc := s.settledRc + delta
        let newZero :=
          if newRc > 0 then -1
          else if newRc = 0 ∧ s.zeroSince = -1 then closed
          else s.zeroSince
        let doFree := decide (s.freed = false ∧ newRc = 0 ∧ newZero ≠ -1 ∧ closed ≥ newZero + 1)
        { s with
          settledRc := newRc
          zeroSince := newZero
          freed := s.freed || doFree
          settling := false
          bankEven := if closed % 2 = 0 then (fun _ => 0) else s.bankEven
          bankOdd := if closed % 2 ≠ 0 then (fun _ => 0) else s.bankOdd
          heldClosed := fun t => s.heldClosed t + s.heldNext t
          heldNext := fun _ => 0
          syncedToGlobal := fun _ => true })

/-! ### Abstract Inductive Safety Proof (`AbstractInv` → P1, P2, P3) -/

structure AbstractInv (ts : List String) (s : AbstractState) : Prop where
  epoch_nonneg : 0 ≤ s.globalEpoch
  settling_pos : s.settling = true → 1 ≤ s.globalEpoch
  maxLoader_le : s.maxLoaderEpoch ≤ s.globalEpoch
  handles_nonneg : ∀ t ∈ ts, 0 ≤ s.heldClosed t ∧ 0 ≤ s.heldNext t
  epoch_window : ∀ t ∈ ts,
    if s.active t = true then
      if s.settling = true then
        s.localEpoch t = s.globalEpoch ∨ s.localEpoch t = s.globalEpoch - 1
      else
        s.localEpoch t = s.globalEpoch
    else
      s.localEpoch t = -1
  synced_of_eq : ∀ t ∈ ts, s.active t = true → s.localEpoch t = s.globalEpoch → s.syncedToGlobal t = true
  eq_of_synced : s.settling = true → ∀ t ∈ ts, s.syncedToGlobal t = true → s.active t = true →
    s.localEpoch t = s.globalEpoch
  loadPinned_valid : ∀ t ∈ ts, s.loadPinned t ≥ 0 →
    s.active t = true ∧ s.loadPinned t = s.localEpoch t
  conservation :
    s.settledRc + sumOver ts s.bankEven + sumOver ts s.bankOdd =
    (if s.atomicOwns = true then 1 else 0) + sumOver ts s.heldClosed + sumOver ts s.heldNext
  not_settling_clean : s.settling = false →
    (∀ t ∈ ts, s.heldNext t = 0) ∧ absOtherBankSum ts s = 0
  D_nonneg : s.settling = true → 0 ≤ absDVal ts s
  D_pos : s.settling = true →
    (sumOver ts s.heldNext ≥ 1 ∨
     absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 ∨
     (∃ t ∈ ts, s.loadPinned t = s.globalEpoch) ∨
     absSyncedSum ts s.syncedToGlobal s.heldClosed ≥ 1) →
    1 ≤ absDVal ts s
  freed_dead : s.freed = true →
    s.atomicOwns = false ∧
    sumOver ts s.heldClosed = 0 ∧
    sumOver ts s.heldNext = 0 ∧
    (∀ t ∈ ts, s.loadPinned t < 0)

private theorem absSyncedSum_zero_sync (ts : List String) (m : String → Int) :
    absSyncedSum ts (fun _ => false) m = 0 := by
  unfold absSyncedSum
  exact sumOver_zero ts _ (fun _ _ => by simp)

private theorem absSyncedSum_bounds (ts : List String) (sync : String → Bool) (m : String → Int)
    (h : ∀ t ∈ ts, 0 ≤ m t) :
    0 ≤ absSyncedSum ts sync m ∧ absSyncedSum ts sync m ≤ sumOver ts m := by
  constructor
  · unfold absSyncedSum
    exact sumOver_nonneg ts _ (fun t ht => by split; exact h t ht; omega)
  · unfold absSyncedSum
    exact sumOver_le ts _ _ (fun t ht => by split; omega; exact h t ht)

private theorem absSyncedSum_ge_get (ts : List String) (sync : String → Bool) (m : String → Int)
    (h : ∀ t ∈ ts, 0 ≤ m t) {x : String} (hx : x ∈ ts) (hs : sync x = true) :
    m x ≤ absSyncedSum ts sync m := by
  unfold absSyncedSum
  have hge := sumOver_ge_elem ts (fun t => if sync t = true then m t else 0)
    (fun t ht => by split; exact h t ht; omega) hx
  simpa [hs] using hge

private theorem absSyncedSum_upd_held (ts : List String) (hnd : ts.Nodup)
    (sync : String → Bool) (m : String → Int) {x : String} (v : Int) (hx : x ∈ ts) :
    absSyncedSum ts sync (upd m x v) =
    absSyncedSum ts sync m + (if sync x = true then v - m x else 0) := by
  unfold absSyncedSum
  have hcongr : sumOver ts (fun t => if sync t = true then upd m x v t else 0) =
      sumOver ts (upd (fun t => if sync t = true then m t else 0) x (if sync x = true then v else 0)) := by
    apply sumOver_congr
    intro t _
    by_cases htx : t = x
    · subst htx; simp [upd]
    · simp [upd, htx]
  rw [hcongr, sumOver_upd ts _ hnd _ hx]
  split <;> omega

private theorem absSyncedSum_upd_sync_true (ts : List String) (hnd : ts.Nodup)
    (sync : String → Bool) (m : String → Int) {x : String} (hx : x ∈ ts) :
    absSyncedSum ts (upd sync x true) m =
    absSyncedSum ts sync m + (if sync x = true then 0 else m x) := by
  unfold absSyncedSum
  have hcongr : sumOver ts (fun t => if upd sync x true t = true then m t else 0) =
      sumOver ts (upd (fun t => if sync t = true then m t else 0) x (m x)) := by
    apply sumOver_congr
    intro t _
    by_cases htx : t = x
    · subst htx; simp [upd]
    · simp [upd, htx]
  rw [hcongr, sumOver_upd ts _ hnd _ hx]
  split <;> omega

theorem abs_inv_init {ts : List String} {s : AbstractState} (hi : AbstractInit s) :
    AbstractInv ts s := by
  rw [hi]
  refine ⟨by dsimp; omega, by simp, by dsimp; omega, fun _ _ => ⟨by dsimp; omega, by dsimp; omega⟩,
          fun _ _ => by simp, fun _ _ _ _ => rfl, by simp, fun _ _ h => by simp at h,
          by simp [sumOver_zero], fun _ => ⟨fun _ _ => rfl, by unfold absOtherBankSum; simp [sumOver_zero]⟩,
          by simp, by simp, by simp⟩

theorem abs_inv_step {ts : List String} (hnd : ts.Nodup) {s s' : AbstractState}
    (h : AbstractInv ts s) (hs : AbstractStep ts s s') : AbstractInv ts s' := by
  have hClosedNn : 0 ≤ sumOver ts s.heldClosed := sumOver_nonneg ts _ (fun t ht => (h.handles_nonneg t ht).1)
  have hNextNn : 0 ≤ sumOver ts s.heldNext := sumOver_nonneg ts _ (fun t ht => (h.handles_nonneg t ht).2)
  have hSyncB := absSyncedSum_bounds ts s.syncedToGlobal s.heldClosed (fun t ht => (h.handles_nonneg t ht).1)
  cases hs with
  | beginSettle hns =>
    have ⟨hNextZ, hOtherZ⟩ := h.not_settling_clean hns
    have hSumNextZ : sumOver ts s.heldNext = 0 := sumOver_zero ts _ hNextZ
    have hNextBankZ : absNextBankSum ts { s with globalEpoch := s.globalEpoch + 1, settling := true, syncedToGlobal := fun _ => false } = 0 := by
      unfold absNextBankSum; unfold absOtherBankSum at hOtherZ
      dsimp; by_cases hev : s.globalEpoch % 2 = 0
      · have hne : (s.globalEpoch + 1) % 2 ≠ 0 := by omega
        simp [hne]; simpa [hev] using hOtherZ
      · have hev' : (s.globalEpoch + 1) % 2 = 0 := by omega
        simp [hev']; simpa [hev] using hOtherZ
    have hAtZ : absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch (s.globalEpoch + 1) = 0 := by
      unfold absAtomicSyncedVal; have := h.maxLoader_le
      have : ¬(s.atomicOwns = true ∧ s.maxLoaderEpoch = s.globalEpoch + 1) := fun ⟨_, he⟩ => by omega
      simp [this]
    have hDZ : absDVal ts { s with globalEpoch := s.globalEpoch + 1, settling := true, syncedToGlobal := fun _ => false } = 0 := by
      unfold absDVal; rw [hNextBankZ]; dsimp; rw [absSyncedSum_zero_sync, hAtZ, hSumNextZ]; omega
    refine ⟨by dsimp; have := h.epoch_nonneg; omega, fun _ => by dsimp; have := h.epoch_nonneg; omega,
            by dsimp; have := h.maxLoader_le; omega, h.handles_nonneg, ?_, ?_, ?_, h.loadPinned_valid,
            h.conservation, by simp, fun _ => by rw [hDZ]; omega, ?_, h.freed_dead⟩
    · intro t ht; dsimp; have hw := h.epoch_window t ht; simp only [hns, Bool.false_eq_true, ↓reduceIte] at hw
      by_cases ha : s.active t = true
      · simp [ha] at hw ⊢; omega
      · simp [ha] at hw ⊢; exact hw
    · intro t ht ha heq; dsimp at ha heq ⊢
      have hw := h.epoch_window t ht; simp only [hns, ha, Bool.false_eq_true, ↓reduceIte] at hw; omega
    · intro _ t ht hsy; simp at hsy
    · intro _ hact; dsimp at hact; exfalso
      rcases hact with h1 | h2 | ⟨t, ht, hlp⟩ | h4
      · omega
      · rw [hAtZ] at h2; omega
      · have := h.epoch_nonneg
        have ⟨ha, hle⟩ := h.loadPinned_valid t ht (by omega)
        have hw := h.epoch_window t ht; simp only [hns, ha, Bool.false_eq_true, ↓reduceIte] at hw; omega
      · rw [absSyncedSum_zero_sync] at h4; omega

  | syncEpoch t ht hlp =>
    have hSyncU := absSyncedSum_upd_sync_true ts hnd s.syncedToGlobal s.heldClosed ht
    have hDU : absDVal ts { s with active := upd s.active t true, localEpoch := upd s.localEpoch t s.globalEpoch, syncedToGlobal := upd s.syncedToGlobal t true } =
        absDVal ts s + (if s.syncedToGlobal t = true then 0 else s.heldClosed t) := by
      unfold absDVal absNextBankSum; dsimp; rw [hSyncU]; omega
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, h.handles_nonneg, ?_, ?_, ?_, ?_,
            h.conservation, h.not_settling_clean, ?_, ?_, h.freed_dead⟩
    · intro u hu; dsimp
      by_cases hut : u = t
      · subst hut; simp
      · simp [upd_ne _ _ _ _ hut]; exact h.epoch_window u hu
    · intro u hu ha heq; dsimp at ha heq ⊢
      by_cases hut : u = t
      · subst hut; simp
      · simp [upd_ne _ _ _ _ hut] at ha heq ⊢; exact h.synced_of_eq u hu ha heq
    · intro hset u hu hsy ha; dsimp at hset hsy ha ⊢
      by_cases hut : u = t
      · subst hut; simp
      · simp [upd_ne _ _ _ _ hut] at hsy ha ⊢; exact h.eq_of_synced hset u hu hsy ha
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : u = t
      · subst hut; omega
      · simp [upd_ne _ _ _ _ hut]; exact h.loadPinned_valid u hu hge
    · intro hset; rw [hDU]; have := h.D_nonneg hset; have := (h.handles_nonneg t ht).1; split <;> omega
    · intro hset hact; rw [hDU]; dsimp at hact
      have hDnn := h.D_nonneg hset; have hhc := (h.handles_nonneg t ht).1
      rcases hact with h1 | h2 | h3 | h4
      · have := h.D_pos hset (Or.inl h1); split <;> omega
      · have := h.D_pos hset (Or.inr (Or.inl h2)); split <;> omega
      · have := h.D_pos hset (Or.inr (Or.inr (Or.inl h3))); split <;> omega
      · rw [hSyncU] at h4
        by_cases hst : s.syncedToGlobal t = true
        · simp [hst] at h4 ⊢; exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
        · simp [hst] at h4 ⊢
          by_cases hpos : s.heldClosed t ≥ 1
          · omega
          · have := h.D_pos hset (Or.inr (Or.inr (Or.inr (by omega)))); omega

  | goQuiescent t ht hact hlp =>
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, h.handles_nonneg, ?_, ?_, ?_, ?_,
            h.conservation, h.not_settling_clean, h.D_nonneg, h.D_pos, h.freed_dead⟩
    · intro u hu; dsimp
      by_cases hut : u = t
      · subst hut; simp
      · simp [upd_ne _ _ _ _ hut]; exact h.epoch_window u hu
    · intro u hu ha heq; dsimp at ha heq ⊢
      by_cases hut : u = t
      · subst hut; simp at ha
      · simp [upd_ne _ _ _ _ hut] at ha heq ⊢; exact h.synced_of_eq u hu ha heq
    · intro hset u hu hsy ha; dsimp at hset hsy ha ⊢
      by_cases hut : u = t
      · subst hut; simp at ha
      · simp [upd_ne _ _ _ _ hut] at ha ⊢; exact h.eq_of_synced hset u hu hsy ha
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : u = t
      · subst hut; omega
      · simp [upd_ne _ _ _ _ hut]; exact h.loadPinned_valid u hu hge

  | cloneAndSend src dst hsrc hdst hact hlp hheld =>
    have hw := h.epoch_window src hsrc
    simp only [hact, ↓reduceIte] at hw
    have hBankSum :
        sumOver ts (if s.localEpoch src % 2 = 0 then upd s.bankEven src (s.bankEven src + 1) else s.bankEven) +
        sumOver ts (if s.localEpoch src % 2 ≠ 0 then upd s.bankOdd src (s.bankOdd src + 1) else s.bankOdd) =
        sumOver ts s.bankEven + sumOver ts s.bankOdd + 1 := by
      by_cases hm : s.localEpoch src % 2 = 0
      · simp [hm, sumOver_upd ts _ hnd _ hsrc]; omega
      · simp [hm, sumOver_upd ts _ hnd _ hsrc]; omega
    have hHeldAdd :
        sumOver ts (if decide (s.settling = true ∧ s.localEpoch src = s.globalEpoch) = true
                    then s.heldClosed else upd s.heldClosed dst (s.heldClosed dst + 1)) +
        sumOver ts (if decide (s.settling = true ∧ s.localEpoch src = s.globalEpoch) = true
                    then upd s.heldNext dst (s.heldNext dst + 1) else s.heldNext) =
        sumOver ts s.heldClosed + sumOver ts s.heldNext + 1 := by
      split <;> rw [sumOver_upd ts _ hnd _ hdst] <;> omega
    have hDEq : s.settling = true →
        absDVal ts { s with
          bankEven := if s.localEpoch src % 2 = 0 then upd s.bankEven src (s.bankEven src + 1) else s.bankEven
          bankOdd := if s.localEpoch src % 2 ≠ 0 then upd s.bankOdd src (s.bankOdd src + 1) else s.bankOdd
          heldClosed := if decide (s.settling = true ∧ s.localEpoch src = s.globalEpoch) = true
                        then s.heldClosed else upd s.heldClosed dst (s.heldClosed dst + 1)
          heldNext := if decide (s.settling = true ∧ s.localEpoch src = s.globalEpoch) = true
                      then upd s.heldNext dst (s.heldNext dst + 1) else s.heldNext } =
        absDVal ts s + (if s.localEpoch src = s.globalEpoch then 0
                        else if s.syncedToGlobal dst = true then 1 else 0) := by
      intro hset
      simp only [hset, ↓reduceIte] at hw
      unfold absDVal absNextBankSum; dsimp
      rcases hw with heq | hlag
      · simp only [hset, heq, and_self, decide_true, ↓reduceIte, sumOver_upd ts _ hnd _ hdst]
        by_cases hev : s.globalEpoch % 2 = 0
        · simp only [hev, ↓reduceIte, sumOver_upd ts _ hnd _ hsrc]; omega
        · simp only [hev, not_false_eq_true, ↓reduceIte, sumOver_upd ts _ hnd _ hsrc]; omega
      · have hne : s.localEpoch src ≠ s.globalEpoch := by omega
        simp only [hset, hne, and_false, decide_false, Bool.false_eq_true, ↓reduceIte,
                   absSyncedSum_upd_held ts hnd _ _ _ hdst]
        by_cases hev : s.globalEpoch % 2 = 0
        · have hne' : s.localEpoch src % 2 ≠ 0 := by omega
          simp [hev, hne']; split <;> omega
        · have hev' : s.localEpoch src % 2 = 0 := by omega
          simp [hev, hev']; split <;> omega
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq,
            h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hud : u = dst
      · subst hud; split <;> simp <;> omega
      · split <;> simp [upd_ne _ _ _ _ hud] <;> omega
    · dsimp only; have := h.conservation; omega
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      simp only [hns, Bool.false_eq_true, false_and, decide_false, ↓reduceIte] at hw ⊢
      refine ⟨hnz, ?_⟩
      unfold absOtherBankSum at hoz ⊢; dsimp; rw [hw]
      by_cases hev : s.globalEpoch % 2 = 0 <;> simp [hev] at hoz ⊢ <;> exact hoz
    · intro hset; rw [hDEq hset]; have := h.D_nonneg hset; split; omega; split <;> omega
    · intro hset hact'; dsimp only at hset hact' ⊢; rw [hDEq hset]
      have hDnn := h.D_nonneg hset
      simp only [hset, true_and] at hheld
      by_cases heq : s.localEpoch src = s.globalEpoch
      · simp only [heq, ↓reduceIte, Int.add_zero]
        have hsy : s.syncedToGlobal src = true := h.synced_of_eq src hsrc hact heq
        have hheld' : s.heldClosed src + s.heldNext src ≥ 1 := by simpa [heq] using hheld
        by_cases h1 : s.heldNext src ≥ 1
        · have hge := sumOver_ge_elem ts s.heldNext (fun u hu => (h.handles_nonneg u hu).2) hsrc
          exact h.D_pos hset (Or.inl (by omega))
        · have hge := absSyncedSum_ge_get ts s.syncedToGlobal s.heldClosed (fun u hu => (h.handles_nonneg u hu).1) hsrc hsy
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr (by omega))))
      · simp only [hset, heq, and_false, decide_false, Bool.false_eq_true, ↓reduceIte] at hact' ⊢
        rcases hact' with h1 | h2 | h3 | h4
        · have := h.D_pos hset (Or.inl h1); split <;> omega
        · have := h.D_pos hset (Or.inr (Or.inl h2)); split <;> omega
        · have := h.D_pos hset (Or.inr (Or.inr (Or.inl h3))); split <;> omega
        · rw [absSyncedSum_upd_held ts hnd _ _ _ hdst] at h4
          by_cases hsd : s.syncedToGlobal dst = true
          · simp [hsd]; omega
          · simp [hsd] at h4 ⊢; exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr
      have ⟨_, hcz, hnz, _⟩ := h.freed_dead hfr
      have hgeC := sumOver_ge_elem ts s.heldClosed (fun u hu => (h.handles_nonneg u hu).1) hsrc
      have hgeN := sumOver_ge_elem ts s.heldNext (fun u hu => (h.handles_nonneg u hu).2) hsrc
      split at hheld <;> omega

  | dropClosed t ht hact hlp hhc =>
    have hw := h.epoch_window t ht; simp only [hact, ↓reduceIte] at hw
    have hBankSum :
        sumOver ts (if s.localEpoch t % 2 = 0 then upd s.bankEven t (s.bankEven t - 1) else s.bankEven) +
        sumOver ts (if s.localEpoch t % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t - 1) else s.bankOdd) =
        sumOver ts s.bankEven + sumOver ts s.bankOdd - 1 := by
      by_cases hm : s.localEpoch t % 2 = 0
      · simp [hm, sumOver_upd ts _ hnd _ ht]; omega
      · simp [hm, sumOver_upd ts _ hnd _ ht]; omega
    have hHeldSum : sumOver ts (upd s.heldClosed t (s.heldClosed t - 1)) = sumOver ts s.heldClosed - 1 := by
      rw [sumOver_upd ts _ hnd _ ht]; omega
    have hSyncH := absSyncedSum_upd_held ts hnd s.syncedToGlobal s.heldClosed (s.heldClosed t - 1) ht
    have hDEq : s.settling = true →
        absDVal ts { s with
          bankEven := if s.localEpoch t % 2 = 0 then upd s.bankEven t (s.bankEven t - 1) else s.bankEven
          bankOdd := if s.localEpoch t % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t - 1) else s.bankOdd
          heldClosed := upd s.heldClosed t (s.heldClosed t - 1) } = absDVal ts s := by
      intro hset; simp only [hset, ↓reduceIte] at hw
      unfold absDVal absNextBankSum; dsimp; rw [hSyncH]
      rcases hw with heq | hlag
      · have hsy := h.synced_of_eq t ht hact heq
        simp only [hsy, heq, ↓reduceIte]
        by_cases hev : s.globalEpoch % 2 = 0
        · simp only [hev, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
        · simp only [hev, not_false_eq_true, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
      · have hnsy : s.syncedToGlobal t ≠ true := fun hsy => by have := h.eq_of_synced hset t ht hsy hact; omega
        simp only [hnsy, ↓reduceIte]
        by_cases hev : s.globalEpoch % 2 = 0
        · have hne : s.localEpoch t % 2 ≠ 0 := by omega
          simp [hev, hne]
        · have hev' : s.localEpoch t % 2 = 0 := by omega
          simp [hev, hev']
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq,
            h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp; have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : u = t
      · subst hut; simp; omega
      · simp [upd_ne _ _ _ _ hut]; exact ⟨hc, hn⟩
    · dsimp only; have := h.conservation; omega
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      refine ⟨hnz, ?_⟩
      simp only [hns, Bool.false_eq_true, ↓reduceIte] at hw
      unfold absOtherBankSum at hoz ⊢; dsimp; rw [hw]
      by_cases hev : s.globalEpoch % 2 = 0 <;> simp [hev] at hoz ⊢ <;> exact hoz
    · intro hset; rw [hDEq hset]; exact h.D_nonneg hset
    · intro hset hact'; rw [hDEq hset]; dsimp at hact'
      rcases hact' with h1 | h2 | h3 | h4
      · exact h.D_pos hset (Or.inl h1)
      · exact h.D_pos hset (Or.inr (Or.inl h2))
      · exact h.D_pos hset (Or.inr (Or.inr (Or.inl h3)))
      · rw [hSyncH] at h4
        have : absSyncedSum ts s.syncedToGlobal s.heldClosed ≥ 1 := by split at h4 <;> omega
        exact h.D_pos hset (Or.inr (Or.inr (Or.inr this)))
    · intro hfr; dsimp at hfr
      have ⟨_, hcz, _, _⟩ := h.freed_dead hfr
      have := sumOver_ge_elem ts s.heldClosed (fun u hu => (h.handles_nonneg u hu).1) ht; omega

  | dropNext t ht hact hset heq hlp hhn =>
    have hBankSum :
        sumOver ts (if s.localEpoch t % 2 = 0 then upd s.bankEven t (s.bankEven t - 1) else s.bankEven) +
        sumOver ts (if s.localEpoch t % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t - 1) else s.bankOdd) =
        sumOver ts s.bankEven + sumOver ts s.bankOdd - 1 := by
      by_cases hm : s.localEpoch t % 2 = 0
      · simp [hm, sumOver_upd ts _ hnd _ ht]; omega
      · simp [hm, sumOver_upd ts _ hnd _ ht]; omega
    have hNextSum : sumOver ts (upd s.heldNext t (s.heldNext t - 1)) = sumOver ts s.heldNext - 1 := by
      rw [sumOver_upd ts _ hnd _ ht]; omega
    have hDEq : absDVal ts { s with
          bankEven := if s.localEpoch t % 2 = 0 then upd s.bankEven t (s.bankEven t - 1) else s.bankEven
          bankOdd := if s.localEpoch t % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t - 1) else s.bankOdd
          heldNext := upd s.heldNext t (s.heldNext t - 1) } = absDVal ts s := by
      unfold absDVal absNextBankSum; dsimp; rw [hNextSum, heq]
      by_cases hev : s.globalEpoch % 2 = 0
      · simp only [hev, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
      · simp only [hev, not_false_eq_true, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq,
            h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp; have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : u = t
      · subst hut; simp; omega
      · simp [upd_ne _ _ _ _ hut]; exact ⟨hc, hn⟩
    · dsimp only; have := h.conservation; omega
    · intro hns; dsimp at hns; rw [hset] at hns; cases hns
    · intro _; rw [hDEq]; exact h.D_nonneg hset
    · intro _ _; rw [hDEq]
      have := sumOver_ge_elem ts s.heldNext (fun u hu => (h.handles_nonneg u hu).2) ht
      exact h.D_pos hset (Or.inl (by omega))
    · intro hfr; dsimp at hfr
      have ⟨_, _, hnz, _⟩ := h.freed_dead hfr
      have := sumOver_ge_elem ts s.heldNext (fun u hu => (h.handles_nonneg u hu).2) ht; omega

  | atomicLoadBegin t ht hact hao hlp =>
    have hw := h.epoch_window t ht; simp only [hact, ↓reduceIte] at hw
    have hEpLe : s.localEpoch t ≤ s.globalEpoch := by
      split at hw
      · rcases hw with h1 | h2 <;> omega
      · omega
    have hDGe : absDVal ts { s with
          loadPinned := upd s.loadPinned t (s.localEpoch t)
          maxLoaderEpoch := if s.localEpoch t > s.maxLoaderEpoch then s.localEpoch t else s.maxLoaderEpoch } ≥
        absDVal ts s := by
      unfold absDVal absNextBankSum absAtomicSyncedVal; dsimp; have := h.maxLoader_le
      split <;> split <;> omega
    refine ⟨h.epoch_nonneg, h.settling_pos, by dsimp; have := h.maxLoader_le; split <;> omega,
            h.handles_nonneg, h.epoch_window, h.synced_of_eq, h.eq_of_synced, ?_,
            h.conservation, h.not_settling_clean, ?_, ?_, ?_⟩
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : u = t
      · subst hut; simp [hact]
      · simp [upd_ne _ _ _ _ hut] at hge ⊢; exact h.loadPinned_valid u hu hge
    · intro hset; dsimp only; have := h.D_nonneg hset; omega
    · intro hset hact'; dsimp only at hact' ⊢
      have hDnn := h.D_nonneg hset; have hml := h.maxLoader_le
      rcases hact' with h1 | h2 | ⟨u, hu, hlp'⟩ | h4
      · have := h.D_pos hset (Or.inl h1); omega
      · by_cases hWas : s.maxLoaderEpoch = s.globalEpoch
        · have hAtWas : absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 := by
            unfold absAtomicSyncedVal; simp [hao, hWas]
          have := h.D_pos hset (Or.inr (Or.inl hAtWas)); omega
        · have hAtWas : absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 0 := by
            unfold absAtomicSyncedVal; simp [hWas]
          unfold absDVal at hDnn ⊢; dsimp at hDnn ⊢; unfold absNextBankSum at hDnn ⊢; dsimp at hDnn ⊢
          rw [h2]; rw [hAtWas] at hDnn; omega
      · by_cases hut : u = t
        · subst hut; simp at hlp'
          by_cases hWas : s.maxLoaderEpoch = s.globalEpoch
          · have hAtWas : absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 := by
              unfold absAtomicSyncedVal; simp [hao, hWas]
            have := h.D_pos hset (Or.inr (Or.inl hAtWas)); omega
          · have hAtWas : absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 0 := by
              unfold absAtomicSyncedVal; simp [hWas]
            have hAtNew : absAtomicSyncedVal s.atomicOwns
                (if s.localEpoch u > s.maxLoaderEpoch then s.localEpoch u else s.maxLoaderEpoch) s.globalEpoch = 1 := by
              unfold absAtomicSyncedVal; split <;> simp_all <;> omega
            unfold absDVal at hDnn ⊢; dsimp at hDnn ⊢; unfold absNextBankSum at hDnn ⊢; dsimp at hDnn ⊢
            rw [hAtNew]; rw [hAtWas] at hDnn; omega
        · simp [upd_ne _ _ _ _ hut] at hlp'
          have := h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨u, hu, hlp'⟩))); omega
      · have := h.D_pos hset (Or.inr (Or.inr (Or.inr h4))); omega
    · intro hfr; dsimp at hfr; have ⟨hao', _, _, _⟩ := h.freed_dead hfr; rw [hao] at hao'; cases hao'

  | atomicLoadCommit t ht hact hep =>
    have ⟨_, hlpEq⟩ := h.loadPinned_valid t ht hep
    have hw := h.epoch_window t ht; simp only [hact, ↓reduceIte] at hw
    have hBankSum :
        sumOver ts (if s.loadPinned t % 2 = 0 then upd s.bankEven t (s.bankEven t + 1) else s.bankEven) +
        sumOver ts (if s.loadPinned t % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t + 1) else s.bankOdd) =
        sumOver ts s.bankEven + sumOver ts s.bankOdd + 1 := by
      by_cases hm : s.loadPinned t % 2 = 0
      · simp [hm, sumOver_upd ts _ hnd _ ht]; omega
      · simp [hm, sumOver_upd ts _ hnd _ ht]; omega
    have hHeldAdd :
        sumOver ts (if decide (s.settling = true ∧ s.loadPinned t = s.globalEpoch) = true
                    then s.heldClosed else upd s.heldClosed t (s.heldClosed t + 1)) +
        sumOver ts (if decide (s.settling = true ∧ s.loadPinned t = s.globalEpoch) = true
                    then upd s.heldNext t (s.heldNext t + 1) else s.heldNext) =
        sumOver ts s.heldClosed + sumOver ts s.heldNext + 1 := by
      split <;> rw [sumOver_upd ts _ hnd _ ht] <;> omega
    have hDEq : s.settling = true →
        absDVal ts { s with
          bankEven := if s.loadPinned t % 2 = 0 then upd s.bankEven t (s.bankEven t + 1) else s.bankEven
          bankOdd := if s.loadPinned t % 2 ≠ 0 then upd s.bankOdd t (s.bankOdd t + 1) else s.bankOdd
          heldClosed := if decide (s.settling = true ∧ s.loadPinned t = s.globalEpoch) = true
                        then s.heldClosed else upd s.heldClosed t (s.heldClosed t + 1)
          heldNext := if decide (s.settling = true ∧ s.loadPinned t = s.globalEpoch) = true
                      then upd s.heldNext t (s.heldNext t + 1) else s.heldNext
          loadPinned := upd s.loadPinned t (-1) } = absDVal ts s := by
      intro hset; simp only [hset, ↓reduceIte] at hw
      unfold absDVal absNextBankSum; dsimp; rw [hlpEq]
      rcases hw with heq | hlag
      · simp only [hset, heq, and_self, decide_true, ↓reduceIte, sumOver_upd ts _ hnd _ ht]
        by_cases hev : s.globalEpoch % 2 = 0
        · simp only [hev, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
        · simp only [hev, not_false_eq_true, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
      · have hne : s.localEpoch t ≠ s.globalEpoch := by omega
        have hnsy : s.syncedToGlobal t ≠ true := fun hsy => by have := h.eq_of_synced hset t ht hsy hact; omega
        simp only [hset, hne, and_false, decide_false, Bool.false_eq_true, ↓reduceIte,
                   absSyncedSum_upd_held ts hnd _ _ _ ht, hnsy]
        by_cases hev : s.globalEpoch % 2 = 0
        · have hne' : s.localEpoch t % 2 ≠ 0 := by omega
          simp [hev, hne']
        · have hev' : s.localEpoch t % 2 = 0 := by omega
          simp [hev, hev']
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq,
            h.eq_of_synced, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp; have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : u = t
      · subst hut; split <;> simp <;> omega
      · split <;> simp [upd_ne _ _ _ _ hut] <;> omega
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : u = t
      · subst hut; simp at hge
      · simp [upd_ne _ _ _ _ hut] at hge ⊢; exact h.loadPinned_valid u hu hge
    · dsimp only; have := h.conservation; omega
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      simp only [hns, Bool.false_eq_true, false_and, decide_false, ↓reduceIte] at hw ⊢
      refine ⟨hnz, ?_⟩
      unfold absOtherBankSum at hoz ⊢; dsimp; rw [hlpEq, hw]
      by_cases hev : s.globalEpoch % 2 = 0 <;> simp [hev] at hoz ⊢ <;> exact hoz
    · intro hset; rw [hDEq hset]; exact h.D_nonneg hset
    · intro hset hact'; rw [hDEq hset]; dsimp at hact'
      rcases hact' with h1 | h2 | ⟨u, hu, hlp'⟩ | h4
      · by_cases heq : s.loadPinned t = s.globalEpoch
        · exact h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨t, ht, heq⟩)))
        · simp only [hset, heq, and_false, decide_false, Bool.false_eq_true, ↓reduceIte] at h1
          exact h.D_pos hset (Or.inl h1)
      · exact h.D_pos hset (Or.inr (Or.inl h2))
      · by_cases hut : u = t
        · subst hut; simp at hlp'; have := h.settling_pos hset; omega
        · simp [upd_ne _ _ _ _ hut] at hlp'
          exact h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨u, hu, hlp'⟩)))
      · by_cases heq : s.loadPinned t = s.globalEpoch
        · exact h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨t, ht, heq⟩)))
        · simp only [hset, heq, and_false, decide_false, Bool.false_eq_true, ↓reduceIte,
                     absSyncedSum_upd_held ts hnd _ _ _ ht] at h4
          have hnsy : s.syncedToGlobal t ≠ true := fun hsy => by
            have := h.eq_of_synced hset t ht hsy hact; omega
          simp [hnsy] at h4
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr; have ⟨_, _, _, hlpN⟩ := h.freed_dead hfr; have := hlpN t ht; omega

  | atomicSwapOut t ht hao hlp =>
    have hSyncU := absSyncedSum_upd_sync_true ts hnd s.syncedToGlobal s.heldClosed ht
    have hHeldAdd :
        sumOver ts (if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true
                    then s.heldClosed else upd s.heldClosed t (s.heldClosed t + 1)) +
        sumOver ts (if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true
                    then upd s.heldNext t (s.heldNext t + 1) else s.heldNext) =
        sumOver ts s.heldClosed + sumOver ts s.heldNext + 1 := by
      split <;> rw [sumOver_upd ts _ hnd _ ht] <;> omega
    have hDEq : s.settling = true →
        absDVal ts { s with
          atomicOwns := false
          active := if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true then upd s.active t true else s.active
          localEpoch := if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true then upd s.localEpoch t s.globalEpoch else s.localEpoch
          syncedToGlobal := if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true then upd s.syncedToGlobal t true else s.syncedToGlobal
          heldClosed := if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true then s.heldClosed else upd s.heldClosed t (s.heldClosed t + 1)
          heldNext := if decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true then upd s.heldNext t (s.heldNext t + 1) else s.heldNext } =
        absDVal ts s + (if s.maxLoaderEpoch = s.globalEpoch then
                          (if s.syncedToGlobal t = true then 0 else s.heldClosed t)
                        else
                          (if s.syncedToGlobal t = true then 1 else 0)) := by
      intro hset; unfold absDVal absNextBankSum absAtomicSyncedVal; dsimp
      by_cases hml : s.maxLoaderEpoch = s.globalEpoch
      · simp only [hset, hml, hao, and_self, decide_true, Bool.false_eq_true, false_and, ↓reduceIte,
                   hSyncU, sumOver_upd ts _ hnd _ ht]
        split <;> omega
      · simp only [hset, hml, hao, and_false, decide_false, Bool.false_eq_true, false_and, ↓reduceIte,
                   absSyncedSum_upd_held ts hnd _ _ _ ht]
        split <;> omega
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp; have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : u = t
      · subst hut; split <;> simp <;> omega
      · split <;> simp [upd_ne _ _ _ _ hut] <;> omega
    · intro u hu; dsimp
      split
      · by_cases hut : u = t
        · subst hut; rename_i hd; simp only [decide_eq_true_eq] at hd; simp [hd.1]
        · simp [upd_ne _ _ _ _ hut]; exact h.epoch_window u hu
      · exact h.epoch_window u hu
    · intro u hu ha heq; dsimp only at ha heq ⊢
      by_cases hms : decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true
      · simp only [hms, ↓reduceIte] at ha heq ⊢
        by_cases hut : u = t
        · subst hut; simp
        · simp [upd_ne _ _ _ _ hut] at ha heq ⊢; exact h.synced_of_eq u hu ha heq
      · simp only [hms, ↓reduceIte] at ha heq ⊢; exact h.synced_of_eq u hu ha heq
    · intro hset u hu hsy ha; dsimp only at hset hsy ha ⊢
      by_cases hms : decide (s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch) = true
      · simp only [hms, ↓reduceIte] at hsy ha ⊢
        by_cases hut : u = t
        · subst hut; simp
        · simp [upd_ne _ _ _ _ hut] at hsy ha ⊢; exact h.eq_of_synced hset u hu hsy ha
      · simp only [hms, ↓reduceIte] at hsy ha ⊢; exact h.eq_of_synced hset u hu hsy ha
    · intro u hu hge; dsimp at hge ⊢
      split
      · by_cases hut : u = t
        · subst hut; omega
        · simp [upd_ne _ _ _ _ hut]; exact h.loadPinned_valid u hu hge
      · exact h.loadPinned_valid u hu hge
    · dsimp only; have := h.conservation; simp only [hao, Bool.false_eq_true, ↓reduceIte] at this ⊢; omega
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      simp [hns]; exact ⟨hnz, hoz⟩
    · intro hset; rw [hDEq hset]; have := h.D_nonneg hset; have := (h.handles_nonneg t ht).1
      split <;> split <;> omega
    · intro hset hact'; rw [hDEq hset]; dsimp at hact'
      have hDnn := h.D_nonneg hset; have hhc := (h.handles_nonneg t ht).1
      by_cases hml : s.maxLoaderEpoch = s.globalEpoch
      · simp only [hml, ↓reduceIte]
        have hAtWas : absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 := by
          unfold absAtomicSyncedVal; simp [hao, hml]
        have := h.D_pos hset (Or.inr (Or.inl hAtWas)); split <;> omega
      · simp only [hset, hml, and_false, decide_false, Bool.false_eq_true, ↓reduceIte] at hact' ⊢
        rcases hact' with h1 | h2 | h3 | h4
        · have := h.D_pos hset (Or.inl h1); split <;> omega
        · unfold absAtomicSyncedVal at h2; simp at h2
        · have := h.D_pos hset (Or.inr (Or.inr (Or.inl h3))); split <;> omega
        · rw [absSyncedSum_upd_held ts hnd _ _ _ ht] at h4
          by_cases hsy : s.syncedToGlobal t = true
          · simp [hsy]; omega
          · simp [hsy] at h4 ⊢; exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr; have ⟨hao', _, _, _⟩ := h.freed_dead hfr; rw [hao] at hao'; cases hao'

  | atomicStoreBack t ht hact hnao hlp hheld =>
    have hw := h.epoch_window t ht; simp only [hact, ↓reduceIte] at hw
    have hEpLe : s.localEpoch t ≤ s.globalEpoch := by
      split at hw
      · rcases hw with h1 | h2 <;> omega
      · omega
    have hHeldSub :
        sumOver ts (if decide (s.heldClosed t ≥ 1) = true then upd s.heldClosed t (s.heldClosed t - 1) else s.heldClosed) +
        sumOver ts (if decide (s.heldClosed t ≥ 1) = true then s.heldNext else upd s.heldNext t (s.heldNext t - 1)) =
        sumOver ts s.heldClosed + sumOver ts s.heldNext - 1 := by
      split <;> rw [sumOver_upd ts _ hnd _ ht] <;> omega
    have hDEq : s.settling = true →
        absDVal ts { s with
          atomicOwns := true
          maxLoaderEpoch := s.localEpoch t
          heldClosed := if decide (s.heldClosed t ≥ 1) = true then upd s.heldClosed t (s.heldClosed t - 1) else s.heldClosed
          heldNext := if decide (s.heldClosed t ≥ 1) = true then s.heldNext else upd s.heldNext t (s.heldNext t - 1) } =
        absDVal ts s := by
      intro hset; simp only [hset, ↓reduceIte] at hw
      unfold absDVal absNextBankSum absAtomicSyncedVal; dsimp
      simp only [hnao, Bool.false_eq_true, false_and, ↓reduceIte, true_and]
      rcases hw with heq | hlag
      · have hsy := h.synced_of_eq t ht hact heq
        simp only [heq, ↓reduceIte]
        by_cases huc : s.heldClosed t ≥ 1
        · simp only [huc, decide_true, ↓reduceIte, absSyncedSum_upd_held ts hnd _ _ _ ht, hsy]; omega
        · simp only [huc, decide_false, Bool.false_eq_true, ↓reduceIte, sumOver_upd ts _ hnd _ ht]; omega
      · have hne : s.localEpoch t ≠ s.globalEpoch := by omega
        have hnsy : ¬(s.syncedToGlobal t = true) := fun hsy => by have := h.eq_of_synced hset t ht hsy hact; omega
        have huc : s.heldClosed t ≥ 1 := by simpa [hset, hne] using hheld
        have hdec : decide (s.heldClosed t ≥ 1) = true := decide_eq_true huc
        simp [hne, hdec, absSyncedSum_upd_held ts hnd _ _ _ ht, hnsy]
    refine ⟨h.epoch_nonneg, h.settling_pos, hEpLe, ?_, h.epoch_window, h.synced_of_eq,
            h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp; have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : u = t
      · subst hut
        by_cases huc : s.heldClosed u ≥ 1
        · simp [huc]; omega
        · simp only [huc, decide_false, Bool.false_eq_true, ↓reduceIte, upd_same]
          have : s.heldNext u ≥ 1 := by split at hheld <;> omega
          omega
      · split <;> simp [upd_ne _ _ _ _ hut] <;> omega
    · dsimp only; have := h.conservation; simp only [hnao, Bool.false_eq_true, ↓reduceIte] at this ⊢; omega
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      have huc : s.heldClosed t ≥ 1 := by simpa [hns] using hheld
      simp [huc]; exact ⟨hnz, hoz⟩
    · intro hset; rw [hDEq hset]; exact h.D_nonneg hset
    · intro hset hact'; dsimp only at hset hact' ⊢; rw [hDEq hset]
      rcases hact' with h1 | h2 | h3 | h4
      · by_cases huc : s.heldClosed t ≥ 1
        · simp [huc] at h1; exact h.D_pos hset (Or.inl h1)
        · simp [huc, sumOver_upd ts _ hnd _ ht] at h1; exact h.D_pos hset (Or.inl (by omega))
      · unfold absAtomicSyncedVal at h2
        have heq : s.localEpoch t = s.globalEpoch := by
          split at h2
          · rename_i hcond; exact hcond.2
          · omega
        have hsy := h.synced_of_eq t ht hact heq
        have hheld' : s.heldClosed t + s.heldNext t ≥ 1 := by
          simp [hset, heq] at hheld; exact hheld
        by_cases h1 : s.heldNext t ≥ 1
        · have := sumOver_ge_elem ts s.heldNext (fun u hu => (h.handles_nonneg u hu).2) ht
          exact h.D_pos hset (Or.inl (by omega))
        · have := absSyncedSum_ge_get ts s.syncedToGlobal s.heldClosed (fun u hu => (h.handles_nonneg u hu).1) ht hsy
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr (by omega))))
      · exact h.D_pos hset (Or.inr (Or.inr (Or.inl h3)))
      · by_cases huc : s.heldClosed t ≥ 1
        · simp [huc, absSyncedSum_upd_held ts hnd _ _ _ ht] at h4
          have : absSyncedSum ts s.syncedToGlobal s.heldClosed ≥ 1 := by split at h4 <;> omega
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr this)))
        · simp [huc] at h4; exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr
      have ⟨_, hcz, hnz, _⟩ := h.freed_dead hfr
      have hgeC := sumOver_ge_elem ts s.heldClosed (fun u hu => (h.handles_nonneg u hu).1) ht
      have hgeN := sumOver_ge_elem ts s.heldNext (fun u hu => (h.handles_nonneg u hu).2) ht
      split at hheld <;> omega

  | finishSettle hset hall =>
    have hEpPos := h.settling_pos hset
    have hSumBoth : sumOver ts s.bankEven + sumOver ts s.bankOdd =
        absClosedBankSum ts s + absNextBankSum ts s := by
      unfold absClosedBankSum absNextBankSum
      by_cases hev : s.globalEpoch % 2 = 0
      · have hne : (s.globalEpoch - 1) % 2 ≠ 0 := by omega
        simp [hev, hne]; omega
      · have hev' : (s.globalEpoch - 1) % 2 = 0 := by omega
        simp [hev, hev']
    have hNewRc : s.settledRc + absClosedBankSum ts s =
        (sumOver ts s.heldClosed - absSyncedSum ts s.syncedToGlobal s.heldClosed) +
        (if s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch then 1 else 0) +
        absDVal ts s := by
      have hcons := h.conservation
      unfold absDVal absAtomicSyncedVal
      by_cases hao : s.atomicOwns = true <;> by_cases hml : s.maxLoaderEpoch = s.globalEpoch <;> simp [hao, hml] at hcons ⊢ <;> omega
    refine ⟨h.epoch_nonneg, by simp, h.maxLoader_le, ?_, ?_, fun _ _ _ _ => rfl, by simp,
            h.loadPinned_valid, ?_, ?_, by simp, by simp, ?_⟩
    · intro t ht; dsimp; have ⟨hc, hn⟩ := h.handles_nonneg t ht; omega
    · intro t ht; dsimp
      have hw := h.epoch_window t ht; have ha := hall t ht
      simp only [hset, ↓reduceIte] at hw
      by_cases hact : s.active t = true
      · simp only [hact, ↓reduceIte] at hw ⊢
        rcases ha with hna | heq
        · rw [hact] at hna; cases hna
        · exact heq
      · simp only [hact, ↓reduceIte] at hw ⊢; exact hw
    · dsimp
      rw [sumOver_add, sumOver_zero ts (fun _ => 0) (fun _ _ => rfl), Int.add_zero]
      have hcons := h.conservation
      by_cases hce : (s.globalEpoch - 1) % 2 = 0
      · simp only [hce, not_true_eq_false, ↓reduceIte, sumOver_zero ts (fun _ => 0) (fun _ _ => rfl)]
        unfold absClosedBankSum; simp only [hce, ↓reduceIte]; omega
      · simp only [hce, not_false_eq_true, ↓reduceIte, sumOver_zero ts (fun _ => 0) (fun _ _ => rfl)]
        unfold absClosedBankSum; simp only [hce, ↓reduceIte]; omega
    · intro _; dsimp
      refine ⟨fun _ _ => rfl, ?_⟩
      unfold absOtherBankSum; dsimp
      by_cases hev : s.globalEpoch % 2 = 0
      · have hne : (s.globalEpoch - 1) % 2 ≠ 0 := by omega
        simp [hev, hne, sumOver_zero]
      · have hce : (s.globalEpoch - 1) % 2 = 0 := by omega
        simp [hev, hce, sumOver_zero]
    · intro hfr; dsimp at hfr ⊢
      rw [sumOver_add, sumOver_zero ts (fun _ => 0) (fun _ _ => rfl)]
      simp only [Bool.or_eq_true, decide_eq_true_eq] at hfr
      rcases hfr with hWas | ⟨_, hRcZ, _, _⟩
      · have ⟨hao, hhc, hhn, hlp⟩ := h.freed_dead hWas
        exact ⟨hao, by omega, rfl, hlp⟩
      · have hDnn := h.D_nonneg hset
        have hAtLagGe : (if s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch then (1 : Int) else 0) ≥ 0 := by
          split <;> omega
        have hLagZ : sumOver ts s.heldClosed - absSyncedSum ts s.syncedToGlobal s.heldClosed = 0 := by omega
        have hAtLagZ : ¬(s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch) := fun hc => by
          have : (if s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch then (1 : Int) else 0) = 1 := by simp [hc]
          omega
        have hDZ : absDVal ts s = 0 := by omega
        have hNoAct : ¬(sumOver ts s.heldNext ≥ 1 ∨
            absAtomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 ∨
            (∃ t ∈ ts, s.loadPinned t = s.globalEpoch) ∨
            absSyncedSum ts s.syncedToGlobal s.heldClosed ≥ 1) := fun hact => by
          have := h.D_pos hset hact; omega
        have hNextZ : sumOver ts s.heldNext = 0 := by omega
        have hSyncZ : absSyncedSum ts s.syncedToGlobal s.heldClosed = 0 := by omega
        have hClosedZ : sumOver ts s.heldClosed = 0 := by omega
        have hAoF : s.atomicOwns = false := by
          cases hao : s.atomicOwns
          · rfl
          · exfalso
            by_cases hml : s.maxLoaderEpoch = s.globalEpoch
            · exact hNoAct (Or.inr (Or.inl (by unfold absAtomicSyncedVal; simp [hao, hml])))
            · exact hAtLagZ ⟨hao, hml⟩
        have hLpNeg : ∀ t ∈ ts, s.loadPinned t < 0 := fun t ht => by
          by_cases hge : s.loadPinned t ≥ 0
          · exfalso
            have ⟨hact, hle⟩ := h.loadPinned_valid t ht hge
            have hEq : s.localEpoch t = s.globalEpoch := by
              rcases hall t ht with hna | heq
              · rw [hact] at hna; cases hna
              · exact heq
            exact hNoAct (Or.inr (Or.inr (Or.inl ⟨t, ht, by omega⟩)))
          · omega
        exact ⟨hAoF, by omega, rfl, hLpNeg⟩

/-! ### Concrete 3-Mode Bit-Packed `HotTls` Multi-Thread State Machine -/

def isActiveMode : LocalMode → Bool
  | .uninit => false
  | .quiescent => false
  | .mode0 _ _ => true
  | .mode1 _ _ => true
  | .mode2 _ => true

def modeEpoch : LocalMode → Int
  | .uninit => -1
  | .quiescent => -1
  | .mode0 ep _ => (ep : Int)
  | .mode1 ep _ => (ep : Int)
  | .mode2 ep => (ep : Int)

def modeCnt : LocalMode → Nat
  | .mode0 _ cnt => cnt
  | _ => 0

def modesLockstep : LocalMode → LocalMode → Prop
  | .uninit, .uninit => True
  | .quiescent, .quiescent => True
  | .mode0 e1 _, .mode0 e2 _ => e1 = e2
  | .mode1 e1 _, .mode1 e2 _ => e1 = e2
  | .mode2 e1, .mode2 e2 => e1 = e2
  | _, _ => False

structure ConcreteState where
  globalEpoch : Nat
  globalOverflow : Bool
  settling : Bool
  settledRc : Int
  zeroSince : Int
  freed : Bool
  atomicOwns : Bool
  maxLoaderEpoch : Int
  cloneMode : String → LocalMode
  dropMode : String → LocalMode
  lastPtr : String → UInt64
  l0Delta : String → Int
  sketchEven : String → Int
  sketchOdd : String → Int
  overflowEven : String → Int
  overflowOdd : String → Int
  syncedToGlobal : String → Bool
  heldClosed : String → Int
  heldNext : String → Int
  loadPinned : String → Int

def ConcreteState.globalWord (c : ConcreteState) : UInt64 :=
  encodeGlobalWord c.globalEpoch c.globalOverflow

def ConcreteState.cloneWord (c : ConcreteState) (t : String) : UInt64 :=
  encodeLocalWord (c.cloneMode t)

def ConcreteState.dropWord (c : ConcreteState) (t : String) : UInt64 :=
  encodeLocalWord (c.dropMode t)

/-- Net delta buffered in thread `t`'s 1-entry pointer-keyed front cache (`last_ptr`, `clone_word`, `drop_word`). -/
def frontDelta (c : ConcreteState) (t : String) : Int :=
  if c.lastPtr t = TRACKED_PTR then
    (modeCnt (c.cloneMode t) : Int) - (modeCnt (c.dropMode t) : Int)
  else 0

/-- Per-thread structural invariant matching `HotTls` / `FastLocalCold` in `epoch.rs`. -/
structure ConcreteInv (ts : List String) (c : ConcreteState) : Prop where
  globalEpoch_bound : c.globalEpoch < MAX_EPOCH
  modes_valid : ∀ t ∈ ts, (c.cloneMode t).valid ∧ (c.dropMode t).valid
  modes_lockstep : ∀ t ∈ ts, modesLockstep (c.cloneMode t) (c.dropMode t)
  non_mode0_flushed : ∀ t ∈ ts,
    (∀ ep cnt, c.cloneMode t ≠ .mode0 ep cnt) → c.lastPtr t = 0 ∧ c.l0Delta t = 0
  empty_ptr_zero_cnt : ∀ t ∈ ts,
    c.lastPtr t = 0 → modeCnt (c.cloneMode t) = 0 ∧ modeCnt (c.dropMode t) = 0
  outside_zero : ∀ u, u ∉ ts → c.lastPtr u = 0 ∧ c.l0Delta u = 0

/-- **Refinement Mapping `refine : ConcreteState → AbstractState`**:
    Folds every thread's 1-entry `HotTls` front cache (`frontDelta`) + 64-entry L0 filter (`l0Delta`)
    + Mode 1 SIMD sketch bank (`sketchEven`/`sketchOdd`) + Mode 2 overflow map (`overflowEven`/`overflowOdd`)
    into the abstract double-buffered bank parity matching the thread's active epoch. -/
def refine (c : ConcreteState) : AbstractState where
  globalEpoch := (c.globalEpoch : Int)
  settling := c.settling
  settledRc := c.settledRc
  zeroSince := c.zeroSince
  freed := c.freed
  atomicOwns := c.atomicOwns
  maxLoaderEpoch := c.maxLoaderEpoch
  active := fun t => isActiveMode (c.cloneMode t)
  localEpoch := fun t => modeEpoch (c.cloneMode t)
  syncedToGlobal := c.syncedToGlobal
  heldClosed := c.heldClosed
  heldNext := c.heldNext
  loadPinned := c.loadPinned
  bankEven := fun t =>
    c.sketchEven t + c.overflowEven t +
    (if isActiveMode (c.cloneMode t) = true ∧ modeEpoch (c.cloneMode t) % 2 = 0
     then frontDelta c t + c.l0Delta t else 0)
  bankOdd := fun t =>
    c.sketchOdd t + c.overflowOdd t +
    (if isActiveMode (c.cloneMode t) = true ∧ modeEpoch (c.cloneMode t) % 2 ≠ 0
     then frontDelta c t + c.l0Delta t else 0)

def ConcreteInit (c : ConcreteState) : Prop :=
  c = {
    globalEpoch := 0
    globalOverflow := false
    settling := false
    settledRc := 1
    zeroSince := -1
    freed := false
    atomicOwns := true
    maxLoaderEpoch := 0
    cloneMode := fun _ => .mode0 0 0
    dropMode := fun _ => .mode0 0 0
    lastPtr := fun _ => 0
    l0Delta := fun _ => 0
    sketchEven := fun _ => 0
    sketchOdd := fun _ => 0
    overflowEven := fun _ => 0
    overflowOdd := fun _ => 0
    syncedToGlobal := fun _ => true
    heldClosed := fun _ => 0
    heldNext := fun _ => 0
    loadPinned := fun _ => -1
  }

/-- Concrete transitions mirroring `epoch.rs` (including the exact `UInt64` bit-checks from Part A!). -/
inductive ConcreteStep (ts : List String) : ConcreteState → ConcreteState → Prop where
  /-- Mode 0 fast-path `SpectralArc::clone()` hit using the exact 9-instruction `UInt64` bit-check! -/
  | fastCloneHit {c : ConcreteState} (src dst : String) (hsrc : src ∈ ts) (hdst : dst ∈ ts)
      (hbit : (((c.cloneWord src + 1) ^^^ c.globalWord) >>> 20) ||| (c.lastPtr src ^^^ TRACKED_PTR) = 0)
      (hlp : c.loadPinned src = -1)
      (hheld : if c.settling = true then c.heldClosed src + c.heldNext src ≥ 1 else c.heldClosed src ≥ 1) :
      ConcreteStep ts c (
        let cnt := modeCnt (c.cloneMode src)
        { c with
          cloneMode := upd c.cloneMode src (.mode0 c.globalEpoch (cnt + 1))
          heldClosed := if c.settling = true then c.heldClosed else upd c.heldClosed dst (c.heldClosed dst + 1)
          heldNext := if c.settling = true then upd c.heldNext dst (c.heldNext dst + 1) else c.heldNext })

  /-- Mode 0 fast-path `SpectralArc::drop()` hit on a closed-epoch handle (`UInt64` bit-check!). -/
  | fastDropClosedHit {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hbit : (((c.dropWord t + 1) ^^^ c.globalWord) >>> 20) ||| (c.lastPtr t ^^^ TRACKED_PTR) = 0)
      (hlp : c.loadPinned t = -1) (hhc : c.heldClosed t ≥ 1) :
      ConcreteStep ts c (
        let cnt := modeCnt (c.dropMode t)
        { c with
          dropMode := upd c.dropMode t (.mode0 c.globalEpoch (cnt + 1))
          heldClosed := upd c.heldClosed t (c.heldClosed t - 1) })

  /-- Mode 0 fast-path `SpectralArc::drop()` hit on a next-epoch handle (`UInt64` bit-check!). -/
  | fastDropNextHit {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hbit : (((c.dropWord t + 1) ^^^ c.globalWord) >>> 20) ||| (c.lastPtr t ^^^ TRACKED_PTR) = 0)
      (hset : c.settling = true) (hlp : c.loadPinned t = -1) (hhn : c.heldNext t ≥ 1) :
      ConcreteStep ts c (
        let cnt := modeCnt (c.dropMode t)
        { c with
          dropMode := upd c.dropMode t (.mode0 c.globalEpoch (cnt + 1))
          heldNext := upd c.heldNext t (c.heldNext t - 1) })

  /-- Mode 0 front-cache flush to L0 (`take_last_delta` + `l0_insert` on miss or 20-bit saturation). -/
  | flushFrontToL0 {c : ConcreteState} (t : String) (ht : t ∈ ts) (ep cc dc : Nat)
      (hcm : c.cloneMode t = .mode0 ep cc) (hdm : c.dropMode t = .mode0 ep dc) :
      ConcreteStep ts c { c with
        cloneMode := upd c.cloneMode t (.mode0 ep 0)
        dropMode := upd c.dropMode t (.mode0 ep 0)
        lastPtr := upd c.lastPtr t 0
        l0Delta := upd c.l0Delta t (c.l0Delta t + frontDelta c t) }

  /-- Mode 0 installs `TRACKED_PTR` into an empty front cache (`lastPtr = 0`, zero counters). -/
  | installFrontTracked {c : ConcreteState} (t : String) (ht : t ∈ ts) (ep : Nat)
      (hcm : c.cloneMode t = .mode0 ep 0) (hdm : c.dropMode t = .mode0 ep 0) (hz : c.lastPtr t = 0) :
      ConcreteStep ts c { c with lastPtr := upd c.lastPtr t TRACKED_PTR }

  /-- Mode 0 L0 eviction into active parity SIMD sketch bank (`insert_delta_sketch`). -/
  | evictL0ToSketch {c : ConcreteState} (t : String) (ht : t ∈ ts) (ep cc : Nat)
      (hcm : c.cloneMode t = .mode0 ep cc) :
      ConcreteStep ts c { c with
        l0Delta := upd c.l0Delta t 0
        sketchEven := if (ep : Int) % 2 = 0 then upd c.sketchEven t (c.sketchEven t + c.l0Delta t) else c.sketchEven
        sketchOdd := if (ep : Int) % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t + c.l0Delta t) else c.sketchOdd }

  /-- Mode 0 → Mode 1 promotion (`miss_streak >= promo_thresh`): flushes front + L0 to sketch,
      sets `STREAM_L1_BIT` and initial adaptive stride base `baseCnt < MAX_M1_CNT`. -/
  | promoteMode0ToMode1 {c : ConcreteState} (t : String) (ht : t ∈ ts) (ep cc baseCnt : Nat)
      (hcm : c.cloneMode t = .mode0 ep cc) (hbc : baseCnt < MAX_M1_CNT) :
      ConcreteStep ts c (
        let tot := frontDelta c t + c.l0Delta t
        { c with
          cloneMode := upd c.cloneMode t (.mode1 ep baseCnt)
          dropMode := upd c.dropMode t (.mode1 ep baseCnt)
          lastPtr := upd c.lastPtr t 0
          l0Delta := upd c.l0Delta t 0
          sketchEven := if (ep : Int) % 2 = 0 then upd c.sketchEven t (c.sketchEven t + tot) else c.sketchEven
          sketchOdd := if (ep : Int) % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t + tot) else c.sketchOdd })

  /-- Mode 1 inline SIMD `clone()` guarded by `(((cloneWord + 1) ^^^ g) ^^^ STREAM_L1_BIT) >>> 8 = 0`,
      incrementing the packed 8-bit Mode-1 clone counter in `cloneWord`. -/
  | mode1Clone {c : ConcreteState} (src dst : String) (hsrc : src ∈ ts) (hdst : dst ∈ ts) (mc : Nat)
      (hbit : (((c.cloneWord src + 1) ^^^ c.globalWord) ^^^ STREAM_L1_BIT) >>> 8 = 0)
      (hcm : c.cloneMode src = .mode1 c.globalEpoch mc)
      (hlp : c.loadPinned src = -1)
      (hheld : if c.settling = true then c.heldClosed src + c.heldNext src ≥ 1 else c.heldClosed src ≥ 1) :
      ConcreteStep ts c { c with
        cloneMode := upd c.cloneMode src (.mode1 c.globalEpoch (mc + 1))
        sketchEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.sketchEven src (c.sketchEven src + 1) else c.sketchEven
        sketchOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.sketchOdd src (c.sketchOdd src + 1) else c.sketchOdd
        heldClosed := if c.settling = true then c.heldClosed else upd c.heldClosed dst (c.heldClosed dst + 1)
        heldNext := if c.settling = true then upd c.heldNext dst (c.heldNext dst + 1) else c.heldNext }

  /-- Mode 1 inline SIMD `drop()` on closed-epoch handle, guarded on `dropWord`. -/
  | mode1DropClosed {c : ConcreteState} (t : String) (ht : t ∈ ts) (md : Nat)
      (hbit : (((c.dropWord t + 1) ^^^ c.globalWord) ^^^ STREAM_L1_BIT) >>> 8 = 0)
      (hdm : c.dropMode t = .mode1 c.globalEpoch md)
      (hlp : c.loadPinned t = -1) (hhc : c.heldClosed t ≥ 1) :
      ConcreteStep ts c { c with
        dropMode := upd c.dropMode t (.mode1 c.globalEpoch (md + 1))
        sketchEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.sketchEven t (c.sketchEven t - 1) else c.sketchEven
        sketchOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t - 1) else c.sketchOdd
        heldClosed := upd c.heldClosed t (c.heldClosed t - 1) }

  /-- Mode 1 inline SIMD `drop()` on next-epoch handle, guarded on `dropWord`. -/
  | mode1DropNext {c : ConcreteState} (t : String) (ht : t ∈ ts) (md : Nat)
      (hbit : (((c.dropWord t + 1) ^^^ c.globalWord) ^^^ STREAM_L1_BIT) >>> 8 = 0)
      (hdm : c.dropMode t = .mode1 c.globalEpoch md)
      (hset : c.settling = true) (hlp : c.loadPinned t = -1) (hhn : c.heldNext t ≥ 1) :
      ConcreteStep ts c { c with
        dropMode := upd c.dropMode t (.mode1 c.globalEpoch (md + 1))
        sketchEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.sketchEven t (c.sketchEven t - 1) else c.sketchEven
        sketchOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t - 1) else c.sketchOdd
        heldNext := upd c.heldNext t (c.heldNext t - 1) }

  /-- Mode 1 stride flush (`report_mode1_stride_with_cold`): resets both split Mode-1 counters
      to the next adaptive base `newBase < MAX_M1_CNT` (refines to a stuttering step). -/
  | mode1StrideReset {c : ConcreteState} (t : String) (ht : t ∈ ts) (newBase : Nat)
      (hbit : ((c.cloneWord t ^^^ (c.globalWord ||| STREAM_L1_BIT)) >>> 8) = 0)
      (hnb : newBase < MAX_M1_CNT) :
      ConcreteStep ts c { c with
        cloneMode := upd c.cloneMode t (.mode1 c.globalEpoch newBase)
        dropMode := upd c.dropMode t (.mode1 c.globalEpoch newBase) }

  /-- Bit-63 Global Overflow Guard (`report_net_balance` / `sync_epoch_or_mode` same-epoch Mode 2 switch). -/
  | enterMode2SameEpoch {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hact : isActiveMode (c.cloneMode t) = true)
      (heq : modeEpoch (c.cloneMode t) = (c.globalEpoch : Int)) :
      ConcreteStep ts c (
        let tot := frontDelta c t + c.l0Delta t
        { c with
          globalOverflow := true
          cloneMode := upd c.cloneMode t (.mode2 c.globalEpoch)
          dropMode := upd c.dropMode t (.mode2 c.globalEpoch)
          lastPtr := upd c.lastPtr t 0
          l0Delta := upd c.l0Delta t 0
          overflowEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.overflowEven t (c.overflowEven t + tot) else c.overflowEven
          overflowOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.overflowOdd t (c.overflowOdd t + tot) else c.overflowOdd })

  /-- Mode 2 exact overflow-map `clone()` guarded by `(g ||| OVERFLOW_LOCAL_BIT) = cloneWord`. -/
  | mode2Clone {c : ConcreteState} (src dst : String) (hsrc : src ∈ ts) (hdst : dst ∈ ts)
      (hbit : c.globalWord ||| OVERFLOW_LOCAL_BIT = c.cloneWord src)
      (hlp : c.loadPinned src = -1)
      (hheld : if c.settling = true then c.heldClosed src + c.heldNext src ≥ 1 else c.heldClosed src ≥ 1) :
      ConcreteStep ts c { c with
        overflowEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.overflowEven src (c.overflowEven src + 1) else c.overflowEven
        overflowOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.overflowOdd src (c.overflowOdd src + 1) else c.overflowOdd
        heldClosed := if c.settling = true then c.heldClosed else upd c.heldClosed dst (c.heldClosed dst + 1)
        heldNext := if c.settling = true then upd c.heldNext dst (c.heldNext dst + 1) else c.heldNext }

  /-- Mode 2 exact overflow-map `drop()` on closed-epoch handle. -/
  | mode2DropClosed {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hbit : c.globalWord ||| OVERFLOW_LOCAL_BIT = c.cloneWord t)
      (hlp : c.loadPinned t = -1) (hhc : c.heldClosed t ≥ 1) :
      ConcreteStep ts c { c with
        overflowEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.overflowEven t (c.overflowEven t - 1) else c.overflowEven
        overflowOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.overflowOdd t (c.overflowOdd t - 1) else c.overflowOdd
        heldClosed := upd c.heldClosed t (c.heldClosed t - 1) }

  /-- Mode 2 exact overflow-map `drop()` on next-epoch handle. -/
  | mode2DropNext {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hbit : c.globalWord ||| OVERFLOW_LOCAL_BIT = c.cloneWord t)
      (hset : c.settling = true) (hlp : c.loadPinned t = -1) (hhn : c.heldNext t ≥ 1) :
      ConcreteStep ts c { c with
        overflowEven := if (c.globalEpoch : Int) % 2 = 0 then upd c.overflowEven t (c.overflowEven t - 1) else c.overflowEven
        overflowOdd := if (c.globalEpoch : Int) % 2 ≠ 0 then upd c.overflowOdd t (c.overflowOdd t - 1) else c.overflowOdd
        heldNext := upd c.heldNext t (c.heldNext t - 1) }

  /-- Cold epoch sync (`sync_epoch_or_mode`): flushes front + L0 to OLD bank, clears `lastPtr`,
      adopts `globalEpoch` in Mode 0 (`!globalOverflow`) or Mode 2 (`globalOverflow`). -/
  | syncNewEpoch {c : ConcreteState} (t : String) (ht : t ∈ ts) (hlp : c.loadPinned t = -1) :
      ConcreteStep ts c (
        let wasAct := isActiveMode (c.cloneMode t)
        let oldEp := modeEpoch (c.cloneMode t)
        let tot := frontDelta c t + c.l0Delta t
        let newMode := if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0
        { c with
          cloneMode := upd c.cloneMode t newMode
          dropMode := upd c.dropMode t newMode
          lastPtr := upd c.lastPtr t 0
          l0Delta := upd c.l0Delta t 0
          sketchEven := if wasAct = true ∧ oldEp % 2 = 0 then upd c.sketchEven t (c.sketchEven t + tot) else c.sketchEven
          sketchOdd := if wasAct = true ∧ oldEp % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t + tot) else c.sketchOdd
          syncedToGlobal := upd c.syncedToGlobal t true })

  /-- `quiescent()`: flushes front + L0 into active bank, clears `lastPtr`, writes `SENTINEL_QUIESCENT`. -/
  | goQuiescent {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hact : isActiveMode (c.cloneMode t) = true) (hlp : c.loadPinned t = -1) :
      ConcreteStep ts c (
        let oldEp := modeEpoch (c.cloneMode t)
        let tot := frontDelta c t + c.l0Delta t
        { c with
          cloneMode := upd c.cloneMode t .quiescent
          dropMode := upd c.dropMode t .quiescent
          lastPtr := upd c.lastPtr t 0
          l0Delta := upd c.l0Delta t 0
          sketchEven := if oldEp % 2 = 0 then upd c.sketchEven t (c.sketchEven t + tot) else c.sketchEven
          sketchOdd := if oldEp % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t + tot) else c.sketchOdd })

  /-- `AtomicSpectralArc::load_owned()` begin (epoch pinned BEFORE `ptr.load(SeqCst)`). -/
  | atomicLoadBegin {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hact : isActiveMode (c.cloneMode t) = true) (hao : c.atomicOwns = true) (hlp : c.loadPinned t = -1) :
      ConcreteStep ts c (
        let ep := modeEpoch (c.cloneMode t)
        { c with
          loadPinned := upd c.loadPinned t ep
          maxLoaderEpoch := if ep > c.maxLoaderEpoch then ep else c.maxLoaderEpoch })

  /-- `AtomicSpectralArc::load_owned()` commit (records `+1` into pinned bank without re-syncing). -/
  | atomicLoadCommit {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hact : isActiveMode (c.cloneMode t) = true) (hep : c.loadPinned t ≥ 0) :
      ConcreteStep ts c (
        let ep := c.loadPinned t
        let inNext := decide (c.settling = true ∧ ep = (c.globalEpoch : Int))
        { c with
          sketchEven := if ep % 2 = 0 then upd c.sketchEven t (c.sketchEven t + 1) else c.sketchEven
          sketchOdd := if ep % 2 ≠ 0 then upd c.sketchOdd t (c.sketchOdd t + 1) else c.sketchOdd
          heldClosed := if inNext = true then c.heldClosed else upd c.heldClosed t (c.heldClosed t + 1)
          heldNext := if inNext = true then upd c.heldNext t (c.heldNext t + 1) else c.heldNext
          loadPinned := upd c.loadPinned t (-1) })

  /-- `AtomicSpectralArc::swap()` out (executes `swap(SeqCst)` + `sync_epoch_seqcst()`). -/
  | atomicSwapOut {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hao : c.atomicOwns = true) (hlp : c.loadPinned t = -1) :
      ConcreteStep ts c (
        let mustSyncNext := decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int))
        let wasAct := isActiveMode (c.cloneMode t)
        let oldEp := modeEpoch (c.cloneMode t)
        let tot := frontDelta c t + c.l0Delta t
        let newMode := if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0
        { c with
          atomicOwns := false
          cloneMode := if mustSyncNext = true then upd c.cloneMode t newMode else c.cloneMode
          dropMode := if mustSyncNext = true then upd c.dropMode t newMode else c.dropMode
          lastPtr := if mustSyncNext = true then upd c.lastPtr t 0 else c.lastPtr
          l0Delta := if mustSyncNext = true then upd c.l0Delta t 0 else c.l0Delta
          sketchEven := if mustSyncNext = true ∧ wasAct = true ∧ oldEp % 2 = 0
                        then upd c.sketchEven t (c.sketchEven t + tot) else c.sketchEven
          sketchOdd := if mustSyncNext = true ∧ wasAct = true ∧ oldEp % 2 ≠ 0
                       then upd c.sketchOdd t (c.sketchOdd t + tot) else c.sketchOdd
          syncedToGlobal := if mustSyncNext = true then upd c.syncedToGlobal t true else c.syncedToGlobal
          heldClosed := if mustSyncNext = true then c.heldClosed else upd c.heldClosed t (c.heldClosed t + 1)
          heldNext := if mustSyncNext = true then upd c.heldNext t (c.heldNext t + 1) else c.heldNext })

  /-- `AtomicSpectralArc::swap()` / `new()` storing an owned handle back into the atomic container. -/
  | atomicStoreBack {c : ConcreteState} (t : String) (ht : t ∈ ts)
      (hact : isActiveMode (c.cloneMode t) = true) (hnao : c.atomicOwns = false) (hlp : c.loadPinned t = -1)
      (hheld : if c.settling = true ∧ modeEpoch (c.cloneMode t) = (c.globalEpoch : Int)
               then c.heldClosed t + c.heldNext t ≥ 1
               else c.heldClosed t ≥ 1) :
      ConcreteStep ts c (
        let useClosed := decide (c.heldClosed t ≥ 1)
        { c with
          atomicOwns := true
          maxLoaderEpoch := modeEpoch (c.cloneMode t)
          heldClosed := if useClosed = true then upd c.heldClosed t (c.heldClosed t - 1) else c.heldClosed
          heldNext := if useClosed = true then c.heldNext else upd c.heldNext t (c.heldNext t - 1) })

  /-- Settler begins closing epoch `globalEpoch`, advancing `GLOBAL_EPOCH_WORD` and clearing bit 63. -/
  | beginSettle {c : ConcreteState} (hns : c.settling = false) (hbound : c.globalEpoch + 1 < MAX_EPOCH) :
      ConcreteStep ts c { c with
        globalEpoch := c.globalEpoch + 1
        globalOverflow := false
        settling := true
        syncedToGlobal := fun _ => false }

  /-- Settler finishes closing `closed = globalEpoch - 1`, draining ONLY `sketch + overflow` of the
      closed bank parity (proving it NEVER misses buffered `HotTls` front-cache or L0 entries!). -/
  | finishSettle {c : ConcreteState} (hset : c.settling = true)
      (hall : ∀ t ∈ ts, isActiveMode (c.cloneMode t) = false ∨ modeEpoch (c.cloneMode t) = (c.globalEpoch : Int)) :
      ConcreteStep ts c (
        let closed : Int := (c.globalEpoch : Int) - 1
        let closedDelta :=
          if closed % 2 = 0
          then sumOver ts (fun t => c.sketchEven t + c.overflowEven t)
          else sumOver ts (fun t => c.sketchOdd t + c.overflowOdd t)
        let newRc := c.settledRc + closedDelta
        let newZero :=
          if newRc > 0 then -1
          else if newRc = 0 ∧ c.zeroSince = -1 then closed
          else c.zeroSince
        let doFree := decide (c.freed = false ∧ newRc = 0 ∧ newZero ≠ -1 ∧ closed ≥ newZero + 1)
        { c with
          settledRc := newRc
          zeroSince := newZero
          freed := c.freed || doFree
          settling := false
          sketchEven := if closed % 2 = 0 then (fun _ => 0) else c.sketchEven
          overflowEven := if closed % 2 = 0 then (fun _ => 0) else c.overflowEven
          sketchOdd := if closed % 2 ≠ 0 then (fun _ => 0) else c.sketchOdd
          overflowOdd := if closed % 2 ≠ 0 then (fun _ => 0) else c.overflowOdd
          heldClosed := fun t => c.heldClosed t + c.heldNext t
          heldNext := fun _ => 0
          syncedToGlobal := fun _ => true })

/-! ### Forward-Simulation Refinement Theorems -/

private theorem lockstep_same_active {m1 m2 : LocalMode} (h : modesLockstep m1 m2) :
    isActiveMode m1 = isActiveMode m2 := by
  cases m1 <;> cases m2 <;> simp [modesLockstep, isActiveMode] at h ⊢

private theorem lockstep_same_epoch {m1 m2 : LocalMode} (h : modesLockstep m1 m2) :
    modeEpoch m1 = modeEpoch m2 := by
  cases m1 <;> cases m2 <;> simp [modesLockstep, modeEpoch] at h ⊢ <;> omega

/-- Helper: functional equality on `AbstractState` when all fields match. -/
private theorem abs_eq_of_fields {a b : AbstractState}
    (h1 : a.globalEpoch = b.globalEpoch) (h2 : a.settling = b.settling)
    (h3 : a.settledRc = b.settledRc) (h4 : a.zeroSince = b.zeroSince)
    (h5 : a.freed = b.freed) (h6 : a.atomicOwns = b.atomicOwns)
    (h7 : a.maxLoaderEpoch = b.maxLoaderEpoch) (h8 : a.active = b.active)
    (h9 : a.localEpoch = b.localEpoch) (h10 : a.syncedToGlobal = b.syncedToGlobal)
    (h11 : a.heldClosed = b.heldClosed) (h12 : a.heldNext = b.heldNext)
    (h13 : a.loadPinned = b.loadPinned) (h14 : a.bankEven = b.bankEven)
    (h15 : a.bankOdd = b.bankOdd) : a = b := by
  cases a; cases b; simp_all

private theorem abs_step_eq {ts : List String} {s t1 t2 : AbstractState}
    (h : AbstractStep ts s t1) (heq : t2 = t1) : AbstractStep ts s t2 :=
  heq.symm ▸ h

/-- Theorem B1 (Init Refinement): Every concrete initial state satisfies `ConcreteInv` and refines `AbstractInit`. -/
theorem concrete_init_refines {ts : List String} {c : ConcreteState} (hi : ConcreteInit c) :
    ConcreteInv ts c ∧ AbstractInit (refine c) := by
  rw [hi]
  constructor
  · refine ⟨by dsimp; unfold MAX_EPOCH; omega,
            fun _ _ => ⟨⟨by unfold MAX_EPOCH; omega, by unfold MAX_CNT; omega⟩,
                        ⟨by unfold MAX_EPOCH; omega, by unfold MAX_CNT; omega⟩⟩,
            fun _ _ => rfl,
            fun _ _ hne => absurd rfl (hne 0 0),
            fun _ _ _ => ⟨rfl, rfl⟩,
            fun _ _ => ⟨rfl, rfl⟩⟩
  · unfold AbstractInit refine
    apply abs_eq_of_fields <;> try rfl
    all_goals (funext _; simp [isActiveMode, modeEpoch, frontDelta, modeCnt])

/-- Theorem B2 (Step Forward-Simulation Refinement):
    Every concrete 3-mode `HotTls` step preserves `ConcreteInv` and simulates either an exact
    `AbstractStep` of `spectral_epoch` OR an invisible stutter step `refine c' = refine c`! -/
theorem concrete_step_refines {ts : List String} {c c' : ConcreteState}
    (hc : ConcreteInv ts c) (hstep : ConcreteStep ts c c') :
    ConcreteInv ts c' ∧ (AbstractStep ts (refine c) (refine c') ∨ refine c' = refine c) := by
  cases hstep with
  | fastCloneHit src dst hsrc hdst hbit hlp hheld =>
    have ⟨hcmV, hdmV⟩ := hc.modes_valid src hsrc
    have ⟨cnt, hcmEq, hovF, hcntLt, hptrEq⟩ :=
      (fast_path_bit_check_iff hcmV hc.globalEpoch_bound).mp hbit
    have hls := hc.modes_lockstep src hsrc
    rw [hcmEq] at hls
    have hdmMode : ∃ dc, c.dropMode src = .mode0 c.globalEpoch dc := by
      cases hd : c.dropMode src <;> simp [hd, modesLockstep] at hls
      exact ⟨_, by subst hls; rfl⟩
    rcases hdmMode with ⟨dc, hdmEq⟩
    have hcm'V : (LocalMode.mode0 c.globalEpoch (cnt + 1)).valid :=
      ⟨hc.globalEpoch_bound, by unfold MAX_CNT at *; omega⟩
    have hcntEq : modeCnt (c.cloneMode src) = cnt := by simp [hcmEq, modeCnt]
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hus : u = src
        · subst hus; simp only [upd_same, hcntEq]; exact ⟨hcm'V, hdmV⟩
        · rw [upd_ne _ _ _ _ hus]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hus : u = src
        · subst hus; simp only [upd_same, hdmEq, modesLockstep]
        · rw [upd_ne _ _ _ _ hus]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hus : u = src
        · subst hus; simp only [upd_same] at hne; exact absurd rfl (hne c.globalEpoch (modeCnt (c.cloneMode u) + 1))
        · rw [upd_ne _ _ _ _ hus] at hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hus : u = src
        · subst hus; rw [hptrEq] at hz; exact absurd hz (by decide)
        · rw [upd_ne _ _ _ _ hus]; exact hc.empty_ptr_zero_cnt u hu hz
    · left
      have hactA : (refine c).active src = true := by simp [refine, hcmEq, isActiveMode]
      have hepA : (refine c).localEpoch src = (refine c).globalEpoch := by simp [refine, hcmEq, modeEpoch]
      have hheldA : if (refine c).settling = true ∧ (refine c).localEpoch src = (refine c).globalEpoch
          then (refine c).heldClosed src + (refine c).heldNext src ≥ 1
          else (refine c).heldClosed src ≥ 1 := by
        simpa [refine, hcmEq, modeEpoch] using hheld
      have hstepA := AbstractStep.cloneAndSend (ts := ts) src dst hsrc hdst hactA hlp hheldA
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp only [refine]
        by_cases hus : u = src
        · subst hus; simp [hcmEq, isActiveMode]
        · simp [upd_ne _ _ _ _ hus]
      · funext u; dsimp only [refine]
        by_cases hus : u = src
        · subst hus; simp [hcmEq, modeEpoch]
        · simp [upd_ne _ _ _ _ hus]
      · dsimp only [refine]; simp only [hcmEq, modeEpoch, and_true]; by_cases hs : c.settling = true <;> simp [hs]
      · dsimp only [refine]; simp only [hcmEq, modeEpoch, and_true]; by_cases hs : c.settling = true <;> simp [hs]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch src % 2 = 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hus : u = src
          · subst hus
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hcntEq, modeCnt, hev, and_self, ↓reduceIte]
            omega
          · simp only [upd_ne _ _ _ _ hus]
        · have hevA : ¬((refine c).localEpoch src % 2 = 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hus : u = src
          · subst hus
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hcntEq, modeCnt, hev, and_false, ↓reduceIte]
          · simp only [upd_ne _ _ _ _ hus]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : ¬((refine c).localEpoch src % 2 ≠ 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hus : u = src
          · subst hus
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hcntEq, modeCnt, ne_eq, hev, not_true_eq_false, and_false, ↓reduceIte]
          · simp only [upd_ne _ _ _ _ hus]
        · have hevA : (refine c).localEpoch src % 2 ≠ 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hus : u = src
          · subst hus
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hcntEq, modeCnt, ne_eq, hev, not_false_eq_true, and_self, ↓reduceIte]
            omega
          · simp only [upd_ne _ _ _ _ hus]

  | fastDropClosedHit t ht hbit hlp hhc =>
    have ⟨hcmV, hdmV⟩ := hc.modes_valid t ht
    have ⟨dc, hdmEq, hovF, hdcLt, hptrEq⟩ :=
      (fast_path_bit_check_iff hdmV hc.globalEpoch_bound).mp hbit
    have hls := hc.modes_lockstep t ht
    rw [hdmEq] at hls
    have hcmMode : ∃ cc, c.cloneMode t = .mode0 c.globalEpoch cc := by
      cases hcm : c.cloneMode t <;> simp [hcm, modesLockstep] at hls
      exact ⟨_, by subst hls; rfl⟩
    rcases hcmMode with ⟨cc, hcmEq⟩
    have hdm'V : (LocalMode.mode0 c.globalEpoch (dc + 1)).valid :=
      ⟨hc.globalEpoch_bound, by unfold MAX_CNT at *; omega⟩
    have hdcEq : modeCnt (c.dropMode t) = dc := by simp [hdmEq, modeCnt]
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp only [upd_same, hdcEq]; exact ⟨hcmV, hdm'V⟩
        · rw [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp only [upd_same, hcmEq, modesLockstep]
        · rw [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; rw [hptrEq] at hz; exact absurd hz (by decide)
        · rw [upd_ne _ _ _ _ hut]; exact hc.empty_ptr_zero_cnt u hu hz
    · left
      have hactA : (refine c).active t = true := by simp [refine, hcmEq, isActiveMode]
      have hstepA := AbstractStep.dropClosed (ts := ts) t ht hactA hlp hhc
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch t % 2 = 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, hev, and_self, ↓reduceIte]
            omega
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : ¬((refine c).localEpoch t % 2 = 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, hev, and_false, ↓reduceIte]
          · simp only [upd_ne _ _ _ _ hut]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : ¬((refine c).localEpoch t % 2 ≠ 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, ne_eq, hev, not_true_eq_false, and_false, ↓reduceIte]
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : (refine c).localEpoch t % 2 ≠ 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, ne_eq, hev, not_false_eq_true, and_self, ↓reduceIte]
            omega
          · simp only [upd_ne _ _ _ _ hut]

  | fastDropNextHit t ht hbit hset hlp hhn =>
    have ⟨hcmV, hdmV⟩ := hc.modes_valid t ht
    have ⟨dc, hdmEq, hovF, hdcLt, hptrEq⟩ :=
      (fast_path_bit_check_iff hdmV hc.globalEpoch_bound).mp hbit
    have hls := hc.modes_lockstep t ht
    rw [hdmEq] at hls
    have hcmMode : ∃ cc, c.cloneMode t = .mode0 c.globalEpoch cc := by
      cases hcm : c.cloneMode t <;> simp [hcm, modesLockstep] at hls
      exact ⟨_, by subst hls; rfl⟩
    rcases hcmMode with ⟨cc, hcmEq⟩
    have hdm'V : (LocalMode.mode0 c.globalEpoch (dc + 1)).valid :=
      ⟨hc.globalEpoch_bound, by unfold MAX_CNT at *; omega⟩
    have hdcEq : modeCnt (c.dropMode t) = dc := by simp [hdmEq, modeCnt]
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp only [upd_same, hdcEq]; exact ⟨hcmV, hdm'V⟩
        · rw [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp only [upd_same, hcmEq, modesLockstep]
        · rw [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; rw [hptrEq] at hz; exact absurd hz (by decide)
        · rw [upd_ne _ _ _ _ hut]; exact hc.empty_ptr_zero_cnt u hu hz
    · left
      have hactA : (refine c).active t = true := by simp [refine, hcmEq, isActiveMode]
      have hepA : (refine c).localEpoch t = (refine c).globalEpoch := by simp [refine, hcmEq, modeEpoch]
      have hstepA := AbstractStep.dropNext (ts := ts) t ht hactA hset hepA hlp hhn
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch t % 2 = 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, hev, and_self, ↓reduceIte]
            omega
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : ¬((refine c).localEpoch t % 2 = 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, hev, and_false, ↓reduceIte]
          · simp only [upd_ne _ _ _ _ hut]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : ¬((refine c).localEpoch t % 2 ≠ 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, ne_eq, hev, not_true_eq_false, and_false, ↓reduceIte]
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : (refine c).localEpoch t % 2 ≠ 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]
          by_cases hut : u = t
          · subst hut
            simp only [upd_same, hcmEq, hdmEq, isActiveMode, modeEpoch, hptrEq, hdcEq, modeCnt, ne_eq, hev, not_false_eq_true, and_self, ↓reduceIte]
            omega
          · simp only [upd_ne _ _ _ _ hut]

  | flushFrontToL0 t ht ep cc dc hcm hdm =>
    have ⟨hcmV, _⟩ := hc.modes_valid t ht
    rw [hcm] at hcmV
    have h0V : (LocalMode.mode0 ep 0).valid := ⟨hcmV.1, by unfold MAX_CNT; omega⟩
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, ?_⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [h0V]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hut : u = t
        · subst hut; exact absurd (by simp) (hne ep 0)
        · simp [upd_ne _ _ _ _ hut] at hne ⊢; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]
        · simp [upd_ne _ _ _ _ hut] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · right
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hcm, isActiveMode]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hcm, modeEpoch]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          simp only [upd_same, hcm, isActiveMode, modeEpoch, frontDelta, modeCnt]
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [hne0, ↓reduceIte, Int.zero_add]
          split <;> omega
        · simp [upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          simp only [upd_same, hcm, isActiveMode, modeEpoch, frontDelta, modeCnt]
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [hne0, ↓reduceIte, Int.zero_add]
          split <;> omega
        · simp [upd_ne _ _ _ _ hut, frontDelta]

  | installFrontTracked t ht ep hcm hdm hz =>
    constructor
    · refine ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, ?_, ?_, ?_⟩
      · intro u hu hne; dsimp
        by_cases hut : u = t
        · subst hut; exact absurd hcm (hne ep 0)
        · rw [upd_ne _ _ _ _ hut]; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz'; dsimp at hz'
        by_cases hut : u = t
        · subst hut; simp only [upd_same] at hz'; exact absurd hz' (by decide)
        · rw [upd_ne _ _ _ _ hut] at hz'; exact hc.empty_ptr_zero_cnt u hu hz'
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · right
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          simp only [frontDelta, upd_same, hz, hcm, hdm, modeCnt]
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp [hne0]
        · simp [frontDelta, upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          simp only [frontDelta, upd_same, hz, hcm, hdm, modeCnt]
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp [hne0]
        · simp [frontDelta, upd_ne _ _ _ _ hut]

  | evictL0ToSketch t ht ep cc hcm =>
    constructor
    · refine ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, ?_, hc.empty_ptr_zero_cnt, ?_⟩
      · intro u hu hne; dsimp
        by_cases hut : u = t
        · subst hut; exact absurd hcm (hne ep cc)
        · rw [upd_ne _ _ _ _ hut]; exact hc.non_mode0_flushed u hu hne
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · right
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          simp only [upd_same, hcm, isActiveMode, modeEpoch, frontDelta, Int.add_zero]
          by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev] <;> omega
        · by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          simp only [upd_same, hcm, isActiveMode, modeEpoch, frontDelta, Int.add_zero]
          by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev] <;> omega
        · by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]

  | promoteMode0ToMode1 t ht ep cc baseCnt hcm hbc =>
    have ⟨hcmV, _⟩ := hc.modes_valid t ht; rw [hcm] at hcmV
    have hm1V : (LocalMode.mode1 ep baseCnt).valid := ⟨hcmV.1, hbc⟩
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, ?_⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hm1V]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hut : u = t
        · subst hut; simp
        · simp [upd_ne _ _ _ _ hut] at hne ⊢; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]
        · simp [upd_ne _ _ _ _ hut] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · right
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hcm, isActiveMode]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hcm, modeEpoch]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, hcm, isActiveMode, modeEpoch, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev] <;> omega
        · by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, hcm, isActiveMode, modeEpoch, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev] <;> omega
        · by_cases hev : (ep : Int) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]

  | mode1Clone src dst hsrc hdst mc hbit hcm hlp hheld =>
    have ⟨hcmV, hdmV⟩ := hc.modes_valid src hsrc
    have ⟨cnt', hcmEq, _, hlt⟩ := (mode1_fast_check_iff hcmV hc.globalEpoch_bound).mp hbit
    have hmc : mc = cnt' := by rw [hcm] at hcmEq; cases hcmEq; rfl
    subst hmc
    have hm1V : (LocalMode.mode1 c.globalEpoch (mc + 1)).valid := ⟨hc.globalEpoch_bound, by omega⟩
    have hls_src := hc.modes_lockstep src hsrc
    rw [hcm] at hls_src
    have hfl_src := hc.non_mode0_flushed src hsrc (fun _ _ h => by rw [hcm] at h; cases h)
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hus : u = src
        · subst hus; simp [hm1V, hdmV]
        · simp [upd_ne _ _ _ _ hus]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hus : u = src
        · subst hus; simp only [upd_same]; cases hdm : c.dropMode u <;> simp [hdm, modesLockstep] at hls_src ⊢; exact hls_src
        · simp [upd_ne _ _ _ _ hus]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hus : u = src
        · subst hus; exact hfl_src
        · simp [upd_ne _ _ _ _ hus] at hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hus : u = src
        · subst hus; simp [modeCnt]; exact (hc.empty_ptr_zero_cnt u hu hz).2
        · simp [upd_ne _ _ _ _ hus]; exact hc.empty_ptr_zero_cnt u hu hz
    · left
      have hactA : (refine c).active src = true := by simp [refine, hcm, isActiveMode]
      have hepA : (refine c).localEpoch src = (refine c).globalEpoch := by simp [refine, hcm, modeEpoch]
      have hheldA : if (refine c).settling = true ∧ (refine c).localEpoch src = (refine c).globalEpoch
          then (refine c).heldClosed src + (refine c).heldNext src ≥ 1
          else (refine c).heldClosed src ≥ 1 := by simpa [refine, hcm, modeEpoch] using hheld
      have hstepA := AbstractStep.cloneAndSend (ts := ts) src dst hsrc hdst hactA hlp hheldA
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hus : u = src
        · subst hus; simp [hcm, isActiveMode]
        · simp [upd_ne _ _ _ _ hus]
      · funext u; dsimp [refine]
        by_cases hus : u = src
        · subst hus; simp [hcm, modeEpoch]
        · simp [upd_ne _ _ _ _ hus]
      · dsimp only [refine]; simp only [hcm, modeEpoch, and_true]; by_cases hs : c.settling = true <;> simp [hs]
      · dsimp only [refine]; simp only [hcm, modeEpoch, and_true]; by_cases hs : c.settling = true <;> simp [hs]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch src % 2 = 0 := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hev]
          by_cases hus : u = src
          · subst hus; simp only [upd_same, hcm, isActiveMode, modeEpoch, modeCnt]; omega
          · simp only [upd_ne _ _ _ _ hus]
        · have hevA : ¬((refine c).localEpoch src % 2 = 0) := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hev]
          by_cases hus : u = src
          · subst hus; simp only [upd_same, hcm, isActiveMode, modeEpoch, modeCnt]
          · simp only [upd_ne _ _ _ _ hus]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hne : ¬((c.globalEpoch : Int) % 2 ≠ 0) := by omega
          have hevA : ¬((refine c).localEpoch src % 2 ≠ 0) := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hne]
          by_cases hus : u = src
          · subst hus; simp only [upd_same, hcm, isActiveMode, modeEpoch, modeCnt]
          · simp only [upd_ne _ _ _ _ hus]
        · have hne : (c.globalEpoch : Int) % 2 ≠ 0 := hev
          have hevA : (refine c).localEpoch src % 2 ≠ 0 := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hne]
          by_cases hus : u = src
          · subst hus; simp only [upd_same, hcm, isActiveMode, modeEpoch, modeCnt]; omega
          · simp only [upd_ne _ _ _ _ hus]

  | mode1DropClosed t ht md hbit hdm hlp hhc =>
    have ⟨hcmV, hdmV⟩ := hc.modes_valid t ht
    have ⟨cnt', hdmEq, _, hlt⟩ := (mode1_fast_check_iff hdmV hc.globalEpoch_bound).mp hbit
    have hmd : md = cnt' := by rw [hdm] at hdmEq; cases hdmEq; rfl
    subst hmd
    have hm1V : (LocalMode.mode1 c.globalEpoch (md + 1)).valid := ⟨hc.globalEpoch_bound, by omega⟩
    have hls_t := hc.modes_lockstep t ht
    rw [hdm] at hls_t
    have hcm_m1 : ∃ mc, c.cloneMode t = .mode1 c.globalEpoch mc := by
      cases hcm : c.cloneMode t <;> simp [hcm, modesLockstep] at hls_t
      rename_i ep mc; exact ⟨mc, by rw [hls_t]⟩
    rcases hcm_m1 with ⟨mc, hcm⟩
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hcmV, hm1V]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hcm, modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]; exact (hc.empty_ptr_zero_cnt u hu hz).1
        · simp [upd_ne _ _ _ _ hut]; exact hc.empty_ptr_zero_cnt u hu hz
    · left
      have hactA : (refine c).active t = true := by simp [refine, hcm, isActiveMode]
      have hstepA := AbstractStep.dropClosed (ts := ts) t ht hactA hlp hhc
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch t % 2 = 0 := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hev]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]; omega
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : ¬((refine c).localEpoch t % 2 = 0) := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hev]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]
          · simp only [upd_ne _ _ _ _ hut]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hne : ¬((c.globalEpoch : Int) % 2 ≠ 0) := by omega
          have hevA : ¬((refine c).localEpoch t % 2 ≠ 0) := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hne]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]
          · simp only [upd_ne _ _ _ _ hut]
        · have hne : (c.globalEpoch : Int) % 2 ≠ 0 := hev
          have hevA : (refine c).localEpoch t % 2 ≠ 0 := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hne]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]; omega
          · simp only [upd_ne _ _ _ _ hut]

  | mode1DropNext t ht md hbit hdm hset hlp hhn =>
    have ⟨hcmV, hdmV⟩ := hc.modes_valid t ht
    have ⟨cnt', hdmEq, _, hlt⟩ := (mode1_fast_check_iff hdmV hc.globalEpoch_bound).mp hbit
    have hmd : md = cnt' := by rw [hdm] at hdmEq; cases hdmEq; rfl
    subst hmd
    have hm1V : (LocalMode.mode1 c.globalEpoch (md + 1)).valid := ⟨hc.globalEpoch_bound, by omega⟩
    have hls_t := hc.modes_lockstep t ht
    rw [hdm] at hls_t
    have hcm_m1 : ∃ mc, c.cloneMode t = .mode1 c.globalEpoch mc := by
      cases hcm : c.cloneMode t <;> simp [hcm, modesLockstep] at hls_t
      rename_i ep mc; exact ⟨mc, by rw [hls_t]⟩
    rcases hcm_m1 with ⟨mc, hcm⟩
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hcmV, hm1V]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hcm, modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]; exact (hc.empty_ptr_zero_cnt u hu hz).1
        · simp [upd_ne _ _ _ _ hut]; exact hc.empty_ptr_zero_cnt u hu hz
    · left
      have hactA : (refine c).active t = true := by simp [refine, hcm, isActiveMode]
      have hepA : (refine c).localEpoch t = (refine c).globalEpoch := by simp [refine, hcm, modeEpoch]
      have hstepA := AbstractStep.dropNext (ts := ts) t ht hactA hset hepA hlp hhn
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch t % 2 = 0 := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hev]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]; omega
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : ¬((refine c).localEpoch t % 2 = 0) := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hev]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]
          · simp only [upd_ne _ _ _ _ hut]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hne : ¬((c.globalEpoch : Int) % 2 ≠ 0) := by omega
          have hevA : ¬((refine c).localEpoch t % 2 ≠ 0) := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hne]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]
          · simp only [upd_ne _ _ _ _ hut]
        · have hne : (c.globalEpoch : Int) % 2 ≠ 0 := hev
          have hevA : (refine c).localEpoch t % 2 ≠ 0 := by simp [refine, hcm, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hne]
          by_cases hut : u = t
          · subst hut; simp only [upd_same, hdm, modeCnt]; omega
          · simp only [upd_ne _ _ _ _ hut]

  | mode1StrideReset t ht newBase hbit hnb =>
    have ⟨hcmV, _⟩ := hc.modes_valid t ht
    have ⟨mc, hcm, _⟩ := (mode1_slow_check_iff hcmV hc.globalEpoch_bound).mp hbit
    have hm1V : (LocalMode.mode1 c.globalEpoch newBase).valid := ⟨hc.globalEpoch_bound, hnb⟩
    have hfl_t := hc.non_mode0_flushed t ht (fun _ _ h => by rw [hcm] at h; cases h)
    have hls_t := hc.modes_lockstep t ht
    rw [hcm] at hls_t
    have hdm_m1 : ∃ md, c.dropMode t = .mode1 c.globalEpoch md := by
      cases hdm : c.dropMode t <;> simp [hdm, modesLockstep] at hls_t
      rename_i ep md; exact ⟨md, by rw [← hls_t]⟩
    rcases hdm_m1 with ⟨md, hdm⟩
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, hc.outside_zero⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hm1V]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hut : u = t
        · subst hut; exact hfl_t
        · simp [upd_ne _ _ _ _ hut] at hne; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]
        · simp [upd_ne _ _ _ _ hut]; exact hc.empty_ptr_zero_cnt u hu hz
    · right
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hcm, isActiveMode]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hcm, modeEpoch]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine, frontDelta]
        by_cases hut : u = t
        · subst hut; simp [hcm, hdm, isActiveMode, modeEpoch, modeCnt]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine, frontDelta]
        by_cases hut : u = t
        · subst hut; simp [hcm, hdm, isActiveMode, modeEpoch, modeCnt]
        · simp [upd_ne _ _ _ _ hut]

  | enterMode2SameEpoch t ht hact heq =>
    have hm2V : (LocalMode.mode2 c.globalEpoch).valid := hc.globalEpoch_bound
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, ?_⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hm2V]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hut : u = t
        · subst hut; simp
        · simp [upd_ne _ _ _ _ hut] at hne ⊢; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]
        · simp [upd_ne _ _ _ _ hut] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · right
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp only [refine]
        by_cases hut : u = t
        · subst hut; simp only [upd_same, hact]; rfl
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp only [refine]
        by_cases hut : u = t
        · subst hut; simp only [upd_same, heq]; rfl
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp only [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, hact, heq]
          simp only [isActiveMode, modeEpoch, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          by_cases hp : c.lastPtr u = TRACKED_PTR <;> by_cases hev : (c.globalEpoch : Int) % 2 = 0 <;> simp [hp, hev, modeCnt] <;> omega
        · by_cases hev : (c.globalEpoch : Int) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp only [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, hact, heq]
          simp only [isActiveMode, modeEpoch, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          by_cases hp : c.lastPtr u = TRACKED_PTR <;> by_cases hev : (c.globalEpoch : Int) % 2 = 0 <;> simp [hp, hev, modeCnt] <;> omega
        · by_cases hev : (c.globalEpoch : Int) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]

  | mode2Clone src dst hsrc hdst hbit hlp hheld =>
    have ⟨hcmV, _⟩ := hc.modes_valid src hsrc
    have ⟨hcmEq, _⟩ := (mode2_slow_check_iff hcmV hc.globalEpoch_bound).mp hbit
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      have hactA : (refine c).active src = true := by simp [refine, hcmEq, isActiveMode]
      have hepA : (refine c).localEpoch src = (refine c).globalEpoch := by simp [refine, hcmEq, modeEpoch]
      have hheldA : if (refine c).settling = true ∧ (refine c).localEpoch src = (refine c).globalEpoch
          then (refine c).heldClosed src + (refine c).heldNext src ≥ 1
          else (refine c).heldClosed src ≥ 1 := by simpa [refine, hcmEq, modeEpoch] using hheld
      have hstepA := AbstractStep.cloneAndSend (ts := ts) src dst hsrc hdst hactA hlp hheldA
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only [refine]; simp only [hcmEq, modeEpoch, and_true]; by_cases hs : c.settling = true <;> simp [hs]
      · dsimp only [refine]; simp only [hcmEq, modeEpoch, and_true]; by_cases hs : c.settling = true <;> simp [hs]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch src % 2 = 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hev]
          by_cases hus : u = src
          · subst hus; simp only [upd_same]; omega
          · simp only [upd_ne _ _ _ _ hus]
        · have hevA : ¬((refine c).localEpoch src % 2 = 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hev]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hne : ¬((c.globalEpoch : Int) % 2 ≠ 0) := by omega
          have hevA : ¬((refine c).localEpoch src % 2 ≠ 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hne]
        · have hne : (c.globalEpoch : Int) % 2 ≠ 0 := hev
          have hevA : (refine c).localEpoch src % 2 ≠ 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hne]
          by_cases hus : u = src
          · subst hus; simp only [upd_same]; omega
          · simp only [upd_ne _ _ _ _ hus]

  | mode2DropClosed t ht hbit hlp hhc =>
    have ⟨hcmV, _⟩ := hc.modes_valid t ht
    have ⟨hcmEq, _⟩ := (mode2_slow_check_iff hcmV hc.globalEpoch_bound).mp hbit
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      have hactA : (refine c).active t = true := by simp [refine, hcmEq, isActiveMode]
      have hstepA := AbstractStep.dropClosed (ts := ts) t ht hactA hlp hhc
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch t % 2 = 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hev]
          by_cases hut : u = t
          · subst hut; simp only [upd_same]; omega
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : ¬((refine c).localEpoch t % 2 = 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hev]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hne : ¬((c.globalEpoch : Int) % 2 ≠ 0) := by omega
          have hevA : ¬((refine c).localEpoch t % 2 ≠ 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hne]
        · have hne : (c.globalEpoch : Int) % 2 ≠ 0 := hev
          have hevA : (refine c).localEpoch t % 2 ≠ 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hne]
          by_cases hut : u = t
          · subst hut; simp only [upd_same]; omega
          · simp only [upd_ne _ _ _ _ hut]

  | mode2DropNext t ht hbit hset hlp hhn =>
    have ⟨hcmV, _⟩ := hc.modes_valid t ht
    have ⟨hcmEq, _⟩ := (mode2_slow_check_iff hcmV hc.globalEpoch_bound).mp hbit
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      have hactA : (refine c).active t = true := by simp [refine, hcmEq, isActiveMode]
      have hepA : (refine c).localEpoch t = (refine c).globalEpoch := by simp [refine, hcmEq, modeEpoch]
      have hstepA := AbstractStep.dropNext (ts := ts) t ht hactA hset hepA hlp hhn
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hevA : (refine c).localEpoch t % 2 = 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hev]
          by_cases hut : u = t
          · subst hut; simp only [upd_same]; omega
          · simp only [upd_ne _ _ _ _ hut]
        · have hevA : ¬((refine c).localEpoch t % 2 = 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hev]
      · dsimp only
        by_cases hev : (c.globalEpoch : Int) % 2 = 0
        · have hne : ¬((c.globalEpoch : Int) % 2 ≠ 0) := by omega
          have hevA : ¬((refine c).localEpoch t % 2 ≠ 0) := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_neg hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_neg hne]
        · have hne : (c.globalEpoch : Int) % 2 ≠ 0 := hev
          have hevA : (refine c).localEpoch t % 2 ≠ 0 := by simp [refine, hcmEq, modeEpoch, hev]
          rw [ite_pos hevA]; funext u; dsimp only [refine, frontDelta]; rw [ite_pos hne]
          by_cases hut : u = t
          · subst hut; simp only [upd_same]; omega
          · simp only [upd_ne _ _ _ _ hut]

  | syncNewEpoch t ht hlp =>
    have hnewV : (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0).valid := by
      cases c.globalOverflow <;> simp [LocalMode.valid, hc.globalEpoch_bound]
      unfold MAX_CNT; omega
    have hnewAct : isActiveMode (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0) = true := by
      cases c.globalOverflow <;> rfl
    have hnewEp : modeEpoch (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0) = (c.globalEpoch : Int) := by
      cases c.globalOverflow <;> rfl
    have hnewCnt : modeCnt (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0) = 0 := by
      cases c.globalOverflow <;> rfl
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, ?_⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [hnewV]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; cases c.globalOverflow <;> simp [modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hut : u = t
        · subst hut; simp
        · simp [upd_ne _ _ _ _ hut] at hne ⊢; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [hnewCnt]
        · simp [upd_ne _ _ _ _ hut] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · left
      have hstepA := AbstractStep.syncEpoch (ts := ts) (s := refine c) t ht hlp
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hnewAct]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [hnewEp]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          split <;> simp <;> omega
        · by_cases hcond : isActiveMode (c.cloneMode t) = true ∧ modeEpoch (c.cloneMode t) % 2 = 0
          · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
          · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          split <;> simp <;> omega
        · by_cases hcond : isActiveMode (c.cloneMode t) = true ∧ modeEpoch (c.cloneMode t) % 2 ≠ 0
          · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
          · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]

  | goQuiescent t ht hact hlp =>
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, ?_⟩
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [LocalMode.valid]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
      · intro u hu; dsimp
        by_cases hut : u = t
        · subst hut; simp [modesLockstep]
        · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp at hne ⊢
        by_cases hut : u = t
        · subst hut; simp
        · simp [upd_ne _ _ _ _ hut] at hne ⊢; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp at hz ⊢
        by_cases hut : u = t
        · subst hut; simp [modeCnt]
        · simp [upd_ne _ _ _ _ hut] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
    · left
      have hstepA := AbstractStep.goQuiescent (ts := ts) (s := refine c) t ht hact hlp
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [isActiveMode]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut; simp [modeEpoch]
        · simp [upd_ne _ _ _ _ hut]
      · funext u; dsimp only [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, hact]
          simp only [isActiveMode, Bool.false_eq_true, false_and, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          by_cases hp : c.lastPtr u = TRACKED_PTR <;> by_cases hev : modeEpoch (c.cloneMode u) % 2 = 0 <;> simp [hp, hev] <;> omega
        · by_cases hev : modeEpoch (c.cloneMode t) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp only [refine]
        by_cases hut : u = t
        · subst hut
          have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
          simp only [upd_same, hact]
          simp only [isActiveMode, Bool.false_eq_true, false_and, frontDelta, hne0, ↓reduceIte, Int.add_zero]
          by_cases hp : c.lastPtr u = TRACKED_PTR <;> by_cases hev : modeEpoch (c.cloneMode u) % 2 = 0 <;> simp [hp, hev] <;> omega
        · by_cases hev : modeEpoch (c.cloneMode t) % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]

  | atomicLoadBegin t ht hact hao hlp =>
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      exact AbstractStep.atomicLoadBegin (ts := ts) t ht hact hao hlp

  | atomicLoadCommit t ht hact hep =>
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      have hstepA := AbstractStep.atomicLoadCommit (ts := ts) (s := refine c) t ht hact hep
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          by_cases hev : c.loadPinned u % 2 = 0 <;> simp [hev, frontDelta] <;> omega
        · by_cases hev : c.loadPinned t % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]
      · funext u; dsimp [refine]
        by_cases hut : u = t
        · subst hut
          by_cases hev : c.loadPinned u % 2 = 0 <;> simp [hev, frontDelta] <;> omega
        · by_cases hev : c.loadPinned t % 2 = 0 <;> simp [hev, upd_ne _ _ _ _ hut, frontDelta]

  | atomicSwapOut t ht hao hlp =>
    have hnewV : (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0).valid := by
      cases c.globalOverflow <;> simp [LocalMode.valid, hc.globalEpoch_bound]
      unfold MAX_CNT; omega
    have hnewAct : isActiveMode (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0) = true := by
      cases c.globalOverflow <;> rfl
    have hnewEp : modeEpoch (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0) = (c.globalEpoch : Int) := by
      cases c.globalOverflow <;> rfl
    have hnewCnt : modeCnt (if c.globalOverflow = true then LocalMode.mode2 c.globalEpoch else LocalMode.mode0 c.globalEpoch 0) = 0 := by
      cases c.globalOverflow <;> rfl
    constructor
    · refine ⟨hc.globalEpoch_bound, ?_, ?_, ?_, ?_, ?_⟩
      · intro u hu; dsimp
        split
        · by_cases hut : u = t
          · subst hut; simp [hnewV]
          · simp [upd_ne _ _ _ _ hut]; exact hc.modes_valid u hu
        · exact hc.modes_valid u hu
      · intro u hu; dsimp
        split
        · by_cases hut : u = t
          · subst hut; cases c.globalOverflow <;> simp [modesLockstep]
          · simp [upd_ne _ _ _ _ hut]; exact hc.modes_lockstep u hu
        · exact hc.modes_lockstep u hu
      · intro u hu hne; dsimp only at hne ⊢
        by_cases hms : decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int)) = true
        · simp only [hms, ↓reduceIte] at hne ⊢
          by_cases hut : u = t
          · subst hut; simp
          · simp [upd_ne _ _ _ _ hut] at hne ⊢; exact hc.non_mode0_flushed u hu hne
        · simp only [hms, ↓reduceIte] at hne ⊢; exact hc.non_mode0_flushed u hu hne
      · intro u hu hz; dsimp only at hz ⊢
        by_cases hms : decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int)) = true
        · simp only [hms, ↓reduceIte] at hz ⊢
          by_cases hut : u = t
          · subst hut; simp [hnewCnt]
          · simp [upd_ne _ _ _ _ hut] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
        · simp only [hms, ↓reduceIte] at hz ⊢; exact hc.empty_ptr_zero_cnt u hu hz
      · intro u hu; dsimp
        have hne : u ≠ t := fun heq => hu (heq ▸ ht)
        split
        · simp [upd_ne _ _ _ _ hne]; exact hc.outside_zero u hu
        · exact hc.outside_zero u hu
    · left
      have hstepA := AbstractStep.atomicSwapOut (ts := ts) (s := refine c) t ht hao hlp
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl
      · dsimp only
        by_cases hms : decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int)) = true
        · have hmsA : decide ((refine c).settling = true ∧ (refine c).maxLoaderEpoch = (refine c).globalEpoch) = true := hms
          rw [ite_pos hmsA]; funext u; dsimp only [refine]; rw [ite_pos hms]
          by_cases hut : u = t
          · subst hut; simp [hnewAct]
          · simp [upd_ne _ _ _ _ hut]
        · have hmsA : ¬(decide ((refine c).settling = true ∧ (refine c).maxLoaderEpoch = (refine c).globalEpoch) = true) := hms
          rw [ite_neg hmsA]; funext u; dsimp only [refine]; rw [ite_neg hms]
      · dsimp only
        by_cases hms : decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int)) = true
        · have hmsA : decide ((refine c).settling = true ∧ (refine c).maxLoaderEpoch = (refine c).globalEpoch) = true := hms
          rw [ite_pos hmsA]; funext u; dsimp only [refine]; rw [ite_pos hms]
          by_cases hut : u = t
          · subst hut; simp [hnewEp]
          · simp [upd_ne _ _ _ _ hut]
        · have hmsA : ¬(decide ((refine c).settling = true ∧ (refine c).maxLoaderEpoch = (refine c).globalEpoch) = true) := hms
          rw [ite_neg hmsA]; funext u; dsimp only [refine]; rw [ite_neg hms]
      · funext u; dsimp [refine]
        by_cases hms : decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int)) = true
        · simp only [hms, true_and, ↓reduceIte]
          by_cases hut : u = t
          · subst hut
            have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
            simp only [upd_same, frontDelta, hne0, ↓reduceIte, Int.add_zero]
            split <;> simp <;> omega
          · by_cases hcond : isActiveMode (c.cloneMode t) = true ∧ modeEpoch (c.cloneMode t) % 2 = 0
            · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
            · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
        · simp [hms, frontDelta]
      · funext u; dsimp [refine]
        by_cases hms : decide (c.settling = true ∧ c.maxLoaderEpoch = (c.globalEpoch : Int)) = true
        · simp only [hms, true_and, ↓reduceIte]
          by_cases hut : u = t
          · subst hut
            have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
            simp only [upd_same, frontDelta, hne0, ↓reduceIte, Int.add_zero]
            split <;> simp <;> omega
          · by_cases hcond : isActiveMode (c.cloneMode t) = true ∧ modeEpoch (c.cloneMode t) % 2 ≠ 0
            · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
            · simp [hcond, upd_ne _ _ _ _ hut, frontDelta]
        · simp [hms, frontDelta]

  | atomicStoreBack t ht hact hnao hlp hheld =>
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      exact AbstractStep.atomicStoreBack (ts := ts) t ht hact hnao hlp hheld

  | beginSettle hns hbound =>
    constructor
    · exact ⟨hbound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      have hstepA := AbstractStep.beginSettle (ts := ts) (s := refine c) hns
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try rfl

  | finishSettle hset hall =>
    -- Key proof step: because every active thread has `modeEpoch = globalEpoch` (opposite parity
    -- to `closed = globalEpoch - 1`), NO thread's `frontDelta + l0Delta` belongs to the closed bank!
    -- Therefore draining ONLY `sketch + overflow` of the closed parity equals `absClosedBankSum`!
    have hClosedEq :
        (if ((c.globalEpoch : Int) - 1) % 2 = 0
         then sumOver ts (fun t => c.sketchEven t + c.overflowEven t)
         else sumOver ts (fun t => c.sketchOdd t + c.overflowOdd t)) =
        absClosedBankSum ts (refine c) := by
      unfold absClosedBankSum refine; dsimp
      by_cases hce : ((c.globalEpoch : Int) - 1) % 2 = 0
      · simp only [hce, ↓reduceIte]
        apply sumOver_congr
        intro t ht
        rcases hall t ht with hna | heq
        · simp [hna]
        · have hne : modeEpoch (c.cloneMode t) % 2 ≠ 0 := by omega
          simp [hne]
      · simp only [hce, ↓reduceIte]
        apply sumOver_congr
        intro t ht
        rcases hall t ht with hna | heq
        · simp [hna]
        · have hev : modeEpoch (c.cloneMode t) % 2 = 0 := by omega
          simp [hev]
    constructor
    · exact ⟨hc.globalEpoch_bound, hc.modes_valid, hc.modes_lockstep, hc.non_mode0_flushed, hc.empty_ptr_zero_cnt, hc.outside_zero⟩
    · left
      have hstepA := AbstractStep.finishSettle (ts := ts) (s := refine c) hset hall
      refine abs_step_eq hstepA ?_
      apply abs_eq_of_fields <;> try (dsimp [refine]; try rw [hClosedEq]; rfl)
      · funext u
        by_cases hce : ((c.globalEpoch : Int) - 1) % 2 = 0
        · simp only [hce, ↓reduceIte, Int.add_zero, Int.zero_add]
          by_cases hu : u ∈ ts
          · rcases hall u hu with hna | heq
            · simp [hna]
            · have hne : modeEpoch (c.cloneMode u) % 2 ≠ 0 := by omega
              simp [hne]
          · have ⟨hzp, hzl⟩ := hc.outside_zero u hu
            have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
            simp [frontDelta, hzp, hzl, hne0]
        · simp [hce, refine, frontDelta]
      · funext u
        by_cases hce : ((c.globalEpoch : Int) - 1) % 2 = 0
        · simp [hce, refine, frontDelta]
        · simp only [hce, ne_eq, not_false_eq_true, ↓reduceIte, Int.add_zero, Int.zero_add]
          by_cases hu : u ∈ ts
          · rcases hall u hu with hna | heq
            · simp [hna]
            · have hev : modeEpoch (c.cloneMode u) % 2 = 0 := by omega
              simp [hev]
          · have ⟨hzp, hzl⟩ := hc.outside_zero u hu
            have hne0 : (0 : UInt64) ≠ TRACKED_PTR := by decide
            simp [frontDelta, hzp, hzl, hne0]

/-! ### Reachability & End-to-End Safety Transfer (Zero `sorry`) -/

/-- Reflexive-transitive closure of `ConcreteStep` (arbitrary finite multi-thread executions). -/
inductive ConcreteReach (ts : List String) : ConcreteState → ConcreteState → Prop where
  | refl (c : ConcreteState) : ConcreteReach ts c c
  | step {c₀ c₁ c₂ : ConcreteState} :
      ConcreteReach ts c₀ c₁ → ConcreteStep ts c₁ c₂ → ConcreteReach ts c₀ c₂

/-- Reflexive-transitive closure of `AbstractStep`. -/
inductive AbstractReach (ts : List String) : AbstractState → AbstractState → Prop where
  | refl (s : AbstractState) : AbstractReach ts s s
  | step {s₀ s₁ s₂ : AbstractState} :
      AbstractReach ts s₀ s₁ → AbstractStep ts s₁ s₂ → AbstractReach ts s₀ s₂

/-- Theorem B3 (Full Trace Forward-Simulation Refinement):
    Every reachable concrete 3-mode `HotTls` execution trace starting from `ConcreteInit`
    refines a valid `AbstractReach` trace of `spectral_epoch`, preserving BOTH `ConcreteInv`
    AND `AbstractInv (refine c)`! -/
theorem concrete_reachable_refines {ts : List String} (hnd : ts.Nodup) {c₀ c : ConcreteState}
    (hinit : ConcreteInit c₀) (hreach : ConcreteReach ts c₀ c) :
    ConcreteInv ts c ∧ AbstractInv ts (refine c) ∧ AbstractReach ts (refine c₀) (refine c) := by
  induction hreach with
  | refl =>
    have ⟨hc0, ha0⟩ := concrete_init_refines (ts := ts) hinit
    exact ⟨hc0, abs_inv_init ha0, AbstractReach.refl (refine c₀)⟩
  | step _ hstep ih =>
    rcases ih with ⟨hc1, ha1, hreachA⟩
    have ⟨hc2, hsim⟩ := concrete_step_refines hc1 hstep
    rcases hsim with hstepA | hstutter
    · exact ⟨hc2, abs_inv_step hnd ha1 hstepA, AbstractReach.step hreachA hstepA⟩
    · rw [hstutter]
      exact ⟨hc2, ha1, hreachA⟩

/-- Corollary B4 (P1 — No Use-After-Free on the Concrete 3-Mode `HotTls` State Machine):
    In EVERY reachable concrete execution (across Mode 0 front-cache hits/misses, L0 evictions,
    Mode 1 SIMD streaming, Mode 2 Bit-63 overflow bursts, `load_owned` vs `swap`, and quiescent
    threads), once `c.freed = true`, NO thread holds a handle, `atomicOwns = false`, and NO
    `AtomicSpectralArc::load_owned()` is in flight! -/
theorem concrete_reachable_no_uaf {ts : List String} (hnd : ts.Nodup) {c₀ c : ConcreteState}
    (hinit : ConcreteInit c₀) (hreach : ConcreteReach ts c₀ c) (hfr : c.freed = true) :
    c.atomicOwns = false ∧
    sumOver ts c.heldClosed = 0 ∧
    sumOver ts c.heldNext = 0 ∧
    (∀ t ∈ ts, c.loadPinned t < 0) := by
  have ⟨_, ha, _⟩ := concrete_reachable_refines hnd hinit hreach
  exact ha.freed_dead hfr

/-- Corollary B5 (P2 — Exact Multi-Tier Refcount Conservation on Concrete `HotTls`):
    At EVERY reachable concrete state, `settledRc` plus all per-thread Mode 1 sketches, Mode 2
    overflow maps, Mode 0 1-entry front caches (`frontDelta`), and 64-entry L0 filters (`l0Delta`)
    equals the EXACT total number of live `SpectralArc` + `AtomicSpectralArc` handles! -/
theorem concrete_reachable_conservation {ts : List String} (hnd : ts.Nodup) {c₀ c : ConcreteState}
    (hinit : ConcreteInit c₀) (hreach : ConcreteReach ts c₀ c) :
    c.settledRc +
    sumOver ts (fun t =>
      c.sketchEven t + c.overflowEven t + c.sketchOdd t + c.overflowOdd t +
      (if isActiveMode (c.cloneMode t) = true then frontDelta c t + c.l0Delta t else 0)) =
    (if c.atomicOwns = true then 1 else 0) + sumOver ts c.heldClosed + sumOver ts c.heldNext := by
  have ⟨_, ha, _⟩ := concrete_reachable_refines hnd hinit hreach
  have hcons := ha.conservation
  have hsum :
      sumOver ts (refine c).bankEven + sumOver ts (refine c).bankOdd =
      sumOver ts (fun t =>
        c.sketchEven t + c.overflowEven t + c.sketchOdd t + c.overflowOdd t +
        (if isActiveMode (c.cloneMode t) = true then frontDelta c t + c.l0Delta t else 0)) := by
    rw [← sumOver_add]
    apply sumOver_congr
    intro t _
    dsimp [refine]
    by_cases hact : isActiveMode (c.cloneMode t) = true <;>
      by_cases hev : modeEpoch (c.cloneMode t) % 2 = 0 <;>
      simp [hact, hev] <;> omega
  rw [Int.add_assoc, hsum] at hcons
  exact hcons

#print axioms abs_inv_init
#print axioms abs_inv_step
#print axioms concrete_init_refines
#print axioms concrete_step_refines
#print axioms concrete_reachable_refines
#print axioms concrete_reachable_no_uaf
#print axioms concrete_reachable_conservation

end SpectralArc.HotTlsRefinement
