module

public import Quint

quint_module "spectral_epoch.qnt" (main := spectral_epoch)
  (invariants := [p1_no_uaf, p2_conservation, p3_epoch_window, p2_handles_nonneg])

#gen_steps

/-!
  # Arbitrary-Thread-Count Kernel-Checked Lean 4 Inductive Proofs for `spectral-arc`

  Proves all four protocol safety invariants (`p1_no_uaf`, `p2_conservation`, `p3_epoch_window`,
  `p2_handles_nonneg`) for **EVERY** finite set of worker threads `THREADS : Quint.Set String`
  and **UNBOUNDED** epochs and bank magnitudes, using ONLY Lean 4's three standard axioms
  (`[propext, Classical.choice, Quot.sound]`, zero `sorry`, zero untrusted SMT answers).
-/

private theorem tmod2_of_nonneg {e : Int} (he : 0 ≤ e) : Quint.Int.mod e 2 = e % 2 := by
  unfold Quint.Int.mod
  exact Int.tmod_eq_emod_of_nonneg he

private theorem tmod2_succ {e : Int} (he : 0 ≤ e) :
    Quint.Int.mod (e + 1) 2 = 0 ↔ ¬(Quint.Int.mod e 2 = 0) := by
  rw [tmod2_of_nonneg (by omega), tmod2_of_nonneg he]
  omega

private theorem tmod2_pred {e : Int} (he : 1 ≤ e) :
    Quint.Int.mod (e - 1) 2 = 0 ↔ ¬(Quint.Int.mod e 2 = 0) := by
  rw [tmod2_of_nonneg (by omega), tmod2_of_nonneg (by omega)]
  omega

private def listSum (l : List String) (f : String → Int) : Int :=
  l.foldl (fun acc t => acc + f t) 0

private theorem foldl_add_shift (l : List String) (f : String → Int) (init : Int) :
    l.foldl (fun acc t => acc + f t) init = init + listSum l f := by
  induction l generalizing init with
  | nil => simp [listSum]
  | cons x xs ih =>
    unfold listSum
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + f x), ih (f x)]
    omega

private theorem listSum_cons (x : String) (xs : List String) (f : String → Int) :
    listSum (x :: xs) f = f x + listSum xs f := by
  unfold listSum
  simp only [List.foldl_cons, Int.zero_add]
  exact foldl_add_shift xs f (f x)

private theorem listSum_zero (l : List String) (f : String → Int) (h : ∀ t ∈ l, f t = 0) :
    listSum l f = 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [listSum_cons, h x (by simp), ih (fun t ht => h t (by simp [ht]))]
    omega

private theorem listSum_congr (l : List String) (f g : String → Int) (h : ∀ t ∈ l, f t = g t) :
    listSum l f = listSum l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons, h x (by simp), ih (fun t ht => h t (by simp [ht]))]

private theorem listSum_add (l : List String) (f g : String → Int) :
    listSum l (fun t => f t + g t) = listSum l f + listSum l g := by
  induction l with
  | nil => simp [listSum]
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons, listSum_cons, ih]
    omega

private theorem listSum_nonneg (l : List String) (f : String → Int) (h : ∀ t ∈ l, 0 ≤ f t) :
    0 ≤ listSum l f := by
  induction l with
  | nil => simp [listSum]
  | cons x xs ih =>
    rw [listSum_cons]
    have hx := h x (by simp)
    have hxs := ih (fun t ht => h t (by simp [ht]))
    omega

private theorem listSum_le_of_le (l : List String) (f g : String → Int) (h : ∀ t ∈ l, f t ≤ g t) :
    listSum l f ≤ listSum l g := by
  induction l with
  | nil => simp [listSum]
  | cons x xs ih =>
    rw [listSum_cons, listSum_cons]
    have hx := h x (by simp)
    have hxs := ih (fun t ht => h t (by simp [ht]))
    omega

private theorem listSum_ge_elem (l : List String) (f : String → Int)
    (h0 : ∀ t ∈ l, 0 ≤ f t) {x : String} (hx : x ∈ l) : f x ≤ listSum l f := by
  induction l with
  | nil => cases hx
  | cons y ys ih =>
    rw [listSum_cons]
    rcases List.mem_cons.mp hx with rfl | hmem
    · have hys := listSum_nonneg ys f (fun t ht => h0 t (by simp [ht]))
      omega
    · have hy := h0 y (by simp)
      have hys := ih (fun t ht => h0 t (by simp [ht])) hmem
      omega

private theorem listSum_update (l : List String) (f : String → Int) (hnd : l.Nodup)
    (x : String) (v : Int) (hx : x ∈ l) :
    listSum l (fun t => if x = t then v else f t) = listSum l f + (v - f x) := by
  induction l with
  | nil => cases hx
  | cons y ys ih =>
    rw [List.nodup_cons] at hnd
    rw [listSum_cons, listSum_cons]
    rcases List.mem_cons.mp hx with rfl | hmem
    · simp only [↓reduceIte]
      have hcongr : listSum ys (fun t => if x = t then v else f t) = listSum ys f := by
        apply listSum_congr
        intro t ht
        have hne : x ≠ t := fun heq => hnd.1 (heq ▸ ht)
        simp [hne]
      rw [hcongr]
      omega
    · have hne : x ≠ y := fun heq => hnd.1 (heq ▸ hmem)
      simp only [hne, ↓reduceIte]
      rw [ih hnd.2 hmem]
      omega

private theorem toList_nodup (ts : Quint.Set String) : (Quint.Set.toList ts).Nodup := by
  have hp := Std.ExtTreeSet.distinct_toList (t := ts)
  exact hp.imp fun h heq => h (Std.LawfulEqCmp.compare_eq_iff_eq.mpr heq)

private theorem sumMap_eq_listSum (m : Quint.Map String Int) (ts : Quint.Set String) :
    sumMap m ts = listSum (Quint.Set.toList ts) (fun t => Quint.Map.get m t) := rfl

private theorem sumMap_zeroMap (ts : Quint.Set String) : sumMap (zeroMap ts) ts = 0 := by
  rw [sumMap_eq_listSum]
  apply listSum_zero
  intro t ht
  have hmem : t ∈ ts := (Quint.Set.mem_toList t ts).mp ht
  simp [zeroMap, Quint.Map.get_mapBy, hmem]

private theorem sumMap_put (m : Quint.Map String Int) (ts : Quint.Set String) (x : String) (v : Int)
    (hx : x ∈ ts) :
    sumMap (Quint.Map.put m x v) ts = sumMap m ts + (v - Quint.Map.get m x) := by
  rw [sumMap_eq_listSum, sumMap_eq_listSum]
  have hcongr :
      listSum (Quint.Set.toList ts) (fun t => Quint.Map.get (Quint.Map.put m x v) t) =
      listSum (Quint.Set.toList ts) (fun t => if x = t then v else Quint.Map.get m t) := by
    apply listSum_congr
    intro t _
    exact Quint.Map.get_put m x t v
  rw [hcongr]
  exact listSum_update (Quint.Set.toList ts) (fun t => Quint.Map.get m t)
    (toList_nodup ts) x v ((Quint.Set.mem_toList x ts).mpr hx)

private theorem sumMap_mapBy_add (ts : Quint.Set String) (m1 m2 : Quint.Map String Int) :
    sumMap (Quint.Map.mapBy ts (fun t => Quint.Map.get m1 t + Quint.Map.get m2 t)) ts =
    sumMap m1 ts + sumMap m2 ts := by
  rw [sumMap_eq_listSum, sumMap_eq_listSum, sumMap_eq_listSum, ← listSum_add]
  apply listSum_congr
  intro t ht
  have hmem : t ∈ ts := (Quint.Set.mem_toList t ts).mp ht
  simp [Quint.Map.get_mapBy, hmem]

private theorem sumMap_nonneg (m : Quint.Map String Int) (ts : Quint.Set String)
    (h : ∀ t ∈ ts, 0 ≤ Quint.Map.get m t) : 0 ≤ sumMap m ts := by
  rw [sumMap_eq_listSum]
  apply listSum_nonneg
  intro t ht
  exact h t ((Quint.Set.mem_toList t ts).mp ht)

private theorem sumMap_ge_get (m : Quint.Map String Int) (ts : Quint.Set String)
    (h : ∀ t ∈ ts, 0 ≤ Quint.Map.get m t) {x : String} (hx : x ∈ ts) :
    Quint.Map.get m x ≤ sumMap m ts := by
  rw [sumMap_eq_listSum]
  exact listSum_ge_elem (Quint.Set.toList ts) (fun t => Quint.Map.get m t)
    (fun t ht => h t ((Quint.Set.mem_toList t ts).mp ht))
    ((Quint.Set.mem_toList x ts).mpr hx)

private def syncedSum (ts : Quint.Set String) (sync : Quint.Map String Bool)
    (m : Quint.Map String Int) : Int :=
  listSum (Quint.Set.toList ts) (fun t => if Quint.Map.get sync t = true then Quint.Map.get m t else 0)

private theorem syncedSum_zero_sync (ts : Quint.Set String) (m : Quint.Map String Int) :
    syncedSum ts (Quint.Map.mapBy ts (fun _ => false)) m = 0 := by
  unfold syncedSum
  apply listSum_zero
  intro t ht
  have hmem : t ∈ ts := (Quint.Set.mem_toList t ts).mp ht
  simp [Quint.Map.get_mapBy, hmem]

private theorem syncedSum_bounds (ts : Quint.Set String) (sync : Quint.Map String Bool)
    (m : Quint.Map String Int) (h : ∀ t ∈ ts, 0 ≤ Quint.Map.get m t) :
    0 ≤ syncedSum ts sync m ∧ syncedSum ts sync m ≤ sumMap m ts := by
  constructor
  · unfold syncedSum
    apply listSum_nonneg
    intro t ht
    have hmem : t ∈ ts := (Quint.Set.mem_toList t ts).mp ht
    split <;> [exact h t hmem; omega]
  · unfold syncedSum
    rw [sumMap_eq_listSum]
    apply listSum_le_of_le
    intro t ht
    have hmem : t ∈ ts := (Quint.Set.mem_toList t ts).mp ht
    split <;> [omega; exact h t hmem]

private theorem syncedSum_ge_get (ts : Quint.Set String) (sync : Quint.Map String Bool)
    (m : Quint.Map String Int) (h : ∀ t ∈ ts, 0 ≤ Quint.Map.get m t)
    {x : String} (hx : x ∈ ts) (hs : Quint.Map.get sync x = true) :
    Quint.Map.get m x ≤ syncedSum ts sync m := by
  unfold syncedSum
  have hge := listSum_ge_elem (Quint.Set.toList ts)
    (fun t => if Quint.Map.get sync t = true then Quint.Map.get m t else 0)
    (fun t ht => by
      have hmem : t ∈ ts := (Quint.Set.mem_toList t ts).mp ht
      split <;> [exact h t hmem; omega])
    ((Quint.Set.mem_toList x ts).mpr hx)
  simpa [hs] using hge

private theorem syncedSum_put_held (ts : Quint.Set String) (sync : Quint.Map String Bool)
    (m : Quint.Map String Int) (x : String) (v : Int) (hx : x ∈ ts) :
    syncedSum ts sync (Quint.Map.put m x v) =
    syncedSum ts sync m + (if Quint.Map.get sync x = true then v - Quint.Map.get m x else 0) := by
  unfold syncedSum
  have hcongr :
      listSum (Quint.Set.toList ts)
        (fun t => if Quint.Map.get sync t = true then Quint.Map.get (Quint.Map.put m x v) t else 0) =
      listSum (Quint.Set.toList ts)
        (fun t => if x = t then (if Quint.Map.get sync x = true then v else 0)
                  else (if Quint.Map.get sync t = true then Quint.Map.get m t else 0)) := by
    apply listSum_congr
    intro t _
    by_cases hxt : x = t
    · subst hxt; simp
    · simp [hxt]
  rw [hcongr]
  rw [listSum_update (Quint.Set.toList ts)
    (fun t => if Quint.Map.get sync t = true then Quint.Map.get m t else 0)
    (toList_nodup ts) x (if Quint.Map.get sync x = true then v else 0)
    ((Quint.Set.mem_toList x ts).mpr hx)]
  split <;> omega

private theorem syncedSum_put_sync_true (ts : Quint.Set String) (sync : Quint.Map String Bool)
    (m : Quint.Map String Int) (x : String) (hx : x ∈ ts) :
    syncedSum ts (Quint.Map.put sync x true) m =
    syncedSum ts sync m + (if Quint.Map.get sync x = true then 0 else Quint.Map.get m x) := by
  unfold syncedSum
  have hcongr :
      listSum (Quint.Set.toList ts)
        (fun t => if Quint.Map.get (Quint.Map.put sync x true) t = true then Quint.Map.get m t else 0) =
      listSum (Quint.Set.toList ts)
        (fun t => if x = t then Quint.Map.get m x
                  else (if Quint.Map.get sync t = true then Quint.Map.get m t else 0)) := by
    apply listSum_congr
    intro t _
    by_cases hxt : x = t
    · subst hxt; simp
    · simp [hxt]
  rw [hcongr]
  rw [listSum_update (Quint.Set.toList ts)
    (fun t => if Quint.Map.get sync t = true then Quint.Map.get m t else 0)
    (toList_nodup ts) x (Quint.Map.get m x)
    ((Quint.Set.mem_toList x ts).mpr hx)]
  split <;> omega

/-! ### Crown-Jewel Inductive Invariant -/

private def nextBankVal (THREADS : Quint.Set String) (ep : Int)
    (bE bO : Quint.Map String Int) : Int :=
  if Quint.Int.mod ep 2 = 0 then sumMap bE THREADS else sumMap bO THREADS

private def otherBankVal (THREADS : Quint.Set String) (ep : Int)
    (bE bO : Quint.Map String Int) : Int :=
  if Quint.Int.mod ep 2 = 0 then sumMap bO THREADS else sumMap bE THREADS

private def closedBankVal (THREADS : Quint.Set String) (ep : Int)
    (bE bO : Quint.Map String Int) : Int :=
  if Quint.Int.mod (ep - 1) 2 = 0 then sumMap bE THREADS else sumMap bO THREADS

private def atomicSyncedVal (ao : Bool) (ml ep : Int) : Int :=
  if ao = true ∧ ml = ep then 1 else 0

private def DVal (THREADS : Quint.Set String) (ep : Int) (ao : Bool) (ml : Int)
    (sync : Quint.Map String Bool) (hc hn bE bO : Quint.Map String Int) : Int :=
  syncedSum THREADS sync hc + atomicSyncedVal ao ml ep + sumMap hn THREADS - nextBankVal THREADS ep bE bO

private structure Inv (THREADS : Quint.Set String) (s : State (FieldAbstractType THREADS)) : Prop where
  epoch_nonneg : 0 ≤ s.globalEpoch
  settling_pos : s.settling = true → 1 ≤ s.globalEpoch
  maxLoader_le : s.maxLoaderEpoch ≤ s.globalEpoch
  handles_nonneg : ∀ t ∈ THREADS, 0 ≤ Quint.Map.get s.heldClosed t ∧ 0 ≤ Quint.Map.get s.heldNext t
  epoch_window : ∀ t ∈ THREADS,
    if Quint.Map.get s.active t = true then
      if s.settling = true then
        Quint.Map.get s.localEpoch t = s.globalEpoch ∨ Quint.Map.get s.localEpoch t = s.globalEpoch - 1
      else
        Quint.Map.get s.localEpoch t = s.globalEpoch
    else
      Quint.Map.get s.localEpoch t = -1
  synced_of_eq : ∀ t ∈ THREADS,
    Quint.Map.get s.active t = true → Quint.Map.get s.localEpoch t = s.globalEpoch →
    Quint.Map.get s.syncedToGlobal t = true
  eq_of_synced : s.settling = true → ∀ t ∈ THREADS,
    Quint.Map.get s.syncedToGlobal t = true → Quint.Map.get s.active t = true →
    Quint.Map.get s.localEpoch t = s.globalEpoch
  loadPinned_valid : ∀ t ∈ THREADS,
    Quint.Map.get s.loadPinned t ≥ 0 →
    Quint.Map.get s.active t = true ∧ Quint.Map.get s.loadPinned t = Quint.Map.get s.localEpoch t
  conservation :
    s.settledRc + sumMap s.bankEven THREADS + sumMap s.bankOdd THREADS =
    (if s.atomicOwns = true then 1 else 0) + sumMap s.heldClosed THREADS + sumMap s.heldNext THREADS
  not_settling_clean : s.settling = false →
    (∀ t ∈ THREADS, Quint.Map.get s.heldNext t = 0) ∧
    otherBankVal THREADS s.globalEpoch s.bankEven s.bankOdd = 0
  D_nonneg : s.settling = true →
    0 ≤ DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd
  D_pos : s.settling = true →
    (sumMap s.heldNext THREADS ≥ 1 ∨
     atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 ∨
     (∃ t ∈ THREADS, Quint.Map.get s.loadPinned t = s.globalEpoch) ∨
     syncedSum THREADS s.syncedToGlobal s.heldClosed ≥ 1) →
    1 ≤ DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd
  freed_dead : s.freed = true →
    s.atomicOwns = false ∧
    sumMap s.heldClosed THREADS = 0 ∧
    sumMap s.heldNext THREADS = 0 ∧
    (∀ t ∈ THREADS, Quint.Map.get s.loadPinned t < 0)

private theorem inv_init {THREADS : Quint.Set String} {th : Theory THREADS}
    {s : State (FieldAbstractType THREADS)} (hi : Initial th s) : Inv THREADS s := by
  cases hi
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp
  · simp
  · simp
  · intro t ht; simp [zeroMap, Quint.Map.get_mapBy, ht]
  · intro t ht; simp [Quint.Map.get_mapBy, ht]
  · intro t ht _ _; simp [Quint.Map.get_mapBy, ht]
  · simp
  · intro t ht hge; simp [Quint.Map.get_mapBy, ht] at hge
  · simp [sumMap_zeroMap]
  · intro _
    refine ⟨fun t ht => by simp [zeroMap, Quint.Map.get_mapBy, ht], ?_⟩
    unfold otherBankVal
    simp [sumMap_zeroMap]
  · simp
  · simp
  · simp

private theorem inv_step {THREADS : Quint.Set String} {th : Theory THREADS}
    {s s' : State (FieldAbstractType THREADS)} (h : Inv THREADS s) (hs : Step th s s') :
    Inv THREADS s' := by
  have hClosedNonneg : 0 ≤ sumMap s.heldClosed THREADS :=
    sumMap_nonneg _ _ (fun t ht => (h.handles_nonneg t ht).1)
  have hNextNonneg : 0 ≤ sumMap s.heldNext THREADS :=
    sumMap_nonneg _ _ (fun t ht => (h.handles_nonneg t ht).2)
  have hSyncBounds := syncedSum_bounds THREADS s.syncedToGlobal s.heldClosed
    (fun t ht => (h.handles_nonneg t ht).1)
  cases hs with
  | beginSettle hns =>
    have hnsF : s.settling = false := Bool.eq_false_iff.mpr hns
    have ⟨hNextZero, hOtherZero⟩ := h.not_settling_clean hnsF
    have hSumNextZero : sumMap s.heldNext THREADS = 0 := by
      rw [sumMap_eq_listSum]
      exact listSum_zero _ _ (fun t ht => hNextZero t ((Quint.Set.mem_toList t THREADS).mp ht))
    have hNextBankZero : nextBankVal THREADS (s.globalEpoch + 1) s.bankEven s.bankOdd = 0 := by
      unfold nextBankVal
      have hmod := tmod2_succ h.epoch_nonneg
      unfold otherBankVal at hOtherZero
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · have hne : ¬Quint.Int.mod (s.globalEpoch + 1) 2 = 0 := by intro hc; exact hmod.mp hc hev
        simp [hne]; simpa [hev] using hOtherZero
      · have hev' : Quint.Int.mod (s.globalEpoch + 1) 2 = 0 := hmod.mpr hev
        simp [hev']; simpa [hev] using hOtherZero
    have hAtSyncZero : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch (s.globalEpoch + 1) = 0 := by
      unfold atomicSyncedVal
      have hml := h.maxLoader_le
      have hne : ¬(s.atomicOwns = true ∧ s.maxLoaderEpoch = s.globalEpoch + 1) := by
        intro ⟨_, heq⟩; grind
      simp [hne]
    have hDZero : DVal THREADS (s.globalEpoch + 1) s.atomicOwns s.maxLoaderEpoch
        (Quint.Map.mapBy THREADS (fun _ => false)) s.heldClosed s.heldNext s.bankEven s.bankOdd = 0 := by
      unfold DVal
      rw [syncedSum_zero_sync, hAtSyncZero, hSumNextZero, hNextBankZero]
      grind
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · dsimp; have := h.epoch_nonneg; grind
    · intro _; dsimp; have := h.epoch_nonneg; grind
    · dsimp; have := h.maxLoader_le; grind
    · exact h.handles_nonneg
    · intro t ht
      dsimp
      have hw := h.epoch_window t ht
      simp only [hnsF, Bool.false_eq_true, ↓reduceIte] at hw
      split at hw
      · rename_i hact; simp [hact, hw]
      · rename_i hact; simp [hact, hw]
    · intro t ht hact heq
      dsimp at hact heq ⊢
      have hw := h.epoch_window t ht
      simp only [hnsF, hact, Bool.false_eq_true, ↓reduceIte] at hw
      grind
    · intro _ t ht hsync
      dsimp at hsync
      simp [Quint.Map.get_mapBy, ht] at hsync
    · exact h.loadPinned_valid
    · exact h.conservation
    · simp
    · intro _; dsimp; rw [hDZero]; grind
    · intro _ hact
      dsimp at hact
      exfalso
      rcases hact with h1 | h2 | ⟨t, ht, hlp⟩ | h4
      · grind
      · rw [hAtSyncZero] at h2; grind
      · have hEp := h.epoch_nonneg
        have ⟨ha, hle⟩ := h.loadPinned_valid t ht (by grind)
        have hw := h.epoch_window t ht
        simp only [hnsF, ha, Bool.false_eq_true, ↓reduceIte] at hw
        grind
      · rw [syncedSum_zero_sync] at h4; grind
    · exact h.freed_dead

  | finishSettle hset hall =>
    have hEpPos := h.settling_pos hset
    have hModPred := tmod2_pred hEpPos
    have hClosedBank : closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd =
        if Quint.Int.mod s.globalEpoch 2 = 0 then sumMap s.bankOdd THREADS else sumMap s.bankEven THREADS := by
      unfold closedBankVal
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · have hne : ¬Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := by intro hc; exact hModPred.mp hc hev
        simp [hev, hne]
      · have hev' : Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := hModPred.mpr hev
        simp [hev, hev']
    have hSumBoth : sumMap s.bankEven THREADS + sumMap s.bankOdd THREADS =
        closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd +
        nextBankVal THREADS s.globalEpoch s.bankEven s.bankOdd := by
      rw [hClosedBank]; unfold nextBankVal; split <;> grind
    have hNewRc : s.settledRc + closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd =
        (sumMap s.heldClosed THREADS - syncedSum THREADS s.syncedToGlobal s.heldClosed) +
        (if s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch then 1 else 0) +
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd := by
      have hcons := h.conservation
      unfold DVal atomicSyncedVal
      by_cases hao : s.atomicOwns = true <;> by_cases hml : s.maxLoaderEpoch = s.globalEpoch <;> simp [hao, hml] <;> grind
    have hcbEq : closedBankSum th s = closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd := by
      unfold closedBankSum closedBankVal
      dsimp [FieldRepresentation.get, getFrom, readFrom, id]
      simp only [decide_eq_true_eq]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · exact h.epoch_nonneg
    · simp
    · exact h.maxLoader_le
    · intro t ht
      dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg t ht
      simp [zeroMap, Quint.Map.get_mapBy, ht]
      grind
    · intro t ht
      dsimp
      have hw := h.epoch_window t ht
      have ha := hall t ht
      simp only [hset, ↓reduceIte] at hw
      by_cases hact : Quint.Map.get s.active t = true
      · simp only [hact, ↓reduceIte] at hw ⊢
        rcases ha with hna | heq
        · exact absurd hact hna
        · exact heq
      · simp only [hact] at hw ⊢
        exact hw
    · intro t ht _ _; dsimp; simp [Quint.Map.get_mapBy, ht]
    · simp
    · exact h.loadPinned_valid
    · dsimp
      simp only [sumMap_mapBy_add, sumMap_zeroMap, Int.add_zero]
      rw [hcbEq]
      have hcons := h.conservation
      by_cases hce : Quint.Int.mod (s.globalEpoch - 1) 2 = 0
      · simp [hce, sumMap_zeroMap]
        have hcb : closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd = sumMap s.bankEven THREADS := by
          unfold closedBankVal; simp [hce]
        grind
      · simp [hce, sumMap_zeroMap]
        have hcb : closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd = sumMap s.bankOdd THREADS := by
          unfold closedBankVal; simp [hce]
        grind
    · intro _
      dsimp
      refine ⟨fun t ht => by simp [zeroMap, Quint.Map.get_mapBy, ht], ?_⟩
      unfold otherBankVal
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · have hne : ¬Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := by intro hc; exact hModPred.mp hc hev
        simp [hev, hne, sumMap_zeroMap]
      · have hce : Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := hModPred.mpr hev
        simp [hev, hce, sumMap_zeroMap]
    · simp
    · simp
    · intro hfr
      dsimp at hfr ⊢
      simp only [sumMap_mapBy_add, sumMap_zeroMap, Bool.or_eq_true] at hfr ⊢
      rcases hfr with hWasFreed | hDoFree
      · have ⟨hao, hhc, hhn, hlp⟩ := h.freed_dead hWasFreed
        exact ⟨hao, by grind, trivial, hlp⟩
      · have hRcZero : s.settledRc + closedBankVal THREADS s.globalEpoch s.bankEven s.bankOdd = 0 := by
          rw [← hcbEq]
          simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hDoFree
          exact hDoFree.1.1.2
        have hDnn := h.D_nonneg hset
        have hAtLagGe : (if s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch then (1 : Int) else 0) ≥ 0 := by
          split <;> grind
        have hLagZero : sumMap s.heldClosed THREADS - syncedSum THREADS s.syncedToGlobal s.heldClosed = 0 := by grind
        have hAtLagZero : ¬(s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch) := by
          intro hcontra
          have hOne : (if s.atomicOwns = true ∧ s.maxLoaderEpoch ≠ s.globalEpoch then (1 : Int) else 0) = 1 :=
            by simp [hcontra]
          grind
        have hDZero : DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
            s.heldClosed s.heldNext s.bankEven s.bankOdd = 0 := by grind
        have hNoAct : ¬(sumMap s.heldNext THREADS ≥ 1 ∨
            atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 ∨
            (∃ t ∈ THREADS, Quint.Map.get s.loadPinned t = s.globalEpoch) ∨
            syncedSum THREADS s.syncedToGlobal s.heldClosed ≥ 1) := by
          intro hact
          have := h.D_pos hset hact
          grind
        have hNextZ : sumMap s.heldNext THREADS = 0 := by grind
        have hSyncZ : syncedSum THREADS s.syncedToGlobal s.heldClosed = 0 := by grind
        have hClosedZ : sumMap s.heldClosed THREADS = 0 := by grind
        have hAtSyncZ : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch ≠ 1 :=
          fun hc => hNoAct (Or.inr (Or.inl hc))
        have hAoFalse : s.atomicOwns = false := by
          cases hao : s.atomicOwns
          · rfl
          · exfalso
            by_cases hml : s.maxLoaderEpoch = s.globalEpoch
            · apply hAtSyncZ; unfold atomicSyncedVal; simp [hao, hml]
            · exact hAtLagZero ⟨hao, hml⟩
        have hLpNeg : ∀ t ∈ THREADS, Quint.Map.get s.loadPinned t < 0 := by
          intro t ht
          by_contra hge
          have hge' : Quint.Map.get s.loadPinned t ≥ 0 := by grind
          have ⟨hact, hle⟩ := h.loadPinned_valid t ht hge'
          have hEq : Quint.Map.get s.localEpoch t = s.globalEpoch :=
            (hall t ht).resolve_left (by simp [hact])
          exact hNoAct (Or.inr (Or.inr (Or.inl ⟨t, ht, by grind⟩)))
        exact ⟨hAoFalse, by grind, trivial, hLpNeg⟩

  | syncEpoch t ht hlp =>
    have hSyncUpd := syncedSum_put_sync_true THREADS s.syncedToGlobal s.heldClosed t ht
    have hDUpd : DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch
        (Quint.Map.put s.syncedToGlobal t true) s.heldClosed s.heldNext s.bankEven s.bankOdd =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd +
        (if Quint.Map.get s.syncedToGlobal t = true then 0 else Quint.Map.get s.heldClosed t) := by
      unfold DVal; rw [hSyncUpd]; grind
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, h.handles_nonneg, ?_, ?_, ?_, ?_, h.conservation, h.not_settling_clean, ?_, ?_, h.freed_dead⟩
    · intro u hu; dsimp
      by_cases hut : t = u
      · subst hut; simp
      · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact h.epoch_window u hu
    · intro u hu hact heq; dsimp at hact heq ⊢
      by_cases hut : t = u
      · subst hut; simp
      · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hact heq ⊢
        exact h.synced_of_eq u hu hact heq
    · intro hset u hu hsy hact; dsimp at hset hsy hact ⊢
      by_cases hut : t = u
      · subst hut; simp
      · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hsy hact ⊢
        exact h.eq_of_synced hset u hu hsy hact
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : t = u
      · subst hut; grind
      · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact h.loadPinned_valid u hu hge
    · intro hset; dsimp at hset ⊢
      rw [hDUpd]
      have hDnn := h.D_nonneg hset
      have hhc := (h.handles_nonneg t ht).1
      split <;> grind
    · intro hset hact; dsimp at hset hact ⊢
      rw [hDUpd]
      have hDnn := h.D_nonneg hset
      have hhc := (h.handles_nonneg t ht).1
      rcases hact with h1 | h2 | h3 | h4
      · have := h.D_pos hset (Or.inl h1); split <;> grind
      · have := h.D_pos hset (Or.inr (Or.inl h2)); split <;> grind
      · have := h.D_pos hset (Or.inr (Or.inr (Or.inl h3))); split <;> grind
      · rw [hSyncUpd] at h4
        by_cases hst : Quint.Map.get s.syncedToGlobal t = true
        · simp [hst] at h4 ⊢
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
        · simp [hst] at h4 ⊢
          by_cases hpos : Quint.Map.get s.heldClosed t ≥ 1
          · grind
          · have := h.D_pos hset (Or.inr (Or.inr (Or.inr (by grind))))
            grind

  | goQuiescent t ht hact hlp =>
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, h.handles_nonneg, ?_, ?_, ?_, ?_, h.conservation, h.not_settling_clean, h.D_nonneg, h.D_pos, h.freed_dead⟩
    · intro u hu; dsimp
      by_cases hut : t = u
      · subst hut; simp
      · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact h.epoch_window u hu
    · intro u hu ha heq; dsimp at ha heq ⊢
      by_cases hut : t = u
      · subst hut; simp at ha
      · simp only [Quint.Map.get_put, hut, ↓reduceIte] at ha heq
        exact h.synced_of_eq u hu ha heq
    · intro hset u hu hsy ha; dsimp at hset hsy ha ⊢
      by_cases hut : t = u
      · subst hut; simp at ha
      · simp only [Quint.Map.get_put, hut, ↓reduceIte] at ha ⊢
        exact h.eq_of_synced hset u hu hsy ha
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : t = u
      · subst hut; grind
      · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact h.loadPinned_valid u hu hge

  | dropClosed t ht hact hlp hhc =>
    have hw := h.epoch_window t ht
    simp only [hact, ↓reduceIte] at hw
    have hBankSum :
        sumMap (if Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
                then Quint.Map.put s.bankEven t (Quint.Map.get s.bankEven t - 1) else s.bankEven) THREADS +
        sumMap (if ¬Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
                then Quint.Map.put s.bankOdd t (Quint.Map.get s.bankOdd t - 1) else s.bankOdd) THREADS =
        sumMap s.bankEven THREADS + sumMap s.bankOdd THREADS - 1 := by
      by_cases hm : Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
      · simp only [hm, not_true_eq_false, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
      · simp only [hm, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
    have hHeldSum : sumMap (Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t - 1)) THREADS =
        sumMap s.heldClosed THREADS - 1 := by
      rw [sumMap_put _ _ _ _ ht]; grind
    have hSyncHeld := syncedSum_put_held THREADS s.syncedToGlobal s.heldClosed t (Quint.Map.get s.heldClosed t - 1) ht
    have hDEq : s.settling = true →
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          (Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t - 1)) s.heldNext
          (if Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
           then Quint.Map.put s.bankEven t (Quint.Map.get s.bankEven t - 1) else s.bankEven)
          (if ¬Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
           then Quint.Map.put s.bankOdd t (Quint.Map.get s.bankOdd t - 1) else s.bankOdd) =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd := by
      intro hset
      simp only [hset, ↓reduceIte] at hw
      have hEpPos := h.settling_pos hset
      have hModPred := tmod2_pred hEpPos
      unfold DVal nextBankVal
      rw [hSyncHeld]
      rcases hw with heq | hlag
      · have hsy : Quint.Map.get s.syncedToGlobal t = true := h.synced_of_eq t ht hact heq
        simp only [hsy, heq, ↓reduceIte]
        by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
        · simp only [hev, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
        · simp only [hev, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
      · have hnsy : Quint.Map.get s.syncedToGlobal t ≠ true := by
          intro hsy; have := h.eq_of_synced hset t ht hsy hact; grind
        simp only [hnsy, hlag]
        by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
        · have hne : ¬Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := by intro hc; exact hModPred.mp hc hev
          simp [hev, hne]
        · have hce : Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := hModPred.mpr hev
          simp [hev, hce]
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq, h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : t = u
      · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
      · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
    · dsimp; have := h.conservation; grind
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      refine ⟨hnz, ?_⟩
      simp only [hns, Bool.false_eq_true, ↓reduceIte] at hw
      unfold otherBankVal at hoz ⊢
      rw [hw]
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · simp only [hev, ↓reduceIte] at hoz ⊢; exact hoz
      · simp only [hev, ↓reduceIte] at hoz ⊢; exact hoz
    · intro hset; dsimp at hset ⊢; rw [hDEq hset]; exact h.D_nonneg hset
    · intro hset hact'; dsimp at hset hact' ⊢
      rw [hDEq hset]
      rcases hact' with h1 | h2 | h3 | h4
      · exact h.D_pos hset (Or.inl h1)
      · exact h.D_pos hset (Or.inr (Or.inl h2))
      · exact h.D_pos hset (Or.inr (Or.inr (Or.inl h3)))
      · rw [hSyncHeld] at h4
        have : syncedSum THREADS s.syncedToGlobal s.heldClosed ≥ 1 := by split at h4 <;> grind
        exact h.D_pos hset (Or.inr (Or.inr (Or.inr this)))
    · intro hfr; dsimp at hfr
      have ⟨_, hcz, _, _⟩ := h.freed_dead hfr
      have hle := sumMap_ge_get s.heldClosed THREADS (fun u hu => (h.handles_nonneg u hu).1) ht
      grind

  | dropNext t ht hact hset heq hlp hhn =>
    have hBankSum :
        sumMap (if Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
                then Quint.Map.put s.bankEven t (Quint.Map.get s.bankEven t - 1) else s.bankEven) THREADS +
        sumMap (if ¬Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
                then Quint.Map.put s.bankOdd t (Quint.Map.get s.bankOdd t - 1) else s.bankOdd) THREADS =
        sumMap s.bankEven THREADS + sumMap s.bankOdd THREADS - 1 := by
      by_cases hm : Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
      · simp only [hm, not_true_eq_false, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
      · simp only [hm, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
    have hNextSum : sumMap (Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t - 1)) THREADS =
        sumMap s.heldNext THREADS - 1 := by
      rw [sumMap_put _ _ _ _ ht]; grind
    have hDEq :
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed (Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t - 1))
          (if Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
           then Quint.Map.put s.bankEven t (Quint.Map.get s.bankEven t - 1) else s.bankEven)
          (if ¬Quint.Int.mod (Quint.Map.get s.localEpoch t) 2 = 0
           then Quint.Map.put s.bankOdd t (Quint.Map.get s.bankOdd t - 1) else s.bankOdd) =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd := by
      unfold DVal nextBankVal
      rw [hNextSum, heq]
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · simp only [hev, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
      · simp only [hev, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq, h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hut : t = u
      · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
      · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
    · dsimp; have := h.conservation; grind
    · intro hns; dsimp at hns; rw [hset] at hns; cases hns
    · intro _; dsimp; rw [hDEq]; exact h.D_nonneg hset
    · intro _ _; dsimp
      rw [hDEq]
      have hge := sumMap_ge_get s.heldNext THREADS (fun u hu => (h.handles_nonneg u hu).2) ht
      exact h.D_pos hset (Or.inl (by grind))
    · intro hfr; dsimp at hfr
      have ⟨_, _, hnz, _⟩ := h.freed_dead hfr
      have hle := sumMap_ge_get s.heldNext THREADS (fun u hu => (h.handles_nonneg u hu).2) ht
      grind

  | atomicLoadBegin t ht hact hao hlp =>
    have hw := h.epoch_window t ht
    simp only [hact, ↓reduceIte] at hw
    have hEpLe : Quint.Map.get s.localEpoch t ≤ s.globalEpoch := by
      split at hw <;> [rcases hw with heq | hlag; skip] <;> grind
    have hDGe :
        DVal THREADS s.globalEpoch s.atomicOwns
          (if Quint.Map.get s.localEpoch t > s.maxLoaderEpoch
           then Quint.Map.get s.localEpoch t else s.maxLoaderEpoch)
          s.syncedToGlobal s.heldClosed s.heldNext s.bankEven s.bankOdd ≥
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch
          s.syncedToGlobal s.heldClosed s.heldNext s.bankEven s.bankOdd := by
      unfold DVal atomicSyncedVal
      have hml := h.maxLoader_le
      split <;> split <;> grind
    refine ⟨h.epoch_nonneg, h.settling_pos, ?_, h.handles_nonneg, h.epoch_window, h.synced_of_eq, h.eq_of_synced, ?_, h.conservation, h.not_settling_clean, ?_, ?_, ?_⟩
    · dsimp; have := h.maxLoader_le; split <;> grind
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : t = u
      · subst hut; simp [hact]
      · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hge ⊢; exact h.loadPinned_valid u hu hge
    · intro hset; dsimp at hset ⊢; have := h.D_nonneg hset; grind
    · intro hset hact'; dsimp at hset hact' ⊢
      have hDnn := h.D_nonneg hset
      have hml := h.maxLoader_le
      rcases hact' with h1 | h2 | ⟨u, hu, hlp'⟩ | h4
      · have := h.D_pos hset (Or.inl h1); grind
      · by_cases hWas : s.maxLoaderEpoch = s.globalEpoch
        · have hAtWas : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 := by
            unfold atomicSyncedVal; simp [hao, hWas]
          have := h.D_pos hset (Or.inr (Or.inl hAtWas)); grind
        · have hAtWas : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 0 := by
            unfold atomicSyncedVal; simp [hWas]
          unfold DVal at hDnn ⊢
          rw [h2]
          rw [hAtWas] at hDnn
          grind
      · by_cases hut : t = u
        · subst hut
          simp only [Quint.Map.get_put, ↓reduceIte] at hlp'
          by_cases hWas : s.maxLoaderEpoch = s.globalEpoch
          · have hAtWas : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 := by
              unfold atomicSyncedVal; simp [hao, hWas]
            have := h.D_pos hset (Or.inr (Or.inl hAtWas)); grind
          · have hAtWas : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 0 := by
              unfold atomicSyncedVal; simp [hWas]
            have hAtNew : atomicSyncedVal s.atomicOwns
                (if Quint.Map.get s.localEpoch t > s.maxLoaderEpoch
                 then Quint.Map.get s.localEpoch t else s.maxLoaderEpoch) s.globalEpoch = 1 := by
              unfold atomicSyncedVal
              grind
            unfold DVal at hDnn ⊢
            rw [hAtNew]
            rw [hAtWas] at hDnn
            grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hlp'
          have := h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨u, hu, hlp'⟩))); grind
      · have := h.D_pos hset (Or.inr (Or.inr (Or.inr h4))); grind
    · intro hfr; dsimp at hfr; have ⟨haf, _, _, _⟩ := h.freed_dead hfr; rw [hao] at haf; cases haf

  | atomicLoadCommit t ht hact hlp =>
    have ⟨_, hlpEq⟩ := h.loadPinned_valid t ht hlp
    have hw := h.epoch_window t ht
    simp only [hact, ↓reduceIte] at hw
    have hBankSum :
        sumMap (if Quint.Int.mod (Quint.Map.get s.loadPinned t) 2 = 0
                then Quint.Map.put s.bankEven t (Quint.Map.get s.bankEven t + 1) else s.bankEven) THREADS +
        sumMap (if ¬Quint.Int.mod (Quint.Map.get s.loadPinned t) 2 = 0
                then Quint.Map.put s.bankOdd t (Quint.Map.get s.bankOdd t + 1) else s.bankOdd) THREADS =
        sumMap s.bankEven THREADS + sumMap s.bankOdd THREADS + 1 := by
      by_cases hm : Quint.Int.mod (Quint.Map.get s.loadPinned t) 2 = 0
      · simp only [hm, not_true_eq_false, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
      · simp only [hm, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
    have hHeldSum :
        sumMap (if s.settling = true ∧ Quint.Map.get s.loadPinned t = s.globalEpoch then s.heldClosed
                else Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t + 1)) THREADS +
        sumMap (if s.settling = true ∧ Quint.Map.get s.loadPinned t = s.globalEpoch
                then Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t + 1) else s.heldNext) THREADS =
        sumMap s.heldClosed THREADS + sumMap s.heldNext THREADS + 1 := by
      by_cases hin : s.settling = true ∧ Quint.Map.get s.loadPinned t = s.globalEpoch
      · simp [hin, sumMap_put _ _ _ _ ht]; grind
      · simp [hin, sumMap_put _ _ _ _ ht]; grind
    have hDEq : s.settling = true →
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          (if s.settling = true ∧ Quint.Map.get s.loadPinned t = s.globalEpoch then s.heldClosed
           else Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t + 1))
          (if s.settling = true ∧ Quint.Map.get s.loadPinned t = s.globalEpoch
           then Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t + 1) else s.heldNext)
          (if Quint.Int.mod (Quint.Map.get s.loadPinned t) 2 = 0
           then Quint.Map.put s.bankEven t (Quint.Map.get s.bankEven t + 1) else s.bankEven)
          (if ¬Quint.Int.mod (Quint.Map.get s.loadPinned t) 2 = 0
           then Quint.Map.put s.bankOdd t (Quint.Map.get s.bankOdd t + 1) else s.bankOdd) =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd := by
      intro hset
      simp only [hset, ↓reduceIte] at hw
      have hEpPos := h.settling_pos hset
      have hModPred := tmod2_pred hEpPos
      unfold DVal nextBankVal
      rcases hw with heq | hlag
      · have hlpG : Quint.Map.get s.loadPinned t = s.globalEpoch := by grind
        simp only [hset, hlpG, and_self, ↓reduceIte, sumMap_put _ _ _ _ ht]
        by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
        · simp only [hev, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
        · simp only [hev, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
      · have hlpL : Quint.Map.get s.loadPinned t = s.globalEpoch - 1 := by grind
        have hnsy : Quint.Map.get s.syncedToGlobal t ≠ true := by
          intro hsy; have := h.eq_of_synced hset t ht hsy hact; grind
        have hneEp : s.globalEpoch - 1 ≠ s.globalEpoch := by grind
        simp [hset, hlpL, hneEp]
        rw [syncedSum_put_held THREADS s.syncedToGlobal s.heldClosed t (Quint.Map.get s.heldClosed t + 1) ht]
        simp [hnsy]
        by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
        · have hne : ¬Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := by intro hc; exact hModPred.mp hc hev
          simp [hev, hne]
        · have hce : Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := hModPred.mpr hev
          simp [hev, hce]
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq, h.eq_of_synced, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hin : s.settling = true ∧ Quint.Map.get s.loadPinned t = s.globalEpoch
      · simp [hin]
        by_cases hut : t = u
        · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
      · simp [hin]
        by_cases hut : t = u
        · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
    · intro u hu hge; dsimp at hge ⊢
      by_cases hut : t = u
      · subst hut; simp only [Quint.Map.get_put, ↓reduceIte] at hge; grind
      · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hge ⊢; exact h.loadPinned_valid u hu hge
    · dsimp; have := h.conservation; grind
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      simp [hns]
      refine ⟨hnz, ?_⟩
      simp only [hns, Bool.false_eq_true, ↓reduceIte] at hw
      unfold otherBankVal at hoz ⊢
      rw [hlpEq, hw]
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · simp only [hev, ↓reduceIte] at hoz ⊢; exact hoz
      · simp only [hev, ↓reduceIte] at hoz ⊢; exact hoz
    · intro hset; dsimp at hset ⊢; rw [hDEq hset]; exact h.D_nonneg hset
    · intro hset hact'; dsimp at hset hact' ⊢
      rw [hDEq hset]
      by_cases hlpG : Quint.Map.get s.loadPinned t = s.globalEpoch
      · exact h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨t, ht, hlpG⟩)))
      · simp [hset, hlpG] at hact'
        rcases hact' with h1 | h2 | ⟨u, hu, hlp'⟩ | h4
        · exact h.D_pos hset (Or.inl h1)
        · exact h.D_pos hset (Or.inr (Or.inl h2))
        · by_cases hut : t = u
          · subst hut; simp only [Quint.Map.get_put, ↓reduceIte] at hlp'; have := h.epoch_nonneg; grind
          · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hlp'
            exact h.D_pos hset (Or.inr (Or.inr (Or.inl ⟨u, hu, hlp'⟩)))
        · simp only [hset, ↓reduceIte] at hw
          have hnsy : Quint.Map.get s.syncedToGlobal t ≠ true := by
            intro hsy; have := h.eq_of_synced hset t ht hsy hact; grind
          rw [syncedSum_put_held THREADS s.syncedToGlobal s.heldClosed t (Quint.Map.get s.heldClosed t + 1) ht] at h4
          simp [hnsy] at h4
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr; have ⟨_, _, _, hlpNeg⟩ := h.freed_dead hfr; have := hlpNeg t ht; grind

  | atomicSwapOut t ht hao hlp =>
    have hHeldSum :
        sumMap (if s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch then s.heldClosed
                else Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t + 1)) THREADS +
        sumMap (if s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
                then Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t + 1) else s.heldNext) THREADS =
        sumMap s.heldClosed THREADS + sumMap s.heldNext THREADS + 1 := by
      by_cases hms : s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
      · simp [hms, sumMap_put _ _ _ _ ht]; grind
      · simp [hms, sumMap_put _ _ _ _ ht]; grind
    have hDUpd : s.settling = true →
        DVal THREADS s.globalEpoch false s.maxLoaderEpoch
          (if s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch then Quint.Map.put s.syncedToGlobal t true else s.syncedToGlobal)
          (if s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch then s.heldClosed
           else Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t + 1))
          (if s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
           then Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t + 1) else s.heldNext)
          s.bankEven s.bankOdd =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd +
        (if s.maxLoaderEpoch = s.globalEpoch then
           (if Quint.Map.get s.syncedToGlobal t = true then 0 else Quint.Map.get s.heldClosed t)
         else
           (if Quint.Map.get s.syncedToGlobal t = true then 1 else 0)) := by
      intro hset
      unfold DVal atomicSyncedVal
      by_cases hml : s.maxLoaderEpoch = s.globalEpoch
      · simp only [hset, hml, hao, and_self, Bool.false_eq_true, false_and, ↓reduceIte,
          syncedSum_put_sync_true _ _ _ _ ht, sumMap_put _ _ _ _ ht]
        split <;> grind
      · simp only [hset, hml, hao, and_false, Bool.false_eq_true, ↓reduceIte,
          syncedSum_put_held _ _ _ _ _ ht]
        split <;> grind
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hms : s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
      · simp [hms]
        by_cases hut : t = u
        · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
      · simp [hms]
        by_cases hut : t = u
        · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
    · intro u hu; dsimp
      by_cases hms : s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
      · simp [hms]
        by_cases hut : t = u
        · subst hut; simp
        · have hw := h.epoch_window u hu
          simp [hms] at hw
          simp only [Quint.Map.get_put, hut, ↓reduceIte]
          exact hw
      · simp [hms]; exact h.epoch_window u hu
    · intro u hu hact heq; dsimp at hact heq ⊢
      by_cases hms : s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
      · simp [hms] at hact heq ⊢
        by_cases hut : t = u
        · subst hut; simp
        · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hact heq ⊢; exact h.synced_of_eq u hu hact heq
      · simp [hms] at hact heq ⊢; exact h.synced_of_eq u hu hact heq
    · intro hset u hu hsy hact; dsimp at hset hsy hact ⊢
      by_cases hms : s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
      · simp [hms] at hsy hact ⊢
        by_cases hut : t = u
        · subst hut; simp
        · simp only [Quint.Map.get_put, hut, ↓reduceIte] at hsy hact ⊢; exact h.eq_of_synced hset u hu hsy hact
      · simp [hms] at hsy hact ⊢; exact h.eq_of_synced hset u hu hsy hact
    · intro u hu hge; dsimp at hge ⊢
      by_cases hms : s.settling = true ∧ s.maxLoaderEpoch = s.globalEpoch
      · simp [hms]
        by_cases hut : t = u
        · subst hut; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact h.loadPinned_valid u hu hge
      · simp [hms]; exact h.loadPinned_valid u hu hge
    · dsimp
      have hcons := h.conservation
      simp only [hao, ↓reduceIte] at hcons
      grind
    · intro hns; dsimp at hns ⊢
      simp [hns]
      exact h.not_settling_clean hns
    · intro hset; dsimp at hset ⊢
      rw [hDUpd hset]
      have hDnn := h.D_nonneg hset
      have hhc := (h.handles_nonneg t ht).1
      split <;> split <;> grind
    · intro hset hact'; dsimp at hset hact' ⊢
      rw [hDUpd hset]
      have hDnn := h.D_nonneg hset
      have hhc := (h.handles_nonneg t ht).1
      by_cases hml : s.maxLoaderEpoch = s.globalEpoch
      · have hAtWas : atomicSyncedVal s.atomicOwns s.maxLoaderEpoch s.globalEpoch = 1 := by
          unfold atomicSyncedVal; simp [hao, hml]
        have := h.D_pos hset (Or.inr (Or.inl hAtWas))
        simp only [hml, ↓reduceIte]
        split <;> grind
      · simp [hset, hml] at hact' ⊢
        rcases hact' with h1 | h2 | h3 | h4
        · have := h.D_pos hset (Or.inl h1); split <;> grind
        · unfold atomicSyncedVal at h2; simp at h2
        · have := h.D_pos hset (Or.inr (Or.inr (Or.inl h3))); split <;> grind
        · rw [syncedSum_put_held THREADS s.syncedToGlobal s.heldClosed t (Quint.Map.get s.heldClosed t + 1) ht] at h4
          by_cases hsy : Quint.Map.get s.syncedToGlobal t = true
          · simp [hsy]; grind
          · simp [hsy] at h4 ⊢
            exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr; have ⟨haf, _, _, _⟩ := h.freed_dead hfr; rw [hao] at haf; cases haf

  | atomicStoreBack t ht hact hnao hlp hg1 hg2 =>
    have hw := h.epoch_window t ht
    simp only [hact, ↓reduceIte] at hw
    have hEpLe : Quint.Map.get s.localEpoch t ≤ s.globalEpoch := by
      split at hw <;> [rcases hw with heq | hlag; skip] <;> grind
    have hnaoF : s.atomicOwns = false := Bool.eq_false_iff.mpr hnao
    have hHasNext : ¬(Quint.Map.get s.heldClosed t ≥ 1) →
        s.settling = true ∧ Quint.Map.get s.localEpoch t = s.globalEpoch ∧ Quint.Map.get s.heldNext t ≥ 1 := by
      intro hnc
      by_cases hs1 : s.settling = true ∧ Quint.Map.get s.localEpoch t = s.globalEpoch
      · have hsum := hg1 hs1.1 hs1.2
        have ⟨hc0, _⟩ := h.handles_nonneg t ht
        exact ⟨hs1.1, hs1.2, by grind⟩
      · have hge := hg2 (fun hs' heq' => hs1 ⟨hs', heq'⟩)
        grind
    have hHeldSum :
        sumMap (if Quint.Map.get s.heldClosed t ≥ 1
                then Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t - 1) else s.heldClosed) THREADS +
        sumMap (if Quint.Map.get s.heldClosed t ≥ 1 then s.heldNext
                else Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t - 1)) THREADS =
        sumMap s.heldClosed THREADS + sumMap s.heldNext THREADS - 1 := by
      by_cases huc : Quint.Map.get s.heldClosed t ≥ 1
      · simp [huc, sumMap_put _ _ _ _ ht]; grind
      · simp [huc, sumMap_put _ _ _ _ ht]; grind
    have hDEq : s.settling = true →
        DVal THREADS s.globalEpoch true (Quint.Map.get s.localEpoch t) s.syncedToGlobal
          (if Quint.Map.get s.heldClosed t ≥ 1
           then Quint.Map.put s.heldClosed t (Quint.Map.get s.heldClosed t - 1) else s.heldClosed)
          (if Quint.Map.get s.heldClosed t ≥ 1 then s.heldNext
           else Quint.Map.put s.heldNext t (Quint.Map.get s.heldNext t - 1))
          s.bankEven s.bankOdd =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd := by
      intro hset
      simp only [hset, ↓reduceIte] at hw
      unfold DVal atomicSyncedVal
      simp only [hnaoF, Bool.false_eq_true, false_and, true_and, ↓reduceIte]
      by_cases huc : Quint.Map.get s.heldClosed t ≥ 1
      · simp only [huc, ↓reduceIte, syncedSum_put_held _ _ _ _ _ ht]
        rcases hw with heq | hlag
        · have hsy := h.synced_of_eq t ht hact heq
          simp only [hsy, heq, ↓reduceIte]; grind
        · have hnsy : Quint.Map.get s.syncedToGlobal t ≠ true := by
            intro hsy; have := h.eq_of_synced hset t ht hsy hact; grind
          have hne : Quint.Map.get s.localEpoch t ≠ s.globalEpoch := by grind
          simp [hnsy, hne]
      · have ⟨_, heq, _⟩ := hHasNext huc
        simp only [huc, heq, ↓reduceIte, sumMap_put _ _ _ _ ht]; grind
    refine ⟨h.epoch_nonneg, h.settling_pos, hEpLe, ?_, h.epoch_window, h.synced_of_eq, h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases huc : Quint.Map.get s.heldClosed t ≥ 1
      · simp [huc]
        by_cases hut : t = u
        · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
      · have ⟨_, _, hhn⟩ := hHasNext huc
        simp [huc]
        by_cases hut : t = u
        · subst hut; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hut, ↓reduceIte]; exact ⟨hc, hn⟩
    · dsimp
      have hcons := h.conservation
      simp only [hnaoF, Bool.false_eq_true, ↓reduceIte] at hcons
      grind
    · intro hns; dsimp at hns ⊢
      have huc : Quint.Map.get s.heldClosed t ≥ 1 := hg2 (fun hs' => by rw [hns] at hs'; cases hs')
      simp [huc]
      exact h.not_settling_clean hns
    · intro hset; dsimp at hset ⊢; rw [hDEq hset]; exact h.D_nonneg hset
    · intro hset hact'; dsimp at hset hact' ⊢
      rw [hDEq hset]
      by_cases huc : Quint.Map.get s.heldClosed t ≥ 1
      · simp [huc] at hact'
        rcases hact' with h1 | h2 | h3 | h4
        · exact h.D_pos hset (Or.inl h1)
        · unfold atomicSyncedVal at h2
          have heq : Quint.Map.get s.localEpoch t = s.globalEpoch := by
            by_contra hne; simp [hne] at h2
          have hsy := h.synced_of_eq t ht hact heq
          have hge := syncedSum_ge_get THREADS s.syncedToGlobal s.heldClosed
            (fun u hu => (h.handles_nonneg u hu).1) ht hsy
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr (by grind))))
        · exact h.D_pos hset (Or.inr (Or.inr (Or.inl h3)))
        · rw [syncedSum_put_held THREADS s.syncedToGlobal s.heldClosed t (Quint.Map.get s.heldClosed t - 1) ht] at h4
          have : syncedSum THREADS s.syncedToGlobal s.heldClosed ≥ 1 := by split at h4 <;> grind
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr this)))
      · have ⟨_, _, hhn⟩ := hHasNext huc
        have hge := sumMap_ge_get s.heldNext THREADS (fun u hu => (h.handles_nonneg u hu).2) ht
        exact h.D_pos hset (Or.inl (by grind))
    · intro hfr; dsimp at hfr
      have ⟨_, hcz, hnz, _⟩ := h.freed_dead hfr
      by_cases huc : Quint.Map.get s.heldClosed t ≥ 1
      · have := sumMap_ge_get s.heldClosed THREADS (fun u hu => (h.handles_nonneg u hu).1) ht; grind
      · have ⟨_, _, hhn⟩ := hHasNext huc
        have := sumMap_ge_get s.heldNext THREADS (fun u hu => (h.handles_nonneg u hu).2) ht; grind

  | cloneAndSend src dst hsrc hdst hact hlp hg1 hg2 =>
    have hw := h.epoch_window src hsrc
    simp only [hact, ↓reduceIte] at hw
    have hBankSum :
        sumMap (if Quint.Int.mod (Quint.Map.get s.localEpoch src) 2 = 0
                then Quint.Map.put s.bankEven src (Quint.Map.get s.bankEven src + 1) else s.bankEven) THREADS +
        sumMap (if ¬Quint.Int.mod (Quint.Map.get s.localEpoch src) 2 = 0
                then Quint.Map.put s.bankOdd src (Quint.Map.get s.bankOdd src + 1) else s.bankOdd) THREADS =
        sumMap s.bankEven THREADS + sumMap s.bankOdd THREADS + 1 := by
      by_cases hm : Quint.Int.mod (Quint.Map.get s.localEpoch src) 2 = 0
      · simp only [hm, not_true_eq_false, ↓reduceIte, sumMap_put _ _ _ _ hsrc]; grind
      · simp only [hm, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ hsrc]; grind
    have hHeldSum :
        sumMap (if s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch then s.heldClosed
                else Quint.Map.put s.heldClosed dst (Quint.Map.get s.heldClosed dst + 1)) THREADS +
        sumMap (if s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch
                then Quint.Map.put s.heldNext dst (Quint.Map.get s.heldNext dst + 1) else s.heldNext) THREADS =
        sumMap s.heldClosed THREADS + sumMap s.heldNext THREADS + 1 := by
      by_cases hin : s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch
      · simp [hin, sumMap_put _ _ _ _ hdst]; grind
      · simp [hin, sumMap_put _ _ _ _ hdst]; grind
    have hDUpd : s.settling = true →
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          (if s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch then s.heldClosed
           else Quint.Map.put s.heldClosed dst (Quint.Map.get s.heldClosed dst + 1))
          (if s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch
           then Quint.Map.put s.heldNext dst (Quint.Map.get s.heldNext dst + 1) else s.heldNext)
          (if Quint.Int.mod (Quint.Map.get s.localEpoch src) 2 = 0
           then Quint.Map.put s.bankEven src (Quint.Map.get s.bankEven src + 1) else s.bankEven)
          (if ¬Quint.Int.mod (Quint.Map.get s.localEpoch src) 2 = 0
           then Quint.Map.put s.bankOdd src (Quint.Map.get s.bankOdd src + 1) else s.bankOdd) =
        DVal THREADS s.globalEpoch s.atomicOwns s.maxLoaderEpoch s.syncedToGlobal
          s.heldClosed s.heldNext s.bankEven s.bankOdd +
        (if Quint.Map.get s.localEpoch src = s.globalEpoch then 0
         else (if Quint.Map.get s.syncedToGlobal dst = true then 1 else 0)) := by
      intro hset
      simp only [hset, ↓reduceIte] at hw
      have hEpPos := h.settling_pos hset
      have hModPred := tmod2_pred hEpPos
      unfold DVal nextBankVal
      rcases hw with heq | hlag
      · simp only [hset, heq, and_self, ↓reduceIte, sumMap_put _ _ _ _ hdst]
        by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
        · simp only [hev, ↓reduceIte, sumMap_put _ _ _ _ hsrc]; grind
        · simp only [hev, not_false_eq_true, ↓reduceIte, sumMap_put _ _ _ _ hsrc]; grind
      · have hneEp : s.globalEpoch - 1 ≠ s.globalEpoch := by grind
        simp [hset, hlag, hneEp, syncedSum_put_held _ _ _ _ _ hdst]
        by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
        · have hne2 : ¬Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := by intro hc; exact hModPred.mp hc hev
          simp [hev, hne2]; split <;> grind
        · have hce2 : Quint.Int.mod (s.globalEpoch - 1) 2 = 0 := hModPred.mpr hev
          simp [hev, hce2]; split <;> grind
    refine ⟨h.epoch_nonneg, h.settling_pos, h.maxLoader_le, ?_, h.epoch_window, h.synced_of_eq, h.eq_of_synced, h.loadPinned_valid, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu; dsimp
      have ⟨hc, hn⟩ := h.handles_nonneg u hu
      by_cases hin : s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch
      · simp [hin]
        by_cases hdu : dst = u
        · subst hdu; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hdu, ↓reduceIte]; exact ⟨hc, hn⟩
      · simp [hin]
        by_cases hdu : dst = u
        · subst hdu; simp only [Quint.Map.get_put, ↓reduceIte]; grind
        · simp only [Quint.Map.get_put, hdu, ↓reduceIte]; exact ⟨hc, hn⟩
    · dsimp; have := h.conservation; grind
    · intro hns; dsimp at hns ⊢
      have ⟨hnz, hoz⟩ := h.not_settling_clean hns
      simp [hns]
      refine ⟨hnz, ?_⟩
      simp only [hns, Bool.false_eq_true, ↓reduceIte] at hw
      unfold otherBankVal at hoz ⊢
      rw [hw]
      by_cases hev : Quint.Int.mod s.globalEpoch 2 = 0
      · simp only [hev, ↓reduceIte] at hoz ⊢; exact hoz
      · simp only [hev, ↓reduceIte] at hoz ⊢; exact hoz
    · intro hset; dsimp at hset ⊢
      rw [hDUpd hset]
      have hDnn := h.D_nonneg hset
      split <;> [grind; split <;> grind]
    · intro hset hact'; dsimp at hset hact' ⊢
      rw [hDUpd hset]
      have hDnn := h.D_nonneg hset
      by_cases heq : Quint.Map.get s.localEpoch src = s.globalEpoch
      · have hsum := hg1 ⟨hset, heq⟩
        have hsy := h.synced_of_eq src hsrc hact heq
        simp only [heq, ↓reduceIte, Int.add_zero]
        by_cases hhcPos : Quint.Map.get s.heldClosed src ≥ 1
        · have hge := syncedSum_ge_get THREADS s.syncedToGlobal s.heldClosed
            (fun u hu => (h.handles_nonneg u hu).1) hsrc hsy
          exact h.D_pos hset (Or.inr (Or.inr (Or.inr (by grind))))
        · have hhnPos : Quint.Map.get s.heldNext src ≥ 1 := by
            have := (h.handles_nonneg src hsrc).1; grind
          have hge := sumMap_ge_get s.heldNext THREADS (fun u hu => (h.handles_nonneg u hu).2) hsrc
          exact h.D_pos hset (Or.inl (by grind))
      · simp [hset, heq] at hact' ⊢
        rcases hact' with h1 | h2 | h3 | h4
        · have := h.D_pos hset (Or.inl h1); split <;> grind
        · have := h.D_pos hset (Or.inr (Or.inl h2)); split <;> grind
        · have := h.D_pos hset (Or.inr (Or.inr (Or.inl h3))); split <;> grind
        · rw [syncedSum_put_held THREADS s.syncedToGlobal s.heldClosed dst (Quint.Map.get s.heldClosed dst + 1) hdst] at h4
          by_cases hsyd : Quint.Map.get s.syncedToGlobal dst = true
          · simp [hsyd]; grind
          · simp [hsyd] at h4 ⊢
            exact h.D_pos hset (Or.inr (Or.inr (Or.inr h4)))
    · intro hfr; dsimp at hfr
      have ⟨_, hcz, hnz, _⟩ := h.freed_dead hfr
      have h1 := sumMap_ge_get s.heldClosed THREADS (fun u hu => (h.handles_nonneg u hu).1) hsrc
      have h2 := sumMap_ge_get s.heldNext THREADS (fun u hu => (h.handles_nonneg u hu).2) hsrc
      by_cases hin : s.settling = true ∧ Quint.Map.get s.localEpoch src = s.globalEpoch
      · have := hg1 hin; grind
      · have := hg2 (fun hs' heq' => hin ⟨hs', heq'⟩); grind

private theorem inv_reachable {THREADS : Quint.Set String} {th : Theory THREADS}
    {st : State (FieldAbstractType THREADS)}
    (hr : (relationalTransitionSystem THREADS).reachable th st) : Inv THREADS st :=
  reachable_induction (P := fun _ s => Inv THREADS s)
    (fun _ _ _ hi => inv_init hi)
    (fun _ _ _ _ hP hst => inv_step hP hst) th st hr

/-- P1 + P4: No Use-After-Free holds in every reachable state for EVERY finite set of threads. -/
theorem p1_no_uaf_holds : holds% p1_no_uaf := by
  intro THREADS th st hr
  have h := inv_reachable hr
  unfold p1_no_uaf totalHeld anyLoadInFlight
  dsimp [FieldRepresentation.get, getFrom, readFrom, id]
  intro hfr
  have ⟨hao, hcz, hnz, hlp⟩ := h.freed_dead hfr
  refine ⟨⟨by simp [hao], by grind⟩, ?_⟩
  intro hex
  rw [Quint.Set.exists_eq_true] at hex
  rcases hex with ⟨t, ht, hge⟩
  rw [decide_eq_true_eq] at hge
  have := hlp t ht
  grind

/-- P2: Exact Refcount Conservation holds in every reachable state for EVERY finite set of threads. -/
theorem p2_conservation_holds : holds% p2_conservation := by
  intro THREADS th st hr
  have h := inv_reachable hr
  unfold p2_conservation trueHandles totalHeld
  dsimp [FieldRepresentation.get, getFrom, readFrom, id]
  have hcons := h.conservation
  cases hao : st.atomicOwns <;> simp [hao] at hcons ⊢ <;> grind

/-- P3: Double-Buffer Bank Mutual Exclusion (Epoch Window) holds for EVERY finite set of threads. -/
theorem p3_epoch_window_holds : holds% p3_epoch_window := by
  intro THREADS th st hr
  have h := inv_reachable hr
  unfold p3_epoch_window
  dsimp [FieldRepresentation.get, getFrom, readFrom, id]
  intro t ht
  have hw := h.epoch_window t ht
  by_cases ha : Quint.Map.get st.active t = true
  · simp only [ha, ↓reduceIte] at hw
    refine ⟨fun _ => ⟨fun hs => by simp only [hs, ↓reduceIte] at hw; exact hw,
                      fun hns => by simp only [hns] at hw; exact hw⟩,
            fun hna => absurd ha hna⟩
  · simp only [ha] at hw
    exact ⟨fun ha' => absurd ha' ha, fun _ => hw⟩

/-- P2 (Non-negativity): Every thread's handle counts remain non-negative in every reachable state. -/
theorem p2_handles_nonneg_holds : holds% p2_handles_nonneg := by
  intro THREADS th st hr
  have h := inv_reachable hr
  unfold p2_handles_nonneg
  dsimp [FieldRepresentation.get, getFrom, readFrom, id]
  intro t ht
  exact h.handles_nonneg t ht

end spectral_epoch
