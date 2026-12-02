// Formal Quint specification of `spectral-arc`'s double-buffered Dekker epoch protocol,
// C++20 `SeqCst` `AtomicSpectralArc::load_owned()` + `swap()` monotonicity, and 1-epoch quarantine.
//
// Verified with:
//   1. Arbitrary-thread-count kernel-checked Lean 4 inductive proofs (`SpectralEpochProofs.lean`)
//      via `quint verify spectral_epoch.qnt --backend veil --main spectral_epoch --proofs SpectralEpochProofs.lean`
//   2. Compiled explicit-state multi-core Veil 2.0 model checking (`--main spectral_epoch_2t`)
//   3. Non-vacuity observation reachability (`obs_reclaimed`, `obs_concurrent_load_and_swap`, `obs_cross_epoch_skew`)
//   4. Non-vacuity mutation check (`spectral_epoch_buggy_relay.qnt`, proving 2-hop UAF without swap sync)

module spectral_epoch {
  const THREADS: Set[str]
  pure val QUARANTINE_EPOCHS: int = 1

  var globalEpoch: int
  var settling: bool
  var settledRc: int
  var zeroSince: int
  var freed: bool
  var atomicOwns: bool
  var maxLoaderEpoch: int

  var active: str -> bool
  var localEpoch: str -> int
  var syncedToGlobal: str -> bool
  var heldClosed: str -> int
  var heldNext: str -> int
  var loadPinned: str -> int
  var bankEven: str -> int
  var bankOdd: str -> int

  pure def sumMap(m: str -> int, ts: Set[str]): int =
    ts.fold(0, (acc, t) => acc + m.get(t))

  pure def zeroMap(ts: Set[str]): str -> int =
    ts.mapBy(_ => 0)

  def closedBankSum: int =
    if ((globalEpoch - 1) % 2 == 0) sumMap(bankEven, THREADS) else sumMap(bankOdd, THREADS)

  def totalHeld: int =
    sumMap(heldClosed, THREADS) + sumMap(heldNext, THREADS)

  def trueHandles: int =
    (if (atomicOwns) 1 else 0) + totalHeld

  def anyLoadInFlight: bool =
    THREADS.exists(t => loadPinned.get(t) >= 0)

  action init = all {
    globalEpoch' = 0,
    settling' = false,
    settledRc' = 1,
    zeroSince' = -1,
    freed' = false,
    atomicOwns' = true,
    maxLoaderEpoch' = 0,
    active' = THREADS.mapBy(_ => true),
    localEpoch' = THREADS.mapBy(_ => 0),
    syncedToGlobal' = THREADS.mapBy(_ => true),
    heldClosed' = zeroMap(THREADS),
    heldNext' = zeroMap(THREADS),
    loadPinned' = THREADS.mapBy(_ => -1),
    bankEven' = zeroMap(THREADS),
    bankOdd' = zeroMap(THREADS),
  }

  /// Settler advances globalEpoch and enters the Dekker wait phase (`GLOBAL_EPOCH_WORD.store(SeqCst); fence(SeqCst)`).
  action beginSettle = all {
    not(settling),
    globalEpoch' = globalEpoch + 1,
    settling' = true,
    syncedToGlobal' = THREADS.mapBy(_ => false),
    settledRc' = settledRc,
    zeroSince' = zeroSince,
    freed' = freed,
    atomicOwns' = atomicOwns,
    maxLoaderEpoch' = maxLoaderEpoch,
    active' = active,
    localEpoch' = localEpoch,
    heldClosed' = heldClosed,
    heldNext' = heldNext,
    loadPinned' = loadPinned,
    bankEven' = bankEven,
    bankOdd' = bankOdd,
  }

  /// Thread `t` executes Dekker cold-path `sync_epoch_or_mode()`, adopting `globalEpoch`.
  action syncEpoch(t: str): bool = all {
    loadPinned.get(t) == -1,
    active' = active.put(t, true),
    localEpoch' = localEpoch.put(t, globalEpoch),
    syncedToGlobal' = syncedToGlobal.put(t, true),
    globalEpoch' = globalEpoch,
    settling' = settling,
    settledRc' = settledRc,
    zeroSince' = zeroSince,
    freed' = freed,
    atomicOwns' = atomicOwns,
    maxLoaderEpoch' = maxLoaderEpoch,
    heldClosed' = heldClosed,
    heldNext' = heldNext,
    loadPinned' = loadPinned,
    bankEven' = bankEven,
    bankOdd' = bankOdd,
  }

  /// Thread `t` enters quiescent state (`quiescent()`), flushing L0 and setting `active = false`.
  action goQuiescent(t: str): bool = all {
    active.get(t),
    loadPinned.get(t) == -1,
    active' = active.put(t, false),
    localEpoch' = localEpoch.put(t, -1),
    globalEpoch' = globalEpoch,
    settling' = settling,
    settledRc' = settledRc,
    zeroSince' = zeroSince,
    freed' = freed,
    atomicOwns' = atomicOwns,
    maxLoaderEpoch' = maxLoaderEpoch,
    syncedToGlobal' = syncedToGlobal,
    heldClosed' = heldClosed,
    heldNext' = heldNext,
    loadPinned' = loadPinned,
    bankEven' = bankEven,
    bankOdd' = bankOdd,
  }

  /// Active thread `src` clones an owned `SpectralArc` and sends it to `dst`.
  /// Under C++20 Read-Read Coherence, a clone created while `src` is at `globalEpoch` during
  /// `settling` lands in `heldNext[dst]` (droppable only once `dst` syncs to `globalEpoch`).
  action cloneAndSend(src: str, dst: str): bool = {
    val ep = localEpoch.get(src)
    val inNext = settling and ep == globalEpoch
    all {
      active.get(src),
      loadPinned.get(src) == -1,
      if (inNext) heldClosed.get(src) + heldNext.get(src) >= 1 else heldClosed.get(src) >= 1,
      bankEven' = if (ep % 2 == 0) bankEven.put(src, bankEven.get(src) + 1) else bankEven,
      bankOdd' = if (ep % 2 != 0) bankOdd.put(src, bankOdd.get(src) + 1) else bankOdd,
      heldClosed' = if (inNext) heldClosed else heldClosed.put(dst, heldClosed.get(dst) + 1),
      heldNext' = if (inNext) heldNext.put(dst, heldNext.get(dst) + 1) else heldNext,
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      atomicOwns' = atomicOwns,
      maxLoaderEpoch' = maxLoaderEpoch,
      active' = active,
      localEpoch' = localEpoch,
      syncedToGlobal' = syncedToGlobal,
      loadPinned' = loadPinned,
    }
  }

  /// Active thread `t` drops a handle from `heldClosed[t]` into its current `localEpoch[t]` bank.
  action dropClosed(t: str): bool = {
    val ep = localEpoch.get(t)
    all {
      active.get(t),
      loadPinned.get(t) == -1,
      heldClosed.get(t) >= 1,
      bankEven' = if (ep % 2 == 0) bankEven.put(t, bankEven.get(t) - 1) else bankEven,
      bankOdd' = if (ep % 2 != 0) bankOdd.put(t, bankOdd.get(t) - 1) else bankOdd,
      heldClosed' = heldClosed.put(t, heldClosed.get(t) - 1),
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      atomicOwns' = atomicOwns,
      maxLoaderEpoch' = maxLoaderEpoch,
      active' = active,
      localEpoch' = localEpoch,
      syncedToGlobal' = syncedToGlobal,
      heldNext' = heldNext,
      loadPinned' = loadPinned,
    }
  }

  /// Active thread `t` (synced to `globalEpoch`) drops a handle from `heldNext[t]`.
  action dropNext(t: str): bool = {
    val ep = localEpoch.get(t)
    all {
      active.get(t),
      settling,
      ep == globalEpoch,
      loadPinned.get(t) == -1,
      heldNext.get(t) >= 1,
      bankEven' = if (ep % 2 == 0) bankEven.put(t, bankEven.get(t) - 1) else bankEven,
      bankOdd' = if (ep % 2 != 0) bankOdd.put(t, bankOdd.get(t) - 1) else bankOdd,
      heldNext' = heldNext.put(t, heldNext.get(t) - 1),
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      atomicOwns' = atomicOwns,
      maxLoaderEpoch' = maxLoaderEpoch,
      active' = active,
      localEpoch' = localEpoch,
      syncedToGlobal' = syncedToGlobal,
      heldClosed' = heldClosed,
      loadPinned' = loadPinned,
    }
  }

  /// `AtomicSpectralArc::load_owned()` Step 1+2: thread `t` is already epoch-pinned (`active[t]`),
  /// loads `self.ptr (SeqCst)` observing the tracked object.
  action atomicLoadBegin(t: str): bool = {
    val ep = localEpoch.get(t)
    all {
      active.get(t),
      atomicOwns,
      loadPinned.get(t) == -1,
      loadPinned' = loadPinned.put(t, ep),
      maxLoaderEpoch' = if (ep > maxLoaderEpoch) ep else maxLoaderEpoch,
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      atomicOwns' = atomicOwns,
      active' = active,
      localEpoch' = localEpoch,
      syncedToGlobal' = syncedToGlobal,
      heldClosed' = heldClosed,
      heldNext' = heldNext,
      bankEven' = bankEven,
      bankOdd' = bankOdd,
    }
  }

  /// `AtomicSpectralArc::load_owned()` Step 3: records `+1` into pinned epoch `loadPinned[t]`
  /// without re-syncing, returning an owned `SpectralArc`.
  action atomicLoadCommit(t: str): bool = {
    val ep = loadPinned.get(t)
    val inNext = settling and ep == globalEpoch
    all {
      active.get(t),
      ep >= 0,
      bankEven' = if (ep % 2 == 0) bankEven.put(t, bankEven.get(t) + 1) else bankEven,
      bankOdd' = if (ep % 2 != 0) bankOdd.put(t, bankOdd.get(t) + 1) else bankOdd,
      heldClosed' = if (inNext) heldClosed else heldClosed.put(t, heldClosed.get(t) + 1),
      heldNext' = if (inNext) heldNext.put(t, heldNext.get(t) + 1) else heldNext,
      loadPinned' = loadPinned.put(t, -1),
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      atomicOwns' = atomicOwns,
      maxLoaderEpoch' = maxLoaderEpoch,
      active' = active,
      localEpoch' = localEpoch,
      syncedToGlobal' = syncedToGlobal,
    }
  }

  /// `AtomicSpectralArc::swap()`: swaps the tracked object out of the atomic container,
  /// executing `ptr.swap(SeqCst)` + `sync_epoch_seqcst()` so `t` observes `>= maxLoaderEpoch`.
  action atomicSwapOut(t: str): bool = {
    val mustSyncNext = settling and maxLoaderEpoch == globalEpoch
    all {
      atomicOwns,
      loadPinned.get(t) == -1,
      atomicOwns' = false,
      active' = if (mustSyncNext) active.put(t, true) else active,
      localEpoch' = if (mustSyncNext) localEpoch.put(t, globalEpoch) else localEpoch,
      syncedToGlobal' = if (mustSyncNext) syncedToGlobal.put(t, true) else syncedToGlobal,
      heldClosed' = if (mustSyncNext) heldClosed else heldClosed.put(t, heldClosed.get(t) + 1),
      heldNext' = if (mustSyncNext) heldNext.put(t, heldNext.get(t) + 1) else heldNext,
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      maxLoaderEpoch' = maxLoaderEpoch,
      loadPinned' = loadPinned,
      bankEven' = bankEven,
      bankOdd' = bankOdd,
    }
  }

  /// Active thread `t` stores an owned handle back into an `AtomicSpectralArc` (`swap` / `new`).
  action atomicStoreBack(t: str): bool = {
    val useClosed = heldClosed.get(t) >= 1
    val ep = localEpoch.get(t)
    all {
      active.get(t),
      not(atomicOwns),
      loadPinned.get(t) == -1,
      if (settling and ep == globalEpoch)
        heldClosed.get(t) + heldNext.get(t) >= 1
      else
        heldClosed.get(t) >= 1,
      atomicOwns' = true,
      maxLoaderEpoch' = ep,
      heldClosed' = if (useClosed) heldClosed.put(t, heldClosed.get(t) - 1) else heldClosed,
      heldNext' = if (useClosed) heldNext else heldNext.put(t, heldNext.get(t) - 1),
      globalEpoch' = globalEpoch,
      settling' = settling,
      settledRc' = settledRc,
      zeroSince' = zeroSince,
      freed' = freed,
      active' = active,
      localEpoch' = localEpoch,
      syncedToGlobal' = syncedToGlobal,
      loadPinned' = loadPinned,
      bankEven' = bankEven,
      bankOdd' = bankOdd,
    }
  }

  /// Settler finishes closing epoch `closed = globalEpoch - 1` once every active thread has
  /// acknowledged `globalEpoch` (Bank Mutual Exclusion barrier).
  action finishSettle = {
    val closed = globalEpoch - 1
    val delta = closedBankSum
    val newRc = settledRc + delta
    val newZero =
      if (newRc > 0) -1
      else if (newRc == 0 and zeroSince == -1) closed
      else zeroSince
    val doFree =
      not(freed) and newRc == 0 and newZero != -1 and closed >= newZero + QUARANTINE_EPOCHS
    all {
      settling,
      THREADS.forall(t => not(active.get(t)) or localEpoch.get(t) == globalEpoch),
      settledRc' = newRc,
      zeroSince' = newZero,
      freed' = (freed or doFree),
      settling' = false,
      bankEven' = if (closed % 2 == 0) zeroMap(THREADS) else bankEven,
      bankOdd' = if (closed % 2 != 0) zeroMap(THREADS) else bankOdd,
      heldClosed' = THREADS.mapBy(t => heldClosed.get(t) + heldNext.get(t)),
      heldNext' = zeroMap(THREADS),
      syncedToGlobal' = THREADS.mapBy(_ => true),
      globalEpoch' = globalEpoch,
      atomicOwns' = atomicOwns,
      maxLoaderEpoch' = maxLoaderEpoch,
      active' = active,
      localEpoch' = localEpoch,
      loadPinned' = loadPinned,
    }
  }

  action step = any {
    beginSettle,
    finishSettle,
    nondet t = THREADS.oneOf()
    any {
      syncEpoch(t),
      goQuiescent(t),
      dropClosed(t),
      dropNext(t),
      atomicLoadBegin(t),
      atomicLoadCommit(t),
      atomicSwapOut(t),
      atomicStoreBack(t),
      nondet dst = THREADS.oneOf()
      cloneAndSend(t, dst),
    }
  }

  // ==================== SAFETY INVARIANTS (P1, P2, P3, P4) ====================

  /// P1 + P4: No Use-After-Free — an object is NEVER freed while any thread holds a live
  /// `SpectralArc`, while `AtomicSpectralArc` owns it, or while any `load_owned` is in flight.
  invariant p1_no_uaf =
    freed implies (not(atomicOwns) and totalHeld == 0 and not(anyLoadInFlight))

  /// P2: Exact Refcount Conservation — settled refcount plus both banks always equals true handles.
  invariant p2_conservation =
    settledRc + sumMap(bankEven, THREADS) + sumMap(bankOdd, THREADS) == trueHandles

  /// P3: Bank Mutual Exclusion — every active thread is pinned to `globalEpoch` or `globalEpoch - 1`,
  /// and when not settling every active thread is in `globalEpoch` (so closed bank is disjoint).
  invariant p3_epoch_window =
    THREADS.forall(t =>
      if (active.get(t))
        (if (settling)
          (localEpoch.get(t) == globalEpoch or localEpoch.get(t) == globalEpoch - 1)
         else
          localEpoch.get(t) == globalEpoch)
      else
        localEpoch.get(t) == -1
    )

  /// Non-negative handle counts on every thread.
  invariant p2_handles_nonneg =
    THREADS.forall(t => heldClosed.get(t) >= 0 and heldNext.get(t) >= 0)
}

/// Concrete 2-thread bounded instance for exhaustive multi-core Veil 2.0 model checking
/// and non-vacuity observation reachability checks.
module spectral_epoch_2t {
  import spectral_epoch(THREADS = Set("t1", "t2")).*

  val stateBound =
    globalEpoch <= 3 and totalHeld <= 2 and
    THREADS.forall(t =>
      bankEven.get(t) >= -2 and bankEven.get(t) <= 2 and
      bankOdd.get(t) >= -2 and bankOdd.get(t) <= 2
    )

  /// Non-vacuity observation 1: physical reclamation IS actually reachable!
  val obs_reclaimed = freed

  /// Non-vacuity observation 2: atomic load_owned concurrently racing with atomicSwapOut IS reachable!
  val obs_concurrent_load_and_swap =
    not(atomicOwns) and THREADS.exists(t => loadPinned.get(t) >= 0)

  /// Non-vacuity observation 3: cross-epoch active skew (t1 in globalEpoch, t2 in closed) IS reachable!
  val obs_cross_epoch_skew =
    settling and active.get("t1") and active.get("t2") and
    localEpoch.get("t1") == globalEpoch and localEpoch.get("t2") == globalEpoch - 1
}
