// Non-vacuity MUTATION specification: identical to `spectral_epoch.qnt` EXCEPT `atomicSwapOut`
// omits `sync_epoch_seqcst()` (the exact pre-verification bug caught while writing the Lean 4
// inductive invariant). Veil 2.0 MUST reject this module with a 16-state counterexample violating
// `p1_no_uaf` via the 2-hop cross-epoch relay!

module spectral_epoch_buggy_relay {
  pure val THREADS: Set[str] = Set("t1", "t2")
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

  /// BUGGY MUTATION: omits `sync_epoch_seqcst()` after `swap()`, allowing displaced handle
  /// into `heldClosed[t]` even when a concurrent reader pinned `globalEpoch`!
  action atomicSwapOut(t: str): bool = all {
    atomicOwns,
    loadPinned.get(t) == -1,
    atomicOwns' = false,
    heldClosed' = heldClosed.put(t, heldClosed.get(t) + 1),
    globalEpoch' = globalEpoch,
    settling' = settling,
    settledRc' = settledRc,
    zeroSince' = zeroSince,
    freed' = freed,
    maxLoaderEpoch' = maxLoaderEpoch,
    active' = active,
    localEpoch' = localEpoch,
    syncedToGlobal' = syncedToGlobal,
    heldNext' = heldNext,
    loadPinned' = loadPinned,
    bankEven' = bankEven,
    bankOdd' = bankOdd,
  }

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
      dropClosed(t),
      atomicLoadBegin(t),
      atomicLoadCommit(t),
      atomicSwapOut(t),
      atomicStoreBack(t),
    }
  }

  val stateBound =
    globalEpoch <= 3 and totalHeld <= 2 and
    THREADS.forall(t =>
      bankEven.get(t) >= -2 and bankEven.get(t) <= 2 and
      bankOdd.get(t) >= -2 and bankOdd.get(t) <= 2
    )

  invariant p1_no_uaf =
    freed implies (not(atomicOwns) and totalHeld == 0 and not(anyLoadInFlight))
}
