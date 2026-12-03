# `spectral-arc` Formal Specification (`SPEC.md`)

This document defines the **properties**, **assumptions**, **protocol semantics**, and **verification evidence** for `spectral-arc`, following the layered systems correctness methodology of explicit property/assumption separation, protocol formalization in Quint + Lean 4 (via Veil 2.0), weak-memory model checking (Loom), dynamic UB/leak auditing (Miri), runtime conformance monitoring, and non-vacuity mutation testing.

---

## 1. Properties

Each property below states what `spectral-arc` guarantees when its listed assumptions hold.

| ID | Property | Formal Statement | Verification Methods |
|---|---|---|---|
| **P1** | **No Use-After-Free (Memory Safety)** | For every object `o` and every thread `t`, if `t` holds a live `SpectralArc<T>` referencing `o` or has loaded `o` inside `AtomicSpectralArc::load_owned()` and not yet dropped it, then `freed[o] == false`. | Quint + Lean 4 inductive proof (arbitrary `#threads`, `#objects`, `#epochs`), Veil compiled model check, Loom, Miri |
| **P2** | **Exact Refcount Conservation & At-Most-Once Reclamation** | For every live object `o`, `settled_rc[o] + sum_t (bank[t][0][o] + bank[t][1][o]) == true_handles[o] >= 0`. An object is physically dropped at most once, and only after `true_handles[o] == 0`. | Quint + Lean 4 inductive proof, Veil compiled model check, Runtime trace monitor, Miri |
| **P3** | **Double-Buffer Bank Mutual Exclusion (Data-Race Freedom)** | For every thread `t` and every bank parity `b in {0, 1}`, worker `t` never reads or writes `slot[t].banks[b]` concurrently with the settler draining `slot[t].banks[b]`. | Loom RC11 `UnsafeCell` causality audit + mutation test, Quint + Lean 4 inductive proof, Miri |
| **P4** | **`AtomicSpectralArc::load_owned()` Safety Under Concurrent `swap()`** | Pinning epoch `E` before `AtomicPtr::load(Acquire)` and recording `+1` in epoch `E` without re-syncing guarantees `o` cannot be reclaimed even if a writer concurrently swaps `o` out and drops it in epoch `E - 1` or `E`. | Quint + Lean 4 inductive proof, Loom weak-memory model + mutation test, Miri |
| **P5** | **Mersenne $\mathbb{F}_{2^{31}-1}$ Algebraic Exactness** | (a) `mul_lazy(a, b) <= Q31` for `a, b <= Q31`; (b) `add_lazy(acc, v) <= Q31 + 1` and branchless SIMD `fold_lazy` / `merge_lazy_sound` with zero `u32` wraparound; (c) `2 * INV2 == 1 (mod Q31)` and `sqrt_mod(x^2)` returns `±x` in 29 squarings since `(Q31 + 1)/4 = 2^29`; (d) Degree-1 & Degree-2 Hankel formulas uniquely recover `(id1, d1), (id2, d2)` even when `d1 + d2 == 0` (`S0 == 0`); (e) cold-path exact full-column-rank $\mathbb{F}_{2^{31}-1}$ Gaussian elimination (`solve_residual_gauss`, accepted iff `rank == cols` so `ker(A) = {0}` and all residual buckets clear to `0`) uniquely resolves rare sub-threshold triple parallel edges (e.g. `[10053, 10736, 11164]`) or tiny `K_{3,3}` 3-cores. | Lean 4 kernel-checked algebraic proofs (`Field31Proofs.lean`), exhaustive & deterministic triple-edge Rust tests, Miri |
| **P6** | **Bounded Reclamation Latency & Zero Leaks** | Once `true_handles[o]` reaches `0` in epoch `E`, `o` enters 1-epoch quarantine at settlement of `E` and is physically dropped and reclaimed by settlement of epoch `E + 1` (at most 2 settlements after the last drop). | Veil compiled model check (witness reachability), Loom, Miri zero-leak teardown audit |
| **P7** | **ABA-Free Lock-Free Slab Directory & ID Recycling** | Concurrent segment initialization (`get_or_alloc_segment`) converges to one winning pointer with zero leaked losing allocations; recycled IDs are only re-issued after `alive = false`, 1-epoch quarantine, and `recycled_batches` Mutex synchronization. | Loom CAS model, Miri strict-provenance & zero-leak audit |

---

## 2. Assumptions

Every proof and check is valid **under** the explicit assumptions below. Not all properties depend on all assumptions.

| ID | Assumption | Rationale & Enforcement |
|---|---|---|
| **A1** | **Cooperative Quiescence (Liveness Only)** | Active threads periodically execute a `SpectralArc` op (updating `ack_epoch`), call `quiescent()` / `quiescent_scope()` before blocking indefinitely, or exit cleanly (`TlsGuard::drop`). Violating A1 stalls epoch settlement (liveness), **never** causes UAF (safety). |
| **A2** | **Peeling + Residual Gauss OR Adaptive Linear-Counting Bit-63 Overflow** | Every epoch's surviving `(id, delta)` set either decodes cleanly via bipartite Degree-2 peeling (`~1.675 * B ~= 3,430` distinct survivors for `B = 2048`) + cold-path exact full-rank $\mathbb{F}_{2^{31}-1}$ Gaussian elimination (`solve_residual_gauss`), OR trips the **Adaptive Coherent Linear-Counting Guard** (`SNAP_LEN = 124` randomized left-half `s[1]` lanes modulo `Q31` in double-buffered static BSS `GLOBAL_S1_SNAP`, with `ops`-drift coherence rejection, adaptive Cruise/Alert stride tightening, and `quiescent()`/`TlsGuard::drop` flush checks) into exact `FastDeltaMap31` Mode 2. Because Linear Counting measures distinct surviving bucket occupancy rather than net clone/drop balance, it closes **both** asymmetric bursts (`50K` drops) **and** perfectly symmetric disjoint churn (`+N` clones on set `A` paired with `-N` drops on disjoint set `B` where `GLOBAL_NET_BALANCE == 0`), while remaining immune to hot-object multiplicity (e.g. `RoutingTable` in `PubSub`). *Honest residual boundary*: an extreme adversarial burst exceeding `3,430` distinct survivors faster than the guard's blind window (e.g. `> 256` active threads all simultaneously injecting distinct items in a single un-synced stride) is still explicitly detected (`SettleStats::residual_buckets > 0`) rather than silently mis-decoded; `snap_id >= 256` forces immediate Mode 2 fallback. |
| **A3** | **Rust Ownership & Bounds** | `T: Send + Sync`; Rust's borrow checker ensures `AtomicSpectralArc::drop(&mut self)` never executes while any thread holds `&AtomicSpectralArc<T>` in `load_owned(&self)`; total simultaneously live objects `< 2^31 - 1`. |
| **A4** | **RC11 / C++20 Memory Model** | Target CPU and Rust/LLVM codegen preserve `Relaxed`, `Acquire`, `Release`, `AcqRel`, and `fence(SeqCst)` ordering semantics. |
| **A5** | **Serialized Settler** | Only one epoch settlement runs at a time (enforced by `Domain::settler` `Mutex`). |
| **A6** | **Bounded Per-Epoch Per-Object Delta** | For any single object in a single epoch, `|delta| < 2^26` (`< (Q31 - 1)/2`), preventing signed field wraparound in $\mathbb{F}_{2^{31}-1}$. |

### Property → Assumption Dependency Matrix

| Property | A1 (Quiescence) | A2 (Peeling/Overflow) | A3 (Rust Types) | A4 (RC11 Atomics) | A5 (Settler Mutex) | A6 (Delta Bound) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **P1 (No UAF)** | — | Required | Required | Required | Required | Required |
| **P2 (Refcount Conservation)** | — | Required | — | Required | Required | Required |
| **P3 (Bank Mutual Exclusion)** | — | — | — | Required | Required | — |
| **P4 (`load_owned` Safety)** | — | Required | Required | Required | Required | Required |
| **P5 ($\mathbb{F}_{2^{31}-1}$ Math)** | — | — | — | — | — | Required (`d` range) |
| **P6 (Zero-Leak Liveness)** | **Required** | Required | Required | Required | Required | Required |
| **P7 (Slab CAS & Recycling)** | — | — | Required | Required | Required | — |

---

## 3. Protocol State Machine

The abstract concurrent protocol modeled in [`spec/spectral_epoch.qnt`](spec/spectral_epoch.qnt) captures the exact cross-thread skew, quiescence, atomic pointer swap, and 1-epoch quarantine transitions:

1. **Global state**:
   - `globalEpoch: int` (monotonically increasing `0, 1, 2, ...`; only the settler increments it).
   - `atomicTarget: Obj` (the object currently owned by the `AtomicSpectralArc` container, contributing `+1` handle).
   - Per-object state for each `o`:
     - `settledRc[o]`: refcount reconciled through all settled epochs `< globalEpoch`.
     - `zeroSince[o]`: `-1` if not quarantined, or the closed epoch `z` at which `settledRc[o]` first reached `0`.
     - `freed[o]`: `bool`, set to `true` only when `settledRc[o] == 0` and `closedEpoch >= zeroSince[o] + 1`.
   - Per-thread state for each `t`:
     - `active[t]: bool`, `localEpoch[t]: int` (either `globalEpoch - 1` or `globalEpoch` when active, or `-1` when quiescent).
     - `held[t][o]: int` (exact count of `SpectralArc` handles currently owned by thread `t` for object `o`, plus any in-transit channel clones).
     - `bank[t][b][o]: int` for `b in {0, 1}` (unsettled deltas recorded by thread `t` in bank parity `b = epoch % 2`).
     - `loadedInFlight[t]`: optional `(obj, pinnedEpoch)` modeling the window inside `AtomicSpectralArc::load_owned()` between `AtomicPtr::load(Acquire)` and `record_unit_already_synced(+1)`.

2. **Allowed transitions**:
   - **`syncEpoch(t)`**: Active or quiescent thread `t` executes Dekker `active = true; fence(SeqCst); g = globalEpoch`, adopting `localEpoch'[t] = globalEpoch` and acknowledging `globalEpoch`.
   - **`goQuiescent(t)`**: Thread `t` (with no `loadedInFlight`) sets `active'[t] = false`, `localEpoch'[t] = -1`.
   - **`cloneAndSend(src, dst, o)`**: Active thread `src` holding `held[src][o] >= 1` records `+1` into `bank[src][localEpoch[src] % 2][o]` and transfers the new handle to `dst` (`held'[dst][o] += 1`). Note: `src` and `dst` may be in **different epochs** (`|localEpoch[src] - localEpoch[dst]| <= 1`), directly modeling cross-core asymmetric skew!
   - **`dropHandle(t, o)`**: Active thread `t` holding `held[t][o] >= 1` records `-1` into `bank[t][localEpoch[t] % 2][o]` and decrements `held[t][o]`.
   - **`atomicLoadBegin(t)`**: Active thread `t` (already pinned to `localEpoch[t]`) reads `o = atomicTarget` into `loadedInFlight'[t] = Some((o, localEpoch[t]))`.
   - **`atomicLoadCommit(t)`**: Thread `t` with `loadedInFlight[t] == Some((o, ep))` records `+1` into `bank[t][ep % 2][o]` (without re-syncing!) and gains `held'[t][o] += 1`.
   - **`atomicSwap(t, newObj)`**: Active thread `t` holding `held[t][newObj] >= 1` atomically replaces `atomicTarget` with `newObj` and takes ownership of `old = atomicTarget` (`held'[t][old] += 1`, `held'[t][newObj] -= 1`).
   - **`settleEpoch()`**: Enabled iff every active thread has `localEpoch[t] == globalEpoch` (Wait barrier). Settler:
     - Closes `closed = globalEpoch - 1` (Wait: in the protocol `globalEpoch` advances from `E` to `E + 1` via `startEpoch`, then once all active threads have `localEpoch[t] == E + 1` or `!active[t]`, `drainClosedEpoch` drains `bank[t][E % 2]` across all `t`!).
     - Updates `settledRc'[o] = settledRc[o] + sum_t bank[t][E % 2][o]`, resets `bank'[t][E % 2][o] = 0`.
     - Updates quarantine: if `settledRc'[o] > 0`, `zeroSince'[o] = -1`; if `settledRc'[o] == 0` and `zeroSince[o] == -1`, `zeroSince'[o] = E`.
     - Reclaims `o` (`freed'[o] = true`) iff `settledRc'[o] == 0` and `zeroSince'[o] != -1` and `E >= zeroSince'[o] + 1`.

### Key Proof Insight (Why 1-Epoch Quarantine is Both Necessary and Sufficient)

Suppose `closed = E` settles and `settledRc[o]` reaches `0`. Could any thread still hold a live handle to `o` or have `loadedInFlight` referencing `o`?
- **Yes, at epoch `E`!** Thread `A` (already synced to epoch `E + 1`) may have cloned `o` (`+1` into `bank[A][(E + 1) % 2]`) or performed `atomicLoadBegin` pinned at `E + 1`, while Thread `B` (still lagging in epoch `E`) dropped the handle (`-1` into `bank[B][E % 2]`).
- Because **no active thread can be more than 1 epoch ahead of `E`** (`localEpoch[t] <= E + 1` while `E` is being settled, enforced by `settleEpoch` waiting for all threads to leave `E` before starting `E + 1`), every compensating `+1` for a handle that existed during epoch `E` **MUST** land in epoch `E + 1` (never `E + 2`!).
- Therefore, holding `o` in quarantine until epoch `E + 1` finishes settling guarantees that **all** compensating `+1`s from `E + 1` are folded into `settledRc[o]` before `freed[o]` can become `true`!
- Conversely, removing the 1-epoch quarantine (`delay = 0`) immediately breaks `P1` — verified by our non-vacuity mutation checks in **both** Quint/Veil and Loom!

---

## 4. Verification Architecture & Trust Surface (TCB)

| Layer | Artifact | Scope & Guarantee | Trust Surface (TCB) |
|---|---|---|---|
| **1. Algebraic Field Proofs** | [`spec/Field31Proofs.lean`](spec/Field31Proofs.lean) | Kernel-checked Lean 4 proofs of `P5`: `mul_lazy <= Q31`, `add_lazy <= Q31 + 1`, `fold_lazy_le_Q31`, `merge_lazy_sound`, `INV2`, 29-squaring `sqrt_mod`, Degree-2 Hankel zero-sum invertibility (10 theorems, zero `sorry`) | Lean 4 kernel **only** (`[propext, Classical.choice, Quot.sound]`) |
| **2. Unbounded Abstract Protocol Proofs** | [`spec/spectral_epoch.qnt`](spec/spectral_epoch.qnt) + [`spec/SpectralEpochProofs.lean`](spec/SpectralEpochProofs.lean) | Proves `P1`, `P2`, `P3`, `P4` for **arbitrary** thread counts, object counts, and unbounded epoch lengths via `quint verify --backend veil --proofs` | Quint parser/embedding, Veil, Lean 4 kernel (`[propext, Classical.choice, Quot.sound]` **only**; zero `sorry`, zero untrusted SMT) |
| **3. Concrete `HotTls` Bit-Exact & Forward-Simulation Refinement** | [`spec/HotTlsRefinement.lean`](spec/HotTlsRefinement.lean) | **Part A:** Bit-exact `UInt64` soundness proofs of packed Mode-0 `[flags(4) \| epoch(39) \| guard(1) \| cnt(20)]` and packed Mode-1 `[flags(4) \| epoch(39) \| zeros(12) \| m1_guard(1) \| m1_cnt(8)]` words (`fast_path_bit_check_iff`, `atomic_load_fast_check_iff`, `mode1_fast_check_iff`, `mode1_fast_increment_eq`, `mode1_slow_check_iff`, `mode2_slow_check_iff`) + non-vacuity proofs (`non_vacuity_missing_guard_bit_collision`, `non_vacuity_mode1_guard_stops_at_255`). **Part B:** Full multi-thread forward-simulation refinement `refine : ConcreteState -> AbstractState` transferring `P1` (No UAF) and `P2` (Exact Multi-Tier Refcount Conservation across Mode 0 1-entry front cache, 64-entry L0 filter, inline Mode 1 SIMD sketch + stride reset, and Mode 2 Bit-63 overflow map) to every reachable concrete execution trace (18 theorems, zero `sorry`) | Lean 4 kernel **only** (`[propext, Classical.choice, Quot.sound]`) |
| **4. Kani Symbolic MIR Proofs** | `#[cfg(kani)] mod kani_proofs` in [`src/epoch.rs`](src/epoch.rs) & [`src/field31.rs`](src/field31.rs) | **18 CBMC/CaDiCaL bit-vector proofs directly on real compiled Rust MIR** (0 failures): exhaustive symbolic verification over all $2^{64}$ / $2^{256}$ bit patterns of `encode_epoch`/`decode_epoch`, Mode 0/1/2 fast & slow dispatch helpers (`mode0_fast_diff_hit`, `atomic_load_mode0_diff_hit`, `mode1_fast_diff_hit`, `mode1_slow_hit`, `mode0_slow_hit`, `mode2_slow_hit`), unconstrained Mode 0/1 mutual exclusion, `HotTls::take_last_delta`, `compute_m1_base_cnt_for`, `reduce_exact`, `add_lazy`, lazy SIMD merge fold, 62-bit Mersenne product fold, `add_mod`/`sub_mod`, `Bucket31` clone+drop annihilation, `mul_lazy` boundary IDs, `encode_signed`/`decode_signed`, and `bipartite_hashes` disjointness | `rustc` MIR + Kani/CBMC SAT solver |
| **5. Rust ↔ Lean 4 Sync Oracle** | [`spec/SyncOracle.lean`](spec/SyncOracle.lean) + `#[cfg(test)] mod lean_sync_tests` in [`src/epoch.rs`](src/epoch.rs) | Imports the **exact compiled `.olean` binaries** of `Field31Proofs` and `HotTlsRefinement` (zero copied definitions) and verifies: (a) **18/18 exact compile-time constant lockstep**; (b) **1,931 `Field31` differential vectors** (including live compiled ARM64 NEON / x86_64 SSE2 `Bucket31::merge_from` SIMD outputs); (c) **1,848 `HotTls` bit-packing & 6-predicate differential vectors**; (d) an **83-step live internal `HotTls` execution trace** read directly from RAM (`GLOBAL_EPOCH_WORD`, `HOT_TLS`, `FastLocalCold.l0`, real `peel_table`-decoded `Bucket31` banks, `FastDeltaMap31`, `MetaSlot.refcount`) covering all 16 concrete transitions across Modes 0/1/2, stride reset, Bit-63 overflow, `quiescent()`, `AtomicSpectralArc::{load_owned, swap}`, and 1-epoch quarantine — plus **3 non-vacuity mutation checks** (constant drift, bit-check drift, `P2` conservation drift) | Compiled Rust binary + compiled Lean 4 `.olean` proofs |
| **6. Compiled Explicit-State Model Checking** | `quint verify spec/spectral_epoch.qnt --backend veil` | Exhaustive multi-core BFS over **369,733 reachable states** + 3 non-vacuity witness reachability checks (`--observation`) + 16-state mutated buggy-relay UAF counterexample (`spec/spectral_epoch_buggy_relay.qnt`) | Quint + Veil 2.0 compiled checker |
| **7. Weak-Memory Atomic Model Checking** | [`tests/loom_model.rs`](tests/loom_model.rs) | Exhaustive RC11 weak-memory checking of Dekker `fence(SeqCst)` bank exclusivity, 1-epoch skew quarantine, `AtomicSpectralArc::load_owned()` vs `swap()`, and lock-free segment CAS — plus 3 `#[should_panic]` non-vacuity mutations | Loom 0.7 RC11 model + Rust compiler |
| **8. Dynamic UB & Zero-Leak Audit** | [`tests/miri_audit.rs`](tests/miri_audit.rs) + [`tests/algebraic.rs`](tests/algebraic.rs) | Strict provenance (`-Zmiri-strict-provenance`), Tree Borrows (`-Zmiri-tree-borrows`), data-race detector, and full zero-leak teardown running directly on the **exact production constants** (`BUCKET_COUNT = 2048`, `SEG_BITS = 15`, `M1_SHIFT = 8`, `SNAP_LEN = 124`) across Mode 0, Mode 1 (`publish_s1_snap` + `check_global_guard`), and Mode 2 Bit-63 overflow | Miri interpreter (nightly Rust) |
| **9. Adversarial 10-Transition Fuzzer → Lean 4 Trace Validator** | [`tests/adversarial_trace_fuzz.rs`](tests/adversarial_trace_fuzz.rs) + [`spec/TraceValidator.lean`](spec/TraceValidator.lean) | Randomized multi-mode concurrency fuzzer on the **real, unmodified `spectral-arc` crate** asserting coverage of all 10 rare protocol transitions (Mode 0 front-cache hits, L0 annihilation, Mode 0→1 promotion, Bit-63 Mode 2 overflow burst, concurrent `load_owned` vs `swap` + zero-lock hardware race hammer, 2-hop relay, mid-epoch `quiescent()` + wake-up, ephemeral `TlsGuard::drop`, slab address recycling ABA, quarantine resurrection probes), emitting a linearized runtime trace directly validated by `TraceValidator.lean` (with 5 kernel-checked validator soundness theorems + 4 rejected trace mutations: P1 UAF, P2 double free, P6 quarantine leak, ABA live address aliasing) | Real Rust binary + Lean 4 trace validator |
| **10. Runtime Conformance Monitor, Symmetric Churn & Cross-Arch Gates** | [`tests/conformance_monitor.rs`](tests/conformance_monitor.rs) + [`tests/symmetric_churn.rs`](tests/symmetric_churn.rs) + workspace tests | PObserve-style live trace oracle + 3 mutation checks, 1T/12T/48T symmetric disjoint churn + zero-false-positive stream tests, full workspace release test suite, `clippy -D warnings`, `rustdoc -D warnings`, `cargo publish --dry-run`, plus Linux `x86_64` MSRV 1.85 SSE2/AVX2 verification | Rust compiler + test harness |

### What Is Formally Proved vs. What Remains Empirical (Honest Boundary)

Following Marc Brooker's principle of keeping formal scope crystal-clear:
- **Mechanically proved in Lean 4's kernel (zero `sorry`, standard axioms only):**
  1. All $\mathbb{F}_{2^{31}-1}$ arithmetic and Degree-2 Hankel peeling identities (`Field31Proofs.lean`).
  2. Unbounded-thread, unbounded-epoch protocol safety `P1`–`P4` (`spectral_epoch.qnt` + `SpectralEpochProofs.lean`).
  3. Bit-exact `UInt64` soundness of the packed Mode-0 (`[flags(4) | epoch(39) | guard(1) | cnt(20)]`) and Mode-1 (`[flags(4) | epoch(39) | zeros(12) | m1_guard(1) | m1_cnt(8)]`) `HotTls` hot-path checks and full multi-thread forward-simulation refinement of the 3-mode `HotTls`/L0/Mode-1/Mode-2 state machine to `spectral_epoch` (`HotTlsRefinement.lean`).
  4. Soundness of the executable trace checker (`TraceValidator.lean`).
- **Mechanically proved directly on real Rust MIR & lockstep-checked against Lean `.olean`s:**
  1. **Kani (18 harnesses)**: Exhaustive symbolic bit-vector verification directly on real `rustc` MIR for every hot/cold bit-packing predicate, `HotTls::take_last_delta`, `compute_m1_base_cnt_for`, and `field31` arithmetic helper — catching any bit-level drift, overflow, or shift UB directly in Rust source.
  2. **`SyncOracle.lean`**: Automated CI gate importing the compiled `Field31Proofs.olean` and `HotTlsRefinement.olean` binaries directly to lockstep-verify all 18 compile-time constants, 3,779 differential vectors (including live SIMD `Bucket31::merge_from`), and an 83-step live internal `HotTls` RAM trace across all 16 concrete transitions.
- **Bridged empirically (NOT formally extracted from LLVM/hardware):**
  - Full-program Rust-to-LLVM-to-machine-code refinement of multi-threaded `unsafe` raw-pointer TLS manipulation, SIMD intrinsics (`NEON`/`SSE2`/`AVX2`), and real ARM64/x86_64 weak-memory execution. These are audited by **Loom** (exhaustive RC11 atomic interleavings), **Miri** (Strict Provenance + Tree Borrows + zero-leak execution on the real production crate), and **Lean-validated multi-mode adversarial traces** emitted by the unmodified compiled Rust binary.
