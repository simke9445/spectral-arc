# `spectral-arc`

**Zero-atomic, constant-L1-space concurrent reference-counted smart pointers via $\mathbb{F}_{2^{31}-1}$ Degree-2 Berlekamp–Massey peeling and wait-free owned atomic loads.**

[![Zero Runtime Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)](#)
[![Formal Proofs: Lean 4 + Quint + Veil 2.0](https://img.shields.io/badge/verified-Lean%204%20%2B%20Quint%20%2B%20Veil%202.0-blue)](SPEC.md)
[![Loom + Miri Audited](https://img.shields.io/badge/audited-Loom%20%2B%20Miri-blueviolet)](SPEC.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-informational)](#license)

`spectral-arc` provides two 8-byte smart pointers with **zero runtime dependencies**:

- **`SpectralArc<T>`** — An 8-byte `Arc<T>` replacement whose `clone()` and `drop()` execute **zero atomic RMWs**, **zero memory fences**, and stay inside a **fixed 32 KB L1-resident per-core footprint** regardless of how many millions of objects flow through the system.
- **`AtomicSpectralArc<T>`** — An 8-byte atomically swappable container providing **`load_owned()`**: a wait-free owned load returning a full `SpectralArc<T>` (freely sendable across threads, lock-free queues, and `.await` points) with **zero atomic RMWs** and **zero cache-line bouncing**.

---

## Quick Start

```rust
use spectral_arc::{AtomicSpectralArc, SpectralArc, quiescent, settle_full, spawn_settler};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

// Optional background settler (stops and joins automatically on drop)
let _settler = spawn_settler(Duration::from_millis(2));

let config = Arc::new(AtomicSpectralArc::from_pointee(vec![1u64, 2, 3, 4]));

let reader = {
    let cfg = Arc::clone(&config);
    thread::spawn(move || {
        // Wait-free owned load — zero atomic RMWs, freely crosses threads/.await!
        let snap: SpectralArc<Vec<u64>> = cfg.load_owned();
        assert_eq!(snap.len(), 4);
        drop(snap);
        quiescent();
    })
};

// Lock-free hot reload
config.store(SpectralArc::new(vec![10, 20, 30, 40]));
quiescent();
reader.join().unwrap();

drop(config);
quiescent();
let _ = settle_full();
```

---

## Why `spectral-arc`? (Verified Apple M3 Pro, 12 Cores)

Conventional `std::sync::Arc<T>` and `arc_swap::ArcSwap::load_full()` bounce an atomic reference-count cache line across every core on every `clone()` / `drop()`. Deferred hash-map/log refcounting removes the hot-path atomic RMW, but under high-cardinality streaming (e.g., 256K+ distinct zero-copy message frames per epoch), per-thread hash tables bloat to tens of megabytes and trigger 100+ ms settle pauses.

`spectral-arc` replaces per-thread hash tables with a **16-byte single-register SIMD Mersenne $\mathbb{F}_{2^{31}-1}$ Invertible Bloom Sketch** (`uint32x4_t` on ARM64 NEON, `__m128i` on x86_64 SSE2, portable scalar fallback):

- **Algebraic Cross-Core Antimatter Annihilation**: If Core A clones object `id` (`+[1, id, id^2, id^3]`) and Core B drops it (`-[1, id, id^2, id^3]`) in the same epoch, their vectors sum to **0** in $\mathbb{F}_{2^{31}-1}$ before decoding even begins.
- **Degree-2 Berlekamp–Massey Hankel Peeling**: Even when two distinct survivors collide in the same bucket with opposite signs (`d1 + d2 = 0`, `S0 = 0`), the Hankel determinant $H_2 = S_0 S_2 - S_1^2 = -S_1^2 \neq 0$ still decodes both roots in closed form via 29-squaring $\sqrt{D} = D^{2^{29}} \pmod{2^{31}-1}$, pushing peeling capacity to the random-graph 3-core threshold (~3,430 net survivors in 32 KB).
- **Zero-Overhead Bit-63 Overflow Guard**: On asymmetric bursts (e.g., bulk allocations or drops), bit 63 of the existing `GLOBAL_EPOCH_WORD` switches threads into an exact Mode 2 fallback map without adding a single extra load to the hot path.

### Benchmark Highlights (12-Core Apple M3 Pro, `opt-level=3`, `lto="fat"`, `-C target-cpu=native`)

| Workload | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone() + checksum() + drop()`** | `std::sync::Arc`: 3.79–3.97 ns/op | **0.93 ns/op** (`0.465 ns` per op) | **4.1×–4.3×** |
| **1T Uncontended `load_owned() + checksum() + drop()`** | `arc-swap::load_full()`: 4.63–4.69 ns/op | **1.00–1.01 ns/op** (`0.50 ns` per op) | **4.6×** |
| **Hot-12T `clone+drop`** | `std::sync::Arc`: 12.4–13.8 Mops/s | **5,132–6,518 Mops/s** | **413×–472×** |
| **Hot-12T `load_owned()`** | `arc-swap::load_full()`: 8.36–8.48 Mops/s | **5,391–5,625 Mops/s** | **645×–663×** (2.2×–3.7× vs scoped `load()`) |
| **Active Hot-Reload (11R+1W, 100 µs swaps)** | `arc-swap::load_full()`: 8.40–8.65 Mops/s | **4,980–5,904 Mops/s** | **593×–682×** |
| **Atomic Load → 6×6 Cross-Core SPSC** | `arc-swap::load_full()`: 9.47–9.48 Mops/s | **267–398 Mops/s** | **28×–42×** |
| **Pool64K-6×6 (65K objs)** | `L0+FxHash`: 120–145 Mops/s · 24.6 MB · 41–46 ms settle | **239–240 Mops/s · 416 KB · 92–122 µs settle** | **1.65×–2.0× · 59× less RAM · 335×–502× faster settle** |
| **Pool256K-6×6 (262K objs, 0% L0 hits)** | `L0+FxHash`: 28.8–38.6 Mops/s · 100.4 MB · 153–221 ms settle | **124–182 Mops/s · 416 KB · 92–146 µs settle** | **4.3×–4.7× · 241× less RAM · 1,172×–2,408× faster settle** |
| **12T Parallel `new()` (240K objs)** | `std::sync::Arc::new()`: 122–126 M/s | **106–120 M/s** | **~0.9–1.0×** (5.0×–5.8× vs sharded HashMap) |
| **12-Core Zero-Copy Pub/Sub Broker** | `Arc`+`arc-swap`: 8.07 M/s · `L0+Hash`: 33.3–37.7 M/s (41 MB, 169–187 ms max settle) | **67.4–71.2 M msgs/s · 384 KB · 429–728 µs max settle** | **8.4×–8.8× vs `Arc` · 1.9×–2.0×, 106.7× less RAM & 257×–393× lower max settle vs `L0+Hash`** |

---

## Layered Formal Verification

`spectral-arc` is specified and verified across **eight independent layers** documented in [`SPEC.md`](SPEC.md) (reproducible via `./scripts/verify_all.sh`):

| Layer | Artifact | What It Proves | Trust Surface (TCB) |
|---|---|---|---|
| **1. Lean 4 Algebraic Field Proofs** | [`spec/Field31Proofs.lean`](spec/Field31Proofs.lean) | Kernel-checked proofs of `mul_lazy <= Q31`, `add_lazy <= Q31 + 1` (zero `u32` wraparound), `INV2`, 29-squaring `sqrt_mod`, and Degree-2 Hankel invertibility for opposite-sign zero-sum collisions (`S0 = 0`) | Lean 4 kernel **only** |
| **2. Unbounded Lean 4 Protocol Proofs** | [`spec/spectral_epoch.qnt`](spec/spectral_epoch.qnt) + [`spec/SpectralEpochProofs.lean`](spec/SpectralEpochProofs.lean) | Proves `p1_no_uaf`, `p2_conservation`, `p3_epoch_window`, and `p2_handles_nonneg` for **arbitrary finite thread sets `THREADS`** and **unbounded epochs** via `quint verify --backend veil --proofs` | Quint parser/embedding, Veil, Lean 4 kernel (`[propext, Classical.choice, Quot.sound]` **only**; zero `sorry`, zero untrusted SMT) |
| **3. Lean 4 `HotTls` Bit-Exact & Refinement Proofs** | [`spec/HotTlsRefinement.lean`](spec/HotTlsRefinement.lean) | **Part A:** Bit-exact `UInt64`/`UInt32` soundness of packed `[flags(4) \| epoch(39) \| guard(1) \| cnt(20)]` hot-path checks + counterexample proving removing the bit-20 guard bit causes epoch-5→6 carry collision. **Part B:** Full multi-thread forward-simulation refinement (`refine : ConcreteState -> AbstractState`) transferring `P1` (No UAF) & `P2` (Exact Multi-Tier Refcount Conservation) across Mode 0 front cache, 64-entry L0 filter, Mode 1 SIMD sketch, and Mode 2 Bit-63 overflow map (**16 theorems, zero `sorry`**) | Lean 4 kernel **only** (`[propext, Classical.choice, Quot.sound]`; manual correspondence to Rust `epoch.rs`) |
| **4. Compiled Explicit-State Model Checking** | `quint verify spec/spectral_epoch.qnt --backend veil --main spectral_epoch_2t` | Exhaustive BFS over **369,733 reachable states** (0 violations) + 3 non-vacuity observation reachability checks + mutation reproduction (`spec/spectral_epoch_buggy_relay.qnt` fails in 16 steps) | Quint + Veil 2.0 compiled checker |
| **5. Weak-Memory Atomic Model Checking** | [`tests/loom_model.rs`](tests/loom_model.rs) | Exhaustive RC11 weak-memory checking of Dekker `fence(SeqCst)` bank exclusivity, 1-epoch skew quarantine, `load_owned()` vs `swap()`, and lock-free segment CAS — plus **3 `#[should_panic]` non-vacuity mutations** | Loom 0.7 RC11 model |
| **6. Dynamic UB & Zero-Leak Audit** | [`tests/miri_audit.rs`](tests/miri_audit.rs) + [`tests/algebraic.rs`](tests/algebraic.rs) | Passes under `MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows"` with full zero-leak teardown | Miri (nightly Rust) |
| **7. Adversarial 10-Transition Fuzzer → Lean 4 Trace Validator** | [`tests/adversarial_trace_fuzz.rs`](tests/adversarial_trace_fuzz.rs) + [`spec/TraceValidator.lean`](spec/TraceValidator.lean) | Multi-seed randomized fuzzer asserting coverage of all 10 rare transitions (Mode 0 hits, L0 annihilation, Mode 0→1 promotion, Bit-63 Mode 2 overflow burst, concurrent `load_owned` vs `swap` + zero-lock hardware race hammer, 2-hop relay, mid-epoch `quiescent()`, ephemeral `TlsGuard::drop`, slab recycling ABA, quarantine resurrection probes), emitting a real trace validated directly by `TraceValidator.lean` (5 soundness theorems + **4 rejected trace mutations**) | Unmodified Rust binary + Lean 4 validator |
| **8. Runtime Conformance Monitor** | [`tests/conformance_monitor.rs`](tests/conformance_monitor.rs) | PObserve-style live oracle validating multi-threaded executions against `SPEC.md` (`P1`, `P2`, `P6`) + **3 mutation tests** confirming injected premature drops, double frees, and leaks are caught | Rust test harness |

### Real Bugs Caught & Fixed by Formal Verification

Formal verification directly uncovered and eliminated **three subtle correctness issues** before release:
1. **Mixed-ordering Dekker barrier (caught by Loom)**: Upgraded the double-buffered epoch barrier from mixed `SeqCst`/`Release` loads to pure RC11 `Release`/`Acquire` + single `fence(Ordering::SeqCst)` per settle (faster on ARM64 and exhaustively RC11-verified).
2. **Multi-hop `AtomicSpectralArc` cross-epoch relay UAF (caught while constructing the Lean 4 inductive invariant & independently reproduced by Veil 2.0 in 16 states!)**: Without `SeqCst` epoch sync on `swap()`, a lagging writer dropping a displaced handle in epoch `E` could cancel a prior reader's `+1` while a second reader pinned epoch `E + 1`, fooling 1-epoch quarantine. Fixed via `self.ptr.load(SeqCst)` in `load_owned()` (identical `LDAR`/`MOV` instruction — zero hot-path overhead) paired with `swap(SeqCst)` + `sync_epoch_seqcst()` on the cold writer path, establishing the C++20 total-order chain $S_{\text{ep}} <_S L_R <_S SW_W <_S L_W$.
3. **Cold-path `&mut FastLocalCold` aliasing UB (caught by Miri Tree Borrows)**: When `FastLocalCold::l0_insert(&mut self, hot, ...)` triggered `report_net_balance(hot)`, re-deriving `&mut *hot.cold_ptr` aliased the live `&mut self` borrow. Fixed by passing `self` through `report_net_balance_with_cold(hot, cold)`.

---

## Honest Trade-Offs & Assumptions

`spectral-arc` is purpose-built for high-contention concurrent read/fan-out, lock-free pub/sub, and hot-reloaded configuration pipelines — **not** as a blind drop-in replacement for every `std::sync::Arc`:

1. **Delayed Reclamation (1–2 Epochs)**: `Drop::drop` runs on the settler thread after epoch settlement + 1-epoch quarantine, not synchronously on the dropping thread. Do not use for objects holding scarce OS file descriptors or locks that must release immediately on `drop()`.
2. **Cooperative Quiescence (`A1`)**: Active worker threads should call `quiescent()` or `quiescent_scope(...)` before parking or blocking indefinitely on I/O so epoch settlement never stalls (stalling affects reclamation latency, never memory safety).
3. **Symmetric High-Cardinality Burst Boundary (`A2`)**: Asymmetric bursts automatically trigger the Bit-63 exact Mode 2 overflow guard. A pathological epoch with `> 3,430` *distinct* surviving objects whose global net clone/drop balance cancels below `1,280` can leave a non-empty 3-core (`SettleStats::residual_buckets > 0`), which is explicitly detected and reported rather than silently mis-decoded.

---

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
