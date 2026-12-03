# `spectral-arc`

**Zero-atomic, constant-L1-space concurrent reference-counted smart pointers via $\mathbb{F}_{2^{31}-1}$ Degree-2 Berlekamp–Massey peeling and wait-free owned atomic loads.**

[![Zero Runtime Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)](#)
[![Formal Proofs: Lean 4 + Quint + Veil 2.0 + Kani](https://img.shields.io/badge/verified-Lean%204%20%2B%20Quint%20%2B%20Veil%202.0%20%2B%20Kani-blue)](SPEC.md)
[![Loom + Miri + SyncOracle Audited](https://img.shields.io/badge/audited-Loom%20%2B%20Miri%20%2B%20SyncOracle-blueviolet)](SPEC.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-informational)](#license)

`spectral-arc` provides two 8-byte smart pointers with **zero runtime dependencies** (MSRV 1.85, first-class ARM64 NEON and Linux/macOS `x86_64` SSE2 + runtime/compile-time AVX2 support):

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

`spectral-arc` replaces per-thread hash tables with a **16-byte single-register SIMD Mersenne $\mathbb{F}_{2^{31}-1}$ Invertible Bloom Sketch** (`uint32x4_t` on ARM64 NEON, `__m128i` SSE2 + 256-bit `__m256i` AVX2 merge-and-zero on `x86_64`, portable scalar fallback):

- **Algebraic Cross-Core Antimatter Annihilation**: If Core A clones object `id` (`+[1, id, id^2, id^3]`) and Core B drops it (`-[1, id, id^2, id^3]`) in the same epoch, their vectors sum to **0** in $\mathbb{F}_{2^{31}-1}$ before decoding even begins.
- **Degree-2 Berlekamp–Massey Hankel Peeling + Cold Exact Gaussian Fallback**: Even when two distinct survivors collide in the same bucket with opposite signs (`d1 + d2 = 0`, `S0 = 0`), the Hankel determinant $H_2 = S_0 S_2 - S_1^2 = -S_1^2 \neq 0$ still decodes both roots in closed form via 29-squaring $\sqrt{D} = D^{2^{29}} \pmod{2^{31}-1}$, pushing peeling capacity to the random-graph 3-core threshold (~3,430 net survivors in 32 KB). Rare sub-threshold triple parallel edges or tiny `K_{3,3}` 3-cores are resolved uniquely via cold-path full-column-rank $\mathbb{F}_{2^{31}-1}$ Gaussian elimination (`solve_residual_gauss`, accepted only when `rank == cols` and all buckets clear to `0`).
- **Adaptive Coherent 60-Lane Linear-Counting Overflow Guard (`A2`)**: Bit 63 of the existing `GLOBAL_EPOCH_WORD` switches threads into an exact Mode 2 fallback map (`FastDeltaMap31`) without adding a single extra load to the hot path. Rather than relying solely on net balance, Mode 1 tracks distinct bucket occupancy across 60 randomized `s[1]` lanes modulo `Q31` (with `ops`-drift coherence checks and Cruise/Alert stride tightening), catching **both** asymmetric drop storms (`50K` drops) **and** perfectly symmetric disjoint churn (`+N` clones on set `A` paired with `-N` drops on disjoint set `B` where `GLOBAL_NET_BALANCE == 0`), while remaining 100% immune to hot-object multiplicity (zero false-positive overflows in `PubSub`).

### Benchmark Highlights (12-Core Apple M3 Pro, ARM64 NEON, `opt-level=3`, `lto="fat"`, `-C target-cpu=native`)

| Workload | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone() + checksum() + drop()`** | `std::sync::Arc`: 3.92–4.03 ns/op | **0.98 ns/op** (`sota_bench`) · **1.41 ns/op** (`v5_bench`) | **2.9×–4.0×** (beats `haphazard`, `seize`, `crossbeam`, `BiasedArc`) |
| **1T Uncontended `load_owned() + checksum() + drop()`** | `arc-swap::load_full()`: 4.80–5.00 ns/op | **0.99 ns/op** (`sota_bench`) · **1.40 ns/op** (`v5_bench`) | **3.6×–4.8×** (`7.7×` vs `sdd::AtomicShared`) |
| **Hot-12T `clone+drop`** | `std::sync::Arc`: 13.5–13.9 Mops/s | **5,442–5,836 Mops/s** | **392×–433×** |
| **Hot-12T `load_owned()`** | `arc-swap::load_full()`: 8.59–8.71 Mops/s | **5,420–5,471 Mops/s** | **622×–637×** (`2.9×` vs scoped `arc-swap::load()`) |
| **Active Hot-Reload (11R+1W, 100 µs swaps)** | `arc-swap::load_full()`: 8.42–9.82 Mops/s | **4,916–5,471 Mops/s** | **557×–584×** (beats scoped `seize`, `crossbeam`, `sdd::AtomicOwned`) |
| **Atomic Load → 6×6 Cross-Core SPSC** | `arc-swap::load_full()`: 9.47 Mops/s | **497.3 Mops/s** | **52.5×** |
| **Pool1K-6×6 (1,024 objs)** | `L0+FxHash`: 301.2 Mops/s · 384 KB · 261 µs settle | **316.4 Mops/s · 416 KB · 96.9 µs settle** (`ov: 0`) | **1.05× throughput · 2.7× faster settle** (`9.1×` vs `Arc`) |
| **Pool64K-6×6 (65K objs)** | `L0+FxHash`: 97.2 Mops/s · 24.6 MB · 37.4 ms settle | **196.5 Mops/s · 416 KB · 125.2 µs settle** (`ov: 0`) | **2.02× · 59.2× less RAM · 299× faster settle** |
| **Pool256K-6×6 (262K objs, 0% L0 hits)** | `L0+FxHash`: 39.2 Mops/s · 100.4 MB · 124.6 ms settle | **168.9 Mops/s · 416 KB · 76.1 µs settle** (`ov: 0`) | **4.31× · 241× less RAM · 1,637× faster settle** |
| **12T Parallel `new()` (240K objs)** | `std::sync::Arc::new()`: 138.0 M/s | **147.5 M/s** | **1.07× faster than `std::Arc::new()`** (`8.53×` vs 64-shard HashMap) |
| **50,000-Object Single-Epoch Drop Storm** | Exact Bit-63 Mode 2 spill + reclaim | **5.7 ms** (`50000/50000` drops, `0` leaks) | **0 3-core failures** |
| **12-Core Zero-Copy Pub/Sub Broker** | `Arc`+`arc-swap`: 8.13 M/s · `L0+Hash`: 38.5 M/s (41 MB, 171 ms max settle) | **79.95–83.64 M msgs/s · 352.4 KB · 243–281 µs avg / 0.90–1.05 ms max settle** | **9.8×–10.4× vs `Arc` · 2.1×–2.5×, 116.3× less RAM & 167×–189× lower max settle vs `L0+Hash`** |

### Native Linux `x86_64` Highlights (Intel Xeon @ 2.00 GHz, Linux 6.6, SSE2 + AVX2/AVX-512, 2 vCPUs)

Measured natively on real Linux `x86_64` Xeon hardware (note: 1 physical core / 2 SMT vCPUs, so 12-thread workloads are 6× oversubscribed and `std::Arc` experiences zero cross-core cache-line bouncing; multi-socket/multi-core Xeon/EPYC scales the contention gap much further). Also verified on MSRV `rustc 1.85.1` (`-D warnings`, both baseline SSE2 + runtime AVX2 dispatch and `-C target-cpu=x86-64-v3`) and audited via ELF disassembly (`%fs:` TLS, plain `mov` for `load_owned`, 3-operand VEX Mode 1, 256-bit `ymm` AVX2 merge-and-zero):

| Workload (Linux `x86_64` Xeon, 2 vCPUs) | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone()+drop()`** | `std::sync::Arc`: 14.4–15.7 ns/op | **2.78–4.54 ns/op** | **3.3×–5.2×** (beats `seize`, `crossbeam`, `haphazard`, `L0+FxHash`) |
| **1T Uncontended `load_owned()+drop()`** | `arc-swap::load_full()`: 29.7–31.4 ns/op | **4.06–7.16 ns/op** | **4.4×–7.3×** (`6.6×` vs `sdd::AtomicShared`) |
| **Hot-12T `load_owned()`** | `arc-swap::load_full()`: 30.7–34.8 Mops/s | **360.3–397.8 Mops/s** | **10.4×–12.9×** (`5.5×–7.8×` vs scoped `load()`, beats `Cache::load()`) |
| **Active Hot-Reload (11R+1W, 745 swaps)** | `arc-swap::load_full()`: 34.4 Mops/s | **393.6 Mops/s** | **11.4×** (beats scoped `seize`, `crossbeam`, `sdd::AtomicOwned`) |
| **Xfer-6×6 Cross-Thread Owned Transfer** | `std::Arc`: 5.53 · `L0+FxHash`: 6.83 Mops/s | **22.20 Mops/s** | **#1 fastest** (`4.0×` vs `Arc`, `3.25×` vs `L0+FxHash`, `11.4×` vs `load_full`) |
| **Atomic Load → 6×6 SPSC** | `arc-swap::load_full()`: 1.77 Mops/s | **23.81 Mops/s** | **13.5×** |
| **Pool1K / Pool64K / Pool256K-6×6** | `L0+FxHash`: 187 µs / 129 ms / **1,346 ms** settle | **105 µs / 180 µs / 179 µs settle · 416 KB** (`ov: 0`) | **1.01×–1.56× throughput · up to 241× less RAM · up to 7,539× faster settle** |
| **Pub/Sub Broker (14 threads on 2 vCPUs)** | `L0+FxHash`: 0.41 M/s · 28.7 MB · 766 ms max settle | **0.62 M/s · 352.4 KB · 181 µs avg / 2.1 ms max settle** | **1.52× throughput · 81.5× less RAM · 365× lower max settle** (`0` leaks) |
| **Full `cargo test` + `symmetric_churn` (`A2`)** | `1T` + `12T` + `48T` symmetric bursts + 50K storm | **100% PASS** (`0` residual buckets, `0` leaks) | Verified natively on Linux CFS |

---

## Layered Formal Verification (10 Layers)

`spectral-arc` is specified and verified across **ten independent layers** documented in [`SPEC.md`](SPEC.md) (reproducible end-to-end via `./scripts/verify_all.sh`):

| Layer | Artifact | What It Proves | Trust Surface (TCB) |
|---|---|---|---|
| **1. Lean 4 Algebraic Field Proofs** | [`spec/Field31Proofs.lean`](spec/Field31Proofs.lean) | Kernel-checked proofs of `mul_lazy <= Q31`, `add_lazy <= Q31 + 1`, `fold_lazy_le_Q31`, `merge_lazy_sound`, `INV2`, 29-squaring `sqrt_mod`, and Degree-2 Hankel zero-sum invertibility (**10 theorems, zero `sorry`**) | Lean 4 kernel **only** |
| **2. Unbounded Lean 4 Protocol Proofs** | [`spec/spectral_epoch.qnt`](spec/spectral_epoch.qnt) + [`spec/SpectralEpochProofs.lean`](spec/SpectralEpochProofs.lean) | Proves `p1_no_uaf`, `p2_conservation`, `p3_epoch_window`, and `p2_handles_nonneg` for **arbitrary finite thread sets `THREADS`** and **unbounded epochs** via `quint verify --backend veil --proofs` | Quint parser/embedding, Veil, Lean 4 kernel (`[propext, Classical.choice, Quot.sound]` **only**; zero `sorry`, zero untrusted SMT) |
| **3. Lean 4 `HotTls` Bit-Exact & Refinement Proofs** | [`spec/HotTlsRefinement.lean`](spec/HotTlsRefinement.lean) | **Part A:** Bit-exact `UInt64` soundness of packed Mode-0 (`cnt(20)` + bit-20 guard) and Mode-1 (`m1_cnt(8)` + bit-8 guard) hot/cold checks + non-vacuity guard counterexamples. **Part B:** Full multi-thread forward-simulation refinement (`refine : ConcreteState -> AbstractState`) transferring `P1` & `P2` across Mode 0 front cache, L0 filter, Mode 1 SIMD sketch + stride reset, and Mode 2 Bit-63 overflow map (**18 theorems, zero `sorry`**) | Lean 4 kernel **only** (`[propext, Classical.choice, Quot.sound]`) |
| **4. Kani Symbolic MIR Proofs** | `#[cfg(kani)] mod kani_proofs` in [`src/epoch.rs`](src/epoch.rs) & [`src/field31.rs`](src/field31.rs) | **18 CBMC/CaDiCaL bit-vector proofs directly on real Rust MIR** (0 failures): exhaustive symbolic verification over all $2^{64}$ / $2^{256}$ bit patterns of every hot/cold Mode 0/1/2 bit check, unconstrained Mode 0/1 mutual exclusion, `take_last_delta`, `compute_m1_base_cnt_for`, and `field31` arithmetic/annihilation helpers | `rustc` MIR + Kani/CBMC SAT solver |
| **5. Rust ↔ Lean 4 Sync Oracle** | [`spec/SyncOracle.lean`](spec/SyncOracle.lean) + `#[cfg(test)] mod lean_sync_tests` in [`src/epoch.rs`](src/epoch.rs) | Imports the **compiled `.olean` binaries** of `Field31Proofs` and `HotTlsRefinement` directly (zero copied formulas) and verifies **18/18 constant lockstep**, **3,779 differential vectors** (including live compiled SIMD `Bucket31::merge_from`), and an **83-step live internal `HotTls` RAM trace** across all 16 concrete transitions — plus **3 rejected non-vacuity mutations** | Compiled Rust binary + compiled Lean 4 `.olean` proofs |
| **6. Compiled Explicit-State Model Checking** | `quint verify spec/spectral_epoch.qnt --backend veil --main spectral_epoch_2t` | Exhaustive BFS over **369,733 reachable states** (0 violations) + 3 non-vacuity observation reachability checks + 16-state buggy-relay UAF mutation reproduction (`spec/spectral_epoch_buggy_relay.qnt`) | Quint + Veil 2.0 compiled checker |
| **7. Weak-Memory Atomic Model Checking** | [`tests/loom_model.rs`](tests/loom_model.rs) | Exhaustive RC11 weak-memory checking of Dekker `fence(SeqCst)` bank exclusivity, 1-epoch skew quarantine, `load_owned()` vs `swap()`, and lock-free segment CAS — plus **3 `#[should_panic]` non-vacuity mutations** | Loom 0.7 RC11 model |
| **8. Dynamic UB & Zero-Leak Audit** | [`tests/miri_audit.rs`](tests/miri_audit.rs) + [`tests/algebraic.rs`](tests/algebraic.rs) | Passes under `MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows"` with full zero-leak teardown on the **exact real production constants** (`BUCKET_COUNT = 2048`, `SEG_BITS = 15`, `M1_SHIFT = 8`, `SNAP_LEN = 60`) | Miri (nightly Rust) |
| **9. Adversarial 10-Transition Fuzzer → Lean 4 Trace Validator** | [`tests/adversarial_trace_fuzz.rs`](tests/adversarial_trace_fuzz.rs) + [`spec/TraceValidator.lean`](spec/TraceValidator.lean) | Multi-seed randomized fuzzer asserting coverage of all 10 rare transitions on the unmodified crate, emitting a real trace validated directly by `TraceValidator.lean` (5 soundness theorems + **4 rejected trace mutations**) | Unmodified Rust binary + Lean 4 validator |
| **10. Runtime Conformance Monitor & Symmetric Churn** | [`tests/conformance_monitor.rs`](tests/conformance_monitor.rs) + [`tests/symmetric_churn.rs`](tests/symmetric_churn.rs) | PObserve-style live oracle + **3 mutation checks**, 1T/12T/48T symmetric disjoint churn (`A2`) + zero-false-positive streaming tests, workspace release tests, `clippy -D warnings`, `rustdoc -D warnings`, and `cargo publish --dry-run` | Rust test harness |

### Real Bugs Caught & Fixed by Formal Verification

Formal verification directly uncovered and eliminated **four subtle correctness issues** before release:
1. **Mixed-ordering Dekker barrier (caught by Loom)**: Upgraded the double-buffered epoch barrier from mixed `SeqCst`/`Release` loads to pure RC11 `Release`/`Acquire` + single `fence(Ordering::SeqCst)` per settle (faster on ARM64 and exhaustively RC11-verified).
2. **Multi-hop `AtomicSpectralArc` cross-epoch relay UAF (caught while constructing the Lean 4 inductive invariant & independently reproduced by Veil 2.0 in 16 states!)**: Without `SeqCst` epoch sync on `swap()`, a lagging writer dropping a displaced handle in epoch `E` could cancel a prior reader's `+1` while a second reader pinned epoch `E + 1`, fooling 1-epoch quarantine. Fixed via `self.ptr.load(SeqCst)` in `load_owned()` (identical `LDAR`/`MOV` instruction — zero hot-path overhead) paired with `swap(SeqCst)` + `sync_epoch_seqcst()` on the cold writer path, establishing the C++20 total-order chain $S_{\text{ep}} <_S L_R <_S SW_W <_S L_W$.
3. **Cold-path `&mut FastLocalCold` aliasing UB (caught by Miri Tree Borrows)**: When `FastLocalCold::l0_insert(&mut self, hot, ...)` triggered a cold report taking `hot`, re-deriving `&mut *hot.cold_ptr` aliased the live `&mut self` borrow. Fixed by threading `cold: &mut FastLocalCold` explicitly.
4. **`Box` `noalias` retag hazard on `SpectralBank.buckets` (caught by Miri Tree Borrows on real production constants)**: Holding `Option<Box<[Bucket31; BUCKET_COUNT]>>` inside `SpectralBank` while caching `hot.active_buckets_ptr: *mut Bucket31` meant `&mut SpectralBank` retagged `Box` as `Unique` and invalidated the cached pointer. Fixed permanently by owning the 32 KB bank as a single root raw pointer (`buckets: *mut Bucket31` freed in `Drop`), giving every access one shared root provenance.

---

## Honest Trade-Offs & Assumptions

`spectral-arc` is purpose-built for high-contention concurrent read/fan-out, lock-free pub/sub, and hot-reloaded configuration pipelines — **not** as a blind drop-in replacement for every `std::sync::Arc`:

1. **Delayed Reclamation (1–2 Epochs)**: `Drop::drop` runs on the settler thread after epoch settlement + 1-epoch quarantine, not synchronously on the dropping thread. Do not use for objects holding scarce OS file descriptors or locks that must release immediately on `drop()`.
2. **Cooperative Quiescence (`A1`)**: Active worker threads should call `quiescent()` or `quiescent_scope(...)` before parking or blocking indefinitely on I/O so epoch settlement never stalls (stalling affects reclamation latency, never memory safety).
3. **Extreme Simultaneous Storm Residual Boundary (`A2`)**: Both asymmetric drop storms and symmetric disjoint churn (`+N` clones on set `A` paired with `-N` drops on disjoint set `B`, `1T`/`12T`/`48T`) are caught by the 60-lane Adaptive Coherent Linear-Counting guard (`snap_id >= 256` forces immediate Mode 2 fallback). An adversarial simultaneous burst exceeding `3,430` distinct survivors within a single un-synced blind window is explicitly detected and reported (`SettleStats::residual_buckets > 0`) rather than silently mis-decoded.

---

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
