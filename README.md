# `spectral-arc`

Fast, lock-free `std::sync::Arc` and `arc-swap` alternative for high-throughput Rust backends — zero-atomic `clone()`/`drop()`, wait-free owned `load_owned()` across threads, channels, and `async`/`.await`, and a fixed 32 KB/core L1 memory footprint.

[![Crates.io](https://img.shields.io/crates/v/spectral-arc.svg)](https://crates.io/crates/spectral-arc)
[![docs.rs](https://docs.rs/spectral-arc/badge.svg)](https://docs.rs/spectral-arc)
[![CI & Formal Verification](https://github.com/simke9445/spectral-arc/actions/workflows/ci.yml/badge.svg)](https://github.com/simke9445/spectral-arc/actions/workflows/ci.yml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0-3fdd8c)](#)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-informational)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational)](LICENSE.md)

`spectral-arc` eliminates `Arc` refcount cache-line bouncing and `ArcSwap::load_full()` contention with **zero runtime dependencies** (Rust 1.85+, ARM64 NEON and `x86_64` SSE2/AVX2 SIMD, plus portable scalar fallback):

- **`SpectralArc<T>`** — an 8-byte `Arc<T>` alternative (`Clone + Deref + Send + Sync`) whose `clone()` and `drop()` execute **zero atomic RMWs** and **zero memory fences**, staying inside a fixed **32 KB per-core L1 sketch** regardless of how many distinct objects stream through your service.
- **`AtomicSpectralArc<T>`** — an 8-byte lock-free swappable pointer (`ArcSwap` / RCU alternative) providing **`load_owned()`**: a wait-free owned load returning a full `SpectralArc<T>` that can cross threads, channels, and `.await` points with zero atomic contention.

---

## Common Backend Use Cases

- **Hot-reloaded config, routing tables & feature flags (`Tokio` / `Axum` / `Tonic`):** Readers call `AtomicSpectralArc::load_owned()` per request and hold an owned snapshot across `.await` points or spawned tasks while a background task swaps new configs lock-free — without `ArcSwap::load_full()` atomic contention.
- **Zero-copy Pub/Sub brokers, WebSocket broadcast & market-data fan-out:** Publishers `clone()` immutable `SpectralArc<Frame>` payloads and send them over channels to subscriber cores; cross-core `+1`/`-1` pairs cancel automatically at epoch settlement in constant L1 RAM (~350 KB total even at 130K+ frames/sec).
- **Read-heavy in-memory caches with hot keys (`DashMap<K, SpectralArc<V>>`):** Prevents celebrity/hot keys (JWKS auth keys, trending items, ML feature vectors) from turning a multi-core cache into a single-core refcount bottleneck.
- **Multi-stage lock-free pipelines:** Pass owned immutable snapshots across thread pools and SPSC/MPMC queues where scoped guards (`crossbeam-epoch`, `seize`, `arc-swap::load()`) cannot be stored or sent.

### How It Compares to Standard Rust Alternatives

| Crate / Primitive | Owned `Send + Sync` (channels & `.await`) | Zero-atomic hot path | Wait-free atomic swap/load | Bounded $O(1)$ streaming RAM | Drop timing |
|---|---|---|---|---|---|
| `std::sync::Arc` | Yes | No (atomic RMW per clone/drop) | No | Yes | Immediate |
| `arc-swap::load()` | No (scoped guard) | Mostly | Yes | Yes | Immediate / brief defer |
| `arc-swap::load_full()` | Yes | No (atomic RMW on inner `Arc`) | Yes | Yes | Immediate |
| `crossbeam-epoch` / `seize` | No (scoped guard) | Yes | Yes | Depends on retire rate | Deferred (1–2 epochs) |
| **`spectral-arc`** | **Yes** | **Yes (0 atomics, 0 fences)** | **Yes (`load_owned()`)** | **Yes (32 KB/core L1)** | **Deferred (1–2 epochs)** |

### When to Use — and When Not to Use

| Use `spectral-arc` when... | Stick with `std::sync::Arc` or scoped guards when... |
|---|---|
| Multiple threads frequently `clone()`/`drop()` shared immutable objects or pass owned handles across channels / async `.await` tasks | Objects hold scarce OS resources (`File`, `TcpStream`, locks) that must run `Drop` synchronously on the last `drop()` |
| Readers hot-reload configuration or routing tables via `AtomicSpectralArc::load_owned()` and need owned `Send + Sync` handles | Typical DB/IO-bound CRUD services where `Arc::clone()` contention does not appear in CPU profiles |
| High-cardinality streaming workloads (10K–256K+ distinct objects/epoch) cause deferred hash maps to blow up in RAM or tail settle latency | Read access is purely synchronous within one function frame (use `arc-swap::load()` or `seize`) or threads block indefinitely without calling `quiescent()` / `quiescent_scope(...)` |

---

## Quick Start

Add `spectral-arc` to your `Cargo.toml`:

```toml
[dependencies]
spectral-arc = "0.1"
```

Example using `AtomicSpectralArc::load_owned()` with a background RAII settler:

```rust
use spectral_arc::{AtomicSpectralArc, SpectralArc, quiescent, settle_full, spawn_settler};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn main() {
    // Background settler stops and joins cleanly when dropped.
    let _settler = spawn_settler(Duration::from_millis(2));

    let routing = Arc::new(AtomicSpectralArc::from_pointee(vec![1u64, 2, 3, 4]));

    let worker = {
        let routing = Arc::clone(&routing);
        thread::spawn(move || {
            // Wait-free owned load: zero atomic RMWs, Send + Sync, safe across .await.
            let snapshot: SpectralArc<Vec<u64>> = routing.load_owned();
            assert_eq!(snapshot.len(), 4);
            drop(snapshot);

            // Mark thread quiescent before parking or exiting.
            quiescent();
        })
    };

    // Lock-free hot reload from control plane.
    routing.store(SpectralArc::new(vec![10, 20, 30, 40]));
    quiescent();
    worker.join().unwrap();

    drop(routing);
    quiescent();
    let _ = settle_full();
}
```

---

## Benchmarks

![Throughput and single-thread latency benchmarks](docs/charts/hero_throughput.svg)

![Fixed 416 KB memory and sub-150 microsecond settle pause comparison](docs/charts/memory_and_settle.svg)

![12-core zero-copy Pub/Sub broker comparison](docs/charts/pubsub_broker.svg)

### Apple M3 Pro (12 Cores, `aarch64` NEON)

Compiled with `opt-level = 3`, `lto = "fat"`, `RUSTFLAGS="-C target-cpu=native"`:

| Workload | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone()+checksum()+drop()`** | `std::sync::Arc`: 3.92 ns/op | **0.98 ns/op** (`sota_bench`) | **4.0×** (beats `haphazard`, `crossbeam`, `seize`, `BiasedArc`) |
| **1T Uncontended `load_owned()+drop()`** | `arc-swap::load_full()`: 4.80 ns/op | **0.99 ns/op** (`sota_bench`) | **4.8×** (`7.7×` vs `sdd::AtomicShared`) |
| **Hot-12T Shared Read (`clone+drop`)** | `std::sync::Arc`: 13.5–13.9 Mops/s | **5,442–5,836 Mops/s** | **392×–433×** |
| **Hot-12T Shared Read (`load_owned()`)** | `arc-swap::load_full()`: 8.59–8.71 Mops/s | **5,420–5,471 Mops/s** | **622×–637×** (`2.7×–3.1×` vs scoped `sdd::Guard` / `seize` / `arc-swap::load`) |
| **Active Hot-Reload (11R+1W, 100 µs swaps)** | `arc-swap::load_full()`: 8.42–9.82 Mops/s | **4,916–5,471 Mops/s** | **557×–584×** (beats scoped `seize`, `crossbeam`, `sdd::AtomicOwned`) |
| **Atomic Load → 6×6 Cross-Core SPSC** | `arc-swap::load_full()`: 9.47 Mops/s | **497.3 Mops/s** | **52.5×** |
| **Cross-Core Transfer (`Xfer-6×6`)** | `std::sync::Arc`: 9.85 Mops/s | **281.5 Mops/s** | **28.6×** (`29.5×` vs `load_full`, `61.2×` vs `sdd::Shared`) |
| **Pool1K-6×6 (1,024 objs)** | `L0+FxHash`: 301.2 Mops/s · 384 KB · 261 µs | **316.4 Mops/s · 416 KB · 96.9 µs** (`ov: 0`) | **1.05× · 2.7× faster settle** (`9.1×` vs `Arc`) |
| **Pool64K-6×6 (65,536 objs)** | `L0+FxHash`: 97.2 Mops/s · 24.6 MB · 37.4 ms | **196.5 Mops/s · 416 KB · 125.2 µs** (`ov: 0`) | **2.02× · 59.2× less RAM · 299× faster settle** |
| **Pool256K-6×6 (262,144 objs, 0% L0 hits)** | `L0+FxHash`: 39.2 Mops/s · 100.4 MB · 124.6 ms | **168.9 Mops/s · 416 KB · 76.1 µs** (`ov: 0`) | **4.31× · 241× less RAM · 1,637× faster settle** |
| **12T Parallel `new()` (240K objs)** | `std::sync::Arc::new()`: 138.0 M/s | **147.5 M/s** | **1.07× faster than `std::Arc::new()`** |
| **50,000-Object Single-Epoch Drop Storm** | Exact Bit-63 Mode 2 spill + reclaim | **5.7 ms** (`50000/50000` drops, `0` leaks) | **0 residual 3-core failures** |
| **12-Core Zero-Copy Pub/Sub Broker** | `Arc`+`arc-swap`: 8.13 M/s · `L0+Hash`: 38.5 M/s (41 MB, 171 ms max) | **79.95–83.64 M msgs/s · 352.4 KB · 243–281 µs avg / 0.90–1.05 ms max** | **9.8×–10.4× vs `Arc` · 2.1×–2.5×, 116.3× less RAM & 167×–189× lower max settle vs `L0+Hash`** |

### Linux `x86_64` (AMD EPYC 9V74 Zen 4, AVX2, 4 vCPUs, 12 Threads, GitHub `ubuntu-latest`)

Captured directly via [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml) (`rustc 1.100.1`, `-C target-cpu=native`, `SPECTRAL_THREADS=12`, `SPECTRAL_PAIRS=5`):

| Workload (Linux `x86_64`, AMD EPYC 9V74) | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone()+drop()`** | `std::sync::Arc`: 4.54 ns/op | **2.63–2.73 ns/op** | **1.7×** (beats `crossbeam`, `seize`, `sdd::Guard`, `arc-swap::load`) |
| **1T Uncontended `load_owned()+drop()`** | `arc-swap::load_full()`: 11.48 ns/op | **2.66–2.68 ns/op** | **4.3×** (`3.2×` vs `sdd::AtomicShared`) |
| **Hot-12T Shared Read (`clone+drop`)** | `std::sync::Arc`: 29.8–37.5 Mops/s | **885.0–886.7 Mops/s · 26.7 µs settle** | **23.6×–29.7×** (beats per-op scoped `seize`, `crossbeam`, `sdd::Guard`) |
| **Hot-12T Shared Read (`load_owned()`)** | `arc-swap::load_full()`: 29.3–29.4 Mops/s | **864.2–1,379.9 Mops/s** | **29.4×–47.0×** (`3.8×` vs scoped `arc-swap::load()`) |
| **Active Hot-Reload (11R+1W, 100 µs swaps)** | `arc-swap::load_full()`: 26.9–28.0 Mops/s | **832.3–833.7 Mops/s** | **29.8×–31.0×** (`63.4×` vs `sdd::AtomicShared`) |
| **Xfer-6×6 Cross-Thread Owned Transfer** | `std::Arc`: 22.17 · `Deferred-FxHash`: 78.73 Mops/s | **117.66 Mops/s** | **#1 fastest** (`5.31×` vs `Arc`, `7.70×` vs `load_full`) |
| **Atomic Load → 6×6 SPSC** | `arc-swap::load_full()`: 11.47 Mops/s | **108.17 Mops/s** | **9.4×** |
| **Pool64K-12T (`sota_bench`)** | `Deferred-FxHash`: 110.9 M/s · 24.6 MB · 106.4 ms | **206.22 Mops/s · 416 KB · 42.8 µs** | **#1 fastest · 59.2× less RAM · 2,486× faster settle** |
| **Pool256K-6×6 (`micro_bench`)** | `L0+FxHash`: 5.89 M/s · 98.3 MB · 408.2 ms | **31.48 Mops/s · 416 KB · 110.3 µs** (`ov: 0`) | **5.35× · 236.4× less RAM · 3,700× faster settle** |
| **12T Parallel `new()` (240K objs)** | `std::sync::Arc::new()`: 22.67 M/s | **59.41 M allocs/s** | **2.62× faster than `std::Arc::new()`** |
| **50K Single-Epoch Drop Storm** | Exact Bit-63 Mode 2 spill + reclaim | **12.1 ms** (`50000/50000` drops, `0` leaks) | **0 residual 3-core failures** |
| **12T Zero-Copy Pub/Sub Broker (7.5M Msgs)** | `Arc`+`arc-swap`: 7.69 M/s (`p99` 3.55 ms) · `L0+Hash`: 5.13 M/s (41 MB, 376 ms max) | **31.99 M msgs/s · `p99` 26.0 µs · 352.4 KB · 4.02 ms max settle** | **4.16× vs `Arc` (`136×` lower `p99`) · 6.24×, 116.3× less RAM & 93.4× lower max settle vs `L0+Hash`** |

---

## How It Works

![Architecture: zero-atomic hot path and algebraic epoch reclamation](docs/charts/architecture_pipeline.svg)

### 1. Per-Thread 64-Byte `HotTls` State Machine
Every thread owns a cache-line-aligned `HotTls` block read via a single local pointer and checked against a single relaxed `GLOBAL_EPOCH_WORD` load:
- **Mode 0 (Front Cache)**: caches the hottest single object ID with a bit-packed 20-bit signed delta + bit-20 overflow guard. A hot `clone()` or `drop()` is a single register increment/decrement (~0.98 ns on M3 Pro).
- **L0 Filter (64-Slot Direct-Mapped Cache)**: absorbs small working sets (`<= 64` hot objects) before switching into streaming Mode 1 after 32 consecutive misses.
- **Mode 1 (32 KB L1 $\mathbb{F}_{2^{31}-1}$ SIMD Sketch)**: each of the 2,048 buckets is a single 16-byte SIMD register (`uint32x4_t` on ARM64 NEON, `__m128i` SSE2 on `x86_64`) storing four power sums $[S_0, S_1, S_2, S_3] \bmod (2^{31}-1)$. Cloning object `id` adds $+[1, \text{id}, \text{id}^2, \text{id}^3]$ into two independent buckets; dropping subtracts it.
- **Mode 2 (Bit-63 Exact Spill Map)**: when a drop storm or symmetric disjoint churn threatens sketch capacity, Bit 63 of `GLOBAL_EPOCH_WORD` flips all threads into an exact `FastDeltaMap31` without adding any extra check or load to the Mode 0/1 fast paths.

### 2. Cross-Core Algebraic Antimatter Annihilation
Epochs use a lock-free double-buffered Dekker barrier (`Bank[0]` / `Bank[1]`). During `settle_epoch()`, the settler merges all threads' retired banks using 256-bit AVX2 (runtime-dispatched or compile-time `target-feature=+avx2`) or 128-bit NEON merge-and-zero loops. Any object cloned on Core A and dropped on Core B within the same epoch contributes $+v + (-v) \equiv 0 \pmod{2^{31}-1}$ and vanishes before decoding begins.

### 3. Degree-2 Berlekamp–Massey Hankel Peeling + Cold Exact Gauss
Only objects with a **non-zero net delta** across the epoch survive the merge. Each surviving bucket is peeled using Degree-1 and Degree-2 Berlekamp–Massey syndrome decoding:
- Even when two distinct survivors collide in a bucket with equal and opposite signs ($d_1 + d_2 = 0 \implies S_0 = 0$), the Hankel determinant $H_2 = S_0 S_2 - S_1^2 = -S_1^2 \neq 0$ recovers both roots in closed form via 29-squaring modular square root ($\sqrt{D} = D^{2^{29}} \bmod (2^{31}-1)$), pushing capacity to the random-graph 3-core threshold (~3,430 net survivors in 32 KB).
- Rare sub-threshold triple parallel edges or small $K_{3,3}$ 3-cores are resolved on the cold path via full-column-rank $\mathbb{F}_{2^{31}-1}$ Gaussian elimination (`solve_residual_gauss`), accepted only when `rank == cols` and all buckets clear to `0`.

### 4. Adaptive 60-Lane Churn Guard (`A2`) & 1-Epoch Quarantine
- **60-Lane Linear Counting (`A2`)**: Mode 1 monitors distinct non-zero bucket density across 60 randomized `s[1]` lanes with `ops`-drift coherence checks and Cruise/Alert stride tightening. This catches both asymmetric drop storms (`50K` drops) and perfectly symmetric disjoint churn ($+N$ clones on set $A$ paired with $-N$ drops on disjoint set $B$ where global net balance is `0`), while remaining immune to hot-object multiplicity (zero false positives in `PubSub`).
- **1-Epoch Quarantine**: an object whose reconciled reference count hits `0` in epoch $E$ is quarantined for one full subsequent epoch before physical `Drop` and slab release, eliminating cross-epoch skew use-after-free.

---

## Formal Verification (10 Layers)

`spectral-arc` is verified across ten independent layers documented in [`crates/spectral-arc/SPEC.md`](crates/spectral-arc/SPEC.md) and reproducible via [`scripts/verify_all.sh`](scripts/verify_all.sh):

| Layer | Artifact | Scope |
|---|---|---|
| **1. Lean 4 Field Proofs** | [`Field31Proofs.lean`](crates/spectral-arc/spec/Field31Proofs.lean) | 10 kernel-checked theorems (`mul_lazy`, `add_lazy`, `fold_lazy`, `merge_lazy_sound`, `INV2`, 29-squaring `sqrt_mod`, Degree-2 Hankel zero-sum invertibility; zero `sorry`) |
| **2. Unbounded Protocol Proofs** | [`spectral_epoch.qnt`](crates/spectral-arc/spec/spectral_epoch.qnt) + [`SpectralEpochProofs.lean`](crates/spectral-arc/spec/SpectralEpochProofs.lean) | `p1_no_uaf`, `p2_conservation`, `p3_epoch_window`, `p2_handles_nonneg` for arbitrary finite thread sets and unbounded epochs (Quint + Veil 2.0 + Lean 4 kernel) |
| **3. Concrete `HotTls` Refinement** | [`HotTlsRefinement.lean`](crates/spectral-arc/spec/HotTlsRefinement.lean) | 18 kernel-checked theorems: bit-exact `UInt64` Mode-0/Mode-1 hot/cold soundness + multi-thread forward simulation (`refine : ConcreteState -> AbstractState`) transferring `P1` & `P2` |
| **4. Kani Symbolic MIR Proofs** | `#[cfg(kani)] mod kani_proofs` in [`epoch.rs`](crates/spectral-arc/src/epoch.rs) & [`field31.rs`](crates/spectral-arc/src/field31.rs) | 18 CBMC/CaDiCaL proofs directly on Rust MIR over all $2^{64}$ / $2^{256}$ bit patterns |
| **5. Rust ↔ Lean 4 SyncOracle** | [`SyncOracle.lean`](crates/spectral-arc/spec/SyncOracle.lean) | Imports compiled `.olean` proofs directly: verifies 18/18 constant lockstep, 3,779 differential vectors (including live SIMD `Bucket31::merge_from`), an 83-step live `HotTls` RAM trace across all 16 transitions, and 3 rejected mutations |
| **6. Explicit-State Model Check** | `quint verify --backend veil` | 369,733 reachable states (0 violations), 3 reachability observations, plus 16-state buggy-relay UAF reproduction ([`spectral_epoch_buggy_relay.qnt`](crates/spectral-arc/spec/spectral_epoch_buggy_relay.qnt)) |
| **7. Loom RC11 Weak-Memory** | [`loom_model.rs`](crates/spectral-arc/tests/loom_model.rs) | Exhaustive RC11 checking of Dekker `fence(SeqCst)`, 1-epoch quarantine, `load_owned()` vs `swap()`, and lock-free segment CAS + 3 `#[should_panic]` mutations |
| **8. Miri Strict Provenance & Tree Borrows** | [`miri_audit.rs`](crates/spectral-arc/tests/miri_audit.rs) + [`algebraic.rs`](crates/spectral-arc/tests/algebraic.rs) | Passes `-Zmiri-strict-provenance -Zmiri-tree-borrows` with zero-leak teardown on exact production constants (`BUCKET_COUNT = 2048`, `SEG_BITS = 15`, `M1_SHIFT = 8`, `SNAP_LEN = 60`) |
| **9. Adversarial Fuzzer → Lean 4 Validator** | [`adversarial_trace_fuzz.rs`](crates/spectral-arc/tests/adversarial_trace_fuzz.rs) + [`TraceValidator.lean`](crates/spectral-arc/spec/TraceValidator.lean) | Multi-seed randomized fuzzer covering all 10 rare transitions on unmodified production code, validated by `TraceValidator.lean` (5 soundness theorems + 4 rejected trace mutations) |
| **10. Runtime Monitor & Symmetric Churn** | [`conformance_monitor.rs`](crates/spectral-arc/tests/conformance_monitor.rs) + [`symmetric_churn.rs`](crates/spectral-arc/tests/symmetric_churn.rs) | PObserve-style live oracle (+ 3 mutations), 1T/12T/48T symmetric disjoint churn (`A2`), workspace release tests, Clippy, rustdoc, MSRV 1.85, and publish dry-run |

### Real Bugs Caught by Verification Before Release

1. **Mixed-ordering Dekker barrier (Loom)**: upgraded double-buffered epoch switching from mixed `SeqCst`/`Release` loads to pure RC11 `Release`/`Acquire` + single `fence(Ordering::SeqCst)`.
2. **Multi-hop `AtomicSpectralArc` cross-epoch relay UAF (Lean 4 inductive invariant + Veil 2.0 16-state counterexample)**: fixed via `SeqCst` atomic load in `load_owned()` paired with `swap(SeqCst)` + `sync_epoch_seqcst()` on the cold writer path, establishing $S_{\text{ep}} <_S L_R <_S SW_W <_S L_W$ at zero hot-path cost.
3. **Cold-path `&mut FastLocalCold` aliasing UB (Miri Tree Borrows)**: resolved by threading `cold: &mut FastLocalCold` explicitly instead of re-deriving `&mut *hot.cold_ptr`.
4. **`Box` `noalias` retag hazard on `SpectralBank.buckets` (Miri Tree Borrows on production constants)**: resolved by owning each 32 KB bank via a single root raw pointer (`*mut Bucket31` freed in `Drop`), giving all accesses one shared provenance.

---

## Reproducing Benchmarks & Verification

```bash
# Run workspace tests (release)
cargo test --workspace --release -- --test-threads=1

# Run full 10-layer verification suite (requires Lean 4, Quint/Veil, Kani, nightly Miri)
./scripts/verify_all.sh

# Microbenchmarks, Pub/Sub broker showcase, and SOTA comparison suite
# Auto-scales to host CPU count; override via SPECTRAL_THREADS=12 / SPECTRAL_PAIRS=5
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin micro_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin pubsub_broker_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin sota_bench
```

### Side-by-Side Linux `x86_64` & macOS `aarch64` CI Benchmarks

Trigger the **[Benchmarks workflow](.github/workflows/benchmarks.yml)** via GitHub Actions (`workflow_dispatch`) to run `micro_bench`, `pubsub_broker_bench`, and `sota_bench` natively on both Linux `x86_64` and macOS `aarch64` (with configurable `threads`, `pubsub_pairs`, and `linux_runner`, e.g. `ubuntu-24.04-16-cores`). Raw `.txt` outputs and a combined `SIDE_BY_SIDE.md` comparison are uploaded as workflow artifacts (and optionally committed under `bench-results/`).

---

## Repository Layout

```text
.
├── crates/spectral-arc/          # Publishable zero-dependency crate (MSRV 1.85)
│   ├── src/                      # Public API, 3-mode HotTls engine, F_{2^31-1} NEON/SSE2/AVX2
│   ├── tests/                    # Algebraic, Loom, Miri, symmetric churn, conformance monitor, adversarial fuzz
│   ├── spec/                     # Lean 4 proofs, Quint/Veil models, SyncOracle, TraceValidator
│   └── SPEC.md                   # Formal specification & threat-model documentation
├── benchmarks/                   # SOTA comparison harnesses (std::Arc, arc-swap, crossbeam, seize, sdd, haphazard, L0+FxHash)
├── docs/charts/                  # Neutral SVG benchmark & architecture diagrams
├── scripts/verify_all.sh         # End-to-end 10-layer verification runner
└── .github/workflows/            # CI + formal verification (ci.yml) & Linux/macOS benchmarks (benchmarks.yml)
```

---

## License

Licensed under the [MIT License](LICENSE.md).
