# `spectral-arc`

Fast, lock-free `std::sync::Arc` and `arc-swap` alternative for high-throughput Rust backends — zero-atomic `clone()`/`drop()`, wait-free owned `load_owned()` across threads, channels, and `async`/`.await`, and a fixed 32 KB/core L1 memory footprint.

[![Crates.io](https://img.shields.io/crates/v/spectral-arc.svg)](https://crates.io/crates/spectral-arc)
[![docs.rs](https://docs.rs/spectral-arc/badge.svg)](https://docs.rs/spectral-arc)
[![CI & Formal Verification](https://github.com/simke9445/spectral-arc/actions/workflows/ci.yml/badge.svg)](https://github.com/simke9445/spectral-arc/actions/workflows/ci.yml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0-3fdd8c)](#)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-informational)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational)](LICENSE.md)

`spectral-arc` eliminates `Arc` refcount cache-line bouncing and `ArcSwap::load_full()` contention with **zero runtime dependencies** (MSRV 1.85, first-class ARM64 NEON and Linux/macOS `x86_64` SSE2 + runtime/compile-time AVX2 support):

- **`SpectralArc<T>`** — an 8-byte `Arc<T>` alternative (`Clone + Deref + Send + Sync`) whose `clone()` and `drop()` execute **zero atomic RMWs**, **zero memory fences**, and stay inside a **fixed 32 KB L1-resident per-core footprint** regardless of how many distinct objects stream through your service.
- **`AtomicSpectralArc<T>`** — an 8-byte lock-free swappable pointer (`ArcSwap` / RCU alternative) providing **`load_owned()`**: a wait-free owned load returning a full `SpectralArc<T>` (`Send + Sync`, freely movable across threads, channels, and `.await` points) with **zero atomic RMWs** and **zero cache-line bouncing**.

## Common Backend Use Cases

- **Hot-reloaded config, routing tables & feature flags (`Tokio` / `Axum` / `Tonic`)**: grab owned `SpectralArc<Config>` snapshots via `AtomicSpectralArc::load_owned()` and hold them across `.await` points or spawned tasks without `ArcSwap::load_full()` contention.
- **Zero-copy Pub/Sub brokers, WebSocket fan-out & market-data pipelines**: clone and transfer owned `SpectralArc<Frame>` handles across channels with constant ~350 KB reclamation RAM and sub-millisecond settle pauses.
- **Read-heavy hot-key caches (`DashMap<K, SpectralArc<V>>`)**: avoid single-core refcount bottlenecks on popular keys (JWKS signing keys, ML feature vectors, trending catalog entries).

---

## Quick Start

```rust
use spectral_arc::{AtomicSpectralArc, SpectralArc, quiescent, settle_full, spawn_settler};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

// Background settler stops and joins automatically on drop.
let _settler = spawn_settler(Duration::from_millis(2));

let config = Arc::new(AtomicSpectralArc::from_pointee(vec![1u64, 2, 3, 4]));

let reader = {
    let cfg = Arc::clone(&config);
    thread::spawn(move || {
        // Wait-free owned load: zero atomic RMWs, freely crosses threads and .await.
        let snap: SpectralArc<Vec<u64>> = cfg.load_owned();
        assert_eq!(snap.len(), 4);
        drop(snap);
        quiescent();
    })
};

// Lock-free hot reload.
config.store(SpectralArc::new(vec![10, 20, 30, 40]));
quiescent();
reader.join().unwrap();

drop(config);
quiescent();
let _ = settle_full();
```

---

## Architecture Overview

Conventional `std::sync::Arc<T>` and `arc_swap::ArcSwap::load_full()` bounce an atomic reference-count cache line across cores on every `clone()` / `drop()`. Deferred hash-map refcounting removes the hot-path atomic RMW, but under high-cardinality streaming (e.g., 256K+ distinct zero-copy frames per epoch), per-thread hash tables grow to tens of megabytes and cause 100+ ms settle pauses.

`spectral-arc` replaces per-thread hash tables with a **16-byte single-register SIMD Mersenne GF(2³¹ − 1) Invertible Bloom Sketch** (`uint32x4_t` on ARM64 NEON, `__m128i` SSE2 + 256-bit `__m256i` AVX2 merge-and-zero on `x86_64`, portable scalar fallback):

- **Algebraic Cross-Core Annihilation**: if Core A clones object `id` (`+[1, id, id^2, id^3]`) and Core B drops it (`-[1, id, id^2, id^3]`) in the same epoch, their vectors sum to `0` in GF(2³¹ − 1) before decoding begins.
- **Degree-2 Berlekamp–Massey Hankel Peeling + Cold Exact Gaussian Fallback**: even when two distinct survivors collide in a bucket with opposite signs (`d1 + d2 = 0`, `S0 = 0`), the Hankel determinant `H₂ = S₀·S₂ − S₁² = −S₁² ≠ 0` decodes both roots in closed form via 29-squaring `√D = D^(2²⁹) mod (2³¹ − 1)` (~3,430 net survivors in 32 KB). Rare sub-threshold triple parallel edges or small `K₃,₃` 3-cores are resolved uniquely via cold-path full-column-rank GF(2³¹ − 1) Gaussian elimination (`solve_residual_gauss`).
- **Adaptive Coherent 60-Lane Linear-Counting Guard (`A2`)**: Bit 63 of `GLOBAL_EPOCH_WORD` switches threads into an exact Mode 2 fallback map (`FastDeltaMap31`) with zero extra hot-path loads, catching both asymmetric drop storms and symmetric disjoint churn (`+N` on set `A`, `-N` on disjoint set `B`) while remaining immune to hot-object multiplicity.

---

## Benchmark Highlights

### Apple M3 Pro (12 Cores, `aarch64` NEON, `opt-level=3`, `lto="fat"`, `-C target-cpu=native`)

| Workload | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone()+checksum()+drop()`** | `std::sync::Arc`: 3.92–4.03 ns/op | **0.98 ns/op** (`sota_bench`) · **1.41 ns/op** (`micro_bench`) | **2.9×–4.0×** |
| **1T Uncontended `load_owned()+checksum()+drop()`** | `arc-swap::load_full()`: 4.80–5.00 ns/op | **0.99 ns/op** (`sota_bench`) · **1.40 ns/op** (`micro_bench`) | **3.6×–4.8×** (`7.7×` vs `sdd::AtomicShared`) |
| **Hot-12T `clone+drop`** | `std::sync::Arc`: 13.5–13.9 Mops/s | **5,442–5,836 Mops/s** | **392×–433×** |
| **Hot-12T `load_owned()`** | `arc-swap::load_full()`: 8.59–8.71 Mops/s | **5,420–5,471 Mops/s** | **622×–637×** (`2.9×` vs scoped `arc-swap::load()`) |
| **Active Hot-Reload (11R+1W, 100 µs swaps)** | `arc-swap::load_full()`: 8.42–9.82 Mops/s | **4,916–5,471 Mops/s** | **557×–584×** |
| **Atomic Load → 6×6 Cross-Core SPSC** | `arc-swap::load_full()`: 9.47 Mops/s | **497.3 Mops/s** | **52.5×** |
| **Pool1K-6×6 (1,024 objs)** | `L0+FxHash`: 301.2 Mops/s · 384 KB · 261 µs | **316.4 Mops/s · 416 KB · 96.9 µs** (`ov: 0`) | **1.05× · 2.7× faster settle** (`9.1×` vs `Arc`) |
| **Pool64K-6×6 (65K objs)** | `L0+FxHash`: 97.2 Mops/s · 24.6 MB · 37.4 ms | **196.5 Mops/s · 416 KB · 125.2 µs** (`ov: 0`) | **2.02× · 59.2× less RAM · 299× faster settle** |
| **Pool256K-6×6 (262K objs, 0% L0 hits)** | `L0+FxHash`: 39.2 Mops/s · 100.4 MB · 124.6 ms | **168.9 Mops/s · 416 KB · 76.1 µs** (`ov: 0`) | **4.31× · 241× less RAM · 1,637× faster settle** |
| **12T Parallel `new()` (240K objs)** | `std::sync::Arc::new()`: 138.0 M/s | **147.5 M/s** | **1.07× faster than `std::Arc::new()`** |
| **50,000-Object Single-Epoch Drop Storm** | Exact Bit-63 Mode 2 spill + reclaim | **5.7 ms** (`50000/50000` drops, `0` leaks) | **0 residual 3-core failures** |
| **12-Core Zero-Copy Pub/Sub Broker** | `Arc`+`arc-swap`: 8.13 M/s · `L0+Hash`: 38.5 M/s (41 MB, 171 ms max) | **79.95–83.64 M msgs/s · 352.4 KB · 243–281 µs avg / 0.90–1.05 ms max** | **9.8×–10.4× vs `Arc` · 2.1×–2.5×, 116.3× less RAM & 167×–189× lower max settle vs `L0+Hash`** |

### Linux `x86_64` (AMD EPYC 9V74 Zen 4, AVX2, 4 vCPUs, 12 Threads, GitHub `ubuntu-latest`)

| Workload (Linux `x86_64`, AMD EPYC 9V74) | Baseline | `spectral-arc` | Speedup / Savings |
|---|---|---:|---:|
| **1T Uncontended `clone()+drop()`** | `std::sync::Arc`: 4.54 ns/op | **2.63–2.73 ns/op** | **1.7×** |
| **1T Uncontended `load_owned()+drop()`** | `arc-swap::load_full()`: 11.48 ns/op | **2.66–2.68 ns/op** | **4.3×** (`3.2×` vs `sdd::AtomicShared`) |
| **Hot-12T Shared Read (`clone+drop`)** | `std::sync::Arc`: 29.8–37.5 Mops/s | **885.0–886.7 Mops/s · 26.7 µs settle** | **23.6×–29.7×** |
| **Hot-12T Shared Read (`load_owned()`)** | `arc-swap::load_full()`: 29.3–29.4 Mops/s | **864.2–1,379.9 Mops/s** | **29.4×–47.0×** |
| **Active Hot-Reload (11R+1W, 100 µs swaps)** | `arc-swap::load_full()`: 26.9–28.0 Mops/s | **832.3–833.7 Mops/s** | **29.8×–31.0×** (`63.4×` vs `sdd::AtomicShared`) |
| **Xfer-6×6 Cross-Thread Owned Transfer** | `std::Arc`: 22.17 · `Deferred-FxHash`: 78.73 Mops/s | **117.66 Mops/s** | **5.31× vs `Arc` · 7.70× vs `load_full`** |
| **Atomic Load → 6×6 SPSC** | `arc-swap::load_full()`: 11.47 Mops/s | **108.17 Mops/s** | **9.4×** |
| **Pool64K-12T (`sota_bench`)** | `Deferred-FxHash`: 110.9 M/s · 24.6 MB · 106.4 ms | **206.22 Mops/s · 416 KB · 42.8 µs** | **59.2× less RAM · 2,486× faster settle** |
| **Pool256K-6×6 (`micro_bench`)** | `L0+FxHash`: 5.89 M/s · 98.3 MB · 408.2 ms | **31.48 Mops/s · 416 KB · 110.3 µs** (`ov: 0`) | **5.35× · 236.4× less RAM · 3,700× faster settle** |
| **12T Parallel `new()` (240K objs)** | `std::sync::Arc::new()`: 22.67 M/s | **59.41 M allocs/s** | **2.62× faster than `std::Arc::new()`** |
| **12T Zero-Copy Pub/Sub Broker (7.5M Msgs)** | `Arc`+`arc-swap`: 7.69 M/s · `L0+Hash`: 5.13 M/s (41 MB, 376 ms max) | **31.99 M msgs/s · `p99` 26.0 µs · 352.4 KB · 4.02 ms max** | **4.16× vs `Arc` (`136×` lower `p99`) · 6.24×, 116.3× less RAM & 93.4× lower max settle vs `L0+Hash`** |

Charts and full benchmark harnesses live in the [GitHub repository](https://github.com/simke9445/spectral-arc).

---

## Formal Verification (10 Layers)

Documented in [`SPEC.md`](SPEC.md) and reproducible end-to-end via `./scripts/verify_all.sh`:

1. **Lean 4 Algebraic Field Proofs** ([`spec/Field31Proofs.lean`](spec/Field31Proofs.lean)) — 10 kernel-checked theorems on GF(2³¹ − 1) arithmetic, branchless SIMD folds, `INV2`, 29-squaring `sqrt_mod`, and Degree-2 Hankel invertibility.
2. **Unbounded Lean 4 Protocol Proofs** ([`spec/spectral_epoch.qnt`](spec/spectral_epoch.qnt) + [`spec/SpectralEpochProofs.lean`](spec/SpectralEpochProofs.lean)) — proves `p1_no_uaf`, `p2_conservation`, `p3_epoch_window`, and `p2_handles_nonneg` for arbitrary finite thread sets and unbounded epochs via Quint + Veil 2.0 + Lean 4.
3. **Lean 4 `HotTls` Bit-Exact & Forward-Simulation Refinement** ([`spec/HotTlsRefinement.lean`](spec/HotTlsRefinement.lean)) — 18 kernel-checked theorems transferring `P1` & `P2` from the concrete 3-mode `HotTls` implementation to the abstract protocol.
4. **Kani Symbolic MIR Proofs** — 18 CBMC/CaDiCaL harnesses directly on Rust MIR over all 2⁶⁴ / 2²⁵⁶ bit patterns.
5. **Rust ↔ Lean 4 `SyncOracle.lean`** ([`spec/SyncOracle.lean`](spec/SyncOracle.lean)) — imports compiled `.olean` proofs directly to verify 18/18 constant lockstep, 3,779 differential vectors (including live SIMD `Bucket31::merge_from`), an 83-step live `HotTls` RAM trace across all 16 transitions, and 3 rejected mutations.
6. **Veil 2.0 Explicit-State Model Check** — 369,733 reachable states (0 violations), 3 reachability observations, plus 16-state buggy-relay UAF reproduction.
7. **Loom Exhaustive RC11 Models** ([`tests/loom_model.rs`](tests/loom_model.rs)) — Dekker `fence(SeqCst)`, 1-epoch quarantine, `load_owned()` vs `swap()`, and lock-free segment CAS + 3 `#[should_panic]` mutations.
8. **Miri Strict Provenance + Tree Borrows** ([`tests/miri_audit.rs`](tests/miri_audit.rs), [`tests/algebraic.rs`](tests/algebraic.rs)) — verified on exact production constants with zero-leak teardown.
9. **Adversarial 10-Transition Fuzzer → Lean 4 `TraceValidator.lean`** — randomized trace fuzzing validated by Lean 4 + 4 rejected trace mutations.
10. **Runtime Conformance Monitor & Symmetric Churn (`A2`)** — live oracle (+ 3 mutations), 1T/12T/48T symmetric churn tests, MSRV 1.85, Clippy, rustdoc, and publish dry-run.

---

## Trade-Offs & Assumptions

1. **Delayed Reclamation (1–2 Epochs)**: `Drop::drop` runs on the settler thread after epoch settlement + 1-epoch quarantine, not synchronously on the dropping thread.
2. **Cooperative Quiescence (`A1`)**: worker threads should call `quiescent()` or `quiescent_scope(...)` before parking or blocking indefinitely on I/O so reclamation does not stall (stalling affects reclamation latency, never memory safety).
3. **Extreme Simultaneous Burst Residual Boundary (`A2`)**: asymmetric drop storms and symmetric disjoint churn are caught by the 60-lane Adaptive Coherent Linear-Counting guard (`snap_id >= 256` forces Mode 2 fallback). An adversarial simultaneous burst exceeding ~3,430 distinct net survivors within one un-synced blind window is explicitly detected and reported (`SettleStats::residual_buckets > 0`) rather than mis-decoded.

---

## License

Licensed under the [MIT License](LICENSE.md).
