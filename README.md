# spectral-arc

[![Crates.io](https://img.shields.io/crates/v/spectral-arc.svg)](https://crates.io/crates/spectral-arc) [![docs.rs](https://docs.rs/spectral-arc/badge.svg)](https://docs.rs/spectral-arc) [![CI](https://github.com/simke9445/spectral-arc/actions/workflows/ci.yml/badge.svg)](https://github.com/simke9445/spectral-arc/actions/workflows/ci.yml) [![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-informational)](#) [![License: MIT](https://img.shields.io/badge/license-MIT-informational)](LICENSE.md)

Reference-counted smart pointers for Rust with zero atomics on `clone()` and `drop()`, wait-free owned atomic loads, and fixed 32 KB/thread memory. Zero runtime dependencies, MSRV 1.85.

`std::sync::Arc` keeps one atomic reference count per object. When many cores clone and drop the same object (shared routing tables, hot cache entries, fan-out message frames), they bounce that single cache line between cores and serialize throughput. Scoped reclamation crates (`arc-swap::load()`, `crossbeam-epoch`, `seize`) avoid refcount contention, but return guards tied to the current thread and stack frame; you cannot send them through a channel or hold them across an `.await`. Getting an owned `Arc` via `arc-swap::load_full()` brings the atomic contention back. Deferred per-thread hash tables remove hot-path atomics, but grow to tens or hundreds of megabytes under high-cardinality streaming and cause long reclamation pauses.

`spectral-arc` gives you two 8-byte owned types (`Send + Sync`, movable across threads, channels, and `.await`):

- `SpectralArc<T>`: `Arc<T>` replacement with zero atomic RMWs and zero fences on `clone()` and `drop()`.
- `AtomicSpectralArc<T>`: atomically swappable pointer (`ArcSwap` / RCU alternative) with wait-free `load_owned() -> SpectralArc<T>`.

## Trade-offs (read before using)

Do not replace `std::sync::Arc` with this crate by default. If your service is I/O- or database-bound, `Arc` contention is noise and `std::sync::Arc` is strictly simpler.

1. **Deferred `Drop` (1–2 epochs).** Destructors run asynchronously on the settler thread after epoch settlement and a 1-epoch quarantine (typically a few milliseconds). Do not wrap `File`, `TcpStream`, or locks that must release synchronously on the last `drop()`.
2. **Cooperative quiescence.** Threads actively calling `clone()`, `drop()`, or `load_owned()` advance through epochs automatically. Threads that park or block on long I/O must call `quiescent()` or wrap blocking waits in `quiescent_scope(|| ...)` so epoch reclamation does not wait on them. Stalling delays memory reclamation; it does not violate memory safety.
3. **Synchronous reads.** If you only read a field from a swapped config inside one function without spawning tasks or `.await`ing, `arc-swap::ArcSwap::load()` is simpler and needs no settler thread.

| Primitive | Owned (`Send + Sync`, `.await`, channels) | Hot-path atomics | Atomic swap/load | Streaming reclamation RAM | `Drop` timing |
|---|---|---|---|---|---|
| `std::sync::Arc` | Yes | 1 RMW / op | No | O(1) | Immediate |
| `arc-swap::load()` | No (guard) | 0 (fast path) | Yes | O(1) | Immediate / brief defer |
| `arc-swap::load_full()` | Yes | 1 RMW / op | Yes | O(1) | Immediate |
| `crossbeam-epoch` / `seize` | No (guard) | 0 | Yes | Proportional to retire rate | Deferred |
| `spectral-arc` | Yes | 0 | Yes (`load_owned`) | Fixed 32 KB/thread | Deferred (1–2 epochs) |

## Usage

```toml
[dependencies]
spectral-arc = "0.1"
```

```rust
use spectral_arc::{AtomicSpectralArc, SpectralArc, quiescent, settle_full, spawn_settler};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn main() {
    // Background settler stops and joins on drop.
    // You can also call settle_epoch() manually from an existing loop instead.
    let _settler = spawn_settler(Duration::from_millis(2));

    let routing = Arc::new(AtomicSpectralArc::from_pointee(vec![1u64, 2, 3, 4]));

    let worker = {
        let routing = Arc::clone(&routing);
        thread::spawn(move || {
            let snapshot: SpectralArc<Vec<u64>> = routing.load_owned();
            assert_eq!(snapshot.len(), 4);
            drop(snapshot);
            quiescent();
        })
    };

    routing.store(SpectralArc::new(vec![10, 20, 30, 40]));
    quiescent();
    worker.join().unwrap();

    drop(routing);
    quiescent();
    let _ = settle_full();
}
```

## Benchmarks

![Throughput and single-thread latency benchmarks](docs/charts/hero_throughput.svg)

![Fixed 416 KB memory and sub-150 microsecond settle pause comparison](docs/charts/memory_and_settle.svg)

![12-core zero-copy Pub/Sub broker comparison](docs/charts/pubsub_broker.svg)

### Apple M3 Pro (12 cores, aarch64 NEON, `-C target-cpu=native`, LTO fat)

| Workload | Baseline | `spectral-arc` | Ratio |
|---|---|---:|---:|
| 1T `clone + checksum + drop` | `std::Arc`: 3.92 ns | 0.98 ns | 4.0× |
| 1T `load_owned + checksum + drop` | `arc-swap::load_full`: 4.80 ns | 0.99 ns | 4.8× |
| Hot-12T shared read (`clone + drop`) | `std::Arc`: 13.5–13.9 Mops/s | 5,442–5,836 Mops/s | 392×–433× |
| Hot-12T shared read (`load_owned`) | `arc-swap::load_full`: 8.59–8.71 Mops/s | 5,420–5,471 Mops/s | 622×–637× |
| Hot-reload (11R+1W, 100 µs swaps) | `arc-swap::load_full`: 8.42–9.82 Mops/s | 4,916–5,471 Mops/s | 557×–584× |
| Atomic load -> 6×6 SPSC | `arc-swap::load_full`: 9.47 Mops/s | 497.3 Mops/s | 52.5× |
| Cross-core transfer (`Xfer-6×6`) | `std::Arc`: 9.85 Mops/s | 281.5 Mops/s | 28.6× |
| `Pool1K-6×6` (1,024 objs) | `L0+FxHash`: 301.2 Mops/s, 384 KB, 261 µs | 316.4 Mops/s, 416 KB, 96.9 µs | 1.05×, 2.7× settle |
| `Pool64K-6×6` (65,536 objs) | `L0+FxHash`: 97.2 Mops/s, 24.6 MB, 37.4 ms | 196.5 Mops/s, 416 KB, 125.2 µs | 2.02×, 59× RAM, 299× settle |
| `Pool256K-6×6` (262,144 objs) | `L0+FxHash`: 39.2 Mops/s, 100.4 MB, 124.6 ms | 168.9 Mops/s, 416 KB, 76.1 µs | 4.31×, 241× RAM, 1,637× settle |
| 12T parallel `new()` (240K objs) | `std::Arc::new`: 138.0 M/s | 147.5 M/s | 1.07× |
| 50K single-epoch drop storm | Mode-2 spill + reclaim | 5.7 ms (50,000/50,000 drops, 0 leaks) | — |
| 12-core Pub/Sub broker (7.5M msgs) | `Arc`+`arc-swap`: 8.13 M/s; `L0+Hash`: 38.5 M/s (41 MB, 171 ms max) | 79.95–83.64 M/s, 352.4 KB, 0.90–1.05 ms max | 9.8×–10.4× vs `Arc`; 116× RAM, 167×–189× max settle vs `L0+Hash` |

### Linux x86_64 (AMD EPYC 9V74, AVX2, 4 vCPUs, 12 threads, GitHub `ubuntu-latest`)

Run via [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml) (`rustc 1.100.1`, `-C target-cpu=native`, `SPECTRAL_THREADS=12`, `SPECTRAL_PAIRS=5`):

| Workload | Baseline | `spectral-arc` | Ratio |
|---|---|---:|---:|
| 1T `clone + drop` | `std::Arc`: 4.54 ns | 2.63–2.73 ns | 1.7× |
| 1T `load_owned + drop` | `arc-swap::load_full`: 11.48 ns | 2.66–2.68 ns | 4.3× |
| Hot-12T shared read (`clone + drop`) | `std::Arc`: 29.8–37.5 Mops/s | 885.0–886.7 Mops/s (26.7 µs settle) | 23.6×–29.7× |
| Hot-12T shared read (`load_owned`) | `arc-swap::load_full`: 29.3–29.4 Mops/s | 864.2–1,379.9 Mops/s | 29.4×–47.0× |
| Hot-reload (11R+1W, 100 µs swaps) | `arc-swap::load_full`: 26.9–28.0 Mops/s | 832.3–833.7 Mops/s | 29.8×–31.0× |
| Cross-core transfer (`Xfer-6×6`) | `std::Arc`: 22.17 Mops/s; `Deferred-FxHash`: 78.73 Mops/s | 117.66 Mops/s | 5.31× vs `Arc` |
| Atomic load -> 6×6 SPSC | `arc-swap::load_full`: 11.47 Mops/s | 108.17 Mops/s | 9.4× |
| `Pool64K-12T` | `Deferred-FxHash`: 110.9 M/s, 24.6 MB, 106.4 ms | 206.22 Mops/s, 416 KB, 42.8 µs | 1.86×, 59× RAM, 2,486× settle |
| `Pool256K-6×6` | `L0+FxHash`: 5.89 M/s, 98.3 MB, 408.2 ms | 31.48 Mops/s, 416 KB, 110.3 µs | 5.35×, 236× RAM, 3,700× settle |
| 12T parallel `new()` (240K objs) | `std::Arc::new`: 22.67 M/s | 59.41 M/s | 2.62× |
| 50K single-epoch drop storm | Mode-2 spill + reclaim | 12.1 ms (50,000/50,000 drops, 0 leaks) | — |
| 12T Pub/Sub broker (7.5M msgs) | `Arc`+`arc-swap`: 7.69 M/s (`p99` 3.55 ms); `L0+Hash`: 5.13 M/s (41 MB, 376 ms max) | 31.99 M/s, `p99` 26.0 µs, 352.4 KB, 4.02 ms max | 4.16× (`136×` `p99`) vs `Arc`; 116× RAM, 93× max settle vs `L0+Hash` |

## How it works

![Architecture: zero-atomic hot path and algebraic epoch reclamation](docs/charts/architecture_pipeline.svg)

Each thread keeps a 64-byte thread-local header (`HotTls`) checked against a single relaxed load of `GLOBAL_EPOCH_WORD`. Hot repeated access to one object stays in a single-slot register cache (Mode 0, bit-packed 20-bit counter + guard bit). Small working sets spill into a 64-entry direct-mapped L0 cache; after 32 consecutive misses, the thread switches to Mode 1 and writes directly into a 32 KB per-thread sketch (2,048 16-byte buckets).

Each bucket stores four 32-bit Newton power sums $[S_0, S_1, S_2, S_3] \bmod (2^{31}-1)$, which fits in one 128-bit SIMD register (`uint32x4_t` on NEON, `__m128i` on SSE2). Object creation precomputes $[1, \text{id}, \text{id}^2, \text{id}^3]$ once in the allocation header; `clone()` adds that vector to two buckets and `drop()` subtracts it. Epochs double-buffer two banks per thread behind a Dekker barrier. At `settle_epoch()`, the settler merges all threads' retired banks with 256-bit AVX2 or 128-bit NEON loops. Any object cloned on one core and dropped on another in the same epoch sums to zero and disappears before decoding.

Surviving buckets are peeled using Degree-1 and Degree-2 Berlekamp–Massey decoding. Even if two distinct survivors collide with opposite signs ($d_1 + d_2 = 0 \implies S_0 = 0$), the Hankel determinant $H_2 = S_0 S_2 - S_1^2 = -S_1^2 \neq 0$ still yields the quadratic locator polynomial, whose roots come out in 29 squarings ($\sqrt{D} = D^{2^{29}} \bmod (2^{31}-1)$). This moves capacity from the 2-core wall to the 3-core threshold (~3,430 net survivors in 32 KB). Rare sub-threshold 3-cores (e.g. triple parallel edges or $K_{3,3}$) fall back to full-column-rank Gaussian elimination over $\mathbb{F}_{2^{31}-1}$.

To handle bulk drop storms and symmetric disjoint churn ($+N$ clones on set $A$, $-N$ drops on disjoint set $B$), Mode 1 samples distinct non-zero bucket occupancy across 124 randomized `s[1]` lanes. If density crosses threshold, Bit 63 of `GLOBAL_EPOCH_WORD` flips threads into an exact Mode 2 map (`FastDeltaMap31`) with no extra hot-path load. Objects whose reconciled count hits zero in epoch $E$ wait in quarantine through epoch $E+1$ before physical `Drop` and slab reuse.

## Verification

See [`crates/spectral-arc/SPEC.md`](crates/spectral-arc/SPEC.md) for invariants and assumptions. Everything is wired into [`scripts/verify_all.sh`](scripts/verify_all.sh):

| Check | Files | What it checks |
|---|---|---|
| Lean 4 field proofs | [`Field31Proofs.lean`](crates/spectral-arc/spec/Field31Proofs.lean) | Lazy mul/add bounds, SIMD fold/merge soundness, `INV2`, 29-squaring `sqrt_mod`, Degree-2 zero-sum invertibility |
| Lean 4 protocol & refinement | [`spectral_epoch.qnt`](crates/spectral-arc/spec/spectral_epoch.qnt), [`SpectralEpochProofs.lean`](crates/spectral-arc/spec/SpectralEpochProofs.lean), [`HotTlsRefinement.lean`](crates/spectral-arc/spec/HotTlsRefinement.lean) | Unbounded-thread/epoch no-UAF and refcount conservation; bit-exact Mode 0/1/2 checks and forward simulation from `HotTls` |
| Kani | `#[cfg(kani)]` in [`epoch.rs`](crates/spectral-arc/src/epoch.rs), [`field31.rs`](crates/spectral-arc/src/field31.rs) | 18 bit-vector MIR proofs over `HotTls` packing and field arithmetic |
| Rust <-> Lean sync oracle | [`SyncOracle.lean`](crates/spectral-arc/spec/SyncOracle.lean) | Checks Rust constants, 3,779 differential vectors (including live SIMD `merge_from`), and an 83-step live `HotTls` trace directly against compiled `.olean` proofs (+ 3 mutation checks) |
| Veil explicit model check | `quint verify --backend veil` | 369,733 reachable states, reachability observations, and a buggy-relay UAF counterexample |
| Loom | [`loom_model.rs`](crates/spectral-arc/tests/loom_model.rs) | RC11 checking of Dekker `fence(SeqCst)`, quarantine, `load_owned` vs `swap`, and slab segment CAS (+ 3 mutation tests) |
| Miri | [`miri_audit.rs`](crates/spectral-arc/tests/miri_audit.rs), [`algebraic.rs`](crates/spectral-arc/tests/algebraic.rs) | `-Zmiri-strict-provenance -Zmiri-tree-borrows` on unmodified production constants with zero-leak teardown |
| Adversarial fuzz & churn | [`adversarial_trace_fuzz.rs`](crates/spectral-arc/tests/adversarial_trace_fuzz.rs), [`TraceValidator.lean`](crates/spectral-arc/spec/TraceValidator.lean), [`conformance_monitor.rs`](crates/spectral-arc/tests/conformance_monitor.rs), [`symmetric_churn.rs`](crates/spectral-arc/tests/symmetric_churn.rs) | Randomized 10-transition traces checked in Lean 4, runtime conformance monitor, and 1T/12T/48T symmetric churn tests |

## Running tests and benchmarks

```bash
# Debug and release workspace tests
cargo test --workspace -- --test-threads=1
cargo test --workspace --release -- --test-threads=1

# Full verification suite (requires Lean 4, Quint/Veil, Kani, nightly Miri)
./scripts/verify_all.sh

# Benchmarks (auto-scales to host CPUs; override with SPECTRAL_THREADS / SPECTRAL_PAIRS)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin micro_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin pubsub_broker_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin sota_bench
```

To run Linux `x86_64` and macOS `aarch64` benchmarks side-by-side on GitHub Actions and download the raw `.txt` outputs, dispatch [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml) manually (`workflow_dispatch`).

## License

MIT ([LICENSE.md](LICENSE.md)).
