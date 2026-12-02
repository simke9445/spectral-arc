# `antimatter-arc` Workspace (`spectral-arc`)

This workspace contains:

- **[`crates/spectral-arc`](crates/spectral-arc/)** — Clean, zero-dependency public Rust crate implementing `SpectralArc<T>` and `AtomicSpectralArc<T>` (v5: Mersenne $\mathbb{F}_{2^{31}-1}$ 16-byte single-register NEON/SSE2 sketches, lock-free 2-level segmented slab directory, wait-free `load_owned()`), along with its formal specification ([`SPEC.md`](crates/spectral-arc/SPEC.md)), Quint specifications, Lean 4 kernel-checked proofs, Loom RC11 models, Miri UB/leak suite, and PObserve-style runtime conformance monitor.
- **[`benchmarks`](benchmarks/)** — Complete evolution history (`v1` → `v5`), SOTA comparison harnesses (`std::sync::Arc`, `arc-swap 1.9.5`, `crossbeam-epoch 0.9.21`, `seize 0.5.1`, `sdd 4.10.3`, `haphazard 0.1.8`, `BiasedArc`, `Deferred-Log`, `L0 + Deferred-FxHash`), and the 12-core Zero-Copy Pub/Sub Broker showcase (`pubsub_broker_bench`).
- **[`scripts/verify_all.sh`](scripts/verify_all.sh)** — Reproducible end-to-end verification runner executing all 6 formal verification layers.

See [`crates/spectral-arc/README.md`](crates/spectral-arc/README.md) for benchmark results, architecture details, and honest trade-offs, and [`crates/spectral-arc/SPEC.md`](crates/spectral-arc/SPEC.md) for the formal properties, assumptions, and TCB audit.

## Quick Commands

```bash
# Run full workspace tests (unit + algebraic + conformance monitor + doctests)
cargo test --workspace --release -- --test-threads=1

# Run all 6 formal verification layers (Lean 4 + Quint/Veil + Loom + Miri + Monitor + Clippy/Doc)
./scripts/verify_all.sh

# Run v5 microbenchmarks & 12-core Pub/Sub Broker showcase
RUSTFLAGS="-C target-cpu=native" cargo run --release -p antimatter-benchmarks --bin v5_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p antimatter-benchmarks --bin pubsub_broker_bench
```
