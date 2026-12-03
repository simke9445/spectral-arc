# Contributing to `spectral-arc`

Contributions, bug reports, benchmark reports on additional CPU architectures, and verification improvements are welcome.

## Development Requirements

- Rust **1.85+** (MSRV is tested in CI on `x86_64` Linux)
- Zero runtime dependencies in `crates/spectral-arc`

## Running Checks Locally

Before opening a pull request, run the standard Rust checks:

```bash
cargo test --workspace --release -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p spectral-arc --no-deps
cargo publish --dry-run -p spectral-arc --allow-dirty
```

### Formal Verification Layers

Changes touching `crates/spectral-arc/src/epoch.rs`, `src/field31.rs`, or `spec/` should also pass the verification layers affected (or the entire 10-layer pipeline via `./scripts/verify_all.sh`):

```bash
# Loom weak-memory model
RUSTFLAGS="--cfg loom" cargo test --release -p spectral-arc --test loom_model

# Miri Tree Borrows + Strict Provenance (nightly with miri component)
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test -p spectral-arc --test algebraic
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test -p spectral-arc --test miri_audit -- --test-threads=1

# Kani symbolic MIR proofs (18 harnesses)
cargo kani -p spectral-arc

# Full 10-layer verification (Lean 4, Quint + Veil 2.0, Kani, SyncOracle, Loom, Miri, TraceValidator)
./scripts/verify_all.sh
```

Note that `SyncOracle.lean` checks constant lockstep and bit-packing equivalence directly against compiled `.olean` artifacts of `Field31Proofs.lean` and `HotTlsRefinement.lean` — if you change any `HotTls` bit layout or field constant, update the Lean specification and re-verify `SyncOracle.lean`.

## Running Benchmarks

```bash
# Auto-scales to host parallelism; override with SPECTRAL_THREADS=12 / SPECTRAL_PAIRS=5
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin micro_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin pubsub_broker_bench
RUSTFLAGS="-C target-cpu=native" cargo run --release -p spectral-arc-benchmarks --bin sota_bench
```

## License

By contributing to `spectral-arc`, you agree that your contributions will be licensed under the [MIT License](LICENSE.md).
