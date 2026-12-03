# Changelog

All notable changes to `spectral-arc` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-03

### Added
- **`SpectralArc<T>`**: 8-byte zero-atomic, zero-fence reference-counted smart pointer backed by a 3-mode `HotTls` engine (Mode 0 front cache, 64-slot L0 filter, Mode 1 32 KB $\mathbb{F}_{2^{31}-1}$ SIMD Invertible Bloom Sketch, Mode 2 Bit-63 exact fallback map).
- **`AtomicSpectralArc<T>`**: 8-byte atomically swappable pointer with wait-free `load_owned()` returning a full owned `Send + Sync` `SpectralArc<T>`.
- **SIMD backends**: ARM64 NEON (`uint32x4_t`), `x86_64` SSE2 (`__m128i`) + runtime-dispatched and compile-time 256-bit AVX2 (`__m256i`) merge-and-zero, and portable scalar fallback (MSRV 1.85, zero runtime dependencies).
- **Algebraic reclamation & churn protection**: Degree-2 Berlekamp–Massey Hankel peeling with 29-squaring $\mathbb{F}_{2^{31}-1}$ square root, cold-path full-column-rank Gaussian elimination fallback (`solve_residual_gauss`), 60-lane Adaptive Coherent Linear-Counting `A2` churn guard, lock-free 2-level segmented slab directory, 1-epoch quarantine, and bounded spin-then-yield epoch settlement (`spawn_settler`, `quiescent`, `quiescent_scope`).
- **10-layer formal verification suite** (`scripts/verify_all.sh`): Lean 4 algebraic field proofs (`Field31Proofs.lean`), Quint + Veil 2.0 + Lean 4 unbounded protocol proofs (`SpectralEpochProofs.lean`), concrete `HotTls` bit-exact & forward-simulation refinement (`HotTlsRefinement.lean`), 18 Kani symbolic MIR proofs, compiled `.olean` Rust ↔ Lean 4 `SyncOracle.lean`, Veil explicit-state model checking, Loom RC11 weak-memory models, Miri Tree Borrows + Strict Provenance audits on production constants, adversarial 10-transition fuzzer → `TraceValidator.lean`, and runtime conformance / symmetric churn suites.
- **Benchmark suite & CI**: `micro_bench`, `pubsub_broker_bench`, and `sota_bench` with automatic parallelism scaling (`SPECTRAL_THREADS` / `SPECTRAL_PAIRS`), plus GitHub Actions workflows for full CI verification and side-by-side Linux `x86_64` & macOS `aarch64` benchmarks.
