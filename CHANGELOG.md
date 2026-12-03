# Changelog

All notable changes to `spectral-arc` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-03

### Fixed
- **124-lane `A2` linear-counting guard**: widened `SNAP_LEN` from 60 to 124 lanes (`SnapSlot` = 512 bytes, `ALERT = 74`, `SOFT = 104`, `HARD = 110`), shrinking estimator variance by 1.44× and driving single-epoch burst false negatives below `1.2e-6` while preserving zero steady-state false positives.

### Changed
- **Documentation & `crates.io` presentation**: embedded all four benchmark and architecture charts into the `crates.io` README, placed status badges inline, tightened README and rustdoc prose, and updated `Usage` to `cargo add spectral-arc`.
- **CI**: upgraded GitHub Actions workflows to Node 24 versions (`actions/checkout@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`).

## [0.1.1] - 2026-12-03

### Fixed
- **macOS debug-build TLS alignment**: avoid over-aligning `thread_local!` `HotTls` to 64 bytes on Apple targets where Mach-O TLV only guarantees 16-byte alignment (`rust-lang/rust#110602`), eliminating a misaligned pointer dereference panic under `debug_assertions`.
- **`crates.io` / `docs.rs` math formatting**: replaced raw `$...$` LaTeX in crate `README.md`, `Cargo.toml`, and `rustdoc` comments with clean Unicode.
- **MSRV 1.85 dev-dependency isolation**: moved `loom` under `[target.'cfg(loom)'.dev-dependencies]` so `cargo test -p spectral-arc` requires zero external crates on MSRV 1.85.

### Changed
- Added AMD EPYC 9V74 (Zen 4, AVX2) Linux `x86_64` CI benchmark results to documentation.

## [0.1.0] - 2026-12-03

### Added
- **`SpectralArc<T>`**: 8-byte zero-atomic, zero-fence reference-counted smart pointer backed by a 3-mode `HotTls` engine (Mode 0 front cache, 64-slot L0 filter, Mode 1 32 KB GF(2³¹ − 1) SIMD Invertible Bloom Sketch, Mode 2 Bit-63 exact fallback map).
- **`AtomicSpectralArc<T>`**: 8-byte atomically swappable pointer with wait-free `load_owned()` returning a full owned `Send + Sync` `SpectralArc<T>`.
- **SIMD backends**: ARM64 NEON (`uint32x4_t`), `x86_64` SSE2 (`__m128i`) + runtime-dispatched and compile-time 256-bit AVX2 (`__m256i`) merge-and-zero, and portable scalar fallback (MSRV 1.85, zero runtime dependencies).
- **Algebraic reclamation & churn protection**: Degree-2 Berlekamp–Massey Hankel peeling with 29-squaring GF(2³¹ − 1) square root, cold-path full-column-rank Gaussian elimination fallback (`solve_residual_gauss`), 60-lane Adaptive Coherent Linear-Counting `A2` churn guard, lock-free 2-level segmented slab directory, 1-epoch quarantine, and bounded spin-then-yield epoch settlement (`spawn_settler`, `quiescent`, `quiescent_scope`).
- **10-layer formal verification suite** (`scripts/verify_all.sh`): Lean 4 algebraic field proofs (`Field31Proofs.lean`), Quint + Veil 2.0 + Lean 4 unbounded protocol proofs (`SpectralEpochProofs.lean`), concrete `HotTls` bit-exact & forward-simulation refinement (`HotTlsRefinement.lean`), 18 Kani symbolic MIR proofs, compiled `.olean` Rust ↔ Lean 4 `SyncOracle.lean`, Veil explicit-state model checking, Loom RC11 weak-memory models, Miri Tree Borrows + Strict Provenance audits on production constants, adversarial 10-transition fuzzer → `TraceValidator.lean`, and runtime conformance / symmetric churn suites.
- **Benchmark suite & CI**: `micro_bench`, `pubsub_broker_bench`, and `sota_bench` with automatic parallelism scaling (`SPECTRAL_THREADS` / `SPECTRAL_PAIRS`), plus GitHub Actions workflows for full CI verification and side-by-side Linux `x86_64` & macOS `aarch64` benchmarks.
