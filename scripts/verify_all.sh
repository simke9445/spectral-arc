#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LEAN_BIN="${LEAN_BIN:-$HOME/.quint/veil/elan/toolchains/leanprover--lean4---v4.35.0/bin/lean}"
MIRI_TOOLCHAIN="${MIRI_TOOLCHAIN:-nightly-2026-08-21}"

echo "=== [1/6] Lean 4 Algebraic Field Proofs (F_{2^31-1}) ==="
"$LEAN_BIN" crates/spectral-arc/spec/Field31Proofs.lean

echo "=== [2/6] Quint + Veil 2.0 + Lean 4 Unbounded Kernel Proof Audit ==="
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch \
  --invariants p1_no_uaf p2_conservation p3_epoch_window p2_handles_nonneg \
  --proofs crates/spectral-arc/spec/SpectralEpochProofs.lean

echo "=== [3/6] Veil 2.0 Compiled Explicit-State Model Check + Observations + Mutation ==="
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch_2t --state-constraints stateBound
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch_2t --state-constraints stateBound --observation obs_reclaimed
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch_2t --state-constraints stateBound --observation obs_concurrent_load_and_swap
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch_2t --state-constraints stateBound --observation obs_cross_epoch_skew
if quint verify crates/spectral-arc/spec/spectral_epoch_buggy_relay.qnt \
  --backend veil --main spectral_epoch_buggy_relay --state-constraints stateBound; then
  echo "ERROR: non-vacuity mutation unexpectedly passed!"
  exit 1
else
  echo "OK: Veil reproduced expected 2-hop relay UAF in spectral_epoch_buggy_relay.qnt"
fi

echo "=== [4/6] Loom Exhaustive RC11 Weak-Memory Models + 3 Mutation Checks ==="
RUSTFLAGS="--cfg loom" cargo test --release -p spectral-arc --test loom_model

echo "=== [5/6] Miri Strict Provenance + Tree Borrows + Zero-Leak Audit ==="
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" \
  cargo +"$MIRI_TOOLCHAIN" miri test -p spectral-arc --test algebraic
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" \
  cargo +"$MIRI_TOOLCHAIN" miri test -p spectral-arc --test miri_audit -- --test-threads=1

echo "=== [6/6] Runtime Conformance Monitor, Release Tests, Clippy, Rustdoc, Publish Dry-Run ==="
cargo test --workspace --release -- --test-threads=1
cargo clippy -p spectral-arc --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p spectral-arc --no-deps
cargo publish --dry-run -p spectral-arc --allow-dirty

echo "ALL 6 FORMAL VERIFICATION LAYERS PASSED!"
