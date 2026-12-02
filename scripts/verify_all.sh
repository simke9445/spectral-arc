#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LEAN_BIN="${LEAN_BIN:-$HOME/.quint/veil/elan/toolchains/leanprover--lean4---v4.35.0/bin/lean}"
MIRI_TOOLCHAIN="${MIRI_TOOLCHAIN:-nightly-2026-08-21}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/spectral-arc-verify.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [1/8] Lean 4 Algebraic Field Proofs (F_{2^31-1}) ==="
"$LEAN_BIN" crates/spectral-arc/spec/Field31Proofs.lean

echo "=== [2/8] Quint + Veil 2.0 + Lean 4 Unbounded Abstract Protocol Proof ==="
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch \
  --invariants p1_no_uaf p2_conservation p3_epoch_window p2_handles_nonneg \
  --proofs crates/spectral-arc/spec/SpectralEpochProofs.lean

echo "=== [3/8] Lean 4 Concrete HotTls Bit-Exact & Forward-Simulation Refinement Proof ==="
"$LEAN_BIN" crates/spectral-arc/spec/HotTlsRefinement.lean

echo "=== [4/8] Veil 2.0 Compiled Explicit-State Model Check + Observations + Mutation ==="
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

echo "=== [5/8] Loom Exhaustive RC11 Weak-Memory Models + 3 Mutation Checks ==="
RUSTFLAGS="--cfg loom" cargo test --release -p spectral-arc --test loom_model

echo "=== [6/8] Miri Strict Provenance + Tree Borrows + Zero-Leak Audit ==="
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" \
  cargo +"$MIRI_TOOLCHAIN" miri test -p spectral-arc --test algebraic
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" \
  cargo +"$MIRI_TOOLCHAIN" miri test -p spectral-arc --test miri_audit -- --test-threads=1

echo "=== [7/8] 10-Transition Adversarial Multi-Mode Fuzzer -> Lean 4 TraceValidator + 4 Mutations ==="
"$LEAN_BIN" crates/spectral-arc/spec/TraceValidator.lean
TRACE_FILE="$TMP_DIR/adversarial_trace.tsv"
SPECTRAL_TRACE_OUT="$TRACE_FILE" cargo test --release -p spectral-arc --test adversarial_trace_fuzz -- --nocapture
"$LEAN_BIN" --run crates/spectral-arc/spec/TraceValidator.lean "$TRACE_FILE"

# Non-vacuity mutation checks proving Lean 4 TraceValidator rejects P1, P2, P6, and ABA violations
check_reject() {
  local name="$1"
  local file="$2"
  if "$LEAN_BIN" --run crates/spectral-arc/spec/TraceValidator.lean "$file"; then
    echo "ERROR: TraceValidator mutation '$name' unexpectedly passed!"
    exit 1
  else
    echo "OK: TraceValidator rejected injected '$name' mutation"
  fi
}

printf "CREATE 1 4096\nPHYS_DROP 1\nEND\n" > "$TMP_DIR/mut_p1_uaf.tsv"
check_reject "P1 premature drop (UAF)" "$TMP_DIR/mut_p1_uaf.tsv"

printf "CREATE 1 4096\nRELEASE 1\nPHYS_DROP 1\nPHYS_DROP 1\nEND\n" > "$TMP_DIR/mut_p2_double_free.tsv"
check_reject "P2 double free" "$TMP_DIR/mut_p2_double_free.tsv"

printf "CREATE 1 4096\nRELEASE 1\nSETTLE_BEGIN\nSETTLE_END 0 0 0 0 0\nSETTLE_BEGIN\nSETTLE_END 0 0 0 0 0\nSETTLE_BEGIN\nSETTLE_END 0 0 0 0 0\nEND\n" > "$TMP_DIR/mut_p6_quarantine_leak.tsv"
check_reject "P6 unreclaimed past 3-epoch quarantine" "$TMP_DIR/mut_p6_quarantine_leak.tsv"

printf "CREATE 1 4096\nCREATE 2 4096\nEND\n" > "$TMP_DIR/mut_aba_live_reuse.tsv"
check_reject "ABA live slab address aliasing" "$TMP_DIR/mut_aba_live_reuse.tsv"

echo "=== [8/8] Runtime Conformance Monitor, Release Tests, Clippy, Rustdoc, Publish Dry-Run ==="
cargo test --workspace --release -- --test-threads=1
cargo clippy -p spectral-arc --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p spectral-arc --no-deps
cargo publish --dry-run -p spectral-arc --allow-dirty

echo "ALL 8 FORMAL VERIFICATION LAYERS PASSED!"
