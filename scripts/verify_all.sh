#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LEAN_BIN="${LEAN_BIN:-$HOME/.quint/veil/elan/toolchains/leanprover--lean4---v4.35.0/bin/lean}"
MIRI_TOOLCHAIN="${MIRI_TOOLCHAIN:-nightly-2026-08-21}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/spectral-arc-verify.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [1/10] Lean 4 Algebraic Field Proofs (F_{2^31-1}) ==="
"$LEAN_BIN" -o "$TMP_DIR/Field31Proofs.olean" crates/spectral-arc/spec/Field31Proofs.lean

echo "=== [2/10] Quint + Veil 2.0 + Lean 4 Unbounded Abstract Protocol Proof ==="
quint verify crates/spectral-arc/spec/spectral_epoch.qnt \
  --backend veil --main spectral_epoch \
  --invariants p1_no_uaf p2_conservation p3_epoch_window p2_handles_nonneg \
  --proofs crates/spectral-arc/spec/SpectralEpochProofs.lean

echo "=== [3/10] Lean 4 Concrete HotTls Bit-Exact & Forward-Simulation Refinement Proof ==="
"$LEAN_BIN" -o "$TMP_DIR/HotTlsRefinement.olean" crates/spectral-arc/spec/HotTlsRefinement.lean

echo "=== [4/10] Kani Symbolic MIR Proofs (18 Bit-Packing & F_{2^31-1} Harnesses) ==="
cargo kani -p spectral-arc

echo "=== [5/10] Rust <-> Lean 4 SyncOracle (Compiled .olean Lockstep + Live HotTls Trace + 3 Mutations) ==="
SYNC_FILE="$TMP_DIR/rust_lean_sync.tsv"
SPECTRAL_SYNC_OUT="$SYNC_FILE" cargo test --release -p spectral-arc --lib export_rust_lean_sync_oracle_vectors -- --nocapture
LEAN_PATH="$TMP_DIR" "$LEAN_BIN" --run crates/spectral-arc/spec/SyncOracle.lean "$SYNC_FILE"

check_sync_reject() {
  local name="$1"
  local file="$2"
  if LEAN_PATH="$TMP_DIR" "$LEAN_BIN" --run crates/spectral-arc/spec/SyncOracle.lean "$file"; then
    echo "ERROR: SyncOracle mutation '$name' unexpectedly passed!"
    exit 1
  else
    echo "OK: SyncOracle rejected injected '$name' mutation"
  fi
}

# Mutation 1: Constant drift (M1_SHIFT 8 -> 9)
sed 's/^CONST	M1_SHIFT	8$/CONST	M1_SHIFT	9/' "$SYNC_FILE" > "$TMP_DIR/mut_sync_const.tsv"
check_sync_reject "constant drift (M1_SHIFT 8 -> 9)" "$TMP_DIR/mut_sync_const.tsv"

# Mutation 2: Bit-check predicate drift on first BIT_CHECK line (col 9 = m0_fast)
awk -F'\t' 'BEGIN{OFS="\t"; done=0} $1=="BIT_CHECK" && !done { $9 = ($9=="0" ? "1" : "0"); done=1 } { print }' \
  "$SYNC_FILE" > "$TMP_DIR/mut_sync_bitcheck.tsv"
check_sync_reject "bit-check predicate drift (m0_fast flipped)" "$TMP_DIR/mut_sync_bitcheck.tsv"

# Mutation 3: Live HotTls P2 refcount conservation drift on MODE0_FAST_CLONE
awk -F'\t' 'BEGIN{OFS="\t"; done=0} $1=="TRACE_STEP" && $2=="MODE0_FAST_CLONE" && !done { $13 = $13 + 1; done=1 } { print }' \
  "$SYNC_FILE" > "$TMP_DIR/mut_sync_trace.tsv"
check_sync_reject "HotTls trace conservation drift (held +1)" "$TMP_DIR/mut_sync_trace.tsv"

echo "=== [6/10] Veil 2.0 Compiled Explicit-State Model Check + Observations + Mutation ==="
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

echo "=== [7/10] Loom Exhaustive RC11 Weak-Memory Models + 3 Mutation Checks ==="
RUSTFLAGS="--cfg loom" cargo test --release -p spectral-arc --test loom_model

echo "=== [8/10] Miri Strict Provenance + Tree Borrows + Zero-Leak Audit (Production Code) ==="
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" \
  cargo +"$MIRI_TOOLCHAIN" miri test -p spectral-arc --test algebraic
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" \
  cargo +"$MIRI_TOOLCHAIN" miri test -p spectral-arc --test miri_audit -- --test-threads=1

echo "=== [9/10] 10-Transition Adversarial Multi-Mode Fuzzer -> Lean 4 TraceValidator + 4 Mutations ==="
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

echo "=== [10/10] Symmetric Churn (A2), Runtime Conformance Monitor, Release Tests, Clippy, Rustdoc, Publish Dry-Run ==="
cargo test --workspace --release -- --test-threads=1
cargo clippy -p spectral-arc --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p spectral-arc --no-deps
cargo publish --dry-run -p spectral-arc --allow-dirty

echo "ALL 10 FORMAL VERIFICATION LAYERS PASSED!"
