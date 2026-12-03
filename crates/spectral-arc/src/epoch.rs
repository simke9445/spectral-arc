//! Lock-free double-buffered RC11 Dekker epoch engine with inline `const`-TLS hot paths:
//! - Mode 0: Inline 1-entry split-counter front cache (`last_clones` / `last_drops`, breaking
//!   store-to-load forwarding chains between `clone()` and `drop()`) backed by a 64-entry L0 filter
//! - Mode 1: Pure L1 16-byte single-register SIMD GF(2³¹ − 1) sketch with precomputed
//!   `BoxMeta` (zero hashing, zero squaring/cubing, zero GPR→SIMD moves on the hot path)
//! - Mode 2: Bit-63 net-balance overflow guard into exact compact open-addressed delta maps

use crate::field31::{self, Bucket31, Q31};
use crate::slab::{
    self, ALIVE_BIT, ID_BATCH_SIZE, MetaSlot, NEXT_ID_BLOCK, SEG_BITS, SEG_MASK, SEGMENTS,
};
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::cell::{Cell, UnsafeCell};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// L0 direct-mapped annihilation filter size: 64 entries * 8 bytes = 512 bytes (4 cache lines).
const L0_SIZE: usize = 64;
const L0_MASK: usize = L0_SIZE - 1;

/// Number of 16-byte buckets per thread bank (`B = 2048`, 32 KB per bank, 3-core capacity ~= 3,430).
pub const BUCKET_COUNT: usize = 2048;

const HALF_BUCKETS: usize = BUCKET_COUNT / 2;
const HALF_MASK: usize = HALF_BUCKETS - 1;

/// Packed 64-bit epoch word layout (enabling single-branch check + increment on `clone()` / `drop()`):
/// - Bits `0..=19` (20 bits): inline front-cache counter (`0..=1,048,575`, always `0` in `GLOBAL_EPOCH_WORD`)
/// - Bit `20` (1 bit): counter overflow guard bit (always `0` in stored words; `cnt + 1` sets bit 20
///   when `cnt == 1,048,575`, forcing a clean L0 flush without ever carrying into bit 21)
/// - Bits `21..=59` (39 bits): monotonic epoch number (549.7 billion epochs = >17,400 years at 1 ms/epoch)
/// - Bit `60` (1 bit): `QUIESCENT_BIT` (local only, never set in `GLOBAL_EPOCH_WORD`)
/// - Bit `61` (1 bit): `OVERFLOW_LOCAL_BIT` (local Mode 2 only, never set in `GLOBAL_EPOCH_WORD`)
/// - Bit `62` (1 bit): `STREAM_L1_BIT` (local Mode 1 only, never set in `GLOBAL_EPOCH_WORD`)
/// - Bit `63` (1 bit): `OVERFLOW_MODE_BIT` (global Mode 2 signal in `GLOBAL_EPOCH_WORD`)
const EPOCH_SHIFT: u32 = 21;
const CNT_GUARD_BIT: u64 = 1u64 << 20;
const CNT_MASK: u64 = CNT_GUARD_BIT - 1;
const OVERFLOW_MODE_BIT: u64 = 1u64 << 63;
const STREAM_L1_BIT: u64 = 1u64 << 62;
const OVERFLOW_LOCAL_BIT: u64 = 1u64 << 61;
const QUIESCENT_BIT: u64 = 1u64 << 60;
const EPOCH_BITS_MASK: u64 = ((1u64 << 39) - 1) << EPOCH_SHIFT;

/// Sentinel words (high flag bits set, low 21 bits zero -> `word + 1` never wraps or matches any global word).
const SENTINEL_UNINIT: u64 = STREAM_L1_BIT | OVERFLOW_LOCAL_BIT;
const SENTINEL_QUIESCENT: u64 = STREAM_L1_BIT | OVERFLOW_LOCAL_BIT | QUIESCENT_BIT;

#[inline(always)]
const fn decode_epoch(word: u64) -> u64 {
    (word & EPOCH_BITS_MASK) >> EPOCH_SHIFT
}

#[inline(always)]
const fn encode_epoch(epoch: u64) -> u64 {
    debug_assert!(epoch < (1u64 << 39));
    epoch << EPOCH_SHIFT
}

/// Mode 0 inline fast-path bit check (`record_unit_fast`): `diff = (w + 1) ^ g`.
#[inline(always)]
const fn mode0_fast_diff_hit(diff: u64, lp: u64, raw_ptr: u64) -> bool {
    ((diff >> (EPOCH_SHIFT - 1)) | (lp ^ raw_ptr)) == 0
}

/// Mode 0 `AtomicSpectralArc::load_owned` fast-path bit check: `diff = (w + 1) ^ g`.
#[inline(always)]
const fn atomic_load_mode0_diff_hit(diff: u64) -> bool {
    diff < CNT_GUARD_BIT
}

/// Mode 1 inline fast-path bit check (`record_unit_fast` & `atomic_load_owned_fast`).
#[inline(always)]
const fn mode1_fast_diff_hit(diff: u64) -> bool {
    ((diff ^ STREAM_L1_BIT) >> M1_SHIFT) == 0
}

/// Mode 1 cold stride-boundary check (`record_slow_cold` & `atomic_load_owned_cold`).
#[inline(always)]
const fn mode1_slow_hit(w: u64, g: u64) -> bool {
    ((w ^ (g | STREAM_L1_BIT)) >> M1_SHIFT) == 0
}

/// Mode 0 cold miss/saturation check (`record_slow_cold` & `atomic_load_owned_cold`).
#[inline(always)]
const fn mode0_slow_hit(w: u64, g: u64) -> bool {
    (w & !CNT_MASK) == g
}

/// Mode 2 cold overflow-map check (`record_slow_cold` & `atomic_load_owned_cold`).
#[inline(always)]
const fn mode2_slow_hit(w: u64, g: u64) -> bool {
    (g | OVERFLOW_LOCAL_BIT) == w
}

/// Mode 1 packed stride counter layout inside bits `0..=M1_SHIFT` of `clone_word` / `drop_word`:
/// - Bits `0..(M1_SHIFT)`: Mode-1 op counter (`base_cnt..M1_GUARD_BIT`), split per clone vs drop
///   (eliminating the store-to-load forwarding stall on a shared `biased_net` field and ensuring
///   single-thread alternating `+1/-1` symmetric churn still triggers regular occupancy checks!).
/// - Bit `M1_SHIFT`: Mode-1 stride guard bit (`M1_GUARD_BIT`, always `0` in stored Mode-1 words;
///   incrementing from `M1_MASK` sets bit `M1_SHIFT`, triggering a cold stride flush).
const M1_SHIFT: u32 = 8;
const M1_GUARD_BIT: u64 = 1u64 << M1_SHIFT;
const M1_MASK: u64 = M1_GUARD_BIT - 1;

const L0_NET_STRIDE: u32 = 128;
const NET_OVERFLOW_HARD: u64 = 2048;
/// 60 `s[1]` lanes (240 B, 16-byte aligned at offset 16 -> exact 15 NEON/SSE2 vectors!) +
/// `ops` (8 B) + `_pad` (8 B) = EXACTLY 256 bytes (2 Apple Silicon / 4 x86_64 cache lines).
///
/// Linear-counting variance shrinks by `sqrt(60/28) = 1.46x` vs 28 lanes, cleanly separating
/// steady-state mixed hot+cold workloads like `PubSub` (`K <= 1,250`, mean `42.3/60`, `sigma = 3.53`)
/// from approaching 3-core bursts (`K >= 2,200`, mean `53.0/60`, 1,230 below the `3,430` limit).
const SNAP_LEN: usize = 60;
/// Adaptive two-tier occupancy thresholds on `SNAP_LEN = 60` left-half buckets (`HALF_BUCKETS = 1024`):
/// - `ALERT` (`36/60`, `K ~= 938`, `> 2,490` slack): tightens Mode-1 flush stride & check cadence.
/// - `SOFT` (`52/60`, `K ~= 2,063`): 2 consecutive coherent strikes trigger Mode 2 (`P(FP at K=1250) < 2e-5`).
/// - `HARD` (`55/60`, `K ~= 2,544`): 1 coherent strike immediately triggers Mode 2 (`P(FP at K=1250) < 2e-5`).
const SNAP_OCCUPANCY_ALERT: usize = 36;
const SNAP_OCCUPANCY_SOFT: usize = 52;
const SNAP_OCCUPANCY_HARD: usize = 55;
const SNAP_MAX_COHERENT_DRIFT: u64 = 1280;
/// 2 cache-line-padded op-counter shards bound the worst-case blind window to `2 * step` while
/// avoiding 12-core RMW contention. Cruise mode runs checks 2x less frequently than alert mode.
const M1_SHARD_COUNT: usize = 2;
const M1_SHARD_CRUISE_STEP: u64 = 512;
const M1_SHARD_ALERT_STEP: u64 = 256;
const MAX_SNAP_SLOTS: usize = 256;

#[cold]
#[inline(always)]
fn cold_branch_hint() {}

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

#[repr(align(128))]
struct PaddedAtomicI64(AtomicI64);

#[repr(align(128))]
struct PaddedAtomicUsize(AtomicUsize);

#[repr(align(128))]
struct PaddedAtomicBool(AtomicBool);

/// Cache-line-aligned per-thread telemetry slot (written ONLY via plain `Relaxed` stores by the
/// owning thread — ZERO contended atomic RMWs!). `s1` starts at offset 16 (16-byte aligned).
#[repr(C, align(128))]
struct SnapSlot {
    ops: AtomicU64,
    _pad: u64,
    s1: [AtomicU32; SNAP_LEN],
}

const _: () = {
    assert!(core::mem::size_of::<SnapSlot>() == 256);
};

impl SnapSlot {
    const fn new() -> Self {
        Self {
            ops: AtomicU64::new(0),
            _pad: 0,
            s1: [const { AtomicU32::new(0) }; SNAP_LEN],
        }
    }
}

static GLOBAL_EPOCH_WORD: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
static GLOBAL_NET_BALANCE: PaddedAtomicI64 = PaddedAtomicI64(AtomicI64::new(0));
static GLOBAL_M1_SHARDS: [PaddedAtomicU64; M1_SHARD_COUNT] =
    [const { PaddedAtomicU64(AtomicU64::new(0)) }; M1_SHARD_COUNT];
static GLOBAL_SNAP_STRIKES: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
static GLOBAL_GUARD_ALERT: PaddedAtomicBool = PaddedAtomicBool(AtomicBool::new(false));
static ACTIVE_THREAD_COUNT: PaddedAtomicUsize = PaddedAtomicUsize(AtomicUsize::new(0));
static SNAP_HIGH_WATER: PaddedAtomicUsize = PaddedAtomicUsize(AtomicUsize::new(0));
static SNAP_START_OFFSET: AtomicUsize = AtomicUsize::new(0);

/// Double-buffered static BSS snapshot of `ops` and `buckets[snap_start..snap_start + SNAP_LEN].s[1]`
/// modulo `Q31` per active thread slot.
static GLOBAL_S1_SNAP: [[SnapSlot; MAX_SNAP_SLOTS]; 2] = [
    [const { SnapSlot::new() }; MAX_SNAP_SLOTS],
    [const { SnapSlot::new() }; MAX_SNAP_SLOTS],
];

/// Branchless power-of-two adaptive Mode-1 base counter (ZERO `udiv`!):
/// - In Cruise mode (`!GLOBAL_GUARD_ALERT`, last check had `K <= 938`, `> 2,490` slack), uses
///   2x wider strides (`256` for `<= 6T`, `128` for `<= 16T`, `64` for `<= 32T`, `32` for `<= 64T`).
/// - In Alert mode (`GLOBAL_GUARD_ALERT == true`), immediately tightens stride by 2x to bound
///   unflushed survivors tightly before the `3,430` 3-core limit.
#[inline(always)]
const fn compute_m1_base_cnt_for(active: usize, alert: bool) -> u64 {
    let stride: u64 = if !alert {
        if active <= 6 {
            256
        } else if active <= 12 {
            128
        } else if active <= 24 {
            64
        } else if active <= 48 {
            16
        } else {
            8
        }
    } else if active <= 8 {
        128
    } else if active <= 16 {
        64
    } else if active <= 32 {
        32
    } else if active <= 64 {
        16
    } else {
        8
    };
    M1_GUARD_BIT - stride
}

#[inline(always)]
fn compute_m1_base_cnt() -> u64 {
    compute_m1_base_cnt_for(
        ACTIVE_THREAD_COUNT.0.load(Ordering::Relaxed),
        GLOBAL_GUARD_ALERT.0.load(Ordering::Relaxed),
    )
}

/// Publishes `epoch_ops` and `SNAP_LEN` `s[1]` lanes directly into this thread's `SnapSlot` with
/// ZERO stack buffer and ZERO atomic RMWs. Every `Bucket31` lane already satisfies `<= Q31`.
///
/// Takes a raw `*const Bucket31` (specifically `hot.active_buckets_ptr` in Mode 1) so reading
/// `s[1]` preserves the cached mutable provenance under Tree Borrows / Stacked Borrows instead
/// of creating a conflicting `&[Bucket31; BUCKET_COUNT]` reborrow through `Box`.
///
/// # Safety
/// `buckets_ptr` must be valid for reads of `BUCKET_COUNT` `Bucket31`s and exclusively owned by
/// this thread for the duration of this call; `snap_start + SNAP_LEN <= BUCKET_COUNT`.
#[inline]
unsafe fn publish_s1_snap(
    buckets_ptr: *const Bucket31,
    bank_idx: usize,
    snap_id: usize,
    snap_start: usize,
    epoch_ops: u64,
) {
    if snap_id >= MAX_SNAP_SLOTS {
        return;
    }
    let slot = &GLOBAL_S1_SNAP[bank_idx][snap_id];
    let dst = &slot.s1;
    // SAFETY: Caller guarantees `snap_start + SNAP_LEN <= BUCKET_COUNT` and exclusive read access.
    let base = unsafe { buckets_ptr.add(snap_start) };
    for i in 0..SNAP_LEN {
        // SAFETY: `i < SNAP_LEN == dst.len()` and `base.add(i)` is in-bounds of `[Bucket31; BUCKET_COUNT]`.
        let x = unsafe { (*base.add(i)).s[1] };
        unsafe { dst.get_unchecked(i) }.store(x, Ordering::Relaxed);
    }
    slot.ops.store(epoch_ops, Ordering::Relaxed);
}

#[inline]
fn clear_s1_snap(bank_idx: usize, snap_id: usize) {
    if snap_id >= MAX_SNAP_SLOTS {
        return;
    }
    let slot = &GLOBAL_S1_SNAP[bank_idx][snap_id];
    slot.ops.store(0, Ordering::Relaxed);
    for d in &slot.s1 {
        d.store(0, Ordering::Relaxed);
    }
}

/// Coherently sums `s1[0..SNAP_LEN]` modulo `Q31` across active `SnapSlot`s (immune to hot-object
/// multiplicity!), rejecting preemption-torn reads via monotonic `ops` drift verification.
///
/// Triggers Mode 2 iff a coherent snapshot (`total_drift <= SNAP_MAX_COHERENT_DRIFT`) shows:
/// - `nonzero >= SNAP_OCCUPANCY_HARD` (1-strike emergency burst), OR
/// - `nonzero >= SNAP_OCCUPANCY_SOFT` on 2 consecutive coherent checks.
///
/// Updates `GLOBAL_GUARD_ALERT` whenever `nonzero >= SNAP_OCCUPANCY_ALERT` so cruise-mode workloads
/// pay minimal flush/check overhead while approaching bursts tighten immediately.
fn check_global_guard(bank_idx: usize) -> bool {
    let hi = SNAP_HIGH_WATER.0.load(Ordering::Relaxed).min(MAX_SNAP_SLOTS);
    if hi == 0 {
        return false;
    }
    let mut before_ops = [core::mem::MaybeUninit::<u64>::uninit(); MAX_SNAP_SLOTS];
    for _attempt in 0..3 {
        for (sid, bo) in before_ops[..hi].iter_mut().enumerate() {
            bo.write(GLOBAL_S1_SNAP[bank_idx][sid].ops.load(Ordering::Relaxed));
        }
        // SAFETY: All `hi` elements in `before_ops[..hi]` were just initialized above.
        let before = unsafe {
            core::slice::from_raw_parts(before_ops.as_ptr().cast::<u64>(), hi)
        };
        let mut acc = [0u32; SNAP_LEN];
        for (sid, &bo) in before.iter().enumerate() {
            if bo == 0 {
                continue;
            }
            let src = &GLOBAL_S1_SNAP[bank_idx][sid].s1;
            let mut k = 0usize;
            while k < SNAP_LEN {
                // SAFETY: `SNAP_LEN == 60` is a multiple of 4, so `k + 3 < SNAP_LEN`.
                let v0 = unsafe { src.get_unchecked(k) }.load(Ordering::Relaxed);
                let v1 = unsafe { src.get_unchecked(k + 1) }.load(Ordering::Relaxed);
                let v2 = unsafe { src.get_unchecked(k + 2) }.load(Ordering::Relaxed);
                let v3 = unsafe { src.get_unchecked(k + 3) }.load(Ordering::Relaxed);
                let s0 = acc[k] + v0;
                let s1 = acc[k + 1] + v1;
                let s2 = acc[k + 2] + v2;
                let s3 = acc[k + 3] + v3;
                acc[k] = (s0 & Q31) + (s0 >> 31);
                acc[k + 1] = (s1 & Q31) + (s1 >> 31);
                acc[k + 2] = (s2 & Q31) + (s2 >> 31);
                acc[k + 3] = (s3 & Q31) + (s3 >> 31);
                k += 4;
            }
        }
        let mut drift = 0u64;
        for (sid, &bo) in before.iter().enumerate() {
            let ao = GLOBAL_S1_SNAP[bank_idx][sid].ops.load(Ordering::Relaxed);
            drift = drift.saturating_add(ao.saturating_sub(bo));
        }
        let max_drift = SNAP_MAX_COHERENT_DRIFT.max((hi as u64) * 64);
        if drift > max_drift {
            continue;
        }
        let mut nonzero = 0usize;
        for &a in &acc {
            let r = field31::reduce_exact(a);
            nonzero += usize::from(r != 0);
        }
        if nonzero >= SNAP_OCCUPANCY_ALERT {
            if !GLOBAL_GUARD_ALERT.0.load(Ordering::Relaxed) {
                GLOBAL_GUARD_ALERT.0.store(true, Ordering::Relaxed);
            }
        } else if GLOBAL_GUARD_ALERT.0.load(Ordering::Relaxed) {
            GLOBAL_GUARD_ALERT.0.store(false, Ordering::Relaxed);
        }
        let (soft_thresh, hard_thresh) = if hi > 16 {
            (44usize, 49usize)
        } else {
            (SNAP_OCCUPANCY_SOFT, SNAP_OCCUPANCY_HARD)
        };
        if nonzero >= hard_thresh {
            return true;
        }
        if nonzero >= soft_thresh {
            let prev = GLOBAL_SNAP_STRIKES.0.fetch_add(1, Ordering::Relaxed);
            return prev + 1 >= 2;
        }
        if GLOBAL_SNAP_STRIKES.0.load(Ordering::Relaxed) != 0 {
            GLOBAL_SNAP_STRIKES.0.store(0, Ordering::Relaxed);
        }
        return false;
    }
    false
}

/// Bumps this thread's op-counter shard and returns `true` iff a global check boundary was crossed.
#[inline(always)]
fn bump_m1_shard(snap_id: usize, ops: u64) -> bool {
    let step = if ACTIVE_THREAD_COUNT.0.load(Ordering::Relaxed) > 24 {
        M1_SHARD_ALERT_STEP / 2
    } else if GLOBAL_GUARD_ALERT.0.load(Ordering::Relaxed) {
        M1_SHARD_ALERT_STEP
    } else {
        M1_SHARD_CRUISE_STEP
    };
    let shard = &GLOBAL_M1_SHARDS[snap_id % M1_SHARD_COUNT];
    let prev = shard.0.fetch_add(ops, Ordering::Relaxed);
    (prev / step) != ((prev + ops) / step)
}

/// Allocates a zero-initialized `[Bucket31; BUCKET_COUNT]` directly from the OS allocator,
/// returning a raw root pointer so `SpectralBank` and `HotTls::active_buckets_ptr` share one
/// provenance root without `Box` `noalias`/`Unique` retagging conflicts under Tree Borrows.
fn alloc_zeroed_buckets_raw() -> *mut Bucket31 {
    let layout = Layout::new::<[Bucket31; BUCKET_COUNT]>();
    // SAFETY: `Bucket31` is `#[repr(C, align(16))]` wrapping `[u32; 4]`; all-zeros is valid.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        handle_alloc_error(layout);
    }
    raw.cast::<Bucket31>()
}

/// Allocates a zero-initialized `Box<[Bucket31; BUCKET_COUNT]>` for the settler's accumulator.
fn alloc_zeroed_buckets() -> Box<[Bucket31; BUCKET_COUNT]> {
    let raw = alloc_zeroed_buckets_raw();
    // SAFETY: `raw` was allocated with `Layout::new::<[Bucket31; BUCKET_COUNT]>()`.
    unsafe { Box::from_raw(raw.cast::<[Bucket31; BUCKET_COUNT]>()) }
}

/// Precomputed per-object GF(2³¹ − 1) Newton power sums and pre-shifted bipartite
/// bucket byte offsets.
///
/// Stored inline at offset 0 of `ArcBox<T>` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BoxMeta {
    /// `[1, id, id^2 mod Q31, id^3 mod Q31]`, each `<= Q31` (`powers[1] == id`).
    pub(crate) powers: [u32; 4],
    /// Left bipartite bucket byte offset (`h1 * 16`, in `[0, BUCKET_COUNT * 8)`).
    pub(crate) h1_off: u32,
    /// Right bipartite bucket byte offset (`h2 * 16`, in `[BUCKET_COUNT * 8, BUCKET_COUNT * 16)`).
    pub(crate) h2_off: u32,
}

#[inline(always)]
pub(crate) fn precompute_box_meta(id: u32) -> BoxMeta {
    let powers = field31::clone_powers(id);
    let (h1, h2) = field31::bipartite_hashes(id, HALF_MASK, HALF_BUCKETS);
    const STRIDE: usize = core::mem::size_of::<Bucket31>();
    BoxMeta {
        powers,
        h1_off: (h1 * STRIDE) as u32,
        h2_off: (h2 * STRIDE) as u32,
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct L0Entry {
    id: u32,
    delta: i32,
}

/// Compact 8-byte-per-entry open-addressed overflow map (allocated ONLY when Mode 2 triggers).
#[derive(Default)]
struct FastDeltaMap31 {
    entries: Vec<(u32, i32)>,
    len: usize,
}

impl FastDeltaMap31 {
    #[inline(always)]
    const fn hash_idx(id: u32, mask: usize) -> usize {
        ((id.wrapping_mul(0x9e37_79b1) >> 16) as usize) & mask
    }

    #[inline(always)]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn bytes_allocated(&self) -> usize {
        self.entries.len() * 8
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = if self.entries.is_empty() {
            256
        } else {
            self.entries.len() * 2
        };
        let mask = new_cap - 1;
        let mut next = vec![(0u32, 0i32); new_cap];
        for &(k, d) in &self.entries {
            if k != 0 && d != 0 {
                let mut idx = Self::hash_idx(k, mask);
                while next[idx].0 != 0 {
                    idx = (idx + 1) & mask;
                }
                next[idx] = (k, d);
            }
        }
        self.entries = next;
    }

    #[inline(always)]
    fn add(&mut self, id: u32, delta: i32) {
        if self.entries.is_empty() || (self.len + 1) * 4 >= self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let mut idx = Self::hash_idx(id, mask);
        loop {
            // SAFETY: `idx <= mask == self.entries.len() - 1`.
            let e = unsafe { self.entries.get_unchecked_mut(idx) };
            if e.0 == id {
                e.1 += delta;
                return;
            }
            if e.0 == 0 {
                e.0 = id;
                e.1 = delta;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn drain_into(&mut self, out: &mut Vec<(u32, i64)>) {
        if self.len == 0 {
            return;
        }
        for &(k, d) in &self.entries {
            if k != 0 && d != 0 {
                out.push((k, i64::from(d)));
            }
        }
        // Release cold overflow Vec after draining so steady-state RAM stays fixed L1-sized.
        self.entries = Vec::new();
        self.len = 0;
    }
}

#[repr(C, align(128))]
struct SpectralBank {
    /// Lazily allocated 32 KB bucket bank (`null` until first L0 eviction or Mode 1 entry,
    /// eliminating 64 KB of eager allocation on Mode-0 / `new()`-only threads).
    ///
    /// Held as a raw root pointer (deallocated in `Drop`) rather than `Box<[Bucket31; BUCKET_COUNT]>`
    /// so `&mut SpectralBank` never retags the heap allocation as `Unique`/`noalias` while
    /// `HotTls::active_buckets_ptr` caches a copy of this exact pointer!
    buckets: *mut Bucket31,
    sketch_dirty: bool,
    overflow_map: FastDeltaMap31,
}

// SAFETY: `SpectralBank` uniquely owns its heap allocation `buckets` (if non-null).
unsafe impl Send for SpectralBank {}

impl Drop for SpectralBank {
    fn drop(&mut self) {
        if !self.buckets.is_null() {
            let layout = Layout::new::<[Bucket31; BUCKET_COUNT]>();
            // SAFETY: `self.buckets` came from `alloc_zeroed_buckets_raw` with `layout`.
            unsafe { dealloc(self.buckets.cast::<u8>(), layout) };
            self.buckets = core::ptr::null_mut();
        }
    }
}

impl SpectralBank {
    const fn new_lazy() -> Self {
        Self {
            buckets: core::ptr::null_mut(),
            sketch_dirty: false,
            overflow_map: FastDeltaMap31 {
                entries: Vec::new(),
                len: 0,
            },
        }
    }

    #[inline(always)]
    fn ensure_buckets_ptr(&mut self) -> *mut Bucket31 {
        if self.buckets.is_null() {
            self.buckets = alloc_zeroed_buckets_raw();
        }
        self.buckets
    }
    /// Adds precomputed `[1, id, id^2, id^3]` (or its negation `Q31 - powers` on drop) directly
    /// into buckets `h1` and `h2` using a single-register 128-bit SIMD fold with parallel disjoint
    /// bucket loads, pre-shifted byte offsets, zero hashing, and zero modular multiplies.
    #[inline(always)]
    unsafe fn add_precomputed<const IS_CLONE: bool>(
        buckets_ptr: *mut Bucket31,
        meta: &BoxMeta,
    ) {
        let off1 = meta.h1_off as usize;
        let off2 = meta.h2_off as usize;
        debug_assert_ne!(off1, off2);

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `buckets_ptr` points to `[Bucket31; BUCKET_COUNT]`; `off1` is in the left half
        // and `off2` is in the right half, so `b1` and `b2` are strictly disjoint and 16-byte aligned.
        unsafe {
            use core::arch::aarch64::*;
            let base = buckets_ptr.cast::<u8>();
            let b1 = base.add(off1).cast::<u32>();
            let b2 = base.add(off2).cast::<u32>();

            let q = vdupq_n_u32(Q31);
            let p = vld1q_u32(meta.powers.as_ptr());
            let v = if IS_CLONE { p } else { vsubq_u32(q, p) };

            // Load both strictly-disjoint bipartite buckets in parallel before either store.
            let cur1 = vld1q_u32(b1);
            let cur2 = vld1q_u32(b2);
            let s1 = vaddq_u32(cur1, v);
            let s2 = vaddq_u32(cur2, v);
            let c1 = vshrq_n_u32(s1, 31);
            let c2 = vshrq_n_u32(s2, 31);
            vst1q_u32(b1, vaddq_u32(vandq_u32(s1, q), c1));
            vst1q_u32(b2, vaddq_u32(vandq_u32(s2, q), c2));
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: SSE2 is guaranteed on x86_64; `b1` and `b2` are strictly disjoint and 16-byte aligned.
        unsafe {
            use core::arch::x86_64::*;
            let base = buckets_ptr.cast::<u8>();
            let b1 = base.add(off1).cast::<__m128i>();
            let b2 = base.add(off2).cast::<__m128i>();

            let q = _mm_set1_epi32(Q31 as i32);
            let p = _mm_loadu_si128(meta.powers.as_ptr().cast::<__m128i>());
            let v = if IS_CLONE { p } else { _mm_sub_epi32(q, p) };

            let cur1 = _mm_load_si128(b1);
            let cur2 = _mm_load_si128(b2);
            let s1 = _mm_add_epi32(cur1, v);
            let s2 = _mm_add_epi32(cur2, v);
            _mm_store_si128(b1, _mm_add_epi32(_mm_and_si128(s1, q), _mm_srli_epi32(s1, 31)));
            _mm_store_si128(b2, _mm_add_epi32(_mm_and_si128(s2, q), _mm_srli_epi32(s2, 31)));
        }
        #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        // SAFETY: `off1` and `off2` are valid byte offsets into `[Bucket31; BUCKET_COUNT]`.
        unsafe {
            let p = meta.powers;
            let vals = if IS_CLONE {
                p
            } else {
                [Q31 - p[0], Q31 - p[1], Q31 - p[2], Q31 - p[3]]
            };
            let base = buckets_ptr.cast::<u8>();
            (*base.add(off1).cast::<Bucket31>()).add_powers_scalar(vals);
            (*base.add(off2).cast::<Bucket31>()).add_powers_scalar(vals);
        }
    }

    #[inline(always)]
    fn add_pair(&mut self, h1: usize, h2: usize, vals: [u32; 4]) {
        let buckets = self.ensure_buckets_ptr();
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `h1, h2 < BUCKET_COUNT`, each bucket is 16-byte aligned.
        unsafe {
            use core::arch::aarch64::*;
            let q = vdupq_n_u32(Q31);
            let v = vld1q_u32(vals.as_ptr());

            let b1 = (*buckets.add(h1)).s.as_mut_ptr();
            let s1 = vaddq_u32(vld1q_u32(b1), v);
            let c1 = vshrq_n_u32(s1, 31);
            vst1q_u32(b1, vaddq_u32(vandq_u32(s1, q), c1));

            let b2 = (*buckets.add(h2)).s.as_mut_ptr();
            let s2 = vaddq_u32(vld1q_u32(b2), v);
            let c2 = vshrq_n_u32(s2, 31);
            vst1q_u32(b2, vaddq_u32(vandq_u32(s2, q), c2));
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: SSE2 is guaranteed on x86_64; `h1, h2 < BUCKET_COUNT`, 16-byte aligned.
        unsafe {
            use core::arch::x86_64::*;
            let q = _mm_set1_epi32(Q31 as i32);
            let v = _mm_loadu_si128(vals.as_ptr().cast::<__m128i>());

            let b1 = (*buckets.add(h1)).s.as_mut_ptr().cast::<__m128i>();
            let s1 = _mm_add_epi32(_mm_load_si128(b1), v);
            _mm_store_si128(b1, _mm_add_epi32(_mm_and_si128(s1, q), _mm_srli_epi32(s1, 31)));

            let b2 = (*buckets.add(h2)).s.as_mut_ptr().cast::<__m128i>();
            let s2 = _mm_add_epi32(_mm_load_si128(b2), v);
            _mm_store_si128(b2, _mm_add_epi32(_mm_and_si128(s2, q), _mm_srli_epi32(s2, 31)));
        }
        #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        // SAFETY: `h1, h2 < BUCKET_COUNT`.
        unsafe {
            (*buckets.add(h1)).add_powers_scalar(vals);
            (*buckets.add(h2)).add_powers_scalar(vals);
        }
    }

    #[inline(always)]
    fn insert_delta_sketch(&mut self, id: u32, delta: i32) {
        if delta == 0 {
            return;
        }
        self.sketch_dirty = true;
        let (h1, h2) = field31::bipartite_hashes(id, HALF_MASK, HALF_BUCKETS);
        let powers = match delta {
            1 => field31::clone_powers(id),
            -1 => field31::drop_powers(id),
            d => field31::signed_delta_powers(id, i64::from(d)),
        };
        self.add_pair(h1, h2, powers);
    }
}

#[repr(align(128))]
struct ThreadSlot {
    banks: [UnsafeCell<SpectralBank>; 2],
    ack_epoch: AtomicU64,
    active: AtomicBool,
    retired: AtomicBool,
    snap_id: usize,
}

// SAFETY: `banks[closed_epoch & 1]` is accessed by the settler ONLY after establishing an RC11
// Dekker `fence(SeqCst)` + Release/Acquire Happens-Before edge ensuring the owning worker thread
// has switched to the opposite bank (or become quiescent/retired).
unsafe impl Sync for ThreadSlot {}

struct SlotRegistry {
    slots: Vec<Arc<ThreadSlot>>,
    free_snap_ids: Vec<usize>,
    next_snap_id: usize,
}

impl SlotRegistry {
    fn alloc_snap_id(&mut self) -> usize {
        if let Some(id) = self.free_snap_ids.pop() {
            return id;
        }
        if self.next_snap_id < MAX_SNAP_SLOTS {
            let id = self.next_snap_id;
            self.next_snap_id += 1;
            SNAP_HIGH_WATER.0.fetch_max(id + 1, Ordering::Relaxed);
            id
        } else {
            usize::MAX
        }
    }

    fn free_snap_id(&mut self, id: usize) {
        if id < MAX_SNAP_SLOTS {
            clear_s1_snap(0, id);
            clear_s1_snap(1, id);
            self.free_snap_ids.push(id);
        }
    }
}

struct SettlerState {
    total_decoded_survivors: u64,
    total_spill_entries: u64,
    total_epochs_settled: u64,
    total_reclaimed: u64,
    overflow_failures: u64,
    peak_epoch_bytes: usize,
    total_settle_ns: u64,
    timed_epochs: u64,
    settle_samples_us: Vec<f64>,
    overflow_epochs: u64,
    quarantine: Vec<(u32, u64)>,
    pending_recycle: Vec<u32>,
    // Reusable scratch buffers to eliminate per-epoch heap allocations and 32 KB stack zeroing.
    total_buckets: Box<[Bucket31; BUCKET_COUNT]>,
    peel_queue: Vec<usize>,
    peel_in_queue: Vec<bool>,
    spills_buf: Vec<(u32, i64)>,
    deltas_buf: Vec<(u32, i64)>,
    slots_buf: Vec<Arc<ThreadSlot>>,
}

/// Global epoch-reclamation domain coordinating all threads using [`crate::SpectralArc`]
/// and [`crate::AtomicSpectralArc`].
pub struct Domain {
    registry: Mutex<SlotRegistry>,
    recycled_batches: Mutex<Vec<Vec<u32>>>,
    settler: Mutex<SettlerState>,
}

static GLOBAL_DOMAIN: OnceLock<Domain> = OnceLock::new();

/// Returns a reference to the global [`Domain`].
pub fn domain() -> &'static Domain {
    GLOBAL_DOMAIN.get_or_init(|| {
        let mut h = RandomState::new().build_hasher();
        h.write_usize(&GLOBAL_EPOCH_WORD as *const _ as usize);
        let max_start = HALF_BUCKETS - SNAP_LEN;
        SNAP_START_OFFSET.store((h.finish() as usize) % (max_start + 1), Ordering::Relaxed);
        Domain {
            registry: Mutex::new(SlotRegistry {
                slots: Vec::new(),
                free_snap_ids: Vec::new(),
                next_snap_id: 0,
            }),
            recycled_batches: Mutex::new(Vec::new()),
            settler: Mutex::new(SettlerState {
                total_decoded_survivors: 0,
                total_spill_entries: 0,
                total_epochs_settled: 0,
                total_reclaimed: 0,
                overflow_failures: 0,
                peak_epoch_bytes: 0,
                total_settle_ns: 0,
                timed_epochs: 0,
                settle_samples_us: Vec::new(),
                overflow_epochs: 0,
                quarantine: Vec::new(),
                pending_recycle: Vec::with_capacity(ID_BATCH_SIZE as usize),
                total_buckets: alloc_zeroed_buckets(),
                peel_queue: Vec::with_capacity(BUCKET_COUNT / 2),
                peel_in_queue: vec![false; BUCKET_COUNT],
                spills_buf: Vec::new(),
                deltas_buf: Vec::new(),
                slots_buf: Vec::new(),
            }),
        }
    })
}

/// Inline 64-byte `const`-TLS hot header (NO `Drop`, NO null check, NO `Box` indirection!).
///
/// Fits in a single 64-byte cache line. `clone_word` (offset 0), `drop_word` (offset 16), and
/// `last_ptr` (offset 32) are deliberately non-adjacent so ARM64 emits exact-width 8-byte `ldr`/`str`
/// pairs (4-cycle fast store-to-load forwarding) instead of 16-byte `ldp` overlapping an 8-byte `str`
/// (which triggers a ~4-cycle partial-forwarding stall on Apple Silicon).
// NOTE: macOS Mach-O TLS (`dyld` TLV) only guarantees 16-byte alignment for `thread_local!`
// statics (`rust-lang/rust#110602`), so over-aligning `HotTls` to 64 bytes on Apple targets causes
// a misaligned pointer dereference panic under debug assertions. ELF `PT_TLS` on Linux honors
// 64-byte alignment natively.
#[repr(C)]
#[cfg_attr(target_os = "linux", repr(align(64)))]
struct HotTls {
    clone_word: u64,
    last_id: u32,
    _pad: u32,
    drop_word: u64,
    active_buckets_ptr: *mut Bucket31,
    last_ptr: usize,
    cold_ptr: *mut FastLocalCold,
    slot_cursor: *const MetaSlot,
    id_cursor: u32,
    id_limit: u32,
}

const _: () = {
    assert!(core::mem::size_of::<HotTls>() == 64);
};

impl HotTls {
    const UNINIT: Self = Self {
        clone_word: SENTINEL_UNINIT,
        last_id: 0,
        _pad: 0,
        drop_word: SENTINEL_UNINIT,
        active_buckets_ptr: core::ptr::null_mut(),
        last_ptr: 0,
        cold_ptr: core::ptr::null_mut(),
        slot_cursor: core::ptr::null(),
        id_cursor: 0,
        id_limit: 0,
    };

    #[inline(always)]
    fn set_epoch_words(&mut self, word: u64) {
        self.clone_word = word;
        self.drop_word = word;
    }

    #[inline(always)]
    fn is_quiescent(&self) -> bool {
        (self.clone_word & QUIESCENT_BIT) != 0
    }

    #[inline(always)]
    fn is_overflow_mode(&self) -> bool {
        (self.clone_word & OVERFLOW_LOCAL_BIT) != 0
    }

    #[inline(always)]
    fn is_stream_mode(&self) -> bool {
        (self.clone_word & STREAM_L1_BIT) != 0
    }

    /// Flushes and clears the 1-entry pointer-keyed front cache (never dereferences `last_ptr`).
    #[inline(always)]
    fn take_last_delta(&mut self) -> (u32, i32) {
        let id = self.last_id;
        let clones = (self.clone_word & CNT_MASK) as i32;
        let drops = (self.drop_word & CNT_MASK) as i32;
        self.clone_word &= !CNT_MASK;
        self.drop_word &= !CNT_MASK;
        self.last_ptr = 0;
        self.last_id = 0;
        (id, clones - drops)
    }
}

/// Cold per-thread state (64-entry L0 table, recycled IDs, `ThreadSlot` handle, snap slot ID).
#[repr(C, align(128))]
struct FastLocalCold {
    active_bank_ptr: *mut SpectralBank,
    slot_ptr: *const ThreadSlot,
    snap_id: usize,
    snap_start: usize,
    m1_base_cnt: u64,
    epoch_ops: u64,
    l0_net: i32,
    miss_streak: u16,
    l0: [L0Entry; L0_SIZE],
    recycled_ids: Vec<u32>,
    slot: Arc<ThreadSlot>,
}

impl FastLocalCold {
    fn new_boxed() -> (Box<Self>, u64, *mut Bucket31) {
        let dom = domain();
        let snap_start = SNAP_START_OFFSET.load(Ordering::Relaxed);

        let (slot, cur_word, snap_id) = {
            let mut reg = dom.registry.lock().unwrap();
            let cur_word = GLOBAL_EPOCH_WORD.0.load(Ordering::SeqCst);
            let cur_epoch = decode_epoch(cur_word);
            let snap_id = reg.alloc_snap_id();
            let slot = Arc::new(ThreadSlot {
                banks: [
                    UnsafeCell::new(SpectralBank::new_lazy()),
                    UnsafeCell::new(SpectralBank::new_lazy()),
                ],
                ack_epoch: AtomicU64::new(cur_epoch),
                active: AtomicBool::new(true),
                retired: AtomicBool::new(false),
                snap_id,
            });
            reg.slots.push(Arc::clone(&slot));
            (slot, cur_word, snap_id)
        };
        ACTIVE_THREAD_COUNT.0.fetch_add(1, Ordering::Relaxed);

        let cur_epoch = decode_epoch(cur_word);
        let local_word = if (cur_word & OVERFLOW_MODE_BIT) != 0 {
            cur_word | OVERFLOW_LOCAL_BIT
        } else {
            cur_word
        };
        let slot_ptr = Arc::as_ptr(&slot);
        let bank_ptr = slot.banks[(cur_epoch & 1) as usize].get();
        let cold = Box::new(Self {
            active_bank_ptr: bank_ptr,
            slot_ptr,
            snap_id,
            snap_start,
            m1_base_cnt: 0,
            epoch_ops: 0,
            l0_net: 0,
            miss_streak: 0,
            l0: [L0Entry::default(); L0_SIZE],
            recycled_ids: Vec::new(),
            slot,
        });
        (cold, local_word, core::ptr::null_mut())
    }

    #[inline(always)]
    const fn l0_index(id: u32) -> usize {
        ((id ^ (id >> 6)) as usize) & L0_MASK
    }

    #[cold]
    #[inline(never)]
    fn refill_ids_cold(&mut self, hot: &mut HotTls) -> (u32, *const MetaSlot) {
        if self.recycled_ids.is_empty() {
            if let Some(batch) = domain().recycled_batches.lock().unwrap().pop() {
                self.recycled_ids = batch;
            }
        }
        if let Some(top) = self.recycled_ids.pop() {
            // Sorted batches form contiguous ascending runs within one `MetaSegment`; load the
            // entire contiguous run straight into `hot.id_cursor..hot.id_limit` so all subsequent
            // recycled allocations execute on the 5-instruction inline fast path!
            let seg_idx = (top as usize) >> SEG_BITS;
            let mut start = top;
            let mut idx = self.recycled_ids.len();
            while idx > 0 {
                let prev = self.recycled_ids[idx - 1];
                if prev + 1 == start && ((prev as usize) >> SEG_BITS) == seg_idx {
                    start = prev;
                    idx -= 1;
                } else {
                    break;
                }
            }
            self.recycled_ids.truncate(idx);

            let seg = SEGMENTS[seg_idx].load(Ordering::Acquire);
            // SAFETY: Recycled IDs belong to live segments; `[start, top]` lies within `seg_idx`.
            let slot = unsafe {
                core::ptr::addr_of!((*seg).slots)
                    .cast::<MetaSlot>()
                    .add((start as usize) & SEG_MASK)
            };
            hot.id_cursor = start + 1;
            hot.id_limit = top + 1;
            // SAFETY: `start + 1 <= top + 1 <= (seg_idx + 1) * SEG_SIZE` (in-bounds or one-past-end).
            hot.slot_cursor = unsafe { slot.add(1) };
            return (start, slot);
        }

        let block_start = NEXT_ID_BLOCK.0.fetch_add(ID_BATCH_SIZE, Ordering::Relaxed);
        let start = if block_start == 0 { 1 } else { block_start };
        let end = block_start + ID_BATCH_SIZE;
        assert!(end < Q31, "exhausted 2^31 - 1 live SpectralArc IDs");
        let seg = slab::get_or_alloc_segment((start as usize) >> SEG_BITS);
        // SAFETY: `seg` was just returned non-null by `get_or_alloc_segment`; `ID_BATCH_SIZE`
        // divides `SEG_SIZE`, so `[start, end]` stays strictly within this segment's provenance.
        let slot = unsafe {
            core::ptr::addr_of!((*seg).slots)
                .cast::<MetaSlot>()
                .add((start as usize) & SEG_MASK)
        };
        hot.id_cursor = start + 1;
        hot.id_limit = end;
        // SAFETY: `start + 1 <= end <= SEG_SIZE`, so `slot.add(1)` is in-bounds or one-past-end.
        hot.slot_cursor = unsafe { slot.add(1) };
        (start, slot)
    }

    fn flush_l0_to_sketch(&mut self) -> u64 {
        // SAFETY: `active_bank_ptr` is exclusively owned by this thread until ack/quiescent.
        let bank = unsafe { &mut *self.active_bank_ptr };
        let mut flushed = 0u64;
        for e in &mut self.l0 {
            if e.delta != 0 {
                bank.insert_delta_sketch(e.id, e.delta);
                flushed += 1;
                e.delta = 0;
                e.id = 0;
            }
        }
        flushed
    }

    fn flush_l0_to_overflow(&mut self) {
        // SAFETY: `active_bank_ptr` is exclusively owned by this thread until ack/quiescent.
        let bank = unsafe { &mut *self.active_bank_ptr };
        for e in &mut self.l0 {
            if e.delta != 0 {
                bank.overflow_map.add(e.id, e.delta);
                e.delta = 0;
                e.id = 0;
            }
        }
    }

    /// Inserts an arbitrary `(id, delta)` pair into L0 (handling eviction to sketch if needed).
    fn l0_insert(&mut self, hot: &mut HotTls, id: u32, delta: i32) {
        if id == 0 || delta == 0 {
            return;
        }
        let idx = Self::l0_index(id);
        // SAFETY: `idx < L0_SIZE`.
        let entry = unsafe { self.l0.get_unchecked_mut(idx) };
        if entry.id == id {
            entry.delta += delta;
            return;
        }
        let ev_id = entry.id;
        let ev_delta = entry.delta;
        entry.id = id;
        entry.delta = delta;

        if ev_delta != 0 {
            self.miss_streak = self.miss_streak.saturating_add(1);
            // SAFETY: `active_bank_ptr` is exclusively owned by this thread during this epoch.
            unsafe {
                (*self.active_bank_ptr).insert_delta_sketch(ev_id, ev_delta);
            }
            self.l0_net = self.l0_net.saturating_add(ev_delta);
            if self.l0_net.unsigned_abs() >= L0_NET_STRIDE {
                let d = i64::from(self.l0_net);
                self.l0_net = 0;
                let prev = GLOBAL_NET_BALANCE.0.fetch_add(d, Ordering::Relaxed);
                if (prev + d).unsigned_abs() >= NET_OVERFLOW_HARD {
                    let my_epoch = decode_epoch(hot.clone_word);
                    trigger_overflow_for_epoch(hot, self, my_epoch);
                    return;
                }
            }
        } else if ACTIVE_THREAD_COUNT.0.load(Ordering::Relaxed) > 16 {
            // At high thread counts (`> 16` active threads), count distinct L0 fills too so
            // `T` threads touching consecutive IDs cannot hide `T * 64 > 3,430` items inside
            // L0 before joining the Mode-1 Linear-Counting guard.
            self.miss_streak = self.miss_streak.saturating_add(1);
        }

        let active = ACTIVE_THREAD_COUNT.0.load(Ordering::Relaxed);
        let promo_thresh: u16 = if active <= 16 {
            16
        } else if active <= 64 {
            12
        } else {
            6
        };
        if self.miss_streak >= promo_thresh {
            let _ = self.flush_l0_to_sketch();
            self.l0_net = 0;
            let promo_ops = if active <= 16 {
                L0_SIZE as u64
            } else {
                u64::from(promo_thresh)
            };
            self.epoch_ops += promo_ops;
            let my_epoch = decode_epoch(hot.clone_word);
            let bank_idx = (my_epoch & 1) as usize;
            // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
            let bank = unsafe { &mut *self.active_bank_ptr };
            bank.sketch_dirty = true;
            hot.active_buckets_ptr = bank.ensure_buckets_ptr();
            // Start a freshly promoted thread with stride <= 32 (one short warm-up stride per epoch)
            // so cold-start thread storms racing through `init_cold` never hand out wide Cruise
            // strides (`128`/`256`) before `ACTIVE_THREAD_COUNT` reflects all waking threads.
            let base_cnt = compute_m1_base_cnt().max(M1_GUARD_BIT - 32);
            self.m1_base_cnt = base_cnt;
            let base_word = (hot.clone_word & !CNT_MASK) | STREAM_L1_BIT | base_cnt;
            hot.set_epoch_words(base_word);
            if self.snap_id >= MAX_SNAP_SLOTS {
                trigger_overflow_for_epoch(hot, self, my_epoch);
                return;
            }
            // SAFETY: `hot.active_buckets_ptr` was just initialized from `bank.ensure_buckets()`
            // and is exclusively owned by this thread during `my_epoch`.
            unsafe {
                publish_s1_snap(
                    hot.active_buckets_ptr,
                    bank_idx,
                    self.snap_id,
                    self.snap_start,
                    self.epoch_ops,
                );
            }
            if bump_m1_shard(self.snap_id, promo_ops) && check_global_guard(bank_idx) {
                trigger_overflow_for_epoch(hot, self, my_epoch);
            }
        }
    }
}

struct TlsGuard(Cell<*mut FastLocalCold>);

impl Drop for TlsGuard {
    fn drop(&mut self) {
        let ptr = self.0.get();
        if !ptr.is_null() {
            // SAFETY: `ptr` was created by `Box::into_raw` in `init_cold` and owned by TLS.
            let mut cold = unsafe { Box::from_raw(ptr) };
            let mut leftover = core::mem::take(&mut cold.recycled_ids);
            let mut was_active_on_exit = false;
            let _ = HOT_TLS.try_with(|c| {
                // SAFETY: Current thread is sole owner of its `HOT_TLS`.
                let hot = unsafe { &mut *c.get() };
                let was_active = !hot.is_quiescent();
                was_active_on_exit = was_active;
                let my_epoch = decode_epoch(hot.clone_word);
                let mut extra_sketch_ops = 0u64;
                if was_active && !hot.is_stream_mode() {
                    let (last_id, last_d) = hot.take_last_delta();
                    if hot.is_overflow_mode() {
                        if last_id != 0 && last_d != 0 {
                            // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                            unsafe { (*cold.active_bank_ptr).overflow_map.add(last_id, last_d) };
                        }
                        cold.flush_l0_to_overflow();
                    } else {
                        if last_id != 0 && last_d != 0 {
                            // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                            unsafe { (*cold.active_bank_ptr).insert_delta_sketch(last_id, last_d) };
                            extra_sketch_ops += 1;
                        }
                        extra_sketch_ops += cold.flush_l0_to_sketch();
                    }
                } else {
                    hot.last_ptr = 0;
                    hot.last_id = 0;
                }
                if was_active {
                    publish_and_check_before_inactive(hot, &mut cold, my_epoch, extra_sketch_ops);
                }
                if hot.id_cursor < hot.id_limit {
                    leftover.extend(hot.id_cursor..hot.id_limit);
                }
                hot.id_cursor = 0;
                hot.id_limit = 0;
                hot.slot_cursor = core::ptr::null();
                hot.set_epoch_words(SENTINEL_UNINIT);
                hot.active_buckets_ptr = core::ptr::null_mut();
                hot.cold_ptr = core::ptr::null_mut();
            });
            if !leftover.is_empty() {
                leftover.sort_unstable();
                domain().recycled_batches.lock().unwrap().push(leftover);
            }
            if was_active_on_exit {
                ACTIVE_THREAD_COUNT.0.fetch_sub(1, Ordering::Relaxed);
            }
            let g = decode_epoch(GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire));
            cold.slot.ack_epoch.store(g, Ordering::Release);
            cold.slot.active.store(false, Ordering::Release);
            cold.slot.retired.store(true, Ordering::Release);
        }
    }
}

thread_local! {
    /// Inline `const`-TLS hot header: NO `Drop`, zero init branch, zero `Box` indirection!
    static HOT_TLS: UnsafeCell<HotTls> = const { UnsafeCell::new(HotTls::UNINIT) };
    /// Separate destructor guard that runs once on thread exit to flush/retire the thread slot.
    static TLS_GUARD: TlsGuard = const { TlsGuard(Cell::new(core::ptr::null_mut())) };
}

#[cold]
#[inline(never)]
fn init_cold(hot: &mut HotTls) -> *mut FastLocalCold {
    let (cold, local_word, buckets_ptr) = FastLocalCold::new_boxed();
    let raw = Box::into_raw(cold);
    hot.cold_ptr = raw;
    hot.active_buckets_ptr = buckets_ptr;
    hot.set_epoch_words(local_word);
    hot.last_ptr = 0;
    hot.last_id = 0;
    TLS_GUARD.with(|g| g.0.set(raw));
    raw
}

#[inline(always)]
pub(crate) fn alloc_id_and_slot() -> (u32, *const MetaSlot) {
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        let id = hot.id_cursor;
        if id < hot.id_limit {
            let slot = hot.slot_cursor;
            hot.id_cursor = id + 1;
            // SAFETY: `id < id_limit` guarantees `slot` is valid and `slot.add(1)` is
            // in-bounds or one-past-end of the current `MetaSegment`.
            hot.slot_cursor = unsafe { slot.add(1) };
            return (id, slot);
        }
        alloc_id_and_slot_slow(hot)
    })
}

#[cold]
#[inline(never)]
fn alloc_id_and_slot_slow(hot: &mut HotTls) -> (u32, *const MetaSlot) {
    let cold_ptr = if !hot.cold_ptr.is_null() {
        hot.cold_ptr
    } else {
        init_cold(hot)
    };
    // SAFETY: `cold_ptr` is initialized and exclusively owned by this thread.
    unsafe { (*cold_ptr).refill_ids_cold(hot) }
}

/// Atomically raises `OVERFLOW_MODE_BIT` on `GLOBAL_EPOCH_WORD` iff the global epoch is
/// still `my_epoch`, returning the observed word with `OVERFLOW_MODE_BIT` set.
#[cold]
#[inline(never)]
fn raise_global_overflow_for_epoch(my_epoch: u64) -> Option<u64> {
    let mut cur = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
    loop {
        if decode_epoch(cur) != my_epoch {
            return None;
        }
        if (cur & OVERFLOW_MODE_BIT) != 0 {
            return Some(cur);
        }
        match GLOBAL_EPOCH_WORD.0.compare_exchange_weak(
            cur,
            cur | OVERFLOW_MODE_BIT,
            Ordering::Release,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(cur | OVERFLOW_MODE_BIT),
            Err(actual) => cur = actual,
        }
    }
}

/// Publishes remaining unflushed Mode-1 or flushed Mode-0 sketch contributions before going
/// quiescent or exiting, bumping the shard counter and checking the occupancy guard so waves
/// of short-lived threads cannot slip past the `3,430` 3-core limit without checking.
#[cold]
#[inline(never)]
fn publish_and_check_before_inactive(
    hot: &HotTls,
    cold: &mut FastLocalCold,
    my_epoch: u64,
    extra_sketch_ops: u64,
) {
    let mut ops = extra_sketch_ops;
    if hot.is_stream_mode() {
        let old_base = cold.m1_base_cnt;
        let rem_c = (hot.clone_word & M1_MASK).saturating_sub(old_base);
        let rem_d = (hot.drop_word & M1_MASK).saturating_sub(old_base);
        ops = ops.saturating_add(rem_c + rem_d);
    }
    cold.epoch_ops = cold.epoch_ops.saturating_add(ops);

    let bank_idx = (my_epoch & 1) as usize;
    // SAFETY: `active_bank_ptr` is exclusively owned while `active == true`.
    let bank = unsafe { &*cold.active_bank_ptr };
    if bank.sketch_dirty {
        if cold.snap_id >= MAX_SNAP_SLOTS {
            let _ = raise_global_overflow_for_epoch(my_epoch);
            return;
        }
        if !bank.buckets.is_null() {
            // SAFETY: `bank.buckets` is the root pointer to this thread's exclusively-owned bank.
            unsafe {
                publish_s1_snap(
                    bank.buckets,
                    bank_idx,
                    cold.snap_id,
                    cold.snap_start,
                    cold.epoch_ops.max(1),
                );
            }
            if ops > 0 && bump_m1_shard(cold.snap_id, ops) && check_global_guard(bank_idx) {
                let _ = raise_global_overflow_for_epoch(my_epoch);
            }
        }
    }
}

/// Atomically raises `OVERFLOW_MODE_BIT` on `GLOBAL_EPOCH_WORD` ONLY if the global epoch is
/// still `my_epoch`, and immediately transitions this thread into Mode 2 (`overflow_map`).
#[cold]
#[inline(never)]
fn trigger_overflow_for_epoch(hot: &mut HotTls, cold: &mut FastLocalCold, my_epoch: u64) {
    let Some(cur) = raise_global_overflow_for_epoch(my_epoch) else {
        return;
    };
    if !hot.is_stream_mode() {
        let (last_id, last_d) = hot.take_last_delta();
        if last_id != 0 && last_d != 0 {
            // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
            unsafe { (*cold.active_bank_ptr).overflow_map.add(last_id, last_d) };
        }
        cold.flush_l0_to_overflow();
    }
    hot.set_epoch_words(cur | OVERFLOW_MODE_BIT | OVERFLOW_LOCAL_BIT);
}

/// Flushes Mode 1 split stride counters into this thread's single 128-byte `SnapSlot`
/// (plain `Relaxed` stores, ZERO `GLOBAL_NET_BALANCE` contention, ZERO `udiv`, ZERO stack buffer)
/// and runs [`check_global_guard`] once per [`M1_GLOBAL_CHECK_STEP`] global ops.
#[cold]
#[inline(never)]
fn report_mode1_stride_with_cold<const IS_CLONE: bool>(
    hot: &mut HotTls,
    cold: &mut FastLocalCold,
) {
    let old_base = cold.m1_base_cnt;
    let clones = ((hot.clone_word & M1_MASK) - old_base) + u64::from(IS_CLONE);
    let drops = ((hot.drop_word & M1_MASK) - old_base) + u64::from(!IS_CLONE);
    let ops = clones + drops;
    cold.epoch_ops += ops;

    let my_epoch = decode_epoch(hot.clone_word);
    let bank_idx = (my_epoch & 1) as usize;
    let new_base = compute_m1_base_cnt();
    cold.m1_base_cnt = new_base;
    hot.set_epoch_words((hot.clone_word & !M1_MASK) | new_base);

    if cold.snap_id >= MAX_SNAP_SLOTS {
        trigger_overflow_for_epoch(hot, cold, my_epoch);
        return;
    }

    if !hot.active_buckets_ptr.is_null() {
        // SAFETY: `hot.active_buckets_ptr` is exclusively owned by this thread during `my_epoch`,
        // and passing it directly preserves its Tree Borrows mutable provenance!
        unsafe {
            publish_s1_snap(
                hot.active_buckets_ptr,
                bank_idx,
                cold.snap_id,
                cold.snap_start,
                cold.epoch_ops,
            );
        }
    }

    if bump_m1_shard(cold.snap_id, ops) && check_global_guard(bank_idx) {
        trigger_overflow_for_epoch(hot, cold, my_epoch);
    }
}

#[cold]
#[inline(never)]
fn report_mode1_stride<const IS_CLONE: bool>(hot: &mut HotTls) {
    // SAFETY: Called only when no `&mut FastLocalCold` reference is currently live on the stack.
    let cold = unsafe { &mut *hot.cold_ptr };
    report_mode1_stride_with_cold::<IS_CLONE>(hot, cold);
}

#[cold]
#[inline(never)]
fn sync_epoch_or_mode(hot: &mut HotTls) {
    if hot.cold_ptr.is_null() {
        let _ = init_cold(hot);
        return;
    }
    // SAFETY: `cold_ptr` is non-null and owned exclusively by this thread.
    let cold = unsafe { &mut *hot.cold_ptr };
    let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
    let g_epoch = decode_epoch(g);
    let my_epoch = decode_epoch(hot.clone_word);
    let was_quiescent = hot.is_quiescent();

    if !was_quiescent && g_epoch == my_epoch && (g & OVERFLOW_MODE_BIT) != 0 {
        if !hot.is_stream_mode() {
            let (last_id, last_d) = hot.take_last_delta();
            if last_id != 0 && last_d != 0 {
                // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                unsafe { (*cold.active_bank_ptr).overflow_map.add(last_id, last_d) };
            }
            cold.flush_l0_to_overflow();
        }
        hot.set_epoch_words(g | OVERFLOW_LOCAL_BIT);
        return;
    }

    if !was_quiescent && !hot.is_stream_mode() {
        let (last_id, last_d) = hot.take_last_delta();
        if hot.is_overflow_mode() {
            if last_id != 0 && last_d != 0 {
                // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                unsafe { (*cold.active_bank_ptr).overflow_map.add(last_id, last_d) };
            }
            cold.flush_l0_to_overflow();
        } else {
            if last_id != 0 && last_d != 0 {
                // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                unsafe { (*cold.active_bank_ptr).insert_delta_sketch(last_id, last_d) };
            }
            let _ = cold.flush_l0_to_sketch();
        }
    }

    // SAFETY: `slot_ptr` is kept alive by `cold.slot`. RC11 Dekker `fence(SeqCst)` pairs with
    // settler's `GLOBAL_EPOCH_WORD.store(SeqCst)` + `fence(SeqCst)` + `slot.active.load(Acquire)`.
    if was_quiescent {
        ACTIVE_THREAD_COUNT.0.fetch_add(1, Ordering::Relaxed);
    }
    unsafe {
        (*cold.slot_ptr).active.store(true, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        let g2 = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
        let ep2 = decode_epoch(g2);
        let bank_ptr = (*cold.slot_ptr).banks[(ep2 & 1) as usize].get();
        cold.active_bank_ptr = bank_ptr;
        cold.miss_streak = 0;
        cold.l0_net = 0;
        cold.epoch_ops = 0;
        cold.m1_base_cnt = 0;
        hot.active_buckets_ptr = (*bank_ptr).buckets;
        let next_word = if (g2 & OVERFLOW_MODE_BIT) != 0 {
            g2 | OVERFLOW_LOCAL_BIT
        } else {
            g2
        };
        hot.set_epoch_words(next_word);
        (*cold.slot_ptr).ack_epoch.store(ep2, Ordering::Release);
    }
}

/// Forces a `SeqCst` load of `GLOBAL_EPOCH_WORD` and synchronizes this thread to the observed epoch.
///
/// Called on the cold `AtomicSpectralArc::swap()` path immediately after `ptr.swap(SeqCst)` to
/// establish the C++20 `[atomics.order]` total-order chain `S_ep <_hb L_R <_fr SW_W <_sb L_W`.
#[inline]
pub(crate) fn sync_epoch_seqcst() {
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::SeqCst);
        if decode_epoch(hot.clone_word) != decode_epoch(g)
            || hot.is_quiescent()
            || hot.cold_ptr.is_null()
        {
            sync_epoch_or_mode(hot);
        }
    });
}

/// Restores `hot.clone_word = prev_cw` after a speculative increment in `atomic_load_owned_fast`
/// missed `hot.last_ptr`, then dispatches to [`handle_last_miss`].
#[cold]
#[inline(never)]
fn handle_last_miss_undo_clone(hot: &mut HotTls, prev_cw: u64, meta_ptr: *const BoxMeta) {
    hot.clone_word = prev_cw;
    handle_last_miss::<true>(hot, meta_ptr);
}

/// Mode 0 front-cache miss or 20-bit counter saturation handler: flushes previous
/// `(last_id, clones - drops)` into L0 (never dereferencing `last_ptr`) and installs `meta_ptr`.
#[cold]
#[inline(never)]
fn handle_last_miss<const IS_CLONE: bool>(hot: &mut HotTls, meta_ptr: *const BoxMeta) {
    // SAFETY: `handle_last_miss` is only reached in initialized Mode 0; `meta_ptr` is live.
    let cold = unsafe { &mut *hot.cold_ptr };
    let id = unsafe { (*meta_ptr).powers[1] };
    let (prev_id, prev_delta) = hot.take_last_delta();
    if prev_id != 0 && prev_delta != 0 {
        cold.l0_insert(hot, prev_id, prev_delta);
    }
    // Check whether `l0_insert` kept us in Mode 0 or promoted us into Mode 1 / Mode 2.
    if (hot.clone_word & (STREAM_L1_BIT | OVERFLOW_LOCAL_BIT)) == 0 {
        hot.last_ptr = meta_ptr.addr();
        hot.last_id = id;
        if IS_CLONE {
            hot.clone_word += 1;
        } else {
            hot.drop_word += 1;
        }
    } else if hot.is_overflow_mode() {
        // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
        unsafe {
            (*cold.active_bank_ptr)
                .overflow_map
                .add(id, if IS_CLONE { 1 } else { -1 });
        }
    } else {
        // SAFETY: `meta_ptr` is live; `active_buckets_ptr` is exclusively owned.
        unsafe { SpectralBank::add_precomputed::<IS_CLONE>(hot.active_buckets_ptr, &*meta_ptr) };
        let w = if IS_CLONE { hot.clone_word } else { hot.drop_word };
        let next_w = w.wrapping_add(1);
        if ((next_w ^ (w & !M1_MASK)) >> M1_SHIFT) == 0 {
            if IS_CLONE {
                hot.clone_word = next_w;
            } else {
                hot.drop_word = next_w;
            }
        } else {
            report_mode1_stride_with_cold::<IS_CLONE>(hot, cold);
        }
    }
}

#[cold]
#[inline(never)]
fn record_slow_cold<const IS_CLONE: bool>(hot: &mut HotTls, g: u64, meta_ptr: *const BoxMeta) {
    // Mode 1 stride guard reached (same epoch, Mode 1, Bit 63 clear, low bits == M1_MASK)
    let w = if IS_CLONE { hot.clone_word } else { hot.drop_word };
    if mode1_slow_hit(w, g) {
        // SAFETY: `meta_ptr` is live; `active_buckets_ptr` is exclusively owned.
        unsafe { SpectralBank::add_precomputed::<IS_CLONE>(hot.active_buckets_ptr, &*meta_ptr) };
        report_mode1_stride::<IS_CLONE>(hot);
        return;
    }
    // Mode 0 front-cache miss or 20-bit counter saturation (same epoch, Mode 0)
    if mode0_slow_hit(hot.clone_word, g) {
        handle_last_miss::<IS_CLONE>(hot, meta_ptr);
        return;
    }
    // Mode 2 overflow fast path (no epoch change)
    if mode2_slow_hit(hot.clone_word, g) {
        // SAFETY: `cold_ptr`, `active_bank_ptr`, and `meta_ptr` are valid and live.
        unsafe {
            (*(*hot.cold_ptr).active_bank_ptr)
                .overflow_map
                .add((*meta_ptr).powers[1], if IS_CLONE { 1 } else { -1 });
        }
        return;
    }
    // Epoch changed, uninitialized, quiescent, or bit-63 just fired -> sync then record!
    sync_epoch_or_mode(hot);
    record_already_synced_cold::<IS_CLONE>(hot, meta_ptr);
}

/// Records `+1` or `-1` into the thread's already-synced bank (used after `sync_epoch_or_mode`
/// and by `AtomicSpectralArc::load_owned` cold paths).
#[cold]
#[inline(never)]
fn record_already_synced_cold<const IS_CLONE: bool>(hot: &mut HotTls, meta_ptr: *const BoxMeta) {
    let w = if IS_CLONE { hot.clone_word } else { hot.drop_word };
    if (w & (STREAM_L1_BIT | OVERFLOW_LOCAL_BIT)) == 0 {
        if hot.last_ptr == meta_ptr.addr() {
            if IS_CLONE {
                if (hot.clone_word & CNT_MASK) < CNT_MASK {
                    hot.clone_word += 1;
                    return;
                }
            } else if (hot.drop_word & CNT_MASK) < CNT_MASK {
                hot.drop_word += 1;
                return;
            }
        }
        handle_last_miss::<IS_CLONE>(hot, meta_ptr);
    } else if (w & STREAM_L1_BIT) != 0 {
        // SAFETY: `meta_ptr` is live; `active_buckets_ptr` is exclusively owned.
        unsafe { SpectralBank::add_precomputed::<IS_CLONE>(hot.active_buckets_ptr, &*meta_ptr) };
        let next_w = w.wrapping_add(1);
        if ((next_w ^ (w & !M1_MASK)) >> M1_SHIFT) == 0 {
            if IS_CLONE {
                hot.clone_word = next_w;
            } else {
                hot.drop_word = next_w;
            }
        } else {
            report_mode1_stride::<IS_CLONE>(hot);
        }
    } else {
        // SAFETY: `cold_ptr`, `active_bank_ptr`, and `meta_ptr` are valid and live.
        unsafe {
            (*(*hot.cold_ptr).active_bank_ptr)
                .overflow_map
                .add((*meta_ptr).powers[1], if IS_CLONE { 1 } else { -1 });
        }
    }
}

/// Inline Mode 0 (9-instruction, single-`cbnz`, zero-dereference) + inline Mode 1 (single-register
/// SIMD bucket fold, split stride counter, zero call/spill overhead) hot path for
/// `SpectralArc::clone()` (`IS_CLONE = true`) and `SpectralArc::drop()` (`IS_CLONE = false`).
#[inline(always)]
pub(crate) fn record_unit_fast<const IS_CLONE: bool>(meta_ptr: *const BoxMeta) {
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Relaxed);
        let raw_ptr = meta_ptr.addr() as u64;
        if IS_CLONE {
            let cw = hot.clone_word;
            let lp = hot.last_ptr as u64;
            let next_cw = cw.wrapping_add(1);
            let diff = next_cw ^ g;
            // Mode 0 fallthrough: exact-width 8-byte `ldr`/`str` + single `eor/orr/cbnz` branch.
            if mode0_fast_diff_hit(diff, lp, raw_ptr) {
                hot.clone_word = next_cw;
            } else {
                cold_branch_hint();
                if mode1_fast_diff_hit(diff) {
                    // Mode 1 inline streaming path: reuses `diff = next_cw ^ g` (1 instruction check!),
                    // zero call overhead, zero register spills, split clone/drop counters.
                    hot.clone_word = next_cw;
                    // SAFETY: `meta_ptr` is live; `active_buckets_ptr` is exclusively owned & non-null in Mode 1.
                    unsafe {
                        SpectralBank::add_precomputed::<true>(hot.active_buckets_ptr, &*meta_ptr);
                    }
                } else {
                    record_slow_cold::<true>(hot, g, meta_ptr);
                }
            }
        } else {
            let lp = hot.last_ptr as u64;
            let dw = hot.drop_word;
            let next_dw = dw.wrapping_add(1);
            let diff = next_dw ^ g;
            if mode0_fast_diff_hit(diff, lp, raw_ptr) {
                hot.drop_word = next_dw;
            } else {
                cold_branch_hint();
                if mode1_fast_diff_hit(diff) {
                    hot.drop_word = next_dw;
                    // SAFETY: `meta_ptr` is live; `active_buckets_ptr` is exclusively owned & non-null in Mode 1.
                    unsafe {
                        SpectralBank::add_precomputed::<false>(hot.active_buckets_ptr, &*meta_ptr);
                    }
                } else {
                    record_slow_cold::<false>(hot, g, meta_ptr);
                }
            }
        }
    });
}

/// Inline zero-dereference hot path for `AtomicSpectralArc::load_owned()`.
///
/// Guarantees the thread is pinned to its active epoch BEFORE executing `ptr.load(SeqCst)`,
/// then records `+1` into that exact pinned epoch without re-syncing.
///
/// # Safety
/// Every non-null `*mut B` stored in `ptr` must be `#[repr(C)]` with `BoxMeta` at offset 0.
#[inline(always)]
pub(crate) unsafe fn atomic_load_owned_fast<B>(ptr: &AtomicPtr<B>) -> *mut B {
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Relaxed);
        let cw = hot.clone_word;
        let lp = hot.last_ptr;
        let next_cw = cw.wrapping_add(1);
        let diff = next_cw ^ g;
        if atomic_load_mode0_diff_hit(diff) {
            // Mode 0 fast path: already active & pinned to epoch `g`, counter won't overflow!
            // Speculatively store `next_cw` so its 4-cycle store-to-load forward overlaps `ldar`
            // on ARM64; on a rare miss (`raw != lp`), `handle_last_miss_undo_clone` restores `cw`.
            hot.clone_word = next_cw;
            let raw = ptr.load(Ordering::SeqCst);
            if raw.addr() != lp {
                handle_last_miss_undo_clone(hot, cw, raw.cast::<BoxMeta>());
            }
            raw
        } else {
            cold_branch_hint();
            if mode1_fast_diff_hit(diff) {
                // Mode 1 inline fast path: already active & pinned to epoch `g` BEFORE `ptr.load(SeqCst)`!
                hot.clone_word = next_cw;
                let raw = ptr.load(Ordering::SeqCst);
                // SAFETY: `raw` is a live `ArcBox` with `BoxMeta` at offset 0; active bank is exclusively owned.
                unsafe {
                    SpectralBank::add_precomputed::<true>(
                        hot.active_buckets_ptr,
                        &*raw.cast::<BoxMeta>(),
                    );
                }
                raw
            } else {
                // SAFETY: Forwarded from caller precondition.
                unsafe { atomic_load_owned_cold(hot, g, ptr) }
            }
        }
    })
}

#[cold]
#[inline(never)]
unsafe fn atomic_load_owned_cold<B>(hot: &mut HotTls, g: u64, ptr: &AtomicPtr<B>) -> *mut B {
    if mode1_slow_hit(hot.clone_word, g) {
        // Mode 1 same epoch, stride guard reached — already pinned BEFORE `ptr.load(SeqCst)`!
        let raw = ptr.load(Ordering::SeqCst);
        // SAFETY: `raw` is a live `ArcBox` with `BoxMeta` at offset 0; active bank is exclusively owned.
        unsafe {
            SpectralBank::add_precomputed::<true>(hot.active_buckets_ptr, &*raw.cast::<BoxMeta>());
        }
        report_mode1_stride::<true>(hot);
        return raw;
    }
    if mode0_slow_hit(hot.clone_word, g) {
        // Mode 0 same epoch, 20-bit counter just saturated — already pinned BEFORE `ptr.load(SeqCst)`.
        let raw = ptr.load(Ordering::SeqCst);
        handle_last_miss::<true>(hot, raw.cast::<BoxMeta>());
        return raw;
    }
    if !mode2_slow_hit(hot.clone_word, g) {
        // Sync epoch FIRST (before loading `ptr`)!
        sync_epoch_or_mode(hot);
    }
    let raw = ptr.load(Ordering::SeqCst);
    record_already_synced_cold::<true>(hot, raw.cast::<BoxMeta>());
    raw
}

/// Marks the current thread as quiescent, flushing its L0 buffer to the current epoch bank
/// so epoch settlement never waits on this thread while it is blocked or parked.
///
/// The thread automatically re-enters active state on its next `clone`, `drop`, or `load_owned`
/// via the cold Dekker path.
pub fn quiescent() {
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        if hot.cold_ptr.is_null() {
            return;
        }
        // SAFETY: `cold_ptr` is initialized and owned by this thread.
        let cold = unsafe { &mut *hot.cold_ptr };
        let was_active = !hot.is_quiescent();
        let my_epoch = decode_epoch(hot.clone_word);
        let mut extra_sketch_ops = 0u64;
        if was_active && !hot.is_stream_mode() {
            let (last_id, last_d) = hot.take_last_delta();
            if hot.is_overflow_mode() {
                if last_id != 0 && last_d != 0 {
                    // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                    unsafe { (*cold.active_bank_ptr).overflow_map.add(last_id, last_d) };
                }
                cold.flush_l0_to_overflow();
            } else {
                if last_id != 0 && last_d != 0 {
                    // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                    unsafe { (*cold.active_bank_ptr).insert_delta_sketch(last_id, last_d) };
                    extra_sketch_ops += 1;
                }
                extra_sketch_ops += cold.flush_l0_to_sketch();
            }
        } else {
            hot.last_ptr = 0;
            hot.last_id = 0;
        }
        if was_active {
            publish_and_check_before_inactive(hot, cold, my_epoch, extra_sketch_ops);
            ACTIVE_THREAD_COUNT.0.fetch_sub(1, Ordering::Relaxed);
        }
        let g = decode_epoch(GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire));
        hot.set_epoch_words(SENTINEL_QUIESCENT);
        // SAFETY: `slot_ptr` is kept alive by `cold.slot`.
        unsafe {
            (*cold.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*cold.slot_ptr).active.store(false, Ordering::Release);
        }
    });
}

/// Runs `f` while the current thread is marked quiescent (e.g., before sleeping, parking,
/// or awaiting a blocking lock/channel).
#[inline]
pub fn quiescent_scope<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    quiescent();
    f()
}

/// RAII handle for a background epoch settler thread created by [`spawn_settler`].
///
/// Automatically marks the dropping thread quiescent and cleanly stops/joins the settler.
pub struct SettlerHandle {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for SettlerHandle {
    fn drop(&mut self) {
        quiescent();
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Spawns a background epoch settler thread that calls [`settle_epoch`] every `interval`.
///
/// Stopping and joining happens automatically when the returned [`SettlerHandle`] is dropped.
pub fn spawn_settler(interval: Duration) -> SettlerHandle {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            std::thread::sleep(interval);
            let st = settle_epoch();
            debug_assert_eq!(st.residual_buckets, 0);
        }
    });
    SettlerHandle {
        stop,
        handle: Some(handle),
    }
}

/// Statistics returned by a single call to [`settle_epoch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettleStats {
    /// Number of surviving `(id, delta)` pairs decoded algebraically from the GF(2³¹ − 1) sketch.
    pub decoded_survivors: usize,
    /// Number of delta entries drained from Mode 2 overflow maps (`0` during steady-state streaming).
    pub spill_entries: usize,
    /// Number of objects physically dropped and deallocated after completing 1-epoch quarantine.
    pub reclaimed: usize,
    /// Number of undecodable buckets remaining after Degree-2 peeling (`0` on exact recovery).
    pub residual_buckets: usize,
    /// Whether the bit-63 net-balance overflow guard fired during the closed epoch.
    pub overflow_triggered: bool,
}

/// Aggregate settlement telemetry returned by [`Domain::metrics`].
#[derive(Debug, Clone, Copy)]
pub struct SettleMetrics {
    /// Peak per-epoch memory footprint across all registered thread banks (bytes).
    pub peak_epoch_bytes: usize,
    /// Mean pure settle work time (merge + decode + reclaim) in microseconds.
    pub avg_settle_us: f64,
    /// 99th-percentile settle work time in microseconds.
    pub p99_settle_us: f64,
    /// Maximum settle work time in microseconds.
    pub max_settle_us: f64,
    /// Count of epochs where Mode 2 overflow guard triggered.
    pub overflow_epochs: u64,
}

/// Advances the global epoch by 1, waits for active threads to flip banks, merges and
/// decodes the closed epoch via GF(2³¹ − 1) Degree-2 Berlekamp–Massey peeling,
/// and reclaims objects past 1-epoch quarantine.
pub fn settle_epoch() -> SettleStats {
    domain().settle_epoch()
}

/// Runs three consecutive epoch settlements so every pending zero-refcount object completes
/// its 1-epoch quarantine and is physically reclaimed.
pub fn settle_full() -> SettleStats {
    domain().settle_full()
}

/// Returns the exact count of currently live [`crate::SpectralArc`] allocations.
pub fn live_objects() -> usize {
    slab::count_live_objects()
}

impl Domain {
    /// Resets accumulated settlement telemetry counters.
    pub fn reset_metrics(&self) {
        let mut st = self.settler.lock().unwrap();
        st.peak_epoch_bytes = 0;
        st.total_settle_ns = 0;
        st.timed_epochs = 0;
        st.settle_samples_us.clear();
        st.overflow_epochs = 0;
    }

    /// Returns aggregate settlement telemetry ([`SettleMetrics`]).
    pub fn metrics(&self) -> SettleMetrics {
        let st = self.settler.lock().unwrap();
        let avg_settle_us = if st.timed_epochs == 0 {
            0.0
        } else {
            (st.total_settle_ns as f64 / st.timed_epochs as f64) / 1e3
        };
        let mut s = st.settle_samples_us.clone();
        s.sort_by(f64::total_cmp);
        let p99_settle_us = if s.is_empty() {
            0.0
        } else {
            s[((s.len() - 1) * 99) / 100]
        };
        let max_settle_us = s.last().copied().unwrap_or(0.0);
        SettleMetrics {
            peak_epoch_bytes: st.peak_epoch_bytes,
            avg_settle_us,
            p99_settle_us,
            max_settle_us,
            overflow_epochs: st.overflow_epochs,
        }
    }

    /// Advances the global epoch by 1 and reconciles the closed epoch.
    pub fn settle_epoch(&self) -> SettleStats {
        let mut st = self.settler.lock().unwrap();
        let closed_word = GLOBAL_EPOCH_WORD.0.load(Ordering::Relaxed);
        let closed_epoch = decode_epoch(closed_word);
        let overflow_triggered = (closed_word & OVERFLOW_MODE_BIT) != 0;
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        GLOBAL_NET_BALANCE.0.store(0, Ordering::Relaxed);
        for shard in &GLOBAL_M1_SHARDS {
            shard.0.store(0, Ordering::Relaxed);
        }
        GLOBAL_SNAP_STRIKES.0.store(0, Ordering::Relaxed);
        GLOBAL_GUARD_ALERT.0.store(false, Ordering::Relaxed);
        GLOBAL_EPOCH_WORD
            .0
            .store(encode_epoch(next_epoch), Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);

        st.slots_buf.clear();
        {
            let reg = self.registry.lock().unwrap();
            st.slots_buf.extend(reg.slots.iter().cloned());
        }
        for slot in &st.slots_buf {
            let mut spins = 0u32;
            while slot.active.load(Ordering::Acquire)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }

        let t_work = Instant::now();

        st.spills_buf.clear();
        st.deltas_buf.clear();
        let mut any_sketch_dirty = false;
        let mut epoch_bytes = 0usize;

        let SettlerState {
            ref mut total_buckets,
            ref mut peel_queue,
            ref mut peel_in_queue,
            ref mut spills_buf,
            ref mut deltas_buf,
            ref mut slots_buf,
            ref mut quarantine,
            ref mut pending_recycle,
            ref mut peak_epoch_bytes,
            ref mut overflow_epochs,
            ref mut total_decoded_survivors,
            ref mut overflow_failures,
            ref mut total_spill_entries,
            ..
        } = *st;

        for slot in slots_buf.iter() {
            // SAFETY: Every active thread has acked `next_epoch` (Release -> Acquire) or is
            // quiescent/retired (Release -> Acquire), so no thread accesses `banks[bank_idx]`.
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            let bucket_bytes = if !bank.buckets.is_null() {
                core::mem::size_of::<[Bucket31; BUCKET_COUNT]>()
            } else {
                core::mem::size_of::<ThreadSlot>()
            };
            epoch_bytes += bucket_bytes + bank.overflow_map.bytes_allocated();
            if bank.sketch_dirty {
                any_sketch_dirty = true;
                if !bank.buckets.is_null() {
                    // SAFETY: Exclusive settler ownership of closed bank; `bank.buckets` holds
                    // `BUCKET_COUNT` initialized `Bucket31` elements.
                    let slice =
                        unsafe { core::slice::from_raw_parts_mut(bank.buckets, BUCKET_COUNT) };
                    field31::merge_and_zero_slice(&mut total_buckets[..], slice);
                }
                clear_s1_snap(bank_idx, slot.snap_id);
                bank.sketch_dirty = false;
            }
            if !bank.overflow_map.is_empty() {
                bank.overflow_map.drain_into(spills_buf);
            }
        }
        slots_buf.clear();

        if epoch_bytes > *peak_epoch_bytes {
            *peak_epoch_bytes = epoch_bytes;
        }
        if overflow_triggered {
            *overflow_epochs += 1;
        }

        {
            let mut reg = self.registry.lock().unwrap();
            let mut freed_snaps: Vec<usize> = Vec::new();
            reg.slots.retain(|slot| {
                if !slot.retired.load(Ordering::Acquire) {
                    return true;
                }
                // SAFETY: Retired thread has exited and published `retired = true (Release)`.
                let b0 = unsafe { &*slot.banks[0].get() };
                let b1 = unsafe { &*slot.banks[1].get() };
                let keep = b0.sketch_dirty
                    || b1.sketch_dirty
                    || !b0.overflow_map.is_empty()
                    || !b1.overflow_map.is_empty();
                if !keep {
                    freed_snaps.push(slot.snap_id);
                }
                keep
            });
            for sid in freed_snaps {
                reg.free_snap_id(sid);
            }
        }

        let mut decoded_count = 0usize;
        let mut residual_buckets = 0usize;

        if any_sketch_dirty {
            match field31::peel_table_with_scratch(
                &mut total_buckets[..],
                slab::is_id_alive,
                peel_queue,
                peel_in_queue,
                deltas_buf,
            ) {
                Ok(cnt) => {
                    decoded_count = cnt;
                    *total_decoded_survivors += decoded_count as u64;
                }
                Err(rem) => {
                    // Cold fallback: try exact full-rank F_{Q31} Gaussian elimination for rare
                    // sub-threshold triple parallel edges or tiny `K_{3,3}` 3-cores!
                    let mut resolved = false;
                    if rem <= 64 {
                        let is_res: Vec<bool> = total_buckets.iter().map(|b| !b.is_zero()).collect();
                        if let Some(cands) =
                            slab::collect_live_ids_in_residual(&is_res, HALF_MASK, HALF_BUCKETS, 128)
                        {
                            let before_len = deltas_buf.len();
                            if let Ok(extra) = field31::solve_residual_gauss(
                                &mut total_buckets[..],
                                &cands,
                                deltas_buf,
                            ) {
                                decoded_count = before_len + extra;
                                *total_decoded_survivors += decoded_count as u64;
                                resolved = true;
                            }
                        }
                    }
                    if !resolved {
                        residual_buckets = total_buckets.iter().filter(|b| !b.is_zero()).count();
                        *overflow_failures += 1;
                        total_buckets.fill(Bucket31::default());
                    }
                }
            }
        }

        let spill_entries = spills_buf.len();
        if spill_entries > 0 {
            *total_spill_entries += spill_entries as u64;
            deltas_buf.extend_from_slice(spills_buf);
        }

        for &(id, delta) in deltas_buf.iter() {
            if let Some(mptr) = slab::meta_slot_ptr(id) {
                // SAFETY: `mptr` points to a valid `MetaSlot` in an allocated segment.
                let m = unsafe { &*mptr };
                let st_bits = m.state.load(Ordering::Acquire);
                if (st_bits & ALIVE_BIT) != 0 {
                    // SAFETY: Only the settler mutates `refcount` once alive.
                    let rc = unsafe {
                        let r = m.refcount.get();
                        *r += delta;
                        *r
                    };
                    if rc > 0 {
                        if (st_bits & !ALIVE_BIT) != 0 {
                            m.state.store(ALIVE_BIT, Ordering::Relaxed);
                        }
                    } else if rc == 0 && (st_bits & !ALIVE_BIT) == 0 {
                        m.state
                            .store(ALIVE_BIT | (closed_epoch + 1), Ordering::Relaxed);
                        quarantine.push((id, closed_epoch));
                    }
                }
            }
        }

        let mut reclaimed = 0usize;
        let mut write_idx = 0usize;
        let q_len = quarantine.len();
        for read_idx in 0..q_len {
            let (id, z_ep) = quarantine[read_idx];
            if closed_epoch > z_ep {
                if let Some(mptr) = slab::meta_slot_ptr(id) {
                    // SAFETY: `mptr` points to a valid `MetaSlot`.
                    let m = unsafe { &*mptr };
                    let st_bits = m.state.load(Ordering::Acquire);
                    // SAFETY: Exclusive settler access while `ALIVE_BIT` is set.
                    let rc = unsafe { *m.refcount.get() };
                    if (st_bits & ALIVE_BIT) != 0
                        && rc == 0
                        && (st_bits & !ALIVE_BIT) == (z_ep + 1)
                    {
                        // SAFETY: 1-epoch quarantine guarantees no thread holds a live handle.
                        let raw_ptr = unsafe { *m.raw_ptr.get() };
                        let drop_fn = unsafe { *m.drop_fn.get() };
                        m.state.store(0, Ordering::Release);
                        if let Some(f) = drop_fn {
                            // SAFETY: `raw_ptr` came from `Box::into_raw` of the exact `ArcBox<T>`.
                            unsafe { f(raw_ptr) };
                        }
                        reclaimed += 1;
                        pending_recycle.push(id);
                    }
                }
            } else {
                quarantine[write_idx] = (id, z_ep);
                write_idx += 1;
            }
        }
        quarantine.truncate(write_idx);

        if pending_recycle.len() >= ID_BATCH_SIZE as usize {
            // Sort ascending so contiguous freed blocks coalesce into sequential cursor runs
            // inside `refill_ids_cold()`, matching bump allocation speed on recycled IDs!
            pending_recycle.sort_unstable();
            let batch_sz = ID_BATCH_SIZE as usize;
            let mut rb = self.recycled_batches.lock().unwrap();
            while pending_recycle.len() >= batch_sz {
                let split_at = pending_recycle.len() - batch_sz;
                let batch = pending_recycle.split_off(split_at);
                rb.push(batch);
            }
        }

        st.total_reclaimed += reclaimed as u64;
        st.total_epochs_settled += 1;
        let elapsed_ns = t_work.elapsed().as_nanos() as u64;
        st.total_settle_ns += elapsed_ns;
        st.timed_epochs += 1;
        st.settle_samples_us.push(elapsed_ns as f64 / 1e3);

        SettleStats {
            decoded_survivors: decoded_count,
            spill_entries,
            reclaimed,
            residual_buckets,
            overflow_triggered,
        }
    }

    /// Runs three consecutive epoch settlements to drain pending quarantines.
    pub fn settle_full(&self) -> SettleStats {
        let _ = self.settle_epoch();
        let _ = self.settle_epoch();
        self.settle_epoch()
    }
}

/// Tears down global slab segments and recycled batches after all worker threads have exited
/// and all live objects have been reclaimed. Intended only for Miri zero-leak verification.
///
/// # Safety
/// Must only be called when no other threads are running or hold cached slab pointers,
/// and after `settle_full()` has reclaimed all objects.
#[cfg(miri)]
#[doc(hidden)]
pub unsafe fn reset_for_miri_teardown() {
    quiescent();
    let _ = settle_full();
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        hot.id_cursor = 0;
        hot.id_limit = 0;
        hot.slot_cursor = core::ptr::null();
        if !hot.cold_ptr.is_null() {
            // SAFETY: Current thread is sole owner of its `FastLocalCold`.
            let cold = unsafe { &mut *hot.cold_ptr };
            cold.recycled_ids.clear();
        }
    });
    domain().recycled_batches.lock().unwrap().clear();
    {
        let mut st = domain().settler.lock().unwrap();
        st.pending_recycle.clear();
        st.quarantine.clear();
        st.settle_samples_us.clear();
        st.spills_buf.clear();
        st.deltas_buf.clear();
        st.slots_buf.clear();
        st.peel_queue.clear();
    }
    // SAFETY: Caller guarantees no other threads hold cached segment pointers.
    unsafe { slab::reset_slab_for_miri_teardown() };
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    const MAX_EPOCH: u64 = 1u64 << 39;

    #[inline(always)]
    const fn encode_global_word(ep: u64, ov: bool) -> u64 {
        encode_epoch(ep) | if ov { OVERFLOW_MODE_BIT } else { 0 }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LocalMode {
        Uninit,
        Quiescent,
        Mode0 { ep: u64, cnt: u64 },
        Mode1 { ep: u64, cnt: u64 },
        Mode2 { ep: u64 },
    }

    fn any_valid_local_mode() -> LocalMode {
        let tag: u8 = kani::any();
        kani::assume(tag <= 4);
        match tag {
            0 => LocalMode::Uninit,
            1 => LocalMode::Quiescent,
            2 => {
                let ep: u64 = kani::any();
                let cnt: u64 = kani::any();
                kani::assume(ep < MAX_EPOCH);
                kani::assume(cnt < CNT_GUARD_BIT);
                LocalMode::Mode0 { ep, cnt }
            }
            3 => {
                let ep: u64 = kani::any();
                let cnt: u64 = kani::any();
                kani::assume(ep < MAX_EPOCH);
                kani::assume(cnt < M1_GUARD_BIT);
                LocalMode::Mode1 { ep, cnt }
            }
            _ => {
                let ep: u64 = kani::any();
                kani::assume(ep < MAX_EPOCH);
                LocalMode::Mode2 { ep }
            }
        }
    }

    const fn encode_local_word(m: LocalMode) -> u64 {
        match m {
            LocalMode::Uninit => SENTINEL_UNINIT,
            LocalMode::Quiescent => SENTINEL_QUIESCENT,
            LocalMode::Mode0 { ep, cnt } => encode_epoch(ep) | cnt,
            LocalMode::Mode1 { ep, cnt } => encode_epoch(ep) | STREAM_L1_BIT | cnt,
            LocalMode::Mode2 { ep } => encode_epoch(ep) | OVERFLOW_MODE_BIT | OVERFLOW_LOCAL_BIT,
        }
    }

    #[kani::proof]
    fn kani_decode_encode_global_exact() {
        let ep: u64 = kani::any();
        let ov: bool = kani::any();
        kani::assume(ep < MAX_EPOCH);
        let g = encode_global_word(ep, ov);
        assert_eq!(decode_epoch(g), ep);
        assert_eq!((g & OVERFLOW_MODE_BIT) != 0, ov);
        assert_eq!(
            g & (STREAM_L1_BIT | OVERFLOW_LOCAL_BIT | QUIESCENT_BIT | CNT_GUARD_BIT | CNT_MASK),
            0
        );
    }

    #[kani::proof]
    fn kani_decode_encode_local_all_modes() {
        let m = any_valid_local_mode();
        let w = encode_local_word(m);
        let mut hot = HotTls::UNINIT;
        hot.set_epoch_words(w);
        match m {
            LocalMode::Uninit => {
                assert!(!hot.is_quiescent());
                assert!(hot.is_stream_mode());
                assert!(hot.is_overflow_mode());
            }
            LocalMode::Quiescent => {
                assert!(hot.is_quiescent());
            }
            LocalMode::Mode0 { ep, .. } => {
                assert_eq!(decode_epoch(w), ep);
                assert!(!hot.is_quiescent());
                assert!(!hot.is_stream_mode());
                assert!(!hot.is_overflow_mode());
            }
            LocalMode::Mode1 { ep, .. } => {
                assert_eq!(decode_epoch(w), ep);
                assert!(!hot.is_quiescent());
                assert!(hot.is_stream_mode());
                assert!(!hot.is_overflow_mode());
            }
            LocalMode::Mode2 { ep } => {
                assert_eq!(decode_epoch(w), ep);
                assert!(!hot.is_quiescent());
                assert!(!hot.is_stream_mode());
                assert!(hot.is_overflow_mode());
            }
        }
    }

    #[kani::proof]
    fn kani_mode0_fast_check_iff() {
        let m = any_valid_local_mode();
        let ep_g: u64 = kani::any();
        let ov: bool = kani::any();
        let lp: u64 = kani::any();
        let ptr: u64 = kani::any();
        kani::assume(ep_g < MAX_EPOCH);

        let w = encode_local_word(m);
        let g = encode_global_word(ep_g, ov);
        let next_w = w.wrapping_add(1);
        let diff = next_w ^ g;
        let hit = mode0_fast_diff_hit(diff, lp, ptr);

        let expected = match m {
            LocalMode::Mode0 { ep, cnt } => ep == ep_g && !ov && cnt < CNT_MASK && lp == ptr,
            _ => false,
        };
        assert_eq!(hit, expected);

        if hit {
            if let LocalMode::Mode0 { ep, cnt } = m {
                assert_eq!(next_w, encode_local_word(LocalMode::Mode0 { ep, cnt: cnt + 1 }));
                assert_eq!(decode_epoch(next_w), ep_g);
                assert_eq!(next_w & CNT_GUARD_BIT, 0);
            }
        }
    }

    #[kani::proof]
    fn kani_atomic_load_fast_check_iff() {
        let m = any_valid_local_mode();
        let ep_g: u64 = kani::any();
        let ov: bool = kani::any();
        kani::assume(ep_g < MAX_EPOCH);

        let w = encode_local_word(m);
        let g = encode_global_word(ep_g, ov);
        let next_w = w.wrapping_add(1);
        let hit = atomic_load_mode0_diff_hit(next_w ^ g);

        let expected = match m {
            LocalMode::Mode0 { ep, cnt } => ep == ep_g && !ov && cnt < CNT_MASK,
            _ => false,
        };
        assert_eq!(hit, expected);
    }

    #[kani::proof]
    fn kani_mode1_fast_check_iff() {
        let m = any_valid_local_mode();
        let ep_g: u64 = kani::any();
        let ov: bool = kani::any();
        kani::assume(ep_g < MAX_EPOCH);

        let w = encode_local_word(m);
        let g = encode_global_word(ep_g, ov);
        let next_w = w.wrapping_add(1);
        let hit = mode1_fast_diff_hit(next_w ^ g);

        let expected = match m {
            LocalMode::Mode1 { ep, cnt } => ep == ep_g && !ov && cnt < M1_MASK,
            _ => false,
        };
        assert_eq!(hit, expected);

        if let LocalMode::Mode1 { ep, cnt } = m {
            if hit {
                assert_eq!(next_w, encode_local_word(LocalMode::Mode1 { ep, cnt: cnt + 1 }));
                assert_eq!(decode_epoch(next_w), ep_g);
                assert_eq!(next_w & M1_GUARD_BIT, 0);
            } else if ep == ep_g && !ov && cnt == M1_MASK {
                // Bit-8 guard stops at 255 without ever corrupting epoch bit 21.
                assert!(mode1_slow_hit(w, g));
                assert_eq!(decode_epoch(next_w), ep_g);
            }
        }
    }

    #[kani::proof]
    fn kani_mode0_mode1_fast_mutually_exclusive_unconstrained() {
        // Holds over ALL 2^256 unconstrained u64 bit patterns, without assuming valid encoding!
        let w: u64 = kani::any();
        let g: u64 = kani::any();
        let lp: u64 = kani::any();
        let ptr: u64 = kani::any();
        let diff = w.wrapping_add(1) ^ g;
        assert!(!(mode0_fast_diff_hit(diff, lp, ptr) && mode1_fast_diff_hit(diff)));
        assert!(!(atomic_load_mode0_diff_hit(diff) && mode1_fast_diff_hit(diff)));
    }

    #[kani::proof]
    fn kani_slow_dispatch_exact_and_disjoint() {
        let m = any_valid_local_mode();
        let ep_g: u64 = kani::any();
        let ov: bool = kani::any();
        kani::assume(ep_g < MAX_EPOCH);

        let w = encode_local_word(m);
        let g = encode_global_word(ep_g, ov);

        let m1 = mode1_slow_hit(w, g);
        let m0 = mode0_slow_hit(w, g);
        let m2 = mode2_slow_hit(w, g);

        let exp_m1 = matches!(m, LocalMode::Mode1 { ep, .. } if ep == ep_g && !ov);
        let exp_m0 = matches!(m, LocalMode::Mode0 { ep, .. } if ep == ep_g && !ov);
        let exp_m2 = matches!(m, LocalMode::Mode2 { ep } if ep == ep_g && ov);

        assert_eq!(m1, exp_m1);
        assert_eq!(m0, exp_m0);
        assert_eq!(m2, exp_m2);
        assert!(u8::from(m1) + u8::from(m0) + u8::from(m2) <= 1);
    }

    #[kani::proof]
    fn kani_take_last_delta_exact() {
        let ep: u64 = kani::any();
        let clones: u64 = kani::any();
        let drops: u64 = kani::any();
        let id: u32 = kani::any();
        let ptr: usize = kani::any();
        kani::assume(ep < MAX_EPOCH);
        kani::assume(clones < CNT_GUARD_BIT);
        kani::assume(drops < CNT_GUARD_BIT);

        let mut hot = HotTls::UNINIT;
        hot.clone_word = encode_local_word(LocalMode::Mode0 { ep, cnt: clones });
        hot.drop_word = encode_local_word(LocalMode::Mode0 { ep, cnt: drops });
        hot.last_id = id;
        hot.last_ptr = ptr;

        let (out_id, out_delta) = hot.take_last_delta();
        assert_eq!(out_id, id);
        assert_eq!(out_delta, (clones as i32) - (drops as i32));
        assert_eq!(hot.last_id, 0);
        assert_eq!(hot.last_ptr, 0);
        assert_eq!(hot.clone_word, encode_local_word(LocalMode::Mode0 { ep, cnt: 0 }));
        assert_eq!(hot.drop_word, encode_local_word(LocalMode::Mode0 { ep, cnt: 0 }));
    }

    #[kani::proof]
    fn kani_m1_base_cnt_and_stride_reset_in_bounds() {
        let active: usize = kani::any();
        let alert: bool = kani::any();
        let ep: u64 = kani::any();
        let old_cnt: u64 = kani::any();
        kani::assume(ep < MAX_EPOCH);
        kani::assume(old_cnt < M1_GUARD_BIT);

        let new_base = compute_m1_base_cnt_for(active, alert);
        assert!(new_base <= M1_GUARD_BIT - 8);
        assert!(new_base < M1_GUARD_BIT);

        let warmup_base = new_base.max(M1_GUARD_BIT - 32);
        assert!(warmup_base <= M1_GUARD_BIT - 8);
        assert!(warmup_base < M1_GUARD_BIT);

        let w = encode_local_word(LocalMode::Mode1 { ep, cnt: old_cnt });
        let reset = (w & !M1_MASK) | new_base;
        assert_eq!(reset, encode_local_word(LocalMode::Mode1 { ep, cnt: new_base }));
        assert_eq!(decode_epoch(reset), ep);
    }
}

#[cfg(test)]
mod lean_sync_tests {
    use super::*;
    use crate::{AtomicSpectralArc, SpectralArc};
    use std::fmt::Write as _;

    const MAX_EPOCH: u64 = 1u64 << 39;

    struct Rng64(u64);
    impl Rng64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[inline(always)]
    const fn encode_global_word(ep: u64, ov: bool) -> u64 {
        encode_epoch(ep) | if ov { OVERFLOW_MODE_BIT } else { 0 }
    }

    #[inline(always)]
    const fn encode_local_tag(tag: u8, ep: u64, cnt: u64) -> u64 {
        match tag {
            0 => SENTINEL_UNINIT,
            1 => SENTINEL_QUIESCENT,
            2 => encode_epoch(ep) | cnt,
            3 => encode_epoch(ep) | STREAM_L1_BIT | cnt,
            _ => encode_epoch(ep) | OVERFLOW_MODE_BIT | OVERFLOW_LOCAL_BIT,
        }
    }

    struct TrackedSync(Arc<AtomicBool>);
    impl Drop for TrackedSync {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// Reads the live per-thread `HotTls`, `FastLocalCold`, `SpectralBank` (via real
    /// `field31::peel_table` decoding of cloned SIMD buckets!), and `MetaSlot` directly from RAM.
    #[allow(clippy::too_many_arguments)]
    fn capture_live_snap(
        out: &mut String,
        record_tag: &str,
        op: &str,
        tid: u32,
        tracked_addr: usize,
        held: i64,
        atomic_owns: bool,
        freed_flag: &AtomicBool,
        step_id: &mut usize,
    ) {
        let g_word = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
        let (cw, dw, last_tracked, l0_delta, sketch_even, sketch_odd, ov_even, ov_odd) =
            HOT_TLS.with(|c| {
                // SAFETY: Dedicated worker thread is sole owner of its `HOT_TLS` and `FastLocalCold`.
                let hot = unsafe { &*c.get() };
                let cw = hot.clone_word;
                let dw = hot.drop_word;
                let last_tracked = hot.last_ptr == tracked_addr;
                if hot.cold_ptr.is_null() {
                    return (cw, dw, last_tracked, 0i64, 0i64, 0i64, 0i64, 0i64);
                }
                // SAFETY: `cold_ptr` is initialized and owned by this thread.
                let cold = unsafe { &*hot.cold_ptr };
                let mut l0_d = 0i64;
                for e in &cold.l0 {
                    if e.id == tid {
                        l0_d += i64::from(e.delta);
                    }
                }
                // SAFETY: `slot_ptr` is kept alive by `cold.slot`; no concurrent settler runs
                // during `capture_live_snap`.
                let slot = unsafe { &*cold.slot_ptr };
                let mut sk = [0i64; 2];
                let mut ov = [0i64; 2];
                for bank_idx in 0..2 {
                    // SAFETY: Exclusive read during single-threaded capture between ops/settle.
                    let bank = unsafe { &*slot.banks[bank_idx].get() };
                    for &(k, d) in &bank.overflow_map.entries {
                        if k == tid {
                            ov[bank_idx] += i64::from(d);
                        }
                    }
                    if bank.sketch_dirty && !bank.buckets.is_null() {
                        // SAFETY: Exclusive read during single-threaded capture between ops/settle.
                        let mut copy = unsafe {
                            core::slice::from_raw_parts(bank.buckets, BUCKET_COUNT).to_vec()
                        };
                            let mut recovered = Vec::new();
                            let mut q = Vec::with_capacity(BUCKET_COUNT / 2);
                            let mut in_q = vec![false; BUCKET_COUNT];
                            match field31::peel_table_with_scratch(
                                &mut copy,
                                slab::is_id_alive,
                                &mut q,
                                &mut in_q,
                                &mut recovered,
                            ) {
                                Ok(_) => {}
                                Err(rem) => {
                                    assert!(
                                        rem <= 64,
                                        "live bank sketch exceeded peel+gauss threshold (rem={rem})"
                                    );
                                    let is_res: Vec<bool> =
                                        copy.iter().map(|b| !b.is_zero()).collect();
                                    let cands = slab::collect_live_ids_in_residual(
                                        &is_res,
                                        HALF_MASK,
                                        HALF_BUCKETS,
                                        128,
                                    )
                                    .expect("candidate scan for tiny residual");
                                    field31::solve_residual_gauss(&mut copy, &cands, &mut recovered)
                                        .expect("gauss solve of tiny residual");
                                }
                            }
                            for (id, d) in recovered {
                                if id == tid {
                                    sk[bank_idx] += d;
                                }
                            }
                    }
                }
                (cw, dw, last_tracked, l0_d, sk[0], sk[1], ov[0], ov[1])
            });

        let freed = freed_flag.load(Ordering::Acquire);
        let settled_rc = if freed {
            0i64
        } else {
            let mptr = slab::meta_slot_ptr(tid).expect("tracked meta slot must exist");
            // SAFETY: No concurrent settler runs during `capture_live_snap`.
            unsafe { *(*mptr).refcount.get() }
        };

        let _ = writeln!(
            out,
            "{record_tag}\t{op}\t{g_word}\t{cw}\t{dw}\t{}\t{l0_delta}\t{sketch_even}\t{sketch_odd}\t{ov_even}\t{ov_odd}\t{settled_rc}\t{held}\t{}\t{}\t{}",
            usize::from(last_tracked),
            usize::from(atomic_owns),
            usize::from(freed),
            *step_id
        );
        *step_id += 1;
    }

    #[test]
    fn export_rust_lean_sync_oracle_vectors() {
        let mut out = String::with_capacity(512 * 1024);

        // 1. Exact compile-time constants
        let consts: [(&str, u64); 18] = [
            ("Q31", u64::from(Q31)),
            ("INV2", u64::from(field31::INV2)),
            ("EPOCH_SHIFT", u64::from(EPOCH_SHIFT)),
            ("CNT_GUARD_BIT", CNT_GUARD_BIT),
            ("CNT_MASK", CNT_MASK),
            ("M1_SHIFT", u64::from(M1_SHIFT)),
            ("M1_GUARD_BIT", M1_GUARD_BIT),
            ("M1_MASK", M1_MASK),
            ("OVERFLOW_MODE_BIT", OVERFLOW_MODE_BIT),
            ("STREAM_L1_BIT", STREAM_L1_BIT),
            ("OVERFLOW_LOCAL_BIT", OVERFLOW_LOCAL_BIT),
            ("QUIESCENT_BIT", QUIESCENT_BIT),
            ("EPOCH_BITS_MASK", EPOCH_BITS_MASK),
            ("SENTINEL_UNINIT", SENTINEL_UNINIT),
            ("SENTINEL_QUIESCENT", SENTINEL_QUIESCENT),
            ("MAX_EPOCH", MAX_EPOCH),
            ("MAX_CNT", CNT_GUARD_BIT),
            ("MAX_M1_CNT", M1_GUARD_BIT),
        ];
        for (name, val) in consts {
            let _ = writeln!(out, "CONST\t{name}\t{val}");
        }

        let mut rng = Rng64(0x9E37_79B9_7F4A_7C15);

        // 2. Field31 differential vectors (exercising real SIMD Bucket31::merge_from too!)
        let f31_acc_edges = [0u32, 1, 2, 7, field31::INV2, Q31 - 2, Q31 - 1, Q31, Q31 + 1];
        let f31_v_edges = [0u32, 1, 2, 7, field31::INV2, Q31 - 2, Q31 - 1, Q31];
        for &acc in &f31_acc_edges {
            for &v in &f31_v_edges {
                let r = field31::add_lazy(acc, v);
                assert!(r <= Q31 + 1);
                let _ = writeln!(out, "F31_ADD\t{acc}\t{v}\t{r}");
            }
        }
        for _ in 0..500 {
            let acc = (rng.next() % (u64::from(Q31) + 2)) as u32;
            let v = (rng.next() % (u64::from(Q31) + 1)) as u32;
            let r = field31::add_lazy(acc, v);
            assert!(r <= Q31 + 1);
            let _ = writeln!(out, "F31_ADD\t{acc}\t{v}\t{r}");
        }

        for &a in &f31_acc_edges {
            for &b in &f31_acc_edges {
                let mut dst = Bucket31 { s: [a, 0, 0, 0] };
                let src = Bucket31 { s: [b, 0, 0, 0] };
                dst.merge_from(&src);
                assert!(dst.s[0] <= Q31 + 1);
                let _ = writeln!(out, "F31_MERGE\t{a}\t{b}\t{}", dst.s[0]);
            }
        }
        for _ in 0..500 {
            let a = (rng.next() % (u64::from(Q31) + 2)) as u32;
            let b = (rng.next() % (u64::from(Q31) + 2)) as u32;
            let mut dst = Bucket31 { s: [a, 0, 0, 0] };
            let src = Bucket31 { s: [b, 0, 0, 0] };
            dst.merge_from(&src);
            assert!(dst.s[0] <= Q31 + 1);
            let _ = writeln!(out, "F31_MERGE\t{a}\t{b}\t{}", dst.s[0]);
        }

        for &a in &f31_v_edges {
            for &b in &f31_v_edges {
                let r = field31::mul_lazy(a, b);
                assert!(r <= Q31);
                let _ = writeln!(out, "F31_MUL\t{a}\t{b}\t{r}");
            }
        }
        for _ in 0..500 {
            let a = (rng.next() % (u64::from(Q31) + 1)) as u32;
            let b = (rng.next() % (u64::from(Q31) + 1)) as u32;
            let r = field31::mul_lazy(a, b);
            assert!(r <= Q31);
            let _ = writeln!(out, "F31_MUL\t{a}\t{b}\t{r}");
        }

        let sqrt_edges = [0u32, 1, 2, 3, 4, 5, 9, 16, 25, Q31 - 2, Q31 - 1, Q31, Q31 + 1, u32::MAX];
        for &d in &sqrt_edges {
            match field31::sqrt_mod(d) {
                Some(r) => {
                    let _ = writeln!(out, "F31_SQRT\t{d}\t1\t{r}");
                }
                None => {
                    let _ = writeln!(out, "F31_SQRT\t{d}\t0\t0");
                }
            }
        }
        for _ in 0..200 {
            let d = rng.next() as u32;
            match field31::sqrt_mod(d) {
                Some(r) => {
                    let _ = writeln!(out, "F31_SQRT\t{d}\t1\t{r}");
                }
                None => {
                    let _ = writeln!(out, "F31_SQRT\t{d}\t0\t0");
                }
            }
        }

        // 3. HotTls bit-packing differential vectors
        let ep_edges = [
            0u64,
            1,
            2,
            127,
            255,
            (1u64 << 20) - 1,
            1u64 << 20,
            1u64 << 38,
            MAX_EPOCH - 2,
            MAX_EPOCH - 1,
        ];
        for &ep in &ep_edges {
            for ov in [false, true] {
                let g = encode_global_word(ep, ov);
                let dec = decode_epoch(g);
                assert_eq!(dec, ep);
                let _ = writeln!(out, "BIT_GLOBAL\t{ep}\t{}\t{g}\t{dec}", usize::from(ov));
            }
        }
        for _ in 0..100 {
            let ep = rng.next() & (MAX_EPOCH - 1);
            let ov = (rng.next() & 1) == 1;
            let g = encode_global_word(ep, ov);
            let dec = decode_epoch(g);
            assert_eq!(dec, ep);
            let _ = writeln!(out, "BIT_GLOBAL\t{ep}\t{}\t{g}\t{dec}", usize::from(ov));
        }

        let cnt0_edges = [0u64, 1, 2, 254, 255, 256, CNT_MASK - 1, CNT_MASK];
        let cnt1_edges = [0u64, 1, 2, 127, 224, 254, 255];
        for &(tag, ep, cnt) in &[
            (0u8, 0u64, 0u64),
            (1, 0, 0),
            (2, 0, 0),
            (2, 5, CNT_MASK - 1),
            (2, 5, CNT_MASK),
            (2, MAX_EPOCH - 1, CNT_MASK),
            (3, 0, 0),
            (3, 7, 254),
            (3, 7, 255),
            (3, MAX_EPOCH - 1, 255),
            (4, 0, 0),
            (4, MAX_EPOCH - 1, 0),
        ] {
            let w = encode_local_tag(tag, ep, cnt);
            let dec = decode_epoch(w);
            let _ = writeln!(out, "BIT_LOCAL\t{tag}\t{ep}\t{cnt}\t{w}\t{dec}");
        }
        for _ in 0..100 {
            let tag = (rng.next() % 5) as u8;
            let ep = if tag <= 1 { 0 } else { rng.next() & (MAX_EPOCH - 1) };
            let cnt = match tag {
                2 => rng.next() & CNT_MASK,
                3 => rng.next() & M1_MASK,
                _ => 0,
            };
            let w = encode_local_tag(tag, ep, cnt);
            let dec = decode_epoch(w);
            let _ = writeln!(out, "BIT_LOCAL\t{tag}\t{ep}\t{cnt}\t{w}\t{dec}");
        }

        // Exhaustive boundary matrix + PRNG for all 6 hot/cold bit-check predicates
        let emit_bit_check = |out: &mut String, tag: u8, ep: u64, cnt: u64, ep_g: u64, ov: bool, lp: u64, ptr: u64| {
            let w = encode_local_tag(tag, ep, cnt);
            let g = encode_global_word(ep_g, ov);
            let diff = w.wrapping_add(1) ^ g;
            let m0_fast = mode0_fast_diff_hit(diff, lp, ptr);
            let al_fast = atomic_load_mode0_diff_hit(diff);
            let m1_fast = mode1_fast_diff_hit(diff);
            let m1_slow = mode1_slow_hit(w, g);
            let m0_slow = mode0_slow_hit(w, g);
            let m2_slow = mode2_slow_hit(w, g);
            let _ = writeln!(
                out,
                "BIT_CHECK\t{tag}\t{ep}\t{cnt}\t{ep_g}\t{}\t{lp}\t{ptr}\t{}\t{}\t{}\t{}\t{}\t{}",
                usize::from(ov),
                usize::from(m0_fast),
                usize::from(al_fast),
                usize::from(m1_fast),
                usize::from(m1_slow),
                usize::from(m0_slow),
                usize::from(m2_slow),
            );
        };

        for &ep_g in &[0u64, 5, 6, MAX_EPOCH - 1] {
            for ov in [false, true] {
                for &(lp, ptr) in &[(0x1000u64, 0x1000u64), (0x1000, 0x2000), (0, 0x1000)] {
                    emit_bit_check(&mut out, 0, 0, 0, ep_g, ov, lp, ptr);
                    emit_bit_check(&mut out, 1, 0, 0, ep_g, ov, lp, ptr);
                    emit_bit_check(&mut out, 4, ep_g, 0, ep_g, ov, lp, ptr);
                    emit_bit_check(&mut out, 4, ep_g ^ 1, 0, ep_g, ov, lp, ptr);
                    for &cnt in &cnt0_edges {
                        emit_bit_check(&mut out, 2, ep_g, cnt, ep_g, ov, lp, ptr);
                        emit_bit_check(&mut out, 2, ep_g ^ 1, cnt, ep_g, ov, lp, ptr);
                    }
                    for &cnt in &cnt1_edges {
                        emit_bit_check(&mut out, 3, ep_g, cnt, ep_g, ov, lp, ptr);
                        emit_bit_check(&mut out, 3, ep_g ^ 1, cnt, ep_g, ov, lp, ptr);
                    }
                }
            }
        }
        for _ in 0..800 {
            let tag = (rng.next() % 5) as u8;
            let ep_g = rng.next() & (MAX_EPOCH - 1);
            let same_ep = (rng.next() & 1) == 1;
            let ep = if tag <= 1 {
                0
            } else if same_ep {
                ep_g
            } else {
                rng.next() & (MAX_EPOCH - 1)
            };
            let cnt = match tag {
                2 => rng.next() & CNT_MASK,
                3 => rng.next() & M1_MASK,
                _ => 0,
            };
            let ov = (rng.next() & 1) == 1;
            let ptr = rng.next();
            let lp = if (rng.next() & 1) == 1 { ptr } else { rng.next() };
            emit_bit_check(&mut out, tag, ep, cnt, ep_g, ov, lp, ptr);
        }

        // 4. Live internal `HotTls` concrete execution trace across ALL 3 modes + stride reset +
        //    Mode 2 Bit-63 overflow + quiescent + atomic load/swap + settle + quarantine!
        let freed_flag = Arc::new(AtomicBool::new(false));
        let dummy_flag = Arc::new(AtomicBool::new(false));
        let tracked = SpectralArc::new(TrackedSync(Arc::clone(&freed_flag)));
        let tid = tracked.id();
        let tracked_addr = tracked.ptr.as_ptr() as usize;
        let atomic = Arc::new(AtomicSpectralArc::new(tracked));
        let m1_distractors: Vec<SpectralArc<TrackedSync>> = (0..120)
            .map(|_| SpectralArc::new(TrackedSync(Arc::clone(&dummy_flag))))
            .collect();
        let m2_distractors: Vec<SpectralArc<u64>> =
            (0..4_000u64).map(SpectralArc::new).collect();
        quiescent();
        let st_pre = settle_full();
        assert_eq!(st_pre.residual_buckets, 0);

        let atomic_w = Arc::clone(&atomic);
        let freed_w = Arc::clone(&freed_flag);
        let trace_text = std::thread::spawn(move || {
            let mut tr = String::with_capacity(32 * 1024);
            let mut step_id = 0usize;
            let mut held_handles: Vec<SpectralArc<TrackedSync>> = Vec::new();
            let mut atomic_owns = true;
            let mut m1_clones: Vec<SpectralArc<TrackedSync>> = Vec::new();

            macro_rules! snap {
                ($tag:expr, $op:expr) => {
                    capture_live_snap(
                        &mut tr,
                        $tag,
                        $op,
                        tid,
                        tracked_addr,
                        held_handles.len() as i64,
                        atomic_owns,
                        &freed_w,
                        &mut step_id,
                    );
                };
            }

            // Initial untouched worker TLS: `SENTINEL_UNINIT`
            snap!("TRACE_INIT", "INIT");

            // 1. Cold init/sync into Mode 0 (`ep`, `cnt = 0`)
            sync_epoch_seqcst();
            snap!("TRACE_STEP", "SYNC_INIT");

            // 2. AtomicSpectralArc::load_owned() -> pins epoch, installs `last_ptr = tracked`
            held_handles.push(atomic_w.load_owned());
            snap!("TRACE_STEP", "ATOMIC_LOAD");

            // 3. Mode 0 inline 9-instruction fast-path clones & drop
            held_handles.push(held_handles[0].clone());
            snap!("TRACE_STEP", "MODE0_FAST_CLONE");
            held_handles.push(held_handles[0].clone());
            snap!("TRACE_STEP", "MODE0_FAST_CLONE");
            drop(held_handles.pop().unwrap());
            snap!("TRACE_STEP", "MODE0_FAST_DROP");

            // 4. Front-cache miss -> flushes `(tracked, +2)` into L0
            m1_clones.push(m1_distractors[0].clone());
            snap!("TRACE_STEP", "FLUSH_FRONT_TO_L0");

            // 5. Re-install tracked into front cache (`MODE0_INSTALL_CLONE`, `cnt = (1, 0)`)
            held_handles.push(held_handles[0].clone());
            snap!("TRACE_STEP", "MODE0_INSTALL_CLONE");

            // 6. Flush again into L0 (`l0Delta` accumulates `+2 + 1 = +3`)
            m1_clones.push(m1_distractors[1].clone());
            snap!("TRACE_STEP", "FLUSH_FRONT_TO_L0");

            // 7. Trigger Mode 0 -> Mode 1 promotion via distractor L0 evictions
            for d in &m1_distractors[2..] {
                m1_clones.push(d.clone());
                let promoted = HOT_TLS.with(|c| unsafe { (*c.get()).is_stream_mode() });
                if promoted {
                    break;
                }
            }
            assert!(HOT_TLS.with(|c| unsafe { (*c.get()).is_stream_mode() }));
            snap!("TRACE_STEP", "PROMOTE_MODE0_TO_MODE1");

            // 8. Mode 1 inline bit-8 fast-path clones & drop
            held_handles.push(held_handles[0].clone());
            snap!("TRACE_STEP", "MODE1_CLONE");
            held_handles.push(held_handles[0].clone());
            snap!("TRACE_STEP", "MODE1_CLONE");
            drop(held_handles.pop().unwrap());
            snap!("TRACE_STEP", "MODE1_DROP");

            // 9. Advance Mode 1 clone counter to `M1_MASK = 255`, then trigger real stride reset!
            while HOT_TLS.with(|c| unsafe { ((*c.get()).clone_word & M1_MASK) < M1_MASK }) {
                held_handles.push(held_handles[0].clone());
                snap!("TRACE_STEP", "MODE1_CLONE");
            }
            // Distractor clone hits `M1_MASK = 255` -> triggers `report_mode1_stride` (pure stutter on tracked!)
            m1_clones.push(m1_distractors[0].clone());
            snap!("TRACE_STEP", "MODE1_STRIDE_RESET");

            // 10. Trigger Mode 2 Bit-63 overflow guard via 4,000-object distractor drop burst!
            let mut m2_iter = m2_distractors.into_iter();
            let mut m2_remaining = Vec::new();
            for obj in &mut m2_iter {
                drop(obj);
                if HOT_TLS.with(|c| unsafe { (*c.get()).is_overflow_mode() }) {
                    break;
                }
            }
            m2_remaining.extend(m2_iter);
            assert!(
                HOT_TLS.with(|c| unsafe { (*c.get()).is_overflow_mode() }),
                "4,000-object burst must trigger Mode 2 overflow"
            );
            snap!("TRACE_STEP", "ENTER_MODE2");

            // 11. Mode 2 exact `OverflowMap` clone & drop
            held_handles.push(held_handles[0].clone());
            snap!("TRACE_STEP", "MODE2_CLONE");
            drop(held_handles.pop().unwrap());
            snap!("TRACE_STEP", "MODE2_DROP");

            // Prepare replacement handle before going quiescent so `ATOMIC_SWAP` is pure
            let replacement = m1_distractors[0].clone();

            // 12. Quiescent -> flushes & writes `SENTINEL_QUIESCENT`
            quiescent();
            snap!("TRACE_STEP", "QUIESCENT");

            // 13. Settle closed epoch -> folds Mode 1 sketch + Mode 2 overflow into `settled_rc`
            let st1 = settle_epoch();
            assert_eq!(st1.residual_buckets, 0);
            assert!(st1.overflow_triggered);
            snap!("TRACE_STEP", "SETTLE");

            // 14. AtomicSpectralArc::swap() -> transfers ownership from atomic into `held_handles`
            let swapped_out = atomic_w.swap(replacement);
            atomic_owns = false;
            held_handles.push(swapped_out);
            snap!("TRACE_STEP", "ATOMIC_SWAP");

            // 15. Drop every remaining handle of tracked object
            while let Some(h) = held_handles.pop() {
                drop(h);
                snap!("TRACE_STEP", "DROP_ANY");
            }

            // 16. Quiescent + 2 epoch settlements (1-epoch quarantine -> physical drop!)
            quiescent();
            snap!("TRACE_STEP", "QUIESCENT");

            let st2 = settle_epoch();
            assert_eq!(st2.residual_buckets, 0);
            assert!(!freed_w.load(Ordering::Acquire), "1-epoch quarantine must hold");
            snap!("TRACE_STEP", "SETTLE");

            let st3 = settle_epoch();
            assert_eq!(st3.residual_buckets, 0);
            assert!(freed_w.load(Ordering::Acquire), "quarantine elapsed -> must reclaim");
            snap!("TRACE_STEP", "SETTLE");

            let _ = writeln!(tr, "TRACE_END");

            // Clean up distractors so global live_objects returns to 0
            drop(m1_clones);
            drop(m1_distractors);
            drop(m2_remaining);
            drop(atomic_w);
            quiescent();
            tr
        })
        .join()
        .expect("sync oracle worker thread panicked");

        out.push_str(&trace_text);
        drop(atomic);
        quiescent();
        let st_clean = settle_full();
        assert_eq!(st_clean.residual_buckets, 0);

        if let Ok(path) = std::env::var("SPECTRAL_SYNC_OUT") {
            std::fs::write(&path, &out).expect("failed to write SPECTRAL_SYNC_OUT");
        }
    }
}
