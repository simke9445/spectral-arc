//! Lock-free double-buffered RC11 Dekker epoch engine with inline `const`-TLS hot paths:
//! - Mode 0: Inline 1-entry split-counter front cache (`last_clones` / `last_drops`, breaking
//!   store-to-load forwarding chains between `clone()` and `drop()`) backed by a 64-entry L0 filter
//! - Mode 1: Pure L1 16-byte single-register SIMD $\mathbb{F}_{2^{31}-1}$ sketch with precomputed
//!   `BoxMeta` (zero hashing, zero squaring/cubing, zero GPR→SIMD moves on the hot path)
//! - Mode 2: Bit-63 net-balance overflow guard into exact compact open-addressed delta maps

use crate::field31::{self, Bucket31, Q31};
use crate::slab::{
    self, ID_BATCH_SIZE, MetaSegment, MetaSlot, NEXT_ID_BLOCK, SEG_BITS, SEG_MASK, SEGMENTS,
};
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// L0 direct-mapped annihilation filter size: 64 entries * 8 bytes = 512 bytes (4 cache lines).
const L0_SIZE: usize = 64;
const L0_MASK: usize = L0_SIZE - 1;

/// Number of 16-byte buckets per thread bank (must be a power of 2 >= 4).
///
/// Production uses `B = 2048` (32 KB per bank, 3-core capacity ~= 3,430 net survivors/epoch).
#[cfg(not(miri))]
pub const BUCKET_COUNT: usize = 2048;

/// Number of 16-byte buckets per thread bank under Miri (`B = 64` for fast interpretation).
#[cfg(miri)]
pub const BUCKET_COUNT: usize = 64;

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

#[cfg(not(miri))]
const REPORT_STRIDE: i32 = 128;
#[cfg(not(miri))]
const NET_OVERFLOW_THRESHOLD: u64 = 1280;

#[cfg(miri)]
const REPORT_STRIDE: i32 = 8;
#[cfg(miri)]
const NET_OVERFLOW_THRESHOLD: u64 = 40;

const BIASED_NET_ZERO: u32 = REPORT_STRIDE as u32;
const BIASED_NET_OOB_MASK: u32 = !((REPORT_STRIDE as u32) * 2 - 1);

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

#[repr(align(128))]
struct PaddedAtomicI64(AtomicI64);

static GLOBAL_EPOCH_WORD: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
static GLOBAL_NET_BALANCE: PaddedAtomicI64 = PaddedAtomicI64(AtomicI64::new(0));

/// Precomputed per-object $\mathbb{F}_{2^{31}-1}$ Newton power sums and pre-shifted bipartite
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
    buckets: [Bucket31; BUCKET_COUNT],
    sketch_dirty: bool,
    overflow_map: FastDeltaMap31,
}

impl Default for SpectralBank {
    fn default() -> Self {
        Self {
            buckets: [Bucket31::default(); BUCKET_COUNT],
            sketch_dirty: false,
            overflow_map: FastDeltaMap31::default(),
        }
    }
}

impl SpectralBank {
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
            vst1q_u32(b1, vsraq_n_u32(vandq_u32(s1, q), s1, 31));
            vst1q_u32(b2, vsraq_n_u32(vandq_u32(s2, q), s2, 31));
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
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `h1, h2 < BUCKET_COUNT`, each bucket is 16-byte aligned.
        unsafe {
            use core::arch::aarch64::*;
            let q = vdupq_n_u32(Q31);
            let v = vld1q_u32(vals.as_ptr());

            let b1 = self.buckets.get_unchecked_mut(h1).s.as_mut_ptr();
            let s1 = vaddq_u32(vld1q_u32(b1), v);
            vst1q_u32(b1, vsraq_n_u32(vandq_u32(s1, q), s1, 31));

            let b2 = self.buckets.get_unchecked_mut(h2).s.as_mut_ptr();
            let s2 = vaddq_u32(vld1q_u32(b2), v);
            vst1q_u32(b2, vsraq_n_u32(vandq_u32(s2, q), s2, 31));
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: SSE2 is guaranteed on x86_64; `h1, h2 < BUCKET_COUNT`, 16-byte aligned.
        unsafe {
            use core::arch::x86_64::*;
            let q = _mm_set1_epi32(Q31 as i32);
            let v = _mm_loadu_si128(vals.as_ptr().cast::<__m128i>());

            let b1 = self.buckets.get_unchecked_mut(h1).s.as_mut_ptr().cast::<__m128i>();
            let s1 = _mm_add_epi32(_mm_load_si128(b1), v);
            _mm_store_si128(b1, _mm_add_epi32(_mm_and_si128(s1, q), _mm_srli_epi32(s1, 31)));

            let b2 = self.buckets.get_unchecked_mut(h2).s.as_mut_ptr().cast::<__m128i>();
            let s2 = _mm_add_epi32(_mm_load_si128(b2), v);
            _mm_store_si128(b2, _mm_add_epi32(_mm_and_si128(s2, q), _mm_srli_epi32(s2, 31)));
        }
        #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        // SAFETY: `h1, h2 < BUCKET_COUNT`.
        unsafe {
            self.buckets.get_unchecked_mut(h1).add_powers_scalar(vals);
            self.buckets.get_unchecked_mut(h2).add_powers_scalar(vals);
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
}

// SAFETY: `banks[closed_epoch & 1]` is accessed by the settler ONLY after establishing an RC11
// Dekker `fence(SeqCst)` + Release/Acquire Happens-Before edge ensuring the owning worker thread
// has switched to the opposite bank (or become quiescent/retired).
unsafe impl Sync for ThreadSlot {}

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
}

/// Global epoch-reclamation domain coordinating all threads using [`crate::SpectralArc`]
/// and [`crate::AtomicSpectralArc`].
pub struct Domain {
    slots: Mutex<Vec<Arc<ThreadSlot>>>,
    recycled_batches: Mutex<Vec<Vec<u32>>>,
    settler: Mutex<SettlerState>,
}

static GLOBAL_DOMAIN: OnceLock<Domain> = OnceLock::new();

/// Returns a reference to the global [`Domain`].
pub fn domain() -> &'static Domain {
    GLOBAL_DOMAIN.get_or_init(|| Domain {
        slots: Mutex::new(Vec::new()),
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
        }),
    })
}

/// Inline 48-byte `const`-TLS hot header (NO `Drop`, NO null check, NO `Box` indirection!).
///
/// Fits in a single 64-byte cache line. `clone_word` (offset 0), `drop_word` (offset 16), and
/// `last_ptr` (offset 32) are deliberately non-adjacent so ARM64 emits exact-width 8-byte `ldr`/`str`
/// pairs (4-cycle fast store-to-load forwarding) instead of 16-byte `ldp` overlapping an 8-byte `str`
/// (which triggers a ~4-cycle partial-forwarding stall on Apple Silicon).
#[repr(C, align(64))]
struct HotTls {
    clone_word: u64,
    last_id: u32,
    biased_net: u32,
    drop_word: u64,
    active_buckets_ptr: *mut Bucket31,
    last_ptr: usize,
    cold_ptr: *mut FastLocalCold,
}

impl HotTls {
    const UNINIT: Self = Self {
        clone_word: SENTINEL_UNINIT,
        last_id: 0,
        biased_net: BIASED_NET_ZERO,
        drop_word: SENTINEL_UNINIT,
        active_buckets_ptr: core::ptr::null_mut(),
        last_ptr: 0,
        cold_ptr: core::ptr::null_mut(),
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

/// Cold per-thread state (64-entry L0 table, slab ID allocator, `ThreadSlot` handle).
#[repr(C, align(128))]
struct FastLocalCold {
    active_bank_ptr: *mut SpectralBank,
    slot_ptr: *const ThreadSlot,
    miss_streak: u16,
    id_cursor: u32,
    id_limit: u32,
    cached_seg_ptr: *const MetaSegment,
    l0: [L0Entry; L0_SIZE],
    recycled_ids: Vec<u32>,
    slot: Arc<ThreadSlot>,
}

impl FastLocalCold {
    fn new_boxed() -> (Box<Self>, u64, *mut Bucket31) {
        let dom = domain();
        let mut guard = dom.slots.lock().unwrap();
        let cur_word = GLOBAL_EPOCH_WORD.0.load(Ordering::SeqCst);
        let cur_epoch = decode_epoch(cur_word);
        let local_word = if (cur_word & OVERFLOW_MODE_BIT) != 0 {
            cur_word | OVERFLOW_LOCAL_BIT
        } else {
            cur_word
        };
        let slot = Arc::new(ThreadSlot {
            banks: [
                UnsafeCell::new(SpectralBank::default()),
                UnsafeCell::new(SpectralBank::default()),
            ],
            ack_epoch: AtomicU64::new(cur_epoch),
            active: AtomicBool::new(true),
            retired: AtomicBool::new(false),
        });
        let slot_ptr = Arc::as_ptr(&slot);
        let bank_ptr = slot.banks[(cur_epoch & 1) as usize].get();
        // SAFETY: `buckets` is the first field (`#[repr(C)]`) of `SpectralBank`; taking
        // `addr_of_mut!((*bank_ptr).buckets)` preserves full array provenance under Tree Borrows.
        let buckets_ptr = unsafe { core::ptr::addr_of_mut!((*bank_ptr).buckets).cast::<Bucket31>() };
        guard.push(Arc::clone(&slot));
        drop(guard);
        let cold = Box::new(Self {
            active_bank_ptr: bank_ptr,
            slot_ptr,
            miss_streak: 0,
            id_cursor: 0,
            id_limit: 0,
            cached_seg_ptr: core::ptr::null(),
            l0: [L0Entry::default(); L0_SIZE],
            recycled_ids: Vec::new(),
            slot,
        });
        (cold, local_word, buckets_ptr)
    }

    #[inline(always)]
    const fn l0_index(id: u32) -> usize {
        ((id ^ (id >> 6)) as usize) & L0_MASK
    }

    #[inline(always)]
    fn alloc_id_and_slot(&mut self) -> (u32, *const MetaSlot) {
        if self.id_cursor < self.id_limit {
            let id = self.id_cursor;
            self.id_cursor = id + 1;
            let off = (id as usize) & SEG_MASK;
            // SAFETY: `cached_seg_ptr` was allocated for this ID block; `off < SEG_SIZE`.
            let slot = unsafe { (*self.cached_seg_ptr).slots.as_ptr().add(off) };
            return (id, slot);
        }
        if let Some(id) = self.recycled_ids.pop() {
            let seg = SEGMENTS[(id as usize) >> SEG_BITS].load(Ordering::Acquire);
            // SAFETY: Recycled IDs belong to previously allocated segments; `(id & SEG_MASK) < SEG_SIZE`.
            let slot = unsafe { (*seg).slots.as_ptr().add((id as usize) & SEG_MASK) };
            return (id, slot);
        }
        self.refill_ids_cold()
    }

    #[cold]
    #[inline(never)]
    fn refill_ids_cold(&mut self) -> (u32, *const MetaSlot) {
        if let Some(batch) = domain().recycled_batches.lock().unwrap().pop() {
            self.recycled_ids = batch;
            if let Some(id) = self.recycled_ids.pop() {
                let seg = SEGMENTS[(id as usize) >> SEG_BITS].load(Ordering::Acquire);
                // SAFETY: Recycled IDs belong to live segments.
                let slot = unsafe { (*seg).slots.as_ptr().add((id as usize) & SEG_MASK) };
                return (id, slot);
            }
        }
        let block_start = NEXT_ID_BLOCK.0.fetch_add(ID_BATCH_SIZE, Ordering::Relaxed);
        let start = if block_start == 0 { 1 } else { block_start };
        let end = block_start + ID_BATCH_SIZE;
        assert!(end < Q31, "exhausted 2^31 - 1 live SpectralArc IDs");
        let seg = slab::get_or_alloc_segment((start as usize) >> SEG_BITS);
        self.cached_seg_ptr = seg;
        self.id_cursor = start + 1;
        self.id_limit = end;
        // SAFETY: `seg` was just returned non-null by `get_or_alloc_segment`.
        let slot = unsafe { (*seg).slots.as_ptr().add((start as usize) & SEG_MASK) };
        (start, slot)
    }

    fn flush_l0_to_sketch(&mut self) -> i32 {
        // SAFETY: `active_bank_ptr` is exclusively owned by this thread until ack/quiescent.
        let bank = unsafe { &mut *self.active_bank_ptr };
        let mut net = 0i32;
        for e in &mut self.l0 {
            if e.delta != 0 {
                bank.insert_delta_sketch(e.id, e.delta);
                net = net.saturating_add(e.delta);
                e.delta = 0;
                e.id = 0;
            }
        }
        net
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
            let next_net = hot.biased_net.wrapping_add_signed(ev_delta);
            hot.biased_net = next_net;
            if (next_net & BIASED_NET_OOB_MASK) != 0 {
                report_net_balance_with_cold(hot, self);
                if (hot.clone_word & (STREAM_L1_BIT | OVERFLOW_LOCAL_BIT)) != 0 {
                    return;
                }
            }
            if self.miss_streak >= 32 {
                let flushed_net = self.flush_l0_to_sketch();
                let next_net = hot.biased_net.wrapping_add_signed(flushed_net);
                hot.biased_net = next_net;
                // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                unsafe {
                    (*self.active_bank_ptr).sketch_dirty = true;
                }
                let base_word = (hot.clone_word & !CNT_MASK) | STREAM_L1_BIT;
                hot.set_epoch_words(base_word);
                if (next_net & BIASED_NET_OOB_MASK) != 0 {
                    report_net_balance_with_cold(hot, self);
                }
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
            let _ = HOT_TLS.try_with(|c| {
                // SAFETY: Current thread is sole owner of its `HOT_TLS`.
                let hot = unsafe { &mut *c.get() };
                if !hot.is_quiescent() && !hot.is_stream_mode() {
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
                } else {
                    hot.last_ptr = 0;
                    hot.last_id = 0;
                }
                hot.set_epoch_words(SENTINEL_UNINIT);
                hot.active_buckets_ptr = core::ptr::null_mut();
                hot.cold_ptr = core::ptr::null_mut();
            });
            let mut leftover = core::mem::take(&mut cold.recycled_ids);
            if cold.id_cursor < cold.id_limit {
                leftover.extend(cold.id_cursor..cold.id_limit);
            }
            if !leftover.is_empty() {
                domain().recycled_batches.lock().unwrap().push(leftover);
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
    hot.biased_net = BIASED_NET_ZERO;
    TLS_GUARD.with(|g| g.0.set(raw));
    raw
}

#[inline(always)]
pub(crate) fn alloc_id_and_slot() -> (u32, *const MetaSlot) {
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        let cold_ptr = if !hot.cold_ptr.is_null() {
            hot.cold_ptr
        } else {
            init_cold(hot)
        };
        // SAFETY: `cold_ptr` is initialized and exclusively owned by this thread.
        unsafe { (*cold_ptr).alloc_id_and_slot() }
    })
}

#[cold]
#[inline(never)]
fn report_net_balance_with_cold(hot: &mut HotTls, cold: &mut FastLocalCold) {
    let d = i64::from(hot.biased_net.wrapping_sub(BIASED_NET_ZERO) as i32);
    hot.biased_net = BIASED_NET_ZERO;
    let prev = GLOBAL_NET_BALANCE.0.fetch_add(d, Ordering::Relaxed);
    if (prev + d).unsigned_abs() >= NET_OVERFLOW_THRESHOLD {
        let cur = GLOBAL_EPOCH_WORD
            .0
            .fetch_or(OVERFLOW_MODE_BIT, Ordering::Release);
        let cur_epoch = decode_epoch(cur);
        let my_epoch = decode_epoch(hot.clone_word);
        if cur_epoch == my_epoch {
            let (last_id, last_d) = hot.take_last_delta();
            if last_id != 0 && last_d != 0 {
                // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
                unsafe { (*cold.active_bank_ptr).overflow_map.add(last_id, last_d) };
            }
            cold.flush_l0_to_overflow();
            hot.set_epoch_words(cur | OVERFLOW_MODE_BIT | OVERFLOW_LOCAL_BIT);
        }
    }
}

#[cold]
#[inline(never)]
fn report_net_balance(hot: &mut HotTls) {
    // SAFETY: Called only when no `&mut FastLocalCold` reference is currently live on the stack.
    let cold = unsafe { &mut *hot.cold_ptr };
    report_net_balance_with_cold(hot, cold);
}

#[cold]
#[inline(never)]
fn report_net_balance_and_ret<B>(hot: &mut HotTls, raw: *mut B) -> *mut B {
    report_net_balance(hot);
    raw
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
    unsafe {
        (*cold.slot_ptr).active.store(true, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        let g2 = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
        let ep2 = decode_epoch(g2);
        let bank_ptr = (*cold.slot_ptr).banks[(ep2 & 1) as usize].get();
        cold.active_bank_ptr = bank_ptr;
        cold.miss_streak = 0;
        hot.active_buckets_ptr = core::ptr::addr_of_mut!((*bank_ptr).buckets).cast::<Bucket31>();
        hot.biased_net = BIASED_NET_ZERO;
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
        let net = if IS_CLONE {
            hot.biased_net.wrapping_add(1)
        } else {
            hot.biased_net.wrapping_sub(1)
        };
        hot.biased_net = net;
        if (net & BIASED_NET_OOB_MASK) != 0 {
            report_net_balance_with_cold(hot, cold);
        }
    }
}

/// Frameless leaf Mode 1 streaming fast path (zero stack frame, parallel disjoint SIMD bucket loads,
/// 1-instruction bitmask net-balance check, tail-calls `report_net_balance` and `record_slow_cold`).
///
/// Marked `#[cold]` so the Mode 0 inline hot path (`record_unit_fast`) falls straight through with
/// zero unconditional branches; in Mode 1 the branch predictor predicts `b.ne` 100% taken.
#[cold]
#[inline(never)]
fn record_slow<const IS_CLONE: bool>(hot: &mut HotTls, g: u64, meta_ptr: *const BoxMeta) {
    if (g | STREAM_L1_BIT) == hot.clone_word {
        // SAFETY: `meta_ptr` is a live `BoxMeta`; `active_buckets_ptr` is exclusively owned.
        unsafe { SpectralBank::add_precomputed::<IS_CLONE>(hot.active_buckets_ptr, &*meta_ptr) };
        let net = if IS_CLONE {
            hot.biased_net.wrapping_add(1)
        } else {
            hot.biased_net.wrapping_sub(1)
        };
        hot.biased_net = net;
        if (net & BIASED_NET_OOB_MASK) != 0 {
            report_net_balance(hot);
        }
        return;
    }
    record_slow_cold::<IS_CLONE>(hot, g, meta_ptr);
}

#[cold]
#[inline(never)]
fn record_slow_cold<const IS_CLONE: bool>(hot: &mut HotTls, g: u64, meta_ptr: *const BoxMeta) {
    // Mode 0 front-cache miss or 20-bit counter saturation (same epoch, Mode 0)
    if (hot.clone_word & !CNT_MASK) == g {
        handle_last_miss::<IS_CLONE>(hot, meta_ptr);
        return;
    }
    // Mode 2 overflow fast path (no epoch change)
    if (g | OVERFLOW_LOCAL_BIT) == hot.clone_word {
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
    let w = hot.clone_word;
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
        let net = if IS_CLONE {
            hot.biased_net.wrapping_add(1)
        } else {
            hot.biased_net.wrapping_sub(1)
        };
        hot.biased_net = net;
        if (net & BIASED_NET_OOB_MASK) != 0 {
            report_net_balance(hot);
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

/// Inline 9-instruction, single-`cbnz`, zero-dereference hot path for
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
            // Integer bitwise combine compiles on ARM64 to exact-width 8-byte `ldr`/`str`
            // (avoiding Apple Silicon's `str -> ldp` partial-forwarding stall) plus a single
            // `eor + orr x, x, y, lsr #20 + cbnz` branch.
            if (((next_cw ^ g) >> (EPOCH_SHIFT - 1)) | (lp ^ raw_ptr)) == 0 {
                hot.clone_word = next_cw;
            } else {
                record_slow::<true>(hot, g, meta_ptr);
            }
        } else {
            let lp = hot.last_ptr as u64;
            let dw = hot.drop_word;
            let next_dw = dw.wrapping_add(1);
            if (((next_dw ^ g) >> (EPOCH_SHIFT - 1)) | (lp ^ raw_ptr)) == 0 {
                hot.drop_word = next_dw;
            } else {
                record_slow::<false>(hot, g, meta_ptr);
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
        if (next_cw ^ g) < CNT_GUARD_BIT {
            // Fast path: already active & synced to epoch `g` in Mode 0, counter won't overflow!
            let raw = ptr.load(Ordering::SeqCst);
            if raw.addr() == lp {
                hot.clone_word = next_cw;
            } else {
                handle_last_miss::<true>(hot, raw.cast::<BoxMeta>());
            }
            raw
        } else {
            // SAFETY: Forwarded from caller precondition.
            unsafe { atomic_load_owned_slow(hot, g, ptr) }
        }
    })
}

/// Mode 1 leaf path for `AtomicSpectralArc::load_owned()`.
#[cold]
#[inline(never)]
unsafe fn atomic_load_owned_slow<B>(hot: &mut HotTls, g: u64, ptr: &AtomicPtr<B>) -> *mut B {
    if (g | STREAM_L1_BIT) == hot.clone_word {
        // Already active & synced to epoch `g` in Mode 1! Pin holds BEFORE `ptr.load(SeqCst)`.
        let raw = ptr.load(Ordering::SeqCst);
        // SAFETY: `raw` is a live `ArcBox` with `BoxMeta` at offset 0; active bank is exclusively owned.
        unsafe {
            SpectralBank::add_precomputed::<true>(hot.active_buckets_ptr, &*raw.cast::<BoxMeta>());
        }
        let net = hot.biased_net.wrapping_add(1);
        hot.biased_net = net;
        if (net & BIASED_NET_OOB_MASK) != 0 {
            return report_net_balance_and_ret(hot, raw);
        }
        return raw;
    }
    // SAFETY: Forwarded from caller precondition.
    unsafe { atomic_load_owned_cold(hot, g, ptr) }
}

#[cold]
#[inline(never)]
unsafe fn atomic_load_owned_cold<B>(hot: &mut HotTls, g: u64, ptr: &AtomicPtr<B>) -> *mut B {
    if (hot.clone_word & !CNT_MASK) == g {
        // Mode 0 same epoch, 20-bit counter just saturated — already pinned BEFORE `ptr.load(SeqCst)`.
        let raw = ptr.load(Ordering::SeqCst);
        handle_last_miss::<true>(hot, raw.cast::<BoxMeta>());
        return raw;
    }
    if (g | OVERFLOW_LOCAL_BIT) != hot.clone_word {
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
        if !hot.is_quiescent() && !hot.is_stream_mode() {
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
        } else {
            hot.last_ptr = 0;
            hot.last_id = 0;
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
    /// Number of surviving `(id, delta)` pairs decoded algebraically from the $\mathbb{F}_{2^{31}-1}$ sketch.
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
/// decodes the closed epoch via $\mathbb{F}_{2^{31}-1}$ Degree-2 Berlekamp–Massey peeling,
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
        GLOBAL_EPOCH_WORD
            .0
            .store(encode_epoch(next_epoch), Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);

        let slots: Vec<Arc<ThreadSlot>> = self.slots.lock().unwrap().clone();
        for slot in &slots {
            while slot.active.load(Ordering::Acquire)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                std::hint::spin_loop();
            }
        }

        let t_work = Instant::now();

        let mut total = [Bucket31::default(); BUCKET_COUNT];
        let mut spills: Vec<(u32, i64)> = Vec::new();
        let mut any_sketch_dirty = false;
        let mut epoch_bytes = 0usize;

        for slot in &slots {
            // SAFETY: Every active thread has acked `next_epoch` (Release -> Acquire) or is
            // quiescent/retired (Release -> Acquire), so no thread accesses `banks[bank_idx]`.
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            epoch_bytes +=
                core::mem::size_of::<[Bucket31; BUCKET_COUNT]>() + bank.overflow_map.bytes_allocated();
            if bank.sketch_dirty {
                any_sketch_dirty = true;
                for (dst, src) in total.iter_mut().zip(bank.buckets.iter_mut()) {
                    if !src.is_zero() {
                        dst.merge_from(src);
                        src.s = [0; 4];
                    }
                }
                bank.sketch_dirty = false;
            }
            if !bank.overflow_map.is_empty() {
                bank.overflow_map.drain_into(&mut spills);
            }
        }
        if epoch_bytes > st.peak_epoch_bytes {
            st.peak_epoch_bytes = epoch_bytes;
        }
        if overflow_triggered {
            st.overflow_epochs += 1;
        }

        {
            let mut locked = self.slots.lock().unwrap();
            locked.retain(|slot| {
                if !slot.retired.load(Ordering::Acquire) {
                    return true;
                }
                // SAFETY: Retired thread has exited and published `retired = true (Release)`.
                let b0 = unsafe { &*slot.banks[0].get() };
                let b1 = unsafe { &*slot.banks[1].get() };
                b0.sketch_dirty
                    || b1.sketch_dirty
                    || !b0.overflow_map.is_empty()
                    || !b1.overflow_map.is_empty()
            });
        }

        let mut decoded_count = 0usize;
        let mut residual_buckets = 0usize;
        let mut deltas: Vec<(u32, i64)> = Vec::new();

        if any_sketch_dirty {
            match field31::peel_table(&mut total, slab::is_id_alive) {
                Ok(survivors) => {
                    decoded_count = survivors.len();
                    st.total_decoded_survivors += decoded_count as u64;
                    deltas.extend(survivors);
                }
                Err(rem) => {
                    residual_buckets = rem;
                    st.overflow_failures += 1;
                }
            }
        }

        let spill_entries = spills.len();
        if spill_entries > 0 {
            st.total_spill_entries += spill_entries as u64;
            deltas.extend(spills);
        }

        for (id, delta) in deltas {
            if let Some(mptr) = slab::meta_slot_ptr(id) {
                // SAFETY: `mptr` points to a valid `MetaSlot` in an allocated segment.
                let m = unsafe { &*mptr };
                if m.alive.load(Ordering::Acquire) {
                    // SAFETY: Only the settler mutates `refcount` and `zero_since_epoch` once alive.
                    let rc = unsafe {
                        let r = m.refcount.get();
                        *r += delta;
                        *r
                    };
                    if rc > 0 {
                        // SAFETY: Settler holds exclusive access to `zero_since_epoch`.
                        unsafe { *m.zero_since_epoch.get() = u64::MAX };
                    } else if rc == 0 {
                        // SAFETY: Settler holds exclusive access to `zero_since_epoch`.
                        let z = unsafe { *m.zero_since_epoch.get() };
                        if z == u64::MAX {
                            unsafe { *m.zero_since_epoch.get() = closed_epoch };
                            st.quarantine.push((id, closed_epoch));
                        }
                    }
                }
            }
        }

        let mut reclaimed = 0usize;
        let mut still_waiting: Vec<(u32, u64)> = Vec::new();
        let quarantine = core::mem::take(&mut st.quarantine);
        for (id, z_ep) in quarantine {
            if closed_epoch > z_ep {
                if let Some(mptr) = slab::meta_slot_ptr(id) {
                    // SAFETY: `mptr` points to a valid `MetaSlot`.
                    let m = unsafe { &*mptr };
                    // SAFETY: Exclusive settler access while `alive == true`.
                    let rc = unsafe { *m.refcount.get() };
                    let z = unsafe { *m.zero_since_epoch.get() };
                    if m.alive.load(Ordering::Acquire) && rc == 0 && z == z_ep {
                        // SAFETY: 1-epoch quarantine guarantees no thread holds a live handle.
                        let raw_ptr = unsafe { *m.raw_ptr.get() };
                        let drop_fn = unsafe { *m.drop_fn.get() };
                        m.alive.store(false, Ordering::Release);
                        // SAFETY: `raw_ptr` came from `Box::into_raw` of the exact matching `ArcBox<T>`.
                        unsafe { drop_fn(raw_ptr) };
                        reclaimed += 1;
                        st.pending_recycle.push(id);
                        if st.pending_recycle.len() >= ID_BATCH_SIZE as usize {
                            let batch = core::mem::replace(
                                &mut st.pending_recycle,
                                Vec::with_capacity(ID_BATCH_SIZE as usize),
                            );
                            self.recycled_batches.lock().unwrap().push(batch);
                        }
                    }
                }
            } else {
                still_waiting.push((id, z_ep));
            }
        }
        st.quarantine = still_waiting;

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
#[doc(hidden)]
pub unsafe fn reset_for_miri_teardown() {
    quiescent();
    let _ = settle_full();
    HOT_TLS.with(|c| {
        // SAFETY: Current thread is sole owner of its `HOT_TLS`.
        let hot = unsafe { &mut *c.get() };
        if !hot.cold_ptr.is_null() {
            // SAFETY: Current thread is sole owner of its `FastLocalCold`.
            let cold = unsafe { &mut *hot.cold_ptr };
            cold.id_cursor = 0;
            cold.id_limit = 0;
            cold.cached_seg_ptr = core::ptr::null();
            cold.recycled_ids.clear();
        }
    });
    domain().recycled_batches.lock().unwrap().clear();
    {
        let mut st = domain().settler.lock().unwrap();
        st.pending_recycle.clear();
        st.quarantine.clear();
        st.settle_samples_us.clear();
    }
    // SAFETY: Caller guarantees no other threads hold cached segment pointers.
    unsafe { slab::reset_slab_for_miri_teardown() };
}
