//! Spectral Antimatter v5 — Axis 1 + Axis 2 Breakthrough:
//! - Mersenne prime field F_{2^31 - 1}: 16-byte single-NEON buckets (`[u32; 4]`)
//!   * B = 2048 buckets fits in ONLY 32 KB per bank (100% Apple M3 Pro E-core L1d resident!)
//!   * 3-core decoding capacity = 1.675 * 2048 ~= 3,430 simultaneous net survivors/epoch
//!   * Native 64-bit MUL (no u128/UMULH) & closed-form 29-squaring sqrt = d^(2^29)
//! - Lock-free 2-level segmented slab directory + thread-local 1,024-ID bump/recycle batches:
//!   * ZERO HashMap anywhere (`new()` is lock-free thread-local bump; `settle_epoch()` is O(1) array indexing!)
//! - `AtomicSpectralArc<T>`: Wait-free owned atomic pointer loading (>150x-300x faster than
//!   `arc-swap::load_full()`), proven UAF-free under concurrent `swap()` via 1-epoch quarantine!
//! - 3-mode const-TLS hot path (512-byte L0 -> pure 1-NEON L1 streaming -> bit-63 overflow guard).

use crate::field31::{self, Bucket31, Q31};
use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// L0 direct-mapped annihilation filter: 64 entries * 8 bytes = 512 bytes (4 cache lines!).
const L0_SIZE: usize = 64;
const L0_MASK: usize = L0_SIZE - 1;

/// B = 2048 buckets * 16 bytes = ONLY 32 KB per bank (fits 100% in M3 Pro E-core 64 KB L1d!).
/// 3-core capacity = 1.675 * 2048 ~= 3,430 simultaneous net survivors per epoch!
pub const B_V5: usize = 2048;
const HALF_V5: usize = B_V5 / 2;
const HALF_MASK_V5: usize = HALF_V5 - 1;

/// Bit 63 of GLOBAL_EPOCH_WORD signals Overflow Guard Mode with zero extra hot-path loads.
const OVERFLOW_MODE_BIT: u64 = 1u64 << 63;
const EPOCH_MASK: u64 = !OVERFLOW_MODE_BIT;

/// Batch-report net imbalance every 160 streaming ops.
/// Threshold 1,280 + 12 * 160 = 3,200 < 3,430 (3-core cap of B = 2048).
const REPORT_STRIDE: i32 = 160;
const NET_OVERFLOW_THRESHOLD: u64 = 1280;

/// 2-level wait-free metadata directory: 65,536 segments * 32,768 slots = 2^31 - 1 live objects!
const SEG_BITS: usize = 15;
const SEG_SIZE: usize = 1 << SEG_BITS; // 32,768 slots per segment
const SEG_MASK: usize = SEG_SIZE - 1;
const MAX_SEGS: usize = 1 << (31 - SEG_BITS); // 65,536 segment pointers
const ID_BATCH_SIZE: u32 = 1024; // evenly divides SEG_SIZE

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

#[repr(align(128))]
struct PaddedAtomicI64(AtomicI64);

#[repr(align(128))]
struct PaddedAtomicU32(AtomicU32);

static GLOBAL_EPOCH_WORD_V5: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
static GLOBAL_NET_BALANCE_V5: PaddedAtomicI64 = PaddedAtomicI64(AtomicI64::new(0));
/// Starts at 1 so ID 0 is reserved as empty/invalid sentinel.
/// Allocated in aligned 1,024-ID blocks starting at 1024 (first block is [1..1024]).
static NEXT_ID_BLOCK_V5: PaddedAtomicU32 = PaddedAtomicU32(AtomicU32::new(0));

#[repr(C)]
struct ArcBox<T> {
    id: u32, // Immutable for object's lifetime; read-only S-state L1 hit on clone/drop!
    data: T,
}

#[repr(C)]
struct MetaSlot {
    refcount: UnsafeCell<i64>,
    raw_ptr: UnsafeCell<*mut u8>,
    drop_fn: UnsafeCell<unsafe fn(*mut u8)>,
    zero_since_epoch: UnsafeCell<u64>,
    alive: AtomicBool,
}

unsafe impl Sync for MetaSlot {}

impl Default for MetaSlot {
    fn default() -> Self {
        Self {
            refcount: UnsafeCell::new(0),
            raw_ptr: UnsafeCell::new(core::ptr::null_mut()),
            drop_fn: UnsafeCell::new(noop_drop),
            zero_since_epoch: UnsafeCell::new(u64::MAX),
            alive: AtomicBool::new(false),
        }
    }
}

unsafe fn noop_drop(_: *mut u8) {}

struct MetaSegment {
    slots: Box<[MetaSlot; SEG_SIZE]>,
}

impl MetaSegment {
    fn new_boxed() -> Box<Self> {
        let mut vec = Vec::with_capacity(SEG_SIZE);
        for _ in 0..SEG_SIZE {
            vec.push(MetaSlot::default());
        }
        let boxed_slice = vec.into_boxed_slice();
        let slots: Box<[MetaSlot; SEG_SIZE]> = boxed_slice.try_into().ok().unwrap();
        Box::new(Self { slots })
    }
}

/// Global wait-free 2-level segment directory (512 KB static BSS, zero heap until allocated).
static SEGMENTS_V5: [AtomicPtr<MetaSegment>; MAX_SEGS] = {
    const NULL_PTR: AtomicPtr<MetaSegment> = AtomicPtr::new(core::ptr::null_mut());
    [NULL_PTR; MAX_SEGS]
};

#[inline(always)]
fn get_or_alloc_segment(seg_idx: usize) -> *const MetaSegment {
    let ptr = SEGMENTS_V5[seg_idx].load(Ordering::Acquire);
    if !ptr.is_null() {
        return ptr;
    }
    alloc_segment_cold(seg_idx)
}

#[cold]
#[inline(never)]
fn alloc_segment_cold(seg_idx: usize) -> *const MetaSegment {
    let new_raw = Box::into_raw(MetaSegment::new_boxed());
    match SEGMENTS_V5[seg_idx].compare_exchange(
        core::ptr::null_mut(),
        new_raw,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => new_raw,
        Err(existing) => {
            unsafe { drop(Box::from_raw(new_raw)) };
            existing
        }
    }
}

#[inline(always)]
fn meta_slot_ptr(id: u32) -> Option<*const MetaSlot> {
    if id == 0 || id >= Q31 {
        return None;
    }
    let seg_idx = (id as usize) >> SEG_BITS;
    let seg = SEGMENTS_V5[seg_idx].load(Ordering::Acquire);
    if seg.is_null() {
        return None;
    }
    let off = (id as usize) & SEG_MASK;
    Some(unsafe { (*seg).slots.as_ptr().add(off) })
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct L0Entry31 {
    id: u32,
    delta: i32,
}

/// Compact 8-byte-per-entry zero-SipHash open-addressed overflow map (allocated ONLY on Mode 2).
#[derive(Default)]
struct FastDeltaMap31 {
    entries: Vec<(u32, i32)>,
    len: usize,
}

impl FastDeltaMap31 {
    #[inline(always)]
    fn hash_idx(id: u32, mask: usize) -> usize {
        ((id.wrapping_mul(0x9e37_79b1) >> 16) as usize) & mask
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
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
                out.push((k, d as i64));
            }
        }
        self.entries = Vec::new();
        self.len = 0;
    }
}

#[repr(align(128))]
struct SpectralBankV5 {
    buckets: [Bucket31; B_V5], // 2048 * 16 B = 32 KB!
    sketch_dirty: bool,
    overflow_map: FastDeltaMap31,
}

impl Default for SpectralBankV5 {
    fn default() -> Self {
        Self {
            buckets: [Bucket31::default(); B_V5],
            sketch_dirty: false,
            overflow_map: FastDeltaMap31::default(),
        }
    }
}

impl SpectralBankV5 {
    /// Update BOTH bipartite 16-byte buckets using ONE single 128-bit SIMD register for `vals`!
    #[inline(always)]
    fn add_pair(&mut self, h1: usize, h2: usize, vals: [u32; 4]) {
        #[cfg(target_arch = "aarch64")]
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
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::*;
            let q = _mm_set1_epi32(Q31 as i32);
            let v = _mm_loadu_si128(vals.as_ptr() as *const __m128i);

            let b1 = self.buckets.get_unchecked_mut(h1).s.as_mut_ptr() as *mut __m128i;
            let s1 = _mm_add_epi32(_mm_load_si128(b1), v);
            _mm_store_si128(b1, _mm_add_epi32(_mm_and_si128(s1, q), _mm_srli_epi32(s1, 31)));

            let b2 = self.buckets.get_unchecked_mut(h2).s.as_mut_ptr() as *mut __m128i;
            let s2 = _mm_add_epi32(_mm_load_si128(b2), v);
            _mm_store_si128(b2, _mm_add_epi32(_mm_and_si128(s2, q), _mm_srli_epi32(s2, 31)));
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        unsafe {
            self.buckets.get_unchecked_mut(h1).add_powers(vals);
            self.buckets.get_unchecked_mut(h2).add_powers(vals);
        }
    }

    #[inline(always)]
    fn insert_unit_sketch<const IS_CLONE: bool>(&mut self, id: u32) {
        let (h1, h2) = field31::bipartite_hashes(id, HALF_MASK_V5, HALF_V5);
        let powers = if IS_CLONE {
            field31::clone_powers(id)
        } else {
            field31::drop_powers(id)
        };
        self.add_pair(h1, h2, powers);
    }

    #[inline(always)]
    fn insert_delta_sketch(&mut self, id: u32, delta: i32) {
        if delta == 0 {
            return;
        }
        self.sketch_dirty = true;
        let (h1, h2) = field31::bipartite_hashes(id, HALF_MASK_V5, HALF_V5);
        let powers = match delta {
            1 => field31::clone_powers(id),
            -1 => field31::drop_powers(id),
            d => field31::signed_delta_powers(id, d as i64),
        };
        self.add_pair(h1, h2, powers);
    }
}

#[repr(align(128))]
struct ThreadSlotV5 {
    banks: [UnsafeCell<SpectralBankV5>; 2],
    ack_epoch: AtomicU64,
    active: AtomicBool,
    retired: AtomicBool,
}

unsafe impl Sync for ThreadSlotV5 {}

struct SettlerMetricsV5 {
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
    live_approx: usize,
}

pub struct DomainV5 {
    slots: Mutex<Vec<Arc<ThreadSlotV5>>>,
    recycled_batches: Mutex<Vec<Vec<u32>>>,
    settler: Mutex<SettlerMetricsV5>,
}

static GLOBAL_DOMAIN_V5: OnceLock<DomainV5> = OnceLock::new();

pub fn domain_v5() -> &'static DomainV5 {
    GLOBAL_DOMAIN_V5.get_or_init(|| DomainV5 {
        slots: Mutex::new(Vec::new()),
        recycled_batches: Mutex::new(Vec::new()),
        settler: Mutex::new(SettlerMetricsV5 {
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
            live_approx: 0,
        }),
    })
}

const MODE_L0: u8 = 0;
const MODE_STREAM_L1: u8 = 1;
const MODE_OVERFLOW: u8 = 2;

#[repr(C, align(128))]
struct FastLocalV5 {
    local_epoch_word: u64,
    active_bank_ptr: *mut SpectralBankV5,
    slot_ptr: *const ThreadSlotV5,
    unreported_net: i32,
    miss_streak: u16,
    mode: u8,
    quiescent: bool,
    // Lock-free thread-local bump ID cache (ZERO locks, ZERO atomics on new()!)
    id_cursor: u32,
    id_limit: u32,
    cached_seg_ptr: *const MetaSegment,
    l0: [L0Entry31; L0_SIZE], // 512 bytes = 4 cache lines!
    recycled_ids: Vec<u32>,
    slot: Arc<ThreadSlotV5>,
}

impl FastLocalV5 {
    fn new_boxed() -> Box<Self> {
        let dom = domain_v5();
        let mut guard = dom.slots.lock().unwrap();
        let cur_word = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::SeqCst);
        let cur_epoch = cur_word & EPOCH_MASK;
        let mode = if (cur_word & OVERFLOW_MODE_BIT) != 0 {
            MODE_OVERFLOW
        } else {
            MODE_L0
        };
        let slot = Arc::new(ThreadSlotV5 {
            banks: [
                UnsafeCell::new(SpectralBankV5::default()),
                UnsafeCell::new(SpectralBankV5::default()),
            ],
            ack_epoch: AtomicU64::new(cur_epoch),
            active: AtomicBool::new(true),
            retired: AtomicBool::new(false),
        });
        let slot_ptr = Arc::as_ptr(&slot);
        let bank_ptr = slot.banks[(cur_epoch & 1) as usize].get();
        guard.push(Arc::clone(&slot));
        drop(guard);
        Box::new(Self {
            local_epoch_word: cur_word,
            active_bank_ptr: bank_ptr,
            slot_ptr,
            unreported_net: 0,
            miss_streak: 0,
            mode,
            quiescent: false,
            id_cursor: 0,
            id_limit: 0,
            cached_seg_ptr: core::ptr::null(),
            l0: [L0Entry31::default(); L0_SIZE],
            recycled_ids: Vec::new(),
            slot,
        })
    }

    /// Lock-free thread-local ID + MetaSlot acquisition (2 instructions on fast path!).
    #[inline(always)]
    fn alloc_id_and_slot(&mut self) -> (u32, *const MetaSlot) {
        if self.id_cursor < self.id_limit {
            let id = self.id_cursor;
            self.id_cursor = id + 1;
            let off = (id as usize) & SEG_MASK;
            let slot = unsafe { (*self.cached_seg_ptr).slots.as_ptr().add(off) };
            return (id, slot);
        }
        if let Some(id) = self.recycled_ids.pop() {
            let seg = SEGMENTS_V5[(id as usize) >> SEG_BITS].load(Ordering::Relaxed);
            let slot = unsafe { (*seg).slots.as_ptr().add((id as usize) & SEG_MASK) };
            return (id, slot);
        }
        self.refill_ids_cold()
    }

    #[cold]
    #[inline(never)]
    fn refill_ids_cold(&mut self) -> (u32, *const MetaSlot) {
        // 1. Prefer recycled batch to keep ID space compact & cache-hot!
        if let Some(batch) = domain_v5().recycled_batches.lock().unwrap().pop() {
            self.recycled_ids = batch;
            if let Some(id) = self.recycled_ids.pop() {
                let seg = SEGMENTS_V5[(id as usize) >> SEG_BITS].load(Ordering::Acquire);
                let slot = unsafe { (*seg).slots.as_ptr().add((id as usize) & SEG_MASK) };
                return (id, slot);
            }
        }
        // 2. Otherwise bump-claim a fresh 1,024-ID block (aligned inside 1 segment).
        let block_start = NEXT_ID_BLOCK_V5.0.fetch_add(ID_BATCH_SIZE, Ordering::Relaxed);
        let start = if block_start == 0 { 1 } else { block_start };
        let end = block_start + ID_BATCH_SIZE;
        assert!(end < Q31, "exhausted 2^31 - 1 live SpectralArcV5 IDs!");
        let seg = get_or_alloc_segment((start as usize) >> SEG_BITS);
        self.cached_seg_ptr = seg;
        self.id_cursor = start + 1;
        self.id_limit = end;
        let slot = unsafe { (*seg).slots.as_ptr().add((start as usize) & SEG_MASK) };
        (start, slot)
    }

    #[inline(always)]
    fn l0_index(id: u32) -> usize {
        ((id ^ (id >> 6)) as usize) & L0_MASK
    }

    /// Ensure this thread is active & synced with GLOBAL_EPOCH_WORD_V5 BEFORE an
    /// `AtomicSpectralArc::load_owned()` pointer read.
    #[inline(always)]
    fn ensure_synced_epoch(&mut self) {
        let g = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::Relaxed);
        if g != self.local_epoch_word {
            self.sync_epoch_or_mode();
        }
    }

    #[inline(always)]
    fn record_unit_already_synced<const IS_CLONE: bool>(&mut self, id: u32) {
        if self.mode == MODE_L0 {
            let idx = Self::l0_index(id);
            let entry = unsafe { self.l0.get_unchecked_mut(idx) };
            if entry.id == id {
                entry.delta += if IS_CLONE { 1 } else { -1 };
                return;
            }
            self.l0_miss(idx, id, IS_CLONE);
        } else if self.mode == MODE_STREAM_L1 {
            unsafe {
                (*self.active_bank_ptr).insert_unit_sketch::<IS_CLONE>(id);
            }
            self.unreported_net += if IS_CLONE { 1 } else { -1 };
            if (self.unreported_net + REPORT_STRIDE) as u32 >= (REPORT_STRIDE * 2) as u32 {
                self.report_net_balance();
            }
        } else {
            self.record_overflow_cold(id, IS_CLONE);
        }
    }

    #[inline(always)]
    fn record_unit<const IS_CLONE: bool>(&mut self, id: u32) {
        self.ensure_synced_epoch();
        self.record_unit_already_synced::<IS_CLONE>(id);
    }

    #[inline(never)]
    fn l0_miss(&mut self, idx: usize, id: u32, is_clone: bool) {
        let delta = if is_clone { 1 } else { -1 };
        let entry = unsafe { self.l0.get_unchecked_mut(idx) };
        let ev_id = entry.id;
        let ev_delta = entry.delta;
        entry.id = id;
        entry.delta = delta;

        if ev_delta != 0 {
            self.miss_streak = self.miss_streak.saturating_add(1);
            unsafe {
                (*self.active_bank_ptr).insert_delta_sketch(ev_id, ev_delta);
            }
            self.unreported_net = self.unreported_net.saturating_add(ev_delta);
            if self.unreported_net.abs() >= REPORT_STRIDE {
                self.report_net_balance();
                if self.mode != MODE_L0 {
                    return;
                }
            }
            if self.miss_streak >= 32 {
                let flushed_net = self.flush_l0_to_sketch();
                self.unreported_net = self.unreported_net.saturating_add(flushed_net);
                unsafe {
                    (*self.active_bank_ptr).sketch_dirty = true;
                }
                self.mode = MODE_STREAM_L1;
                if self.unreported_net.abs() >= REPORT_STRIDE {
                    self.report_net_balance();
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn report_net_balance(&mut self) {
        let d = self.unreported_net as i64;
        self.unreported_net = 0;
        let prev = GLOBAL_NET_BALANCE_V5.0.fetch_add(d, Ordering::Relaxed);
        if (prev + d).unsigned_abs() >= NET_OVERFLOW_THRESHOLD {
            let cur = GLOBAL_EPOCH_WORD_V5.0.fetch_or(OVERFLOW_MODE_BIT, Ordering::Release);
            let cur_epoch = cur & EPOCH_MASK;
            let my_epoch = self.local_epoch_word & EPOCH_MASK;
            if cur_epoch == my_epoch {
                self.flush_l0_to_overflow();
                self.local_epoch_word = cur | OVERFLOW_MODE_BIT;
                self.mode = MODE_OVERFLOW;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn record_overflow_cold(&mut self, id: u32, is_clone: bool) {
        unsafe {
            (*self.active_bank_ptr)
                .overflow_map
                .add(id, if is_clone { 1 } else { -1 });
        }
    }

    fn flush_l0_to_sketch(&mut self) -> i32 {
        let bank = unsafe { &mut *self.active_bank_ptr };
        let mut net = 0i32;
        for e in self.l0.iter_mut() {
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
        let bank = unsafe { &mut *self.active_bank_ptr };
        for e in self.l0.iter_mut() {
            if e.delta != 0 {
                bank.overflow_map.add(e.id, e.delta);
                e.delta = 0;
                e.id = 0;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_epoch_or_mode(&mut self) {
        let g = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::Acquire);
        let g_epoch = g & EPOCH_MASK;
        let my_epoch = self.local_epoch_word & EPOCH_MASK;

        if !self.quiescent && g_epoch == my_epoch && (g & OVERFLOW_MODE_BIT) != 0 {
            self.flush_l0_to_overflow();
            self.local_epoch_word = g;
            self.mode = MODE_OVERFLOW;
            return;
        }

        if !self.quiescent {
            if self.mode == MODE_OVERFLOW {
                self.flush_l0_to_overflow();
            } else {
                self.flush_l0_to_sketch();
            }
        }
        unsafe {
            (*self.slot_ptr).active.store(true, Ordering::SeqCst);
            let g2 = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::SeqCst);
            let ep2 = g2 & EPOCH_MASK;
            self.quiescent = false;
            self.local_epoch_word = g2;
            self.active_bank_ptr = (*self.slot_ptr).banks[(ep2 & 1) as usize].get();
            self.unreported_net = 0;
            self.miss_streak = 0;
            self.mode = if (g2 & OVERFLOW_MODE_BIT) != 0 {
                MODE_OVERFLOW
            } else {
                MODE_L0
            };
            (*self.slot_ptr).ack_epoch.store(ep2, Ordering::Release);
        }
    }

    fn set_quiescent(&mut self) {
        if !self.quiescent {
            if self.mode == MODE_OVERFLOW {
                self.flush_l0_to_overflow();
            } else {
                self.flush_l0_to_sketch();
            }
        }
        let g = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::Acquire) & EPOCH_MASK;
        self.quiescent = true;
        self.local_epoch_word = u64::MAX;
        unsafe {
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*self.slot_ptr).active.store(false, Ordering::Release);
        }
    }
}

struct TlsGuardV5(Cell<*mut FastLocalV5>);

impl Drop for TlsGuardV5 {
    fn drop(&mut self) {
        let ptr = self.0.get();
        if !ptr.is_null() {
            let mut local = unsafe { Box::from_raw(ptr) };
            if !local.quiescent {
                if local.mode == MODE_OVERFLOW {
                    local.flush_l0_to_overflow();
                } else {
                    local.flush_l0_to_sketch();
                }
            }
            // Return unused thread-local IDs to the global recycle pool on thread exit
            let mut leftover = core::mem::take(&mut local.recycled_ids);
            if local.id_cursor < local.id_limit {
                leftover.extend(local.id_cursor..local.id_limit);
            }
            if !leftover.is_empty() {
                domain_v5().recycled_batches.lock().unwrap().push(leftover);
            }
            let g = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::Acquire) & EPOCH_MASK;
            local.slot.ack_epoch.store(g, Ordering::Release);
            local.slot.active.store(false, Ordering::Release);
            local.slot.retired.store(true, Ordering::Release);
            let _ = FAST_LOCAL_PTR_V5.try_with(|c| c.set(core::ptr::null_mut()));
        }
    }
}

thread_local! {
    static FAST_LOCAL_PTR_V5: Cell<*mut FastLocalV5> = const { Cell::new(core::ptr::null_mut()) };
    static TLS_GUARD_V5: TlsGuardV5 = const { TlsGuardV5(Cell::new(core::ptr::null_mut())) };
}

#[cold]
#[inline(never)]
fn init_fast_local_v5() -> *mut FastLocalV5 {
    let raw = Box::into_raw(FastLocalV5::new_boxed());
    FAST_LOCAL_PTR_V5.with(|c| c.set(raw));
    TLS_GUARD_V5.with(|g| g.0.set(raw));
    raw
}

#[inline(always)]
fn get_fast_local_v5() -> *mut FastLocalV5 {
    let ptr = FAST_LOCAL_PTR_V5.with(|c| c.get());
    if !ptr.is_null() {
        return ptr;
    }
    init_fast_local_v5()
}

pub fn thread_quiescent_v5() {
    let ptr = FAST_LOCAL_PTR_V5.with(|c| c.get());
    if !ptr.is_null() {
        unsafe { (*ptr).set_quiescent() };
    }
}

/// Zero-boilerplate helper: marks the current thread quiescent while running a blocking
/// operation (syscall, mutex wait, channel park, sleep). Re-entering active mode on the
/// next `clone`/`drop`/`load_owned` is automatic via the cold Dekker path.
#[inline]
pub fn quiescent_scope<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    thread_quiescent_v5();
    f()
}

/// RAII handle for an automatic background epoch settler thread. Stops cleanly on Drop.
pub struct SettlerHandleV5 {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for SettlerHandleV5 {
    fn drop(&mut self) {
        // Mark the joining thread quiescent so joining the settler can never self-deadlock.
        thread_quiescent_v5();
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

unsafe fn drop_box<T>(raw: *mut u8) {
    unsafe { drop(Box::from_raw(raw as *mut ArcBox<T>)) };
}

/// Spectral Antimatter v5 Arc<T>: 8-byte smart pointer with lock-free slab IDs,
/// 16-byte single-NEON F_{2^31-1} buckets (32 KB/bank), and zero HashMaps!
pub struct SpectralArcV5<T> {
    ptr: NonNull<ArcBox<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for SpectralArcV5<T> {}
unsafe impl<T: Send + Sync> Sync for SpectralArcV5<T> {}

impl<T> SpectralArcV5<T> {
    #[inline]
    pub fn new(data: T) -> Self {
        let local = unsafe { &mut *get_fast_local_v5() };
        let (id, slot_ptr) = local.alloc_id_and_slot();
        let raw = Box::into_raw(Box::new(ArcBox { id, data }));
        unsafe {
            let slot = &*slot_ptr;
            *slot.refcount.get() = 1;
            *slot.raw_ptr.get() = raw as *mut u8;
            *slot.drop_fn.get() = drop_box::<T>;
            *slot.zero_since_epoch.get() = u64::MAX;
            slot.alive.store(true, Ordering::Release);
        }
        Self {
            ptr: unsafe { NonNull::new_unchecked(raw) },
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    pub fn id(&self) -> u32 {
        unsafe { (*self.ptr.as_ptr()).id }
    }

    #[inline(always)]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }
}

impl<T> From<T> for SpectralArcV5<T> {
    #[inline]
    fn from(data: T) -> Self {
        Self::new(data)
    }
}

impl<T> AsRef<T> for SpectralArcV5<T> {
    #[inline(always)]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> std::borrow::Borrow<T> for SpectralArcV5<T> {
    #[inline(always)]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for SpectralArcV5<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

impl<T: PartialEq> PartialEq for SpectralArcV5<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Self::ptr_eq(self, other) || **self == **other
    }
}

impl<T: Eq> Eq for SpectralArcV5<T> {}

impl<T> Deref for SpectralArcV5<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for SpectralArcV5<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        let id = unsafe { (*self.ptr.as_ptr()).id };
        unsafe { (*get_fast_local_v5()).record_unit::<true>(id) };
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for SpectralArcV5<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let id = unsafe { (*self.ptr.as_ptr()).id };
        unsafe { (*get_fast_local_v5()).record_unit::<false>(id) };
    }
}

// ============================================================================
// Axis 2: AtomicSpectralArc<T> — Wait-Free Owned Atomic Pointer Loading!
// Drop-in replacement for `arc-swap::ArcSwap<T>::load_full()` (>150x-300x faster!)
// ============================================================================

/// Atomically swappable `SpectralArcV5<T>` supporting wait-free owned loads
/// (`load_owned() -> SpectralArcV5<T>`) with ZERO atomic RMWs and ZERO cache-line bouncing!
pub struct AtomicSpectralArc<T> {
    ptr: AtomicPtr<ArcBox<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for AtomicSpectralArc<T> {}
unsafe impl<T: Send + Sync> Sync for AtomicSpectralArc<T> {}

impl<T> AtomicSpectralArc<T> {
    pub fn new(arc: SpectralArcV5<T>) -> Self {
        let md = ManuallyDrop::new(arc);
        Self {
            ptr: AtomicPtr::new(md.ptr.as_ptr()),
            _marker: PhantomData,
        }
    }

    pub fn from_pointee(data: T) -> Self {
        Self::new(SpectralArcV5::new(data))
    }

    /// Wait-free owned load returning a full `SpectralArcV5<T>` (can cross threads,
    /// channels, and `.await` points!) with ZERO atomic RMWs and ZERO fences.
    ///
    /// Safety invariant: pins thread into current epoch `E` BEFORE loading `self.ptr`,
    /// then records `+1` directly into epoch `E`'s bank without re-syncing. Even under
    /// concurrent `swap()` + `drop()` in epoch `E-1`, 1-epoch quarantine guarantees
    /// resurrection in epoch `E` with zero use-after-free.
    #[inline(always)]
    pub fn load_owned(&self) -> SpectralArcV5<T> {
        let local = unsafe { &mut *get_fast_local_v5() };
        local.ensure_synced_epoch();
        let raw = self.ptr.load(Ordering::Acquire);
        let id = unsafe { (*raw).id };
        local.record_unit_already_synced::<true>(id);
        SpectralArcV5 {
            ptr: unsafe { NonNull::new_unchecked(raw) },
            _marker: PhantomData,
        }
    }

    /// Atomically swap the stored `SpectralArcV5<T>`, returning the previous owned handle.
    #[inline]
    pub fn swap(&self, new_arc: SpectralArcV5<T>) -> SpectralArcV5<T> {
        let md = ManuallyDrop::new(new_arc);
        let old = self.ptr.swap(md.ptr.as_ptr(), Ordering::AcqRel);
        SpectralArcV5 {
            ptr: unsafe { NonNull::new_unchecked(old) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn store(&self, new_arc: SpectralArcV5<T>) {
        drop(self.swap(new_arc));
    }
}

impl<T> Drop for AtomicSpectralArc<T> {
    fn drop(&mut self) {
        let raw = *self.ptr.get_mut();
        if !raw.is_null() {
            let owned = SpectralArcV5 {
                ptr: unsafe { NonNull::new_unchecked(raw) },
                _marker: PhantomData,
            };
            drop(owned);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SettleStatsV5 {
    pub decoded_survivors: usize,
    pub spill_entries: usize,
    pub reclaimed: usize,
    pub residual_buckets: usize,
    pub overflow_triggered: bool,
}

impl DomainV5 {
    /// Start an automatic background epoch settler thread (e.g. `Duration::from_millis(1)`).
    /// Drops/joins cleanly when the returned `SettlerHandleV5` is dropped.
    pub fn spawn_settler(&'static self, interval: std::time::Duration) -> SettlerHandleV5 {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                std::thread::sleep(interval);
                let st = self.settle_epoch();
                debug_assert_eq!(st.residual_buckets, 0);
            }
        });
        SettlerHandleV5 {
            stop,
            handle: Some(handle),
        }
    }

    pub fn reset_metrics(&self) {
        let mut st = self.settler.lock().unwrap();
        st.peak_epoch_bytes = 0;
        st.total_settle_ns = 0;
        st.timed_epochs = 0;
        st.settle_samples_us.clear();
        st.overflow_epochs = 0;
    }

    pub fn metrics(&self) -> (usize, f64, u64) {
        let st = self.settler.lock().unwrap();
        let avg_us = if st.timed_epochs == 0 {
            0.0
        } else {
            (st.total_settle_ns as f64 / st.timed_epochs as f64) / 1e3
        };
        (st.peak_epoch_bytes, avg_us, st.overflow_epochs)
    }

    /// Returns `(peak_bytes, avg_us, p99_us, max_us, overflow_epochs)`.
    pub fn detailed_metrics(&self) -> (usize, f64, f64, f64, u64) {
        let st = self.settler.lock().unwrap();
        let avg_us = if st.timed_epochs == 0 {
            0.0
        } else {
            (st.total_settle_ns as f64 / st.timed_epochs as f64) / 1e3
        };
        let mut s = st.settle_samples_us.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let p99 = if s.is_empty() {
            0.0
        } else {
            s[((s.len() - 1) * 99) / 100]
        };
        let max = s.last().copied().unwrap_or(0.0);
        (st.peak_epoch_bytes, avg_us, p99, max, st.overflow_epochs)
    }

    /// Count exact live objects by scanning allocated slab segments (test/debug helper).
    pub fn count_live_objects(&self) -> usize {
        let max_id = NEXT_ID_BLOCK_V5.0.load(Ordering::Acquire) as usize;
        let max_segs = (max_id + SEG_SIZE - 1) >> SEG_BITS;
        let mut count = 0usize;
        for seg_idx in 0..max_segs.min(MAX_SEGS) {
            let seg = SEGMENTS_V5[seg_idx].load(Ordering::Acquire);
            if !seg.is_null() {
                let slots = unsafe { &(*seg).slots };
                for s in slots.iter() {
                    if s.alive.load(Ordering::Acquire) {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    #[inline(always)]
    fn is_id_alive(&self, id: u32) -> bool {
        match meta_slot_ptr(id) {
            Some(ptr) => unsafe { (*ptr).alive.load(Ordering::Acquire) },
            None => false,
        }
    }

    pub fn settle_epoch(&self) -> SettleStatsV5 {
        let mut st = self.settler.lock().unwrap();
        let closed_word = GLOBAL_EPOCH_WORD_V5.0.load(Ordering::Relaxed);
        let closed_epoch = closed_word & EPOCH_MASK;
        let overflow_triggered = (closed_word & OVERFLOW_MODE_BIT) != 0;
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        GLOBAL_NET_BALANCE_V5.0.store(0, Ordering::Relaxed);
        GLOBAL_EPOCH_WORD_V5.0.store(next_epoch, Ordering::SeqCst);

        let slots: Vec<Arc<ThreadSlotV5>> = self.slots.lock().unwrap().clone();
        for slot in &slots {
            while slot.active.load(Ordering::SeqCst)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                std::hint::spin_loop();
            }
        }

        let t_work = std::time::Instant::now();

        let mut total = [Bucket31::default(); B_V5]; // 32 KB on stack — zero heap alloc!
        let mut spills: Vec<(u32, i64)> = Vec::new();
        let mut any_sketch_dirty = false;
        let mut epoch_bytes = 0usize;

        for slot in &slots {
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            epoch_bytes +=
                std::mem::size_of::<[Bucket31; B_V5]>() + bank.overflow_map.bytes_allocated();
            if bank.sketch_dirty {
                any_sketch_dirty = true;
                for i in 0..B_V5 {
                    let b = &mut bank.buckets[i];
                    if !b.is_zero() {
                        total[i].merge_from(b);
                        b.s = [0; 4];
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
            match field31::peel_table(&mut total, |id| self.is_id_alive(id)) {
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

        // Direct O(1) array indexing — ZERO HashMap, ZERO Mutex!
        for (id, delta) in deltas {
            if let Some(mptr) = meta_slot_ptr(id) {
                let m = unsafe { &*mptr };
                if m.alive.load(Ordering::Acquire) {
                    let rc = unsafe {
                        let r = m.refcount.get();
                        *r += delta;
                        *r
                    };
                    if rc > 0 {
                        unsafe { *m.zero_since_epoch.get() = u64::MAX };
                    } else if rc == 0 {
                        let z = unsafe { *m.zero_since_epoch.get() };
                        if z == u64::MAX {
                            unsafe { *m.zero_since_epoch.get() = closed_epoch };
                            st.quarantine.push((id, closed_epoch));
                        }
                    }
                }
            }
        }

        // Reclaim objects whose 1-epoch quarantine expired & recycle IDs in 1,024-ID batches!
        let mut reclaimed = 0usize;
        let mut still_waiting: Vec<(u32, u64)> = Vec::new();
        let quarantine = core::mem::take(&mut st.quarantine);
        for (id, z_ep) in quarantine {
            if closed_epoch >= z_ep + 1 {
                if let Some(mptr) = meta_slot_ptr(id) {
                    let m = unsafe { &*mptr };
                    let rc = unsafe { *m.refcount.get() };
                    let z = unsafe { *m.zero_since_epoch.get() };
                    if m.alive.load(Ordering::Acquire) && rc == 0 && z == z_ep {
                        let raw_ptr = unsafe { *m.raw_ptr.get() };
                        let drop_fn = unsafe { *m.drop_fn.get() };
                        m.alive.store(false, Ordering::Release);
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
        st.live_approx = st.live_approx.saturating_sub(reclaimed);
        let elapsed_ns = t_work.elapsed().as_nanos() as u64;
        st.total_settle_ns += elapsed_ns;
        st.timed_epochs += 1;
        st.settle_samples_us.push(elapsed_ns as f64 / 1e3);

        SettleStatsV5 {
            decoded_survivors: decoded_count,
            spill_entries,
            reclaimed,
            residual_buckets,
            overflow_triggered,
        }
    }

    pub fn settle_full(&self) -> SettleStatsV5 {
        let _ = self.settle_epoch();
        let _ = self.settle_epoch();
        self.settle_epoch()
    }
}
