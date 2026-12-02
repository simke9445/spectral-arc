//! Lock-free double-buffered Dekker epoch engine with 3-mode `const`-TLS hot paths
//! (L0 direct-mapped filter → pure L1 single-register SIMD $\mathbb{F}_{2^{31}-1}$ sketch →
//! Bit-63 net-balance overflow guard) and 1-epoch quarantine reclamation.

use crate::field31::{self, Bucket31, Q31};
use crate::slab::{
    self, ID_BATCH_SIZE, MetaSegment, MetaSlot, NEXT_ID_BLOCK, SEG_BITS, SEG_MASK, SEGMENTS,
};
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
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

/// Bit 63 of `GLOBAL_EPOCH_WORD` signals Overflow Guard Mode with zero extra hot-path loads.
const OVERFLOW_MODE_BIT: u64 = 1u64 << 63;
const EPOCH_MASK: u64 = !OVERFLOW_MODE_BIT;

#[cfg(not(miri))]
const REPORT_STRIDE: i32 = 160;
#[cfg(not(miri))]
const NET_OVERFLOW_THRESHOLD: u64 = 1280;

#[cfg(miri)]
const REPORT_STRIDE: i32 = 8;
#[cfg(miri)]
const NET_OVERFLOW_THRESHOLD: u64 = 40;

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

#[repr(align(128))]
struct PaddedAtomicI64(AtomicI64);

static GLOBAL_EPOCH_WORD: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
static GLOBAL_NET_BALANCE: PaddedAtomicI64 = PaddedAtomicI64(AtomicI64::new(0));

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

#[repr(align(128))]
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
    #[inline(always)]
    fn add_pair(&mut self, h1: usize, h2: usize, vals: [u32; 4]) {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `h1, h2 < BUCKET_COUNT` (from `bipartite_hashes`), each bucket is 16-byte aligned.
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
        // SAFETY: SSE2 is guaranteed on x86_64; `h1, h2 < BUCKET_COUNT`, buckets are 16-byte aligned.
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
    fn insert_unit_sketch<const IS_CLONE: bool>(&mut self, id: u32) {
        let (h1, h2) = field31::bipartite_hashes(id, HALF_MASK, HALF_BUCKETS);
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

// SAFETY: `banks[closed_epoch & 1]` is accessed by the settler ONLY after establishing a
// Release/Acquire (or Dekker SeqCst) Happens-Before edge ensuring the owning worker thread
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

const MODE_L0: u8 = 0;
const MODE_STREAM_L1: u8 = 1;
const MODE_OVERFLOW: u8 = 2;

#[repr(C, align(128))]
pub(crate) struct FastLocal {
    local_epoch_word: u64,
    active_bank_ptr: *mut SpectralBank,
    slot_ptr: *const ThreadSlot,
    unreported_net: i32,
    miss_streak: u16,
    mode: u8,
    quiescent: bool,
    id_cursor: u32,
    id_limit: u32,
    cached_seg_ptr: *const MetaSegment,
    l0: [L0Entry; L0_SIZE],
    recycled_ids: Vec<u32>,
    slot: Arc<ThreadSlot>,
}

impl FastLocal {
    fn new_boxed() -> Box<Self> {
        let dom = domain();
        let mut guard = dom.slots.lock().unwrap();
        let cur_word = GLOBAL_EPOCH_WORD.0.load(Ordering::SeqCst);
        let cur_epoch = cur_word & EPOCH_MASK;
        let mode = if (cur_word & OVERFLOW_MODE_BIT) != 0 {
            MODE_OVERFLOW
        } else {
            MODE_L0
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
            l0: [L0Entry::default(); L0_SIZE],
            recycled_ids: Vec::new(),
            slot,
        })
    }

    #[inline(always)]
    pub(crate) fn alloc_id_and_slot(&mut self) -> (u32, *const MetaSlot) {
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

    #[inline(always)]
    const fn l0_index(id: u32) -> usize {
        ((id ^ (id >> 6)) as usize) & L0_MASK
    }

    /// Forces a `SeqCst` load of `GLOBAL_EPOCH_WORD` and synchronizes this thread to the
    /// observed epoch.
    ///
    /// Called on the cold `AtomicSpectralArc::swap()` path immediately after `ptr.swap(SeqCst)`
    /// to establish the C++20 `[atomics.order]` total-order chain:
    /// `S_ep (Settler) <_hb L_R (load_owned SeqCst) <_fr SW_W (swap SeqCst) <_sb L_W (this load)`,
    /// guaranteeing `L_W >= E_reader` so the displaced handle cannot be dropped in an epoch
    /// earlier than any concurrent `load_owned()`.
    #[inline]
    pub(crate) fn sync_epoch_seqcst(&mut self) {
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::SeqCst);
        if g != self.local_epoch_word {
            self.sync_epoch_or_mode();
        }
    }

    /// Ensures this thread is active and synchronized with `GLOBAL_EPOCH_WORD`.
    #[inline(always)]
    pub(crate) fn ensure_synced_epoch(&mut self) {
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Relaxed);
        if g != self.local_epoch_word {
            self.sync_epoch_or_mode();
        }
    }

    /// Records a `+1` or `-1` delta into the thread's current epoch bank without re-syncing.
    #[inline(always)]
    pub(crate) fn record_unit_already_synced<const IS_CLONE: bool>(&mut self, id: u32) {
        if self.mode == MODE_L0 {
            let idx = Self::l0_index(id);
            // SAFETY: `idx < L0_SIZE`.
            let entry = unsafe { self.l0.get_unchecked_mut(idx) };
            if entry.id == id {
                entry.delta += if IS_CLONE { 1 } else { -1 };
                return;
            }
            self.l0_miss(idx, id, IS_CLONE);
        } else if self.mode == MODE_STREAM_L1 {
            // SAFETY: `active_bank_ptr` is exclusively owned by this thread during its active epoch.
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
    pub(crate) fn record_unit<const IS_CLONE: bool>(&mut self, id: u32) {
        self.ensure_synced_epoch();
        self.record_unit_already_synced::<IS_CLONE>(id);
    }

    #[inline(never)]
    fn l0_miss(&mut self, idx: usize, id: u32, is_clone: bool) {
        let delta = if is_clone { 1 } else { -1 };
        // SAFETY: `idx < L0_SIZE`.
        let entry = unsafe { self.l0.get_unchecked_mut(idx) };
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
                // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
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
        let d = i64::from(self.unreported_net);
        self.unreported_net = 0;
        let prev = GLOBAL_NET_BALANCE.0.fetch_add(d, Ordering::Relaxed);
        if (prev + d).unsigned_abs() >= NET_OVERFLOW_THRESHOLD {
            let cur = GLOBAL_EPOCH_WORD
                .0
                .fetch_or(OVERFLOW_MODE_BIT, Ordering::Release);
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
        // SAFETY: `active_bank_ptr` is exclusively owned by this thread.
        unsafe {
            (*self.active_bank_ptr)
                .overflow_map
                .add(id, if is_clone { 1 } else { -1 });
        }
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

    #[cold]
    #[inline(never)]
    fn sync_epoch_or_mode(&mut self) {
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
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
                let _ = self.flush_l0_to_sketch();
            }
        }
        // SAFETY: `slot_ptr` is kept alive by `self.slot`. RC11 Dekker `fence(SeqCst)` pairs with
        // settler's `GLOBAL_EPOCH_WORD.store(Release)` + `fence(SeqCst)` + `slot.active.load(Acquire)`.
        unsafe {
            (*self.slot_ptr).active.store(true, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            let g2 = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire);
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
                let _ = self.flush_l0_to_sketch();
            }
        }
        let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire) & EPOCH_MASK;
        self.quiescent = true;
        self.local_epoch_word = u64::MAX;
        // SAFETY: `slot_ptr` is kept alive by `self.slot`.
        unsafe {
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*self.slot_ptr).active.store(false, Ordering::Release);
        }
    }
}

struct TlsGuard(Cell<*mut FastLocal>);

impl Drop for TlsGuard {
    fn drop(&mut self) {
        let ptr = self.0.get();
        if !ptr.is_null() {
            // SAFETY: `ptr` was created by `Box::into_raw` in `init_fast_local` and owned by TLS.
            let mut local = unsafe { Box::from_raw(ptr) };
            if !local.quiescent {
                if local.mode == MODE_OVERFLOW {
                    local.flush_l0_to_overflow();
                } else {
                    let _ = local.flush_l0_to_sketch();
                }
            }
            let mut leftover = core::mem::take(&mut local.recycled_ids);
            if local.id_cursor < local.id_limit {
                leftover.extend(local.id_cursor..local.id_limit);
            }
            if !leftover.is_empty() {
                domain().recycled_batches.lock().unwrap().push(leftover);
            }
            let g = GLOBAL_EPOCH_WORD.0.load(Ordering::Acquire) & EPOCH_MASK;
            local.slot.ack_epoch.store(g, Ordering::Release);
            local.slot.active.store(false, Ordering::Release);
            local.slot.retired.store(true, Ordering::Release);
            let _ = FAST_LOCAL_PTR.try_with(|c| c.set(core::ptr::null_mut()));
        }
    }
}

thread_local! {
    static FAST_LOCAL_PTR: Cell<*mut FastLocal> = const { Cell::new(core::ptr::null_mut()) };
    static TLS_GUARD: TlsGuard = const { TlsGuard(Cell::new(core::ptr::null_mut())) };
}

#[cold]
#[inline(never)]
fn init_fast_local() -> *mut FastLocal {
    let raw = Box::into_raw(FastLocal::new_boxed());
    FAST_LOCAL_PTR.with(|c| c.set(raw));
    TLS_GUARD.with(|g| g.0.set(raw));
    raw
}

#[inline(always)]
pub(crate) fn get_fast_local() -> *mut FastLocal {
    let ptr = FAST_LOCAL_PTR.with(Cell::get);
    if !ptr.is_null() {
        return ptr;
    }
    init_fast_local()
}

/// Marks the current thread as quiescent, flushing its L0 buffer to the current epoch bank
/// so epoch settlement never waits on this thread while it is blocked or parked.
///
/// The thread automatically re-enters active state on its next `clone`, `drop`, or `load_owned`
/// via the cold Dekker path.
pub fn quiescent() {
    let ptr = FAST_LOCAL_PTR.with(Cell::get);
    if !ptr.is_null() {
        // SAFETY: `ptr` is valid for the current thread's lifetime until `TLS_GUARD` drops.
        unsafe { (*ptr).set_quiescent() };
    }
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
        let closed_epoch = closed_word & EPOCH_MASK;
        let overflow_triggered = (closed_word & OVERFLOW_MODE_BIT) != 0;
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        GLOBAL_NET_BALANCE.0.store(0, Ordering::Relaxed);
        GLOBAL_EPOCH_WORD.0.store(next_epoch, Ordering::SeqCst);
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
            // quiescent/retired (Release -> SeqCst), so no thread accesses `banks[bank_idx]`.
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
    let ptr = FAST_LOCAL_PTR.with(Cell::get);
    if !ptr.is_null() {
        // SAFETY: Current thread is sole owner of its `FastLocal`.
        let local = unsafe { &mut *ptr };
        local.id_cursor = 0;
        local.id_limit = 0;
        local.cached_seg_ptr = core::ptr::null();
        local.recycled_ids.clear();
    }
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
