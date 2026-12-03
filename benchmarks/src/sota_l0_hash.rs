//! Toughest possible non-algebraic competitor: `L0 + Deferred-FxHash`.
//! Uses the same low-level infrastructure as `spectral-arc`:
//!   - Same `const`-initialized TLS raw pointer
//!   - Same 64-entry direct-mapped L0 filter + 32-miss streaming bypass
//!   - Same lock-free double-buffered Dekker epochs & 1-epoch quarantine
//!   - Same 64-shard cold object registry & O(quarantined) reclaimer
//!   - Same pure settle-work timer (`t_work`)
//!
//! The ONLY difference is the L1 layer: per-thread open-addressed SplitMix64 hash map
//! instead of `spectral-arc`'s fixed 32 KB L1 F_{2^31-1} SIMD Berlekamp-Massey sketch.

use std::cell::{Cell, UnsafeCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const L0_SIZE: usize = 64;
const L0_MASK: usize = L0_SIZE - 1;
const REGISTRY_SHARDS: usize = 64;
const REGISTRY_MASK: usize = REGISTRY_SHARDS - 1;

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

static GLOBAL_EPOCH_L0H: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));

#[repr(C, align(8))]
struct ArcBox<T> {
    data: T,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct L0Entry {
    key: u64,
    delta: i64,
}

#[repr(align(128))]
struct FxBank {
    entries: Vec<(u64, i64)>,
    len: usize,
    mask: usize,
}

impl Default for FxBank {
    fn default() -> Self {
        let cap = 256;
        Self {
            entries: vec![(0, 0); cap],
            len: 0,
            mask: cap - 1,
        }
    }
}

impl FxBank {
    #[inline(always)]
    fn hash(key: u64, mask: usize) -> usize {
        ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize) & mask
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = self.entries.len() * 2;
        let new_mask = new_cap - 1;
        let mut next = vec![(0u64, 0i64); new_cap];
        let mut new_len = 0usize;
        for &(k, d) in &self.entries {
            if k != 0 && d != 0 {
                let mut idx = Self::hash(k, new_mask);
                while next[idx].0 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                next[idx] = (k, d);
                new_len += 1;
            }
        }
        self.entries = next;
        self.mask = new_mask;
        self.len = new_len;
    }

    #[inline(always)]
    fn add(&mut self, key: u64, delta: i64) {
        if (self.len + 1) * 4 >= self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.mask;
        let mut idx = Self::hash(key, mask);
        loop {
            let e = unsafe { self.entries.get_unchecked_mut(idx) };
            if e.0 == key {
                e.1 += delta;
                return;
            }
            if e.0 == 0 {
                e.0 = key;
                e.1 = delta;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn bytes_allocated(&self) -> usize {
        self.entries.len() * 16
    }
}

#[repr(align(128))]
struct ThreadSlotL0H {
    banks: [UnsafeCell<FxBank>; 2],
    ack_epoch: AtomicU64,
    active: AtomicBool,
    retired: AtomicBool,
}

unsafe impl Sync for ThreadSlotL0H {}

struct ObjectEntry {
    refcount: i64,
    drop_fn: unsafe fn(*mut u8),
    zero_since_epoch: Option<u64>,
}

#[repr(align(128))]
struct RegistryShard {
    objects: Mutex<HashMap<u64, ObjectEntry>>,
}

struct SettlerMetrics {
    peak_epoch_bytes: usize,
    total_settle_ns: u64,
    timed_epochs: u64,
    settle_samples_us: Vec<f64>,
    quarantine: Vec<(u64, u64)>,
}

pub struct DomainL0Hash {
    shards: [RegistryShard; REGISTRY_SHARDS],
    slots: Mutex<Vec<Arc<ThreadSlotL0H>>>,
    settler: Mutex<SettlerMetrics>,
}

static GLOBAL_DOMAIN_L0H: OnceLock<DomainL0Hash> = OnceLock::new();

pub fn domain_l0_hash() -> &'static DomainL0Hash {
    GLOBAL_DOMAIN_L0H.get_or_init(|| DomainL0Hash {
        shards: std::array::from_fn(|_| RegistryShard {
            objects: Mutex::new(HashMap::new()),
        }),
        slots: Mutex::new(Vec::new()),
        settler: Mutex::new(SettlerMetrics {
            peak_epoch_bytes: 0,
            total_settle_ns: 0,
            timed_epochs: 0,
            settle_samples_us: Vec::new(),
            quarantine: Vec::new(),
        }),
    })
}

#[inline(always)]
fn shard_index(key: u64) -> usize {
    ((key ^ (key >> 6) ^ (key >> 14)) as usize) & REGISTRY_MASK
}

#[repr(C, align(128))]
struct FastLocalL0H {
    local_epoch: u64,
    active_bank_ptr: *mut FxBank,
    slot_ptr: *const ThreadSlotL0H,
    miss_streak: u16,
    streaming: bool,
    quiescent: bool,
    l0: [L0Entry; L0_SIZE],
    slot: Arc<ThreadSlotL0H>,
}

impl FastLocalL0H {
    fn new_boxed() -> Box<Self> {
        let dom = domain_l0_hash();
        let mut guard = dom.slots.lock().unwrap();
        let cur_epoch = GLOBAL_EPOCH_L0H.0.load(Ordering::SeqCst);
        let slot = Arc::new(ThreadSlotL0H {
            banks: [
                UnsafeCell::new(FxBank::default()),
                UnsafeCell::new(FxBank::default()),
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
            local_epoch: cur_epoch,
            active_bank_ptr: bank_ptr,
            slot_ptr,
            miss_streak: 0,
            streaming: false,
            quiescent: false,
            l0: [L0Entry::default(); L0_SIZE],
            slot,
        })
    }

    #[inline(always)]
    fn l0_index(key: u64) -> usize {
        ((key ^ (key >> 6)) as usize) & L0_MASK
    }

    #[inline(always)]
    fn ensure_synced_epoch(&mut self) {
        let g = GLOBAL_EPOCH_L0H.0.load(Ordering::Relaxed);
        if g != self.local_epoch {
            self.sync_epoch();
        }
    }

    #[inline(always)]
    fn record_unit_already_synced(&mut self, key: u64, delta: i64) {
        if !self.streaming {
            let idx = Self::l0_index(key);
            let entry = unsafe { self.l0.get_unchecked_mut(idx) };
            if entry.key == key {
                entry.delta += delta;
                return;
            }
            self.l0_miss(idx, key, delta);
        } else {
            unsafe {
                (*self.active_bank_ptr).add(key, delta);
            }
        }
    }

    #[inline(always)]
    fn record_unit(&mut self, key: u64, delta: i64) {
        self.ensure_synced_epoch();
        self.record_unit_already_synced(key, delta);
    }

    #[inline(never)]
    fn l0_miss(&mut self, idx: usize, key: u64, delta: i64) {
        let entry = unsafe { self.l0.get_unchecked_mut(idx) };
        let ev_key = entry.key;
        let ev_delta = entry.delta;
        entry.key = key;
        entry.delta = delta;
        if ev_delta != 0 {
            self.miss_streak = self.miss_streak.saturating_add(1);
            unsafe {
                (*self.active_bank_ptr).add(ev_key, ev_delta);
            }
            if self.miss_streak >= 32 {
                self.flush_l0();
                self.streaming = true;
            }
        }
    }

    fn flush_l0(&mut self) {
        let bank = unsafe { &mut *self.active_bank_ptr };
        for e in self.l0.iter_mut() {
            if e.delta != 0 {
                bank.add(e.key, e.delta);
                e.delta = 0;
                e.key = 0;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_epoch(&mut self) {
        if !self.quiescent {
            self.flush_l0();
        }
        unsafe {
            (*self.slot_ptr).active.store(true, Ordering::SeqCst);
            let g = GLOBAL_EPOCH_L0H.0.load(Ordering::SeqCst);
            self.quiescent = false;
            self.local_epoch = g;
            self.active_bank_ptr = (*self.slot_ptr).banks[(g & 1) as usize].get();
            self.miss_streak = 0;
            self.streaming = false;
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
        }
    }

    fn set_quiescent(&mut self) {
        if !self.quiescent {
            self.flush_l0();
        }
        let g = GLOBAL_EPOCH_L0H.0.load(Ordering::Acquire);
        self.quiescent = true;
        self.local_epoch = u64::MAX;
        unsafe {
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*self.slot_ptr).active.store(false, Ordering::Release);
        }
    }
}

struct TlsGuardL0H(Cell<*mut FastLocalL0H>);

impl Drop for TlsGuardL0H {
    fn drop(&mut self) {
        let ptr = self.0.get();
        if !ptr.is_null() {
            let mut local = unsafe { Box::from_raw(ptr) };
            if !local.quiescent {
                local.flush_l0();
            }
            let g = GLOBAL_EPOCH_L0H.0.load(Ordering::Acquire);
            local.slot.ack_epoch.store(g, Ordering::Release);
            local.slot.active.store(false, Ordering::Release);
            local.slot.retired.store(true, Ordering::Release);
            let _ = FAST_LOCAL_L0H.try_with(|c| c.set(core::ptr::null_mut()));
        }
    }
}

thread_local! {
    static FAST_LOCAL_L0H: Cell<*mut FastLocalL0H> = const { Cell::new(core::ptr::null_mut()) };
    static TLS_GUARD_L0H: TlsGuardL0H = const { TlsGuardL0H(Cell::new(core::ptr::null_mut())) };
}

#[cold]
#[inline(never)]
fn init_local_l0h() -> *mut FastLocalL0H {
    let raw = Box::into_raw(FastLocalL0H::new_boxed());
    FAST_LOCAL_L0H.with(|c| c.set(raw));
    TLS_GUARD_L0H.with(|g| g.0.set(raw));
    raw
}

pub fn thread_quiescent_l0_hash() {
    let ptr = FAST_LOCAL_L0H.with(|c| c.get());
    if !ptr.is_null() {
        unsafe { (*ptr).set_quiescent() };
    }
}

unsafe fn drop_box<T>(raw: *mut u8) {
    unsafe { drop(Box::from_raw(raw as *mut ArcBox<T>)) };
}

pub struct L0DeferredHashArc<T> {
    ptr: NonNull<ArcBox<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for L0DeferredHashArc<T> {}
unsafe impl<T: Send + Sync> Sync for L0DeferredHashArc<T> {}

impl<T> L0DeferredHashArc<T> {
    pub fn new(data: T) -> Self {
        let raw = Box::into_raw(Box::new(ArcBox { data }));
        let key = (raw as usize as u64) >> 3;
        {
            let mut map = domain_l0_hash().shards[shard_index(key)]
                .objects
                .lock()
                .unwrap();
            map.insert(
                key,
                ObjectEntry {
                    refcount: 1,
                    drop_fn: drop_box::<T>,
                    zero_since_epoch: None,
                },
            );
        }
        Self {
            ptr: unsafe { NonNull::new_unchecked(raw) },
            _marker: PhantomData,
        }
    }
}

impl<T> Deref for L0DeferredHashArc<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for L0DeferredHashArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        let mut lp = FAST_LOCAL_L0H.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_l0h();
        }
        let key = (self.ptr.as_ptr() as usize as u64) >> 3;
        unsafe { (*lp).record_unit(key, 1) };
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for L0DeferredHashArc<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let mut lp = FAST_LOCAL_L0H.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_l0h();
        }
        let key = (self.ptr.as_ptr() as usize as u64) >> 3;
        unsafe { (*lp).record_unit(key, -1) };
    }
}

/// Wait-free owned atomic wrapper for L0DeferredHashArc (giving the non-algebraic stack
/// the exact same Axis-2 owned atomic load capability for a 100% fair broker comparison!).
pub struct AtomicL0HashArc<T> {
    ptr: AtomicPtr<ArcBox<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for AtomicL0HashArc<T> {}
unsafe impl<T: Send + Sync> Sync for AtomicL0HashArc<T> {}

impl<T> AtomicL0HashArc<T> {
    pub fn from_pointee(data: T) -> Self {
        let md = ManuallyDrop::new(L0DeferredHashArc::new(data));
        Self {
            ptr: AtomicPtr::new(md.ptr.as_ptr()),
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    pub fn load_owned(&self) -> L0DeferredHashArc<T> {
        let mut lp = FAST_LOCAL_L0H.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_l0h();
        }
        unsafe {
            (*lp).ensure_synced_epoch();
            let raw = self.ptr.load(Ordering::Acquire);
            let key = (raw as usize as u64) >> 3;
            (*lp).record_unit_already_synced(key, 1);
            L0DeferredHashArc {
                ptr: NonNull::new_unchecked(raw),
                _marker: PhantomData,
            }
        }
    }

    #[inline]
    pub fn store(&self, new_arc: L0DeferredHashArc<T>) {
        let md = ManuallyDrop::new(new_arc);
        let old = self.ptr.swap(md.ptr.as_ptr(), Ordering::AcqRel);
        drop(L0DeferredHashArc {
            ptr: unsafe { NonNull::new_unchecked(old) },
            _marker: PhantomData,
        });
    }
}

impl<T> Drop for AtomicL0HashArc<T> {
    fn drop(&mut self) {
        let raw = *self.ptr.get_mut();
        if !raw.is_null() {
            drop(L0DeferredHashArc {
                ptr: unsafe { NonNull::new_unchecked(raw) },
                _marker: PhantomData,
            });
        }
    }
}

impl DomainL0Hash {
    pub fn reset_metrics(&self) {
        let mut st = self.settler.lock().unwrap();
        st.peak_epoch_bytes = 0;
        st.total_settle_ns = 0;
        st.timed_epochs = 0;
        st.settle_samples_us.clear();
    }

    pub fn metrics(&self) -> (usize, f64) {
        let st = self.settler.lock().unwrap();
        let avg_us = if st.timed_epochs == 0 {
            0.0
        } else {
            (st.total_settle_ns as f64 / st.timed_epochs as f64) / 1e3
        };
        (st.peak_epoch_bytes, avg_us)
    }

    pub fn detailed_metrics(&self) -> (usize, f64, f64, f64) {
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
        (st.peak_epoch_bytes, avg_us, p99, max)
    }

    pub fn live_objects(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.objects.lock().unwrap().len())
            .sum()
    }

    pub fn settle_epoch(&self) {
        let mut st = self.settler.lock().unwrap();
        let closed_epoch = GLOBAL_EPOCH_L0H.0.load(Ordering::Relaxed);
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        GLOBAL_EPOCH_L0H.0.store(next_epoch, Ordering::SeqCst);

        let slots: Vec<Arc<ThreadSlotL0H>> = self.slots.lock().unwrap().clone();
        for slot in &slots {
            while slot.active.load(Ordering::SeqCst)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                std::hint::spin_loop();
            }
        }

        let t_work = std::time::Instant::now();

        let mut epoch_bytes = 0usize;
        for slot in &slots {
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            epoch_bytes += bank.bytes_allocated();
            if bank.len > 0 {
                for e in &mut bank.entries {
                    if e.0 != 0 {
                        if e.1 != 0 {
                            let mut map = self.shards[shard_index(e.0)].objects.lock().unwrap();
                            if let Some(entry) = map.get_mut(&e.0) {
                                entry.refcount += e.1;
                                if entry.refcount > 0 {
                                    entry.zero_since_epoch = None;
                                } else if entry.refcount == 0 && entry.zero_since_epoch.is_none() {
                                    entry.zero_since_epoch = Some(closed_epoch);
                                    st.quarantine.push((e.0, closed_epoch));
                                }
                            }
                        }
                        *e = (0, 0);
                    }
                }
                bank.len = 0;
            }
        }
        if epoch_bytes > st.peak_epoch_bytes {
            st.peak_epoch_bytes = epoch_bytes;
        }

        {
            let mut locked = self.slots.lock().unwrap();
            locked.retain(|slot| {
                if !slot.retired.load(Ordering::Acquire) {
                    return true;
                }
                let b0 = unsafe { &*slot.banks[0].get() };
                let b1 = unsafe { &*slot.banks[1].get() };
                b0.len > 0 || b1.len > 0
            });
        }

        type FreeItem = (u64, unsafe fn(*mut u8));
        let mut to_free: Vec<FreeItem> = Vec::new();
        let mut still_waiting: Vec<(u64, u64)> = Vec::new();
        for (key, z_ep) in st.quarantine.drain(..) {
            if closed_epoch > z_ep {
                let mut map = self.shards[shard_index(key)].objects.lock().unwrap();
                let should_remove = map
                    .get(&key)
                    .is_some_and(|e| e.refcount == 0 && e.zero_since_epoch == Some(z_ep));
                if should_remove {
                    let removed = map.remove(&key).unwrap();
                    to_free.push((key, removed.drop_fn));
                }
            } else {
                still_waiting.push((key, z_ep));
            }
        }
        st.quarantine = still_waiting;

        for (key, drop_fn) in to_free {
            unsafe { drop_fn((key << 3) as usize as *mut u8) };
        }
        let elapsed_ns = t_work.elapsed().as_nanos() as u64;
        st.total_settle_ns += elapsed_ns;
        st.timed_epochs += 1;
        st.settle_samples_us.push(elapsed_ns as f64 / 1e3);
    }

    pub fn settle_full(&self) {
        self.settle_epoch();
        self.settle_epoch();
        self.settle_epoch();
    }
}
