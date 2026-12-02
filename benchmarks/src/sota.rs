//! Fair, heavily-optimized implementations of published SOTA owned-handle
//! reference-counting schemes sharing the exact same `const`-TLS and Dekker
//! epoch infrastructure as Spectral Antimatter for apples-to-apples benchmarking:
//!
//! 1. `BiasedArc<T>`: Biased Reference Counting (Choi et al., OOPSLA 2018)
//!    - Owner thread uses non-atomic local counter; non-owner threads use atomic shared counter.
//! 2. `DeferredLogArc<T>`: Log-Based Deferred RC (Deutsch-Bobrow / Levanoni-Petrank / OrcGC)
//!    - Compact 8-byte tagged-pointer append log (`ptr | 1` for clone, `ptr` for drop).
//! 3. `DeferredHashArc<T>`: Per-Thread Open-Addressed FxHash Delta Table Deferred RC
//!    - Zero-SipHash open-addressed SplitMix64 hash map per thread, settled each epoch.

use std::cell::{Cell, UnsafeCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[repr(align(128))]
struct PaddedAtomicU64(AtomicU64);

// ============================================================================
// 1. Biased Reference Counting (Choi et al., OOPSLA 2018)
// ============================================================================

static NEXT_TID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static FAST_TID: Cell<u64> = const { Cell::new(0) };
}

#[inline(always)]
fn current_tid() -> u64 {
    let tid = FAST_TID.with(|c| c.get());
    if tid != 0 {
        return tid;
    }
    init_tid()
}

#[cold]
#[inline(never)]
fn init_tid() -> u64 {
    let tid = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    FAST_TID.with(|c| c.set(tid));
    tid
}

#[repr(C, align(64))]
struct BiasedInner<T> {
    owner_tid: u64,
    biased_rc: UnsafeCell<isize>,
    owner_exited: AtomicBool,
    shared_rc: AtomicIsize,
    data: T,
}

/// Biased Reference Counting (OOPSLA '18): non-atomic refcount for the creating owner
/// thread; atomic shared counter fallback for all non-owner threads.
pub struct BiasedArc<T> {
    ptr: NonNull<BiasedInner<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for BiasedArc<T> {}
unsafe impl<T: Send + Sync> Sync for BiasedArc<T> {}

impl<T> BiasedArc<T> {
    pub fn new(data: T) -> Self {
        let boxed = Box::new(BiasedInner {
            owner_tid: current_tid(),
            biased_rc: UnsafeCell::new(1),
            owner_exited: AtomicBool::new(false),
            shared_rc: AtomicIsize::new(0),
            data,
        });
        Self {
            ptr: unsafe { NonNull::new_unchecked(Box::into_raw(boxed)) },
            _marker: PhantomData,
        }
    }
}

impl<T> Deref for BiasedArc<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for BiasedArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        let inner = unsafe { &*self.ptr.as_ptr() };
        if current_tid() == inner.owner_tid {
            // Fast non-atomic path for the single owner thread!
            unsafe {
                *inner.biased_rc.get() += 1;
            }
        } else {
            // Non-owner threads must use an atomic RMW on the shared cache line.
            inner.shared_rc.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for BiasedArc<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let inner = unsafe { &*self.ptr.as_ptr() };
        if current_tid() == inner.owner_tid {
            let new_biased = unsafe {
                let b = inner.biased_rc.get();
                *b -= 1;
                *b
            };
            if new_biased == 0 {
                // Owner dropped its last reference; check if any non-owner refs remain.
                inner.owner_exited.store(true, Ordering::Release);
                if inner.shared_rc.fetch_add(0, Ordering::AcqRel) == 0 {
                    unsafe {
                        drop(Box::from_raw(self.ptr.as_ptr()));
                    }
                }
            }
        } else {
            let prev = inner.shared_rc.fetch_sub(1, Ordering::Release);
            if prev == 1 && inner.owner_exited.load(Ordering::Acquire) {
                std::sync::atomic::fence(Ordering::Acquire);
                // Re-check owner didn't resurrect; in standard BRC once owner_exited is set
                // owner holds 0 refs and cannot clone again.
                if inner.shared_rc.load(Ordering::Acquire) == 0 {
                    unsafe {
                        drop(Box::from_raw(self.ptr.as_ptr()));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Log-Based Deferred Reference Counting (8-byte tagged pointer append log)
// ============================================================================

static GLOBAL_EPOCH_LOG: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));

#[repr(C, align(8))]
struct BoxedPayload<T> {
    data: T,
}

#[repr(align(128))]
struct LogBank {
    /// Compact 8-byte entries: `(ptr_u64) | 1` = clone (+1), `(ptr_u64)` = drop (-1).
    entries: Vec<u64>,
}

impl Default for LogBank {
    fn default() -> Self {
        Self {
            entries: Vec::with_capacity(4096),
        }
    }
}

#[repr(align(128))]
struct LogSlot {
    banks: [UnsafeCell<LogBank>; 2],
    ack_epoch: AtomicU64,
    active: AtomicBool,
    retired: AtomicBool,
}

unsafe impl Sync for LogSlot {}

struct ObjEntry {
    refcount: i64,
    drop_fn: unsafe fn(*mut u8),
    zero_since_epoch: Option<u64>,
}

struct LogSettlerState {
    objects: HashMap<u64, ObjEntry>,
    peak_epoch_bytes: usize,
    total_settle_ns: u64,
    total_epochs: u64,
}

pub struct DomainLog {
    slots: Mutex<Vec<Arc<LogSlot>>>,
    settler: Mutex<LogSettlerState>,
}

static GLOBAL_DOMAIN_LOG: OnceLock<DomainLog> = OnceLock::new();

pub fn domain_log() -> &'static DomainLog {
    GLOBAL_DOMAIN_LOG.get_or_init(|| DomainLog {
        slots: Mutex::new(Vec::new()),
        settler: Mutex::new(LogSettlerState {
            objects: HashMap::new(),
            peak_epoch_bytes: 0,
            total_settle_ns: 0,
            total_epochs: 0,
        }),
    })
}

#[repr(C, align(128))]
struct FastLocalLog {
    local_epoch: u64,
    active_bank_ptr: *mut LogBank,
    slot_ptr: *const LogSlot,
    slot: Arc<LogSlot>,
}

impl FastLocalLog {
    fn new_boxed() -> Box<Self> {
        let dom = domain_log();
        let mut guard = dom.slots.lock().unwrap();
        let cur_epoch = GLOBAL_EPOCH_LOG.0.load(Ordering::SeqCst);
        let slot = Arc::new(LogSlot {
            banks: [
                UnsafeCell::new(LogBank::default()),
                UnsafeCell::new(LogBank::default()),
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
            slot,
        })
    }

    #[inline(always)]
    fn push(&mut self, tagged: u64) {
        let g = GLOBAL_EPOCH_LOG.0.load(Ordering::Relaxed);
        if g != self.local_epoch {
            self.sync_epoch();
        }
        unsafe {
            (*self.active_bank_ptr).entries.push(tagged);
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_epoch(&mut self) {
        unsafe {
            (*self.slot_ptr).active.store(true, Ordering::SeqCst);
            let g = GLOBAL_EPOCH_LOG.0.load(Ordering::SeqCst);
            self.local_epoch = g;
            self.active_bank_ptr = (*self.slot_ptr).banks[(g & 1) as usize].get();
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
        }
    }

    fn set_quiescent(&mut self) {
        let g = GLOBAL_EPOCH_LOG.0.load(Ordering::Acquire);
        self.local_epoch = u64::MAX;
        unsafe {
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*self.slot_ptr).active.store(false, Ordering::Release);
        }
    }
}

struct LogGuard(Cell<*mut FastLocalLog>);

impl Drop for LogGuard {
    fn drop(&mut self) {
        let ptr = self.0.get();
        if !ptr.is_null() {
            let local = unsafe { Box::from_raw(ptr) };
            let g = GLOBAL_EPOCH_LOG.0.load(Ordering::Acquire);
            local.slot.ack_epoch.store(g, Ordering::Release);
            local.slot.active.store(false, Ordering::Release);
            local.slot.retired.store(true, Ordering::Release);
            let _ = FAST_LOCAL_LOG.try_with(|c| c.set(core::ptr::null_mut()));
        }
    }
}

thread_local! {
    static FAST_LOCAL_LOG: Cell<*mut FastLocalLog> = const { Cell::new(core::ptr::null_mut()) };
    static LOG_GUARD: LogGuard = const { LogGuard(Cell::new(core::ptr::null_mut())) };
}

#[cold]
#[inline(never)]
fn init_local_log() -> *mut FastLocalLog {
    let raw = Box::into_raw(FastLocalLog::new_boxed());
    FAST_LOCAL_LOG.with(|c| c.set(raw));
    LOG_GUARD.with(|g| g.0.set(raw));
    raw
}

pub fn thread_quiescent_log() {
    let ptr = FAST_LOCAL_LOG.with(|c| c.get());
    if !ptr.is_null() {
        unsafe { (*ptr).set_quiescent() };
    }
}

unsafe fn drop_payload_box<T>(raw: *mut u8) {
    unsafe { drop(Box::from_raw(raw as *mut BoxedPayload<T>)) };
}

pub struct DeferredLogArc<T> {
    ptr: NonNull<BoxedPayload<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for DeferredLogArc<T> {}
unsafe impl<T: Send + Sync> Sync for DeferredLogArc<T> {}

impl<T> DeferredLogArc<T> {
    pub fn new(data: T) -> Self {
        let raw = Box::into_raw(Box::new(BoxedPayload { data }));
        let ptr_u64 = raw as usize as u64;
        debug_assert!((ptr_u64 & 7) == 0);
        {
            let mut st = domain_log().settler.lock().unwrap();
            st.objects.insert(
                ptr_u64,
                ObjEntry {
                    refcount: 1,
                    drop_fn: drop_payload_box::<T>,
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

impl<T> Deref for DeferredLogArc<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for DeferredLogArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        let mut lp = FAST_LOCAL_LOG.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_log();
        }
        unsafe { (*lp).push((self.ptr.as_ptr() as usize as u64) | 1) };
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for DeferredLogArc<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let mut lp = FAST_LOCAL_LOG.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_log();
        }
        unsafe { (*lp).push(self.ptr.as_ptr() as usize as u64) };
    }
}

impl DomainLog {
    pub fn reset_metrics(&self) {
        let mut st = self.settler.lock().unwrap();
        st.peak_epoch_bytes = 0;
        st.total_settle_ns = 0;
        st.total_epochs = 0;
    }

    pub fn metrics(&self) -> (usize, f64) {
        let st = self.settler.lock().unwrap();
        let avg_us = if st.total_epochs == 0 {
            0.0
        } else {
            (st.total_settle_ns as f64 / st.total_epochs as f64) / 1e3
        };
        (st.peak_epoch_bytes, avg_us)
    }

    pub fn settle_epoch(&self) {
        let t0 = std::time::Instant::now();
        let mut st = self.settler.lock().unwrap();
        let closed_epoch = GLOBAL_EPOCH_LOG.0.load(Ordering::Relaxed);
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        GLOBAL_EPOCH_LOG.0.store(next_epoch, Ordering::SeqCst);

        let slots: Vec<Arc<LogSlot>> = self.slots.lock().unwrap().clone();
        for slot in &slots {
            while slot.active.load(Ordering::SeqCst)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                std::hint::spin_loop();
            }
        }

        let mut epoch_bytes = 0usize;
        for slot in &slots {
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            epoch_bytes += bank.entries.len() * 8;
            for &tagged in &bank.entries {
                let is_clone = (tagged & 1) != 0;
                let ptr_u64 = tagged & !1u64;
                if let Some(entry) = st.objects.get_mut(&ptr_u64) {
                    entry.refcount += if is_clone { 1 } else { -1 };
                    if entry.refcount > 0 {
                        entry.zero_since_epoch = None;
                    } else if entry.refcount == 0 && entry.zero_since_epoch.is_none() {
                        entry.zero_since_epoch = Some(closed_epoch);
                    }
                }
            }
            bank.entries.clear();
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
                !b0.entries.is_empty() || !b1.entries.is_empty()
            });
        }

        let mut to_free = Vec::new();
        for (&ptr_u64, entry) in st.objects.iter() {
            if entry.refcount == 0 {
                if let Some(z_ep) = entry.zero_since_epoch {
                    if closed_epoch >= z_ep + 1 {
                        to_free.push((ptr_u64, entry.drop_fn));
                    }
                }
            }
        }
        for (ptr_u64, drop_fn) in to_free {
            st.objects.remove(&ptr_u64);
            unsafe { drop_fn(ptr_u64 as usize as *mut u8) };
        }
        st.total_settle_ns += t0.elapsed().as_nanos() as u64;
        st.total_epochs += 1;
    }

    pub fn settle_full(&self) {
        self.settle_epoch();
        self.settle_epoch();
        self.settle_epoch();
    }

    pub fn live_objects(&self) -> usize {
        self.settler.lock().unwrap().objects.len()
    }
}

// ============================================================================
// 3. Per-Thread Fast Open-Addressed FxHash Delta Table Deferred RC
// ============================================================================

static GLOBAL_EPOCH_HASH: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));

#[repr(align(128))]
struct FxDeltaBank {
    entries: Vec<(u64, i64)>, // (ptr_u64, delta), 0 = empty
    len: usize,
    mask: usize,
}

impl Default for FxDeltaBank {
    fn default() -> Self {
        let cap = 256;
        Self {
            entries: vec![(0, 0); cap],
            len: 0,
            mask: cap - 1,
        }
    }
}

impl FxDeltaBank {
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
struct HashSlot {
    banks: [UnsafeCell<FxDeltaBank>; 2],
    ack_epoch: AtomicU64,
    active: AtomicBool,
    retired: AtomicBool,
}

unsafe impl Sync for HashSlot {}

struct HashSettlerState {
    objects: HashMap<u64, ObjEntry>,
    peak_epoch_bytes: usize,
    total_settle_ns: u64,
    total_epochs: u64,
}

pub struct DomainHash {
    slots: Mutex<Vec<Arc<HashSlot>>>,
    settler: Mutex<HashSettlerState>,
}

static GLOBAL_DOMAIN_HASH: OnceLock<DomainHash> = OnceLock::new();

pub fn domain_hash() -> &'static DomainHash {
    GLOBAL_DOMAIN_HASH.get_or_init(|| DomainHash {
        slots: Mutex::new(Vec::new()),
        settler: Mutex::new(HashSettlerState {
            objects: HashMap::new(),
            peak_epoch_bytes: 0,
            total_settle_ns: 0,
            total_epochs: 0,
        }),
    })
}

#[repr(C, align(128))]
struct FastLocalHash {
    local_epoch: u64,
    active_bank_ptr: *mut FxDeltaBank,
    slot_ptr: *const HashSlot,
    slot: Arc<HashSlot>,
}

impl FastLocalHash {
    fn new_boxed() -> Box<Self> {
        let dom = domain_hash();
        let mut guard = dom.slots.lock().unwrap();
        let cur_epoch = GLOBAL_EPOCH_HASH.0.load(Ordering::SeqCst);
        let slot = Arc::new(HashSlot {
            banks: [
                UnsafeCell::new(FxDeltaBank::default()),
                UnsafeCell::new(FxDeltaBank::default()),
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
            slot,
        })
    }

    #[inline(always)]
    fn add(&mut self, ptr_u64: u64, delta: i64) {
        let g = GLOBAL_EPOCH_HASH.0.load(Ordering::Relaxed);
        if g != self.local_epoch {
            self.sync_epoch();
        }
        unsafe { (*self.active_bank_ptr).add(ptr_u64, delta) };
    }

    #[cold]
    #[inline(never)]
    fn sync_epoch(&mut self) {
        unsafe {
            (*self.slot_ptr).active.store(true, Ordering::SeqCst);
            let g = GLOBAL_EPOCH_HASH.0.load(Ordering::SeqCst);
            self.local_epoch = g;
            self.active_bank_ptr = (*self.slot_ptr).banks[(g & 1) as usize].get();
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
        }
    }

    fn set_quiescent(&mut self) {
        let g = GLOBAL_EPOCH_HASH.0.load(Ordering::Acquire);
        self.local_epoch = u64::MAX;
        unsafe {
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*self.slot_ptr).active.store(false, Ordering::Release);
        }
    }
}

struct HashGuard(Cell<*mut FastLocalHash>);

impl Drop for HashGuard {
    fn drop(&mut self) {
        let ptr = self.0.get();
        if !ptr.is_null() {
            let local = unsafe { Box::from_raw(ptr) };
            let g = GLOBAL_EPOCH_HASH.0.load(Ordering::Acquire);
            local.slot.ack_epoch.store(g, Ordering::Release);
            local.slot.active.store(false, Ordering::Release);
            local.slot.retired.store(true, Ordering::Release);
            let _ = FAST_LOCAL_HASH.try_with(|c| c.set(core::ptr::null_mut()));
        }
    }
}

thread_local! {
    static FAST_LOCAL_HASH: Cell<*mut FastLocalHash> = const { Cell::new(core::ptr::null_mut()) };
    static HASH_GUARD: HashGuard = const { HashGuard(Cell::new(core::ptr::null_mut())) };
}

#[cold]
#[inline(never)]
fn init_local_hash() -> *mut FastLocalHash {
    let raw = Box::into_raw(FastLocalHash::new_boxed());
    FAST_LOCAL_HASH.with(|c| c.set(raw));
    HASH_GUARD.with(|g| g.0.set(raw));
    raw
}

pub fn thread_quiescent_hash() {
    let ptr = FAST_LOCAL_HASH.with(|c| c.get());
    if !ptr.is_null() {
        unsafe { (*ptr).set_quiescent() };
    }
}

pub struct DeferredHashArc<T> {
    ptr: NonNull<BoxedPayload<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for DeferredHashArc<T> {}
unsafe impl<T: Send + Sync> Sync for DeferredHashArc<T> {}

impl<T> DeferredHashArc<T> {
    pub fn new(data: T) -> Self {
        let raw = Box::into_raw(Box::new(BoxedPayload { data }));
        let ptr_u64 = raw as usize as u64;
        {
            let mut st = domain_hash().settler.lock().unwrap();
            st.objects.insert(
                ptr_u64,
                ObjEntry {
                    refcount: 1,
                    drop_fn: drop_payload_box::<T>,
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

impl<T> Deref for DeferredHashArc<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for DeferredHashArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        let mut lp = FAST_LOCAL_HASH.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_hash();
        }
        unsafe { (*lp).add(self.ptr.as_ptr() as usize as u64, 1) };
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for DeferredHashArc<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let mut lp = FAST_LOCAL_HASH.with(|c| c.get());
        if lp.is_null() {
            lp = init_local_hash();
        }
        unsafe { (*lp).add(self.ptr.as_ptr() as usize as u64, -1) };
    }
}

impl DomainHash {
    pub fn reset_metrics(&self) {
        let mut st = self.settler.lock().unwrap();
        st.peak_epoch_bytes = 0;
        st.total_settle_ns = 0;
        st.total_epochs = 0;
    }

    pub fn metrics(&self) -> (usize, f64) {
        let st = self.settler.lock().unwrap();
        let avg_us = if st.total_epochs == 0 {
            0.0
        } else {
            (st.total_settle_ns as f64 / st.total_epochs as f64) / 1e3
        };
        (st.peak_epoch_bytes, avg_us)
    }

    pub fn settle_epoch(&self) {
        let t0 = std::time::Instant::now();
        let mut st = self.settler.lock().unwrap();
        let closed_epoch = GLOBAL_EPOCH_HASH.0.load(Ordering::Relaxed);
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        GLOBAL_EPOCH_HASH.0.store(next_epoch, Ordering::SeqCst);

        let slots: Vec<Arc<HashSlot>> = self.slots.lock().unwrap().clone();
        for slot in &slots {
            while slot.active.load(Ordering::SeqCst)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                std::hint::spin_loop();
            }
        }

        let mut epoch_bytes = 0usize;
        for slot in &slots {
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            epoch_bytes += bank.bytes_allocated();
            if bank.len > 0 {
                for e in &mut bank.entries {
                    if e.0 != 0 {
                        if e.1 != 0 {
                            if let Some(entry) = st.objects.get_mut(&e.0) {
                                entry.refcount += e.1;
                                if entry.refcount > 0 {
                                    entry.zero_since_epoch = None;
                                } else if entry.refcount == 0 && entry.zero_since_epoch.is_none() {
                                    entry.zero_since_epoch = Some(closed_epoch);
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

        let mut to_free = Vec::new();
        for (&ptr_u64, entry) in st.objects.iter() {
            if entry.refcount == 0 {
                if let Some(z_ep) = entry.zero_since_epoch {
                    if closed_epoch >= z_ep + 1 {
                        to_free.push((ptr_u64, entry.drop_fn));
                    }
                }
            }
        }
        for (ptr_u64, drop_fn) in to_free {
            st.objects.remove(&ptr_u64);
            unsafe { drop_fn(ptr_u64 as usize as *mut u8) };
        }
        st.total_settle_ns += t0.elapsed().as_nanos() as u64;
        st.total_epochs += 1;
    }

    pub fn settle_full(&self) {
        self.settle_epoch();
        self.settle_epoch();
        self.settle_epoch();
    }

    pub fn live_objects(&self) -> usize {
        self.settler.lock().unwrap().objects.len()
    }
}
