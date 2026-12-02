//! Checkpoint v1: Exact reproduction of the monolithic Berlekamp-Massey Antimatter Arc<T>
//! over F_{2^64 - 59} with 2K power sums per core, Cantor-Zassenhaus root finding,
//! and Forney's formula.

use crate::field64::{self, Q64};
use std::cell::{Cell, UnsafeCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Maximum net surviving pointer changes per epoch in Checkpoint v1.
pub const K_V1: usize = 16;
pub const TWO_K_V1: usize = 2 * K_V1;

#[repr(C, align(8))]
struct ArcBox<T> {
    data: T,
}

#[repr(align(128))]
struct PowerSumBank {
    s: [u64; TWO_K_V1],
}

impl Default for PowerSumBank {
    fn default() -> Self {
        Self { s: [0u64; TWO_K_V1] }
    }
}

#[repr(align(128))]
struct ThreadSlot {
    banks: [UnsafeCell<PowerSumBank>; 2],
    ack_epoch: AtomicU64,
    active: AtomicBool,
    retired: AtomicBool,
}

unsafe impl Sync for ThreadSlot {}

struct ObjectEntry {
    refcount: i64,
    drop_fn: unsafe fn(*mut u8),
    zero_since_epoch: Option<u64>,
}

struct SettlerState {
    objects: HashMap<u64, ObjectEntry>,
    total_decoded_survivors: u64,
    total_epochs_settled: u64,
    total_reclaimed: u64,
    overflow_count: u64,
}

#[repr(align(128))]
pub struct DomainV1 {
    global_epoch: AtomicU64,
    slots: Mutex<Vec<Arc<ThreadSlot>>>,
    settler: Mutex<SettlerState>,
}

static GLOBAL_DOMAIN_V1: std::sync::OnceLock<DomainV1> = std::sync::OnceLock::new();

pub fn domain_v1() -> &'static DomainV1 {
    GLOBAL_DOMAIN_V1.get_or_init(|| DomainV1 {
        global_epoch: AtomicU64::new(0),
        slots: Mutex::new(Vec::new()),
        settler: Mutex::new(SettlerState {
            objects: HashMap::new(),
            total_decoded_survivors: 0,
            total_epochs_settled: 0,
            total_reclaimed: 0,
            overflow_count: 0,
        }),
    })
}

struct LocalHandle {
    slot: Arc<ThreadSlot>,
    slot_ptr: *const ThreadSlot,
    local_epoch: Cell<u64>,
}

impl LocalHandle {
    fn new() -> Self {
        let dom = domain_v1();
        let mut guard = dom.slots.lock().unwrap();
        let cur_epoch = dom.global_epoch.load(Ordering::SeqCst);
        let slot = Arc::new(ThreadSlot {
            banks: [
                UnsafeCell::new(PowerSumBank::default()),
                UnsafeCell::new(PowerSumBank::default()),
            ],
            ack_epoch: AtomicU64::new(cur_epoch),
            active: AtomicBool::new(true),
            retired: AtomicBool::new(false),
        });
        let slot_ptr = Arc::as_ptr(&slot);
        guard.push(Arc::clone(&slot));
        drop(guard);
        Self {
            slot,
            slot_ptr,
            local_epoch: Cell::new(cur_epoch),
        }
    }

    #[inline(always)]
    fn active_bank(&self) -> *mut PowerSumBank {
        let dom = domain_v1();
        let g = dom.global_epoch.load(Ordering::Relaxed);
        let le = self.local_epoch.get();
        if g != le {
            self.sync_epoch();
        }
        let idx = (self.local_epoch.get() & 1) as usize;
        unsafe { (*self.slot_ptr).banks[idx].get() }
    }

    #[cold]
    #[inline(never)]
    fn sync_epoch(&self) {
        let dom = domain_v1();
        unsafe {
            // Dekker cold-path pairing with settler's SeqCst global_epoch store + active load.
            (*self.slot_ptr).active.store(true, Ordering::SeqCst);
            let g = dom.global_epoch.load(Ordering::SeqCst);
            self.local_epoch.set(g);
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
        }
    }

    fn set_quiescent(&self) {
        let dom = domain_v1();
        let g = dom.global_epoch.load(Ordering::Acquire);
        self.local_epoch.set(u64::MAX);
        unsafe {
            (*self.slot_ptr).ack_epoch.store(g, Ordering::Release);
            (*self.slot_ptr).active.store(false, Ordering::Release);
        }
    }

    fn resume_active(&self) {
        self.sync_epoch();
    }
}

impl Drop for LocalHandle {
    fn drop(&mut self) {
        let g = domain_v1().global_epoch.load(Ordering::Acquire);
        self.slot.ack_epoch.store(g, Ordering::Release);
        self.slot.active.store(false, Ordering::Release);
        self.slot.retired.store(true, Ordering::Release);
    }
}

thread_local! {
    static LOCAL_V1: LocalHandle = LocalHandle::new();
}

pub fn thread_quiescent_v1() {
    LOCAL_V1.with(|h| h.set_quiescent());
}

pub fn thread_active_v1() {
    LOCAL_V1.with(|h| h.resume_active());
}

#[inline(always)]
fn record_clone_v1(ptr_u64: u64) {
    debug_assert!(ptr_u64 < Q64 && ptr_u64 != 0);
    LOCAL_V1.with(|h| {
        let bank = unsafe { &mut *h.active_bank() };
        let mut pm = 1u64;
        for m in 0..TWO_K_V1 {
            bank.s[m] = field64::add_mod(bank.s[m], pm);
            pm = field64::mul_mod(pm, ptr_u64);
        }
    });
}

#[inline(always)]
fn record_drop_v1(ptr_u64: u64) {
    debug_assert!(ptr_u64 < Q64 && ptr_u64 != 0);
    LOCAL_V1.with(|h| {
        let bank = unsafe { &mut *h.active_bank() };
        let mut pm = 1u64;
        for m in 0..TWO_K_V1 {
            bank.s[m] = field64::sub_mod(bank.s[m], pm);
            pm = field64::mul_mod(pm, ptr_u64);
        }
    });
}

unsafe fn drop_box<T>(raw: *mut u8) {
    unsafe {
        drop(Box::from_raw(raw as *mut ArcBox<T>));
    }
}

/// Checkpoint v1 Antimatter Arc<T> (8-byte pointer, zero atomics on clone/drop).
pub struct AntimatterArcV1<T> {
    ptr: NonNull<ArcBox<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Send for AntimatterArcV1<T> {}
unsafe impl<T: Send + Sync> Sync for AntimatterArcV1<T> {}

impl<T> AntimatterArcV1<T> {
    pub fn new(data: T) -> Self {
        let boxed = Box::new(ArcBox { data });
        let raw = Box::into_raw(boxed);
        let ptr_u64 = raw as usize as u64;
        assert!(ptr_u64 < Q64 && ptr_u64 != 0);
        {
            let mut st = domain_v1().settler.lock().unwrap();
            st.objects.insert(
                ptr_u64,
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

impl<T> Deref for AntimatterArcV1<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for AntimatterArcV1<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        record_clone_v1(self.ptr.as_ptr() as usize as u64);
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for AntimatterArcV1<T> {
    #[inline(always)]
    fn drop(&mut self) {
        record_drop_v1(self.ptr.as_ptr() as usize as u64);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SettleStatsV1 {
    pub decoded_survivors: usize,
    pub reclaimed: usize,
    pub live_objects: usize,
    pub overflow: bool,
}

impl DomainV1 {
    /// Advance epoch by 1, wait for all active threads to acknowledge the new epoch,
    /// sum all closed-epoch banks in F_{2^64-59}, run Berlekamp-Massey + Cantor-Zassenhaus
    /// + Forney, update master refcounts, and reclaim objects past 1-epoch quarantine.
    pub fn settle_epoch(&self) -> SettleStatsV1 {
        let mut st = self.settler.lock().unwrap();
        let closed_epoch = self.global_epoch.load(Ordering::Relaxed);
        let next_epoch = closed_epoch + 1;
        let bank_idx = (closed_epoch & 1) as usize;

        // 1. Publish next epoch so workers flip to the opposite bank (SeqCst for Dekker).
        self.global_epoch.store(next_epoch, Ordering::SeqCst);

        // 2. Snapshot thread slots and wait for every active thread to ack next_epoch.
        let slots: Vec<Arc<ThreadSlot>> = self.slots.lock().unwrap().clone();
        for slot in &slots {
            while slot.active.load(Ordering::SeqCst)
                && slot.ack_epoch.load(Ordering::Acquire) < next_epoch
            {
                std::hint::spin_loop();
            }
        }

        // 3. Sum closed_epoch banks across all cores and zero them for reuse.
        let mut total_s = [0u64; TWO_K_V1];
        for slot in &slots {
            let bank = unsafe { &mut *slot.banks[bank_idx].get() };
            for m in 0..TWO_K_V1 {
                if bank.s[m] != 0 {
                    total_s[m] = field64::add_mod(total_s[m], bank.s[m]);
                    bank.s[m] = 0;
                }
            }
        }

        // 4. Prune retired thread slots whose both banks are empty.
        {
            let mut locked = self.slots.lock().unwrap();
            locked.retain(|slot| {
                if !slot.retired.load(Ordering::Acquire) {
                    return true;
                }
                let b0 = unsafe { &*slot.banks[0].get() };
                let b1 = unsafe { &*slot.banks[1].get() };
                b0.s.iter().any(|&x| x != 0) || b1.s.iter().any(|&x| x != 0)
            });
        }

        // 5. Decode surviving (ptr, delta) via Berlekamp-Massey + Cantor-Zassenhaus + Forney.
        let mut overflow = false;
        let mut decoded_count = 0usize;
        match field64::decode_power_sums(&total_s) {
            Some(survivors) => {
                decoded_count = survivors.len();
                st.total_decoded_survivors += decoded_count as u64;
                for (ptr_u64, delta) in survivors {
                    if let Some(entry) = st.objects.get_mut(&ptr_u64) {
                        entry.refcount += delta;
                        if entry.refcount > 0 {
                            entry.zero_since_epoch = None;
                        } else if entry.refcount == 0 && entry.zero_since_epoch.is_none() {
                            entry.zero_since_epoch = Some(closed_epoch);
                        }
                    }
                }
            }
            None => {
                overflow = true;
                st.overflow_count += 1;
            }
        }

        // 6. Reclaim objects that have been at refcount == 0 for at least 1 full quarantine epoch.
        let mut to_free: Vec<(u64, unsafe fn(*mut u8))> = Vec::new();
        for (&ptr_u64, entry) in st.objects.iter() {
            if entry.refcount == 0 {
                if let Some(z_ep) = entry.zero_since_epoch {
                    if closed_epoch >= z_ep + 1 {
                        to_free.push((ptr_u64, entry.drop_fn));
                    }
                }
            }
        }
        let reclaimed = to_free.len();
        for (ptr_u64, drop_fn) in to_free {
            st.objects.remove(&ptr_u64);
            unsafe {
                drop_fn(ptr_u64 as usize as *mut u8);
            }
        }
        st.total_reclaimed += reclaimed as u64;
        st.total_epochs_settled += 1;

        SettleStatsV1 {
            decoded_survivors: decoded_count,
            reclaimed,
            live_objects: st.objects.len(),
            overflow,
        }
    }

    /// Flush 2 epochs so any refcount==0 objects pass the 1-epoch quarantine and are freed.
    pub fn settle_full(&self) -> SettleStatsV1 {
        let _ = self.settle_epoch();
        let _ = self.settle_epoch();
        self.settle_epoch()
    }

    pub fn live_objects(&self) -> usize {
        self.settler.lock().unwrap().objects.len()
    }
}
