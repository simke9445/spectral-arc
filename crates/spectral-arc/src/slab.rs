//! Lock-free 2-level segmented slab metadata directory for O(1) object lookup and zero-HashMap
//! thread-local bump/recycle ID allocation.

use crate::field31::Q31;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

/// Under Miri we use smaller segments (256 slots) so Miri completes in milliseconds while
/// exercising multi-segment allocation, recycling, and full leak checks identically.
#[cfg(miri)]
pub(crate) const SEG_BITS: usize = 8;
#[cfg(not(miri))]
pub(crate) const SEG_BITS: usize = 15;

pub(crate) const SEG_SIZE: usize = 1 << SEG_BITS;
pub(crate) const SEG_MASK: usize = SEG_SIZE - 1;
#[cfg(not(miri))]
pub(crate) const MAX_SEGS: usize = 1 << (31 - SEG_BITS);

#[cfg(miri)]
pub(crate) const ID_BATCH_SIZE: u32 = 32;
#[cfg(not(miri))]
pub(crate) const ID_BATCH_SIZE: u32 = 1024;

#[repr(align(128))]
pub(crate) struct PaddedAtomicU32(pub(crate) AtomicU32);

/// Next bump-allocated block index (allocated in multiples of `ID_BATCH_SIZE`).
/// ID 0 is reserved as an empty sentinel.
pub(crate) static NEXT_ID_BLOCK: PaddedAtomicU32 = PaddedAtomicU32(AtomicU32::new(0));

/// Cold per-object metadata slot indexed directly by 31-bit object ID.
#[repr(C)]
pub(crate) struct MetaSlot {
    pub(crate) refcount: UnsafeCell<i64>,
    pub(crate) raw_ptr: UnsafeCell<*mut u8>,
    pub(crate) drop_fn: UnsafeCell<unsafe fn(*mut u8)>,
    pub(crate) zero_since_epoch: UnsafeCell<u64>,
    pub(crate) alive: AtomicBool,
}

// SAFETY: Access to the `UnsafeCell` fields is synchronized via:
// 1. Writer initializes fields before publishing `alive.store(true, Release)`.
// 2. Settler only reads/mutates fields under `settler` Mutex AFTER `alive.load(Acquire)`
//    and after establishing Happens-Before with all threads via the epoch barrier.
// 3. `id` is only recycled after `alive.store(false, Release)` and 1-epoch quarantine.
unsafe impl Sync for MetaSlot {}

unsafe fn noop_drop(_: *mut u8) {}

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

pub(crate) struct MetaSegment {
    pub(crate) slots: Box<[MetaSlot; SEG_SIZE]>,
}

impl MetaSegment {
    fn new_boxed() -> Box<Self> {
        let mut vec = Vec::with_capacity(SEG_SIZE);
        for _ in 0..SEG_SIZE {
            vec.push(MetaSlot::default());
        }
        let boxed_slice = vec.into_boxed_slice();
        let slots: Box<[MetaSlot; SEG_SIZE]> = boxed_slice
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact SEG_SIZE length"));
        Box::new(Self { slots })
    }
}

/// Global wait-free 2-level segment directory (static BSS, zero heap until touched).
#[cfg(not(miri))]
pub(crate) static SEGMENTS: [AtomicPtr<MetaSegment>; MAX_SEGS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_SEGS];

/// Smaller static array under Miri (1024 segments * 256 slots = 262,144 IDs) to avoid
/// allocating an 8M-entry static BSS array in the interpreter.
#[cfg(miri)]
pub(crate) const MIRI_MAX_SEGS: usize = 1024;
#[cfg(miri)]
pub(crate) static SEGMENTS: [AtomicPtr<MetaSegment>; MIRI_MAX_SEGS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MIRI_MAX_SEGS];

#[inline(always)]
pub(crate) fn get_or_alloc_segment(seg_idx: usize) -> *const MetaSegment {
    let ptr = SEGMENTS[seg_idx].load(Ordering::Acquire);
    if !ptr.is_null() {
        return ptr;
    }
    alloc_segment_cold(seg_idx)
}

#[cold]
#[inline(never)]
fn alloc_segment_cold(seg_idx: usize) -> *const MetaSegment {
    let new_raw = Box::into_raw(MetaSegment::new_boxed());
    match SEGMENTS[seg_idx].compare_exchange(
        core::ptr::null_mut(),
        new_raw,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => new_raw,
        Err(existing) => {
            // SAFETY: `new_raw` was never published because CAS failed.
            unsafe { drop(Box::from_raw(new_raw)) };
            existing
        }
    }
}

#[inline(always)]
pub(crate) fn meta_slot_ptr(id: u32) -> Option<*const MetaSlot> {
    if id == 0 || id >= Q31 {
        return None;
    }
    let seg_idx = (id as usize) >> SEG_BITS;
    if seg_idx >= SEGMENTS.len() {
        return None;
    }
    let seg = SEGMENTS[seg_idx].load(Ordering::Acquire);
    if seg.is_null() {
        return None;
    }
    let off = (id as usize) & SEG_MASK;
    // SAFETY: `seg` is non-null, validly allocated for `SEG_SIZE` slots, and `off < SEG_SIZE`.
    Some(unsafe { (*seg).slots.as_ptr().add(off) })
}

#[inline(always)]
pub(crate) fn is_id_alive(id: u32) -> bool {
    match meta_slot_ptr(id) {
        // SAFETY: `meta_slot_ptr` returns a valid pointer into an allocated `MetaSegment`.
        Some(ptr) => unsafe { (*ptr).alive.load(Ordering::Acquire) },
        None => false,
    }
}

/// Counts exact live objects across allocated segments.
pub(crate) fn count_live_objects() -> usize {
    let max_id = NEXT_ID_BLOCK.0.load(Ordering::Acquire) as usize;
    let max_segs = max_id.div_ceil(SEG_SIZE).min(SEGMENTS.len());
    let mut count = 0usize;
    for seg_slot in &SEGMENTS[..max_segs] {
        let seg = seg_slot.load(Ordering::Acquire);
        if !seg.is_null() {
            // SAFETY: `seg` is a live `MetaSegment` pointer.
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

/// Releases all allocated segments when zero objects and zero worker threads are active.
/// Intended exclusively for Miri full-leak-check test teardown.
#[doc(hidden)]
pub unsafe fn reset_slab_for_miri_teardown() {
    assert_eq!(
        count_live_objects(),
        0,
        "cannot reset slab while objects are still live"
    );
    let max_id = NEXT_ID_BLOCK.0.swap(0, Ordering::SeqCst) as usize;
    let max_segs = max_id.div_ceil(SEG_SIZE).min(SEGMENTS.len());
    for seg_slot in &SEGMENTS[..max_segs] {
        let raw = seg_slot.swap(core::ptr::null_mut(), Ordering::SeqCst);
        if !raw.is_null() {
            // SAFETY: Caller guarantees no worker threads hold cached segment pointers.
            unsafe { drop(Box::from_raw(raw)) };
        }
    }
}
