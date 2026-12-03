//! Lock-free 2-level segmented slab metadata directory for O(1) object lookup and zero-HashMap
//! thread-local bump/recycle ID allocation.

use crate::field31::Q31;
use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

pub(crate) const SEG_BITS: usize = 15;
pub(crate) const SEG_SIZE: usize = 1 << SEG_BITS;
pub(crate) const SEG_MASK: usize = SEG_SIZE - 1;
pub(crate) const MAX_SEGS: usize = 1 << (31 - SEG_BITS);
pub(crate) const ID_BATCH_SIZE: u32 = 4096;

/// Bit 63 of [`MetaSlot::state`]: `1` when the slot holds a live allocation.
/// Bits `0..=62` store `0` when unquarantined, or `closed_epoch + 1` when quarantined.
pub(crate) const ALIVE_BIT: u64 = 1u64 << 63;

#[repr(align(128))]
pub(crate) struct PaddedAtomicU32(pub(crate) AtomicU32);

/// Next bump-allocated block index (allocated in multiples of `ID_BATCH_SIZE`).
/// ID 0 is reserved as an empty sentinel.
pub(crate) static NEXT_ID_BLOCK: PaddedAtomicU32 = PaddedAtomicU32(AtomicU32::new(0));

/// Cold per-object metadata slot indexed directly by 31-bit object ID.
///
/// Exactly 32 bytes (2 slots per 64-byte cache line, zero split cache lines) and valid
/// when all-zero-initialized (`refcount = 0`, `raw_ptr = null`, `drop_fn = None`, `state = 0`).
#[repr(C)]
pub(crate) struct MetaSlot {
    pub(crate) refcount: UnsafeCell<i64>,
    pub(crate) raw_ptr: UnsafeCell<*mut u8>,
    pub(crate) drop_fn: UnsafeCell<Option<unsafe fn(*mut u8)>>,
    pub(crate) state: AtomicU64,
}

const _: () = {
    assert!(core::mem::size_of::<MetaSlot>() == 32);
    assert!(SEG_SIZE % (ID_BATCH_SIZE as usize) == 0);
};

// SAFETY: Access to the `UnsafeCell` fields is synchronized via:
// 1. Writer initializes fields before publishing `state.store(ALIVE_BIT, Release)`.
// 2. Settler only reads/mutates fields under `settler` Mutex AFTER observing `ALIVE_BIT`
//    with `Acquire` and establishing Happens-Before with all threads via the epoch barrier.
// 3. `id` is only recycled after `state.store(0, Release)` and 1-epoch quarantine.
unsafe impl Sync for MetaSlot {}

#[repr(transparent)]
pub(crate) struct MetaSegment {
    pub(crate) slots: [MetaSlot; SEG_SIZE],
}

impl MetaSegment {
    fn new_boxed() -> Box<Self> {
        let layout = Layout::new::<Self>();
        // SAFETY: `Self` is non-ZST, `#[repr(transparent)]` over `[MetaSlot; SEG_SIZE]`, and
        // every field of `MetaSlot` (`i64`, `*mut u8`, `Option<fn(*mut u8)>`, `AtomicU64`) has
        // all-zero as a valid initial representation with zero padding bytes.
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: `raw` was allocated from the global allocator with `Layout::new::<Self>()`.
        unsafe { Box::from_raw(raw.cast::<Self>()) }
    }
}

/// Global wait-free 2-level segment directory (static BSS, zero heap until touched).
pub(crate) static SEGMENTS: [AtomicPtr<MetaSegment>; MAX_SEGS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_SEGS];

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
    // Using `addr_of!((*seg).slots)` preserves full array provenance under Tree Borrows.
    Some(unsafe { core::ptr::addr_of!((*seg).slots).cast::<MetaSlot>().add(off) })
}

#[inline(always)]
pub(crate) fn is_id_alive(id: u32) -> bool {
    match meta_slot_ptr(id) {
        // SAFETY: `meta_slot_ptr` returns a valid pointer into an allocated `MetaSegment`.
        Some(ptr) => (unsafe { (*ptr).state.load(Ordering::Acquire) } & ALIVE_BIT) != 0,
        None => false,
    }
}

/// Collects all currently live object IDs whose bipartite buckets `(h1, h2)` both lie in the
/// residual non-zero bucket mask `is_residual` (capped at `max_candidates`).
///
/// Used ONLY on the rare cold fallback when Degree-2 peeling encounters a sub-threshold
/// birthday-paradox parallel triple edge or tiny `K_{3,3}` 3-core.
#[cold]
#[inline(never)]
pub(crate) fn collect_live_ids_in_residual(
    is_residual: &[bool],
    half_mask: usize,
    half: usize,
    max_candidates: usize,
) -> Option<Vec<u32>> {
    let max_id = NEXT_ID_BLOCK.0.load(Ordering::Acquire) as usize;
    let max_segs = max_id.div_ceil(SEG_SIZE).min(SEGMENTS.len());
    let mut out = Vec::new();
    for (seg_idx, seg_slot) in SEGMENTS[..max_segs].iter().enumerate() {
        let seg = seg_slot.load(Ordering::Acquire);
        if seg.is_null() {
            continue;
        }
        // SAFETY: `seg` is a live `MetaSegment` pointer.
        let slots_ptr = unsafe { core::ptr::addr_of!((*seg).slots).cast::<MetaSlot>() };
        let base_id = seg_idx << SEG_BITS;
        let end = max_id.saturating_sub(base_id).min(SEG_SIZE);
        for off in 0..end {
            // SAFETY: `off < end <= SEG_SIZE`, so `slots_ptr.add(off)` is in-bounds of `seg`.
            let s = unsafe { &*slots_ptr.add(off) };
            if (s.state.load(Ordering::Acquire) & ALIVE_BIT) != 0 {
                let id = (base_id + off) as u32;
                if id == 0 {
                    continue;
                }
                let (h1, h2) = crate::field31::bipartite_hashes(id, half_mask, half);
                if is_residual[h1] && is_residual[h2] {
                    out.push(id);
                    if out.len() > max_candidates {
                        return None;
                    }
                }
            }
        }
    }
    Some(out)
}

/// Counts exact live objects across allocated segments.
pub(crate) fn count_live_objects() -> usize {
    let max_id = NEXT_ID_BLOCK.0.load(Ordering::Acquire) as usize;
    let max_segs = max_id.div_ceil(SEG_SIZE).min(SEGMENTS.len());
    let mut count = 0usize;
    for (seg_idx, seg_slot) in SEGMENTS[..max_segs].iter().enumerate() {
        let seg = seg_slot.load(Ordering::Acquire);
        if !seg.is_null() {
            // SAFETY: `seg` is a live `MetaSegment` pointer; indexing element-by-element via raw
            // pointer avoids creating a 1 MB `&[MetaSlot; SEG_SIZE]` reborrow over untouched slots.
            let slots_ptr = unsafe { core::ptr::addr_of!((*seg).slots).cast::<MetaSlot>() };
            let base_id = seg_idx << SEG_BITS;
            let end = max_id.saturating_sub(base_id).min(SEG_SIZE);
            for off in 0..end {
                // SAFETY: `off < end <= SEG_SIZE`.
                let s = unsafe { &*slots_ptr.add(off) };
                if (s.state.load(Ordering::Acquire) & ALIVE_BIT) != 0 {
                    count += 1;
                }
            }
        }
    }
    count
}

/// Releases all allocated segments when zero objects and zero worker threads are active.
/// Intended exclusively for Miri full-leak-check test teardown.
#[cfg(miri)]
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
