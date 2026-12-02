//! [`SpectralArc<T>`]: 8-byte zero-atomic, constant-L1-space concurrent smart pointer.

use crate::epoch::{self, BoxMeta};
use std::borrow::Borrow;
use std::cmp::Ordering as CmpOrdering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;

/// Heap allocation header holding precomputed $\mathbb{F}_{2^{31}-1}$ Newton power sums
/// and pre-shifted bipartite bucket byte offsets directly ahead of `T`.
///
/// Precomputing `meta` once in [`SpectralArc::new`] removes all hashing, modular squaring/cubing,
/// and GPR→SIMD cross-domain moves from the Mode 1 `clone()` / `drop()` / `load_owned()` hot paths.
#[repr(C)]
pub(crate) struct ArcBox<T> {
    pub(crate) meta: BoxMeta,
    pub(crate) data: T,
}

unsafe fn drop_box<T>(raw: *mut u8) {
    // SAFETY: `raw` was produced by `Box::into_raw(Box::new(ArcBox<T>))` and is dropped once
    // after the 1-epoch quarantine guarantees no remaining live references exist.
    unsafe { drop(Box::from_raw(raw.cast::<ArcBox<T>>())) };
}

/// An 8-byte, lock-free, reference-counted smart pointer with zero atomic RMWs,
/// zero memory fences, and fixed 32 KB L1-resident per-core state on `clone()` and `drop()`.
///
/// Reclamation happens asynchronously at epoch boundaries ([`crate::settle_epoch`] or via
/// [`crate::spawn_settler`]) after a 1-epoch quarantine.
pub struct SpectralArc<T> {
    pub(crate) ptr: NonNull<ArcBox<T>>,
    _marker: PhantomData<T>,
}

// SAFETY: `SpectralArc<T>` grants shared immutable access (`&T`) across threads and may drop `T`
// on the settler thread, matching `std::sync::Arc<T>` bounds (`T: Send + Sync`).
unsafe impl<T: Send + Sync> Send for SpectralArc<T> {}
unsafe impl<T: Send + Sync> Sync for SpectralArc<T> {}

impl<T> SpectralArc<T> {
    /// Allocates a new `SpectralArc<T>` using a lock-free thread-local bump/recycle slab ID.
    #[inline]
    pub fn new(data: T) -> Self {
        let (id, slot_ptr) = epoch::alloc_id_and_slot();
        let meta = epoch::precompute_box_meta(id);
        let raw = Box::into_raw(Box::new(ArcBox { meta, data }));
        // SAFETY: `slot_ptr` is exclusively reserved by `id` until `alive.store(true, Release)`.
        unsafe {
            let slot = &*slot_ptr;
            *slot.refcount.get() = 1;
            *slot.raw_ptr.get() = raw.cast::<u8>();
            *slot.drop_fn.get() = drop_box::<T>;
            *slot.zero_since_epoch.get() = u64::MAX;
            slot.alive.store(true, Ordering::Release);
        }
        Self {
            // SAFETY: `Box::into_raw` always returns a non-null pointer.
            ptr: unsafe { NonNull::new_unchecked(raw) },
            _marker: PhantomData,
        }
    }

    /// Constructs a `SpectralArc<T>` from a valid non-null `ArcBox<T>` pointer whose
    /// reference count has already been accounted for.
    #[inline(always)]
    pub(crate) unsafe fn from_raw_box(raw: *mut ArcBox<T>) -> Self {
        Self {
            // SAFETY: Caller guarantees `raw` is a valid non-null `ArcBox<T>`.
            ptr: unsafe { NonNull::new_unchecked(raw) },
            _marker: PhantomData,
        }
    }

    /// Returns the immutable 31-bit compressed slab identifier of this allocation.
    #[inline(always)]
    pub fn id(&self) -> u32 {
        // SAFETY: `self.ptr` is valid for the lifetime of this `SpectralArc`.
        unsafe { (*self.ptr.as_ptr()).meta.powers[1] }
    }

    /// Returns `true` if two `SpectralArc`s point to the exact same heap allocation.
    #[inline(always)]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    /// Returns the raw pointer to the inner value `T`.
    #[inline(always)]
    pub fn as_ptr(this: &Self) -> *const T {
        // SAFETY: `this.ptr` points to a valid `ArcBox<T>`.
        unsafe { core::ptr::addr_of!((*this.ptr.as_ptr()).data) }
    }
}

impl<T> Deref for SpectralArc<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: `self.ptr` points to a live, immutable `ArcBox<T>`.
        unsafe { &(*self.ptr.as_ptr()).data }
    }
}

impl<T> Clone for SpectralArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        // SAFETY: `meta` is the first field (`#[repr(C)]`, offset 0) of a live `ArcBox<T>`.
        let meta_ptr = self.ptr.as_ptr().cast::<BoxMeta>();
        epoch::record_unit_fast::<true>(meta_ptr);
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for SpectralArc<T> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `meta` is the first field (`#[repr(C)]`, offset 0) of a live `ArcBox<T>`.
        let meta_ptr = self.ptr.as_ptr().cast::<BoxMeta>();
        epoch::record_unit_fast::<false>(meta_ptr);
    }
}

impl<T> From<T> for SpectralArc<T> {
    #[inline]
    fn from(data: T) -> Self {
        Self::new(data)
    }
}

impl<T: Default> Default for SpectralArc<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> AsRef<T> for SpectralArc<T> {
    #[inline(always)]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> Borrow<T> for SpectralArc<T> {
    #[inline(always)]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T: fmt::Debug> fmt::Debug for SpectralArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: fmt::Display> fmt::Display for SpectralArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

impl<T> fmt::Pointer for SpectralArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&Self::as_ptr(self), f)
    }
}

impl<T: PartialEq> PartialEq for SpectralArc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Self::ptr_eq(self, other) || **self == **other
    }
}

impl<T: Eq> Eq for SpectralArc<T> {}

impl<T: PartialOrd> PartialOrd for SpectralArc<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: Ord> Ord for SpectralArc<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        (**self).cmp(&**other)
    }
}

impl<T: Hash> Hash for SpectralArc<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}
