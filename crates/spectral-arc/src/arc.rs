//! [`SpectralArc<T>`]: 8-byte zero-atomic, constant-L1-space concurrent smart pointer.

use crate::epoch::get_fast_local;
use std::borrow::Borrow;
use std::cmp::Ordering as CmpOrdering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;

#[repr(C)]
pub(crate) struct ArcBox<T> {
    pub(crate) id: u32,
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
        // SAFETY: `get_fast_local()` always returns a valid pointer owned by the current thread.
        let local = unsafe { &mut *get_fast_local() };
        let (id, slot_ptr) = local.alloc_id_and_slot();
        let raw = Box::into_raw(Box::new(ArcBox { id, data }));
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
        unsafe { (*self.ptr.as_ptr()).id }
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
        let id = self.id();
        // SAFETY: `get_fast_local()` returns the current thread's exclusively owned `FastLocal`.
        unsafe { (*get_fast_local()).record_unit::<true>(id) };
        Self {
            ptr: self.ptr,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for SpectralArc<T> {
    #[inline(always)]
    fn drop(&mut self) {
        let id = self.id();
        // SAFETY: `get_fast_local()` returns the current thread's exclusively owned `FastLocal`.
        unsafe { (*get_fast_local()).record_unit::<false>(id) };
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
