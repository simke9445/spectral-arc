//! [`AtomicSpectralArc<T>`]: wait-free owned atomic pointer loading with zero atomic RMWs.

use crate::arc::{ArcBox, SpectralArc};
use crate::epoch::get_fast_local;
use std::fmt;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicPtr, Ordering};

/// An 8-byte atomically swappable [`SpectralArc<T>`] supporting wait-free owned loads
/// ([`Self::load_owned`]) with zero atomic RMWs and zero cache-line contention.
///
/// Unlike scoped guard containers, [`Self::load_owned`] returns a full owned [`SpectralArc<T>`]
/// that can freely cross threads, lock-free queues, and `.await` points.
pub struct AtomicSpectralArc<T> {
    ptr: AtomicPtr<ArcBox<T>>,
    _marker: PhantomData<T>,
}

// SAFETY: `AtomicSpectralArc<T>` atomically swaps shared ownership of `SpectralArc<T>`.
unsafe impl<T: Send + Sync> Send for AtomicSpectralArc<T> {}
unsafe impl<T: Send + Sync> Sync for AtomicSpectralArc<T> {}

impl<T> AtomicSpectralArc<T> {
    /// Creates a new `AtomicSpectralArc<T>` storing `arc`.
    pub fn new(arc: SpectralArc<T>) -> Self {
        let md = ManuallyDrop::new(arc);
        Self {
            ptr: AtomicPtr::new(md.ptr.as_ptr()),
            _marker: PhantomData,
        }
    }

    /// Convenience constructor equivalent to `AtomicSpectralArc::new(SpectralArc::new(data))`.
    pub fn from_pointee(data: T) -> Self {
        Self::new(SpectralArc::new(data))
    }

    /// Wait-free owned load returning a full [`SpectralArc<T>`] with zero atomic RMWs.
    ///
    /// # Concurrency Safety
    /// Pins the calling thread into the current epoch `E` *before* loading `self.ptr` with
    /// `Ordering::SeqCst` (which compiles to the exact same `LDAR` on ARM64 and `MOV` on x86_64
    /// as `Ordering::Acquire`), then records `+1` into epoch `E`'s bank without re-syncing.
    /// Paired with `swap(SeqCst)` + `sync_epoch_seqcst()` on writers, C++20 `[atomics.order]`
    /// guarantees no displaced handle can be dropped in an epoch earlier than `E`, eliminating
    /// both 1-hop and multi-hop cross-epoch quarantine relay races.
    #[inline(always)]
    pub fn load_owned(&self) -> SpectralArc<T> {
        // SAFETY: `get_fast_local()` returns the current thread's exclusively owned `FastLocal`.
        let local = unsafe { &mut *get_fast_local() };
        local.ensure_synced_epoch();
        let raw = self.ptr.load(Ordering::SeqCst);
        // SAFETY: `raw` is non-null and protected by our active epoch pin + C++20 SeqCst swap sync.
        let id = unsafe { (*raw).id };
        local.record_unit_already_synced::<true>(id);
        // SAFETY: `raw` is a live non-null `ArcBox<T>` and `+1` was just recorded in epoch `E`.
        unsafe { SpectralArc::from_raw_box(raw) }
    }

    /// Atomically swaps the stored handle with `new_arc`, returning the previously stored handle.
    #[inline]
    pub fn swap(&self, new_arc: SpectralArc<T>) -> SpectralArc<T> {
        let md = ManuallyDrop::new(new_arc);
        let old = self.ptr.swap(md.ptr.as_ptr(), Ordering::SeqCst);
        // SAFETY: `get_fast_local()` returns the current thread's exclusively owned `FastLocal`.
        // Sync epoch with `SeqCst` after `swap(SeqCst)` so `old` cannot be dropped in an epoch
        // earlier than any concurrent `load_owned()` that observed `old`.
        unsafe { (*get_fast_local()).sync_epoch_seqcst() };
        // SAFETY: `self.ptr` always holds a valid owned non-null `ArcBox<T>`.
        unsafe { SpectralArc::from_raw_box(old) }
    }

    /// Atomically replaces the stored handle with `new_arc`, dropping the previous handle.
    #[inline]
    pub fn store(&self, new_arc: SpectralArc<T>) {
        drop(self.swap(new_arc));
    }
}

impl<T> Drop for AtomicSpectralArc<T> {
    fn drop(&mut self) {
        let raw = *self.ptr.get_mut();
        if !raw.is_null() {
            // SAFETY: `&mut self` guarantees exclusive access; transfers ownership to drop.
            drop(unsafe { SpectralArc::from_raw_box(raw) });
        }
    }
}

impl<T> From<SpectralArc<T>> for AtomicSpectralArc<T> {
    #[inline]
    fn from(arc: SpectralArc<T>) -> Self {
        Self::new(arc)
    }
}

impl<T: Default> Default for AtomicSpectralArc<T> {
    #[inline]
    fn default() -> Self {
        Self::from_pointee(T::default())
    }
}

impl<T: fmt::Debug> fmt::Debug for AtomicSpectralArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snap = self.load_owned();
        f.debug_tuple("AtomicSpectralArc").field(&*snap).finish()
    }
}
