//! # spectral-arc
//!
//! Reference-counted smart pointers for Rust with zero atomics on `clone()` and `drop()`,
//! wait-free owned atomic loads, and fixed 32 KB/thread memory. Zero runtime dependencies.
//!
//! ## Core types
//!
//! - [`SpectralArc<T>`]: 8-byte owned smart pointer (`Clone + Drop + Deref + Send + Sync`)
//!   with zero atomic RMWs and zero memory fences on `clone()` and `drop()`.
//! - [`AtomicSpectralArc<T>`]: 8-byte atomically swappable pointer providing wait-free owned
//!   loads ([`AtomicSpectralArc::load_owned`]) usable across threads, channels, and `.await`.
//! - [`spawn_settler`] / [`settle_epoch`] / [`quiescent`] / [`quiescent_scope`]: cooperative
//!   epoch-reclamation controls with 1-epoch quarantine.
//!
//! ## Example
//!
//! ```
//! use spectral_arc::{AtomicSpectralArc, SpectralArc, quiescent, settle_full};
//! use std::sync::Arc;
//! use std::thread;
//!
//! let config = Arc::new(AtomicSpectralArc::from_pointee(42u64));
//!
//! let mut workers = Vec::new();
//! for _ in 0..4 {
//!     let cfg = Arc::clone(&config);
//!     workers.push(thread::spawn(move || {
//!         let owned: SpectralArc<u64> = cfg.load_owned();
//!         assert_eq!(*owned, 42);
//!         drop(owned);
//!         quiescent();
//!     }));
//! }
//! for w in workers {
//!     w.join().unwrap();
//! }
//!
//! drop(config);
//! quiescent();
//! settle_full();
//! assert_eq!(spectral_arc::live_objects(), 0);
//! ```
//!
//! ## Trade-offs
//!
//! - **Deferred reclamation:** `T::drop` runs on the settler thread after epoch settlement and a
//!   1-epoch quarantine, not synchronously on the final `drop()`. Do not wrap resources that must
//!   release immediately (file descriptors, sockets, lock guards).
//! - **Cooperative quiescence:** threads that park or block on long I/O should call [`quiescent`]
//!   or wrap blocking waits in [`quiescent_scope`] so epoch settlement does not wait on them.
//! - **Churn overflow fallback:** bulk drop storms and symmetric disjoint churn are detected by
//!   Mode 1's 124-lane linear-counting guard and switched to an exact Mode 2 map via Bit 63 of
//!   the global epoch word. Any extreme simultaneous burst exceeding the 3-core boundary within
//!   one un-synced window is explicitly reported in [`SettleStats::residual_buckets`].

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

mod arc;
mod atomic;
mod epoch;
pub mod field31;
mod slab;

pub use arc::SpectralArc;
pub use atomic::AtomicSpectralArc;
pub use epoch::{
    BUCKET_COUNT, Domain, SettleMetrics, SettleStats, SettlerHandle, domain, live_objects,
    quiescent, quiescent_scope, settle_epoch, settle_full, spawn_settler,
};
#[cfg(miri)]
pub use epoch::reset_for_miri_teardown;
