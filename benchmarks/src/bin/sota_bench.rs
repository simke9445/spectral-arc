//! Comprehensive head-to-head benchmark comparing `spectral-arc`
//! against production Rust SOTA crates & published academic algorithms:
//!   - `std::sync::Arc<T>`
//!   - `arc-swap 1.9` (`ArcSwap::load()`, `Cache::load()`, `ArcSwap::load_full()`)
//!   - `crossbeam-epoch 0.9` (per-op pin & amortized pin)
//!   - `seize 0.5` (Hyaline reclamation: per-op enter+protect & amortized)
//!   - `sdd 4.10` (`Guard`, `AtomicOwned`, `Shared`, `AtomicShared`)
//!   - `haphazard 0.1` (Hazard Pointers: `safe_load` + `reset_protection`)
//!   - Biased Reference Counting (Choi et al., OOPSLA '18)
//!   - Deferred RC — 8-byte Tagged Append Log (Deutsch-Bobrow / Levanoni-Petrank / OrcGC)
//!   - Deferred RC — Per-Thread Fast Open-Addressed FxHash Delta Table
//!
//! Override worker thread count with `SPECTRAL_THREADS=<N>` (defaults to
//! `available_parallelism()` rounded down to an even number >= 2).

use arc_swap::{ArcSwap, Cache as ArcSwapCache};
use crossbeam_epoch as cb_epoch;
use haphazard::{AtomicPtr as HazAtomicPtr, HazardPointer};
use sdd::{
    AtomicOwned as SddAtomicOwned, AtomicShared as SddAtomicShared, Guard as SddGuard,
    Shared as SddShared, Tag as SddTag,
};
use seize::{Collector as SeizeCollector, Guard as SeizeGuard};
use spectral_arc::{domain, live_objects, quiescent, AtomicSpectralArc, SpectralArc};
use spectral_arc_benchmarks::ring::spsc_channel;
use spectral_arc_benchmarks::sota::{
    domain_hash, domain_log, thread_quiescent_hash, thread_quiescent_log, BiasedArc,
    DeferredHashArc, DeferredLogArc,
};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

#[repr(C, align(64))]
struct Payload {
    id: u64,
    data: [u64; 6],
    drop_counter: Option<Arc<AtomicU64>>,
}

impl Payload {
    fn new(id: u64, drop_counter: Option<Arc<AtomicU64>>) -> Self {
        Self {
            id,
            data: [id ^ 0xdeadbeef, id.wrapping_mul(3), id + 7, 42, 99, 1337],
            drop_counter,
        }
    }

    #[inline(always)]
    fn checksum(&self) -> u64 {
        self.id.wrapping_add(self.data[0])
    }
}

impl Drop for Payload {
    fn drop(&mut self) {
        if let Some(ref c) = self.drop_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn num_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(spectral_arc_benchmarks::bench_threads)
}

const OPS_HOT: usize = 4_000_000;
const OPS_XFER: usize = 1_500_000;
const OPS_POOL1K: usize = 1_000_000;
const POOL1K: usize = 1024;
const OPS_POOL64K: usize = 2_000_000;
const POOL64K: usize = 65_536;
const OPS_1T: usize = 15_000_000;

// ============================================================================
// SECTION A: Hot-12T Shared Immutable Read (All 10 Systems: Scoped & Owned)
// ============================================================================

fn hot_std_arc() -> f64 {
    let shared = Arc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(Arc::clone(&s));
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_arc_swap_guard() -> f64 {
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let g = black_box(s.load());
                acc = acc.wrapping_add(black_box(g.checksum()));
                drop(g);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_arc_swap_full() -> f64 {
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.load_full());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_crossbeam_per_op() -> f64 {
    let shared = Arc::new(cb_epoch::Atomic::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let guard = cb_epoch::pin();
                let ptr = black_box(s.load(Ordering::Acquire, &guard));
                acc = acc.wrapping_add(black_box(unsafe { ptr.deref().checksum() }));
                drop(guard);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    let guard = cb_epoch::pin();
    let p = shared.swap(cb_epoch::Shared::null(), Ordering::AcqRel, &guard);
    unsafe { guard.defer_destroy(p); }
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn hot_crossbeam_amortized() -> f64 {
    let shared = Arc::new(cb_epoch::Atomic::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let guard = cb_epoch::pin();
            for _ in 0..OPS_HOT {
                let ptr = black_box(s.load(Ordering::Acquire, &guard));
                acc = acc.wrapping_add(black_box(unsafe { ptr.deref().checksum() }));
            }
            drop(guard);
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    let guard = cb_epoch::pin();
    let p = shared.swap(cb_epoch::Shared::null(), Ordering::AcqRel, &guard);
    unsafe { guard.defer_destroy(p); }
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn hot_seize_per_op() -> f64 {
    let collector = Arc::new(SeizeCollector::new());
    let raw = Box::into_raw(Box::new(Payload::new(1, None)));
    let shared = Arc::new(AtomicPtr::new(raw));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let c = Arc::clone(&collector);
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let guard = c.enter();
                let ptr = black_box(guard.protect(&s, Ordering::Acquire));
                acc = acc.wrapping_add(black_box(unsafe { (*ptr).checksum() }));
                drop(guard);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    unsafe { drop(Box::from_raw(shared.load(Ordering::Relaxed))); }
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn hot_seize_amortized() -> f64 {
    let collector = Arc::new(SeizeCollector::new());
    let raw = Box::into_raw(Box::new(Payload::new(1, None)));
    let shared = Arc::new(AtomicPtr::new(raw));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let c = Arc::clone(&collector);
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let guard = c.enter();
            for _ in 0..OPS_HOT {
                let ptr = black_box(guard.protect(&s, Ordering::Acquire));
                acc = acc.wrapping_add(black_box(unsafe { (*ptr).checksum() }));
            }
            drop(guard);
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    unsafe { drop(Box::from_raw(shared.load(Ordering::Relaxed))); }
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn hot_haphazard() -> f64 {
    let shared = Arc::new(HazAtomicPtr::from(Box::new(Payload::new(1, None))));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            let mut hp = HazardPointer::new();
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let ptr = black_box(s.safe_load(&mut hp).unwrap());
                acc = acc.wrapping_add(black_box(ptr.checksum()));
                hp.reset_protection();
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    unsafe { Arc::try_unwrap(shared).ok().unwrap().retire(); }
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn hot_sdd_guard_per_op() -> f64 {
    let shared = Arc::new(SddAtomicOwned::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let guard = SddGuard::new();
                let ptr = black_box(s.load(Ordering::Acquire, &guard));
                acc = acc.wrapping_add(black_box(ptr.as_ref().unwrap().checksum()));
                drop(guard);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_sdd_guard_pinned() -> f64 {
    let shared = Arc::new(SddAtomicOwned::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let guard = SddGuard::new();
            for _ in 0..OPS_HOT {
                let ptr = black_box(s.load(Ordering::Acquire, &guard));
                acc = acc.wrapping_add(black_box(ptr.as_ref().unwrap().checksum()));
            }
            drop(guard);
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_sdd_shared() -> f64 {
    let shared = SddShared::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = shared.clone();
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_biased_arc() -> f64 {
    let shared = BiasedArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = shared.clone();
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn hot_deferred_log() -> (f64, usize, f64) {
    domain_log().reset_metrics();
    let shared = DeferredLogArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = shared.clone();
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            thread_quiescent_log();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_log().settle_epoch();
        }
    });
    thread_quiescent_log();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_log().metrics();
    drop(shared);
    thread_quiescent_log();
    domain_log().settle_full();
    assert_eq!(domain_log().live_objects(), 0);
    ((num_threads() * OPS_HOT) as f64 / dt / 1e6, peak_b, avg_us)
}

fn hot_deferred_hash() -> (f64, usize, f64) {
    domain_hash().reset_metrics();
    let shared = DeferredHashArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = shared.clone();
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            thread_quiescent_hash();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_hash().settle_epoch();
        }
    });
    thread_quiescent_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_hash().metrics();
    drop(shared);
    thread_quiescent_hash();
    domain_hash().settle_full();
    assert_eq!(domain_hash().live_objects(), 0);
    ((num_threads() * OPS_HOT) as f64 / dt / 1e6, peak_b, avg_us)
}



// ============================================================================
// SECTION B: Cross-Thread Owned Transfer (6 Producers -> 6 Consumers)
// ============================================================================

fn xfer_std_arc() -> f64 {
    let pairs = num_threads() / 2;
    let shared = Arc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 1024>();
        let s = Arc::clone(&shared);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(Arc::clone(&s)); }
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (pairs * OPS_XFER) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn xfer_arc_swap_full() -> f64 {
    let pairs = num_threads() / 2;
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(2, None)));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 1024>();
        let s = Arc::clone(&shared);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.load_full()); }
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (pairs * OPS_XFER) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn xfer_sdd_shared() -> f64 {
    let pairs = num_threads() / 2;
    let shared = SddShared::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SddShared<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (pairs * OPS_XFER) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn xfer_biased_arc() -> f64 {
    let pairs = num_threads() / 2;
    let shared = BiasedArc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<BiasedArc<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    (pairs * OPS_XFER) as f64 / dt / 1e6
}

fn xfer_deferred_log() -> f64 {
    let pairs = num_threads() / 2;
    let shared = DeferredLogArc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<DeferredLogArc<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_log();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_log();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_log().settle_epoch();
        }
    });
    thread_quiescent_log();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_log();
    domain_log().settle_full();
    assert_eq!(domain_log().live_objects(), 0);
    (pairs * OPS_XFER) as f64 / dt / 1e6
}

fn xfer_deferred_hash() -> f64 {
    let pairs = num_threads() / 2;
    let shared = DeferredHashArc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<DeferredHashArc<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_hash();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_hash();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_hash().settle_epoch();
        }
    });
    thread_quiescent_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_hash();
    domain_hash().settle_full();
    assert_eq!(domain_hash().live_objects(), 0);
    (pairs * OPS_XFER) as f64 / dt / 1e6
}



// ============================================================================
// SECTION C: 65,536-Object Transient Working Set Across 12 Cores (Pool64K-12T)
// Exposes the exact L1/L2 + Epoch RAM & Settle Latency divergence!
// ============================================================================

fn pool64k_std_arc() -> f64 {
    let pool: Arc<Vec<Arc<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| Arc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::new();
    for t in 0..num_threads() {
        let p = Arc::clone(&pool);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let mut idx = t * 5003;
            for _ in 0..OPS_POOL64K {
                idx = (idx + 17) & (POOL64K - 1);
                let c = black_box(Arc::clone(&p[idx]));
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_POOL64K) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn pool64k_deferred_log() -> (f64, usize, f64) {
    domain_log().reset_metrics();
    let pool: Arc<Vec<DeferredLogArc<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| DeferredLogArc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..num_threads() {
        let p = Arc::clone(&pool);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let mut idx = t * 5003;
            for _ in 0..OPS_POOL64K {
                idx = (idx + 17) & (POOL64K - 1);
                let c = black_box(p[idx].clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            thread_quiescent_log();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_log().settle_epoch();
        }
    });
    thread_quiescent_log();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_log().metrics();
    drop(pool);
    thread_quiescent_log();
    domain_log().settle_full();
    assert_eq!(domain_log().live_objects(), 0);
    ((num_threads() * OPS_POOL64K) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool64k_deferred_hash() -> (f64, usize, f64) {
    domain_hash().reset_metrics();
    let pool: Arc<Vec<DeferredHashArc<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| DeferredHashArc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..num_threads() {
        let p = Arc::clone(&pool);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let mut idx = t * 5003;
            for _ in 0..OPS_POOL64K {
                idx = (idx + 17) & (POOL64K - 1);
                let c = black_box(p[idx].clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            thread_quiescent_hash();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_hash().settle_epoch();
        }
    });
    thread_quiescent_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_hash().metrics();
    drop(pool);
    thread_quiescent_hash();
    domain_hash().settle_full();
    assert_eq!(domain_hash().live_objects(), 0);
    ((num_threads() * OPS_POOL64K) as f64 / dt / 1e6, peak_b, avg_us)
}



// ============================================================================
// SECTION D: Pool1K Cross-Thread Transfer (1,024 rotating objects, 6x6)
// ============================================================================

fn pool1k_xfer_std() -> f64 {
    let pairs = num_threads() / 2;
    let pool: Vec<Arc<Payload>> = (0..POOL1K).map(|i| Arc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 256>();
        let lp: Vec<Arc<Payload>> = pool.to_vec();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(Arc::clone(&lp[idx])); }
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_POOL1K {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (pairs * OPS_POOL1K) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn pool1k_xfer_deferred_log() -> f64 {
    let pairs = num_threads() / 2;
    let pool: Vec<DeferredLogArc<Payload>> = (0..POOL1K).map(|i| DeferredLogArc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<DeferredLogArc<Payload>, 256>();
        let lp: Vec<_> = pool.to_vec();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(lp[idx].clone()); }
            drop(lp);
            thread_quiescent_log();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_POOL1K {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            thread_quiescent_log();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) { thread::sleep(Duration::from_millis(1)); domain_log().settle_epoch(); }
    });
    thread_quiescent_log();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    thread_quiescent_log();
    domain_log().settle_full();
    (pairs * OPS_POOL1K) as f64 / dt / 1e6
}

fn pool1k_xfer_deferred_hash() -> f64 {
    let pairs = num_threads() / 2;
    let pool: Vec<DeferredHashArc<Payload>> = (0..POOL1K).map(|i| DeferredHashArc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<DeferredHashArc<Payload>, 256>();
        let lp: Vec<_> = pool.to_vec();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(lp[idx].clone()); }
            drop(lp);
            thread_quiescent_hash();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_POOL1K {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            thread_quiescent_hash();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) { thread::sleep(Duration::from_millis(1)); domain_hash().settle_epoch(); }
    });
    thread_quiescent_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    thread_quiescent_hash();
    domain_hash().settle_full();
    (pairs * OPS_POOL1K) as f64 / dt / 1e6
}



// ============================================================================
// SECTION E: 1-Thread Uncontended Latency (ns/op)
// ============================================================================

fn single_latencies() {
    println!("\n=== 6. SINGLE-THREAD UNCONTENDED LATENCY (ns/op, lower is better) ===");
    let run = |name: &str, ns: f64| println!("  {:<36} {:7.2} ns/op", name, ns);

    // std::Arc
    {
        let s = Arc::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(Arc::clone(&s));
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        run("std::sync::Arc", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // arc-swap guard
    {
        let s = ArcSwap::from_pointee(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let g = black_box(s.load());
            acc = acc.wrapping_add(black_box(g.checksum()));
            drop(g);
        }
        black_box(acc);
        run("arc-swap 1.9::load() [guard]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // arc-swap load_full
    {
        let s = ArcSwap::from_pointee(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.load_full());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        run("arc-swap 1.9::load_full() [owned]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // crossbeam-epoch per-op
    {
        let s = cb_epoch::Atomic::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let g = cb_epoch::pin();
            let p = black_box(s.load(Ordering::Acquire, &g));
            acc = acc.wrapping_add(black_box(unsafe { p.deref().checksum() }));
            drop(g);
        }
        black_box(acc);
        run("crossbeam-epoch 0.9 [per-op pin]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // seize per-op
    {
        let col = SeizeCollector::new();
        let raw = Box::into_raw(Box::new(Payload::new(1, None)));
        let s = AtomicPtr::new(raw);
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let g = col.enter();
            let p = black_box(g.protect(&s, Ordering::Acquire));
            acc = acc.wrapping_add(black_box(unsafe { (*p).checksum() }));
            drop(g);
        }
        black_box(acc);
        unsafe { drop(Box::from_raw(raw)); }
        run("seize 0.5 [per-op enter+protect]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // haphazard
    {
        let s = HazAtomicPtr::from(Box::new(Payload::new(1, None)));
        let mut hp = HazardPointer::new();
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let p = black_box(s.safe_load(&mut hp).unwrap());
            acc = acc.wrapping_add(black_box(p.checksum()));
            hp.reset_protection();
        }
        black_box(acc);
        unsafe { s.retire(); }
        run("haphazard 0.1.8 [hazard ptr]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // sdd 4.10.3 Guard per-op
    {
        let s = SddAtomicOwned::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let g = SddGuard::new();
            let p = black_box(s.load(Ordering::Acquire, &g));
            acc = acc.wrapping_add(black_box(p.as_ref().unwrap().checksum()));
            drop(g);
        }
        black_box(acc);
        run("sdd 4.10.3::Guard [per-op]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // sdd 4.10.3 Shared
    {
        let s = SddShared::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.clone());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        run("sdd 4.10.3::Shared [owned]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // BiasedArc (OWNER thread — BRC's best case!)
    {
        let s = BiasedArc::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.clone());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        run("BiasedArc (OOPSLA'18) [owner 1T]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // DeferredLogArc
    {
        let s = DeferredLogArc::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.clone());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
        drop(s);
        thread_quiescent_log();
        domain_log().settle_full();
        run("Deferred-Log (8B tagged log)", ns);
    }
    // DeferredHashArc
    {
        let s = DeferredHashArc::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.clone());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
        drop(s);
        thread_quiescent_hash();
        domain_hash().settle_full();
        run("Deferred-FxHash (per-thread map)", ns);
    }
    // arc-swap Cache [per-thread cached &T]
    {
        let s = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let mut cache = ArcSwapCache::new(Arc::clone(&s));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let g = black_box(cache.load());
            acc = acc.wrapping_add(black_box(g.checksum()));
        }
        black_box(acc);
        run("arc-swap 1.9::Cache [cached &T]", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // sdd AtomicShared::get_shared [owned]
    {
        let s = SddAtomicShared::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let g = SddGuard::new();
            let c = black_box(s.get_shared(Ordering::Acquire, &g).unwrap());
            drop(g);
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        run("sdd 4.10.3::AtomicShared::get_shared", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);
    }
    // spectral-arc SpectralArc
    {
        let s = SpectralArc::new(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.clone());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
        drop(s);
        quiescent();
        domain().settle_full();
        run("spectral-arc::SpectralArc", ns);
    }
    // spectral-arc AtomicSpectralArc::load_owned()
    {
        let s = AtomicSpectralArc::from_pointee(Payload::new(1, None));
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..OPS_1T {
            let c = black_box(s.load_owned());
            acc = acc.wrapping_add(black_box(c.checksum()));
            drop(c);
        }
        black_box(acc);
        let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
        drop(s);
        quiescent();
        domain().settle_full();
        run("spectral-arc::load_owned()", ns);
    }
}

// ============================================================================
// SECTION E: Latest spectral-arc + arc_swap::Cache + sdd::AtomicShared + Hot-Reload Matrix
// ============================================================================

fn hot_arc_swap_cache() -> f64 {
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            let mut cache = ArcSwapCache::new(s);
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let g = black_box(cache.load());
                acc = acc.wrapping_add(black_box(g.checksum()));
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_sdd_atomic_shared() -> f64 {
    let shared = Arc::new(SddAtomicShared::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let g = SddGuard::new();
                let c = black_box(s.get_shared(Ordering::Acquire, &g).unwrap());
                drop(g);
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            black_box(acc)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    (num_threads() * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_spectral() -> (f64, usize, f64) {
    domain().reset_metrics();
    let shared = SpectralArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = shared.clone();
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            quiescent();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain().settle_epoch();
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let m = domain().metrics();
    drop(shared);
    quiescent();
    domain().settle_full();
    assert_eq!(live_objects(), 0);
    ((num_threads() * OPS_HOT) as f64 / dt / 1e6, m.peak_epoch_bytes, m.avg_settle_us)
}

fn hot_atomic_spectral() -> f64 {
    let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(num_threads());
    for _ in 0..num_threads() {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_HOT {
                let c = black_box(s.load_owned());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            quiescent();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain().settle_epoch();
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    quiescent();
    domain().settle_full();
    assert_eq!(live_objects(), 0);
    (num_threads() * OPS_HOT) as f64 / dt / 1e6
}

fn xfer_spectral() -> f64 {
    let pairs = num_threads() / 2;
    let shared = SpectralArc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArc<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            quiescent();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            quiescent();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain().settle_epoch();
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    quiescent();
    domain().settle_full();
    assert_eq!(live_objects(), 0);
    (pairs * OPS_XFER) as f64 / dt / 1e6
}

fn pool1k_xfer_spectral() -> f64 {
    let pairs = num_threads() / 2;
    let pool: Vec<SpectralArc<Payload>> =
        (0..POOL1K).map(|i| SpectralArc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArc<Payload>, 256>();
        let lp: Vec<SpectralArc<Payload>> = pool.to_vec();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(lp[idx].clone()); }
            drop(lp);
            quiescent();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_POOL1K {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            quiescent();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    quiescent();
    domain().settle_full();
    assert_eq!(live_objects(), 0);
    (pairs * OPS_POOL1K) as f64 / dt / 1e6
}

fn pool64k_spectral() -> (f64, usize, f64) {
    domain().reset_metrics();
    let pool: Arc<Vec<SpectralArc<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| SpectralArc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(num_threads() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..num_threads() {
        let p = Arc::clone(&pool);
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            let mut idx = t * 5003;
            for _ in 0..OPS_POOL64K {
                idx = (idx + 17) & (POOL64K - 1);
                let c = black_box(p[idx].clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            quiescent();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let m = domain().metrics();
    drop(pool);
    quiescent();
    domain().settle_full();
    assert_eq!(live_objects(), 0);
    ((num_threads() * OPS_POOL64K) as f64 / dt / 1e6, m.peak_epoch_bytes, m.avg_settle_us)
}

fn bench_hot_reload_sota() {
    let readers = num_threads().saturating_sub(1).max(1);
    const OPS_R: usize = 3_000_000;
    println!("\n=== 5. ACTIVE HOT-RELOAD ({} Readers + 1 Writer swapping every 100 us) ===", readers);

    // 1. arc-swap::load_full [owned]
    let m_as_full = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let c = black_box(s.load_full());
                    acc = acc.wrapping_add(black_box(c.checksum()));
                    drop(c);
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    s.store(Arc::new(Payload::new(ver, None)));
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 2. arc-swap::load [scoped guard]
    let m_as_guard = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let g = black_box(s.load());
                    acc = acc.wrapping_add(black_box(g.checksum()));
                    drop(g);
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    s.store(Arc::new(Payload::new(ver, None)));
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 3. arc-swap::Cache [per-thread cached &T]
    let m_as_cache = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                let mut cache = ArcSwapCache::new(s);
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let g = black_box(cache.load());
                    acc = acc.wrapping_add(black_box(g.checksum()));
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    s.store(Arc::new(Payload::new(ver, None)));
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 4. sdd 4.10.3::AtomicShared::get_shared [owned]
    let m_sdd_owned = {
        let shared = Arc::new(SddAtomicShared::new(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let g = SddGuard::new();
                    let c = black_box(s.get_shared(Ordering::Acquire, &g).unwrap());
                    drop(g);
                    acc = acc.wrapping_add(black_box(c.checksum()));
                    drop(c);
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    let _ = s.swap((Some(SddShared::new(Payload::new(ver, None))), SddTag::None), Ordering::AcqRel);
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 5. sdd 4.10.3::AtomicOwned::load [scoped guard per-op]
    let m_sdd_guard = {
        let shared = Arc::new(SddAtomicOwned::new(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let g = SddGuard::new();
                    let p = black_box(s.load(Ordering::Acquire, &g));
                    acc = acc.wrapping_add(black_box(p.as_ref().unwrap().checksum()));
                    drop(g);
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    let _ = s.swap((Some(sdd::Owned::new(Payload::new(ver, None))), SddTag::None), Ordering::AcqRel);
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 6. crossbeam-epoch 0.9.21 [scoped guard per-op pin]
    let m_cb = {
        let shared = Arc::new(cb_epoch::Atomic::new(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let g = cb_epoch::pin();
                    let p = black_box(s.load(Ordering::Acquire, &g));
                    acc = acc.wrapping_add(black_box(unsafe { p.deref().checksum() }));
                    drop(g);
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    let g = cb_epoch::pin();
                    let old = s.swap(cb_epoch::Owned::new(Payload::new(ver, None)), Ordering::AcqRel, &g);
                    unsafe { g.defer_destroy(old); }
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 7. seize 0.5.1 Hyaline [scoped guard per-op]
    let m_seize = {
        let col = Arc::new(SeizeCollector::new());
        let init = Box::into_raw(Box::new(Payload::new(1, None)));
        let shared = Arc::new(AtomicPtr::new(init));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let c = Arc::clone(&col);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let g = c.enter();
                    let p = black_box(g.protect(&s, Ordering::Acquire));
                    acc = acc.wrapping_add(black_box(unsafe { (*p).checksum() }));
                    drop(g);
                }
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let c = Arc::clone(&col);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    let next = Box::into_raw(Box::new(Payload::new(ver, None)));
                    let old = s.swap(next, Ordering::AcqRel);
                    unsafe { c.retire(old, seize::reclaim::boxed::<Payload>); }
                    ver += 1;
                }
            })
        };
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        let rem = shared.load(Ordering::Acquire);
        unsafe { col.retire(rem, seize::reclaim::boxed::<Payload>); col.reclaim_all(); }
        (readers * OPS_R) as f64 / dt / 1e6
    };

    // 8. AtomicSpectralArc::load_owned() [FULL OWNED Send + Sync!]
    let m_spectral = {
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_R {
                    let c = black_box(s.load_owned());
                    acc = acc.wrapping_add(black_box(c.checksum()));
                    drop(c);
                }
                quiescent();
                black_box(acc)
            }));
        }
        let sw = {
            let s = Arc::clone(&shared);
            let b = Arc::clone(&bar);
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                b.wait();
                let mut ver = 2u64;
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_micros(100));
                    let old = s.swap(SpectralArc::new(Payload::new(ver, None)));
                    drop(old);
                    ver += 1;
                }
                quiescent();
            })
        };
        let bg = {
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(1));
                    domain().settle_epoch();
                }
            })
        };
        quiescent();
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        bg.join().unwrap();
        drop(shared);
        quiescent();
        domain().settle_full();
        assert_eq!(live_objects(), 0);
        (readers * OPS_R) as f64 / dt / 1e6
    };

    println!("  [Scoped Guards / Cached Refs — CANNOT send owned handle across threads/async]");
    println!("    arc-swap 1.9.5::Cache::load()       : {:8.2} Mops/s ({:6.2}x vs load_full)", m_as_cache, m_as_cache / m_as_full);
    println!("    arc-swap 1.9.5::load() [guard]      : {:8.2} Mops/s ({:6.2}x vs load_full)", m_as_guard, m_as_guard / m_as_full);
    println!("    crossbeam-epoch 0.9.21 [per-op]     : {:8.2} Mops/s ({:6.2}x vs load_full)", m_cb, m_cb / m_as_full);
    println!("    seize 0.5.1 Hyaline [per-op]        : {:8.2} Mops/s ({:6.2}x vs load_full)", m_seize, m_seize / m_as_full);
    println!("    sdd 4.10.3::AtomicOwned [per-op]    : {:8.2} Mops/s ({:6.2}x vs load_full)", m_sdd_guard, m_sdd_guard / m_as_full);
    println!("  [Full Owned Send+Sync Smart Pointers — arbitrary lifetime across threads/async]");
    println!("    arc-swap 1.9.5::load_full() [owned] : {:8.2} Mops/s (  1.00x)", m_as_full);
    println!("    sdd 4.10.3::AtomicShared::get_shared: {:8.2} Mops/s ({:6.2}x vs load_full)", m_sdd_owned, m_sdd_owned / m_as_full);
    println!("    spectral-arc Atomic::load_owned()   : {:8.2} Mops/s ({:6.2}x vs load_full!)", m_spectral, m_spectral / m_as_full);
}

fn main() {
    let threads = num_threads();
    let pairs = threads / 2;
    println!("==================================================================================");
    println!(
        "  HEAD-TO-HEAD SOTA BENCHMARK SUITE ({}/{}, {} threads, -C target-cpu=native)",
        std::env::consts::OS,
        std::env::consts::ARCH,
        threads
    );
    println!("==================================================================================\n");

    println!("=== 1. HOT-{}T SHARED READ ({} threads hammering 1 shared immutable object) ===", threads, threads);
    let h_std = hot_std_arc();
    let h_as_g = hot_arc_swap_guard();
    let h_as_c = hot_arc_swap_cache();
    let h_as_f = hot_arc_swap_full();
    let h_cb_op = hot_crossbeam_per_op();
    let h_cb_am = hot_crossbeam_amortized();
    let h_sz_op = hot_seize_per_op();
    let h_sz_am = hot_seize_amortized();
    let h_haz = hot_haphazard();
    let h_sdd_op = hot_sdd_guard_per_op();
    let h_sdd_am = hot_sdd_guard_pinned();
    let h_sdd_sh = hot_sdd_shared();
    let h_sdd_ash = hot_sdd_atomic_shared();
    let h_brc = hot_biased_arc();
    let (h_dlog, h_dlog_b, h_dlog_us) = hot_deferred_log();
    let (h_dhash, h_dhash_b, h_dhash_us) = hot_deferred_hash();
    let (h_spec, h_spec_b, h_spec_us) = hot_spectral();
    let h_aspec = hot_atomic_spectral();

    println!("  [Scoped Read Guards / Cached Refs — CANNOT transfer owned handle across threads/async]");
    println!("    arc-swap 1.9.5::Cache::load() : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_as_c, h_as_c / h_std);
    println!("    arc-swap 1.9.5::load()        : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_as_g, h_as_g / h_std);
    println!("    crossbeam-epoch 0.9.21 (op)   : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_cb_op, h_cb_op / h_std);
    println!("    crossbeam-epoch 0.9.21 (pin)  : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_cb_am, h_cb_am / h_std);
    println!("    seize 0.5.1 Hyaline (op)      : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_sz_op, h_sz_op / h_std);
    println!("    seize 0.5.1 Hyaline (pin)     : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_sz_am, h_sz_am / h_std);
    println!("    sdd 4.10.3 Guard (op)         : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_sdd_op, h_sdd_op / h_std);
    println!("    sdd 4.10.3 Guard (pin)        : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_sdd_am, h_sdd_am / h_std);
    println!("    haphazard 0.1.8 (hazard ptr)  : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_haz, h_haz / h_std);
    println!("  [Full Owned Smart Pointers — Clone + Send + Sync + Arbitrary Lifetime]");
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x)", h_std);
    println!("    arc-swap 1.9.5::load_full()   : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_as_f, h_as_f / h_std);
    println!("    sdd 4.10.3::Shared            : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_sdd_sh, h_sdd_sh / h_std);
    println!("    sdd 4.10.3::AtomicShared      : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_sdd_ash, h_sdd_ash / h_std);
    println!("    BiasedArc (OOPSLA'18)         : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_brc, h_brc / h_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x) | peak epoch RAM: {:7.1} KB | settle: {:7.1} us", h_dlog, h_dlog / h_std, h_dlog_b as f64 / 1024.0, h_dlog_us);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x) | peak epoch RAM: {:7.1} KB | settle: {:7.1} us", h_dhash, h_dhash / h_std, h_dhash_b as f64 / 1024.0, h_dhash_us);
    println!("    spectral-arc::SpectralArc     : {:8.2} Mops/s ({:6.2}x) | peak epoch RAM: {:7.1} KB | settle: {:7.1} us", h_spec, h_spec / h_std, h_spec_b as f64 / 1024.0, h_spec_us);
    println!("    spectral-arc::load_owned()    : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_aspec, h_aspec / h_std);

    println!("\n=== 2. CROSS-THREAD OWNED TRANSFER (Xfer-{}x{}: clone Core A -> SPSC -> drop Core B) ===", pairs, pairs);
    println!("    [Scoped guards (crossbeam-epoch, seize, sdd::Guard, haphazard, arc-swap::load/Cache) = N/A]");
    let x_std = xfer_std_arc();
    let x_asf = xfer_arc_swap_full();
    let x_sdd = xfer_sdd_shared();
    let x_brc = xfer_biased_arc();
    let x_dlog = xfer_deferred_log();
    let x_dhash = xfer_deferred_hash();
    let x_spec = xfer_spectral();
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x)", x_std);
    println!("    arc-swap 1.9.5::load_full()   : {:8.2} Mops/s ({:6.2}x)", x_asf, x_asf / x_std);
    println!("    sdd 4.10.3::Shared            : {:8.2} Mops/s ({:6.2}x)", x_sdd, x_sdd / x_std);
    println!("    BiasedArc (OOPSLA'18)         : {:8.2} Mops/s ({:6.2}x)", x_brc, x_brc / x_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x)", x_dlog, x_dlog / x_std);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x)", x_dhash, x_dhash / x_std);
    println!("    spectral-arc::SpectralArc     : {:8.2} Mops/s ({:6.2}x)", x_spec, x_spec / x_std);

    println!("\n=== 3. 1,024-OBJECT ROTATING CROSS-THREAD POOL (Pool1K-{}x{}) ===", pairs, pairs);
    let p1_std = pool1k_xfer_std();
    let p1_dlog = pool1k_xfer_deferred_log();
    let p1_dhash = pool1k_xfer_deferred_hash();
    let p1_spec = pool1k_xfer_spectral();
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x)", p1_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x)", p1_dlog, p1_dlog / p1_std);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x)", p1_dhash, p1_dhash / p1_std);
    println!("    spectral-arc::SpectralArc     : {:8.2} Mops/s ({:6.2}x)", p1_spec, p1_spec / p1_std);

    println!("\n=== 4. 65,536-OBJECT TRANSIENT WORKING SET (Pool64K-{}T: RAM & L1/L2 Wall!) ===", threads);
    let p64_std = pool64k_std_arc();
    let (p64_dlog, b_dlog, u_dlog) = pool64k_deferred_log();
    let (p64_dhash, b_dhash, u_dhash) = pool64k_deferred_hash();
    let (p64_spec, b_spec, u_spec) = pool64k_spectral();
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x) | epoch RAM:     0.0 KB | settle:     0.0 us", p64_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_dlog, p64_dlog / p64_std, b_dlog as f64 / 1024.0, u_dlog);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_dhash, p64_dhash / p64_std, b_dhash as f64 / 1024.0, u_dhash);
    println!("    spectral-arc::SpectralArc     : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_spec, p64_spec / p64_std, b_spec as f64 / 1024.0, u_spec);

    bench_hot_reload_sota();
    single_latencies();
}
