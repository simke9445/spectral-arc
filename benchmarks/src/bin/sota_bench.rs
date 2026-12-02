//! Comprehensive head-to-head benchmark comparing Spectral Antimatter (v2 & v3)
//! against real production Rust SOTA crates & published academic algorithms:
//!   - std::sync::Arc<T>
//!   - arc-swap 1.9 (ArcSwap::load() guard & ArcSwap::load_full() owned)
//!   - crossbeam-epoch 0.9 (per-op pin & amortized pin)
//!   - seize 0.5 (Hyaline reclamation: per-op enter+protect & amortized)
//!   - haphazard 0.1 (Hazard Pointers: safe_load + reset_protection)
//!   - Biased Reference Counting (Choi et al., OOPSLA '18)
//!   - Deferred RC — 8-byte Tagged Append Log (Deutsch-Bobrow / Levanoni-Petrank / OrcGC)
//!   - Deferred RC — Per-Thread Fast Open-Addressed FxHash Delta Table

use antimatter_benchmarks::ring::spsc_channel;
use antimatter_benchmarks::sota::{
    domain_hash, domain_log, thread_quiescent_hash, thread_quiescent_log, BiasedArc,
    DeferredHashArc, DeferredLogArc,
};
use antimatter_benchmarks::spectral_v2::{domain_v2, thread_quiescent_v2, SpectralArcV2};
use antimatter_benchmarks::spectral_v3::{domain_v3, thread_quiescent_v3, SpectralArcV3};
use antimatter_benchmarks::spectral_v5::{
    domain_v5, thread_quiescent_v5, AtomicSpectralArc, SpectralArcV5,
};
use arc_swap::{ArcSwap, Cache as ArcSwapCache};
use crossbeam_epoch as cb_epoch;
use haphazard::{AtomicPtr as HazAtomicPtr, HazardPointer};
use sdd::{
    AtomicOwned as SddAtomicOwned, AtomicShared as SddAtomicShared, Guard as SddGuard,
    Shared as SddShared, Tag as SddTag,
};
use seize::{Collector as SeizeCollector, Guard as SeizeGuard};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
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

const THREADS: usize = 12;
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
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_arc_swap_guard() -> f64 {
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_arc_swap_full() -> f64 {
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_crossbeam_per_op() -> f64 {
    let shared = Arc::new(cb_epoch::Atomic::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_crossbeam_amortized() -> f64 {
    let shared = Arc::new(cb_epoch::Atomic::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_seize_per_op() -> f64 {
    let collector = Arc::new(SeizeCollector::new());
    let raw = Box::into_raw(Box::new(Payload::new(1, None)));
    let shared = Arc::new(AtomicPtr::new(raw));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_seize_amortized() -> f64 {
    let collector = Arc::new(SeizeCollector::new());
    let raw = Box::into_raw(Box::new(Payload::new(1, None)));
    let shared = Arc::new(AtomicPtr::new(raw));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_haphazard() -> f64 {
    let shared = Arc::new(HazAtomicPtr::from(Box::new(Payload::new(1, None))));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_sdd_guard_per_op() -> f64 {
    let shared = Arc::new(SddAtomicOwned::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_sdd_guard_pinned() -> f64 {
    let shared = Arc::new(SddAtomicOwned::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_sdd_shared() -> f64 {
    let shared = SddShared::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_biased_arc() -> f64 {
    let shared = BiasedArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_deferred_log() -> (f64, usize, f64) {
    domain_log().reset_metrics();
    let shared = DeferredLogArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    ((THREADS * OPS_HOT) as f64 / dt / 1e6, peak_b, avg_us)
}

fn hot_deferred_hash() -> (f64, usize, f64) {
    domain_hash().reset_metrics();
    let shared = DeferredHashArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    ((THREADS * OPS_HOT) as f64 / dt / 1e6, peak_b, avg_us)
}

fn hot_spectral_v2() -> (f64, usize, f64) {
    domain_v2().reset_metrics();
    let shared = SpectralArcV2::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
            thread_quiescent_v2();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v2().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    thread_quiescent_v2();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_v2().metrics();
    drop(shared);
    thread_quiescent_v2();
    domain_v2().settle_full();
    assert_eq!(domain_v2().live_objects(), 0);
    ((THREADS * OPS_HOT) as f64 / dt / 1e6, peak_b, avg_us)
}

fn hot_spectral_v3() -> f64 {
    let shared = SpectralArcV3::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
            thread_quiescent_v3();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v3().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    thread_quiescent_v3();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_v3();
    domain_v3().settle_full();
    assert_eq!(domain_v3().live_objects(), 0);
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

// ============================================================================
// SECTION B: Cross-Thread Owned Transfer (6 Producers -> 6 Consumers)
// ============================================================================

fn xfer_std_arc() -> f64 {
    let pairs = THREADS / 2;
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
    let pairs = THREADS / 2;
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
    let pairs = THREADS / 2;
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
    let pairs = THREADS / 2;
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
    let pairs = THREADS / 2;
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
    let pairs = THREADS / 2;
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

fn xfer_spectral_v2() -> f64 {
    let pairs = THREADS / 2;
    let shared = SpectralArcV2::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV2<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_v2();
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
            thread_quiescent_v2();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v2().settle_epoch().residual_buckets, 0);
        }
    });
    thread_quiescent_v2();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_v2();
    domain_v2().settle_full();
    assert_eq!(domain_v2().live_objects(), 0);
    (pairs * OPS_XFER) as f64 / dt / 1e6
}

fn xfer_spectral_v3() -> f64 {
    let pairs = THREADS / 2;
    let shared = SpectralArcV3::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV3<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_v3();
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
            thread_quiescent_v3();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v3().settle_epoch().residual_buckets, 0);
        }
    });
    thread_quiescent_v3();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_v3();
    domain_v3().settle_full();
    assert_eq!(domain_v3().live_objects(), 0);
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
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::new();
    for t in 0..THREADS {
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
    (THREADS * OPS_POOL64K) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn pool64k_deferred_log() -> (f64, usize, f64) {
    domain_log().reset_metrics();
    let pool: Arc<Vec<DeferredLogArc<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| DeferredLogArc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..THREADS {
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
    ((THREADS * OPS_POOL64K) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool64k_deferred_hash() -> (f64, usize, f64) {
    domain_hash().reset_metrics();
    let pool: Arc<Vec<DeferredHashArc<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| DeferredHashArc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..THREADS {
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
    ((THREADS * OPS_POOL64K) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool64k_spectral_v2() -> (f64, usize, f64) {
    domain_v2().reset_metrics();
    let pool: Arc<Vec<SpectralArcV2<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| SpectralArcV2::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..THREADS {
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
            thread_quiescent_v2();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v2().settle_epoch();
            assert_eq!(st.residual_buckets, 0, "v2 Pool64K residual!");
        }
    });
    thread_quiescent_v2();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_v2().metrics();

    // Clean teardown in chunks < 1,715 per epoch (outside timed region)
    let mut raw_pool = Arc::try_unwrap(pool).ok().unwrap();
    while !raw_pool.is_empty() {
        let take = raw_pool.len().min(600);
        raw_pool.drain(raw_pool.len() - take..);
        thread_quiescent_v2();
        let st = domain_v2().settle_epoch();
        assert_eq!(st.residual_buckets, 0);
    }
    domain_v2().settle_full();
    assert_eq!(domain_v2().live_objects(), 0);
    ((THREADS * OPS_POOL64K) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool64k_spectral_v3() -> f64 {
    let pool: Arc<Vec<SpectralArcV3<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| SpectralArcV3::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..THREADS {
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
            thread_quiescent_v3();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v3().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    thread_quiescent_v3();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    thread_quiescent_v3();
    domain_v3().settle_full();
    assert_eq!(domain_v3().live_objects(), 0);
    (THREADS * OPS_POOL64K) as f64 / dt / 1e6
}

// ============================================================================
// SECTION D: Pool1K Cross-Thread Transfer (1,024 rotating objects, 6x6)
// ============================================================================

fn pool1k_xfer_std() -> f64 {
    let pairs = THREADS / 2;
    let pool: Vec<Arc<Payload>> = (0..POOL1K).map(|i| Arc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 256>();
        let lp: Vec<Arc<Payload>> = pool.iter().cloned().collect();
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
    let pairs = THREADS / 2;
    let pool: Vec<DeferredLogArc<Payload>> = (0..POOL1K).map(|i| DeferredLogArc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<DeferredLogArc<Payload>, 256>();
        let lp: Vec<_> = pool.iter().cloned().collect();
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
    let pairs = THREADS / 2;
    let pool: Vec<DeferredHashArc<Payload>> = (0..POOL1K).map(|i| DeferredHashArc::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<DeferredHashArc<Payload>, 256>();
        let lp: Vec<_> = pool.iter().cloned().collect();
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

fn pool1k_xfer_spectral_v2() -> f64 {
    let pairs = THREADS / 2;
    let pool: Vec<SpectralArcV2<Payload>> = (0..POOL1K).map(|i| SpectralArcV2::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV2<Payload>, 256>();
        let lp: Vec<_> = pool.iter().cloned().collect();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(lp[idx].clone()); }
            drop(lp);
            thread_quiescent_v2();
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
            thread_quiescent_v2();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v2().settle_epoch().residual_buckets, 0);
        }
    });
    thread_quiescent_v2();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    thread_quiescent_v2();
    domain_v2().settle_full();
    (pairs * OPS_POOL1K) as f64 / dt / 1e6
}

fn pool1k_xfer_spectral_v3() -> f64 {
    let pairs = THREADS / 2;
    let pool: Vec<SpectralArcV3<Payload>> = (0..POOL1K).map(|i| SpectralArcV3::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV3<Payload>, 256>();
        let lp: Vec<_> = pool.iter().cloned().collect();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(lp[idx].clone()); }
            drop(lp);
            thread_quiescent_v3();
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
            thread_quiescent_v3();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v3().settle_epoch().residual_buckets, 0);
        }
    });
    thread_quiescent_v3();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    thread_quiescent_v3();
    domain_v3().settle_full();
    (pairs * OPS_POOL1K) as f64 / dt / 1e6
}

// ============================================================================
// SECTION E: 1-Thread Uncontended Latency (ns/op)
// ============================================================================

fn single_latencies() {
    println!("\n=== 5. SINGLE-THREAD UNCONTENDED LATENCY (ns/op, lower is better) ===");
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
    // Spectral v2
    {
        let s = SpectralArcV2::new(Payload::new(1, None));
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
        thread_quiescent_v2();
        domain_v2().settle_full();
        run("Spectral v2 (Pure F61 NEON)", ns);
    }
    // Spectral v3
    {
        let s = SpectralArcV3::new(Payload::new(1, None));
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
        thread_quiescent_v3();
        domain_v3().settle_full();
        run("Spectral v3 (L0 + L1 NEON)", ns);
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
    // Latest spectral-arc (v5) SpectralArc
    {
        let s = SpectralArcV5::new(Payload::new(1, None));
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
        thread_quiescent_v5();
        domain_v5().settle_full();
        run("spectral-arc (LATEST) SpectralArc", ns);
    }
    // Latest spectral-arc (v5) AtomicSpectralArc::load_owned()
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
        thread_quiescent_v5();
        domain_v5().settle_full();
        run("spectral-arc (LATEST) load_owned()", ns);
    }
}

// ============================================================================
// SECTION E: Latest spectral-arc + arc_swap::Cache + sdd::AtomicShared + Hot-Reload Matrix
// ============================================================================

fn hot_arc_swap_cache() -> f64 {
    let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_sdd_atomic_shared() -> f64 {
    let shared = Arc::new(SddAtomicShared::new(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
    (THREADS * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_spectral_v5() -> (f64, usize, f64) {
    domain_v5().reset_metrics();
    let shared = SpectralArcV5::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
            thread_quiescent_v5();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_v5().settle_epoch();
        }
    });
    thread_quiescent_v5();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let m = domain_v5().metrics();
    drop(shared);
    thread_quiescent_v5();
    domain_v5().settle_full();
    assert_eq!(spectral_arc::live_objects(), 0);
    ((THREADS * OPS_HOT) as f64 / dt / 1e6, m.peak_epoch_bytes, m.avg_settle_us)
}

fn hot_atomic_spectral_v5() -> f64 {
    let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(1, None)));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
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
            thread_quiescent_v5();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_v5().settle_epoch();
        }
    });
    thread_quiescent_v5();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_v5();
    domain_v5().settle_full();
    assert_eq!(spectral_arc::live_objects(), 0);
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn xfer_spectral_v5() -> f64 {
    let pairs = THREADS / 2;
    let shared = SpectralArcV5::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV5<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_v5();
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
            thread_quiescent_v5();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_v5().settle_epoch();
        }
    });
    thread_quiescent_v5();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    thread_quiescent_v5();
    domain_v5().settle_full();
    assert_eq!(spectral_arc::live_objects(), 0);
    (pairs * OPS_XFER) as f64 / dt / 1e6
}

fn pool1k_xfer_spectral_v5() -> f64 {
    let pairs = THREADS / 2;
    let pool: Vec<SpectralArcV5<Payload>> =
        (0..POOL1K).map(|i| SpectralArcV5::new(Payload::new(i as u64, None))).collect();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV5<Payload>, 256>();
        let lp: Vec<SpectralArcV5<Payload>> = pool.to_vec();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 17;
            for _ in 0..OPS_POOL1K { idx = (idx + 1) & (POOL1K - 1); tx.push_spin(lp[idx].clone()); }
            drop(lp);
            thread_quiescent_v5();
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
            thread_quiescent_v5();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v5().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    thread_quiescent_v5();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(pool);
    thread_quiescent_v5();
    domain_v5().settle_full();
    assert_eq!(spectral_arc::live_objects(), 0);
    (pairs * OPS_POOL1K) as f64 / dt / 1e6
}

fn pool64k_spectral_v5() -> (f64, usize, f64) {
    domain_v5().reset_metrics();
    let pool: Arc<Vec<SpectralArcV5<Payload>>> = Arc::new(
        (0..POOL64K).map(|i| SpectralArcV5::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..THREADS {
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
            thread_quiescent_v5();
            black_box(acc)
        }));
    }
    let stop_bg = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v5().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });
    thread_quiescent_v5();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let m = domain_v5().metrics();
    drop(pool);
    thread_quiescent_v5();
    domain_v5().settle_full();
    assert_eq!(spectral_arc::live_objects(), 0);
    ((THREADS * OPS_POOL64K) as f64 / dt / 1e6, m.peak_epoch_bytes, m.avg_settle_us)
}

fn bench_hot_reload_sota() {
    const READERS: usize = THREADS - 1; // 11 readers + 1 writer swapping every 100us
    const OPS_R: usize = 3_000_000;
    println!("\n=== 5. ACTIVE HOT-RELOAD (11 Readers + 1 Writer swapping every 100 us) ===");

    // 1. arc-swap::load_full [owned]
    let m_as_full = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 2. arc-swap::load [scoped guard]
    let m_as_guard = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 3. arc-swap::Cache [per-thread cached &T]
    let m_as_cache = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 4. sdd 4.10.3::AtomicShared::get_shared [owned]
    let m_sdd_owned = {
        let shared = Arc::new(SddAtomicShared::new(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 5. sdd 4.10.3::AtomicOwned::load [scoped guard per-op]
    let m_sdd_guard = {
        let shared = Arc::new(SddAtomicOwned::new(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 6. crossbeam-epoch 0.9.21 [scoped guard per-op pin]
    let m_cb = {
        let shared = Arc::new(cb_epoch::Atomic::new(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 7. seize 0.5.1 Hyaline [scoped guard per-op]
    let m_seize = {
        let col = Arc::new(SeizeCollector::new());
        let init = Box::into_raw(Box::new(Payload::new(1, None)));
        let shared = Arc::new(AtomicPtr::new(init));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
        (READERS * OPS_R) as f64 / dt / 1e6
    };

    // 8. AtomicSpectralArc::load_owned() [FULL OWNED Send + Sync!]
    let m_v5 = {
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(READERS + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..READERS {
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
                thread_quiescent_v5();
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
                    let old = s.swap(SpectralArcV5::new(Payload::new(ver, None)));
                    drop(old);
                    ver += 1;
                }
                thread_quiescent_v5();
            })
        };
        let bg = {
            let stp = Arc::clone(&stop);
            thread::spawn(move || {
                while !stp.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(1));
                    domain_v5().settle_epoch();
                }
            })
        };
        thread_quiescent_v5();
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        sw.join().unwrap();
        bg.join().unwrap();
        drop(shared);
        thread_quiescent_v5();
        domain_v5().settle_full();
        assert_eq!(spectral_arc::live_objects(), 0);
        (READERS * OPS_R) as f64 / dt / 1e6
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
    println!("    spectral-arc Atomic::load_owned()   : {:8.2} Mops/s ({:6.2}x vs load_full!)", m_v5, m_v5 / m_as_full);
}

fn main() {
    println!("==================================================================================");
    println!("  HEAD-TO-HEAD SOTA BENCHMARK SUITE (Apple M3 Pro, 12 cores, -C target-cpu=native)");
    println!("==================================================================================\n");

    println!("=== 1. HOT-12T SHARED READ (12 threads hammering 1 shared immutable object) ===");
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
    let (h_v2, h_v2_b, h_v2_us) = hot_spectral_v2();
    let h_v3 = hot_spectral_v3();
    let (h_v5, h_v5_b, h_v5_us) = hot_spectral_v5();
    let h_av5 = hot_atomic_spectral_v5();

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
    println!("    Spectral v2 (Pure F61 NEON)   : {:8.2} Mops/s ({:6.2}x) | peak epoch RAM: {:7.1} KB | settle: {:7.1} us", h_v2, h_v2 / h_std, h_v2_b as f64 / 1024.0, h_v2_us);
    println!("    Spectral v3 (L0+L1 Overflow)  : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_v3, h_v3 / h_std);
    println!("    spectral-arc (LATEST) Arc     : {:8.2} Mops/s ({:6.2}x) | peak epoch RAM: {:7.1} KB | settle: {:7.1} us", h_v5, h_v5 / h_std, h_v5_b as f64 / 1024.0, h_v5_us);
    println!("    spectral-arc (LATEST) Atomic  : {:8.2} Mops/s ({:6.2}x vs std::Arc)", h_av5, h_av5 / h_std);

    println!("\n=== 2. CROSS-THREAD OWNED TRANSFER (Xfer-6x6: clone Core A -> SPSC -> drop Core B) ===");
    println!("    [Scoped guards (crossbeam-epoch, seize, sdd::Guard, haphazard, arc-swap::load/Cache) = N/A]");
    let x_std = xfer_std_arc();
    let x_asf = xfer_arc_swap_full();
    let x_sdd = xfer_sdd_shared();
    let x_brc = xfer_biased_arc();
    let x_dlog = xfer_deferred_log();
    let x_dhash = xfer_deferred_hash();
    let x_v2 = xfer_spectral_v2();
    let x_v3 = xfer_spectral_v3();
    let x_v5 = xfer_spectral_v5();
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x)", x_std);
    println!("    arc-swap 1.9.5::load_full()   : {:8.2} Mops/s ({:6.2}x)", x_asf, x_asf / x_std);
    println!("    sdd 4.10.3::Shared            : {:8.2} Mops/s ({:6.2}x)", x_sdd, x_sdd / x_std);
    println!("    BiasedArc (OOPSLA'18)         : {:8.2} Mops/s ({:6.2}x)", x_brc, x_brc / x_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x)", x_dlog, x_dlog / x_std);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x)", x_dhash, x_dhash / x_std);
    println!("    Spectral v2 (Pure F61 NEON)   : {:8.2} Mops/s ({:6.2}x)", x_v2, x_v2 / x_std);
    println!("    Spectral v3 (L0+L1 Overflow)  : {:8.2} Mops/s ({:6.2}x)", x_v3, x_v3 / x_std);
    println!("    spectral-arc (LATEST) Arc     : {:8.2} Mops/s ({:6.2}x)", x_v5, x_v5 / x_std);

    println!("\n=== 3. 1,024-OBJECT ROTATING CROSS-THREAD POOL (Pool1K-6x6) ===");
    let p1_std = pool1k_xfer_std();
    let p1_dlog = pool1k_xfer_deferred_log();
    let p1_dhash = pool1k_xfer_deferred_hash();
    let p1_v2 = pool1k_xfer_spectral_v2();
    let p1_v3 = pool1k_xfer_spectral_v3();
    let p1_v5 = pool1k_xfer_spectral_v5();
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x)", p1_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x)", p1_dlog, p1_dlog / p1_std);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x)", p1_dhash, p1_dhash / p1_std);
    println!("    Spectral v2 (Pure F61 NEON)   : {:8.2} Mops/s ({:6.2}x)", p1_v2, p1_v2 / p1_std);
    println!("    Spectral v3 (L0+L1 Overflow)  : {:8.2} Mops/s ({:6.2}x)", p1_v3, p1_v3 / p1_std);
    println!("    spectral-arc (LATEST) Arc     : {:8.2} Mops/s ({:6.2}x)", p1_v5, p1_v5 / p1_std);

    println!("\n=== 4. 65,536-OBJECT TRANSIENT WORKING SET (Pool64K-12T: RAM & L1/L2 Wall!) ===");
    let p64_std = pool64k_std_arc();
    let (p64_dlog, b_dlog, u_dlog) = pool64k_deferred_log();
    let (p64_dhash, b_dhash, u_dhash) = pool64k_deferred_hash();
    let (p64_v2, b_v2, u_v2) = pool64k_spectral_v2();
    let p64_v3 = pool64k_spectral_v3();
    let (p64_v5, b_v5, u_v5) = pool64k_spectral_v5();
    println!("    std::sync::Arc                : {:8.2} Mops/s (  1.00x) | epoch RAM:     0.0 KB | settle:     0.0 us", p64_std);
    println!("    Deferred-Log (8B tagged log)  : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_dlog, p64_dlog / p64_std, b_dlog as f64 / 1024.0, u_dlog);
    println!("    Deferred-FxHash (per-T map)   : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_dhash, p64_dhash / p64_std, b_dhash as f64 / 1024.0, u_dhash);
    println!("    Spectral v2 (Pure F61 NEON)   : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_v2, p64_v2 / p64_std, b_v2 as f64 / 1024.0, u_v2);
    println!("    Spectral v3 (L0+L1 Overflow)  : {:8.2} Mops/s ({:6.2}x) | [live>1024 -> FxHash spill]", p64_v3, p64_v3 / p64_std);
    println!("    spectral-arc (LATEST) Arc     : {:8.2} Mops/s ({:6.2}x) | epoch RAM: {:7.1} KB | settle: {:7.1} us", p64_v5, p64_v5 / p64_std, b_v5 as f64 / 1024.0, u_v5);

    bench_hot_reload_sota();
    single_latencies();
}
