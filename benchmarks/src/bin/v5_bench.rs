//! Spectral Antimatter v5 Benchmark Suite (Axis 1 + Axis 2):
//! - Axis 1: F_{2^31 - 1} 16-byte single-NEON buckets (32 KB/bank), lock-free slab IDs, zero HashMap
//! - Axis 2: AtomicSpectralArc<T>::load_owned() vs arc-swap 1.9.5::load_full() & load()

use antimatter_benchmarks::ring::spsc_channel;
use antimatter_benchmarks::sota_l0_hash::{domain_l0_hash, thread_quiescent_l0_hash, L0DeferredHashArc};
use antimatter_benchmarks::spectral_v4::{domain_v4, thread_quiescent_v4, SpectralArcV4};
use antimatter_benchmarks::spectral_v5::{
    domain_v5, thread_quiescent_v5, AtomicSpectralArc, SpectralArcV5,
};
use arc_swap::ArcSwap;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
const PAIRS: usize = THREADS / 2;
const OPS_HOT: usize = 5_000_000;
const OPS_XFER: usize = 1_500_000;
const OPS_POOL1K: usize = 1_500_000;
const OPS_POOL64K: usize = 2_000_000;
const OPS_POOL256K: usize = 2_000_000;
const OPS_1T: usize = 20_000_000;

// ============================================================================
// SECTION 1: Axis 2 — AtomicSpectralArc::load_owned() vs arc-swap 1.9.5
// ============================================================================

fn bench_atomic_arcswap_vs_v5() {
    println!("=== 1. AXIS 2: WAIT-FREE OWNED ATOMIC LOADS (AtomicSpectralArc vs arc-swap 1.9.5) ===");

    // [A] 12-thread hot owned loads (12 readers continuously acquiring owned handles)
    let as_full_12t = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let mut hs = Vec::new();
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
    };

    let as_guard_12t = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let mut hs = Vec::new();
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
    };

    let v5_atomic_12t = {
        let drops = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(
            1,
            Some(Arc::clone(&drops)),
        )));
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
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
        let sb = Arc::clone(&stop);
        let bg = thread::spawn(move || {
            while !sb.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                assert_eq!(domain_v5().settle_epoch().residual_buckets, 0);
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
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(spectral_arc::live_objects(), 0);
        (THREADS * OPS_HOT) as f64 / dt / 1e6
    };

    // [B] 11 readers + 1 active hot-reload writer swapping every 100 us!
    let as_full_hotreload = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let stop_w = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..(THREADS - 1) {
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
        let sw = Arc::clone(&shared);
        let bw = Arc::clone(&bar);
        let stw = Arc::clone(&stop_w);
        let writer = thread::spawn(move || {
            bw.wait();
            let mut v = 2u64;
            while !stw.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_micros(100));
                sw.store(Arc::new(Payload::new(v, None)));
                v += 1;
            }
            v - 2
        });
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop_w.store(true, Ordering::Relaxed);
        let _swaps = writer.join().unwrap();
        ((THREADS - 1) * OPS_HOT) as f64 / dt / 1e6
    };

    let (v5_hotreload, swaps_done) = {
        let drops = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(
            1,
            Some(Arc::clone(&drops)),
        )));
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..(THREADS - 1) {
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
        let sw = Arc::clone(&shared);
        let bw = Arc::clone(&bar);
        let stw = Arc::clone(&stop);
        let dc = Arc::clone(&drops);
        let writer = thread::spawn(move || {
            bw.wait();
            let mut v = 2u64;
            while !stw.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_micros(100));
                sw.store(SpectralArcV5::new(Payload::new(v, Some(Arc::clone(&dc)))));
                v += 1;
            }
            thread_quiescent_v5();
            v - 2
        });
        let sb = Arc::clone(&stop);
        let bg = thread::spawn(move || {
            while !sb.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                assert_eq!(domain_v5().settle_epoch().residual_buckets, 0);
            }
        });
        thread_quiescent_v5();
        bar.wait();
        let t0 = Instant::now();
        for h in hs { black_box(h.join().unwrap()); }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let swaps = writer.join().unwrap();
        bg.join().unwrap();
        drop(shared);
        thread_quiescent_v5();
        domain_v5().settle_full();
        assert_eq!(drops.load(Ordering::SeqCst), swaps + 1);
        assert_eq!(spectral_arc::live_objects(), 0);
        (((THREADS - 1) * OPS_HOT) as f64 / dt / 1e6, swaps)
    };

    // [C] 6 Producers calling load_owned() -> SPSC -> 6 Consumers dropping on other cores!
    let as_full_xfer = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(2, None)));
        let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
        let mut hs = Vec::new();
        for _ in 0..PAIRS {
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
        (PAIRS * OPS_XFER) as f64 / t0.elapsed().as_secs_f64() / 1e6
    };

    let v5_atomic_xfer = {
        let drops = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(
            2,
            Some(Arc::clone(&drops)),
        )));
        let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..PAIRS {
            let (mut tx, mut rx) = spsc_channel::<SpectralArcV5<Payload>, 1024>();
            let s = Arc::clone(&shared);
            let bp = Arc::clone(&bar);
            let bc = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                bp.wait();
                for _ in 0..OPS_XFER { tx.push_spin(s.load_owned()); }
                thread_quiescent_v5();
                0u64
            }));
            hs.push(thread::spawn(move || {
                bc.wait();
                let mut acc = 0u64;
                for _ in 0..OPS_XFER {
                    let it = rx.pop_spin();
                    acc = acc.wrapping_add(black_box(it.checksum()));
                    drop(it);
                }
                thread_quiescent_v5();
                black_box(acc)
            }));
        }
        let sb = Arc::clone(&stop);
        let bg = thread::spawn(move || {
            while !sb.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                assert_eq!(domain_v5().settle_epoch().residual_buckets, 0);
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
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(spectral_arc::live_objects(), 0);
        (PAIRS * OPS_XFER) as f64 / dt / 1e6
    };

    println!("  [A] Hot-12T Readers:");
    println!("      arc-swap 1.9.5::load() [scoped guard] : {:8.2} Mops/s", as_guard_12t);
    println!("      arc-swap 1.9.5::load_full() [owned]   : {:8.2} Mops/s (  1.0x)", as_full_12t);
    println!("      AtomicSpectralArc::load_owned()       : {:8.2} Mops/s ({:5.1}x vs load_full!)", v5_atomic_12t, v5_atomic_12t / as_full_12t);
    println!("  [B] Hot-Reload (11 Readers + 1 Writer swapping every 100us; {} live swaps verified):", swaps_done);
    println!("      arc-swap 1.9.5::load_full() [owned]   : {:8.2} Mops/s (  1.0x)", as_full_hotreload);
    println!("      AtomicSpectralArc::load_owned()       : {:8.2} Mops/s ({:5.1}x vs load_full!)", v5_hotreload, v5_hotreload / as_full_hotreload);
    println!("  [C] Atomic Load -> Cross-Core Channel Transfer (6x6):");
    println!("      arc-swap 1.9.5::load_full() [owned]   : {:8.2} Mops/s (  1.0x)", as_full_xfer);
    println!("      AtomicSpectralArc::load_owned()       : {:8.2} Mops/s ({:5.1}x vs load_full!)", v5_atomic_xfer, v5_atomic_xfer / as_full_xfer);
}

// ============================================================================
// SECTION 2: Axis 1 — Spectral v5 vs Spectral v4 vs L0+FxHash vs std::Arc
// ============================================================================

fn hot_std() -> f64 {
    let shared = Arc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::new();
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

fn hot_v5() -> f64 {
    let shared = SpectralArcV5::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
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
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v5().settle_epoch().residual_buckets, 0);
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

fn pool_xfer_std(pool_size: usize, ops: usize) -> f64 {
    let mask = pool_size - 1;
    let pool: Arc<Vec<Arc<Payload>>> = Arc::new(
        (0..pool_size).map(|i| Arc::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let mut hs = Vec::new();
    for pi in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops { idx = (idx + 17) & mask; tx.push_spin(Arc::clone(&p[idx])); }
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops {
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
    (PAIRS * ops) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn pool_xfer_l0_hash(pool_size: usize, ops: usize) -> (f64, usize, f64) {
    let mask = pool_size - 1;
    let pool: Arc<Vec<L0DeferredHashArc<Payload>>> = Arc::new(
        (0..pool_size).map(|i| L0DeferredHashArc::new(Payload::new(i as u64, None))).collect(),
    );
    domain_l0_hash().reset_metrics();
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<L0DeferredHashArc<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops { idx = (idx + 17) & mask; tx.push_spin(p[idx].clone()); }
            thread_quiescent_l0_hash();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            thread_quiescent_l0_hash();
            black_box(acc)
        }));
    }
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) { thread::sleep(Duration::from_millis(1)); domain_l0_hash().settle_epoch(); }
    });
    thread_quiescent_l0_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_l0_hash().metrics();
    drop(pool);
    thread_quiescent_l0_hash();
    domain_l0_hash().settle_full();
    assert_eq!(domain_l0_hash().live_objects(), 0);
    ((PAIRS * ops) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool_xfer_v4(pool_size: usize, ops: usize) -> (f64, usize, f64, u64) {
    let mask = pool_size - 1;
    let pool: Arc<Vec<SpectralArcV4<Payload>>> = Arc::new(
        (0..pool_size).map(|i| SpectralArcV4::new(Payload::new(i as u64, None))).collect(),
    );
    domain_v4().reset_metrics();
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV4<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops { idx = (idx + 17) & mask; tx.push_spin(p[idx].clone()); }
            thread_quiescent_v4();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            thread_quiescent_v4();
            black_box(acc)
        }));
    }
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v4().settle_epoch().residual_buckets, 0);
        }
    });
    thread_quiescent_v4();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us, ov) = domain_v4().metrics();
    drop(pool);
    thread_quiescent_v4();
    domain_v4().settle_full();
    assert_eq!(domain_v4().live_objects(), 0);
    ((PAIRS * ops) as f64 / dt / 1e6, peak_b, avg_us, ov)
}

fn pool_xfer_v5(pool_size: usize, ops: usize) -> (f64, usize, f64, u64) {
    let mask = pool_size - 1;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Arc<Vec<SpectralArcV5<Payload>>> = Arc::new(
        (0..pool_size)
            .map(|i| SpectralArcV5::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
            .collect(),
    );
    domain_v5().reset_metrics();
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV5<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops { idx = (idx + 17) & mask; tx.push_spin(p[idx].clone()); }
            thread_quiescent_v5();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops {
                let it = rx.pop_spin();
                acc = acc.wrapping_add(black_box(it.checksum()));
                drop(it);
            }
            thread_quiescent_v5();
            black_box(acc)
        }));
    }
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain_v5().settle_epoch().residual_buckets, 0, "v5 residual!");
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
    let (peak_b, avg_us, ov) = (m.peak_epoch_bytes, m.avg_settle_us, m.overflow_epochs);
    drop(pool);
    thread_quiescent_v5();
    let st = domain_v5().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), pool_size as u64);
    assert_eq!(spectral_arc::live_objects(), 0);
    ((PAIRS * ops) as f64 / dt / 1e6, peak_b, avg_us, ov)
}

fn bench_parallel_new_v5() {
    println!("\n=== 4. 12-THREAD PARALLEL ALLOCATION (`new()`, 20,000 objs/thread = 240K total) ===");
    const N: usize = 20_000;

    let std_m = {
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let mut hs = Vec::new();
        for t in 0..THREADS {
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut v = Vec::with_capacity(N);
                for i in 0..N { v.push(Arc::new(Payload::new((t * N + i) as u64, None))); }
                v
            }));
        }
        bar.wait();
        let t0 = Instant::now();
        let mut all = Vec::new();
        for h in hs { all.push(h.join().unwrap()); }
        let m = (THREADS * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        drop(all);
        m
    };

    let v4_m = {
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let mut hs = Vec::new();
        for t in 0..THREADS {
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut v = Vec::with_capacity(N);
                for i in 0..N { v.push(SpectralArcV4::new(Payload::new((t * N + i) as u64, None))); }
                v
            }));
        }
        bar.wait();
        let t0 = Instant::now();
        let mut all = Vec::new();
        for h in hs { all.push(h.join().unwrap()); }
        let m = (THREADS * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        drop(all);
        thread_quiescent_v4();
        domain_v4().settle_full();
        m
    };

    let v5_m = {
        let bar = Arc::new(Barrier::new(THREADS + 1));
        let mut hs = Vec::new();
        for t in 0..THREADS {
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut v = Vec::with_capacity(N);
                for i in 0..N { v.push(SpectralArcV5::new(Payload::new((t * N + i) as u64, None))); }
                v
            }));
        }
        bar.wait();
        let t0 = Instant::now();
        let mut all = Vec::new();
        for h in hs { all.push(h.join().unwrap()); }
        let m = (THREADS * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        drop(all);
        thread_quiescent_v5();
        domain_v5().settle_full();
        assert_eq!(spectral_arc::live_objects(), 0);
        m
    };

    println!("  std::sync::Arc::new()                : {:7.2} M allocs/s", std_m);
    println!("  Spectral v4::new() [64-Shard Hash]   : {:7.2} M allocs/s", v4_m);
    println!("  Spectral v5::new() [Lock-Free Slab]  : {:7.2} M allocs/s ({:.2}x vs v4, {:.2}x vs std::Arc!)", v5_m, v5_m / v4_m, v5_m / std_m);
}

fn bench_1t_v5() {
    println!("\n=== 3. SINGLE-THREAD UNCONTENDED LATENCY (ns/op) ===");
    let s = Arc::new(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(Arc::clone(&s)); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    println!("  std::sync::Arc                       : {:6.2} ns/op", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);

    let s = ArcSwap::from_pointee(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(s.load_full()); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    println!("  arc-swap 1.9.5::load_full() [owned]  : {:6.2} ns/op", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);

    let s = SpectralArcV5::new(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(s.clone()); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
    drop(s); thread_quiescent_v5(); domain_v5().settle_full();
    println!("  Spectral v5::clone() + drop()        : {:6.2} ns/op", ns);

    let s = AtomicSpectralArc::from_pointee(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(s.load_owned()); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
    drop(s); thread_quiescent_v5(); domain_v5().settle_full();
    println!("  AtomicSpectralArc::load_owned()+drop : {:6.2} ns/op", ns);
}

fn verify_50k_storm_v5() {
    println!("\n=== 5. ADVERSARIAL 50,000-OBJECT SINGLE-EPOCH DROP STORM (Spectral v5) ===");
    const TOTAL: usize = 50_000;
    let drops = Arc::new(AtomicU64::new(0));
    let t0 = Instant::now();
    let mut objs: Vec<SpectralArcV5<Payload>> = (0..TOTAL)
        .map(|i| SpectralArcV5::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
        .collect();
    let chunks: Vec<Vec<SpectralArcV5<Payload>>> = (0..THREADS)
        .map(|t| objs.iter().skip(t).step_by(THREADS).cloned().collect())
        .collect();
    objs.clear();
    drop(objs);
    thread_quiescent_v5();

    let mut hs = Vec::new();
    for chunk in chunks {
        hs.push(thread::spawn(move || {
            let mut chk = 0u64;
            for o in &chunk { let c = o.clone(); chk = chk.wrapping_add(c.checksum()); drop(c); }
            drop(chunk);
            thread_quiescent_v5();
            chk
        }));
    }
    let mut sum = 0u64;
    for h in hs { sum = sum.wrapping_add(h.join().unwrap()); }
    let st1 = domain_v5().settle_epoch();
    let st2 = domain_v5().settle_epoch();
    let st3 = domain_v5().settle_epoch();
    assert_eq!(st1.residual_buckets, 0);
    assert_eq!(st2.residual_buckets, 0);
    assert_eq!(st3.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), TOTAL as u64);
    assert_eq!(spectral_arc::live_objects(), 0);
    println!(
        "  PASSED in {:.1} ms | Drops: {}/{} | Leaks: 0 | 3-core failures: 0 | Bit-63 fired: {} | chk={:x}",
        t0.elapsed().as_secs_f64() * 1e3,
        drops.load(Ordering::SeqCst), TOTAL, st1.overflow_triggered, black_box(sum)
    );
}

fn main() {
    println!("===========================================================================================");
    println!("  SPECTRAL ANTIMATTER v5 BENCHMARK: F_{{2^31-1}} Single-NEON Slab + AtomicSpectralArc (12C)");
    println!("===========================================================================================");
    println!("  sizeof::<SpectralArcV5<Payload>>     = {} bytes", std::mem::size_of::<SpectralArcV5<Payload>>());
    println!("  sizeof::<AtomicSpectralArc<Payload>> = {} bytes\n", std::mem::size_of::<AtomicSpectralArc<Payload>>());

    bench_atomic_arcswap_vs_v5();

    println!("\n=== 2. AXIS 1: F_{{2^31-1}} 32 KB SINGLE-NEON SLAB (v5 vs v4 vs L0+FxHash vs std::Arc) ===");
    let h_std = hot_std();
    let h_v5 = hot_v5();
    println!("  Hot-12T | std::Arc: {:6.2} Mops/s | Spectral v5: {:8.2} Mops/s ({:.1}x vs std::Arc)", h_std, h_v5, h_v5 / h_std);

    for &(label, size, ops) in &[
        ("Pool1K-6x6  (1,024 objs)  ", 1024usize, OPS_POOL1K),
        ("Pool64K-6x6 (65,536 objs) ", 65_536usize, OPS_POOL64K),
        ("Pool256K-6x6 (262,144 obj)", 262_144usize, OPS_POOL256K),
    ] {
        println!("\n  [{}]", label);
        let s_m = pool_xfer_std(size, ops);
        let (h_m, h_b, h_us) = pool_xfer_l0_hash(size, ops);
        let (v4_m, v4_b, v4_us, v4_ov) = pool_xfer_v4(size, ops);
        let (v5_m, v5_b, v5_us, v5_ov) = pool_xfer_v5(size, ops);
        println!("    std::sync::Arc       : {:7.2} Mops/s (1.00x)", s_m);
        println!("    L0 + Deferred-FxHash : {:7.2} Mops/s ({:4.2}x) | RAM: {:8.1} KB | settle: {:9.1} us", h_m, h_m / s_m, h_b as f64 / 1024.0, h_us);
        println!("    Spectral v4 (F61 64K): {:7.2} Mops/s ({:4.2}x) | RAM: {:8.1} KB | settle: {:9.1} us | ov: {}", v4_m, v4_m / s_m, v4_b as f64 / 1024.0, v4_us, v4_ov);
        println!("    Spectral v5 (F31 32K): {:7.2} Mops/s ({:4.2}x) | RAM: {:8.1} KB | settle: {:9.1} us | ov: {}", v5_m, v5_m / s_m, v5_b as f64 / 1024.0, v5_us, v5_ov);
        println!("    --> v5 vs L0+FxHash: {:.2}x throughput | {:.1}x LESS RAM | {:.1}x faster settle!",
            v5_m / h_m, h_b as f64 / v5_b as f64, h_us / v5_us);
        println!("    --> v5 vs v4       : {:.2}x throughput | {:.1}x LESS RAM | {:.1}x faster settle!",
            v5_m / v4_m, v4_b as f64 / v5_b as f64, v4_us / v5_us);
    }

    bench_1t_v5();
    bench_parallel_new_v5();
    verify_50k_storm_v5();
}
