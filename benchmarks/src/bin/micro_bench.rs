//! `spectral-arc` Core Microbenchmark Suite:
//! - Wait-free owned atomic loads (`AtomicSpectralArc::load_owned()` vs `arc-swap 1.9.5`)
//! - Constant-L1-space algebraic streaming (`SpectralArc` vs `std::sync::Arc` & `L0 + Deferred-FxHash`)
//! - Single-thread uncontended latency, parallel allocation (`new()`), and 50,000-object drop storm.
//!
//! Auto-scales to `std::thread::available_parallelism()` (override via `SPECTRAL_THREADS=<even>`).

use arc_swap::ArcSwap;
use spectral_arc::{AtomicSpectralArc, SpectralArc, domain, live_objects, quiescent};
use spectral_arc_benchmarks::bench_threads;
use spectral_arc_benchmarks::ring::spsc_channel;
use spectral_arc_benchmarks::sota_l0_hash::{
    L0DeferredHashArc, domain_l0_hash, thread_quiescent_l0_hash,
};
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

const OPS_HOT: usize = 5_000_000;
const OPS_XFER: usize = 1_500_000;
const OPS_POOL1K: usize = 1_500_000;
const OPS_POOL64K: usize = 2_000_000;
const OPS_POOL256K: usize = 2_000_000;
const OPS_1T: usize = 20_000_000;

fn bench_atomic_arcswap_vs_spectral(threads: usize, pairs: usize) {
    println!("=== 1. WAIT-FREE OWNED ATOMIC LOADS (AtomicSpectralArc vs arc-swap 1.9.5) ===");

    let as_full = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(threads + 1));
        let mut hs = Vec::new();
        for _ in 0..threads {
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
        for h in hs {
            black_box(h.join().unwrap());
        }
        (threads * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
    };

    let as_guard = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(threads + 1));
        let mut hs = Vec::new();
        for _ in 0..threads {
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
        for h in hs {
            black_box(h.join().unwrap());
        }
        (threads * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
    };

    let sp_atomic = {
        let drops = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(
            1,
            Some(Arc::clone(&drops)),
        )));
        let bar = Arc::new(Barrier::new(threads + 1));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..threads {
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
        let sb = Arc::clone(&stop);
        let bg = thread::spawn(move || {
            while !sb.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                assert_eq!(domain().settle_epoch().residual_buckets, 0);
            }
        });
        quiescent();
        bar.wait();
        let t0 = Instant::now();
        for h in hs {
            black_box(h.join().unwrap());
        }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        bg.join().unwrap();
        drop(shared);
        quiescent();
        domain().settle_full();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(live_objects(), 0);
        (threads * OPS_HOT) as f64 / dt / 1e6
    };

    let readers = (threads - 1).max(1);
    let as_full_hotreload = {
        let shared = Arc::new(ArcSwap::from_pointee(Payload::new(1, None)));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop_w = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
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
        for h in hs {
            black_box(h.join().unwrap());
        }
        let dt = t0.elapsed().as_secs_f64();
        stop_w.store(true, Ordering::Relaxed);
        let _swaps = writer.join().unwrap();
        (readers * OPS_HOT) as f64 / dt / 1e6
    };

    let (sp_hotreload, swaps_done) = {
        let drops = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(
            1,
            Some(Arc::clone(&drops)),
        )));
        let bar = Arc::new(Barrier::new(readers + 2));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..readers {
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
        let sw = Arc::clone(&shared);
        let bw = Arc::clone(&bar);
        let stw = Arc::clone(&stop);
        let dc = Arc::clone(&drops);
        let writer = thread::spawn(move || {
            bw.wait();
            let mut v = 2u64;
            while !stw.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_micros(100));
                sw.store(SpectralArc::new(Payload::new(v, Some(Arc::clone(&dc)))));
                v += 1;
            }
            quiescent();
            v - 2
        });
        let sb = Arc::clone(&stop);
        let bg = thread::spawn(move || {
            while !sb.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                assert_eq!(domain().settle_epoch().residual_buckets, 0);
            }
        });
        quiescent();
        bar.wait();
        let t0 = Instant::now();
        for h in hs {
            black_box(h.join().unwrap());
        }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let swaps = writer.join().unwrap();
        bg.join().unwrap();
        drop(shared);
        quiescent();
        domain().settle_full();
        assert_eq!(drops.load(Ordering::SeqCst), swaps + 1);
        assert_eq!(live_objects(), 0);
        ((readers * OPS_HOT) as f64 / dt / 1e6, swaps)
    };

    let as_full_xfer = {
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
                for _ in 0..OPS_XFER {
                    tx.push_spin(s.load_full());
                }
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
        for h in hs {
            black_box(h.join().unwrap());
        }
        (pairs * OPS_XFER) as f64 / t0.elapsed().as_secs_f64() / 1e6
    };

    let sp_atomic_xfer = {
        let drops = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(AtomicSpectralArc::from_pointee(Payload::new(
            2,
            Some(Arc::clone(&drops)),
        )));
        let bar = Arc::new(Barrier::new(pairs * 2 + 1));
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = Vec::new();
        for _ in 0..pairs {
            let (mut tx, mut rx) = spsc_channel::<SpectralArc<Payload>, 1024>();
            let s = Arc::clone(&shared);
            let bp = Arc::clone(&bar);
            let bc = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                bp.wait();
                for _ in 0..OPS_XFER {
                    tx.push_spin(s.load_owned());
                }
                quiescent();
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
                quiescent();
                black_box(acc)
            }));
        }
        let sb = Arc::clone(&stop);
        let bg = thread::spawn(move || {
            while !sb.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(1));
                assert_eq!(domain().settle_epoch().residual_buckets, 0);
            }
        });
        quiescent();
        bar.wait();
        let t0 = Instant::now();
        for h in hs {
            black_box(h.join().unwrap());
        }
        let dt = t0.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        bg.join().unwrap();
        drop(shared);
        quiescent();
        domain().settle_full();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(live_objects(), 0);
        (pairs * OPS_XFER) as f64 / dt / 1e6
    };

    println!("  [A] Hot-{}T Readers:", threads);
    println!("      arc-swap 1.9.5::load() [scoped guard] : {:8.2} Mops/s", as_guard);
    println!("      arc-swap 1.9.5::load_full() [owned]   : {:8.2} Mops/s (  1.0x)", as_full);
    println!(
        "      AtomicSpectralArc::load_owned()       : {:8.2} Mops/s ({:5.1}x vs load_full!)",
        sp_atomic,
        sp_atomic / as_full
    );
    println!(
        "  [B] Hot-Reload ({} Readers + 1 Writer swapping every 100us; {} live swaps verified):",
        readers, swaps_done
    );
    println!(
        "      arc-swap 1.9.5::load_full() [owned]   : {:8.2} Mops/s (  1.0x)",
        as_full_hotreload
    );
    println!(
        "      AtomicSpectralArc::load_owned()       : {:8.2} Mops/s ({:5.1}x vs load_full!)",
        sp_hotreload,
        sp_hotreload / as_full_hotreload
    );
    println!("  [C] Atomic Load -> Cross-Core Channel Transfer ({}x{}):", pairs, pairs);
    println!(
        "      arc-swap 1.9.5::load_full() [owned]   : {:8.2} Mops/s (  1.0x)",
        as_full_xfer
    );
    println!(
        "      AtomicSpectralArc::load_owned()       : {:8.2} Mops/s ({:5.1}x vs load_full!)",
        sp_atomic_xfer,
        sp_atomic_xfer / as_full_xfer
    );
}

fn hot_std(threads: usize) -> f64 {
    let shared = Arc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(threads + 1));
    let mut hs = Vec::new();
    for _ in 0..threads {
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
    for h in hs {
        black_box(h.join().unwrap());
    }
    (threads * OPS_HOT) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn hot_spectral(threads: usize) -> f64 {
    let shared = SpectralArc::new(Payload::new(1, None));
    let bar = Arc::new(Barrier::new(threads + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..threads {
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
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain().settle_epoch().residual_buckets, 0);
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs {
        black_box(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    drop(shared);
    quiescent();
    domain().settle_full();
    assert_eq!(live_objects(), 0);
    (threads * OPS_HOT) as f64 / dt / 1e6
}

fn pool_xfer_std(pairs: usize, pool_size: usize, ops: usize) -> f64 {
    let mask = pool_size - 1;
    let pool: Arc<Vec<Arc<Payload>>> = Arc::new(
        (0..pool_size)
            .map(|i| Arc::new(Payload::new(i as u64, None)))
            .collect(),
    );
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops {
                idx = (idx + 17) & mask;
                tx.push_spin(Arc::clone(&p[idx]));
            }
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
    for h in hs {
        black_box(h.join().unwrap());
    }
    (pairs * ops) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn pool_xfer_l0_hash(pairs: usize, pool_size: usize, ops: usize) -> (f64, usize, f64) {
    let mask = pool_size - 1;
    let pool: Arc<Vec<L0DeferredHashArc<Payload>>> = Arc::new(
        (0..pool_size)
            .map(|i| L0DeferredHashArc::new(Payload::new(i as u64, None)))
            .collect(),
    );
    domain_l0_hash().reset_metrics();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<L0DeferredHashArc<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops {
                idx = (idx + 17) & mask;
                tx.push_spin(p[idx].clone());
            }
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
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_l0_hash().settle_epoch();
        }
    });
    thread_quiescent_l0_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in hs {
        black_box(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_l0_hash().metrics();
    drop(pool);
    thread_quiescent_l0_hash();
    domain_l0_hash().settle_full();
    assert_eq!(domain_l0_hash().live_objects(), 0);
    ((pairs * ops) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool_xfer_spectral(pairs: usize, pool_size: usize, ops: usize) -> (f64, usize, f64, u64) {
    let mask = pool_size - 1;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Arc<Vec<SpectralArc<Payload>>> = Arc::new(
        (0..pool_size)
            .map(|i| SpectralArc::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
            .collect(),
    );
    domain().reset_metrics();
    let bar = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArc<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..ops {
                idx = (idx + 17) & mask;
                tx.push_spin(p[idx].clone());
            }
            quiescent();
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
            quiescent();
            black_box(acc)
        }));
    }
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            assert_eq!(domain().settle_epoch().residual_buckets, 0, "residual!");
        }
    });
    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in hs {
        black_box(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let m = domain().metrics();
    drop(pool);
    quiescent();
    let st = domain().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), pool_size as u64);
    assert_eq!(live_objects(), 0);
    (
        (pairs * ops) as f64 / dt / 1e6,
        m.peak_epoch_bytes,
        m.avg_settle_us,
        m.overflow_epochs,
    )
}

fn bench_parallel_new(threads: usize) {
    const N: usize = 20_000;
    println!(
        "\n=== 4. {}-THREAD PARALLEL ALLOCATION (`new()`, {} objs/thread = {}K total) ===",
        threads,
        N,
        (threads * N) / 1000
    );

    let std_m = {
        let bar = Arc::new(Barrier::new(threads + 1));
        let mut hs = Vec::new();
        for t in 0..threads {
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut v = Vec::with_capacity(N);
                for i in 0..N {
                    v.push(Arc::new(Payload::new((t * N + i) as u64, None)));
                }
                v
            }));
        }
        bar.wait();
        let t0 = Instant::now();
        let mut all = Vec::new();
        for h in hs {
            all.push(h.join().unwrap());
        }
        let m = (threads * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        drop(all);
        m
    };

    let sp_m = {
        let bar = Arc::new(Barrier::new(threads + 1));
        let mut hs = Vec::new();
        for t in 0..threads {
            let b = Arc::clone(&bar);
            hs.push(thread::spawn(move || {
                b.wait();
                let mut v = Vec::with_capacity(N);
                for i in 0..N {
                    v.push(SpectralArc::new(Payload::new((t * N + i) as u64, None)));
                }
                v
            }));
        }
        bar.wait();
        let t0 = Instant::now();
        let mut all = Vec::new();
        for h in hs {
            all.push(h.join().unwrap());
        }
        let m = (threads * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        drop(all);
        quiescent();
        domain().settle_full();
        assert_eq!(live_objects(), 0);
        m
    };

    println!("  std::sync::Arc::new()                : {:7.2} M allocs/s", std_m);
    println!(
        "  SpectralArc::new() [Lock-Free Slab]  : {:7.2} M allocs/s ({:.2}x vs std::Arc)",
        sp_m,
        sp_m / std_m
    );
}

fn bench_1t() {
    println!("\n=== 3. SINGLE-THREAD UNCONTENDED LATENCY (ns/op) ===");
    let s = Arc::new(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T {
        let c = black_box(Arc::clone(&s));
        acc = acc.wrapping_add(black_box(c.checksum()));
        drop(c);
    }
    black_box(acc);
    println!(
        "  std::sync::Arc                       : {:6.2} ns/op",
        t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64
    );

    let s = ArcSwap::from_pointee(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T {
        let c = black_box(s.load_full());
        acc = acc.wrapping_add(black_box(c.checksum()));
        drop(c);
    }
    black_box(acc);
    println!(
        "  arc-swap 1.9.5::load_full() [owned]  : {:6.2} ns/op",
        t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64
    );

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
    println!("  SpectralArc::clone() + drop()        : {:6.2} ns/op", ns);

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
    println!("  AtomicSpectralArc::load_owned()+drop : {:6.2} ns/op", ns);
}

fn verify_50k_storm(threads: usize) {
    println!("\n=== 5. ADVERSARIAL 50,000-OBJECT SINGLE-EPOCH DROP STORM ===");
    const TOTAL: usize = 50_000;
    let drops = Arc::new(AtomicU64::new(0));
    let t0 = Instant::now();
    let mut objs: Vec<SpectralArc<Payload>> = (0..TOTAL)
        .map(|i| SpectralArc::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
        .collect();
    let chunks: Vec<Vec<SpectralArc<Payload>>> = (0..threads)
        .map(|t| objs.iter().skip(t).step_by(threads).cloned().collect())
        .collect();
    objs.clear();
    drop(objs);
    quiescent();

    let mut hs = Vec::new();
    for chunk in chunks {
        hs.push(thread::spawn(move || {
            let mut chk = 0u64;
            for o in &chunk {
                let c = o.clone();
                chk = chk.wrapping_add(c.checksum());
                drop(c);
            }
            drop(chunk);
            quiescent();
            chk
        }));
    }
    let mut sum = 0u64;
    for h in hs {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let st1 = domain().settle_epoch();
    let st2 = domain().settle_epoch();
    let st3 = domain().settle_epoch();
    assert_eq!(st1.residual_buckets, 0);
    assert_eq!(st2.residual_buckets, 0);
    assert_eq!(st3.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), TOTAL as u64);
    assert_eq!(live_objects(), 0);
    println!(
        "  PASSED in {:.1} ms | Drops: {}/{} | Leaks: 0 | 3-core failures: 0 | Bit-63 fired: {} | chk={:x}",
        t0.elapsed().as_secs_f64() * 1e3,
        drops.load(Ordering::SeqCst),
        TOTAL,
        st1.overflow_triggered,
        black_box(sum)
    );
}

fn main() {
    let threads = bench_threads();
    let pairs = threads / 2;
    println!("===========================================================================================");
    println!(
        "  SPECTRAL-ARC BENCHMARK SUITE ({}/{}, {} worker threads, {}x{} SPSC)",
        std::env::consts::OS,
        std::env::consts::ARCH,
        threads,
        pairs,
        pairs
    );
    println!("===========================================================================================");
    println!(
        "  sizeof::<SpectralArc<Payload>>       = {} bytes",
        std::mem::size_of::<SpectralArc<Payload>>()
    );
    println!(
        "  sizeof::<AtomicSpectralArc<Payload>> = {} bytes\n",
        std::mem::size_of::<AtomicSpectralArc<Payload>>()
    );

    bench_atomic_arcswap_vs_spectral(threads, pairs);

    println!("\n=== 2. CONSTANT-L1-SPACE ALGEBRAIC STREAMING (spectral-arc vs L0+FxHash vs std::Arc) ===");
    let h_std = hot_std(threads);
    let h_sp = hot_spectral(threads);
    println!(
        "  Hot-{}T | std::Arc: {:6.2} Mops/s | spectral-arc: {:8.2} Mops/s ({:.1}x vs std::Arc)",
        threads,
        h_std,
        h_sp,
        h_sp / h_std
    );

    for &(label, size, ops) in &[
        ("Pool1K  (1,024 objs)", 1024usize, OPS_POOL1K),
        ("Pool64K (65,536 objs)", 65_536usize, OPS_POOL64K),
        ("Pool256K (262,144 objs)", 262_144usize, OPS_POOL256K),
    ] {
        println!("\n  [{} — {}x{}]", label, pairs, pairs);
        let s_m = pool_xfer_std(pairs, size, ops);
        let (h_m, h_b, h_us) = pool_xfer_l0_hash(pairs, size, ops);
        let (sp_m, sp_b, sp_us, sp_ov) = pool_xfer_spectral(pairs, size, ops);
        println!("    std::sync::Arc       : {:7.2} Mops/s (1.00x)", s_m);
        println!(
            "    L0 + Deferred-FxHash : {:7.2} Mops/s ({:4.2}x) | RAM: {:8.1} KB | settle: {:9.1} us",
            h_m,
            h_m / s_m,
            h_b as f64 / 1024.0,
            h_us
        );
        println!(
            "    spectral-arc         : {:7.2} Mops/s ({:4.2}x) | RAM: {:8.1} KB | settle: {:9.1} us | ov: {}",
            sp_m,
            sp_m / s_m,
            sp_b as f64 / 1024.0,
            sp_us,
            sp_ov
        );
        println!(
            "    --> vs L0+FxHash     : {:.2}x throughput | {:.1}x LESS RAM | {:.1}x faster settle!",
            sp_m / h_m,
            h_b as f64 / sp_b as f64,
            h_us / sp_us
        );
    }

    bench_1t();
    bench_parallel_new(threads);
    verify_50k_storm(threads);
}
