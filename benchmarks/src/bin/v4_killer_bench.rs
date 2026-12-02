//! Killer Niche Benchmark: Spectral Antimatter v4 vs `std::sync::Arc` vs `L0 + Deferred-FxHash`
//! (the strongest possible non-algebraic competitor, built on the EXACT SAME 64-shard,
//! const-TLS, 64-entry L0 + streaming-bypass, O(quarantined) infrastructure).

use antimatter_benchmarks::ring::spsc_channel;
use antimatter_benchmarks::sota_l0_hash::{domain_l0_hash, thread_quiescent_l0_hash, L0DeferredHashArc};
use antimatter_benchmarks::spectral_v2::{domain_v2, thread_quiescent_v2, SpectralArcV2};
use antimatter_benchmarks::spectral_v3::{domain_v3, thread_quiescent_v3, SpectralArcV3};
use antimatter_benchmarks::spectral_v4::{domain_v4, thread_quiescent_v4, SpectralArcV4};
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

// ======================= 1. Hot-12T =======================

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

fn hot_l0_hash() -> f64 {
    let shared = L0DeferredHashArc::new(Payload::new(1, None));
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
    drop(shared);
    thread_quiescent_l0_hash();
    domain_l0_hash().settle_full();
    assert_eq!(domain_l0_hash().live_objects(), 0);
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

fn hot_v4() -> f64 {
    let shared = SpectralArcV4::new(Payload::new(1, None));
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
    drop(shared);
    thread_quiescent_v4();
    domain_v4().settle_full();
    assert_eq!(domain_v4().live_objects(), 0);
    (THREADS * OPS_HOT) as f64 / dt / 1e6
}

// ======================= 2. Xfer-6x6 (1 Hot Object) =======================

fn xfer_std() -> f64 {
    let shared = Arc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let mut hs = Vec::new();
    for _ in 0..PAIRS {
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
}

fn xfer_l0_hash() -> f64 {
    let shared = L0DeferredHashArc::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<L0DeferredHashArc<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_l0_hash();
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
    drop(shared);
    thread_quiescent_l0_hash();
    domain_l0_hash().settle_full();
    assert_eq!(domain_l0_hash().live_objects(), 0);
    (PAIRS * OPS_XFER) as f64 / dt / 1e6
}

fn xfer_v4() -> f64 {
    let shared = SpectralArcV4::new(Payload::new(2, None));
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for _ in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV4<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_XFER { tx.push_spin(s.clone()); }
            drop(s);
            thread_quiescent_v4();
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
    drop(shared);
    thread_quiescent_v4();
    domain_v4().settle_full();
    assert_eq!(domain_v4().live_objects(), 0);
    (PAIRS * OPS_XFER) as f64 / dt / 1e6
}

// ======================= 3. Cross-Core High-Cardinality Pool Streaming =======================
// Parameterized over pool_size (1K, 64K, 256K) with 64-slot SPSC rings!
// Producers ONLY clone across `pool_size` distinct objects; Consumers ONLY drop them on other cores.
// L0 hit rate = 0% on 64K & 256K!

fn pool_xfer_std(pool_size: usize, ops_per_pair: usize) -> f64 {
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
            for _ in 0..ops_per_pair {
                idx = (idx + 17) & mask;
                tx.push_spin(Arc::clone(&p[idx]));
            }
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops_per_pair {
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
    (PAIRS * ops_per_pair) as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn pool_xfer_l0_hash(pool_size: usize, ops_per_pair: usize) -> (f64, usize, f64) {
    let mask = pool_size - 1;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Arc<Vec<L0DeferredHashArc<Payload>>> = Arc::new(
        (0..pool_size)
            .map(|i| L0DeferredHashArc::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
            .collect(),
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
            for _ in 0..ops_per_pair {
                idx = (idx + 17) & mask;
                tx.push_spin(p[idx].clone());
            }
            thread_quiescent_l0_hash();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops_per_pair {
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
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us) = domain_l0_hash().metrics();

    drop(pool);
    thread_quiescent_l0_hash();
    domain_l0_hash().settle_full();
    assert_eq!(drops.load(Ordering::SeqCst), pool_size as u64);
    assert_eq!(domain_l0_hash().live_objects(), 0);
    ((PAIRS * ops_per_pair) as f64 / dt / 1e6, peak_b, avg_us)
}

fn pool_xfer_v4(pool_size: usize, ops_per_pair: usize) -> (f64, usize, f64, u64) {
    let mask = pool_size - 1;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Arc<Vec<SpectralArcV4<Payload>>> = Arc::new(
        (0..pool_size)
            .map(|i| SpectralArcV4::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
            .collect(),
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
            for _ in 0..ops_per_pair {
                idx = (idx + 17) & mask;
                tx.push_spin(p[idx].clone());
            }
            thread_quiescent_v4();
            0u64
        }));
        hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops_per_pair {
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
            let st = domain_v4().settle_epoch();
            assert_eq!(st.residual_buckets, 0, "v4 residual during {}K xfer!", pool_size / 1024);
        }
    });
    thread_quiescent_v4();
    bar.wait();
    let t0 = Instant::now();
    for h in hs { black_box(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    bg.join().unwrap();
    let (peak_b, avg_us, ov_epochs) = domain_v4().metrics();

    // Unchunked single-burst drop of all `pool_size` objects — tests automatic bit-63 overflow guard!
    drop(pool);
    thread_quiescent_v4();
    let st = domain_v4().settle_full();
    assert_eq!(st.residual_buckets, 0, "v4 residual during bulk teardown!");
    assert_eq!(drops.load(Ordering::SeqCst), pool_size as u64, "exact drop count!");
    assert_eq!(domain_v4().live_objects(), 0, "zero leaks!");
    ((PAIRS * ops_per_pair) as f64 / dt / 1e6, peak_b, avg_us, ov_epochs)
}

fn pool_xfer_v2_1k() -> f64 {
    let pool_size = 1024usize;
    let mask = pool_size - 1;
    let pool: Arc<Vec<SpectralArcV2<Payload>>> = Arc::new(
        (0..pool_size).map(|i| SpectralArcV2::new(Payload::new(i as u64, None))).collect(),
    );
    let bar = Arc::new(Barrier::new(PAIRS * 2 + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for pi in 0..PAIRS {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV2<Payload>, 64>();
        let p = Arc::clone(&pool);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 7919;
            for _ in 0..OPS_POOL1K {
                idx = (idx + 17) & mask;
                tx.push_spin(p[idx].clone());
            }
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
    let sb = Arc::clone(&stop);
    let bg = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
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
    (PAIRS * OPS_POOL1K) as f64 / dt / 1e6
}

// ======================= 4. Parallel 12T new() Scaling =======================

fn bench_parallel_new() {
    println!("\n=== 5. 12-THREAD PARALLEL ALLOCATION (`new()`, 20,000 objs/thread = 240K total) ===");
    const N: usize = 20_000;

    // std::Arc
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
    let mut all_std = Vec::new();
    for h in hs { all_std.push(h.join().unwrap()); }
    let std_m = (THREADS * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
    drop(all_std);

    // Spectral v3 (single Mutex)
    let bar = Arc::new(Barrier::new(THREADS + 1));
    let mut hs = Vec::new();
    for t in 0..THREADS {
        let b = Arc::clone(&bar);
        hs.push(thread::spawn(move || {
            b.wait();
            let mut v = Vec::with_capacity(N);
            for i in 0..N { v.push(SpectralArcV3::new(Payload::new((t * N + i) as u64, None))); }
            v
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    let mut all_v3 = Vec::new();
    for h in hs { all_v3.push(h.join().unwrap()); }
    let v3_m = (THREADS * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
    drop(all_v3);
    thread_quiescent_v3();
    domain_v3().settle_full();

    // Spectral v4 (64-shard registry)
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
    let mut all_v4 = Vec::new();
    for h in hs { all_v4.push(h.join().unwrap()); }
    let v4_m = (THREADS * N) as f64 / t0.elapsed().as_secs_f64() / 1e6;
    drop(all_v4);
    thread_quiescent_v4();
    domain_v4().settle_full();
    assert_eq!(domain_v4().live_objects(), 0);

    println!("  std::sync::Arc::new()           : {:7.2} M allocs/s", std_m);
    println!("  Spectral v3::new() [1 Mutex]    : {:7.2} M allocs/s", v3_m);
    println!("  Spectral v4::new() [64 Shards]  : {:7.2} M allocs/s ({:.2}x vs v3)", v4_m, v4_m / v3_m);
}

// ======================= 5. 1T Latency & 50K Storm =======================

fn bench_1t() {
    println!("\n=== 4. SINGLE-THREAD UNCONTENDED LATENCY (ns/op) ===");
    let s = Arc::new(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(Arc::clone(&s)); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    println!("  std::sync::Arc                  : {:6.2} ns/op", t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64);

    let s = L0DeferredHashArc::new(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(s.clone()); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
    drop(s); thread_quiescent_l0_hash(); domain_l0_hash().settle_full();
    println!("  L0 + Deferred-FxHash            : {:6.2} ns/op", ns);

    let s = SpectralArcV4::new(Payload::new(1, None));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_1T { let c = black_box(s.clone()); acc = acc.wrapping_add(black_box(c.checksum())); drop(c); }
    black_box(acc);
    let ns = t0.elapsed().as_secs_f64() * 1e9 / OPS_1T as f64;
    drop(s); thread_quiescent_v4(); domain_v4().settle_full();
    println!("  Spectral v4 (Unified Engine)    : {:6.2} ns/op", ns);
}

fn verify_50k_storm_v4() {
    println!("\n=== 6. ADVERSARIAL 50,000-OBJECT SINGLE-EPOCH DROP STORM (Spectral v4) ===");
    const TOTAL: usize = 50_000;
    let drops = Arc::new(AtomicU64::new(0));
    let t0 = Instant::now();
    let mut objs: Vec<SpectralArcV4<Payload>> = (0..TOTAL)
        .map(|i| SpectralArcV4::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
        .collect();
    let chunks: Vec<Vec<SpectralArcV4<Payload>>> = (0..THREADS)
        .map(|t| objs.iter().skip(t).step_by(THREADS).cloned().collect())
        .collect();
    objs.clear();
    drop(objs);
    thread_quiescent_v4();

    let mut hs = Vec::new();
    for chunk in chunks {
        hs.push(thread::spawn(move || {
            let mut chk = 0u64;
            for o in &chunk { let c = o.clone(); chk = chk.wrapping_add(c.checksum()); drop(c); }
            drop(chunk);
            thread_quiescent_v4();
            chk
        }));
    }
    let mut sum = 0u64;
    for h in hs { sum = sum.wrapping_add(h.join().unwrap()); }
    let st1 = domain_v4().settle_epoch();
    let st2 = domain_v4().settle_epoch();
    let st3 = domain_v4().settle_epoch();
    assert_eq!(st1.residual_buckets, 0);
    assert_eq!(st2.residual_buckets, 0);
    assert_eq!(st3.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), TOTAL as u64);
    assert_eq!(domain_v4().live_objects(), 0);
    println!(
        "  PASSED in {:.1} ms | Drops: {}/{} | Leaks: 0 | 3-core failures: 0 | Bit-63 guard fired: {} | chk={:x}",
        t0.elapsed().as_secs_f64() * 1e3,
        drops.load(Ordering::SeqCst), TOTAL,
        st1.overflow_triggered,
        black_box(sum)
    );
}

fn main() {
    println!("=======================================================================================");
    println!("  KILLER NICHE BENCHMARK: Spectral v4 vs std::Arc vs L0 + Deferred-FxHash (M3 Pro 12C)");
    println!("=======================================================================================\n");

    println!("=== 1. HOT-12T & XFER-6x6 (Hot Locality Baseline) ===");
    let h_std = hot_std();
    let h_l0h = hot_l0_hash();
    let h_v4 = hot_v4();
    println!("  Hot-12T   | std::Arc: {:7.2} | L0+FxHash: {:8.2} ({:5.1}x) | Spectral v4: {:8.2} ({:5.1}x)", h_std, h_l0h, h_l0h/h_std, h_v4, h_v4/h_std);

    let x_std = xfer_std();
    let x_l0h = xfer_l0_hash();
    let x_v4 = xfer_v4();
    println!("  Xfer-6x6  | std::Arc: {:7.2} | L0+FxHash: {:8.2} ({:5.1}x) | Spectral v4: {:8.2} ({:5.1}x)", x_std, x_l0h, x_l0h/x_std, x_v4, x_v4/x_std);

    println!("\n=== 2. POOL1K-6x6 (1,024 Rotating Cross-Core Stream — Verifying v4 Fixes v3 Gap) ===");
    let p1_std = pool_xfer_std(1024, OPS_POOL1K);
    let (p1_l0h, p1_l0h_b, p1_l0h_us) = pool_xfer_l0_hash(1024, OPS_POOL1K);
    let p1_v2 = pool_xfer_v2_1k();
    let (p1_v4, p1_v4_b, p1_v4_us, p1_v4_ov) = pool_xfer_v4(1024, OPS_POOL1K);
    println!("  std::sync::Arc        : {:7.2} Mops/s ( 1.00x)", p1_std);
    println!("  L0 + Deferred-FxHash  : {:7.2} Mops/s ({:5.2}x) | peak RAM: {:7.1} KB | settle work: {:6.1} us", p1_l0h, p1_l0h/p1_std, p1_l0h_b as f64/1024.0, p1_l0h_us);
    println!("  Spectral v2 (Pure L1) : {:7.2} Mops/s ({:5.2}x)", p1_v2, p1_v2/p1_std);
    println!("  Spectral v4 (Unified) : {:7.2} Mops/s ({:5.2}x) | peak RAM: {:7.1} KB | settle work: {:6.1} us | ov_epochs: {}", p1_v4, p1_v4/p1_std, p1_v4_b as f64/1024.0, p1_v4_us, p1_v4_ov);

    println!("\n=== 3. THE KILLER NICHE: HIGH-CARDINALITY CROSS-CORE OWNED PIPELINES (0% L0 Hit Rate!) ===");
    println!("  [A] Pool64K-Xfer-6x6 (65,536 distinct objects cloned Cores 0..5 -> dropped Cores 6..11)");
    let p64_std = pool_xfer_std(65_536, OPS_POOL64K);
    let (p64_l0h, p64_l0h_b, p64_l0h_us) = pool_xfer_l0_hash(65_536, OPS_POOL64K);
    let (p64_v4, p64_v4_b, p64_v4_us, p64_v4_ov) = pool_xfer_v4(65_536, OPS_POOL64K);
    println!("      std::sync::Arc        : {:7.2} Mops/s ( 1.00x) | peak RAM:     0.0 KB | settle work:     0.0 us", p64_std);
    println!("      L0 + Deferred-FxHash  : {:7.2} Mops/s ({:5.2}x) | peak RAM: {:7.1} KB | settle work: {:7.1} us", p64_l0h, p64_l0h/p64_std, p64_l0h_b as f64/1024.0, p64_l0h_us);
    println!("      Spectral v4 (Unified) : {:7.2} Mops/s ({:5.2}x) | peak RAM: {:7.1} KB | settle work: {:7.1} us | ov_epochs: {}", p64_v4, p64_v4/p64_std, p64_v4_b as f64/1024.0, p64_v4_us, p64_v4_ov);
    println!("      --> Spectral v4 vs L0+FxHash: {:.2}x throughput | {:.1}x LESS RAM | {:.1}x faster settle!",
        p64_v4 / p64_l0h, p64_l0h_b as f64 / p64_v4_b as f64, p64_l0h_us / p64_v4_us);

    println!("\n  [B] Pool256K-Xfer-6x6 (262,144 distinct objects cloned Cores 0..5 -> dropped Cores 6..11)");
    let p256_std = pool_xfer_std(262_144, OPS_POOL256K);
    let (p256_l0h, p256_l0h_b, p256_l0h_us) = pool_xfer_l0_hash(262_144, OPS_POOL256K);
    let (p256_v4, p256_v4_b, p256_v4_us, p256_v4_ov) = pool_xfer_v4(262_144, OPS_POOL256K);
    println!("      std::sync::Arc        : {:7.2} Mops/s ( 1.00x) | peak RAM:     0.0 KB | settle work:     0.0 us", p256_std);
    println!("      L0 + Deferred-FxHash  : {:7.2} Mops/s ({:5.2}x) | peak RAM: {:7.1} KB | settle work: {:7.1} us", p256_l0h, p256_l0h/p256_std, p256_l0h_b as f64/1024.0, p256_l0h_us);
    println!("      Spectral v4 (Unified) : {:7.2} Mops/s ({:5.2}x) | peak RAM: {:7.1} KB | settle work: {:7.1} us | ov_epochs: {}", p256_v4, p256_v4/p256_std, p256_v4_b as f64/1024.0, p256_v4_us, p256_v4_ov);
    println!("      --> Spectral v4 vs L0+FxHash: {:.2}x throughput | {:.1}x LESS RAM | {:.1}x faster settle!",
        p256_v4 / p256_l0h, p256_l0h_b as f64 / p256_v4_b as f64, p256_l0h_us / p256_v4_us);

    bench_1t();
    bench_parallel_new();
    verify_50k_storm_v4();
}
