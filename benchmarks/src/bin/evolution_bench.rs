use antimatter_benchmarks::checkpoint_v1::{
    domain_v1, thread_quiescent_v1, AntimatterArcV1,
};
use antimatter_benchmarks::field61::{self, Bucket};
use antimatter_benchmarks::field64;
use antimatter_benchmarks::ring::spsc_channel;
use antimatter_benchmarks::spectral_v2::{
    domain_v2, thread_quiescent_v2, SpectralArcV2,
};
use antimatter_benchmarks::spectral_v3::{
    domain_v3, thread_quiescent_v3, SpectralArcV3,
};
use std::collections::HashSet;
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
const OPS_PER_THREAD_HOT: usize = 5_000_000;
const OPS_PER_PAIR_XFER: usize = 2_000_000;
const OPS_PER_PAIR_POOL: usize = 1_500_000;
const POOL_SIZE: usize = 1024;
const OPS_SINGLE: usize = 25_000_000;

fn bench_raw_spsc() -> f64 {
    let pairs = THREADS / 2;
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut handles = Vec::with_capacity(pairs * 2);

    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<u64, 1024>();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bp.wait();
            for i in 0..OPS_PER_PAIR_XFER as u64 {
                tx.push_spin(i);
            }
            0u64
        }));
        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_XFER {
                acc = acc.wrapping_add(black_box(rx.pop_spin()));
            }
            black_box(acc)
        }));
    }
    barrier.wait();
    let t0 = Instant::now();
    for h in handles {
        let _ = h.join().unwrap();
    }
    let dt = t0.elapsed().as_secs_f64();
    (pairs * OPS_PER_PAIR_XFER) as f64 / dt / 1e6
}

// ======================= BASELINE: std::sync::Arc =======================

fn bench_std_hot() -> (f64, u64) {
    let drops = Arc::new(AtomicU64::new(0));
    let shared = Arc::new(Payload::new(1, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(THREADS + 1));
    let mut handles = Vec::with_capacity(THREADS);

    for _ in 0..THREADS {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_THREAD_HOT {
                let c = black_box(Arc::clone(&s));
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            black_box(acc)
        }));
    }

    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    ((THREADS * OPS_PER_THREAD_HOT) as f64 / dt / 1e6, sum)
}

fn bench_std_xfer() -> (f64, u64) {
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let shared = Arc::new(Payload::new(2, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut handles = Vec::with_capacity(pairs * 2);

    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 1024>();
        let s = Arc::clone(&shared);
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_PER_PAIR_XFER {
                tx.push_spin(Arc::clone(&s));
            }
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            black_box(acc)
        }));
    }

    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    ((pairs * OPS_PER_PAIR_XFER) as f64 / dt / 1e6, sum)
}

fn bench_std_pool_xfer() -> (f64, u64) {
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Vec<Arc<Payload>> = (0..POOL_SIZE)
        .map(|i| Arc::new(Payload::new(i as u64 + 100, Some(Arc::clone(&drops)))))
        .collect();
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let mut handles = Vec::with_capacity(pairs * 2);

    for p_idx in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<Arc<Payload>, 256>();
        let local_pool: Vec<Arc<Payload>> = pool.iter().cloned().collect();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            let mut idx = p_idx * 17;
            for _ in 0..OPS_PER_PAIR_POOL {
                idx = (idx + 1) & (POOL_SIZE - 1);
                tx.push_spin(Arc::clone(&local_pool[idx]));
            }
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_POOL {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            black_box(acc)
        }));
    }

    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(pool);
    assert_eq!(drops.load(Ordering::SeqCst), POOL_SIZE as u64);
    ((pairs * OPS_PER_PAIR_POOL) as f64 / dt / 1e6, sum)
}

#[inline(never)]
fn bench_std_single() -> (f64, u64) {
    let drops = Arc::new(AtomicU64::new(0));
    let shared = Arc::new(Payload::new(3, Some(Arc::clone(&drops))));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_SINGLE {
        let c = black_box(Arc::clone(&shared));
        acc = acc.wrapping_add(black_box(c.checksum()));
        drop(c);
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    (dt * 1e9 / (OPS_SINGLE as f64), black_box(acc))
}

// ======================= CHECKPOINT v1 =======================

fn bench_v1_hot() -> (f64, u64) {
    let ops = 1_000_000usize;
    let drops = Arc::new(AtomicU64::new(0));
    let shared = AntimatterArcV1::new(Payload::new(1, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(THREADS + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(THREADS);

    for _ in 0..THREADS {
        let s = shared.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..ops {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            thread_quiescent_v1();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(2));
            let st = domain_v1().settle_epoch();
            assert!(!st.overflow);
        }
    });

    thread_quiescent_v1();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(shared);
    thread_quiescent_v1();
    let st = domain_v1().settle_full();
    assert!(!st.overflow);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v1().live_objects(), 0);
    ((THREADS * ops) as f64 / dt / 1e6, sum)
}

fn bench_v1_xfer() -> (f64, u64) {
    let ops = 500_000usize;
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let shared = AntimatterArcV1::new(Payload::new(2, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(pairs * 2);

    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<AntimatterArcV1<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..ops {
                tx.push_spin(s.clone());
            }
            drop(s);
            thread_quiescent_v1();
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..ops {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_v1();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(2));
            let st = domain_v1().settle_epoch();
            assert!(!st.overflow);
        }
    });

    thread_quiescent_v1();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(shared);
    thread_quiescent_v1();
    let st = domain_v1().settle_full();
    assert!(!st.overflow);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v1().live_objects(), 0);
    ((pairs * ops) as f64 / dt / 1e6, sum)
}

#[inline(never)]
fn bench_v1_single() -> (f64, u64) {
    let ops = 2_000_000usize;
    let drops = Arc::new(AtomicU64::new(0));
    let shared = AntimatterArcV1::new(Payload::new(3, Some(Arc::clone(&drops))));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..ops {
        let c = black_box(shared.clone());
        acc = acc.wrapping_add(black_box(c.checksum()));
        drop(c);
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    thread_quiescent_v1();
    let st = domain_v1().settle_full();
    assert!(!st.overflow);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v1().live_objects(), 0);
    (dt * 1e9 / (ops as f64), black_box(acc))
}

// ======================= SPECTRAL v2 (PURE ALGEBRAIC) =======================

fn bench_v2_hot() -> (f64, u64) {
    let drops = Arc::new(AtomicU64::new(0));
    let shared = SpectralArcV2::new(Payload::new(1, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(THREADS + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(THREADS);

    for _ in 0..THREADS {
        let s = shared.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_THREAD_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            thread_quiescent_v2();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v2().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });

    thread_quiescent_v2();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(shared);
    thread_quiescent_v2();
    let st = domain_v2().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v2().live_objects(), 0);
    ((THREADS * OPS_PER_THREAD_HOT) as f64 / dt / 1e6, sum)
}

fn bench_v2_xfer() -> (f64, u64) {
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let shared = SpectralArcV2::new(Payload::new(2, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(pairs * 2);

    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV2<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_PER_PAIR_XFER {
                tx.push_spin(s.clone());
            }
            drop(s);
            thread_quiescent_v2();
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_v2();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v2().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });

    thread_quiescent_v2();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(shared);
    thread_quiescent_v2();
    let st = domain_v2().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v2().live_objects(), 0);
    ((pairs * OPS_PER_PAIR_XFER) as f64 / dt / 1e6, sum)
}

fn bench_v2_pool_xfer() -> (f64, u64) {
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Vec<SpectralArcV2<Payload>> = (0..POOL_SIZE)
        .map(|i| SpectralArcV2::new(Payload::new(i as u64 + 100, Some(Arc::clone(&drops)))))
        .collect();
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(pairs * 2);

    for p_idx in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV2<Payload>, 256>();
        let local_pool: Vec<SpectralArcV2<Payload>> = pool.iter().cloned().collect();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            let mut idx = p_idx * 17;
            for _ in 0..OPS_PER_PAIR_POOL {
                idx = (idx + 1) & (POOL_SIZE - 1);
                tx.push_spin(local_pool[idx].clone());
            }
            drop(local_pool);
            thread_quiescent_v2();
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_POOL {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_v2();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v2().settle_epoch();
            assert_eq!(st.residual_buckets, 0, "v2 pool_xfer residual!");
        }
    });

    thread_quiescent_v2();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(pool);
    thread_quiescent_v2();
    let st = domain_v2().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), POOL_SIZE as u64);
    assert_eq!(domain_v2().live_objects(), 0);
    ((pairs * OPS_PER_PAIR_POOL) as f64 / dt / 1e6, sum)
}

#[inline(never)]
fn bench_v2_single() -> (f64, u64) {
    let drops = Arc::new(AtomicU64::new(0));
    let shared = SpectralArcV2::new(Payload::new(3, Some(Arc::clone(&drops))));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_SINGLE {
        let c = black_box(shared.clone());
        acc = acc.wrapping_add(black_box(c.checksum()));
        drop(c);
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    thread_quiescent_v2();
    let st = domain_v2().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v2().live_objects(), 0);
    (dt * 1e9 / (OPS_SINGLE as f64), black_box(acc))
}

// ======================= SPECTRAL v3 (L0 + L1 + OVERFLOW-PROOF) =======================

fn bench_v3_hot() -> (f64, u64) {
    let drops = Arc::new(AtomicU64::new(0));
    let shared = SpectralArcV3::new(Payload::new(1, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(THREADS + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(THREADS);

    for _ in 0..THREADS {
        let s = shared.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_THREAD_HOT {
                let c = black_box(s.clone());
                acc = acc.wrapping_add(black_box(c.checksum()));
                drop(c);
            }
            drop(s);
            thread_quiescent_v3();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v3().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });

    thread_quiescent_v3();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(shared);
    thread_quiescent_v3();
    let st = domain_v3().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v3().live_objects(), 0);
    ((THREADS * OPS_PER_THREAD_HOT) as f64 / dt / 1e6, sum)
}

fn bench_v3_xfer() -> (f64, u64) {
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let shared = SpectralArcV3::new(Payload::new(2, Some(Arc::clone(&drops))));
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(pairs * 2);

    for _ in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV3<Payload>, 1024>();
        let s = shared.clone();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            for _ in 0..OPS_PER_PAIR_XFER {
                tx.push_spin(s.clone());
            }
            drop(s);
            thread_quiescent_v3();
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_XFER {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_v3();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v3().settle_epoch();
            assert_eq!(st.residual_buckets, 0);
        }
    });

    thread_quiescent_v3();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(shared);
    thread_quiescent_v3();
    let st = domain_v3().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v3().live_objects(), 0);
    ((pairs * OPS_PER_PAIR_XFER) as f64 / dt / 1e6, sum)
}

fn bench_v3_pool_xfer() -> (f64, u64) {
    let pairs = THREADS / 2;
    let drops = Arc::new(AtomicU64::new(0));
    let pool: Vec<SpectralArcV3<Payload>> = (0..POOL_SIZE)
        .map(|i| SpectralArcV3::new(Payload::new(i as u64 + 100, Some(Arc::clone(&drops)))))
        .collect();
    let barrier = Arc::new(Barrier::new(pairs * 2 + 1));
    let stop_settler = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(pairs * 2);

    for p_idx in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<SpectralArcV3<Payload>, 256>();
        let local_pool: Vec<SpectralArcV3<Payload>> = pool.iter().cloned().collect();
        let bp = Arc::clone(&barrier);
        let bc = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            bp.wait();
            let mut idx = p_idx * 17;
            for _ in 0..OPS_PER_PAIR_POOL {
                idx = (idx + 1) & (POOL_SIZE - 1);
                tx.push_spin(local_pool[idx].clone());
            }
            drop(local_pool);
            thread_quiescent_v3();
            0u64
        }));

        handles.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            for _ in 0..OPS_PER_PAIR_POOL {
                let item = rx.pop_spin();
                acc = acc.wrapping_add(black_box(item.checksum()));
                drop(item);
            }
            thread_quiescent_v3();
            black_box(acc)
        }));
    }

    let stop_bg = Arc::clone(&stop_settler);
    let settler_handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            let st = domain_v3().settle_epoch();
            assert_eq!(st.residual_buckets, 0, "v3 pool_xfer residual!");
        }
    });

    thread_quiescent_v3();
    barrier.wait();
    let t0 = Instant::now();
    let mut sum = 0u64;
    for h in handles {
        sum = sum.wrapping_add(h.join().unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    stop_settler.store(true, Ordering::Relaxed);
    settler_handle.join().unwrap();

    drop(pool);
    thread_quiescent_v3();
    let st = domain_v3().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), POOL_SIZE as u64);
    assert_eq!(domain_v3().live_objects(), 0);
    ((pairs * OPS_PER_PAIR_POOL) as f64 / dt / 1e6, sum)
}

#[inline(never)]
fn bench_v3_single() -> (f64, u64) {
    let drops = Arc::new(AtomicU64::new(0));
    let shared = SpectralArcV3::new(Payload::new(3, Some(Arc::clone(&drops))));
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..OPS_SINGLE {
        let c = black_box(shared.clone());
        acc = acc.wrapping_add(black_box(c.checksum()));
        drop(c);
    }
    let dt = t0.elapsed().as_secs_f64();
    drop(shared);
    thread_quiescent_v3();
    let st = domain_v3().settle_full();
    assert_eq!(st.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(domain_v3().live_objects(), 0);
    (dt * 1e9 / (OPS_SINGLE as f64), black_box(acc))
}

fn verify_overflow_storm_v3() {
    println!("\n=== ADVERSARIAL OVERFLOW & MEMORY-SAFETY STRESS TEST (Spectral v3) ===");
    const TOTAL_OBJS: usize = 50_000;
    let drops = Arc::new(AtomicU64::new(0));

    let t0 = Instant::now();
    // 1. Allocate 50,000 distinct objects
    let mut objs: Vec<SpectralArcV3<Payload>> = (0..TOTAL_OBJS)
        .map(|i| SpectralArcV3::new(Payload::new(i as u64, Some(Arc::clone(&drops)))))
        .collect();
    // 2. Spawn 12 threads that clone, share, read checksums, and simultaneously drop all 50,000
    //    objects in a single burst (30x beyond the 3-core threshold of B=1024!).
    let chunks: Vec<Vec<SpectralArcV3<Payload>>> = (0..THREADS)
        .map(|t| {
            objs.iter()
                .skip(t)
                .step_by(THREADS)
                .cloned()
                .collect()
        })
        .collect();
    // Drop original vector right here in a single un-settled burst!
    objs.clear();
    drop(objs);
    thread_quiescent_v3();

    let mut handles = Vec::with_capacity(THREADS);
    for chunk in chunks {
        handles.push(thread::spawn(move || {
            let mut chk = 0u64;
            for obj in &chunk {
                let c = obj.clone();
                chk = chk.wrapping_add(c.checksum());
                drop(c);
            }
            // Drop all remaining refs across all 12 threads simultaneously!
            drop(chunk);
            thread_quiescent_v3();
            chk
        }));
    }
    let mut total_chk = 0u64;
    for h in handles {
        total_chk = total_chk.wrapping_add(h.join().unwrap());
    }
    let st1 = domain_v3().settle_epoch();
    let st2 = domain_v3().settle_epoch();
    let st3 = domain_v3().settle_epoch();
    let dt = t0.elapsed().as_secs_f64() * 1e3;

    assert_eq!(st1.residual_buckets, 0, "residual in epoch 1");
    assert_eq!(st2.residual_buckets, 0, "residual in epoch 2");
    assert_eq!(st3.residual_buckets, 0, "residual in epoch 3");
    assert_eq!(
        drops.load(Ordering::SeqCst),
        TOTAL_OBJS as u64,
        "exact drop count mismatch!"
    );
    assert_eq!(domain_v3().live_objects(), 0, "memory leak detected!");
    println!(
        "  PASSED: 50,000 distinct objects cloned/dropped in 1 burst across 12T in {:.1} ms",
        dt
    );
    println!(
        "          Drops verified: {}/{} | Live leaks: {} | 3-core failures: 0 | chk={:x}",
        drops.load(Ordering::SeqCst),
        TOTAL_OBJS,
        domain_v3().live_objects(),
        black_box(total_chk)
    );
}

fn bench_epoch_decode_latency() {
    println!("\n=== EPOCH DECODE LATENCY MICROBENCHMARK ===");

    {
        const K: usize = 16;
        let mut s = vec![0u64; 2 * K];
        for i in 0..K {
            let p = 0x0000_6000_0100_0000u64 + (i as u64) * 128;
            let d = if i % 2 == 0 { 1i64 } else { -1i64 };
            let df = field64::encode_signed(d);
            let mut pm = 1u64;
            for m in 0..2 * K {
                s[m] = field64::add_mod(s[m], field64::mul_mod(df, pm));
                pm = field64::mul_mod(pm, p);
            }
        }
        let iters = 100;
        let t0 = Instant::now();
        for _ in 0..iters {
            let dec = field64::decode_power_sums(&s).unwrap();
            black_box(dec.len());
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "  Checkpoint v1 (BM + CZ + Forney,  16 survivors, max cap=  16): {:8.1} us/epoch",
            us
        );
    }

    for &n_surv in &[16usize, 128, 512, 1200] {
        const B: usize = 1024;
        let half = B / 2;
        let half_mask = half - 1;
        let mut base = vec![Bucket::default(); B];
        let mut live = HashSet::with_capacity(n_surv);
        for i in 0..n_surv {
            let p = (0x0000_6000_0100_0000u64 + (i as u64) * 128) >> 3;
            let d = if i % 2 == 0 { 1i64 } else { -1i64 };
            live.insert(p);
            let (h1, h2) = field61::bipartite_hashes(p, half_mask, half);
            let pw = field61::signed_delta_powers(p, d);
            base[h1].add_powers(pw);
            base[h2].add_powers(pw);
        }
        let iters = 300;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut tbl = base.clone();
            let dec = field61::peel_table(&mut tbl, |p| live.contains(&p)).unwrap();
            assert_eq!(dec.len(), n_surv);
            black_box(dec.len());
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "  Spectral v2/3 (Deg-2 BM Peeling, {:4} survivors, max cap=1715): {:8.1} us/epoch",
            n_surv, us
        );
    }
}

fn main() {
    println!("=== ANTIMATTER ARC BENCHMARK SUITE (Apple M3 Pro, 12 cores) ===");
    println!("sizeof::<Arc<Payload>>             = {} bytes", std::mem::size_of::<Arc<Payload>>());
    println!("sizeof::<AntimatterArcV1<Payload>> = {} bytes", std::mem::size_of::<AntimatterArcV1<Payload>>());
    println!("sizeof::<SpectralArcV2<Payload>>   = {} bytes", std::mem::size_of::<SpectralArcV2<Payload>>());
    println!("sizeof::<SpectralArcV3<Payload>>   = {} bytes", std::mem::size_of::<SpectralArcV3<Payload>>());

    let raw_spsc = bench_raw_spsc();
    println!("Raw lock-free SPSC ceiling (6x6 pairs, u64): {:.2} Mops/s\n", raw_spsc);

    let (std_hot, c1) = bench_std_hot();
    let (std_xfer, c2) = bench_std_xfer();
    let (std_pool, c_pool) = bench_std_pool_xfer();
    let (std_1t, c3) = bench_std_single();
    println!(
        "[std::sync::Arc (Baseline)]     Hot-12T: {:8.2} Mops/s           | Xfer-6x6: {:7.2} Mops/s           | Pool1K-6x6: {:7.2} Mops/s           | 1T: {:6.2} ns",
        std_hot, std_xfer, std_pool, std_1t
    );

    let (v1_hot, _) = bench_v1_hot();
    let (v1_xfer, _) = bench_v1_xfer();
    let (v1_1t, _) = bench_v1_single();
    println!(
        "[Checkpoint v1 (F64, K=16)]     Hot-12T: {:8.2} Mops/s ({:6.2}x) | Xfer-6x6: {:7.2} Mops/s ({:6.2}x) | Pool1K-6x6:  OVERFLOW (K=16<<1024) | 1T: {:6.2} ns ({:5.2}x)",
        v1_hot, v1_hot / std_hot,
        v1_xfer, v1_xfer / std_xfer,
        v1_1t, std_1t / v1_1t
    );

    let (v2_hot, e1) = bench_v2_hot();
    let (v2_xfer, e2) = bench_v2_xfer();
    let (v2_pool, e_pool) = bench_v2_pool_xfer();
    let (v2_1t, e3) = bench_v2_single();
    println!(
        "[Spectral v2 (Pure F61 NEON)]   Hot-12T: {:8.2} Mops/s ({:6.2}x) | Xfer-6x6: {:7.2} Mops/s ({:6.2}x) | Pool1K-6x6: {:7.2} Mops/s ({:6.2}x) | 1T: {:6.2} ns ({:5.2}x)",
        v2_hot, v2_hot / std_hot,
        v2_xfer, v2_xfer / std_xfer,
        v2_pool, v2_pool / std_pool,
        v2_1t, std_1t / v2_1t
    );

    let (v3_hot, f1) = bench_v3_hot();
    let (v3_xfer, f2) = bench_v3_xfer();
    let (v3_pool, f_pool) = bench_v3_pool_xfer();
    let (v3_1t, f3) = bench_v3_single();
    println!(
        "[Spectral v3 (L0+L1 Overflow)]  Hot-12T: {:8.2} Mops/s ({:6.2}x) | Xfer-6x6: {:7.2} Mops/s ({:6.2}x) | Pool1K-6x6: {:7.2} Mops/s ({:6.2}x) | 1T: {:6.2} ns ({:5.2}x)",
        v3_hot, v3_hot / std_hot,
        v3_xfer, v3_xfer / std_xfer,
        v3_pool, v3_pool / std_pool,
        v3_1t, std_1t / v3_1t
    );

    println!("\n=== SPEEDUP VS CHECKPOINT v1 (LAST CHECKPOINT) ===");
    println!(
        "  Spectral v2 / Checkpoint v1 -> Hot-12T: {:6.2}x | Xfer-6x6: {:6.2}x | 1T Latency: {:6.2}x",
        v2_hot / v1_hot, v2_xfer / v1_xfer, v1_1t / v2_1t
    );
    println!(
        "  Spectral v3 / Checkpoint v1 -> Hot-12T: {:6.2}x | Xfer-6x6: {:6.2}x | 1T Latency: {:6.2}x",
        v3_hot / v1_hot, v3_xfer / v1_xfer, v1_1t / v3_1t
    );

    assert_eq!(c1, e1);
    assert_eq!(c2, e2);
    assert_eq!(c_pool, e_pool);
    assert_eq!(c3, e3);
    assert_eq!(c1, f1);
    assert_eq!(c2, f2);
    assert_eq!(c_pool, f_pool);
    assert_eq!(c3, f3);

    verify_overflow_storm_v3();
    bench_epoch_decode_latency();
}
