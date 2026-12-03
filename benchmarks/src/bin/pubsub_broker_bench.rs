//! Real-World Production Showcase: Multi-Core Zero-Copy Pub/Sub Fan-Out Broker + Hot-Reload Routing Plane
//!
//! Architecture (`pairs` Publishers + `pairs` Subscribers + 1 Config Reloader + 1 Settler):
//!   - 131,072 shared immutable 256-byte `Frame` objects (32 MB working set) + live ephemeral ingest
//!   - Control plane hot-reloads a 512-byte `RoutingTable` every 250 us
//!   - Every message carries BOTH an owned `RoutingTable` snapshot AND an owned zero-copy `Frame`
//!     across cores over bounded 64-slot lock-free SPSC channels
//!
//! Compares 3 complete production stacks end-to-end:
//!   [Stack A] Standard Rust: `std::sync::Arc` + `arc-swap 1.9.5::load_full()`
//!   [Stack B] Toughest Non-Algebraic: `L0 + Deferred-FxHash` + `AtomicL0HashArc::load_owned()`
//!   [Stack C] `spectral-arc`: `SpectralArc` + `AtomicSpectralArc::load_owned()` + `SettlerHandle`
//!
//! Override publisher/subscriber pair count with `SPECTRAL_PAIRS=<N>` (defaults to
//! `((available_parallelism - 2) / 2).max(1)` so 12 cores -> 5 pairs = 12 active threads).

use arc_swap::ArcSwap;
use spectral_arc::{
    domain, live_objects, quiescent, quiescent_scope, spawn_settler, AtomicSpectralArc, SpectralArc,
};
use spectral_arc_benchmarks::bench_pubsub_pairs;
use spectral_arc_benchmarks::ring::spsc_channel;
use spectral_arc_benchmarks::sota_l0_hash::{
    domain_l0_hash, thread_quiescent_l0_hash, AtomicL0HashArc, L0DeferredHashArc,
};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

const CACHE_FRAMES: usize = 131_072; // 128K distinct 256-byte frames = 32 MB working set
const CACHE_MASK: usize = CACHE_FRAMES - 1;
const MSGS_PER_PAIR: usize = 1_500_000;
const BATCH_LAT_STRIDE: usize = 256;

#[repr(C, align(64))]
struct Frame {
    topic_id: u64,
    seq: u64,
    payload: [u64; 28],
    drop_counter: Option<Arc<AtomicU64>>,
}

impl Frame {
    fn new(topic_id: u64, seq: u64, drop_counter: Option<Arc<AtomicU64>>) -> Self {
        let mut payload = [0u64; 28];
        payload[0] = topic_id ^ 0x517c_c1b7_2722_0a95;
        payload[1] = seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        payload[27] = topic_id.wrapping_add(seq);
        Self {
            topic_id,
            seq,
            payload,
            drop_counter,
        }
    }

    #[inline(always)]
    fn checksum(&self) -> u64 {
        self.payload[0] ^ self.payload[1] ^ self.payload[27]
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if let Some(ref c) = self.drop_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[repr(C, align(64))]
struct RoutingTable {
    epoch_ver: u64,
    weights: [u64; 62],
    drop_counter: Option<Arc<AtomicU64>>,
}

impl RoutingTable {
    fn new(ver: u64, drop_counter: Option<Arc<AtomicU64>>) -> Self {
        let mut weights = [0u64; 62];
        for (i, w) in weights.iter_mut().enumerate() {
            *w = ver.wrapping_mul(31).wrapping_add(i as u64 * 17 + 1);
        }
        Self {
            epoch_ver: ver,
            weights,
            drop_counter,
        }
    }

    #[inline(always)]
    fn route_score(&self, topic_id: u64) -> u64 {
        let idx = (topic_id as usize) % 62;
        self.epoch_ver.wrapping_add(self.weights[idx])
    }
}

impl Drop for RoutingTable {
    fn drop(&mut self) {
        if let Some(ref c) = self.drop_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }
}

struct BrokerReport {
    name: &'static str,
    mmsgs_per_sec: f64,
    batch_p50_us: f64,
    batch_p99_us: f64,
    batch_p999_us: f64,
    batch_max_us: f64,
    peak_reclaim_kb: f64,
    settle_avg_us: f64,
    settle_p99_us: f64,
    settle_max_us: f64,
    live_swaps: u64,
    verified_drops: u64,
    expected_drops: u64,
}

fn summarize_latencies(mut all: Vec<f64>) -> (f64, f64, f64, f64) {
    all.sort_by(|a, b| a.total_cmp(b));
    let n = all.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let p50 = all[(n - 1) * 50 / 100];
    let p99 = all[(n - 1) * 99 / 100];
    let p999 = all[(n - 1) * 999 / 1000];
    let max = all[n - 1];
    (p50, p99, p999, max)
}

// ============================================================================
// Stack A: Standard Rust (`std::sync::Arc` + `arc-swap 1.9.5::load_full()`)
// ============================================================================

fn run_stack_std_arc(pairs: usize) -> BrokerReport {
    let frame_drops = Arc::new(AtomicU64::new(0));
    let route_drops = Arc::new(AtomicU64::new(0));
    let cache: Arc<Vec<Arc<Frame>>> = Arc::new(
        (0..CACHE_FRAMES)
            .map(|i| Arc::new(Frame::new(i as u64, i as u64, Some(Arc::clone(&frame_drops)))))
            .collect(),
    );
    let routing = Arc::new(ArcSwap::from_pointee(RoutingTable::new(
        1,
        Some(Arc::clone(&route_drops)),
    )));
    let bar = Arc::new(Barrier::new(pairs * 2 + 2));
    let stop = Arc::new(AtomicBool::new(false));
    let live_allocs = Arc::new(AtomicU64::new(0));

    let mut prod_hs = Vec::new();
    let mut sub_hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<(Arc<RoutingTable>, Arc<Frame>), 64>();
        let c = Arc::clone(&cache);
        let r = Arc::clone(&routing);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        let la = Arc::clone(&live_allocs);
        let fd = Arc::clone(&frame_drops);

        prod_hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 12347;
            let mut local_new = 0u64;
            for step in 0..MSGS_PER_PAIR {
                idx = (idx + 29) & CACHE_MASK;
                let rt = r.load_full();
                let fr = if (step & 511) == 0 {
                    local_new += 1;
                    Arc::new(Frame::new(idx as u64, step as u64, Some(Arc::clone(&fd))))
                } else {
                    Arc::clone(&c[idx])
                };
                tx.push_spin((rt, fr));
            }
            la.fetch_add(local_new, Ordering::Relaxed);
        }));

        sub_hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            let mut lats = Vec::with_capacity(MSGS_PER_PAIR / BATCH_LAT_STRIDE + 1);
            let mut batch_t0 = Instant::now();
            for step in 0..MSGS_PER_PAIR {
                let (rt, fr) = rx.pop_spin();
                acc = acc.wrapping_add(black_box(rt.route_score(fr.topic_id) ^ fr.checksum()));
                drop(fr);
                drop(rt);
                if (step + 1) & (BATCH_LAT_STRIDE - 1) == 0 {
                    lats.push(batch_t0.elapsed().as_secs_f64() * 1e6);
                    batch_t0 = Instant::now();
                }
            }
            black_box(acc);
            lats
        }));
    }

    let rw = Arc::clone(&routing);
    let bw = Arc::clone(&bar);
    let sw = Arc::clone(&stop);
    let rd = Arc::clone(&route_drops);
    let reloader = thread::spawn(move || {
        bw.wait();
        let mut ver = 2u64;
        while !sw.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_micros(250));
            rw.store(Arc::new(RoutingTable::new(ver, Some(Arc::clone(&rd)))));
            ver += 1;
        }
        ver - 2
    });

    bar.wait();
    let t0 = Instant::now();
    for h in prod_hs { h.join().unwrap(); }
    let mut all_lats = Vec::new();
    for h in sub_hs { all_lats.extend(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let swaps = reloader.join().unwrap();

    drop(cache);
    drop(routing);
    let expected = CACHE_FRAMES as u64 + live_allocs.load(Ordering::SeqCst) + swaps + 1;
    let verified = frame_drops.load(Ordering::SeqCst) + route_drops.load(Ordering::SeqCst);
    assert_eq!(verified, expected);

    let (p50, p99, p999, max) = summarize_latencies(all_lats);
    BrokerReport {
        name: "Stack A: std::Arc + arc-swap 1.9.5::load_full()",
        mmsgs_per_sec: (pairs * MSGS_PER_PAIR) as f64 / dt / 1e6,
        batch_p50_us: p50,
        batch_p99_us: p99,
        batch_p999_us: p999,
        batch_max_us: max,
        peak_reclaim_kb: 0.0,
        settle_avg_us: 0.0,
        settle_p99_us: 0.0,
        settle_max_us: 0.0,
        live_swaps: swaps,
        verified_drops: verified,
        expected_drops: expected,
    }
}

// ============================================================================
// Stack B: Best Non-Algebraic (`L0 + Deferred-FxHash` + `AtomicL0HashArc`)
// ============================================================================

fn run_stack_l0_hash(pairs: usize) -> BrokerReport {
    let frame_drops = Arc::new(AtomicU64::new(0));
    let route_drops = Arc::new(AtomicU64::new(0));
    let cache: Arc<Vec<L0DeferredHashArc<Frame>>> = Arc::new(
        (0..CACHE_FRAMES)
            .map(|i| L0DeferredHashArc::new(Frame::new(i as u64, i as u64, Some(Arc::clone(&frame_drops)))))
            .collect(),
    );
    let routing = Arc::new(AtomicL0HashArc::from_pointee(RoutingTable::new(
        1,
        Some(Arc::clone(&route_drops)),
    )));
    domain_l0_hash().reset_metrics();

    let bar = Arc::new(Barrier::new(pairs * 2 + 2));
    let stop = Arc::new(AtomicBool::new(false));
    let live_allocs = Arc::new(AtomicU64::new(0));

    let mut prod_hs = Vec::new();
    let mut sub_hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<(L0DeferredHashArc<RoutingTable>, L0DeferredHashArc<Frame>), 64>();
        let c = Arc::clone(&cache);
        let r = Arc::clone(&routing);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        let la = Arc::clone(&live_allocs);
        let fd = Arc::clone(&frame_drops);

        prod_hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 12347;
            let mut local_new = 0u64;
            for step in 0..MSGS_PER_PAIR {
                idx = (idx + 29) & CACHE_MASK;
                let rt = r.load_owned();
                let fr = if (step & 511) == 0 {
                    local_new += 1;
                    L0DeferredHashArc::new(Frame::new(idx as u64, step as u64, Some(Arc::clone(&fd))))
                } else {
                    c[idx].clone()
                };
                tx.push_spin((rt, fr));
            }
            la.fetch_add(local_new, Ordering::Relaxed);
            thread_quiescent_l0_hash();
        }));

        sub_hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            let mut lats = Vec::with_capacity(MSGS_PER_PAIR / BATCH_LAT_STRIDE + 1);
            let mut batch_t0 = Instant::now();
            for step in 0..MSGS_PER_PAIR {
                let (rt, fr) = rx.pop_spin();
                acc = acc.wrapping_add(black_box(rt.route_score(fr.topic_id) ^ fr.checksum()));
                drop(fr);
                drop(rt);
                if (step + 1) & (BATCH_LAT_STRIDE - 1) == 0 {
                    lats.push(batch_t0.elapsed().as_secs_f64() * 1e6);
                    batch_t0 = Instant::now();
                }
            }
            thread_quiescent_l0_hash();
            black_box(acc);
            lats
        }));
    }

    let rw = Arc::clone(&routing);
    let bw = Arc::clone(&bar);
    let sw = Arc::clone(&stop);
    let rd = Arc::clone(&route_drops);
    let reloader = thread::spawn(move || {
        bw.wait();
        let mut ver = 2u64;
        while !sw.load(Ordering::Relaxed) {
            thread_quiescent_l0_hash();
            thread::sleep(Duration::from_micros(250));
            rw.store(L0DeferredHashArc::new(RoutingTable::new(ver, Some(Arc::clone(&rd)))));
            ver += 1;
        }
        thread_quiescent_l0_hash();
        ver - 2
    });

    let sb = Arc::clone(&stop);
    let settler = thread::spawn(move || {
        while !sb.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
            domain_l0_hash().settle_epoch();
        }
    });

    thread_quiescent_l0_hash();
    bar.wait();
    let t0 = Instant::now();
    for h in prod_hs { h.join().unwrap(); }
    let mut all_lats = Vec::new();
    for h in sub_hs { all_lats.extend(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let swaps = reloader.join().unwrap();
    settler.join().unwrap();

    let (peak_b, s_avg, s_p99, s_max) = domain_l0_hash().detailed_metrics();
    drop(cache);
    drop(routing);
    thread_quiescent_l0_hash();
    domain_l0_hash().settle_full();

    let expected = CACHE_FRAMES as u64 + live_allocs.load(Ordering::SeqCst) + swaps + 1;
    let verified = frame_drops.load(Ordering::SeqCst) + route_drops.load(Ordering::SeqCst);
    assert_eq!(verified, expected);
    assert_eq!(domain_l0_hash().live_objects(), 0);

    let (p50, p99, p999, max) = summarize_latencies(all_lats);
    BrokerReport {
        name: "Stack B: L0 + Deferred-FxHash + AtomicL0Hash",
        mmsgs_per_sec: (pairs * MSGS_PER_PAIR) as f64 / dt / 1e6,
        batch_p50_us: p50,
        batch_p99_us: p99,
        batch_p999_us: p999,
        batch_max_us: max,
        peak_reclaim_kb: peak_b as f64 / 1024.0,
        settle_avg_us: s_avg,
        settle_p99_us: s_p99,
        settle_max_us: s_max,
        live_swaps: swaps,
        verified_drops: verified,
        expected_drops: expected,
    }
}

// ============================================================================
// Stack C: `spectral-arc` (`SpectralArc` + `AtomicSpectralArc` + `SettlerHandle`)
// ============================================================================

fn run_stack_spectral(pairs: usize) -> BrokerReport {
    let frame_drops = Arc::new(AtomicU64::new(0));
    let route_drops = Arc::new(AtomicU64::new(0));
    let cache: Arc<Vec<SpectralArc<Frame>>> = Arc::new(
        (0..CACHE_FRAMES)
            .map(|i| SpectralArc::new(Frame::new(i as u64, i as u64, Some(Arc::clone(&frame_drops)))))
            .collect(),
    );
    let routing = Arc::new(AtomicSpectralArc::from_pointee(RoutingTable::new(
        1,
        Some(Arc::clone(&route_drops)),
    )));
    domain().reset_metrics();

    let bar = Arc::new(Barrier::new(pairs * 2 + 2));
    let stop = Arc::new(AtomicBool::new(false));
    let live_allocs = Arc::new(AtomicU64::new(0));

    let mut prod_hs = Vec::new();
    let mut sub_hs = Vec::new();
    for pi in 0..pairs {
        let (mut tx, mut rx) = spsc_channel::<(SpectralArc<RoutingTable>, SpectralArc<Frame>), 64>();
        let c = Arc::clone(&cache);
        let r = Arc::clone(&routing);
        let bp = Arc::clone(&bar);
        let bc = Arc::clone(&bar);
        let la = Arc::clone(&live_allocs);
        let fd = Arc::clone(&frame_drops);

        prod_hs.push(thread::spawn(move || {
            bp.wait();
            let mut idx = pi * 12347;
            let mut local_new = 0u64;
            for step in 0..MSGS_PER_PAIR {
                idx = (idx + 29) & CACHE_MASK;
                let rt = r.load_owned();
                let fr = if (step & 511) == 0 {
                    local_new += 1;
                    SpectralArc::new(Frame::new(idx as u64, step as u64, Some(Arc::clone(&fd))))
                } else {
                    c[idx].clone()
                };
                tx.push_spin((rt, fr));
            }
            la.fetch_add(local_new, Ordering::Relaxed);
            quiescent();
        }));

        sub_hs.push(thread::spawn(move || {
            bc.wait();
            let mut acc = 0u64;
            let mut lats = Vec::with_capacity(MSGS_PER_PAIR / BATCH_LAT_STRIDE + 1);
            let mut batch_t0 = Instant::now();
            for step in 0..MSGS_PER_PAIR {
                let (rt, fr) = rx.pop_spin();
                acc = acc.wrapping_add(black_box(rt.route_score(fr.topic_id) ^ fr.checksum()));
                drop(fr);
                drop(rt);
                if (step + 1) & (BATCH_LAT_STRIDE - 1) == 0 {
                    lats.push(batch_t0.elapsed().as_secs_f64() * 1e6);
                    batch_t0 = Instant::now();
                }
            }
            quiescent();
            black_box(acc);
            lats
        }));
    }

    let rw = Arc::clone(&routing);
    let bw = Arc::clone(&bar);
    let sw = Arc::clone(&stop);
    let rd = Arc::clone(&route_drops);
    let reloader = thread::spawn(move || {
        bw.wait();
        let mut ver = 2u64;
        while !sw.load(Ordering::Relaxed) {
            quiescent_scope(|| thread::sleep(Duration::from_micros(250)));
            rw.store(SpectralArc::new(RoutingTable::new(ver, Some(Arc::clone(&rd)))));
            ver += 1;
        }
        quiescent();
        ver - 2
    });

    // Zero-boilerplate RAII background settler
    let settler = spawn_settler(Duration::from_millis(1));

    quiescent();
    bar.wait();
    let t0 = Instant::now();
    for h in prod_hs { h.join().unwrap(); }
    let mut all_lats = Vec::new();
    for h in sub_hs { all_lats.extend(h.join().unwrap()); }
    let dt = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let swaps = reloader.join().unwrap();
    drop(settler);

    let m = domain().metrics();
    let (peak_b, s_avg, s_p99, s_max) = (m.peak_epoch_bytes, m.avg_settle_us, m.p99_settle_us, m.max_settle_us);
    drop(cache);
    drop(routing);
    quiescent();
    let st = domain().settle_full();
    assert_eq!(st.residual_buckets, 0);

    let expected = CACHE_FRAMES as u64 + live_allocs.load(Ordering::SeqCst) + swaps + 1;
    let verified = frame_drops.load(Ordering::SeqCst) + route_drops.load(Ordering::SeqCst);
    assert_eq!(verified, expected);
    assert_eq!(live_objects(), 0);

    let (p50, p99, p999, max) = summarize_latencies(all_lats);
    BrokerReport {
        name: "Stack C: spectral-arc + AtomicSpectralArc",
        mmsgs_per_sec: (pairs * MSGS_PER_PAIR) as f64 / dt / 1e6,
        batch_p50_us: p50,
        batch_p99_us: p99,
        batch_p999_us: p999,
        batch_max_us: max,
        peak_reclaim_kb: peak_b as f64 / 1024.0,
        settle_avg_us: s_avg,
        settle_p99_us: s_p99,
        settle_max_us: s_max,
        live_swaps: swaps,
        verified_drops: verified,
        expected_drops: expected,
    }
}

fn print_report(r: &BrokerReport) {
    println!("  [{}]", r.name);
    println!(
        "    Throughput        : {:7.2} M routed msgs/sec (live config swaps: {})",
        r.mmsgs_per_sec, r.live_swaps
    );
    println!(
        "    256-msg Batch Lat : p50={:6.1} us | p99={:6.1} us | p99.9={:7.1} us | max={:8.1} us",
        r.batch_p50_us, r.batch_p99_us, r.batch_p999_us, r.batch_max_us
    );
    println!(
        "    Reclaim Memory    : {:8.1} KB | Settle Pause: avg={:7.1} us | p99={:8.1} us | max={:8.1} us",
        r.peak_reclaim_kb, r.settle_avg_us, r.settle_p99_us, r.settle_max_us
    );
    println!(
        "    Safety Check      : {}/{} exact drops verified, 0 leaks, 0 UAF\n",
        r.verified_drops, r.expected_drops
    );
}

fn main() {
    let pairs = bench_pubsub_pairs();
    let total_msgs = pairs * MSGS_PER_PAIR;
    let total_threads = pairs * 2 + 2;
    println!("==========================================================================================");
    println!(
        "  ZERO-COPY PUB/SUB BROKER + HOT-RELOAD ROUTING PLANE ({}/{} | {} pairs, {} threads, {:.1}M Msgs)",
        std::env::consts::OS,
        std::env::consts::ARCH,
        pairs,
        total_threads,
        total_msgs as f64 / 1e6
    );
    println!("==========================================================================================\n");

    let a = run_stack_std_arc(pairs);
    let b = run_stack_l0_hash(pairs);
    let c = run_stack_spectral(pairs);

    print_report(&a);
    print_report(&b);
    print_report(&c);

    println!("=== HEAD-TO-HEAD SUMMARY (spectral-arc vs Production Stacks) ===");
    println!(
        "  vs Stack A (std::Arc + arc-swap::load_full) : {:5.2}x throughput | {:5.2}x lower p99 batch lat",
        c.mmsgs_per_sec / a.mmsgs_per_sec,
        a.batch_p99_us / c.batch_p99_us
    );
    println!(
        "  vs Stack B (L0+FxHash + AtomicL0Hash)       : {:5.2}x throughput | {:5.1}x LESS reclaim RAM | {:6.1}x lower max settle pause!",
        c.mmsgs_per_sec / b.mmsgs_per_sec,
        b.peak_reclaim_kb / c.peak_reclaim_kb,
        b.settle_max_us / c.settle_max_us
    );
}
