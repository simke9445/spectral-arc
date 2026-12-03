//! Adversarial Symmetric Disjoint Churn & Zero-False-Positive Tests for Unconditional `A2`.
//!
//! Specifically targets the historical `GLOBAL_NET_BALANCE == 0` blind spot:
//! - Single-thread alternating `+1` on set A / `-1` on disjoint set B (`10,000` distinct survivors)
//! - 12-thread concurrent `+6,000` on set A / `-6,000` on disjoint set B (`12,000` distinct survivors)
//! - 48-thread high-core-count symmetric disjoint burst (`12,000` distinct survivors, adaptive stride)
//! - Zero-false-positive check on high-cardinality cross-core annihilating streams (`64K` objects)
//! - Zero-false-positive check on high-multiplicity few-object churn in Mode 1

use spectral_arc::{
    SpectralArc, domain, live_objects, quiescent, settle_epoch, settle_full, spawn_settler,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

struct Tracked {
    _id: u64,
    drops: Arc<AtomicU64>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn single_thread_alternating_symmetric_disjoint_burst() {
    const N: usize = 5_000;
    let n = N;
    let drops = Arc::new(AtomicU64::new(0));

    let set_a: Vec<SpectralArc<Tracked>> = (0..n)
        .map(|i| {
            SpectralArc::new(Tracked {
                _id: i as u64,
                drops: Arc::clone(&drops),
            })
        })
        .collect();
    let set_b: Vec<SpectralArc<Tracked>> = (0..n)
        .map(|i| {
            SpectralArc::new(Tracked {
                _id: (n + i) as u64,
                drops: Arc::clone(&drops),
            })
        })
        .collect();
    // Clean epoch boundary so all creations are settled before the symmetric burst.
    quiescent();
    let prep = settle_full();
    assert_eq!(prep.residual_buckets, 0);

    // Alternating +1 on A[i], -1 on disjoint B[i]: exact GLOBAL_NET_BALANCE == 0 at every step,
    // yet 2 * n distinct surviving objects (10,000 >> 3,430 3-core limit!).
    let mut retained_a = Vec::with_capacity(n);
    for (a, b) in set_a.iter().zip(set_b) {
        retained_a.push(a.clone());
        drop(b);
    }
    quiescent();
    let st = settle_epoch();
    assert_eq!(
        st.residual_buckets, 0,
        "symmetric disjoint burst must NEVER produce a 3-core failure!"
    );
    assert!(
        st.overflow_triggered,
        "Spectral Linear-Counting guard must fire Bit-63 even when GLOBAL_NET_BALANCE == 0"
    );

    // Wait 1 more epoch for B's quarantine -> all n objects in B dropped, all n in A still alive!
    let st2 = settle_epoch();
    assert_eq!(st2.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), n as u64);

    // Drop remaining handles to A and verify 0 leaks.
    drop(retained_a);
    drop(set_a);
    quiescent();
    let st3 = settle_full();
    assert_eq!(st3.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), (2 * n) as u64);
    assert_eq!(live_objects(), 0);
}

#[test]
fn multithread_12t_concurrent_symmetric_disjoint_burst() {
    const PAIRS: usize = 6;
    const PER_THREAD: usize = 1_000;
    let total_half = PAIRS * PER_THREAD; // 6,000 A + 6,000 B = 12,000 distinct survivors!
    let pairs = PAIRS;
    let per_thread = PER_THREAD;
    let drops = Arc::new(AtomicU64::new(0));

    let set_a: Arc<Vec<SpectralArc<Tracked>>> = Arc::new(
        (0..total_half)
            .map(|i| {
                SpectralArc::new(Tracked {
                    _id: i as u64,
                    drops: Arc::clone(&drops),
                })
            })
            .collect(),
    );
    let mut set_b: Vec<SpectralArc<Tracked>> = (0..total_half)
        .map(|i| {
            SpectralArc::new(Tracked {
                _id: (total_half + i) as u64,
                drops: Arc::clone(&drops),
            })
        })
        .collect();

    quiescent();
    assert_eq!(settle_full().residual_buckets, 0);

    let bar = Arc::new(Barrier::new(pairs * 2));
    let mut clone_handles = Vec::new();
    let mut drop_handles = Vec::new();

    for p in 0..pairs {
        let a_ref = Arc::clone(&set_a);
        let b_chunk: Vec<SpectralArc<Tracked>> = set_b.drain(..per_thread).collect();
        let b1 = Arc::clone(&bar);
        let b2 = Arc::clone(&bar);

        clone_handles.push(thread::spawn(move || {
            b1.wait();
            let mut retained = Vec::with_capacity(per_thread);
            for item in &a_ref[p * per_thread..(p + 1) * per_thread] {
                retained.push(item.clone());
            }
            quiescent();
            retained
        }));
        drop_handles.push(thread::spawn(move || {
            b2.wait();
            drop(b_chunk);
            quiescent();
        }));
    }
    let mut kept = Vec::new();
    for h in clone_handles {
        kept.push(h.join().unwrap());
    }
    for h in drop_handles {
        h.join().unwrap();
    }
    quiescent();

    let st = settle_epoch();
    assert_eq!(
        st.residual_buckets, 0,
        "12T concurrent symmetric disjoint burst must decode with 0 residual buckets"
    );
    assert!(
        st.overflow_triggered,
        "12T concurrent symmetric disjoint burst must fire Bit-63"
    );

    let st2 = settle_epoch();
    assert_eq!(st2.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), total_half as u64);

    drop(kept);
    drop(set_a);
    quiescent();
    assert_eq!(settle_full().residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), (2 * total_half) as u64);
    assert_eq!(live_objects(), 0);
}

#[cfg(not(miri))]
#[test]
fn high_thread_count_48t_symmetric_disjoint_burst() {
    const PAIRS: usize = 24; // 48 concurrent worker threads!
    const PER_THREAD: usize = 250; // 6,000 +1s and 6,000 -1s = 12,000 distinct survivors!
    const TOTAL_HALF: usize = PAIRS * PER_THREAD;
    let drops = Arc::new(AtomicU64::new(0));

    let set_a: Arc<Vec<SpectralArc<Tracked>>> = Arc::new(
        (0..TOTAL_HALF)
            .map(|i| {
                SpectralArc::new(Tracked {
                    _id: i as u64,
                    drops: Arc::clone(&drops),
                })
            })
            .collect(),
    );
    let mut set_b: Vec<SpectralArc<Tracked>> = (0..TOTAL_HALF)
        .map(|i| {
            SpectralArc::new(Tracked {
                _id: (TOTAL_HALF + i) as u64,
                drops: Arc::clone(&drops),
            })
        })
        .collect();

    quiescent();
    assert_eq!(settle_full().residual_buckets, 0);

    let bar = Arc::new(Barrier::new(PAIRS * 2));
    let mut clone_hs = Vec::with_capacity(PAIRS);
    let mut drop_hs = Vec::with_capacity(PAIRS);

    for p in 0..PAIRS {
        let a_ref = Arc::clone(&set_a);
        let b_chunk: Vec<SpectralArc<Tracked>> = set_b.drain(..PER_THREAD).collect();
        let b1 = Arc::clone(&bar);
        let b2 = Arc::clone(&bar);

        clone_hs.push(thread::spawn(move || {
            b1.wait();
            let mut out = Vec::with_capacity(PER_THREAD);
            for item in &a_ref[p * PER_THREAD..(p + 1) * PER_THREAD] {
                out.push(item.clone());
            }
            quiescent();
            out
        }));
        drop_hs.push(thread::spawn(move || {
            b2.wait();
            drop(b_chunk);
            quiescent();
        }));
    }

    let mut kept = Vec::with_capacity(PAIRS);
    for h in clone_hs {
        kept.push(h.join().unwrap());
    }
    for h in drop_hs {
        h.join().unwrap();
    }
    quiescent();

    let st = settle_epoch();
    assert_eq!(
        st.residual_buckets, 0,
        "48T symmetric disjoint burst must decode with 0 residual buckets"
    );
    assert!(
        st.overflow_triggered,
        "48T symmetric disjoint burst must fire Bit-63 via adaptive stride"
    );

    let st2 = settle_epoch();
    assert_eq!(st2.residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), TOTAL_HALF as u64);

    drop(kept);
    drop(set_a);
    quiescent();
    assert_eq!(settle_full().residual_buckets, 0);
    assert_eq!(drops.load(Ordering::SeqCst), (2 * TOTAL_HALF) as u64);
    assert_eq!(live_objects(), 0);
}

#[cfg(not(miri))]
#[test]
fn zero_false_positives_on_annihilating_stream_and_high_multiplicity() {
    // Part A: High-multiplicity single-object churn in Mode 1 must NEVER trigger Bit-63.
    {
        let drops = Arc::new(AtomicU64::new(0));
        let objs: Vec<SpectralArc<Tracked>> = (0..100)
            .map(|i| {
                SpectralArc::new(Tracked {
                    _id: i,
                    drops: Arc::clone(&drops),
                })
            })
            .collect();
        quiescent();
        assert_eq!(settle_full().residual_buckets, 0);
        domain().reset_metrics();

        // Force Mode 1 via 100 distinct objects, then hammer object 0 with +400 and object 1 with -400
        // net deltas (high multiplicity on only 2 surviving objects -> Z_128 <= 2 << 96!).
        let mut retained = Vec::with_capacity(400);
        for _ in 0..400 {
            retained.push(objs[1].clone());
        }
        quiescent();
        assert_eq!(settle_full().residual_buckets, 0);

        for o in &objs {
            let c = o.clone();
            drop(c);
        }
        let mut kept0 = Vec::with_capacity(400);
        for b in retained.into_iter() {
            kept0.push(objs[0].clone());
            drop(b);
        }
        quiescent();
        let st = settle_epoch();
        assert_eq!(st.residual_buckets, 0);
        assert!(
            !st.overflow_triggered,
            "high-multiplicity 2-object churn must NOT false-trigger Bit-63"
        );
        drop(kept0);
        drop(objs);
        quiescent();
        assert_eq!(settle_full().residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 100);
        assert_eq!(live_objects(), 0);
    }

    // Part B: 64K-object cross-core annihilating stream keeps overflow_epochs == 0.
    {
        const POOL: usize = 65_536;
        const OPS: usize = 200_000;
        let pool: Arc<Vec<SpectralArc<u64>>> = Arc::new((0..POOL as u64).map(SpectralArc::new).collect());
        quiescent();
        assert_eq!(settle_full().residual_buckets, 0);
        domain().reset_metrics();

        let settler = spawn_settler(Duration::from_millis(2));
        let mut hs = Vec::new();
        for t in 0..4usize {
            let (tx, rx) = std::sync::mpsc::sync_channel::<SpectralArc<u64>>(32);
            let p = Arc::clone(&pool);
            hs.push(thread::spawn(move || {
                let mut idx = t * 7919;
                for _ in 0..OPS {
                    idx = (idx + 17) & (POOL - 1);
                    tx.send(p[idx].clone()).unwrap();
                }
                quiescent();
            }));
            hs.push(thread::spawn(move || {
                let mut sum = 0u64;
                for _ in 0..OPS {
                    let item = rx.recv().unwrap();
                    sum = sum.wrapping_add(*item);
                    drop(item);
                }
                quiescent();
                std::hint::black_box(sum);
            }));
        }
        quiescent();
        for h in hs {
            h.join().unwrap();
        }
        drop(settler);
        let m = domain().metrics();
        assert_eq!(
            m.overflow_epochs, 0,
            "64K cross-core annihilating stream must keep constant L1 space (0 overflow epochs)"
        );
        drop(pool);
        quiescent();
        assert_eq!(settle_full().residual_buckets, 0);
        assert_eq!(live_objects(), 0);
    }
}
