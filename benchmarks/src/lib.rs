//! Benchmark harness utilities and non-algebraic reference baselines (`BiasedArc`,
//! `Deferred-Log`, `Deferred-FxHash`, `L0 + Deferred-FxHash`) for comparing against `spectral-arc`.

pub mod ring;
pub mod sota;
pub mod sota_l0_hash;

/// Returns the benchmark worker thread count:
/// reads `SPECTRAL_THREADS` if set, otherwise uses `std::thread::available_parallelism()`
/// rounded down to an even count `>= 2` so SPSC producer/consumer pairs never oversubscribe.
pub fn bench_threads() -> usize {
    if let Some(n) = std::env::var("SPECTRAL_THREADS")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
    {
        return (n & !1).max(2);
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (cpus & !1).max(2)
}

/// Returns the number of Pub/Sub producer/subscriber pairs:
/// reads `SPECTRAL_PAIRS` if set, otherwise reserves up to 2 cores for the control plane + settler
/// on multi-core hosts (`((cpus - 2) / 2).max(1)` -> 5 pairs on 12 cores, 1 pair on 2 vCPUs).
pub fn bench_pubsub_pairs() -> usize {
    if let Some(n) = std::env::var("SPECTRAL_PAIRS")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
    {
        return n.max(1);
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    cpus.saturating_sub(2).div_euclid(2).max(1)
}

#[cfg(test)]
mod integration_tests {
    use spectral_arc::{AtomicSpectralArc, SpectralArc, domain, live_objects, quiescent};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    struct Tracked {
        id: u64,
        drops: Arc<AtomicU64>,
    }

    impl Drop for Tracked {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn test_atomic_concurrent_swap_quarantine_and_zero_leaks() {
        let drops = Arc::new(AtomicU64::new(0));
        let atomic = Arc::new(AtomicSpectralArc::from_pointee(Tracked {
            id: 0xABCD_0000,
            drops: Arc::clone(&drops),
        }));
        let stop = Arc::new(AtomicBool::new(false));

        let mut readers = Vec::new();
        for _ in 0..8 {
            let a = Arc::clone(&atomic);
            let s = Arc::clone(&stop);
            readers.push(thread::spawn(move || {
                let mut reads = 0u64;
                while !s.load(Ordering::Relaxed) {
                    let owned = a.load_owned();
                    assert_eq!(owned.id & 0xFFFF_0000, 0xABCD_0000, "corrupted/UAF payload!");
                    reads += 1;
                    drop(owned);
                }
                quiescent();
                reads
            }));
        }

        let stop_bg = Arc::clone(&stop);
        let settler = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_micros(250));
                let st = domain().settle_epoch();
                assert_eq!(st.residual_buckets, 0, "residual during swap stress!");
            }
        });

        const SWAPS: u64 = 5_000;
        for i in 1..=SWAPS {
            let next = SpectralArc::new(Tracked {
                id: 0xABCD_0000 | (i & 0xFFFF),
                drops: Arc::clone(&drops),
            });
            let old = atomic.swap(next);
            assert_eq!(old.id & 0xFFFF_0000, 0xABCD_0000);
            drop(old);
            if i % 64 == 0 {
                thread::yield_now();
            }
        }

        stop.store(true, Ordering::Relaxed);
        quiescent();
        let mut total_reads = 0u64;
        for r in readers {
            total_reads += r.join().unwrap();
        }
        settler.join().unwrap();
        assert!(total_reads > 1_000);

        drop(atomic);
        quiescent();
        let st = domain().settle_full();
        assert_eq!(st.residual_buckets, 0);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            SWAPS + 1,
            "every swapped object must be dropped exactly once"
        );
        assert_eq!(live_objects(), 0, "zero leaked objects");
    }
}
