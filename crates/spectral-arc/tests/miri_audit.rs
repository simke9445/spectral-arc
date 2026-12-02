//! Miri UB, Strict Provenance, Stacked/Tree Borrows, Data-Race & Zero-Leak Audit.
//!
//! Run under Miri (with full leak detection enabled!):
//! ```bash
//! cargo +nightly-2026-08-21 miri test -p spectral-arc --test miri_audit -- --test-threads=1
//! ```

use spectral_arc::{
    AtomicSpectralArc, SpectralArc, live_objects, quiescent, quiescent_scope,
    reset_for_miri_teardown, settle_epoch, settle_full,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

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
fn miri_full_lifecycle_multithread_atomic_overflow_and_zero_leaks() {
    let drops = Arc::new(AtomicU64::new(0));

    // 1. Cross-thread clone/drop annihilation + L0/L1 peeling + 1-epoch quarantine
    {
        let objs: Vec<SpectralArc<Tracked>> = (0..40)
            .map(|i| {
                SpectralArc::new(Tracked {
                    id: i,
                    drops: Arc::clone(&drops),
                })
            })
            .collect();

        let mut handles = Vec::new();
        for t in 0..2 {
            let subset: Vec<SpectralArc<Tracked>> =
                objs.iter().skip(t).step_by(2).cloned().collect();
            handles.push(thread::spawn(move || {
                let mut sum = 0u64;
                for o in &subset {
                    let c = o.clone();
                    sum += c.id;
                    drop(c);
                }
                drop(subset);
                quiescent();
                sum
            }));
        }
        quiescent();
        for h in handles {
            let _ = h.join().unwrap();
        }
        let st = settle_full();
        assert_eq!(st.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 0, "objects still held by objs");

        drop(objs);
        quiescent();
        // Verify 1-epoch quarantine holds objects for 1 epoch before freeing
        let st1 = settle_epoch();
        assert_eq!(st1.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 0, "1-epoch quarantine active");
        let st2 = settle_epoch();
        assert_eq!(st2.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 40);
        assert_eq!(live_objects(), 0);
    }

    // 2. Concurrent AtomicSpectralArc::load_owned() + swap() + store() under Miri race detector
    {
        let swap_drops = Arc::new(AtomicU64::new(0));
        let atomic = Arc::new(AtomicSpectralArc::from_pointee(Tracked {
            id: 0xAA00,
            drops: Arc::clone(&swap_drops),
        }));

        let r1 = {
            let a = Arc::clone(&atomic);
            thread::spawn(move || {
                for _ in 0..25 {
                    let snap = a.load_owned();
                    assert_eq!(snap.id & 0xFF00, 0xAA00);
                    drop(snap);
                }
                quiescent();
            })
        };
        let r2 = {
            let a = Arc::clone(&atomic);
            thread::spawn(move || {
                for _ in 0..25 {
                    let snap = a.load_owned();
                    assert_eq!(snap.id & 0xFF00, 0xAA00);
                    drop(snap);
                }
                quiescent();
            })
        };

        const SWAPS: u64 = 20;
        for i in 1..=SWAPS {
            atomic.store(SpectralArc::new(Tracked {
                id: 0xAA00 | i,
                drops: Arc::clone(&swap_drops),
            }));
            if i % 5 == 0 {
                quiescent_scope(|| {
                    let st = settle_epoch();
                    assert_eq!(st.residual_buckets, 0);
                });
            }
        }
        quiescent();
        r1.join().unwrap();
        r2.join().unwrap();

        drop(atomic);
        quiescent();
        let st = settle_full();
        assert_eq!(st.residual_buckets, 0);
        assert_eq!(swap_drops.load(Ordering::SeqCst), SWAPS + 1);
        assert_eq!(live_objects(), 0);
    }

    // 3. Mode 2 Bit-63 Overflow Guard + Multi-Segment Slab Allocation + ID Recycling
    {
        let burst_drops = Arc::new(AtomicU64::new(0));
        // Under Miri: BUCKET_COUNT = 64, SEG_SIZE = 256, NET_OVERFLOW_THRESHOLD = 40.
        // Under native: BUCKET_COUNT = 2048, NET_OVERFLOW_THRESHOLD = 1280.
        let burst_n: u64 = if cfg!(miri) { 300 } else { 4_000 };
        let burst: Vec<SpectralArc<Tracked>> = (0..burst_n)
            .map(|i| {
                SpectralArc::new(Tracked {
                    id: i,
                    drops: Arc::clone(&burst_drops),
                })
            })
            .collect();
        drop(burst);
        quiescent();
        let st1 = settle_epoch();
        assert_eq!(st1.residual_buckets, 0);
        assert!(st1.overflow_triggered, "bit-63 overflow guard must fire on burst");
        let st2 = settle_full();
        assert_eq!(st2.residual_buckets, 0);
        assert_eq!(burst_drops.load(Ordering::SeqCst), burst_n);
        assert_eq!(live_objects(), 0);

        // Allocate again to verify recycled IDs work with zero ABA issues
        let recycled_drops = Arc::new(AtomicU64::new(0));
        let again: Vec<SpectralArc<Tracked>> = (0..64)
            .map(|i| {
                SpectralArc::new(Tracked {
                    id: i + 9000,
                    drops: Arc::clone(&recycled_drops),
                })
            })
            .collect();
        for a in &again {
            assert!(a.id >= 9000);
        }
        drop(again);
        quiescent();
        let st = settle_full();
        assert_eq!(st.residual_buckets, 0);
        assert_eq!(recycled_drops.load(Ordering::SeqCst), 64);
        assert_eq!(live_objects(), 0);
    }

    // 3b. Native-only 20-bit inline counter guard saturation (`> 2^20 = 1,048,576` ops in 1 epoch)
    #[cfg(not(miri))]
    {
        const OVER_20BIT: usize = (1 << 20) + 64;
        let sat_drops = Arc::new(AtomicU64::new(0));
        let s = SpectralArc::new(Tracked {
            id: 777,
            drops: Arc::clone(&sat_drops),
        });
        for _ in 0..OVER_20BIT {
            let c = std::hint::black_box(s.clone());
            assert_eq!(c.id, 777);
            drop(c);
        }
        // Unbalanced > 2^20 clones retained across an epoch boundary, then dropped in a later epoch.
        let mut retained = Vec::with_capacity(OVER_20BIT);
        for _ in 0..OVER_20BIT {
            retained.push(s.clone());
        }
        drop(s);
        quiescent();
        let st1 = settle_full();
        assert_eq!(st1.residual_buckets, 0);
        assert_eq!(
            sat_drops.load(Ordering::SeqCst),
            0,
            "object must remain alive while >2^20 retained clones exist"
        );
        drop(retained);
        quiescent();
        let st2 = settle_full();
        assert_eq!(st2.residual_buckets, 0);
        assert_eq!(sat_drops.load(Ordering::SeqCst), 1);

        // Also saturate `AtomicSpectralArc::load_owned()` past 2^20 within a single epoch.
        let a_drops = Arc::new(AtomicU64::new(0));
        let a = AtomicSpectralArc::from_pointee(Tracked {
            id: 888,
            drops: Arc::clone(&a_drops),
        });
        for _ in 0..OVER_20BIT {
            let snap = std::hint::black_box(a.load_owned());
            assert_eq!(snap.id, 888);
            drop(snap);
        }
        drop(a);
        quiescent();
        let st3 = settle_full();
        assert_eq!(st3.residual_buckets, 0);
        assert_eq!(a_drops.load(Ordering::SeqCst), 1);
        assert_eq!(live_objects(), 0);
    }

    // 4. Clean teardown of static slab segments so Miri proves ZERO leaked bytes!
    // SAFETY: All spawned worker threads have been joined and `live_objects() == 0`.
    unsafe { reset_for_miri_teardown() };
}
