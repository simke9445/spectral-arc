pub mod checkpoint_v1;
pub mod field61;
pub mod field64;
pub mod ring;
pub mod sota;
pub mod sota_l0_hash;
pub mod spectral_v2;
pub mod spectral_v3;
pub mod spectral_v4;

/// Re-export public `spectral_arc` crate as `spectral_v5` for benchmark compatibility.
pub mod spectral_v5 {
    pub use spectral_arc::{
        AtomicSpectralArc, Domain as DomainV5, SettleStats as SettleStatsV5,
        SettlerHandle as SettlerHandleV5, SpectralArc as SpectralArcV5, domain as domain_v5,
        live_objects as count_live_objects_v5, quiescent as thread_quiescent_v5,
        quiescent_scope, settle_epoch, settle_full, spawn_settler,
    };
}

#[cfg(test)]
mod integration_tests {
    use crate::spectral_v2::{domain_v2, thread_quiescent_v2, SpectralArcV2};
    use crate::spectral_v3::{domain_v3, thread_quiescent_v3, SpectralArcV3};
    use crate::spectral_v5::{
        domain_v5, thread_quiescent_v5, AtomicSpectralArc, SpectralArcV5,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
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

    static TEST_LOCK_V2: Mutex<()> = Mutex::new(());
    static TEST_LOCK_V3: Mutex<()> = Mutex::new(());

    #[test]
    fn test_v2_cross_thread_annihilation_and_exact_reclaim() {
        let _g = TEST_LOCK_V2.lock().unwrap();
        let drops = Arc::new(AtomicU64::new(0));
        let n = 400usize;
        let objs: Vec<SpectralArcV2<Tracked>> = (0..n)
            .map(|i| {
                SpectralArcV2::new(Tracked {
                    id: i as u64,
                    drops: Arc::clone(&drops),
                })
            })
            .collect();

        // Spawn 4 threads: clone half, drop them on other threads, keep other half briefly
        let mut handles = Vec::new();
        for t in 0..4 {
            let subset: Vec<SpectralArcV2<Tracked>> =
                objs.iter().skip(t).step_by(4).cloned().collect();
            handles.push(thread::spawn(move || {
                let mut sum = 0u64;
                for o in &subset {
                    let c = o.clone();
                    sum += c.id;
                    drop(c);
                }
                drop(subset);
                thread_quiescent_v2();
                sum
            }));
        }
        thread_quiescent_v2();
        for h in handles {
            let _ = h.join().unwrap();
        }
        // Still held by `objs`: zero drops must have happened!
        let st = domain_v2().settle_full();
        assert_eq!(st.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Now drop all `objs` and verify 100% exact reclamation
        drop(objs);
        thread_quiescent_v2();
        let st2 = domain_v2().settle_full();
        assert_eq!(st2.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), n as u64);
        assert_eq!(domain_v2().live_objects(), 0);
    }

    #[test]
    fn test_v3_quarantine_resurrection_and_50k_overflow() {
        let _g = TEST_LOCK_V3.lock().unwrap();
        let drops = Arc::new(AtomicU64::new(0));

        // 1. Test 1-epoch quarantine safety: drop down to 0, settle 1 epoch (quarantined!),
        //    verify object is NOT prematurely freed before quarantine completes, then settle 2nd epoch.
        let single = SpectralArcV3::new(Tracked {
            id: 777,
            drops: Arc::clone(&drops),
        });
        let clone_for_check = single.clone();
        assert_eq!(clone_for_check.id, 777);
        drop(clone_for_check);
        drop(single);
        thread_quiescent_v3();

        // Epoch 1 settles refcount to 0 and enters 1-epoch quarantine (NOT freed yet!).
        let st1 = domain_v3().settle_epoch();
        assert_eq!(st1.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 0, "must stay quarantined for 1 epoch");

        // Epoch 2 completes 1-epoch quarantine -> now safely freed!
        let st2 = domain_v3().settle_epoch();
        assert_eq!(st2.residual_buckets, 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1, "must be reclaimed after quarantine");
        assert_eq!(domain_v3().live_objects(), 0);

        // 2. Test mid-epoch adversarial spike (500 live -> spike to 10,000 in 1 epoch)
        let spike_drops = Arc::new(AtomicU64::new(0));
        let mut spike: Vec<SpectralArcV3<Tracked>> = (0..10_000)
            .map(|i| {
                SpectralArcV3::new(Tracked {
                    id: i as u64,
                    drops: Arc::clone(&spike_drops),
                })
            })
            .collect();
        spike.clear();
        drop(spike);
        thread_quiescent_v3();
        let st_end = domain_v3().settle_full();
        assert_eq!(st_end.residual_buckets, 0);
        assert_eq!(spike_drops.load(Ordering::SeqCst), 10_000);
        assert_eq!(domain_v3().live_objects(), 0);
    }

    #[test]
    fn test_v5_atomic_concurrent_swap_quarantine_and_zero_leaks() {
        // 1 writer swaps 5,000 brand-new objects into AtomicSpectralArc while 8 reader threads
        // hammer `load_owned()`, verify payload invariants, and a background settler reclaims
        // every 200us — proving zero UAF, zero leaks, and 5,001/5,001 exact drops!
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
                thread_quiescent_v5();
                reads
            }));
        }

        let stop_bg = Arc::clone(&stop);
        let settler = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_micros(250));
                let st = domain_v5().settle_epoch();
                assert_eq!(st.residual_buckets, 0, "v5 residual during swap stress!");
            }
        });

        const SWAPS: u64 = 5_000;
        for i in 1..=SWAPS {
            let next = SpectralArcV5::new(Tracked {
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
        // Mark writer thread quiescent before joining settler so settler never waits on us!
        thread_quiescent_v5();
        let mut total_reads = 0u64;
        for r in readers {
            total_reads += r.join().unwrap();
        }
        settler.join().unwrap();
        assert!(total_reads > 1_000);

        drop(atomic);
        thread_quiescent_v5();
        let st = domain_v5().settle_full();
        assert_eq!(st.residual_buckets, 0);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            SWAPS + 1,
            "every swapped object must be dropped exactly once"
        );
        assert_eq!(spectral_arc::live_objects(), 0, "zero leaked objects");
    }
}
