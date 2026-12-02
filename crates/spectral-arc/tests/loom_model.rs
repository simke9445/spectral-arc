//! Exhaustive Loom concurrency model checker for `spectral-arc`'s core lock-free protocols.
//!
//! Includes both positive safety proofs across weak-memory interleavings AND non-vacuity
//! mutation tests (`#[should_panic(expected = "...")]`) verifying that Loom catches real
//! protocol bugs when synchronization barriers or 1-epoch quarantine are weakened.
//!
//! Run with:
//! ```bash
//! RUSTFLAGS="--cfg loom" cargo test --release -p spectral-arc --test loom_model
//! ```

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};
use loom::sync::{Arc, Condvar, Mutex};
use loom::thread;

fn run_dekker_model(use_seqcst_fence: bool) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(move || {
        struct Slot {
            banks: [UnsafeCell<u64>; 2],
            ack_epoch: AtomicU64,
            active: AtomicBool,
        }
        unsafe impl Sync for Slot {}

        let global_epoch = Arc::new(AtomicU64::new(0));
        let slot = Arc::new(Slot {
            banks: [UnsafeCell::new(0), UnsafeCell::new(0)],
            ack_epoch: AtomicU64::new(0),
            active: AtomicBool::new(true),
        });

        let g_w = Arc::clone(&global_epoch);
        let s_w = Arc::clone(&slot);

        let worker = thread::spawn(move || {
            let mut local_epoch: u64 = 0;

            // Op 1: write +1 in initial epoch 0
            let g = g_w.load(Ordering::Relaxed);
            if g != local_epoch {
                s_w.active.store(true, Ordering::Release);
                if use_seqcst_fence {
                    fence(Ordering::SeqCst);
                }
                let g2 = g_w.load(Ordering::Acquire);
                local_epoch = g2;
                s_w.ack_epoch.store(g2, Ordering::Release);
            }
            s_w.banks[(local_epoch & 1) as usize].with_mut(|b| unsafe { *b += 1 });

            // Go quiescent (simulating blocking/parking)
            let g_q = g_w.load(Ordering::Acquire);
            local_epoch = u64::MAX;
            s_w.ack_epoch.store(g_q, Ordering::Release);
            s_w.active.store(false, Ordering::Release);

            // Wake up via RC11 Dekker fence cold path and perform Op 2 (+1)
            let g = g_w.load(Ordering::Relaxed);
            if g != local_epoch {
                s_w.active.store(true, Ordering::Release);
                if use_seqcst_fence {
                    fence(Ordering::SeqCst);
                }
                let g2 = g_w.load(Ordering::Acquire);
                local_epoch = g2;
                s_w.ack_epoch.store(g2, Ordering::Release);
            }
            s_w.banks[(local_epoch & 1) as usize].with_mut(|b| unsafe { *b += 1 });

            // Retire quiescent
            let g_end = g_w.load(Ordering::Acquire);
            s_w.ack_epoch.store(g_end, Ordering::Release);
            s_w.active.store(false, Ordering::Release);
        });

        // Settler runs 2 epochs concurrently with worker's write -> sleep -> wake -> write!
        let mut total_observed = 0u64;
        for closed in 0..2u64 {
            let next = closed + 1;
            global_epoch.store(next, Ordering::Release);
            if use_seqcst_fence {
                fence(Ordering::SeqCst);
            }
            while slot.active.load(Ordering::Acquire) && slot.ack_epoch.load(Ordering::Acquire) < next
            {
                thread::yield_now();
            }
            slot.banks[(closed & 1) as usize].with_mut(|b| unsafe {
                total_observed += *b;
                *b = 0;
            });
        }

        worker.join().unwrap();

        // Drain final epoch (epoch 2) after worker retired
        slot.banks[0].with_mut(|b| unsafe {
            total_observed += *b;
            *b = 0;
        });
        slot.banks[1].with_mut(|b| unsafe {
            total_observed += *b;
            *b = 0;
        });

        assert_eq!(total_observed, 2, "must observe exact count with zero lost/double ops");
    });
}

/// Model 1: RC11 Dekker Double-Buffered Epoch Handshake + Quiescent Sleep/Wakeup.
#[test]
fn loom_dekker_epoch_handshake_and_quiescence() {
    run_dekker_model(true);
}

/// Non-vacuity mutation test for Model 1: removing the `SeqCst` Dekker fence MUST fail Loom!
#[test]
#[should_panic(expected = "Causality violation")]
fn loom_mutation_missing_dekker_fence_must_fail() {
    run_dekker_model(false);
}

fn run_quarantine_skew_model(enable_quarantine: bool) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(move || {
        struct Obj {
            freed: AtomicBool,
            value: UnsafeCell<u64>,
        }
        unsafe impl Sync for Obj {}

        let obj = Arc::new(Obj {
            freed: AtomicBool::new(false),
            value: UnsafeCell::new(0xCAFE),
        });
        let global_epoch = Arc::new(AtomicU64::new(0));
        // Blocking SPSC channel (Condvar avoids busy-spin branch explosion in Loom)
        let chan = Arc::new((Mutex::new(false), Condvar::new()));

        let bank_a = Arc::new([UnsafeCell::new(0i64), UnsafeCell::new(0i64)]);
        let bank_b = Arc::new([UnsafeCell::new(0i64), UnsafeCell::new(0i64)]);
        let ack_a = Arc::new(AtomicU64::new(0));
        let ack_b = Arc::new(AtomicU64::new(0));
        let act_a = Arc::new(AtomicBool::new(true));
        let act_b = Arc::new(AtomicBool::new(true));

        let ta = {
            let g = Arc::clone(&global_epoch);
            let ch = Arc::clone(&chan);
            let ba = Arc::clone(&bank_a);
            let aa = Arc::clone(&ack_a);
            let fa = Arc::clone(&act_a);
            let o = Arc::clone(&obj);
            thread::spawn(move || {
                // Observe epoch (may be 0 or 1!) to exercise cross-thread 1-epoch skew vs B.
                let ep = g.load(Ordering::Acquire);
                aa.store(ep, Ordering::Release);
                // Clone (+1 in bank `ep`) and send to B
                ba[(ep & 1) as usize].with_mut(|v| unsafe { *v += 1 });
                {
                    let mut sent = ch.0.lock().unwrap();
                    *sent = true;
                    ch.1.notify_one();
                }

                // Give scheduler an explicit interleaving point while A still holds its ref
                // (models A doing work between sending the clone to B and reading the Arc).
                thread::yield_now();

                // Must still be alive while A holds original ref!
                assert!(
                    !o.freed.load(Ordering::Acquire),
                    "UAF: object freed while A still held ref!"
                );
                let val = o.value.with(|p| unsafe { *p });
                assert_eq!(val, 0xCAFE);

                // Drop A's original reference in current epoch
                let ep2 = g.load(Ordering::Acquire);
                if ep2 != ep {
                    aa.store(ep2, Ordering::Release);
                }
                ba[(ep2 & 1) as usize].with_mut(|v| unsafe { *v -= 1 });
                fa.store(false, Ordering::Release);
            })
        };

        let tb = {
            let ch = Arc::clone(&chan);
            let bb = Arc::clone(&bank_b);
            let ab = Arc::clone(&ack_b);
            let fb = Arc::clone(&act_b);
            let g = Arc::clone(&global_epoch);
            thread::spawn(move || {
                let mut sent = ch.0.lock().unwrap();
                while !*sent {
                    sent = ch.1.wait(sent).unwrap();
                }
                drop(sent);
                // Deliberately drop in epoch 0 (before syncing to epoch 1!) -> max 1-epoch skew!
                bb[0].with_mut(|v| unsafe { *v -= 1 });
                let cur = g.load(Ordering::Acquire);
                ab.store(cur, Ordering::Release);
                fb.store(false, Ordering::Release);
            })
        };

        let mut rc: i64 = 1;
        let mut zero_since: Option<u64> = None;
        let mut free_count = 0usize;

        // Advance epoch 0 -> 1 concurrently with A's clone in epoch 1 & B's drop in epoch 0!
        for closed in 0..2u64 {
            let next = closed + 1;
            global_epoch.store(next, Ordering::Release);
            fence(Ordering::SeqCst);
            while act_a.load(Ordering::Acquire) && ack_a.load(Ordering::Acquire) < next {
                thread::yield_now();
            }
            while act_b.load(Ordering::Acquire) && ack_b.load(Ordering::Acquire) < next {
                thread::yield_now();
            }

            let idx = (closed & 1) as usize;
            let mut delta = 0i64;
            bank_a[idx].with_mut(|v| unsafe {
                delta += *v;
                *v = 0;
            });
            bank_b[idx].with_mut(|v| unsafe {
                delta += *v;
                *v = 0;
            });
            rc += delta;
            if rc > 0 {
                zero_since = None;
            } else if rc == 0 && zero_since.is_none() {
                zero_since = Some(closed);
            }

            let delay = if enable_quarantine { 1 } else { 0 };
            if rc == 0 {
                if let Some(z) = zero_since {
                    if closed >= z + delay && !obj.freed.load(Ordering::Relaxed) {
                        obj.freed.store(true, Ordering::Release);
                        free_count += 1;
                    }
                }
            }
        }

        ta.join().unwrap();
        tb.join().unwrap();

        for closed in 2..4u64 {
            let idx = (closed & 1) as usize;
            let mut delta = 0i64;
            bank_a[idx].with_mut(|v| unsafe {
                delta += *v;
                *v = 0;
            });
            bank_b[idx].with_mut(|v| unsafe {
                delta += *v;
                *v = 0;
            });
            rc += delta;
            if rc > 0 {
                zero_since = None;
            } else if rc == 0 && zero_since.is_none() {
                zero_since = Some(closed);
            }
            let delay = if enable_quarantine { 1 } else { 0 };
            if rc == 0 {
                if let Some(z) = zero_since {
                    if closed >= z + delay && !obj.freed.load(Ordering::Relaxed) {
                        obj.freed.store(true, Ordering::Release);
                        free_count += 1;
                    }
                }
            }
        }

        assert_eq!(rc, 0);
        assert_eq!(free_count, 1, "object must be freed exactly once after quarantine");
    });
}

/// Model 2: 1-Epoch Quarantine Safety Under Cross-Thread Asymmetric Epoch Skew.
#[test]
fn loom_1epoch_quarantine_cross_thread_skew() {
    run_quarantine_skew_model(true);
}

/// Non-vacuity mutation test for Model 2: disabling 1-epoch quarantine MUST catch UAF!
#[test]
#[should_panic(expected = "UAF")]
fn loom_mutation_zero_quarantine_must_catch_uaf() {
    run_quarantine_skew_model(false);
}

fn run_atomic_load_owned_model(pin_before_load: bool) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(move || {
        struct Node {
            freed: AtomicBool,
        }

        let nodes = Arc::new([
            Node { freed: AtomicBool::new(false) },
            Node { freed: AtomicBool::new(false) },
        ]);
        let atomic_idx = Arc::new(AtomicUsize::new(0));
        let global_epoch = Arc::new(AtomicU64::new(0));

        let bank_r = Arc::new([UnsafeCell::new([0i64; 2]), UnsafeCell::new([0i64; 2])]);
        let bank_w = Arc::new([UnsafeCell::new([0i64; 2]), UnsafeCell::new([0i64; 2])]);
        let ack_r = Arc::new(AtomicU64::new(0));
        let ack_w = Arc::new(AtomicU64::new(0));
        // Reader starts QUIESCENT (e.g., just woke from a blocking recv/sleep) — this is the
        // exact real-world state where pinning the epoch BEFORE loading `AtomicPtr` is mandatory!
        let act_r = Arc::new(AtomicBool::new(false));
        let act_w = Arc::new(AtomicBool::new(true));

        let reader = {
            let g = Arc::clone(&global_epoch);
            let ai = Arc::clone(&atomic_idx);
            let br = Arc::clone(&bank_r);
            let ar = Arc::clone(&ack_r);
            let fr = Arc::clone(&act_r);
            let ns = Arc::clone(&nodes);
            thread::spawn(move || {
                let (ep, loaded_id) = if pin_before_load {
                    // CORRECT protocol: wake + Dekker fence + pin epoch BEFORE loading pointer!
                    fr.store(true, Ordering::Release);
                    fence(Ordering::SeqCst);
                    let ep = g.load(Ordering::Acquire);
                    ar.store(ep, Ordering::Release);
                    let id = ai.load(Ordering::Acquire);
                    (ep, id)
                } else {
                    // MUTATED buggy protocol: load pointer while quiescent, then wake in a later epoch!
                    let id = ai.load(Ordering::Acquire);
                    fr.store(true, Ordering::Release);
                    fence(Ordering::SeqCst);
                    let ep = g.load(Ordering::Acquire);
                    ar.store(ep, Ordering::Release);
                    (ep, id)
                };
                br[(ep & 1) as usize].with_mut(|arr| unsafe { (*arr)[loaded_id] += 1 });

                // Verify loaded object is NOT freed while we hold our owned handle!
                assert!(
                    !ns[loaded_id].freed.load(Ordering::Acquire),
                    "UAF in AtomicSpectralArc::load_owned for node {loaded_id}!"
                );

                let ep2 = g.load(Ordering::Acquire);
                if ep2 != ep {
                    ar.store(ep2, Ordering::Release);
                }
                br[(ep2 & 1) as usize].with_mut(|arr| unsafe { (*arr)[loaded_id] -= 1 });
                fr.store(false, Ordering::Release);
            })
        };

        let writer = {
            let g = Arc::clone(&global_epoch);
            let ai = Arc::clone(&atomic_idx);
            let bw = Arc::clone(&bank_w);
            let aw = Arc::clone(&ack_w);
            let fw = Arc::clone(&act_w);
            thread::spawn(move || {
                // Swap in node 1 (owned by `atomic_idx` until all readers drop `&AtomicSpectralArc`)
                // and immediately drop the displaced old node 0!
                let old_id = ai.swap(1, Ordering::AcqRel);
                let ep = g.load(Ordering::Acquire);
                aw.store(ep, Ordering::Release);
                bw[(ep & 1) as usize].with_mut(|arr| unsafe { (*arr)[old_id] -= 1 });
                fw.store(false, Ordering::Release);
            })
        };

        let mut rc = [1i64, 1i64];
        let mut zero_since: [Option<u64>; 2] = [None, None];
        let mut freed_counts = [0usize; 2];

        for closed in 0..2u64 {
            let next = closed + 1;
            global_epoch.store(next, Ordering::Release);
            fence(Ordering::SeqCst);
            while act_r.load(Ordering::Acquire) && ack_r.load(Ordering::Acquire) < next {
                thread::yield_now();
            }
            while act_w.load(Ordering::Acquire) && ack_w.load(Ordering::Acquire) < next {
                thread::yield_now();
            }
            let idx = (closed & 1) as usize;
            let mut d = [0i64; 2];
            bank_r[idx].with_mut(|a| unsafe {
                d[0] += (*a)[0];
                d[1] += (*a)[1];
                *a = [0, 0];
            });
            bank_w[idx].with_mut(|a| unsafe {
                d[0] += (*a)[0];
                d[1] += (*a)[1];
                *a = [0, 0];
            });
            for i in 0..2 {
                rc[i] += d[i];
                if rc[i] > 0 {
                    zero_since[i] = None;
                } else if rc[i] == 0 && zero_since[i].is_none() {
                    zero_since[i] = Some(closed);
                }
                if rc[i] == 0 {
                    if let Some(z) = zero_since[i] {
                        if closed >= z + 1 && !nodes[i].freed.load(Ordering::Relaxed) {
                            nodes[i].freed.store(true, Ordering::Release);
                            freed_counts[i] += 1;
                        }
                    }
                }
            }
        }

        reader.join().unwrap();
        writer.join().unwrap();

        // Now all `&AtomicSpectralArc` borrowers have exited, so `AtomicSpectralArc::drop` runs
        // and drops the currently stored `node 1` into epoch 2.
        let final_stored = atomic_idx.load(Ordering::Acquire);
        bank_w[0].with_mut(|a| unsafe { (*a)[final_stored] -= 1 });

        for closed in 2..4u64 {
            let idx = (closed & 1) as usize;
            let mut d = [0i64; 2];
            bank_r[idx].with_mut(|a| unsafe {
                d[0] += (*a)[0];
                d[1] += (*a)[1];
                *a = [0, 0];
            });
            bank_w[idx].with_mut(|a| unsafe {
                d[0] += (*a)[0];
                d[1] += (*a)[1];
                *a = [0, 0];
            });
            for i in 0..2 {
                rc[i] += d[i];
                if rc[i] > 0 {
                    zero_since[i] = None;
                } else if rc[i] == 0 && zero_since[i].is_none() {
                    zero_since[i] = Some(closed);
                }
                if rc[i] == 0 {
                    if let Some(z) = zero_since[i] {
                        if closed >= z + 1 && !nodes[i].freed.load(Ordering::Relaxed) {
                            nodes[i].freed.store(true, Ordering::Release);
                            freed_counts[i] += 1;
                        }
                    }
                }
            }
        }

        assert_eq!(rc, [0, 0]);
        assert_eq!(freed_counts, [1, 1], "both nodes must be freed exactly once");
    });
}

/// Model 3: `AtomicSpectralArc::load_owned()` vs concurrent `swap()` + `drop()`.
#[test]
fn loom_atomic_load_owned_vs_concurrent_swap() {
    run_atomic_load_owned_model(true);
}

/// Non-vacuity mutation test for Model 3: syncing AFTER loading pointer MUST catch UAF!
#[test]
#[should_panic(expected = "UAF")]
fn loom_mutation_load_before_epoch_pin_must_catch_uaf() {
    run_atomic_load_owned_model(false);
}

/// Model 4: Lock-Free Segment Directory CAS Race (`get_or_alloc_segment`).
#[test]
fn loom_lock_free_segment_cas() {
    loom::model(|| {
        let slot = Arc::new(AtomicPtr::<u64>::new(core::ptr::null_mut()));
        let allocs = Arc::new(AtomicUsize::new(0));
        let frees = Arc::new(AtomicUsize::new(0));

        let spawn_one = |slot: Arc<AtomicPtr<u64>>,
                         allocs: Arc<AtomicUsize>,
                         frees: Arc<AtomicUsize>| {
            thread::spawn(move || {
                let p = slot.load(Ordering::Acquire);
                if !p.is_null() {
                    return p as usize;
                }
                allocs.fetch_add(1, Ordering::Relaxed);
                let new_raw = Box::into_raw(Box::new(0x1337u64));
                match slot.compare_exchange(
                    core::ptr::null_mut(),
                    new_raw,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => new_raw as usize,
                    Err(existing) => {
                        unsafe { drop(Box::from_raw(new_raw)) };
                        frees.fetch_add(1, Ordering::Relaxed);
                        existing as usize
                    }
                }
            })
        };

        let t1 = spawn_one(Arc::clone(&slot), Arc::clone(&allocs), Arc::clone(&frees));
        let t2 = spawn_one(Arc::clone(&slot), Arc::clone(&allocs), Arc::clone(&frees));
        let p1 = t1.join().unwrap();
        let p2 = t2.join().unwrap();
        assert_eq!(p1, p2, "both threads must agree on winning segment pointer");

        let winner = slot.load(Ordering::Acquire);
        assert_eq!(unsafe { *winner }, 0x1337);
        unsafe { drop(Box::from_raw(winner)) };
        frees.fetch_add(1, Ordering::Relaxed);
        assert_eq!(
            allocs.load(Ordering::Relaxed),
            frees.load(Ordering::Relaxed),
            "every allocated segment must be freed exactly once"
        );
    });
}
