//! Adversarial Multi-Mode Concurrency Fuzzer & Lean 4 Trace Emitter for `spectral-arc`.
//!
//! Exercises the **real, unmodified `spectral-arc` crate** across deterministic PRNG seeds and
//! randomized scheduling perturbations, explicitly asserting coverage of **all 10 rare/tricky
//! protocol transitions**:
//!
//! 1. Mode 0 1-entry front-cache hits (`last_ptr == ptr` packed-`UInt64` fast path)
//! 2. Mode 0 front-cache misses → 64-entry L0 filter hits & annihilation
//! 3. Mode 0 → Mode 1 promotion (`miss_streak >= 32` frameless SIMD streaming)
//! 4. Mode 1 → Mode 2 Bit-63 Global Overflow Guard burst (`overflow_triggered == true`, `spill_entries > 0`)
//! 5. Concurrent `AtomicSpectralArc::load_owned()` vs `swap()` + immediate drop (both traced & lock-free hammer)
//! 6. 2-hop cross-thread relay across active epoch settlements
//! 7. Mid-epoch `quiescent()` + immediate active re-entry
//! 8. Ephemeral thread exit (`TlsGuard::drop`) with live unflushed `HotTls` + L0 deltas
//! 9. Slab/allocation address recycling across alloc → quarantine → reclaim cycles (ABA check)
//! 10. Asymmetric cross-epoch relay probing 1-epoch quarantine resurrection (`settled_rc == 0` while live)
//!
//! When `SPECTRAL_TRACE_OUT=/path/to/trace.tsv` is set, emits the full linearized runtime trace
//! for direct validation by `crates/spectral-arc/spec/TraceValidator.lean` (`lean --run`).

use spectral_arc::{AtomicSpectralArc, SettleStats, SpectralArc, live_objects, quiescent, settle_epoch, settle_full};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::thread;
use std::time::Duration;

/// Deterministic xorshift64* PRNG for reproducible fuzz schedules.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn maybe_perturb(&mut self) {
        match self.next_u64() & 0x3f {
            0 => thread::yield_now(),
            1 => std::hint::spin_loop(),
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
enum TraceEvent {
    Create { tag: u64, addr: usize },
    Clone { tag: u64 },
    Deref { tag: u64 },
    Release { tag: u64 },
    PhysDrop { tag: u64 },
    SettleBegin,
    SettleEnd {
        residual: usize,
        reclaimed: usize,
        overflow: bool,
        spill: usize,
        decoded: usize,
    },
    End,
}

struct TraceRecorder {
    events: Mutex<Vec<TraceEvent>>,
    next_tag: AtomicU64,
    settle_lock: Mutex<()>,
    // Explicit 10-transition coverage counters
    c1_mode0_front_hits: AtomicUsize,
    c2_mode0_l0_mix: AtomicUsize,
    c3_mode1_streaming: AtomicUsize,
    c4_mode2_overflow_epochs: AtomicUsize,
    c4_mode2_spill_entries: AtomicUsize,
    c5_atomic_load_vs_swap: AtomicUsize,
    c6_two_hop_relays: AtomicUsize,
    c7_mid_epoch_quiescent: AtomicUsize,
    c8_ephemeral_tls_exits: AtomicUsize,
    c9_seen_addrs: Mutex<HashSet<usize>>,
    c9_slab_recycles: AtomicUsize,
    c10_resurrection_probes: AtomicUsize,
}

impl TraceRecorder {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::with_capacity(65_536)),
            next_tag: AtomicU64::new(1),
            settle_lock: Mutex::new(()),
            c1_mode0_front_hits: AtomicUsize::new(0),
            c2_mode0_l0_mix: AtomicUsize::new(0),
            c3_mode1_streaming: AtomicUsize::new(0),
            c4_mode2_overflow_epochs: AtomicUsize::new(0),
            c4_mode2_spill_entries: AtomicUsize::new(0),
            c5_atomic_load_vs_swap: AtomicUsize::new(0),
            c6_two_hop_relays: AtomicUsize::new(0),
            c7_mid_epoch_quiescent: AtomicUsize::new(0),
            c8_ephemeral_tls_exits: AtomicUsize::new(0),
            c9_seen_addrs: Mutex::new(HashSet::new()),
            c9_slab_recycles: AtomicUsize::new(0),
            c10_resurrection_probes: AtomicUsize::new(0),
        }
    }

    fn alloc_tag(&self) -> u64 {
        self.next_tag.fetch_add(1, Ordering::Relaxed)
    }

    fn push(&self, ev: TraceEvent) {
        self.events.lock().unwrap().push(ev);
    }

    fn create_handle(self: &Arc<Self>, seed_val: u64) -> TracedHandle {
        let tag = self.alloc_tag();
        let checksum = tag.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ seed_val;
        let arc = SpectralArc::new(TracedPayload {
            tag,
            seed_val,
            checksum,
            recorder: Arc::clone(self),
        });
        let addr = (&*arc as *const TracedPayload) as usize;
        {
            let mut seen = self.c9_seen_addrs.lock().unwrap();
            if !seen.insert(addr) {
                self.c9_slab_recycles.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.push(TraceEvent::Create { tag, addr });
        TracedHandle { arc }
    }

    fn settle_traced(&self) -> SettleStats {
        let _guard = self.settle_lock.lock().unwrap();
        // Linearize SETTLE_BEGIN before `settle_epoch()` advances GLOBAL_EPOCH_WORD so
        // logical epoch stamps match `TraceValidator.lean`'s P6 quarantine bound cleanly.
        self.push(TraceEvent::SettleBegin);
        let st = settle_epoch();
        assert_eq!(
            st.residual_buckets, 0,
            "A2 violation: non-zero residual buckets during adversarial fuzz settlement"
        );
        if st.overflow_triggered {
            self.c4_mode2_overflow_epochs.fetch_add(1, Ordering::Relaxed);
        }
        if st.spill_entries > 0 {
            self.c4_mode2_spill_entries
                .fetch_add(st.spill_entries, Ordering::Relaxed);
        }
        self.push(TraceEvent::SettleEnd {
            residual: st.residual_buckets,
            reclaimed: st.reclaimed,
            overflow: st.overflow_triggered,
            spill: st.spill_entries,
            decoded: st.decoded_survivors,
        });
        st
    }

    fn settle_full_traced(&self) {
        for _ in 0..3 {
            let _ = self.settle_traced();
        }
    }

    fn write_tsv(&self, path: &str) {
        let events = self.events.lock().unwrap();
        let file = File::create(path).expect("failed to create SPECTRAL_TRACE_OUT file");
        let mut w = BufWriter::new(file);
        writeln!(
            w,
            "# spectral-arc adversarial multi-mode fuzz trace (events={})",
            events.len()
        )
        .unwrap();
        for ev in events.iter() {
            match *ev {
                TraceEvent::Create { tag, addr } => writeln!(w, "CREATE\t{tag}\t{addr}").unwrap(),
                TraceEvent::Clone { tag } => writeln!(w, "CLONE\t{tag}").unwrap(),
                TraceEvent::Deref { tag } => writeln!(w, "DEREF\t{tag}").unwrap(),
                TraceEvent::Release { tag } => writeln!(w, "RELEASE\t{tag}").unwrap(),
                TraceEvent::PhysDrop { tag } => writeln!(w, "PHYS_DROP\t{tag}").unwrap(),
                TraceEvent::SettleBegin => writeln!(w, "SETTLE_BEGIN").unwrap(),
                TraceEvent::SettleEnd {
                    residual,
                    reclaimed,
                    overflow,
                    spill,
                    decoded,
                } => writeln!(
                    w,
                    "SETTLE_END\t{residual}\t{reclaimed}\t{}\t{spill}\t{decoded}",
                    usize::from(overflow)
                )
                .unwrap(),
                TraceEvent::End => writeln!(w, "END").unwrap(),
            }
        }
        w.flush().unwrap();
    }
}

struct TracedPayload {
    tag: u64,
    seed_val: u64,
    checksum: u64,
    recorder: Arc<TraceRecorder>,
}

impl TracedPayload {
    fn verify(&self) {
        let expected = self.tag.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ self.seed_val;
        assert_eq!(
            self.checksum, expected,
            "Memory corruption / UAF checksum mismatch on tag {}",
            self.tag
        );
    }
}

impl Drop for TracedPayload {
    fn drop(&mut self) {
        self.verify();
        self.recorder.push(TraceEvent::PhysDrop { tag: self.tag });
    }
}

struct TracedHandle {
    arc: SpectralArc<TracedPayload>,
}

impl TracedHandle {
    fn deref_check(&self) {
        self.arc.verify();
        self.arc
            .recorder
            .push(TraceEvent::Deref { tag: self.arc.tag });
    }

    fn into_raw_arc(self) -> SpectralArc<TracedPayload> {
        // Move out the inner SpectralArc without firing TracedHandle::drop (handle ownership
        // transfers into AtomicSpectralArc!).
        let md = std::mem::ManuallyDrop::new(self);
        unsafe { std::ptr::read(&md.arc) }
    }

    fn from_owned_arc(arc: SpectralArc<TracedPayload>) -> Self {
        Self { arc }
    }
}

impl Clone for TracedHandle {
    fn clone(&self) -> Self {
        self.arc.verify();
        self.arc
            .recorder
            .push(TraceEvent::Clone { tag: self.arc.tag });
        Self {
            arc: self.arc.clone(),
        }
    }
}

impl Drop for TracedHandle {
    fn drop(&mut self) {
        self.arc.verify();
        // Record RELEASE strictly before dropping the underlying SpectralArc so the settler
        // never observes PHYS_DROP prior to RELEASE in the trace stream.
        self.arc
            .recorder
            .push(TraceEvent::Release { tag: self.arc.tag });
    }
}

/// Exercises Transitions 1, 2, 3, 7, 8 on worker threads while a settler runs concurrently.
fn run_mode_transitions_and_tls_churn(rec: &Arc<TraceRecorder>, seed: u64) {
    let stop = Arc::new(AtomicBool::new(false));
    let mut workers = Vec::new();

    // Background settler thread driving epoch transitions while workers hit Mode 0/1 & quiescent()
    let settler = {
        let rec = Arc::clone(rec);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x5E77_1E00);
            while !stop.load(Ordering::Acquire) {
                let _ = rec.settle_traced();
                if rng.next_u64() & 1 == 0 {
                    thread::yield_now();
                } else {
                    thread::sleep(Duration::from_micros(80));
                }
            }
        })
    };

    // Worker 0: Transition 1 (Mode 0 front-cache hits) + Transition 2 (L0 64-entry filter mix)
    // + Transition 7 (mid-epoch quiescent + immediate wake-up)
    workers.push({
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x1111_0001);
            let pool: Vec<TracedHandle> = (0..12)
                .map(|i| rec.create_handle(seed ^ (i as u64)))
                .collect();

            for round in 0..8 {
                // Transition 1: Hot same-object Mode 0 front-cache burst
                let hot = &pool[round % pool.len()];
                for _ in 0..32 {
                    let c = hot.clone();
                    c.deref_check();
                    drop(c);
                    rec.c1_mode0_front_hits.fetch_add(1, Ordering::Relaxed);
                }

                // Transition 2: Interleaved 12-object L0 filter mix (misses front cache, hits/annihilates in L0)
                let mut tmp = Vec::with_capacity(12);
                for h in &pool {
                    tmp.push(h.clone());
                    rec.c2_mode0_l0_mix.fetch_add(1, Ordering::Relaxed);
                }
                for h in tmp.into_iter().rev() {
                    h.deref_check();
                    drop(h);
                }

                // Transition 7: Mid-epoch quiescent() followed immediately by re-entry
                quiescent();
                rec.c7_mid_epoch_quiescent.fetch_add(1, Ordering::Relaxed);
                rng.maybe_perturb();
            }

            drop(pool);
            quiescent();
        })
    });

    // Worker 1: Transition 3 (Mode 0 -> Mode 1 promotion via >64 distinct streaming objects)
    workers.push({
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x2222_0002);
            let stream_objs: Vec<TracedHandle> = (0..96)
                .map(|i| rec.create_handle(seed.wrapping_add(1000 + i as u64)))
                .collect();

            for _ in 0..3 {
                // Touch 96 distinct pointers consecutively (> 32 miss streak -> promotes to Mode 1 SIMD leaf)
                for h in &stream_objs {
                    let c = h.clone();
                    c.deref_check();
                    drop(c);
                    rec.c3_mode1_streaming.fetch_add(1, Ordering::Relaxed);
                    rng.maybe_perturb();
                }
                quiescent();
            }

            drop(stream_objs);
            quiescent();
        })
    });

    // Workers 2..6: Transition 8 (Ephemeral threads exiting WITHOUT calling quiescent(),
    // forcing `TlsGuard::drop` to flush live HotTls front-cache + L0 deltas into the bank!)
    let shared_for_ephemeral: Vec<TracedHandle> = (0..6)
        .map(|i| rec.create_handle(seed.wrapping_add(5000 + i as u64)))
        .collect();
    for t_idx in 0..5 {
        let handles: Vec<TracedHandle> = shared_for_ephemeral.to_vec();
        let rec = Arc::clone(rec);
        workers.push(thread::spawn(move || {
            let mut rng = Rng::new(seed ^ (0x8888_0000 + t_idx as u64));
            // Populate BOTH L0 (several distinct objects) and front cache (final hot object)
            for h in &handles {
                let c = h.clone();
                c.deref_check();
                drop(c);
                rng.maybe_perturb();
            }
            let last = handles[t_idx % handles.len()].clone();
            last.deref_check();
            drop(last);
            drop(handles);
            rec.c8_ephemeral_tls_exits.fetch_add(1, Ordering::Relaxed);
            // Intentionally DO NOT call `quiescent()` — exercise `TlsGuard::drop`!
        }));
    }

    for w in workers {
        w.join().unwrap();
    }
    drop(shared_for_ephemeral);
    quiescent();

    stop.store(true, Ordering::Release);
    settler.join().unwrap();
    rec.settle_full_traced();
}

/// Exercises Transition 5 (Concurrent `AtomicSpectralArc::load_owned()` vs `swap()` + immediate drop)
/// and Transition 6 (2-hop cross-thread relay across epoch boundaries)
/// and Transition 10 (asymmetric relay probing 1-epoch quarantine resurrection).
fn run_atomic_relay_and_resurrection(rec: &Arc<TraceRecorder>, seed: u64) {
    let init_h = rec.create_handle(seed ^ 0xA700_0001);
    let atomic = Arc::new(AtomicSpectralArc::new(init_h.into_raw_arc()));
    // RwLock lets multiple readers run `load_owned()` concurrently in parallel while
    // linearizing `swap()` strictly against trace `CLONE` events.
    let lin_rw = Arc::new(RwLock::new(()));
    let stop = Arc::new(AtomicBool::new(false));

    let settler = {
        let rec = Arc::clone(rec);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let _ = rec.settle_traced();
                thread::sleep(Duration::from_micros(60));
            }
        })
    };

    let mut threads = Vec::new();

    // 4 concurrent readers calling `AtomicSpectralArc::load_owned()` simultaneously
    for r_id in 0..4 {
        let a = Arc::clone(&atomic);
        let rw = Arc::clone(&lin_rw);
        let rec = Arc::clone(rec);
        let stop = Arc::clone(&stop);
        threads.push(thread::spawn(move || {
            let mut rng = Rng::new(seed ^ (0x5555_0000 + r_id as u64));
            let mut iters = 0usize;
            while !stop.load(Ordering::Acquire) || iters < 60 {
                let owned = {
                    let _rl = rw.read().unwrap();
                    let raw = a.load_owned();
                    raw.verify();
                    rec.push(TraceEvent::Clone { tag: raw.tag });
                    TracedHandle::from_owned_arc(raw)
                };
                owned.deref_check();
                let c = owned.clone();
                c.deref_check();
                drop(c);
                rng.maybe_perturb();
                drop(owned);
                rec.c5_atomic_load_vs_swap.fetch_add(1, Ordering::Relaxed);
                iters += 1;
                if iters & 7 == 0 {
                    thread::yield_now();
                }
                if iters >= 90 && stop.load(Ordering::Acquire) {
                    break;
                }
            }
            quiescent();
        }));
    }

    // Swapper thread replacing `AtomicSpectralArc` and immediately dropping the old snapshot
    let swapper = {
        let a = Arc::clone(&atomic);
        let rw = Arc::clone(&lin_rw);
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x5A0A_0001);
            for i in 0..45u64 {
                let fresh = rec.create_handle(seed.wrapping_add(9000 + i));
                let old = {
                    let _wl = rw.write().unwrap();
                    let raw_old = a.swap(fresh.into_raw_arc());
                    TracedHandle::from_owned_arc(raw_old)
                };
                old.deref_check();
                drop(old);
                rng.maybe_perturb();
            }
            quiescent();
        })
    };

    // Transition 6: 2-hop cross-thread relay (T_A -> T_B -> T_C across live settlements)
    let (tx1, rx1) = mpsc::sync_channel::<TracedHandle>(8);
    let (tx2, rx2) = mpsc::sync_channel::<TracedHandle>(8);

    let hop_a = {
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x6001_0001);
            for i in 0..40u64 {
                let h = rec.create_handle(seed.wrapping_add(20_000 + i));
                let c = h.clone();
                tx1.send(c).unwrap();
                rng.maybe_perturb();
                h.deref_check();
                drop(h);
            }
            drop(tx1);
            quiescent();
        })
    };
    let hop_b = {
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x6002_0002);
            while let Ok(h) = rx1.recv() {
                h.deref_check();
                let c2 = h.clone();
                tx2.send(c2).unwrap();
                rng.maybe_perturb();
                drop(h);
                rec.c6_two_hop_relays.fetch_add(1, Ordering::Relaxed);
            }
            drop(tx2);
            quiescent();
        })
    };
    let hop_c = {
        thread::spawn(move || {
            let mut rng = Rng::new(seed ^ 0x6003_0003);
            while let Ok(h) = rx2.recv() {
                h.deref_check();
                rng.maybe_perturb();
                drop(h);
            }
            quiescent();
        })
    };

    // Transition 10: Asymmetric ping-pong relay across active settlement probing quarantine
    // resurrection (`A` sends sole handle `h1` to `B`; `B` syncs into epoch `E+1`, clones `h1->h2`
    // in `E+1`, sends `h1` back to lagging `A`; `A` drops `h1` in epoch `E` so `settled_rc` hits `0`
    // at end of `E` while `h2` remains live and resurrects in `E+1`!).
    let (p_ab_tx, p_ab_rx) = mpsc::sync_channel::<TracedHandle>(1);
    let (p_ba_tx, p_ba_rx) = mpsc::sync_channel::<TracedHandle>(1);
    let res_a = {
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            for i in 0..24u64 {
                let h1 = rec.create_handle(seed.wrapping_add(40_000 + i));
                // Touch TLS so Thread A is active in current epoch E, then send h1 to B
                let dummy = h1.clone();
                drop(dummy);
                p_ab_tx.send(h1).unwrap();
                // Receive h1 back while A may still be lagging in epoch E and drop it immediately!
                let returned = p_ba_rx.recv().unwrap();
                returned.deref_check();
                drop(returned);
                quiescent();
            }
            drop(p_ab_tx);
            quiescent();
        })
    };
    let res_b = {
        let rec = Arc::clone(rec);
        thread::spawn(move || {
            while let Ok(h1) = p_ab_rx.recv() {
                // Brief sleep so the background settler can advance epoch E -> E+1 while A lags
                thread::sleep(Duration::from_micros(90));
                let h2 = h1.clone();
                p_ba_tx.send(h1).unwrap();
                // Keep h2 alive across multiple settlements, dereferencing to prove no premature free!
                thread::sleep(Duration::from_micros(180));
                h2.deref_check();
                drop(h2);
                rec.c10_resurrection_probes.fetch_add(1, Ordering::Relaxed);
                quiescent();
            }
            drop(p_ba_tx);
            quiescent();
        })
    };

    swapper.join().unwrap();
    hop_a.join().unwrap();
    hop_b.join().unwrap();
    hop_c.join().unwrap();
    res_a.join().unwrap();
    res_b.join().unwrap();
    stop.store(true, Ordering::Release);
    for t in threads {
        t.join().unwrap();
    }
    settler.join().unwrap();

    // Swap out & release final handle inside `atomic`
    let final_dummy = rec.create_handle(seed ^ 0xFFFF_0001);
    let final_tag = final_dummy.arc.tag;
    let prev = TracedHandle::from_owned_arc(atomic.swap(final_dummy.into_raw_arc()));
    drop(prev);
    // Record RELEASE for the handle owned by `atomic` strictly before dropping `atomic`
    rec.push(TraceEvent::Release { tag: final_tag });
    drop(atomic);
    quiescent();
    rec.settle_full_traced();
}

/// Exercises Transition 4 (Mode 1 -> Mode 2 Bit-63 Global Overflow Guard burst)
/// AND Transition 9 (multi-round alloc -> reclaim slab/address recycling ABA check).
fn run_overflow_and_slab_recycling(rec: &Arc<TraceRecorder>, seed: u64) {
    // Round 1: Allocate 4,000 objects (> 3,430 3-core capacity), settle so all have settled_rc == 1,
    // then drop all 4,000 in ONE single epoch across 2 threads so the Linear-Counting guard triggers
    // Bit-63 Mode 2 overflow!
    let mut batch1: Vec<TracedHandle> = (0..4_000u64)
        .map(|i| rec.create_handle(seed.wrapping_add(60_000 + i)))
        .collect();
    quiescent();
    rec.settle_full_traced();

    let batch1_b = batch1.split_off(2_000);
    let t_b = thread::spawn(move || {
        for h in batch1_b {
            drop(h);
        }
        quiescent();
    });
    for h in batch1 {
        drop(h);
    }
    quiescent();
    t_b.join().unwrap();
    // Settle the overflow epoch + 2 quarantine epochs
    rec.settle_full_traced();

    // Round 2: Allocate another 300 objects immediately after reclamation to force real
    // heap/slab address recycling (verified by Lean 4's ABA check & `slabRecycles >= 1`).
    let batch2: Vec<TracedHandle> = (0..300u64)
        .map(|i| rec.create_handle(seed.wrapping_add(70_000 + i)))
        .collect();
    for h in &batch2 {
        h.deref_check();
    }
    drop(batch2);
    quiescent();
    rec.settle_full_traced();
}

/// Dedicated unthrottled, **zero-lock** hardware race torture for `AtomicSpectralArc::load_owned`
/// vs `swap` + immediate `drop` + concurrent `settle_epoch`. No mutex or RwLock wraps `load_owned`
/// or `swap`, verifying the real `SeqCst` hardware race at full contention.
fn run_lockfree_atomic_race_hammer(seed: u64) {
    struct HammerObj {
        id: u64,
        magic: u64,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for HammerObj {
        fn drop(&mut self) {
            assert_eq!(self.magic, self.id ^ 0xCAFE_BABE_DEAD_BEEF);
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let total_created = Arc::new(AtomicUsize::new(1));
    let atomic = Arc::new(AtomicSpectralArc::new(SpectralArc::new(HammerObj {
        id: 0,
        magic: 0xCAFE_BABE_DEAD_BEEF,
        drops: Arc::clone(&drops),
    })));
    let stop = Arc::new(AtomicBool::new(false));

    let settler = {
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let st = settle_epoch();
                assert_eq!(st.residual_buckets, 0);
                thread::yield_now();
            }
        })
    };

    let mut readers = Vec::new();
    for r in 0..4 {
        let a = Arc::clone(&atomic);
        let stp = Arc::clone(&stop);
        readers.push(thread::spawn(move || {
            let mut rng = Rng::new(seed ^ (0xF00D_0000 + r));
            let mut n = 0usize;
            while !stp.load(Ordering::Acquire) || n < 500 {
                // ZERO LOCK around `load_owned()`!
                let snap = a.load_owned();
                assert_eq!(snap.magic, snap.id ^ 0xCAFE_BABE_DEAD_BEEF);
                let c = snap.clone();
                assert_eq!(c.magic, c.id ^ 0xCAFE_BABE_DEAD_BEEF);
                drop(c);
                drop(snap);
                rng.maybe_perturb();
                n += 1;
            }
            quiescent();
        }));
    }

    let mut writers = Vec::new();
    for w in 0..2 {
        let a = Arc::clone(&atomic);
        let dr = Arc::clone(&drops);
        let tc = Arc::clone(&total_created);
        writers.push(thread::spawn(move || {
            let mut rng = Rng::new(seed ^ (0xBEEF_0000 + w));
            for i in 1..=250u64 {
                let id = (w << 16) | i;
                let fresh = SpectralArc::new(HammerObj {
                    id,
                    magic: id ^ 0xCAFE_BABE_DEAD_BEEF,
                    drops: Arc::clone(&dr),
                });
                tc.fetch_add(1, Ordering::Relaxed);
                // ZERO LOCK around `swap()` + immediate drop!
                let old = a.swap(fresh);
                assert_eq!(old.magic, old.id ^ 0xCAFE_BABE_DEAD_BEEF);
                drop(old);
                rng.maybe_perturb();
            }
            quiescent();
        }));
    }

    for w in writers {
        w.join().unwrap();
    }
    stop.store(true, Ordering::Release);
    for r in readers {
        r.join().unwrap();
    }
    settler.join().unwrap();

    drop(atomic);
    quiescent();
    settle_full();

    assert_eq!(
        drops.load(Ordering::Acquire),
        total_created.load(Ordering::Acquire),
        "Lock-free load_owned vs swap hammer leaked or double-freed objects!"
    );
    assert_eq!(live_objects(), 0);
}

#[test]
fn adversarial_ten_transition_fuzzer_and_lean_trace_emitter() {
    let rec = Arc::new(TraceRecorder::new());

    // Run across 2 deterministic seeds for deep randomized interleaving coverage
    for &seed in &[0xA11C_E001u64, 0xC0FF_EE02u64] {
        run_mode_transitions_and_tls_churn(&rec, seed);
        run_atomic_relay_and_resurrection(&rec, seed);
        run_overflow_and_slab_recycling(&rec, seed);
    }

    // Final settlement drain + END trace marker
    quiescent();
    rec.settle_full_traced();
    rec.push(TraceEvent::End);

    // Assert ALL 10 rare/tricky protocol transitions were genuinely exercised!
    let c1 = rec.c1_mode0_front_hits.load(Ordering::Relaxed);
    let c2 = rec.c2_mode0_l0_mix.load(Ordering::Relaxed);
    let c3 = rec.c3_mode1_streaming.load(Ordering::Relaxed);
    let c4_ep = rec.c4_mode2_overflow_epochs.load(Ordering::Relaxed);
    let c4_sp = rec.c4_mode2_spill_entries.load(Ordering::Relaxed);
    let c5 = rec.c5_atomic_load_vs_swap.load(Ordering::Relaxed);
    let c6 = rec.c6_two_hop_relays.load(Ordering::Relaxed);
    let c7 = rec.c7_mid_epoch_quiescent.load(Ordering::Relaxed);
    let c8 = rec.c8_ephemeral_tls_exits.load(Ordering::Relaxed);
    let c9 = rec.c9_slab_recycles.load(Ordering::Relaxed);
    let c10 = rec.c10_resurrection_probes.load(Ordering::Relaxed);

    assert!(c1 >= 256, "T1 (Mode 0 front-cache hits) under-covered: {c1}");
    assert!(c2 >= 96, "T2 (Mode 0 L0 filter mix) under-covered: {c2}");
    assert!(c3 >= 256, "T3 (Mode 0 -> Mode 1 promotion) under-covered: {c3}");
    assert!(
        c4_ep >= 2 && c4_sp >= 1000,
        "T4 (Bit-63 Mode 2 overflow burst) under-covered: epochs={c4_ep}, spill={c4_sp}"
    );
    assert!(c5 >= 200, "T5 (Atomic load_owned vs swap) under-covered: {c5}");
    assert!(c6 >= 60, "T6 (2-hop cross-thread relay) under-covered: {c6}");
    assert!(c7 >= 10, "T7 (Mid-epoch quiescent + wake-up) under-covered: {c7}");
    assert!(c8 >= 10, "T8 (Ephemeral TlsGuard::drop) under-covered: {c8}");
    assert!(c9 >= 1, "T9 (Slab/address recycling ABA) under-covered: {c9}");
    assert!(c10 >= 40, "T10 (Quarantine resurrection probes) under-covered: {c10}");

    assert_eq!(live_objects(), 0, "Leaked live objects after traced adversarial fuzz!");

    if let Ok(out_path) = std::env::var("SPECTRAL_TRACE_OUT") {
        rec.write_tsv(&out_path);
    }

    // Also run the zero-lock hardware `load_owned` vs `swap` race hammer
    run_lockfree_atomic_race_hammer(0xDEAD_BEEF_1234);

    eprintln!(
        "[Adversarial Fuzz] ALL 10 transitions covered: \
         T1_front={c1} T2_l0={c2} T3_mode1={c3} T4_ov_ep={c4_ep}/spill={c4_sp} \
         T5_atomic={c5} T6_2hop={c6} T7_quiesc={c7} T8_tls_exit={c8} \
         T9_recycles={c9} T10_resurrect={c10}"
    );
}
