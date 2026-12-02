//! PObserve-style Runtime Conformance Monitor verifying real multi-threaded `spectral-arc`
//! executions against the formal invariants in `SPEC.md` (`P1`, `P2`, `P6`), plus non-vacuity
//! mutation tests confirming the monitor catches injected premature frees and double frees.

use spectral_arc::{AtomicSpectralArc, SpectralArc, live_objects, quiescent, settle_epoch, settle_full};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(Debug)]
struct ObjGhost {
    live_handles: i64,
    dropped_count: u64,
    zero_epoch: Option<u64>,
    freed_epoch: Option<u64>,
}

/// Independent runtime oracle checking `SPEC.md` properties `P1`, `P2`, and `P6` on every event.
struct SpecMonitor {
    epoch: AtomicU64,
    objs: Mutex<HashMap<u64, ObjGhost>>,
}

impl SpecMonitor {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            objs: Mutex::new(HashMap::new()),
        }
    }

    fn on_create(&self, tag: u64) {
        let mut map = self.objs.lock().unwrap();
        let prev = map.insert(
            tag,
            ObjGhost {
                live_handles: 1,
                dropped_count: 0,
                zero_epoch: None,
                freed_epoch: None,
            },
        );
        assert!(prev.is_none(), "CONFORMANCE VIOLATION: duplicate object tag {tag}");
    }

    fn on_acquire_handle(&self, tag: u64) {
        let mut map = self.objs.lock().unwrap();
        let g = map.get_mut(&tag).expect("CONFORMANCE VIOLATION: unknown object tag");
        assert_eq!(
            g.dropped_count, 0,
            "CONFORMANCE VIOLATION (P1): acquired handle after physical drop of tag {tag}"
        );
        g.live_handles += 1;
        g.zero_epoch = None;
    }

    fn on_deref(&self, tag: u64) {
        let map = self.objs.lock().unwrap();
        let g = map.get(&tag).expect("CONFORMANCE VIOLATION: unknown object tag");
        assert_eq!(
            g.dropped_count, 0,
            "CONFORMANCE VIOLATION (P1): use-after-free deref of tag {tag}"
        );
        assert!(
            g.live_handles >= 1,
            "CONFORMANCE VIOLATION (P1): deref with zero ghost live handles on tag {tag}"
        );
    }

    fn on_release_handle(&self, tag: u64) {
        let ep = self.epoch.load(Ordering::Acquire);
        let mut map = self.objs.lock().unwrap();
        let g = map.get_mut(&tag).expect("CONFORMANCE VIOLATION: unknown object tag");
        assert!(
            g.live_handles >= 1,
            "CONFORMANCE VIOLATION (P2): handle underflow on tag {tag}"
        );
        assert_eq!(
            g.dropped_count, 0,
            "CONFORMANCE VIOLATION (P1): handle dropped after physical free of tag {tag}"
        );
        g.live_handles -= 1;
        if g.live_handles == 0 {
            g.zero_epoch = Some(ep);
        }
    }

    fn on_physical_drop(&self, tag: u64) {
        let ep = self.epoch.load(Ordering::Acquire);
        let mut map = self.objs.lock().unwrap();
        let g = map.get_mut(&tag).expect("CONFORMANCE VIOLATION: unknown object tag");
        assert_eq!(
            g.live_handles, 0,
            "CONFORMANCE VIOLATION (P1): premature physical drop of tag {tag} while {} handles live!",
            g.live_handles
        );
        assert_eq!(
            g.dropped_count, 0,
            "CONFORMANCE VIOLATION (P2): double free of tag {tag}!"
        );
        g.dropped_count += 1;
        g.freed_epoch = Some(ep);
    }

    fn on_settle_epoch(&self) -> spectral_arc::SettleStats {
        // Advance the monitor's logical epoch BEFORE `settle_epoch()` advances `GLOBAL_EPOCH_WORD`
        // so threads that already acked `E + 1` during `settle_epoch()` cannot stamp `zero_epoch = E`.
        let new_ep = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let st = settle_epoch();
        assert_eq!(
            st.residual_buckets, 0,
            "CONFORMANCE VIOLATION (A2): non-zero residual buckets during settlement"
        );
        // Check P6: any object whose last handle was released >= 3 epochs ago must be reclaimed.
        let map = self.objs.lock().unwrap();
        for (&tag, g) in map.iter() {
            if let Some(z) = g.zero_epoch {
                if new_ep >= z + 3 {
                    assert_eq!(
                        g.dropped_count, 1,
                        "CONFORMANCE VIOLATION (P6): tag {tag} reached 0 handles at epoch {z} \
                         but remained unreclaimed at epoch {new_ep}"
                    );
                }
            }
        }
        st
    }

    fn assert_all_reclaimed_once(&self) {
        let map = self.objs.lock().unwrap();
        for (&tag, g) in map.iter() {
            assert_eq!(
                g.live_handles, 0,
                "CONFORMANCE VIOLATION (P2): tag {tag} still has {} live handles at end",
                g.live_handles
            );
            assert_eq!(
                g.dropped_count, 1,
                "CONFORMANCE VIOLATION (P6): tag {tag} dropped {} times (expected 1)",
                g.dropped_count
            );
        }
    }
}

struct MonitoredPayload {
    tag: u64,
    monitor: Arc<SpecMonitor>,
}

impl Drop for MonitoredPayload {
    fn drop(&mut self) {
        self.monitor.on_physical_drop(self.tag);
    }
}

/// Owned handle wrapper that reports `clone` / `deref` / `drop` events to `SpecMonitor`
/// in strict lockstep with the underlying `SpectralArc<MonitoredPayload>`.
struct MonitoredHandle {
    arc: SpectralArc<MonitoredPayload>,
}

impl MonitoredHandle {
    fn new(tag: u64, monitor: Arc<SpecMonitor>) -> Self {
        monitor.on_create(tag);
        Self {
            arc: SpectralArc::new(MonitoredPayload { tag, monitor }),
        }
    }

    fn read_tag(&self) -> u64 {
        let t = self.arc.tag;
        self.arc.monitor.on_deref(t);
        t
    }
}

impl Clone for MonitoredHandle {
    fn clone(&self) -> Self {
        self.arc.monitor.on_acquire_handle(self.arc.tag);
        Self {
            arc: self.arc.clone(),
        }
    }
}

impl Drop for MonitoredHandle {
    fn drop(&mut self) {
        // Release ghost handle BEFORE dropping the underlying `SpectralArc` so the settler
        // never observes the physical drop prior to the ghost release event.
        self.arc.monitor.on_release_handle(self.arc.tag);
    }
}

#[test]
fn runtime_conformance_monitor_multithread_clone_send_and_atomic_swap() {
    let monitor = Arc::new(SpecMonitor::new());
    let next_tag = Arc::new(AtomicU64::new(1));

    // Initial tracked objects for AtomicSpectralArc + cross-thread SPSC relays
    let init_tag = next_tag.fetch_add(1, Ordering::Relaxed);
    monitor.on_create(init_tag);
    let atomic = Arc::new(AtomicSpectralArc::new(SpectralArc::new(MonitoredPayload {
        tag: init_tag,
        monitor: Arc::clone(&monitor),
    })));
    // Track the handle owned inside `atomic` by keeping its tag in a small atomic lock only for
    // ghost bookkeeping of `load_owned` vs `swap`.
    let atomic_ghost_lock = Arc::new(Mutex::new(()));

    let stop = Arc::new(AtomicBool::new(false));
    let mut workers = Vec::new();

    // 4 reader threads calling real `AtomicSpectralArc::load_owned()` + clone/deref/drop
    for _ in 0..4 {
        let a = Arc::clone(&atomic);
        let gl = Arc::clone(&atomic_ghost_lock);
        let stp = Arc::clone(&stop);
        workers.push(thread::spawn(move || {
            let mut ops = 0usize;
            while !stp.load(Ordering::Relaxed) || ops < 200 {
                // Take ghost lock only to record the ghost handle atomically with `load_owned`
                // so the ghost oracle has a clean linearization point; `SpectralArc::drop` runs
                // completely outside the ghost lock!
                let loaded = {
                    let _g = gl.lock().unwrap();
                    let snap = a.load_owned();
                    snap.monitor.on_acquire_handle(snap.tag);
                    MonitoredHandle { arc: snap }
                };
                let c = loaded.clone();
                let _ = c.read_tag();
                let _ = loaded.read_tag();
                drop(c);
                drop(loaded);
                ops += 1;
            }
            quiescent();
        }));
    }

    // 2 cross-thread producer/consumer threads exercising asymmetric epoch skew
    let (tx, rx) = std::sync::mpsc::sync_channel::<MonitoredHandle>(32);
    let prod = {
        let mon = Arc::clone(&monitor);
        let nt = Arc::clone(&next_tag);
        thread::spawn(move || {
            for _ in 0..400 {
                let tag = nt.fetch_add(1, Ordering::Relaxed);
                let h = MonitoredHandle::new(tag, Arc::clone(&mon));
                let c = h.clone();
                tx.send(c).unwrap();
                let _ = h.read_tag();
                drop(h);
            }
            quiescent();
        })
    };
    let cons = thread::spawn(move || {
        for h in rx {
            let _ = h.read_tag();
            drop(h);
        }
        quiescent();
    });

    // Main thread concurrently hot-reloads `AtomicSpectralArc` and drives epoch settlements!
    for round in 0..120u64 {
        let new_tag = next_tag.fetch_add(1, Ordering::Relaxed);
        monitor.on_create(new_tag);
        let new_arc = SpectralArc::new(MonitoredPayload {
            tag: new_tag,
            monitor: Arc::clone(&monitor),
        });
        let old = {
            let _g = atomic_ghost_lock.lock().unwrap();
            let displaced = atomic.swap(new_arc);
            MonitoredHandle { arc: displaced }
        };
        let _ = old.read_tag();
        drop(old);

        if round % 6 == 0 {
            quiescent();
            monitor.on_settle_epoch();
        }
    }

    stop.store(true, Ordering::Release);
    quiescent();
    prod.join().unwrap();
    cons.join().unwrap();
    for w in workers {
        w.join().unwrap();
    }

    // Drop the `AtomicSpectralArc` container itself
    let final_tag = {
        let snap = atomic.load_owned();
        let t = snap.tag;
        snap.monitor.on_acquire_handle(t);
        let h = MonitoredHandle { arc: snap };
        drop(h);
        t
    };
    monitor.on_release_handle(final_tag);
    drop(atomic);

    quiescent();
    for _ in 0..4 {
        monitor.on_settle_epoch();
    }
    let _ = settle_full();

    monitor.assert_all_reclaimed_once();
    assert_eq!(live_objects(), 0);
}

/// Non-vacuity mutation test 1: premature physical drop while a handle is still live MUST fail.
#[test]
#[should_panic(expected = "CONFORMANCE VIOLATION (P1)")]
fn conformance_monitor_mutation_catches_premature_drop() {
    let mon = SpecMonitor::new();
    mon.on_create(42);
    // Bug: physical drop fires while live_handles == 1!
    mon.on_physical_drop(42);
}

/// Non-vacuity mutation test 2: double free MUST fail.
#[test]
#[should_panic(expected = "CONFORMANCE VIOLATION (P2)")]
fn conformance_monitor_mutation_catches_double_free() {
    let mon = SpecMonitor::new();
    mon.on_create(99);
    mon.on_release_handle(99);
    mon.on_physical_drop(99);
    // Bug: second physical drop!
    mon.on_physical_drop(99);
}

/// Non-vacuity mutation test 3: unreclaimed leak past epoch `z + 3` MUST fail.
#[test]
#[should_panic(expected = "CONFORMANCE VIOLATION (P6)")]
fn conformance_monitor_mutation_catches_leak_past_quarantine() {
    let mon = SpecMonitor::new();
    mon.on_create(7);
    mon.on_release_handle(7);
    // Bug: 3 epochs settle without `on_physical_drop(7)` ever firing!
    for _ in 0..3 {
        quiescent();
        mon.on_settle_epoch();
    }
}
