//! Cache-line-padded lock-free SPSC ring buffer (128-byte aligned for Apple Silicon).

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[repr(align(128))]
struct PaddedAtomicUsize(AtomicUsize);

pub struct SpscInner<T, const N: usize> {
    head: PaddedAtomicUsize, // written by consumer, read by producer
    tail: PaddedAtomicUsize, // written by producer, read by consumer
    buf: [UnsafeCell<MaybeUninit<T>>; N],
}

unsafe impl<T: Send, const N: usize> Sync for SpscInner<T, N> {}
unsafe impl<T: Send, const N: usize> Send for SpscInner<T, N> {}

pub struct Producer<T, const N: usize> {
    inner: Arc<SpscInner<T, N>>,
    cached_head: usize,
    local_tail: usize,
}

pub struct Consumer<T, const N: usize> {
    inner: Arc<SpscInner<T, N>>,
    cached_tail: usize,
    local_head: usize,
}

pub fn spsc_channel<T, const N: usize>() -> (Producer<T, N>, Consumer<T, N>) {
    assert!(N.is_power_of_two() && N >= 2);
    let inner = Arc::new(SpscInner {
        head: PaddedAtomicUsize(AtomicUsize::new(0)),
        tail: PaddedAtomicUsize(AtomicUsize::new(0)),
        buf: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
    });
    (
        Producer {
            inner: Arc::clone(&inner),
            cached_head: 0,
            local_tail: 0,
        },
        Consumer {
            inner,
            cached_tail: 0,
            local_head: 0,
        },
    )
}

impl<T, const N: usize> Producer<T, N> {
    #[inline(always)]
    pub fn push(&mut self, val: T) -> Result<(), T> {
        let mask = N - 1;
        if self.local_tail.wrapping_sub(self.cached_head) == N {
            self.cached_head = self.inner.head.0.load(Ordering::Acquire);
            if self.local_tail.wrapping_sub(self.cached_head) == N {
                return Err(val);
            }
        }
        unsafe {
            (*self.inner.buf.get_unchecked(self.local_tail & mask).get()).write(val);
        }
        self.local_tail = self.local_tail.wrapping_add(1);
        self.inner.tail.0.store(self.local_tail, Ordering::Release);
        Ok(())
    }

    #[inline(always)]
    pub fn push_spin(&mut self, mut val: T) {
        loop {
            match self.push(val) {
                Ok(()) => return,
                Err(v) => {
                    val = v;
                    std::hint::spin_loop();
                }
            }
        }
    }
}

impl<T, const N: usize> Consumer<T, N> {
    #[inline(always)]
    pub fn pop(&mut self) -> Option<T> {
        let mask = N - 1;
        if self.local_head == self.cached_tail {
            self.cached_tail = self.inner.tail.0.load(Ordering::Acquire);
            if self.local_head == self.cached_tail {
                return None;
            }
        }
        let val = unsafe {
            (*self.inner.buf.get_unchecked(self.local_head & mask).get()).assume_init_read()
        };
        self.local_head = self.local_head.wrapping_add(1);
        self.inner.head.0.store(self.local_head, Ordering::Release);
        Some(val)
    }

    #[inline(always)]
    pub fn pop_spin(&mut self) -> T {
        loop {
            if let Some(v) = self.pop() {
                return v;
            }
            std::hint::spin_loop();
        }
    }
}

impl<T, const N: usize> Drop for SpscInner<T, N> {
    fn drop(&mut self) {
        let mut h = *self.head.0.get_mut();
        let t = *self.tail.0.get_mut();
        let mask = N - 1;
        while h != t {
            unsafe {
                (*self.buf[h & mask].get()).assume_init_drop();
            }
            h = h.wrapping_add(1);
        }
    }
}
