//! The heap meter of `qlm` (INTROSPECT-001, the runtime source): the system allocator, counting the bytes
//! requested and still live, and the most live at once since the last [`start_peak`]. Counted per allocation
//! (Relaxed atomics); what the allocator rounds up or the OS maps beyond the requests is not counted, so these are
//! heap bytes requested, below the process footprint. Every `qlm` command runs under it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(n: usize) {
    let now = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(now, Relaxed);
}

fn shrank(n: usize) {
    LIVE.fetch_sub(n, Relaxed);
}

// SAFETY: every call is forwarded to the system allocator unchanged; the counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        shrank(l.size());
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            if n >= l.size() {
                grew(n - l.size());
            } else {
                shrank(l.size() - n);
            }
        }
        q
    }
}

/// Heap bytes live now.
pub fn live() -> usize {
    LIVE.load(Relaxed)
}

/// The most heap bytes live at once since the last [`start_peak`].
pub fn peak() -> usize {
    PEAK.load(Relaxed)
}

/// Starts a new peak from what is live now.
pub fn start_peak() {
    PEAK.store(live(), Relaxed);
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_table_is_counted_while_it_lives_and_in_the_peak_after() {
        super::start_peak();
        let before = super::live();
        let v = vec![1.5f64; 1 << 20];
        assert!(super::live() >= before + (8 << 20), "the table is live");
        drop(v);
        assert!(super::peak() >= before + (8 << 20), "and in the peak");
    }
}
