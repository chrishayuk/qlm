//! An interrupt (Ctrl-C) as a request to stop, so that a long command refuses in its own words and leaves no partial
//! output. A second interrupt ends the process at once: some kernels run to their end before they ask.
use std::sync::atomic::{AtomicBool, Ordering};

static REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn note(_: libc::c_int) {
    REQUESTED.store(true, Ordering::Relaxed);
    // SAFETY: signal is async-signal-safe, and SIG_DFL is a valid disposition.
    unsafe { libc::signal(libc::SIGINT, libc::SIG_DFL) };
}

/// From here on, the first interrupt is noted instead of ending the process.
pub fn watch() {
    let handler: extern "C" fn(libc::c_int) = note;
    // SAFETY: the handler only stores to an atomic and calls signal, both async-signal-safe.
    unsafe { libc::signal(libc::SIGINT, handler as libc::sighandler_t) };
}

pub fn requested() -> bool {
    REQUESTED.load(Ordering::Relaxed)
}
