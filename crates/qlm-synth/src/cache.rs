//! Memory of calls already made, for the search: physical work saved, nothing else changed.
//!
//! A call's outcome depends only on the operation (its graph, frame, constants, allowance and the
//! operations it calls in turn) and the arguments. Within one search the operations are fixed, so the
//! key is the operation's position and the arguments. An entry is the result (or that the call fails:
//! undefined, an empty cell, its own allowance, beyond 64 bits) and the work it took, nested
//! calls included.
//!
//! - **Logical work is charged in full** on a hit, so budgets end a search at the same choice with
//!   or without the memory. Where the remaining work does not cover the recorded work, the call ends
//!   exactly as it would have: the limit spent, no result.
//! - **A call cut short by the work limit is never stored:** its outcome belongs to that limit.
//! - **Bounded:** a fixed number of slots, supplied by the caller (0: no memory); a new entry
//!   replaces the one in its slot. Deterministic.
//! - **Operations that read memory are not remembered:** their result depends on it, and the key does not
//!   hold it. A call with a WINDOW always reads memory, through a window the key does not hold
//!   either: it is never remembered, so it is never answered for another window or other contents.
//!   (A caller that executes an operation directly on the whole of one fixed memory may put what
//!   names that memory in the key, as the term search does with the example's number.)
//! - **Operations with several results are not remembered:** an entry holds one result.
//! - Calls with more than [`MAX_ARGS`] arguments are not stored.

use qlm_program::exec::Work;

/// The most arguments of a stored call.
pub const MAX_ARGS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    operation: u32,
    len: u32,
    args: [i64; MAX_ARGS],
}

#[derive(Clone, Copy)]
struct Entry {
    key: Key,
    result: Option<i64>,
    work: u64,
}

/// What the memory did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallStats {
    /// Calls made by candidate programs (not those nested inside them).
    pub calls: u64,
    /// Answered without executing.
    pub hits: u64,
    /// Steps not executed because of hits (charged all the same).
    pub saved: u64,
}

/// The memory of calls.
pub struct Calls {
    slots: Vec<Option<Entry>>,
    pub stats: CallStats,
}

/// The bytes one slot takes.
pub const SLOT_BYTES: usize = std::mem::size_of::<Option<Entry>>();

impl Calls {
    /// Memory for at most `slots` calls (rounded down to a power of two; 0: none).
    pub fn new(slots: usize) -> Calls {
        let n = if slots == 0 { 0 } else { 1 << slots.ilog2() };
        Calls {
            slots: vec![None; n],
            stats: CallStats::default(),
        }
    }

    fn slot(&self, key: &Key) -> usize {
        let mut h = u64::from(key.operation) ^ 0x9E37_79B9_7F4A_7C15;
        for a in &key.args[..key.len as usize] {
            h = (h ^ *a as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 29;
        }
        h as usize & (self.slots.len() - 1)
    }

    /// A call that is never remembered (it reads memory, or has several results); counted among the
    /// calls.
    pub fn forgotten<T>(&mut self, execute: impl FnOnce() -> T) -> T {
        self.stats.calls += 1;
        execute()
    }

    /// The outcome of calling operation number `operation` on `args` under `work`: `execute` run, or
    /// its remembered outcome.
    pub fn call(
        &mut self,
        operation: usize,
        args: &[i64],
        work: &mut Work,
        execute: impl FnOnce(&mut Work) -> Option<i64>,
    ) -> Option<i64> {
        self.stats.calls += 1;
        let key = match (u32::try_from(operation), self.slots.is_empty()) {
            (Ok(operation), false) if args.len() <= MAX_ARGS => {
                let mut a = [0; MAX_ARGS];
                a[..args.len()].copy_from_slice(args);
                Key {
                    operation,
                    len: args.len() as u32,
                    args: a,
                }
            }
            _ => return execute(work),
        };
        let slot = self.slot(&key);
        if let Some(e) = self.slots[slot].filter(|e| e.key == key) {
            self.stats.hits += 1;
            let left = work.limit.saturating_sub(work.used);
            self.stats.saved += e.work.min(left);
            if e.work > left {
                work.used = work.limit;
                return None;
            }
            work.used += e.work;
            return e.result;
        }
        let before = work.used;
        let result = execute(work);
        // a failure with the limit spent may be the limit's: not an outcome of the call itself
        if result.is_some() || work.used < work.limit {
            self.slots[slot] = Some(Entry {
                key,
                result,
                work: work.used - before,
            });
        }
        result
    }
}
