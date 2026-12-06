//! Windows: a read-only view confined to an arithmetic progression of its owner's cells.
//!
//! A [`Window`] is three integers. A view through it ([`Store::viewing_window`]) has, as its whole
//! memory, the owner's cells `base + stride * i` for integer `0 <= i < len`, each at address `i`:
//! - a read at an index outside `0..len`, or at a graph-node address, is
//!   [`StoreError::OutsideWindow`]: never a guess, never the owner's cell of that address;
//! - a read inside the window of a cell the owner never wrote is [`StoreError::Unset`], as anywhere;
//! - nothing can be written through it ([`StoreError::ReadOnlyMemory`]), and nothing is copied.
//!
//! Windows NEST: a window onto a windowed view maps its indices into that view's indices, and every
//! level checks its own bound, so the inner index must be inside the inner window and its image
//! inside the outer one. No level can reach a cell the level outside it could not. `stride` may be
//! zero or negative; `len` may be zero (a view with no cell).
//!
//! A view holds its windows (three integers per level), and they count towards its size in bits.

use crate::{size_bits, Address, Capacity, Store, StoreError};
use qlm_alu::{BigInt, Value};
use std::sync::Arc;

/// The cells `base + stride * i`, `0 <= i < len`, of the memory a view is made on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    pub base: BigInt,
    pub stride: BigInt,
    pub len: BigInt,
}

impl Window {
    /// Accounted size, in bits (its three integers, as [`size_bits`] counts integers).
    pub fn bits(&self) -> u64 {
        [&self.base, &self.stride, &self.len]
            .into_iter()
            .map(|i| i.bits().max(1))
            .sum()
    }

    /// Where index `i` of the window lies in the memory it is made on; `None` outside `0..len`.
    pub fn image(&self, i: &BigInt) -> Option<BigInt> {
        (*i >= BigInt::from(0) && *i < self.len).then(|| &self.base + &self.stride * i)
    }
}

impl Store {
    /// A store with its own `registers` whose memory is `window` of what `owner` sees (see the
    /// module documentation), read-only. If `owner` is itself a windowed view the windows nest.
    /// Fails if `window.len` is negative, or if the registers and the windows held exceed `bits`.
    pub fn viewing_window(
        owner: &Store,
        window: Window,
        registers: Vec<Value>,
        bits: u64,
    ) -> Result<Store, StoreError> {
        if window.len < BigInt::from(0) {
            return Err(StoreError::WindowLength { len: window.len });
        }
        let mut windows = owner.windows.clone();
        windows.push(window);
        Store::view_through(owner, windows, registers, bits)
    }

    pub(crate) fn view_through(
        owner: &Store,
        windows: Vec<Window>,
        registers: Vec<Value>,
        bits: u64,
    ) -> Result<Store, StoreError> {
        let held: u64 = registers.iter().map(size_bits).sum::<u64>()
            + windows.iter().map(Window::bits).sum::<u64>();
        if held > bits {
            return Err(StoreError::SizeExceeded {
                bits: held,
                capacity: bits,
            });
        }
        let mut s = Store::new(registers, Capacity { cells: 0, bits })?;
        s.mem = Arc::clone(&owner.mem);
        s.view = true;
        s.windows = windows;
        s.bits = held;
        Ok(s)
    }

    /// The windows this store reads memory through, outermost first (empty: all of it).
    pub fn windows(&self) -> &[Window] {
        &self.windows
    }

    /// The address in the shared memory of `address` as this view names it: through every window,
    /// innermost first, each checking its bound.
    pub(crate) fn owner_address(&self, address: &Address) -> Result<Address, StoreError> {
        let outside = || StoreError::OutsideWindow {
            address: address.clone(),
        };
        let Address::Index(i) = address else {
            return Err(outside());
        };
        let mut at = i.clone();
        for w in self.windows.iter().rev() {
            at = w.image(&at).ok_or_else(outside)?;
        }
        Ok(Address::Index(at))
    }
}
