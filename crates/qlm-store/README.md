# qlm-store

The *store* of the Q-LM compute engine: typed exact working state over `qlm-alu` values.

- **Register file:** its size is chosen by the caller, so there is no fixed architecture. Every
  register is initialised explicitly, with no implicit zero, and any register can be made read-only
  (for example, constants given as inputs).
- **Memory:** addresses are integers or graph-node references. Capacity, in cells and in total bits
  over everything held (values and addresses), is supplied by the caller. Reading a never-written cell is `Unset`, which is distinct from a cell holding an
  unknown value.
- **Atomic batches:** `Store::commit` validates every write first, then applies all of them or
  none. A failed batch leaves the store exactly as it was, so a wrong program can't corrupt its
  state.
- **Scope:** no instructions, control flow or programs. Those are separate components.

## Tests (`cargo test -p qlm-store`)

- configurable register counts, including zero;
- read-only registers;
- atomicity on every kind of failure;
- capacity accounting, where overwrites are free and a repeated new cell counts once;
- unset versus unknown;
- integer versus node addresses;
- 200 random sequences of batches against a separately written reference model.
