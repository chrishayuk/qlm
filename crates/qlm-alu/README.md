# qlm-alu

The exact arithmetic-logic unit of the Q-LM compute engine: the *mill*. It applies one primitive
operation to typed exact values and returns a typed exact value or a typed error.

It is deliberately a separate, dependency-light crate at the bottom of the workspace: it depends on
no other Q-LM crate, and the store, step, program, synthesis, working-graph and block crates build
on its values. Registers, memory, rule execution and traces are separate components built on top
of it. The programs that run on this machinery are meant to be acquired by learning, never written
into it.

## Contents

- **Values:** arbitrary-precision integers, exact rationals (canonical: lowest terms, never
  integral), booleans, graph-node references, and unknowns.
- **Operations:** `ADD SUB MUL DIV QUOT MOD NEG EQ LT GT AND OR NOT`. That is the whole set. There
  are no composite or task operations: no factorial, gcd, sort or search.
- **Semantics:**
  - No implicit coercions.
  - `DIV` is exact. `QUOT` and `MOD` are Euclidean on integers.
  - `EQ` compares within a kind; `LT` and `GT` order numbers only.
- **Errors:** every failed application is an `AluError` in one of three classes
  (`AluError::class`):
  - **invalid:** wrong arity, kind, a non-integer operand or a zero divisor. It can never succeed
    with these operands.
  - **undetermined:** an unknown operand. This is a gap in knowledge, not an invalid computation.
  - **resource:** a caller bound was reached.
- **Limits:** always supplied by the caller (`Limits::bounded(result_bits, work_bits)` or
  `Limits::unbounded()`), with no default.
  - The work bound is checked before computing, from operand sizes: rational add, multiply and
    divide, and the cross-multiplications done for comparisons.
  - An expensive intermediate is refused even when the reduced result would be small.
- **Equality:** numbers compare by numeric value across integer and rational. Booleans compare with
  booleans, and references with references (by identity). Any other pairing is a type mismatch,
  not `false`.
- **References:** the same identity as `qlm_wgraph::basics::NodeId` (a `usize` index), converted exactly with
  `NodeId::from_index` and `NodeId::index`. There is no dependency on `qlm-wgraph`.
- **Text form:** canonical and versioned (`TEXT_FORMAT = "qlm-alu/1"`). For example `12`, `-7/3`,
  `true`, `@5` and `?3`, plus operation names. Non-canonical spellings are rejected on parse.
- **Panics:** `Alu::apply` does not panic for operands built through the public API. Under
  `Limits::bounded`, intermediates are bounded by `work_bits`. Under `Limits::unbounded`, memory is
  the only limit, and allocation failure aborts as usual in Rust.

## Tests (`cargo test -p qlm-alu`)

| test | reference |
|---|---|
| `reference_i128` | 20,000 random cases per op family against a hand-written i128 rational and Euclidean reference |
| `python_reference` | 6,000 cases computed by Python's `fractions` (independent implementation), operands up to 10^40; regenerate with `tests/fixtures/gen_reference.py` |
| `type_matrix` | every op on every combination of operand kinds, against a specification written separately from the implementation; wrong arity for every op |
| `laws` | commutativity, associativity, distributivity, inverses and trichotomy on rationals with hundreds of digits; the Euclidean identity on large integers |
| unit tests | canonical form and text round-trip (rejecting non-canonical spellings), coercion rules, unknowns, error classes, work and result bounds (including an expensive product whose reduced result is 1), node-id conversion, op names round-trip |
