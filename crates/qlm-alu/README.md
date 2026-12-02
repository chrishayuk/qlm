# qlm-alu

The exact arithmetic-logic unit of the Q-LM compute engine: the *mill*. It applies one primitive
operation to typed exact values and returns a typed exact value or a typed error.

It is deliberately a separate, dependency-light crate. Nothing else in the workspace depends on
it yet, and it depends on no other Q-LM crate. Registers, memory, rule execution and traces are
separate components built on top of it. The programs that run on this machinery are meant to be
acquired by learning, never written into it.

## Contents

- **Values:** arbitrary-precision integers, exact rationals (canonical: lowest terms, never
  integral), booleans, graph-node references, and unknowns.
- **Operations:** `ADD SUB MUL DIV QUOT MOD NEG EQ LT GT AND OR NOT`. That is the whole set. There
  are no composite or task operations: no factorial, gcd, sort or search.
- **Semantics:**
  - No implicit coercions.
  - `DIV` is exact. `QUOT` and `MOD` are Euclidean on integers.
  - `EQ` compares within a kind; `LT` and `GT` order numbers only.
- **Errors:** every invalid application is an `AluError`: wrong arity, type mismatch, non-integer
  operand, division by zero, an undetermined (unknown) operand, or a size limit exceeded. Nothing
  panics on any input.
- **Limits:** size limits are always supplied by the caller (`Limits::max_bits` or
  `Limits::unbounded`), and there is no default. Products that must exceed the limit are refused
  before they are computed.

## Tests (`cargo test -p qlm-alu`)

| test | reference |
|---|---|
| `reference_i128` | 20,000 random cases per op family against a hand-written i128 rational and Euclidean reference |
| `python_reference` | 6,000 cases computed by Python's `fractions` (independent implementation), operands up to 10^40; regenerate with `tests/fixtures/gen_reference.py` |
| `type_matrix` | every op on every combination of operand kinds, against a specification written separately from the implementation; wrong arity for every op |
| `laws` | commutativity, associativity, distributivity, inverses and trichotomy on rationals with hundreds of digits; the Euclidean identity on large integers |
| unit tests | canonical form, coercion rules, unknowns, limits, op names round-trip |
