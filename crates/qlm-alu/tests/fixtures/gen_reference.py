"""Generates python_reference.txt: ALU cases computed with Python's fractions module, an
implementation independent of num-bigint/num-rational. Deterministic (fixed seed).

    python3 -I tests/fixtures/gen_reference.py > tests/fixtures/python_reference.txt

Line format:  OP a [b] => result
  values: integers ("-12"), rationals in lowest terms ("-7/3"), "true", "false"
  errors: "!DivisionByZero", "!NotInteger"
Quot/Mod are Euclidean, derived from the definition: r = a mod |b| in [0, |b|), q = (a - r) / b.
"""
import random
from fractions import Fraction

rng = random.Random(20261202)


def fmt(x):
    if isinstance(x, bool):
        return "true" if x else "false"
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def num(scale):
    n = rng.randint(-scale, scale)
    if rng.random() < 0.5:
        return Fraction(n)
    d = rng.randint(1, scale)
    return Fraction(n, d) * rng.choice([1, -1])


def edge():
    return rng.choice([Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-10**40), Fraction(10**40 + 1, 3)])


out = []
for scale in (10, 10**6, 10**20, 10**40):
    for _ in range(150):
        a = edge() if rng.random() < 0.1 else num(scale)
        b = edge() if rng.random() < 0.1 else num(scale)
        out.append(f"ADD {fmt(a)} {fmt(b)} => {fmt(a + b)}")
        out.append(f"SUB {fmt(a)} {fmt(b)} => {fmt(a - b)}")
        out.append(f"MUL {fmt(a)} {fmt(b)} => {fmt(a * b)}")
        out.append(f"DIV {fmt(a)} {fmt(b)} => " + ("!DivisionByZero" if b == 0 else fmt(a / b)))
        out.append(f"NEG {fmt(a)} => {fmt(-a)}")
        out.append(f"LT {fmt(a)} {fmt(b)} => {fmt(a < b)}")
        out.append(f"GT {fmt(a)} {fmt(b)} => {fmt(a > b)}")
        out.append(f"EQ {fmt(a)} {fmt(b)} => {fmt(a == b)}")
        for op in ("QUOT", "MOD"):
            if a.denominator != 1 or b.denominator != 1:
                res = "!NotInteger"
            elif b == 0:
                res = "!DivisionByZero"
            else:
                ai, bi = a.numerator, b.numerator
                r = ai % abs(bi)
                q = (ai - r) // bi
                assert ai == bi * q + r and 0 <= r < abs(bi)
                res = fmt(q if op == "QUOT" else r)
            out.append(f"{op} {fmt(a)} {fmt(b)} => {res}")
print("\n".join(out))
