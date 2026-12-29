"""Capabilities from Python: execution, the content-addressed library and the contract of an offered capability.

    python -m pytest python/tests/test_capability.py
"""
import json

import pytest

from qlm.capabilities import Capability, Library, call_operation, capability_id

STEPS = {"base": 6, "per_unit": 4, "max": 1000}
# L(x, y) = x + y + 1 (qlm-synth's contract fixture)
PLUS1 = json.dumps({"frame": {"data": 3, "constants": [0, 1]},
                    "nodes": [["ADD", 0, 1, 2, 3, 3, [1, 1, 1]], ["ADD", 0, 0, 4, 3, 3, [2, 2, 2]]],
                    "interface": {"inputs": [1, 2], "output": 0, "steps": STEPS}})
# L(x) = x + x
DOUBLE = json.dumps({"frame": {"data": 2, "constants": [0, 1]}, "nodes": [["ADD", 0, 1, 1, 2, 2, [1, 1, 1]]],
                     "interface": {"inputs": [1], "output": 0, "steps": STEPS}})

ALU = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16)


def test_call_operation_and_its_errors():
    with pytest.raises(TypeError):
        call_operation(PLUS1, [3, 4], 1000)  # the bounds are required
    assert call_operation(PLUS1, [3, 4], 1000, **ALU)[0] == [8]
    with pytest.raises(ValueError):
        call_operation(PLUS1, [3], 1000, **ALU)  # wrong arity
    with pytest.raises(ValueError):
        call_operation(PLUS1, [3, 4], 1, **ALU)  # work spent
    with pytest.raises(ValueError):
        call_operation("{}", [1], 10, **ALU)


def test_library_is_content_addressed():
    lib = Library()
    i = lib.add(PLUS1)
    assert i == capability_id(PLUS1) and len(i) == 64
    assert lib.add(PLUS1) == i and len(lib) == 1  # the same program is stored once
    j = lib.add(DOUBLE)
    assert len(lib) == 2 and sorted(lib.ids()) == sorted([i, j]) and i in lib and "0" * 64 not in lib
    assert lib.call(i, [3, 4], 1000, **ALU)[0] == [8] and lib.call(j, [21], 1000, **ALU)[0] == [42]
    with pytest.raises(ValueError):
        lib.call("0" * 64, [1, 2], 1000, **ALU)
    with pytest.raises(ValueError):
        lib.call("not-an-id", [1, 2], 1000, **ALU)


def test_capability_contract():
    c = Capability(PLUS1, name="plus1", domain="any", work=100, store_bits=1 << 16)
    assert c.id == capability_id(PLUS1) and c.name == "plus1"
    with pytest.raises(ValueError, match="domain"):
        Capability(PLUS1, name="p", domain="reals", work=100, store_bits=1 << 16)
    with pytest.raises(ValueError, match="binary"):
        Capability(DOUBLE, name="double", domain="any", work=100, store_bits=1 << 16)
