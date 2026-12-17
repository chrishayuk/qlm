"""Exercise verified graph admission on a disposable child of a composed checkpoint."""
import json
import os
from pathlib import Path

import pytest

import qlm
from qlm.block import write_sections
from qlm import capabilities as C
from test_composed_load import ADD


@pytest.mark.skipif("QLM_DEL4_CK" not in os.environ, reason="requires a composed checkpoint")
def test_numeric_admission(tmp_path):
    base = Path(os.environ["QLM_DEL4_CK"])
    parent = json.loads((base / "manifest.json").read_text())
    config = parent["config"]
    lib = C.Library()
    source = dict(request="01" * 32, search="term", steps=5, max_steps=10, claim="non-negative pairs")
    result = C.promote_program(json.dumps(ADD), lib, [dict(inputs=[3, 4], output=7)],
                               acquisition=source, domain="non-negative integers", work=4096,
                               store_bits=65536, result_bits=4096, work_bits=8192, max_steps=10000)
    key = result["id"]
    witness = dict(writer="test_numeric_admission", sources=[])
    read = dict(config["numeric_read"]["read"])
    cap = dict(id=key, name="ADD", domain="non_negative_integers", work=4096, store_bits=65536)
    read["capabilities"] = [cap]
    out = tmp_path / "child"
    kwargs = dict(replace=True, capabilities=lib,
                  provenance=dict(numeric_read=witness, capabilities=witness))
    with pytest.raises(ValueError, match="not in the checkpoint"):
        bad = dict(read, capabilities=[dict(cap, id="00"*32)])
        write_sections(str(base), str(out), "test", numeric_read=bad, **kwargs)
    assert not out.exists()
    write_sections(str(base), str(out), "test", numeric_read=read, **kwargs)
    child = json.loads((out / "manifest.json").read_text())
    assert child["arrays"] == parent["arrays"]
    for name, value in config.items():
        if name not in {"requires", "numeric_read"}:
            assert child["config"][name] == value, name
    assert child["config"]["numeric_read"] == dict(config["numeric_read"], read=read)
    model = qlm.load(str(out), offline=True)
    assert model.capabilities.provenance(key) == result["provenance"]
    ids = list(model.session().push_text("Question: Tom has 3 cats and 4 dogs. How many pets?\\nAnswer: 7"))
    rows = model.session()._s.invoke_rows(ids, 2, True, "all", evidence=(len(ids), 10000))
    assert any(op["id"] == key for row in rows if isinstance(row["value"]["terms"], list)
               for item in row["value"]["terms"] for op in item["ops"])
    # Inherit the identical library when replacing only the read.
    again = tmp_path / "again"
    write_sections(str(out), str(again), "test", numeric_read=read, replace=True,
                       provenance=dict(numeric_read=witness))
    assert qlm.load(str(again), offline=True).capabilities.provenance(key) == result["provenance"]
