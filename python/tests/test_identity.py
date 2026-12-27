"""A changed model has its own id and a session says what produced it (engine requirements 18 and 21), on a small
native model the test writes (test_native_write.written): no published checkpoint is needed."""
import hashlib
import json
import shutil
import tempfile

import numpy as np
import qlm
from test_native_write import written

tmp = tempfile.mkdtemp(prefix="qlm-identity-")
try:
    m = qlm.load(written(tmp))
    e = m.engine
    assert e.derivation is None and e.id == m.id

    def check_id(x):
        d = x.derivation
        assert d["parent"] == e.id and x.id != e.id
        assert x.id == hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return x

    V = np.asarray(e.value_table())
    v2 = V.copy()
    v2[3, 0] += 1e-12
    top, window = e.reads()
    assert top > 1  # so that top=1 below is a change
    a = check_id(e.with_values(v2))
    b = check_id(e.with_reads(top=1))
    rel = e.relevance()
    c = check_id(e.with_relevance(np.asarray(rel[0]), [x + 1 for x in rel[1]]))
    assert len({a.id, b.id, c.id}) == 3 and set(a.derivation["change"]) == {"values"}
    assert a.id == e.with_values(v2).id  # the same change
    assert a.with_reads(top=1).id == b.with_values(v2).id  # in any order
    assert e.with_values(V.copy()).id == e.id == a.with_values(V.copy()).id  # no change; a change undone
    assert e.with_reads(top=top).id == e.id and b.with_reads(top=top).id == e.id

    s = a.story_session(8, admission={"story_read": {"observed": "all"}})
    assert s.record() == {"model_id": a.id, "derivation": a.derivation, "engine_revision": qlm.ENGINE_REVISION,
                          "admission": {"story_read": {"observed": "all"}, "memory": None}, "routes": "model"}
    assert e.story_session(8).record() == {"model_id": e.id, "derivation": None,
                                           "engine_revision": qlm.ENGINE_REVISION, "admission": "off",
                                           "routes": "model"}
finally:
    shutil.rmtree(tmp, ignore_errors=True)
# reached only after every assertion above held: the suite's verdict (scripts/qualify/run.py)
print("PASS 0 failures")
