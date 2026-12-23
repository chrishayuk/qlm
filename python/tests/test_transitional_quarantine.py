"""The test-only QuantityState (qlm.transitional.TEST_ONLY, T1.2c-b) is quarantined: nothing in the qlm package
(outside qlm.transitional), the CLI, or the Python tree uses it except the two named research-parity harnesses."""
import pathlib
import re

import qlm.transitional as t

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAME = "QuantityState"
HARNESSES = {"test_compute.py", "test_graph_state.py", pathlib.Path(__file__).name}


def users(paths, allowed=()):
    return sorted(str(p.relative_to(ROOT)) for p in paths if p.name not in allowed and NAME in p.read_text())


def test_it_is_test_only_with_a_removal_condition():
    assert NAME in t.TEST_ONLY and "T2" in t.TEST_ONLY[NAME]
    assert t.QuantityState is not None  # still served for the harnesses


def test_it_is_served_only_from_qlm_transitional():
    import warnings

    import qlm
    assert NAME not in t.__all__  # so neither qlm.QuantityState nor a star import serves it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            getattr(qlm, NAME)
        except AttributeError:
            pass
        else:
            raise AssertionError("qlm.QuantityState is served at top level")
    ns = {}
    exec("from qlm.transitional import *", ns)
    assert NAME not in ns


def test_the_package_does_not_use_it():
    pkg = ROOT / "crates/qlm-python/python/qlm"
    assert users(pkg.rglob("*.py"), allowed=("transitional.py",)) == []


def test_the_cli_does_not_use_it():
    cli = ROOT / "crates/qlm-cli/src"
    files = list(cli.rglob("*.rs"))
    assert files and users(files) == []


def test_the_harnesses_take_it_from_qlm_transitional():
    # through the top level it raises (above), so a harness that reached it there would fail on its first frame
    for h in ("test_compute.py", "test_graph_state.py"):
        src = (ROOT / "python/tests" / h).read_text()
        assert re.search(r"^from qlm\.transitional import [^\n]*\bQuantityState\b", src, re.M), h
        assert f"qlm.{NAME}(" not in src, h


def test_the_top_level_names_the_test_only_route():
    import pytest

    import qlm
    with pytest.raises(AttributeError, match="from qlm.transitional import QuantityState"):
        getattr(qlm, NAME)


def test_only_the_named_harnesses_use_it():
    py = [p for p in (ROOT / "python").rglob("*.py") if ".venv" not in p.parts]
    assert py and users(py, allowed=HARNESSES) == []


def test_retired_sessions_give_the_migration_at_both_import_paths():
    import pytest
    import qlm

    for name in ("SlotSession", "SpellSession", "ValueReadSession"):
        for module in (qlm, t):
            with pytest.raises(AttributeError, match="retired") as exc:
                getattr(module, name)
            assert t.RETIRED[name] in str(exc.value)
            assert name not in module.__all__
