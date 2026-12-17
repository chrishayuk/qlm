"""The test-only QuantityState (qlm.transitional.TEST_ONLY, T1.2c-b) is quarantined: nothing in the qlm package
(outside qlm.transitional), the CLI, or the Python tree uses it except the two named research-parity harnesses."""
import pathlib

import qlm.transitional as t

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAME = "QuantityState"
HARNESSES = {"test_compute.py", "test_graph_state.py", pathlib.Path(__file__).name}


def users(paths, allowed=()):
    return sorted(str(p.relative_to(ROOT)) for p in paths if p.name not in allowed and NAME in p.read_text())


def test_it_is_test_only_with_a_removal_condition():
    assert NAME in t.TEST_ONLY and "T2" in t.TEST_ONLY[NAME]
    assert t.QuantityState is not None  # still served for the harnesses


def test_the_package_does_not_use_it():
    pkg = ROOT / "crates/qlm-python/python/qlm"
    assert users(pkg.rglob("*.py"), allowed=("transitional.py",)) == []


def test_the_cli_does_not_use_it():
    cli = ROOT / "crates/qlm-cli/src"
    files = list(cli.rglob("*.rs"))
    assert files and users(files) == []


def test_only_the_named_harnesses_use_it():
    py = [p for p in (ROOT / "python").rglob("*.py") if ".venv" not in p.parts]
    assert py and users(py, allowed=HARNESSES) == []
