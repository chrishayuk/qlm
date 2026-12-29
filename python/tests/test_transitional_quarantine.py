"""The test-only QuantityState (T1.2c-b) is quarantined: nothing in the qlm package
(outside qlm.transitional), the CLI, or the Python tree uses it except the named research-parity harness."""
import pathlib
import re

import qlm.transitional as t

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAME = "QuantityState"
HARNESSES = {"test_compute.py", pathlib.Path(__file__).name}


def users(paths, allowed=()):
    return sorted(str(p.relative_to(ROOT)) for p in paths if p.name not in allowed and NAME in p.read_text())


def test_it_is_served_only_from_transitional_with_a_removal_condition():
    import qlm
    assert NAME in t.__all__ and not hasattr(qlm, NAME)
    assert re.search(rf"\*\*Test-only\*\*.*{NAME}.*Removal condition: T2", t.__doc__, re.S)


def test_the_package_does_not_use_it():
    pkg = ROOT / "crates/qlm-python/python/qlm"
    assert users(pkg.rglob("*.py"), allowed=("transitional.py",)) == []


def test_the_cli_does_not_use_it():
    cli = ROOT / "crates/qlm-cli/src"
    files = list(cli.rglob("*.rs"))
    assert files and users(files) == []


def test_the_harnesses_take_it_from_qlm_transitional():
    src = (ROOT / "python/tests/test_compute.py").read_text()
    assert re.search(r"^from qlm\.transitional import [^\n]*\bQuantityState\b", src, re.M)
    assert f"qlm.{NAME}(" not in src


def test_only_the_named_harnesses_use_it():
    py = [p for p in (ROOT / "python").rglob("*.py") if ".venv" not in p.parts]
    assert py and users(py, allowed=HARNESSES) == []
