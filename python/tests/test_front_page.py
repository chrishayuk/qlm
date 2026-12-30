"""The examples a reader meets first run as they are printed: the README's session, and the lines of the package's own
documentation.

    python -m pytest python/tests/test_front_page.py
"""
import doctest
import re
from pathlib import Path

import pytest

import qlm
from native_fixture import ROOT, fitted


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    place = tmp_path_factory.mktemp("front")
    fitted(place / "small")
    return place


def test_the_readmes_session_prints_what_it_says(folder, monkeypatch):
    monkeypatch.chdir(folder)
    blocks = re.findall(r"```python\n(>>> import qlm\n.*?)```", Path(ROOT, "README.md").read_text(), re.S)
    assert len(blocks) == 1
    test = doctest.DocTestParser().get_doctest(blocks[0], {}, "README.md", None, 0)
    assert doctest.DocTestRunner().run(test).failed == 0


def test_the_packages_own_example_runs(folder, monkeypatch):
    monkeypatch.chdir(folder / "small")
    lines = [line[4:] for line in qlm.__doc__.splitlines() if line.startswith("    ")]
    assert lines[0] == "import qlm"
    names = {}
    exec("\n".join(lines), names)
    ranked = names["model"].predict("the dog ran to the", top=3)
    word, p = re.search(r"\[\('(\w+)', ([\d.]+)\)", qlm.__doc__).groups()
    assert (ranked[0][0], f"{ranked[0][1]:.4f}") == (word, p)
