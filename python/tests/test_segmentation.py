"""The segmentation section from Python (qlm_block::sections::segmentation through qlm.write_sections, qlm.tokenize and
qlm.TextLayer): a checkpoint's text layer cuts text by its segmentation (checkpoint data); without the section it is
``text/1`` (ts_prep).

The section's writer computes the digit blocks, the combining marks and the joiners from its own Unicode tables (this
Python's unicodedata) and records that version. The engine checks the version only when a class consults its own
tables (letters = alphabetic); when this Python's Unicode version is not the engine's, the tests that need a Unicode
section are skipped with the reason.

    QLM_HOME=... python python/tests/test_segmentation.py
"""
import os, shutil, sys, tempfile, unicodedata

import qlm

WRITER = "python/tests/test_segmentation.py"
SECTION = "segmentation"
ZWNJ, ZWJ = 0x200C, 0x200D
ARABIC_12 = chr(0x661) + chr(0x662)
DECOMPOSED_CAFE = "cafe" + chr(0x301)
HINDI_NAMASTE = "".join(map(chr, [0x928, 0x92E, 0x938, 0x94D, 0x924, 0x947]))  # with a virama and a vowel sign
FAILURES, SKIPPED = [], []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILURES.append(what)


def digit_zeros(limit=0x10000):
    """The zero of every Nd block below `limit`, from this Python's Unicode tables."""
    return [c for c in range(limit) if unicodedata.category(chr(c)) == "Nd" and unicodedata.digit(chr(c)) == 0]


def mark_ranges(limit=0x10000):
    """Every combining mark (category M*) below `limit`, as inclusive [lo, hi] ranges."""
    out = []
    for c in range(limit):
        if unicodedata.category(chr(c)).startswith("M"):
            if out and out[-1][1] == c - 1:
                out[-1][1] = c
            else:
                out.append([c, c])
    return out


def text_2(unicode=None):
    return {"version": 1, "name": "text/2", "fold_case": True, "letters": "alphabetic",
            "digit_zeros": digit_zeros(), "marks": mark_ranges(), "joiners": [ZWNJ, ZWJ],
            "unicode": unicode or unicodedata.unidata_version}


def text_1():
    return {"version": 1, "name": "text/1", "fold_case": True, "letters": "ascii_lower", "digit_zeros": [48],
            "marks": [], "joiners": []}


def write(base, out, seg):
    prov = {SECTION: {"writer": WRITER, "sources": []}}
    return qlm.write_sections(base, out, "test", provenance=prov, segmentation=seg, replace=True, label="text/2")


def same_unicode():
    """Whether this Python's Unicode version is the engine's (the engine refuses text/2 under another)."""
    try:
        qlm.tokenize("a", segmentation=text_2())
        return True
    except ValueError as e:
        check(f"segmented under Unicode {unicodedata.unidata_version}" in str(e),
              "another Unicode version is refused, naming the writer's version")
        return False


def unicode_tests(bc, tmp):
    write(bc.path, os.path.join(tmp, "t2"), text_2())
    m = qlm.load(os.path.join(tmp, "t2"))
    seg = m.text.segmentation
    check(seg["name"] == "text/2" and seg["letters"] == "alphabetic", "the section is read back")
    check(seg["digit_zeros"] == digit_zeros() and seg["marks"] == mark_ranges(), "digit blocks and marks are data")
    check(m.words("Café") == ["café"], "é stays in its word")
    check(m.words("ЖУК Straße") == ["жук", "straße"], "ж and ß are letters; capitals fold")
    check(m.words(DECOMPOSED_CAFE) == [DECOMPOSED_CAFE], "a combining acute continues its word")
    check(m.words(HINDI_NAMASTE) == [HINDI_NAMASTE], "a Hindi word with a virama is one word")
    check(m.words("İstanbul") == ["i" + chr(0x307) + "stanbul"], "İstanbul folds to i + U+0307 and stays one word")
    check(m.words(ARABIC_12 + " and 12") == [ARABIC_12, "and", "12"], "Arabic-Indic digits are a run")
    ascii = "Lily's dog ran 22 miles! \"Wow,\" she said (3.5 times)."
    check(m.words(ascii) == bc.words(ascii), "ASCII is cut as text/1 cuts it")
    check(m.id != bc.id, "a new checkpoint id (a data change)")
    check(qlm.tokenize(HINDI_NAMASTE, segmentation=text_2()) == [HINDI_NAMASTE], "qlm.tokenize takes the section")
    layer = qlm.TextLayer(["café", "the"], segmentation=text_2())
    check(layer.tokens("Café the") == ["café", "the"], "TextLayer takes the section")
    try:
        write(bc.path, os.path.join(tmp, "bad"), dict(text_2(), letters="klingon"))
        check(False, "unknown letters are refused")
    except ValueError as e:
        check("unknown letters" in str(e), "unknown letters are refused")
    try:
        write(bc.path, os.path.join(tmp, "marks"), dict(text_2(), marks=[[0x301, 0x300]]))
        check(False, "a reversed mark range is refused")
    except ValueError as e:
        check("not ascending and disjoint" in str(e), "a reversed mark range is refused")


def main():
    bc = qlm.load("bc")
    check(bc.text.segmentation["name"] == "text/1", "bc (no section) is segmented as text/1")
    check(bc.words("Café") == ["caf", "é"], "text/1 cuts a non-ASCII letter out of its word")
    check(qlm.tokenize("Café") == qlm.tokenize("Café", segmentation=text_1()) == ["caf", "é"],
          "qlm.tokenize without a section is text/1")
    try:
        qlm.tokenize("a", segmentation=dict(text_1(), name="text/2", unicode="1.0.0", letters="alphabetic"))
        check(False, "a section under Unicode 1.0.0 is refused")
    except ValueError as e:
        check("segmented under Unicode 1.0.0" in str(e), "a section under Unicode 1.0.0 is refused")
    check(qlm.tokenize("x", segmentation=dict(text_1(), name="t1", unicode="1.0.0")) == ["x"],
          "a segmentation consulting no Unicode table loads under any recorded version")
    tmp = tempfile.mkdtemp()
    try:
        if same_unicode():
            unicode_tests(bc, tmp)
        else:
            reason = f"this Python's Unicode {unicodedata.unidata_version} is not the engine's"
            SKIPPED.append(reason)
            print(f"skip the text/2 tests: {reason}")
    finally:
        shutil.rmtree(tmp)
    print("PASS" if not FAILURES else f"FAIL {len(FAILURES)}", *(f"(skipped: {s})" for s in SKIPPED))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
