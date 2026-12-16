"""The segmentation section from Python (qlm_block::sections::segmentation through qlm.write_sections): a checkpoint's
text layer cuts text by its segmentation (checkpoint data); without the section it is ``text/1`` (ts_prep).

The section's writer computes the digit blocks from its own Unicode tables (Python's unicodedata) and records that
version; the engine refuses a section written under a Unicode version that is not its own.

    QLM_HOME=... python python/tests/test_segmentation.py
"""
import os, shutil, sys, tempfile, unicodedata

import qlm

WRITER = "python/tests/test_segmentation.py"
SECTION = "segmentation"
ARABIC_12 = "\N{ARABIC-INDIC DIGIT ONE}\N{ARABIC-INDIC DIGIT TWO}"
FAILURES = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILURES.append(what)


def digit_zeros(limit=0x10000):
    """The zero of every Nd block below `limit`, from this Python's Unicode tables."""
    return [c for c in range(limit) if unicodedata.category(chr(c)) == "Nd" and unicodedata.digit(chr(c)) == 0]


def text_2(unicode=None):
    return {"version": 1, "name": "text/2", "fold_case": True, "letters": "alphabetic",
            "digit_zeros": digit_zeros(), "unicode": unicode or unicodedata.unidata_version}


def write(base, out, seg):
    prov = {SECTION: {"writer": WRITER, "sources": []}}
    return qlm.write_sections(base, out, "test", provenance=prov, segmentation=seg, replace=True, label="text/2")


def main():
    bc = qlm.load("bc")
    check(bc.text.segmentation["name"] == "text/1", "bc (no section) is segmented as text/1")
    check(bc.words("Café") == ["caf", "é"], "text/1 cuts a non-ASCII letter out of its word")
    tmp = tempfile.mkdtemp()
    try:
        try:
            write(bc.path, os.path.join(tmp, "t2"), text_2())
            engine_unicode = unicodedata.unidata_version
        except ValueError as e:
            # this Python's Unicode differs from the engine's: the refusal names it; write the engine's version (the
            # digit blocks used here are stable across versions)
            msg = str(e)
            check("segmented under Unicode" in msg, f"another Unicode version is refused ({msg[:80]})")
            engine_unicode = msg.rsplit("Unicode ", 1)[1].split()[0].rstrip(")")
            write(bc.path, os.path.join(tmp, "t2"), text_2(engine_unicode))
        m = qlm.load(os.path.join(tmp, "t2"))
        seg = m.text.segmentation
        check(seg["name"] == "text/2" and seg["letters"] == "alphabetic", "the section is read back")
        check(seg["digit_zeros"] == digit_zeros(), "digit blocks are the writer's data")
        check(m.words("Café") == ["café"], "é stays in its word")
        check(m.words("ЖУК Straße") == ["жук", "straße"], "ж and ß are letters; capitals fold")
        check(m.words(ARABIC_12 + " and 12") == [ARABIC_12, "and", "12"], "Arabic-Indic digits are a run")
        ascii = "Lily's dog ran 22 miles! \"Wow,\" she said (3.5 times)."
        check(m.words(ascii) == bc.words(ascii), "ASCII is cut as text/1 cuts it")
        check(m.id != bc.id, "a new checkpoint id (a data change)")
        try:
            write(bc.path, os.path.join(tmp, "old"), text_2("1.0.0"))
            check(False, "a section under Unicode 1.0.0 is refused")
        except ValueError as e:
            check("segmented under Unicode 1.0.0" in str(e), "a section under Unicode 1.0.0 is refused")
        try:
            write(bc.path, os.path.join(tmp, "bad"), dict(text_2(engine_unicode), letters="klingon"))
            check(False, "unknown letters are refused")
        except ValueError as e:
            check("unknown letters" in str(e), "unknown letters are refused")
    finally:
        shutil.rmtree(tmp)
    print("PASS" if not FAILURES else f"FAIL {len(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
