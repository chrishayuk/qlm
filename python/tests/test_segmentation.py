"""The segmentation section from Python (qlm_block::sections::segmentation through qlm.block.write_sections, qlm.tokenize
and qlm.block.TextLayer): a checkpoint's text layer cuts text by its segmentation (checkpoint data); without the section it is
``text/1`` (ts_prep).

The section's writer declares the letters, the case fold, the digit blocks, the combining marks and the joiners from its
own Unicode tables (this Python's unicodedata, whatever its version); the engine consults no Unicode table for them, so
the version recorded is provenance and nothing here is skipped.

    QLM_HOME=... python python/tests/test_segmentation.py
"""
import os, shutil, sys, tempfile, unicodedata

import qlm

WRITER = "python/tests/test_segmentation.py"
SECTION = "segmentation"
CODE_SPACE = 0x110000
ZWNJ, ZWJ = 0x200C, 0x200D
ARABIC_12 = chr(0x661) + chr(0x662)
DECOMPOSED_CAFE = "cafe" + chr(0x301)
HINDI_NAMASTE = "".join(map(chr, [0x928, 0x92E, 0x938, 0x94D, 0x924, 0x947]))  # with a virama and a vowel sign
FAILURES = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILURES.append(what)


def ranges(member):
    """The code points for which `member` holds, as inclusive [lo, hi] ranges."""
    out = []
    for c in range(CODE_SPACE):
        if 0xD800 <= c <= 0xDFFF or not member(chr(c)):
            continue
        if out and out[-1][1] == c - 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def digit_zeros():
    """The zero of every Nd block, from this Python's Unicode tables."""
    return [c for c in range(CODE_SPACE)
            if not 0xD800 <= c <= 0xDFFF and unicodedata.category(chr(c)) == "Nd" and unicodedata.digit(chr(c)) == 0]


def fold_map():
    """Every character whose lowercase differs, with its lowercase (one to three characters)."""
    out = []
    for c in range(CODE_SPACE):
        if 0xD800 <= c <= 0xDFFF:
            continue
        low = chr(c).lower()
        if low != chr(c):
            out.append([c, [ord(x) for x in low]])
    return out


TEXT_2 = None


def text_2():
    global TEXT_2
    if TEXT_2 is None:
        TEXT_2 = {"version": 1, "name": "text/2", "fold": "declared", "fold_map": fold_map(),
                  "letters": "declared", "letter_ranges": ranges(str.isalpha), "digit_zeros": digit_zeros(),
                  "marks": ranges(lambda ch: unicodedata.category(ch).startswith("M")), "joiners": [ZWNJ, ZWJ],
                  "unicode": unicodedata.unidata_version}
    return dict(TEXT_2)


def text_1():
    return {"version": 1, "name": "text/1", "fold": "std_lower", "letters": "ascii_lower", "digit_zeros": [48],
            "marks": [], "joiners": []}


def write(base, out, seg):
    prov = {SECTION: {"writer": WRITER, "sources": []}}
    return qlm.block.write_sections(base, out, "test", provenance=prov, segmentation=seg, replace=True, label="text/2")


def refused(f, words, what):
    try:
        f()
        check(False, what)
    except ValueError as e:
        check(words in str(e), f"{what} ({str(e)[:70]})")


def main():
    bc = qlm.load("bc")
    check(bc.text.segmentation["name"] == "text/1", "bc (no section) is segmented as text/1")
    check(bc.words("Café") == ["caf", "é"], "text/1 cuts a non-ASCII letter out of its word")
    check(qlm.tokenize("Café") == qlm.tokenize("Café", segmentation=text_1()) == ["caf", "é"],
          "qlm.tokenize without a section is text/1")
    tmp = tempfile.mkdtemp()
    try:
        write(bc.path, os.path.join(tmp, "t2"), text_2())
        m = qlm.load(os.path.join(tmp, "t2"))
        seg = m.text.segmentation
        check(seg["name"] == "text/2" and seg["unicode"] == unicodedata.unidata_version,
              f"the section is read back, recording the writer's Unicode {unicodedata.unidata_version}")
        check(seg["digit_zeros"] == digit_zeros() and seg["letter_ranges"] == text_2()["letter_ranges"],
              "letters and digit blocks are the writer's data")
        check(m.words("Café") == ["café"], "é stays in its word")
        check(m.words("ЖУК Straße") == ["жук", "straße"], "ж and ß are letters; capitals fold by the declared map")
        check(m.words(DECOMPOSED_CAFE) == [DECOMPOSED_CAFE], "a combining acute continues its word")
        check(m.words(HINDI_NAMASTE) == [HINDI_NAMASTE], "a Hindi word with a virama is one word")
        check(m.words("İstanbul") == ["i" + chr(0x307) + "stanbul"], "İstanbul folds to i + U+0307 and stays one word")
        check(m.words(ARABIC_12 + " and 12") == [ARABIC_12, "and", "12"], "Arabic-Indic digits are a run")
        ascii = "Lily's dog ran 22 miles! \"Wow,\" she said (3.5 times)."
        check(m.words(ascii) == bc.words(ascii), "ASCII is cut as text/1 cuts it")
        check(m.id != bc.id, "a new checkpoint id (a data change)")
        check(qlm.tokenize(HINDI_NAMASTE, segmentation=text_2()) == [HINDI_NAMASTE], "qlm.tokenize takes the section")
        layer = qlm.block.TextLayer(["café", "the"], segmentation=text_2())
        check(layer.tokens("Café the") == ["café", "the"], "TextLayer takes the section")
        check(qlm.tokenize("Café", segmentation=dict(text_2(), unicode="1.0.0")) == ["café"],
              "another recorded Unicode version loads: provenance only")
        refused(lambda: qlm.tokenize("a", segmentation=dict(text_2(), letters="klingon")), "unknown letters",
                "unknown letters are refused")
        refused(lambda: qlm.tokenize("a", segmentation=dict(text_2(), marks=[[0x301, 0x300]])),
                "mark ranges at U+0301", "a reversed mark range is refused")
        refused(lambda: qlm.tokenize("a", segmentation=dict(text_2(), fold_map=[[65, [97, 97, 97, 97]]])),
                "has 4 characters", "a fold target longer than the limit is refused")
        refused(lambda: qlm.tokenize("a", segmentation=dict(text_1(), name="text/2", letters="declared")),
                "needs letter_ranges", "declared letters without their ranges are refused")
    finally:
        shutil.rmtree(tmp)
    print("PASS" if not FAILURES else f"FAIL {len(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
