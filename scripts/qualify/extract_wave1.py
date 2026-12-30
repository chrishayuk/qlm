"""Rebuild benchmark data from pinned local sources. No training or model access."""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HISTORY = json.loads((ROOT / "crates/qlm-api/src/history.json").read_text())
ITEMS = {item["id"]: item for item in HISTORY["entries"]}


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected digest for {path}")
    return raw.decode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dec21", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, record):
        text = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2)
        (args.output / name).write_text(text + "\n", encoding="utf-8")

    spec = "experiments/LT-BENCH/SPEC.md"
    scorer = "experiments/LT-BENCH/scorer-v0.2/lt_scorer_v02.py"
    hashes = HISTORY["sources"]["archive"]
    rows = re.findall(r"^- (LT-\d{3}) (.*?) → (.*)$", read(args.archive / spec, hashes[spec]), re.M)
    if [r[0] for r in rows] != [f"LT-{i:03}" for i in range(1, 95)]:
        raise ValueError("LT population changed")
    src = read(args.archive / scorer, hashes[scorer])
    stop = set(src.split('STOP = set("""')[1].split('"""')[0].split()) - {"yes", "no"}
    cases = []
    for label, prompt, answer in rows[:82]:
        answer = answer.strip()
        words = re.findall("[a-z]+|[0-9]+", answer.lower())
        key = next((w for w in words if w not in stop), words[0])
        if answer.lower().startswith("unknown"):
            key = "unknown"
        variants = []
        for part in answer.split("/"):
            w = re.findall("[a-z]+|[0-9]+", part.lower())
            if len(w) >= 3 and w[1] == "or":
                variants.extend([[w[0], *w[3:]], w[2:]])
            elif w:
                variants.append(w)
        cases.append(dict(id=label, prompt=prompt.strip(), expected=answer, key=key, phrases=variants))
    save("lt.json", dict(id="foundation.lt.v1", title="Lily & Tom • 82 ordinary prompts",
         metric="First content key in eight words and phrase prefix", reference="lt94",
         source_sha256=hashes[spec], scorer_sha256=hashes[scorer],
         phrase_source_sha256=HISTORY["sources"]["bench.py"], rule="content", steps=24,
         excluded={"judged": 2, "intervention": 10, "candidate_choice": "requires END"},
         stop=sorted(stop), numbers=("zero one two three four five six seven eight nine ten "
             "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty").split(),
         cases=cases))

    pin = ITEMS["cap.canonical"]["population_sha256"]
    raw = read(args.archive / "experiments/delivery-2026-12-12/cap/v2/dv3c-ro100k-engine.json", pin)
    cases = [dict(prompt=r["text"], expected=r["answer"]) for r in json.loads(raw)
             if r.get("pop") == "canonical" and "text" in r and "answer" in r]
    for i, item in enumerate(cases, 1):
        item["id"] = f"C{i:03}"
    save("cap.json", dict(id="foundation.cap.v1", title="QLM-CAP • canonical",
         reference="cap.canonical", metric="First generated ID and strict gold rank, absent gold unscored",
         rule="known", steps=1, source_sha256=pin, cases=cases))

    pin = ITEMS["dec21.arithmetic"]["definition"]["sha256"]
    rows = read(args.dec21 / "data/items/arithmetic.jsonl", pin)
    cases = []
    for row in map(json.loads, rows.splitlines()):
        if row["kind"] != "ll" or not re.fullmatch(r" -?\d+", row["cont"]):
            raise ValueError("requires one exact decimal continuation")
        cases.append(dict(id=f'{row["sub"]}-{row["id"]}', prompt=row["ctx"],
                          expected=row["cont"][1:], group=row["sub"]))
    save("arithmetic.json", dict(id="foundation.arithmetic.v1", title="Arithmetic • December 21 prompts",
         reference="dec21.arithmetic", metric="Exact greedy answer, missing gold counts wrong",
         rule="exact", steps=1, source_sha256=pin, cases=cases))


if __name__ == "__main__":
    main()
