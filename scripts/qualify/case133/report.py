"""Reduce frozen, signed-off scientific outputs only. No model or scoring implementation."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
if not __debug__:
    sys.exit("fixture checks require Python assertions")
meta = json.loads((root/"identity.json").read_bytes())
sha = lambda b: hashlib.sha256(b).hexdigest()
for name, digest in meta["files"].items():
    assert sha((root/name).read_bytes()) == digest, name


def read(tag):
    return json.loads((root/f"10000-{tag}.json").read_bytes())


def rows(tag, digest):
    body = gzip.decompress((root/f"10000-{tag}.json.gz").read_bytes())
    assert sha(body) == digest
    return json.loads(body)["answer"]


def aggregate(values):
    gains = sorted((d for d in values if d > 0), reverse=True)
    losses = sorted((-d for d in values if d < 0), reverse=True)
    def share(side):
        return math.fsum(side[:math.ceil(len(values)*.01)])/math.fsum(side) if side else None
    return dict(n=len(values), improved=len(gains), degraded=len(losses),
                unchanged=len(values)-len(gains)-len(losses), gained=math.fsum(gains),
                lost=math.fsum(losses), net=math.fsum(values),
                top_one_percent_gain_share=share(gains), top_one_percent_loss_share=share(losses))


held = read("held")
toggle = read("toggle-intervene")
fit = read("fit")
assert fit["pin"] == held["pin"] == meta["model"] == toggle["parent"]
assert meta["original_response_sha256"] == toggle["digest"] == toggle["on1"][1]
assert meta["restored"] == toggle["on1"] and meta["withdrawn"] == toggle["on0"]
a = rows("held", held["digest"])
b = rows("toggle-on0", toggle["on0"][1])
c = rows("toggle-on1", toggle["on1"][1])
assert len(a) == len({tuple(x[0]) for x in a}) == 16261
assert len({x[0][0] for x in a}) == 100
if len(sys.argv)>1:
    raw = Path(sys.argv[1]).read_bytes()
    assert sha(raw) == meta["population_sha256"]
    story = raw.split(b"\0")[33]
    prefix = story[:meta["context_bytes"]]
    assert sha(story) == meta["story_sha256"] and sha(prefix) == meta["context_sha256"]
    assert prefix.decode().endswith(meta["prompt_tail"])
    assert story.split(b"\n")[2].split()[33].decode() == meta["gold"]
if len(sys.argv)>2:
    assert sha(Path(sys.argv[2]).read_bytes()) == meta["checkpoint_sha256"]

families = {
    "pair_vs_direct": ("intermediate", 0, 7, 11),
    "independent_vs_direct": ("diagnostic", 1, 7, 12),
    "extension_vs_pair": ("intermediate", 2, 11, 13),
    "enabled_vs_withdrawn": ("measured joint closure", 0, None, 13),
}
stats = {key: defaultdict(list) for key in families}
for (key, support, p, final), off, restored in zip(a,b,c,strict=True):
    assert key == off[0] == restored[0]
    assert p[7] == off[2][0] and p[13] == restored[2][0] == final[0]
    assert final == restored[3] and final[1] == restored[3][1]
    if key == meta["key"]:
        assert support == meta["support_by_rule_historical_local"]
        assert p == meta["gold_bits_all_arms"] and final == meta["full_bits_top1_top5_top10"]
        for arm, j in [("allocation",7),("pair",11),("independent_diagnostic",12),("full",13)]:
            assert 2**-p[j] == meta["probability_from_gold_bits"][arm]
    for name, (_, rule, before, after) in families.items():
        n = sum(support[rule*2:rule*2+2])
        bucket = next(k for k,m in [("0",0),("1",1),("2-4",4),("5-19",19),("20-99",99),("100+",math.inf)] if n<=m)
        old = p[before] if before is not None else off[2][0]
        delta = old - p[after]
        group = stats[name]
        for part in ["all","support_"+bucket,"known" if key[3] else "unknown"]:
            group[part].append(delta)
        # Strict majority proves the gold ID won. Credit 0 can conceal different winners.
        if delta and old < 1 and (p[after] < 1 or (after == 13 and final[1] == 1)):
            group["same_winner_lower_bound"].append(delta)
        if before is None and delta and off[3][1] == final[1]:
            group["same_top1_credit_changed_loss"].append(delta)
            if off[3][1] == 1:
                group["same_correct_winner"].append(delta)

report = {"schema":"qlm.case133.v1","pin":meta["model"],"population":meta["population_sha256"],
          "costs":{"diagnostics":held,"joint_intervention":toggle,"fit":{k:v for k,v in fit.items() if k!="fit"}},
          "families":{}}
for name, (kind,i,_,_) in families.items():
    group = stats[name]
    assert len(group["all"])==len(group["known"])+len(group["unknown"])==16261
    assert sum(len(v) for k,v in group.items() if k.startswith("support_"))==16261
    rule = fit["fit"]["answer"]["rules"][i]
    assert meta["rule_evidence"][i] == {k:v for k,v in rule.items() if k!="offers"}
    report["families"][name] = {
        "kind":kind, "qualification_bits":rule["check"] if kind!="measured joint closure" else None,
        "fit_scans":rule["scans"] if kind!="measured joint closure" else None,
        "groups":{k:aggregate(v) for k,v in sorted(group.items())}
    }
print(json.dumps(report,indent=2))
