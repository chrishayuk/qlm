"""Permanent regression on frozen Foundation exports. No historical model loader."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest


class Fixture(unittest.TestCase):
    def test_case133_and_entire_population(self):
        script = Path(__file__).resolve().with_name("case133")/"report.py"
        v = json.loads(subprocess.check_output([sys.executable, "-B", script], timeout=60))
        self.assertEqual(v["pin"], "5f49e28b7cc5eb76c832ba4b6d038d0b69bfdf16a0dd31aef31a9476c6d0a792")
        f = v["families"]
        for name, counts in (("pair_vs_direct", (9877,4520,1864)),
                             ("independent_vs_direct", (4733,11009,519)),
                             ("extension_vs_pair", (6475,4034,5752)),
                             ("enabled_vs_withdrawn", (9865,4532,1864))):
            g = f[name]["groups"]["all"]
            self.assertEqual(tuple(g[k] for k in ("improved","degraded","unchanged")),counts)
            self.assertEqual(g["n"],16261)
        single = f["extension_vs_pair"]["groups"]["support_1"]
        self.assertEqual((single["improved"],single["degraded"]),(518,862))
        self.assertAlmostEqual(single["net"],76.23015738669528)

    def test_foundation2_receipt(self):
        folder = Path(__file__).resolve().with_name("case133")
        original = json.loads((folder / "identity.json").read_bytes())
        receipt = json.loads((folder / "foundation2.json").read_bytes())
        self.assertEqual(receipt["engine"], "qlm-foundation/2")
        self.assertNotEqual(original["model"], receipt["parent"])
        self.assertEqual(len({receipt[k] for k in ("parent", "disabled", "restored")}), 3)
        self.assertTrue(receipt["exact_restoration"])
        self.assertEqual((receipt["outcomes"], receipt["witness_count"]), (1593, 1458))
        self.assertEqual(original["rule_evidence"][2]["weight"], 0.25)
        self.assertEqual(original["definitions"]["extension_requires"], 214)
        self.assertEqual(original["withdrawal_node"], 212)
        # The historical receipts contain log losses, not rounded display percentages.
        for stage, arm, support in zip(receipt["stages"], (7, 11, 13), (1327, 130, 1), strict=True):
            self.assertEqual((stage["historical"], stage["local"], stage["top"]), (support, 0, 177))
            self.assertAlmostEqual(-math.log2(stage["probability"]),
                                   original["gold_bits_all_arms"][arm], places=14)
        self.assertEqual(receipt["withdrawal_probability"], receipt["stages"][0]["probability"])
        w = receipt["extension_witness"]
        self.assertEqual(w["definition"], receipt["stages"][-1]["definition"])
        self.assertEqual((w["scope"], w["outcome"], receipt["outcome_form"]), ("historical", 111, "that"))
        self.assertEqual(w["target"], dict(story=7460, line=6, slot=43))
        for use, slot, lag in zip(w["uses"], (42, 41, 40), (1, 2, 3), strict=True):
            self.assertEqual(use["source"], dict(story=7460, line=6, slot=slot))
            self.assertEqual((use["lag"], use["direction"], use["prompt_slot"]), (lag, lag, 94-lag))
