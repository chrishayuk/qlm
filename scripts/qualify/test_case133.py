"""Permanent regression on frozen Foundation exports. No historical model loader."""
import json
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
