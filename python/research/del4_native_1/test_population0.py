import json
import tempfile
import unittest
from pathlib import Path

import population0 as q
import preflight as p


def sources(folder):
    """Two stories per acquisition file: ids low and low + 1."""
    for name, low, _ in p.FILES:
        path = Path(folder) / name
        path.parent.mkdir(parents=True)
        path.write_text(f"first {low}\nmore\nsecond {low}\n")
        Path(str(path) + ".story").write_text(f"{low}\n{low}\n{low + 1}\n")


class Population0(unittest.TestCase):
    def test_slice_keeps_whole_stories_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            sources(folder)
            name, low, _ = p.FILES[0]
            m = q.write_slice(Path(folder), name, low, low + 1, Path(folder) / "s")
            self.assertEqual((m["stories"], m["sentences"], m["first_id"]), (1, 2, low))
            self.assertEqual((Path(folder) / "s.txt").read_text(), f"first {low}\nmore\n")
            self.assertEqual((Path(folder) / "s.txt.story").read_text(), f"{low}\n{low}\n")

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as folder:
            sources(folder)
            name, low, high = p.FILES[0]
            root = Path(folder)
            for a, b in ((low - 1, low + 1), (low, high + 1), (low + 1, low)):
                with self.assertRaisesRegex(ValueError, "outside"):
                    q.write_slice(root, name, a, b, root / f"x{a}")
            with self.assertRaisesRegex(ValueError, "empty"):
                q.write_slice(root, name, low + 5, low + 9, root / "e")
            with self.assertRaisesRegex(ValueError, "outside"):
                q.write_slice(root, "unknown.txt", 0, 1, root / "u")

    def test_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            sources(folder)
            name, low, _ = p.FILES[0]
            q.write_slice(Path(folder), name, low, low + 1, Path(folder) / "s")
            with self.assertRaises(FileExistsError):
                q.write_slice(Path(folder), name, low, low + 1, Path(folder) / "s")
            out = Path(folder) / "out"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                q.build(Path(folder), out)

    def test_recorded_population_is_reproduced(self):
        recorded = Path.home() / "chris-source/qlm-archive/experiments/DEL4/DEL4-native-0-population"
        if not recorded.exists():
            self.skipTest("recorded population not on this host")
        manifest = json.loads((recorded / "population-native-0.json").read_text())
        self.assertEqual({k: v["source_range"] for k, v in manifest.items()},
                         {role: [a, b] for _, role, a, b in q.SLICES})


if __name__ == "__main__":
    unittest.main()
