"""Count Rust lines with the historical handover convention. Run at checkout root."""
from collections import Counter
from pathlib import Path
import re
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
counts = Counter()
for path in sorted(root.glob("crates/*/src/**/*.rs")):
    crate, _, *components = path.relative_to(root / "crates").with_suffix("").parts
    if any(s in {"test", "tests"} or s.endswith("_tests") for s in components):
        continue
    code = re.split(r"(?m)^\s*#\[cfg\(test\)\][ \t]*\n\s*mod \w+\s*\{", path.read_text(), 1)[0]
    counts[crate] += sum(1 for s in code.splitlines() if s.strip() and not s.lstrip().startswith("//"))
for crate, count in sorted(counts.items()):
    print(f"{crate:16} {count:6}")
print(f"{'total':16} {sum(counts.values()):6}")
