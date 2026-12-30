"""Run the three checked-in notebooks with standard Python, without a Jupyter dependency."""
import json
from pathlib import Path

if not __debug__:
    raise SystemExit("Notebook checks require assertions")

for name in ("01-learning", "02-withdrawal", "03-dependencies"):
    file = Path(__file__).with_name(name + ".ipynb")
    notebook = json.loads(file.read_text(encoding="utf8"))
    scope = {"__name__": "__main__"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(file), "exec"), scope)
    print(name, "PASS")
