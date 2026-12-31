"""Run the published local examples after make test-py. External data stays optional."""
import json
from pathlib import Path
import re
import subprocess

def blocks(path, language="bash"):
    parts = re.findall(r"```" + language + r"\n(.*?)```", Path(path).read_text(), re.S)
    if not parts:
        raise ValueError(f"missing {language} example in {path}")
    return parts

def verify_links():
    tracked = set(subprocess.check_output(["git", "ls-files"], text=True).splitlines())
    for name in sorted(tracked):
        if not name.endswith(".md"):
            continue
        for href in re.findall(r"\]\(([^)\s]+)\)", Path(name).read_text()):
            file = href.split("#")[0]
            if file and "://" not in file and not file.startswith("mailto:"):
                path = (Path(name).parent / file).resolve().relative_to(Path.cwd())
                if str(path) not in tracked and not path.is_dir():
                    raise ValueError(f"{name} links to missing {path}")

def run():
    verify_links()
    rpc, serve = blocks("docs/serving.md")
    # HTTP with an ephemeral port is exercised by python/tests/conformance.py.
    if '"$q" serve "$db" --port 7171 ' not in serve:
        raise ValueError("review server launch command")
    script = "\n".join(["set -euo pipefail", *blocks("README.md"), *blocks("docs/tokenization.md"),
                        *blocks("docs/inspection.md"), *blocks("docs/cli.md"),
                        *blocks("docs/telemetry.md"), rpc, 'printf "%s\\n" "$db"'])
    lines = subprocess.check_output(["bash", "-c", script], timeout=180, text=True).splitlines()
    db = lines.pop()
    if "result" not in json.loads(lines[-1]):
        raise ValueError("RPC example failed")
    # Exercise the local examples without the optional external JSONL files.
    cost, investigate, _external = blocks("docs/runtime-wave2.md")
    subprocess.run(["bash", "-euc", cost + "\n" + investigate], check=True,
                   stdout=subprocess.DEVNULL, timeout=180)
    readiness = subprocess.check_output(
        ["python3", "-B", "apps/workbench/readiness.py", "target/release/qlm"],
        timeout=60, text=True)
    if readiness != Path("docs/workbench-readiness.md").read_text():
        raise ValueError("Regenerate the Workbench register from the current CLI")
    # Cargo owns artifact paths and dependency resolution on each toolchain.
    source, = blocks("docs/api.md", "rust")
    if Path("crates/qlm-api/examples/quickstart.rs").read_text() != source:
        raise ValueError("docs/api.md differs from the executable Rust quickstart")
    subprocess.run(["cargo", "run", "--locked", "--release", "-p", "qlm-api",
                    "--example", "quickstart", "--", db], check=True, timeout=180)
    subprocess.run([".venv/bin/python", "python/examples/observe.py"], check=True, timeout=60)
    print("Checked links, README, tokenization, inspection, CLI, telemetry, RPC, Rust, Python, investigation and catalogue examples")

if __name__ == "__main__":
    run()
