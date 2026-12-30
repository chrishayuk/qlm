"""Run the published local examples after make test-py. External data stays optional."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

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
    script = "\n".join(["set -euo pipefail", *blocks("README.md"),
                        *blocks("docs/inspection.md"), *blocks("docs/cli.md"),
                        *blocks("docs/telemetry.md"), rpc, 'printf "%s\\n" "$db"'])
    lines = subprocess.check_output(["bash", "-c", script], timeout=180, text=True).splitlines()
    db = lines.pop()
    if "result" not in json.loads(lines[-1]):
        raise ValueError("RPC example failed")
    # Exercise the Rust snippet as an external consumer with the workspace lock.
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        src = tmp/"example.rs"
        src.write_text("\n".join(blocks("docs/api.md", "rust")))
        build = subprocess.check_output(["cargo", "build", "--locked", "--release", "-p",
                                         "qlm-api", "--message-format=json"], timeout=180)
        args = ["rustc", "--edition=2021", str(src), "-o", str(tmp/"example"),
                "-L", "dependency=target/release/deps"]
        for record in map(json.loads, build.splitlines()):
            if record["reason"] == "compiler-artifact" and record["target"]["name"] in {"qlm_api", "serde_json"}:
                lib = next(f for f in record["filenames"] if f.endswith(".rlib"))
                args.extend(["--extern", record["target"]["name"] + "=" + lib])
        subprocess.run(args, check=True, timeout=60)
        subprocess.run([tmp/"example", db], check=True, timeout=30)
    subprocess.run([".venv/bin/python", "python/examples/observe.py"], check=True, timeout=60)
    print("Checked links, README, inspection, CLI, telemetry, RPC, Rust and Python examples")

if __name__ == "__main__":
    run()
