"""The qualification harness: every check of the engine, one record each, a machine-readable summary.

    scripts/qualify.sh                       (or: make qualify; this file is run by it)
    python scripts/qualify/run.py [--only GROUP,...] [--skip GROUP,...] [--out DIR] [--waive ID=REASON ...]

Groups, in order: rust (fmt, clippy, workspace tests), python (extension build, every python/tests suite: those named
by the Makefile's test-py, test-py-unit and parity targets run as those targets' commands, the rest directly), parity
(the Makefile targets parity, parity-block, parity-arch, parity-checkpoint (native nr7-em against the frozen reference), parity-sections),
checkpoint (load, hashes, round trip, composed refusal), perf (this revision against the base ref: criterion, greedy
throughput, peak RSS) and determinism (same outputs twice in a process and across processes).

Each record: name, group, command, status (pass | fail | skip | flag), seconds, numbers, reason, log. Written to
OUT/summary.json (default qualify/) with every log under OUT/logs; a markdown table to stdout. Missing historical section and numeric parity inputs fail qualification. Other checks are skipped only
with a stated reason (its data is missing, or a check it needs failed); nothing is dropped silently.

`qualified` in the summary is:
- true only if no check fails, every flag is waived, and every REQUIRED stage (cargo fmt, clippy and tests; the
  Makefile's test-py commands, historical section, slot, spelling and numeric suites, parity-checkpoint, the checkpoint sub-checks other than published:*; determinism) ran
  and passed: a required stage that was skipped (missing data, a failed build) or did not run gives false;
- "partial" when that holds for everything that ran but the user excluded a required stage's group (--only/--skip);
- false otherwise. Exit 1 when it is false.
A perf regression beyond 5% (a metric, or a criterion benchmark) has status "flag", which blocks `qualified` unless
waived explicitly: --waive perf:ID="reason" (IDs: story_greedy, composed_greedy, score, load, composed_load,
peak_rss, criterion), recorded in the summary's `waivers` and on the record. `coverage` lists the required stages'
states, every skipped check with its reason, and the groups excluded. A suite that exits 0 without printing a verdict
(no ok/FAIL count, no "PASS n failures", no pytest summary) fails: exit 0 alone is not evidence that its checks ran.

Environment: QLM_RESEARCH (default ../esoteric/q-lm), QLM_ARCH (../esoteric/q-lm-arch), QLM_BENCH (../qlm-bench),
QUALIFY_REF_CKPT and QUALIFY_NR7_CKPT (the frozen reference checkpoints), QUALIFY_NR7_ARCHIVE
(the engine-readiness-2026-12-12 archive with r17 and selfcontained-15facb9), QUALIFY_BASE_REF (default origin/main),
QUALIFY_BASE_DIR (the base worktree; default a fresh directory TMPDIR/qlm-qualify-base-PID, created by the harness
and removed afterwards unless QUALIFY_KEEP_BASE=1; an existing QUALIFY_BASE_DIR is refused unless QUALIFY_REUSE_BASE=1,
and a reused one must already be a clean checkout of the base ref: it is never checked out, changed or removed),
QUALIFY_TOKENS (greedy tokens per perf run, default 200), QUALIFY_ROUNDS (perf rounds per build, alternating, the median
reported; default 3), QUALIFY_MAX_LOAD and QUALIFY_LOAD_WAIT (perf first waits up to LOAD_WAIT s, default 900, for a
1-minute load average below MAX_LOAD, default 6; the load is recorded per run).
"""
import argparse, datetime, glob, hashlib, json, os, re, shlex, shutil, signal, statistics, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOME = os.path.expanduser("~")
PARENT = os.path.dirname(ROOT)


def env_path(name, default):
    return os.path.abspath(os.path.expanduser(os.environ.get(name) or default))


R = env_path("QLM_RESEARCH", os.path.join(PARENT, "esoteric", "q-lm"))
A = env_path("QLM_ARCH", os.path.join(PARENT, "esoteric", "q-lm-arch"))
B = env_path("QLM_BENCH", os.path.join(PARENT, "qlm-bench"))
SAFE = os.path.join(A, "safekeep", "2026-12-08")
REF_CKPT = env_path("QUALIFY_REF_CKPT", os.path.join(SAFE, "q-lm-ckpt", "ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR"))
NR7_CKPT = env_path("QUALIFY_NR7_CKPT", os.path.join(SAFE, "native-nr7", "nr7-em"))
NR7_ARCHIVE = env_path("QUALIFY_NR7_ARCHIVE", os.path.join(
    PARENT, "qlm-archive", "experiments", "engine-readiness-2026-12-12"))
NR7_NATIVE = None
BASE_REF = os.environ.get("QUALIFY_BASE_REF", "origin/main")
# the base worktree: by default a fresh directory of this run's own (never an existing worktree; see base_worktree)
BASE_DIR = env_path("QUALIFY_BASE_DIR", os.path.join(tempfile.gettempdir(), f"qlm-qualify-base-{os.getpid()}"))
REUSE_BASE = os.environ.get("QUALIFY_REUSE_BASE") == "1"
TOKENS = int(os.environ.get("QUALIFY_TOKENS", "200"))
ROUNDS = int(os.environ.get("QUALIFY_ROUNDS", "3"))
PY = os.path.join(ROOT, ".venv", "bin", "python")
SLOWDOWN = 1.05  # flag a ratio (this revision / base) above this
# The stages `qualified: true` requires (each: the group that runs it, and which records belong to it).
HISTORICAL = ("test_slot_state.py", "test_spell.py", "test_sections.py", "test_compute.py")
REQUIRED = {
    **{suite: ("parity", lambda r, suite=suite: r["group"] == "parity" and suite in r["name"])
       for suite in HISTORICAL},
    "rust": ("rust", lambda r: r["group"] == "rust"),
    "test-py": ("python", lambda r: r["name"].startswith("test-py: ")),
    "parity-checkpoint": ("parity", lambda r: r["name"].startswith("parity-checkpoint")),
    "checkpoint": ("checkpoint", lambda r: r["group"] == "checkpoint" and not r["name"].startswith("checkpoint: published:")),
    "determinism": ("perf", lambda r: r["group"] == "determinism"),
}
WAIVERS = {}  # flag id -> reason (--waive)

# What each python/tests suite reads (beyond the engine): (root, relative path). A suite whose data is missing is
# skipped with the missing paths as its reason. (test_compose_nr7 and test_compose_checkpoint find the fresh arithmetic
# set themselves, pinned by sha256, and skip that set with a "skip" line when it is absent: python/tests/frozen_refs.py.)
CK_FR = (R, "ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR")
NEEDS = {
    "test_identity.py": [],  # self-contained, as the last group
    "test_api.py": [(R, "ckpt/fblock-F1-100k-att-learnBC"), CK_FR],
    "test_block_parity.py": [(R, "v6/fblock.py"), (R, "v6/t2r1.py"), (R, "data/ts/embed-10000-svd-32.npz")],
    "test_compose_checkpoint.py": [(A, "data/ts/dev.txt"), (A, "data/ts/dev.txt.story"), (A, "runs/explore/arch044-yn.txt"),
                                   (A, "runs/explore/arch045-numC-dev.jsonl"), (A, "docs/tables/explore/candidates/nr7-em.json")],
    "test_compose_nr7.py": [(A, "data/ts/dev.txt"), (A, "runs/explore/arch044-yn.txt"), (A, "runs/explore/arch045-numC-dev.jsonl"),
                            (A, "docs/tables/explore/candidates/nr7-em.json")],
    "test_compose.py": [(A, "data/ts/dev.txt.story"), (A, "runs/explore/arch033-qa-full.txt"),
                        (A, "docs/tables/explore/candidates/ov-st-mix4em.json")],
    "test_compute.py": [(A, "runs/explore/arch045-numC-train.jsonl"), (A, "runs/explore/arch045-numC-dev.jsonl"),
                        (A, "runs/explore/arch044-yn.txt"), (A, "docs/tables/explore/candidates/nr7-em.json")],
    "test_exact_memory.py": [(A, "data/ts/train.txt"), (A, "docs/tables/explore/candidates/kn5ll-w0.3.json"),
                             (A, "docs/tables/explore/port-fixtures-2026-12-07.json")],
    "test_hmm_parity.py": [(R, "data/ts/train.txt"), (R, "v5")],
    "test_interaction.py": [CK_FR, (R, "runs/explore/blk001-INT.npy"), (R, "runs/explore/blk001-norm.npz")],
    "test_native_state.py": [CK_FR, (R, "data/ts/dev.txt"), (R, "v5")],
    "test_parity.py": [(R, "data/ts/train.txt"), (R, "v2"), (R, "v4")],
    "test_sections.py": [(A, "data/ts/dev.txt.story"), (A, "docs/tables/explore/candidates/ov-st-mix4em.json")],
    "test_slot_state.py": [(A, "docs/tables/explore/candidates/dv3-ro100k-engine.json"), (A, "runs/explore/arch033-qa-full.txt"),
                           (A, "runs/explore/arch035-stats.pkl"), (A, "runs/explore/arch038-stats-em.pkl")],
    "test_spell.py": [(A, "data/ts/train.txt"), (A, "data/ts/dev.txt.story"), (A, "docs/tables/explore/candidates/ov-engine.json")],
    "test_story.py": [CK_FR, (R, "v6/ckpt.py")],
    "test_story_read.py": [CK_FR],
    # self-contained (the published checkpoints from the local cache, offline)
    "test_composed_load.py": [], "test_graph_state.py": [], "test_invoke.py": [], "test_package_layout.py": [], "test_array_layout.py": [], "test_session_ids.py": [],
    "test_text_layer.py": [(A, "v6/engine_candidate.py"), (A, "v6/openvocab.py")],
}
NOT_SUITES = {"text_reference.py"}  # a module test_text_layer.py imports, not a suite
PARITY_TARGETS = ["test-py", "test-py-unit", "parity", "parity-block", "parity-arch", "parity-checkpoint", "parity-sections"]
SUITE_TIMEOUT = 3600
CACHE = os.environ.get("QLM_HOME") or os.path.join(HOME, ".cache", "qlm")  # published checkpoints, never downloaded
MAX_LOAD = float(os.environ.get("QUALIFY_MAX_LOAD", "6"))  # perf waits (up to QUALIFY_LOAD_WAIT s) for a 1-min load below this
LOAD_WAIT = int(os.environ.get("QUALIFY_LOAD_WAIT", "900"))

RECORDS, RAN = [], {}
OUT = LOGS = None


def now():
    return time.perf_counter()


def log_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:120] + ".log"


def missing(needs):
    return [os.path.join(r, p) for r, p in needs if not os.path.exists(os.path.join(r, p))]


def add(name, group, command, status, seconds=0.0, numbers=None, reason=None, log=None, flag_id=None):
    rec = {"name": name, "group": group, "command": command, "status": status, "seconds": round(seconds, 2),
           "numbers": numbers or {}, "reason": reason, "log": os.path.relpath(log, ROOT) if log else None}
    if flag_id:
        rec["flag_id"] = flag_id
        if status == "flag" and flag_id in WAIVERS:
            rec["waiver"] = WAIVERS[flag_id]
    RECORDS.append(rec)
    nums = " ".join(f"{k}={v}" for k, v in (numbers or {}).items())
    print(f"[{datetime.datetime.now():%H:%M:%S}] {status.upper():4} {name} ({rec['seconds']}s) {nums}"
          + (f" -- {reason}" if reason else ""), flush=True)
    return rec


def sh(cmd, env=None, cwd=ROOT, timeout=SUITE_TIMEOUT, log=None):
    """Run a shell command, output to log; returns (exit code, output, seconds). A timeout is exit 124."""
    e = dict(os.environ)
    e.update(env or {})
    t0 = now()
    with open(log, "w") as f:
        f.write(f"$ {cmd}\n(cwd {cwd})\n\n")
        f.flush()
        global CURRENT
        CURRENT = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, env=e, stdout=f, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = CURRENT.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_current()
            code = 124
            f.write(f"\nTIMEOUT after {timeout}s\n")
        CURRENT = None
    dt = now() - t0
    return code, open(log, errors="replace").read(), dt


CURRENT = None


def kill_current():
    """Kill the running check's whole process group (a check runs in its own session)."""
    if CURRENT is not None and CURRENT.poll() is None:
        try:
            os.killpg(CURRENT.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        CURRENT.wait()


def on_signal(sig, _frame):
    kill_current()
    print(f"qualify: stopped by signal {sig} (the run's bound, or interrupted); the running check was killed; no summary", flush=True)
    sys.exit(2)


def tail(text, n=15):
    return "\n".join(text.rstrip().splitlines()[-n:])


def check(name, group, cmd, env=None, cwd=ROOT, timeout=SUITE_TIMEOUT, parse=None, needs=None, after_fail=None):
    """One check: skipped with the missing paths if `needs` are missing, else run; pass iff exit 0 (and `parse`,
    given the output, may return numbers and a status override)."""
    historical = group == "parity" and any(s in name for s in HISTORICAL)
    unavailable = "fail" if historical else "skip"
    if needs:
        miss = missing(needs)
        if miss:
            return add(name, group, cmd, unavailable, reason="missing data: " + ", ".join(miss))
    if after_fail:
        return add(name, group, cmd, unavailable, reason=after_fail)
    key = (cmd, cwd, tuple(sorted((env or {}).items())), historical)
    if key in RAN:
        prev = RAN[key]
        return add(name, group, cmd, prev["status"], 0.0, prev["numbers"],
                   f"same command as {prev['name']} (run once; result reused)", os.path.join(ROOT, prev["log"]) if prev["log"] else None)
    log = os.path.join(LOGS, log_name(name))
    code, out, dt = sh(cmd, env, cwd, timeout, log)
    numbers, status, reason = {}, "pass" if code == 0 else "fail", None
    if parse:
        numbers, override = parse(out)
        if override:
            status, reason = override
    if historical and status == "pass":
        if numbers.get("internal_skips"):
            status, reason = "fail", "a required historical check was skipped"
        elif not re.search(r"^(?:PASS 0 failures|all checks passed)\s*$", out, re.M):
            status, reason = "fail", "missing final historical parity verdict"
    if status == "fail" and reason is None:
        reason = f"exit {code}" + (" (timeout)" if code == 124 else "") + "; last lines:\n" + tail(out)
    rec = add(name, group, cmd, status, dt, numbers, reason, log)
    RAN[key] = rec
    return rec


# --- parsers
def parse_cargo_test(out):
    s = {"passed": 0, "failed": 0, "ignored": 0, "binaries": 0}
    for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", out):
        s["passed"] += int(m[1]); s["failed"] += int(m[2]); s["ignored"] += int(m[3]); s["binaries"] += 1
    fails = re.findall(r"^---- (\S+) ", out, re.M)
    return s, (("fail", "failed tests: " + ", ".join(fails[:20])) if s["failed"] else None)


def parse_suite(out):
    """Generic: the suites print one line per check ('ok ...' / 'FAIL ...') and a closing verdict."""
    ok = len(re.findall(r"^\s*ok\b", out, re.M))
    fail_lines = [l.strip() for l in out.splitlines() if re.match(r"^\s*FAIL\b", l) and not re.match(r"^\s*FAIL\s+\d+\s+failures", l)]
    n = {"ok_lines": ok, "fail_lines": len(fail_lines)}
    m = re.search(r"^(PASS|FAIL) (\d+) failures", out, re.M)
    if m:
        n["verdict"], n["failures"] = m[1], int(m[2])
    m = re.search(r"^=*\s*(?:(\d+) failed, )?(\d+) passed", out, re.M)
    if m:
        n["pytest_passed"], n["failures"] = int(m[2]), int(m[1] or 0)
    m = re.search(r"^(\d+) failed$", out, re.M)
    if m:
        n["failures"] = int(m[1])
    m = re.search(r"^([A-Z ]*PARITY) (PASS|FAIL)\s*$", out, re.M)
    if m:
        n["verdict"] = m[2]
    skips = [l.strip() for l in out.splitlines() if re.match(r"^\s*(skip|skipped|SKIP)\b|.*\(.*\bskipped\)", l)]
    if skips:
        n["internal_skips"] = len(skips)
        n["internal_skip_lines"] = skips[:6]
    if not (ok or fail_lines or "verdict" in n or "failures" in n or "pytest_passed" in n):
        n["no_verdict"] = True  # exit 0 is the only evidence (listed in the summary's coverage)
    override = ("fail", "FAIL lines: " + " | ".join(fail_lines[:5])) if fail_lines else None
    if override is None and n.get("no_verdict"):
        # exit 0 alone is not evidence that a suite's checks ran: each prints its checks or a closing verdict
        override = ("fail", "no verdict: the suite printed no checks, no 'PASS n failures' and no pytest summary")
    if override is None and n.get("verdict") == "FAIL":
        override = ("fail", "the suite's verdict is FAIL")
    return n, override


def parse_qualify_json(out):
    for line in reversed(out.splitlines()):
        if line.startswith("QUALIFY_JSON "):
            return json.loads(line[len("QUALIFY_JSON "):])
    return None


def max_rss(out):
    m = re.search(r"^\s*(\d+)\s+maximum resident set size", out, re.M)
    return int(m[1]) if m else None


# --- groups
def g_rust():
    check("cargo fmt --check", "rust", "cargo fmt --all --check")
    check("cargo clippy", "rust", "cargo clippy --workspace --release --all-targets -- -D warnings", timeout=3600)
    check("cargo test --workspace", "rust", "cargo test --workspace --release", timeout=3600, parse=parse_cargo_test)
    check("output comparison self-test", "rust", f"{shlex.quote(sys.executable)} -B -m unittest discover -s scripts/qualify -p 'test_*.py'")


def suite_env():
    return {"QLM_RESEARCH": R, "QLM_ARCH": A, "QLM_BENCH": B, "QEXP_LOG": "-", "HF_DATASETS_OFFLINE": "1",
            "QLM_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def build_python():
    if not os.path.exists(PY):
        return add("python extension build", "python", "make build", "fail",
                   reason=f"{PY} does not exist (scripts/qualify.sh creates it)")
    # what the research references the parity suites run import, and pyarrow (test_text_layer.py reads TinyStories)
    mods = ["numpy", "scipy", "sklearn", "pytest", "pyarrow"]
    code, out, _ = sh(f"{shlex.quote(PY)} -c " + shlex.quote(f"import importlib.util as u; print([m for m in {mods!r} if u.find_spec(m) is None])"),
                      log=os.path.join(LOGS, "python-env.log"))
    miss = out.strip().splitlines()[-1] if code == 0 else "?"
    add("python env (research reference modules)", "python", f"import {', '.join(mods)}", "pass" if miss == "[]" else "fail",
        numbers={"modules": len(mods)}, reason=None if miss == "[]" else f"missing in .venv: {miss}")
    rec = check("python extension build", "python", "make build", timeout=3600)
    if rec["status"] == "pass":
        code, out, _ = sh(f"{shlex.quote(PY)} -c 'import qlm, os; print(qlm.ENGINE_REVISION, os.path.abspath(qlm.__file__))'",
                          log=os.path.join(LOGS, "python-import.log"))
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        got = out.strip().splitlines()[-1].split() if code == 0 else ["?"]
        rec["numbers"] = {"engine_revision": got[0][:12], "head": rev[:12]}
        if code != 0 or not got[-1].startswith(ROOT):
            rec["status"], rec["reason"] = "fail", f"the venv imports qlm from {got[-1]}, not this worktree"
    return rec["status"] == "pass"


def make_commands(target, extra):
    """The commands `make -n TARGET` would run, without the extension build (done once, above)."""
    p = subprocess.run(["make", "-n", "--no-print-directory", target, *extra], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return [l for l in p.stdout.splitlines() if l.strip() and "maturin develop" not in l]


def nr7_fixtures():
    """Pin both sources and the historical templates in Rust. Never score a policy-only checkpoint."""
    global NR7_NATIVE
    folder = tempfile.mkdtemp(prefix="nr7-", dir=OUT)
    output = os.path.join(folder, "fixtures")
    declaration = os.path.join(NR7_ARCHIVE, "r17", "templates.json")
    reference = os.path.join(NR7_ARCHIVE, "selfcontained-15facb9", "ckpt")
    cmd = shlex.join(["cargo", "run", "--locked", "--release", "-p", "qlm-block",
                      "--example", "nr7_fixture", "--", NR7_CKPT, declaration, reference, output])
    rec = check("pinned nr7-em template and independent reference", "parity", cmd,
                needs=[(NR7_CKPT, "manifest.json"), (reference, "manifest.json"), (NR7_ARCHIVE, "r17/templates.json")])
    if rec["status"] != "pass":
        return None
    NR7_NATIVE = os.path.join(output, "native")
    return output


def suites_of(cmd):
    return re.findall(r"python/(?:tests|bin)/(\S+\.py)", cmd)


# Frozen Rust projections from the #340 review. A writer failure must
# invalidate even its already complete outputs, and no environment
# override may substitute another directory for this run's products.
SECTION_IDS = {
    "learned_consume": "d012c48b50de188db71af83c3e465ad7b4a56a1a087bbfbb24d6135bbf72ba78",
    "learned_em": "af9a09ea27d3d6503ebd079b245140018a11b243c7c5ac9abaeea2a82a8cc34e",
    "ov-engine": "0a1e809602cca944055db240000b37e8b6dae0d2116f34527646b55583c18f51",
    "ov-st-mix4em": "78009ed99a4f1a9951c78245978e118b6f279cb0db74b7046bfc0aa3bd2b5882"
}


def historical_sections(fixtures):
    sections = os.path.join(fixtures or OUT, "section-parity")
    slots = sections
    spell = os.path.join(sections, "ov-engine")
    extra = [f"SECTIONS_OUT={os.path.join(sections, 'ov-st-mix4em')}",
             f"QLM_SLOT_CHECKPOINTS={slots}", f"QLM_SPELL_CHECKPOINT={spell}", f"SECTION_FIXTURES={sections}",
             f"QLM_HOME_TEST={CACHE}", f"NR7_OUT={fixtures or NR7_CKPT}", f"RESEARCH={R}", f"ARCH={A}"]
    if fixtures:
        # Command-line Make variables take priority over an inherited
        # QLM_NR7_NATIVE from another worktree.
        extra.extend([f"QLM_NR7_NATIVE={NR7_NATIVE}",
                      f"QLM_NR7_REFERENCE={os.path.join(fixtures, 'reference')}"])
        commands = make_commands("sections", extra)
        if not commands:
            return extra, "missing Rust section writer"
        for command in commands:
            record = check("Rust projections of pinned historical sections", "parity", command, timeout=3600)
            if record["status"] != "pass":
                return extra, "Rust section writer did not succeed"
        for name, expected in SECTION_IDS.items():
            path = os.path.join(sections, name, "manifest.json")
            try:
                with open(path, encoding="utf-8") as file:
                    manifest = json.load(file)
            except (OSError, ValueError) as error:
                return extra, f"invalid section manifest {path}: {error}"
            if not isinstance(manifest, dict) or manifest.get("checkpoint_id") != expected:
                return extra, f"wrong historical section id for {name}"
        return extra, None
    return extra, "no verified Rust nr7-em parity fixtures"


def g_parity_and_suites(built):
    unbuilt = None if built else "the Python extension did not build"
    fixtures = nr7_fixtures() if built else None
    nr7 = NR7_NATIVE if fixtures else None
    extra, section_error = historical_sections(fixtures)
    sections = os.path.join(fixtures or OUT, "section-parity")
    covered = set()
    for target in PARITY_TARGETS:
        reason = unbuilt
        needs_extra = []
        if target == "parity-checkpoint":
            needs_extra = [(NR7_CKPT, "manifest.json")]
        if target == "parity-sections":
            needs_extra = [(sections, "ov-st-mix4em/manifest.json")]
            if not fixtures:
                reason = reason or "no verified Rust nr7-em parity fixtures"
        for c in make_commands(target, extra):
            suites = suites_of(c)
            covered.update(suites)
            name = ("parity-checkpoint: native nr7-em vs frozen reference" if target == "parity-checkpoint"
                    else f"{target}: {' + '.join(suites)}")
            prerequisite = reason
            if any(s in HISTORICAL for s in suites):
                prerequisite = prerequisite or section_error
            needs = [n for x in suites for n in NEEDS.get(x, [])] + needs_extra
            env = suite_env()
            if "test_graph_view.py" in suites:
                if fixtures:
                    env.update(QLM_BASE_CK=NR7_NATIVE, QLM_NUMERIC_CK=NR7_NATIVE)
                else:
                    prerequisite = prerequisite or "numeric probe requires verified Rust nr7-em fixtures"
            if "test_slot_state.py" in suites:
                needs.extend((sections, os.path.join(k, "manifest.json")) for k in ("learned_em", "learned_consume"))
            if "test_compute.py" in suites:
                needs.append((sections, "ov-st-mix4em/manifest.json"))
            if "test_spell.py" in suites:
                needs.append((sections, "ov-engine/manifest.json"))
            if {"test_compute.py", "test_compose_nr7.py", "test_compose_checkpoint.py"}.intersection(suites):
                if fixtures:
                    env["QLM_NR7_NATIVE"] = NR7_NATIVE
                    env["QLM_NR7_REFERENCE"] = os.path.join(fixtures, "reference")
                else:
                    prerequisite = prerequisite or "no verified Rust nr7-em parity fixtures"
            r = check(name, "python" if target.startswith("test-py") else "parity", c, env=env, needs=needs,
                      after_fail=prerequisite, parse=parse_suite)
            if target == "parity-checkpoint" and r["status"] == "pass" and r["numbers"].get("failures") != 0:
                r["status"], r["reason"] = "fail", "no 'PASS 0 failures' verdict"
    # every other suite under python/tests, run directly
    for path in sorted(glob.glob(os.path.join(ROOT, "python", "tests", "test_*.py"))):
        suite = os.path.basename(path)
        if suite in covered or suite in NOT_SUITES:
            continue
        cmd = f"{shlex.quote(PY)} python/tests/{suite}"
        if suite == "test_text_layer.py":  # the checkpoints given: nr7-em (open vocabulary; the verified copy), bc, fr
            cks = [p for p in (nr7, os.path.join(CACHE, "bc"), os.path.join(CACHE, "fr")) if p and os.path.isdir(p)]
            cmd += " " + " ".join(shlex.quote(p) for p in cks)
        needs = NEEDS.get(suite)
        if needs is None:
            add(f"python: {suite}", "python", cmd, "skip",
                reason="not in the harness's data map (scripts/qualify/run.py NEEDS); add its data requirements")
            continue
        check(f"python: {suite}", "python", cmd, env=suite_env(), needs=needs,
              after_fail=None if built else "the Python extension did not build", parse=parse_suite)
        if suite == "test_api.py":
            # the published checkpoints from the local cache, offline (nothing downloaded)
            cache = CACHE
            check("python: test_api.py (published bc, fr from cache)", "python",
                  f"QLM_BC=bc QLM_FR=fr QLM_HOME={shlex.quote(cache)} {cmd}", env=suite_env(),
                  needs=[(cache, "bc/manifest.json"), (cache, "fr/manifest.json")],
                  after_fail=None if built else "the Python extension did not build", parse=parse_suite)


def g_checkpoint(built):
    cmd = (f"{shlex.quote(PY)} scripts/qualify/checkpoints.py --base {shlex.quote(REF_CKPT)} "
           f"--composed {shlex.quote(NR7_CKPT)}")
    miss = missing([(REF_CKPT, "manifest.json"), (NR7_CKPT, "manifest.json")])
    if miss or not built:
        return add("checkpoint", "checkpoint", cmd, "skip",
                   reason=("missing: " + ", ".join(miss)) if miss else "the Python extension did not build")
    log = os.path.join(LOGS, "checkpoint.log")
    code, out, dt = sh(cmd, env=suite_env(), log=log)
    j = parse_qualify_json(out)
    if j is None:
        return add("checkpoint", "checkpoint", cmd, "fail", dt, reason=f"exit {code}; no result:\n" + tail(out), log=log)
    for c in j["checks"]:
        add(f"checkpoint: {c['name']}", "checkpoint", cmd, c["status"], dt / len(j["checks"]), c["numbers"], c["reason"], log)


# --- performance, memory and determinism against the base ref
def build_pkg(tree, name, target_dir=None):
    """The engine's cdylib built in `tree` (release), packaged as qlm/ with qlm/_engine.so, under OUT/pkg-NAME."""
    env = {"PYO3_PYTHON": PY}
    if target_dir:
        env["CARGO_TARGET_DIR"] = target_dir
    rec = check(f"perf: build {name}", "perf", "cargo build --release -p qlm-python", env=env, cwd=tree, timeout=3600)
    if rec["status"] != "pass":
        return None
    tdir = target_dir or os.path.join(tree, "target")
    lib = next((p for p in (os.path.join(tdir, "release", "libqlm.dylib"), os.path.join(tdir, "release", "libqlm.so"))
                if os.path.exists(p)), None)
    pkg = os.path.join(OUT, f"pkg-{name}")
    shutil.rmtree(pkg, ignore_errors=True)
    shutil.copytree(os.path.join(tree, "crates", "qlm-python", "python", "qlm"), os.path.join(pkg, "qlm"))
    shutil.copy(lib, os.path.join(pkg, "qlm", "_engine.so"))
    return pkg


def perf_run(name, tree, pkg, i):
    cmd = (f"/usr/bin/time -l {shlex.quote(PY)} {shlex.quote(os.path.join(ROOT, 'scripts', 'qualify', 'perf.py'))} "
           f"--ckpt {shlex.quote(REF_CKPT)} --composed {shlex.quote(NR7_CKPT)} "
           f"--research {shlex.quote(os.path.join(tree, 'python', 'research'))} --tokens {TOKENS}")
    log = os.path.join(LOGS, f"perf-{name}-{i}.log")
    load = os.getloadavg()[0]
    env = suite_env()
    env["PYTHONPATH"] = pkg
    code, out, dt = sh(cmd, env=env, cwd=tree, log=log, timeout=1800)
    j = parse_qualify_json(out)
    if code != 0 or j is None:
        raise RuntimeError(f"perf run {name} {i} failed (exit {code}); see {log}:\n" + tail(out))
    if not j["qlm_file"].startswith(pkg):
        raise RuntimeError(f"perf run {name} imported qlm from {j['qlm_file']}, not {pkg}")
    j["max_rss_bytes"] = max_rss(out)
    j["loadavg_1m_before"] = load
    return j, cmd


def wait_for_quiet():
    """Wait (bounded by LOAD_WAIT seconds) for the 1-minute load average to fall below MAX_LOAD; returns
    (waited seconds, load at the end)."""
    t0 = now()
    while os.getloadavg()[0] >= MAX_LOAD and now() - t0 < LOAD_WAIT:
        time.sleep(15)
    return now() - t0, os.getloadavg()


def criterion_run(name, tree, target_dir=None):
    tdir = target_dir or os.path.join(tree, "target")
    shutil.rmtree(os.path.join(tdir, "criterion"), ignore_errors=True)
    env = {"CARGO_TARGET_DIR": target_dir} if target_dir else {}
    rec = check(f"perf: cargo bench ({name})", "perf",
                "cargo bench -p qlm-wgraph -p qlm-block --bench graph --bench block -- --warm-up-time 1 --measurement-time 3 --noplot",
                env=env, cwd=tree, timeout=3600)
    est = {}
    for p in glob.glob(os.path.join(tdir, "criterion", "**", "new", "estimates.json"), recursive=True):
        bench = json.load(open(os.path.join(os.path.dirname(p), "benchmark.json")))
        est[bench["full_id"]] = json.load(open(p))["mean"]["point_estimate"]
    return rec, est


def g_perf_and_determinism(built):
    if not built:
        for n in ("perf", "determinism"):
            add(n, n, "", "skip", reason="the Python extension did not build")
        return
    miss = missing([(REF_CKPT, "manifest.json"), (NR7_CKPT, "manifest.json")])
    if miss:
        for n in ("perf", "determinism"):
            add(n, n, "", "skip", reason="missing: " + ", ".join(miss))
        return
    load = os.getloadavg()
    base_rev = subprocess.run(["git", "rev-parse", BASE_REF], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if not base_rev:
        for n in ("perf", "determinism"):
            add(n, n, "", "skip", reason=f"base ref {BASE_REF} not found")
        return
    created = False
    try:
        created = base_worktree(base_rev)
        pkgs = {"base": build_pkg(BASE_DIR, "base"), "head": build_pkg(ROOT, "head")}
        trees = {"base": BASE_DIR, "head": ROOT}
        if None in pkgs.values():
            add("perf: greedy throughput and RSS", "perf", "", "skip", reason="a build failed (above)")
        else:
            waited, load = wait_for_quiet()
            runs, cmds = {"base": [], "head": []}, {}
            for i in range(ROUNDS):  # alternate the builds so drift in machine load hits both
                for k in ("base", "head"):
                    j, cmds[k] = perf_run(k, trees[k], pkgs[k], i)
                    runs[k].append(j)
            perf_records(runs, cmds, base_rev, load)
            determinism_records(runs, cmds)
        _, e_base = criterion_run("base", BASE_DIR)
        _, e_head = criterion_run("head", ROOT)
        common = sorted(set(e_base) & set(e_head))
        ratios = {b: e_head[b] / e_base[b] for b in common}
        slow = {b: round(r, 3) for b, r in ratios.items() if r > SLOWDOWN}
        add("perf: criterion head/base", "perf", "cargo bench -p qlm-wgraph -p qlm-block (both trees)",
            ("flag" if slow else "pass") if common else "fail", 0.0,
            {"benchmarks": len(common), "geomean_ratio": round(statistics.geometric_mean(ratios.values()), 3) if ratios else None,
             "max_ratio": round(max(ratios.values()), 3) if ratios else None, "slower_than_5pct": slow,
             "ratios": {b: round(r, 3) for b, r in ratios.items()}},
            (f"FLAG: {len(slow)} benchmark(s) more than 5% slower than {BASE_REF}" if slow else None) if common
            else "no criterion results to compare", flag_id="perf:criterion")
    except Exception as e:  # noqa: BLE001
        add("perf", "perf", "", "fail", reason=f"{type(e).__name__}: {e}")
    finally:
        # only a worktree this run created is ever removed
        if created and os.environ.get("QUALIFY_KEEP_BASE") != "1" and os.path.isdir(BASE_DIR):
            subprocess.run(["git", "worktree", "remove", "--force", BASE_DIR], cwd=ROOT, capture_output=True)


def base_worktree(base_rev):
    """Provide BASE_DIR at `base_rev`; returns True iff this run created it (and so may remove it). An existing
    BASE_DIR is refused unless QUALIFY_REUSE_BASE=1, and a reused one is only checked, never changed: it must be a
    clean checkout of `base_rev`."""
    if not os.path.exists(BASE_DIR):
        subprocess.run(["git", "worktree", "add", "--detach", BASE_DIR, base_rev], cwd=ROOT, check=True,
                       capture_output=True)
        return True
    if not REUSE_BASE:
        raise RuntimeError(f"QUALIFY_BASE_DIR {BASE_DIR} exists and was not created by this run; refusing to use it "
                           "(set QUALIFY_REUSE_BASE=1 to reuse a clean checkout of the base ref; it is never removed)")
    git = lambda *a: subprocess.run(["git", *a], cwd=BASE_DIR, capture_output=True, text=True).stdout.strip()  # noqa: E731
    top = git("rev-parse", "--show-toplevel")
    if not top or os.path.realpath(top) != os.path.realpath(BASE_DIR):
        raise RuntimeError(f"reused QUALIFY_BASE_DIR {BASE_DIR} is not the top of a git checkout")
    head, state = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    if head != base_rev or state:
        raise RuntimeError(f"reused QUALIFY_BASE_DIR {BASE_DIR} is at {head[:12] or '?'}"
                           f"{' (modified)' if state else ''}, not a clean checkout of {BASE_REF} ({base_rev[:12]}); "
                           "the harness does not check out or change a directory it did not create")
    return False


def perf_records(runs, cmds, base_rev, load):
    def med(k, f):
        return statistics.median(f(j) for j in runs[k])

    metrics = {  # name: (waiver id, getter, higher is better)
        "story_greedy tokens/s": ("story_greedy", lambda j: j["story_greedy"]["tokens_per_second"], True),
        "composed_greedy tokens/s": ("composed_greedy", lambda j: j["composed_greedy"]["tokens_per_second"], True),
        "score tokens/s": ("score", lambda j: j["score"]["tokens_per_second"], True),
        "load s": ("load", lambda j: j["load_seconds"], False),
        "composed load s": ("composed_load", lambda j: j["composed_load_seconds"], False),
        "peak RSS MiB": ("peak_rss", lambda j: j["max_rss_bytes"] / 2 ** 20, False),
    }
    for name, (fid, f, higher) in metrics.items():
        b, h = med("base", f), med("head", f)
        slowdown = (b / h) if higher else (h / b)  # > 1: head is worse
        flag = slowdown > SLOWDOWN
        add(f"perf: {name}", "perf", cmds["head"], "flag" if flag else "pass", 0.0,
            {"base": round(b, 2), "head": round(h, 2), "head_over_base": round(h / b, 3), "worse_factor": round(slowdown, 3),
             "flag_over_5pct": flag},
            (f"FLAG: head is {100 * (slowdown - 1):.1f}% worse than {BASE_REF} ({base_rev[:10]})" if flag else None),
            flag_id=f"perf:{fid}")
    loads = [j["loadavg_1m_before"] for k in runs for j in runs[k]]
    add("perf: machine load during timing", "perf", "os.getloadavg()", "pass" if load[0] < MAX_LOAD else "fail", 0.0,
        {"loadavg_at_start": [round(x, 2) for x in load], "loadavg_1m_per_run_median": round(statistics.median(loads), 2),
         "loadavg_1m_per_run_max": round(max(loads), 2), "rounds_per_build": len(runs["head"])},
        None if load[0] < MAX_LOAD else f"1-min load {load[0]:.1f} >= {MAX_LOAD} after waiting {LOAD_WAIT}s; ratios are noisy")


def determinism_records(runs, cmds):
    keys = {"story_greedy": ("ids_sha", "dist_sha"), "composed_greedy": ("ids_sha", "dist_sha"), "score": ("sha",)}
    for w, fields in keys.items():
        digests = [tuple(j[w][f] for f in fields) for j in runs["head"]]
        in_proc = all(j[w]["in_process_identical"] for j in runs["head"])
        cross = len(set(digests)) == 1
        base_same = all(tuple(j[w][f] for f in fields) == digests[0] for j in runs["base"])
        ok = in_proc and cross
        add(f"determinism: {w}", "determinism", cmds["head"], "pass" if ok else "fail", 0.0,
            {"processes": len(digests), "in_process_identical": in_proc, "cross_process_identical": cross,
             "identical_to_base": base_same, "digest": digests[0][0][:16]},
            None if ok else f"digests differ: {digests}")
        if not base_same:
            RECORDS[-1]["reason"] = (RECORDS[-1]["reason"] or "") + f"note: outputs differ from {BASE_REF}"
    sample = runs["head"][0]["composed_greedy"]["text"][:60].replace("\n", " / ")
    next(r for r in RECORDS if r["name"] == "determinism: composed_greedy")["numbers"]["sample"] = sample


# --- report
def coverage(excluded_groups):
    """The required stages' states, every skipped check, the excluded groups and the suites without a verdict."""
    req = {}
    for stage, (group, member) in REQUIRED.items():
        recs = [r for r in RECORDS if member(r)]
        if not recs:
            req[stage] = "excluded" if group in excluded_groups else "not run"
        elif any(r["status"] == "fail" for r in recs):
            req[stage] = "fail"
        elif any(r["status"] == "skip" for r in recs):
            req[stage] = "skip"
        else:
            req[stage] = "pass"
    return {"required": req,
            "skipped": [{"name": r["name"], "reason": r["reason"]} for r in RECORDS if r["status"] == "skip"],
            "excluded_groups": sorted(excluded_groups),
            "no_verdict": [r["name"] for r in RECORDS if r["status"] == "pass" and r["numbers"].get("no_verdict")]}


def qualification(cov):
    """true | "partial" | false (see the module documentation)."""
    unwaived = [r for r in RECORDS if r["status"] == "flag" and "waiver" not in r]
    if any(r["status"] == "fail" for r in RECORDS) or unwaived:
        return False
    states = set(cov["required"].values())
    if states <= {"pass"}:
        return True
    if states <= {"pass", "excluded"}:
        return "partial"
    return False


def report(started, rev, dirty, excluded_groups=()):
    counts = {s: sum(r["status"] == s for r in RECORDS) for s in ("pass", "fail", "skip", "flag")}
    cov = coverage(set(excluded_groups))
    qualified = qualification(cov)
    used = {r["flag_id"] for r in RECORDS if "waiver" in r}
    summary = {"revision": rev, "dirty": dirty, "branch": subprocess.run(["git", "branch", "--show-current"], cwd=ROOT,
               capture_output=True, text=True).stdout.strip(), "started": started,
               "finished": datetime.datetime.now().isoformat(timespec="seconds"), "base_ref": BASE_REF,
               "counts": counts, "qualified": qualified, "coverage": cov,
               "waivers": {k: {"reason": v, "used": k in used} for k, v in WAIVERS.items()}, "checks": RECORDS,
               "paths": {"research": R, "arch": A, "bench": B, "ref_ckpt": REF_CKPT, "nr7_ckpt": NR7_CKPT, "nr7_native": NR7_NATIVE}}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\n## Qualification of {rev[:12]}{' (dirty)' if dirty else ''}: "
          f"{counts['pass']} pass, {counts['fail']} fail, {counts['skip']} skip, {counts['flag']} flag; "
          f"qualified: {json.dumps(qualified)}\n")
    print("required: " + ", ".join(f"{k} {v}" for k, v in cov["required"].items())
          + (f"; no verdict (exit 0 only): {', '.join(cov['no_verdict'])}" if cov["no_verdict"] else "") + "\n")
    print("| check | status | seconds | key numbers |\n|---|---|---|---|")
    for r in RECORDS:
        nums = ", ".join(f"{k}={v}" for k, v in r["numbers"].items() if k not in ("ratios", "internal_skip_lines"))
        note = (r["reason"] or "").splitlines()[0][:160] if r["status"] != "pass" or (r["reason"] or "").startswith("FLAG") else ""
        if "waiver" in r:
            note += f" (waived: {r['waiver']})"
        cell = (nums + (" -- " if nums and note else "") + note).replace("|", "/")
        print(f"| {r['name']} | {r['status'].upper()} | {r['seconds']} | {cell} |")
    print(f"\nsummary: {os.path.relpath(os.path.join(OUT, 'summary.json'), ROOT)}; logs: {os.path.relpath(LOGS, ROOT)}/")
    return qualified


def main():
    global OUT, LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "qualify"))
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--waive", action="append", default=[], metavar="ID=REASON",
                    help="accept a flagged perf regression, e.g. perf:composed_greedy='known: ...' (recorded)")
    a = ap.parse_args()
    ids = {f"perf:{k}" for k in ("story_greedy", "composed_greedy", "score", "load", "composed_load", "peak_rss",
                                 "criterion")}
    for w in a.waive:
        k, _, reason = w.partition("=")
        if k not in ids or not reason.strip():
            ap.error(f"--waive {w!r}: expected ID=REASON with a non-empty reason, ID one of {sorted(ids)}")
        WAIVERS[k] = reason.strip()
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_signal)
    OUT = os.path.abspath(a.out)
    LOGS = os.path.join(OUT, "logs")
    shutil.rmtree(LOGS, ignore_errors=True)
    os.makedirs(LOGS)
    only = set(filter(None, a.only.split(",")))
    skip = set(filter(None, a.skip.split(",")))

    def want(g):
        return (not only or g in only) and g not in skip

    started = datetime.datetime.now().isoformat(timespec="seconds")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    state = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = bool(state.strip())
    print(f"qualifying {rev}{' (dirty)' if dirty else ''}; research {R}; arch {A}", flush=True)
    if want("rust"):
        g_rust()
    built = build_python() if (want("python") or want("parity") or want("checkpoint") or want("perf")) else False
    if want("python") or want("parity"):
        g_parity_and_suites(built)
    if want("checkpoint"):
        g_checkpoint(built)
    if want("perf"):
        g_perf_and_determinism(built)
    # the checkout must not have moved under the run
    if subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() != rev or \
            subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout != state:
        add("checkout unchanged during the run", "meta", "git status", "fail",
            reason="HEAD or the working tree changed during the run; the results qualify a mixture")
    excluded = {g for g in ("rust", "python", "parity", "checkpoint", "perf") if not want(g)}
    qualified = report(started, rev, dirty, excluded)
    sys.exit(1 if qualified is False else 0)


if __name__ == "__main__":
    main()
