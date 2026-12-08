"""Qualification: checkpoint load, hash verification and round trip (calls the engine only; writes into a temp dir).

    python scripts/qualify/checkpoints.py --base BASE_CKPT --composed COMPOSED_CKPT [--published bc,fr] [--registry checkpoints.json]

Sub-checks (each printed, and all in one ``QUALIFY_JSON {"checks": [...]}`` line; exit 1 if any fails):
- ``hashes:<name>``: every file the manifest lists (arrays, vocab) re-hashed here with hashlib equals the manifest's
  sha256, and ``qlm.load`` (which verifies the files and the id itself) gives the manifest's checkpoint_id;
- ``tamper``: a copy of the base with one byte of one array changed is refused by ``qlm.load``, with an error that
  names the sha256 (or checkpoint id) mismatch;
- ``roundtrip:composed``: the composed checkpoint's sections, read back through the API, written again onto its base
  with the same created time, provenance and dependencies (``qlm.write_sections``): the same checkpoint id and every
  file byte-identical;
- ``published:<name>``: a published checkpoint already in the local cache (``$QLM_HOME`` or ~/.cache/qlm), opened
  offline (nothing is downloaded): its id equals the registry's checkpoint_id, and its file hashes as above. Skipped,
  with the reason, when not cached;
- ``composed-refused``: the base model loader (``qlm.BlockModel``) refuses a composed checkpoint unless
  ``base_only=True`` (the loader must not run the base alone and silently ignore the composition).
"""
import argparse, hashlib, inspect, json, os, shutil, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--composed", required=True)
ap.add_argument("--published", default="bc,fr")
ap.add_argument("--registry", default=os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints.json"))
args = ap.parse_args()

os.environ["QLM_OFFLINE"] = "1"  # never download
import qlm  # noqa: E402

CHECKS = []


def record(name, status, numbers=None, reason=None):
    CHECKS.append({"name": name, "status": status, "numbers": numbers or {}, "reason": reason})
    print(f"{status.upper():4} {name}" + (f": {reason}" if reason else "") + (f" {json.dumps(numbers)}" if numbers else ""),
          flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def listed_files(path):
    man = json.load(open(os.path.join(path, "manifest.json")))
    files = {man["vocab"]["file"]: man["vocab"]["sha256"]}
    for a in man["arrays"].values():
        files[a["file"]] = a["sha256"]
    return man, files


def all_files(path):
    out = {}
    for d, _, fs in os.walk(path):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, path)] = sha(p)
    return out


def check_hashes(name, path, want_id=None):
    label = f"hashes:{name}" if want_id is None else f"published:{name}"
    try:
        man, files = listed_files(path)
        bad = [f for f, h in files.items() if sha(os.path.join(path, f)) != h]
        m = qlm.load(path)
        ok = not bad and m.id == man["checkpoint_id"] and (want_id is None or m.id == want_id)
        record(label, "pass" if ok else "fail",
               {"files": len(files), "mismatched": len(bad), "checkpoint_id": m.id[:16]},
               None if ok else f"mismatched files {bad[:5]}; id {m.id} manifest {man['checkpoint_id']} registry {want_id}")
        return m
    except Exception as e:  # noqa: BLE001
        record(label, "fail", reason=f"{type(e).__name__}: {e}")


def check_tamper(path):
    tmp = tempfile.mkdtemp(prefix="qualify-tamper-")
    try:
        dst = os.path.join(tmp, "ck")
        shutil.copytree(path, dst)
        man, files = listed_files(dst)
        victim = sorted(f for f in files if f.startswith("arrays/"))[0]
        p = os.path.join(dst, victim)
        os.chmod(p, 0o644)
        with open(p, "r+b") as f:
            f.seek(-1, 2)
            b = f.read(1)
            f.seek(-1, 2)
            f.write(bytes([b[0] ^ 1]))
        try:
            qlm.load(dst)
            record("tamper", "fail", reason=f"a copy with one byte of {victim} changed was opened")
        except Exception as e:  # noqa: BLE001
            # refused for the right reason: the engine names the hash mismatch (qlm-format: "<file> (...) does not
            # match its sha256", or the manifest's "does not match its checkpoint id"); any other error (a missing
            # file, a parse error, a bug) is not evidence that tampering is detected
            msg = str(e)
            ok = "does not match its sha256" in msg or "does not match its checkpoint id" in msg
            record("tamper", "pass" if ok else "fail", {"file": victim, "names_mismatch": ok},
                   f"refused: {type(e).__name__}: {msg[:160]}" if ok
                   else f"refused, but not for a hash or id mismatch: {type(e).__name__}: {msg[:200]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_roundtrip(base, composed):
    tmp = tempfile.mkdtemp(prefix="qualify-roundtrip-")
    try:
        c = qlm.load(composed)
        s = c.sections
        man = json.load(open(os.path.join(composed, "manifest.json")))
        prov = man["provenance"]
        if prov.get("sections_base") != qlm.load(base).id:
            record("roundtrip:composed", "skip", reason=f"{composed} is not composed on {base}")
            return
        out = os.path.join(tmp, "rt")
        kw = dict(provenance=prov["sections"], compose=c.composition, dependencies=prov.get("dependencies"))
        if "spell" in s.composition:
            kw["spell_text"] = man["config"]["spell"]["text"]
        for k in ("readout_refit", "story_read", "interaction"):
            if k in s.model_sections:
                kw[k] = getattr(s, k)()
        if s.story_params is not None:
            kw["story_params"] = s.story_params() if callable(s.story_params) else s.story_params
        if "numeric_read" in s.composition:
            kw["read_policy"] = s.read_policy()
        cid = qlm.write_sections(base, out, man["created"], **kw)
        a, b = all_files(composed), all_files(out)
        diff = sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f))
        ok = cid == c.id and not diff
        record("roundtrip:composed", "pass" if ok else "fail",
               {"files": len(a), "differing": len(diff), "checkpoint_id": cid[:16]},
               None if ok else f"rewritten id {cid} vs {c.id}; differing files {diff[:8]}")
    except Exception as e:  # noqa: BLE001
        record("roundtrip:composed", "fail", reason=f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_refusal(composed):
    has_kw = "base_only" in (getattr(qlm.BlockModel, "__text_signature__", None) or "")
    try:
        qlm.BlockModel(composed)
        record("composed-refused", "fail", {"base_only_supported": has_kw},
               "qlm.BlockModel opened a composed checkpoint without base_only (the composition would be silently "
               "ignored); base_only is not in this build (PR #67, 77294ac on engine/repro-fixes, is not merged)"
               if not has_kw else "qlm.BlockModel opened a composed checkpoint without base_only")
        return
    except ValueError as e:
        refused = str(e)
    try:
        b = qlm.BlockModel(composed, base_only=True)
        ok = "base_only" in refused
        record("composed-refused", "pass" if ok else "fail", {"base_only_supported": True},
               f"refused without base_only ({refused[:120]}); base_only=True opens {b.id[:12]}")
    except Exception as e:  # noqa: BLE001
        record("composed-refused", "fail", reason=f"refused ({refused[:120]}), but base_only=True failed: {e}")


check_hashes("base", args.base)
check_hashes("composed", args.composed)
check_tamper(args.base)
check_roundtrip(args.base, args.composed)
reg = json.load(open(args.registry))["checkpoints"]
cache = os.environ.get("QLM_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "qlm")
for name in [n for n in args.published.split(",") if n]:
    path = os.path.join(cache, name)
    if not os.path.isdir(path):
        record(f"published:{name}", "skip", reason=f"not in the local cache {path}; offline, nothing is downloaded")
        continue
    check_hashes(name, path, reg[name]["checkpoint_id"])
check_refusal(args.composed)

print("QUALIFY_JSON " + json.dumps({"checks": CHECKS}), flush=True)
sys.exit(1 if any(c["status"] == "fail" for c in CHECKS) else 0)
