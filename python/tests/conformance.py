"""Exercise the installed ordinary wheel, CLI, RPC and HTTP through public surfaces."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
import qlm

if not __debug__:
    sys.exit("assertions are required")
binary = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parents[2]
data = root/"examples/data"
limits = dict(max_stories=10000, max_tokens=3000000, max_steps=32, max_evidence=32)
bounds = [arg for k, v in limits.items() for arg in ("--"+k.replace("_", "-"), str(v))]


def cli(*args, ok=True):
    p = subprocess.run([binary, *args, *bounds], timeout=60, capture_output=True)
    assert (p.returncode == 0) == ok, (args, p.stderr[:512])
    if ok:
        return json.loads(p.stdout)


def refuse(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected refusal")


def fetch(base, url, params=None):
    body = None if params is None else json.dumps(params).encode()
    req = urllib.request.Request(base+url, data=body, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)


def check(db):
    docs = (data/"lesson.txt").read_text().splitlines()
    fitted = cli("fit", db, "--input", data/"lesson.txt")
    assert fitted == qlm.train(str(db)+".python", docs, limits=limits)
    pin = fitted["result"]["pin"]
    loc = f"{db}@{pin}"
    model = qlm.load(loc, limits=limits)
    assert model.info() == cli("info", loc)
    version = subprocess.check_output([binary, "--version"], text=True, timeout=10).strip()
    assert version == "qlm "+model.info()["result"]["version"]
    training = fitted["result"]["training"]
    assert training == {"foundation_version": fitted["result"]["version"],
                        "first_address_rule": "prefix-frequency-v1"}
    assert "training" not in model.info()["result"]
    greedy_row = model.generate("Jo has a", steps=6)["result"]
    assert greedy_row["row_pin"] == greedy_row["steps"][0]["row_pin"] == model.predict("Jo has a")["result"]["row_pin"]
    assert model.info()["result"]["capabilities"]["instruction_tuned"] is False
    assert model.info()["result"]["capabilities"]["evidence_version"] == 2
    probe = dict(prompt="Jo has a blue kite . Jo has a", steps=0,
                 evidence_offset=100, evidence_limit=32)
    traced = model.generate(**probe)
    assert traced == cli("run", loc, "--prompt", probe["prompt"], "--steps", "0",
                         "--offset", "100", "--limit", "32")
    evidence = traced["result"]["evidence"]
    assert (evidence["total"], evidence["matched"], evidence["admitted"], evidence["excluded"]) == (153, 153, 152, 1)
    assert [s["excluded"] for s in evidence["stages"]] == [1, 0, 0]
    assert [(w["definition"], w["admitted"]) for w in evidence["items"]
            if w["scope"] == "prompt"] == [(101, False), (102, True)]
    prompt = "Once upon a time"
    params = dict(prompt=prompt, steps=6, seed=7, evidence_offset=0, evidence_limit=32)
    run = model.generate(**params)
    flags = ["--prompt", prompt, "--steps", "6", "--seed", "7"]
    assert run == cli("generate", loc, *flags) == cli("run", loc, *flags)
    chat = model.chat(prompt, history=[], steps=6, seed=7, limit=32)
    assert chat == cli("chat", loc, *flags)
    receipt = chat["result"]
    record = json.loads(receipt["record"])
    assert record["prediction"] == run["result"] and record["context"] == prompt
    # Use an actual continuation, even on a lesson where the story starter draws UNK.
    first = model.chat("Jo has a", history=[], steps=3, limit=4)["result"]
    answer = json.loads(first["record"])["prediction"]["continuation"]
    assert answer
    earlier = dict(user="Jo has a", assistant=answer, checkpoint_id=pin, sha256=first["sha256"])
    history = [earlier]
    current = "  Jo likes\n\nJo has a"
    context = "Jo has a " + answer + " " + current
    nxt = model.chat(current, history=history, steps=3, seed=9, limit=32)["result"]
    turn = json.loads(nxt["record"])
    assert turn["context"] == context
    assert turn["prediction"] == model.generate(context, steps=3, seed=9, evidence_limit=32)["result"]
    history_file = db.parent/"history.json"
    history_file.write_text(json.dumps(history), encoding="utf-8")
    assert nxt == cli("chat", loc, "--prompt", current, "--history", history_file,
                      "--steps", "3", "--seed", "9")["result"]
    plain = model.chat(current, history=[], steps=3, seed=9, limit=32)["result"]
    assert json.loads(plain["record"])["context"] == current
    assert json.loads(plain["record"])["prediction"] == cli(
        "generate",loc,"--prompt",current,"--steps","3","--seed","9")["result"]
    refuse(lambda: model.chat(current, history=[earlier]*33, steps=1))
    assert model.info()["result"]["pin"] == pin
    assert model.call("experiment.verify", **receipt)["result"]["verified"]
    refuse(lambda: model.call("experiment.verify", **dict(receipt, sha256="bad")))
    greedy = model.chat("Jo has a", history=[], steps=5)["result"]
    steps = json.loads(greedy["record"])["prediction"]["steps"]
    assert len(steps) >= 2
    for i, step in enumerate(steps):
        row = model.call("experiment.step", receipt=greedy, index=i, offset=0, limit=32)
        assert row["result"]["prediction"]["row_pin"] == step["row_pin"]
    assert model.predict("Jo has a", evidence_limit=32) == cli(
        "run", loc, "--prompt", "Jo has a", "--steps", "0")
    cli("run", loc, *flags, "--limit", "33", ok=False)
    refuse(lambda: model.generate(**dict(params, evidence_limit=33)))
    cli("evaluate", loc, "--input", data/"held.txt", "--suite", "lt94", ok=False)
    refuse(lambda: model.evaluate(docs, suite="lt94"))
    embedded = {}
    for suite, case_id in [("foundation.lt.v1","LT-001"), ("foundation.cap.v1","C001"),
                           ("foundation.arithmetic.v1","1dc-8")]:
        selected = dict(suite=suite, case_id=case_id)
        got = model.evaluate(**selected)
        assert got == cli("evaluate", loc, "--suite", suite, "--case-id", case_id)
        row = got["result"]["cases"][0]
        assert row["row_pin"] == model.predict(row["prompt"])["result"]["row_pin"]
        assert row["actual"] == model.generate(row["prompt"],steps=got["result"]["steps"])["result"]["continuation"]
        embedded[suite] = (selected, got)
        refuse(lambda: model.evaluate(docs, **selected))
        cli("evaluate", loc, "--suite", suite, "--case-id", "bad", ok=False)
    cases = (data/"held.txt").read_text().splitlines()
    panel = model.evaluate(cases)["result"]
    assert panel == cli("evaluate", loc, "--input", data/"held.txt")["result"]
    assert model.call("benchmark.compare",left=panel,right=panel)["result"]["unchanged"] == panel["targets"]
    line, slot = panel["positions"][0][0][:2]
    drill = dict(report=panel, stories=cases, story=0, line=line, slot=slot, offset=0, limit=4)
    inspected = model.call("benchmark.position", **drill)
    actual = inspected["result"]
    assert actual["prediction"] == model.predict(actual["prompt"], evidence_limit=4)["result"]
    assert actual["mass"] == actual["prediction"]["mass"][actual["outcome"]]
    refuse(lambda: model.call("benchmark.position", **dict(drill,stories=cases[1:])))
    learning = model.call("model.learning")["result"]
    assert learning["pin"] == pin and learning["reused_programs"] is None
    assert model.call("model.resources")["result"]["total_bytes"] >= db.stat().st_size
    altered = model.evaluate(cases[1:])["result"]
    refuse(lambda: model.call("benchmark.compare",left=panel,right=altered))
    cap = dict(level="RESEARCH", experiment="e", request="p", max_events=64, max_bytes=262144, every=1)
    captured = model.generate(**probe, capture=cap)
    assert captured["result"] == traced["result"]
    trace = captured["telemetry"]
    assert [trace["work"][key] for key in ("matched", "admitted", "excluded")] == [153, 152, 1]
    assert [e["data"] for e in trace["events"] if e["kind"] == "witness"] == evidence["items"]
    observed = model.generate(**params, capture=cap)
    assert observed["result"] == run["result"]
    trace = db.parent/"trace.json"
    disk = cli("run", loc, *flags, "--trace", trace, "--capture", json.dumps(cap))
    assert disk["telemetry"] == json.loads(trace.read_bytes())
    with subprocess.Popen([binary,"rpc",loc,*bounds], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as rpc:
        def send(op,p,ident=1):
            rpc.stdin.write((json.dumps(dict(jsonrpc="2.0",id=ident,method=op,params=p))+"\n").encode())
            rpc.stdin.flush()
        def read():
            return json.loads(rpc.stdout.readline())
        send("model.run",probe)
        assert read()["result"] == traced
        send("benchmark.position",drill)
        assert read()["result"] == inspected
        send("model.learning",{})
        assert read()["result"]["result"] == learning
        for selected, got in embedded.values():
            send("model.evaluate", selected)
            assert read()["result"] == got
        send("model.run",params)
        assert read()["result"] == run
        send("observation.verify",dict(telemetry=disk["telemetry"],input=params))
        assert read()["result"]["result"]["verified"]
        for saved in (receipt, first, nxt):
            send("experiment.verify", saved)
            assert read()["result"]["result"]["verified"]
        send("experiment.turn", json.loads(nxt["record"])["request"])
        assert read()["result"]["result"] == nxt
        send("model.run",dict(params,evidence_limit=33))
        assert read()["error"]["code"] == -32602
        send("model.evaluate",dict(stories=cases*500),2)
        send("$/cancelRequest",dict(id=2),None)
        assert read()["error"]["code"] == -32800
        send("model.run",params,3)
        assert read()["result"] == run
        rpc.stdin.close()
        rpc.wait(timeout=20)
    if "--skip-http" not in sys.argv:
        server = subprocess.Popen([binary,"serve",loc,*bounds,"--port","0"], stderr=subprocess.PIPE)
        try:
            addr = server.stderr.readline().decode().strip()
            assert addr.startswith("Listening on 127.0.0.1:"), addr
            base = "http://"+addr.split()[-1]
            assert fetch(base, "/qlm/v1/run",probe) == traced
            assert fetch(base, "/qlm/v1/run",params) == run
            for route, p in [
                ("completions",dict(prompt=prompt,max_tokens=6)),
                ("chat/completions",dict(messages=[dict(role="user",content=prompt)],max_tokens=6)),
                ("responses",dict(input=prompt,max_output_tokens=6))]:
                result=fetch(base,"/v1/"+route,dict(p,model=pin,seed=7))
                assert result["qlm_stop"] == run["result"]["stop"]
                if route == "responses":
                    text = result["output"][0]["content"][0]["text"]
                elif route == "chat/completions":
                    text = result["choices"][0]["message"]["content"]
                else:
                    text = result["choices"][0]["text"]
                assert text == run["result"]["continuation"]
        finally:
            server.terminate()
            server.wait(timeout=20)
    child = model.append((data/"append.txt").read_text().splitlines())["result"]
    assert child["stories"] == 120 and child["parent"] == pin
    assert child["training"] == training and child["pin"] != pin
    assert child == cli("append", str(db)+".python@"+pin, "--input", data/"append.txt")["result"]
    newer = model.evaluate(cases)["result"]
    points = [dict(report=panel,learning=learning),
              dict(report=newer,learning=model.call("model.learning")["result"])]
    assert model.call("benchmark.curve",points=points)["result"]["points"][1]["stories"] == 120
    refuse(lambda: model.call("benchmark.position", **drill))
    observed_pair = model.call("experiment.evidence", previous_pin=pin, prompt=prompt,
                               outcome=0, limit=32)["result"]
    assert observed_pair["left"]["pin"] == pin and observed_pair["right"]["pin"] == newer["pin"]
    assert observed_pair["pre_payload_reference"] is None and observed_pair["causal_effect"] is None
    cli("append",loc,"--input",data/"append.txt",ok=False)
    assert cli("generate",loc,*flags)==run
    print("Public conformance passed", pin, "HTTP", "--skip-http" not in sys.argv)


with tempfile.TemporaryDirectory() as directory:
    check(Path(directory)/"model.db")
