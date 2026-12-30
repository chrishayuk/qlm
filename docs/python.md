# Native Python wheel

Use Python 3.11 or later with stable Rust. Build from the integration checkout.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install maturin
.venv/bin/maturin build --release --locked -m crates/qlm-python/Cargo.toml --out .venv/wheels
.venv/bin/python -m pip install .venv/wheels/qlm_engine-*.whl
.venv/bin/python python/examples/observe.py
cargo build --locked --release -p qlm-cli
.venv/bin/python -B python/tests/conformance.py target/release/qlm
```

`qlm.train(path, stories, limits=...)` creates a new model. Use `qlm.load("path@pin", limits=...)` to select an immutable parent. Methods include info, predict, generate, chat, evaluate, append and authority. The optional capture dictionary has the [public observation fields](telemetry.md). The result of predict always contains the full Foundation distribution. For the remaining [public methods](api.md) use `model.call(method, **params)`. For discovery use `qlm.catalogue()`.

The wheel depends only on the public Rust facade for model operations. Python translates JSON and exceptions. The historical component bindings, NumPy dependency and component tests remain archived under `legacy/qlm-final`. They have no loader here. Long calls release the GIL. Use stdio RPC for active cancellation.

The same [investigation methods](runtime-wave2.md) are available through `model.call`. For example, `model.call("model.resources")["result"]["total_bytes"]` includes the repository’s registered packs. For an external panel use `model.call("model.evaluate", suite=protocol, fixture=path.read_bytes().decode("utf-8"))` to preserve the original line endings.

For a frozen prompt use `model.evaluate(suite="foundation.lt.v1", case_id="LT-001")`. Omit the case ID for the complete panel. Supply no stories for [embedded panels](cli.md#embedded-panels). Store the exact inner result for `model.call("benchmark.compare", left=first, right=second)`.
