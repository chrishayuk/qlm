PY := .venv/bin/python

.PHONY: build cli test test-py bench check qualify

build:            ## build and install the Python extension into .venv
	cd crates/qlm-python && VIRTUAL_ENV=$(abspath .venv) PATH=$(abspath .venv)/bin:$$PATH maturin develop --release

cli:              ## build the binaries (release) the Python tests run: qlm (native_fixture.py fits the model) and qlm-synth (test_acquire.py)
	cargo build --release --locked -p qlm-cli -p qlm-synth

test:             ## Rust unit tests
	cargo test --release

# The Python tests, as CI runs them (.github/workflows/python.yml). The model they run is a small one that the Rust CLI
# fits from a tiny corpus the tests write (`qlm fit`, python/tests/native_fixture.py; target cli).
test-py: build cli  ## the Python tests
	$(PY) -m pytest -q python/tests/test_package_layout.py python/tests/test_capability.py python/tests/test_promote.py python/tests/test_acquire.py python/tests/test_modes.py python/tests/test_effects.py python/tests/test_trace.py python/tests/test_position_evidence.py python/tests/test_saved.py python/tests/test_front_page.py
	$(PY) python/tests/test_session_ids.py
	$(PY) python/tests/test_composed_load.py
	$(PY) python/tests/test_array_layout.py
	$(PY) python/tests/test_graph_view.py
	$(PY) python/tests/test_api.py
	$(PY) python/tests/test_identity.py
	$(PY) python/tests/test_token_graph.py
	$(PY) python/tests/test_text_layer.py
	$(PY) python/tests/test_story_features.py
	$(PY) python/tests/test_embed_fit.py
	$(PY) python/tests/test_relevance_fit.py

bench:            ## criterion microbenchmarks on synthetic stories (load average printed first)
	@sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg
	cargo bench -p qlm-block

check:            ## format and lint
	cargo fmt --check && cargo clippy --release --all-targets -- -D warnings

qualify: check test test-py  ## format, lint, Rust and Python tests and the architecture rules; tests/release/README.md has the recorded predictions
	$(PY) -B scripts/architecture/invariants.py
	$(PY) -B scripts/architecture/knotrail_boundary.py
	$(PY) -B scripts/architecture/public_api.py

