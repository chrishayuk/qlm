PY := .venv/bin/python
RESEARCH ?= ../esoteric/q-lm
export QLM_RESEARCH := $(abspath $(RESEARCH))

.PHONY: build cli test test-py test-py-unit test-py-registry parity bench bench-py bench-block check watch qualify

build:            ## build and install the Python extension into .venv
	cd crates/qlm-python && VIRTUAL_ENV=$(abspath .venv) PATH=$(abspath .venv)/bin:$$PATH maturin develop --release

cli:              ## build the qlm binary (release) that the Python tests' model fit runs (python/tests/native_fixture.py)
	cargo build --release --locked -p qlm-cli

test:             ## Rust unit tests
	cargo test --release

# Self-contained Python tests: the ones CI runs (.github/workflows/python.yml). They need no research
# data and no published checkpoint: the model they run is a small native (format 3) model the Rust CLI
# fits from a tiny corpus the tests write (`qlm fit`, python/tests/native_fixture.py; target cli). The
# download and registry checks are test-py-registry, below.
# Every other test in python/tests is excluded from CI, because it needs data that is not in any public
# repository or release:
#   test_block_parity                        q-lm research code, data/ts and its embeddings (fits a block)
#   test_text_layer                          the published checkpoint bc and local TinyStories
test-py: build cli  ## the self-contained Python tests (as CI runs them)
	$(PY) -m pytest -q python/tests/test_package_layout.py python/tests/test_capability.py python/tests/test_promote.py python/tests/test_acquire.py python/tests/test_modes.py python/tests/test_effects.py python/tests/test_trace.py
	$(PY) python/tests/test_session_ids.py
	$(PY) python/tests/test_composed_load.py
	$(PY) python/tests/test_array_layout.py
	$(PY) python/tests/test_graph_view.py
	$(PY) python/tests/test_native_write.py
	$(PY) python/tests/test_api.py
	$(PY) python/tests/test_identity.py
	$(PY) python/tests/test_token_graph.py
	$(PY) python/tests/test_story_features.py
	$(PY) python/tests/test_embed_fit.py
	$(PY) python/tests/test_relevance_fit.py

# Download and registry integration, kept apart from the engine tests above: the published checkpoint bc downloaded
# from the catalogue (checkpoints.json) and verified into QLM_HOME, an offline load of an uncached published model
# refused, and the checks that need a published format 2 checkpoint (test_api.py --published: the attention video's
# pinned numbers on bc; test_composed_load.py --published: the spell, capability library and capability address
# sections written onto bc, which a format 3 checkpoint cannot hold yet). CI does not run it for now: the current
# catalogue's bc and fr are historical format 2 models, and fr no longer loads (its role blocks were deleted); DEL4
# native 1 is to be published separately, with its own download qualification.
QLM_HOME_TEST ?= $(abspath target/qlm-home)

test-py-registry: build  ## the download and registry checks against the published catalogue (not run by CI)
	QLM_HOME=$(QLM_HOME_TEST) $(PY) python/tests/test_api.py --published
	QLM_HOME=$(QLM_HOME_TEST) $(PY) python/tests/test_composed_load.py --published

test-py-unit: build  ## the Python package's self-contained tests (layout, typed state, addressing, capabilities) and test_api.py
	$(PY) -m pytest -q python/tests/test_package_layout.py python/tests/test_capability.py
	$(PY) python/tests/test_api.py

parity: build     ## the embedding-native block against q-lm/v6/fblock.py and v6/t2r1.py (F1 and F3)
	$(PY) python/tests/test_block_parity.py

bench:            ## criterion microbenchmarks on synthetic stories (load average printed first)
	@sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg
	cargo bench -p qlm-block

bench-py: build   ## engine against the reference on real data; JSON in bench/results/
	$(PY) python/bench/bench_engine.py
	$(PY) python/bench/bench_block.py --arm F3

bench-block: build   ## the block against the reference on real data (evaluation, T2's measurement, readout objective)
	$(PY) python/bench/bench_block.py --arm F1
	$(PY) python/bench/bench_block.py --arm F3

check:            ## format and lint
	cargo fmt --check && cargo clippy --release --all-targets -- -D warnings

qualify: check test test-py  ## format, lint, Rust and Python tests and the architecture rules; tests/release/README.md has the recorded predictions
	$(PY) -B scripts/architecture/invariants.py
	$(PY) -B scripts/architecture/knotrail_boundary.py
	$(PY) -B scripts/architecture/public_api.py

watch:            ## watch a run from outside: make watch RUN=path/to/run
	python3 python/bin/qlm_watch.py $(RUN)
