PY := .venv/bin/python
RESEARCH ?= ../esoteric/q-lm
export QLM_RESEARCH := $(abspath $(RESEARCH))

.PHONY: build test parity bench bench-py check watch

build:            ## build and install the Python extension into .venv
	cd crates/qlm-python && VIRTUAL_ENV=$(abspath .venv) PATH=$(abspath .venv)/bin:$$PATH maturin develop --release

test:             ## Rust unit tests
	cargo test --release

parity: build     ## engine against the Python reference (graph bit-identical; HMM to 1e-12)
	$(PY) python/tests/test_parity.py
	$(PY) python/tests/test_hmm_parity.py

bench:            ## criterion microbenchmarks on synthetic stories (load average printed first)
	@sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg
	cargo bench -p qlm-graph

bench-py: build   ## engine against the reference on real data; JSON in bench/results/
	$(PY) python/bench/bench_engine.py

check:            ## format and lint
	cargo fmt --check && cargo clippy --release -- -D warnings

watch:            ## watch a run from outside: make watch RUN=path/to/run
	python3 python/bin/qlm_watch.py $(RUN)
