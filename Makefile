PY := .venv/bin/python
RESEARCH ?= ../esoteric/q-lm
ARCH ?= ../esoteric/q-lm-arch
export QLM_RESEARCH := $(abspath $(RESEARCH))

.PHONY: build test parity parity-block parity-arch sections sections-nr7 parity-checkpoint parity-sections bench bench-py bench-block check watch

build:            ## build and install the Python extension into .venv
	cd crates/qlm-python && VIRTUAL_ENV=$(abspath .venv) PATH=$(abspath .venv)/bin:$$PATH maturin develop --release

test:             ## Rust unit tests
	cargo test --release

parity: build     ## engine against the Python reference (graph bit-identical; HMM to 1e-12)
	$(PY) python/tests/test_parity.py
	$(PY) python/tests/test_hmm_parity.py
	$(PY) python/tests/test_block_parity.py
	$(PY) python/tests/test_native_state.py
	$(PY) python/tests/test_story.py

parity-block: build  ## the embedding-native block against q-lm/v6/fblock.py and v6/t2r1.py (F1 and F3)
	$(PY) python/tests/test_block_parity.py

parity-arch: build  ## the ported ARCH mechanisms against q-lm-arch (tables, fixtures, held-out bits)
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_exact_memory.py
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_slot_state.py
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_span_copy.py
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_spell.py
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_compose.py
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_compute.py
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_compose_nr7.py

SECTIONS_OUT ?= target-ckpt/ov-st-mix4em

sections: build   ## write the sections of the frozen candidate ov-st-mix4em onto its base checkpoint (SECTIONS_OUT), verified
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/bin/qlm_write_sections.py $(SECTIONS_OUT)

NR7_OUT ?= target-ckpt/nr7-em

sections-nr7: build  ## the complete nr7-em checkpoint (composition, numeric read, read policy) onto its base (NR7_OUT), verified
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/bin/qlm_write_sections.py $(NR7_OUT) --spec docs/tables/explore/candidates/nr7-em.json

parity-checkpoint: build  ## that checkpoint alone (python -I, sandbox, audit hook) against the research-built composition
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_compose_checkpoint.py $(NR7_OUT)

parity-sections: build  ## that checkpoint: backward compatibility, encode/decode parity, the candidate composed from its sections
	QLM_ARCH=$(abspath $(ARCH)) QEXP_LOG=- $(PY) python/tests/test_sections.py $(SECTIONS_OUT)

bench:            ## criterion microbenchmarks on synthetic stories (load average printed first)
	@sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg
	cargo bench -p qlm-wgraph -p qlm-block

bench-py: build   ## engine against the reference on real data; JSON in bench/results/
	$(PY) python/bench/bench_engine.py
	$(PY) python/bench/bench_block.py --arm F3

bench-block: build   ## the block against the reference on real data (evaluation, T2's measurement, readout objective)
	$(PY) python/bench/bench_block.py --arm F1
	$(PY) python/bench/bench_block.py --arm F3

check:            ## format and lint
	cargo fmt --check && cargo clippy --release --all-targets -- -D warnings

watch:            ## watch a run from outside: make watch RUN=path/to/run
	python3 python/bin/qlm_watch.py $(RUN)
