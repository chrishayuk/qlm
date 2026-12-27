PY := .venv/bin/python
RESEARCH ?= ../esoteric/q-lm
# the q-lm-arch checkout (another repository): no default; give ARCH=... or set QLM_ARCH for the targets that read it
ARCH ?= $(QLM_ARCH)
ARCH_DIR = $(if $(ARCH),$(abspath $(ARCH)),$(error ARCH is not set: make TARGET ARCH=<q-lm-arch checkout> (or export QLM_ARCH)))
export QLM_RESEARCH := $(abspath $(RESEARCH))

.PHONY: build cli test test-py test-py-unit test-py-registry parity parity-block parity-arch sections sections-nr7 parity-checkpoint parity-sections bench bench-py bench-block check watch qualify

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
#   test_parity                              q-lm research code and its TinyStories data (data/ts, not in git)
#   test_block_parity                        q-lm research code, data/ts and its embeddings (fits a block)
#   test_story                               q-lm research code, data/ts and the research checkpoint
#                                            ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR (and runs/explore fits)
#   test_exact_memory, test_slot_state,      the q-lm-arch research repository (candidate specs, fixtures, data;
#   test_spell, test_compose,                not public)
#   test_compute, test_compose_nr7
#   test_sections, test_compose_checkpoint   verified Rust fixtures (make sections-nr7, then make sections)
test-py: build cli  ## the self-contained Python tests (as CI runs them)
	$(PY) -m pytest -q python/tests/test_package_layout.py python/tests/test_transitional_quarantine.py python/tests/test_graph_state.py python/tests/test_invoke.py python/tests/test_cycle.py python/tests/test_promote.py python/tests/test_capability_address.py python/tests/test_acquire.py python/tests/test_modes.py python/tests/test_dense.py python/tests/test_effects.py python/tests/test_trace.py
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
	$(PY) -m pytest -q python/tests/test_package_layout.py python/tests/test_graph_state.py python/tests/test_dense.py
	$(PY) python/tests/test_api.py

parity: build     ## engine against the Python reference (graph bit-identical)
	$(PY) python/tests/test_parity.py
	$(PY) python/tests/test_block_parity.py
	$(PY) python/tests/test_story.py

parity-block: build  ## the embedding-native block against q-lm/v6/fblock.py and v6/t2r1.py (F1 and F3)
	$(PY) python/tests/test_block_parity.py

SECTION_FIXTURES ?= $(abspath target-ckpt/section-parity)
QLM_SLOT_CHECKPOINTS ?= $(SECTION_FIXTURES)
QLM_SPELL_CHECKPOINT ?= $(SECTION_FIXTURES)/ov-engine

parity-arch: build  ## the ported ARCH mechanisms against q-lm-arch (tables, fixtures, held-out bits)
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- $(PY) python/tests/test_exact_memory.py
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- $(PY) python/tests/test_slot_state.py "$(QLM_SLOT_CHECKPOINTS)"
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- $(PY) python/tests/test_spell.py "$(QLM_SPELL_CHECKPOINT)"
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- $(PY) python/tests/test_compose.py
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- QLM_NR7_NATIVE="$(QLM_NR7_NATIVE)" QLM_SECTIONS="$(SECTIONS_OUT)" $(PY) python/tests/test_compute.py
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- QLM_NR7_NATIVE="$(QLM_NR7_NATIVE)" $(PY) python/tests/test_compose_nr7.py

SECTIONS_OUT ?= $(SECTION_FIXTURES)/ov-st-mix4em

sections:  ## after sections-nr7, isolate historical section fixtures from the verified native checkpoint
	cargo run --release --locked -p qlm-block --example section_fixtures -- "$(QLM_NR7_NATIVE)" "$(SECTION_FIXTURES)" "$(SECTIONS_OUT)"

NR7_OUT ?= target-ckpt/nr7-em
NR7_ARCHIVE ?= ../qlm-archive/experiments/engine-readiness-2026-12-12
NR7_SOURCE ?= $(ARCH_DIR)/safekeep/2026-12-08/native-nr7/nr7-em
QLM_NR7_NATIVE ?= $(abspath $(NR7_OUT))/native
QLM_NR7_REFERENCE ?= $(abspath $(NR7_OUT))/reference

sections-nr7:  ## write the three Rust parity fixtures to a new directory
	mkdir -p "$(dir $(NR7_OUT))"
	cargo run --release --locked -p qlm-block --example nr7_fixture -- "$(NR7_SOURCE)" "$(NR7_ARCHIVE)/r17/templates.json" "$(NR7_ARCHIVE)/selfcontained-15facb9/ckpt" "$(NR7_OUT)"

parity-checkpoint: build  ## independently constructed reference and isolated replay
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- QLM_NR7_NATIVE="$(QLM_NR7_NATIVE)" QLM_NR7_REFERENCE="$(QLM_NR7_REFERENCE)" $(PY) python/tests/test_compose_checkpoint.py "$(NR7_OUT)/policy-only"

parity-sections: build  ## that checkpoint: backward compatibility, encode/decode parity, the candidate composed from its sections
	QLM_ARCH=$(ARCH_DIR) QEXP_LOG=- $(PY) python/tests/test_sections.py "$(SECTIONS_OUT)"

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

qualify:          ## every qualification check (Rust, Python suites, parity, checkpoints, perf vs origin/main, determinism); qualify/summary.json
	scripts/qualify.sh

watch:            ## watch a run from outside: make watch RUN=path/to/run
	python3 python/bin/qlm_watch.py $(RUN)
