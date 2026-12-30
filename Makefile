PY := .venv/bin/python
.PHONY: build cli test test-py check qualify
cli:
	cargo build --release --locked -p qlm-cli
build:
	.venv/bin/maturin build --release --locked --manifest-path crates/qlm-python/Cargo.toml --out .venv/wheels
	$(PY) -m pip install --force-reinstall .venv/wheels/qlm_engine-*.whl
test:
	cargo test --release --workspace --locked
test-py: cli build
	$(PY) -B python/tests/conformance.py target/release/qlm
check:
	cargo fmt --all --check
	cargo clippy --workspace --release --locked --all-targets -- -D warnings
	python3 -B -m unittest discover -s scripts/architecture
	python3 -B scripts/architecture/knotrail_boundary.py
	python3 -B scripts/architecture/public_api.py
qualify: check test test-py
	bash scripts/smoke.sh target/release/qlm
	$(PY) -B scripts/verify_docs.py
