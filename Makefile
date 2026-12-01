.PHONY: sync build-triton build-ext fmt lint test test-gpu conformance bench wheel check-wheel env

export UV_SYSTEM_CERTS := 1

# --inexact: keep the source-built Triton wheel, which uv does not manage.
sync:
	uv sync --inexact

build-triton:
	scripts/build_triton.sh

# mtl_triton._C, against the Triton that build-triton built.
build-ext:
	scripts/build_ext.sh

fmt:
	uv run --inexact ruff format .
	uv run --inexact ruff check --fix .

lint:
	uv run --inexact ruff format --check .
	uv run --inexact ruff check .
	uv run --inexact mypy

# Host and compile tiers; the gpu tier runs only on a Mac with a Metal GPU.
test:
	uv run --inexact pytest -m "not gpu"

# All three tiers; must pass before any result file is committed.
test-gpu:
	uv run --inexact pytest

# Triton's language tests on the GPU (about 12 minutes), then the generated
# summary, conformance/README.md.
conformance:
	uv run --inexact python scripts/conformance.py
	uv run --inexact python scripts/conformance_report.py

# The roofline, kernel, matmul and kvkernels benchmarks into results/, then
# results/README.md.
bench:
	uv run --inexact python benchmarks/roofline.py --out results/roofline-$(TODAY).json
	uv run --inexact python benchmarks/kernels.py --out results/kernels-$(TODAY).json
	uv run --inexact python benchmarks/matmul.py --out results/matmul-$(TODAY).json
	uv run --inexact python benchmarks/kvkernels_ops.py --out results/kvkernels-$(TODAY).json
	uv run --inexact python benchmarks/report.py

TODAY := $(shell date +%F)

# The release wheel (tagged cp312-abi3-macosx_26_0_arm64) into dist/, from the
# extension that build-ext built.
wheel: build-ext
	rm -rf dist
	uv build --wheel -o dist

# The full test suite against the wheel in clean venvs, one per supported
# torch; must pass before a wheel is published.
check-wheel:
	scripts/check_wheel.sh

env:
	uv run --inexact python scripts/env_report.py
