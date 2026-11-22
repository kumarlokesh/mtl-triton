.PHONY: sync build-triton build-ext fmt lint test test-gpu env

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

env:
	uv run --inexact python scripts/env_report.py
