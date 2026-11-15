.PHONY: install fmt lint typecheck test test-integration check

install:
	uv sync --locked
	uv run pre-commit install

fmt:
	uv run ruff check --fix
	uv run ruff format

lint:
	uv run ruff check
	uv run ruff format --check

typecheck:
	uv run mypy

test:
	uv run pytest -m "not integration and not llm"

test-integration:
	uv run pytest -m integration

check: lint typecheck test
