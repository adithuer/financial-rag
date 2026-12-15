.PHONY: install fmt lint typecheck test test-integration check up down db-shell models fixtures image-cpu image-gpu

# The app image's tag is financial-rag:$(VERSION)-cpu or -gpu.
VERSION ?= dev

# GPU=1 adds compose.gpu.yaml, for example: GPU=1 make up
COMPOSE := docker compose$(if $(GPU), -f compose.yaml -f compose.gpu.yaml)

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

# Render the test PDFs from tests/fixtures/source/; WeasyPrint is in its own group.
fixtures:
	uv run --group fixtures python scripts/make_fixtures.py

up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down

db-shell:
	$(COMPOSE) exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

# The only target that needs internet access: download every model once,
# then restart the services offline.
models:
	uv run docling-tools models download layout tableformer -o "$$(uv run python -c 'from financial_rag.config import Settings; print(Settings().docling_models)')"
	OFFLINE=false $(COMPOSE) up -d --wait
	$(COMPOSE) exec ollama ollama pull "$$(uv run python -c 'from financial_rag.config import Settings; print(Settings().llm.model)')"
	$(COMPOSE) up -d --wait

image-cpu:
	docker build -f deploy/docker/Dockerfile --build-arg TORCH=cpu -t financial-rag:$(VERSION)-cpu .

image-gpu:
	docker build -f deploy/docker/Dockerfile --build-arg TORCH=cu132 -t financial-rag:$(VERSION)-gpu .
