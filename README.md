# Financial-RAG

## Folders

- `.claude/` – Claude Code plans, decision log and local settings (not committed)
- `.data/` – real documents, parsed output and the gold set (not committed)
- `.github/` – CI/CD workflows and GitHub repository settings
- `.tmp/` – scratch files (not committed)
- `.venv/` – virtual environment managed by uv (not committed)
- `_archive/` – old files kept locally but no longer used (not committed)
- `conf/` – `config.yaml` with the tuning values shared by every machine
- `deploy/` – Dockerfile and Kubernetes manifests (Kustomize base with CPU and GPU overlays)
- `docs/` – guides for evaluation, Kubernetes and deployment
- `evals/` – test sets for the evaluation runner
- `migrations/` – Alembic database migrations
- `parser/` – existing Docling table parser, to be moved into `src/financial_rag/ingestion/parsing/`
- `reference_data/` – concept list with its hierarchy
- `scripts/` – one-off helper scripts
- `src/` – the `financial_rag` Python package
- `tests/` – unit tests, integration tests and synthetic test fixtures

## Configuration

Settings come from three files, each with one job:

- `conf/config.yaml` – tuning values that are the same on every machine and never secret (committed).
- `.env` – values that differ per machine, including passwords and keys (never committed).
- `src/financial_rag/config.py` – the types of all settings. There are no defaults, so a missing or wrong value stops the program at startup.

Environment variables win over `.env`, and `.env` wins over `config.yaml`. A double underscore reaches into a section of `config.yaml`: `LOGGING__LEVEL=debug` overrides `logging.level`.

To see the merged result, with secrets masked:

```bash
uv run financial-rag config show
```

| Variable | Meaning | Example |
| --- | --- | --- |
| `CONFIG_FILE` | Path to the YAML file, relative to the working directory. Environment only, not `.env`. | `conf/config.yaml` |
| `LOGGING__LEVEL` | Overrides `logging.level`: `debug`, `info`, `warning`, `error` or `critical` | `debug` |
| `LOGGING__FORMAT` | Overrides `logging.format`: `json` for one JSON object per line, `text` for readable lines | `text` |
