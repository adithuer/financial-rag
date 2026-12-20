# Financial-RAG

## Folders

- `.claude/` – Claude Code plans, decision log and local settings (not committed)
- `.data/` – real documents (`archive/`), parsed output (`parsed/`), Docling's model weights (`models/docling/`), public benchmark data (`benchmarks/`), evaluation reports, jobs and each benchmark's parsed output (`eval/`) and the gold set (not committed)
- `.github/` – CI/CD workflows and GitHub repository settings
- `.tmp/` – scratch files (not committed)
- `.venv/` – virtual environment managed by uv (not committed)
- `_archive/` – old files kept locally but no longer used (not committed)
- `conf/` – `config.yaml` with the tuning values shared by every machine, and `eval/` with what differs for each benchmark
- `deploy/` – Dockerfile and Kubernetes manifests (Kustomize base with CPU and GPU overlays)
- `docs/` – guides for evaluation, Kubernetes and deployment
- `evals/` – test sets for the evaluation runner
- `migrations/` – Alembic database migrations
- `reference_data/` – concept list with its hierarchy
- `scripts/` – one-off helper scripts
- `src/` – the `financial_rag` Python package
- `tests/` – unit tests, integration tests and synthetic test fixtures

## Configuration

Settings come from three files, each with one job:

- `conf/config.yaml` – every setting that is not secret (committed).
- `.env` – only the secrets and the variables Docker Compose needs (never committed).
- `src/financial_rag/config.py` – the types of all settings. There are no defaults, so a missing or wrong value stops the program at startup.

The app reaches Postgres at `database.host` and `database.port` from `config.yaml`, with user, password and database name from the `POSTGRES_*` variables below.

Values in `config.yaml` are not overridden by the environment or `.env`. The one exception is `LOGGING_LEVEL`, set in the shell for a single run: `LOGGING_LEVEL=debug uv run financial-rag ...`. For other values on one machine, write a second YAML file with only those values and list it after `config.yaml` in `CONFIG_FILE`. Secrets come from the environment, then from `.env`.

To see the merged result, with secrets masked:

```bash
uv run financial-rag config show
```

| Variable | Meaning | Example |
| --- | --- | --- |
| `CONFIG_FILE` | Path to the YAML file, relative to the working directory. Several files are separated by `:`; later files override earlier ones key by key, as `conf/eval/*.yaml` do for the benchmarks. Environment only, not `.env`. | `conf/config.yaml` or `conf/config.yaml:conf/eval/finqa.yaml` |
| `LOGGING_LEVEL` | Overrides `logging.level` for one run: `debug`, `info`, `warning`, `error` or `critical`. Environment only, not `.env`. | `debug` |
| `POSTGRES_USER` | Database user that Compose creates on the first start; the app connects as this user. In `.env`. | `financial_rag` |
| `POSTGRES_PASSWORD` | Password of that user. In `.env`. | a long random string |
| `POSTGRES_DB` | Database that Compose creates on the first start and the app connects to. In `.env`. | `financial_rag` |
| `WEBUI_SECRET_KEY` | Signs Open WebUI login sessions; keeps users logged in when the container is recreated. In `.env`. | output of `openssl rand -hex 32` |
| `API_KEY` | Bearer token for our API's OpenAI routes; Open WebUI sends it. In `.env`. | output of `openssl rand -hex 32` |

## Database migrations

The tables are defined in `src/financial_rag/db/models.py`, and Alembic migrations in `migrations/versions/` create them. Alembic's settings are in `[tool.alembic]` in `pyproject.toml`; there is no `alembic.ini`, so run it through our command line from the project root, not as `alembic`:

- `uv run financial-rag db upgrade` – apply all migrations (or up to a given revision)
- `uv run financial-rag db downgrade <revision>` – undo migrations, for example `base` for an empty database
- `uv run financial-rag db create` – create the database `postgres_db` names, if it is missing. Compose creates only `POSTGRES_DB`; the benchmark databases from `conf/eval/` need this first.
- `uv run financial-rag db revision -m "message"` – generate a migration from the models; `--empty` for one written by hand. Review every generated file before committing it.

`make test-integration` needs Docker: it starts its own Postgres container (same image as `compose.yaml`) and never touches the Compose database. It also fails when the models and the migrations disagree. Its parsing tests need Docling's models instead (`make models`), and the test with two workers needs both; to leave out every test that needs the models, run `uv run pytest -m "integration and not docling"`.

## Reference data

`reference_data/concepts.yaml` lists the balance sheet line items (Art. 959a CO) with their hierarchy and their labels in German, French and English. Load it after `db upgrade`, and again after every change to the file:

- `uv run financial-rag reference load` – write the concepts and seed their labels into `concept_map` (`--file` for another file). Running it again changes nothing. It never touches mappings set in review, and it stops if a concept in the database is missing from the file.

## Test fixtures

`tests/fixtures/` holds synthetic documents with known correct answers, so tests never need customer data:

- `source/<name>.yaml` – what one fixture shows, with a comment on the case it covers
- `pdfs/<name>.pdf` – the PDF rendered from it
- `expected/<name>.json` – what the pipeline should extract from it: document type, header fields, tables and every fact

After changing a source file, run `make fixtures` and commit the source and its outputs together. It renders with WeasyPrint from the `fixtures` dependency group, which `make install` leaves out. WeasyPrint needs the Pango library from the system (see its [installation guide](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html)), and the PDFs use the DejaVu Sans font. Running it again gives identical files, but another machine with other fonts or library versions can produce different bytes for the same content.

## Evaluation

Public benchmarks (T²-RAGBench, FinQA, FinanceBench and ParseBench) measure each stage. [docs/evaluation.md](docs/evaluation.md) describes downloading them (`financial-rag benchmarks download`), their questions, their own databases and jobs for a GPU cluster.

## Local services

Docker Compose runs the services our code talks to, defined in `compose.yaml`. Our own code runs on the host with `uv run`. Every port is bound to `127.0.0.1` only.

- `make up` – start the services and wait until each one is healthy
- `make down` – stop them; data stays in the named volumes
- `make db-shell` – open `psql` in the Postgres container
- `make models` – download Docling's layout and table models and RapidOCR's models into `docling_models` (about 700 MB), the chosen LLM server's model (`llm.ollama` or `llm.vllm` in `config.yaml`) and the Hugging Face models into the volumes, then restart everything offline. Parsing loads these models only from that folder; it runs OCR only with `parsing.ocr: true`. `financial-rag worker` loads them before it takes its first job, and stops if they are missing. This is the only command that needs internet access; run it once, and again after changing a model. On a GPU machine, run `GPU=1 make models`: the TEI GPU image needs other weight files than the CPU image.

| Service | Port | What it does |
| --- | --- | --- |
| `postgres` | 5432 | PostgreSQL 18 with pgvector |
| `embeddings` | 8081 | Text Embeddings Inference with `BAAI/bge-m3`: `POST /embed` |
| `reranker` | 8082 | Text Embeddings Inference with `BAAI/bge-reranker-v2-m3`: `POST /rerank` |
| `ollama` | 11434 | Ollama, the LLM server, with an OpenAI-compatible API at `/v1` |
| `vllm-server` | 8083 | vLLM instead of Ollama, with `llm.server: vllm`; also at `/v1`. Needs `GPU=1`. |
| `open-webui` | 3000 | Open WebUI, the chat interface. It only talks to our API (step 21), never to Ollama directly. |

Open WebUI stores user accounts and chat histories in its volume, so back it up like the database. The first account registered at `http://localhost:3000` becomes the admin.

`COMPOSE_PROFILES=app make up` also runs our code from the app image: `migrate` applies the migrations and exits, then `api` and `worker` start. They run as your user, so the files the worker writes to `.data/parsed` belong to you, and Open WebUI talks to the `api` service. Without the profile, Open WebUI expects the API on the host (`uv run financial-rag api`); that works with Docker Desktop, but not with Docker Engine on Linux, which doesn't forward `host.docker.internal` to `127.0.0.1`.

The first `make up` downloads the model weights into the volumes, which takes several minutes.

Offline mode covers Open WebUI and vLLM. TEI has no offline switch: it downloads only files missing from its volume, so after `make models` it starts without internet access. Compose doesn't block outbound traffic; in Kubernetes, no pod can reach the internet (see below).

### GPU

By default every service runs on CPU. On a machine with an NVIDIA GPU and the NVIDIA container toolkit, set `GPU=1` on any of the commands above, for example `GPU=1 make up`. This merges `compose.gpu.yaml` over `compose.yaml`: Ollama and both TEI services reserve the GPU, and TEI switches to its CUDA image. That image tag depends on the GPU architecture (`86-*` for Ampere cards such as the RTX A500), so check it in `compose.gpu.yaml` on a new machine.

There is no automatic fallback: with `GPU=1` on a machine without a usable NVIDIA GPU, Docker refuses to start these services. Leave `GPU` unset there.

### vLLM instead of Ollama

`llm.server` in `config.yaml` chooses the LLM server: `ollama`, the default, or `vllm`. With `vllm`, the Makefile merges `compose.vllm.yaml` too, and `GPU=1 make up` removes the Ollama container and starts `vllm-server` with the model, revision and context from `config.yaml`. Without `GPU=1`, `make up` stops with an error. Setting `ollama` again and running `make up` removes the `vllm-server` container. Both servers' models stay in their volumes. A plain `docker compose` command always means Ollama; the app profile with vLLM starts with `COMPOSE_PROFILES=app GPU=1 make up`. `GPU=1 make models` downloads vLLM's model: vLLM starts online once and downloads the pinned revision itself; after a new revision, run it again.

vLLM needs an NVIDIA GPU with room for Qwen3-4B's 8 GB of weights in bf16 and a cache of 10 GiB, so the development laptop's RTX A500 with 4 GB stays on Ollama. The two servers run the same model in different precisions, so their answers differ.

`POSTGRES_USER` and `POSTGRES_DB` only take effect when the volume is created. To change them later, remove the volume with `docker compose down -v`, which deletes all data.

### pgAdmin

`compose.pgadmin.yaml` runs pgAdmin, a web interface for the database, separately from `compose.yaml`. Start it only when needed, after `make up`, because it joins the main stack's network:

- `docker compose -f compose.pgadmin.yaml up -d --wait` – start it, then open `http://localhost:5050`
- `docker compose -f compose.pgadmin.yaml down` – stop it; the main services keep running

Everyone logs in with their own pgAdmin account. `PGADMIN_DEFAULT_EMAIL` and `PGADMIN_DEFAULT_PASSWORD` in `.env` create the first one, the admin; the email is only a login name, but pgAdmin rejects reserved domains such as `.local`. The admin adds the other accounts under *User Management*.

The server `financial-rag` is shared: every account sees it, but each has its own Postgres username and password for it. The admin's username is `POSTGRES_USER`; the others start with the placeholder `your-postgres-user` and set their own under *Properties → Connection*. pgAdmin asks for the password at the first connection; with "Save password" it keeps it for that account only.

Accounts and settings live in the volume `pgadmin-data`, which `down` keeps. pgAdmin registers the server only when the volume is new, so after changing `POSTGRES_USER` or `POSTGRES_DB`, remove it with `docker compose -f compose.pgadmin.yaml down -v`, which also deletes all pgAdmin accounts.

## Kubernetes

The whole system also runs in Kubernetes, from the manifests in `deploy/k8s/`, with no pod able to reach the internet. [docs/kubernetes.md](docs/kubernetes.md) describes the setup, the import, Open WebUI and the GPU machine.

- `make k8s-up` – build the images, create a local k3d cluster with them and the models from `make models`, apply the `cpu` overlay, and wait until everything is ready
- `make k8s-gpu-up` – the same on a machine with an NVIDIA GPU: a k3d cluster with GPU access and the `gpu` or, with `llm.server: vllm`, the `gpu-vllm` overlay
- `make k8s-down` – delete the cluster with its database and Open WebUI accounts; `.data/` and Compose's volumes stay
