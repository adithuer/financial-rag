.PHONY: install fmt lint typecheck test test-integration check up down db-shell models fixtures image-cpu image-gpu k8s-up k8s-down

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
	uv run docling-tools models download layout tableformer rapidocr --rapidocr-backend-lang torch:ch -o "$$(uv run python -c 'from financial_rag.config import Settings; print(Settings().docling_models)')"
	OFFLINE=false $(COMPOSE) up -d --wait
	$(COMPOSE) exec ollama ollama pull "$$(uv run python -c 'from financial_rag.config import Settings; print(Settings().llm.model)')"
	$(COMPOSE) up -d --wait

image-cpu:
	docker build -f deploy/docker/Dockerfile --build-arg TORCH=cpu -t financial-rag:$(VERSION)-cpu .

image-gpu:
	docker build -f deploy/docker/Dockerfile --build-arg TORCH=cu132 -t financial-rag:$(VERSION)-gpu .

# A local Kubernetes cluster in Docker (k3d). Its node mounts the archive,
# Docling's models and the model volumes `make models` filled (Compose names
# them financial-rag_<volume>); a new mount needs `make k8s-down` first.
K3D_CLUSTER := financial-rag
# The rendered manifests; the config comes from outside the overlay.
KUSTOMIZE := kubectl kustomize --load-restrictor LoadRestrictionsNone deploy/k8s/overlays/cpu

k8s-up: image-cpu
	docker build -f deploy/docker/postgres.Dockerfile -t financial-rag-postgres:$(VERSION) deploy/docker
	k3d cluster get $(K3D_CLUSTER) >/dev/null 2>&1 || k3d cluster create $(K3D_CLUSTER) \
		--k3s-arg "--disable=traefik@server:0" \
		--k3s-arg "--disable=servicelb@server:0" \
		--volume "$(CURDIR)/.data/archive:/data/archive" \
		--volume "$(CURDIR)/.data/models/docling:/models/docling" \
		--volume financial-rag_ollama-models:/models/ollama \
		--volume financial-rag_embeddings-models:/models/embeddings \
		--volume financial-rag_reranker-models:/models/reranker \
		--volume financial-rag_open-webui-data:/models/open-webui
	# Every image the manifests name, so the cluster pulls none.
	for image in $$($(KUSTOMIZE) | sed -n 's/^ *image: //p' | sort -u); do \
		docker image inspect "$$image" >/dev/null 2>&1 || docker pull "$$image" || exit 1; \
		k3d image import -c $(K3D_CLUSTER) "$$image" || exit 1; \
	done
	# The Secret comes from .env, not from the manifests, so they can be published.
	kubectl apply -f deploy/k8s/base/namespace.yaml
	kubectl create secret generic secrets -n financial-rag --from-env-file=.env \
		--dry-run=client -o yaml | kubectl apply -f -
	# A Job can't be changed in place.
	kubectl delete job migrate -n financial-rag --ignore-not-found
	$(KUSTOMIZE) | kubectl apply -f -
	kubectl wait job/migrate -n financial-rag --for=condition=complete --timeout=10m
	kubectl wait deployment --all -n financial-rag --for=condition=Available --timeout=20m

# Deletes the cluster's own volumes too; .data/ and Compose's volumes stay.
k8s-down:
	k3d cluster delete $(K3D_CLUSTER)
