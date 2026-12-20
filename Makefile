.PHONY: install fmt lint typecheck test test-integration check up down db-shell models fixtures image-cpu image-gpu image-k3s-gpu image-postgres k8s-up k8s-gpu-up k8s-down

# The app image's tag is financial-rag:$(VERSION)-cpu or -gpu.
VERSION ?= dev

# llm.server, llm.vllm.model, llm.vllm.revision and llm.context_tokens from
# the settings, read once and only by the targets that use them.
LLM_SETTINGS = $(eval LLM_SETTINGS := $$(shell uv run python -c 'from financial_rag.config import Settings; llm = Settings().llm; print(llm.server, llm.model, llm.revision, llm.context_tokens)'))$(LLM_SETTINGS)
LLM_SERVER = $(or $(word 1,$(LLM_SETTINGS)),$(error Could not read llm.server from the settings))
VLLM = $(filter vllm,$(LLM_SERVER))
NO_GPU_FOR_VLLM := llm.server is vllm, which needs an NVIDIA GPU: GPU=1 make $(MAKECMDGOALS)
NO_VLLM_IN_K3D := make k8s-up creates a cluster without a GPU; llm.server: vllm needs make k8s-gpu-up
NO_GPU_IN_CLUSTER = The cluster $(K3D_CLUSTER) has no GPU access: delete it with make k8s-down first

# The app profile's containers run as the host's user. With the profile, Open
# WebUI reaches the api service directly.
comma := ,
APP_PROFILE = $(filter app,$(subst $(comma), ,$(COMPOSE_PROFILES)))

# GPU=1 adds compose.gpu.yaml, for example: GPU=1 make up. llm.server: vllm
# adds compose.vllm.yaml, with its values from the settings.
COMPOSE = HOST_USER=$(shell id -u):$(shell id -g) $(if $(APP_PROFILE),OPEN_WEBUI_API=http://api:8080/v1 )$(if $(VLLM),VLLM_MODEL=$(word 2,$(LLM_SETTINGS)) VLLM_REVISION=$(word 3,$(LLM_SETTINGS)) VLLM_CONTEXT=$(word 4,$(LLM_SETTINGS)) )docker compose$(if $(GPU)$(VLLM), -f compose.yaml)$(if $(GPU), -f compose.gpu.yaml)$(if $(VLLM), -f compose.vllm.yaml)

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

# Only the chosen LLM server runs: the other one's container is removed, the
# Ollama one before vLLM starts, so that its memory is free, and a vLLM one by
# --remove-orphans.
REMOVE_OLLAMA = $(if $(VLLM),$(if $(GPU),$(COMPOSE) rm -sf ollama,$(error $(NO_GPU_FOR_VLLM))))

# The app profile's mounts; Docker would create missing ones as root.
up:
	mkdir -p .data/archive .data/parsed
	$(REMOVE_OLLAMA)
	$(COMPOSE) up -d --wait --remove-orphans

down:
	$(COMPOSE) down

db-shell:
	$(COMPOSE) exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

# The only target that needs internet access: download every model once,
# then restart the services offline. vLLM downloads its model itself while it
# starts online; Ollama's is pulled.
models:
	$(REMOVE_OLLAMA)
	uv run docling-tools models download layout tableformer rapidocr --rapidocr-backend-lang torch:ch -o "$$(uv run python -c 'from financial_rag.config import Settings; print(Settings().docling_models)')"
	OFFLINE=false $(COMPOSE) up -d --wait --remove-orphans
	$(if $(VLLM),,$(COMPOSE) exec ollama ollama pull "$(word 2,$(LLM_SETTINGS))")
	$(COMPOSE) up -d --wait

image-cpu:
	docker build -f deploy/docker/Dockerfile --build-arg TORCH=cpu -t financial-rag:$(VERSION)-cpu .

image-gpu:
	docker build -f deploy/docker/Dockerfile --build-arg TORCH=cu132 -t financial-rag:$(VERSION)-gpu .

# The node of a k3d cluster with GPU access, with NVIDIA's device plugin.
image-k3s-gpu:
	docker build -f deploy/docker/k3s-gpu.Dockerfile -t financial-rag-k3s-gpu:$(VERSION) deploy/docker

image-postgres:
	docker build -f deploy/docker/postgres.Dockerfile -t financial-rag-postgres:$(VERSION) deploy/docker

# A local Kubernetes cluster in Docker (k3d). Its node mounts the archive,
# Docling's models and the model volumes `make models` filled (Compose names
# them financial-rag_<volume>); a new mount needs `make k8s-down` first.
K3D_CLUSTER := financial-rag
K3D_CREATE := k3d cluster create $(K3D_CLUSTER) \
	--k3s-arg "--disable=traefik@server:0" \
	--k3s-arg "--disable=servicelb@server:0" \
	--volume "$(CURDIR)/.data/archive:/data/archive" \
	--volume "$(CURDIR)/.data/models/docling:/models/docling" \
	--volume financial-rag_ollama-models:/models/ollama \
	--volume financial-rag_embeddings-models:/models/embeddings \
	--volume financial-rag_reranker-models:/models/reranker \
	--volume financial-rag_open-webui-data:/models/open-webui
# The rendered manifests of an overlay; the config comes from outside it.
RENDER := kubectl kustomize --load-restrictor LoadRestrictionsNone deploy/k8s/overlays
# TEI's CUDA image for this machine's GPU, as in compose.gpu.yaml: TEI_GPU in
# .env, 86 without it.
TEI_GPU ?= $(or $(shell sed -n 's/^TEI_GPU=//p' .env 2>/dev/null),86)

# The steps both clusters share, with the target's MANIFESTS.
define K8S_APPLY
	# Every image the manifests name, so the cluster pulls none.
	for image in $$($(MANIFESTS) | sed -n 's/^ *image: //p' | sort -u); do \
		docker image inspect "$$image" >/dev/null 2>&1 || docker pull "$$image" || exit 1; \
		k3d image import -c $(K3D_CLUSTER) "$$image" || exit 1; \
	done
	# The Secret comes from .env, not from the manifests, so they can be published.
	kubectl apply -f deploy/k8s/base/namespace.yaml
	kubectl create secret generic secrets -n financial-rag --from-env-file=.env \
		--dry-run=client -o yaml | kubectl apply -f -
	# A Job can't be changed in place.
	kubectl delete job migrate -n financial-rag --ignore-not-found
	$(MANIFESTS) | kubectl apply -f -
	kubectl wait job/migrate -n financial-rag --for=condition=complete --timeout=10m
	kubectl wait deployment --all -n financial-rag --for=condition=Available --timeout=20m
endef

# The CPU image is built in the recipe, so that llm.server: vllm stops it
# before the build.
k8s-up: MANIFESTS = $(RENDER)/cpu
k8s-up:
	$(if $(VLLM),$(error $(NO_VLLM_IN_K3D)))
	$(MAKE) image-cpu image-postgres
	k3d cluster get $(K3D_CLUSTER) >/dev/null 2>&1 || $(K3D_CREATE)
	$(K8S_APPLY)

# The same on a machine with an NVIDIA GPU: the node from image-k3s-gpu, with
# the GPU, vLLM's volume, and the overlay gpu or gpu-vllm after llm.server,
# with TEI's image for TEI_GPU.
k8s-gpu-up: MANIFESTS = $(RENDER)/$(if $(VLLM),gpu-vllm,gpu) \
	| sed 's/\(text-embeddings-inference:\)[0-9]*-/\1$(TEI_GPU)-/'
k8s-gpu-up:
	$(MAKE) image-gpu image-postgres image-k3s-gpu
	k3d cluster get $(K3D_CLUSTER) >/dev/null 2>&1 || $(K3D_CREATE) \
		--image financial-rag-k3s-gpu:$(VERSION) --gpus all \
		--volume financial-rag_vllm-models:/models/vllm
	# A cluster of the same name from make k8s-up has no GPU.
	test "$$(docker inspect -f '{{.Config.Image}}' k3d-$(K3D_CLUSTER)-server-0)" = financial-rag-k3s-gpu:$(VERSION) \
		|| { echo "$(NO_GPU_IN_CLUSTER)"; exit 1; }
	# The device plugin shares the GPU four ways (time-slicing).
	kubectl wait node --all --for=jsonpath='{.status.allocatable.nvidia\.com/gpu}'=4 --timeout=5m
	# kubectl apply keeps objects that left the manifests: the other LLM server's.
	kubectl delete deployment,service,networkpolicy -n financial-rag \
		$(if $(VLLM),ollama,vllm-server) --ignore-not-found
	$(K8S_APPLY)

# Deletes the cluster's own volumes too; .data/ and Compose's volumes stay.
k8s-down:
	k3d cluster delete $(K3D_CLUSTER)
