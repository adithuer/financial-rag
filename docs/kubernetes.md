# Kubernetes

The whole system runs in Kubernetes from the manifests in `deploy/k8s/`: a Kustomize base with three overlays. `cpu` runs on a local k3d cluster without a GPU; `gpu` and `gpu-vllm` run on a k3d cluster with an NVIDIA GPU, `gpu-vllm` with vLLM instead of Ollama. No pod can reach the internet. Run every command from the project root.

## What runs where

All objects are in the namespace `financial-rag`. Each component's Service has the same name and port as in `compose.yaml`, so the app reads its addresses from `conf/docker.yaml` in Compose and in Kubernetes alike.

| Component | Kind | Port | Storage |
| --- | --- | --- | --- |
| `postgres` | StatefulSet | 5432 | its own volume, 10 Gi |
| `ollama` | Deployment | 11434 | the models, from the node |
| `vllm-server`, instead of `ollama` in `gpu-vllm` | Deployment | 8000 | the model, from the node |
| `embeddings`, `reranker` | Deployment | 80 | the models, from the node |
| `api` | Deployment | 8080 | none |
| `worker` | Deployment | – | archive and Docling's models from the node (read-only); `parsed`, 5 Gi |
| `open-webui` | Deployment, one replica | 8080 | `open-webui-data`, 2 Gi, for its SQLite file; its embedding model from the node (read-only) |
| `migrate` | Job | – | – |
| `import` | CronJob, suspended | – | archive from the node (read-only) |

- **Images:** `postgres` uses the image from `deploy/docker/postgres.Dockerfile`. `api`, `worker`, `migrate` and `import` all use the app image, each running a different command.
- **Migrations:** `migrate` runs `financial-rag db upgrade`. `api` and `worker` start only once the database is at the newest migration: their initContainer runs `financial-rag db wait`.
- **Health:** `api` is ready when `/health` reaches Postgres and the LLM server. Its liveness probe only checks that port 8080 answers, so a database outage stops traffic to it without restarting it. The worker has no probes, since it has no port. Before its first job it stops by itself if the embeddings service or Docling's models are missing.
- **Network:** a NetworkPolicy denies everything in the namespace; others allow DNS and these connections:
  - `open-webui` → `api`
  - `api` → `postgres`, `ollama` or `vllm-server`, `embeddings`, `reranker`
  - `worker` → `postgres`, `embeddings`
  - `migrate` and `import` → `postgres`
  - Incoming connections from outside the namespace only to `open-webui`.

  Outside names still resolve, but no connection to them goes through.
- **`kubectl port-forward` bypasses the NetworkPolicies:** the kubelet connects inside the pod. Anyone with `kubectl` access to the cluster can reach every pod this way.

## The local cluster (k3d)

### Requirements

- [k3d](https://k3d.io) and `kubectl`.
- Docker with cgroup v2. Kubernetes 1.35 refuses cgroup v1. Check with `docker info --format '{{.CgroupVersion}}'`, which must print `2`. On Windows, WSL 2.5.1 and newer use cgroup v2; `wsl --update` updates an older one.
- `make models` has run once. The cluster takes every model from the folders and volumes it filled, and downloads nothing.

### Start and stop

- `make k8s-up` does the following:
  1. Builds the CPU app image and the Postgres image.
  2. Creates the cluster `financial-rag` if it doesn't exist.
  3. Imports every image the manifests name, so the cluster pulls none.
  4. Creates the Secret `secrets` from `.env`.
  5. Applies the `cpu` overlay.
  6. Waits until `migrate` has finished and every Deployment is available.

  Running it again applies changes. It also switches `kubectl` to the context `k3d-financial-rag`.
- `make k8s-down` deletes the cluster with its own volumes: the database, Open WebUI's accounts and chats, and `parsed`. The archive, `.data/` and Compose's volumes stay.

The cluster's node mounts these folders and volumes when the cluster is created. A changed mount takes `make k8s-down` and `make k8s-up`.

| In the node | From the host |
| --- | --- |
| `/data/archive` | `.data/archive/` |
| `/models/docling` | `.data/models/docling/` |
| `/models/ollama` | Compose's volume `financial-rag_ollama-models` |
| `/models/embeddings` | Compose's volume `financial-rag_embeddings-models` |
| `/models/reranker` | Compose's volume `financial-rag_reranker-models` |
| `/models/open-webui` | Compose's volume `financial-rag_open-webui-data`; only its `cache/embedding/models` is used |
| `/models/vllm` | Compose's volume `financial-rag_vllm-models`; only in the cluster with a GPU |

Compose names its volumes after the project folder, so these names assume the repository is in a folder called `financial-rag`.

### Import documents

The import reads the PDFs and `metadata.csv` from the archive. The CSV has the same columns as `tests/fixtures/metadata.csv`. For the fixtures:

```bash
cp tests/fixtures/metadata.csv .data/archive/
kubectl create job -n financial-rag import-1 --from=cronjob/import
kubectl logs -n financial-rag job/import-1
```

Each run needs a new Job name (`import-2`, …). The import queues each new document, and the worker processes it: `kubectl logs -n financial-rag deploy/worker -f`.

### Open WebUI

```bash
kubectl port-forward -n financial-rag svc/open-webui 3001:8080
```

Then open `http://127.0.0.1:3001`, not `localhost:3001`. Browsers share cookies between ports of the same host, so `localhost:3001` would get the login cookie of Compose's Open WebUI at `localhost:3000`. Both use the same `WEBUI_SECRET_KEY`, so the cluster's Open WebUI accepts the cookie but doesn't know its user. It answers 401, and the page shows "Open WebUI backend required".

The cluster's Open WebUI has its own accounts. As in Compose, the first account to sign up becomes the admin.

### Useful commands

- `kubectl get pods -n financial-rag`: every pod's state.
- `kubectl logs -n financial-rag deploy/api`: a component's log.
- `kubectl top pods -n financial-rag`: CPU and memory per pod, measured by metrics-server.
- `kubectl exec -n financial-rag postgres-0 -- sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'`: a database shell.

## Settings and secrets

- **Settings:** Kustomize's `configMapGenerator` turns `conf/config.yaml` and `conf/docker.yaml` into the ConfigMap `config`. Each pod mounts it at `/etc/financial-rag/`, and `CONFIG_FILE` names both files. The ConfigMap's name includes a hash of its content, so a changed file restarts the pods that use it at the next `make k8s-up`.
- **Secrets:** the manifests contain no credentials; they only name the Secret `secrets`. `make k8s-up` creates it from the same `.env` as Compose. Each pod takes only the keys it needs: `POSTGRES_*`, `API_KEY` or `WEBUI_SECRET_KEY`.
- **After a change in `.env`:** `make k8s-up` updates the Secret, but running pods keep the old values until `kubectl rollout restart deployment -n financial-rag`. A new `POSTGRES_PASSWORD` doesn't change the password in an existing database.
- **No quotes in `.env`:** `kubectl` keeps quotes as part of the value, unlike Compose. `API_KEY="abc"` would become `"abc"` in the cluster.
- **Rendering:** both config files lie outside `deploy/k8s/`, so the manifests must be rendered with Kustomize's load restrictor turned off:

```bash
kubectl kustomize --load-restrictor LoadRestrictionsNone deploy/k8s/overlays/cpu
```

`kubectl apply -k` has no such option and fails. Pipe the rendered output into `kubectl apply -f -` instead, as `make k8s-up` does.

## The cluster with a GPU

`make k8s-gpu-up` runs the system on a machine with an NVIDIA GPU, such as the DGX Spark, in a k3d cluster of the same name, `financial-rag`. It differs from `make k8s-up` in these ways:

- **The node:** its image comes from `make image-k3s-gpu` (`deploy/docker/k3s-gpu.Dockerfile`): k3s on Ubuntu with the NVIDIA Container Toolkit, which `rancher/k3s` lacks. k3s finds the toolkit and offers it as the RuntimeClass `nvidia`. The cluster gets the GPU with `--gpus all`.
- **The device plugin:** built into the node image (`deploy/docker/nvidia-device-plugin.yaml`), it offers the GPU to pods as `nvidia.com/gpu`, with time-slicing: four pods share it. The cluster downloads its image from nvcr.io when it starts.
- **The overlay:** `gpu` with `llm.server: ollama`, `gpu-vllm` with `vllm`. Both use the app image `financial-rag:<version>-gpu` (`make image-gpu`) and TEI's CUDA image, and give `ollama` or `vllm-server`, `embeddings`, `reranker` and `worker` one GPU each with `runtimeClassName: nvidia`.
- **TEI's image:** `TEI_GPU` from `.env` sets its tag, as for `compose.gpu.yaml`: `86` (the default) for Ampere GPUs on x86-64, `121` for the GB10 of a DGX Spark on ARM64.
- **Checks:** it stops if a cluster `financial-rag` already exists from `make k8s-up` (delete it with `make k8s-down`), and waits until the node offers four GPUs.

### Requirements

- An NVIDIA GPU, Docker with the NVIDIA Container Toolkit, k3d and `kubectl`, as for `GPU=1 make up`.
- `GPU=1 make models` has run once for each LLM server the cluster will run: TEI's CUDA image loads other weight files than its CPU image, and the cluster mounts `financial-rag_vllm-models` too.
- All images are built on the machine itself, so on a DGX Spark they are ARM64 images.

### vLLM instead of Ollama

With `llm.server: vllm` in `conf/config.yaml`, `make k8s-gpu-up` applies `gpu-vllm`: the component `deploy/k8s/components/vllm/` replaces `ollama`'s Deployment, Service and NetworkPolicy with `vllm`'s, and lets `api` reach `vllm` on port 8000 instead. The pods read `llm.server` from the same ConfigMap, so the API uses vLLM.

- **Switching:** change `llm.server` and run `make k8s-gpu-up` again. It deletes the other server's objects, which `kubectl apply` would keep, and applies the other overlay. Both models stay in their volumes.
- **The model:** as in `compose.vllm.yaml`, with model, revision and context from `conf/config.yaml`; `tests/unit/test_manifests.py` checks that they match.
- **Start:** loading and compiling the model takes minutes; the startup probe waits up to 15 minutes before vLLM's `/health` must answer.
- **Memory:** a cache of 10 GiB, and a limit of 24 Gi, as the weights and the cache may count as the pod's memory where the GPU shares it.
- **`make k8s-up` stops** with `vllm`: its cluster has no GPU.

### By hand, with k3s on the machine

Where k3d can't reach the GPU, k3s installed on the machine runs the same overlays:

- k3s with the NVIDIA Container Toolkit, as in [k3s's guide](https://docs.k3s.io/advanced#nvidia-container-runtime-support), and `deploy/docker/nvidia-device-plugin.yaml` applied.
- The node's folders `/data/archive`, `/models/docling`, `/models/ollama` or `/models/vllm`, `/models/embeddings`, `/models/reranker` and `/models/open-webui/cache/embedding/models`, filled with `GPU=1 make models`.
- The images loaded with `docker save` and `k3s ctr images import`, and TEI's image tag changed to `121-1.9.4` on a DGX Spark.

Then create the Secret from the machine's own `.env`, and apply the overlay `llm.server` names:

```bash
kubectl apply -f deploy/k8s/base/namespace.yaml
kubectl create secret generic secrets -n financial-rag --from-env-file=.env --dry-run=client -o yaml | kubectl apply -f -
kubectl kustomize --load-restrictor LoadRestrictionsNone deploy/k8s/overlays/gpu | kubectl apply -f -
```

Before each apply, delete the old Job with `kubectl delete job migrate -n financial-rag --ignore-not-found`, because a Job can't be changed in place.
