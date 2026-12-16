# Kubernetes

The whole system runs in Kubernetes from the manifests in `deploy/k8s/`: a Kustomize base with two overlays. `cpu` runs on a local k3d cluster, and `gpu` runs on a machine with an NVIDIA GPU. No pod can reach the internet. Run every command from the project root.

## What runs where

All objects are in the namespace `financial-rag`. Each component's Service has the same name and port as in `compose.yaml`, so the app reads its addresses from `conf/docker.yaml` in Compose and in Kubernetes alike.

| Component | Kind | Port | Storage |
| --- | --- | --- | --- |
| `postgres` | StatefulSet | 5432 | its own volume, 10 Gi |
| `ollama` | Deployment | 11434 | the models, from the node |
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
  - `api` → `postgres`, `ollama`, `embeddings`, `reranker`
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

## The GPU machine

The `gpu` overlay differs from `cpu` in three ways:
- It uses the app image `financial-rag:<version>-gpu` (`make image-gpu`) and TEI's CUDA image.
- It sets `runtimeClassName: nvidia` on `ollama`, `embeddings`, `reranker` and `worker`.
- It gives each of these four one GPU (`nvidia.com/gpu: 1`).

k3d can't use a GPU, so this overlay needs a machine with:

- k3s with the NVIDIA Container Toolkit and the NVIDIA device plugin, as described in [k3s's guide](https://docs.k3s.io/advanced#nvidia-container-runtime-support). The guide also covers the RuntimeClass `nvidia`.
- **Time-slicing for a machine with one GPU.** The device plugin otherwise gives that GPU to one pod only, and the other three stay `Pending`. Its configuration (`sharing.timeSlicing`, `replicas: 4`) is part of the device plugin, not of these manifests.
- **The node's folders:** the pods mount `/data/archive`, `/models/docling`, `/models/ollama`, `/models/embeddings`, `/models/reranker` and `/models/open-webui/cache/embedding/models` from the node. Fill them with `GPU=1 make models` there: TEI's CUDA image loads other weight files than its CPU image.
- **The right TEI image:** the overlay uses `86-1.9.4`, built for Ampere GPUs on x86-64. A DGX Spark (GB10, ARM64) needs `121-1.9.4`, as in `compose.gpu.yaml`. The app image must also be built on ARM64 there.
- **The images in k3s:** `docker save` the images, then load them on the machine with `k3s ctr images import`.

Then create the Secret from the machine's own `.env`, and apply:

```bash
kubectl apply -f deploy/k8s/base/namespace.yaml
kubectl create secret generic secrets -n financial-rag --from-env-file=.env --dry-run=client -o yaml | kubectl apply -f -
kubectl kustomize --load-restrictor LoadRestrictionsNone deploy/k8s/overlays/gpu | kubectl apply -f -
```

Before each apply, delete the old Job with `kubectl delete job migrate -n financial-rag --ignore-not-found`, because a Job can't be changed in place.
