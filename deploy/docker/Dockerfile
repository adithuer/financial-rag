# The app's image: one image for every command (api, worker, import, eval),
# built from the repository root. TORCH=cpu or TORCH=cu132 selects PyTorch's
# build (the extras in pyproject.toml): make image-cpu, make image-gpu.

ARG TORCH=cpu

# Build stage: uv on the same Python as the final stage, so the virtual
# environment's interpreter path (/usr/local/bin/python3.13) exists there too.
FROM ghcr.io/astral-sh/uv:0.13.10-python3.13-trixie-slim AS build
ARG TORCH
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first: this layer is reused until pyproject.toml or uv.lock
# change. No dependency groups: dev tools and parse-bench stay out.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-editable --no-install-project --extra "$TORCH"

# Then the project, installed into the virtual environment's site-packages.
COPY pyproject.toml uv.lock LICENSE ./
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable --extra "$TORCH"

# Final stage: no uv, no compilers.
FROM python:3.13-slim-trixie
# Debian's fixes since the base image was built. pip goes, as nothing uses it
# and its bundled packages have known vulnerabilities.
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y --root-user-action=ignore pip
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# Relative to the working directory: conf/config.yaml for the settings,
# pyproject.toml and migrations/ for `financial-rag db` (db/migrate.py).
COPY pyproject.toml ./
COPY conf/ conf/
COPY migrations/ migrations/
ENV PATH="/app/.venv/bin:$PATH"
USER app
CMD ["financial-rag", "--help"]
