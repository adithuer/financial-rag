#!/usr/bin/env bash
# The evaluation runs on test, with the settings chosen on dev, one after the
# other; the first failure stops the rest.
set -e
cd "$(dirname "$0")/.."

# The search with the chosen settings.
uv run python scripts/eval_retrieval.py --split test --run baseline

# The same search with the reranker, compared with the search without it.
uv run python scripts/eval_retrieval.py --split test --run reranker

# Numeric answers with the system's model, every way of giving it its sources.
uv run python scripts/eval_answers.py --split test --model instruct
