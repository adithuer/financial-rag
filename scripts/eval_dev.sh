#!/usr/bin/env bash
# The evaluation runs on dev, one after the other; the first failure stops the
# rest.
set -e
cd "$(dirname "$0")/.."

# Search settings, each run changing one thing: keyword and vector search
# alone, company names in the search words, BM25 against ts_rank_cd, no
# company filter and the company lookup's, table rows instead of whole tables,
# and company and year lines in the chunks.
uv run python scripts/eval_retrieval.py --split dev \
  --run baseline --run keyword-only --run vector-only \
  --run keyword-with-names --run vector-with-names --run ts-rank-cd \
  --run no-filter --run found-company --run rows-return-table --run rows-only \
  --run company --run company-no-filter --run year --run year-no-filter
# Section headings in the chunks, only in FinanceBench's long filings.
uv run python scripts/eval_retrieval.py --split dev --datasets financebench \
  --run heading --run heading-no-filter

# The reranker on and off, with and without the company filter, and with 20
# or 50 candidates.
uv run python scripts/eval_retrieval.py --split dev \
  --run reranker --run reranker-no-filter --run reranker-50

# Numeric answers (step 20): six ways of giving the LLM its sources, with the
# instruct, the larger and the thinking model (the thinking model on search
# only). FinanceBench's answers: the instruct model without
# documents and with search, the reranker off and on.
uv run python scripts/eval_answers.py --split dev

# The judges of FinanceBench's text answers: gpt-oss:20b and the
# instruct model.
uv run python scripts/eval_judge.py --split dev

# Questions about all companies (step 23): metrics load and query_metrics,
# check_each_company and the agent, against the SEC's values. Needs
# SEC_USER_AGENT in .env.
uv run python scripts/eval_all_companies.py --split dev
