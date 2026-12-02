# Evaluation data

Public benchmarks measure each stage of the pipeline. This guide covers getting them, reading their questions, keeping them in their own databases, and running jobs on a GPU cluster. Run every command from the project root.

## Datasets

Each source is pinned to a commit in `src/financial_rag/evaluation/benchmarks.py`, so a download always gets the same files. Changing a pin is a code change and is reviewed like `uv.lock`.

| Data | Source | Contents | Used for | License |
| --- | --- | --- | --- | --- |
| T²-RAGBench: FinQA and TAT-DQA | Hugging Face `G4KMU/t2-ragbench` | FinQA: 8,281 questions, 2,789 one-page PDFs. TAT-DQA: 11,349 questions, 2,758 PDFs. Both split into train, dev and test. | Search, reranker, numeric answers | CC-BY-4.0 |
| FinQA labels | GitHub `czyssrs/FinQA` | The table rows and sentences each FinQA answer uses | Whether search finds the needed rows | MIT |
| FinanceBench | Hugging Face `PatronusAI/financebench` (questions), GitHub `patronus-ai/financebench` (PDFs) | 150 questions on 84 filings, and the 37 companies' 10-Ks for 2022; 103 PDFs, as 18 are both | Text answers, judge, long filings, questions about all companies | CC-BY-NC-4.0: **only while the project stays non-commercial.** The GitHub repository has no license file. |
| ParseBench tables | Hugging Face `llamaindex/ParseBench` | 503 single-page PDFs with the table each should give | Parser | Apache-2.0 |

ConvFinQA is left out: all its PDFs are also in FinQA.

Benchmark data never goes into git, a Docker image or Kubernetes.

## Download

```bash
uv run financial-rag benchmarks download
```

- **First run:** about 2.3 GB and 15 minutes. An interrupted run continues where it stopped.
- **Later runs:** about 1.5 minutes, and nothing changes. A file edited by hand is replaced.
- **Where:** `benchmarks_root` in `config.yaml`, which is `.data/benchmarks/`:

```text
.data/benchmarks/
├── t2-ragbench/data/{FinQA,TAT-DQA}/{train,dev,test}/   metadata.jsonl and the PDFs
├── finqa/dataset/{train,dev,test}.json                    FinQA's labels
├── financebench/                                          questions, data/ (document list) and pdfs/
├── parsebench/                                            table.jsonl and docs/table/
└── finqa.sha256, tatdqa.sha256, financebench.sha256, parsebench.sha256
```

The `.sha256` files list each PDF's SHA-256, taken from the pinned commit. To check the files on disk (about 4 minutes):

```bash
cd .data/benchmarks && sha256sum -c --quiet *.sha256 && echo OK
```

After a pin moves to a commit that deletes files, delete the dataset's folder and download again: the download never deletes anything.

## Questions in Python

Every dataset's questions come in the same form:

```python
from pathlib import Path
from financial_rag.evaluation.benchmarks import (
    FINANCEBENCH_SPLITS,
    load_financebench_questions,
    load_parsebench_tables,
    load_t2_questions,
)

root = Path(".data/benchmarks")
finqa = load_t2_questions(root, "finqa")  # also "tatdqa"
financebench = load_financebench_questions(root, FINANCEBENCH_SPLITS)
tables = load_parsebench_tables(root)  # ParseBench: PDF and expected HTML table
```

| `Question` field | Meaning |
| --- | --- |
| `id` | The dataset's own ID, such as `finqa_dev_0` |
| `dataset`, `split` | `finqa`, `tatdqa` or `financebench`; `train`, `dev` or `test` |
| `question`, `answer` | As the dataset gives them. For T²-RAGBench, `program_answer`, which its card calls the answer used for evaluation. |
| `pdf`, `pdf_sha256` | The PDF that answers it, below `benchmarks_root`, and its SHA-256. The importer uses the same hash, so it matches the PDF's document in the database. |
| `company` | As the dataset writes it, such as "Visa Inc." or `spirent-communications-plc` |
| `evidence` | FinQA: `TableRow` (FinQA's row number and cells) and `Sentence`. FinanceBench: `EvidencePage` (page, counted from 1, and the excerpt). TAT-DQA: none. |

A loader stops with an error naming every question whose PDF is missing.

## Rules for fair results

- **Tune on dev and use test once.** Every split's PDFs are imported, so search has realistic wrong pages to choose from.
- **FinanceBench has no splits.** Its 32 companies were divided once into two halves of 16 in `evals/datasets/financebench_splits.yaml` (dev: 70 questions, test: 80). Never move a company after a test run.
- **FinQA labels are joined by position.** A question gets them when FinQA's entry has the same file and the same answer, allowing for FinQA's rounding to 5 decimals and its yes/no written as 1/0. All file names match. Four train questions on two pages have other answers; they keep their place but have no evidence, and the report lists them.

## Report

```bash
uv run financial-rag benchmarks report
```

It writes `.data/eval/benchmarks.md` (`eval_root` in `config.yaml`):

- the pinned commits
- questions per split, files, different contents, and contents no question uses
- the FinQA mismatches
- the PDFs and companies used by more than one split

What it shows today:

- **TAT-DQA has 333 groups of identical files** (705 files) under different names. The importer registers each content once, so its database holds 2,386 documents. Each import warns once per group.
- **TAT-DQA uses 106 PDFs in more than one split, 12 of them by dev and test questions.** Choices tuned on dev have then seen those test pages. Step 17 decides whether to leave those test questions out.
- **One page is in FinQA and TAT-DQA:** `FinQA/train/pdf/JKHY/2019/page_17.pdf`.
- **Most companies are in several splits** of FinQA and TAT-DQA, which split by page. FinanceBench's halves share none.

## Evaluation databases

Each dataset has its own database, so its pages never mix with other documents. `conf/eval/<dataset>.yaml` (`finqa`, `tatdqa`, `financebench`) holds only what differs from `config.yaml`: the database name, `archive_root` and `parsed_root`. List it after `config.yaml`; later files win key by key, and the database name wins over `POSTGRES_DB`:

```bash
make up    # or only: docker compose up -d --wait postgres
export CONFIG_FILE=conf/config.yaml:conf/eval/finqa.yaml
uv run financial-rag db create            # Compose creates only the normal database
uv run financial-rag db upgrade
uv run financial-rag import
uv run financial-rag benchmarks count     # finqa: 2,789 (and tatdqa: 1, the shared page)
unset CONFIG_FILE
uv run financial-rag benchmarks count     # the normal database: 0 for every benchmark
```

`benchmarks count` counts a database's documents in each benchmark by SHA-256, and those in none.

ParseBench has no database: the parser evaluation (step 12) reads its PDFs directly.

## Jobs on a GPU cluster

Only public benchmark data and the evaluation code go to the cluster. Postgres and the API stay on the laptop, and response times are always measured on the laptop.

A job is a folder in `.data/eval/jobs/`:

| File | Written by | Content |
| --- | --- | --- |
| `input.jsonl` | export, on the laptop | One request per line in OpenAI's batch format (`custom_id`, `method`, `url`, `body`) |
| `job.json` | export | Endpoint, model, settings and the SHA-256 of `input.jsonl` |
| `results.jsonl` | the run | One line per request in OpenAI's batch output format |
| `run.json` | the run | Model as the server reports it, its revision, precision, settings, the SHA-256 of the input, and the GPU |

```bash
uv run financial-rag jobs export-sample --limit 3     # FinQA dev questions without documents
uv run financial-rag jobs run .data/eval/jobs/sample --base-url http://localhost:11434 \
  --model-revision 359d7dd4bcda --precision Q4_K_M --gpu none
uv run financial-rag jobs import .data/eval/jobs/sample
```

- **`jobs run`** works with any OpenAI-compatible server: Ollama on the laptop, `vllm serve` on the cluster. Revision, precision and GPU are stated by whoever runs it, because the server doesn't report them. For Ollama, `ollama list` shows the revision and `ollama show <model>` the quantization.
- **`jobs import`** accepts the results only if `input.jsonl` is unchanged since the export and `run.json` belongs to it. Every request needs exactly one successful result line; lines may come in any order.
- **Without our package on the cluster,** `vllm run-batch -i input.jsonl -o results.jsonl --model <model>` reads the same input and writes the same result lines. `run.json` then has to be written separately; a script for that follows once the cluster's setup is known.
- **The sample's answers are empty:** `qwen3:4b` spends its 256 tokens on thinking. The sample only tests the files; step 19 sets up the LLM.
