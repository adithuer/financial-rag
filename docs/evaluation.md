# Evaluation data

Public benchmarks measure each stage of the pipeline. This guide covers getting them, reading their questions, keeping them in their own databases, and running jobs on a GPU cluster. Run every command from the project root.

## Datasets

Each source is pinned to a commit in `src/financial_rag/evaluation/benchmarks.py`, so a download always gets the same files. Changing a pin is a code change and is reviewed like `uv.lock`.

| Data | Source | Contents | Used for | License |
| --- | --- | --- | --- | --- |
| T²-RAGBench: FinQA and TAT-DQA | Hugging Face `G4KMU/t2-ragbench` | FinQA: 8,281 questions, 2,789 one-page PDFs. TAT-DQA: 11,349 questions, 2,758 PDFs. Both split into train, dev and test. | Search, reranker, numeric answers | CC-BY-4.0 |
| FinQA labels | GitHub `czyssrs/FinQA` | The table rows and sentences each FinQA answer uses | Whether search finds the needed rows | MIT |
| FinanceBench | Hugging Face `PatronusAI/financebench` (questions), GitHub `patronus-ai/financebench` (PDFs) | 150 questions on 84 filings, and the 37 companies' 10-Ks for 2022; 103 PDFs, as 18 are both | Text answers, judge, long filings, questions about all companies | CC-BY-NC-4.0: **only while the project stays non-commercial.** The GitHub repository has no license file. |
| ParseBench-2 tables | Hugging Face `llamaindex/ParseBench-2` | Two of its five table subsets, one page per PDF: `tables` (500 pages from many kinds of documents) and `financial_tables` (319 pages from financial reports such as 10-Ks, annual reports and earnings releases). Each PDF has a `test.json` with the expected tables and the scoring flags. | Parser | Apache-2.0 |

ConvFinQA is left out: all its PDFs are also in FinQA. ParseBench-1 is left out too: ParseBench-2 revises the annotations of most of its pages.

Benchmark data never goes into git, a Docker image or Kubernetes.

## Download

```bash
uv run financial-rag benchmarks download
```

- **First run:** about 2.8 GB and 15 minutes. An interrupted run continues where it stopped.
- **Later runs:** about 1.5 minutes, and nothing changes. A file edited by hand is replaced.
- **Where:** `benchmarks_root` in `config.yaml`, which is `.data/benchmarks/`:

```text
.data/benchmarks/
├── t2-ragbench/data/{FinQA,TAT-DQA}/{train,dev,test}/   metadata.jsonl and the PDFs
├── finqa/dataset/{train,dev,test}.json                    FinQA's labels
├── financebench/                                          questions, data/ (document list) and pdfs/
├── parsebench-2/                                          tables/ and financial_tables/: a PDF and a .test.json per page
├── finqa.sha256, tatdqa.sha256, financebench.sha256, parsebench2.sha256
└── finqa.metadata.csv, tatdqa.metadata.csv, financebench.metadata.csv   from `benchmarks metadata`
```

The `.sha256` files list each PDF's SHA-256, taken from the pinned commit. To check the files on disk (about 4 minutes):

```bash
cd .data/benchmarks && sha256sum -c --quiet *.sha256 && echo OK
```

After a pin moves to a commit that deletes files, delete the dataset's folder and download again: the download never deletes anything. For the same reason, a download from before step 12 leaves ParseBench-1's `parsebench/` and `parsebench.sha256` behind; delete them by hand.

## Questions in Python

Every dataset's questions come in the same form:

```python
from pathlib import Path
from financial_rag.evaluation.benchmarks import (
    FINANCEBENCH_SPLITS,
    PAGE_BREAKS,
    load_financebench_questions,
    load_finqa_pages,
    load_page_breaks,
    load_parsebench2_pages,
    load_t2_questions,
)

root = Path(".data/benchmarks")
finqa = load_t2_questions(root, "finqa")  # also "tatdqa"
financebench = load_financebench_questions(root, FINANCEBENCH_SPLITS)
pages = load_parsebench2_pages(root)  # ParseBench-2: each page's PDF and test.json
finqa_pages = load_finqa_pages(root, "dev")  # each page once, with its table as printed
page_breaks = load_page_breaks(root, PAGE_BREAKS)  # TAT-DQA's labelled page breaks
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
uv run financial-rag benchmarks metadata  # once after a download: the three metadata CSVs
export CONFIG_FILE=conf/config.yaml:conf/eval/finqa.yaml
uv run financial-rag db create            # Compose creates only the normal database
uv run financial-rag db upgrade
uv run financial-rag import --metadata .data/benchmarks/finqa.metadata.csv
uv run financial-rag benchmarks count     # finqa: 2,789 (and tatdqa: 1, the shared page)
unset CONFIG_FILE
uv run financial-rag benchmarks count     # the normal database: 0 for every benchmark
```

`benchmarks count` counts a database's documents in each benchmark by SHA-256, and those in none.

### Document metadata

`financial-rag benchmarks metadata` writes one documents CSV per dataset (`file_path`, `company`, `title`, `report_year`), with paths relative to the dataset's `archive_root`. `import --metadata` saves it in the import transaction, so a database imported earlier only gets its metadata; its files aren't read again unless they changed.

| Dataset | Rows | Companies | `company` | `title` | `report_year` | Documents without a company |
| --- | ---: | ---: | --- | --- | --- | ---: |
| finqa | 2,789 | 136 | T²-RAGBench's `company_name`, such as "Visa Inc." | none | T²-RAGBench's `report_year` | 0 |
| tatdqa | 2,723 paths of 2,360 contents | 173 | T²-RAGBench's `company_name`, a slug such as `accenture-plc` | none | T²-RAGBench's `report_year` | 26: PDFs no question uses |
| financebench | 103 | 38 | FinanceBench's `company` | the document name, such as `3M_2023Q2_10Q` | `doc_period` | 0 |

- **Names as the datasets write them.** The company lookup compares names without case and punctuation, so TAT-DQA's slugs aren't rewritten; a rewrite would invent names ("Nextdc Ltd" for NEXTDC).
- **No aliases, so no companies CSV.** The datasets give none, only FinQA's tickers. In the 883 FinQA dev questions, a ticker finds the right company where its name doesn't in 4, another company's ticker appears in 6 (`D`, `L`, `C`, `GS`), and Kellogg's `K` would match every "10-K".

ParseBench-2 has no database: the parser evaluation (step 12) reads its PDFs directly.

## Parser evaluation

```bash
uv run financial-rag eval parser
```

It needs the `parsebench` dependency group (ParseBench's scoring code and pypdfium2), which `uv sync` installs. It measures three things and writes `.data/eval/parser.md`:

- **Table structure (ParseBench-2):** our tables, written as HTML, scored with ParseBench's own metric `table_next` on the `tables` and `financial_tables` pages. Pages whose PDF holds no character are reported apart, because only OCR can read them. A page Docling fails on scores 0, as in ParseBench.
- **Values in the right place (FinQA dev, 299 pages):** each number in FinQA's table as printed (`table_ori`) is looked up in our table by its row label and its column number. Labels are compared as lowercase letters and digits only. Numbers are read with `financial_rag.numbers.parse_number`: US formats, negatives in parentheses, footnote marks and dot leaders dropped. FinQA's pages come from FinTabNet, which Docling's table model may have seen in training, so FinQA is reported apart from ParseBench.
- **Merges at page breaks (TAT-DQA, 50 labelled breaks):** whether the parser joins the last table of a page with the first table of the next. The labels are in `evals/datasets/tatdqa_page_breaks.yaml`; its header says what a label means and how the 50 were chosen, from train and dev, never test. The report lists every wrong merge and every missed one.

| In `.data/eval/` | Content |
| --- | --- |
| `parser.md` | The report |
| `parsebench2/pages.jsonl`, `finqa/parser_pages.jsonl`, `tatdqa/parser_breaks.jsonl` | One result per page or page break |
| `parsebench2/parsed/`, `finqa/parsed/`, `tatdqa/parsed/` | Docling's output, which every later run reuses. The FinQA and TAT-DQA folders are the `parsed_root` of `conf/eval/finqa.yaml` and `conf/eval/tatdqa.yaml`, so their imports reuse it too. |

- **Time:** ParseBench-2's 819 pages took 34 minutes on the laptop, about 2.5 seconds a page; FinQA's 299 pages and TAT-DQA's 50 PDFs come on top. From the saved output, a run takes about 4 minutes.
- **Changing the merge rules needs no new parsing:** the saved output is Docling's, from before the merge.

### OCR

`parsing.ocr` in `config.yaml` is off: all text, numbers included, comes from the PDF's text layer. `conf/eval/ocr.yaml` turns it on, with its own `eval_root`, so both reports can be compared:

```bash
CONFIG_FILE=conf/config.yaml:conf/eval/ocr.yaml uv run financial-rag eval parser
```

- **What it does:** Docling also reads, with RapidOCR, the regions that have no PDF text and whole pages whose text its own check finds broken. The output is saved as `<sha256>.ocr.json.gz`, so it never mixes with output without OCR.
- **Where:** `.data/eval/ocr/parser.md`. The ParseBench-2 part took 43 minutes. The report there was first written before the FinQA and merge parts existed; it gets them when the command runs again.
- **Why it stays off:** on ParseBench-2, OCR raises `tables` from 0.618 to 0.633 and `financial_tables` from 0.631 to 0.753, and no page scores lower. On our own datasets, though, Docling's check finds broken text on 5 of 2,789 FinQA pages, 41 of 2,686 TAT-DQA pages and none of FinanceBench's 14,936 pages, and all of them are false alarms: dot leaders read as `�`, and Windows-1252 quotes and bullets. On the 4 flagged FinQA pages with table evidence, all 28 numbers FinQA's answers use are in the text layer.

### What it shows today

Docling 2.148.0, OCR off:

- **Table structure:** `tables` 0.618 and `financial_tables` 0.631. The 5 `tables` pages without text score 0.
- **Values:** 4,379 of 4,445 FinQA numbers are in place (98.5%), 49 are in rows whose label we don't find, and 10 aren't compared. Most misses are Docling's: two columns in one cell, all row labels in one cell, labels split over two rows.
- **Merges:** 6 merges at the 50 labelled breaks, 1 right and 5 wrong, and no continuation missed, but only 1 labelled break continues. The wrong merges join a table with headings of its own, for another date or "As of" instead of "Year Ended". The merge rules stay as they are; step 29 tests whether a decision model can find such headings.

## Company lookup

The lookup (`src/financial_rag/query/companies.py`) turns the companies a question names into ids, by code. Each dataset is measured in its own database, after its import with `--metadata`:

```bash
make up    # or only: docker compose up -d --wait postgres
for d in finqa tatdqa financebench; do
  CONFIG_FILE=conf/config.yaml:conf/eval/$d.yaml uv run financial-rag eval companies $d
done
```

- **The right company** is the one stored for the question's PDF, so the metadata import is checked too.
- **Outcomes:** right, wrong (one other company), several with or without the right one (several companies found, or several near misses offered as candidates), and none (search would cover all documents). Matches by trigram similarity are counted on their own line.
- **Files** in `.data/eval/<dataset>/`: `companies_<split>.md`, the report with up to 10 examples per outcome other than right, and `companies_<split>.jsonl`, one result per question.
- **Dev by default.** `--split test` is run once, at the end of the evaluation steps; every choice is made on dev.
- **The wrong database** stops the command before the first lookup, for example `Database eval_tatdqa: 883 of 883 questions have no document with a company in this database`.

### What it shows today

| Dev | Right | Wrong | Several | None |
| --- | ---: | ---: | ---: | ---: |
| FinQA (883) | 93.2% | 0 | 0 | 6.8% |
| TAT-DQA (1,142) | 86.0% | 1 | 3 | 13.7% |
| FinanceBench (70) | 87.1% | 0 | 0 | 12.9% |

- **None** is mostly questions that name no company ("What is the average of Revenues…"), many of them in TAT-DQA; then subsidiaries (Robert Mondavi for Constellation Brands), former names (Zimmer Holdings) and short forms (JPM, MGM).
- **Wrong and several** in TAT-DQA come from `square-inc`, whose name without its legal form matches "square metre" and "Barton Square", and from a question that names Micron and Intel on purpose.
- **Trigram similarity** found one company, through a typo: "STMicrroelectronics".

## Retrieval evaluation

`financial-rag eval retrieval <dataset>` searches a split's questions once per **run**, each run with one setting changed from the run it is compared with, and writes a report on all datasets. Step 17 chooses the search settings with it, and step 18 measures the reranker; everything runs on a DGX Spark (below).

### Runs

| Run | Database | Changed | Company filter | Compared with |
| --- | --- | --- | --- | --- |
| `baseline` | the dataset's | – | correct company | – |
| `keyword-only`, `vector-only` | the dataset's | `retrieval.searches` | correct | `baseline` |
| `keyword-with-names` | the dataset's | `names_removed_from: [vector]` | correct | `baseline` |
| `vector-with-names` | the dataset's | `names_removed_from: [keyword]` | correct | `baseline` |
| `ts-rank-cd` | the dataset's | `keyword_ranking: ts_rank_cd` | correct | `baseline` |
| `no-filter`, `found-company` | the dataset's | – | none; the company lookup's | `baseline` (reported only) |
| `rows-return-table` | `-rows` | `chunking.tables: rows` | correct | `baseline` |
| `rows-only` | `-rows` | `retrieval.whole_tables: false` | correct | `rows-return-table` |
| `company`, `year`, `heading` | `-company`, `-year`, `-heading` | `chunking.context` | correct | `baseline` |
| `company-no-filter`, `year-no-filter`, `heading-no-filter` | the same | `chunking.context` | none | `no-filter` |
| `reranker` | the dataset's | `retrieval.reranker: true` | correct | `baseline` |
| `reranker-no-filter` | the dataset's | `retrieval.reranker: true` | none | `no-filter` |
| `reranker-50` | the dataset's | `rerank_candidates: 50` | correct | `reranker` |

The runs are `RUNS` in `src/financial_rag/evaluation/retrieval.py`. `heading` runs only on FinanceBench, whose filings are long; FinQA's and TAT-DQA's PDFs have 1–3 pages. Each chunking variant has its own database, set by `conf/eval/<dataset>-<variant>.yaml` over the dataset's file, so 13 databases in all; they share the dataset's Docling output. The reranker runs search the dataset's own database: the reranker reorders the first `rerank_candidates` results of the same search, so on and off use the same candidates.

### What is measured

- **A hit counts when it comes from the question's PDF;** ranks are counted over hits, from 1. Recall@1, @3 and @5 and MRR@10 follow from the first such hit.
- **Evidence in N tokens** (1,024, 2,048, 4,096): the hits that fit in N tokens together, from the first, hold the question's labelled evidence: all its FinQA rows, else all its FinanceBench evidence pages, else the correct PDF. Tokens are TEI's count, as for the chunk limits. This compares the table modes with the same amount of context.
- **FinQA's rows** are found by their label and numbers. FinQA's `table`, which its labels use, writes every character from U+2000 up as its code point (— as `2014`, – as `2013`, ’ as `2019`, € as `20ac`) and some numbers twice (`-13 ( 13 )`); the match allows for both. Given every chunk of the right page, it finds 97.9% of the 1,071 labelled dev rows; in the misses checked, the parser is the cause, such as two numbers in one cell.
- **Better and worse:** each comparison counts the questions whose first hit from the correct PDF ranks higher or lower than in the other run; a question without one ranks below every hit.
- **Intervals** are 95% and come from a bootstrap that draws whole companies; a comparison pairs the questions both runs searched.
- **Times** are of `search()` alone, on the machine that ran it, after one untimed search.

### The decision rule

Set before the first run (`decisions.md`, 2026-12-05): MRR@10 decides, and for the table modes the evidence in 2,048 tokens. A run is kept over the run it is compared with if its interval is above zero on FinQA and TAT-DQA, not below zero on FinanceBench, and its p95 search time is at most 1 s. FinanceBench alone decides the heading runs. The filter runs are only reported.

The reranker runs follow the same rule (`decisions.md`, 2026-12-06), but the reranker is never removed: `reranker` kept means it is on by default, `reranker-50` kept means 50 candidates by default.

### Running it on a DGX Spark

The Spark has an ARM64 CPU and a Blackwell GPU (GB10). Prepare it once:

```bash
git clone <repository> && cd financial-rag && git checkout <commit>
uv sync --locked
# .env as on the laptop (POSTGRES_*, API_KEY, WEBUI_SECRET_KEY), plus:
echo "TEI_GPU=121" >> .env      # TEI's image for the GB10 (compose.gpu.yaml)
# For step 23 only: the SEC asks for a name and an email in each request.
echo 'SEC_USER_AGENT="<name> <email>"' >> .env
GPU=1 make models               # Docling's, TEI's and the LLM server's model files
GPU=1 make up
```

Then run everything in one go, in `tmux` or `screen` so a closed SSH session doesn't stop it:

```bash
uv run python scripts/eval_retrieval.py            # --dry-run prints the commands
```

1. **Checks:** torch and Docling use the GPU, both TEI services (embeddings and reranker) compute in float16, TEI's GPU vectors match those of its CPU image (cosine ≥ 0.9999), and the reranker's GPU scores those of its CPU image (within 0.01); TEI's README marks the GB10 image as experimental.
2. **Benchmark data:** `benchmarks download` and `benchmarks metadata`.
3. **Each database:** `db create`, `db upgrade`, `import --metadata`, then four `worker --until-done` at once (`--workers`); the documents are counted, and failed ones listed.
4. **Each dataset:** `eval retrieval`, which writes `.data/eval/retrieval_dev.md`.
5. **Packing:** `.data/eval/retrieval-dev-<host>-<time>.tar.gz` holds the report, the run files and the logs. Unpack it in the laptop's `.data/eval/`.

- **Restartable:** every step does nothing when its work is done, so after an interruption, start the script again. Ctrl+C lets each worker finish its document. A worker that was killed leaves its job running; the next worker queues it again after 30 s without a heartbeat.
- **Logs:** each command's output is in `.data/eval/retrieval-runs/<split>-<time>/logs/`, the document counts in `documents.json` next to it.
- **Test, once, with the chosen settings:** `--split test --run baseline`, or `scripts/eval_test.sh` (below).
- **Only the reranker runs** (step 18), after step 17's: `--run reranker --run reranker-no-filter --run reranker-50`. Their partners, `baseline` and `no-filter`, must already be in `.data/eval/<dataset>/retrieval_dev/` (unpack step 17's archive there first); the database steps do nothing, as the databases exist. Run files written before step 18 are read as runs without the reranker. If step 17 changed `conf/config.yaml`, run `baseline` and `no-filter` again too, so both sides of each pair use the same settings.

### Every step's runs in one script

`scripts/eval_dev.sh` and `scripts/eval_test.sh` hold the runs of every evaluation step, on dev and on test, one step after the other; the first command that fails stops the rest. Each command is `scripts/eval_retrieval.py` with the step's runs, so databases that don't exist yet are built first. Start them in `tmux`:

```bash
tmux new -s eval-dev 'bash scripts/eval_dev.sh; exec bash'
tmux new -s eval-test 'bash scripts/eval_test.sh; exec bash'   # once, after dev
```

- **`eval_dev.sh`:** step 17's runs, then step 18's, then step 20's answers (`scripts/eval_answers.py`, below), the judges, and step 23's questions about all companies (`scripts/eval_all_companies.py`, below). `eval retrieval` refuses a run a dataset doesn't have, so step 17's two heading runs have their own command with `--datasets financebench`. Running the script again repeats every run; for one step only, run its lines alone.
- **`eval_test.sh`:** step 17's `baseline` with the settings chosen on dev, then step 18's `reranker`, compared with it, then step 20's answers with the instruct model. Keep `retrieval.reranker: false` while it runs; otherwise `baseline` already uses the reranker, and the two runs are the same.
- **Watching:** `exec bash` keeps the window open at the end; Ctrl+B D leaves it running, and `tmux attach -t eval-dev` returns to it.
- **A new step** adds its commands at the end of both scripts, under a comment saying what they test.

### Smoke run on the laptop

Before the Spark runs the script, a small run on the laptop tests every step but the GPU checks:

```bash
make up                                            # TEI on the CPU
uv run python scripts/eval_retrieval.py --smoke 3  # about 20 minutes
```

- **What it runs:** for each dataset, the 3 dev questions with the smallest PDFs (FinanceBench: two Amcor filings of 9 and 14 pages), all 13 databases with one worker each, and `eval retrieval` on exactly those questions (`--question`).
- **Where:** a throwaway Postgres built from our Dockerfile on a free port, removed at the end, so the laptop's databases are never touched. PDFs, Docling's output, results and the archive go to `.data/smoke/`, made anew each time.
- **No GPU:** Docling runs with `CUDA_VISIBLE_DEVICES=` on the CPU, and the GPU checks are skipped. Only the Spark can run them.
- **What it shows:** that the commands, config files and steps work together. With one or two PDFs per database, its numbers mean nothing.

### Single commands

```bash
export CONFIG_FILE=conf/config.yaml:conf/eval/finqa.yaml
uv run financial-rag eval retrieval finqa                    # every run, dev
uv run financial-rag eval retrieval finqa --run baseline --limit 20
uv run financial-rag worker --until-done                     # returns when no job is left
```

`eval retrieval` finds a variant's database by its file name and stops, naming the database and the `CONFIG_FILE` to process it with, if a database is missing, has no processed documents, or wasn't chunked as its file says. Each run writes `.data/eval/<dataset>/retrieval_<split>/<run>.jsonl` (one line per question, with every hit) and `<run>.json` (its settings, database, document counts, host, TEI model and number format, the reranker's for runs with it on, and git commit); the report is computed from these files and takes about a minute and a half for every dev run.

## Answer evaluation

`financial-rag eval answers` asks FinQA's and TAT-DQA's numeric questions (yes/no questions and dates are left out) and scores each answer twice: T²-RAGBench's Number Match and our strict score, which also checks sign and scale. Six runs give the LLM its sources in different ways:

| Run | Sources | Compared with |
| --- | --- | --- |
| `closed-book` | none: what the model already knows | – |
| `dataset-text` | the question's page as T²-RAGBench gives it | – |
| `parsed-text` | our parsed text of the same PDF, as much as fits | `dataset-text` |
| `search` | search in the question's company, reranker off | `parsed-text` |
| `search-reranker` | the same with the reranker | `search` |
| `hidden-pdf` | search without the question's PDF; "not found" is right | – |

Results go to `.data/eval/<dataset>/answers_<split>/<model>/<run>.jsonl` and `.json`; the report, `.data/eval/answers_<split>.md`, covers every dataset's and model's runs so far, and `financial-rag eval answers-report` rewrites it without answering anything.

`financial-rag eval answers financebench` answers FinanceBench's questions in three runs, `closed-book`, `search` and `search-reranker`, with the instruct model only. An expected answer that is exactly one number (25 of 70 dev questions) gets the same two scores; the text answers go to the judges (see [Judge evaluation](#judge-evaluation)). Step 20's report covers FinQA and TAT-DQA only.

### Models

| Name | Model | Config over the dataset's | Runs |
| --- | --- | --- | --- |
| `instruct` | `qwen3:4b-instruct-2507-q4_K_M` | – (`conf/config.yaml`'s) | all six |
| `larger` | `qwen3:30b-a3b-instruct-2507-q4_K_M` | `conf/eval/llm-larger.yaml` | all six |
| `thinking` | `qwen3:4b-thinking-2507-q4_K_M` | `conf/eval/llm-thinking.yaml` | `search`, the run its rule decides on |

The scripts start the LLM server `llm.server` in `conf/config.yaml` names. vLLM runs only the instruct model, as `Qwen/Qwen3-4B-Instruct-2507` in bf16 at the revision in `conf/config.yaml`, so its answers differ from Ollama's 4-bit model; its results go to their own folder. With `vllm`, `scripts/eval_answers.py` runs only the instruct model, and `--model larger` or `--model thinking` stops at once. Each run's `.json` records the server, the model and its revision; for Ollama, which has no revision, the model's digest from `/api/tags`.

Ollama sets the context per server, not per request: the thinking model has 20,480 tokens (12,288 more for its reasoning, so the sources keep the same room), the others 8,192. Started by hand, it needs Ollama restarted with that context, `OLLAMA_CONTEXT_LENGTH=20480 GPU=1 make up`.

### On a DGX Spark

Prepared as for the retrieval evaluation (above), in `tmux`:

```bash
uv run python scripts/eval_answers.py            # --dry-run prints the commands
```

1. **Checks, benchmark data and the FinQA and TAT-DQA databases,** as `scripts/eval_retrieval.py` does; done steps do nothing.
2. **Each model:** Ollama is restarted with the model's context, the model pulled if missing and loaded; the script stops unless Ollama reports that context and holds the whole model on the GPU. With vLLM, the Ollama container is removed and `vllm-server` started with the model, its revision and the context from `conf/config.yaml`, its weights from `GPU=1 make models`; the script stops unless vLLM's `/v1/models` reports that model with that context (`max_model_len`).
3. **Each dataset and run:** `eval answers --run <run>`; a run whose files exist goes on with `--resume`, so a finished run does nothing and a stopped one continues. Start the script again after an interruption. `--resume` refuses a run that ran with another setup, such as another commit; then delete its two files to start it anew.
4. **At the end,** the LLM server is restarted with `conf/config.yaml`'s model and context, and `.data/eval/answers-<split>-<host>-<time>.tar.gz` holds the report, the results and the logs (`.data/eval/answers-runs/<split>-<time>/`). Unpack it in the laptop's `.data/eval/`.

- **Order and time:** the instruct model, then the larger one, then the thinking model, each on FinQA then TAT-DQA; all dev questions (873 FinQA, 1,134 TAT-DQA). Estimated before the first run: about 12 h for the instruct model, 15–20 h for the larger one and 20–25 h for the thinking model's one run. Stopped early, the report shows what is done.
- **Only some:** `--model instruct --model larger`, `--run search` (for every model given).
- **Test, once, with the chosen settings:** `--split test --model instruct`, in `scripts/eval_test.sh`.

### Smoke run on the laptop

```bash
make up
uv run python scripts/eval_answers.py --smoke 2 --model instruct                  # every run
uv run python scripts/eval_answers.py --smoke 1 --model thinking --run dataset-text  # Ollama with 20,480 tokens
```

Without `--model`, it runs every model; the larger one doesn't fit in the laptop's memory. As the retrieval smoke run: the scorable questions with the smallest PDFs, a throwaway Postgres, everything in `.data/smoke/`, no GPU checks. Ollama is restarted without `compose.gpu.yaml`, so it runs on the CPU; `GPU=1 make up` puts it back on the GPU. vLLM runs only on the GPU, also in a smoke run, so a smoke run with `llm.server: vllm` needs a GPU machine such as the Spark. With only the smoke copy's PDFs, `hidden-pdf` has few or no other PDFs of the company to search. The numbers mean nothing; the run shows that the steps work together.

## Judge evaluation

Local LLM judges score FinanceBench's text answers, and your own labels show how far each judge can be trusted. Each judge applies two rules, each with two verdicts:

| Rule | The judge sees | Verdicts |
| --- | --- | --- |
| `correct` | the question, the expected answer and the system's answer | `correct`, `incorrect` |
| `supported` | the question, the answer with its formula, and the sources it cites; search runs only | `supported`, `unsupported` |

"Not found", sources only and errors are failures to answer, counted by code and never judged. Numbers are scored by code, as in the answer evaluation.

| Judge | `--judge` | Precision |
| --- | --- | --- |
| `gpt-oss:20b` | `gpt-oss` | MXFP4 |
| `qwen3:4b-instruct-2507-q4_K_M`, the answers' own model, as a baseline | `instruct` | Q4_K_M |

Both get temperature 0 and at most 4,096 tokens, gpt-oss's reasoning included, at its default reasoning effort. Ollama needs 16,384 tokens of context for them, because a `supported` request holds up to about 7,000 tokens of cited sources.

### The order

1. **On the Spark:** `scripts/eval_answers.py` answers FinanceBench with the other datasets, then `scripts/eval_judge.py` runs each judge (both are in `scripts/eval_dev.sh`). Bring back both archives and unpack them in the laptop's `.data/eval/`.
2. **On the laptop:** `uv run financial-rag eval judge-labels` draws 50 text answers into `.data/eval/financebench/judge_labels_dev.yaml`. It never replaces an existing file, so keep a copy of yours.
3. **Label every entry** before looking at any judge's verdicts: `correct` for every entry, `supported` for entries with sources. The file's header gives the method of the draw and the same definitions the judges get.
4. **`uv run financial-rag eval judge-report`** writes `.data/eval/judge_dev.md`.

### The labelling file

The draw takes the text answers of the three runs, each answer that a later run repeats (same question, text, unit, formula and cited sources) once, then `random.Random(20261209).sample()` takes 50, written in the drawn order. An entry:

```yaml
- key: search/financebench_id_00799
  question: ...
  expected: ...
  answer: ...
  unit: ''
  formula: null
  sources:          # only the cited ones; none for closed-book
  - id: 1
    file: financebench/pdfs/AMCOR_2023_10K.pdf
    text: |-
      ...
  correct: null     # correct or incorrect
  supported: null   # supported or unsupported; search runs only
  note: ''
```

The report stops if an entry has an unknown field or label, a `supported` label without sources, or an answer that isn't in its run's results as labelled any more.

### The report

- **Answers per run,** the judge jobs (model, revision, precision, GPU, requests without a verdict) and how many entries are labelled.
- **Judges' scores only once every entry is labelled.** Then, for each judge and rule: Cohen's kappa against your labels with a 95% interval that draws whole companies, the share of agreement, the confusion matrix, requests without a verdict, and seconds per request (p50/p95).
- **Results per run by judge:** numbers right by the strict score, text judged correct and supported, the overall share of questions answered right, and the reranker's change with the questions it made better and worse.
- **A request without a verdict counts as `incorrect` or `unsupported`,** in kappa and in the results, and is counted apart.
- **No rule chooses the judge.** With one labeller, how well two people agree is unknown, and with 50 labels kappa is uncertain by roughly ±0.2. The choice goes into `decisions.md`.
- **Test has no labels.** Judges are checked on dev only, and `eval judge-labels` draws from dev only. On test, the chosen judge scores the text answers once, and `eval judge-report --split test` shows only the answers per run, the judge jobs and the results per run by judge.

### On a DGX Spark

After `scripts/eval_answers.py`, in `tmux`:

```bash
uv run python scripts/eval_judge.py            # --dry-run prints the commands
```

The judges run on Ollama whatever `llm.server` says (`conf/eval/ollama.yaml`), so that both servers' answers are judged alike; a running `vllm` keeps running. For each judge, Ollama is restarted with the judge and 16,384 tokens, as for the answers; then `eval judge-export` writes the judge's job to `.data/eval/financebench/answers_<split>/<answer model>/judge-<judge>/`, and `jobs run` runs it, with the revision from `ollama list`, the precision from `ollama show` and the GPU from `nvidia-smi`. An exported job isn't exported again and a finished one doesn't run again; a job stopped while running runs anew. At the end, the LLM server `llm.server` names goes back to `conf/config.yaml`'s model and context, `eval judge-report` writes the report (without labels yet), and `.data/eval/judge-<split>-<host>-<time>.tar.gz` holds the report, the jobs and the logs. `--judge gpt-oss` runs only one judge; on test, only the judge chosen on dev runs, `--split test --judge <chosen>`.

### Smoke run on the laptop

```bash
uv run python scripts/eval_answers.py --smoke 1 --model instruct
uv run python scripts/eval_judge.py --smoke --judge instruct
```

The answers' smoke run picks FinanceBench's text question with the smallest PDF; the judges then run on the CPU on its answers in `.data/smoke/`.

### By hand

```bash
CONFIG_FILE=conf/config.yaml:conf/eval/financebench.yaml uv run financial-rag eval judge-export --judge gpt-oss:20b
uv run financial-rag jobs run .data/eval/financebench/answers_dev/qwen3-4b-instruct-2507-q4_K_M/judge-gpt-oss-20b \
  --base-url http://localhost:11434 --model-revision f38aa0c53da5 --precision MXFP4 --gpu none
CONFIG_FILE=conf/config.yaml:conf/eval/financebench.yaml uv run financial-rag eval judge-report
```

`jobs run` records each request's seconds next to its result.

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

## Questions about all companies

`financial-rag eval all-companies` asks eight fixed questions about fiscal year 2022, such as "Which companies had negative equity in fiscal year 2022?", within a split's companies. Test is the test half of `evals/datasets/financebench_splits.yaml`; dev is every other company of `evals/datasets/financebench_ciks.yaml` (22). The SEC's values give the expected answers. Only the evaluation reads them; the system reads its values from the PDFs.

| Run | What it does |
| --- | --- |
| `query-metrics` | `metrics load` for the split's companies, then `query_metrics` with each question's correct arguments |
| `check-each-company` | `check_each_company` with the correct arguments: one LLM call per company and question |
| `agent` | the agent with the question's wording and both tools; uses the `company_metrics` that `query-metrics` loaded |

Results go to `.data/eval/all_companies/<split>/<model>/<run>.jsonl` and `.json`. The report, `.data/eval/all_companies_<split>.md`, shows each run's precision and recall of the matches, correct values, missing companies, LLM calls and time; the agent's choices; how total equity was found against the SEC; and the companies where a run differs from the SEC, for the hand check. `financial-rag eval all-companies-report` rewrites it without answering anything. A company a run couldn't read counts as a missed match, never as a correct "no".

The SEC's company facts come from `financial-rag benchmarks sec-download`, into `.data/benchmarks/sec/`. It needs `SEC_USER_AGENT` in `.env`, a name and an email, which the SEC asks of every automated client. It checks each company's name at the SEC against the CIK file and saves no file whose name differs.

### On a DGX Spark

Prepared as for the retrieval evaluation (above), with `SEC_USER_AGENT` in `.env`, after `scripts/eval_answers.py` has built FinanceBench's database, in `tmux`:

```bash
uv run python scripts/eval_all_companies.py            # --dry-run prints the commands
```

1. **Checks, benchmark data and the SEC's company facts;** files already there aren't downloaded again.
2. **FinanceBench's database:** `db upgrade` adds `company_metrics`, and `import` marks the annual reports (`doc_type`); the workers only have work if the import found new PDFs.
3. **The LLM server** `llm.server` names, with the instruct model and its context.
4. **`eval all-companies`** runs `query-metrics`, `check-each-company` and `agent`, and writes the report.
5. **Packing:** `.data/eval/all-companies-<split>-<host>-<time>.tar.gz` holds the report, the results and the logs (`.data/eval/all-companies-runs/<split>-<time>/`). Unpack it in the laptop's `.data/eval/`.

- **Running it again** repeats every run, `metrics load` included; `--run agent` runs only the agent, on the metrics already loaded.
- **Test, once, after dev is approved:** `--split test`.
