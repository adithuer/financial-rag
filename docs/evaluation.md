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
