"""Public benchmark data: pinned downloads into benchmarks_root, and loaders."""

import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import httpx
import yaml
from huggingface_hub import list_repo_tree, snapshot_download
from huggingface_hub.hf_api import RepoFile
from pydantic import BaseModel, ConfigDict, Field

from financial_rag.ingestion.metadata import ANNUAL, DocumentMetadata


@dataclass(frozen=True)
class HfDataset:
    repo_id: str
    # A commit hash, not a branch, so the files never change under the same pin.
    revision: str
    # Only matching files are downloaded. fnmatch patterns: * also matches /.
    patterns: tuple[str, ...]
    # Below benchmarks_root.
    folder: str


HF_DATASETS = (
    HfDataset(
        "G4KMU/t2-ragbench",
        "adf7fe1541ac37351ce1142544d8e3b43010ed92",
        # FinQA and TAT-DQA. Not ConvFinQA, whose PDFs are all in FinQA, and not
        # TAT-DQA's OCR files (.json), which the pipeline doesn't read.
        (
            "README.md",
            "data/FinQA/*",
            "data/TAT-DQA/*/metadata.jsonl",
            "data/TAT-DQA/*.pdf",
        ),
        "t2-ragbench",
    ),
    HfDataset(
        "PatronusAI/financebench",
        "e04404e3a97f69f79c14d42f24981a1c9c3bcd18",
        # The questions; the PDFs come from FinanceBench's GitHub repository.
        ("README.md", "financebench_merged.jsonl"),
        "financebench",
    ),
    HfDataset(
        "llamaindex/ParseBench-2",
        "1eb046be709727ed0bbd6f8e0f343049123aec60",
        # Two of its five table subsets: the broad one and the financial one.
        # Each page is a PDF and a test.json with the expected tables and the
        # scoring flags. Not the <subset>.jsonl indexes: they leave the flags out.
        ("README.md", "tables/*", "financial_tables/*"),
        "parsebench-2",
    ),
)


@dataclass(frozen=True)
class GithubRepo:
    name: str
    # A commit hash, not a branch, so the files never change under the same pin.
    revision: str
    # Below benchmarks_root.
    folder: str


# FinQA's evidence labels: the table rows and sentences each answer uses.
FINQA = GithubRepo("czyssrs/FinQA", "0f16e2867befa6840783e58be38c9efb9229d742", "finqa")
FINQA_FILES = ("dataset/train.json", "dataset/dev.json", "dataset/test.json")
# FinanceBench's PDFs: Hugging Face only has the questions.
FINANCEBENCH = GithubRepo(
    "patronus-ai/financebench",
    "cc39aeb4afdf33909ee1412188bf89035950c2eb",
    "financebench",
)
# Company, type and year of every filing in the repository.
FINANCEBENCH_DOCUMENTS = "data/financebench_document_information.jsonl"
# The fixed dev and test halves of FinanceBench's companies. Relative to the
# working directory, like conf/config.yaml.
FINANCEBENCH_SPLITS = Path("evals/datasets/financebench_splits.yaml")
# The CIK and SEC name of FinanceBench's companies with a 2022 10-K (step 23).
FINANCEBENCH_CIKS = Path("evals/datasets/financebench_ciks.yaml")
# TAT-DQA's page breaks labelled by hand for the merge evaluation (step 12).
PAGE_BREAKS = Path("evals/datasets/tatdqa_page_breaks.yaml")

# Each hash list, <name>.sha256 in benchmarks_root, covers the PDFs below its folder.
HASH_LISTS = {
    "finqa": "t2-ragbench/data/FinQA/",
    "tatdqa": "t2-ragbench/data/TAT-DQA/",
    "financebench": "financebench/pdfs/",
    "parsebench2": "parsebench-2/",
}

# The datasets with an evaluation database, so each gets a documents CSV.
METADATA_DATASETS: tuple[Literal["finqa", "tatdqa", "financebench"], ...] = (
    "finqa",
    "tatdqa",
    "financebench",
)

SPLITS = ("train", "dev", "test")
T2_FOLDERS = {"finqa": "FinQA", "tatdqa": "TAT-DQA"}
# FinQA's yes/no answers, as T²-RAGBench writes them.
YES_NO = {"yes": "1", "no": "0"}
# FinQA's tables as printed keep some HTML tags in their text: <i> and <sup>.
HTML_TAG = re.compile(r"<[^>]+>")


class TableRow(BaseModel):
    """A table row an answer uses, as FinQA labels it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["table_row"] = "table_row"
    # The row's number in FinQA's table of the page; row 0 is the header.
    row: int
    # FinQA's cells: lowercased, with spaces around punctuation ("$ 2457").
    cells: tuple[str, ...]


def row_label(text: str) -> str:
    """A row label as compared: lowercase letters and digits only.

    Drops what differs between FinQA's text and ours: spaces ("PricePaid"),
    punctuation, dot leaders, and the � Docling reads for some of them.
    """
    return re.sub(r"[^a-z0-9]", "", text.lower())


class Sentence(BaseModel):
    """A sentence of the page's text an answer uses, as FinQA labels it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["sentence"] = "sentence"
    text: str


class EvidencePage(BaseModel):
    """A page of the filing an answer uses, as FinanceBench labels it."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["page"] = "page"
    # Starts at 1, like ParsedDocument.
    page: int
    # The part of the page the answer uses.
    text: str


Evidence = Annotated[TableRow | Sentence | EvidencePage, Field(discriminator="kind")]


class FinancebenchSplits(BaseModel):
    """The companies of each half, as FINANCEBENCH_SPLITS lists them."""

    model_config = ConfigDict(extra="forbid")

    dev: list[str]
    test: list[str]


class Question(BaseModel):
    """A benchmark question in the same form for every dataset."""

    model_config = ConfigDict(frozen=True)

    id: str
    dataset: Literal["finqa", "tatdqa", "financebench"]
    split: Literal["train", "dev", "test"]
    question: str
    # As the dataset gives it; step 20 sets the scoring rules.
    answer: str
    # The PDF that answers it, below benchmarks_root.
    pdf: str
    pdf_sha256: str
    company: str
    # What the answer uses, where the dataset labels it.
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class FinqaMismatch:
    """A T²-RAGBench question whose FinQA entry has another file or answer."""

    id: str
    t2_pdf: str
    finqa_pdf: str
    t2_answer: str
    finqa_answer: str


class TablePage(BaseModel):
    """A ParseBench-2 page and the file with the tables a parser should read."""

    model_config = ConfigDict(frozen=True)

    # As ParseBench names it: <subset>/<file name without .pdf>.
    id: str
    subset: Literal["tables", "financial_tables"]
    # Below benchmarks_root.
    pdf: str
    pdf_sha256: str
    # ParseBench's test.json, below benchmarks_root: the expected page Markdown
    # and the scoring flags. Left to ParseBench's own loader to read.
    test_json: str


class FinqaPage(BaseModel):
    """A FinQA page and its table as printed, the reference for its values."""

    model_config = ConfigDict(frozen=True)

    # FinQA's file name, such as V/2008/page_17.pdf.
    id: str
    # Below benchmarks_root.
    pdf: str
    pdf_sha256: str
    # FinQA's table_ori without its HTML tags: the text as printed, such as
    # "$2,457". Not its table, lowercased and split as "$ 2457".
    table: tuple[tuple[str, ...], ...]


class PageBreak(BaseModel):
    """A TAT-DQA page break, labelled by hand, as PAGE_BREAKS lists it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Below benchmarks_root.
    pdf: str
    pdf_sha256: str
    # The break between this page and the next.
    page: int
    # The first table on the next page is the rest of the last one on this page.
    continues: bool
    reason: str


def download(root: Path, client: httpx.Client) -> None:
    """Download every pinned file that is missing or changed below root."""
    hashes = download_hf(root)
    # After Hugging Face: the FinanceBench questions decide which PDFs to get.
    hashes |= download_github(root, client)
    write_hash_lists(root, hashes)


def download_hf(root: Path) -> dict[str, str]:
    """Returns path below root -> SHA-256 of every PDF downloaded."""
    hashes: dict[str, str] = {}
    for dataset in HF_DATASETS:
        # With a commit hash as revision, a file already downloaded at that
        # commit and unchanged since is skipped without a request.
        snapshot_download(
            dataset.repo_id,
            repo_type="dataset",
            revision=dataset.revision,
            allow_patterns=list(dataset.patterns),
            local_dir=root / dataset.folder,
        )
        hashes |= hf_pdf_hashes(root, dataset)
    return hashes


def hf_pdf_hashes(root: Path, dataset: HfDataset) -> dict[str, str]:
    """SHA-256 of each PDF, backed by what the pinned commit lists for it."""
    files = list_repo_tree(
        dataset.repo_id,
        revision=dataset.revision,
        repo_type="dataset",
        recursive=True,
    )
    # The PDFs snapshot_download fetched: it matches the patterns the same way.
    pdfs = [
        f
        for f in files
        if isinstance(f, RepoFile)
        and f.path.endswith(".pdf")
        and any(fnmatchcase(f.path, pattern) for pattern in dataset.patterns)
    ]
    hashes = {}
    for pdf in pdfs:
        path = f"{dataset.folder}/{pdf.path}"
        # Git LFS records a file's SHA-256, so it is listed.
        if pdf.lfs is not None:
            hashes[path] = pdf.lfs.sha256
            continue
        # A plain git file only has its git hash listed: check the local copy
        # against it, then hash the same bytes.
        content = (root / path).read_bytes()
        if git_hash(content) != pdf.blob_id:
            raise ValueError(
                f"{dataset.repo_id}: {pdf.path} differs from commit {dataset.revision}"
            )
        hashes[path] = hashlib.sha256(content).hexdigest()
    return hashes


def download_github(root: Path, client: httpx.Client) -> dict[str, str]:
    """Returns path below root -> SHA-256 of FinanceBench's PDFs."""
    finqa = root / FINQA.folder
    fetch_files(client, FINQA, git_hashes(client, FINQA), FINQA_FILES, finqa)

    financebench = root / FINANCEBENCH.folder
    hashes = git_hashes(client, FINANCEBENCH)
    fetch_files(client, FINANCEBENCH, hashes, [FINANCEBENCH_DOCUMENTS], financebench)
    pdfs = financebench_pdfs(financebench)
    sha256 = fetch_files(client, FINANCEBENCH, hashes, pdfs, financebench)
    return {f"{FINANCEBENCH.folder}/{path}": value for path, value in sha256.items()}


def financebench_pdfs(folder: Path) -> list[str]:
    """The PDFs the questions use and the 10-Ks for 2022, each once."""
    questions = read_jsonl(folder / "financebench_merged.jsonl")
    documents = read_jsonl(folder / FINANCEBENCH_DOCUMENTS)
    names = {q["doc_name"] for q in questions} | {
        d["doc_name"]
        for d in documents
        if d["doc_type"] == "10k" and d["doc_period"] == 2022
    }
    return [f"pdfs/{name}.pdf" for name in sorted(names)]


def read_jsonl(file: Path) -> list[dict[str, Any]]:
    with file.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def git_hashes(client: httpx.Client, repo: GithubRepo) -> dict[str, str]:
    """Path -> git hash of every file in the repository at the pinned commit."""
    response = client.get(
        f"https://api.github.com/repos/{repo.name}/git/trees/{repo.revision}",
        params={"recursive": "1"},
    )
    response.raise_for_status()
    tree = response.json()["tree"]
    return {item["path"]: item["sha"] for item in tree if item["type"] == "blob"}


def fetch_files(
    client: httpx.Client,
    repo: GithubRepo,
    hashes: dict[str, str],
    paths: Iterable[str],
    folder: Path,
) -> dict[str, str]:
    """Download each path whose local copy is missing or has another git hash.

    Returns path -> SHA-256 of each file, from the bytes the git hash checked.
    """
    sha256 = {}
    for path in paths:
        target = folder / path
        content = target.read_bytes() if target.is_file() else None
        if content is None or git_hash(content) != hashes[path]:
            response = client.get(
                f"https://raw.githubusercontent.com/{repo.name}/{repo.revision}/{path}"
            )
            response.raise_for_status()
            content = response.content
            if git_hash(content) != hashes[path]:
                raise ValueError(
                    f"{repo.name}: {path} differs from commit {repo.revision}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            # Renamed only when complete, so an interrupted run leaves no half file.
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
        sha256[path] = hashlib.sha256(content).hexdigest()
    return sha256


def git_hash(content: bytes) -> str:
    """The hash git gives a file's content, as GitHub lists it in a tree."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def write_hash_lists(root: Path, hashes: dict[str, str]) -> None:
    """Write <name>.sha256 in sha256sum's format; an unchanged list isn't touched."""
    for name, folder in HASH_LISTS.items():
        text = "".join(
            f"{value}  {path}\n"
            for path, value in sorted(hashes.items())
            if path.startswith(folder)
        )
        file = root / f"{name}.sha256"
        if not file.is_file() or file.read_text(encoding="utf-8") != text:
            file.write_text(text, encoding="utf-8")


def read_hashes(root: Path, name: str) -> dict[str, str]:
    """Path below root -> SHA-256, from <name>.sha256."""
    lines = (root / f"{name}.sha256").read_text(encoding="utf-8").splitlines()
    return {path: value for value, path in (line.split("  ", 1) for line in lines)}


def load_t2_questions(
    root: Path, dataset: Literal["finqa", "tatdqa"]
) -> list[Question]:
    """Every split's questions; raises if any of their PDFs is missing."""
    hashes = read_hashes(root, dataset)
    questions, missing = [], []
    for split in SPLITS:
        folder = f"t2-ragbench/data/{T2_FOLDERS[dataset]}/{split}"
        rows = read_jsonl(root / folder / "metadata.jsonl")
        evidence = (
            finqa_evidence(root, split, rows)
            if dataset == "finqa"
            else [()] * len(rows)
        )
        for row, row_evidence in zip(rows, evidence, strict=True):
            pdf = f"{folder}/{row['file_name']}"
            if pdf not in hashes:
                missing.append(f"{row['id']} ({pdf})")
                continue
            questions.append(
                Question(
                    id=row["id"],
                    dataset=dataset,
                    split=split,
                    question=row["question"],
                    # The dataset card: "reformulated numeric answer used for
                    # evaluation".
                    answer=row["program_answer"],
                    pdf=pdf,
                    pdf_sha256=hashes[pdf],
                    company=row["company_name"],
                    evidence=row_evidence,
                )
            )
    if missing:
        raise ValueError(f"PDF missing for {dataset} questions: {', '.join(missing)}")
    return questions


def load_t2_contexts(
    root: Path, dataset: Literal["finqa", "tatdqa"], split: str
) -> dict[str, str]:
    """Each question's text of its PDF as T²-RAGBench gives it (its context
    field), by question id; step 20 answers from it."""
    folder = f"t2-ragbench/data/{T2_FOLDERS[dataset]}/{split}"
    return {
        row["id"]: row["context"]
        for row in read_jsonl(root / folder / "metadata.jsonl")
    }


def finqa_evidence(
    root: Path, split: str, rows: list[dict[str, Any]]
) -> list[tuple[Evidence, ...]]:
    """FinQA's labels for T²-RAGBench's questions, joined by position.

    A question whose FinQA entry has another file or answer gets none.
    """
    return [
        label_evidence(label) if finqa_matches(row, label) else ()
        for row, label in zip(rows, read_finqa(root, split), strict=True)
    ]


def finqa_mismatches(root: Path) -> list[FinqaMismatch]:
    """The questions finqa_evidence gives no evidence, for a check by hand."""
    mismatches = []
    for split in SPLITS:
        rows = read_jsonl(
            root / "t2-ragbench" / "data" / "FinQA" / split / "metadata.jsonl"
        )
        for row, label in zip(rows, read_finqa(root, split), strict=True):
            if not finqa_matches(row, label):
                mismatches.append(
                    FinqaMismatch(
                        id=row["id"],
                        t2_pdf=row["file_name"],
                        finqa_pdf=label["filename"],
                        t2_answer=row["program_answer"],
                        finqa_answer=str(label["qa"]["exe_ans"]),
                    )
                )
    return mismatches


def read_finqa(root: Path, split: str) -> list[dict[str, Any]]:
    file = root / FINQA.folder / "dataset" / f"{split}.json"
    entries: list[dict[str, Any]] = json.loads(file.read_text(encoding="utf-8"))
    return entries


def finqa_matches(row: dict[str, Any], label: dict[str, Any]) -> bool:
    """Same file and the same answer, allowing for FinQA's rounding and yes/no."""
    if row["file_name"] != f"pdf/{label['filename']}":
        return False
    answer = label["qa"]["exe_ans"]
    program_answer: str = row["program_answer"]
    if isinstance(answer, str):
        return YES_NO.get(answer) == program_answer
    # FinQA rounds its calculated answers to 5 decimals.
    return math.isclose(answer, float(program_answer), abs_tol=1e-5)


def label_evidence(label: dict[str, Any]) -> tuple[Evidence, ...]:
    """FinQA's gold_inds: "table_<row>" or "text_<sentence>", each with its text."""
    evidence: list[Evidence] = []
    for key, text in label["qa"]["gold_inds"].items():
        kind, number = key.rsplit("_", 1)
        if kind == "table":
            cells = tuple(label["table"][int(number)])
            evidence.append(TableRow(row=int(number), cells=cells))
        else:
            evidence.append(Sentence(text=text))
    return tuple(evidence)


def load_parsebench2_pages(root: Path) -> list[TablePage]:
    """Every page the pinned commit lists; raises if any PDF has no test.json."""
    pages, missing = [], []
    for pdf, sha256 in sorted(read_hashes(root, "parsebench2").items()):
        path = PurePosixPath(pdf)
        # ParseBench names it after the PDF: <name>.test.json next to <name>.pdf.
        test_json = str(path.with_suffix(".test.json"))
        if not (root / test_json).is_file():
            missing.append(pdf)
            continue
        pages.append(
            TablePage(
                id=f"{path.parent.name}/{path.stem}",
                subset=path.parent.name,
                pdf=pdf,
                pdf_sha256=sha256,
                test_json=test_json,
            )
        )
    if missing:
        raise ValueError(
            f"test.json missing for ParseBench-2 pages: {', '.join(missing)}"
        )
    return pages


def load_finqa_pages(root: Path, split: str) -> list[FinqaPage]:
    """Each page of a FinQA split once, in FinQA's order; raises if a PDF is missing.

    FinQA has an entry per question, and a page has up to several questions.
    """
    hashes = read_hashes(root, "finqa")
    seen: set[str] = set()
    pages, missing = [], []
    for entry in read_finqa(root, split):
        name = entry["filename"]
        if name in seen:
            continue
        seen.add(name)
        pdf = f"t2-ragbench/data/FinQA/{split}/pdf/{name}"
        if pdf not in hashes:
            missing.append(pdf)
            continue
        table = tuple(
            tuple(HTML_TAG.sub("", cell) for cell in row) for row in entry["table_ori"]
        )
        pages.append(FinqaPage(id=name, pdf=pdf, pdf_sha256=hashes[pdf], table=table))
    if missing:
        raise ValueError(f"PDF missing for FinQA {split} pages: {', '.join(missing)}")
    return pages


def load_page_breaks(root: Path, file: Path) -> list[PageBreak]:
    """The labelled page breaks; raises if a PDF isn't in TAT-DQA's hash list."""
    hashes = read_hashes(root, "tatdqa")
    breaks, missing = [], []
    for entry in yaml.safe_load(file.read_text(encoding="utf-8")):
        pdf = entry.get("pdf")
        if pdf not in hashes:
            missing.append(str(pdf))
            continue
        breaks.append(PageBreak.model_validate({**entry, "pdf_sha256": hashes[pdf]}))
    if missing:
        raise ValueError(f"PDF missing for labelled page breaks: {', '.join(missing)}")
    return breaks


def load_financebench_questions(root: Path, splits_file: Path) -> list[Question]:
    """Every question, in the half of its company; raises if a PDF is missing."""
    data = yaml.safe_load(splits_file.read_text(encoding="utf-8"))
    splits = FinancebenchSplits.model_validate(data)
    both = sorted(set(splits.dev) & set(splits.test))
    if both:
        raise ValueError(f"In both halves of {splits_file}: {', '.join(both)}")
    split_of = {company: "dev" for company in splits.dev} | {
        company: "test" for company in splits.test
    }
    rows = read_jsonl(root / "financebench" / "financebench_merged.jsonl")
    neither = sorted({row["company"] for row in rows} - split_of.keys())
    if neither:
        raise ValueError(f"In neither half of {splits_file}: {', '.join(neither)}")

    hashes = read_hashes(root, "financebench")
    pdf_of = {
        row["financebench_id"]: f"financebench/pdfs/{row['doc_name']}.pdf"
        for row in rows
    }
    missing = [f"{qid} ({pdf})" for qid, pdf in pdf_of.items() if pdf not in hashes]
    if missing:
        raise ValueError(
            f"PDF missing for financebench questions: {', '.join(missing)}"
        )
    return [
        Question(
            id=row["financebench_id"],
            dataset="financebench",
            split=split_of[row["company"]],
            question=row["question"],
            answer=row["answer"],
            pdf=pdf_of[row["financebench_id"]],
            pdf_sha256=hashes[pdf_of[row["financebench_id"]]],
            company=row["company"],
            # Every evidence item is on the question's own filing.
            evidence=tuple(
                # FinanceBench counts pages from 0.
                EvidencePage(
                    page=item["evidence_page_num"] + 1, text=item["evidence_text"]
                )
                for item in row["evidence"]
            ),
        )
        for row in rows
    ]


def benchmark_metadata(
    root: Path, name: Literal["finqa", "tatdqa", "financebench"]
) -> dict[str, DocumentMetadata]:
    """The rows of the dataset's documents CSV, for `import --metadata`.

    Paths are relative to the dataset's folder in HASH_LISTS, the archive_root
    of its config file. FinQA and TAT-DQA: one row per PDF a question uses, with
    T²-RAGBench's company and report year; they have no title. FinanceBench:
    one row per downloaded PDF, from its document list, titled with its document
    name. Raises if two rows for one PDF disagree or a PDF isn't in the hash list.
    """
    folder = HASH_LISTS[name]
    hashes = read_hashes(root, name)
    found: list[tuple[str, DocumentMetadata]] = []
    problems: set[str] = set()
    if name == "financebench":
        documents = {
            document["doc_name"]: document
            for document in read_jsonl(
                root / FINANCEBENCH.folder / FINANCEBENCH_DOCUMENTS
            )
        }
        for pdf in hashes:
            document = documents.get(PurePosixPath(pdf).stem)
            if document is None:
                problems.add(f"{pdf}: not in {FINANCEBENCH_DOCUMENTS}")
                continue
            metadata = DocumentMetadata(
                company=document["company"],
                title=document["doc_name"],
                report_year=document["doc_period"],
                # Only the 10-K is the annual report; a glossy annual report of
                # the same year (10k_annualreport) keeps its own type.
                doc_type=ANNUAL
                if document["doc_type"] == "10k"
                else document["doc_type"],
            )
            found.append((pdf, metadata))
    else:
        for split in SPLITS:
            for row in read_jsonl(root / folder / split / "metadata.jsonl"):
                metadata = DocumentMetadata(
                    company=row["company_name"], report_year=row["report_year"]
                )
                found.append((f"{folder}{split}/{row['file_name']}", metadata))

    rows: dict[str, DocumentMetadata] = {}
    for pdf, metadata in found:
        if pdf not in hashes:
            problems.add(f"{pdf}: not in {name}.sha256")
        elif rows.setdefault(pdf, metadata) != metadata:
            problems.add(f"{pdf}: questions give different metadata")
    if problems:
        raise ValueError(f"No metadata for {name}:\n" + "\n".join(sorted(problems)))
    return {pdf.removeprefix(folder): metadata for pdf, metadata in rows.items()}


def benchmark_counts(
    root: Path, document_hashes: set[str]
) -> tuple[dict[str, int], int]:
    """How many documents are in each hash list, and how many are in none.

    A PDF in two benchmarks counts for both.
    """
    lists = {name: set(read_hashes(root, name).values()) for name in HASH_LISTS}
    per_list = {name: len(document_hashes & hashes) for name, hashes in lists.items()}
    return per_list, len(document_hashes - set().union(*lists.values()))
