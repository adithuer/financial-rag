import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from huggingface_hub.hf_api import RepoFile, RepoFolder
from huggingface_hub.utils import filter_repo_objects
from pydantic import ValidationError

from financial_rag.evaluation import benchmarks
from financial_rag.evaluation.benchmarks import (
    FINANCEBENCH,
    FINANCEBENCH_DOCUMENTS,
    FINANCEBENCH_SPLITS,
    FINQA,
    HF_DATASETS,
    PAGE_BREAKS,
    SPLITS,
    EvidencePage,
    FinqaMismatch,
    FinqaPage,
    GithubRepo,
    HfDataset,
    PageBreak,
    Question,
    Sentence,
    TablePage,
    TableRow,
    benchmark_counts,
    benchmark_metadata,
    download,
    download_github,
    download_hf,
    finqa_matches,
    finqa_mismatches,
    git_hash,
    hf_pdf_hashes,
    load_financebench_questions,
    load_finqa_pages,
    load_page_breaks,
    load_parsebench2_pages,
    load_t2_questions,
    write_hash_lists,
)
from financial_rag.ingestion.metadata import DocumentMetadata


def dataset(repo_id: str) -> HfDataset:
    return next(d for d in HF_DATASETS if d.repo_id == repo_id)


def selected(repo_id: str, paths: list[str]) -> list[str]:
    """The paths snapshot_download would fetch, matched by huggingface_hub itself."""
    patterns = list(dataset(repo_id).patterns)
    return list(filter_repo_objects(paths, allow_patterns=patterns))


def test_every_dataset_is_pinned_to_a_commit() -> None:
    for d in HF_DATASETS:
        assert re.fullmatch(r"[0-9a-f]{40}", d.revision), d.repo_id


def test_t2_ragbench_patterns_keep_finqa_and_tat_dqa_pdfs_only() -> None:
    keep = [
        "README.md",
        "data/FinQA/dev/metadata.jsonl",
        "data/FinQA/dev/pdf/AAL/2013/page_15.pdf",
        "data/TAT-DQA/test/metadata.jsonl",
        "data/TAT-DQA/test/raw/003755794bbbbcffd0667b9600aeb0be.pdf",
    ]
    drop = [
        "data/ConvFinQA/turn_0.jsonl",
        "data/ConvFinQA/pdf/AAL/2013/page_15.pdf",
        "data/TAT-DQA/test/raw/003755794bbbbcffd0667b9600aeb0be.json",
    ]
    assert selected("G4KMU/t2-ragbench", keep + drop) == keep


def test_parsebench2_patterns_keep_two_table_subsets() -> None:
    keep = [
        "README.md",
        "tables/0000027_page1.pdf",
        "tables/0000027_page1.test.json",
        "financial_tables/10k-2026-08-13_page1.pdf",
        "financial_tables/10k-2026-08-13_page1.test.json",
    ]
    drop = [
        "tables.jsonl",
        "financial_tables.jsonl",
        "dense_tables/d_page1.pdf",
        "layout/l_page1.pdf",
        "CHANGELOG.md",
    ]
    assert selected("llamaindex/ParseBench-2", keep + drop) == keep


def test_financebench_patterns_keep_the_questions() -> None:
    paths = ["README.md", "financebench_merged.jsonl", ".gitattributes"]
    assert selected("PatronusAI/financebench", paths) == paths[:2]


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


# Each PDF twice, as when several questions use one filing.
FINANCEBENCH_QUESTIONS = jsonl(
    [{"doc_name": "B_2021_10K"}, {"doc_name": "A_2022_10K"}] * 2
)

# What the fake Hugging Face serves at the pinned commits:
# repository -> path -> (content, stored with Git LFS).
HF_FILES: dict[str, dict[str, tuple[bytes, bool]]] = {
    "G4KMU/t2-ragbench": {
        "README.md": (b"card", False),
        "data/FinQA/dev/metadata.jsonl": (b"{}", False),
        "data/FinQA/dev/pdf/V/2008/page_17.pdf": (b"finqa", True),
        "data/TAT-DQA/test/raw/abc.json": (b"{}", False),
        "data/TAT-DQA/test/raw/abc.pdf": (b"tatdqa", True),
        "data/ConvFinQA/pdf/V/2008/page_17.pdf": (b"convfinqa", True),
    },
    "PatronusAI/financebench": {
        "financebench_merged.jsonl": (FINANCEBENCH_QUESTIONS, False),
    },
    "llamaindex/ParseBench-2": {
        "tables/t1.pdf": (b"table 1", True),
        "tables/t1.test.json": (b"{}", False),
        "financial_tables/f1.pdf": (b"table 2", False),
        "layout/l1.pdf": (b"layout", True),
    },
}


def listed(path: str, content: bytes, lfs: bool) -> RepoFile:
    """A file as list_repo_tree returns it; only Git LFS lists its SHA-256."""
    info = {"size": len(content), "oid": sha256(content), "pointerSize": 130}
    return RepoFile(
        path=path, size=len(content), oid=git_hash(content), lfs=info if lfs else None
    )


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Fakes Hugging Face; returns the snapshot_download calls."""
    calls: list[dict[str, Any]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, **kwargs})
        files = HF_FILES[repo_id]
        for path in filter_repo_objects(files, allow_patterns=kwargs["allow_patterns"]):
            target = kwargs["local_dir"] / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[path][0])
        return str(kwargs["local_dir"])

    def fake_list_repo_tree(
        repo_id: str, **kwargs: Any
    ) -> Iterator[RepoFile | RepoFolder]:
        pinned = dataset(repo_id).revision
        assert kwargs == {"revision": pinned, "repo_type": "dataset", "recursive": True}
        folders = [RepoFolder(path="data", oid="0" * 40)]
        return iter(
            folders
            + [listed(path, *served) for path, served in HF_FILES[repo_id].items()]
        )

    monkeypatch.setattr(benchmarks, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(benchmarks, "list_repo_tree", fake_list_repo_tree)
    return calls


def test_download_fetches_each_dataset_at_its_commit(
    tmp_path: Path, fake_hf: list[dict[str, Any]]
) -> None:
    download_hf(tmp_path)

    assert fake_hf == [
        {
            "repo_id": d.repo_id,
            "repo_type": "dataset",
            "revision": d.revision,
            "allow_patterns": list(d.patterns),
            "local_dir": tmp_path / d.folder,
        }
        for d in HF_DATASETS
    ]


def test_hf_hashes_cover_the_downloaded_pdfs(
    tmp_path: Path, fake_hf: list[dict[str, Any]]
) -> None:
    # t1 from its listed SHA-256 (Git LFS), f1 from the checked local file.
    assert download_hf(tmp_path) == {
        "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_17.pdf": sha256(b"finqa"),
        "t2-ragbench/data/TAT-DQA/test/raw/abc.pdf": sha256(b"tatdqa"),
        "parsebench-2/tables/t1.pdf": sha256(b"table 1"),
        "parsebench-2/financial_tables/f1.pdf": sha256(b"table 2"),
    }


def test_pdf_without_git_lfs_that_differs_from_the_commit_stops(
    tmp_path: Path, fake_hf: list[dict[str, Any]]
) -> None:
    pdf = tmp_path / "parsebench-2" / "financial_tables" / "f1.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"edited")

    with pytest.raises(ValueError, match="financial_tables/f1.pdf differs from commit"):
        hf_pdf_hashes(tmp_path, dataset("llamaindex/ParseBench-2"))


# What the fake GitHub serves at the pinned commits: repository -> path -> content.
GITHUB: dict[GithubRepo, dict[str, bytes]] = {
    FINQA: {
        "dataset/train.json": b"[1]",
        "dataset/dev.json": b"[2]",
        "dataset/test.json": b"[3]",
        "README.md": b"FinQA",
    },
    FINANCEBENCH: {
        FINANCEBENCH_DOCUMENTS: jsonl(
            [
                {"doc_name": "A_2022_10K", "doc_type": "10k", "doc_period": 2022},
                {"doc_name": "B_2021_10K", "doc_type": "10k", "doc_period": 2021},
                {"doc_name": "C_2022_10Q", "doc_type": "10q", "doc_period": 2022},
                {"doc_name": "D_2022_10K", "doc_type": "10k", "doc_period": 2022},
            ]
        ),
        "pdfs/A_2022_10K.pdf": b"%PDF A",
        "pdfs/B_2021_10K.pdf": b"%PDF B",
        "pdfs/C_2022_10Q.pdf": b"%PDF C",
        "pdfs/D_2022_10K.pdf": b"%PDF D",
        "pdfs/E_2020_10K.pdf": b"%PDF E",
    },
}


class FakeGithub:
    """Serves GITHUB at the pinned commits and records every URL asked for.

    `served` replaces the content of a path, while its tree keeps the hash of
    the original, as if the download had been corrupted.
    """

    def __init__(self, served: dict[str, bytes] | None = None) -> None:
        self.served = served or {}
        self.requested: list[str] = []

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        for repo, files in GITHUB.items():
            tree_url = (
                f"https://api.github.com/repos/{repo.name}/git/trees/{repo.revision}"
            )
            if url == tree_url + "?recursive=1":
                tree = [
                    {"path": path, "type": "blob", "sha": git_hash(content)}
                    for path, content in files.items()
                ]
                folders = [{"path": "pdfs", "type": "tree", "sha": "0" * 40}]
                return httpx.Response(200, json={"tree": tree + folders})
            raw = f"https://raw.githubusercontent.com/{repo.name}/{repo.revision}/"
            if url.startswith(raw) and url.removeprefix(raw) in files:
                path = url.removeprefix(raw)
                return httpx.Response(200, content=self.served.get(path, files[path]))
        return httpx.Response(404)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """benchmarks_root after the Hugging Face download, which has the questions."""
    (tmp_path / "financebench").mkdir()
    (tmp_path / "financebench" / "financebench_merged.jsonl").write_bytes(
        FINANCEBENCH_QUESTIONS
    )
    return tmp_path


def files_below(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_git_hash_is_the_hash_git_gives_a_file() -> None:
    # printf 'hello\n' | git hash-object --stdin
    assert git_hash(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_github_download_gets_the_pinned_files(root: Path) -> None:
    github = FakeGithub()
    hashes = download_github(root, github.client())

    finqa, financebench = GITHUB[FINQA], GITHUB[FINANCEBENCH]
    # Question PDFs (A also a 2022 10-K) and the other 2022 10-K (D), each once.
    assert files_below(root) == {
        "finqa/dataset/train.json": finqa["dataset/train.json"],
        "finqa/dataset/dev.json": finqa["dataset/dev.json"],
        "finqa/dataset/test.json": finqa["dataset/test.json"],
        "financebench/financebench_merged.jsonl": (
            root / "financebench" / "financebench_merged.jsonl"
        ).read_bytes(),
        f"financebench/{FINANCEBENCH_DOCUMENTS}": financebench[FINANCEBENCH_DOCUMENTS],
        "financebench/pdfs/A_2022_10K.pdf": financebench["pdfs/A_2022_10K.pdf"],
        "financebench/pdfs/B_2021_10K.pdf": financebench["pdfs/B_2021_10K.pdf"],
        "financebench/pdfs/D_2022_10K.pdf": financebench["pdfs/D_2022_10K.pdf"],
    }
    # Two file lists, then each file once.
    assert len(github.requested) == len(set(github.requested)) == 2 + 7
    assert hashes == {
        f"financebench/{pdf}": sha256(financebench[pdf])
        for pdf in ("pdfs/A_2022_10K.pdf", "pdfs/B_2021_10K.pdf", "pdfs/D_2022_10K.pdf")
    }


def test_second_github_download_only_lists_the_files(root: Path) -> None:
    first = download_github(root, FakeGithub().client())
    before = files_below(root)
    github = FakeGithub()
    second = download_github(root, github.client())

    assert files_below(root) == before
    # The hashes of skipped files come from the files on disk.
    assert second == first
    assert [url.split("?")[0].rsplit("/", 1)[1] for url in github.requested] == [
        FINQA.revision,
        FINANCEBENCH.revision,
    ]


def test_changed_file_is_downloaded_again(root: Path) -> None:
    download_github(root, FakeGithub().client())
    (root / "finqa" / "dataset" / "dev.json").write_bytes(b"edited")
    github = FakeGithub()
    download_github(root, github.client())

    assert (root / "finqa" / "dataset" / "dev.json").read_bytes() == b"[2]"
    assert [url for url in github.requested if "raw.githubusercontent" in url] == [
        f"https://raw.githubusercontent.com/{FINQA.name}/{FINQA.revision}/dataset/dev.json"
    ]


def test_content_that_differs_from_the_commit_is_not_saved(root: Path) -> None:
    github = FakeGithub(served={"dataset/dev.json": b"[broken"})

    with pytest.raises(ValueError, match="dataset/dev.json differs from commit"):
        download_github(root, github.client())
    assert not (root / "finqa" / "dataset" / "dev.json").exists()
    assert not list(root.rglob("*.tmp"))


def test_download_writes_one_hash_list_per_dataset(
    root: Path, fake_hf: list[dict[str, Any]]
) -> None:
    download(root, FakeGithub().client())

    financebench = GITHUB[FINANCEBENCH]
    assert {f.name: f.read_text() for f in root.glob("*.sha256")} == {
        "finqa.sha256": (
            f"{sha256(b'finqa')}  t2-ragbench/data/FinQA/dev/pdf/V/2008/page_17.pdf\n"
        ),
        "tatdqa.sha256": f"{sha256(b'tatdqa')}  t2-ragbench/data/TAT-DQA/test/raw/abc.pdf\n",
        "financebench.sha256": "".join(
            f"{sha256(financebench[f'pdfs/{name}.pdf'])}  financebench/pdfs/{name}.pdf\n"
            for name in ("A_2022_10K", "B_2021_10K", "D_2022_10K")
        ),
        "parsebench2.sha256": (
            f"{sha256(b'table 2')}  parsebench-2/financial_tables/f1.pdf\n"
            f"{sha256(b'table 1')}  parsebench-2/tables/t1.pdf\n"
        ),
    }


def test_unchanged_hash_list_is_not_written_again(tmp_path: Path) -> None:
    pdf = "parsebench-2/tables/t1.pdf"
    write_hash_lists(tmp_path, {pdf: "a" * 64})
    hash_list = tmp_path / "parsebench2.sha256"
    os.utime(hash_list, (0, 0))

    write_hash_lists(tmp_path, {pdf: "a" * 64})
    assert hash_list.stat().st_mtime == 0

    write_hash_lists(tmp_path, {pdf: "b" * 64})
    assert hash_list.read_text() == f"{'b' * 64}  {pdf}\n"


def t2_row(number: int, file_name: str, answer: str = "") -> dict[str, Any]:
    """A question as T²-RAGBench gives it, with some of its other fields."""
    return {
        "id": f"finqa_dev_{number}",
        "question": f"Question {number}?",
        "program_answer": answer or f"{number}.5",
        "original_answer": f"{number}.50",
        "file_name": f"pdf/{file_name}",
        "company_name": "Visa Inc.",
        "company_symbol": "V",
        "report_year": 2008,
    }


# A FinQA table: row 0 is the header.
FINQA_TABLE = [["", "2008", "2007"], ["revenue", "$ 1.5", "$ 1.2"]]


def finqa_entry(
    file_name: str, answer: float | str, gold_inds: dict[str, str] | None = None
) -> dict[str, Any]:
    """An entry of FinQA's dataset/<split>.json, with some of its other fields."""
    return {
        "filename": file_name,
        "table": FINQA_TABLE,
        "qa": {
            "exe_ans": answer,
            "answer": "",
            "gold_inds": gold_inds or {"text_0": "revenue grew ."},
        },
    }


def write_finqa_split(
    root: Path, split: str, pairs: list[tuple[dict[str, Any], dict[str, Any]]]
) -> None:
    """T²-RAGBench's questions and FinQA's entries, at the same positions."""
    folder = root / "t2-ragbench" / "data" / "FinQA" / split
    folder.mkdir(parents=True)
    (folder / "metadata.jsonl").write_bytes(jsonl([t2 for t2, _ in pairs]))
    (root / "finqa" / "dataset").mkdir(parents=True, exist_ok=True)
    entries = json.dumps([entry for _, entry in pairs])
    (root / "finqa" / "dataset" / f"{split}.json").write_text(entries)


def test_load_t2_questions_reads_every_split(tmp_path: Path) -> None:
    gold = {"table_1": "the revenue of 2008 is $ 1.5 ;", "text_3": "revenue grew ."}
    write_finqa_split(
        tmp_path,
        "train",
        [(t2_row(1, "V/2008/page_1.pdf"), finqa_entry("V/2008/page_1.pdf", 1.5, gold))],
    )
    write_finqa_split(
        tmp_path,
        "dev",
        [(t2_row(2, "V/2008/page_2.pdf"), finqa_entry("V/2008/page_2.pdf", 2.5))],
    )
    write_finqa_split(tmp_path, "test", [])
    train_pdf = "t2-ragbench/data/FinQA/train/pdf/V/2008/page_1.pdf"
    dev_pdf = "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_2.pdf"
    write_hash_lists(tmp_path, {train_pdf: "1" * 64, dev_pdf: "2" * 64})

    row = TableRow(row=1, cells=("revenue", "$ 1.5", "$ 1.2"))
    assert load_t2_questions(tmp_path, "finqa") == [
        Question(
            id=f"finqa_dev_{n}",
            dataset="finqa",
            split=split,
            question=f"Question {n}?",
            answer=f"{n}.5",
            pdf=pdf,
            pdf_sha256=str(n) * 64,
            company="Visa Inc.",
            evidence=evidence,
        )
        for n, split, pdf, evidence in [
            (1, "train", train_pdf, (row, Sentence(text="revenue grew ."))),
            (2, "dev", dev_pdf, (Sentence(text="revenue grew ."),)),
        ]
    ]


def test_tat_dqa_questions_have_no_evidence(tmp_path: Path) -> None:
    for split in SPLITS:
        folder = tmp_path / "t2-ragbench" / "data" / "TAT-DQA" / split
        folder.mkdir(parents=True)
        rows = [t2_row(1, "abc.pdf")] if split == "dev" else []
        (folder / "metadata.jsonl").write_bytes(jsonl(rows))
    write_hash_lists(tmp_path, {"t2-ragbench/data/TAT-DQA/dev/pdf/abc.pdf": "1" * 64})

    [question] = load_t2_questions(tmp_path, "tatdqa")
    assert question.evidence == ()


@pytest.mark.parametrize(
    ("program_answer", "finqa_answer", "same"),
    [
        ("24.923076923076923", 24.92308, True),  # FinQA rounds to 5 decimals
        ("-0.3740000000000001", -0.374, True),
        ("0.128525", 0.12853, True),  # exactly halfway, with float error
        ("0.9405529806215628", 13.89356, False),
        ("18813643.0", 1273628.0, False),
        ("1", "yes", True),
        ("0", "no", True),
        ("1", "no", False),
    ],
)
def test_finqa_answers_match_within_rounding(
    program_answer: str, finqa_answer: float | str, same: bool
) -> None:
    row = t2_row(1, "V/2008/page_1.pdf", program_answer)
    assert finqa_matches(row, finqa_entry("V/2008/page_1.pdf", finqa_answer)) is same


def test_finqa_entry_for_another_file_does_not_match() -> None:
    row = t2_row(1, "V/2008/page_1.pdf", "1.5")
    assert not finqa_matches(row, finqa_entry("V/2008/page_2.pdf", 1.5))


def test_mismatched_question_gets_no_evidence_and_is_listed(tmp_path: Path) -> None:
    write_finqa_split(
        tmp_path,
        "train",
        [
            (t2_row(1, "V/2008/page_1.pdf"), finqa_entry("V/2008/page_1.pdf", 1.5)),
            (t2_row(2, "V/2008/page_1.pdf"), finqa_entry("V/2008/page_1.pdf", 9.0)),
        ],
    )
    write_finqa_split(tmp_path, "dev", [])
    write_finqa_split(tmp_path, "test", [])
    write_hash_lists(
        tmp_path, {"t2-ragbench/data/FinQA/train/pdf/V/2008/page_1.pdf": "1" * 64}
    )

    questions = load_t2_questions(tmp_path, "finqa")
    assert [bool(q.evidence) for q in questions] == [True, False]
    assert finqa_mismatches(tmp_path) == [
        FinqaMismatch(
            id="finqa_dev_2",
            t2_pdf="pdf/V/2008/page_1.pdf",
            finqa_pdf="V/2008/page_1.pdf",
            t2_answer="2.5",
            finqa_answer="9.0",
        )
    ]


def test_load_t2_questions_names_every_missing_pdf(tmp_path: Path) -> None:
    for number, split in enumerate(SPLITS, start=1):
        name = f"V/2008/page_{number}.pdf"
        pair = (t2_row(number, name), finqa_entry(name, number + 0.5))
        write_finqa_split(tmp_path, split, [pair])
    pdf = "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_2.pdf"
    write_hash_lists(tmp_path, {pdf: "2" * 64})

    with pytest.raises(ValueError) as error:
        load_t2_questions(tmp_path, "finqa")
    assert str(error.value) == (
        "PDF missing for finqa questions: "
        "finqa_dev_1 (t2-ragbench/data/FinQA/train/pdf/V/2008/page_1.pdf), "
        "finqa_dev_3 (t2-ragbench/data/FinQA/test/pdf/V/2008/page_3.pdf)"
    )


def write_test_jsons(root: Path, pdfs: list[str]) -> None:
    """The test.json next to each PDF, named as ParseBench names it."""
    for pdf in pdfs:
        test_json = root / (pdf.removesuffix(".pdf") + ".test.json")
        test_json.parent.mkdir(parents=True, exist_ok=True)
        test_json.write_text('{"expected_markdown": "<table></table>"}')


def test_load_parsebench2_pages(tmp_path: Path) -> None:
    # A dot in the name, as in ParseBench's 1212.1661v1_page7.pdf.
    table = "parsebench-2/tables/1212.1661v1_page7.pdf"
    financial = "parsebench-2/financial_tables/10k_page1.pdf"
    write_hash_lists(tmp_path, {table: "1" * 64, financial: "2" * 64})
    write_test_jsons(tmp_path, [table, financial])

    assert load_parsebench2_pages(tmp_path) == [
        TablePage(
            id="financial_tables/10k_page1",
            subset="financial_tables",
            pdf=financial,
            pdf_sha256="2" * 64,
            test_json="parsebench-2/financial_tables/10k_page1.test.json",
        ),
        TablePage(
            id="tables/1212.1661v1_page7",
            subset="tables",
            pdf=table,
            pdf_sha256="1" * 64,
            test_json="parsebench-2/tables/1212.1661v1_page7.test.json",
        ),
    ]


def test_load_parsebench2_pages_names_every_missing_test_json(tmp_path: Path) -> None:
    pdfs = [f"parsebench-2/tables/t{n}.pdf" for n in (1, 2, 3)]
    write_hash_lists(tmp_path, dict.fromkeys(pdfs, "1" * 64))
    write_test_jsons(tmp_path, [pdfs[1]])

    with pytest.raises(ValueError) as error:
        load_parsebench2_pages(tmp_path)
    assert str(error.value) == (
        "test.json missing for ParseBench-2 pages: "
        "parsebench-2/tables/t1.pdf, parsebench-2/tables/t3.pdf"
    )


def write_finqa_dev(root: Path, entries: list[tuple[str, list[list[str]]]]) -> None:
    """FinQA's dev.json: an entry per question, with its page's table as printed."""
    (root / "finqa" / "dataset").mkdir(parents=True)
    content = json.dumps([{"filename": f, "table_ori": t} for f, t in entries])
    (root / "finqa" / "dataset" / "dev.json").write_text(content)


def test_load_finqa_pages(tmp_path: Path) -> None:
    visa = [["", "2008"], ["Visa Inc.<sup>(1)</sup>", "<i>$2,457</i>"]]
    # Two questions on Visa's page, one on Apple's.
    write_finqa_dev(
        tmp_path,
        [
            ("V/2008/page_17.pdf", visa),
            ("AAPL/2010/page_9.pdf", [["Cash", "$5"]]),
            ("V/2008/page_17.pdf", visa),
        ],
    )
    visa_pdf = "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_17.pdf"
    apple_pdf = "t2-ragbench/data/FinQA/dev/pdf/AAPL/2010/page_9.pdf"
    write_hash_lists(tmp_path, {visa_pdf: "1" * 64, apple_pdf: "2" * 64})

    assert load_finqa_pages(tmp_path, "dev") == [
        FinqaPage(
            id="V/2008/page_17.pdf",
            pdf=visa_pdf,
            pdf_sha256="1" * 64,
            table=(("", "2008"), ("Visa Inc.(1)", "$2,457")),
        ),
        FinqaPage(
            id="AAPL/2010/page_9.pdf",
            pdf=apple_pdf,
            pdf_sha256="2" * 64,
            table=(("Cash", "$5"),),
        ),
    ]


def test_load_finqa_pages_names_every_missing_pdf(tmp_path: Path) -> None:
    write_finqa_dev(
        tmp_path,
        [(f"V/2008/page_{n}.pdf", [["Cash", "$5"]]) for n in (1, 2, 1, 3)],
    )
    pdf = "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_2.pdf"
    write_hash_lists(tmp_path, {pdf: "2" * 64})

    with pytest.raises(ValueError) as error:
        load_finqa_pages(tmp_path, "dev")
    # Page 1 has two questions, but is named once.
    assert str(error.value) == (
        "PDF missing for FinQA dev pages: "
        "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_1.pdf, "
        "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_3.pdf"
    )


REPOSITORY = Path(__file__).resolve().parents[2]


def financebench_row(
    number: int, company: str, doc_name: str, pages: list[int]
) -> dict[str, Any]:
    """A question as FinanceBench gives it, with some of its other fields."""
    return {
        "financebench_id": f"financebench_id_{number:05d}",
        "company": company,
        "doc_name": doc_name,
        "question_type": "metrics-generated",
        "question": f"Question {number}?",
        "answer": f"${number}.00",
        "evidence": [
            {
                "evidence_text": f"Text on page index {page}",
                "doc_name": doc_name,
                "evidence_page_num": page,
                "evidence_text_full_page": "The whole page",
            }
            for page in pages
        ],
    }


def write_financebench(
    root: Path, rows: list[dict[str, Any]], splits: dict[str, list[str]]
) -> Path:
    """FinanceBench's question file below root, and a split file; returns its path."""
    (root / "financebench").mkdir(parents=True, exist_ok=True)
    (root / "financebench" / "financebench_merged.jsonl").write_bytes(jsonl(rows))
    splits_file = root / "splits.yaml"
    splits_file.write_text(yaml.safe_dump(splits))
    return splits_file


THREE_M = financebench_row(1, "3M", "3M_2018_10K", [59])
NIKE = financebench_row(2, "Nike", "NIKE_2021_10K", [0, 4])


def test_load_financebench_questions(tmp_path: Path) -> None:
    splits = write_financebench(
        tmp_path, [THREE_M, NIKE], {"dev": ["Nike"], "test": ["3M"]}
    )
    three_m, nike = (
        "financebench/pdfs/3M_2018_10K.pdf",
        "financebench/pdfs/NIKE_2021_10K.pdf",
    )
    write_hash_lists(tmp_path, {three_m: "1" * 64, nike: "2" * 64})

    assert load_financebench_questions(tmp_path, splits) == [
        Question(
            id="financebench_id_00001",
            dataset="financebench",
            split="test",
            question="Question 1?",
            answer="$1.00",
            pdf=three_m,
            pdf_sha256="1" * 64,
            company="3M",
            # Pages start at 1; FinanceBench's index starts at 0.
            evidence=(EvidencePage(page=60, text="Text on page index 59"),),
        ),
        Question(
            id="financebench_id_00002",
            dataset="financebench",
            split="dev",
            question="Question 2?",
            answer="$2.00",
            pdf=nike,
            pdf_sha256="2" * 64,
            company="Nike",
            evidence=(
                EvidencePage(page=1, text="Text on page index 0"),
                EvidencePage(page=5, text="Text on page index 4"),
            ),
        ),
    ]


@pytest.mark.parametrize(
    ("splits", "error"),
    [
        ({"dev": ["Nike", "3M"], "test": ["3M"]}, "In both halves of .*: 3M$"),
        ({"dev": ["Nike"], "test": []}, "In neither half of .*: 3M$"),
        ({"dev": ["Nike"], "test": ["3M"], "train": []}, "train"),
    ],
)
def test_split_file_must_put_each_company_in_one_half(
    tmp_path: Path, splits: dict[str, list[str]], error: str
) -> None:
    splits_file = write_financebench(tmp_path, [THREE_M, NIKE], splits)
    with pytest.raises(ValueError, match=error):
        load_financebench_questions(tmp_path, splits_file)


def test_load_financebench_questions_names_every_missing_pdf(tmp_path: Path) -> None:
    splits = write_financebench(
        tmp_path, [THREE_M, NIKE], {"dev": ["Nike"], "test": ["3M"]}
    )
    write_hash_lists(tmp_path, {"financebench/pdfs/NIKE_2021_10K.pdf": "2" * 64})

    with pytest.raises(ValueError) as error:
        load_financebench_questions(tmp_path, splits)
    assert str(error.value) == (
        "PDF missing for financebench questions: "
        "financebench_id_00001 (financebench/pdfs/3M_2018_10K.pdf)"
    )


def test_committed_split_file_has_two_halves_of_16() -> None:
    data = yaml.safe_load((REPOSITORY / FINANCEBENCH_SPLITS).read_text())
    assert len(data["dev"]) == len(data["test"]) == 16
    assert not set(data["dev"]) & set(data["test"])


TATDQA_PDF = "t2-ragbench/data/TAT-DQA/train/raw/04a4cfa32e696e948e40d5555f3d039c.pdf"


def write_page_breaks(folder: Path, entries: list[dict[str, Any]]) -> Path:
    file = folder / "page_breaks.yaml"
    file.write_text(yaml.safe_dump(entries))
    return file


def a_break(pdf: str = TATDQA_PDF, **fields: Any) -> dict[str, Any]:
    """A page break as the labels file lists it."""
    return {
        "pdf": pdf,
        "page": 1,
        "continues": True,
        "reason": "Page 2 repeats the column headings.",
        **fields,
    }


def test_load_page_breaks(tmp_path: Path) -> None:
    write_hash_lists(tmp_path, {TATDQA_PDF: "1" * 64})
    file = write_page_breaks(tmp_path, [a_break()])

    assert load_page_breaks(tmp_path, file) == [
        PageBreak(
            pdf=TATDQA_PDF,
            pdf_sha256="1" * 64,
            page=1,
            continues=True,
            reason="Page 2 repeats the column headings.",
        )
    ]


def test_load_page_breaks_names_every_missing_pdf(tmp_path: Path) -> None:
    write_hash_lists(tmp_path, {TATDQA_PDF: "1" * 64})
    gone = [f"t2-ragbench/data/TAT-DQA/dev/raw/{n}.pdf" for n in (1, 2)]
    file = write_page_breaks(tmp_path, [a_break(gone[0]), a_break(), a_break(gone[1])])

    with pytest.raises(ValueError) as error:
        load_page_breaks(tmp_path, file)
    assert str(error.value) == (
        f"PDF missing for labelled page breaks: {gone[0]}, {gone[1]}"
    )


def test_a_page_break_with_an_unknown_field_stops(tmp_path: Path) -> None:
    write_hash_lists(tmp_path, {TATDQA_PDF: "1" * 64})
    file = write_page_breaks(tmp_path, [a_break(merged=True)])

    with pytest.raises(ValidationError, match="merged"):
        load_page_breaks(tmp_path, file)


def test_committed_page_breaks() -> None:
    entries = yaml.safe_load((REPOSITORY / PAGE_BREAKS).read_text())
    assert len(entries) == 50
    assert len({(e["pdf"], e["page"]) for e in entries}) == 50
    # Labels tune the merge rules, so none comes from test.
    assert all(
        re.match(r"t2-ragbench/data/TAT-DQA/(train|dev)/", e["pdf"]) for e in entries
    )
    for entry in entries:
        PageBreak.model_validate({**entry, "pdf_sha256": "0" * 64})


def test_benchmark_counts(tmp_path: Path) -> None:
    write_hash_lists(
        tmp_path,
        {
            # The same page in FinQA and TAT-DQA.
            "t2-ragbench/data/FinQA/train/pdf/J/2019/page_17.pdf": "a" * 64,
            "t2-ragbench/data/TAT-DQA/train/raw/d4.pdf": "a" * 64,
            "t2-ragbench/data/TAT-DQA/dev/raw/c3.pdf": "c" * 64,
            "financebench/pdfs/X_2022_10K.pdf": "d" * 64,
            "parsebench-2/tables/t1.pdf": "e" * 64,
        },
    )
    documents = {"a" * 64, "c" * 64, "f" * 64}

    assert benchmark_counts(tmp_path, documents) == (
        {"finqa": 1, "tatdqa": 2, "financebench": 0, "parsebench2": 0},
        1,
    )


def write_t2_metadata(
    root: Path, folder: str, rows_by_split: dict[str, list[dict[str, Any]]]
) -> None:
    """T²-RAGBench's metadata.jsonl for every split, empty where not given."""
    for split in SPLITS:
        path = root / "t2-ragbench" / "data" / folder / split / "metadata.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(jsonl(rows_by_split.get(split, [])))


def test_benchmark_metadata_has_a_row_per_pdf_of_every_split(tmp_path: Path) -> None:
    write_t2_metadata(
        tmp_path,
        "FinQA",
        {
            # Two questions on the same page give one row.
            "train": [t2_row(1, "V/2008/page_1.pdf"), t2_row(2, "V/2008/page_1.pdf")],
            "dev": [t2_row(3, "V/2009/page_2.pdf") | {"report_year": 2009}],
        },
    )
    folder = "t2-ragbench/data/FinQA/"
    write_hash_lists(
        tmp_path,
        {
            f"{folder}train/pdf/V/2008/page_1.pdf": "1" * 64,
            f"{folder}dev/pdf/V/2009/page_2.pdf": "2" * 64,
            # A PDF no question uses gets no row.
            f"{folder}test/pdf/V/2010/page_3.pdf": "3" * 64,
        },
    )

    assert benchmark_metadata(tmp_path, "finqa") == {
        "train/pdf/V/2008/page_1.pdf": DocumentMetadata(
            company="Visa Inc.", report_year=2008
        ),
        "dev/pdf/V/2009/page_2.pdf": DocumentMetadata(
            company="Visa Inc.", report_year=2009
        ),
    }


def test_tat_dqa_report_year_text_becomes_a_number(tmp_path: Path) -> None:
    row = {
        "file_name": "raw/abc.pdf",
        "company_name": "accenture-plc",
        "report_year": "2019",
    }
    write_t2_metadata(tmp_path, "TAT-DQA", {"dev": [row]})
    write_hash_lists(tmp_path, {"t2-ragbench/data/TAT-DQA/dev/raw/abc.pdf": "1" * 64})

    assert benchmark_metadata(tmp_path, "tatdqa") == {
        "dev/raw/abc.pdf": DocumentMetadata(company="accenture-plc", report_year=2019)
    }


def test_benchmark_metadata_names_every_problem(tmp_path: Path) -> None:
    write_t2_metadata(
        tmp_path,
        "FinQA",
        {
            "dev": [
                t2_row(1, "V/2008/page_1.pdf"),
                t2_row(2, "V/2008/page_1.pdf") | {"company_name": "Visa"},
                t2_row(3, "V/2008/page_2.pdf"),
            ]
        },
    )
    write_hash_lists(
        tmp_path, {"t2-ragbench/data/FinQA/dev/pdf/V/2008/page_1.pdf": "1" * 64}
    )

    with pytest.raises(ValueError) as error:
        benchmark_metadata(tmp_path, "finqa")
    assert str(error.value) == (
        "No metadata for finqa:\n"
        "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_1.pdf: "
        "questions give different metadata\n"
        "t2-ragbench/data/FinQA/dev/pdf/V/2008/page_2.pdf: not in finqa.sha256"
    )


def test_financebench_metadata_comes_from_its_document_list(tmp_path: Path) -> None:
    documents = [
        {"doc_name": name, "company": "3M", "doc_type": kind, "doc_period": year}
        for name, kind, year in [
            ("3M_2018_10K", "10k", 2018),
            ("3M_2023Q2_10Q", "10q", 2023),
            # Not downloaded, so no row.
            ("3M_2015_10K", "10k", 2015),
        ]
    ]
    file = tmp_path / FINANCEBENCH.folder / FINANCEBENCH_DOCUMENTS
    file.parent.mkdir(parents=True)
    file.write_bytes(jsonl(documents))
    write_hash_lists(
        tmp_path,
        {
            "financebench/pdfs/3M_2018_10K.pdf": "1" * 64,
            "financebench/pdfs/3M_2023Q2_10Q.pdf": "2" * 64,
        },
    )

    assert benchmark_metadata(tmp_path, "financebench") == {
        "3M_2018_10K.pdf": DocumentMetadata(
            company="3M", title="3M_2018_10K", report_year=2018, doc_type="annual"
        ),
        "3M_2023Q2_10Q.pdf": DocumentMetadata(
            company="3M", title="3M_2023Q2_10Q", report_year=2023, doc_type="10q"
        ),
    }
