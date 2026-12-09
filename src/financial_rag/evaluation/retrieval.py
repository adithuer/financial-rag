"""Retrieval evaluation: whether search finds each question's PDF, rows and pages.

The benchmarks label a PDF, not a chunk, so a hit counts when it comes from the
question's PDF. Ranks are counted over hits, from 1. A right PDF doesn't prove
that the right part of it was found, so FinQA's labelled rows and
FinanceBench's evidence pages are checked in the hits too.

A run searches every question once with one set of settings and keeps what
each hit holds, so the report can compute every metric and token budget later.
"""

import math
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import ChunkingSettings, RetrievalSettings
from financial_rag.db.models import Chunk, Document
from financial_rag.evaluation.benchmarks import (
    EvidencePage,
    Question,
    TableRow,
    row_label,
)
from financial_rag.evaluation.stats import Interval, interval, percentile
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.numbers import parse_number
from financial_rag.query.companies import lookup_companies
from financial_rag.query.search import Hit, search
from financial_rag.tei import count_tokens

# Which companies a run searches: the one stored for the question's PDF, all,
# or those the company lookup finds in the question (step 13), as the system
# does; with none found, all.
CompanyFilter = Literal["correct", "none", "found"]

# The chunking variants' config files, <dataset>-<variant>.yaml. Relative to
# the working directory, like conf/config.yaml.
EVAL_CONFIGS = Path("conf/eval")
DATASETS = ("finqa", "tatdqa", "financebench")


@dataclass(frozen=True)
class Run:
    """One way to search, compared with another that differs in one thing."""

    name: str
    # The chunking variant whose database it searches; None for the dataset's
    # own.
    variant: str | None
    # Retrieval settings that differ from config.yaml's.
    changes: Mapping[str, Any]
    company_filter: CompanyFilter
    # The run it is compared with; None for the baseline.
    compared_with: str | None
    datasets: tuple[str, ...] = DATASETS


RUNS = (
    Run("baseline", None, {}, "correct", None),
    Run("keyword-only", None, {"searches": ["keyword"]}, "correct", "baseline"),
    Run("vector-only", None, {"searches": ["vector"]}, "correct", "baseline"),
    # The baseline removes the names from both searches; each run puts them back
    # into one.
    Run(
        "keyword-with-names",
        None,
        {"names_removed_from": ["vector"]},
        "correct",
        "baseline",
    ),
    Run(
        "vector-with-names",
        None,
        {"names_removed_from": ["keyword"]},
        "correct",
        "baseline",
    ),
    Run("ts-rank-cd", None, {"keyword_ranking": "ts_rank_cd"}, "correct", "baseline"),
    Run("no-filter", None, {}, "none", "baseline"),
    Run("found-company", None, {}, "found", "baseline"),
    # The reranker (step 18): the same candidates, in its order.
    Run("reranker", None, {"reranker": True}, "correct", "baseline"),
    Run("reranker-no-filter", None, {"reranker": True}, "none", "no-filter"),
    Run(
        "reranker-50",
        None,
        {"reranker": True, "rerank_candidates": 50},
        "correct",
        "reranker",
    ),
    # Search rows and return the table, then rows only: each one change.
    Run("rows-return-table", "rows", {}, "correct", "baseline"),
    Run("rows-only", "rows", {"whole_tables": False}, "correct", "rows-return-table"),
    Run("company", "company", {}, "correct", "baseline"),
    Run("company-no-filter", "company", {}, "none", "no-filter"),
    Run("year", "year", {}, "correct", "baseline"),
    Run("year-no-filter", "year", {}, "none", "no-filter"),
    # Headings only on FinanceBench: FinQA's and TAT-DQA's PDFs are 1-3 pages.
    Run("heading", "heading", {}, "correct", "baseline", ("financebench",)),
    Run("heading-no-filter", "heading", {}, "none", "no-filter", ("financebench",)),
)


def variant_file(dataset: str, variant: str) -> Path:
    return EVAL_CONFIGS / f"{dataset}-{variant}.yaml"


# The bar between two cells of a Markdown table line; a cell writes its own
# bars as \|.
_CELL_BAR = re.compile(r"(?<!\\)\|")
# FinQA's tables (`table`, which its row labels use) write every character from
# U+2000 up as its code point: — – ’ † − “ ” € as 2014, 2013, 2019, 2020, 2212,
# 201c, 201d and 20ac. Checked against `table_ori`, the text as printed, on all
# splits; they are all its characters from U+2000 up. Each code can also be a
# real year or number, so it is only read as the character where that matters.
_CODE_POINTS = re.compile(r"2013|2014|2019|2020|2212|201c|201d|20ac")
# A FinQA cell holding only a code, such as "$ 2014" for "$—": no value, like
# our "-".
_CODE_CELL = re.compile(rf"\$?\s*(?:{_CODE_POINTS.pattern})")
# FinQA writes some numbers twice: the signed value, then the number as printed
# in parentheses: "-13 ( 13 )", "6.4% ( 6.4 % )", in labels too. Only a
# repetition, with the same digits, is dropped; "inc. ( 1 )" stays.
_PRINTED = re.compile(r"(?P<value>\S*\d\S*)\s+\(\s(?P<printed>[^()]*)\s\)")


def first_rank(hits: Sequence[Hit], document_id: int) -> int | None:
    """The rank, from 1, of the first hit from the document; None if none is."""
    for rank, hit in enumerate(hits, start=1):
        if hit.document_id == document_id:
            return rank
    return None


def recall(rank: int | None, k: int) -> bool:
    """Recall@k of one question: whether its first right hit is among the first k."""
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None, cut: int = 10) -> float:
    """1 / rank up to rank `cut`, otherwise 0; the mean over questions is MRR@cut."""
    return 1 / rank if rank is not None and rank <= cut else 0.0


def fitting(tokens: Sequence[int], budget: int) -> int:
    """How many hits, from the first, fit in `budget` tokens together.

    `tokens` holds the hits' sizes, in order. The first hit that doesn't fit
    ends the context: no hit is cut, and no smaller hit after it moves up.
    """
    total = 0
    for count, size in enumerate(tokens):
        total += size
        if total > budget:
            return count
    return len(tokens)


def rows_found(hits: Sequence[Hit], document_id: int, rows: Sequence[TableRow]) -> int:
    """How many of FinQA's labelled rows are in the hits from the document.

    A row is found in a table line with the same label, as row_label compares
    them, that holds every number of FinQA's row. Numbers are compared by value,
    so it doesn't matter whether "%" or "$" is in the cell or the heading. A row
    without numbers is found by its label alone. FinQA's own way of writing
    some characters and numbers is undone first, so its row reads as printed.
    """
    lines = [
        (row_label(cells[0]), _values(cells[1:]))
        for hit in hits
        if hit.document_id == document_id
        for line in hit.text.splitlines()
        if (cells := _cells(line))
    ]
    return sum(
        any(
            label in _finqa_labels(row.cells[0])
            and _finqa_values(row.cells[1:]) <= values
            for label, values in lines
        )
        for row in rows
    )


def pages_found(hits: Sequence[Hit], document_id: int, pages: Sequence[int]) -> int:
    """How many of the pages, counted from 1, a hit from the document covers."""
    return sum(
        any(
            hit.document_id == document_id and hit.page <= page <= hit.page_to
            for hit in hits
        )
        for page in pages
    )


def _cells(line: str) -> list[str]:
    """The cells of a Markdown table line, "| a | b |"; none for other lines."""
    if not (line.startswith("|") and line.endswith("|")):
        return []
    return [cell.strip() for cell in _CELL_BAR.split(line)[1:-1]]


def _values(cells: Iterable[str]) -> set[Decimal]:
    return {
        number.value for cell in cells if (number := parse_number(cell)) is not None
    }


def _finqa_labels(text: str) -> set[str]:
    """A FinQA label as row_label writes it: as written, and with every code
    read as its character, which row_label then drops."""
    text = _unprinted(text)
    return {row_label(text), row_label(_CODE_POINTS.sub("", text))}


def _finqa_values(cells: Iterable[str]) -> set[Decimal]:
    """The numbers of FinQA's cells, each read by its signed value; a cell
    holding only a code has none."""
    return _values(
        _unprinted(cell) for cell in cells if not _CODE_CELL.fullmatch(cell.strip())
    )


def _unprinted(text: str) -> str:
    """FinQA's text without the printed repetition of its numbers."""

    def value(match: re.Match[str]) -> str:
        same = _digits(match["value"]) == _digits(match["printed"])
        return match["value"] if same else match[0]

    return _PRINTED.sub(value, text)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


class HitResult(BaseModel):
    """One hit of a question, with what the metrics need."""

    model_config = ConfigDict(frozen=True)

    # From the question's PDF.
    correct: bool
    kind: str
    page: int
    page_to: int
    # TEI's count, without special tokens, as the chunk limits count.
    tokens: int
    # Which of the question's labelled FinQA rows it holds, by their place in
    # the question's evidence; and which evidence pages it covers.
    rows: tuple[int, ...]
    pages: tuple[int, ...]


class QuestionResult(BaseModel):
    """One question searched in one run."""

    model_config = ConfigDict(frozen=True)

    id: str
    # As the dataset writes it; the bootstrap draws whole companies by it.
    company: str
    # Of the first hit from the question's PDF, from 1; None if no hit is.
    rank: int | None
    # How long search() took.
    seconds: float
    # The companies searched; empty for all.
    company_ids: tuple[int, ...]
    # What the company lookup found, for the "found" filter.
    lookup: Literal["found", "candidates", "none"] | None
    # The question's labelled FinQA rows and FinanceBench evidence pages.
    labelled_rows: int
    evidence_pages: tuple[int, ...]
    hits: tuple[HitResult, ...]


async def evaluate_run(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    retrieval: RetrievalSettings,
    company_filter: CompanyFilter,
    questions: Sequence[Question],
    progress: Callable[[int], object] | None = None,
) -> list[QuestionResult]:
    """Search every question with these settings, in order.

    Several companies, which only the lookup gives, are searched one by one and
    their lists merged by score (RRF's, or the reranker's), best `retrieval.results` first. The first
    question is searched once more before, untimed, so its time doesn't include
    opening connections. Raises ValueError before the first search if a
    question's PDF isn't a document with a company in this database, such as
    another dataset's. `progress` gets the number of questions done after each.
    """
    documents = await question_documents(session, questions)
    results = []
    for n, question in enumerate(questions):
        document_id, company_id = documents[question.pdf_sha256]
        company_ids, lookup = await _companies(
            session, company_filter, question.question, company_id
        )
        if n == 0:
            await search(
                session, tei, reranker, retrieval, question.question, company_ids
            )
        start = time.perf_counter()
        lists = await search(
            session, tei, reranker, retrieval, question.question, company_ids
        )
        seconds = time.perf_counter() - start
        hits = sorted(
            (hit for hits in lists for hit in hits), key=lambda hit: -hit.score
        )[: retrieval.results]
        tokens = await count_tokens(tei, [hit.text for hit in hits])
        rows = [e for e in question.evidence if isinstance(e, TableRow)]
        pages = sorted(
            {e.page for e in question.evidence if isinstance(e, EvidencePage)}
        )
        results.append(
            QuestionResult(
                id=question.id,
                company=question.company,
                rank=first_rank(hits, document_id),
                seconds=seconds,
                company_ids=company_ids,
                lookup=lookup,
                labelled_rows=len(rows),
                evidence_pages=tuple(pages),
                hits=tuple(
                    _hit_result(hit, count, document_id, rows, pages)
                    for hit, count in zip(hits, tokens, strict=True)
                ),
            )
        )
        if progress:
            progress(n + 1)
    return results


async def check_index(session: AsyncSession, chunking: ChunkingSettings) -> None:
    """Raise ValueError unless the database holds processed documents chunked as
    `chunking` says: row chunks exactly in row mode, context lines exactly with
    chunking.context. A run on a database that wasn't processed, or was with
    other settings, would measure the wrong thing."""
    processed = await session.scalar(
        select(func.count()).select_from(Document).where(Document.status == PROCESSED)
    )
    rows, with_context = (
        await session.execute(
            select(
                func.count().filter(Chunk.kind == "row"),
                func.count().filter(Chunk.context != ""),
            ).select_from(Chunk)
        )
    ).one()
    problems = []
    if not processed:
        problems.append("no processed documents")
    if (chunking.tables == "rows") != (rows > 0):
        problems.append(f"{rows:,} row chunks with chunking.tables {chunking.tables}")
    if bool(chunking.context) != (with_context > 0):
        problems.append(
            f"{with_context:,} chunks with context lines with chunking.context "
            f"{chunking.context}"
        )
    if problems:
        raise ValueError("; ".join(problems))


async def document_statuses(session: AsyncSession) -> dict[str, int]:
    """The database's documents by status."""
    rows = await session.execute(
        select(Document.status, func.count()).group_by(Document.status)
    )
    return {status: count for status, count in rows}


class RunInfo(BaseModel):
    """What a run was, written next to its results."""

    run: str
    compared_with: str | None
    dataset: str
    split: str
    database: str
    company_filter: CompanyFilter
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    questions: int
    documents: dict[str, int]
    started: datetime
    finished: datetime
    host: str
    # TEI's /info: its model, version and number format (float16 on a GPU).
    tei: dict[str, Any]
    commit: str | None
    uncommitted_changes: bool | None
    # The reranker's /info, for runs with the reranker on.
    reranker: dict[str, Any] | None = None

    @field_validator("retrieval", mode="before")
    @classmethod
    def _before_step_18(cls, value: Any) -> Any:
        """Run files written before step 18 have no rerank_candidates; they
        searched without the reranker, so none were reranked: 0."""
        if isinstance(value, dict) and "rerank_candidates" not in value:
            return value | {"rerank_candidates": 0}
        return value


async def _companies(
    session: AsyncSession,
    company_filter: CompanyFilter,
    question: str,
    company_id: int,
) -> tuple[tuple[int, ...], Literal["found", "candidates", "none"] | None]:
    """The companies to search, none for all, and what the lookup found."""
    if company_filter == "correct":
        return (company_id,), None
    if company_filter == "none":
        return (), None
    found = await lookup_companies(session, question)
    return tuple(match.id for match in found.companies), found.kind


def _hit_result(
    hit: Hit,
    tokens: int,
    document_id: int,
    rows: Sequence[TableRow],
    pages: Sequence[int],
) -> HitResult:
    return HitResult(
        correct=hit.document_id == document_id,
        kind=hit.kind,
        page=hit.page,
        page_to=hit.page_to,
        tokens=tokens,
        rows=tuple(
            i for i, row in enumerate(rows) if rows_found([hit], document_id, [row])
        ),
        pages=tuple(page for page in pages if pages_found([hit], document_id, [page])),
    )


async def question_documents(
    session: AsyncSession, questions: Sequence[Question]
) -> dict[str, tuple[int, int]]:
    """Each question's PDF hash -> its document's id and company id."""
    rows = await session.execute(
        select(Document.sha256, Document.id, Document.company_id).where(
            Document.sha256.in_({question.pdf_sha256 for question in questions})
        )
    )
    documents = {
        sha256: (id_, company_id)
        for sha256, id_, company_id in rows
        if company_id is not None
    }
    missing = [q.id for q in questions if q.pdf_sha256 not in documents]
    if missing:
        raise ValueError(
            f"{len(missing):,} of {len(questions):,} questions have no document "
            f"with a company in this database, such as {', '.join(missing[:5])}"
        )
    return documents


# Step 17's decision rule, set before the first run (decisions.md, 2026-12-05).
# MRR@10 of the correct PDF decides; for the table modes, whose hits differ in
# size, whether the labelled evidence fits in DECIDING_BUDGET tokens.
MRR = "MRR@10"
DECIDING_BUDGET = 2048
# The context sizes the report shows.
BUDGETS = (1024, 2048, 4096)
TABLE_RUNS = frozenset({"rows-return-table", "rows-only"})
# What a missing or wrong company costs: in use, the correct one isn't known.
REPORTED_ONLY = frozenset({"no-filter", "found-company"})
# A change is kept only if its interval is above zero on both, and not below
# zero on FinanceBench; a run on FinanceBench alone is decided by it.
DECIDING_DATASETS = ("finqa", "tatdqa")
# Seconds: the p95 search time a kept change may reach, on the machine that
# ran it.
SPEED_LIMIT = 1.0

DATASET_NAMES = {"finqa": "FinQA", "tatdqa": "TAT-DQA", "financebench": "FinanceBench"}
# The table modes of chunking.tables and retrieval.whole_tables, by their run.
TABLE_MODES = {
    "baseline": "whole tables",
    "rows-return-table": "search rows, return the table",
    "rows-only": "rows only",
}


def evidence_name(budget: int) -> str:
    return f"Evidence in {budget:,} tokens"


def evidence_fits(result: QuestionResult, budget: int) -> bool:
    """Whether the question's finest labelled evidence is in the hits that fit
    in `budget` tokens: all labelled FinQA rows, all FinanceBench evidence
    pages, or else, as for TAT-DQA, the correct PDF."""
    context = result.hits[: fitting([hit.tokens for hit in result.hits], budget)]
    if result.labelled_rows:
        found = {row for hit in context for row in hit.rows}
        return found == set(range(result.labelled_rows))
    if result.evidence_pages:
        covered = {page for hit in context for page in hit.pages}
        return covered == set(result.evidence_pages)
    return any(hit.correct for hit in context)


def _recall_at(k: int) -> Callable[[QuestionResult], float]:
    return lambda result: float(recall(result.rank, k))


def _evidence_in(budget: int) -> Callable[[QuestionResult], float]:
    return lambda result: float(evidence_fits(result, budget))


# Each question's value of each metric; a run's metric is their mean.
METRICS: dict[str, Callable[[QuestionResult], float]] = {
    "Recall@1": _recall_at(1),
    "Recall@3": _recall_at(3),
    "Recall@5": _recall_at(5),
    MRR: lambda result: reciprocal_rank(result.rank),
    **{evidence_name(budget): _evidence_in(budget) for budget in BUDGETS},
}


@dataclass(frozen=True)
class LoadedRun:
    info: RunInfo
    results: list[QuestionResult]


def read_runs(folder: Path) -> dict[str, LoadedRun]:
    """The runs in a folder by name: each <run>.json with its <run>.jsonl; none
    if the folder doesn't exist."""
    runs = {}
    for info_file in sorted(folder.glob("*.json")):
        info = RunInfo.model_validate_json(info_file.read_text(encoding="utf-8"))
        lines = info_file.with_suffix(".jsonl").read_text(encoding="utf-8")
        results = [
            QuestionResult.model_validate_json(line) for line in lines.splitlines()
        ]
        runs[info.run] = LoadedRun(info, results)
    return runs


@dataclass(frozen=True)
class RunSummary:
    questions: int
    metrics: dict[str, Interval]
    # The mean number of tokens in the first five hits.
    tokens_top5: float
    # Search times in seconds.
    p50: float
    p95: float


def summarize(results: Sequence[QuestionResult]) -> RunSummary:
    """Each metric's mean with its interval, drawing whole companies."""
    companies = [result.company for result in results]
    seconds = [result.seconds for result in results]
    return RunSummary(
        questions=len(results),
        metrics={
            name: interval([metric(result) for result in results], companies)
            for name, metric in METRICS.items()
        },
        tokens_top5=mean(
            sum(hit.tokens for hit in result.hits[:5]) for result in results
        ),
        p50=percentile(seconds, 50),
        p95=percentile(seconds, 95),
    )


Verdict = Literal["better", "worse", "no clear change"]


@dataclass(frozen=True)
class Comparison:
    """A run against the run it is compared with, on one dataset."""

    # Searched by both; only these are paired.
    questions: int
    # Of those, how many have their first hit from the correct PDF higher or
    # lower than in the other run; none found counts below every rank.
    better: int
    worse: int
    # Each metric's change, run minus the other, with its paired interval.
    changes: dict[str, Interval]
    deciding: str
    # The run's p95 search time, in seconds.
    p95: float

    @property
    def verdict(self) -> Verdict:
        change = self.changes[self.deciding]
        if change.low > 0:
            return "better"
        if change.high < 0:
            return "worse"
        return "no clear change"


def compare(run: LoadedRun, other: LoadedRun) -> Comparison | None:
    """The run against `other`, on the questions both searched; None without any.

    Each question's difference is paired, and whole companies are drawn, so the
    interval only reflects what changed between the two runs.
    """
    others = {result.id: result for result in other.results}
    pairs = [
        (result, others[result.id]) for result in run.results if result.id in others
    ]
    if not pairs:
        return None
    companies = [result.company for result, _ in pairs]
    ranks = [(_place(result.rank), _place(its.rank)) for result, its in pairs]
    return Comparison(
        questions=len(pairs),
        better=sum(mine < its for mine, its in ranks),
        worse=sum(mine > its for mine, its in ranks),
        changes={
            name: interval([metric(a) - metric(b) for a, b in pairs], companies)
            for name, metric in METRICS.items()
        },
        deciding=evidence_name(DECIDING_BUDGET) if run.info.run in TABLE_RUNS else MRR,
        p95=percentile([result.seconds for result in run.results], 95),
    )


def _place(rank: int | None) -> float:
    """A rank to compare; none found comes after every rank."""
    return math.inf if rank is None else rank


def decision(run: Run, comparisons: Mapping[str, Comparison]) -> str:
    """The rule's verdict on a run, across the datasets it was compared on:
    "kept", or why not."""
    if run.name in REPORTED_ONLY:
        return "reported only"
    alone = run.datasets == ("financebench",)
    deciding = ("financebench",) if alone else DECIDING_DATASETS
    needed = deciding if alone else (*DECIDING_DATASETS, "financebench")
    missing = [name for name in needed if name not in comparisons]
    if missing:
        return f"incomplete: no {', '.join(missing)}"
    not_better = [name for name in deciding if comparisons[name].verdict != "better"]
    if not_better:
        return f"not kept: no clear gain on {', '.join(not_better)}"
    if not alone and comparisons["financebench"].verdict == "worse":
        return "not kept: worse on financebench"
    slow = [name for name, c in comparisons.items() if c.p95 > SPEED_LIMIT]
    if slow:
        return f"not kept: p95 over {SPEED_LIMIT:g} s on {', '.join(slow)}"
    return "kept"


def retrieval_report(split: str, runs: Mapping[str, Mapping[str, LoadedRun]]) -> str:
    """Markdown: the decisions across datasets, then each dataset's runs, its
    comparisons and its table modes. `runs`: dataset -> run name -> run."""
    summaries = {
        dataset: {name: summarize(run.results) for name, run in named.items()}
        for dataset, named in runs.items()
    }
    comparisons = {
        dataset: {
            each.name: comparison
            for each in RUNS
            if each.compared_with
            and each.name in named
            and each.compared_with in named
            and (comparison := compare(named[each.name], named[each.compared_with]))
        }
        for dataset, named in runs.items()
    }
    lines = [
        f"# Retrieval evaluation: {split}",
        "",
        (
            "A hit counts when it comes from the question's PDF; ranks are counted "
            "over hits, from 1. Intervals are 95% and draw whole companies; a "
            "comparison pairs the questions both runs searched. Evidence in N "
            "tokens: the question's labelled FinQA rows or FinanceBench evidence "
            "pages, or else the correct PDF, are all in the hits that fit in N "
            "tokens, from the first."
        ),
        "",
        (
            f"The rule, set before the first run: {MRR} decides, and for the table "
            f"modes {evidence_name(DECIDING_BUDGET).lower()}. A change is kept if "
            "its interval is above zero on FinQA and TAT-DQA and not below zero "
            "on FinanceBench (a run on FinanceBench alone: above zero there), and "
            f"its p95 search time stays at or below {SPEED_LIMIT:g} s. For the "
            "reranker runs, kept means on by default (reranker-50: 50 candidates "
            "by default); the reranker itself always stays."
        ),
        "",
        "## Decisions",
        "",
        "| Run | Compared with | Change | Deciding | "
        + " | ".join(DATASET_NAMES.values())
        + " | Decision |",
        "| --- | --- | --- | --- | " + "--- | " * len(DATASET_NAMES) + "--- |",
    ]
    by_name = {each.name: each for each in RUNS}
    for each in RUNS:
        if not each.compared_with or not any(
            each.name in found for found in comparisons.values()
        ):
            continue
        found = {d: c[each.name] for d, c in comparisons.items() if each.name in c}
        deciding = next(iter(found.values())).deciding
        cells = [
            _change(deciding, found[d].changes[deciding]) + f" ({found[d].verdict})"
            if d in found
            else "–"
            for d in DATASET_NAMES
        ]
        lines.append(
            f"| {each.name} | {each.compared_with} | "
            f"{_difference(each, by_name[each.compared_with])} | {deciding} | "
            + " | ".join(cells)
            + f" | {decision(each, found)} |"
        )
    for dataset, named in runs.items():
        lines += _dataset_section(
            dataset, split, named, summaries[dataset], comparisons[dataset]
        )
    return "\n".join(lines) + "\n"


def _dataset_section(
    dataset: str,
    split: str,
    named: Mapping[str, LoadedRun],
    summaries: Mapping[str, RunSummary],
    comparisons: Mapping[str, Comparison],
) -> list[str]:
    infos = [run.info for run in named.values()]
    ordered = [each for each in RUNS if each.name in named]
    budgets = [evidence_name(budget) for budget in BUDGETS]
    lines = [
        "",
        f"## {DATASET_NAMES.get(dataset, dataset)} {split}",
        "",
        _machine(infos),
        "",
        "### Runs",
        "",
        "| Run | Database | Filter | Questions | Recall@1 | Recall@3 | Recall@5 | "
        f"{MRR} | Tokens in top 5 | " + " | ".join(budgets) + " | p50 | p95 |",
        "| --- | --- | --- | ---: | " + "---: | " * (6 + len(budgets)) + "---: |",
    ]
    for each in ordered:
        info, summary = named[each.name].info, summaries[each.name]
        cells = [
            info.database,
            info.company_filter,
            f"{summary.questions:,}",
            *(
                _value(name, summary.metrics[name])
                for name in ("Recall@1", "Recall@3", "Recall@5", MRR)
            ),
            f"{summary.tokens_top5:,.0f}",
            *(_value(name, summary.metrics[name]) for name in budgets),
            f"{summary.p50:.2f} s",
            f"{summary.p95:.2f} s",
        ]
        lines.append(f"| {each.name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Comparisons",
        "",
        (
            "Each change is the run minus the run it is compared with, in points "
            f"(shares) or as is ({MRR}). Better and worse: the questions whose "
            "first hit from the correct PDF ranks higher or lower than in the "
            "other run; none found ranks below every hit."
        ),
        "",
        (
            "| Run | Compared with | Questions | Better | Worse | Recall@1 | "
            f"Recall@5 | {MRR} | {evidence_name(DECIDING_BUDGET)} | p95 | Verdict |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for each in ordered:
        if each.name not in comparisons:
            continue
        comparison = comparisons[each.name]
        lines.append(
            f"| {each.name} | {each.compared_with} | {comparison.questions:,} | "
            f"{comparison.better:,} | {comparison.worse:,} | "
            + " | ".join(
                _change(name, comparison.changes[name])
                for name in (
                    "Recall@1",
                    "Recall@5",
                    MRR,
                    evidence_name(DECIDING_BUDGET),
                )
            )
            + f" | {comparison.p95:.2f} s | {comparison.verdict} "
            f"({comparison.deciding}) |"
        )
    modes = [name for name in TABLE_MODES if name in summaries]
    if len(modes) > 1:
        lines += [
            "",
            "### Table modes at the same context",
            "",
            "| Mode | Run | " + " | ".join(budgets) + " | Tokens in top 5 |",
            "| --- | --- | " + "---: | " * len(budgets) + "---: |",
            *(
                f"| {TABLE_MODES[name]} | {name} | "
                + " | ".join(
                    _value(budget, summaries[name].metrics[budget])
                    for budget in budgets
                )
                + f" | {summaries[name].tokens_top5:,.0f} |"
                for name in modes
            ),
        ]
    return lines


def _machine(infos: Sequence[RunInfo]) -> str:
    """Where and with what the runs searched: every different value."""

    def distinct(values: Iterable[str]) -> str:
        return ", ".join(dict.fromkeys(values))

    tei = distinct(_service(info.tei) for info in infos)
    rerankers = distinct(_service(info.reranker) for info in infos if info.reranker)
    commits = distinct(
        (info.commit or "no git")[:12]
        + (" with uncommitted changes" if info.uncommitted_changes else "")
        for info in infos
    )
    started = min(info.started for info in infos)
    finished = max(info.finished for info in infos)
    return (
        f"Searched on {distinct(info.host for info in infos)} with TEI {tei}, "
        + (f"reranker {rerankers}, " if rerankers else "")
        + f"commit {commits}, from {started:%Y-%m-%d %H:%M} to "
        f"{finished:%Y-%m-%d %H:%M} UTC."
    )


def _service(info: Mapping[str, Any]) -> str:
    """A TEI service's model, version and number format, from its /info."""
    return (
        f"{info.get('model_id', '?')} {info.get('version', '?')} "
        f"({info.get('model_dtype', '?')})"
    )


def _difference(run: Run, other: Run) -> str:
    """What the run changes from the one it is compared with."""
    if run.variant != other.variant:
        return f"database: {run.variant or 'own'}"
    if run.company_filter != other.company_filter:
        return f"company filter: {run.company_filter}"
    return ", ".join(
        f"{key}: {value}"
        for key, value in run.changes.items()
        if other.changes.get(key) != value
    )


def _value(name: str, value: Interval) -> str:
    if name == MRR:
        return f"{value.mean:.3f} ({value.low:.3f}–{value.high:.3f})"
    return f"{value.mean:.1%} ({value.low:.1%}–{value.high:.1%})"


def _change(name: str, change: Interval) -> str:
    if name == MRR:
        return f"{change.mean:+.3f} ({change.low:+.3f} to {change.high:+.3f})"
    return (
        f"{100 * change.mean:+.1f} ({100 * change.low:+.1f} to "
        f"{100 * change.high:+.1f})"
    )
