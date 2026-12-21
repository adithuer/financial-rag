"""Numeric answer evaluation: the runs, the ways the LLM gets its sources,
and T²-RAGBench's Number Match and our strict score.

The rules of the strict score were set before the first run (decisions.md,
2026-12-07): the answer's value is correct if one reading of it equals the
expected answer within half a unit of its last digit as shown, with the same
sign. The readings are the value as written, scaled by the unit's thousand,
million or billion, and, for a percentage, divided by 100.
"""

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import (
    ChunkingSettings,
    LlmSettings,
    RetrievalSettings,
    Settings,
)
from financial_rag.db.models import Chunk, Company, Document
from financial_rag.evaluation.benchmarks import Question
from financial_rag.evaluation.retrieval import question_documents
from financial_rag.numbers import numbers_in, parse_number
from financial_rag.query.agent import answer_with_agent
from financial_rag.query.calculator import FormulaError, calculate
from financial_rag.query.llm import usage_of
from financial_rag.query.prompts import RESULT, LlmAnswer, Source, messages
from financial_rag.query.rag import (
    RESPONSE_FORMAT,
    RagAnswer,
    answer_from_sources,
    prompt_sources,
)
from financial_rag.query.search import Hit, search, whole_table
from financial_rag.query.tools.reading import Reading

# How the LLM gets its sources: none; the question's PDF, as the dataset's
# text or as our chunks; search inside the question's company; that search
# with the question's PDF hidden, where "not found" is the right answer; or
# the agent's tools inside the question's company (step 22).
Way = Literal[
    "closed-book", "dataset-text", "parsed-text", "search", "hidden-pdf", "agent"
]
SEARCH_WAYS = frozenset({"search", "hidden-pdf"})

# T²-RAGBench's numeric questions; FinanceBench's runs are FINANCEBENCH_RUNS.
ANSWER_DATASETS = ("finqa", "tatdqa")


@dataclass(frozen=True)
class AnswerRun:
    """One way to answer, compared with another that differs in one thing."""

    name: str
    way: Way
    # Retrieval settings that differ from config.yaml's.
    changes: Mapping[str, Any]
    # The run it is compared with; None if none differs in one thing only.
    compared_with: str | None


ANSWER_RUNS = (
    AnswerRun("closed-book", "closed-book", {}, None),
    AnswerRun("dataset-text", "dataset-text", {}, None),
    # Our parser's text of the same PDF.
    AnswerRun("parsed-text", "parsed-text", {}, "dataset-text"),
    # Search instead of the PDF, then the reranker.
    AnswerRun("search", "search", {"reranker": False}, "parsed-text"),
    AnswerRun("search-reranker", "search", {"reranker": True}, "search"),
    # "Not found" is the right answer; with the config's reranker setting.
    AnswerRun("hidden-pdf", "hidden-pdf", {}, None),
)

# FinanceBench's runs: without documents, and search with the reranker off and
# on. Its numeric answers are scored by code, its text answers by a judge.
FINANCEBENCH_RUNS = (
    AnswerRun("closed-book", "closed-book", {}, None),
    AnswerRun("search", "search", {"reranker": False}, None),
    AnswerRun("search-reranker", "search", {"reranker": True}, "search"),
)

# Step 22's comparison, on every dataset, run only when named: fixed RAG's
# search again, now with its tokens, and the agent, both without the reranker.
# Not "search", which would overwrite step 20's run.
AGENT_RUNS = (
    AnswerRun("fixed-rag", "search", {"reranker": False}, None),
    AnswerRun("agent", "agent", {"reranker": False}, "fixed-rag"),
)

# What a question's answer was: fixed RAG's kinds, or an error of this
# question alone (a reply that isn't valid JSON, a prompt the server rejects
# as too long).
AnswerKind = Literal["answer", "not_found", "sources_only", "ask_company", "error"]
# What was scored: the formula's value, the answer's number, nothing readable
# in an answer, or no answer at all; "text": an answer to a question whose
# expected answer is text, left to the judge, with both scores false.
Scored = Literal["formula", "number", "no number", "no answer", "text"]


class GivenSource(BaseModel):
    """A source the LLM was given for one question."""

    model_config = ConfigDict(frozen=True)

    # Its number in the prompt, which the LLM cites.
    id: int
    # None for the dataset's text, which isn't one of our chunks.
    chunk_id: int | None
    # The PDF's path, the same in every database.
    file: str
    # In the answer's sources: cited, or for sources_only every source.
    cited: bool
    # As the prompt showed it; only if cited.
    text: str | None


class AnswerResult(BaseModel):
    """One question answered in one run, with both scores."""

    model_config = ConfigDict(frozen=True)

    id: str
    # As the dataset writes it; the bootstrap draws whole companies by it.
    company: str
    # As the dataset gives it.
    expected: str
    kind: AnswerKind
    text: str
    unit: str
    formula: str | None
    # The formula's value, unrounded.
    value: Decimal | None
    number: str | None
    # In prompt order; none for closed-book and errors.
    sources: tuple[GivenSource, ...]
    # parsed-text only: whether some of the PDF's chunks didn't fit.
    cut: bool | None
    problems: tuple[str, ...]
    # From the start of the search, or the source's lookup, to the answer.
    seconds: float
    scored: Scored
    strict: bool
    number_match: bool
    # The LLM calls and their tokens; None in results written before step 22
    # and for errors.
    llm_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    # The agent's tool calls by name, in order; None for the other ways.
    tool_calls: tuple[str, ...] | None = None


class AnswerRunInfo(BaseModel):
    """What a run was, written next to its results when it starts and again
    when it finishes."""

    run: str
    way: Way
    compared_with: str | None
    dataset: str
    split: str
    database: str
    llm: LlmSettings
    retrieval: RetrievalSettings
    chunking: ChunkingSettings
    # Asked; and left out by rule 8 (yes/no and dates).
    questions: int
    left_out: list[str]
    started: datetime
    finished: datetime | None
    host: str
    commit: str | None
    uncommitted_changes: bool | None
    # The server's entry for the model in /v1/models.
    model: dict[str, Any]
    # TEI's and the reranker's /info, for the search runs.
    tei: dict[str, Any] | None
    reranker: dict[str, Any] | None


# What may differ when a run is resumed: when and where it ran.
_NOT_SETUP = frozenset({"started", "finished", "host"})
# The keys of the server's model entry that may differ: vLLM writes the time
# of the request into created and a random id into permission.
_NOT_MODEL = frozenset({"created", "permission"})

# Number Match's tolerance, ε in the paper (arXiv 2506.12071, sections 3 and 5.3).
TOLERANCE = Decimal("0.01")

_SCALES = {"thousand": 3, "million": 6, "billion": 9}
_SCALE = re.compile(r"\b(thousand|million|billion)s?\b", re.IGNORECASE)
_PERCENT = re.compile(r"%|\bpercent", re.IGNORECASE)
# A scale word after the number, as in "$533 million" or "$1.2bn": TAT-QA's
# official scorer reads it too (tatqa_utils.to_number).
_TRAILING_SCALE = re.compile(
    r"(?P<number>.*\d\)?)\s*(?P<word>thousand|million|billion|bn)s?", re.IGNORECASE
)
# FinQA writes yes and no as 1 and 0 without a decimal point; its numbers have
# one ("1.0"). On dev this marks exactly the 10 yes/no questions.
_YES_NO = frozenset({"0", "1"})


def expected_number(answer: str) -> Decimal | None:
    """The expected answer as a number; None for a question step 20 leaves out:
    a date (TAT-DQA's "2021-12-12") or a yes/no question."""
    if answer in _YES_NO:
        return None
    try:
        number = Decimal(answer)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def expected_value(question: Question) -> Decimal | None:
    """The question's expected answer as a number: financebench_number for
    FinanceBench, otherwise expected_number."""
    if question.dataset != "financebench":
        return expected_number(question.answer)
    return financebench_number(question.answer)


def financebench_number(answer: str) -> Decimal | None:
    """A FinanceBench answer that is exactly one number, such as "$11588.00"
    or "1.9%", as a number; None for a text answer."""
    parsed = parse_number(answer)
    return parsed.value if parsed else None


def number_match(predicted: Decimal, expected: Decimal) -> bool:
    """T²-RAGBench's Number Match: equal within 1% after removing any power of
    ten, signs ignored.

    Both below TOLERANCE also match. One of them zero and the other not is no
    match; the paper's formula is undefined there.
    """
    a_star, a = abs(predicted), abs(expected)
    if a_star < TOLERANCE and a < TOLERANCE:
        return True
    if a_star == 0 or a == 0:
        return False
    ratio = a_star / a
    power = int(ratio.log10().to_integral_value(ROUND_HALF_UP))
    return abs(ratio.scaleb(-power) - 1) < TOLERANCE


def scale(unit: str) -> int:
    """The power of ten that the unit's thousand, million or billion stands
    for; 0 without one."""
    match = _SCALE.search(unit)
    return _SCALES[match[1].lower()] if match else 0


def strict_match(shown: Decimal, unit: str, expected: Decimal) -> bool:
    """Our strict score: whether the value, as the answer shows it, is the
    expected answer.

    shown keeps the decimals the answer shows (a calculated value rounded to
    2), so a value matches within half a unit of its last digit. A reading
    scaled by the unit gets a tolerance scaled the same way. Signs must agree;
    zero has none.
    """
    if shown != 0 and expected != 0 and (shown < 0) != (expected < 0):
        return False
    exponent = shown.as_tuple().exponent
    # An int for every finite Decimal.
    assert isinstance(exponent, int)
    half_unit = Decimal(5).scaleb(exponent - 1)
    powers = [0]
    if scale(unit):
        powers.append(scale(unit))
    if _PERCENT.search(unit):
        powers.append(-2)
    return any(
        abs(shown.scaleb(power) - expected) <= half_unit.scaleb(power)
        for power in powers
    )


CLOSED_BOOK_RULES = f"""You answer questions about companies' financial reports \
from what you know. No sources are given.

Rules:
- If you don't know the answer, set found to false, answer and unit to "", \
sources to [] and formula and number to null.
- Never calculate yourself. If the answer needs arithmetic, write a formula \
with the numbers you know, the operators + - * / and brackets. In the answer, \
write {RESULT} where the formula's value goes; code calculates it and puts it \
there.
- Give the unit of the answer's main number, such as "USD millions" or "%".
- If the answer has no {RESULT}, copy its main number into number exactly as \
the answer writes it, with its sign, such as "1,212" or a year such as \
"2019"; otherwise set number to null.
- Set sources to []."""


def closed_book_messages(question: str) -> list[BaseMessage]:
    """The closed-book rules, fixed RAG's examples for the answer's format,
    then the question alone."""
    examples = messages([], question)[1:-1]
    return [
        SystemMessage(CLOSED_BOOK_RULES),
        *examples,
        HumanMessage(f"Question: {question}"),
    ]


async def answer_closed_book(model: BaseChatModel, question: str) -> RagAnswer:
    """The LLM's answer without documents: what it already knows.

    One call, without the guard or a retry, as nothing is printed to check
    against. A formula is calculated with its own numbers; if it can't be, the
    answer keeps {result} and the error is in problems.
    """
    llm = model.bind(response_format=RESPONSE_FORMAT)
    reply = await llm.ainvoke(closed_book_messages(question))
    usage = usage_of([reply])
    parsed = LlmAnswer.model_validate_json(reply.text)
    if not parsed.found:
        return RagAnswer(kind="not_found", usage=usage)
    text, value, problems = parsed.answer, None, []
    if parsed.formula:
        try:
            value = calculate(parsed.formula, numbers_in(parsed.formula))
        except FormulaError as error:
            problems.append(f"formula: {error}")
        else:
            rounded = value.quantize(Decimal("0.01"), ROUND_HALF_UP)
            text = text.replace(RESULT, f"{rounded:,}")
    return RagAnswer(
        kind="answer",
        text=text,
        unit=parsed.unit,
        formula=parsed.formula,
        value=value,
        number=parsed.number,
        problems=problems,
        usage=usage,
    )


async def dataset_source(
    session: AsyncSession, document_id: int, context: str
) -> Source:
    """The dataset's text of the question's PDF as one source, with the header
    our chunks of that PDF would have: its company, year and pages."""
    company, report_year = (
        await session.execute(
            select(Company.name, Document.report_year)
            .outerjoin(Company, Company.id == Document.company_id)
            .where(Document.id == document_id)
        )
    ).one()
    page, page_to = (
        await session.execute(
            select(func.min(Chunk.page), func.max(Chunk.page_to)).where(
                Chunk.document_id == document_id
            )
        )
    ).one()
    return Source(1, company, report_year, page, page_to, "text", context, document_id)


async def document_sources(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    settings: LlmSettings,
    document_id: int,
    question: str,
) -> tuple[list[Source], bool]:
    """Our chunks of the question's PDF as sources, in reading order, and
    whether all of them fit.

    A table's parts become its whole table; rows are left out, as their table
    is stored too. They are fitted to the context as fixed RAG fits search
    hits: one that doesn't fit is left out, and later, smaller ones may still
    fit.
    """
    chunks = await session.execute(
        select(
            Chunk.id,
            Chunk.company_id,
            Chunk.kind,
            Chunk.page,
            Chunk.page_to,
            Chunk.table_index,
            Chunk.text,
        )
        .where(Chunk.document_id == document_id, Chunk.kind != "row")
        .order_by(Chunk.position)
    )
    hits = []
    # A table's parts follow each other and share its table_index, from 0;
    # each text chunk is a piece of its own, with a key below 0.
    for _, group in groupby(
        chunks, key=lambda c: c.table_index if c.table_index is not None else -c.id
    ):
        parts = list(group)
        first = parts[0]
        hits.append(
            Hit(
                chunk_id=first.id,
                document_id=document_id,
                company_id=first.company_id,
                kind=first.kind,
                page=min(part.page for part in parts),
                page_to=max(part.page_to for part in parts),
                table_index=first.table_index,
                score=0.0,
                text=whole_table([part.text for part in parts]),
            )
        )
    sources = await prompt_sources(session, tei, settings, [hits], question)
    return sources, len(sources) == len(hits)


async def search_sources(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    settings: Settings,
    question: str,
    company_id: int,
    hidden_document: int | None = None,
) -> list[Source]:
    """Fixed RAG's sources from a search inside the question's company, with
    the hidden document's chunks never found."""
    ranked = await search(
        session,
        tei,
        reranker,
        settings.retrieval,
        question,
        [company_id],
        excluded_documents=() if hidden_document is None else (hidden_document,),
    )
    return await prompt_sources(session, tei, settings.llm, ranked, question)


def score(answer: RagAnswer, expected: Decimal) -> tuple[Scored, bool, bool]:
    """What was scored, the strict score and Number Match.

    With a formula, the strict score takes its value as the answer shows it,
    rounded to 2 decimals, and Number Match the unrounded value. Without one,
    both take the answer's number as parse_number reads it; a percent sign in
    it counts as the unit "%", and a scale word after it as the unit's scale,
    before the unit's own. Any other kind of answer is wrong for both.
    """
    if answer.kind != "answer":
        return "no answer", False, False
    if answer.formula:
        if answer.value is None:
            return "no number", False, False
        shown = answer.value.quantize(Decimal("0.01"), ROUND_HALF_UP)
        return (
            "formula",
            strict_match(shown, answer.unit, expected),
            number_match(answer.value, expected),
        )
    number, unit = answer.number, answer.unit
    if number and (trailing := _TRAILING_SCALE.fullmatch(number.strip())):
        word = trailing["word"].lower()
        number = trailing["number"]
        unit = f"{'billion' if word == 'bn' else word} {unit}"
    parsed = parse_number(number) if number else None
    if parsed is None:
        return "no number", False, False
    unit = f"{unit} %" if parsed.percent else unit
    return (
        "number",
        strict_match(parsed.value, unit, expected),
        number_match(parsed.value, expected),
    )


async def evaluate_answers(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    run: AnswerRun,
    questions: Sequence[Question],
    contexts: Mapping[str, str],
    done: Callable[[AnswerResult], object],
) -> None:
    """Answer every question in the run's way, in order, passing each result
    to `done` as soon as it is scored.

    `settings.retrieval` already holds the run's changes; `contexts` holds the
    dataset's text of each question's PDF, for dataset-text. An answer to a
    FinanceBench question without an expected number is scored as "text".
    Raises ValueError before the first question if a FinQA or TAT-DQA
    question has no expected number or a question's PDF isn't a document with
    a company in this database.
    """
    documents = await question_documents(session, questions)
    expected = {q.id: expected_value(q) for q in questions}
    unscorable = [
        q.id
        for q in questions
        if expected[q.id] is None and q.dataset != "financebench"
    ]
    if unscorable:
        raise ValueError(f"No expected number: {', '.join(unscorable)}")
    for question in questions:
        document_id, company_id = documents[question.pdf_sha256]
        start = time.perf_counter()
        try:
            answer, given, cut, tools = await _answer(
                session,
                tei,
                reranker,
                model,
                settings,
                run.way,
                question,
                document_id,
                company_id,
                contexts,
            )
        except (
            ValidationError,
            openai.BadRequestError,
            openai.LengthFinishReasonError,
        ) as error:
            if isinstance(error, openai.BadRequestError) and not _too_long(error):
                raise
            done(_error(question, error, time.perf_counter() - start))
            continue
        seconds = time.perf_counter() - start
        number = expected[question.id]
        if number is None:
            scored = "text" if answer.kind == "answer" else "no answer"
            strict = matched = False
        else:
            scored, strict, matched = score(answer, number)
        sources = await _given_sources(session, given, answer)
        done(
            AnswerResult(
                id=question.id,
                company=question.company,
                expected=question.answer,
                kind=answer.kind,
                text=answer.text,
                unit=answer.unit,
                formula=answer.formula,
                value=answer.value,
                number=answer.number,
                sources=sources,
                cut=cut,
                problems=tuple(answer.problems),
                seconds=seconds,
                scored=scored,
                strict=strict,
                number_match=matched,
                llm_calls=answer.usage.calls if answer.usage else None,
                input_tokens=answer.usage.input_tokens if answer.usage else None,
                output_tokens=answer.usage.output_tokens if answer.usage else None,
                tool_calls=tools,
            )
        )


async def _answer(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    way: Way,
    question: Question,
    document_id: int,
    company_id: int,
    contexts: Mapping[str, str],
) -> tuple[RagAnswer, list[Source], bool | None, tuple[str, ...] | None]:
    """The answer, the sources the LLM got, for parsed-text whether the PDF
    was cut, and for the agent its tool calls."""
    if way == "closed-book":
        return await answer_closed_book(model, question.question), [], None, None
    if way == "agent":
        reading = Reading(
            session,
            tei,
            reranker,
            settings.retrieval,
            (company_id,),
            question.question,
        )
        result = await answer_with_agent(model, reading)
        tools = tuple(call.name for call in result.tool_calls)
        return result.answer, reading.sources, None, tools
    cut = None
    if way == "dataset-text":
        sources = [await dataset_source(session, document_id, contexts[question.id])]
    elif way == "parsed-text":
        sources, complete = await document_sources(
            session, tei, settings.llm, document_id, question.question
        )
        cut = not complete
    else:
        hidden = document_id if way == "hidden-pdf" else None
        sources = await search_sources(
            session, tei, reranker, settings, question.question, company_id, hidden
        )
    answer = await answer_from_sources(model, question.question, sources)
    return answer, sources, cut, None


async def _given_sources(
    session: AsyncSession, given: Sequence[Source], answer: RagAnswer
) -> tuple[GivenSource, ...]:
    """The sources the LLM was given, each with its chunk and PDF, and its
    text if the answer cites it."""
    if not given:
        return ()
    rows = await session.execute(
        select(Document.id, Document.file_path).where(
            Document.id.in_({source.document_id for source in given})
        )
    )
    # Every source given here has its document.
    paths: dict[int | None, str] = dict(rows.tuples().all())
    cited = {source.id for source in answer.sources}
    return tuple(
        GivenSource(
            id=source.id,
            chunk_id=source.chunk_id,
            file=paths[source.document_id],
            cited=source.id in cited,
            text=source.text if source.id in cited else None,
        )
        for source in given
    )


def _too_long(error: openai.BadRequestError) -> bool:
    """Whether the server rejected the prompt as longer than its context:
    Ollama says "exceeds the available context size", vLLM "maximum context
    length"."""
    return "context" in str(error).lower()


def _error(question: Question, error: Exception, seconds: float) -> AnswerResult:
    return AnswerResult(
        id=question.id,
        company=question.company,
        expected=question.answer,
        kind="error",
        text="",
        unit="",
        formula=None,
        value=None,
        number=None,
        sources=(),
        cut=None,
        problems=(f"{type(error).__name__}: {error}",),
        seconds=seconds,
        scored="no answer",
        strict=False,
        number_match=False,
    )


def model_folder(model: str) -> str:
    """The model's name as a folder name: qwen3-4b-instruct-2507-q4_K_M."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def read_results(file: Path) -> list[AnswerResult]:
    """The results a run has written so far.

    A last line cut off by a crash is dropped from the file too, so appending
    goes on after the last whole result. Raises ValueError for a broken line
    before the last.
    """
    lines = file.read_text(encoding="utf-8").splitlines()
    results = []
    for n, line in enumerate(lines, start=1):
        try:
            results.append(AnswerResult.model_validate_json(line))
        except ValidationError:
            if n < len(lines):
                raise ValueError(f"{file}, line {n}: not a result") from None
            file.write_text(
                "".join(f"{whole}\n" for whole in lines[:-1]), encoding="utf-8"
            )
    return results


def start_files(
    folder: Path, run: str, info: AnswerRunInfo, resume: bool
) -> tuple[set[str], AnswerRunInfo]:
    """Prepare <run>.jsonl and write <run>.json; the ids already answered and
    the info to finish with.

    Without resume, the run starts anew. With it, the earlier part's results
    stay, and it keeps its start time; raises ValueError if that part ran with
    another setup (model, settings, commit, questions, ...) or isn't there.
    """
    folder.mkdir(parents=True, exist_ok=True)
    results, info_file = folder / f"{run}.jsonl", folder / f"{run}.json"
    done: set[str] = set()
    if resume:
        if not info_file.is_file() or not results.is_file():
            raise ValueError(f"Nothing to resume in {folder} for {run}")
        old = AnswerRunInfo.model_validate_json(info_file.read_text(encoding="utf-8"))
        differences = [
            name
            for name in AnswerRunInfo.model_fields
            if name not in _NOT_SETUP and _setup(old, name) != _setup(info, name)
        ]
        if differences:
            raise ValueError(
                f"{info_file} ran with another {', '.join(differences)}; "
                "start it anew without --resume"
            )
        done = {result.id for result in read_results(results)}
        info = info.model_copy(update={"started": old.started})
    else:
        results.write_text("", encoding="utf-8")
    write_info(folder, run, info)
    return done, info


def _setup(info: AnswerRunInfo, name: str) -> Any:
    """The field as a resume compares it."""
    value = getattr(info, name)
    if name == "model":
        return {k: v for k, v in value.items() if k not in _NOT_MODEL}
    return value


def append_result(folder: Path, run: str, result: AnswerResult) -> None:
    """Add one result to <run>.jsonl, at once."""
    with (folder / f"{run}.jsonl").open("a", encoding="utf-8") as file:
        file.write(result.model_dump_json() + "\n")


def write_info(folder: Path, run: str, info: AnswerRunInfo) -> None:
    (folder / f"{run}.json").write_text(
        info.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
