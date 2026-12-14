"""Fixed RAG: company lookup, search, then one LLM call, in an order code sets.

The LLM calls no tools. It answers from the sources with numbers copied from
them and, for anything calculated, a formula that code calculates. The guard
then checks every number in the answer; after one failed retry the user gets
the sources instead.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal
from itertools import zip_longest
from typing import Literal

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import LlmSettings, Settings
from financial_rag.db.models import Company, Document
from financial_rag.numbers import numbers_in
from financial_rag.query.calculator import FormulaError, calculate
from financial_rag.query.companies import lookup_companies
from financial_rag.query.guard import rounds_to, unsupported_numbers
from financial_rag.query.llm import NO_CALLS, Usage, usage_of
from financial_rag.query.prompts import (
    RESULT,
    LlmAnswer,
    Source,
    messages,
    retry_formula,
    retry_unsupported,
    source_block,
)
from financial_rag.query.search import Hit, search
from financial_rag.tei import count_tokens

# The LLM's tokens per token of the embedding model, which TEI counts: Qwen3
# counted 0.96 to 1.20 times as many on six FinQA and TAT-DQA pages and 1.06
# times on the rules (2026-12-06); 1.25 leaves a margin.
TOKEN_FACTOR = 1.25

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "schema": LlmAnswer.model_json_schema(),
        "strict": True,
    },
}


@dataclass(frozen=True)
class RagAnswer:
    # answer: text passed the guard. not_found: no source holds the answer.
    # sources_only: both attempts failed; sources are all the LLM saw.
    # ask_company: several companies match; the user chooses one.
    # all_companies: the list query_metrics or check_each_company wrote.
    kind: Literal["answer", "not_found", "sources_only", "ask_company", "all_companies"]
    # The answer as shown, the calculated value with 2 decimals.
    text: str = ""
    unit: str = ""
    formula: str | None = None
    # The formula's value, unrounded.
    value: Decimal | None = None
    # Without a formula, the answer's main number as the LLM wrote it, such as
    # "-1,212"; step 20 scores it.
    number: str | None = None
    sources: list[Source] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    # What failed in each attempt that failed, for the logs.
    problems: list[str] = field(default_factory=list)
    # The LLM calls behind the answer; a measurement, so equal answers stay
    # equal whatever it cost.
    usage: Usage | None = field(default=None, compare=False)


async def answer_question(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    question: str,
) -> RagAnswer:
    """The answer to the question, from the documents of the companies it names.

    Without a company, search covers all documents. `tei` and `reranker` have
    the two services' URLs as their base URLs.
    """
    lookup = await lookup_companies(session, question)
    if lookup.kind == "candidates":
        return RagAnswer(
            kind="ask_company",
            candidates=[c.name for c in lookup.companies],
            usage=NO_CALLS,
        )
    company_ids = [c.id for c in lookup.companies]
    ranked = await search(
        session, tei, reranker, settings.retrieval, question, company_ids
    )
    sources = await prompt_sources(session, tei, settings.llm, ranked, question)
    return await answer_from_sources(model, question, sources)


async def prompt_sources(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    settings: LlmSettings,
    ranked: Sequence[Sequence[Hit]],
    question: str,
) -> list[Source]:
    """The hits that fit the context as sources, numbered in prompt order."""
    hits = [hit for hits in ranked for hit in hits]
    if not hits:
        return []
    rows = await session.execute(
        select(Document.id, Company.name, Document.report_year)
        .outerjoin(Company, Company.id == Document.company_id)
        .where(Document.id.in_({hit.document_id for hit in hits}))
    )
    documents = {id: (name, year) for id, name, year in rows}

    def source(hit: Hit, id: int) -> Source:
        company, report_year = documents[hit.document_id]
        return Source(
            id,
            company,
            report_year,
            hit.page,
            hit.page_to,
            hit.kind,
            hit.text,
            hit.document_id,
            hit.chunk_id,
            hit.score,
        )

    fixed = "\n\n".join(message.text for message in messages([], question))
    blocks = [source_block(source(hit, 0)) for hit in hits]
    [fixed_tokens, *block_tokens] = await count_tokens(tei, [fixed, *blocks])
    tokens = dict(zip((hit.chunk_id for hit in hits), block_tokens, strict=True))
    budget = int((settings.context_tokens - settings.answer_tokens) / TOKEN_FACTOR)
    chosen = fit_sources(
        [[(hit, tokens[hit.chunk_id]) for hit in hits] for hits in ranked],
        budget - fixed_tokens,
    )
    return [source(hit, id) for id, hit in enumerate(chosen, start=1)]


def fit_sources(ranked: Sequence[Sequence[tuple[Hit, int]]], budget: int) -> list[Hit]:
    """The hits that fit the budget of tokens, taken in turns.

    ranked: one list per company of hits with their tokens, best first. Each
    company's best hit comes first, then each one's second, and so on; a hit
    that doesn't fit is left out, and later, smaller ones may still fit.
    """
    chosen: list[Hit] = []
    used = 0
    for turn in zip_longest(*ranked):
        for item in turn:
            if item is None:
                continue
            hit, tokens = item
            if used + tokens <= budget:
                chosen.append(hit)
                used += tokens
    return chosen


async def answer_from_sources(
    model: BaseChatModel, question: str, sources: Sequence[Source]
) -> RagAnswer:
    """The LLM's answer from the sources, checked, with one retry.

    The numbers the answer and the formula may use are those printed in the
    sources the LLM cites and those in the question.
    """
    if not sources:
        return RagAnswer(kind="not_found", usage=NO_CALLS)
    llm = model.bind(response_format=RESPONSE_FORMAT)
    history: list[BaseMessage] = messages(sources, question)
    problems: list[str] = []
    replies: list[BaseMessage] = []
    for _ in range(2):
        reply = await llm.ainvoke(history)
        replies.append(reply)
        parsed = LlmAnswer.model_validate_json(reply.text)
        if not parsed.found:
            return RagAnswer(
                kind="not_found", problems=problems, usage=usage_of(replies)
            )
        cited = [source for source in sources if source.id in parsed.sources]
        printed = numbers_in(question).union(
            *(numbers_in(source.text) for source in cited)
        )
        checked = check_answer(parsed, cited, printed)
        if isinstance(checked, RagAnswer):
            return replace(checked, problems=problems, usage=usage_of(replies))
        problems.append(checked.problem)
        history = [*history, reply, checked.retry]
    return RagAnswer(
        kind="sources_only",
        sources=list(sources),
        problems=problems,
        usage=usage_of(replies),
    )


@dataclass(frozen=True)
class FailedCheck:
    """Why an answer failed its check, and the message that asks for another."""

    problem: str
    retry: HumanMessage


def check_answer(
    parsed: LlmAnswer,
    cited: Sequence[Source],
    printed: Collection[Decimal],
    calculated: Collection[Decimal] = (),
) -> RagAnswer | FailedCheck:
    """The found answer with its formula's value filled in, if the calculator
    and the guard accept it.

    printed: the numbers the formula and the answer may use. calculated:
    results calculated before, unrounded; a number in the answer may also be
    one of them, rounded to the decimals it shows.
    """
    try:
        value = _value(parsed, printed)
    except FormulaError as error:
        return FailedCheck(f"formula: {error}", retry_formula(error))
    text = parsed.answer
    if value is not None:
        rounded = value.quantize(Decimal("0.01"), ROUND_HALF_UP)
        text = text.replace(RESULT, f"{rounded:,}")
    unsupported = [
        number
        for number in unsupported_numbers(text, printed, value)
        if not any(rounds_to(result, number) for result in calculated)
    ]
    if unsupported:
        return FailedCheck(
            "unsupported: " + ", ".join(map(str, unsupported)),
            retry_unsupported(unsupported),
        )
    return RagAnswer(
        kind="answer",
        text=text,
        unit=parsed.unit,
        formula=parsed.formula,
        value=value,
        number=parsed.number,
        sources=list(cited),
    )


def _value(parsed: LlmAnswer, printed: Collection[Decimal]) -> Decimal | None:
    if parsed.formula:
        return calculate(parsed.formula, printed)
    if RESULT in parsed.answer:
        raise FormulaError(f"the answer has {RESULT} but no formula")
    return None
