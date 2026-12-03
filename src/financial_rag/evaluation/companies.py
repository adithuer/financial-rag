"""Company lookup evaluation: the lookup on a split's questions, in their dataset's database.

The right company of a question is the one stored for its PDF, so the metadata
import is checked along with the lookup.
"""

import re
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Company, Document
from financial_rag.evaluation.benchmarks import Question
from financial_rag.query.companies import CompanyLookup, lookup_companies

Outcome = Literal[
    "right",
    "wrong",
    "several, with the right one",
    "several, without the right one",
    "none",
]
OUTCOMES: tuple[Outcome, ...] = (
    "right",
    "wrong",
    "several, with the right one",
    "several, without the right one",
    "none",
)
# Example questions in the report for each outcome other than "right".
EXAMPLES = 10


class Match(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    key: str
    score: float


class CompanyResult(BaseModel):
    """The lookup's result for one question."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    # The company stored for the question's PDF.
    company: str
    kind: Literal["found", "candidates", "none"]
    matches: tuple[Match, ...]
    outcome: Outcome
    # Found by pg_trgm's similarity, not by an exact name or alias.
    trigram: bool


def outcome(lookup: CompanyLookup, right_id: int) -> Outcome:
    """Several companies, found or candidates, count as several."""
    ids = {match.id for match in lookup.companies}
    if not ids:
        return "none"
    if len(ids) > 1:
        if right_id in ids:
            return "several, with the right one"
        return "several, without the right one"
    return "right" if right_id in ids else "wrong"


async def evaluate_companies(
    session: AsyncSession, questions: Sequence[Question]
) -> list[CompanyResult]:
    """Run the lookup on each question.

    Raises ValueError before the first lookup if a question's PDF isn't a
    document with a company in this database, such as another dataset's.
    """
    rows = await session.execute(
        select(Document.sha256, Company.id, Company.name)
        .join(Company, Company.id == Document.company_id)
        .where(Document.sha256.in_({question.pdf_sha256 for question in questions}))
    )
    right = {sha256: (company_id, name) for sha256, company_id, name in rows}
    missing = [
        question.id for question in questions if question.pdf_sha256 not in right
    ]
    if missing:
        raise ValueError(
            f"{len(missing):,} of {len(questions):,} questions have no document "
            f"with a company in this database, such as {', '.join(missing[:5])}"
        )
    results = []
    for question in questions:
        lookup = await lookup_companies(session, question.question)
        right_id, right_name = right[question.pdf_sha256]
        results.append(
            CompanyResult(
                id=question.id,
                question=question.question,
                company=right_name,
                kind=lookup.kind,
                matches=tuple(
                    Match(name=match.name, key=match.key, score=match.score)
                    for match in lookup.companies
                ),
                outcome=outcome(lookup, right_id),
                trigram=any(match.score < 1.0 for match in lookup.companies),
            )
        )
    return results


def summary(results: Sequence[CompanyResult]) -> str:
    counts = Counter(result.outcome for result in results)
    return ", ".join(f"{counts[name]:,} {name}" for name in OUTCOMES)


def companies_report(dataset: str, split: str, results: Sequence[CompanyResult]) -> str:
    """Markdown: how often each outcome occurs, and examples of the misses."""
    counts = Counter(result.outcome for result in results)
    trigram = [result for result in results if result.trigram]
    lines = [
        f"# Company lookup: {dataset} {split}",
        "",
        (
            f"{len(results):,} questions. The right company is the one stored for "
            "the question's PDF. Several companies, found or offered as candidates, "
            "count as several; with none, search would cover all documents."
        ),
        "",
        "| Outcome | Questions | Share |",
        "| --- | ---: | ---: |",
        *(
            f"| {name} | {counts[name]:,} | {counts[name] / len(results):.1%} |"
            for name in OUTCOMES
        ),
        "",
        (
            "Found by trigram similarity, not by an exact name or alias: "
            f"{len(trigram):,} ({summary(trigram)})."
        ),
    ]
    for name in OUTCOMES[1:]:
        examples = sorted(
            (result for result in results if result.outcome == name),
            key=lambda result: result.id,
        )[:EXAMPLES]
        if not examples:
            continue
        lines += [
            "",
            f"## {name.capitalize()}: {counts[name]:,}",
            "",
            "| Question | Right company | Found |",
            "| --- | --- | --- |",
            *(
                f"| {result.id}: {_cell(result.question)} | {_cell(result.company)} "
                f"| {_found(result)} |"
                for result in examples
            ),
        ]
    return "\n".join(lines) + "\n"


def _found(result: CompanyResult) -> str:
    if not result.matches:
        return "–"
    return "; ".join(
        f"{_cell(match.name)} (`{match.key}`"
        + (f", {match.score:.2f})" if match.score < 1.0 else ")")
        for match in result.matches
    )


def _cell(text: str) -> str:
    """Text for a Markdown table cell: one line, with "|" escaped."""
    return re.sub(r"\s+", " ", text).replace("|", "\\|")
