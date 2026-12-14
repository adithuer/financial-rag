"""An answer as the user reads it: its text, then the sources it cites.

Each cited source shows the values the answer took from it, as the source
prints them: the formula's numbers, or without a formula the answer's main
number.
"""

from decimal import Decimal

from financial_rag.numbers import numbers_in, printed_matches
from financial_rag.query.prompts import Source
from financial_rag.query.rag import RagAnswer

NOT_FOUND = "The documents don't contain the answer."
SOURCES_ONLY = "I couldn't give a checked answer. These are the sources I read:"


def render(answer: RagAnswer) -> str:
    match answer.kind:
        case "answer":
            return _answer(answer)
        case "not_found":
            return NOT_FOUND
        case "sources_only":
            return "\n".join([SOURCES_ONLY, *(_place(s) for s in answer.sources)])
        case "ask_company":
            return f"Which company do you mean: {_choices(answer.candidates)}?"
        case "all_companies":
            return answer.text


def _answer(answer: RagAnswer) -> str:
    details = f"Unit: {answer.unit}"
    if answer.formula:
        details += f" · Formula: {answer.formula}"
    used = _used(answer)
    lines = [
        answer.text,
        "",
        details,
        "",
        "Sources:",
        *(_cited(source, used) for source in answer.sources),
    ]
    return "\n".join(lines)


def _used(answer: RagAnswer) -> set[Decimal]:
    """The values the answer took from its sources."""
    if answer.formula:
        return numbers_in(answer.formula)
    if answer.number:
        return numbers_in(answer.number)
    return numbers_in(answer.text)


def _cited(source: Source, used: set[Decimal]) -> str:
    """The source's place and the used values it prints, each once."""
    printed: list[str] = []
    for value, text in printed_matches(source.text):
        if value in used and text not in printed:
            printed.append(text)
    place = _place(source)
    return f"{place}: {'; '.join(printed)}" if printed else place


def _place(source: Source) -> str:
    """[1] Acme Corp, 2019, page 12"""
    pages = (
        f"page {source.page}"
        if source.page == source.page_to
        else f"pages {source.page}–{source.page_to}"
    )
    parts = [source.company or "Unknown company"]
    if source.report_year is not None:
        parts.append(str(source.report_year))
    return f"[{source.id}] {', '.join([*parts, pages])}"


def _choices(names: list[str]) -> str:
    """A, B or C"""
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} or {names[-1]}"
