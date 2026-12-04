"""Company lookup: the companies a question names, as ids, found by code, not an LLM.

Names, aliases and the question are normalized the same way, and each name and
alias also gets its usual variants as keys (name_keys). A key that appears in
the question as whole words names its company. Only if no key does, pg_trgm's
word_similarity finds near misses such as typos. Only companies with current
documents take part. The company is never guessed: without a match, the result
is "none", and search covers all documents (step 16).
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Company, CompanyAlias, Document
from financial_rag.ingestion.documents import MISSING, SUPERSEDED

# Legal forms at the end of a name, as normalize writes them: the common
# abbreviations in English, German and French names. ISO 20275 lists them for
# every jurisdiction.
LEGAL_FORMS = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "ltd",
        "limited",
        "llc",
        "lp",
        "llp",
        "plc",
        "ag",
        "gmbh",
        "sa",
        "sarl",
        "se",
        "nv",
        "bv",
        "spa",
        "ab",
        "asa",
        "oyj",
    }
)
# A name in list form, with a part moved to the end: "Hartford (The)".
INVERTED = re.compile(r"^(.*\S)\s*\(([^()]+)\)\s*$")
WORD = re.compile(r"[^\W_]+")
# Lowest pg_trgm word_similarity for a near miss. Chosen on the dev questions
# (decisions.md, 2026-12-03): 0.7 added wrong candidates such as "technology",
# 0.8 on keys without a legal form added none.
FUZZY_THRESHOLD = 0.8


@dataclass(frozen=True)
class CompanyMatch:
    id: int
    name: str
    # The key that matched, as normalize writes it.
    key: str
    # 1.0 for an exact match, otherwise pg_trgm's word_similarity.
    score: float


@dataclass(frozen=True)
class CompanyLookup:
    # found: the question names these companies, one or more.
    # candidates: several near misses; the user chooses one.
    # none: no company found.
    kind: Literal["found", "candidates", "none"]
    companies: tuple[CompanyMatch, ...] = ()


def normalize(text: str) -> str:
    """Lower case, without accents, dots or other punctuation.

    "S.A." becomes "sa", "Under Armour's" becomes "under armour s" and
    "accenture-plc" becomes "accenture plc".
    """
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(WORD.findall(letters.replace(".", "")))


def name_keys(name: str) -> set[str]:
    """The keys of a name or alias: its own and those of its usual variants.

    The variants are the name without its legal form ("Accenture"), with a
    list form undone ("Hartford (The)" -> "The Hartford") and without a
    leading "The" ("Hartford").
    """
    names = [name]
    if inverted := INVERTED.match(name):
        names.append(f"{inverted[2]} {inverted[1]}")
    keys: set[str] = set()
    for key in map(normalize, names):
        variants = {key}
        if key.startswith("the "):
            variants.add(key.removeprefix("the "))
        keys |= variants | {without_legal_form(variant) for variant in variants}
    keys.discard("")
    return keys


def without_legal_form(key: str) -> str:
    """The key without legal forms at its end; a name made only of one keeps it."""
    words = key.split()
    while len(words) > 1 and words[-1] in LEGAL_FORMS:
        words.pop()
    return " ".join(words)


def find_exact(
    question: str, companies_by_key: Mapping[str, Collection[int]]
) -> dict[int, str]:
    """Company id -> the longest of its keys that the question has as whole words."""
    words = normalize(question).split()
    longest = max((key.count(" ") + 1 for key in companies_by_key), default=0)
    found: dict[int, str] = {}
    for start in range(len(words)):
        for length in range(1, min(longest, len(words) - start) + 1):
            key = " ".join(words[start : start + length])
            for company_id in companies_by_key.get(key, ()):
                if len(key) > len(found.get(company_id, "")):
                    found[company_id] = key
    return found


async def lookup_companies(session: AsyncSession, question: str) -> CompanyLookup:
    """The companies the question names, found as described in the module."""
    current = select(Document.company_id).where(
        Document.status.not_in((SUPERSEDED, MISSING))
    )
    rows = await session.execute(
        select(Company.id, Company.name, CompanyAlias.alias)
        .outerjoin(CompanyAlias, CompanyAlias.company_id == Company.id)
        .where(Company.id.in_(current))
    )
    names: dict[int, str] = {}
    companies_by_key: dict[str, set[int]] = defaultdict(set)
    for company_id, name, alias in rows:
        names[company_id] = name
        for key in name_keys(name) | (name_keys(alias) if alias else set()):
            companies_by_key[key].add(company_id)

    exact = find_exact(question, companies_by_key)
    if exact:
        return CompanyLookup(
            "found",
            tuple(
                CompanyMatch(company_id, names[company_id], key, 1.0)
                for company_id, key in sorted(exact.items())
            ),
        )

    near = await _near_misses(session, question, companies_by_key)
    matches = tuple(
        CompanyMatch(company_id, names[company_id], key, score)
        for company_id, (key, score) in sorted(
            near.items(), key=lambda item: (-item[1][1], item[0])
        )
    )
    if len(matches) > 1:
        return CompanyLookup("candidates", matches)
    return CompanyLookup("found", matches) if matches else CompanyLookup("none")


async def company_keys(session: AsyncSession, company_ids: Collection[int]) -> set[str]:
    """Every key of these companies' names and aliases (name_keys).

    Keyword search removes them from the question (step 16).
    """
    rows = await session.execute(
        select(Company.name, CompanyAlias.alias)
        .outerjoin(CompanyAlias, CompanyAlias.company_id == Company.id)
        .where(Company.id.in_(company_ids))
    )
    keys: set[str] = set()
    for name, alias in rows:
        keys |= name_keys(name) | (name_keys(alias) if alias else set())
    return keys


async def _near_misses(
    session: AsyncSession, question: str, companies_by_key: Mapping[str, set[int]]
) -> dict[int, tuple[str, float]]:
    """Company id -> its best key and score at or above FUZZY_THRESHOLD.

    Only keys without a legal form: one such as "corporation" would match any
    question that has the word.
    """
    fuzzy: dict[str, set[int]] = defaultdict(set)
    for key, company_ids in companies_by_key.items():
        fuzzy[without_legal_form(key)] |= company_ids
    if not fuzzy:
        return {}
    rows = await session.execute(
        text(
            "SELECT key, word_similarity(key, :question) AS score"
            " FROM unnest(CAST(:keys AS text[])) AS key"
            " WHERE word_similarity(key, :question) >= :threshold"
        ),
        {
            "question": normalize(question),
            "keys": sorted(fuzzy),
            "threshold": FUZZY_THRESHOLD,
        },
    )
    best: dict[int, tuple[str, float]] = {}
    for key, score in rows:
        for company_id in fuzzy[key]:
            if score > best.get(company_id, ("", 0.0))[1]:
                best[company_id] = (key, score)
    return best
