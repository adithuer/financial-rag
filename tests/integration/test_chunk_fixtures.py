"""Step 14's checks on the fixtures: Docling parses them, TEI counts the tokens.

Needs Docling's models (`make models`) and the embeddings service (`make up`),
but no Postgres. Small limits split real tables and text, so the checks also
cover parts.
"""

import asyncio
import functools
import hashlib
import json
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from helpers import FIXTURES

from financial_rag.config import ChunkingSettings, Settings
from financial_rag.ingestion.chunking import Chunk, CountTokens, chunk_document
from financial_rag.ingestion.parsing.model import ParsedDocument, TextBlock
from financial_rag.ingestion.parsing.parser import Parser
from financial_rag.tei import count_tokens

pytestmark = [pytest.mark.integration, pytest.mark.docling, pytest.mark.tei]

EXPECTED = FIXTURES.parent / "expected"
PDFS = sorted(FIXTURES.glob("*.pdf"))
STEMS = [pdf.stem for pdf in PDFS]
SETTINGS = Settings(
    postgres_user="unused", postgres_password="unused", postgres_db="unused"
)

# Docling replaces these characters; the expected files keep them as in the PDF
# (as in test_parsing.py).
PLAIN = str.maketrans({"’": "'", "−": "-", " ": " ", " ": " "})

# (text_tokens, max_tokens): the defaults, and limits small enough to split
# the fixtures' long tables and text.
LIMITS = {"default": (512, 1024), "small": (64, 256)}
MODES: list[Literal["whole", "rows"]] = ["whole", "rows"]


@pytest.fixture(scope="module")
def parser(tmp_path_factory: pytest.TempPathFactory) -> Parser:
    """One parser for all tests, with an empty parsed_root of its own."""
    return Parser(SETTINGS.docling_models, tmp_path_factory.mktemp("parsed"))


@pytest.fixture(scope="module")
def documents(parser: Parser) -> dict[str, ParsedDocument]:
    """Every fixture, parsed once: Docling converts it and saves its output."""
    return {pdf.stem: parser.parse(pdf.read_bytes()) for pdf in PDFS}


def settings(
    mode: Literal["whole", "rows"], limits: tuple[int, int]
) -> ChunkingSettings:
    text_tokens, max_tokens = limits
    return ChunkingSettings(
        text_tokens=text_tokens, max_tokens=max_tokens, tables=mode, context=[]
    )


def with_tei[T](work: Callable[[CountTokens], Awaitable[T]]) -> T:
    """Run `work` with the counting function of the running embeddings service."""

    async def main() -> T:
        async with httpx.AsyncClient(
            base_url=SETTINGS.embeddings.url, timeout=60
        ) as client:
            return await work(functools.partial(count_tokens, client))

    return asyncio.run(main())


def chunks_of(document: ParsedDocument, chunking: ChunkingSettings) -> list[Chunk]:
    async def work(count: CountTokens) -> list[Chunk]:
        return await chunk_document(document, chunking, count)

    return with_tei(work)


def tokens_of(texts: Sequence[str]) -> list[int]:
    async def work(count: CountTokens) -> list[int]:
        return await count(texts)

    return with_tei(work)


def expected_tables(pdf: Path) -> list[dict[str, Any]]:
    text = (EXPECTED / f"{pdf.stem}.json").read_text(encoding="utf-8")
    tables: list[dict[str, Any]] = json.loads(text.translate(PLAIN))["tables"]
    return tables


def data_lines(chunk: Chunk) -> list[str]:
    """A table or row chunk's rows, below its heading line and the line under it."""
    lines = chunk.text.splitlines()
    return lines[lines.index(_separator(lines)) + 1 :]


def _separator(lines: list[str]) -> str:
    return next(line for line in lines if set(line) <= set("|- ") and "---" in line)


def by_kind(chunks: list[Chunk], kind: str) -> list[Chunk]:
    return [chunk for chunk in chunks if chunk.kind == kind]


@pytest.mark.parametrize("limits", LIMITS.values(), ids=list(LIMITS))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pdf", PDFS, ids=STEMS)
def test_no_fixture_value_is_lost(
    documents: dict[str, ParsedDocument],
    pdf: Path,
    mode: Literal["whole", "rows"],
    limits: tuple[int, int],
) -> None:
    document = documents[pdf.stem]
    chunks = chunks_of(document, settings(mode, limits))

    # Every value is on its row label's line in a table chunk.
    lines = [line for chunk in by_kind(chunks, "table") for line in data_lines(chunk)]
    for table in expected_tables(pdf):
        for fact in table["facts"]:
            label = table["rows"][fact["row_index"]]["label"]
            assert any(
                line.startswith(f"| {label} |") and f"| {fact['printed']} |" in line
                for line in lines
            ), (label, fact["printed"])

    # In row mode, every data row is in exactly one row chunk.
    if mode == "rows":
        rows = [line for chunk in by_kind(chunks, "row") for line in data_lines(chunk)]
        assert Counter(rows) == Counter(lines)
        assert all(len(data_lines(chunk)) == 1 for chunk in by_kind(chunks, "row"))

    # Every word of the body text, in order, once.
    blocks = [
        item.text
        for item in document.items
        if isinstance(item, TextBlock) and not item.furniture and item.text.strip()
    ]
    text = " ".join(chunk.text for chunk in by_kind(chunks, "text"))
    assert text.split() == " ".join(blocks).split()


@pytest.mark.parametrize("limits", LIMITS.values(), ids=list(LIMITS))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pdf", PDFS, ids=STEMS)
def test_every_table_chunk_has_its_caption_unit_and_heading(
    documents: dict[str, ParsedDocument],
    pdf: Path,
    mode: Literal["whole", "rows"],
    limits: tuple[int, int],
) -> None:
    chunks = [
        c
        for c in chunks_of(documents[pdf.stem], settings(mode, limits))
        if c.kind != "text"
    ]
    indexes = list(dict.fromkeys(chunk.table_index for chunk in chunks))
    wanted = expected_tables(pdf)
    assert len(indexes) == len(wanted)

    for index, want in zip(indexes, wanted, strict=True):
        for chunk in (c for c in chunks if c.table_index == index):
            caption, table = chunk.text.split("\n\n", 1)
            # The fixtures' captions state the unit: in CHF, TCHF, in CHF 1'000 ...
            assert caption == want["caption"]
            assert want["currency"] in caption
            heading = table.splitlines()[0]
            for column in want["columns"]:
                assert f"| {column['label']} |" in heading


@pytest.mark.parametrize("limits", LIMITS.values(), ids=list(LIMITS))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pdf", PDFS, ids=STEMS)
def test_no_chunk_is_over_its_limit(
    documents: dict[str, ParsedDocument],
    pdf: Path,
    mode: Literal["whole", "rows"],
    limits: tuple[int, int],
) -> None:
    text_tokens, max_tokens = limits
    chunks = chunks_of(documents[pdf.stem], settings(mode, limits))
    for chunk, tokens in zip(chunks, tokens_of([c.text for c in chunks]), strict=True):
        limit = text_tokens if chunk.kind == "text" else max_tokens
        assert tokens <= limit, (chunk.position, chunk.kind, tokens)


def test_the_small_limits_split_real_tables_and_text(
    documents: dict[str, ParsedDocument],
) -> None:
    """So the checks above also cover parts, not only whole tables and sections."""
    small = settings("whole", LIMITS["small"])
    default = settings("whole", LIMITS["default"])
    tables_split = texts_split = 0
    for document in documents.values():
        chunks = chunks_of(document, small)
        parts = Counter(chunk.table_index for chunk in by_kind(chunks, "table"))
        tables_split += sum(1 for n in parts.values() if n > 1)
        default_text = by_kind(chunks_of(document, default), "text")
        texts_split += len(by_kind(chunks, "text")) > len(default_text)
    assert tables_split > 0
    assert texts_split > 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pdf", PDFS, ids=STEMS)
def test_chunking_twice_gives_the_same_chunks(
    parser: Parser,
    documents: dict[str, ParsedDocument],
    pdf: Path,
    mode: Literal["whole", "rows"],
) -> None:
    content = pdf.read_bytes()
    # The first parse saved Docling's output, so this one loads it, as
    # reprocessing will.
    assert (
        parser.parsed_root / f"{hashlib.sha256(content).hexdigest()}.json.gz"
    ).is_file()
    again = parser.parse(content)

    chunking = settings(mode, LIMITS["default"])
    assert chunks_of(again, chunking) == chunks_of(documents[pdf.stem], chunking)
