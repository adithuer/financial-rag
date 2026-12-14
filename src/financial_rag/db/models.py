"""SQLAlchemy models: the single source of the database schema."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any, ClassVar

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Output size of BAAI/bge-m3 (compose.yaml). Another model needs a migration.
EMBEDDING_DIM = 1024

# The BM25 index over chunks.text (step 16). It is partial, so keyword search
# names it: to_bm25query(question, BM25_INDEX).
BM25_INDEX = "ix_chunks_text_bm25"


class Base(DeclarativeBase):
    # Predictable constraint names, so later migrations can refer to them.
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    # Postgres text instead of varchar for every str column.
    type_annotation_map: ClassVar[dict[Any, Any]] = {str: Text}


class Company(Base):
    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    # Unique: the metadata CSV names companies by their name.
    name: Mapped[str] = mapped_column(unique=True)
    # Only month and day are used; empty until known.
    fiscal_year_end: Mapped[date | None]


class CompanyAlias(Base):
    """Another name the company lookup finds a company by; its own name isn't repeated.

    Two companies may share an alias: the lookup then returns both as candidates.
    """

    __tablename__ = "company_aliases"

    company_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("companies.id", ondelete="CASCADE"), primary_key=True
    )
    alias: Mapped[str] = mapped_column(primary_key=True)


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    sha256: Mapped[str] = mapped_column(unique=True)
    # Relative to ARCHIVE_ROOT.
    file_path: Mapped[str]
    # Size and modification time when the file was last checked; the importer
    # hashes it again only when the path, size or modification time changes.
    file_size: Mapped[int] = mapped_column(BigInteger)
    file_mtime: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str]
    # Why processing failed after its last retry; set together with "failed".
    error: Mapped[str | None]
    # From the metadata CSV, saved in the import transaction (step 13); empty
    # for documents without a row in it.
    company_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("companies.id"), index=True
    )
    title: Mapped[str | None]
    report_year: Mapped[int | None]
    # From the metadata CSV; "annual" marks an annual report (step 23).
    doc_type: Mapped[str | None]
    report_date: Mapped[date | None]
    scope: Mapped[str | None]
    language: Mapped[str | None]
    parser_version: Mapped[str | None]


class DocTable(Base):
    __tablename__ = "doc_tables"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    table_type: Mapped[str]
    currency: Mapped[str]
    # Multiplier from the caption: 1 for "in CHF", 1000 for "in CHF 1'000".
    scale: Mapped[int]
    page_from: Mapped[int]
    page_to: Mapped[int]


class Concept(Base):
    __tablename__ = "concepts"

    # integer, not bigint: a fixed list, and it keeps facts.concept_id small.
    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    code: Mapped[str] = mapped_column(unique=True)
    label: Mapped[str]
    statement: Mapped[str]
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("concepts.id"), index=True)
    balance_side: Mapped[str]


class Fact(Base):
    __tablename__ = "facts"
    __table_args__ = (
        # Screens across clients; also serves as the index for concept_id.
        Index("ix_facts_concept_id_period_end", "concept_id", "period_end"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    table_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("doc_tables.id", ondelete="CASCADE"), index=True
    )
    # Empty for labels not yet mapped; they go to review.
    concept_id: Mapped[int | None] = mapped_column(ForeignKey("concepts.id"))
    row_label: Mapped[str]
    col_label: Mapped[str]
    period_end: Mapped[date]
    # Columns that are not periods, such as equity components.
    dimension: Mapped[str | None]
    # numeric without precision: exact, any size. Already scaled to whole units.
    value: Mapped[Decimal]
    row_index: Mapped[int]
    page: Mapped[int]


class ConceptMap(Base):
    __tablename__ = "concept_map"

    raw_label: Mapped[str] = mapped_column(primary_key=True)
    language: Mapped[str] = mapped_column(primary_key=True)
    concept_id: Mapped[int] = mapped_column(ForeignKey("concepts.id"), index=True)
    # Who set the mapping and when: "seed" for labels from concepts.yaml
    # (step 6), otherwise the reviewer.
    set_by: Mapped[str]
    set_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        # One order per document; also serves as the index for document_id.
        Index("ix_chunks_document_id_position", "document_id", "position", unique=True),
        # Search ranks searchable chunks by their vector (step 16).
        CheckConstraint(
            "embedding IS NOT NULL OR NOT searchable", name="searchable_has_embedding"
        ),
        # BM25 from pg_textsearch, with English stemming and stop words: the
        # benchmarks are English. Only searchable chunks, so the whole tables
        # stored next to their rows stay out of its word statistics.
        Index(
            BM25_INDEX,
            "text",
            postgresql_using="bm25",
            postgresql_with={"text_config": "english"},
            postgresql_where=text("searchable"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE")
    )
    # A copy of the document's, so both searches can filter by company before
    # they rank (step 16). The worker copies it under the document's lock, and
    # an import that changes the document's company changes it here too.
    company_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("companies.id"), index=True
    )
    # Place in the document's reading order, from 0.
    position: Mapped[int]
    # "text", "table" (a whole table or a part of one) or "row" (step 14).
    kind: Mapped[str]
    # First and last page.
    page: Mapped[int]
    page_to: Mapped[int]
    # Which table of the document, from 0; shared by all parts and rows of a
    # table. Empty for text.
    table_index: Mapped[int | None]
    # False only for the whole table stored next to its rows in row mode.
    searchable: Mapped[bool]
    # Empty by default; step 17 may test adding company, year or heading here.
    context: Mapped[str]
    text: Mapped[str]
    # Stored with the chunk. Only searchable chunks have one: the whole table
    # stored next to its rows in row mode is fetched by table_index, never ranked.
    # Searched exactly, without an index (step 16); HNSW only if exact search
    # turns out too slow.
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(EMBEDDING_DIM))


class CompanyMetric(Base):
    """A metric of a company's fiscal year, read from its annual report (step
    23). query_metrics reads it with fixed SQL.

    equity_noncontrolling is stored so that a company whose total equity
    doesn't equal shareholders' equity plus non-controlling interests can be
    shown with all three values; the LLM can't ask for it.
    """

    __tablename__ = "company_metrics"

    # Key in this order: query_metrics filters by metric and year.
    metric: Mapped[str] = mapped_column(primary_key=True)
    # The annual report's year, as the metadata CSV gives it.
    fiscal_year: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Indexed of its own: metrics load replaces a company's rows.
    company_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("companies.id", ondelete="CASCADE"),
        primary_key=True,
        index=True,
    )
    # numeric without precision: exact, any size, in whole units: the
    # report's scale, such as "in millions", is applied.
    value: Mapped[Decimal]
    # The currency as printed, such as USD or CHF.
    unit: Mapped[str]
    # reported: read from the report. calculated: shareholders' equity plus
    # non-controlling interests. parent: neither a total nor non-controlling
    # interests reported, so total equity equals shareholders' equity.
    method: Mapped[str]
    # The annual report; calculated and parent values come from its other rows.
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    # The page the value is printed on; empty for calculated and parent.
    page: Mapped[int | None]


class ReviewItem(Base):
    __tablename__ = "review_items"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    # Empty for items that cover several documents, such as an unknown label.
    document_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    check_name: Mapped[str]
    details: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str]


class RequestLog(Base):
    """One question the API answered, and how the answer was produced (step 24)."""

    __tablename__ = "request_log"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    question: Mapped[str]
    # The companies step 13's lookup found, [{id, name}]: the one or several
    # searched, or the candidates asked back; empty if it found none.
    companies: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    # The sources the LLM saw: [{chunk_id, document_id, page, page_to, score,
    # cited}], score as search ranked it.
    chunks: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    # retrieval.reranker when the question was answered.
    reranker: Mapped[bool]
    # Each tool call with its arguments as the LLM wrote them.
    tool_calls: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    # The answer as the user saw it.
    answer: Mapped[str]
    # RagAnswer.kind: answer (passed the guard), not_found, sources_only (the
    # guard rejected both attempts), ask_company or all_companies.
    answer_kind: Mapped[str]
    # What failed in each failed attempt.
    problems: Mapped[list[str]] = mapped_column(JSONB)
    # llm.model when the question was answered.
    model: Mapped[str]
    llm_calls: Mapped[int]
    # As the server counted them; empty if a reply didn't report them.
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    # From the request's arrival to the finished answer.
    duration_ms: Mapped[int]
    # Set later, when the user rates the answer.
    feedback: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
