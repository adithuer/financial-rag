"""open_page: one page of a document, in reading order, if code allows its company."""

from itertools import groupby

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from financial_rag.db.models import Chunk, Document
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.query.search import Hit, whole_table
from financial_rag.query.tools.reading import Reading, show

# The same for a document that doesn't exist, one of another company and a
# page the document lacks, so the answer doesn't tell which.
NO_PAGE = "No such page among the documents you may read."


class OpenPageArguments(BaseModel):
    # An argument the schema lacks, such as a company, is an error, not ignored.
    model_config = ConfigDict(extra="forbid")

    document: int = Field(ge=1, description="The document id a source shows.")
    page: int = Field(ge=1, description="The page number.")


def open_page_tool(reading: Reading) -> BaseTool:
    async def run(document: int, page: int) -> str:
        async with reading.lock:
            hits = await page_hits(reading, document, page)
            return show(await reading.read([hits])) or NO_PAGE

    return StructuredTool.from_function(
        coroutine=run,
        name="open_page",
        description=(
            "Read one page of a document, such as the page before or after a "
            "source. Returns its text and tables as sources."
        ),
        args_schema=OpenPageArguments,
    )


async def page_hits(reading: Reading, document_id: int, page: int) -> list[Hit]:
    """The chunks on the page as hits, in reading order; empty if the document
    isn't a processed one of the allowed companies.

    A table's parts on the page become one table, as fixed RAG's whole
    tables; rows are left out, as their table is stored too.
    """
    query = (
        select(
            Chunk.id,
            Chunk.company_id,
            Chunk.kind,
            Chunk.page,
            Chunk.page_to,
            Chunk.table_index,
            Chunk.text,
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(
            Chunk.document_id == document_id,
            Document.status == PROCESSED,
            Chunk.kind != "row",
            Chunk.page <= page,
            Chunk.page_to >= page,
        )
        .order_by(Chunk.position)
    )
    if reading.company_ids:
        query = query.where(Chunk.company_id.in_(reading.company_ids))
    chunks = await reading.session.execute(query)
    hits = []
    # A table's parts follow each other and share its table_index; each text
    # chunk is a group of its own, with a key below 0.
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
    return hits
