"""search: step 16's search, inside the companies code allows."""

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from financial_rag.query.search import search
from financial_rag.query.tools.reading import Reading, show

NOTHING_FOUND = "Nothing found."


class SearchArguments(BaseModel):
    # An argument the schema lacks, such as a company, is an error, not ignored.
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=500,
        description="What to look for, in words, such as a line of a report.",
    )


def search_tool(reading: Reading) -> BaseTool:
    async def run(query: str) -> str:
        async with reading.lock:
            ranked = await search(
                reading.session,
                reading.tei,
                reading.reranker,
                reading.settings,
                query,
                reading.company_ids,
            )
            return show(await reading.read(ranked)) or NOTHING_FOUND

    return StructuredTool.from_function(
        coroutine=run,
        name="search",
        description=(
            "Search the reports for passages and tables. Returns sources with "
            "their ids, documents and pages."
        ),
        args_schema=SearchArguments,
    )
