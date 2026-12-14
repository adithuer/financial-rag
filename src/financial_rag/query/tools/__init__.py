"""The agent's tools: search, open_page and calculate, built for one question,
and for a question about all companies query_metrics and check_each_company.

Code, not the LLM, sets which companies the tools reach: no argument names a
company.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from financial_rag.config import Settings
from financial_rag.query.tools.calculate import calculate_tool
from financial_rag.query.tools.check_companies import check_companies_tool
from financial_rag.query.tools.metrics import query_metrics_tool
from financial_rag.query.tools.open_page import open_page_tool
from financial_rag.query.tools.reading import Reading
from financial_rag.query.tools.search import search_tool

# The tools whose result is the answer to a question about all companies.
ALL_COMPANIES_TOOLS = ("query_metrics", "check_each_company")


def make_tools(
    reading: Reading,
    all_companies: tuple[BaseChatModel, Settings] | None = None,
) -> list[BaseTool]:
    """The agent's three tools, bound to reading; with all_companies, the
    model and settings check_each_company reads with, also the two tools
    about all companies."""
    tools = [search_tool(reading), open_page_tool(reading), calculate_tool(reading)]
    if all_companies is not None:
        model, settings = all_companies
        tools += [
            query_metrics_tool(reading),
            check_companies_tool(reading, model, settings),
        ]
    return tools
