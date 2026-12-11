"""The agent's tools: search, open_page and calculate, built for one question.

Code, not the LLM, sets which companies the tools reach: no argument names a
company.
"""

from langchain_core.tools import BaseTool

from financial_rag.query.tools.calculate import calculate_tool
from financial_rag.query.tools.open_page import open_page_tool
from financial_rag.query.tools.reading import Reading
from financial_rag.query.tools.search import search_tool


def make_tools(reading: Reading) -> list[BaseTool]:
    """The agent's three tools, bound to reading."""
    return [search_tool(reading), open_page_tool(reading), calculate_tool(reading)]
