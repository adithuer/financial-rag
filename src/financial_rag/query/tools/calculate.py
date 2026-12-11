"""calculate: step 19's calculator, on numbers the agent has read."""

from decimal import ROUND_HALF_UP, Decimal

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, Field

from financial_rag.numbers import numbers_in
from financial_rag.query.calculator import CONSTANTS, FormulaError, calculate
from financial_rag.query.tools.reading import Reading

# Decimals of a result as the tool shows it; a later formula may use it so.
SHOWN = Decimal("0.0001")


class CalculateArguments(BaseModel):
    # An argument the schema lacks, such as a company, is an error, not ignored.
    model_config = ConfigDict(extra="forbid")

    formula: str = Field(
        min_length=1,
        max_length=500,
        description="A formula such as (5829 - 5735) / 5735 * 100.",
    )


def calculate_tool(reading: Reading) -> BaseTool:
    async def run(formula: str) -> str:
        try:
            value = calculate(formula, reading.printed())
        except FormulaError as error:
            # handle_tool_error passes the message back to the LLM.
            raise ToolException(str(error)) from error
        shown = f"{value.quantize(SHOWN, ROUND_HALF_UP).normalize():f}"
        reading.calculated.append(value)
        reading.shown |= numbers_in(shown)
        return shown

    constants = ", ".join(str(n) for n in sorted(CONSTANTS))
    return StructuredTool.from_function(
        coroutine=run,
        name="calculate",
        description=(
            "Calculate a formula of numbers printed in the sources you have "
            "read, the question or an earlier result, with + - * / and "
            f"brackets, and only these constants: {constants}."
        ),
        args_schema=CalculateArguments,
        handle_tool_error=True,
    )
