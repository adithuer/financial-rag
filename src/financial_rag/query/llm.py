"""The language model, through the OpenAI-compatible chat API that Ollama and vLLM both serve."""

from collections.abc import Iterable
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from financial_rag.config import LlmSettings


def chat_model(settings: LlmSettings) -> ChatOpenAI:
    """The chat model at settings.url."""
    return ChatOpenAI(
        base_url=settings.url,
        model=settings.model,
        temperature=settings.temperature,
        timeout=settings.timeout_seconds,
        max_tokens=settings.answer_tokens,
        # LangChain sends max_tokens as max_completion_tokens, which Ollama
        # 0.40 ignores; extra_body keeps the field Ollama and vLLM both read.
        extra_body={"max_tokens": settings.answer_tokens},
        # The servers run locally and check no key, but the client needs one.
        api_key=SecretStr("unused"),
        # A failed answer shows at once instead of after up to three timeouts.
        max_retries=0,
        # Chat completions, which both servers serve; never the Responses API.
        use_responses_api=False,
    )


@dataclass(frozen=True)
class Usage:
    """The LLM calls of one answer and their tokens, as the server counted them;
    tokens are None if a reply didn't report them."""

    calls: int
    input_tokens: int | None
    output_tokens: int | None


NO_CALLS = Usage(0, 0, 0)


def usage_of(messages: Iterable[BaseMessage]) -> Usage:
    """The usage of the LLM's replies among messages."""
    reports = [m.usage_metadata for m in messages if isinstance(m, AIMessage)]
    if any(report is None for report in reports):
        return Usage(len(reports), None, None)
    known = [report for report in reports if report is not None]
    return Usage(
        len(known),
        sum(report["input_tokens"] for report in known),
        sum(report["output_tokens"] for report in known),
    )


def total_usage(usages: Iterable[Usage]) -> Usage:
    """The usages added up; tokens are None if any of them lacks them."""
    usages = list(usages)
    inputs = [usage.input_tokens for usage in usages]
    outputs = [usage.output_tokens for usage in usages]
    return Usage(
        sum(usage.calls for usage in usages),
        None if None in inputs else sum(i for i in inputs if i is not None),
        None if None in outputs else sum(o for o in outputs if o is not None),
    )
