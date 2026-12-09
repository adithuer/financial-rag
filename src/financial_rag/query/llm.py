"""The language model, through the OpenAI-compatible chat API that Ollama and vLLM both serve."""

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
        # The servers run locally and check no key, but the client needs one.
        api_key=SecretStr("unused"),
        # A failed answer shows at once instead of after up to three timeouts.
        max_retries=0,
        # Chat completions, which both servers serve; never the Responses API.
        use_responses_api=False,
    )
