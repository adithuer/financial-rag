"""Fixed RAG against a real Postgres, with FakeTei and a fake LLM."""

import asyncio
import math

import pytest
from fake_llm import FakeModel, reply
from helpers import FakeTei, add_company, add_document, in_transaction
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, CompanyAlias, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.prompts import Source, messages, source_block
from financial_rag.query.rag import (
    ANSWER_TOKENS,
    TOKEN_FACTOR,
    RagAnswer,
    answer_question,
)

pytestmark = pytest.mark.integration

QUESTION = "What was the revenue of Acme Corp in 2019?"
ACME = ["Acme revenue was 5,829 in 2019.", "Acme revenue was 5,735 in 2018."]
RETRIEVAL = RetrievalSettings(
    candidates=50,
    rrf_k=60,
    results=10,
    searches=["keyword", "vector"],
    keyword_ranking="bm25",
    names_removed_from=["keyword"],
    whole_tables=True,
    table_tokens=3072,
    reranker=False,
    rerank_candidates=20,
)


@pytest.fixture
def reports(migrated: Settings) -> Settings:
    """Acme Corp's 2019 report, Globex's report, and two companies that a
    misspelt STMicroelectronics matches equally."""

    async def add(session: AsyncSession) -> None:
        acme = await add_company(session, "Acme Corp")
        [chunk_id, _] = await add_document(session, acme, ACME)
        chunk = await session.get(Chunk, chunk_id)
        assert chunk is not None
        document = await session.get(Document, chunk.document_id)
        assert document is not None
        document.report_year = 2019
        globex = await add_company(session, "Globex")
        await add_document(session, globex, ["Globex revenue was 9,999 in 2019."])
        st = await add_company(session, "STMicroelectronics N.V.")
        await add_document(session, st, ["ST revenue was 1,234."])
        holding = await add_company(session, "ST Holding")
        session.add(CompanyAlias(company_id=holding, alias="STMicroelectronics"))
        await add_document(session, holding, ["ST Holding revenue was 567."])

    in_transaction(migrated, add)
    return migrated.model_copy(update={"retrieval": RETRIEVAL})


def ask(settings: Settings, model: FakeModel, question: str) -> RagAnswer:
    async def main() -> RagAnswer:
        engine = create_engine(settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await answer_question(
                    session, tei, tei, model, settings, question
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main())


def test_the_answer_comes_from_the_named_companys_documents(
    reports: Settings,
) -> None:
    model = FakeModel(replies=[reply("Revenue was 5,829 in 2019.", [1])])

    answer = ask(reports, model, QUESTION)

    assert answer.kind == "answer"
    assert answer.text == "Revenue was 5,829 in 2019."
    [source] = answer.sources
    assert (source.company, source.report_year) == ("Acme Corp", 2019)
    prompt = model.received[0][-1].text
    assert all(text in prompt for text in ACME)
    assert "Globex" not in prompt
    assert "ST revenue" not in prompt


def test_several_matching_companies_are_asked_back_without_the_llm(
    reports: Settings,
) -> None:
    model = FakeModel(replies=[])

    answer = ask(reports, model, "What was the gross margin for STMicrroelectronics?")

    assert answer.kind == "ask_company"
    assert sorted(answer.candidates) == ["ST Holding", "STMicroelectronics N.V."]
    assert model.received == []


def test_only_the_sources_that_fit_the_context_are_sent(reports: Settings) -> None:
    # FakeTei counts one token per word. Room for the fixed part and the
    # best source, one token short of the second.
    fixed = len("\n\n".join(m.text for m in messages([], QUESTION)).split())
    blocks = [
        len(source_block(Source(1, "Acme Corp", 2019, 1, 1, "text", t)).split())
        for t in ACME
    ]
    room = fixed + sum(blocks) - 1
    context = ANSWER_TOKENS + math.ceil(room * TOKEN_FACTOR)
    llm = reports.llm.model_copy(update={"context_tokens": context})
    settings = reports.model_copy(update={"llm": llm})
    model = FakeModel(replies=[reply("Revenue was 5,829.", [1])])

    answer = ask(settings, model, QUESTION)

    assert answer.kind == "answer"
    prompt = model.received[0][-1].text
    assert sum(text in prompt for text in ACME) == 1
