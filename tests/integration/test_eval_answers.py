"""Answer runs on hand-made chunks in a real Postgres, with FakeTei and a fake LLM."""

from typing import Any

import httpx
import openai
import pytest
from fake_llm import FakeModel, FakeToolModel, call, reply
from helpers import FAR, NEAR, FakeTei, add_company, in_transaction, new_document
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, Document
from financial_rag.evaluation.answers import (
    AGENT_RUNS,
    ANSWER_RUNS,
    FINANCEBENCH_RUNS,
    AnswerResult,
    AnswerRun,
    evaluate_answers,
)
from financial_rag.evaluation.benchmarks import Question
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.query.prompts import LlmAnswer

pytestmark = pytest.mark.integration

QUESTION = "What was Acme's revenue in 2019?"
PDF_TEXT = "Acme revenue was 5,829 in 2019."
OTHER_TEXT = "Acme revenue was 5,735 in 2018."
DATASET_TEXT = "Revenue 2019: 5,829. Revenue 2018: 5,735."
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
RUNS = {run.name: run for run in (*ANSWER_RUNS, *AGENT_RUNS)}


@pytest.fixture
def reports(migrated: Settings) -> tuple[Settings, str]:
    """Acme's 2019 report, the question's PDF, and its 2018 report; the 2019
    report's SHA-256."""

    async def add(session: AsyncSession) -> str:
        acme = await add_company(session, "Acme Corp")
        for text, vector in ((PDF_TEXT, NEAR), (OTHER_TEXT, FAR)):
            document = await new_document(session, acme, PROCESSED)
            session.add(
                Chunk(
                    document_id=document,
                    company_id=acme,
                    position=0,
                    kind="text",
                    page=1,
                    page_to=1,
                    table_index=None,
                    searchable=True,
                    context="",
                    text=text,
                    embedding=vector,
                )
            )
        await session.flush()
        sha256 = await session.scalar(
            select(Document.sha256)
            .join(Chunk, Chunk.document_id == Document.id)
            .where(Chunk.text == PDF_TEXT)
        )
        assert sha256 is not None
        return sha256

    sha256 = in_transaction(migrated, add)
    return migrated.model_copy(update={"retrieval": RETRIEVAL}), sha256


def file_path(settings: Settings, text: str) -> str:
    """The path of the report whose chunk has this text."""

    async def work(session: AsyncSession) -> str:
        path = await session.scalar(
            select(Document.file_path)
            .join(Chunk, Chunk.document_id == Document.id)
            .where(Chunk.text == text)
        )
        assert path is not None
        return path

    return in_transaction(settings, work)


def question(sha256: str, id_: str = "finqa_dev_1") -> Question:
    return Question(
        id=id_,
        dataset="finqa",
        split="dev",
        question=QUESTION,
        answer="5829.0",
        pdf="x.pdf",
        pdf_sha256=sha256,
        company="Acme",
        evidence=(),
    )


def answer(
    settings: Settings,
    run: AnswerRun,
    questions: list[Question],
    model: FakeModel | FakeToolModel,
) -> list[AnswerResult]:
    retrieval = settings.retrieval.model_copy(update=dict(run.changes))
    run_settings = settings.model_copy(update={"retrieval": retrieval})
    results: list[AnswerResult] = []

    async def work(session: AsyncSession) -> None:
        async with FakeTei().client() as tei:
            await evaluate_answers(
                session,
                tei,
                tei,
                model,
                run_settings,
                run,
                questions,
                {q.id: DATASET_TEXT for q in questions},
                results.append,
            )

    in_transaction(settings, work)
    return results


@pytest.mark.parametrize(
    ("run", "prompt_has", "given"),
    [
        ("dataset-text", DATASET_TEXT, 1),
        ("parsed-text", PDF_TEXT, 1),
        ("search", PDF_TEXT, 2),
        ("search-reranker", PDF_TEXT, 2),
    ],
)
def test_each_way_with_the_pdf_answers_and_is_scored(
    reports: tuple[Settings, str], run: str, prompt_has: str, given: int
) -> None:
    settings, sha256 = reports
    model = FakeModel(replies=[reply("Revenue was 5,829.", [1], number="5,829")])

    [result] = answer(settings, RUNS[run], [question(sha256)], model)

    assert prompt_has in model.received[0][-1].text
    assert (result.kind, result.number, len(result.sources)) == (
        "answer",
        "5,829",
        given,
    )
    assert (result.scored, result.strict, result.number_match) == (
        "number",
        True,
        True,
    )
    assert result.cut is (False if run == "parsed-text" else None)
    cited, *others = result.sources
    assert (cited.id, cited.cited, cited.text) == (1, True, prompt_has)
    assert cited.file == file_path(settings, PDF_TEXT)
    # The dataset's text isn't one of our chunks.
    assert (cited.chunk_id is None) is (run == "dataset-text")
    assert [(other.cited, other.text) for other in others] == [(False, None)] * (
        given - 1
    )
    assert result.seconds > 0


def test_fixed_rag_records_its_llm_call_and_tokens(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    model = FakeModel(replies=[reply("Revenue was 5,829.", [1], number="5,829")])

    [result] = answer(settings, RUNS["fixed-rag"], [question(sha256)], model)

    assert result.strict
    assert (result.llm_calls, result.input_tokens, result.output_tokens) == (
        1,
        100,
        10,
    )
    assert result.tool_calls is None


def test_the_agent_answers_inside_the_questions_company_and_is_scored(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    final = LlmAnswer(
        found=True,
        answer="Revenue was 5,829.",
        number="5,829",
        sources=[1, 2],
        unit="USD millions",
        formula=None,
    )
    model = FakeToolModel(
        replies=[
            call("search", "s1", query="revenue 2019"),
            call("LlmAnswer", "a1", **final.model_dump()),
        ]
    )

    [result] = answer(settings, RUNS["agent"], [question(sha256)], model)

    assert (result.kind, result.scored, result.strict) == ("answer", "number", True)
    assert result.tool_calls == ("search",)
    assert (result.llm_calls, result.input_tokens, result.output_tokens) == (
        2,
        200,
        20,
    )
    # Both of Acme's reports were read and cited.
    assert {source.text for source in result.sources} == {PDF_TEXT, OTHER_TEXT}
    assert all(source.cited for source in result.sources)


def test_closed_book_sends_no_sources(reports: tuple[Settings, str]) -> None:
    settings, sha256 = reports
    model = FakeModel(replies=[reply("Revenue was 6,000.", [], number="6,000")])

    [result] = answer(settings, RUNS["closed-book"], [question(sha256)], model)

    assert PDF_TEXT not in model.received[0][-1].text
    assert (result.kind, result.sources, result.strict) == ("answer", (), False)


def test_an_answer_with_the_pdf_hidden_cites_the_other_report(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    model = FakeModel(replies=[reply("Revenue was 5,735.", [1], number="5,735")])

    [result] = answer(settings, RUNS["hidden-pdf"], [question(sha256)], model)

    [source] = result.sources
    assert (source.file, source.text) == (file_path(settings, OTHER_TEXT), OTHER_TEXT)


def test_the_hidden_pdf_leaves_only_the_other_report(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    model = FakeModel(replies=[reply("", [], found=False)])

    [result] = answer(settings, RUNS["hidden-pdf"], [question(sha256)], model)

    prompt = model.received[0][-1].text
    assert OTHER_TEXT in prompt
    assert PDF_TEXT not in prompt
    assert (result.kind, len(result.sources), result.scored) == (
        "not_found",
        1,
        "no answer",
    )
    # Given, but not cited.
    assert not result.sources[0].cited


def test_a_reply_that_isnt_json_is_an_error_and_the_run_goes_on(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    questions = [question(sha256, "finqa_dev_1"), question(sha256, "finqa_dev_2")]
    model = FakeModel(
        replies=['{"found": true, "answer": "Rev', reply("5,829", [1], number="5,829")]
    )

    first, second = answer(settings, RUNS["dataset-text"], questions, model)

    assert (first.kind, first.scored, first.strict) == ("error", "no answer", False)
    assert first.problems[0].startswith("ValidationError")
    assert (second.kind, second.strict) == ("answer", True)


class RejectingModel(FakeModel):
    """Rejects every request as the server would, with this message."""

    message: str

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        response = httpx.Response(400, request=httpx.Request("POST", "http://llm"))
        raise openai.BadRequestError(self.message, response=response, body=None)


def test_a_prompt_too_long_for_the_server_is_an_error(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    model = RejectingModel(
        replies=[], message="the input length exceeds the available context size"
    )

    [result] = answer(settings, RUNS["dataset-text"], [question(sha256)], model)

    assert result.kind == "error"
    assert "context size" in result.problems[0]


class CuttingModel(FakeModel):
    """Stops every reply at its token limit, as the server would."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        completion = ChatCompletion(
            id="1",
            object="chat.completion",
            created=0,
            model="qwen3:4b",
            choices=[
                Choice(
                    index=0,
                    finish_reason="length",
                    message=ChatCompletionMessage(role="assistant", content='{"fo'),
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=5, completion_tokens=512, total_tokens=517
            ),
        )
        raise openai.LengthFinishReasonError(completion=completion)


def test_a_reply_cut_at_its_token_limit_is_an_error(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    model = CuttingModel(replies=[])

    [result] = answer(settings, RUNS["dataset-text"], [question(sha256)], model)

    assert result.kind == "error"
    assert result.problems[0].startswith("LengthFinishReasonError")


def test_another_rejection_stops_the_run(reports: tuple[Settings, str]) -> None:
    settings, sha256 = reports
    model = RejectingModel(replies=[], message="invalid response_format")

    with pytest.raises(openai.BadRequestError):
        answer(settings, RUNS["dataset-text"], [question(sha256)], model)


def test_a_question_without_an_expected_number_stops_before_the_first(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    yes_no = question(sha256).model_copy(update={"answer": "1"})

    with pytest.raises(ValueError, match="No expected number: finqa_dev_1"):
        answer(settings, RUNS["closed-book"], [yes_no], FakeModel(replies=[]))


def test_a_financebench_text_answer_is_left_to_the_judge(
    reports: tuple[Settings, str],
) -> None:
    settings, sha256 = reports
    text_question = question(sha256, "financebench_id_1").model_copy(
        update={"dataset": "financebench", "answer": "Revenue grew in 2019."}
    )
    model = FakeModel(replies=[reply("Revenue grew to 5,829.", [1], number="5,829")])
    run = {each.name: each for each in FINANCEBENCH_RUNS}["search"]

    [result] = answer(settings, run, [text_question], model)

    assert (result.kind, result.scored, result.strict, result.number_match) == (
        "answer",
        "text",
        False,
        False,
    )
    assert result.sources[0].text == PDF_TEXT
