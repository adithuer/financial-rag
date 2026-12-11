"""Step 22's report and its rule for the default, on made-up runs."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from financial_rag.config import Settings
from financial_rag.evaluation.agent_report import agent_decision, agent_report, cost
from financial_rag.evaluation.answers import AnswerKind, AnswerResult, AnswerRunInfo
from financial_rag.evaluation.answers_report import INSTRUCT_MODEL, LoadedAnswerRun

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"
IDS = [f"q{n}" for n in range(20)]

Runs = dict[str, dict[str, dict[str, LoadedAnswerRun]]]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(name, "test")
    return Settings()


def result(
    id_: str,
    strict: bool,
    seconds: float = 1.0,
    kind: AnswerKind = "answer",
    tokens: tuple[int, int, int] | None = (1, 5000, 150),
    tool_calls: tuple[str, ...] | None = None,
    text: bool = False,
) -> AnswerResult:
    calls, given, written = tokens or (None, None, None)
    return AnswerResult(
        id=id_,
        company=f"C{int(id_[1:]) % 4}",
        expected="5829.0",
        kind=kind,
        text="Revenue was 5,829.",
        unit="USD millions",
        formula=None,
        value=None,
        number="5,829",
        sources=(),
        cut=None,
        problems=(),
        seconds=seconds,
        scored="text" if text else ("number" if kind == "answer" else "no answer"),
        strict=strict,
        number_match=strict,
        llm_calls=calls,
        input_tokens=given,
        output_tokens=written,
        tool_calls=tool_calls,
    )


def run(
    settings: Settings, name: str, results: list[AnswerResult], dataset: str = "finqa"
) -> LoadedAnswerRun:
    info = AnswerRunInfo(
        run=name,
        way="agent" if name == "agent" else "search",
        compared_with="fixed-rag" if name == "agent" else None,
        dataset=dataset,
        split="dev",
        database=f"eval_{dataset}",
        llm=settings.llm,
        retrieval=settings.retrieval,
        chunking=settings.chunking,
        questions=len(results),
        left_out=[],
        started=datetime(2026, 12, 10, 10, tzinfo=UTC),
        finished=datetime(2026, 12, 10, 11, tzinfo=UTC),
        host="spark",
        commit="def",
        uncommitted_changes=False,
        model={"id": INSTRUCT_MODEL},
        tei=None,
        reranker=None,
    )
    return LoadedAnswerRun(info, results)


def both(settings: Settings, agent_right: bool, agent_seconds: float) -> Runs:
    """Fixed RAG wrong on every question of both datasets; the agent right or
    wrong on all of them."""
    return {
        dataset: {
            INSTRUCT_MODEL: {
                "fixed-rag": run(
                    settings, "fixed-rag", [result(i, False) for i in IDS], dataset
                ),
                "agent": run(
                    settings,
                    "agent",
                    [result(i, agent_right, agent_seconds) for i in IDS],
                    dataset,
                ),
            }
        }
        for dataset in ("finqa", "tatdqa")
    }


def test_the_agent_becomes_the_default_with_a_clear_gain_at_twice_the_time(
    settings: Settings,
) -> None:
    assert agent_decision(both(settings, True, 2.0)) == "agent"


def test_fixed_rag_stays_without_a_clear_gain(settings: Settings) -> None:
    assert agent_decision(both(settings, False, 1.0)) == (
        "fixed RAG stays: no clear gain on finqa, tatdqa"
    )


def test_fixed_rag_stays_when_the_agent_is_too_slow(settings: Settings) -> None:
    assert agent_decision(both(settings, True, 2.5)) == (
        "fixed RAG stays: p95 over 2 times fixed RAG's on finqa, tatdqa"
    )


def test_a_gain_on_one_dataset_only_isnt_enough(settings: Settings) -> None:
    runs = both(settings, True, 1.0)
    runs["tatdqa"][INSTRUCT_MODEL]["agent"] = run(
        settings, "agent", [result(i, False) for i in IDS], "tatdqa"
    )

    assert agent_decision(runs) == "fixed RAG stays: no clear gain on tatdqa"


def test_the_decision_is_incomplete_without_both_runs_on_both_datasets(
    settings: Settings,
) -> None:
    runs = both(settings, True, 1.0)
    del runs["tatdqa"][INSTRUCT_MODEL]["agent"]

    assert agent_decision(runs) == ("incomplete: no fixed-rag and agent run on tatdqa")


def test_cost_leaves_out_answers_without_counts() -> None:
    spent = cost(
        [
            result("q1", True, tokens=(3, 12000, 300), tool_calls=("search",) * 2),
            result("q2", True, tokens=(5, 20000, 500), tool_calls=("search",) * 4),
            result("q3", False, kind="error", tokens=None, tool_calls=None),
        ]
    )

    assert (spent.llm_calls, spent.input_tokens, spent.output_tokens) == (
        4,
        16000,
        400,
    )
    assert spent.tool_calls == 3


def test_cost_without_any_counts_is_none() -> None:
    spent = cost([result("q1", True, tokens=None)])

    assert (spent.llm_calls, spent.input_tokens, spent.tool_calls) == (None,) * 3


def test_the_report_compares_both_runs_on_every_dataset(settings: Settings) -> None:
    runs = both(settings, True, 2.0)
    fixed = [result(i, False) for i in IDS[:2]]
    agent = [
        result("q0", True, tokens=(4, 16000, 400), tool_calls=("search", "calculate")),
        result("q1", False, text=True, tool_calls=("search",)),
    ]
    runs["financebench"] = {
        INSTRUCT_MODEL: {
            "fixed-rag": run(settings, "fixed-rag", fixed, "financebench"),
            "agent": run(settings, "agent", agent, "financebench"),
            # Other runs in the same folder are ignored.
            "search": run(settings, "search", fixed, "financebench"),
        }
    }

    report = agent_report("dev", runs)

    assert report.startswith("# Fixed RAG against the agent: dev")
    assert "Decision: agent." in report
    assert f"## FinQA dev: {INSTRUCT_MODEL}" in report
    assert f"## TAT-DQA dev: {INSTRUCT_MODEL}" in report
    assert f"## FinanceBench dev: {INSTRUCT_MODEL}" in report
    assert "| fixed-rag | 20 | 0.0% (" in report
    assert "| 1.0 | 5,000 | 150 | – | 1.0 s | 1.0 s |" in report
    assert "Agent minus fixed RAG on 20 questions: strict +100.0 (" in report
    # FinanceBench: the text answer waits for the judge; the numeric one counts.
    assert "text answers wait for the judge: fixed-rag 0, agent 1." in report
    assert "| agent | 1 | 100.0% (" in report
    assert "| 4.0 | 16,000 | 400 | 2.0 |" in report
    assert "| search |" not in report
