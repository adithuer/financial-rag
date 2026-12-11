"""Step 20's report: summaries, comparisons, where errors come from, the rule
for thinking, and the Markdown, on made-up runs whose results are known."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from financial_rag.config import Settings
from financial_rag.evaluation import answers_report as report_module
from financial_rag.evaluation.answers import (
    AnswerKind,
    AnswerResult,
    AnswerRunInfo,
    GivenSource,
    Scored,
    append_result,
    model_folder,
    write_info,
)
from financial_rag.evaluation.answers_report import (
    INSTRUCT_MODEL,
    THINKING_MODEL,
    ExpectedCheck,
    LoadedAnswerRun,
    answers_report,
    compare,
    error_sources,
    load_expected_checks,
    read_answer_runs,
    summarize,
    thinking_decision,
)

REPOSITORY = Path(__file__).resolve().parents[2]
REPO_CONFIG = REPOSITORY / "conf" / "config.yaml"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(name, "test")
    return Settings()


def make_info(
    settings: Settings,
    run: str,
    model: str = INSTRUCT_MODEL,
    questions: int = 4,
    finished: bool = True,
) -> AnswerRunInfo:
    way = {"search-reranker": "search", "fixed-rag": "search"}.get(run, run)
    return AnswerRunInfo(
        run=run,
        way=way,  # type: ignore[arg-type]
        compared_with=None,
        dataset="finqa",
        split="dev",
        database="eval_finqa",
        llm=settings.llm.model_copy(update={"model": model}),
        retrieval=settings.retrieval,
        chunking=settings.chunking,
        questions=questions,
        left_out=["finqa_dev_9"],
        started=datetime(2026, 12, 7, 10, tzinfo=UTC),
        finished=datetime(2026, 12, 7, 11, tzinfo=UTC) if finished else None,
        host="spark",
        commit="abc",
        uncommitted_changes=False,
        model={"id": model},
        tei=None,
        reranker=None,
    )


def result(
    id_: str,
    strict: bool,
    number_match: bool | None = None,
    kind: AnswerKind = "answer",
    company: str = "Acme",
    seconds: float = 1.0,
    cut: bool | None = None,
    scored: Scored = "number",
) -> AnswerResult:
    return AnswerResult(
        id=id_,
        company=company,
        expected="5829.0",
        kind=kind,
        text="Revenue was 5,829.",
        unit="USD millions",
        formula=None,
        value=None,
        number="5,829",
        sources=(
            GivenSource(
                id=1, chunk_id=7, file="acme.pdf", cited=True, text="Revenue 5,829"
            ),
            GivenSource(id=2, chunk_id=8, file="acme.pdf", cited=False, text=None),
        ),
        cut=cut,
        problems=(),
        seconds=seconds,
        scored=scored if kind == "answer" else "no answer",
        strict=strict,
        number_match=strict if number_match is None else number_match,
    )


def loaded(
    settings: Settings,
    run: str,
    rights: dict[str, bool],
    model: str = INSTRUCT_MODEL,
    seconds: float = 1.0,
) -> LoadedAnswerRun:
    return LoadedAnswerRun(
        make_info(settings, run, model, questions=len(rights)),
        [
            result(id_, right, company=f"C{n % 2}", seconds=seconds)
            for n, (id_, right) in enumerate(rights.items())
        ],
    )


def test_summarize_counts_each_kind_and_shares_both_scores(settings: Settings) -> None:
    run = LoadedAnswerRun(
        make_info(settings, "parsed-text", questions=6),
        [
            result("q1", True, cut=True),
            result("q2", False, number_match=True, cut=False),
            result("q3", False, kind="not_found", cut=False),
            result("q4", False, kind="sources_only", cut=True),
            result("q5", False, kind="error", cut=False),
        ],
    )

    summary = summarize(run)

    assert summary.questions == 5
    assert summary.asked == 6
    assert summary.strict.mean == pytest.approx(0.2)
    assert summary.number_match.mean == pytest.approx(0.4)
    assert summary.not_found.mean == pytest.approx(0.2)
    assert summary.sources_only == 1
    assert summary.errors == 1
    assert summary.cut == 2


def test_summarize_counts_no_number_and_answers_right_with_the_pdf_hidden(
    settings: Settings,
) -> None:
    run = LoadedAnswerRun(
        make_info(settings, "hidden-pdf"),
        [
            result("q1", False, kind="not_found"),
            result("q2", True),
            result("q3", False, scored="no number"),
            result("q4", False, kind="not_found"),
        ],
    )

    summary = summarize(run)

    assert summary.not_found.mean == pytest.approx(0.5)
    assert summary.answered == 2
    assert summary.answered_right == 1
    assert summary.no_number == 1
    # Cut PDFs are only counted for parsed-text.
    assert summary.cut is None


def test_compare_pairs_the_questions_both_runs_answered(settings: Settings) -> None:
    run = loaded(settings, "search", {"q1": True, "q2": True, "q3": False, "q4": True})
    other = loaded(settings, "parsed-text", {"q1": True, "q2": False, "q3": True})

    comparison = compare(run, other)

    assert comparison is not None
    assert comparison.questions == 3
    assert comparison.better == 1
    assert comparison.worse == 1
    # (0 + 1 - 1) / 3 over the paired questions; q4 isn't paired.
    assert comparison.strict.mean == pytest.approx(0.0)


def test_compare_without_common_questions_is_none(settings: Settings) -> None:
    run = loaded(settings, "search", {"q1": True})
    other = loaded(settings, "parsed-text", {"q2": True})

    assert compare(run, other) is None


def test_error_sources_assigns_each_wrong_answer_to_one_cause(
    settings: Settings,
) -> None:
    dataset_text = loaded(
        settings,
        "dataset-text",
        {"llm": False, "parser": True, "search": True, "fine": True, "helped": False},
    )
    parsed_text = loaded(
        settings,
        "parsed-text",
        {"llm": False, "parser": False, "search": True, "fine": True, "helped": False},
    )
    searched = loaded(
        settings,
        "search",
        {
            "llm": False,
            "parser": False,
            "search": False,
            "fine": True,
            "helped": True,
            "untraced": False,
        },
    )

    found = error_sources(searched, dataset_text, parsed_text)

    assert found.wrong == 4
    assert (found.llm, found.parser, found.search) == (1, 1, 1)
    assert found.untraced == 1
    assert found.other == 1


def test_error_sources_without_the_texts_leaves_every_error_untraced(
    settings: Settings,
) -> None:
    searched = loaded(settings, "search", {"q1": False, "q2": True})

    found = error_sources(searched, None, None)

    assert (found.wrong, found.untraced, found.llm) == (1, 1, 0)


def thinking_runs(
    settings: Settings, thinking_right: bool, thinking_seconds: float
) -> dict[str, dict[str, dict[str, LoadedAnswerRun]]]:
    """Both models' search runs on both datasets: the instruct model is wrong
    on every question."""
    ids = [f"q{n}" for n in range(20)]
    return {
        dataset: {
            INSTRUCT_MODEL: {
                "search": loaded(settings, "search", dict.fromkeys(ids, False))
            },
            THINKING_MODEL: {
                "search": loaded(
                    settings,
                    "search",
                    dict.fromkeys(ids, thinking_right),
                    THINKING_MODEL,
                    seconds=thinking_seconds,
                )
            },
        }
        for dataset in ("finqa", "tatdqa")
    }


def test_thinking_is_added_with_a_clear_gain_at_twice_the_time_at_most(
    settings: Settings,
) -> None:
    runs = thinking_runs(settings, thinking_right=True, thinking_seconds=2.0)

    assert thinking_decision(runs) == "added"


def test_thinking_is_not_added_without_a_clear_gain(settings: Settings) -> None:
    runs = thinking_runs(settings, thinking_right=False, thinking_seconds=1.0)

    assert thinking_decision(runs) == "not added: no clear gain on finqa, tatdqa"


def test_thinking_is_not_added_when_too_slow(settings: Settings) -> None:
    runs = thinking_runs(settings, thinking_right=True, thinking_seconds=2.5)

    assert thinking_decision(runs).startswith("not added: p95 over 2 times")


def test_thinking_is_incomplete_without_both_datasets(settings: Settings) -> None:
    runs = thinking_runs(settings, thinking_right=True, thinking_seconds=1.0)
    del runs["tatdqa"]

    assert thinking_decision(runs) == (
        "incomplete: no search run of both models on tatdqa"
    )


def test_read_answer_runs_finds_every_model_and_skips_a_cut_off_last_line(
    settings: Settings, tmp_path: Path
) -> None:
    for model in (INSTRUCT_MODEL, THINKING_MODEL):
        folder = tmp_path / model_folder(model)
        folder.mkdir()
        write_info(folder, "search", make_info(settings, "search", model))
        append_result(folder, "search", result("q1", True))
    cut_file = tmp_path / model_folder(THINKING_MODEL) / "search.jsonl"
    with cut_file.open("a", encoding="utf-8") as file:
        file.write('{"id": "q2", "comp')
    # A run that has answered nothing yet is left out.
    write_info(
        tmp_path / model_folder(INSTRUCT_MODEL),
        "closed-book",
        make_info(settings, "closed-book"),
    )

    runs = read_answer_runs(tmp_path)

    assert set(runs) == {INSTRUCT_MODEL, THINKING_MODEL}
    assert set(runs[INSTRUCT_MODEL]) == {"search"}
    assert [r.id for r in runs[THINKING_MODEL]["search"].results] == ["q1"]
    # The file is left as it is: a run may still be writing to it.
    assert cut_file.read_text(encoding="utf-8").endswith('"comp')


def test_read_answer_runs_rejects_a_broken_line_before_the_last(
    settings: Settings, tmp_path: Path
) -> None:
    folder = tmp_path / model_folder(INSTRUCT_MODEL)
    folder.mkdir()
    write_info(folder, "search", make_info(settings, "search"))
    (folder / "search.jsonl").write_text(
        "not a result\n" + result("q1", True).model_dump_json() + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1: not a result"):
        read_answer_runs(tmp_path)


def test_the_report_shows_every_part(settings: Settings) -> None:
    rights = {"q1": True, "q2": False, "q3": True, "q4": False}
    instruct = {
        name: loaded(settings, name, rights)
        for name in (
            "closed-book",
            "dataset-text",
            "parsed-text",
            "search",
            "search-reranker",
        )
    }
    instruct["hidden-pdf"] = LoadedAnswerRun(
        make_info(settings, "hidden-pdf"),
        [result("q1", False, kind="not_found"), result("q2", True)],
    )
    thinking = {"search": loaded(settings, "search", rights, THINKING_MODEL)}
    runs = {
        "finqa": {INSTRUCT_MODEL: instruct, THINKING_MODEL: thinking},
        "tatdqa": {INSTRUCT_MODEL: {"search": loaded(settings, "search", rights)}},
    }

    report = answers_report("dev", runs, [])

    assert report.startswith("# Answer evaluation: dev")
    assert "Decision: incomplete: no search run of both models on tatdqa." in report
    assert "Left out as yes/no questions or dates: FinQA 1, TAT-DQA 1." in report
    assert "## FinQA dev" in report
    assert "## TAT-DQA dev" in report
    assert f"### {INSTRUCT_MODEL}" in report
    assert f"### Models compared with {INSTRUCT_MODEL}" in report
    # The runs table, its hidden PDF table, the comparisons and the error causes.
    assert "| parsed-text | 4 | 50.0% (" in report
    assert "| 2 of 4 | 50.0% (" in report
    assert "| search-reranker | search | 4 | 0 | 0 | +0.0 (" in report
    assert "| search | 2 | 2 (100%) | 0 (0%) | 0 (0%) | 0 | 0 |" in report
    assert f"| {THINKING_MODEL} | search | 4 | 0 | 0 |" in report


def check(id_: str, label: str, dataset: str = "finqa", year: bool = False) -> dict:
    return {
        "dataset": dataset,
        "id": id_,
        "question": "Which year had the higher revenue?",
        "expected": "2019.0",
        "original": "2019",
        "label": label,
        "year": year,
        "reason": "The table shows it.",
    }


def write_checks(
    folder: Path, monkeypatch: pytest.MonkeyPatch, entries: list[dict]
) -> None:
    monkeypatch.setattr(report_module, "EXPECTED_CHECKS", folder)
    (folder / "expected_answers_dev.yaml").write_text(
        yaml.safe_dump(entries), encoding="utf-8"
    )


def test_the_committed_expected_answers_are_25_dev_questions_per_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPOSITORY)

    checks = load_expected_checks("dev")

    for dataset, prefix in (("finqa", "finqa_dev_"), ("tatdqa", "tatqa_dev_")):
        mine = [c for c in checks if c.dataset == dataset]
        assert len(mine) == 25
        assert all(c.id.startswith(prefix) for c in mine)
    # Test's expected answers aren't looked at.
    assert load_expected_checks("test") == []


def test_expected_checks_reject_an_unknown_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_checks(tmp_path, monkeypatch, [check("q1", "maybe")])

    with pytest.raises(ValidationError):
        load_expected_checks("dev")


def test_expected_checks_reject_a_question_checked_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_checks(tmp_path, monkeypatch, [check("q1", "right"), check("q1", "wrong")])

    with pytest.raises(ValueError, match="checked more than once: q1"):
        load_expected_checks("dev")


def test_the_report_counts_each_label_and_the_years() -> None:
    checks = [
        ExpectedCheck.model_validate(entry)
        for entry in (
            check("f1", "right", year=True),
            check("f2", "right"),
            check("f3", "wrong"),
            check("f4", "sign"),
            check("t1", "ambiguous", dataset="tatdqa"),
        )
    ]

    report = answers_report("dev", {}, checks)

    assert "No runs yet." in report
    assert "## Hand checks: expected answers" in report
    assert "| FinQA | 4 | 2 (50%) | 1 (25%) | 0 (0%) | 1 (25%) | 0 (0%) | 1 |" in report
    assert (
        "| TAT-DQA | 1 | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (100%) | 0 |" in report
    )


def test_step_22s_runs_change_nothing_in_the_report(settings: Settings) -> None:
    rights = {"q1": True, "q2": False}
    runs = {"finqa": {INSTRUCT_MODEL: {"search": loaded(settings, "search", rights)}}}
    agent = loaded(settings, "agent", rights).info.model_copy(
        update={"commit": "later", "host": "laptop"}
    )
    with_agent = {
        "finqa": {
            INSTRUCT_MODEL: {
                **runs["finqa"][INSTRUCT_MODEL],
                "fixed-rag": loaded(settings, "fixed-rag", rights),
                "agent": LoadedAnswerRun(agent, [result("q1", True)]),
            },
            # A model with step 22's runs only.
            THINKING_MODEL: {
                "agent": loaded(settings, "agent", rights, THINKING_MODEL)
            },
        }
    }

    assert answers_report("dev", with_agent, []) == answers_report("dev", runs, [])
