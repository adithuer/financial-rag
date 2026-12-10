"""The judge report on made-up runs, judges and labels whose results are known."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from financial_rag.evaluation.answers import AnswerResult, AnswerRunInfo, Scored
from financial_rag.evaluation.answers_report import LoadedAnswerRun
from financial_rag.evaluation.jobs import RunInfo, export_job
from financial_rag.evaluation.judge import JUDGE_SETTINGS, Judged, LabelEntry
from financial_rag.evaluation.judge_report import (
    NO_VERDICT,
    JudgeJob,
    agreement,
    check_labels,
    judge_report,
    judged_run,
    labels_complete,
    read_judge_jobs,
    reranker_change,
    run_counts,
)


def answer(
    id_: str, scored: Scored = "text", strict: bool = False, company: str = "Acme"
) -> AnswerResult:
    return AnswerResult(
        id=id_,
        company=company,
        # A number for numeric questions, as FinanceBench writes them.
        expected="$1577.00" if scored in ("number", "formula") else "It grew.",
        kind="answer" if scored != "no answer" else "not_found",
        text=f"Answer to {id_}.",
        unit="",
        formula=None,
        value=None,
        number=None,
        sources=(),
        cut=None,
        problems=(),
        seconds=1.0,
        scored=scored,
        strict=strict,
        number_match=strict,
    )


def loaded(results: list[AnswerResult]) -> LoadedAnswerRun:
    info = AnswerRunInfo.model_construct(finished=datetime(2026, 12, 10, tzinfo=UTC))
    return LoadedAnswerRun(info, results)


# q1 a right number, q2 a wrong number, q3 and q4 text, q5 not found (text).
RUNS = {
    name: loaded(
        [
            answer("q1", "number", strict=True),
            answer("q2", "number"),
            answer("q3", company="Beta"),
            answer("q4", company="Beta"),
            answer("q5", "no answer"),
        ]
    )
    for name in ("closed-book", "search", "search-reranker")
}


def judged(rule: str, run: str, id_: str, verdict: str | None) -> Judged:
    return Judged.model_validate(
        {
            "rule": rule,
            "run": run,
            "id": id_,
            "verdict": verdict,
            "reason": None if verdict is None else "Because.",
            "seconds": 2.0,
        }
    )


def job(verdicts: dict[tuple[str, str, str], str | None]) -> JudgeJob:
    run = RunInfo(
        model="judge",
        model_revision="abc",
        precision="MXFP4",
        settings=JUDGE_SETTINGS,
        input_sha256="0" * 64,
        gpu="GB10",
    )
    return JudgeJob(
        "judge",
        Path("judge-judge"),
        run,
        [judged(*key, verdict) for key, verdict in verdicts.items()],
    )


def entry(key: str, correct: str | None, supported: str | None = None) -> LabelEntry:
    return LabelEntry.model_validate(
        {
            "key": key,
            "question": "?",
            "expected": "It grew.",
            "answer": f"Answer to {key.split('/')[1]}.",
            "unit": "",
            "formula": None,
            "sources": (),
            "correct": correct,
            "supported": supported,
        }
    )


def test_labels_are_complete_only_with_every_label_a_run_needs() -> None:
    assert labels_complete([entry("closed-book/q3", "correct")])
    assert not labels_complete([entry("search/q3", "correct")])
    assert labels_complete([entry("search/q3", "correct", "supported")])
    assert not labels_complete([entry("closed-book/q3", None)])
    assert not labels_complete([])


def test_a_label_of_an_answer_no_longer_in_the_results_stops_the_report() -> None:
    check_labels([entry("search/q3", None)], RUNS)
    changed = entry("search/q4", None).model_copy(update={"answer": "Other."})

    with pytest.raises(ValueError, match="search/q4, search/q9$"):
        check_labels([changed, entry("search/q9", None)], RUNS)


def test_no_verdict_counts_as_failing_and_has_its_own_column() -> None:
    judge = job(
        {
            ("correct", "search", "q3"): "correct",
            ("correct", "search", "q4"): None,
            ("correct", "closed-book", "q3"): "incorrect",
        }
    )
    entries = [
        entry("search/q3", "correct"),
        entry("search/q4", "incorrect"),
        entry("closed-book/q3", "correct"),
    ]
    companies = {"search/q3": "A", "search/q4": "B", "closed-book/q3": "C"}

    found = agreement(judge, "correct", entries, companies)

    assert found.matrix == {
        ("correct", "correct"): 1,
        ("incorrect", NO_VERDICT): 1,
        ("correct", "incorrect"): 1,
    }
    # The missing verdict counts as incorrect, which agrees with the label.
    assert found.agreement == pytest.approx(2 / 3)
    assert (found.labelled, found.no_verdict) == (3, 1)
    assert found.kappa is not None
    assert found.kappa.mean == pytest.approx(0.4)
    assert (found.p50, found.p95) == (2.0, 2.0)


def test_overall_counts_numbers_by_code_and_text_by_the_judge() -> None:
    judge = job(
        {
            ("correct", "search", "q3"): "correct",
            ("correct", "search", "q4"): None,
            ("supported", "search", "q3"): "supported",
            ("supported", "search", "q4"): "unsupported",
        }
    )

    counts = run_counts(RUNS["search"].results)
    result = judged_run(judge, "search", RUNS["search"].results)

    assert (counts.questions, counts.numbers, counts.numbers_right) == (5, 2, 1)
    assert (counts.text, counts.not_found) == (2, 1)
    assert (result.text_correct, result.text_supported) == (1, 1)
    # q1 by the strict score and q3 by the judge, of 5.
    assert result.overall.mean == pytest.approx(0.4)


def test_the_reranker_change_counts_questions_made_better_and_worse() -> None:
    judge = job(
        {
            ("correct", "search", "q3"): "correct",
            ("correct", "search", "q4"): "incorrect",
            ("correct", "search-reranker", "q3"): "incorrect",
            ("correct", "search-reranker", "q4"): "correct",
            ("correct", "search-reranker", "q5"): "correct",
        }
    )
    runs = dict(RUNS)
    runs["search-reranker"] = loaded(
        [*RUNS["search"].results[:4], answer("q5", company="Beta")]
    )

    change = reranker_change(judge, runs)

    assert change is not None
    assert (change.questions, change.better, change.worse) == (5, 2, 1)
    assert change.overall.mean == pytest.approx(0.2)


def complete_labels() -> list[LabelEntry]:
    return [
        entry("closed-book/q3", "correct"),
        entry("search/q3", "correct", "supported"),
        entry("search/q4", "incorrect", "unsupported"),
    ]


def every_verdict() -> JudgeJob:
    return job(
        {
            (rule, run, id_): label
            for run in ("closed-book", "search", "search-reranker")
            for id_, ok in (("q3", True), ("q4", False))
            for rule, label in (
                ("correct", "correct" if ok else "incorrect"),
                ("supported", "supported" if ok else "unsupported"),
            )
            if rule == "correct" or run != "closed-book"
        }
    )


def test_judges_scores_stay_hidden_until_every_answer_is_labelled() -> None:
    labels = complete_labels()
    labels[2] = entry("search/q4", "incorrect")

    report = judge_report("dev", "qwen3", RUNS, [every_verdict()], labels)

    assert "Labelled: 3 of 3 for correct, 1 of 2 for supported." in report
    assert "Kappa" not in report
    assert "Results per run by judge" not in report
    # Code's own scores and the judges' runs are shown.
    assert "| search | 5 | 2 | 1 | 2 | 1 | 0 | 0 |" in report
    assert "| `judge` | `judge` | abc | MXFP4 | GB10 | 10 | 0 |" in report


def test_the_report_shows_every_part_once_all_is_labelled() -> None:
    report = judge_report("dev", "qwen3", RUNS, [every_verdict()], complete_labels())

    assert report.startswith("# Judge evaluation: FinanceBench, dev\n")
    assert "All 3 drawn answers labelled: correct 2, incorrect 1;" in report
    for heading in (
        "## Judges against your labels",
        "### correct",
        "### supported",
        "## Results per run by judge",
        "### `judge`",
    ):
        assert f"\n{heading}\n" in report
    assert "| search | 1 of 2 | 1 of 2 | 1 of 2 | 40.0% (" in report
    assert "| closed-book | 1 of 2 | 1 of 2 | – |" in report
    assert "Reranker, search-reranker minus search on 5 questions: +0.0" in report


def test_without_a_labelling_file_no_judges_score_is_shown() -> None:
    report = judge_report("dev", "qwen3", RUNS, [every_verdict()], None)

    assert "No labelling file yet." in report
    assert "Kappa" not in report


def test_a_judge_job_not_yet_run_is_listed(tmp_path: Path) -> None:
    export_job(
        tmp_path / "judge-gpt-oss-20b",
        "/v1/chat/completions",
        "gpt-oss:20b",
        JUDGE_SETTINGS,
        {"correct/search/q3": {"messages": []}},
    )

    jobs = read_judge_jobs(tmp_path)

    assert [(j.judge, j.run) for j in jobs] == [("gpt-oss:20b", None)]
    report = judge_report("dev", "qwen3", RUNS, jobs, None)
    assert "| `gpt-oss:20b` | not run | | | | | |" in report


def test_on_test_the_results_appear_without_labels_or_kappa() -> None:
    report = judge_report("test", "qwen3", RUNS, [every_verdict()], None)

    assert report.startswith("# Judge evaluation: FinanceBench, test\n")
    assert "Judges are checked against labels on dev only; test has none." in report
    assert "\n## Results per run by judge\n" in report
    assert "| search | 1 of 2 | 1 of 2 | 1 of 2 | 40.0% (" in report
    for left_out in ("## Labels", "Kappa", "No labelling file yet."):
        assert left_out not in report
