"""The retrieval report's numbers and the decision rule, on hand-made results."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from financial_rag.config import ChunkingSettings, RetrievalSettings
from financial_rag.evaluation.retrieval import (
    MRR,
    RUNS,
    Comparison,
    HitResult,
    LoadedRun,
    QuestionResult,
    RunInfo,
    compare,
    decision,
    evidence_fits,
    evidence_name,
    read_runs,
    retrieval_report,
    summarize,
)
from financial_rag.evaluation.stats import Interval

BY_NAME = {run.name: run for run in RUNS}


def hit(
    correct: bool = True,
    tokens: int = 100,
    rows: tuple[int, ...] = (),
    pages: tuple[int, ...] = (),
) -> HitResult:
    return HitResult(
        correct=correct,
        kind="table",
        page=1,
        page_to=1,
        tokens=tokens,
        rows=rows,
        pages=pages,
    )


def result(
    id_: str,
    rank: int | None,
    company: str = "a",
    hits: tuple[HitResult, ...] = (),
    labelled_rows: int = 0,
    evidence_pages: tuple[int, ...] = (),
    seconds: float = 0.1,
) -> QuestionResult:
    return QuestionResult(
        id=id_,
        company=company,
        rank=rank,
        seconds=seconds,
        company_ids=(1,),
        lookup=None,
        labelled_rows=labelled_rows,
        evidence_pages=evidence_pages,
        hits=hits,
    )


RERANKER_INFO = {
    "model_id": "BAAI/bge-reranker-v2-m3",
    "version": "1.9.4",
    "model_dtype": "float16",
}


def run_info(name: str) -> RunInfo:
    now = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
    reranked = bool(BY_NAME[name].changes.get("reranker"))
    return RunInfo(
        run=name,
        compared_with=BY_NAME[name].compared_with,
        dataset="finqa",
        split="dev",
        database="eval_finqa",
        company_filter=BY_NAME[name].company_filter,
        chunking=ChunkingSettings(
            text_tokens=512, max_tokens=1024, tables="whole", context=[]
        ),
        retrieval=RetrievalSettings(
            candidates=50,
            rrf_k=60,
            results=10,
            searches=["keyword", "vector"],
            keyword_ranking="bm25",
            names_removed_from=["keyword"],
            whole_tables=True,
            table_tokens=3072,
            reranker=reranked,
            rerank_candidates=20,
        ),
        questions=1,
        documents={"processed": 1},
        started=now,
        finished=now,
        host="spark",
        tei={"model_id": "BAAI/bge-m3", "version": "1.9.4", "model_dtype": "float16"},
        commit="0123456789abcdef",
        uncommitted_changes=False,
        reranker=RERANKER_INFO if reranked else None,
    )


def loaded(name: str, results: list[QuestionResult]) -> LoadedRun:
    return LoadedRun(run_info(name), results)


def test_evidence_is_the_finest_label_in_the_hits_that_fit() -> None:
    # All labelled rows: the second only fits in 2,048 tokens.
    rows = result(
        "q",
        1,
        hits=(hit(tokens=500, rows=(0,)), hit(tokens=600, rows=(1,))),
        labelled_rows=2,
    )
    assert (evidence_fits(rows, 1024), evidence_fits(rows, 2048)) == (False, True)
    # All evidence pages.
    pages = result(
        "q", 1, hits=(hit(pages=(5,)), hit(pages=(6,))), evidence_pages=(5, 6)
    )
    assert evidence_fits(pages, 1024)
    assert not evidence_fits(pages.model_copy(update={"hits": pages.hits[:1]}), 1024)
    # Without labels, the correct PDF; a first hit over the budget leaves nothing.
    pdf = result("q", 2, hits=(hit(correct=False), hit()))
    assert evidence_fits(pdf, 1024)
    too_long = result("q", 1, hits=(hit(tokens=2000),))
    assert not evidence_fits(too_long, 1024)


def test_summarize_gives_each_metric() -> None:
    results = [
        result("q1", 1, hits=(hit(),) * 6, seconds=0.1),
        result("q2", 3, hits=(hit(),) * 2, seconds=0.2),
        result("q3", None, company="b", seconds=0.3),
    ]
    summary = summarize(results)

    assert summary.questions == 3
    means = {name: value.mean for name, value in summary.metrics.items()}
    assert means["Recall@1"] == pytest.approx(1 / 3)
    assert means["Recall@3"] == means["Recall@5"] == pytest.approx(2 / 3)
    assert means[MRR] == pytest.approx((1 + 1 / 3) / 3)
    # Top 5 of six hits, two hits, none.
    assert summary.tokens_top5 == pytest.approx((500 + 200) / 3)
    assert (summary.p50, summary.p95) == pytest.approx((0.2, 0.29))


def test_compare_pairs_only_the_questions_both_runs_searched() -> None:
    run = loaded("keyword-only", [result("q1", 1), result("q2", 2), result("q3", 4)])
    # In another order, and without q2.
    other = loaded("baseline", [result("q3", None), result("q1", 2)])

    comparison = compare(run, other)

    assert comparison is not None
    assert comparison.questions == 2
    # q1: 1 - 1/2, q3: 1/4 - 0.
    assert comparison.changes[MRR].mean == pytest.approx((0.5 + 0.25) / 2)
    assert comparison.changes["Recall@1"].mean == pytest.approx(0.5)
    assert compare(run, loaded("baseline", [result("q9", 1)])) is None


def test_compare_counts_the_questions_made_better_and_worse() -> None:
    mine = [1, 3, None, 2, None, 5]
    its = [2, 1, 4, 2, None, None]
    run = loaded("reranker", [result(f"q{i}", rank) for i, rank in enumerate(mine)])
    other = loaded("baseline", [result(f"q{i}", rank) for i, rank in enumerate(its)])

    comparison = compare(run, other)

    # Better: q0 (1 < 2), q5 (found, not before). Worse: q1 (3 > 1), q2 (lost).
    # Unchanged: q3, q4 (found by neither).
    assert comparison is not None
    assert (comparison.better, comparison.worse) == (2, 2)


@pytest.mark.parametrize(
    ("ranks", "verdict"),
    [
        # Better for every question of both companies.
        ([(1, 2), (1, 2)], "better"),
        ([(2, 1), (2, 1)], "worse"),
        # Better for one company, worse for the other.
        ([(1, 2), (2, 1)], "no clear change"),
    ],
)
def test_the_verdict_follows_the_interval(
    ranks: list[tuple[int, int]], verdict: str
) -> None:
    companies = ["a", "b"]
    run = loaded(
        "keyword-only",
        [
            result(f"q{i}", mine, c)
            for i, ((mine, _), c) in enumerate(zip(ranks, companies))
        ],
    )
    other = loaded(
        "baseline",
        [
            result(f"q{i}", its, c)
            for i, ((_, its), c) in enumerate(zip(ranks, companies))
        ],
    )
    comparison = compare(run, other)
    assert comparison is not None
    assert comparison.verdict == verdict


def test_the_table_modes_are_decided_by_the_evidence_in_2048_tokens() -> None:
    results = [result("q1", 1)]
    for name, deciding in [
        ("rows-only", evidence_name(2048)),
        ("rows-return-table", evidence_name(2048)),
        ("keyword-only", MRR),
    ]:
        comparison = compare(loaded(name, results), loaded("baseline", results))
        assert comparison is not None
        assert comparison.deciding == deciding


def change(low: float, high: float, p95: float = 0.5) -> Comparison:
    return Comparison(
        questions=10,
        better=0,
        worse=0,
        changes={MRR: Interval(mean=(low + high) / 2, low=low, high=high)},
        deciding=MRR,
        p95=p95,
    )


BETTER, UNCLEAR, WORSE = change(0.01, 0.05), change(-0.02, 0.03), change(-0.05, -0.01)


@pytest.mark.parametrize(
    ("run", "comparisons", "expected"),
    [
        (
            "keyword-only",
            {"finqa": BETTER, "tatdqa": BETTER, "financebench": UNCLEAR},
            "kept",
        ),
        (
            "keyword-only",
            {"finqa": BETTER, "tatdqa": UNCLEAR, "financebench": BETTER},
            "not kept: no clear gain on tatdqa",
        ),
        (
            "keyword-only",
            {"finqa": BETTER, "tatdqa": BETTER, "financebench": WORSE},
            "not kept: worse on financebench",
        ),
        (
            "keyword-only",
            {
                "finqa": change(0.01, 0.05, p95=1.5),
                "tatdqa": BETTER,
                "financebench": BETTER,
            },
            "not kept: p95 over 1 s on finqa",
        ),
        (
            "keyword-only",
            {"finqa": BETTER, "financebench": BETTER},
            "incomplete: no tatdqa",
        ),
        # FinanceBench alone decides its own runs.
        ("heading", {"financebench": BETTER}, "kept"),
        (
            "heading",
            {"financebench": UNCLEAR},
            "not kept: no clear gain on financebench",
        ),
        ("found-company", {"finqa": WORSE}, "reported only"),
    ],
)
def test_the_decision_rule(
    run: str, comparisons: dict[str, Comparison], expected: str
) -> None:
    assert decision(BY_NAME[run], comparisons) == expected


def test_runs_are_read_back_as_the_command_writes_them(tmp_path: Path) -> None:
    results = [
        result("q1", 2, hits=(hit(correct=False), hit(rows=(0,))), labelled_rows=1)
    ]
    info = run_info("baseline")
    (tmp_path / "baseline.json").write_text(info.model_dump_json(indent=2) + "\n")
    (tmp_path / "baseline.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in results)
    )

    assert read_runs(tmp_path) == {"baseline": LoadedRun(info, results)}
    assert read_runs(tmp_path / "missing") == {}


def test_run_files_from_before_step_18_are_read_without_the_reranker(
    tmp_path: Path,
) -> None:
    """Step 17's run files have no rerank_candidates and no reranker info."""
    info = json.loads(run_info("baseline").model_dump_json())
    del info["retrieval"]["rerank_candidates"]
    del info["reranker"]
    (tmp_path / "baseline.json").write_text(json.dumps(info))
    (tmp_path / "baseline.jsonl").write_text(result("q1", 1).model_dump_json() + "\n")

    run = read_runs(tmp_path)["baseline"].info

    assert (run.retrieval.reranker, run.retrieval.rerank_candidates) == (False, 0)
    assert run.reranker is None


def test_the_report_has_the_decisions_and_each_datasets_sections() -> None:
    results = [result("q1", 1, hits=(hit(),)), result("q2", 2, company="b")]
    runs = {
        name: loaded(name, results)
        for name in (
            "baseline",
            "keyword-only",
            "rows-return-table",
            "rows-only",
            "reranker",
        )
    }

    report = retrieval_report("dev", {"finqa": runs})

    assert report.startswith("# Retrieval evaluation: dev\n")
    assert "| keyword-only | baseline | searches: ['keyword'] | MRR@10 |" in report
    assert "| incomplete: no tatdqa, financebench |" in report
    assert "## FinQA dev" in report
    assert (
        "Searched on spark with TEI BAAI/bge-m3 1.9.4 (float16), reranker "
        "BAAI/bge-reranker-v2-m3 1.9.4 (float16), commit" in report
    )
    # Questions, better, worse.
    assert "| reranker | baseline | 2 | 0 | 0 |" in report
    assert "| reranker | baseline | reranker: True | MRR@10 |" in report
    assert "### Table modes at the same context" in report
    assert "| rows only | rows-only |" in report
