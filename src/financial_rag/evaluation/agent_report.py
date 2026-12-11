"""Step 22's report: fixed RAG against the agent on quality, tokens and time,
and the rule that sets the system's default."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

from financial_rag.evaluation.answers import AnswerResult
from financial_rag.evaluation.answers_report import (
    INSTRUCT_MODEL,
    LoadedAnswerRun,
    _change,
    _ordered_models,
    _questions,
    _value,
    compare,
    summarize,
)
from financial_rag.evaluation.retrieval import DATASET_NAMES

# The rule, set before the first run (decisions.md, 2026-12-10): the agent
# becomes the default if, on both datasets, its strict score minus fixed
# RAG's has an interval above zero and its p95 answer time is at most
# SPEED_FACTOR times fixed RAG's.
FIXED_RAG = "fixed-rag"
AGENT = "agent"
SPEED_FACTOR = 2.0
DECIDING_DATASETS = ("finqa", "tatdqa")
DATASETS = (*DECIDING_DATASETS, "financebench")


@dataclass(frozen=True)
class Cost:
    """Means per answer; None where no answer reported them."""

    llm_calls: float | None
    input_tokens: float | None
    output_tokens: float | None
    # None for runs that call no tools.
    tool_calls: float | None


def cost(results: Sequence[AnswerResult]) -> Cost:
    """The means over the answers that report each count; errors report none."""

    def mean(count: Callable[[AnswerResult], int | None]) -> float | None:
        counts = [n for n in map(count, results) if n is not None]
        return fmean(counts) if counts else None

    return Cost(
        llm_calls=mean(lambda r: r.llm_calls),
        input_tokens=mean(lambda r: r.input_tokens),
        output_tokens=mean(lambda r: r.output_tokens),
        tool_calls=mean(lambda r: None if r.tool_calls is None else len(r.tool_calls)),
    )


def scorable(run: LoadedAnswerRun) -> LoadedAnswerRun:
    """The run without FinanceBench's text answers, which the judge scores;
    they don't count as asked either, so the run doesn't look unfinished."""
    kept = [r for r in run.results if r.scored != "text"]
    asked = run.info.questions - (len(run.results) - len(kept))
    return LoadedAnswerRun(run.info.model_copy(update={"questions": asked}), kept)


def agent_decision(
    runs: Mapping[str, Mapping[str, Mapping[str, LoadedAnswerRun]]],
) -> str:
    """The rule's verdict: "agent", or why fixed RAG stays.
    `runs`: dataset -> model -> run name -> run; the instruct model's count."""
    named = {
        dataset: runs.get(dataset, {}).get(INSTRUCT_MODEL, {})
        for dataset in DECIDING_DATASETS
    }
    missing = [
        dataset
        for dataset, own in named.items()
        if FIXED_RAG not in own or AGENT not in own
    ]
    if missing:
        return f"incomplete: no {FIXED_RAG} and {AGENT} run on {', '.join(missing)}"
    comparisons = {
        dataset: compare(own[AGENT], own[FIXED_RAG]) for dataset, own in named.items()
    }
    no_pairs = [dataset for dataset, c in comparisons.items() if c is None]
    if no_pairs:
        return f"incomplete: no questions in common on {', '.join(no_pairs)}"
    found = {dataset: c for dataset, c in comparisons.items() if c is not None}
    no_gain = [dataset for dataset, c in found.items() if c.strict.low <= 0]
    if no_gain:
        return f"fixed RAG stays: no clear gain on {', '.join(no_gain)}"
    slow = [
        dataset for dataset, c in found.items() if c.p95 > SPEED_FACTOR * c.other_p95
    ]
    if slow:
        return (
            f"fixed RAG stays: p95 over {SPEED_FACTOR:g} times fixed RAG's on "
            f"{', '.join(slow)}"
        )
    return "agent"


def agent_report(
    split: str, runs: Mapping[str, Mapping[str, Mapping[str, LoadedAnswerRun]]]
) -> str:
    """Markdown: the rule and its verdict, then for each dataset and model
    fixed RAG and the agent side by side and compared. `runs`: dataset ->
    model -> run name -> run; other runs than these two are ignored."""
    lines = [
        f"# Fixed RAG against the agent: {split}",
        "",
        (
            "Both search inside the question's company, without the reranker, "
            "with the same model; the agent decides when and how often to "
            "search, open a page or calculate. Strict and Number Match as in "
            "step 20's report; intervals are 95% and draw whole companies; the "
            "change pairs the questions both answered. Calls, tokens and tool "
            "calls are means per answer, as the LLM server counted them."
        ),
        "",
        (
            f"The rule, set before the first run: the agent becomes the default if "
            f"on FinQA and TAT-DQA its strict score minus fixed RAG's has an "
            f"interval above zero and its p95 answer time is at most "
            f"{SPEED_FACTOR:g} times fixed RAG's. Decision: {agent_decision(runs)}."
        ),
    ]
    for dataset in DATASETS:
        models = {
            model: {name: named[name] for name in (FIXED_RAG, AGENT) if name in named}
            for model, named in runs.get(dataset, {}).items()
        }
        for model, named in _ordered_models(models):
            if named:
                lines += _section(dataset, split, model, named)
    return "\n".join(lines) + "\n"


def _section(
    dataset: str, split: str, model: str, named: Mapping[str, LoadedAnswerRun]
) -> list[str]:
    lines = ["", f"## {DATASET_NAMES.get(dataset, dataset)} {split}: {model}", ""]
    if dataset == "financebench":
        texts = {
            name: sum(r.scored == "text" for r in run.results)
            for name, run in named.items()
        }
        lines += [
            (
                "Scores cover the questions with a number as the expected answer; "
                "text answers wait for the judge: "
                + ", ".join(f"{name} {count:,}" for name, count in texts.items())
                + "."
            ),
            "",
        ]
        named = {name: scorable(run) for name, run in named.items()}
    lines += [
        (
            "| Run | Questions | Strict | Number Match | Not found | Sources only | "
            "Error | LLM calls | Input tokens | Output tokens | Tool calls | p50 | p95 |"
        ),
        "| --- " + "| ---: " * 12 + "|",
    ]
    for name, run in named.items():
        if not run.results:
            continue
        summary = summarize(run)
        spent = cost(run.results)
        lines.append(
            f"| {name} | {_questions(summary)} | {_value(summary.strict)} | "
            f"{_value(summary.number_match)} | {summary.not_found.mean:.1%} | "
            f"{summary.sources_only:,} | {summary.errors:,} | "
            f"{_mean(spent.llm_calls, 1)} | {_mean(spent.input_tokens, 0)} | "
            f"{_mean(spent.output_tokens, 0)} | {_mean(spent.tool_calls, 1)} | "
            f"{summary.p50:.1f} s | {summary.p95:.1f} s |"
        )
    if FIXED_RAG in named and AGENT in named:
        comparison = compare(named[AGENT], named[FIXED_RAG])
        if comparison:
            lines += [
                "",
                (
                    f"Agent minus fixed RAG on {comparison.questions:,} questions: "
                    f"strict {_change(comparison.strict)} points, Number Match "
                    f"{_change(comparison.number_match)} points; right with the "
                    f"agent only {comparison.better:,}, with fixed RAG only "
                    f"{comparison.worse:,}; p95 {comparison.p95:.1f} s against "
                    f"{comparison.other_p95:.1f} s."
                ),
            ]
    return lines


def _mean(value: float | None, decimals: int) -> str:
    return "–" if value is None else f"{value:,.{decimals}f}"
