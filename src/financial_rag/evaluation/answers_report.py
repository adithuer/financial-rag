"""Step 20's report: both scores of every run, "not found" with the PDF hidden,
where errors come from, the models compared, and the hand checks."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ValidationError

from financial_rag.evaluation.answers import (
    ANSWER_RUNS,
    AnswerResult,
    AnswerRunInfo,
)
from financial_rag.evaluation.retrieval import DATASET_NAMES
from financial_rag.evaluation.stats import Interval, interval, percentile

# The model every other model is compared with: the system's.
INSTRUCT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
# The rule for thinking, set before its first run (decisions.md, 2026-12-07):
# on the search run, its strict score minus the instruct model's has an
# interval above zero on both datasets, and its p95 answer time is at most
# SPEED_FACTOR times the instruct model's.
THINKING_MODEL = "qwen3:4b-thinking-2507-q4_K_M"
DECIDING_RUN = "search"
SPEED_FACTOR = 2.0
DECIDING_DATASETS = ("finqa", "tatdqa")

# The search runs whose errors are traced back to the LLM, the parser or search.
TRACED_RUNS = ("search", "search-reranker")

# Expected answers checked by hand, by split.
EXPECTED_CHECKS = Path("evals/datasets")
ExpectedLabel = Literal["right", "sign", "unit", "wrong", "ambiguous"]
EXPECTED_LABELS: tuple[ExpectedLabel, ...] = (
    "right",
    "sign",
    "unit",
    "wrong",
    "ambiguous",
)


class ExpectedCheck(BaseModel):
    """One expected answer checked by hand: does it follow from the question
    and the question's PDF?"""

    dataset: Literal["finqa", "tatdqa"]
    id: str
    question: str
    expected: str
    original: str
    label: ExpectedLabel
    # The expected answer is a year.
    year: bool
    reason: str


def load_expected_checks(split: str) -> list[ExpectedCheck]:
    """The split's expected answers checked by hand; none if it has no file.
    Raises ValueError for an entry that isn't one or a repeated question."""
    file = EXPECTED_CHECKS / f"expected_answers_{split}.yaml"
    if not file.is_file():
        return []
    checks = [
        ExpectedCheck.model_validate(entry)
        for entry in yaml.safe_load(file.read_text(encoding="utf-8"))
    ]
    repeated = sorted(
        id_ for id_, n in Counter(check.id for check in checks).items() if n > 1
    )
    if repeated:
        raise ValueError(f"{file}: checked more than once: {', '.join(repeated)}")
    return checks


@dataclass(frozen=True)
class LoadedAnswerRun:
    info: AnswerRunInfo
    results: list[AnswerResult]


def read_answer_runs(folder: Path) -> dict[str, dict[str, LoadedAnswerRun]]:
    """Every model's runs in an answers_<split> folder: model -> run name -> run.

    A run without results yet is left out. A last line cut off by a run still
    writing is skipped, not removed: the run may be appending to it.
    """
    models: dict[str, dict[str, LoadedAnswerRun]] = {}
    for info_file in sorted(folder.glob("*/*.json")):
        info = AnswerRunInfo.model_validate_json(info_file.read_text(encoding="utf-8"))
        lines_file = info_file.with_suffix(".jsonl")
        lines = (
            lines_file.read_text(encoding="utf-8").splitlines()
            if lines_file.is_file()
            else []
        )
        results = []
        for n, line in enumerate(lines, start=1):
            try:
                results.append(AnswerResult.model_validate_json(line))
            except ValidationError:
                if n < len(lines):
                    raise ValueError(f"{lines_file}, line {n}: not a result") from None
        if results:
            models.setdefault(info.llm.model, {})[info.run] = LoadedAnswerRun(
                info, results
            )
    return models


@dataclass(frozen=True)
class AnswerSummary:
    questions: int
    # Asked: fewer answered means the run stopped or is still running.
    asked: int
    strict: Interval
    number_match: Interval
    not_found: Interval
    sources_only: int
    errors: int
    no_number: int
    # Answered with the right value by the strict score; for hidden-pdf.
    answered: int
    answered_right: int
    # parsed-text only: PDFs that didn't fit whole.
    cut: int | None
    # Answer times in seconds.
    p50: float
    p95: float


def summarize(run: LoadedAnswerRun) -> AnswerSummary:
    """Each share with its interval, drawing whole companies, and the counts."""
    results = run.results
    companies = [result.company for result in results]
    seconds = [result.seconds for result in results]

    def share(test: Callable[[AnswerResult], bool]) -> Interval:
        return interval([float(test(result)) for result in results], companies)

    def count(test: Callable[[AnswerResult], bool]) -> int:
        return sum(test(result) for result in results)

    answered = [result for result in results if result.kind == "answer"]
    return AnswerSummary(
        questions=len(results),
        asked=run.info.questions,
        strict=share(lambda r: r.strict),
        number_match=share(lambda r: r.number_match),
        not_found=share(lambda r: r.kind == "not_found"),
        sources_only=count(lambda r: r.kind == "sources_only"),
        errors=count(lambda r: r.kind == "error"),
        no_number=count(lambda r: r.scored == "no number"),
        answered=len(answered),
        answered_right=sum(result.strict for result in answered),
        cut=count(lambda r: r.cut is True) if run.info.way == "parsed-text" else None,
        p50=percentile(seconds, 50),
        p95=percentile(seconds, 95),
    )


@dataclass(frozen=True)
class AnswerComparison:
    """A run against another on the questions both answered: another run of
    the same model, or the same run of another model."""

    questions: int
    # Right by the strict score in this run only, and in the other only.
    better: int
    worse: int
    # Run minus the other, with paired intervals.
    strict: Interval
    number_match: Interval
    p95: float
    other_p95: float


def compare(run: LoadedAnswerRun, other: LoadedAnswerRun) -> AnswerComparison | None:
    """The run against `other`, paired by question; None without any in common."""
    others = {result.id: result for result in other.results}
    pairs = [
        (result, others[result.id]) for result in run.results if result.id in others
    ]
    if not pairs:
        return None
    companies = [result.company for result, _ in pairs]
    return AnswerComparison(
        questions=len(pairs),
        better=sum(mine.strict and not its.strict for mine, its in pairs),
        worse=sum(its.strict and not mine.strict for mine, its in pairs),
        strict=interval(
            [float(mine.strict) - float(its.strict) for mine, its in pairs], companies
        ),
        number_match=interval(
            [float(mine.number_match) - float(its.number_match) for mine, its in pairs],
            companies,
        ),
        p95=percentile([result.seconds for result in run.results], 95),
        other_p95=percentile([result.seconds for result in other.results], 95),
    )


@dataclass(frozen=True)
class ErrorSources:
    """Where a search run's wrong answers come from, by the strict score."""

    # Wrong with search.
    wrong: int
    # Wrong with the dataset's text too.
    llm: int
    # Right with the dataset's text, wrong with our parsed text.
    parser: int
    # Right with our parsed text.
    search: int
    # Wrong with search, but missing from dataset-text or parsed-text.
    untraced: int
    # Right with search, though wrong with the dataset's or the parsed text:
    # search found something that helped.
    other: int


def error_sources(
    searched: LoadedAnswerRun,
    dataset_text: LoadedAnswerRun | None,
    parsed_text: LoadedAnswerRun | None,
) -> ErrorSources:
    """Each wrong answer of a search run assigned to the first way that is
    wrong too: the LLM with the dataset's text, then our parser, then search."""
    by_dataset = {r.id: r.strict for r in dataset_text.results} if dataset_text else {}
    by_parsed = {r.id: r.strict for r in parsed_text.results} if parsed_text else {}
    llm = parser = search = untraced = other = 0
    wrong = 0
    for result in searched.results:
        if result.id not in by_dataset or result.id not in by_parsed:
            if not result.strict:
                wrong += 1
                untraced += 1
            continue
        if result.strict:
            other += not (by_dataset[result.id] and by_parsed[result.id])
            continue
        wrong += 1
        if not by_dataset[result.id]:
            llm += 1
        elif not by_parsed[result.id]:
            parser += 1
        else:
            search += 1
    return ErrorSources(wrong, llm, parser, search, untraced, other)


def thinking_decision(
    runs: Mapping[str, Mapping[str, Mapping[str, LoadedAnswerRun]]],
) -> str:
    """The rule's verdict on the thinking model: "added", or why not.
    `runs`: dataset -> model -> run name -> run."""
    missing = [
        dataset
        for dataset in DECIDING_DATASETS
        if not all(
            DECIDING_RUN in runs.get(dataset, {}).get(model, {})
            for model in (THINKING_MODEL, INSTRUCT_MODEL)
        )
    ]
    if missing:
        return (
            f"incomplete: no {DECIDING_RUN} run of both models on {', '.join(missing)}"
        )
    comparisons = {
        dataset: compare(
            runs[dataset][THINKING_MODEL][DECIDING_RUN],
            runs[dataset][INSTRUCT_MODEL][DECIDING_RUN],
        )
        for dataset in DECIDING_DATASETS
    }
    no_pairs = [name for name, c in comparisons.items() if c is None]
    if no_pairs:
        return f"incomplete: no questions in common on {', '.join(no_pairs)}"
    found = {name: c for name, c in comparisons.items() if c is not None}
    no_gain = [name for name, c in found.items() if c.strict.low <= 0]
    if no_gain:
        return f"not added: no clear gain on {', '.join(no_gain)}"
    slow = [name for name, c in found.items() if c.p95 > SPEED_FACTOR * c.other_p95]
    if slow:
        return (
            f"not added: p95 over {SPEED_FACTOR:g} times the instruct model's "
            f"on {', '.join(slow)}"
        )
    return "added"


def answers_report(
    split: str,
    runs: Mapping[str, Mapping[str, Mapping[str, LoadedAnswerRun]]],
    checks: Sequence[ExpectedCheck],
) -> str:
    """Markdown: an overview and the expected answers checked by hand, then for
    each dataset and model its runs, the PDF hidden, comparisons and where
    errors come from, then the models compared. `runs`: dataset -> model ->
    run name -> run; only the runs in ANSWER_RUNS count, so step 22's runs in
    the same folders change nothing."""
    runs = _step_20_runs(runs)
    summaries = {
        dataset: {
            model: {name: summarize(run) for name, run in named.items()}
            for model, named in models.items()
        }
        for dataset, models in runs.items()
    }
    lines = [
        f"# Answer evaluation: {split}",
        "",
        (
            "Strict: one reading of the answer's value (as written; times a "
            "thousand, million or billion its unit names; a percentage divided by "
            "100) equals the expected answer within half a unit of its last digit "
            "as shown, with the same sign; a calculated value is shown with 2 "
            "decimals. Number Match: T²-RAGBench's score, which ignores the sign "
            "and the scale. Both rules were set before the first run "
            '(decisions.md, 2026-12-07). "Not found" and sources only are wrong '
            "for both. Intervals are 95% and draw whole companies; a comparison "
            "pairs the questions both answered."
        ),
        "",
        (
            f"The rule for thinking, set before its first run: {THINKING_MODEL} "
            f"minus {INSTRUCT_MODEL} on the {DECIDING_RUN} run has a strict "
            "interval above zero on FinQA and TAT-DQA, and its p95 answer time "
            f"is at most {SPEED_FACTOR:g} times the instruct model's. "
            f"Decision: {thinking_decision(runs)}."
        ),
        "",
        _left_out(runs),
        "",
        "## Overview",
        "",
        "| Dataset | Model | Run | Questions | Strict | Number Match | Not found |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset, summarized in summaries.items():
        for model, named in _ordered_models(summarized):
            for name, summary in _ordered_runs(named):
                lines.append(
                    f"| {DATASET_NAMES.get(dataset, dataset)} | {model} | {name} | "
                    f"{_questions(summary)} | {summary.strict.mean:.1%} | "
                    f"{summary.number_match.mean:.1%} | {summary.not_found.mean:.1%} |"
                )
    if checks:
        lines += _expected_checks(checks)
    for dataset, models in runs.items():
        lines += _dataset_section(dataset, split, models, summaries[dataset])
    return "\n".join(lines) + "\n"


def _step_20_runs(
    runs: Mapping[str, Mapping[str, Mapping[str, LoadedAnswerRun]]],
) -> dict[str, dict[str, dict[str, LoadedAnswerRun]]]:
    """The runs in ANSWER_RUNS, without models and datasets left with none."""
    names = {each.name for each in ANSWER_RUNS}
    kept: dict[str, dict[str, dict[str, LoadedAnswerRun]]] = {}
    for dataset, models in runs.items():
        for model, named in models.items():
            own = {name: run for name, run in named.items() if name in names}
            if own:
                kept.setdefault(dataset, {})[model] = own
    return kept


def _expected_checks(checks: Sequence[ExpectedCheck]) -> list[str]:
    lines = [
        "",
        "## Hand checks: expected answers",
        "",
        (
            "A sample of expected answers, drawn at random and checked against "
            "the question and its PDF; who checked them is in the file's header "
            "(evals/datasets). The scores above use the dataset's answers "
            "unchanged, so they stay comparable with other systems. Right: it "
            "follows. Sign: the PDF or the question gives a sign the expected "
            "answer drops or flips. Unit: a scale or percent form the strict "
            "score can't read. Wrong: another row, year, table or calculation. "
            "Ambiguous: the question allows more than one answer. Years: "
            "expected answers that are a year."
        ),
        "",
        "| Dataset | Checked | "
        + " | ".join(label.capitalize() for label in EXPECTED_LABELS)
        + " | Years |",
        "| --- | ---: | " + "---: | " * len(EXPECTED_LABELS) + "---: |",
    ]
    for dataset in dict.fromkeys(check.dataset for check in checks):
        mine = [check for check in checks if check.dataset == dataset]
        labels = Counter(check.label for check in mine)
        lines.append(
            f"| {DATASET_NAMES.get(dataset, dataset)} | {len(mine)} | "
            + " | ".join(_part(labels[label], len(mine)) for label in EXPECTED_LABELS)
            + f" | {sum(check.year for check in mine)} |"
        )
    lines += [
        "",
        (
            "With samples this small, the shares are rough: the share right is "
            "about the most any system can score by the strict score on that "
            "dataset."
        ),
    ]
    return lines


def _dataset_section(
    dataset: str,
    split: str,
    models: Mapping[str, Mapping[str, LoadedAnswerRun]],
    summaries: Mapping[str, Mapping[str, AnswerSummary]],
) -> list[str]:
    name = DATASET_NAMES.get(dataset, dataset)
    lines = ["", f"## {name} {split}"]
    for model, named in _ordered_models(models):
        lines += _model_section(model, named, summaries[model])
    others = [model for model, _ in _ordered_models(models) if model != INSTRUCT_MODEL]
    if INSTRUCT_MODEL in models and others:
        lines += [
            "",
            f"### Models compared with {INSTRUCT_MODEL}",
            "",
            (
                "Each change is the model minus the instruct model on the same run, "
                "in points. Better and worse: right by the strict score with one "
                "model only."
            ),
            "",
            (
                "| Model | Run | Questions | Better | Worse | Strict | Number Match | "
                "p95 | Instruct p95 |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for model in others:
            for run_name, run in _ordered_runs(models[model]):
                base = models[INSTRUCT_MODEL].get(run_name)
                comparison = compare(run, base) if base else None
                if comparison:
                    lines.append(_comparison_row(model, run_name, comparison))
    return lines


def _model_section(
    model: str,
    named: Mapping[str, LoadedAnswerRun],
    summaries: Mapping[str, AnswerSummary],
) -> list[str]:
    lines = [
        "",
        f"### {model}",
        "",
        _machine([run.info for run in named.values()]),
        "",
        (
            "| Run | Questions | Strict | Number Match | Not found | Sources only | "
            "Error | No number | Cut PDFs | p50 | p95 |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, summary in _ordered_runs(summaries):
        if name == "hidden-pdf":
            continue
        lines.append(
            f"| {name} | {_questions(summary)} | {_value(summary.strict)} | "
            f"{_value(summary.number_match)} | {summary.not_found.mean:.1%} | "
            f"{summary.sources_only:,} | {summary.errors:,} | "
            f"{summary.no_number:,} | "
            + ("–" if summary.cut is None else f"{summary.cut:,}")
            + f" | {summary.p50:.1f} s | {summary.p95:.1f} s |"
        )
    if "hidden-pdf" in summaries:
        hidden = summaries["hidden-pdf"]
        lines += [
            "",
            (
                'With the question\'s PDF hidden, "not found" is the right answer. '
                "An answer that matches the expected one may come from another "
                "PDF of the same report; step 20.5 checks them by hand."
            ),
            "",
            (
                "| Questions | Not found | Sources only | Error | Answered | "
                "Answered and matching | p50 | p95 |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| {_questions(hidden)} | {_value(hidden.not_found)} | "
                f"{hidden.sources_only:,} | {hidden.errors:,} | {hidden.answered:,} | "
                f"{hidden.answered_right:,} | {hidden.p50:.1f} s | {hidden.p95:.1f} s |"
            ),
        ]
    compared = [
        (each, comparison)
        for each in ANSWER_RUNS
        if each.compared_with
        and each.name in named
        and each.compared_with in named
        and (comparison := compare(named[each.name], named[each.compared_with]))
    ]
    if compared:
        lines += [
            "",
            (
                "Each change is the run minus the run it is compared with, in "
                "points. Better and worse: right by the strict score in one of the "
                "two runs only."
            ),
            "",
            (
                "| Run | Compared with | Questions | Better | Worse | Strict | "
                "Number Match | p95 | Compared p95 |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *(
                _comparison_row(each.name, each.compared_with or "", comparison)
                for each, comparison in compared
            ),
        ]
    traced = [name for name in TRACED_RUNS if name in named]
    if traced:
        lines += [
            "",
            (
                "Where wrong answers come from, by the strict score: the LLM if "
                "the dataset's text gives a wrong answer too; else the parser if "
                "our parsed text does; else search. Untraced: not answered with "
                "both texts. Other: right with search, though wrong with one of the "
                "texts."
            ),
            "",
            "| Run | Wrong | LLM | Parser | Search | Untraced | Other |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in traced:
            found = error_sources(
                named[name], named.get("dataset-text"), named.get("parsed-text")
            )
            lines.append(
                f"| {name} | {found.wrong:,} | {_part(found.llm, found.wrong)} | "
                f"{_part(found.parser, found.wrong)} | "
                f"{_part(found.search, found.wrong)} | {found.untraced:,} | "
                f"{found.other:,} |"
            )
    return lines


def _comparison_row(name: str, other: str, comparison: AnswerComparison) -> str:
    return (
        f"| {name} | {other} | {comparison.questions:,} | {comparison.better:,} | "
        f"{comparison.worse:,} | {_change(comparison.strict)} | "
        f"{_change(comparison.number_match)} | {comparison.p95:.1f} s | "
        f"{comparison.other_p95:.1f} s |"
    )


def _ordered_models(models: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """The instruct model first, then the others by name."""
    return sorted(models.items(), key=lambda item: (item[0] != INSTRUCT_MODEL, item[0]))


def _ordered_runs(named: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """The runs in ANSWER_RUNS' order."""
    return [(each.name, named[each.name]) for each in ANSWER_RUNS if each.name in named]


def _left_out(runs: Mapping[str, Mapping[str, Mapping[str, LoadedAnswerRun]]]) -> str:
    counts = []
    for dataset, models in runs.items():
        left_out = {
            question
            for named in models.values()
            for run in named.values()
            for question in run.info.left_out
        }
        counts.append(f"{DATASET_NAMES.get(dataset, dataset)} {len(left_out):,}")
    if not counts:
        return "No runs yet."
    return "Left out as yes/no questions or dates: " + ", ".join(counts) + "."


def _machine(infos: Sequence[AnswerRunInfo]) -> str:
    """Where and with what the runs answered: every different value."""

    def distinct(values: Iterable[str]) -> str:
        return ", ".join(dict.fromkeys(values))

    llms = distinct(
        f"{info.model.get('id', info.llm.model)} at temperature "
        f"{info.llm.temperature:g} with {info.llm.context_tokens:,} tokens of context"
        for info in infos
    )
    tei = distinct(_service(info.tei) for info in infos if info.tei)
    rerankers = distinct(_service(info.reranker) for info in infos if info.reranker)
    commits = distinct(
        (info.commit or "no git")[:12]
        + (" with uncommitted changes" if info.uncommitted_changes else "")
        for info in infos
    )
    started = min(info.started for info in infos)
    finished = [info.finished for info in infos if info.finished]
    end = (
        f"to {max(finished):%Y-%m-%d %H:%M} UTC"
        if len(finished) == len(infos)
        else "not finished"
    )
    return (
        f"Answered on {distinct(info.host for info in infos)} by {llms}, "
        + (f"TEI {tei}, " if tei else "")
        + (f"reranker {rerankers}, " if rerankers else "")
        + f"commit {commits}, from {started:%Y-%m-%d %H:%M} UTC {end}."
    )


def _service(info: Mapping[str, Any]) -> str:
    """A TEI service's model, version and number format, from its /info."""
    return (
        f"{info.get('model_id', '?')} {info.get('version', '?')} "
        f"({info.get('model_dtype', '?')})"
    )


def _questions(summary: AnswerSummary) -> str:
    if summary.questions < summary.asked:
        return f"{summary.questions:,} of {summary.asked:,}"
    return f"{summary.questions:,}"


def _part(count: int, total: int) -> str:
    return f"{count:,} ({count / total:.0%})" if total else f"{count:,}"


def _value(value: Interval) -> str:
    return f"{value.mean:.1%} ({value.low:.1%}–{value.high:.1%})"


def _change(change: Interval) -> str:
    return (
        f"{100 * change.mean:+.1f} ({100 * change.low:+.1f} to "
        f"{100 * change.high:+.1f})"
    )
