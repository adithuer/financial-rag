"""Step 23's report: query_metrics, check_each_company and the agent on the
questions about all companies, scored against the SEC's values."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from financial_rag.evaluation.all_companies import (
    OUTCOMES,
    QUESTIONS,
    RUNS,
    SEC_LABELS,
    AllCompaniesResult,
    AllCompaniesRunInfo,
    CompanyLine,
    SecCheck,
    score,
    value_correct,
)
from financial_rag.query.tools.metrics import millions

METHODS = ("reported", "calculated", "parent")


@dataclass(frozen=True)
class LoadedRun:
    info: AllCompaniesRunInfo
    results: list[AllCompaniesResult]


def read_all_companies_runs(folder: Path) -> dict[str, dict[str, LoadedRun]]:
    """Every model's runs in an all_companies/<split> folder: model -> run
    name -> run, in RUNS' order. A run's files are written when it finishes,
    so every run found is complete."""
    models: dict[str, dict[str, LoadedRun]] = {}
    for info_file in sorted(folder.glob("*/*.json")):
        info = AllCompaniesRunInfo.model_validate_json(
            info_file.read_text(encoding="utf-8")
        )
        lines_file = info_file.with_suffix(".jsonl")
        results = []
        for n, line in enumerate(
            lines_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            try:
                results.append(AllCompaniesResult.model_validate_json(line))
            except ValidationError:
                raise ValueError(f"{lines_file}, line {n}: not a result") from None
        models.setdefault(info.llm.model, {})[info.run] = LoadedRun(info, results)
    return {
        model: {name: runs[name] for name in RUNS if name in runs}
        for model, runs in models.items()
    }


def all_companies_report(
    split: str,
    runs: Mapping[str, Mapping[str, LoadedRun]],
    checks: Sequence[SecCheck] = (),
) -> str:
    """Markdown: the SEC values checked by hand, then for each model the
    setup, the expected answers, each run's scores and cost, the agent's
    choices, how total equity was found, and the companies where a run
    differs from the SEC."""
    lines = [
        f"# Questions about all companies: {split}",
        "",
        (
            "Eight questions about fiscal year 2022, answered within the split's "
            "companies; the SEC's 10-K values are the expected answers. "
            "Precision and recall count the matches over the companies the SEC "
            "says match or don't; a company a run couldn't read (no data, not "
            "found, no report, no answer) is a missed match, never a correct "
            "no. A value is correct within 1 million USD or 0.1% of the SEC's, "
            "whichever is larger. Few companies, so no intervals: each figure "
            "shows its counts."
        ),
    ]
    lines += _checks(checks)
    if not runs:
        lines += ["", "No runs yet."]
    for model, named in sorted(runs.items()):
        if named:
            lines += _section(model, named)
    return "\n".join(lines) + "\n"


def _section(model: str, named: Mapping[str, LoadedRun]) -> list[str]:
    first = next(iter(named.values()))
    info = first.info
    commit = info.commit or "unknown"
    if info.uncommitted_changes:
        commit += " with uncommitted changes"
    lines = [
        "",
        f"## {model}",
        "",
        (
            f"Database {info.database}, commit {commit}, host {info.host}, "
            f"{len(info.companies)} companies."
        ),
        "",
    ]
    lines += [
        f"- {name}: {run.info.started:%Y-%m-%d %H:%M} to "
        f"{run.info.finished:%Y-%m-%d %H:%M} UTC"
        for name, run in named.items()
    ]
    lines += _expected(first.results)
    lines += _scores(named)
    lines += _by_question(named)
    if "agent" in named:
        lines += _agent(named["agent"].results)
    if "query-metrics" in named:
        lines += _methods(named["query-metrics"].results)
    lines += _differences(named)
    return lines


def _expected(results: Sequence[AllCompaniesResult]) -> list[str]:
    lines = [
        "",
        "### Expected answers",
        "",
        "| Question | Match | No match | No value | Unclear |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        counts = Counter(line.expected for line in result.companies)
        lines.append(
            f"| {result.question} | {counts['match']} | {counts['no_match']} | "
            f"{counts['no_value']} | {counts['unclear']} |"
        )
    return lines


def _ratio(part: int, whole: int) -> str:
    if not whole:
        return "– (0/0)"
    return f"{part / whole:.2f} ({part}/{whole})"


def _scores(named: Mapping[str, LoadedRun]) -> list[str]:
    lines = [
        "",
        "### Scores and cost",
        "",
        (
            "| Run | Precision | Recall | Correct values | Missing | Matches "
            "without expected answer | Listed outside or twice | LLM calls | "
            "Input tokens | Output tokens | Seconds |"
        ),
        "| --- " + "| ---: " * 10 + "|",
    ]
    loaded = None
    for name, run in named.items():
        results = run.results
        scored = score(r for result in results for r in result.company_results())
        missing = ", ".join(
            f"{group} {count}" for group, count in sorted(scored.missing.items())
        )
        load = run.info.load or {}
        calls = sum(result.llm_calls for result in results) + load.get("llm_calls", 0)
        seconds = sum(result.seconds for result in results) + load.get("seconds", 0)
        if load:
            loaded = (load.get("llm_calls", 0), load.get("seconds", 0))
        asked = len(results) or 1
        outside = sum(len(result.outside) for result in results)
        lines.append(
            f"| {name} | "
            f"{_ratio(scored.true_positives, scored.true_positives + scored.false_positives)} | "
            f"{_ratio(scored.true_positives, scored.true_positives + scored.false_negatives)} | "
            f"{_ratio(scored.values_correct, scored.values_compared)} | "
            f"{missing or '0'} | {scored.matches_without_expected} | {outside} | "
            f"{calls:,} ({calls / asked:,.1f}/question) | "
            f"{_tokens(results, 'input_tokens')} | "
            f"{_tokens(results, 'output_tokens')} | "
            f"{seconds:,.0f} ({seconds / asked:,.1f}/question) |"
        )  # fmt: skip
    if loaded:
        lines += [
            "",
            (
                f"query-metrics includes `metrics load`: {loaded[0]:,} LLM calls "
                f"and {loaded[1]:,.0f} seconds; the load doesn't count tokens."
            ),
        ]
    return lines


def _tokens(results: Sequence[AllCompaniesResult], field: str) -> str:
    counts = [getattr(result, field) for result in results]
    if any(count is None for count in counts):
        return "–"
    return f"{sum(counts):,}"


def _by_question(named: Mapping[str, LoadedRun]) -> list[str]:
    lines = [
        "",
        "### Per question: precision, recall",
        "",
        "| Question | " + " | ".join(named) + " |",
        "| --- " + "| --- " * len(named) + "|",
    ]
    for question in QUESTIONS:
        cells = []
        for run in named.values():
            results = [r for r in run.results if r.question == question.id]
            scored = score(c for result in results for c in result.company_results())
            tp = scored.true_positives
            cells.append(
                f"{_ratio(tp, tp + scored.false_positives)}, "
                f"{_ratio(tp, tp + scored.false_negatives)}"
            )
        lines.append(f"| {question.id} | " + " | ".join(cells) + " |")
    return lines


def _agent(results: Sequence[AllCompaniesResult]) -> list[str]:
    correct = sum(result.arguments_correct is True for result in results)
    lines = [
        "",
        "### The agent's choices",
        "",
        f"Correct arguments: {correct} of {len(results)}.",
        "",
        "| Question | Tool | Correct | Arguments | Kind |",
        "| --- | --- | --- | --- | --- |",
    ]
    for result in results:
        arguments = result.arguments or {}
        shown = ", ".join(f"{key}={value}" for key, value in arguments.items()) or "–"
        mark = {True: "yes", False: "no", None: "–"}[result.arguments_correct]
        lines.append(
            f"| {result.question} | {result.tool or '–'} | {mark} | {shown} | "
            f"{result.kind} |"
        )
    return lines


def _methods(results: Sequence[AllCompaniesResult]) -> list[str]:
    """Total equity's method, PDF against SEC, once per company."""
    seen: dict[str, CompanyLine] = {}
    for result in results:
        if (result.arguments or {}).get("metric") != "equity_total":
            continue
        for line in result.companies:
            seen.setdefault(line.company, line)
    if not seen:
        return []
    kinds = (*METHODS, None)
    counts = Counter((line.method, line.expected_method) for line in seen.values())
    lines = [
        "",
        "### How total equity was found",
        "",
        "Rows: query-metrics from the PDF; columns: the SEC; – for no value.",
        "",
        "| PDF \\ SEC | " + " | ".join(kind or "–" for kind in kinds) + " |",
        "| --- " + "| ---: " * len(kinds) + "|",
    ]
    for pdf in kinds:
        lines.append(
            f"| {pdf or '–'} | "
            + " | ".join(str(counts[pdf, sec]) for sec in kinds)
            + " |"
        )
    wrong = [
        line
        for line in seen.values()
        if line.method == "parent"
        and line.expected_value is not None
        and line.value is not None
        and not value_correct(line.expected_value, line.value, line.currency)
    ]
    if wrong:
        lines += [
            "",
            "Taken as shareholders' equity, but the SEC's total differs:",
            "",
        ]
        for line in wrong:
            assert line.expected_value is not None
            lines.append(
                f"- {line.company}: {_shown(line)} against the SEC's "
                f"{millions(line.expected_value)} ({line.expected_method})"
            )
    return lines


def _differs(line: CompanyLine) -> bool:
    outcome = OUTCOMES[line.group]
    if line.expected in ("match", "no_match") and outcome != line.expected:
        return True
    if line.expected in ("no_value", "unclear") and outcome == "match":
        return True
    return (
        line.expected_value is not None
        and line.value is not None
        and not value_correct(line.expected_value, line.value, line.currency)
    )


def _shown(line: CompanyLine) -> str:
    if line.value is None:
        return line.group
    unit = "" if line.currency == "USD" else f" {line.currency}"
    return f"{line.group} {millions(line.value)}{unit}"


def _differences(named: Mapping[str, LoadedRun]) -> list[str]:
    """Each company and question where a run differs from the SEC: a wrong
    group, a match the SEC can't confirm, or a wrong value."""
    order = {question.id: n for n, question in enumerate(QUESTIONS)}
    cells: dict[tuple[str, str], dict[str, CompanyLine]] = {}
    flagged: set[tuple[str, str]] = set()
    for name, run in named.items():
        for result in run.results:
            for line in result.companies:
                key = (line.company, result.question)
                cells.setdefault(key, {})[name] = line
                if _differs(line):
                    flagged.add(key)
    lines = [
        "",
        "### Differences from the SEC, for the hand check",
        "",
        "Values in millions of USD unless a currency is shown.",
        "",
    ]
    if not flagged:
        return [*lines, "None."]
    lines += [
        "| Company | Question | SEC | " + " | ".join(named) + " |",
        "| --- | --- | --- " + "| --- " * len(named) + "|",
    ]
    for company, question in sorted(flagged, key=lambda k: (k[0], order[k[1]])):
        runs = cells[company, question]
        some = next(iter(runs.values()))
        sec = some.expected + (
            f" {millions(some.expected_value)}"
            if some.expected_value is not None
            else ""
        )
        shown = [_shown(runs[name]) if name in runs else "–" for name in named]
        lines.append(f"| {company} | {question} | {sec} | " + " | ".join(shown) + " |")
    return lines


def _checks(checks: Sequence[SecCheck]) -> list[str]:
    """The SEC's values checked by hand against the 10-K PDFs."""
    lines = ["", "## Hand checks: expected values", ""]
    if not checks:
        return [*lines, "None yet."]
    counts = Counter(check.label for check in checks)
    lines += [
        (
            f"{len(checks)} of the SEC's values checked against the 10-K PDFs: "
            + ", ".join(f"{label} {counts[label]}" for label in SEC_LABELS)
            + "."
        ),
    ]
    other = [check for check in checks if check.label != "right"]
    if other:
        lines += ["", "Not right:", ""]
        for check in other:
            value = "none" if check.sec_value is None else millions(check.sec_value)
            printed = check.printed or "nothing"
            page = f", page {check.page}" if check.page else ""
            lines.append(
                f"- {check.company}, {check.metric}: {check.label}. SEC {value}, "
                f"PDF {printed}{page}. {check.reason}"
            )
    return lines
