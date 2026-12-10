"""The judge report: FinanceBench's answers per run, each judge against the
user's labels, and the results per run by judge.

Judges' scores are shown only once every drawn answer is labelled, so the
labels are set before any judge's score is seen. A request without a verdict
counts as the failing label (decisions.md, 2026-12-09).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from financial_rag.evaluation.answers import AnswerResult, financebench_number
from financial_rag.evaluation.answers_report import LoadedAnswerRun
from financial_rag.evaluation.jobs import JOB, RUN, JobInfo, RunInfo
from financial_rag.evaluation.judge import (
    HAS_SOURCES,
    JUDGED_RUNS,
    LABELS,
    Judged,
    LabelEntry,
    Rule,
    read_judge_job,
)
from financial_rag.evaluation.stats import (
    Interval,
    interval,
    kappa_interval,
    percentile,
)

NO_VERDICT = "no verdict"


@dataclass(frozen=True)
class JudgeJob:
    """A judge's job next to the answers; run is None until it has run."""

    judge: str
    folder: Path
    run: RunInfo | None
    judged: list[Judged]

    def verdicts(self, rule: Rule) -> dict[tuple[str, str], str]:
        """(run, question id) -> the verdict, or the rule's failing label for
        a request without one."""
        failing = LABELS[rule][1]
        return {
            (j.run, j.id): j.verdict or failing for j in self.judged if j.rule == rule
        }


def read_judge_jobs(folder: Path) -> list[JudgeJob]:
    """Every judge job below an answer model's folder, by folder name."""
    jobs = []
    for job_folder in sorted(folder.glob("judge-*")):
        job = JobInfo.model_validate_json((job_folder / JOB).read_text("utf-8"))
        if (job_folder / RUN).is_file():
            run, judged = read_judge_job(job_folder)
            jobs.append(JudgeJob(job.model, job_folder, run, judged))
        else:
            jobs.append(JudgeJob(job.model, job_folder, None, []))
    return jobs


def check_labels(
    entries: Sequence[LabelEntry], runs: Mapping[str, LoadedAnswerRun]
) -> None:
    """Raises ValueError if a labelled answer isn't the one in its run's
    results any more, as when the run was answered again."""
    results = {
        (name, result.id): result
        for name, run in runs.items()
        for result in run.results
    }
    stale = [
        entry.key
        for entry in entries
        if (found := results.get((entry.run, entry.key.split("/", 1)[1]))) is None
        or (found.text, found.unit, found.formula)
        != (entry.answer, entry.unit, entry.formula)
    ]
    if stale:
        raise ValueError(
            "Labelled answers not in the results as labelled: " + ", ".join(stale)
        )


def labels_complete(entries: Sequence[LabelEntry]) -> bool:
    """Whether every entry has its correct label, and every entry with sources
    its supported label."""
    return bool(entries) and all(
        entry.correct is not None
        and (entry.supported is not None or not HAS_SOURCES[entry.run])
        for entry in entries
    )


@dataclass(frozen=True)
class Agreement:
    """A judge against the user's labels for one rule."""

    labelled: int
    kappa: Interval | None
    # Resamples whose kappa was undefined.
    skipped: int
    agreement: float
    # (user's label, judge's verdict or NO_VERDICT) -> answers.
    matrix: dict[tuple[str, str], int]
    no_verdict: int
    # Seconds per request over all of the rule's requests; None without times.
    p50: float | None
    p95: float | None


def agreement(
    job: JudgeJob,
    rule: Rule,
    entries: Sequence[LabelEntry],
    companies: Mapping[str, str],
) -> Agreement:
    """The judge's verdicts against the labels of `rule`; companies maps an
    entry's key to its company, which the bootstrap draws."""
    raw = {(j.run, j.id): j.verdict for j in job.judged if j.rule == rule}
    verdicts = job.verdicts(rule)
    labelled = [entry for entry in entries if getattr(entry, rule) is not None]
    pairs: list[tuple[str, str]] = []
    keys: list[str] = []
    matrix: dict[tuple[str, str], int] = {}
    for entry in labelled:
        label = getattr(entry, rule)
        place = (entry.run, entry.key.split("/", 1)[1])
        pairs.append((label, verdicts[place]))
        keys.append(entry.key)
        cell = (label, raw[place] or NO_VERDICT)
        matrix[cell] = matrix.get(cell, 0) + 1
    kappa, skipped = kappa_interval(pairs, [companies[key] for key in keys])
    seconds = [
        j.seconds for j in job.judged if j.rule == rule and j.seconds is not None
    ]
    return Agreement(
        labelled=len(pairs),
        kappa=kappa,
        skipped=skipped,
        agreement=sum(a == b for a, b in pairs) / len(pairs) if pairs else 0.0,
        matrix=matrix,
        no_verdict=sum(
            n for (_, verdict), n in matrix.items() if verdict == NO_VERDICT
        ),
        p50=percentile(seconds, 50) if seconds else None,
        p95=percentile(seconds, 95) if seconds else None,
    )


@dataclass(frozen=True)
class RunCounts:
    """What a run's answers were, as code sees them."""

    questions: int
    numbers: int
    numbers_right: int
    text: int
    not_found: int
    sources_only: int
    errors: int


def run_counts(results: Sequence[AnswerResult]) -> RunCounts:
    def count(kind: str) -> int:
        return sum(result.kind == kind for result in results)

    numeric = [r for r in results if financebench_number(r.expected) is not None]
    return RunCounts(
        questions=len(results),
        numbers=len(numeric),
        numbers_right=sum(r.strict for r in numeric),
        text=sum(r.scored == "text" for r in results),
        not_found=count("not_found"),
        sources_only=count("sources_only") + count("ask_company"),
        errors=count("error"),
    )


def right(
    result: AnswerResult, verdicts: Mapping[tuple[str, str], str], run: str
) -> bool:
    """Whether a question was answered right: a number by the strict score, a
    text answer by the judge's correct verdict; no answer is wrong."""
    if result.scored == "text":
        return verdicts[(run, result.id)] == "correct"
    return result.strict


@dataclass(frozen=True)
class JudgedRun:
    """A run's results with one judge."""

    text_correct: int
    text_supported: int | None
    overall: Interval


def judged_run(job: JudgeJob, run: str, results: Sequence[AnswerResult]) -> JudgedRun:
    correct = job.verdicts("correct")
    supported = job.verdicts("supported")
    text = [r for r in results if r.scored == "text"]
    return JudgedRun(
        text_correct=sum(correct[(run, r.id)] == "correct" for r in text),
        text_supported=(
            sum(supported[(run, r.id)] == "supported" for r in text)
            if HAS_SOURCES[run]
            else None
        ),
        overall=interval(
            [float(right(r, correct, run)) for r in results],
            [r.company for r in results],
        ),
    )


@dataclass(frozen=True)
class RerankerChange:
    """search-reranker minus search, paired by question, with one judge."""

    questions: int
    better: int
    worse: int
    overall: Interval


def reranker_change(
    job: JudgeJob, runs: Mapping[str, LoadedAnswerRun]
) -> RerankerChange | None:
    correct = job.verdicts("correct")
    without = {r.id: r for r in runs["search"].results}
    pairs = [
        (r, without[r.id]) for r in runs["search-reranker"].results if r.id in without
    ]
    if not pairs:
        return None
    mine = [right(r, correct, "search-reranker") for r, _ in pairs]
    its = [right(o, correct, "search") for _, o in pairs]
    return RerankerChange(
        questions=len(pairs),
        better=sum(a and not b for a, b in zip(mine, its, strict=True)),
        worse=sum(b and not a for a, b in zip(mine, its, strict=True)),
        overall=interval(
            [float(a) - float(b) for a, b in zip(mine, its, strict=True)],
            [r.company for r, _ in pairs],
        ),
    )


def judge_report(
    split: str,
    model: str,
    runs: Mapping[str, LoadedAnswerRun],
    jobs: Sequence[JudgeJob],
    entries: Sequence[LabelEntry] | None,
) -> str:
    """The report in Markdown. entries is None without a labelling file. On
    dev, judges' scores appear only if every entry is labelled; on test, which
    has no labels, the results per run by judge appear without them."""
    lines = [
        f"# Judge evaluation: FinanceBench, {split}",
        "",
        (
            f"Answers of `{model}`; numbers are scored by code (step 20's strict "
            "score), text answers by each judge. A request without a verdict counts "
            "as incorrect or unsupported."
        ),
        "",
        "## Answers per run",
        "",
        (
            "| Run | Questions | Numbers | Numbers right | Text answers | Not found "
            "| Sources only | Errors |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in JUDGED_RUNS:
        if name not in runs:
            lines.append(f"| {name} | not run | | | | | | |")
            continue
        c = run_counts(runs[name].results)
        lines.append(
            f"| {name} | {c.questions} | {c.numbers} | {c.numbers_right} | {c.text} "
            f"| {c.not_found} | {c.sources_only} | {c.errors} |"
        )
    lines += ["", "## Judges", ""]
    if not jobs:
        lines.append("No judge job yet.")
    else:
        lines += [
            "| Judge | Served as | Revision | Precision | GPU | Requests | No verdict |",
            "| --- | --- | --- | --- | --- | ---: | ---: |",
        ]
        for job in jobs:
            if job.run is None:
                lines.append(f"| `{job.judge}` | not run | | | | | |")
                continue
            missing = sum(j.verdict is None for j in job.judged)
            lines.append(
                f"| `{job.judge}` | `{job.run.model}` | {job.run.model_revision} "
                f"| {job.run.precision} | {job.run.gpu} | {len(job.judged)} "
                f"| {missing} |"
            )
    run_jobs = [job for job in jobs if job.run]
    if split == "test":
        lines += [
            "",
            "Judges are checked against labels on dev only; test has none.",
            *_results(runs, run_jobs),
        ]
        return "\n".join(lines) + "\n"
    lines += ["", "## Labels", ""]
    complete = entries is not None and labels_complete(entries)
    if entries is None:
        lines.append(
            "No labelling file yet. Judges' scores are shown once every drawn "
            "answer is labelled."
        )
    elif not complete:
        with_sources = [e for e in entries if HAS_SOURCES[e.run]]
        lines.append(
            f"Labelled: {sum(e.correct is not None for e in entries)} of "
            f"{len(entries)} for correct, "
            f"{sum(e.supported is not None for e in with_sources)} of "
            f"{len(with_sources)} for supported. Judges' scores are shown once "
            "every drawn answer is labelled."
        )
    else:
        assert entries is not None
        lines += [*_agreement(entries, runs, run_jobs), *_results(runs, run_jobs)]
    return "\n".join(lines) + "\n"


def _agreement(
    entries: Sequence[LabelEntry],
    runs: Mapping[str, LoadedAnswerRun],
    jobs: Sequence[JudgeJob],
) -> list[str]:
    """The label counts and each judge against the labels."""
    companies = {
        f"{name}/{result.id}": result.company
        for name, run in runs.items()
        for result in run.results
    }
    lines = [_label_counts(entries), "", "## Judges against your labels", ""]
    lines.append(
        "One person labelled, so how well two people agree isn't known. With "
        "about 50 labels, kappa is uncertain by roughly ±0.2; its interval "
        "draws whole companies, and resamples with one label only are skipped."
    )
    for rule in ("correct", "supported"):
        found = {job.judge: agreement(job, rule, entries, companies) for job in jobs}
        lines += [
            "",
            f"### {rule}",
            "",
            (
                "| Judge | Labelled | Kappa (95%) | Agreement | No verdict "
                "| s/request p50 | p95 |"
            ),
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
        for judge, a in found.items():
            kappa = (
                f"{a.kappa.mean:.2f} ({a.kappa.low:.2f} to {a.kappa.high:.2f})"
                if a.kappa
                else "undefined"
            )
            if a.skipped:
                kappa += f", {a.skipped:,} skipped"
            lines.append(
                f"| `{judge}` | {a.labelled} | {kappa} | {a.agreement:.0%} "
                f"| {a.no_verdict} | {_seconds(a.p50)} | {_seconds(a.p95)} |"
            )
        for judge, a in found.items():
            lines += ["", f"Your label against `{judge}`:", ""]
            columns = [*LABELS[rule], NO_VERDICT]
            lines += [
                "| Yours | " + " | ".join(columns) + " |",
                "| --- |" + " ---: |" * len(columns),
            ]
            for label in LABELS[rule]:
                cells = " | ".join(str(a.matrix.get((label, c), 0)) for c in columns)
                lines.append(f"| {label} | {cells} |")
    return lines


def _results(
    runs: Mapping[str, LoadedAnswerRun], jobs: Sequence[JudgeJob]
) -> list[str]:
    """Each judge's results per run, and the reranker's change."""
    lines = ["", "## Results per run by judge", ""]
    lines.append(
        "Overall: questions answered right, numbers by the strict score and text "
        "by the judge, with intervals that draw whole companies."
    )
    for job in jobs:
        lines += [
            "",
            f"### `{job.judge}`",
            "",
            "| Run | Numbers right | Text correct | Text supported | Overall (95%) |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for name in JUDGED_RUNS:
            results = runs[name].results
            c = run_counts(results)
            r = judged_run(job, name, results)
            supported = (
                "–" if r.text_supported is None else f"{r.text_supported} of {c.text}"
            )
            lines.append(
                f"| {name} | {c.numbers_right} of {c.numbers} | {r.text_correct} of "
                f"{c.text} | {supported} | {_value(r.overall)} |"
            )
        change = reranker_change(job, runs)
        if change:
            lines += [
                "",
                (
                    f"Reranker, search-reranker minus search on {change.questions} "
                    f"questions: {_points(change.overall)} points overall; "
                    f"{change.better} better, {change.worse} worse."
                ),
            ]
    return lines


def _label_counts(entries: Sequence[LabelEntry]) -> str:
    def count(rule: Rule, label: str) -> int:
        return sum(getattr(entry, rule) == label for entry in entries)

    return (
        f"All {len(entries)} drawn answers labelled: correct {count('correct', 'correct')}, "
        f"incorrect {count('correct', 'incorrect')}; supported "
        f"{count('supported', 'supported')}, unsupported "
        f"{count('supported', 'unsupported')}."
    )


def _value(value: Interval) -> str:
    return f"{value.mean:.1%} ({value.low:.1%}–{value.high:.1%})"


def _points(change: Interval) -> str:
    return (
        f"{100 * change.mean:+.1f} ({100 * change.low:+.1f} to "
        f"{100 * change.high:+.1f})"
    )


def _seconds(value: float | None) -> str:
    return "–" if value is None else f"{value:.1f}"
