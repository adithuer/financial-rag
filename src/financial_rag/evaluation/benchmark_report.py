"""A report on the downloaded benchmark data: what it holds and where splits overlap."""

from collections import Counter, defaultdict
from collections.abc import Callable

from financial_rag.evaluation.benchmarks import (
    FINANCEBENCH,
    FINQA,
    HF_DATASETS,
    SPLITS,
    ExpectedTable,
    FinqaMismatch,
    Question,
)


def benchmark_report(
    questions: dict[str, list[Question]],
    hashes: dict[str, dict[str, str]],
    mismatches: list[FinqaMismatch],
    tables: list[ExpectedTable],
) -> str:
    """Markdown from loaded data.

    questions and hashes are keyed by dataset name; hashes holds each dataset's
    hash list (path below benchmarks_root -> SHA-256).
    """
    lines = ["# Benchmark data", "", "## Sources", ""]
    lines += ["| Source | Commit |", "| --- | --- |"]
    lines += [f"| {d.repo_id} (Hugging Face) | `{d.revision}` |" for d in HF_DATASETS]
    lines += [f"| {r.name} (GitHub) | `{r.revision}` |" for r in (FINQA, FINANCEBENCH)]

    lines += ["", "## Questions and PDFs", ""]
    lines += [
        (
            "| Dataset | train | dev | test | Files | Different contents "
            "| Contents without a question |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, dataset_questions in questions.items():
        per_split: Counter[str] = Counter(q.split for q in dataset_questions)
        contents = set(hashes[name].values())
        unused = contents - {q.pdf_sha256 for q in dataset_questions}
        counts = [per_split[split] for split in SPLITS]
        counts += [len(hashes[name]), len(contents), len(unused)]
        lines.append(f"| {name} | " + " | ".join(f"{n:,}" for n in counts) + " |")
    total = sum(len(q) for q in questions.values())
    lines += [
        "",
        (
            f"All {total:,} questions have their PDF: each loader stops when one is "
            "missing. Identical files are registered once, by their SHA-256."
        ),
    ]

    lines += ["", "## FinQA labels", ""]
    lines.append(
        f"{len(mismatches)} questions whose FinQA entry has another file or answer. "
        "They have no evidence; check them by hand before using them."
    )
    if mismatches:
        lines += [
            "",
            (
                "| Question | T²-RAGBench file | FinQA file "
                "| T²-RAGBench answer | FinQA answer |"
            ),
            "| --- | --- | --- | ---: | ---: |",
        ]
        lines += [
            f"| {m.id} | {m.t2_pdf} | {m.finqa_pdf} | {m.t2_answer} | {m.finqa_answer} |"
            for m in mismatches
        ]

    lines += ["", "## PDFs used in more than one split", ""]
    for name, dataset_questions in questions.items():
        lines += shared_pdfs(name, dataset_questions, hashes[name])

    lines += ["## Companies in more than one split", ""]
    for name, dataset_questions in questions.items():
        shared = sorted(shared_by_splits(dataset_questions, lambda q: q.company))
        companies = len({q.company for q in dataset_questions})
        found = ", ".join(shared) if shared else "none"
        lines.append(f"- **{name}** ({len(shared)} of {companies}): {found}")

    tags = Counter(tag for table in tables for tag in table.tags)
    lines += [
        "",
        "## ParseBench",
        "",
        f"{len(tables)} tables ("
        + ", ".join(f"{n} {tag}" for tag, n in sorted(tags.items()))
        + "); every PDF is present.",
    ]
    return "\n".join(lines) + "\n"


def shared_pdfs(
    name: str, questions: list[Question], hashes: dict[str, str]
) -> list[str]:
    """The section of one dataset: PDFs, by content, used in several splits."""
    shared = shared_by_splits(questions, lambda q: q.pdf_sha256)
    if not shared:
        return [f"### {name}: none", ""]
    files = defaultdict(list)
    for path, value in sorted(hashes.items()):
        files[value].append(path)
    combinations = Counter(splits for splits in shared.values())
    lines = [f"### {name}: {len(shared)}", ""]
    lines += [
        "- " + "+".join(splits) + f": {n}"
        for splits, n in sorted(combinations.items(), key=lambda item: item[0])
    ]
    lines += ["", "| SHA-256 | Used by | Files |", "| --- | --- | --- |"]
    lines += [
        f"| `{value[:12]}` | {'+'.join(splits)} | {', '.join(files[value])} |"
        for value, splits in sorted(shared.items(), key=lambda item: (item[1], item[0]))
    ]
    return [*lines, ""]


def shared_by_splits(
    questions: list[Question], key: Callable[[Question], str]
) -> dict[str, tuple[str, ...]]:
    """Each key used by questions of several splits -> those splits, in SPLITS order."""
    splits: dict[str, set[str]] = defaultdict(set)
    for question in questions:
        splits[key(question)].add(question.split)
    return {
        value: tuple(split for split in SPLITS if split in found)
        for value, found in splits.items()
        if len(found) > 1
    }


def summary(name: str, questions: list[Question]) -> str:
    """One line per dataset for the terminal."""
    per_split: Counter[str] = Counter(q.split for q in questions)
    splits = ", ".join(f"{split} {per_split[split]:,}" for split in SPLITS)
    shared = len(shared_by_splits(questions, lambda q: q.pdf_sha256))
    return (
        f"{name}: {len(questions):,} questions ({splits}), "
        f"{shared} PDFs used in more than one split"
    )
