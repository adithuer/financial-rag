"""The labelling file: which answers are drawn, how it is written and what
loading it accepts."""

from pathlib import Path

import pytest
import yaml

from financial_rag.evaluation.answers import AnswerResult, GivenSource, Scored
from financial_rag.evaluation.judge import (
    LABEL_COUNT,
    LabelEntry,
    draw_labels,
    label_header,
    load_labels,
    write_labels,
)


def result(id_: str, text: str = "It grew.", scored: Scored = "text") -> AnswerResult:
    return AnswerResult(
        id=id_,
        company="Acme",
        expected="Revenue grew.",
        kind="answer" if scored != "no answer" else "not_found",
        text=text,
        unit="",
        formula=None,
        value=None,
        number=None,
        sources=(
            GivenSource(
                id=1, chunk_id=7, file="acme.pdf", cited=True, text="| Revenue |\n| 5 |"
            ),
            GivenSource(id=2, chunk_id=8, file="acme.pdf", cited=False, text=None),
        ),
        cut=None,
        problems=(),
        seconds=1.0,
        scored=scored,
        strict=False,
        number_match=False,
    )


def questions(count: int) -> dict[str, str]:
    return {f"q{n:03}": f"Question {n}?" for n in range(count)}


def runs(count: int) -> dict[str, list[AnswerResult]]:
    """Each question answered differently in every run."""
    return {
        run: [result(id_, f"{run} answer to {id_}.") for id_ in questions(count)]
        for run in ("closed-book", "search", "search-reranker")
    }


def test_the_draw_is_the_same_every_time_and_takes_label_count() -> None:
    first, pool = draw_labels(runs(40), questions(40))
    again, _ = draw_labels(runs(40), questions(40))

    assert pool == 120
    assert len(first) == LABEL_COUNT
    assert [e.key for e in first] == [e.key for e in again]
    assert len({e.key for e in first}) == LABEL_COUNT
    entry = first[0]
    assert entry.question == questions(40)[entry.key.split("/")[1]]
    assert (entry.correct, entry.supported, entry.note) == (None, None, "")


def test_only_text_answers_are_drawn_and_a_repeated_answer_once() -> None:
    answered = {
        "closed-book": [result("q000", "Grew."), result("q001", scored="number")],
        # The same answer with the same cited source as without the reranker.
        "search": [result("q000", "It grew."), result("q002", scored="no answer")],
        "search-reranker": [result("q000", "It grew."), result("q003", "Fell.")],
    }

    drawn, pool = draw_labels(answered, questions(4))

    assert pool == 3
    assert sorted(e.key for e in drawn) == [
        "closed-book/q000",
        "search-reranker/q003",
        "search/q000",
    ]
    by_key = {e.key: e for e in drawn}
    # Only cited sources, with their text.
    assert [(s.id, s.text) for s in by_key["search/q000"].sources] == [
        (1, "| Revenue |\n| 5 |")
    ]


def test_writing_and_loading_gives_the_same_entries(tmp_path: Path) -> None:
    drawn, pool = draw_labels(runs(3), questions(3))
    file = tmp_path / "labels.yaml"

    write_labels(file, drawn, label_header("qwen3", ["a.jsonl"], len(drawn), pool))

    text = file.read_text(encoding="utf-8")
    assert text.startswith("# Answers of qwen3 to FinanceBench's text questions")
    assert "# - correct: the answer gives the expected answer's main fact" in text
    # Text with line breaks stays readable as a block.
    assert "text: |-\n" in text
    assert load_labels(file) == drawn


def test_an_existing_file_is_never_replaced(tmp_path: Path) -> None:
    file = tmp_path / "labels.yaml"
    file.write_text("my labels\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_labels(file, [], "")
    assert file.read_text(encoding="utf-8") == "my labels\n"


def labelled(key: str, **labels: str) -> dict[str, object]:
    return (
        LabelEntry(
            key=key,
            question="?",
            expected="Yes.",
            answer="Yes.",
            unit="",
            formula=None,
            sources=(),
        ).model_dump(mode="json")
        | labels
    )


def write(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    file = tmp_path / "labels.yaml"
    file.write_text(yaml.safe_dump(entries), encoding="utf-8")
    return file


def test_labels_load_complete_or_not(tmp_path: Path) -> None:
    file = write(
        tmp_path,
        [
            labelled("search/q1", correct="correct", supported="unsupported"),
            labelled("closed-book/q1", correct="incorrect"),
            labelled("search-reranker/q2"),
        ],
    )

    entries = load_labels(file)

    assert [(e.correct, e.supported) for e in entries] == [
        ("correct", "unsupported"),
        ("incorrect", None),
        (None, None),
    ]


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([labelled("search/q1", correct="right")], "correct"),
        ([labelled("search/q1", typo="x")], "typo"),
        (
            [labelled("closed-book/q1", supported="supported")],
            "closed-book/q1: supported, but the answer has no sources",
        ),
        ([labelled("search/q1"), labelled("search/q1")], "search/q1: given twice"),
        ([labelled("hidden-pdf/q1")], "hidden-pdf/q1: not a judged run"),
    ],
)
def test_a_faulty_labelling_file_is_rejected(
    tmp_path: Path, entries: list[dict[str, object]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_labels(write(tmp_path, entries))
