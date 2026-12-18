"""An answer run's files: results appended as they come, and resuming a run."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from financial_rag.config import Settings
from financial_rag.evaluation.answers import (
    AnswerResult,
    AnswerRunInfo,
    GivenSource,
    append_result,
    model_folder,
    read_results,
    start_files,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"


@pytest.fixture
def info(monkeypatch: pytest.MonkeyPatch) -> AnswerRunInfo:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(name, "test")
    settings = Settings()
    return AnswerRunInfo(
        run="search",
        way="search",
        compared_with="parsed-text",
        dataset="finqa",
        split="dev",
        database="eval_finqa",
        llm=settings.llm,
        retrieval=settings.retrieval,
        chunking=settings.chunking,
        questions=3,
        left_out=["finqa_dev_9"],
        started=datetime(2026, 12, 7, 10, tzinfo=UTC),
        finished=None,
        host="laptop",
        commit="abc",
        uncommitted_changes=False,
        model={"id": settings.llm.model},
        tei={"model_id": "BAAI/bge-m3"},
        reranker=None,
    )


def result(id_: str) -> AnswerResult:
    return AnswerResult(
        id=id_,
        company="Acme",
        expected="5829.0",
        kind="answer",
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
        cut=None,
        problems=(),
        seconds=1.5,
        scored="number",
        strict=True,
        number_match=True,
    )


def test_a_new_run_starts_with_no_results_and_writes_its_info(
    tmp_path: Path, info: AnswerRunInfo
) -> None:
    (tmp_path / "search.jsonl").write_text("an earlier run\n", encoding="utf-8")

    done, kept = start_files(tmp_path, "search", info, resume=False)

    assert done == set()
    assert kept == info
    assert (tmp_path / "search.jsonl").read_text(encoding="utf-8") == ""
    written = (tmp_path / "search.json").read_text(encoding="utf-8")
    assert AnswerRunInfo.model_validate_json(written) == info


def test_results_are_appended_one_by_one(tmp_path: Path, info: AnswerRunInfo) -> None:
    start_files(tmp_path, "search", info, resume=False)

    append_result(tmp_path, "search", result("q1"))
    append_result(tmp_path, "search", result("q2"))

    assert read_results(tmp_path / "search.jsonl") == [result("q1"), result("q2")]


def test_a_resumed_run_skips_what_it_answered_and_keeps_its_start(
    tmp_path: Path, info: AnswerRunInfo
) -> None:
    start_files(tmp_path, "search", info, resume=False)
    append_result(tmp_path, "search", result("q1"))
    later = info.model_copy(
        update={"started": datetime(2026, 12, 8, tzinfo=UTC), "host": "spark"}
    )

    done, kept = start_files(tmp_path, "search", later, resume=True)

    assert done == {"q1"}
    assert kept.started == info.started
    assert kept.host == "spark"


def test_a_line_cut_off_by_a_crash_is_dropped(
    tmp_path: Path, info: AnswerRunInfo
) -> None:
    start_files(tmp_path, "search", info, resume=False)
    append_result(tmp_path, "search", result("q1"))
    file = tmp_path / "search.jsonl"
    with file.open("a", encoding="utf-8") as out:
        out.write(result("q2").model_dump_json()[:40])

    assert read_results(file) == [result("q1")]
    append_result(tmp_path, "search", result("q2"))
    assert read_results(file) == [result("q1"), result("q2")]


def test_a_broken_line_before_the_last_stops_the_resume(tmp_path: Path) -> None:
    file = tmp_path / "search.jsonl"
    file.write_text(
        "not a result\n" + result("q1").model_dump_json() + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="line 1"):
        read_results(file)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"commit": "def"}, "commit"),
        ({"model": {"id": "another"}}, "model"),
        ({"questions": 5}, "questions"),
    ],
)
def test_a_run_with_another_setup_isnt_resumed(
    tmp_path: Path, info: AnswerRunInfo, change: dict[str, object], named: str
) -> None:
    start_files(tmp_path, "search", info, resume=False)

    with pytest.raises(ValueError, match=f"ran with another {named}"):
        start_files(tmp_path, "search", info.model_copy(update=change), resume=True)


def test_a_run_resumes_on_a_new_model_entry_from_vllm(
    tmp_path: Path, info: AnswerRunInfo
) -> None:
    entry = {"id": "Qwen/Qwen3-4B-Instruct-2507", "max_model_len": 8192}
    first = info.model_copy(
        update={"model": entry | {"created": 1, "permission": [{"id": "a"}]}}
    )
    start_files(tmp_path, "search", first, resume=False)
    later = info.model_copy(
        update={"model": entry | {"created": 2, "permission": [{"id": "b"}]}}
    )

    start_files(tmp_path, "search", later, resume=True)

    with pytest.raises(ValueError, match="ran with another model"):
        changed = later.model_copy(
            update={"model": later.model | {"max_model_len": 4096}}
        )
        start_files(tmp_path, "search", changed, resume=True)


def test_nothing_to_resume(tmp_path: Path, info: AnswerRunInfo) -> None:
    with pytest.raises(ValueError, match="Nothing to resume"):
        start_files(tmp_path, "search", info, resume=True)


def test_model_folder() -> None:
    assert model_folder("qwen3:4b-instruct-2507-q4_K_M") == (
        "qwen3-4b-instruct-2507-q4_K_M"
    )
    assert model_folder("Qwen/Qwen3-30B-A3B-Instruct-2507") == (
        "Qwen-Qwen3-30B-A3B-Instruct-2507"
    )


def test_a_result_written_before_the_usage_was_recorded_still_reads(
    tmp_path: Path,
) -> None:
    old = result("q1").model_dump(mode="json")
    for name in ("llm_calls", "input_tokens", "output_tokens"):
        del old[name]
    file = tmp_path / "search.jsonl"
    file.write_text(json.dumps(old) + "\n", encoding="utf-8")

    [read] = read_results(file)

    assert (read.llm_calls, read.input_tokens, read.output_tokens) == (None,) * 3
