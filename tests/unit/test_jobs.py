import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from financial_rag.evaluation.benchmarks import Question
from financial_rag.evaluation.jobs import (
    closed_book_bodies,
    export_job,
    import_results,
    request_seconds,
    run_job,
    sha256,
)

SETTINGS = {"temperature": 0, "max_tokens": 256}
BODIES = {
    "q1": {"messages": [{"role": "user", "content": "First?"}]},
    "q2": {"messages": [{"role": "user", "content": "Second?"}]},
}


def fake_server(failing: str = "") -> httpx.Client:
    """An OpenAI-compatible chat server that answers each question, but fails one."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://gpu:8000/v1/chat/completions"
        body = json.loads(request.content)
        question = body["messages"][0]["content"]
        if question == failing:
            return httpx.Response(500, text="out of memory")
        answer = {"role": "assistant", "content": f"Answer to {question}"}
        return httpx.Response(
            200, json={"model": "served-model", "choices": [{"message": answer}]}
        )

    return httpx.Client(transport=httpx.MockTransport(handle))


def run(folder: Path, client: httpx.Client) -> None:
    run_job(folder, client, "http://gpu:8000/", "abc123", "bf16", "NVIDIA A100 80GB")


@pytest.fixture
def job(tmp_path: Path) -> Path:
    folder = tmp_path / "job"
    export_job(folder, "/v1/chat/completions", "the-model", SETTINGS, BODIES)
    return folder


def test_export_writes_openai_batch_lines(job: Path) -> None:
    lines = [
        json.loads(line) for line in (job / "input.jsonl").read_text().splitlines()
    ]
    assert lines[0] == {
        "custom_id": "q1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "the-model",
            "temperature": 0,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "First?"}],
        },
    }
    assert [line["custom_id"] for line in lines] == ["q1", "q2"]
    assert json.loads((job / "job.json").read_text()) == {
        "url": "/v1/chat/completions",
        "model": "the-model",
        "settings": SETTINGS,
        "input_sha256": sha256((job / "input.jsonl").read_bytes()),
    }


def test_export_refuses_an_existing_folder(job: Path) -> None:
    with pytest.raises(FileExistsError):
        export_job(job, "/v1/chat/completions", "the-model", SETTINGS, BODIES)


def test_closed_book_bodies_hold_only_the_question() -> None:
    question = Question(
        id="finqa_dev_0",
        dataset="finqa",
        split="dev",
        question="What was it?",
        answer="1",
        pdf="p.pdf",
        pdf_sha256="1" * 64,
        company="Visa Inc.",
        evidence=(),
    )
    assert closed_book_bodies([question]) == {
        "finqa_dev_0": {"messages": [{"role": "user", "content": "What was it?"}]}
    }


def test_run_writes_results_and_how_it_ran(job: Path) -> None:
    run(job, fake_server())

    results = [
        json.loads(line) for line in (job / "results.jsonl").read_text().splitlines()
    ]
    assert results[1]["custom_id"] == "q2"
    assert results[1]["response"]["status_code"] == 200
    assert results[1]["error"] is None
    assert json.loads((job / "run.json").read_text()) == {
        "model": "served-model",
        "model_revision": "abc123",
        "precision": "bf16",
        "settings": SETTINGS,
        "input_sha256": sha256((job / "input.jsonl").read_bytes()),
        "gpu": "NVIDIA A100 80GB",
    }


def test_rejected_request_becomes_an_error_line(job: Path) -> None:
    run(job, fake_server(failing="Second?"))

    failed = json.loads((job / "results.jsonl").read_text().splitlines()[1])
    assert failed["response"]["status_code"] == 500
    assert failed["error"] == {"code": "500", "message": "out of memory"}


def test_import_returns_each_answer_in_any_order(job: Path) -> None:
    run(job, fake_server())
    results = job / "results.jsonl"
    results.write_text("".join(reversed(results.read_text().splitlines(keepends=True))))

    info, answers = import_results(job)
    assert info.model == "served-model"
    assert {
        q: body["choices"][0]["message"]["content"] for q, body in answers.items()
    } == {
        "q1": "Answer to First?",
        "q2": "Answer to Second?",
    }


def test_import_rejects_an_input_changed_since_the_export(job: Path) -> None:
    run(job, fake_server())
    (job / "input.jsonl").write_text(
        (job / "input.jsonl").read_text().replace("First", "Which")
    )
    with pytest.raises(ValueError, match="input.jsonl changed since the export"):
        import_results(job)


def test_import_rejects_a_run_of_another_input(job: Path) -> None:
    run(job, fake_server())
    info = json.loads((job / "run.json").read_text())
    (job / "run.json").write_text(json.dumps(info | {"input_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="run.json belongs to another input"):
        import_results(job)


def test_import_rejects_a_run_without_its_gpu(job: Path) -> None:
    run(job, fake_server())
    info = json.loads((job / "run.json").read_text())
    del info["gpu"]
    (job / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValidationError, match="gpu"):
        import_results(job)


def first_twice(lines: list[str]) -> list[str]:
    return [lines[0], *lines]


def renamed(lines: list[str]) -> list[str]:
    return [lines[0], lines[1].replace('"q2"', '"q9"')]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda lines: lines[:1], "missing: q2$"),
        (first_twice, "twice: q1$"),
        (renamed, "missing: q2; unknown: q9$"),
    ],
)
def test_import_rejects_wrong_results(
    job: Path, change: Callable[[list[str]], list[str]], error: str
) -> None:
    run(job, fake_server())
    results = job / "results.jsonl"
    results.write_text("".join(change(results.read_text().splitlines(keepends=True))))
    with pytest.raises(ValueError, match=error):
        import_results(job)


def test_import_rejects_a_failed_request(job: Path) -> None:
    run(job, fake_server(failing="Second?"))
    with pytest.raises(ValueError, match="failed: q2$"):
        import_results(job)


def test_import_with_failed_allowed_gives_none_for_a_failed_request(
    job: Path,
) -> None:
    run(job, fake_server(failing="Second?"))

    _, answers = import_results(job, failed_allowed=True)

    assert answers["q2"] is None
    assert answers["q1"]["choices"][0]["message"]["content"] == "Answer to First?"


def test_each_request_records_its_seconds(job: Path) -> None:
    run(job, fake_server())

    seconds = request_seconds(job)

    assert sorted(seconds) == ["q1", "q2"]
    assert all(value >= 0 for value in seconds.values())


def test_results_without_seconds_have_none(job: Path) -> None:
    run(job, fake_server())
    results = job / "results.jsonl"
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    # As vllm run-batch writes them.
    results.write_text(
        "".join(
            json.dumps({k: v for k, v in line.items() if k != "seconds"}) + "\n"
            for line in lines
        )
    )

    assert request_seconds(job) == {}
    assert len(import_results(job)[1]) == 2
