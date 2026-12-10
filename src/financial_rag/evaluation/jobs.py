"""Jobs that run elsewhere, such as on a GPU cluster, and only exchange files.

A job is a folder with four files:
- input.jsonl: one request per line in OpenAI's batch format, which
  `vllm run-batch` reads as well
- job.json: what was asked for, with the SHA-256 of input.jsonl
- results.jsonl: one line per request in OpenAI's batch output format; our
  run adds each request's seconds, which other readers ignore
- run.json: how the job ran: model and revision, precision, settings, the
  SHA-256 of its input and the GPU
"""

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from financial_rag.evaluation.benchmarks import Question

INPUT = "input.jsonl"
JOB = "job.json"
RESULTS = "results.jsonl"
RUN = "run.json"


class JobInfo(BaseModel):
    """job.json: written by the export."""

    model_config = ConfigDict(extra="forbid")

    # The endpoint every request goes to, such as /v1/chat/completions.
    url: str
    model: str
    # Added to every request body, such as temperature and max_tokens.
    settings: dict[str, Any]
    input_sha256: str


class RunInfo(BaseModel):
    """run.json: written by the run, next to its results."""

    model_config = ConfigDict(extra="forbid")

    # As the server reports it in its responses.
    model: str
    # Stated by whoever runs the job: an Ollama digest or a Hugging Face commit.
    model_revision: str
    precision: str
    settings: dict[str, Any]
    input_sha256: str
    # Where the model ran, such as "NVIDIA A100 80GB" or "none".
    gpu: str


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def closed_book_bodies(questions: Sequence[Question]) -> dict[str, dict[str, Any]]:
    """Chat requests with each question alone, without any document."""
    return {
        q.id: {"messages": [{"role": "user", "content": q.question}]} for q in questions
    }


def export_job(
    folder: Path,
    url: str,
    model: str,
    settings: dict[str, Any],
    bodies: dict[str, dict[str, Any]],
) -> JobInfo:
    """Write input.jsonl and job.json; bodies maps each custom_id to its request.

    Refuses an existing folder, so results never sit next to another input.
    """
    folder.mkdir(parents=True, exist_ok=False)
    lines = "".join(
        json.dumps(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": url,
                "body": {"model": model, **settings, **body},
            }
        )
        + "\n"
        for custom_id, body in bodies.items()
    )
    (folder / INPUT).write_text(lines, encoding="utf-8")
    job = JobInfo(
        url=url, model=model, settings=settings, input_sha256=sha256(lines.encode())
    )
    (folder / JOB).write_text(job.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return job


def run_job(
    folder: Path,
    client: httpx.Client,
    base_url: str,
    model_revision: str,
    precision: str,
    gpu: str,
) -> RunInfo:
    """Send each request to an OpenAI-compatible server; write the results.

    A request the server rejects becomes an error line, as in `vllm run-batch`.
    Requests go one after the other, and each line records the request's
    seconds. run.json is written last, so it only exists for a finished run.
    """
    job = JobInfo.model_validate_json((folder / JOB).read_text(encoding="utf-8"))
    content = (folder / INPUT).read_bytes()
    lines, model = [], job.model
    for number, line in enumerate(content.decode("utf-8").splitlines()):
        request = json.loads(line)
        start = time.perf_counter()
        response = client.post(
            base_url.rstrip("/") + request["url"], json=request["body"]
        )
        seconds = time.perf_counter() - start
        body = response.json() if response.is_success else None
        if body is not None:
            model = body.get("model", model)
        error = None
        if not response.is_success:
            error = {"code": str(response.status_code), "message": response.text}
        output = {
            "id": f"batch_req_{number}",
            "custom_id": request["custom_id"],
            "response": {
                "status_code": response.status_code,
                "request_id": f"req_{number}",
                "body": body,
            },
            "error": error,
            "seconds": seconds,
        }
        lines.append(json.dumps(output) + "\n")
    (folder / RESULTS).write_text("".join(lines), encoding="utf-8")
    run = RunInfo(
        model=model,
        model_revision=model_revision,
        precision=precision,
        settings=job.settings,
        input_sha256=sha256(content),
        gpu=gpu,
    )
    (folder / RUN).write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return run


def import_results(
    folder: Path, failed_allowed: bool = False
) -> tuple[RunInfo, dict[str, Any]]:
    """The run and each custom_id's response body, if they match the export.

    Raises if the input changed since the export, the run belongs to another
    input, or a request is missing, appears twice, is unknown or, unless
    failed_allowed, failed; with it, a failed request's body is None.
    Lines may come in any order: OpenAI's own batch service reorders them.
    """
    job = JobInfo.model_validate_json((folder / JOB).read_text(encoding="utf-8"))
    run = RunInfo.model_validate_json((folder / RUN).read_text(encoding="utf-8"))
    content = (folder / INPUT).read_bytes()
    if sha256(content) != job.input_sha256:
        raise ValueError(f"{folder / INPUT} changed since the export")
    if run.input_sha256 != job.input_sha256:
        raise ValueError(f"{folder / RUN} belongs to another input")

    expected = [json.loads(line)["custom_id"] for line in content.splitlines()]
    results: dict[str, Any] = {}
    twice, failed = [], []
    for line in (folder / RESULTS).read_text(encoding="utf-8").splitlines():
        output = json.loads(line)
        custom_id, response = output["custom_id"], output["response"]
        if custom_id in results:
            twice.append(custom_id)
            continue
        # vLLM writes "response": null for some failures.
        if (
            output["error"] is not None
            or not response
            or response["status_code"] != 200
        ):
            failed.append(custom_id)
            results[custom_id] = None
            continue
        results[custom_id] = response["body"]
    problems = {
        "missing": [c for c in expected if c not in results],
        "twice": twice,
        "unknown": [c for c in results if c not in set(expected)],
        "failed": [] if failed_allowed else failed,
    }
    found = [f"{name}: {', '.join(ids)}" for name, ids in problems.items() if ids]
    if found:
        raise ValueError(f"Results in {folder} rejected; " + "; ".join(found))
    return run, results


def request_seconds(folder: Path) -> dict[str, float]:
    """Each request's seconds, as our run records them; none for results
    written by another tool, such as `vllm run-batch`."""
    seconds = {}
    for line in (folder / RESULTS).read_text(encoding="utf-8").splitlines():
        output = json.loads(line)
        if "seconds" in output:
            seconds[output["custom_id"]] = float(output["seconds"])
    return seconds
