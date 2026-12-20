"""The Kubernetes manifests repeat values from the settings and Compose,
because Kustomize can't read them; they must stay the same."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from financial_rag.config import Settings

ROOT = Path(__file__).resolve().parents[2]
VLLM = ROOT / "deploy" / "k8s" / "components" / "vllm" / "vllm.yaml"


def vllm_container() -> dict[str, Any]:
    [deployment] = [
        doc
        for doc in yaml.safe_load_all(VLLM.read_text(encoding="utf-8"))
        if doc["kind"] == "Deployment"
    ]
    [container] = deployment["spec"]["template"]["spec"]["containers"]
    return dict(container)


def test_vllm_runs_the_configured_model_and_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    choice = tmp_path / "server.yaml"
    choice.write_text("llm:\n  server: vllm\n", encoding="utf-8")
    monkeypatch.setenv("CONFIG_FILE", f"{ROOT / 'conf' / 'config.yaml'}:{choice}")
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(name, "test")
    llm = Settings().llm
    args = vllm_container()["args"]

    def flag(name: str) -> str:
        return str(args[args.index(name) + 1])

    assert args[0] == flag("--served-model-name") == llm.model
    assert flag("--revision") == llm.revision
    assert flag("--max-model-len") == str(llm.context_tokens)


def test_vllm_runs_the_image_tag_compose_runs() -> None:
    # The file's image line: PyYAML can't read Compose's !override tag.
    compose = (ROOT / "compose.vllm.yaml").read_text(encoding="utf-8")
    [image] = re.findall(r"^    image: (\S+)$", compose, re.MULTILINE)
    tag, _ = image.split("@sha256:")
    assert vllm_container()["image"] == tag
