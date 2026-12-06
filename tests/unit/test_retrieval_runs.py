"""Step 17's runs: each is compared with a run that differs in exactly one thing."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from financial_rag.config import RetrievalSettings
from financial_rag.evaluation.retrieval import DATASETS, RUNS, Run, variant_file

REPO = Path(__file__).resolve().parents[2]
BY_NAME = {run.name: run for run in RUNS}
COMPARED = [run for run in RUNS if run.compared_with is not None]


def retrieval_of(run: Run) -> dict[str, Any]:
    """The run's retrieval settings: config.yaml's with its changes, validated."""
    config = yaml.safe_load((REPO / "conf" / "config.yaml").read_text())
    return RetrievalSettings.model_validate(
        config["retrieval"] | dict(run.changes)
    ).model_dump()


def test_run_names_are_unique() -> None:
    assert len(BY_NAME) == len(RUNS)


def test_only_the_baseline_is_compared_with_nothing() -> None:
    assert [run.name for run in RUNS if run.compared_with is None] == ["baseline"]


@pytest.mark.parametrize("run", COMPARED, ids=[run.name for run in COMPARED])
def test_a_run_differs_from_the_run_it_is_compared_with_in_one_thing(
    run: Run,
) -> None:
    assert run.compared_with is not None
    other = BY_NAME[run.compared_with]
    settings, other_settings = retrieval_of(run), retrieval_of(other)
    differences = [
        name
        for name, differs in [
            ("variant", run.variant != other.variant),
            ("company filter", run.company_filter != other.company_filter),
            *((key, settings[key] != other_settings[key]) for key in settings),
        ]
        if differs
    ]
    assert len(differences) == 1, differences
    # Compared on every dataset it runs on.
    assert set(run.datasets) <= set(other.datasets)


def test_headings_only_on_financebench() -> None:
    assert {run.name: run.datasets for run in RUNS if run.datasets != DATASETS} == {
        "heading": ("financebench",),
        "heading-no-filter": ("financebench",),
    }


@pytest.mark.parametrize(
    ("dataset", "variant"),
    sorted({(d, r.variant) for r in RUNS if r.variant for d in r.datasets}),
)
def test_every_variant_has_its_config_file(dataset: str, variant: str) -> None:
    assert (REPO / variant_file(dataset, variant)).is_file()
