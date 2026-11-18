from pathlib import Path

import pytest
from pydantic import ValidationError

from financial_rag.ingestion.reference import ConceptEntry, read_concepts

REPO_CONCEPTS = Path(__file__).resolve().parents[2] / "reference_data" / "concepts.yaml"

VALID = """
- code: total_assets
  statement: balance_sheet
  balance_side: debit
  labels: {de: [Total Aktiven], fr: [Total de l'actif], en: [Total assets]}
- code: inventories
  statement: balance_sheet
  parent: total_assets
  balance_side: debit
  labels: {de: [Vorräte, Warenlager], fr: [Stocks], en: [Inventories]}
"""


def entry(code: str, parent: str | None = None, label: str | None = None) -> str:
    label = label or code
    return (
        f"- code: {code}\n"
        f"  statement: balance_sheet\n"
        f"  parent: {parent or 'null'}\n"
        f"  balance_side: debit\n"
        f"  labels: {{de: [{label}], fr: [{label}], en: [{label}]}}\n"
    )


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "concepts.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_valid_file_loads(tmp_path: Path) -> None:
    entries = read_concepts(write(tmp_path, VALID))

    assert [e.code for e in entries] == ["total_assets", "inventories"]
    assert entries[1].parent == "total_assets"
    assert entries[1].labels.de == ["Vorräte", "Warenlager"]


def test_missing_parent_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inventories: parent current_assets"):
        read_concepts(write(tmp_path, entry("inventories", parent="current_assets")))


def test_cycle_is_rejected(tmp_path: Path) -> None:
    content = entry("a", parent="b") + entry("b", parent="a")
    with pytest.raises(ValueError, match="cycle: a -> b"):
        read_concepts(write(tmp_path, content))


def test_self_parent_is_a_cycle(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cycle: a"):
        read_concepts(write(tmp_path, entry("a", parent="a")))


def test_duplicate_code_is_rejected(tmp_path: Path) -> None:
    content = entry("a", label="x") + entry("a", label="y")
    with pytest.raises(ValueError, match="duplicate code: a"):
        read_concepts(write(tmp_path, content))


def test_duplicate_label_is_rejected(tmp_path: Path) -> None:
    content = entry("a", label="Vorräte") + entry("b", label="Vorräte")
    with pytest.raises(ValueError, match=r"'Vorräte' \(de\) used more than once: a, b"):
        read_concepts(write(tmp_path, content))


def test_all_problems_are_reported_together(tmp_path: Path) -> None:
    content = entry("a", parent="missing") + entry("b", parent="b")
    with pytest.raises(ValueError) as error:
        read_concepts(write(tmp_path, content))

    assert "parent missing does not exist" in str(error.value)
    assert "cycle: b" in str(error.value)


@pytest.mark.parametrize(
    "labels",
    [
        "{de: [], fr: [x], en: [x]}",  # empty list
        "{de: ['  '], fr: [x], en: [x]}",  # blank label
        "{de: [x], fr: [x]}",  # language missing
        "{de: [x], fr: [x], en: [x], it: [x]}",  # unknown language
    ],
)
def test_bad_labels_are_rejected(tmp_path: Path, labels: str) -> None:
    content = (
        f"- code: a\n  statement: balance_sheet\n  balance_side: debit\n"
        f"  labels: {labels}\n"
    )
    with pytest.raises(ValidationError):
        read_concepts(write(tmp_path, content))


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="colour"):
        read_concepts(write(tmp_path, entry("a") + "  colour: red\n"))


# --- the real concept list ---------------------------------------------------


@pytest.fixture(scope="module")
def repo_concepts() -> list[ConceptEntry]:
    """Loading it runs every check: parents exist, no cycles, unique labels."""
    return read_concepts(REPO_CONCEPTS)


def test_repo_file_has_the_two_balance_sheet_roots(
    repo_concepts: list[ConceptEntry],
) -> None:
    roots = {e.code for e in repo_concepts if e.parent is None}

    assert roots == {"total_assets", "total_liabilities_and_equity"}


def test_repo_file_children_share_their_roots_balance_side(
    repo_concepts: list[ConceptEntry],
) -> None:
    """Assets are debit, liabilities and equity credit (step 15 compares the sides)."""
    by_code = {e.code: e for e in repo_concepts}

    def root(entry: ConceptEntry) -> ConceptEntry:
        while entry.parent is not None:
            entry = by_code[entry.parent]
        return entry

    wrong = [e.code for e in repo_concepts if e.balance_side != root(e).balance_side]
    assert wrong == []
