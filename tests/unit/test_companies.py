import pytest

from financial_rag.query.companies import find_exact, name_keys, normalize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rigiblick Präzision AG", "rigiblick prazision ag"),
        ("Logitech International S.A.", "logitech international sa"),
        ("Under Armour's", "under armour s"),
        ("Under Armour’s", "under armour s"),
        ("AT&T Inc.", "at t inc"),
        ("accenture-plc", "accenture plc"),
        ("Muster AG,  Schlieren", "muster ag schlieren"),
        ("Straße", "strasse"),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Visa Inc.", {"visa inc", "visa"}),
        ("accenture-plc", {"accenture plc", "accenture"}),
        (
            "Samsung Electronics Co., Ltd.",
            {"samsung electronics co ltd", "samsung electronics"},
        ),
        ("Hartford (The)", {"hartford the", "the hartford", "hartford"}),
        ("Lilly (Eli)", {"lilly eli", "eli lilly"}),
        ("The Interpublic Group", {"the interpublic group", "interpublic group"}),
        # A legal form inside the name stays.
        ("Ford Motor Company", {"ford motor company", "ford motor"}),
        ("Co-operative Bank", {"co operative bank"}),
        # A name made only of a legal form keeps it.
        ("Company", {"company"}),
        ("3M", {"3m"}),
    ],
)
def test_name_keys(name: str, expected: set[str]) -> None:
    assert name_keys(name) == expected


def test_only_whole_words_match() -> None:
    keys = {"visa": {1}}
    assert find_exact("A visage of growth", keys) == {}
    assert find_exact("What was Visa's payment volume?", keys) == {1: "visa"}


def test_several_companies_are_found() -> None:
    keys = {"visa": {1}, "american express": {2}}
    question = "Visa's volume compared with American Express in 2007"
    assert find_exact(question, keys) == {1: "visa", 2: "american express"}


def test_longest_key_of_a_company_is_kept() -> None:
    keys = {"visa": {1}, "visa inc": {1}}
    assert find_exact("Visa Inc.'s revenue", keys) == {1: "visa inc"}


def test_shared_key_finds_both_companies() -> None:
    keys = {"hartford": {1, 2}}
    assert find_exact("Hartford's capital", keys) == {1: "hartford", 2: "hartford"}


def test_no_keys_finds_nothing() -> None:
    assert find_exact("What was Visa's revenue?", {}) == {}
