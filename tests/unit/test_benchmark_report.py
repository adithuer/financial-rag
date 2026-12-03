from financial_rag.evaluation.benchmark_report import benchmark_report, summary
from financial_rag.evaluation.benchmarks import FinqaMismatch, Question, TablePage


def question(
    number: int, split: str, pdf_sha256: str, company: str = "Acme"
) -> Question:
    return Question(
        id=f"q{number}",
        dataset="tatdqa",
        split=split,
        question="?",
        answer="1",
        pdf=f"raw/{number}.pdf",
        pdf_sha256=pdf_sha256,
        company=company,
        evidence=(),
    )


H1, H2, H3, H4 = ("1" * 64, "2" * 64, "3" * 64, "4" * 64)
# Two files with the same content (H3), and one content no question uses (H4).
HASHES = {"a.pdf": H1, "b.pdf": H2, "c.pdf": H3, "d.pdf": H3, "e.pdf": H4}


def report(
    questions: list[Question], mismatches: list[FinqaMismatch] | None = None
) -> str:
    page = TablePage(
        id="tables/t",
        subset="tables",
        pdf="t.pdf",
        pdf_sha256=H1,
        test_json="t.test.json",
    )
    return benchmark_report(
        {"tatdqa": questions}, {"tatdqa": HASHES}, mismatches or [], [page]
    )


def test_counts_questions_per_split_and_different_contents() -> None:
    text = report(
        [question(1, "train", H1), question(2, "dev", H2), question(3, "test", H3)]
    )
    assert "| tatdqa | 1 | 1 | 1 | 5 | 4 | 1 |" in text
    assert "All 3 questions have their PDF" in text
    assert "1 pages (tables 1); every PDF has its test.json." in text


def test_clean_splits_share_no_pdf_and_no_company() -> None:
    text = report([question(1, "train", H1, "Acme"), question(2, "dev", H2, "Beta")])
    assert "### tatdqa: none" in text
    assert "- **tatdqa** (0 of 2): none" in text


def test_pdf_used_by_dev_and_test_is_found_by_its_content() -> None:
    # The same content under two names, one per split.
    text = report(
        [question(1, "dev", H3), question(2, "test", H3), question(3, "train", H1)]
    )
    assert "### tatdqa: 1" in text
    assert "- dev+test: 1" in text
    assert f"| `{H3[:12]}` | dev+test | c.pdf, d.pdf |" in text


def test_company_in_two_splits_is_listed() -> None:
    text = report([question(1, "train", H1, "Acme"), question(2, "test", H2, "Acme")])
    assert "- **tatdqa** (1 of 1): Acme" in text


def test_finqa_mismatches_are_listed() -> None:
    mismatch = FinqaMismatch(
        id="finqa_train_1",
        t2_pdf="pdf/V/2008/page_1.pdf",
        finqa_pdf="V/2008/page_1.pdf",
        t2_answer="68.685",
        finqa_answer="51.8",
    )
    text = report([question(1, "train", H1)], [mismatch])
    assert "1 questions whose FinQA entry has another file or answer." in text
    assert (
        "| finqa_train_1 | pdf/V/2008/page_1.pdf | V/2008/page_1.pdf | 68.685 | 51.8 |"
        in text
    )


def test_summary_line() -> None:
    questions = [
        question(1, "dev", H3),
        question(2, "test", H3),
        question(3, "test", H1),
    ]
    assert summary("tatdqa", questions) == (
        "tatdqa: 3 questions (train 0, dev 1, test 2), "
        "1 PDFs used in more than one split"
    )
