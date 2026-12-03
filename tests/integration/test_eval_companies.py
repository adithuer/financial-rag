"""The company lookup evaluation against a real Postgres."""

from datetime import UTC, datetime

import pytest
from helpers import in_transaction
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Company, Document
from financial_rag.evaluation.benchmarks import Question
from financial_rag.evaluation.companies import CompanyResult, evaluate_companies
from financial_rag.ingestion.documents import PROCESSED

pytestmark = pytest.mark.integration

# Company -> the SHA-256 of its one document.
COMPANIES = {
    "Visa Inc.": "a" * 64,
    "American Express": "b" * 64,
    "STMicroelectronics N.V.": "c" * 64,
}


@pytest.fixture
def companies(migrated: Settings) -> Settings:
    async def add(session: AsyncSession) -> None:
        for name, sha256 in COMPANIES.items():
            company = Company(name=name)
            session.add(company)
            await session.flush()
            session.add(
                Document(
                    sha256=sha256,
                    file_path=f"{name}.pdf",
                    file_size=1,
                    file_mtime=datetime(2026, 1, 1, tzinfo=UTC),
                    status=PROCESSED,
                    company_id=company.id,
                )
            )

    in_transaction(migrated, add)
    return migrated


def question(number: int, text: str, sha256: str) -> Question:
    return Question(
        id=f"finqa_dev_{number}",
        dataset="finqa",
        split="dev",
        question=text,
        answer="1",
        pdf=f"t2-ragbench/data/FinQA/dev/pdf/{number}.pdf",
        pdf_sha256=sha256,
        company="as the dataset writes it",
        evidence=(),
    )


def evaluate(settings: Settings, questions: list[Question]) -> list[CompanyResult]:
    return in_transaction(
        settings, lambda session: evaluate_companies(session, questions)
    )


def test_each_question_gets_its_outcome(companies: Settings) -> None:
    visa = COMPANIES["Visa Inc."]
    questions = [
        question(1, "What was Visa Inc.'s payment volume?", visa),
        question(2, "What was American Express's payment volume?", visa),
        question(3, "Visa's volume compared with American Express", visa),
        question(4, "What is the average revenue?", visa),
        question(
            5,
            "What was the gross margin for STMicrroelectronics?",
            COMPANIES["STMicroelectronics N.V."],
        ),
    ]

    results = evaluate(companies, questions)

    assert [(r.id, r.outcome, r.trigram) for r in results] == [
        ("finqa_dev_1", "right", False),
        ("finqa_dev_2", "wrong", False),
        ("finqa_dev_3", "several, with the right one", False),
        ("finqa_dev_4", "none", False),
        ("finqa_dev_5", "right", True),
    ]
    # The right company comes from the database, not from the question.
    assert results[0].company == "Visa Inc."
    assert [(m.name, m.key) for m in results[1].matches] == [
        ("American Express", "american express")
    ]


def test_question_from_another_database_stops_before_any_lookup(
    companies: Settings,
) -> None:
    questions = [
        question(1, "What was Visa Inc.'s payment volume?", COMPANIES["Visa Inc."]),
        question(2, "What was Visa Inc.'s revenue?", "d" * 64),
    ]

    with pytest.raises(
        ValueError, match="1 of 2 questions have no document .*, such as finqa_dev_2$"
    ):
        evaluate(companies, questions)
