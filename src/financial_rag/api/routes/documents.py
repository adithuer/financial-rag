"""GET /documents/{id}: a document's details, without its file or hash."""

from datetime import date

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy import select

from financial_rag.db.models import Company, Document

router = APIRouter()


class CompanyOut(BaseModel):
    id: int
    name: str


class DocumentOut(BaseModel):
    id: int
    title: str | None
    company: CompanyOut | None
    report_year: int | None
    doc_type: str | None
    report_date: date | None
    language: str | None
    status: str


@router.get("/documents/{document_id}")
async def document(document_id: int, request: Request) -> DocumentOut:
    async with request.app.state.sessions() as session:
        row = (
            await session.execute(
                select(Document, Company)
                .outerjoin(Company, Company.id == Document.company_id)
                .where(Document.id == document_id)
            )
        ).first()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such document")
    found, company = row
    return DocumentOut(
        id=found.id,
        title=found.title,
        company=None
        if company is None
        else CompanyOut(id=company.id, name=company.name),
        report_year=found.report_year,
        doc_type=found.doc_type,
        report_date=found.report_date,
        language=found.language,
        status=found.status,
    )
