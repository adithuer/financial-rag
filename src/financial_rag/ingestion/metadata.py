"""The two metadata CSV files: one about documents, one about companies.

The documents CSV has one row per PDF, with the columns file_path, company,
title, report_year and doc_type in any order. file_path is relative to
archive_root with "/", as documents.file_path stores it. Empty title,
report_year and doc_type cells mean none. doc_type is free text, such as 10q,
but only "annual" has a meaning: an annual report, which needs a report_year;
company_metrics reads its values from these (step 23). `financial-rag import
--metadata` reads it.

The companies CSV has one row per company, with the columns company and
aliases. Aliases are separated by "|", because company names contain commas.
`financial-rag companies load` reads it. Aliases are company data, so they
aren't in the documents CSV.
"""

import csv
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from sqlalchemy import delete, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Company, CompanyAlias, Document
from financial_rag.ingestion.documents import MISSING, SUPERSEDED

ALIAS_SEPARATOR = "|"
# The doc_type of an annual report.
ANNUAL = "annual"

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _empty_to_none(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        return None
    return value


class DocumentMetadata(BaseModel):
    """What the documents CSV says about one PDF."""

    model_config = ConfigDict(frozen=True)

    company: Text
    title: Annotated[Text | None, BeforeValidator(_empty_to_none)] = None
    report_year: Annotated[int | None, BeforeValidator(_empty_to_none)] = None
    doc_type: Annotated[Text | None, BeforeValidator(_empty_to_none)] = None

    @field_validator("doc_type")
    @classmethod
    def _annual_has_a_year(cls, value: str | None, info: ValidationInfo) -> str | None:
        # report_year comes first, so it is checked already; a wrong one is
        # missing here and reported on its own.
        if (
            value == ANNUAL
            and "report_year" in info.data
            and info.data["report_year"] is None
        ):
            raise ValueError("an annual report needs a report_year")
        return value


# The documents CSV's columns.
COLUMNS = ("file_path", *DocumentMetadata.model_fields)


class CompanyAliases(BaseModel):
    """What the companies CSV says about one company."""

    model_config = ConfigDict(frozen=True)

    company: Text
    # Other names of the company; never its own name, nor one twice.
    aliases: tuple[str, ...] = ()

    @field_validator("aliases", mode="before")
    @classmethod
    def _clean_aliases(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, str):
            value = value.split(ALIAS_SEPARATOR)
        if not isinstance(value, Iterable):
            return value
        # Empty if the company itself failed validation.
        company = info.data.get("company")
        aliases = (str(alias).strip() for alias in value)
        return tuple(dict.fromkeys(a for a in aliases if a and a != company))


def read_metadata(file: Path) -> dict[str, DocumentMetadata]:
    """file_path -> metadata; raises one ValueError listing every problem."""
    return _read_csv(file, DocumentMetadata, "file_path")


def write_metadata(file: Path, rows: Mapping[str, DocumentMetadata]) -> None:
    """Write the documents CSV that read_metadata reads, sorted by file_path."""
    with file.open("w", encoding="utf-8", newline="") as lines:
        writer = csv.writer(lines, lineterminator="\n")
        writer.writerow(COLUMNS)
        for path in sorted(rows):
            # The model's fields are COLUMNS after file_path, in the same order.
            values = rows[path].model_dump().values()
            writer.writerow(
                [path, *("" if value is None else value for value in values)]
            )


def read_companies(file: Path) -> dict[str, CompanyAliases]:
    """Company -> its aliases; raises one ValueError listing every problem."""
    return _read_csv(file, CompanyAliases, "company")


def _read_csv[Row: BaseModel](file: Path, model: type[Row], key: str) -> dict[str, Row]:
    """The value of the key column -> its row, which must be unique.

    The columns are key and the model's fields, in any order. Every row is
    checked before the first problem is raised, so the error lists them all.
    """
    columns = tuple(dict.fromkeys((key, *model.model_fields)))
    # utf-8-sig also reads the byte-order mark that Excel's "CSV UTF-8" writes.
    with file.open(encoding="utf-8-sig", newline="") as lines:
        reader = csv.reader(lines)
        header = [name.strip() for name in next(reader, [])]
        if sorted(header) != sorted(columns):
            raise ValueError(
                f"invalid file {file}: the columns must be "
                f"{', '.join(columns)} in any order, found {', '.join(header)}"
            )
        rows: dict[str, Row] = {}
        first_line: dict[str, int] = {}
        problems: list[str] = []
        for row in reader:
            line = reader.line_num
            if not row:
                continue
            if len(row) != len(header):
                problems.append(
                    f"line {line}: {len(row)} cells, expected {len(header)}"
                )
                continue
            values = {name: value.strip() for name, value in zip(header, row)}
            value = values[key]
            if not value:
                # A row without its key can't be used; its other cells aren't checked.
                problems.append(f"line {line}, {key}: empty")
                continue
            if value in first_line:
                problems.append(
                    f"line {line}: {key} {value} is already on line {first_line[value]}"
                )
            else:
                first_line[value] = line
            try:
                rows[value] = model.model_validate(values)
            except ValidationError as error:
                problems += [
                    f"line {line}, {detail['loc'][0]}: {detail['msg']}"
                    for detail in error.errors()
                ]
    if problems:
        raise ValueError(f"invalid file {file}:\n" + "\n".join(problems))
    return rows


async def company_ids(session: AsyncSession, names: Collection[str]) -> dict[str, int]:
    """Name -> id of each company; creates the missing ones, without aliases."""
    if not names:
        return {}
    # Sorted, so the same names always get their ids in the same order.
    await session.execute(
        insert(Company)
        .values([{"name": name} for name in sorted(names)])
        .on_conflict_do_nothing(index_elements=["name"])
    )
    rows = await session.execute(
        select(Company.name, Company.id).where(Company.name.in_(names))
    )
    return {name: company_id for name, company_id in rows}


async def count_without_company(session: AsyncSession) -> int:
    """Current documents, neither superseded nor missing, without a company."""
    result = await session.execute(
        select(func.count())
        .select_from(Document)
        .where(
            Document.company_id.is_(None),
            Document.status.not_in((SUPERSEDED, MISSING)),
        )
    )
    return result.scalar_one()


@dataclass(frozen=True)
class CompaniesResult:
    # Listed in the file.
    companies: int
    # Listed and not in the database before.
    created: int
    aliases_added: int
    aliases_removed: int


async def load_companies(
    session: AsyncSession, entries: Mapping[str, CompanyAliases]
) -> CompaniesResult:
    """Make each listed company's aliases exactly the file's; never commits.

    Creates listed companies that don't exist yet. Companies the file doesn't
    list keep theirs. Only the differences are written.
    """
    names = entries.keys()
    known = set(
        await session.scalars(select(Company.name).where(Company.name.in_(names)))
    )
    ids = await company_ids(session, names)
    rows = await session.execute(
        select(CompanyAlias.company_id, CompanyAlias.alias).where(
            CompanyAlias.company_id.in_(ids.values())
        )
    )
    stored = {(company_id, alias) for company_id, alias in rows}
    wanted = {
        (ids[name], alias) for name, entry in entries.items() for alias in entry.aliases
    }
    removed, added = stored - wanted, wanted - stored
    if removed:
        await session.execute(
            delete(CompanyAlias).where(
                tuple_(CompanyAlias.company_id, CompanyAlias.alias).in_(removed)
            )
        )
    if added:
        await session.execute(
            insert(CompanyAlias).values(
                [{"company_id": id_, "alias": alias} for id_, alias in sorted(added)]
            )
        )
    return CompaniesResult(len(names), len(names - known), len(added), len(removed))
