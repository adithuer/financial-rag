from pathlib import Path

import pytest

from financial_rag.ingestion.metadata import (
    CompanyAliases,
    DocumentMetadata,
    read_companies,
    read_metadata,
    write_metadata,
)

HEADER = "file_path,company,title,report_year,doc_type\n"


def write(tmp_path: Path, text: str, encoding: str = "utf-8") -> Path:
    file = tmp_path / "metadata.csv"
    file.write_text(text, encoding=encoding)
    return file


def test_valid_file_is_read(tmp_path: Path) -> None:
    file = write(
        tmp_path,
        HEADER
        + "de_basic.pdf,Muster AG,Bilanz per 31. Dezember 2024,2024,annual\n"
        + "\n"
        + 'en/group.pdf,"Example Holdings, Inc.",,,\n',
    )
    assert read_metadata(file) == {
        "de_basic.pdf": DocumentMetadata(
            company="Muster AG",
            title="Bilanz per 31. Dezember 2024",
            report_year=2024,
            doc_type="annual",
        ),
        "en/group.pdf": DocumentMetadata(company="Example Holdings, Inc."),
    }


def test_columns_in_any_order_and_spaces_around_values(tmp_path: Path) -> None:
    file = write(
        tmp_path,
        "doc_type,report_year, company ,file_path,title\n"
        " 10q , 2023 , Muster AG , a.pdf ,\n",
    )
    assert read_metadata(file) == {
        "a.pdf": DocumentMetadata(company="Muster AG", report_year=2023, doc_type="10q")
    }


def test_byte_order_mark_is_ignored(tmp_path: Path) -> None:
    """Excel's "CSV UTF-8" starts the file with one."""
    file = write(tmp_path, HEADER + "a.pdf,Bäckerei Sonnenkorn AG,,,\n", "utf-8-sig")
    assert read_metadata(file) == {
        "a.pdf": DocumentMetadata(company="Bäckerei Sonnenkorn AG")
    }


@pytest.mark.parametrize(
    "header",
    [
        "",
        "file_path,company,report_year\n",
        "file_path,company,title,report year\n",
        "file_path,company,title,report_year,doc_type,aliases\n",
        "file_path,company,company,title,report_year,doc_type\n",
        "file_path,company,title,report_year\n",
    ],
    ids=["empty file", "missing", "misspelt", "unknown", "twice", "no doc_type"],
)
def test_wrong_columns_are_rejected(tmp_path: Path, header: str) -> None:
    with pytest.raises(ValueError, match="the columns must be"):
        read_metadata(write(tmp_path, header))


def test_all_problems_are_reported_with_their_line(tmp_path: Path) -> None:
    file = write(
        tmp_path,
        HEADER
        + "a.pdf,,,2024,\n"
        + "b.pdf,Muster AG,,20x4,\n"
        + "a.pdf,Muster AG,,,\n"
        + "c.pdf,Muster AG,,\n"
        + ",Muster AG,,,\n"
        + "d.pdf,Muster AG,,,annual\n",
    )
    with pytest.raises(ValueError) as error:
        read_metadata(file)
    message = str(error.value)
    assert "line 2, company: String should have at least 1 character" in message
    assert "line 3, report_year: Input should be a valid integer" in message
    assert "line 4: file_path a.pdf is already on line 2" in message
    assert "line 5: 4 cells, expected 5" in message
    assert "line 6, file_path: empty" in message
    assert "line 7, doc_type: Value error, an annual report needs a report_year" in (
        message
    )


COMPANIES_HEADER = "company,aliases\n"


def test_companies_file_is_read(tmp_path: Path) -> None:
    file = write(
        tmp_path,
        COMPANIES_HEADER
        + "Muster AG,Muster| Muster ||Muster AG|Muster Aktiengesellschaft\n"
        + '"Acme, Inc.",\n',
    )
    assert read_companies(file) == {
        "Muster AG": CompanyAliases(
            company="Muster AG", aliases=("Muster", "Muster Aktiengesellschaft")
        ),
        "Acme, Inc.": CompanyAliases(company="Acme, Inc."),
    }


@pytest.mark.parametrize(
    "header",
    ["company\n", "company,aliases,title\n", "file_path,company,title,report_year\n"],
    ids=["missing", "unknown", "documents file"],
)
def test_companies_file_with_wrong_columns_is_rejected(
    tmp_path: Path, header: str
) -> None:
    with pytest.raises(ValueError, match="the columns must be company, aliases"):
        read_companies(write(tmp_path, header))


def test_companies_file_problems_are_reported_with_their_line(tmp_path: Path) -> None:
    file = write(
        tmp_path,
        COMPANIES_HEADER + "Muster AG,Muster\n,Muster\nMuster AG,MAG\n",
    )
    with pytest.raises(ValueError) as error:
        read_companies(file)
    message = str(error.value)
    assert "line 3, company: empty" in message
    assert "line 4: company Muster AG is already on line 2" in message


def test_written_metadata_reads_back_the_same(tmp_path: Path) -> None:
    rows = {
        "b/2.pdf": DocumentMetadata(
            company="Example Holdings, Inc.", report_year=2023, doc_type="annual"
        ),
        "a/1.pdf": DocumentMetadata(
            company="Bäckerei Sonnenkorn AG", title="Bilanz per 31. Dezember 2024"
        ),
    }
    file = tmp_path / "metadata.csv"

    write_metadata(file, rows)

    assert read_metadata(file) == rows
    # Sorted by file_path.
    assert file.read_text(encoding="utf-8").splitlines()[1].startswith("a/1.pdf,")
