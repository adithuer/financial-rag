import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from financial_rag.evaluation.sec import (
    SecCompany,
    companyfacts_file,
    download,
    read_ciks,
)

ACME = SecCompany(cik=123, sec_name="ACME CORP")
GLOBEX = SecCompany(cik=4567890, sec_name="Globex, Inc.")


class FakeSec:
    """Serves companyfacts with the given entityName per CIK."""

    def __init__(self, names: dict[int, str]) -> None:
        self.names = names
        self.requests: list[httpx.Request] = []

    def client(self) -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(self.handle),
            headers={"User-Agent": "Test test@example.com"},
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        cik = int(request.url.path.removeprefix("/api/xbrl/companyfacts/CIK")[:-5])
        return httpx.Response(
            200, json={"cik": cik, "entityName": self.names[cik], "facts": {}}
        )


def test_saves_each_companys_file(tmp_path: Path) -> None:
    sec = FakeSec({123: "ACME CORP", 4567890: "Globex, Inc."})
    with sec.client() as client:
        result = download({"Acme": ACME, "Globex": GLOBEX}, tmp_path, client)
    assert (result.downloaded, result.present) == (2, 0)
    assert [str(r.url) for r in sec.requests] == [
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000123.json",
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0004567890.json",
    ]
    saved = json.loads(companyfacts_file(tmp_path, 123).read_text())
    assert saved["entityName"] == "ACME CORP"
    assert (
        companyfacts_file(tmp_path, 4567890).name == "CIK0004567890.companyfacts.json"
    )


def test_existing_files_are_not_requested_again(tmp_path: Path) -> None:
    companyfacts_file(tmp_path, 123).write_text("{}")
    sec = FakeSec({4567890: "Globex, Inc."})
    with sec.client() as client:
        result = download({"Acme": ACME, "Globex": GLOBEX}, tmp_path, client)
    assert (result.downloaded, result.present) == (1, 1)
    assert len(sec.requests) == 1
    assert companyfacts_file(tmp_path, 123).read_text() == "{}"


def test_a_wrong_name_is_not_saved_and_stops_after_the_others(tmp_path: Path) -> None:
    sec = FakeSec({123: "ACME HOLDINGS", 4567890: "Globex, Inc."})
    with (
        sec.client() as client,
        pytest.raises(ValueError, match=r"Acme \(CIK 123\).*'ACME HOLDINGS'"),
    ):
        download({"Acme": ACME, "Globex": GLOBEX}, tmp_path, client)
    assert not companyfacts_file(tmp_path, 123).exists()
    assert companyfacts_file(tmp_path, 4567890).exists()


def test_read_ciks(tmp_path: Path) -> None:
    file = tmp_path / "ciks.yaml"
    file.write_text('"Acme":\n  cik: 123\n  sec_name: "ACME CORP"\n')
    assert read_ciks(file) == {"Acme": ACME}


def test_read_ciks_rejects_an_entry_without_a_name(tmp_path: Path) -> None:
    file = tmp_path / "ciks.yaml"
    file.write_text('"Acme":\n  cik: 123\n')
    with pytest.raises(ValidationError, match="sec_name"):
        read_ciks(file)


def test_the_repository_file_lists_37_companies_with_distinct_ciks() -> None:
    companies = read_ciks(
        Path(__file__).resolve().parents[2] / "evals/datasets/financebench_ciks.yaml"
    )
    assert len(companies) == 37
    assert len({company.cik for company in companies.values()}) == 37
