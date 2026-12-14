"""The SEC's XBRL data: each company's company facts, downloaded once (step 23).

Only the evaluation uses them, as the expected values of the questions about
all companies; the system reads its values from the PDFs and never from here.
The SEC addresses companies by their CIK. A file lists each company's CIK and
its name at the SEC, and the download checks the name, so a wrong CIK can't
pass unnoticed.
"""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
# The folder in benchmarks_root.
SEC_FOLDER = "sec"


class SecCompany(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cik: int = Field(gt=0)
    # companyfacts' entityName.
    sec_name: str = Field(min_length=1)


def read_ciks(file: Path) -> dict[str, SecCompany]:
    """Company name -> its CIK and name at the SEC."""
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    return TypeAdapter(dict[str, SecCompany]).validate_python(data)


def companyfacts_file(folder: Path, cik: int) -> Path:
    return folder / f"CIK{cik:010d}.companyfacts.json"


@dataclass(frozen=True)
class DownloadResult:
    downloaded: int
    # Files already in the folder, not requested again.
    present: int


def download(
    companies: dict[str, SecCompany], folder: Path, client: httpx.Client
) -> DownloadResult:
    """Save each company's companyfacts JSON in folder, unless it is there.

    A file whose entityName isn't the listed name isn't saved; after the other
    companies, a ValueError lists every such company.
    """
    folder.mkdir(parents=True, exist_ok=True)
    downloaded = present = 0
    wrong: list[str] = []
    for name, company in companies.items():
        file = companyfacts_file(folder, company.cik)
        if file.exists():
            present += 1
            continue
        response = client.get(COMPANYFACTS_URL.format(cik=company.cik))
        response.raise_for_status()
        entity = json.loads(response.content)["entityName"]
        if entity != company.sec_name:
            wrong.append(
                f"{name} (CIK {company.cik}): the file says {company.sec_name!r}, "
                f"the SEC {entity!r}"
            )
            continue
        file.write_bytes(response.content)
        downloaded += 1
    if wrong:
        raise ValueError("Names don't match the SEC's:\n" + "\n".join(wrong))
    return DownloadResult(downloaded, present)


# The one SEC tag of each metric of company_metrics (step 23).
TAGS = {
    "equity_parent": "StockholdersEquity",
    "equity_total": (
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    ),
    "equity_noncontrolling": "MinorityInterest",
    "net_income": "NetIncomeLoss",
    "total_assets": "Assets",
}
# How far total equity may be from shareholders' equity plus non-controlling
# interests before the company is unclear, as query_metrics checks it.
TOLERANCE = Decimal(1_000_000)
# The days a value of a whole fiscal year covers: 52 or 53 weeks, or a year.
YEAR_DAYS = range(350, 381)


@dataclass(frozen=True)
class SecValue:
    value: Decimal
    # reported, calculated or parent, as company_metrics.method.
    method: str


@dataclass(frozen=True)
class SecValues:
    """A company's expected values for one fiscal year, from its 10-K."""

    fiscal_year: int
    # The 10-K's accession number and the end of its fiscal year; None
    # without a 10-K for the year.
    accession: str | None
    period_end: date | None
    # Only the metrics found; a missing one is never zero.
    values: dict[str, SecValue]
    # Total equity isn't shareholders' equity plus non-controlling interests.
    unclear: bool
    problems: list[str]


def expected_values(companyfacts: dict[str, Any], fiscal_year: int) -> SecValues:
    """The company's metrics for the fiscal year as its 10-K tags them.

    The filing is the first original 10-K whose fiscal year (fy) is the year;
    amendments and quarterly reports never count. Each metric is the tag's
    USD value with the latest end in that filing, so the previous year's
    column is left out; net income must cover a whole year. Every metric
    must end on the same date, the fiscal year's end; one that doesn't is
    left out as a problem. Total equity follows the plan's rules.
    """
    gaap: dict[str, Any] = companyfacts.get("facts", {}).get("us-gaap", {})

    def entries(tag: str) -> list[dict[str, Any]]:
        return list(gaap.get(tag, {}).get("units", {}).get("USD", []))

    tenk = [
        entry
        for tag in TAGS.values()
        for entry in entries(tag)
        if (entry["form"], entry["fy"], entry["fp"]) == ("10-K", fiscal_year, "FY")
    ]
    if not tenk:
        return SecValues(fiscal_year, None, None, {}, False, ["no 10-K for the year"])
    accession = min(tenk, key=lambda entry: (entry["filed"], entry["accn"]))["accn"]

    read: dict[str, tuple[Decimal, date]] = {}
    for metric, tag in TAGS.items():
        candidates = []
        for entry in entries(tag):
            if entry["accn"] != accession:
                continue
            end = date.fromisoformat(entry["end"])
            if metric == "net_income":
                if "start" not in entry:
                    continue
                if (end - date.fromisoformat(entry["start"])).days not in YEAR_DAYS:
                    continue
            elif "start" in entry:
                continue
            candidates.append((end, Decimal(str(entry["val"]))))
        if candidates:
            end, value = max(candidates)
            read[metric] = (value, end)

    period_end = max((end for _, end in read.values()), default=None)
    problems = [
        f"{metric} ends on {end}, not on {period_end}"
        for metric, (_, end) in read.items()
        if end != period_end
    ]
    found = {
        metric: value for metric, (value, end) in read.items() if end == period_end
    }
    values = {
        metric: SecValue(value, "reported")
        for metric, value in found.items()
        if metric != "equity_total"
    }
    total = found.get("equity_total")
    parent = found.get("equity_parent")
    noncontrolling = found.get("equity_noncontrolling")
    if total is not None:
        values["equity_total"] = SecValue(total, "reported")
    elif parent is not None and noncontrolling is not None:
        values["equity_total"] = SecValue(parent + noncontrolling, "calculated")
    elif parent is not None:
        values["equity_total"] = SecValue(parent, "parent")
    unclear = (
        total is not None
        and parent is not None
        and noncontrolling is not None
        and abs(total - parent - noncontrolling) > TOLERANCE
    )
    return SecValues(fiscal_year, accession, period_end, values, unclear, problems)
