"""Match bankruptcy cases to named ended securities as unverified leads."""

import re
from typing import Any


def normalize(name: str) -> str:
    """Ignore punctuation and case, while retaining company suffixes."""
    return " ".join(re.findall(r"[A-Z0-9]+", name.upper()))


def match_candidates(cases: list[dict], stocks: list[dict]) -> list[dict[str, Any]]:
    """Match exact normalized names and the calendar year of the last stock bar."""
    index: dict[tuple[str, int], list[dict]] = {}
    for case in cases:
        try:
            year = int(case["YearFiled"])
        except (ValueError, TypeError):
            continue
        name = normalize(case["NameCorp"])
        if name:
            index.setdefault((name, year), []).append(case)
    result = []
    for stock in stocks:
        key = (normalize(stock.get("company_name") or ""), int(stock["last_date"][:4]))
        for case in index.get(key, []):
            result.append(
                {
                    **stock,
                    "case_name": case["NameCorp"],
                    "case_id": case["PrimaryKey"],
                    "filing_year": key[1],
                    "route": "name",
                }
            )
    for stock in stocks:
        cusip = (stock.get("cusip") or "")[:6].upper()
        if len(cusip) != 6:
            continue
        for case in cases:
            try:
                year = int(case["YearFiled"])
            except (ValueError, TypeError):
                continue
            if (
                case.get("Cusip6", "").strip().upper() == cusip
                and abs(year - int(stock["last_date"][:4])) <= 1
            ):
                result.append(
                    {
                        **stock,
                        "case_name": case["NameCorp"],
                        "case_id": case["PrimaryKey"],
                        "filing_year": year,
                        "route": "cusip6",
                    }
                )
    return result
