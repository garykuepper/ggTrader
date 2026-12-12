"""Measure retained Stooq dates and candidate delisted-stock exit matches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

from ggTrader.utils.study import bootstrap

bootstrap(__file__)


def csv_fingerprint(path: Path) -> dict[str, Any]:
    """Hash a CSV and count parsed records, handling quoted line breaks."""
    digest = hashlib.sha256()
    newline_count = 0
    has_quotes = False
    last_byte = b""
    byte_count = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            newline_count += chunk.count(b"\n")
            has_quotes = has_quotes or b'"' in chunk
            byte_count += len(chunk)
            last_byte = chunk[-1:]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        if has_quotes:
            rows = sum(1 for _ in reader)
        else:
            physical_lines = newline_count + int(bool(byte_count) and last_byte != b"\n")
            rows = max(0, physical_lines - 1)
    return {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "columns": columns,
        "rows": rows,
        "quoted_fields": has_quotes,
    }


def first_csv_differences(held: Path, publisher: Path, limit: int) -> list[dict[str, Any]]:
    """Return the first different parsed records, including either missing side."""
    differences = []
    with (
        held.open(encoding="utf-8-sig", newline="") as left,
        publisher.open(encoding="utf-8-sig", newline="") as right,
    ):
        for number, (a, b) in enumerate(
            zip_longest(csv.reader(left, strict=True), csv.reader(right, strict=True)), 1
        ):
            if a != b:
                differences.append({"row": number, "held": a, "publisher": b})
                if len(differences) >= limit:
                    break
    return differences


def parse_date(value: str) -> date | None:
    """Parse an ISO or compact calendar date, rejecting invalid records."""
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def scan_stooq(root: Path) -> dict[str, Any]:
    """Scan every record; count each file once and retain duplicate identifiers."""
    counts: Counter[str] = Counter()
    early: list[dict[str, str]] = []
    minimum = date.max
    files = 0
    empty = 0
    for path in sorted(root.rglob("*.txt")):
        files += 1
        first: date | None = None
        first_raw = "99999999"
        ids: set[str] = set()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                identifier = row.get("<TICKER>", "")
                if identifier:
                    ids.add(identifier)
                raw = row.get("<DATE>", "")
                # ISO-ordered compact dates allow the expensive validation only for minima.
                if len(raw) != 8 or not raw.isdigit():
                    continue
                if raw < first_raw:
                    value = parse_date(raw)
                    if value is not None:
                        first = value
                        first_raw = raw
        counts.update(ids)
        if first is None:
            empty += 1
            continue
        minimum = min(minimum, first)
        if first < date(2005, 2, 25):
            early.append(
                {
                    "path": str(path.relative_to(root)),
                    "date": first.isoformat(),
                    "ids": ", ".join(sorted(ids)),
                }
            )
    return {
        "files": files,
        "files_without_accepted_dates": empty,
        "earliest_date": minimum.isoformat() if minimum != date.max else None,
        "before_2005_02_25": len(early),
        "early_files": early,
        "ambiguous_ids": {key: value for key, value in sorted(counts.items()) if value > 1},
    }


def compare_exits(paths: list[Path], history: Path) -> dict[str, Any]:
    """Compare final valid prices to history dates without assuming ticker identity."""
    selected: dict[str, date] = {}
    invalid = 0
    mismatched: Counter[str] = Counter()
    incomplete: set[str] = set()
    for path in paths:
        expected = path.name.split("_")[0]
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                ticker = row.get("TICKER", "")
                value = parse_date(row.get("DATE", ""))
                if value is None:
                    invalid += 1
                if ticker != expected:
                    mismatched[f"{path.name}: {ticker}"] += 1
                    if ticker:
                        incomplete.add(expected)
                    continue
                if value is not None:
                    selected[ticker] = max(selected.get(ticker, date.min), value)
    for ticker in incomplete:
        selected.pop(ticker, None)
    candidates: list[dict[str, Any]] = []
    with history.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            ticker = row.get("ticker", "")
            value = parse_date(row.get("last_trading_date", ""))
            if ticker in selected and value is not None:
                candidates.append(
                    {
                        "ticker": ticker,
                        "arandkei_last_price": selected[ticker].isoformat(),
                        "history_last_trading": value.isoformat(),
                        "gap_days": (selected[ticker] - value).days,
                        "identity_confirmed": False,
                    }
                )
    return {
        "selected": {k: v.isoformat() for k, v in sorted(selected.items())},
        "invalid_dates": invalid,
        "mismatched_ticker_rows": dict(sorted(mismatched.items())),
        "excluded_incomplete_tickers": sorted(incomplete),
        "candidates": candidates,
    }


def wiki_candidates(selected: dict[str, str], path: Path) -> list[dict[str, Any]]:
    """Find last WIKI prices by ticker, without assuming a matching company."""
    latest: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            fields = line.split(",", 2)
            if len(fields) >= 2 and fields[0] in selected:
                latest[fields[0]] = max(latest.get(fields[0], ""), fields[1])
    candidates = []
    for ticker, last in sorted(latest.items()):
        left, right = date.fromisoformat(selected[ticker]), date.fromisoformat(last)
        candidates.append(
            {
                "ticker": ticker,
                "arandkei_last_price": left.isoformat(),
                "wiki_last_price": right.isoformat(),
                "gap_days": (left - right).days,
                "identity_confirmed": False,
            }
        )
    return candidates


def main() -> None:
    """Write raw measurements for the retained sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stooq", type=Path, required=True)
    parser.add_argument("--arandkei", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wiki", type=Path)
    parser.add_argument("--reuse-stooq", type=Path)
    args = parser.parse_args()
    result = {
        "stooq_root": str(args.stooq),
        "arandkei_root": str(args.arandkei),
        "history": str(args.history),
        "stooq": (
            json.loads(args.reuse_stooq.read_text())["stooq"]
            if args.reuse_stooq
            else scan_stooq(args.stooq)
        ),
        "arandkei": compare_exits(sorted(args.arandkei.glob("*.csv")), args.history),
    }
    if args.wiki:
        result["wiki"] = {
            "path": str(args.wiki),
            "candidates": wiki_candidates(result["arandkei"]["selected"], args.wiki),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
