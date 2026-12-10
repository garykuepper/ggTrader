"""Normalize and validate ETF provider fields and issuer evidence."""

import csv
import io
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

from ggTrader.lab.etf_capture import CaptureError

_MARKET_TIME = ZoneInfo("America/New_York")
_CELL_REFERENCE = re.compile(r"([A-Z]+)[1-9][0-9]*")
_XLSX_NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_SSGA_COLUMNS = {
    "TICKER": "ticker",
    "EX-DATE": "ex_date",
    "RECORD DATE": "record_date",
    "PAYABLE DATE": "pay_date",
    "DIVIDEND ($)": "dividend",
    "SHORT TERM CAPITAL GAIN ($)": "stcg",
    "LONG TERM CAPITAL GAIN ($)": "ltcg",
    "FREQUENCY": "frequency",
}


def raw_tiingo_prices(row: dict[str, Any]) -> tuple[float, float]:
    """Select documented raw fields from a synthetic Tiingo record."""
    values = (row.get("open"), row.get("close"))
    if ("adjusted" in row and row["adjusted"] is not False) or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in values
    ):
        raise CaptureError("raw open and close must be positive finite values")
    return values


def require_payable_date(
    distribution: dict[str, Any], payable: dict[str, Any] | None, *, as_of: datetime
) -> date:
    """Require independently timed payable-date evidence."""
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise CaptureError("payable cutoff must include a timezone")
    if not isinstance(payable, dict):
        raise CaptureError("missing payable evidence")
    available = payable.get("available_at")
    if (
        not isinstance(available, datetime)
        or available.tzinfo is None
        or available.utcoffset() is None
        or available.astimezone(timezone.utc) > as_of.astimezone(timezone.utc)
        or not isinstance(distribution.get("source"), str)
        or not distribution["source"].strip()
        or not isinstance(distribution.get("event_id"), str)
        or not distribution["event_id"].strip()
        or not isinstance(distribution.get("instrument"), str)
        or not distribution["instrument"].strip()
        or payable.get("source") != distribution["source"]
        or payable.get("event_id") != distribution["event_id"]
        or payable.get("instrument") != distribution["instrument"]
    ):
        raise CaptureError("missing or mismatched payable evidence")
    try:
        ex_date = date.fromisoformat(distribution["ex_date"])
        result = date.fromisoformat(payable["payable_date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CaptureError("invalid payable date evidence") from exc
    if result < ex_date:
        raise CaptureError("payable date precedes ex-date")
    return result


@dataclass(frozen=True)
class MassiveDistribution:
    """Original cash per share and its two distinct event dates."""

    ex_date: date
    payable_date: date
    per_share: float


@dataclass(frozen=True)
class MassiveSplit:
    """Effective exchange session and new-to-old split factor."""

    session_date: date
    ratio: float


def _positive_number(value: Any, field: str) -> float:
    """Return an original numeric field only if finite and strictly positive."""
    try:
        if type(value) in (float, int) and math.isfinite(value) and value > 0:
            return float(value)
    except OverflowError as exc:
        raise CaptureError(f"{field} must be a positive finite number") from exc
    raise CaptureError(f"{field} must be a positive finite number")


def _nonnegative_number(value: Any, field: str) -> float:
    """Return an original numeric field only if finite and nonnegative."""
    try:
        if type(value) in (float, int) and math.isfinite(value) and value >= 0:
            return float(value)
    except OverflowError as exc:
        raise CaptureError(f"{field} must be a nonnegative finite number") from exc
    raise CaptureError(f"{field} must be a nonnegative finite number")


def _provider_date(value: Any, field: str) -> date:
    """Parse an explicit canonical date without inferring it from a timestamp."""
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"invalid or missing {field}") from exc
    if parsed.isoformat() != value:
        raise CaptureError(f"invalid {field}")
    return parsed


def raw_massive_prices(row: dict[str, Any], *, session_date: date) -> tuple[float, float]:
    """Use only Massive raw aggregates explicitly mapped to the requested session."""
    if row.get("adjusted") is not False or row.get("price_basis", "raw") != "raw":
        raise CaptureError("Massive prices require adjusted=false and a raw price basis")
    if _provider_date(row.get("session_date"), "price session date") != session_date:
        raise CaptureError("Massive price session does not match the requested session")
    return _positive_number(row.get("o"), "raw open price"), _positive_number(
        row.get("c"), "raw close price"
    )


def normalize_massive_distribution(row: dict[str, Any]) -> MassiveDistribution:
    """Select the unadjusted dividend amount and validate both provider dates."""
    ex_date = _provider_date(row.get("ex_dividend_date"), "ex-dividend date")
    payable = _provider_date(row.get("pay_date"), "payable date")
    if payable < ex_date:
        raise CaptureError("payable date precedes ex-date")
    return MassiveDistribution(
        ex_date, payable, _positive_number(row.get("cash_amount"), "cash amount")
    )


def normalize_massive_split(row: dict[str, Any]) -> MassiveSplit:
    """Compute the split factor as new shares per old share."""
    day = _provider_date(row.get("execution_date"), "split execution date")
    old = _positive_number(row.get("split_from"), "split_from")
    new = _positive_number(row.get("split_to"), "split_to")
    return MassiveSplit(day, _positive_number(new / old, "split ratio"))


def massive_agg_session_date(bar: dict[str, Any]) -> date:
    """Map a Massive Custom Bars millisecond timestamp to its NYSE session date."""
    stamp = bar.get("t")
    if type(stamp) is not int:
        raise CaptureError("Massive aggregate requires an integer millisecond timestamp")
    seconds, millis = divmod(stamp, 1000)
    try:
        utc = datetime.fromtimestamp(seconds, tz=timezone.utc).replace(microsecond=millis * 1000)
        eastern = utc.astimezone(_MARKET_TIME)
    except (ValueError, OverflowError, OSError) as exc:
        raise CaptureError("invalid Massive aggregate timestamp") from exc
    midnight = eastern.time() == time.min
    prior_evening = (
        eastern.hour >= 21
        and eastern.minute == 0
        and eastern.second == 0
        and eastern.date() < utc.date()
    )
    if millis or not (midnight or prior_evening):
        raise CaptureError("unexpected Massive daily aggregate timestamp in New York")
    return utc.date()


def _issuer_date(value: Any, field: str, *, excel_epoch: date | None = None) -> str:
    """Normalize the issuer's calendar date or a workbook's numeric date cell."""
    if not isinstance(value, str):
        raise CaptureError(f"invalid issuer {field}")
    value = value.strip()
    try:
        if re.fullmatch(r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}", value):
            month, day, year = map(int, value.split("/"))
            return date(year, month, day).isoformat()
        if excel_epoch is not None and value.replace(".", "", 1).isdigit():
            serial = float(value)
            if not serial.is_integer():
                raise ValueError("fractional Excel date")
            return (excel_epoch + timedelta(days=int(serial))).isoformat()
        return datetime.fromisoformat(value).date().isoformat()
    except (ValueError, OverflowError) as exc:
        raise CaptureError(f"invalid issuer {field}") from exc


def _issuer_amount(value: Any, field: str) -> float:
    """Read a finite issuer cash component, with blank components treated as zero."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return 0.0
    try:
        if not isinstance(value, bool):
            amount = float(value)
            if math.isfinite(amount) and amount >= 0:
                return amount
    except (TypeError, ValueError, OverflowError):
        pass
    raise CaptureError(f"invalid issuer {field}")


def _xlsx_text(node: ElementTree.Element) -> str:
    """Join inline or shared string fragments in a workbook cell."""
    return "".join(item.text or "" for item in node.findall(".//x:t", _XLSX_NS))


def _xlsx_row(row: ElementTree.Element, shared: list[str]) -> dict[str, str]:
    """Index worksheet values by column even when blank cells are omitted."""
    columns = {}
    for cell in row.findall("x:c", _XLSX_NS):
        reference = _CELL_REFERENCE.fullmatch(cell.get("r", ""))
        if reference is None or reference[1] in columns:
            raise CaptureError("invalid or repeated State Street worksheet cell reference")
        column = reference[1]
        value = cell.findtext("x:v", default="", namespaces=_XLSX_NS)
        match cell.get("t"):
            case "s" if value:
                index = int(value)
                if not 0 <= index < len(shared):
                    raise CaptureError("invalid State Street shared string index")
                value = shared[index]
            case "inlineStr":
                value = _xlsx_text(cell)
        columns[column] = value.strip()
    return columns


def _ssga_date_in_range(ex_date: str, start: date | None, end: date | None) -> bool:
    """Return whether a parsed State Street ex-date falls inside optional bounds."""
    ex_day = date.fromisoformat(ex_date)
    return (start is None or ex_day >= start) and (end is None or ex_day <= end)


def _ssga_row(
    values: dict[str, str],
    columns: dict[str, str],
    symbol: str,
    *,
    epoch: date,
    nondividend_columns: list[str],
    start: date | None,
    end: date | None,
) -> dict[str, Any] | None:
    """Parse one matching SPY/BIL row from State Street's worksheet."""
    if values.get(columns["TICKER"], "").upper() != symbol:
        return None
    row = {field: values.get(columns[label], "") for label, field in _SSGA_COLUMNS.items()}
    row["ticker"] = symbol
    for field in ("ex_date", "record_date", "pay_date"):
        row[field] = _issuer_date(row[field], field, excel_epoch=epoch)
    if not _ssga_date_in_range(row["ex_date"], start, end):
        return None
    for field in ("dividend", "stcg", "ltcg"):
        row[field] = _issuer_amount(row[field], field)
    if symbol == "BIL" and (
        row["stcg"]
        or row["ltcg"]
        or any(
            _issuer_amount(values.get(col), "nondividend distribution")
            for col in nondividend_columns
        )
    ):
        raise CaptureError("unmodeled BIL capital gain or nondividend distribution")
    return row


def parse_ssga_distributions_xlsx(
    data: bytes, *, symbol: str = "SPY", start: date | None = None, end: date | None = None
) -> list[dict[str, Any]]:
    """Extract SPY or BIL observations from State Street's distribution worksheet."""
    if symbol not in ("SPY", "BIL"):
        raise CaptureError("State Street distribution parser requires SPY or BIL")
    if start is not None and end is not None and start > end:
        raise CaptureError("State Street filter start date must not follow end date")
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            shared = []
            names = archive.namelist()
            if "xl/sharedStrings.xml" in names:
                strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
                shared = [_xlsx_text(node) for node in strings.findall("x:si", _XLSX_NS)]
            epoch = date(1899, 12, 30)
            if "xl/workbook.xml" in names:
                workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
                props = workbook.find("x:workbookPr", _XLSX_NS)
                if props is not None and props.get("date1904") in ("1", "true"):
                    epoch = date(1904, 1, 1)
        rows = iter(sheet.findall("x:sheetData/x:row", _XLSX_NS))
        header = {col: name.upper() for col, name in _xlsx_row(next(rows), shared).items()}
        columns = {name: col for col, name in header.items()}
        if any(list(header.values()).count(label) != 1 for label in _SSGA_COLUMNS):
            raise CaptureError("State Street workbook is missing distribution columns")
        nondividend_columns = [
            col
            for col, name in header.items()
            if name.replace("-", "").replace(" ", "").startswith(("NONDIVIDEND", "RETURNOFCAPITAL"))
        ]
        result = []
        for node in rows:
            parsed = _ssga_row(
                _xlsx_row(node, shared),
                columns,
                symbol,
                epoch=epoch,
                nondividend_columns=nondividend_columns,
                start=start,
                end=end,
            )
            if parsed is not None:
                result.append(parsed)
        return result
    except CaptureError:
        raise
    except (BadZipFile, ElementTree.ParseError, KeyError, StopIteration, ValueError) as exc:
        raise CaptureError("invalid State Street distribution workbook") from exc


def parse_ssga_spy_distributions_xlsx(data: bytes) -> list[dict[str, Any]]:
    """Extract SPY observations using the original parser entry point."""
    return parse_ssga_distributions_xlsx(data)


def parse_proshares_sso_splits_csv(data: bytes) -> list[dict[str, Any]]:
    """Extract SSO split dates and new shares per old share from the issuer CSV."""
    try:
        rows = csv.DictReader(
            io.StringIO(data.decode("utf-8-sig")), skipinitialspace=True, strict=True
        )
        if not {"Symbol", "Ratio", "Date of Split"} <= set(rows.fieldnames or ()):
            raise CaptureError("ProShares split CSV is missing required columns")
        result = []
        for row in rows:
            if (row["Symbol"] or "").strip().upper() != "SSO":
                continue
            value = row["Ratio"] or ""
            if ":" in value:
                new, old = value.split(":", 1)
                ratio = _issuer_amount(new, "split numerator") / _positive_number(
                    _issuer_amount(old, "split denominator"), "issuer split denominator"
                )
            else:
                ratio = _issuer_amount(value, "split ratio")
            result.append(
                {
                    "ticker": "SSO",
                    "execution_date": _issuer_date(row["Date of Split"], "split date"),
                    "ratio": _positive_number(ratio, "issuer split ratio"),
                }
            )
        return result
    except (UnicodeError, csv.Error) as exc:
        raise CaptureError("invalid ProShares split CSV") from exc


def parse_proshares_sso_distributions_json(data: bytes) -> list[dict[str, Any]]:
    """Extract SSO payout dates and issuer-reported cash components from annual JSON."""
    try:
        rows = json.loads(data)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CaptureError("invalid ProShares distribution JSON") from exc
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise CaptureError("ProShares distribution JSON must contain a list of rows")
    result = []
    for row in rows:
        if str(row.get("Symbol", "SSO")).strip() != "SSO":
            continue
        cash_div = (
            row["CashDividendPerShare"]
            if row.get("CashDividendPerShare") is not None
            else row.get("Dividend")
        )
        result.append(
            {
                "ticker": "SSO",
                "ex_date": _issuer_date(row.get("ExDate"), "ex-date"),
                "record_date": _issuer_date(row.get("RecordDate"), "record date"),
                "pay_date": _issuer_date(row.get("PayableDate"), "payable date"),
                "dividend": _issuer_amount(cash_div, "cash dividend"),
                "stcg": _issuer_amount(row.get("ShortTermCapGains"), "short-term gain"),
                "ltcg": _issuer_amount(row.get("LongTermCapGains"), "long-term gain"),
            }
        )
    return result
