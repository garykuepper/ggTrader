"""Match trade rows to SEC filing acceptance clocks by exact accession number."""

from datetime import date

import pandas as pd

EVAL_START = "1900-01-01"
EVAL_END = "2026-12-11"
EASTERN = "America/New_York"
ACCESSION = r"[0-9]{10}-[0-9]{2}-[0-9]{6}|[0-9]{9,18}"
WALL_CLOCK = r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?"


def accession_keys(values: pd.Series | None) -> pd.Series:
    """Unify SEC dashed IDs and compact IDs whose leading zeroes were stripped."""
    if values is None:
        return pd.Series(dtype="string")
    text = values.astype("string").str.strip()
    return text.where(text.str.fullmatch(ACCESSION)).str.replace("-", "", regex=False).str.zfill(18)


def calendar_dates(values: pd.Series) -> pd.Series:
    """Parse dates, leaving blank and unreadable values missing."""
    return pd.to_datetime(values, format="ISO8601", errors="coerce").dt.normalize()


def public_time_for(
    form4_rows: pd.DataFrame,
    submissions: pd.DataFrame,
    *,
    eval_start: str | date = EVAL_START,
    eval_end: str | date = EVAL_END,
) -> pd.DataFrame:
    """Attach UTC acceptance by accession to eligible rows, leaving unknown clocks empty.

    Trade rows require a transaction date and may supply a filing date. The clock
    table uses `adsh` (or `accession_number`) and a timezone-free Eastern `accepted`
    timestamp. Rows with unusable dates are excluded. A missing identifier, a
    conflicting clock, or an acceptance day before the trade leaves no match.
    """
    start, end = pd.Timestamp(eval_start), pd.Timestamp(eval_end)
    trade_dates = calendar_dates(form4_rows["transaction_date"])
    eligible = trade_dates.between(start, end)
    if "filing_date" in form4_rows:
        filing_dates = calendar_dates(form4_rows["filing_date"])
        eligible &= filing_dates.between(start, end) & trade_dates.le(filing_dates)
    result = form4_rows.loc[eligible].copy()
    result["accepted_at_utc"] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[us, UTC]")

    accession_column = submissions.get("adsh", submissions.get("accession_number"))
    if "accession_number" in result and accession_column is not None:
        accepted = submissions["accepted"].astype("string").str.strip()
        naive = pd.to_datetime(
            accepted.where(accepted.str.fullmatch(WALL_CLOCK)), errors="coerce", format="ISO8601"
        )
        naive = naive.where(naive.dt.normalize().between(start, end))
        utc = naive.dt.tz_localize(EASTERN, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        clocks = pd.DataFrame({"key": accession_keys(accession_column), "utc": utc})
        unambiguous = clocks.dropna().drop_duplicates().drop_duplicates("key", keep=False)
        keys = accession_keys(result["accession_number"])
        matched = unambiguous.set_index("key")["utc"].reindex(keys).set_axis(result.index)
        accepted_dates = matched.dt.tz_convert(EASTERN).dt.tz_localize(None).dt.normalize()
        result["accepted_at_utc"] = matched.where(accepted_dates.ge(trade_dates.loc[eligible]))

    result["matched"] = result["accepted_at_utc"].notna()
    result["match_method"] = result["matched"].map({True: "accession", False: "unmatched"})
    return result
