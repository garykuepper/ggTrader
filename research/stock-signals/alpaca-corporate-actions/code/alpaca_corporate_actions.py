"""Summarize corporate actions without combining securities or duplicate records."""

from typing import Any


def summarize(actions: dict[str, list[dict[str, Any]]], symbols: list[str], observed: str) -> dict:
    """Keep each record, identifying the target and buyer independently."""
    result = {symbol: [] for symbol in symbols}
    for group, records in actions.items():
        for record in records:
            for symbol in symbols:
                role = None
                identifier = record.get("cusip")
                if record.get("acquiree_symbol") == symbol:
                    role, identifier = "acquiree", record.get("acquiree_cusip")
                elif record.get("acquirer_symbol") == symbol:
                    role, identifier = "acquirer", record.get("acquirer_cusip")
                elif record.get("old_symbol") == symbol:
                    identifier = record.get("old_cusip")
                elif record.get("new_symbol") == symbol:
                    identifier = record.get("new_cusip")
                elif symbol not in (
                    record.get("symbol"),
                    record.get("old_symbol"),
                    record.get("new_symbol"),
                ):
                    continue
                terms = {
                    key: value
                    for key, value in record.items()
                    if key in {"cash", "cash_rate", "rate", "acquiree_rate", "acquirer_rate"}
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                }
                result[symbol].append(
                    {
                        "record_type": group,
                        "effective_date": record.get("effective_date")
                        or record.get("ex_date")
                        or record.get("process_date"),
                        "security_identifier": identifier,
                        "deal_role": role,
                        "acquirer_symbol": record.get("acquirer_symbol"),
                        "acquirer_cusip": record.get("acquirer_cusip"),
                        "payment_terms": {} if role == "acquirer" else terms,
                        "first_observed_at": observed,
                        "record_id": record.get("id"),
                    }
                )
    return result


def compact(records: list[dict]) -> dict:
    """Keep counts and ending or name-change records needed for the findings."""
    counts = {}
    counts_by_year = {}
    endings = []
    for record in records:
        kind = record["record_type"]
        counts[kind] = counts.get(kind, 0) + 1
        year = (record.get("effective_date") or "unknown")[:4]
        counts_by_year.setdefault(kind, {})[year] = (
            counts_by_year.setdefault(kind, {}).get(year, 0) + 1
        )
        if "merger" in kind or "worthless" in kind or "name_change" in kind:
            endings.append(
                {
                    key: value
                    for key, value in record.items()
                    if key not in {"record_id", "first_observed_at"}
                }
            )
    return {"counts": counts, "counts_by_year": counts_by_year, "records": endings}
