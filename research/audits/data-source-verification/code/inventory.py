"""Build the Phase 1 source inventory from local files and live read-only tables."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ggTrader.utils.io import atomic_write_text
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from inventory_comparison import historical_comparison as historical_comparison
from inventory_readers import combine_profiles
from inventory_readers import measure as _measure
from inventory_specs import CANDIDATE_LINKS, CANDIDATE_LOCATIONS, FILES, HELD_SOURCE_SPECS, Input

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceRow:
    """One held or candidate source, with its observed coverage and availability field."""

    source_id: str
    family: str
    status: str
    location: str
    fields: str
    stock_id: str
    date_span: str
    rows: int | None
    public_date_column: str
    unblocks: str
    measured_utc: str
    note: str


def candidate_rows(summary_path: Path) -> list[SourceRow]:
    """Preserve observed candidate fields and keep unmeasured full totals blank."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = []
    for lead in summary["leads"]:
        source_id = lead["lead_id"]
        columns = lead["columns"]
        observed = lead["error"] or lead["size_info"]
        rows.append(
            SourceRow(
                source_id,
                lead["family"],
                "candidate",
                CANDIDATE_LOCATIONS[source_id],
                ", ".join(columns),
                "ticker" if "symbol" in columns else "none",
                "",
                None,
                "none",
                CANDIDATE_LINKS.get(source_id, ""),
                "",
                f"Earlier probe: {lead['status']}. {observed} "
                f"Copied sample rows: {lead['sample_rows']}. "
                f"Copied sample span: {lead['date_span'] or 'none'}. "
                "Full inventory unmeasured. No public-date column verified.",
            )
        )
    return rows


def _location(source: Input, data: Path) -> str:
    if source.reader == "sql":
        return f"{source.location} WHERE {source.where}" if source.where else str(source.location)
    if source.reader == "catalog":
        return str(source.location)
    return str(data / Path(source.location))


def build_inventory(conn: Any, candidates_summary: Path) -> list[SourceRow]:
    """Measure every held input and append candidate observations from the prior audit."""
    return list(_iter_inventory(conn, candidates_summary))


def _iter_inventory(
    conn: Any, candidates_summary: Path, *, cached: Mapping[str, SourceRow] | None = None
) -> Iterator[SourceRow]:
    """Yield each source so the driver can save completed local-file measurements."""
    root = bootstrap(__file__)
    data = Path(os.environ.get("GGT_INVENTORY_PROJECT_DATA", root / "data"))
    for spec in HELD_SOURCE_SPECS:
        if spec.status == FILES and cached and spec.source_id in cached:
            LOG.info("Resuming %s from the checkpoint", spec.source_id)
            yield cached[spec.source_id]
            continue
        LOG.info("Measuring %s", spec.source_id)
        parts = [(source, _measure(conn, source, data)) for source in spec.inputs]
        profile = combine_profiles(result for _, result in parts if result is not None)
        date_span = ""
        notes = [spec.note] if spec.note else []
        if profile:
            if profile.date_min:
                date_span = f"{profile.date_min} to {profile.date_max}"
            if profile.date_column:
                notes.append(f"Date span uses {profile.date_column}.")
            if profile.impossible_dates:
                notes.append(
                    f"Out-of-range dates excluded from the span: {profile.impossible_dates}."
                )
            if profile.unparseable_dates:
                notes.append(f"Blank or unparseable dates: {profile.unparseable_dates}.")
            for _, result in parts:
                if result is None or not result.date_column:
                    continue
                if result.date_min is None and not result.impossible_dates:
                    notes.append(f"No parseable dates in {result.date_column}.")
                elif result.unreadable_date_inputs:
                    notes.append(
                        f"No parseable dates in {result.date_column} "
                        f"for {result.unreadable_date_inputs} of the files."
                    )
            if len(parts) > 1:
                notes.append(
                    "Measured counts by input: "
                    + ", ".join(
                        f"{_location(source, data)} = {result.rows}"
                        for source, result in parts
                        if result is not None
                    )
                    + "."
                )
        if spec.public_date_column == "none":
            notes.append("No public-date column verified.")
        yield SourceRow(
            spec.source_id,
            spec.family,
            spec.status,
            "; ".join(_location(source, data) for source in spec.inputs),
            ", ".join(profile.columns) if profile else "",
            spec.stock_id,
            date_span,
            profile.rows if profile else None,
            spec.public_date_column,
            spec.unblocks,
            datetime.now(UTC).isoformat() if profile else "",
            " ".join(notes),
        )
    yield from candidate_rows(candidates_summary)


def write_inventory_csv(rows: Sequence[SourceRow], path: Path) -> None:
    """Write rows with a stable field order and blank unknown counts."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(SourceRow)])
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    atomic_write_text(path, stream.getvalue())
