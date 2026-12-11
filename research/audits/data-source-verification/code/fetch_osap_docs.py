"""List the public OSAP repository and download only the signal documentation."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from shutil import disk_usage
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from check_osap import LAG_COLUMNS, OSAP_PATH, predictor_names
from download import NEUTRAL_USER_AGENT, download_file, new_download_dir, write_manifest
from runmeta import RunMeta

BASE_URL = "https://huggingface.co"
REPO = "OpenSourceAP/CrossSection"
REVISION_API = f"{BASE_URL}/api/datasets/{REPO}/revision"
DATA_ROOT = Path("/media/thesix/ggTrader-data")
DOC_NAMES = ("SignalDoc.csv", "SignalDoc.parquet")


def fetch_signal_documentation(day: date, slug: str, *, ref: str = "main") -> dict[str, Any]:
    """Read repository metadata and save the small documentation file in a fresh folder."""
    url = f"{REVISION_API}/{quote(ref, safe='')}?blobs=true"
    result: dict[str, Any] = {"listing_url": url, "ref": ref, "audit_date": day.isoformat()}
    request = Request(url, headers={"User-Agent": NEUTRAL_USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response:
            metadata = json.load(response)
    except HTTPError as exc:
        return {**result, "listing_http_status": exc.code}
    except (URLError, ValueError) as exc:
        return {**result, "listing_error": type(exc).__name__}

    files = {entry["rfilename"]: entry.get("size") for entry in metadata["siblings"]}
    revision = metadata["sha"]
    result.update(
        listing_http_status=200,
        revision=revision,
        files=[{"name": name, "bytes": size} for name, size in sorted(files.items())],
    )
    document = next((name for name in DOC_NAMES if name in files), None)
    if document is None:
        return {**result, "documentation": "missing"}
    if files[document] is None or disk_usage(DATA_ROOT).free <= files[document]:
        return {**result, "documentation": "unverified size or insufficient disk space"}

    directory = new_download_dir(DATA_ROOT, slug, day)
    url = f"{BASE_URL}/datasets/{REPO}/resolve/{revision}/{quote(document)}"
    record = download_file(url, directory / document, source_id="osap-signal-documentation")
    manifest = write_manifest(directory, [record])
    result.update(manifest=str(manifest), documentation=asdict(record))
    if record.complete and document.endswith(".csv"):
        with (directory / document).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            result["documentation_csv"] = {
                "columns": reader.fieldnames,
                "rows": sum(1 for _ in reader),
            }
    return result


def write_lag_template(path: Path) -> None:
    """Start a lag table with one undocumented entry per held predictor."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(LAG_COLUMNS)
        writer.writerows((name, "", "", "undocumented") for name in predictor_names(OSAP_PATH))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse arguments for the two documentation actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Save the public listing and download record.")
    action.add_argument("--init-lag-table", type=Path, help="Create a blank lag table from schema.")
    parser.add_argument("--audit-date", type=date.fromisoformat)
    parser.add_argument("--ref", default="main", help="Repository branch, tag, or commit to list.")
    parser.add_argument("--retry", action="store_true", help="Use a separate dated retry folder.")
    args = parser.parse_args(argv)
    if args.output is not None and args.audit_date is None:
        parser.error("--output requires --audit-date")
    return args


def main(argv: list[str] | None = None) -> int:
    """Write a repository listing and documentation download record."""
    args = _parse_args(argv)
    if args.init_lag_table:
        write_lag_template(args.init_lag_table)
        return 0
    slug = "osap-signal-documentation"
    if args.ref != "main":
        slug += "-release"
    if args.retry:
        slug += "-retry"
    with RunMeta() as metadata:
        record = fetch_signal_documentation(args.audit_date, slug, ref=args.ref)
    provenance = metadata.as_dict()
    record["elapsed_s"] = provenance.pop("elapsed_s")
    record["peak_rss_kib"] = provenance.pop("peak_rss_kib")
    record["started_utc"] = provenance.pop("started_utc")
    record["provenance"] = provenance
    write_json(args.output, record, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
