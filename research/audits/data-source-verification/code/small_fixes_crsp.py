"""Fingerprint the held and Kaggle CRSP CSVs and preserve download provenance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from small_fixes import csv_fingerprint, first_csv_differences

DATASET = "meliodaz/crsp-with-mkt-ret-68-24"
LISTED_BYTES = 5263006843
FILE_CREATED = "2025-05-31T04:48:19.286000"


def write_new_json(path: Path, value: Any) -> None:
    """Create a JSON file without replacing an existing artifact."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main() -> None:
    """Save the download manifest and compare the complete CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kaggle-version", required=True)
    args = parser.parse_args()
    publisher = csv_fingerprint(args.publisher)
    record = {
        "source_id": "meliodaz-crsp-68-24",
        "url": f"https://www.kaggle.com/datasets/{DATASET}",
        "path": str(args.publisher),
        "sha256": publisher["sha256"],
        "bytes": publisher["bytes"],
        "expected_bytes": LISTED_BYTES,
        "http_status": None,
        "content_type": "",
        "complete": publisher["bytes"] == LISTED_BYTES,
        "error": None if publisher["bytes"] == LISTED_BYTES else "size_mismatch",
        "kaggle_cli_version": args.kaggle_version,
        "metadata": {
            "dataset": DATASET,
            "filename": args.publisher.name,
            "size": LISTED_BYTES,
            "creationDate": FILE_CREATED,
        },
    }
    manifest = args.publisher.parent / "MANIFEST.json"
    if not manifest.exists():
        write_new_json(manifest, [record])
    elif json.loads(manifest.read_text(encoding="utf-8")) != [record]:
        raise ValueError("Existing manifest does not match the downloaded file")
    held = csv_fingerprint(args.held)
    equal = held["sha256"] == publisher["sha256"]
    result = {
        "dataset_id": DATASET,
        "publisher_listed_bytes": LISTED_BYTES,
        "publisher_file_creation_utc_as_listed": FILE_CREATED,
        "publisher_version": None,
        "dataset_listing_last_updated": "2025-05-31T04:45:57.993000",
        "dataset_listing_command": (
            "kaggle datasets list --user meliodaz --search crsp-with-mkt-ret-68-24 --format json"
        ),
        "manifest": str(manifest),
        "held": held,
        "publisher": publisher,
        "sha256_matches": equal,
        "rows_match": held["rows"] == publisher["rows"],
        "columns_match": held["columns"] == publisher["columns"],
        "first_differences": [] if equal else first_csv_differences(args.held, args.publisher, 5),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
