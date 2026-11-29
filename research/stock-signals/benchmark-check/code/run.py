"""Compare CRSP and French returns for January 1998."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from dotenv import load_dotenv

from ggTrader.data.bars import connect_readonly
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from benchmark_check import compare  # noqa: E402

STUDY = study_dir(__file__)
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"


def main() -> None:
    """Read the pinned month from the local French archive and CRSP load 1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default="1998-01-01")
    parser.add_argument("--eval-end", default="1998-01-31")
    args = parser.parse_args()
    path = STUDY / "raw/french.zip"
    with zipfile.ZipFile(path) as archive:
        with archive.open(archive.namelist()[0]) as raw:
            lines = list(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig")))
    french = {}
    for row in lines:
        if len(row) < 5 or not row[0].strip().isdigit() or len(row[0].strip()) != 8:
            continue
        d = row[0].strip()
        date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        if args.eval_start <= date <= args.eval_end:
            french[date] = (float(row[1]), float(row[4]))
    env_path = ROOT / ".env"
    if not env_path.exists():
        common = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                cwd=ROOT,
                text=True,
            ).strip()
        )
        env_path = common.parent / ".env"
    load_dotenv(env_path)
    conn = connect_readonly()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT date, min(vwretd), max(vwretd) FROM kaggle_crsp.daily_of(1) "
                "WHERE date BETWEEN %s AND %s GROUP BY date ORDER BY date",
                (args.eval_start, args.eval_end),
            )
            db = cur.fetchall()
    finally:
        conn.close()
    if any(lo is None or lo != hi for _, lo, hi in db):
        raise ValueError("Missing or inconsistent CRSP returns")
    if {d.isoformat() for d, _, _ in db} != set(french):
        raise ValueError("CRSP and French trading dates differ")
    rows = [(d.isoformat(), lo, *french[d.isoformat()]) for d, lo, _ in db]
    result = {
        "provenance": {
            "eval_start": args.eval_start,
            "eval_end": args.eval_end,
            "crsp_load": 1,
            "french_url": URL,
            "french_version_header": lines[0][0],
            "french_size": path.stat().st_size,
            "french_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        **compare(rows),
    }
    (STUDY / "_comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
