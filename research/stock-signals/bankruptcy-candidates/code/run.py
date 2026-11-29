"""Find unverified bankruptcy leads using a local file and a read-only database."""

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

from bankruptcy_candidates import match_candidates  # noqa: E402

STUDY = study_dir(__file__)
ARCHIVE = Path("/media/thesix/ggTrader-data/bankruptcy/cases.zip")


def main() -> None:
    """Read the source and pin release and matching coverage in the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default="2000-01-01")
    parser.add_argument("--eval-end", default="2022-12-31")
    args = parser.parse_args()
    manifest = json.loads((STUDY / "_manifest.json").read_text())
    if ARCHIVE.stat().st_size != manifest["size"]:
        raise ValueError("Bankruptcy archive size does not match manifest")
    with ARCHIVE.open("rb") as source:
        actual_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if actual_hash != manifest["sha256"]:
        raise ValueError("Bankruptcy archive SHA-256 does not match manifest")
    with zipfile.ZipFile(ARCHIVE) as archive:
        filename = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(filename) as data:
            cases = list(csv.DictReader(io.TextIOWrapper(data, encoding="cp1252")))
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
                """
                SELECT DISTINCT ON (s.permno) s.permno, s.symbol, s.last_date, m.comp_name, m.cusip
                FROM market.stock_spans s
                LEFT JOIN kaggle_chars.mcgill_of(2) m ON m.permno = s.permno
                    AND m.date <= s.last_date
                WHERE s.release_id = 1 AND s.kind IN ('placeholder', 'spell')
                  AND s.last_date BETWEEN %s AND %s
                  AND NOT EXISTS (SELECT 1 FROM market.stock_spans later
                      WHERE later.release_id = s.release_id AND later.permno = s.permno
                        AND later.last_date > s.last_date)
                ORDER BY s.permno, s.last_date DESC, m.date DESC
            """,
                (args.eval_start, args.eval_end),
            )
            stocks = [
                {
                    "permno": p,
                    "symbol": s,
                    "last_date": d.isoformat(),
                    "company_name": n,
                    "cusip": c,
                }
                for p, s, d, n, c in cur.fetchall()
            ]
    finally:
        conn.close()
    candidates = match_candidates(cases, stocks)
    output = {
        "provenance": {
            "eval_start": args.eval_start,
            "eval_end": args.eval_end,
            "stock_release": 1,
            "mcgill_load": 2,
            "bankruptcy_manifest": "_manifest.json",
        },
        "ended_stocks": len(stocks),
        "named_stocks": sum(bool(stock["company_name"]) for stock in stocks),
        "case_count": len(cases),
        "cases_in_period": sum(
            args.eval_start[:4] <= case.get("YearFiled", "") <= args.eval_end[:4] for case in cases
        ),
        "candidates": candidates,
    }
    (STUDY / "_candidates.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
