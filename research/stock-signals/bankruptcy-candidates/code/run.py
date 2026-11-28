"""Find unverified bankruptcy leads using a local file and a read-only database."""

import argparse
import csv
import io
import json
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
    with zipfile.ZipFile(ARCHIVE) as archive:
        filename = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(filename) as data:
            cases = list(csv.DictReader(io.TextIOWrapper(data, encoding="cp1252")))
    load_dotenv(ROOT / ".env" if (ROOT / ".env").exists() else "/home/flynn/ggTrader/.env")
    conn = connect_readonly()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (s.permno) s.permno, s.symbol, s.last_date, m.comp_name
                FROM market.stock_spans s
                JOIN kaggle_chars.mcgill_of(2) m ON m.permno = s.permno
                    AND m.date <= s.last_date AND m.comp_name IS NOT NULL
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
                {"permno": p, "symbol": s, "last_date": d.isoformat(), "company_name": n}
                for p, s, d, n in cur.fetchall()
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
        "named_stocks": len(stocks),
        "case_count": len(cases),
        "candidates": candidates,
    }
    (STUDY / "_candidates.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
