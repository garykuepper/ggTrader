"""Fetch a small corporate-actions pilot; raw answers must stay out of git."""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import dotenv_values

from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from alpaca_corporate_actions import compact, summarize  # noqa: E402

STUDY = study_dir(__file__)
URL = "https://data.alpaca.markets/v1/corporate-actions"
TYPES = (
    "cash_merger,stock_merger,stock_and_cash_merger,worthless_removal,"
    "name_change,cash_dividend,stock_dividend"
)
PROBE_NOTE = (
    "An earlier PXD probe has the same response hash as 18-PXD.json; "
    "its request parameters and time were not retained."
)


def main() -> None:
    """Request each sample and record provenance and a compact summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default="2016-01-01")
    parser.add_argument("--eval-end", default="2026-11-28")
    parser.add_argument("--saved", action="store_true", help="Rebuild from the saved raw responses")
    args = parser.parse_args()
    if args.saved:
        previous = json.loads((STUDY / "_summary.json").read_text())
        summary = {}
        for request in previous["requests"]:
            symbol = request["parameters"]["symbols"]
            body = (STUDY / "raw" / request["file"]).read_bytes()
            if hashlib.sha256(body).hexdigest() != request["sha256"]:
                raise ValueError(f"Raw response hash mismatch: {request['file']}")
            records = summarize(
                json.loads(body)["corporate_actions"], [symbol], request["first_observed_at"]
            )[symbol]
            summary.setdefault(symbol, []).extend(records)
        previous["symbols"] = {symbol: compact(records) for symbol, records in summary.items()}
        previous["provenance"]["note"] = "Small selected sample, not a coverage estimate."
        previous["provenance"]["probe"] = PROBE_NOTE
        (STUDY / "_summary.json").write_text(json.dumps(previous, indent=2) + "\n")
        return
    env_path = ROOT / ".env"
    if not env_path.is_file():
        common = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                cwd=ROOT,
                text=True,
            ).strip()
        )
        env_path = common.parent / ".env"
    env = dotenv_values(env_path)
    headers = {
        "APCA-API-KEY-ID": env["APCA_API_KEY_ID"],
        "APCA-API-SECRET-KEY": env["APCA_API_SECRET_KEY"],
    }
    pilot = json.loads(
        (ROOT / "research/stock-signals/forward-check/_source_pilot.json").read_text()
    )
    symbols = [s for row in pilot["sip_followup"]["delisted"].values() for s in row["requested"]]
    symbols += ["SIVBQ", "SAVEQ"]
    raw = STUDY / "raw"
    raw.mkdir(exist_ok=True)
    summary = {symbol: [] for symbol in symbols}
    requests_made = []
    for symbol in symbols:
        token = None
        while True:
            if len(requests_made) >= 40:
                raise RuntimeError("Request limit reached before all pages were retrieved")
            params = {
                "symbols": symbol,
                "types": TYPES,
                "start": args.eval_start,
                "end": args.eval_end,
                "limit": 1000,
            }
            if token:
                params["page_token"] = token
            response = requests.get(URL, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            observed = datetime.now(timezone.utc).isoformat()
            body = response.content
            name = f"{len(requests_made) + 1:02d}-{symbol}.json"
            (raw / name).write_bytes(body)
            payload = response.json()
            summary[symbol].extend(
                summarize(payload["corporate_actions"], [symbol], observed)[symbol]
            )
            requests_made.append(
                {
                    "url": URL,
                    "parameters": params,
                    "file": name,
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "first_observed_at": observed,
                }
            )
            token = payload.get("next_page_token")
            time.sleep(0.4)
            if not token:
                break
    (STUDY / "_summary.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "source": "Alpaca corporate actions data API",
                    "eval_start": args.eval_start,
                    "eval_end": args.eval_end,
                    "note": "Small selected sample, not a coverage estimate.",
                    "probe": PROBE_NOTE,
                },
                "requests": requests_made,
                "symbols": {symbol: compact(records) for symbol, records in summary.items()},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
