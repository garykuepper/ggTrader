"""Run read-only native-catalog metadata probes to calibrate free-data discovery."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

KAGGLE_BLIND_QUERIES: tuple[str, ...] = (
    "PERMNO DLRET",
    "DSENAMES NAMEDT NAMEENDT",
    "CRSP.parquet",
    "CRSP",
    "financial statements SEC",
    "US stocks historical prices delisted",
)
DATACITE_QUERIES: tuple[str, ...] = (
    '"Anomaly-Driven Demand"',
    '"delisting returns" CRSP',
    '"excess bond premium" Favara',
)
HF_QUERIES: tuple[str, ...] = (
    "crsp",
    "us stocks daily",
    "options chain implied volatility",
    "earnings estimates",
)
HTTP_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("fraser-h15", "https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86"),
    (
        "sffed-fomc",
        "https://www.frbsf.org/research-and-insights/data-and-indicators/"
        "us-monetary-policy-event-study-database/",
    ),
    (
        "sec-nport",
        "https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets",
    ),
    ("eia-wti", "https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm"),
)
USER_AGENT = "ggTrader-calibration/1.0 (research@example.org)"
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_CRSP_MARKERS = ("crsp", "dsenames", "dlret", "permno")


@dataclass(frozen=True)
class ProbeResult:
    """Result of one metadata-only discovery probe."""

    channel: str
    query: str
    ok: bool
    summary: str
    hits: list[dict[str, str]]
    error: str | None = None


def _run_kaggle_csv(
    args: list[str],
    timeout: float = 30.0,
) -> tuple[list[dict[str, str]], str | None]:
    cmd = ["kaggle", *args, "--csv"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return [], str(exc)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return [], msg
    text = proc.stdout.strip()
    if not text or text.lower().startswith("no datasets found"):
        return [], None
    lines = [line for line in text.splitlines() if not line.startswith("Next Page Token =")]
    if not lines:
        return [], None
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return [{k: (v or "").strip() for k, v in row.items() if k} for row in reader], None


def probe_kaggle_datasets(query: str, max_results: int = 10) -> ProbeResult:
    """Search Kaggle dataset metadata without downloading any files."""
    rows, err = _run_kaggle_csv(["datasets", "list", "-s", query])
    if err is not None:
        return ProbeResult("kaggle-datasets", query, False, "Kaggle CLI failed", [], err)
    hits = rows[:max_results]
    return ProbeResult("kaggle-datasets", query, True, f"{len(hits)} dataset hits", hits)


def probe_kaggle_files(dataset_ref: str) -> ProbeResult:
    """List files inside a Kaggle dataset without downloading contents."""
    rows, err = _run_kaggle_csv(["datasets", "files", dataset_ref])
    if err is not None:
        return ProbeResult("kaggle-files", dataset_ref, False, "Kaggle files failed", [], err)
    return ProbeResult("kaggle-files", dataset_ref, True, f"{len(rows)} files listed", rows[:20])


def evaluate_blind_kaggle_hit(hits: list[dict[str, str]], files: list[str]) -> bool:
    """Check whether blind Kaggle results recover CRSP-style dataset or file evidence."""
    for hit in hits:
        blob = f"{hit.get('ref', '')} {hit.get('title', '')}".lower()
        if "crsp" in blob:
            return True
    for name in files:
        lower = name.lower()
        if any(marker in lower for marker in _CRSP_MARKERS):
            return True
    return False


def _fetch_json(url: str, timeout: float = 15.0) -> object:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def probe_datacite(query: str, rows: int = 5) -> ProbeResult:
    """Query DataCite DOI metadata for replication packages and academic datasets."""
    encoded = urllib.parse.urlencode({"query": query, "page[size]": str(rows)})
    url = f"https://api.datacite.org/dois?{encoded}"
    try:
        payload = _fetch_json(url)
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
        return ProbeResult("datacite", query, False, "DataCite lookup failed", [], str(exc))
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return ProbeResult("datacite", query, False, "Unexpected DataCite payload", [], "bad shape")
    hits: list[dict[str, str]] = []
    for item in payload["data"][:rows]:
        if not isinstance(item, dict):
            continue
        attrs = item.get("attributes") or {}
        titles = attrs.get("titles") or []
        title = titles[0].get("title", "") if titles and isinstance(titles[0], dict) else ""
        hits.append(
            {
                "doi": str(item.get("id", "")),
                "title": str(title),
                "publisher": str(attrs.get("publisher", "")),
                "year": str(attrs.get("publicationYear", "")),
                "url": str(attrs.get("url", "")),
            }
        )
    return ProbeResult("datacite", query, True, f"{len(hits)} DOI hits", hits)


def probe_huggingface_datasets(query: str, limit: int = 10) -> ProbeResult:
    """Query Hugging Face Hub dataset metadata without downloading dataset artifacts."""
    encoded = urllib.parse.urlencode({"search": query, "limit": str(limit)})
    url = f"https://huggingface.co/api/datasets?{encoded}"
    try:
        payload = _fetch_json(url)
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
        return ProbeResult("huggingface", query, False, "Hugging Face lookup failed", [], str(exc))
    if not isinstance(payload, list):
        return ProbeResult("huggingface", query, False, "Unexpected HF payload", [], "bad shape")
    hits: list[dict[str, str]] = []
    for item in payload[:limit]:
        if not isinstance(item, dict):
            continue
        hits.append(
            {
                "id": str(item.get("id", "")),
                "downloads": str(item.get("downloads", "")),
                "likes": str(item.get("likes", "")),
                "lastModified": str(item.get("lastModified", "")),
            }
        )
    return ProbeResult("huggingface", query, True, f"{len(hits)} dataset hits", hits)


def probe_http_endpoint(channel: str, url: str, timeout: float = 15.0) -> ProbeResult:
    """Verify reachability and page title of a public data archive endpoint."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            snippet = resp.read(65536).decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return ProbeResult(channel, url, False, "HTTP probe failed", [], str(exc))
    match = _TITLE_RE.search(snippet)
    title = re.sub(r"\s+", " ", match.group(1)).strip() if match else ""
    hit = {"url": url, "status": str(status), "title": title}
    return ProbeResult(channel, url, True, f"HTTP {status}: {title or 'no title'}", [hit])


def format_calibration_markdown(results: list[ProbeResult], blind_passed: bool) -> str:
    """Render calibration probe outcomes as a Markdown summary."""
    lines = [
        "# Stage 1 Native-Catalog Calibration Log",
        "",
        f"**Blind Kaggle CRSP rediscovery check:** {'PASS' if blind_passed else 'FAIL'}",
        "",
        "| Channel | Query / URL | OK | Summary |",
        "| --- | --- | --- | --- |",
    ]
    for res in results:
        summary = res.error if (not res.ok and res.error) else res.summary
        lines.append(f"| `{res.channel}` | `{res.query}` | {res.ok} | {summary} |")
    lines.extend(["", "## Sample Hits", ""])
    for res in results:
        if not res.hits:
            continue
        lines.append(f"### `{res.channel}` — `{res.query}`")
        for hit in res.hits[:5]:
            parts = [f"{k}={v}" for k, v in hit.items() if v]
            lines.append(f"- {', '.join(parts)}")
        lines.append("")
    return "\n".join(lines)


def run_calibration(output_path: Path | None = None) -> list[ProbeResult]:
    """Run all Stage 1 native-catalog metadata probes and optionally write Markdown output."""
    results: list[ProbeResult] = []
    kaggle_hits: list[dict[str, str]] = []
    inspected_refs: set[str] = set()
    kaggle_files: list[str] = []

    for query in KAGGLE_BLIND_QUERIES:
        res = probe_kaggle_datasets(query)
        results.append(res)
        kaggle_hits.extend(res.hits)
        prioritized = sorted(
            res.hits,
            key=lambda h: "crsp" not in f"{h.get('ref', '')} {h.get('title', '')}".lower(),
        )
        for hit in prioritized[:3]:
            ref = hit.get("ref", "")
            if ref and ref not in inspected_refs and len(inspected_refs) < 6:
                inspected_refs.add(ref)
                f_res = probe_kaggle_files(ref)
                results.append(f_res)
                kaggle_files.extend(f.get("name", "") for f in f_res.hits)

    for query in DATACITE_QUERIES:
        results.append(probe_datacite(query))

    for query in HF_QUERIES:
        results.append(probe_huggingface_datasets(query))

    for channel, url in HTTP_ENDPOINTS:
        results.append(probe_http_endpoint(channel, url))

    blind_passed = evaluate_blind_kaggle_hit(kaggle_hits, kaggle_files)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            format_calibration_markdown(results, blind_passed),
            encoding="utf-8",
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate native-catalog free data discovery without downloading bulk files."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional Markdown file path to record calibration probe results.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned queries and endpoints without making network or CLI calls.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the calibration CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        print("Kaggle queries:", ", ".join(KAGGLE_BLIND_QUERIES))
        print("DataCite queries:", ", ".join(DATACITE_QUERIES))
        print("Hugging Face queries:", ", ".join(HF_QUERIES))
        print("HTTP endpoints:", ", ".join(url for _, url in HTTP_ENDPOINTS))
        return 0
    results = run_calibration(output_path=args.output)
    ok_count = sum(1 for r in results if r.ok)
    print(f"Completed {len(results)} probes ({ok_count} succeeded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
