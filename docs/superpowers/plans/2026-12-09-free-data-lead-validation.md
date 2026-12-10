# Free-Data Lead Downloadability & OSAP Overlap Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status** Done. Bounded probes and the held-file overlap are recorded in the
[live audit report](../../../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md).

**Goal:** Scaffold one `research/audits/free-data-lead-audit/` study that tests technical free downloadability and real schemas across all ~15 candidate leads (small samples only) and measures direct `(permno, yyyymm)` overlap between the held `OSAP` `Predictors.parquet` and held `CRSP` `crsp_1968_2024_daily_cleaned.parquet`.

**Architecture:** All study modules live under `research/audits/free-data-lead-audit/code/` (using `ggTrader.utils.study.bootstrap(__file__)`), with unit tests under `code/tests/` marked `pytest.mark.study`. Remote probes use bounded byte reads (`Range` / `<= 1 MB`) and metadata APIs (Kaggle CLI file lists, Hugging Face tree API) without touching multi-GB archives, while the `OSAP` overlap module reads only key columns via `pyarrow`.

**Tech Stack:** Python 3, `pyarrow`, stdlib (`argparse`, `csv`, `http.client`, `io`, `json`, `pathlib`, `re`, `subprocess`, `urllib.request`, `zipfile`), `pytest` (`scripts/run_tests.sh`), `scripts/study.py`, `scripts/run_capped.sh`, Ruff.

**Spec:** [2026-12-09-free-data-lead-validation-design.md](../specs/2026-12-09-free-data-lead-validation-design.md)

## Global Constraints

- Small-sample cap: remote reads/downloads must never exceed `1 MiB` (`1_048_576` bytes) per lead during this audit; reject or skip multi-GB bulk downloads.
- For a Kaggle single-file request, the listed size must fit the remaining budget. The CLI handles the transfer and extraction, and the probe caps its local read at that remaining budget.
- Respect access controls: HTTP `401`/`403`/`429`, login walls, payment-card walls, or CAPTCHAs are recorded plainly as blocked; never circumvent.
- Zero database writes and zero modifications to files under `/media/thesix/ggTrader-data/`.
- License/terms verification is omitted per owner direction (*"just check if we can download"*).
- Study rules: scaffold with `scripts/study.py new audits free-data-lead-audit --kind audit --placement 3`, call `ggTrader.utils.study.bootstrap(__file__)` before sibling imports, put study tests in `code/tests/` with `pytestmark = pytest.mark.study`, keep `run.py` CLI `--help` side-effect free, keep lines <= 100 chars, type every argument and return value, pass `ruff check .`, `scripts/study.py check`, and `scripts/run_tests.sh`.

## Review Focus

- **Server ignores HTTP `Range` and streams gigabytes:** `probe_http_sample` must bound `resp.read(max_bytes + 1)` and never drain unbounded streams. Pinned in `code/tests/test_probe_leads.py`.
- **HTML login/block page returned with HTTP `200`:** Header/schema parser must reject HTML responses (`<!doctype html`, `<html`) instead of treating HTML markup as CSV columns. Pinned in `code/tests/test_probe_leads.py`.
- **`OSAP` carry-forward rows or nulls past `CRSP` end:** Overlap calculation must drop/count null keys cleanly and report overlap separately through `202412` and rows past `202412`/`202512`. Pinned in `code/tests/test_osap_overlap.py`.
- **Top-level side effects break `test_scripts_have_help.py` or `study.py check`:** `code/run.py` must parse `--help` before importing heavy libraries (`pyarrow`) or reading disk. Pinned in `code/tests/test_run.py`.
- **Held `meliodaz` CRSP duplicates treated as new discoveries:** Audit must flag `meliodaz` files already listed in `/media/thesix/ggTrader-data/market-data/crsp-kaggle/parquet_schemas.json` and check companion files only for missing fields (volume, `DLRET`, `DSENAMES`). Pinned in `code/tests/test_probe_leads.py`.

---

### Task 1: Scaffold Study & Bounded Remote Download/Header Probe

Done. The implementation and follow-up fixes passed targeted checks and review.

**Files:**
- Scaffold: `research/audits/free-data-lead-audit/` (via `scripts/study.py new audits free-data-lead-audit --kind audit --placement 3`)
- Create: `research/audits/free-data-lead-audit/code/probe_leads.py`
- Test: `research/audits/free-data-lead-audit/code/tests/test_probe_leads.py`

**Interfaces:**
- Produces in `probe_leads.py`:
  - `LeadSpec` dataclass (`lead_id: str`, `family: str`, `kind: str`, `target: str`, `notes: str`)
  - `LeadProbeResult` dataclass (`lead_id: str`, `family: str`, `downloadable: bool`, `status: str`, `columns: list[str]`, `sample_rows: int`, `date_span: str`, `size_info: str`, `verdict: str`, `error: str | None = None`)
  - `DEFAULT_LEADS: tuple[LeadSpec, ...]` (covers all ~15 remote leads + `meliodaz` companion check + Bräuer PDF check)
  - `looks_like_html(raw: bytes) -> bool`
  - `extract_csv_header(raw: bytes) -> list[str]`
  - `probe_http_sample(lead: LeadSpec, max_bytes: int = 262_144, timeout: float = 20.0) -> LeadProbeResult`
  - `probe_huggingface_lead(lead: LeadSpec, max_bytes: int = 524_288, timeout: float = 20.0) -> LeadProbeResult`
  - `probe_kaggle_lead(lead: LeadSpec, held_files: set[str] | None = None) -> LeadProbeResult`
  - `probe_all_leads(leads: tuple[LeadSpec, ...] = DEFAULT_LEADS, held_crsp_schemas_path: Path | None = None) -> list[LeadProbeResult]`

- [x] **Step 1: Scaffold the study folder** (Done)

Run: `.venv/bin/python scripts/study.py new audits free-data-lead-audit --kind audit --placement 3`
Expected: Creates `research/audits/free-data-lead-audit/` with `code/`, `code/tests/`, `README.md`, and brief template.

- [x] **Step 2: Write failing tests in `research/audits/free-data-lead-audit/code/tests/test_probe_leads.py`** (Done)

```python
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import probe_leads as pl  # noqa: E402

pytestmark = pytest.mark.study


def test_looks_like_html_rejects_html_error_pages() -> None:
    assert pl.looks_like_html(b"<!DOCTYPE html><html><body>Login</body></html>") is True
    assert pl.looks_like_html(b"date,symbol,close\n2026-01-02,AAPL,200\n") is False


def test_probe_http_sample_bounds_read_and_rejects_html() -> None:
    lead = pl.LeadSpec("marketparquet", "equity", "http", "https://example.invalid/data.csv", "")
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 200
    resp.headers = {"Content-Length": "100"}
    resp.read.return_value = b"<html><body>Sign in</body></html>"
    with patch("probe_leads.urllib.request.urlopen", return_value=resp):
        res = pl.probe_http_sample(lead, max_bytes=1024)
    resp.read.assert_called_once_with(1024)
    assert res.downloadable is False
    assert res.verdict == "Blocked / Missing Needed Fields"


def test_probe_http_sample_extracts_csv_columns() -> None:
    lead = pl.LeadSpec("vix3m", "macro", "http", "https://example.invalid/vix3m.csv", "")
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 200
    resp.headers = {"Content-Length": "64"}
    resp.read.return_value = b"DATE,OPEN,HIGH,LOW,CLOSE\n2020-01-02,15.1,15.4,14.9,15.2\n"
    with patch("probe_leads.urllib.request.urlopen", return_value=resp):
        res = pl.probe_http_sample(lead, max_bytes=1024)
    assert res.downloadable is True
    assert res.columns == ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]


def test_probe_kaggle_lead_flags_held_meliodaz_files(tmp_path: Path) -> None:
    lead = pl.LeadSpec("meliodaz-daily", "equity", "kaggle", "meliodaz/daily-crsp-df", "")
    csv_out = "name,size,creationDate\ncrsp_1968_2024_daily_cleaned.parquet,575866343,2025-06-01\n"
    with patch("probe_leads.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = csv_out
        mock_run.return_value.stderr = ""
        res = pl.probe_kaggle_lead(lead, held_files={"crsp_1968_2024_daily_cleaned.parquet"})
    assert "download" not in mock_run.call_args.args[0]
    assert "already held" in res.size_info.lower()
```

- [x] **Step 3: Run tests to verify RED** (Done)

Run: `scripts/run_tests.sh research/audits/free-data-lead-audit/code/tests/test_probe_leads.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'probe_leads'`.

- [x] **Step 4: Implement `research/audits/free-data-lead-audit/code/probe_leads.py`** (Done)

Sample HTTP responses with a bounded read and Hugging Face files after a bounded tree listing.
Compare Kaggle file listings with `parquet_schemas.json`. Use the local Kaggle CLI for one unheld
CSV with a positive listed size within the remaining budget. Record a listing without an eligible
file as `Listed / Not Sampled` and continue after errors on individual leads.

- [x] **Step 5: Run tests and Ruff** (Done)

Run: `scripts/run_tests.sh research/audits/free-data-lead-audit/code/tests/test_probe_leads.py -q && .venv/bin/ruff check research/audits/free-data-lead-audit`
Expected: PASS.

- [x] **Step 6: Commit** (Done)

```bash
git add research/audits/free-data-lead-audit
git commit -m "feat(audit): add bounded free-data lead downloadability probes"
```

---

### Task 2: Local `OSAP` vs `CRSP` `PERMNO` Overlap Module

Done. The overlap implementation passed targeted checks and review. The subsequent
held-file run peaked at 2.02 GiB under the 6 GiB cap.

**Files:**
- Create: `research/audits/free-data-lead-audit/code/osap_overlap.py`
- Test: `research/audits/free-data-lead-audit/code/tests/test_osap_overlap.py`

**Interfaces:**
- Produces in `osap_overlap.py`:
  - `OverlapSummary` dataclass (`crsp_rows: int`, `osap_rows: int`, `crsp_permnos: int`, `osap_permnos: int`, `matched_permnos: int`, `crsp_sec_months: int`, `osap_sec_months: int`, `matched_sec_months: int`, `crsp_sec_month_pct: float`, `osap_sec_month_pct: float`, `osap_post_2024_rows: int`, `osap_post_2025_rows: int`, `osap_max_yyyymm: int`, `osap_predictor_count: int`, `sample_columns: list[str]`)
  - `compute_osap_crsp_overlap(osap_path: Path, crsp_path: Path) -> OverlapSummary`

- [x] **Step 1: Write failing tests in `research/audits/free-data-lead-audit/code/tests/test_osap_overlap.py`** (Done)

```python
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import osap_overlap as oo  # noqa: E402

pytestmark = pytest.mark.study


def test_compute_osap_crsp_overlap_measures_denominators_and_tail_rows(tmp_path: Path) -> None:
    crsp_path = tmp_path / "crsp.parquet"
    osap_path = tmp_path / "osap.parquet"
    pq.write_table(
        pa.table(
            {
                "permno": [10001, 10001, 10002],
                "year": [2024, 2024, 2024],
                "month": [11, 12, 12],
            }
        ),
        crsp_path,
    )
    pq.write_table(
        pa.table(
            {
                "permno": [10001, 10003, 10001, None],
                "yyyymm": [202412, 202412, 202601, 202412],
                "BM": [0.5, 0.7, 0.5, 0.1],
            }
        ),
        osap_path,
    )
    res = oo.compute_osap_crsp_overlap(osap_path, crsp_path)
    assert res.matched_sec_months == 1
    assert res.crsp_sec_months == 3
    assert res.osap_sec_months == 3
    assert res.osap_post_2024_rows == 1
    assert res.osap_post_2025_rows == 1
    assert res.osap_max_yyyymm == 202601
    assert res.osap_predictor_count == 1
```

- [x] **Step 2: Run tests to verify RED** (Done)

Run: `scripts/run_tests.sh research/audits/free-data-lead-audit/code/tests/test_osap_overlap.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'osap_overlap'`.

- [x] **Step 3: Implement `research/audits/free-data-lead-audit/code/osap_overlap.py`** (Done)

Read only `["permno", "yyyymm"]` from `osap_path` and `["permno", "year", "month"]` from `crsp_path` via `pyarrow.parquet.read_table`, inspect schema column names via `pq.read_schema(osap_path)`, compute distinct `(permno, yyyymm)` sets (handling null/cast safely), counts past `202412` and `202512`, and return `OverlapSummary`.

- [x] **Step 4: Run tests and Ruff** (Done)

Run: `scripts/run_tests.sh research/audits/free-data-lead-audit/code/tests/test_osap_overlap.py -q && .venv/bin/ruff check research/audits/free-data-lead-audit`
Expected: PASS.

- [x] **Step 5: Commit** (Done)

```bash
git add research/audits/free-data-lead-audit/code/osap_overlap.py research/audits/free-data-lead-audit/code/tests/test_osap_overlap.py
git commit -m "feat(audit): add local OSAP vs CRSP PERMNO overlap check"
```

---

### Task 3: Audit Driver (`code/run.py`), Live Run, Scoreboard Report & Verification

Done. All 23 lead outcomes and the overlap of 3,304,462 security-months are in the
[audit report](../../../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md).

**Files:**
- Create: `research/audits/free-data-lead-audit/code/run.py`
- Test: `research/audits/free-data-lead-audit/code/tests/test_run.py`
- Create (generated): `research/audits/free-data-lead-audit/_summary.json`
- Create: `research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md`
- Modify: `docs/changelog.md`

**Interfaces:**
- Consumes: `probe_all_leads` (`probe_leads.py`) and `compute_osap_crsp_overlap` (`osap_overlap.py`).
- Produces: `main(argv: list[str] | None = None) -> int` writing `_summary.json` + Markdown scoreboard summary.

- [x] **Step 1: Write failing driver test in `research/audits/free-data-lead-audit/code/tests/test_run.py`** (Done)

```python
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import osap_overlap as oo  # noqa: E402
import probe_leads as pl  # noqa: E402
import run as audit_run  # noqa: E402

pytestmark = pytest.mark.study


def test_main_writes_summary_json_with_mocked_probes(tmp_path: Path) -> None:
    fake_lead = pl.LeadProbeResult(
        lead_id="vix3m",
        family="macro",
        downloadable=True,
        status="HTTP 200",
        columns=["DATE", "CLOSE"],
        sample_rows=5,
        date_span="2007-2026",
        size_info="100 KB",
        verdict="Downloadable + Has Needed Fields",
    )
    fake_overlap = oo.OverlapSummary(10, 10, 2, 2, 2, 10, 10, 10, 100.0, 100.0, 0, 0, 202412, 5, ["BM"])
    with (
        patch("run.probe_all_leads", return_value=[fake_lead]),
        patch("run.compute_osap_crsp_overlap", return_value=fake_overlap),
    ):
        rc = audit_run.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    payload = json.loads((tmp_path / "_summary.json").read_text(encoding="utf-8"))
    assert payload["leads"][0]["lead_id"] == "vix3m"
    assert payload["osap_overlap"]["matched_sec_months"] == 10
```

- [x] **Step 2: Run test to verify RED** (Done)

Run: `scripts/run_tests.sh research/audits/free-data-lead-audit/code/tests/test_run.py -q`
RED failed with `AttributeError` for the missing `run.probe_all_leads` entry point.
Task 1 had already created the driver scaffold. The full study tier also found a module name
collision, so the test loads the audit driver by file path and patches that module directly.

- [x] **Step 3: Implement `research/audits/free-data-lead-audit/code/run.py`** (Done)

Parse `--out-dir`, `--skip-remote`, `--skip-osap`, `--osap-path`, `--crsp-path` before importing `osap_overlap` (or keep `pyarrow` imported inside `osap_overlap.py` / function scope so `--help` stays clean under `test_scripts_have_help.py`!). Write `_summary.json` and print a concise scoreboard table.

- [x] **Step 4: Run tests, Ruff, and `study.py check`** (Done)

Run:
```bash
scripts/run_tests.sh research/audits/free-data-lead-audit/code/tests -q
.venv/bin/ruff check .
.venv/bin/python scripts/study.py check research/audits/free-data-lead-audit
```
Expected: All pass.

- [x] **Step 5: Run live audit via `scripts/run_capped.sh` and write report** (Done)

Run:
```bash
scripts/run_capped.sh .venv/bin/python research/audits/free-data-lead-audit/code/run.py
```
Inspect `_summary.json` and write `research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md` following `research/TEMPLATE-research-report.md`, plus update `docs/changelog.md` and `STUDIES_MIN_COLLECTED` in `tests/tiers.py` if required by `--studies`.

- [x] **Step 6: Verify studies, script help and tier definitions, and commit** (Done)

Run:
```bash
.venv/bin/python scripts/study.py check research/audits/free-data-lead-audit
scripts/run_tests.sh --studies -q
scripts/run_tests.sh tests/scripts/test_scripts_have_help.py -q
scripts/run_tests.sh tests/test_tiers.py -q
git add research/audits/free-data-lead-audit docs/changelog.md docs/history.md \
  docs/roadmap.md docs/next_steps.md tests/tiers.py \
  docs/superpowers/plans/2026-12-09-free-data-lead-validation.md
git commit -m "feat(audit): run free-data lead downloadability and OSAP overlap check"
```
