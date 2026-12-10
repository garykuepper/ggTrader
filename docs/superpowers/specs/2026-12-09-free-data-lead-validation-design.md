# Free-Data Lead Downloadability and Schema Check — Design

**Date:** 2026-12-09
**Status:** Approved 2026-12-09
**Size:** Small change (one `research/audits/` study plus small-sample downloadability/schema probe and local `OSAP` overlap check; no database writes or multi-GB bulk loads)

---

## 1. Intent and Why

Our four `research` runs and native-catalog calibration surfaced ~15 candidate free data sources, but the reports stalled every lead behind license/terms verification. Per the owner's direction (*"just check if we can download"*), this study drops the license/terms gate and tests **technical downloadability and actual data substance** across every lead first, while checking the already-downloaded `OSAP` file locally.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Test **every candidate lead** for free, unblocked technical retrieval (HTTP `200`/`206`, `kaggle`, `huggingface`, or open API without login, payment card, CAPTCHA, or block) and inspect actual column names, formats, and date spans from a small sample/header:
  - **Equity & microstructure:** `MarketParquet`, `jwigginton/earnings-estimate-sp500`, `chuyin0321/earnings-estimate-stocks`, `equitai/point-in-time-us-equity-fundamental-scores`, `finzdata/us-stocks-2008-2009-with-delisted-companies`, `options-dataset-hist`, `DoltHub` options, `FINRA Reg SHO` pilot, and `meliodaz` companion files (checking only for fields missing from our held CRSP load).
  - **ETF, bonds & attention:** `Open Source Bond Asset Pricing`, `Wikimedia` pageviews, `SEC EDGAR` logs, `GDELT`, `SEC Form N-PORT`, and reading Bräuer's PDF directly (`A6` direction check).
  - **Macro, rates & futures:** `Peru GDP` (Zenodo), `SF Fed USMPD`, `Cboe VIX3M`, `FRASER H.15`, `Chicago Fed NFCI/ANFCI`, `BIS CBPOL`, `EIA` natural gas/heating oil, and `TurtleTrader`.
- Run a **local read-only `PERMNO` overlap check** between the already-held `/media/thesix/ggTrader-data/open-source-asset-pricing/Predictors.parquet` (`OSAP`) and `kaggle_crsp.daily_of` (blocking/unblocking `#7` without downloading anything new).
- Output a scoreboard in a `research/audits/` report and small JSON summary. Include download and
  field evidence for successful samples, `Listed / Not Sampled` for unsampled Kaggle listings,
  `Blocked / Missing Needed Fields` for observed access blocks, and
  `Unverified / Missing Needed Fields` for other probe failures.

### Non-Goals
- No legal/terms/redistribution audit (dropped by owner direction).
- No database writes or multi-GB bulk imports yet.
- No bypassing auth gates, paywalls, CAPTCHAs, or IP rate-limit blocks (if a source blocks automated access, record it as blocked and stop).

### Anti-Goals
- Downloading gigabytes before reading a header/range sample or checking file size.
- Passing a lead as usable solely from its landing-page description without inspecting real rows/columns.

---

## 3. Approach

1. **Scaffold one audit study** under `research/audits/` using `scripts/study.py new` (driver in `code/`, unit tests in `code/tests/`, report in the study folder).
2. **Pass 1 — Local `OSAP` overlap + Remote downloadability/header probes:**
   - Measure distinct `(PERMNO, yyyymm)` overlap between local `OSAP` `Predictors.parquet` and `kaggle_crsp.daily_of` (read-only), flagging carry-forward rows past December 2025.
   - For each remote lead, run a bounded metadata/byte-range/small-file probe (respecting `206 Content-Range` or bounded stream read, or Kaggle/HF file listing + single-file header sample) and record: downloadable (`Yes`/`No` + HTTP/tool status), file size, actual columns, date span, and whether it adds fields we lack.
3. **Pass 2 — Targeted deep checks on the top winners** (follow-up once Pass 1 scoreboard is in):
   - Compare `MarketParquet` vs `Alpaca` against an independent 2025–2026 SEC/exchange exit roster.
   - Check `Wikimedia` delivery lag/redirects/bot-filter breaks on a small sample of dumps.

---

## 4. Key Calls Made in This Draft (Owner to Confirm)

- **Small-sample cap *(default call)*:** Remote probes inspect headers/first ~1 MB or small single sample files only (zero multi-GB downloads during this pass).
- **Respect blocks cleanly *(default call)*:** If a site requires login, payment card, CAPTCHA, or blocks automated requests (`403`/`429`), record the block plainly without workarounds.
- **No DB writes *(default call)*:** Keep `OSAP` overlap read-only and save only small JSON/Markdown evidence in the study folder (any later bulk downloads go to `/media/thesix/ggTrader-data/`).

---

## 5. What Is Left to the Builder

Once approved:
1. Write a short implementation plan via `writing-plans`.
2. Scaffold the `research/audits/` study, implement TDD unit tests + downloadability/header probe + `OSAP` overlap check.
3. Run the live check across all ~15 leads, publish the plain scoreboard report, and verify via `scripts/run_tests.sh` and `scripts/study.py check`.
