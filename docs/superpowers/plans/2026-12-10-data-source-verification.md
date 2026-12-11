# Data Source Verification Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status** Running. Phase 1 (Source inventory) Done. Phase 2 (Held data checks) Running. Gate 2 (Held data known) is open. Phase 3 (Download and profile the partial leads) is Done. Phase 4 (Retry the unverified and blocked leads) is Running alongside Phase 2 (Held data checks), whose publication-date register is complete and whose historical availability gate is open. Phase 5 (Cross-checks) is Running on held inputs. Phase 6 (Verdicts and unblock list) is Running on scoreboard validation.

**Goal:** Verify every data source ggTrader holds or is considering and publish one plain-words verdict per source, with the blocked candidates each one unblocks.

**Architecture:** One study, `research/audits/data-source-verification/`. Small focused modules under `code/` each do one job (download with hash, profile a file, check one held source, cross-check, verdict validation). `code/run.py` is a thin entry point with a phase selector. Each phase writes raw JSON or CSV beside a dated report. Phases 1 to 5 read and download only; nothing writes to the database.

**Tech Stack:** Python 3, `pyarrow`, `pandas`, `psycopg2` through `ggTrader.data.bars.connect_readonly`, stdlib `urllib`/`hashlib`/`csv`, the `kaggle` CLI, `pytest` via `scripts/run_tests.sh`, `scripts/study.py`, `scripts/run_capped.sh`, Ruff.

The [free-data lead audit](../../../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md) sampled up to 1 MiB from each of 25 free leads. This audit checks the actual data and records where each source can support a test. The [original sequential design](../../archive/2026-12-10-data-source-verification-design.md) is archived.

## Global Constraints

- One study home: `research/audits/data-source-verification/`, scaffolded with `scripts/study.py new audits data-source-verification --kind audit --placement 3`. Dated intermediate phase reports use `phases/` and the research report template. Raw results and the final scoreboard stay in the study root.
- New downloads go to a new dated folder under `/media/thesix/ggTrader-data/`, never into the repo. Every file gets a SHA-256 and a `MANIFEST.json` row. No download cap (owner, 2026-12-10); check free space first.
- Research reads and new downloads only. Retain existing downloads. The audit uses free sources and records evidence for a future load plan. A load requires separate approval and the [backup gate](../../kaggle_import_runbook.md). The audit makes no strategy performance judgments.
- A login, payment card, CAPTCHA, HTTP 401, 403 or 429 is recorded and the lead moves on.
- The SEC contact line from `~/.config/ggtrader/sec_contact` goes only in the request header to hosts ending `.sec.gov`. It never appears in prompts, code, logs, reports, manifests, error text or commits, and no other service receives it.
- Search `kaggle` first for a data task. Never print `~/.kaggle/access_token`.
- Run heavy jobs through `scripts/run_capped.sh`. It shares a lock with the test wrapper across worktrees. Run planning, small probes and code edits concurrently. Record elapsed time and peak memory in each result JSON.
- Remeasure every count and date range from the live file or table. A copied number is labelled as copied.
- Reports use no go or no-go labels and define each technical term in the sentence that uses it.
- Targeted tests only through `scripts/run_tests.sh <paths>`; never bare pytest. The orchestrator runs `--full` before each merge point. If `--studies` reports more collected tests than `STUDIES_MIN_COLLECTED` in `tests/tiers.py`, raise the constant in the same commit.
- Python: PEP 8, Google docstrings, type every argument and return, lines at most 100 characters, `argparse` and `main()` with `if __name__ == "__main__"`, `bootstrap(__file__)` before sibling imports, tests in `code/tests/` with `pytestmark = pytest.mark.study`. A study never imports another study's `code/`.
- Docs move with the work: each task that finishes a phase updates the roadmap row, this plan's status line, [next steps](../../next_steps.md) and the [changelog](../../changelog.md) in the same commit.

## Review Focus

- **Short or truncated download looks complete.** A body shorter than its declared length must be marked incomplete, never hashed as a finished file. Pinned in Task 1 (`test_download_short_body_marked_incomplete`).
- **HTML landing page saved as a data file.** A page served under a `.csv` or `.parquet` name must be rejected. Pinned in Task 1 (`test_html_body_rejected_for_data_dest`).
- **SEC contact leaks.** The contact must be absent from manifests, records, error strings and redirects off `sec.gov`. Pinned in Task 1 (`test_contact_absent_from_record_manifest_and_errors`, `test_redirect_off_sec_drops_contact`).
- **OSAP rows dated after the audit date count as available.** Month labels after the as-of month must be counted separately and never as usable. Pinned in Task 4 (`test_future_rows_reported_separately`).
- **CRSP negative prices distort the Yahoo comparison.** CRSP stores a bid-ask midpoint as a negative price; returns and comparisons must use the absolute value. Pinned in Task 3 (`test_negative_price_uses_absolute_value`).

---

## Parallel execution

| Work | Starts when | Feeds |
|---|---|---|
| Task 6c · Phase 2 (Held data checks) publication dates | Done. The register records the available evidence and unresolved dates. | Availability evidence for the specific uses considered in Task 9. |
| Task 7 · Phase 3 (Download and profile the partial leads) | Done. All 11 leads have measured profiles. | Gate 3 (Partial leads profiled). |
| Task 8 · Phase 4 (Retry the unverified and blocked leads) | Now. Use the original lead audit and download helpers. | Gate 4 (No unexplained failures). |
| Task 9 · Phase 5 (Cross-checks) | Start each comparison once its inputs are ready. Finish after the two discovery streams report. | Gate 5 (Values trusted). |
| Task 10 · Phase 6 (Verdicts and unblock list) | Start validation and roster reconciliation independently. Finalize after the evidence and cross-checks land. | Gate 6 (Scoreboard reviewed). |

Gate 2 (Held data known) remains open while the publication evidence is incomplete. A
row with an unverified historical availability date stays out of any proposed use that
requires proof it was available at the decision time. Record the gap in the scoreboard.
Discovery and comparisons of existing values by observation date can run independently.

The three initial streams use separate checkouts, output files and download directories.
The lead owns work shared across streams, including the `run.py` dispatch, study card,
roadmap, next steps, and test count floor. Each phase gets at most one independent
reviewer from a different vendor than its builder. The lead checks the figures and
fixes directly and records that as self-verification. Run the full suite against
the integrated branch before merging.

### Task 1: Scaffold the study, the download primitive and the SEC fetcher

**Files:**
- Scaffold: `research/audits/data-source-verification/`
- Create: `code/download.py`, `code/sec_fetch.py`, `code/runmeta.py`
- Test: `code/tests/test_download.py`, `code/tests/test_sec_fetch.py`, `code/tests/test_runmeta.py`

**Interfaces:**
- Produces in `download.py`:
  - `Opener = Callable[[urllib.request.Request, float], Any]` (never follows redirects itself)
  - `DownloadRecord` frozen dataclass: `source_id: str`, `url: str`, `path: str`, `sha256: str`, `bytes: int`, `expected_bytes: int | None`, `http_status: int | None`, `content_type: str`, `complete: bool`, `error: str | None`
  - `new_download_dir(root: Path, slug: str, today: date) -> Path` creates `<root>/<slug>-<YYYY-MM-DD>`, raises `FileExistsError` if present
  - `download_file(url: str, dest: Path, *, source_id: str, headers_for: Callable[[str], Mapping[str, str]] | None = None, timeout: float = 60.0, opener: Opener | None = None, max_redirects: int = 5) -> DownloadRecord`
  - `write_manifest(dest_dir: Path, records: Sequence[DownloadRecord]) -> Path`
- Produces in `sec_fetch.py`: `DEFAULT_CONTACT_PATH: Path`, `SecUserAgentMissing(RuntimeError)`, `load_contact_line(path: Path = DEFAULT_CONTACT_PATH) -> str`, `sec_headers_for(contact_line: str) -> Callable[[str], dict[str, str]]`, `download_sec_file(url: str, dest: Path, *, source_id: str, contact_path: Path = DEFAULT_CONTACT_PATH, opener: Opener | None = None) -> DownloadRecord`
- Produces in `runmeta.py`: `RunMeta` context manager; on exit `.as_dict()` returns `started_utc`, `elapsed_s`, `peak_rss_kib` (from `resource.getrusage`) and `ggTrader.utils.binding.binding()` (`git_sha`, `git_dirty`, ...).

- [x] **Step 1: Scaffold.** (Done) Run `.venv/bin/python scripts/study.py new audits data-source-verification --kind audit --placement 3`. Expected: study folder with `code/`, `code/tests/`, `README.md`, brief template and `study.toml`. Fill the brief with the spec's question and the six phases; remove scaffold stubs that no task uses.
- [x] **Step 2: Write failing tests** (Done) with a fake `Opener` (a callable returning canned status, headers and body chunks):
  - `test_download_records_sha256_and_complete`: 3-byte body, `Content-Length: 3` gives `complete=True` and the known SHA-256.
  - `test_download_short_body_marked_incomplete`: declared 10, sent 5 gives `complete=False`, `error == "short_read"`, and no file left at `dest`.
  - `test_html_body_rejected_for_data_dest`: body `<!doctype html>...` with `dest` ending `.csv` gives `error == "html_not_data"` and no file at `dest`.
  - `test_blocked_status_not_retried`: HTTP 403 makes exactly one opener call and `error == "blocked:HTTP 403"`; same for 401 and 429.
  - `test_existing_dest_not_overwritten`: existing `dest` raises `FileExistsError` before any request.
  - `test_redirect_followed_per_hop_headers`: a 302 to another host calls `headers_for` once per hop with that hop's URL.
  - `test_manifest_has_no_headers`: manifest JSON keys are exactly the `DownloadRecord` fields.
  - `test_contact_sent_only_to_sec_hosts`: `sec_headers_for("c")("https://www.sec.gov/x") == {"User-Agent": "c"}` and `{}` for `https://example.com/x` and for `https://sec.gov.evil.com/x`.
  - `test_redirect_off_sec_drops_contact`: `download_sec_file` redirected from sec.gov to another host sends no `User-Agent` on the second hop.
  - `test_contact_absent_from_record_manifest_and_errors`: with contact `secret-line`, the record, the manifest text and every error string for a 403 and a timeout exclude `secret-line`.
  - `test_missing_contact_file_raises_without_contents`: a missing or empty file raises `SecUserAgentMissing` whose message names only the file name.
  - `test_runmeta_records_elapsed_and_peak`: `elapsed_s >= 0` and `peak_rss_kib > 0`.
- [x] **Step 3: Run to confirm failure.** (Done) `scripts/run_tests.sh research/audits/data-source-verification/code/tests -q`. Observed three collection errors for the missing modules.
- [x] **Step 4: Implement** (Done) the three modules to the signatures above. Stream to `dest.with_name(dest.name + ".part")` and publish the final name only after validation. Detect leading `<!doctype html` or `<html` in data files. Follow redirects up to `max_redirects`, recomputing `headers_for(hop_url)` per hop. Record the exception class name for request failures.
- [x] **Step 5: Run to confirm pass.** (Done) The targeted run passed 21 tests. `ruff check .` and `ruff format --check .` passed.
- [x] **Step 6: Commit.** (Done) `feat(audit): scaffold data-source-verification with download and SEC fetch`.

### Task 2: Phase 1 (Source inventory)

**Files:**
- Create: `code/table_profile.py`, `code/inventory.py`, `code/run.py`
- Create results: `inventory.csv`, `_inventory_summary.json`, `phases/<date>-phase1-inventory.md`
- Test: `code/tests/test_table_profile.py`, `code/tests/test_inventory.py`, `code/tests/test_run.py`

**Interfaces:**
- Consumes: `RunMeta` (Task 1); `ggTrader.data.bars.connect_readonly() -> Any`.
- Produces in `table_profile.py`:
  - `TableProfile` frozen dataclass: `rows: int`, `columns: tuple[str, ...]`, `date_column: str | None`, `date_min: str | None`, `date_max: str | None`, `duplicate_keys: int | None`, `impossible_dates: int`
  - `profile_parquet(path: Path, *, date_column: str | None = None, key_columns: Sequence[str] = ()) -> TableProfile` (reads only the named columns)
  - `profile_csv(path: Path, *, date_column: str | None = None, key_columns: Sequence[str] = (), delimiter: str = ",") -> TableProfile`
  - `profile_sql_table(conn: Any, table: str, *, date_column: str | None = None, where: str = "") -> TableProfile` (only `SELECT`)
  - Impossible dates are those before 1900-01-01 or after today plus one day, counted and excluded from `date_min`/`date_max`.
- Produces in `inventory.py`:
  - `SourceRow` frozen dataclass: `source_id`, `family`, `status` (`held-loaded`, `held-not-loaded`, `candidate`), `location`, `fields`, `stock_id` (`PERMNO`, `ticker`, `CUSIP`, `none`), `date_span`, `rows: int | None`, `public_date_column` (a column name or `none`), `unblocks`, `measured_utc`, `note`
  - `HELD_SOURCE_SPECS: tuple[HeldSpec, ...]` covering every held source listed under Phase 1 of the spec
  - `candidate_rows(summary_path: Path) -> list[SourceRow]` reads the earlier audit's `_summary.json` and returns 25 candidate rows
  - `build_inventory(conn: Any, candidates_summary: Path) -> list[SourceRow]`; `write_inventory_csv(rows: Sequence[SourceRow], path: Path) -> None`
- Produces in `run.py`: `main(argv: list[str] | None = None) -> int` with `--phase {1,2,3,4,5,6}` and, for phase 2 only, `--only {crsp,osap,eps,other}` (Task 2 implements only `--phase 1`; later tasks add the rest; `--help` imports no pyarrow and touches no disk).

- [x] **Step 1: Write failing tests.**
  - `test_profile_parquet_counts_rows_and_dates`, `test_profile_csv_counts_duplicates_on_keys`, `test_profile_counts_impossible_dates_separately` (a `1000-01-01` and a far-future date are counted, excluded from min and max).
  - `test_profile_sql_table_issues_only_select`: a fake connection records executed statements; every statement starts with `SELECT`.
  - `test_candidate_rows_cover_25_audit_leads`: the earlier `_summary.json` yields 25 unique `source_id`s.
  - `test_every_row_has_public_date_cell`: no row has an empty `public_date_column`.
  - `test_held_specs_cover_spec_list`: ids for CRSP daily, McGill, Yahoo daily, frozen Yahoo, SPY 1993-99, SEC loads, spread, OSAP predictors, S&P 500 membership, forward collection, Gu-Kelly-Xiu, insider trades, SEC company facts, SPY holdings, S&P 500 membership features, Quandl WIKI, Stooq, Arandkei, Finzdata, Fama-French, Shiller, Alpaca SPY minute bars, Massive, State Street, ProShares all present.
  - `test_help_has_no_side_effects`: `run.py --help` exits 0 without importing `pyarrow`.
- [x] **Step 2: Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests -q`. Expected: FAIL.
- [x] **Step 3: Implement `table_profile.py`, `inventory.py` and `run.py --phase 1`.** Build `HELD_SOURCE_SPECS` from the [inventory](../../database-inventory-2026-11-26.md) and the [data README](/media/thesix/ggTrader-data/README.md). Inspect the live schema read-only before querying and use chunk-aware counts for compressed hypertables (`public.ohlcv` is filtered by venue and interval). Where no public-date column exists, write `none` and say so in `note`.
- [x] **Step 4: Run to confirm pass,** then `ruff check .` and `ruff format --check .`.
- [x] **Step 5: Run Phase 1 live.** `scripts/run_capped.sh .venv/bin/python research/audits/data-source-verification/code/run.py --phase 1`. Expected: `inventory.csv` and `_inventory_summary.json` with `elapsed_s` and `peak_rss_kib`.
- [x] **Step 6: Write the Phase 1 report** from the template using only numbers in the CSV and JSON. State which counts differ from the 2026-11-26 inventory.
- [x] **Step 7: Gate 1 (Inventory complete).** Check: every spec-listed source has a row, every count was remeasured today, every `public_date_column` cell is filled or `none`. Run `scripts/study.py check research/audits/data-source-verification`. Update roadmap row, next steps, changelog and this plan's status in the same commit. Commit `feat(audit): phase 1 source inventory`.

### Task 3: Phase 2 part 1 (CRSP daily check)

**Files:**
- Create: `code/check_crsp.py`; results `_crsp_check.json`; section in `phases/<date>-phase2-held-data.md`
- Test: `code/tests/test_check_crsp.py`

**Interfaces:**
- Consumes: `TableProfile`/`profile_parquet` and `RunMeta`.
- Produces: `crsp_integrity(path: Path, sums_path: Path) -> dict[str, Any]` (SHA-256 against `SHA256SUMS.txt`; rows; distinct PERMNOs; date range; duplicate `(permno, date)` count; years with fewer than 240 distinct dates; share of negative `prc`; share-code counts; whether a delisting-return column exists; null `ret` count). `sample_permnos(permnos: Sequence[int], n: int, seed: int) -> list[int]`. `monthly_returns_from_daily(frame: pd.DataFrame) -> pd.Series` using `abs(prc)`. `summarize_differences(diff: pd.Series) -> dict[str, float]` (`n`, `median_abs_pts`, `p95_abs_pts`, `max_abs_pts`, `share_within_0_05pts`). `compare_with_yahoo(conn: Any, permnos: Sequence[int]) -> dict[str, Any]`.

- [x] **Step 1: Write failing tests.** `test_integrity_flags_duplicate_permno_date`; `test_integrity_reports_missing_delisting_column`; `test_sample_permnos_is_deterministic_for_seed`; `test_negative_price_uses_absolute_value` (a stock priced `-10, -11` gives a +10% month, not -10%); `test_summarize_differences_values` on a known series; `test_sha_mismatch_reported_not_raised`. (Done)
- [x] **Step 2: Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_check_crsp.py -q`. Expected: FAIL. (Done)
- [x] **Step 3: Implement.** Read the 576 MB Parquet column by column. The PERMNO-to-ticker link comes from the stock-link table behind `market.stock_spans`; read its columns read-only and record them in the report. Yahoo bars come from `ggTrader.data.bars.load_bars` with its default source. Compare monthly returns over 2000-2024 for 200 linked PERMNOs (seed recorded in the JSON). (Done)
- [x] **Step 4: Run to confirm pass,** then Ruff. (Done)
- [x] **Step 5: Run live** under `GGT_RUN_MEM_MAX=6G scripts/run_capped.sh .venv/bin/python research/audits/data-source-verification/code/run.py --phase 2 --only crsp`. Expected: `_crsp_check.json` with `elapsed_s` and `peak_rss_kib`. Exit 75 means busy; wait, never bypass. (Done)
- [x] **Step 6: Write the CRSP section** of the Phase 2 report: what matched, what differed, and the missing delisting returns stated plainly. (Done)
- [x] **Step 7: Commit** `feat(audit): phase 2 CRSP daily check`. (Done)
- [x] **Step 8: Match the return measures and save the daily evidence.** (Done) Compare compounded CRSP daily returns with adjusted Yahoo closes and retain the price-only comparison for the same months. Write `_crsp_gap_diagnostics.json` from the same run to record the daily returns and the effect of replacing the biggest daily gap in each of the ten largest total-return gaps.

### Task 4: Phase 2 part 2 (OSAP predictor availability, candidate 7)

**Files:**
- Create: `code/check_osap.py`, `osap_lag_table.csv`; results `_osap_check.json`, `osap_coverage_by_predictor.csv`, `osap_coverage_by_year.csv`
- Test: `code/tests/test_check_osap.py`

**Interfaces:**
- Consumes: `RunMeta`.
- Produces: `predictor_coverage(path: Path, as_of_yyyymm: int) -> pd.DataFrame` (columns `predictor`, `first_yyyymm`, `last_yyyymm`, `nonnull_rows`, `nonnull_share`, `future_nonnull_rows`); `coverage_by_year(path: Path, predictors: Sequence[str]) -> pd.DataFrame`; `future_rows_summary(path: Path, as_of_yyyymm: int) -> dict[str, Any]`; `load_lag_table(path: Path) -> pd.DataFrame` (`predictor`, `documented_lag_months` nullable, `source_locator`, `lag_class`); `earliest_usable_yyyymm(yyyymm: int, lag_months: int) -> int`; `compare_with_mcgill(osap: pd.DataFrame, mcgill: pd.DataFrame, pairs: Mapping[str, str]) -> pd.DataFrame` (correlation and shared-row count per pair).

- [x] **Step 1: Write failing tests.** `test_predictor_coverage_first_last_and_share`; `test_future_rows_reported_separately` (rows with `yyyymm` after `as_of` appear in `future_nonnull_rows` and are excluded from `nonnull_share`); `test_earliest_usable_adds_lag_across_year_end` (`202411 + 3 -> 202502`); `test_lag_table_covers_every_predictor_column` against a small fixture Parquet; `test_compare_with_mcgill_reports_correlation`. (Done)
- [x] **Step 2: Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_check_osap.py -q`. Expected: FAIL. (Done)
- [x] **Step 3: Implement.** Read one predictor column at a time with the two key columns so memory stays bounded. Use `as_of_yyyymm = 202612` (the audit date's month); the report explains the 2027-11 labels. (Done)
- [x] **Step 4: Build the lag table.** Search the `gg-library` MCP for Chen and Zimmermann's "Open Source Cross-Sectional Asset Pricing" and record page locators for the lag rules. List the files in the OSAP dataset repo on Hugging Face and download the signal documentation file, if present, into a new dated folder with `download_file`. Write one row per predictor in `osap_lag_table.csv`. A predictor with no documented lag gets `documented_lag_months` empty and `lag_class = undocumented`. (Done)
- [x] **Step 5: Compare with McGill.** Read the McGill column names from `kaggle_chars.mcgill_of(2)`, choose a size pair and a book-to-market pair that exist in both sources, and record the chosen pairs in the JSON. (Done)
- [x] **Step 6: Run tests to pass, then run live** under `scripts/run_capped.sh` with `--phase 2 --only osap`. Expected: the three result files and `elapsed_s`, `peak_rss_kib`. (Done)
- [x] **Step 7: Write the OSAP section.** It states, with evidence, whether candidate 7's blocker is removed, the count of undocumented-lag predictors, and the earliest usable date per predictor class. (Done)
- [x] **Step 8: Commit** `feat(audit): phase 2 OSAP availability check`. (Done)

### Task 5: Phase 2 part 3 (two earnings-estimate files)

**Files:**
- Create: `code/check_eps.py`; results `_eps_check.json`; downloads under `/media/thesix/ggTrader-data/eps-estimates-2026-12-10/`
- Test: `code/tests/test_check_eps.py`

**Interfaces:**
- Consumes: `download_file`, `write_manifest`, `new_download_dir` (Task 1); `profile_parquet` (Task 2).
- Produces: `EpsProfile` frozen dataclass (`rows`, `symbols`, `date_min`, `date_max`, `duplicate_symbol_dates`, `median_gap_days`); `profile_eps(path: Path) -> EpsProfile`; `classify_date_meaning(frame: pd.DataFrame) -> str` returning `snapshot_series`, `single_snapshot` or `event_dates`; `revision_counts(frame: pd.DataFrame) -> dict[str, int]` (symbol-and-period pairs with more than one distinct `avg_estimate_current_qtr` across dates); `compare_with_yfinance(frame: pd.DataFrame, symbols: Sequence[str]) -> dict[str, Any]`.

- [x] **Step 1: Write failing tests.** `test_classify_snapshot_series` (each symbol has at least 20 dates and a median gap of at most 31 days); `test_classify_single_snapshot` (one distinct date); `test_classify_event_dates` (a few irregular dates per symbol); `test_revision_counts_finds_changed_estimates`; `test_duplicate_symbol_dates_counted`. (Done)
- [x] **Step 2: Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_check_eps.py -q`. Expected: FAIL. (Done)
- [x] **Step 3: Implement** to the signatures. `compare_with_yfinance` compares the latest file date's current-quarter average estimate with the live Yahoo estimate for 20 symbols and returns the spread of ratios. The report states it is a plausibility check, not a point-in-time check. (Done)
- [x] **Step 4: Download both files whole.** List each dataset's files through the Hugging Face tree API (`jwigginton/earnings-estimate-sp500`, `chuyin0321/earnings-estimate-stocks`), then fetch with `download_file` into a new dated folder and write the manifest. Expected: `complete=True` and the 74,376-byte and 123,905-byte sizes the earlier audit saw, or a recorded difference. (Done)
- [x] **Step 5: Run tests to pass, then run `--phase 2 --only eps`** live. (Done)
- [x] **Step 6: Write the EPS section.** Answer plainly: row count, symbols, date span, whether `date` is a snapshot date, revision count, and whether the files are a point-in-time history. (Done)
- [x] **Step 7: Commit** `feat(audit): phase 2 earnings-estimate files`. (Done)


### Task 6: Phase 2 part 4 (McGill, spread, SEC, not-loaded files, forward collection)

**Files:**
- Create: `code/check_held_other.py`; results `_held_other_check.json`; closes the Phase 2 report
- Test: `code/tests/test_check_held_other.py`

**Interfaces:**
- Consumes: `profile_parquet`, `profile_csv`, `profile_sql_table`, `RunMeta`.
- Produces: `coverage_ratio_by_year(conn: Any, table: str, universe_table: str) -> pd.DataFrame`; `spread_first_year(path: Path) -> int | None`; `not_loaded_profiles(paths: Mapping[str, Path]) -> dict[str, TableProfile]`; `expected_trading_days(start: date, end: date, holidays: Sequence[date]) -> list[date]`; `forward_collection_report(conn: Any, since: date) -> dict[str, Any]` (days collected, missed expected days, per-day row counts); `forward_vs_yahoo(conn: Any, days: Sequence[date]) -> dict[str, float]`.

- [x] **Step 1: Write failing tests.** `test_expected_trading_days_skips_weekends_and_holidays`; `test_forward_report_lists_missed_days` on a fake connection; `test_spread_first_year_reads_min_date`; `test_not_loaded_profiles_flags_impossible_dates`. (Done)
- [x] **Step 2: Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_check_held_other.py -q`. Expected: FAIL. (Done)
- [x] **Step 3: Implement.** Read table names for the forward collector from `src/ggTrader/data/forward.py`. Profile every file in the inventory's "Downloaded but not loaded" table read-only, including Gu-Kelly-Xiu (3.8 GB; run those under `scripts/run_capped.sh`). Remeasure what the McGill `large_stocks_only` and OSAP and spread `unaudited_sample` labels cover and report the spread file's first year, which the load notes left unstated. Insider-trade dates are filtered for impossible values before any extrema are reported. (Done)
- [x] **Step 4: Run tests to pass, then run `--phase 2 --only other`** live. (Done)
- [x] **Step 5: Finish the Phase 2 report** with a verdict line and an earliest-usable date for every held source. (Done)
- [ ] **Step 6: Gate 2 (Held data known).** Check: every held source has a verdict and an earliest-usable date, and the OSAP section answers candidate 7 with evidence. Run `scripts/study.py check`, update roadmap, next steps and changelog. Commit `feat(audit): phase 2 held-data checks complete`. (Running)

R15 corrected the outdated file pointer in Step 3. The audit used
[the forward schema](../../../sql/forward_schema.sql) and
[the collector](../../../scripts/forward_collect.py), then verified the columns read-only.
Step 6 is Running while Gate 2 (Held data known) awaits the design's required earliest
usable dates. The report distinguishes calendar-date uses from uses that require proof
the data was available at the time.

### Task 6b: Pre-merge rerun

The first attempt started from a clean checkout and rewrote the inventory CSV
before recording Git state. The [summary](../../../research/audits/data-source-verification/phases/_inventory_summary_rejected_csv_write.json)
and [CSV](../../../research/audits/data-source-verification/phases/inventory_rejected_csv_write.csv)
preserve that attempt. The driver now records Git state before publication.

Rerun Phase 1 (Source inventory) from a clean commit. Commit the refreshed
inventory before rerunning Phase 2 (Held data checks) with `--only other` so the
second run can record a clean checkout and the exact inventory fingerprint.
Reconcile both reports, then run the full suite before merging.
Both reruns recorded clean code revisions. Their saved inventory fingerprints
match the CSV. The lead recomputed the changed results. Anthropic reviewed the
earlier implementation. The lead's rerun check is self-verification. Gate 2
remains open because the reruns did not establish historical availability for
35 of 38 held sources. The first full-suite run flagged two parser setup calls
in the audit command-line tools and three audit tests that imported another
study's driver. The fixes preserve the CLI options and saved measurements.

### Task 6c: Phase 2 (Held data checks) publication dates

- [x] **Step 1 (Done).** Build a 38-row timing evidence register from the held-data report.
  Record source, intended use, observation label, publication evidence, earliest supported date or
  explicit unresolved reason, and scope. Identify the three local capture dates as local.
- [x] **Step 2 (Done).** Check available primary-source timing evidence for candidate 7,
  filing acceptance times, index announcements and issuer data. Give priority to sources with
  a testable publication field. For any dated examples, identify the exact records and how
  observation, release, and decision dates are related. A timing rule or one example supports only
  its measured scope. Keep candidate 7 blocked unless evidence covers its proposed inputs.
- [x] **Step 3 (Done).** Save the register and a short supplement, then remeasure how many
  earliest-usable dates are verified. Gate 2 (Held data known) still requires a verdict and a
  verified earliest-usable date for every held source. The register records three local capture dates,
  three scoped examples and 32 rows without a matched dated example.
  [Publication-date evidence](../../../research/audits/data-source-verification/phases/2026-12-10-phase2-publication-date-supplement.md).

### Task 7: Phase 3 (Download and profile the partial leads)

| Lead | What to fetch | What the profile must answer |
|---|---|---|
| `cboe-vix3m` | full CSV | Gaps, and agreement with Yahoo `^VIX3M` on shared days |
| `chicagofed-nfci` | full CSV | Weeks after 2026-04-24, and whether history is revised (compare with a FRED copy; check ALFRED vintages for pre-2011 weeks) |
| `wikimedia-pageviews` | three hourly files from different months | Delivery lag, redirects, whether bot traffic is split out |
| `equitai-pit-scores` | the 2.5 MB sample CSV | Fields, period 2018-2023, whether scores are dated by release |
| `finzdata-2008-delisted` | all three files | Last-trade dates, price coverage for the 2008-2009 dead stocks |
| `meliodaz-daily-crsp` | companion Parquet files, if they add fields CRSP lacks | Volume, delisting returns, names. Skip the 5.3 GB CSV, which is a held filename |
| `dolthub-options`, `options-dataset-hist` | table list, then one table sample each | Option quote fields, date span, symbols |
| `gdelt-v2` | one daily event file | Fields, size per day, whether a historical backfill is reachable |
| `brauer-fx-etf-pdf` | the full PDF | The paper's forecast direction (candidate A6). Read it in full; the audit read only a prefix |
| `peru-gdp-zenodo` | the dataset files named in the search result | Release dates and vintages |

**Gate 3 (Partial leads profiled):** each lead has a downloaded file with a hash or a written reason it was not downloaded, and a profile.

**Files:**
- Create: `code/leads.py`; results `_phase3_leads.json`; `phases/<date>-phase3-partial-leads.md`; downloads under a new dated directory for this phase
- Test: `code/tests/test_leads.py`

**Interfaces:**
- Consumes: `download_file`, `write_manifest`, `new_download_dir`, `profile_csv`, `profile_parquet`.
- Produces: `LeadPlan` frozen dataclass (`lead_id`, `route` in `http|kaggle|hf|zenodo`, `targets: tuple[str, ...]`, `profile_kind` in `csv|parquet|json|pdf|sample`, `questions: tuple[str, ...]`); `lead_plans() -> tuple[LeadPlan, ...]`; `SKIPPED: Mapping[str, str]` (`meliodaz-crsp-68-24`: held filename); `run_lead(plan: LeadPlan, dest_dir: Path, *, opener: Opener | None = None) -> dict[str, Any]`.

- [x] **Step 1 (Done): Write failing tests.** `test_lead_plans_cover_phase3_ids` (`cboe-vix3m`, `chicagofed-nfci`, `wikimedia-pageviews`, `equitai-pit-scores`, `finzdata-2008-delisted`, `meliodaz-daily-crsp`, `dolthub-options`, `options-dataset-hist`, `gdelt-v2`, `brauer-fx-etf-pdf`, `peru-gdp-zenodo`); `test_skipped_records_reason`; `test_run_lead_records_block_and_moves_on` (a 403 yields an error record, not an exception).
- [x] **Step 2 (Done): Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_leads.py -q`. Expected: FAIL.
- [x] **Step 3 (Done): Implement** `LEAD_PLANS` from the spec's lead table. Kaggle routes use `kaggle datasets download` with the dataset names the earlier audit recorded in its `_summary.json`. The `questions` field holds the table's "what the profile must answer" text for each lead.
- [x] **Step 4 (Done): Run tests to pass,** then run the phase live through the audit driver. Expected: each lead has a hash and a profile or a written reason.
- [x] **Step 5 (Done): Read the Bräuer PDF in full.** Extract text with the PDF library listed in `pyproject.toml` (else `pdftotext`), then read the abstract and conclusion and write the forecast-direction sentence with page locators in the report (candidate A6).
- [x] **Step 6 (Done): Write the Phase 3 report,** one row per lead with the profile fields and any unanswered question.
- [x] **Step 7 (Done): Gate 3 (Partial leads profiled).** Check: each lead has a downloaded file with a hash or a written reason. Update docs. Commit `feat(audit): phase 3 partial leads profiled`.

Gate 3 (Partial leads profiled) passed. [Measured results](../../../research/audits/data-source-verification/phases/2026-12-11-phase3-partial-leads.md).

### Task 8: Phase 4 (Retry the unverified and blocked leads)

- `eia-natgas`, `eia-heating-oil`: the audit received HTML pages. Look for the Excel or CSV links on each page. The heating-oil page tested was `pet_pri_fut_s1_d.htm`; find the matching data file for it and for natural gas.
- `bis-cbpol`: the tested URL returned 404. Find the current BIS data-portal download for central-bank policy rates.
- `fraser-h15`: retry the timed-out request with a longer read limit.
- `marketparquet`, `finra-reg-sho`, `osbap-bond-panel`, `sffed-usmpd`, `turtletrader-futures`: follow each landing page to a downloadable file or record the access restriction.
- `sec-edgar-logs`, `sec-nport`: retry through the SEC route in rule 3 only. If still blocked, record it.

**Gate 4 (No unexplained failures):** each lead now has retrieved data or a recorded reason.

**Files:**
- Create: `code/retry.py`; results `_phase4_retries.json`; `phases/<date>-phase4-retries.md`
- Test: `code/tests/test_retry.py`

**Interfaces:**
- Consumes: `download_file`, `download_sec_file`, `write_manifest`.
- Produces: `AttemptRecord` frozen dataclass (`lead_id`, `url`, `outcome`, `http_status`, `bytes`, `sha256`); `extract_data_links(html: str, base_url: str) -> list[str]` (absolute links ending `.csv`, `.xls`, `.xlsx`, `.zip`, `.json`, `.parquet`, `.gz`); `run_retries(plans: Mapping[str, Sequence[str]], fetch: Callable[[str, str], AttemptRecord], *, max_attempts: int = 2) -> dict[str, list[AttemptRecord]]`.

- [ ] **Step 1: Write failing tests.** `test_extract_data_links_resolves_relative_urls`; `test_run_retries_stops_after_two_attempts` (a third candidate is never fetched); `test_run_retries_stops_early_on_success`; `test_blocked_lead_not_retried` (a 403 ends that lead's attempts).
- [ ] **Step 2: Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_retry.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Candidate URLs for each lead come from fetching its landing page and calling `extract_data_links`. Leads: `eia-natgas`, `eia-heating-oil`, `bis-cbpol`, `fraser-h15` (longer read limit), `marketparquet`, `finra-reg-sho`, `osbap-bond-panel`, `sffed-usmpd`, `turtletrader-futures`. `sec-edgar-logs` and `sec-nport` go through `download_sec_file` only.
- [ ] **Step 4: Run tests to pass,** then `--phase 4` live. Each success is profiled with `profile_csv` or `profile_parquet` and hashed into a new dated folder.
- [ ] **Step 5: Write the Phase 4 report.** Each lead shows retrieved data or one plain reason. A landing page with no download link is described, not called dead.
- [ ] **Step 6: Gate 4 (No unexplained failures).** Update docs, run `scripts/study.py check`, commit `feat(audit): phase 4 retries`.

### Task 9: Phase 5 (Cross-checks)

**Files:**
- Create: `code/crosscheck.py`, `pit_events.csv`; results `_phase5_crosschecks.json`; `phases/<date>-phase5-crosschecks.md`
- Test: `code/tests/test_crosscheck.py`

**Interfaces:**
- Produces: `compare_series(a: pd.Series, b: pd.Series, *, tolerance: float) -> dict[str, Any]` (`n_shared`, `max_abs_diff`, `share_within_tol`, `first_mismatch_date`); `DeadStockProbe` dataclass (`name`, `tickers`, `name_patterns`); `DEAD_STOCK_PROBES: tuple[DeadStockProbe, ...]` (Lehman, Enron, Bear Stearns, Wyeth, WorldCom, Merrill, Washington Mutual, RadioShack, Bed Bath & Beyond, SVB, First Republic); `probe_presence(symbols: Mapping[str, tuple[str, str]], probe: DeadStockProbe) -> bool` (a match requires a known exit year for that probe, with the company name checked when present. Report ticker-only sightings as ambiguous. An archive ending before a company's exit cannot establish coverage through that exit); `validate_pit_table(rows: Sequence[Mapping[str, str]]) -> list[str]` (problems: fewer than five dated events for a source, empty evidence URL, `matches` not `yes` or `no`).

- [x] **Step 1 (Done): Write failing tests.** `test_compare_series_finds_first_mismatch`; `test_probe_presence_ignores_reused_ticker`; `test_probe_presence_matches_ended_ticker`; `test_validate_pit_table_requires_five_events_per_source`; `test_dead_stock_probes_has_eleven_names`.
- [x] **Step 2 (Done): Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_crosscheck.py -q`. Expected: FAIL.
- [ ] **Step 3 (Running): Implement,** then run independent comparisons on the same dates: VIX3M against Yahoo `^VIX3M`; NFCI against the FRED copy (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI`) and use ALFRED to check the boundary of the official vintage archive and sample five release dates; the Fama-French factors against Ken French's data library; OSAP size against CRSP price times shares outstanding if the actual held release contains size. The held file lacks size and the Fama–French release comparison is recorded. [Held-file results](../../../research/audits/data-source-verification/phases/2026-12-11-phase5-crosschecks.md). Check whether repeated Peru GDP keys carry conflicting values and compare GDELT event dates with the corresponding export labels.
- [ ] **Step 4: Point-in-time table.** For each source that will feed a historical test, add five dated events to `pit_events.csv` with the value in our file, an evidence URL (a dated filing, press release or archived page) and `matches`. Run `validate_pit_table` on it.
- [ ] **Step 5: Dead-stock presence.** For every source that has tickers or names, record each probe as present or absent. Report absence where the inspected source makes the check possible. Record missing identifier coverage separately.
- [ ] **Step 6: Run tests to pass,** then `--phase 5` live and write the report.
- [ ] **Step 7: Gate 5 (Values trusted).** Every source feeding a test has an independent cross-check or a written statement that none exists. Update docs, commit `feat(audit): phase 5 cross-checks`.

### Task 10: Phase 6 (Verdicts and unblock list)

The scoreboard covers the inventory and the two EPS files checked in Phase 2 (Held data checks).
Use a source for its stated purpose only. A timing-dependent use with unverified availability
requires a fix or a documented finding that the source cannot serve that purpose.
Gate 6 (Scoreboard reviewed) requires source evidence for each verdict and a documented review.

**Files:**
- Create: `code/verdicts.py`, `verdicts.csv`; `<date>-data-source-verification.md` (the scoreboard report); update `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`, `docs/history.md`, `research/WEB_RESEARCH_CANDIDATES.md` `Next` lines
- Test: `code/tests/test_verdicts.py`

**Interfaces:**
- Consumes: `SourceRow`, `inventory.csv`.
- Produces: `ALLOWED_VERDICTS = ("usable now", "usable with a fix", "dead")`; `validate_verdicts(rows: Sequence[Mapping[str, str]], inventory_ids: Collection[str]) -> list[str]` (problems: a source without a row, a verdict outside the allowed set, `usable with a fix` without a one-sentence fix and a size, `dead` without an evidence link, an empty `earliest_usable`); `check_plain_labels(text: str) -> list[str]` (flags the words go and no-go in either spelling).

- [x] **Step 1 (Done): Write failing tests.** `test_missing_source_row_reported`; `test_fix_requires_sentence_and_size`; `test_dead_requires_evidence_link`; `test_unknown_verdict_word_reported`; `test_check_plain_labels_flags_go_nogo_words`.
- [x] **Step 2 (Done): Run to confirm failure.** `scripts/run_tests.sh research/audits/data-source-verification/code/tests/test_verdicts.py -q`. Expected: FAIL.
- [ ] **Step 3 (Running): Implement,** then fill `verdicts.csv` with one row per inventory source: `source_id`, `verdict`, `fix`, `fix_size`, `earliest_usable`, `evidence`, `unblocks`, `load_order`. Every figure comes from a phase report or JSON; link each.
- [ ] **Step 4: Write the scoreboard report** from the template. Run `validate_verdicts` and `check_plain_labels` on `verdicts.csv` and the report. Expected: empty lists.
- [ ] **Step 5: Sync docs.** Roadmap row, next steps (including which sources now justify a load plan), changelog, history, and the candidates' `Next` lines. Run the `research-snapshot` skill so the verdict roster reflects the new blockers.
- [ ] **Step 6: Gate 6 (Scoreboard reviewed).** One independent reviewer checks the scoreboard against the raw JSON. The lead rechecks each reported figure and discloses self-verification. Orchestrator runs `scripts/run_tests.sh --full -q`, `ruff check .`, `ruff format --check .` and `scripts/study.py check research/audits/data-source-verification`.
- [ ] **Step 7: Commit** `feat(audit): data-source-verification scoreboard`.
