# C8 and B5 Free ($0) Historical Backtests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute historical after-tax backtests of both C8 (`SPY` + `SSO`) and B5 (`SPY` + `BIL`) across all three existing `$0` data sources (`Massive` 2-year on disk, `Alpaca` 10-year `2016-2026` + issuer actions, and saved `A23` 20-year `2007-2026` closes) without modifying any pinned forward file or interrupting the live collectors.

**Architecture:** Scaffold one isolated allocation study under `research/allocation/b5-c8-historical-backtests/` that builds hash-chained historical capture ledgers under git-ignored `data/b5_c8_historical/` using `ggTrader.lab.etf_capture.capture_raw` (with explicit historical clocks and modeled settlement records) and executes the already-audited B5 (`b5-volatility-overlay/code/run.py`) and C8 (`sso-allocation-review/code/option_a_pilot.py`) CLI drivers via subprocesses, producing side-by-side raw JSONs and a single consolidated plain-English report.

**Tech Stack:** Python 3.12, `ggTrader.lab` (`etf_capture`, `etf_provider_contract`, `etf_provider_adapter`, `research_accounting_journal`), `requests` (Alpaca REST SIP bars), `openpyxl`/`pandas` (State Street/ProShares issuer sheets), `scripts/study.py`, `scripts/run_tests.sh`, `scripts/run_capped.sh`, Ruff.

**Spec:** [2026-12-16 C8 and B5 Free Historical Backtests Design](../specs/2026-12-16-b5-c8-free-historical-backtests-design.md)

## Global Constraints

- **Zero `$0` budget violation & no live side effects:** `$0` sources only (no paid API calls; reserve `EodhdHistoricalSource` as an uncalled stub/protocol). Keep the production paper trader stopped, make zero broker orders, make zero database writes, and leave `data/b5_option_a/` and `data/c8_option_a/` (plus all `systemd --user` timers) completely untouched.
- **Zero edits to pinned files:** Never modify any file listed in `provenance.code_sha256` of `research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json` or `research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json`.
- **Cross-study import isolation:** `research/allocation/b5-c8-historical-backtests/code/` MUST NOT Python-import from `research/allocation/sso-allocation-review/code/` or `research/allocation/b5-volatility-overlay/code/`. Invoke their CLI entry points only via `subprocess.run` and share zero study code paths directly.
- **Library basename & study compliance:** Use unique module basenames (`b5_c8_hist_*.py`), call `ggTrader.utils.study.bootstrap(__file__)` before sibling imports, add `pytestmark = pytest.mark.study` to all study tests, and declare no test fixture touches `.env` or live network during unit tests (network adapters accept injected HTTP clients/sessions in tests).
- **Honest labeling & full disclosure:** Label every historical window as seen dates (not forward proof); label `A23` pre-2016 fills explicitly as `close_to_close_split_normalized`; report every arm that trails SPY or sets `descriptive_only = true` plainly at its measured values.
- **Tests & hygiene:** Run tests only via `scripts/run_tests.sh` (never bare `pytest`) and heavy jobs via `scripts/run_capped.sh`; keep lines within 100 chars (`ruff check .`, `ruff format --check .`); update `STUDIES_MIN_COLLECTED` in `tests/tiers.py` if net study test count changes; keep all roadmap/plan prose free of em and en dashes (`test_phase_format.py`).

## Review Focus

- **Split normalization mismatch (`A23` vs `Alpaca`/`Massive`):** Feeding split-normalized `A23` closes alongside raw unadjusted splits double-applies splits. Task 4 must explicitly emit zero synthetic splits (`splits=()`) on split-normalized `A23` bars and tag `"fill_convention": "close_to_close_split_normalized"`, pinned by `test_a23_builder_emits_no_duplicate_splits_and_tags_close_convention`.
- **Duplicate/late settlement dates (`BIL` 2008-2009 STCG & `pay_date < ex_date`):** Historical issuer rows with capital-gain columns (`BIL` 2008-12-29 / 2009-12-29 STCG) would crash `v26` fail-closed classification unless explicitly handled or modeled under a documented conservative tax assumption; Task 4 must test both ordinary/STCG handling and preserve exact recorded numbers (`test_historical_classification_handles_pre_2010_bil_rows_explicitly`).
- **273-close warm-up leakage or boundary off-by-one (`B5`):** Giving B5 fewer than 273 prior closes (or including the first scored session inside `FrozenCalibrationPrefix`) raises `ValueError` or leaks lookahead. Task 1/2/3/4 must enforce `prefix.sessions[-1] <= prior_session(eval_start)` via `test_warm_up_prefix_ends_strictly_before_eval_start`.
- **Unbounded Alpaca pagination or secret leakage in JSON provenance:** Fetching 10 years of Alpaca SIP bars handles `next_page_token` cleanly, respects `429`/`401`/`403` fail-closed rules without bypassing, reads credentials only at CLI capture time (never in tests or prompts), and strips tokens from URLs/provenance (`test_alpaca_fetcher_paginates_and_stops_cleanly_on_http_block`).
- **Cross-study import violation or accidental write to live ledgers:** `b5_c8_hist_*` refuses `--out` or `--ledger-root` inside `data/b5_option_a` or `data/c8_option_a` (`test_rejects_live_prospective_ledger_paths`).

---

### Task 1: Scaffold study and historical ledger builder library

**Files:**
- Create: `research/allocation/b5-c8-historical-backtests/` via `scripts/study.py new allocation b5-c8-historical-backtests --kind audit --placement 7`
- Create: `research/allocation/b5-c8-historical-backtests/code/b5_c8_hist_ledger.py`
- Test: `research/allocation/b5-c8-historical-backtests/code/tests/test_b5_c8_hist_ledger.py`

**Interfaces:**
- Consumes: `ggTrader.lab.etf_capture.capture_raw`, `ggTrader.lab.etf_capture.verify_ledger`, `ggTrader.lab.etf_capture.ledger_pin`, `ggTrader.utils.io.write_json`.
- Produces:
  - `HistoricalBar(session_date: date, open_price: float, close_price: float, source_tag: str)`
  - `HistoricalDividend(ex_date: date, pay_date: date, cash_amount: float, issuer: str, eligible_fraction: float, ordinary: float, tax_basis: str)`
  - `HistoricalSplit(effective_date: date, split_from: float, split_to: float, issuer: str)`
  - `build_historical_ledger(ledger_root: Path, pin_file: Path, *, prices: Mapping[str, Sequence[HistoricalBar]], dividends: Mapping[str, Sequence[HistoricalDividend]], splits: Mapping[str, Sequence[HistoricalSplit]], source_name: str, instruments: tuple[str, ...]) -> dict[str, Any]` (enforces `ledger_root` outside `data/b5_option_a` and `data/c8_option_a`, stamps `published_at <= session open - 1s` on pre-window marks so `v25`/`v26` accept historical replays without looking ahead inside a session, appends `price`, `action_coverage`, `split`, `distribution`, `receipt`, and `classification` blobs in chronological order, and writes atomic sidecar `pin_file`).
  - `build_spy_calibration_prefix(bars: Sequence[HistoricalBar], dividends: Sequence[HistoricalDividend], splits: Sequence[HistoricalSplit], *, eval_start: date, out_path: Path, count: int = 273) -> Path` (selects strictly the last `count` closes prior to `eval_start` and computes split- and dividend-aware total-return ratios matching `FrozenCalibrationPrefix` JSON schema: `{"sessions": [...], "returns": [...], "sha256": "..."}`).
  - Protocol placeholder `EodhdHistoricalSource` for future `$19.99` integration (not invoked in `$0` runs).

- [ ] **Step 1: Scaffold the study and write failing tests (`test_b5_c8_hist_ledger.py`)**
  - Run `scripts/study.py new allocation b5-c8-historical-backtests --kind audit --placement 7` (remove unused default stub files or keep clean layout verified by `study.py check`).
  - Write tests in `code/tests/test_b5_c8_hist_ledger.py` (`pytestmark = pytest.mark.study`):
    - `test_build_historical_ledger_writes_verifiable_chain_and_sidecar`
    - `test_build_spy_calibration_prefix_ends_strictly_before_eval_start`
    - `test_rejects_live_prospective_ledger_paths`
    - `test_historical_classification_handles_pre_2010_bil_rows_explicitly`
- [ ] **Step 2: Run targeted tests and verify RED**
  - `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python bash scripts/run_tests.sh research/allocation/b5-c8-historical-backtests/code/tests/test_b5_c8_hist_ledger.py -q`
- [ ] **Step 3: Implement `code/b5_c8_hist_ledger.py`**
  - Implement immutable dataclasses, path safety guard, deterministic chronological ledger capture (`capture_raw`), `FrozenCalibrationPrefix` writer, and `EodhdHistoricalSource` protocol.
- [ ] **Step 4: Run tests, Ruff, and `study.py check`; commit**
  - Re-run targeted test, `ruff check`, `ruff format --check`, `scripts/study.py check research/allocation/b5-c8-historical-backtests`. Commit cleanly.

---

### Task 2: Replay Dataset 1 - On-disk Massive 2-year pilot (`2024-12` to `2026-12`)

**Files:**
- Create: `research/allocation/b5-c8-historical-backtests/code/b5_c8_hist_massive.py`
- Create: `research/allocation/b5-c8-historical-backtests/_massive_2y_results.json` (generated by capped run)
- Test: `research/allocation/b5-c8-historical-backtests/code/tests/test_b5_c8_hist_massive.py`

**Interfaces:**
- Consumes: Read-only pilot ledgers `data/b5_option_a/pilot-2024-12-10-2026-12-09` and `data/c8_option_a/pilot-2024-12-09-2026-12-08`, plus subprocess invocations of `research/allocation/sso-allocation-review/code/option_a_pilot.py` and `research/allocation/b5-volatility-overlay/code/run.py`.
- Produces: `prepare_massive_historical_inputs(source_b5_ledger: Path, source_c8_ledger: Path, work_dir: Path) -> MassiveReplaySpec` (copies read-only records to scratch under `data/b5_c8_historical/massive-2024-2026/`, constructs 273-close `SPY` calibration prefix ending ~`2026-01`, builds modeled `receipt` + documented `classification` records into the scratch ledger without altering `data/b5_option_a/` or `data/c8_option_a/`) and CLI `main()` writing `_massive_2y_results.json`.

- [ ] **Step 1: Write failing tests (`test_b5_c8_hist_massive.py`)**
  - `test_massive_replay_spec_builds_prefix_and_never_writes_to_pilot_dir`
  - `test_cli_help` (verifying `--help` parses arguments with zero imports of heavy deps or network/disk side effects)
- [ ] **Step 2: Run targeted test and verify RED**
- [ ] **Step 3: Implement `code/b5_c8_hist_massive.py` (using argparse `--help` safe)**
- [ ] **Step 4: Run targeted tests, Ruff, and execute live local replay via `scripts/run_capped.sh`**
  - Run `PYTHONPATH=src bash scripts/run_capped.sh --mem-cap 4G /home/flynn/ggTrader/.venv/bin/python research/allocation/b5-c8-historical-backtests/code/b5_c8_hist_massive.py --out research/allocation/b5-c8-historical-backtests/_massive_2y_results.json`
  - Verify `_massive_2y_results.json` contains both C8 6-arm and B5 3-arm metrics (`after-tax return`, `max drawdown`, `Sharpe`, `descriptive_only`, `exposure_mismatch_pp`). Commit.

---

### Task 3: Capture and replay Dataset 2 - Free Alpaca SIP (`2016-01` to `2026-12`) + Issuer Actions

**Files:**
- Create: `research/allocation/b5-c8-historical-backtests/code/b5_c8_hist_alpaca.py`
- Create: `research/allocation/b5-c8-historical-backtests/_alpaca_10y_results.json` (generated by capped run)
- Test: `research/allocation/b5-c8-historical-backtests/code/tests/test_b5_c8_hist_alpaca.py`

**Interfaces:**
- Consumes: Alpaca REST bars endpoint (`https://data.alpaca.markets/v2/stocks/bars`, `timeframe=1Day`, `adjustment=raw`, `feed=sip`, paginated via `next_page_token`), `b5_c8_hist_ledger.build_historical_ledger`, and issuer distribution/split files held in `data/b5_option_a/pilot-2024-12-10-2026-12-09/issuer/` (State Street workbook) plus `ggTrader.lab.etf_provider_contract` / ProShares split & distribution loaders (`2016-2026`).
- Produces:
  - `fetch_alpaca_raw_bars(symbols: Sequence[str], start: date, end: date, *, api_key: str, api_secret: str, session: Session | None = None) -> dict[str, list[HistoricalBar]]` (fails immediately on `401`/`403`/`429` without retrying/bypassing)
  - `reconcile_alpaca_vs_massive_overlap(alpaca_bars: Mapping[str, Sequence[HistoricalBar]], massive_ledger: Path) -> dict[str, Any]` (checks max close difference across `2024-12` to `2026-12` overlap)
  - CLI `main()` building `data/b5_c8_historical/alpaca-2016-2026/` and invoking both C8 and B5 CLI runners across `2016-2026` (`2017-2026` scored after B5 273-close warm-up; C8 `2016-01` to `2026-12`).

- [ ] **Step 1: Write failing tests (`test_b5_c8_hist_alpaca.py`)**
  - `test_alpaca_fetcher_paginates_and_stops_cleanly_on_http_block`
  - `test_reconcile_alpaca_vs_massive_overlap_reports_max_diff`
  - `test_cli_help` (argument parsing without reading `.env` or network)
- [ ] **Step 2: Run targeted tests and verify RED**
- [ ] **Step 3: Implement `code/b5_c8_hist_alpaca.py`**
  - Read `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY` strictly at capture runtime via `dotenv_values(Path(".env"))` / env (never print or store keys), fetch `SPY`, `SSO`, `BIL` raw SIP bars (`2016-01-04` through latest completed NYSE close), pair with State Street `SPY`/`BIL` and ProShares `SSO` splits + dividends (`2016-2026`), reconcile overlap against Massive, build ledger, and run C8 + B5 CLI replays.
- [ ] **Step 4: Run targeted tests, Ruff, and execute Alpaca capture + replay under `scripts/run_capped.sh`**
  - Verify overlap stats against Massive and both C8 & B5 `10y` results in `_alpaca_10y_results.json`. Commit.

---

### Task 4: Build and replay Dataset 3 - Saved `A23` (`2007` to `2026`) Close-Only Ledger

**Files:**
- Create: `research/allocation/b5-c8-historical-backtests/code/b5_c8_hist_a23.py`
- Create: `research/allocation/b5-c8-historical-backtests/_a23_20y_results.json` (generated by capped run)
- Test: `research/allocation/b5-c8-historical-backtests/code/tests/test_b5_c8_hist_a23.py`

**Interfaces:**
- Consumes: `data/external/a23_inputs/MANIFEST.json`, `{SPY,SSO,BIL}.csv`, `b5_c8_hist_ledger.build_historical_ledger`, and C8/B5 CLI replay subprocesses.
- Produces: `load_a23_verified_inputs(a23_dir: Path) -> tuple[dict[str, list[HistoricalBar]], dict[str, list[HistoricalDividend]], dict[str, Any]]` (verifies SHA-256 against `MANIFEST.json`, maps `Close -> open_price = close_price` with `splits=()` because `a23_inputs` prices & dividends are already split-normalized, tags `"fill_convention": "close_to_close_split_normalized"`), and CLI `main()` building `data/b5_c8_historical/a23-2007-2026/` (`SPY` warm-up from `2006-04-27` so B5 trades `2007-05-30` to `2026-10-23`, and C8 trades `2006-06-21` to `2026-10-23`, capturing `2008-09`, `2020`, `2022`).

- [ ] **Step 1: Write failing tests (`test_b5_c8_hist_a23.py`)**
  - `test_a23_builder_verifies_sha256_before_loading`
  - `test_a23_builder_emits_no_duplicate_splits_and_tags_close_convention`
  - `test_cli_help`
- [ ] **Step 2: Run targeted tests and verify RED**
- [ ] **Step 3: Implement `code/b5_c8_hist_a23.py`**
- [ ] **Step 4: Run targeted tests, Ruff, and execute under `scripts/run_capped.sh`**
  - Verify `_a23_20y_results.json` covers `2008-09`, `2020`, and `2022` cleanly and reconciles C8/B5 arms. Commit.

---

### Task 5: Consolidated Report, Brief, Docs, Independent Review, and Full Gates

**Files:**
- Create: `research/allocation/b5-c8-historical-backtests/code/run.py` (unified CLI driver orchestrating or summarizing all 3 runs + `_summary.json`)
- Create: `research/allocation/b5-c8-historical-backtests/<YYYY-MM-DD>-b5-c8-free-historical-backtests.md` (following `research/TEMPLATE-research-report.md`)
- Create: `research/allocation/b5-c8-historical-backtests/<YYYY-MM-DD>-b5-c8-free-historical-backtests-reading.md` (plain-English summary checked with `check_reading_edition.py` if present)
- Modify: `research/allocation/b5-c8-historical-backtests/2026-12-16-b5-c8-free-historical-backtests-brief.md` (approved historical brief with N/A note on section 0 defaults if needed)
- Modify: `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`, `research/RESEARCH_SNAPSHOT.md`, `tests/tiers.py` (`STUDIES_MIN_COLLECTED`)

- [ ] **Step 1: Add `code/run.py` + `code/tests/test_run.py` (help & skip tests), verify targeted pass**
- [ ] **Step 2: Write consolidated scoreboard report and reading edition from exact raw JSON numbers** (include dataset overlap checks, per-window `CAGR`, `terminal cash`, `max drawdown`, `Sharpe`, `taxes paid`, `execution costs`, and explicit seen-date / close-only / tax-assumption limits).
- [ ] **Step 3: Synchronize docs (`roadmap.md`, `next_steps.md`, `changelog.md`, `RESEARCH_SNAPSHOT.md`) using ASCII hyphens in roadmap/phase prose.**
- [ ] **Step 4: Run `scripts/study.py check`, `scripts/verify_pins.py --summary` (`FAIL=0`), Ruff check + format check, update `STUDIES_MIN_COLLECTED` in `tests/tiers.py` to exact measured `--studies` collection count.**
- [ ] **Step 5: Obtain one independent review from a different vendor than the builder, fix any confirmed findings, rerun `scripts/run_tests.sh --full`, and report to the owner.**
