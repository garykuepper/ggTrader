# C8 Option A Live Capture and Multi-Year Pilot Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` (`codex/gpt-6.2-sol` implementers + cross-vendor review via `antigravity/gemini-4-neon` and `claudeAgent/claude-sonnet-5-5`). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolve the remaining pre-activation blockers for `C8` Option A (`Massive Stocks Basic` `$0/mo` + `State Street` `SPY` / `ProShares` `SSO` issuer supplements), implement rate-limited authenticated capture + multi-year (`2024–2027`) after-tax `v25` runner support (dividends, splits, `2026->2027` tax funding, terminal pending settlement), and run a live Option A pilot capture & accounting dry-run so prospective registration (`--eval-end 2027-09-30`) is ready for final owner approval.

**Architecture:** Keep reusable verification, timestamp mapping, rate-limited Massive REST + issuer workbook/API fetching, and batched ledger resolution inside `src/ggTrader/lab/`. Keep the study-specific multi-year Option A accounting driver and pilot summary inside `research/allocation/sso-allocation-review/code/`. Preserve the existing offline synthetic fixture (`EVAL_START="2025-12-29"`, `EVAL_END="2026-01-08"`) and all historical reports untouched. Keep `MASSIVE_API_KEY` and raw vendor bytes strictly out of git and tests (`.env` + `.gitignore`d `data/c8_option_a/`).

**Tech Stack:** Python 3.12, `urllib.request`, `zipfile`/`xml.etree.ElementTree`, `pandas_market_calendars`, `ggTrader.lab` (`etf_capture`, `etf_provider_contract`, `etf_provider_adapter`, `research_accounting_caller`, `research_accounting_journal`), `scripts/run_tests.sh`, Ruff.

---

## Global Constraints

- **Paper freeze & billing guard:** Keep paper trader and cron stopped; zero live orders, Alpaca calls, DB bulk loads, or paid data subscriptions (`$0/mo` Option A only).
- **Secret & license hygiene:** Never echo, log, commit, or include `MASSIVE_API_KEY` in any subagent prompt or test file. Tests MUST NEVER read `.env` (use dependency-injected mock fetchers/fixtures only). Store captured Massive payloads only under `.gitignore`d `data/c8_option_a/` and never commit raw Massive quote bars to tracked repo files (`Massive Market Data Terms §§1 & 8`).
- **Two-vendor review & tests:** Use `codex/gpt-6.2-sol` implementers in an isolated `.claude/worktrees/c8-option-a-pilot` branch (`feat/c8-option-a-pilot`), obtain independent cross-vendor reviews (`antigravity/gemini-4-neon` + `claudeAgent/claude-sonnet-5-5`), run targeted `scripts/run_tests.sh` in subagents, and run `scripts/run_tests.sh --full` serially before merging to `main`.
- **Empirical baseline already observed (`2026-12-09 19:18–19:20 ET` / `2026-12-10T00:18–00:20Z`):**
  - Massive `v2/aggs/ticker/{SPY,SSO}/range/1/day/2024-12-09/2026-12-09?adjusted=false&sort=asc&limit=5000` returned **501 / 501** bars (`2024-12-09` through `2026-12-08`; `2026-12-09` absent prior to `20:15 ET` REST release; `0` extra dates vs NYSE calendar).
  - Massive Basic enforces **5 requests/minute** (`HTTP 429` on unpaced 5th request).
  - Custom Bars `t` changed from `00:00 ET` (`05:00Z`/`04:00Z`) through `2026-12-04` to `21:00 ET` prior evening (`02:00Z`) from `2026-12-07` onward; `datetime.fromtimestamp(t / 1000, tz=UTC).date()` matches the NYSE session date on all 501 bars, whereas `v2/aggs/grouped/.../{date}` returns `t = 20:00 ET` close (`01:00Z` next UTC day) and matches `o`/`c` on `2026-12-08`.
  - `v1/open-close/{SPY,SSO}/2026-12-08?adjusted=false` returned `200 OK` matching `v2/aggs` `o` and `c` identically to the cent. `SSO` `2025-11-20` `2:1` split is confirmed raw in `adjusted=false` (~0.5x unadjusted close-to-open/close step across ex-date).
  - Massive `v3/reference/dividends` returned nominal unadjusted amounts for `SPY` (8 rows matching State Street workbook SHA-256 `8a040bab...` to 6 decimal places) and `SSO` (8 rows `2024-12-23`–`2026-09-23`; ProShares `/api/distributionsummary/?fund=SSO&year={2024,2025}` retro-adjusts pre-`2025-11-20` rows by `1/2`, matching `Massive / 2` to 7 decimal places, while `2025-12-24`–`2026-09-23` match `1:1`).

---

### Task 1: Fix Adapter Midnight-ET Cliff & 4x Ledger Verification Scan (`src/ggTrader/lab/`)

**Files:**
- Modify: `src/ggTrader/lab/etf_capture.py`
- Modify: `src/ggTrader/lab/etf_provider_adapter.py`
- Modify: `tests/lab/test_etf_provider_adapter.py`

- [x] **Step 1: Eliminate 3 of 4 full-ledger scans per `resolve_c8_session_bundle` and add batched `resolve_c8_session_bundles`** (Done 2026-12-09)
  - In `src/ggTrader/lab/etf_capture.py`: factor internal `_select_revision(root, ..., records=...)` and `_read_action_coverage_v1(root, ..., records=...)` helpers used by public `select_revision` / `read_action_coverage_v1` (preserving exact public signatures and `verify_ledger` checks for direct callers). Keep `verify_ledger` hashing every manifest, chain link, and blob once when `records` is computed.
  - In `src/ggTrader/lab/etf_provider_adapter.py`: update `resolve_c8_session_bundle` to call `verify_ledger(ledger_root, expected_pin=expected_pin)` ONCE and pass `records` to internal capture helpers + `_supplements` + `_covered_actions`. Add `resolve_c8_session_bundles(ledger_root, *, expected_pin, instruments, sessions)` accepting a sequence of `(session_date, decision_at)` pairs and calling `verify_ledger` **once** for the entire verified snapshot pin.

- [x] **Step 2: Fix non-RIC `receive` midnight-ET availability cliff in `_settlement_rows()`** (Done 2026-12-09)
  - In `src/ggTrader/lab/etf_provider_adapter.py:_settlement_rows`: replace `row["available_at"].astimezone(_MARKET_TIME).date() <= bundle.session_date` with `row["available_at"] <= bundle.decision_at`, while keeping `_settlement_binding` strict (`actual <= bundle.session_date`, `receive` `day == actual == bundle.session_date`, `observe_ric` `observed_date == bundle.session_date`, `classify_ric` `available_date == available_day`, `available_at <= decision_at`).

- [x] **Step 3: Add regression tests in `tests/lab/test_etf_provider_adapter.py`** (Done 2026-12-09)
  - Spy on `verify_ledger` call counts: `resolve_c8_session_bundle` invokes it `1` time (not `4`), and `resolve_c8_session_bundles` over `>= 3` sessions invokes it `1` time total while producing bundles identical to per-session `resolve_c8_session_bundle`.
  - Non-RIC `receive` observed after midnight ET (`session_date + 1` at `00:15 ET`, e.g., `2026-12-16T05:15:00Z`) resolves and applies when `decision_at = 2026-12-16 08:30 ET` (`2026-12-16T13:30:00Z`), and fails closed (`CaptureError`) when `decision_at < observed_at`.

- [x] **Step 4: Run tests & Ruff** (Done 2026-12-09)
  - `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh tests/lab/test_etf_provider_adapter.py tests/lab/test_etf_capture.py`
  - `/home/flynn/ggTrader/.venv/bin/ruff check src/ggTrader/lab/etf_capture.py src/ggTrader/lab/etf_provider_adapter.py tests/lab/test_etf_provider_adapter.py`

---

### Task 2: Build Massive Stocks Basic + Issuer Fetcher, Cross-Checker & Pinned Capture Module (`src/ggTrader/lab/massive_c8_client.py`)

**Files:**
- Modify: `src/ggTrader/lab/etf_provider_contract.py`
- Create: `src/ggTrader/lab/massive_c8_client.py`
- Create: `tests/lab/test_massive_c8_client.py`
- Modify: `.gitignore` (add `data/c8_option_a/`)

- [x] **Step 1: Add `massive_agg_session_date(bar)` & issuer cross-check helpers in `etf_provider_contract.py`** (Done 2026-12-09)
  - `massive_agg_session_date(bar)`: validates `t` is integer ms timestamp, converts to UTC and `America/New_York`, accepts exact `00:00:00 ET` or top-of-hour prior-evening `>= 21:00:00 ET` (`< utc.date()`) custom bar stamps (`CaptureError` otherwise), and returns `dt_utc.date()` (`== NYSE session date`).
  - `parse_ssga_spy_distributions_xlsx(data: bytes)` (stdlib `zipfile` + `xml.etree.ElementTree`, zero third-party xlsx dependency needed in `.venv`): extracts normalized `SPY` ex-date, record-date, payable-date, cash dividend, STCG, LTCG.
  - `parse_proshares_sso_splits_csv(data: bytes)` & `parse_proshares_sso_distributions_json(data: bytes)`: extracts `SSO` split ratios/dates and cash distributions, including reconciling pre-split retro-adjusted ProShares amounts against Massive nominal `cash_amount` via cumulative future split factor!

- [x] **Step 2: Implement `src/ggTrader/lab/massive_c8_client.py`** (Done 2026-12-09)
  - Rate-limited HTTP client `MassiveBasicClient(api_key, *, min_interval_s=13.0, max_retries=4, urlopen_fn=..., sleep_fn=...)` honoring 5 req/min spacing and HTTP 429 retry/backoff.
  - Methods: `fetch_daily_bars(ticker, start, end)`, `fetch_dividends(ticker, ...)`, `fetch_splits(ticker)`, plus issuer fetchers (`fetch_ssga_workbook`, `fetch_proshares_distributions`, `fetch_proshares_splits`).
  - `verify_option_a_window(client, *, start, end)`: checks NYSE calendar completeness (`pandas_market_calendars.get_calendar("NYSE")`), `adjusted=false` sanity across splits, and Massive-vs-issuer distribution & split reconciliation, returning a structured verification report dict (without embedding `api_key`).
  - `capture_option_a_window(ledger_root, *, bars_by_ticker, dividends_by_ticker, splits_by_ticker, issuer_distributions, issuer_splits, observed_at, start, end)`: appends missing `price`, `distribution`, `split`, `payable`, and daily `action_coverage` records to `ledger_root` via `capture_raw`, deduplicating identical `(instrument, record_kind, source, source_id)` payloads already pinned at the same `raw_sha256` on incremental runs, verifies via `verify_ledger`, and returns `{ledger_pin, record_count, added_count, calendar_days}`.
  - Note: Include `if __name__ == "__main__":` helper CLI or keep CLI cleanly in study/script while making sure `massive_c8_client.py` NEVER reads `.env` at import time or inside unit tests.

- [x] **Step 3: Write comprehensive unit tests in `tests/lab/test_massive_c8_client.py` (offline / injected HTTP only)** (Done 2026-12-09)
  - Test `massive_agg_session_date` across EDT (`00:00 -0400`), EST (`00:00 -0500`), post-`2026-12-07` (`21:00 -0500`), and invalid mid-day stamps.
  - Test HTTP `429` retry & `>= 13s` pacing with injected clock/sleep fakes (fast, zero real sleep).
  - Test `SSO` nominal vs split-adjusted ProShares reconciliation across `2025-11-20` `2:1` split and `SPY` workbook parsing.
  - Test `capture_option_a_window` end-to-end into `tmp_path` + `resolve_c8_session_bundles`, verifying `2025-11-20` `SSO` split and cross-year dividends resolve fail-closed (`verify_ledger` + `apply_c8_session_to_caller`).

- [x] **Step 4: Run targeted tests & Ruff** (Done 2026-12-09)
  - `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh tests/lab/test_massive_c8_client.py tests/lab/test_etf_provider_contract.py tests/lab/test_etf_capture.py tests/lab/test_etf_provider_adapter.py`
  - `/home/flynn/ggTrader/.venv/bin/ruff check src/ggTrader/lab/ tests/lab/`

---

### Task 3: Multi-Year Option A Runner, Year-Turn Tax Funding & Live Pilot Verification (`research/allocation/sso-allocation-review/`)

**Files:**
- Modify: `research/allocation/sso-allocation-review/code/run.py` (fix year-turn `cash < liability` gain-only `close_and_fund` sales + reserve tracking without changing offline fixture output!)
- Create: `research/allocation/sso-allocation-review/code/option_a_pilot.py` (authenticated Option A capture CLI + multi-year real-input dry-run runner using `v25`, `resolve_c8_session_bundles`, splits, `ric`/`ric_in_year` dividends, `close_and_fund` funding sales, `terminal_liquidate`/`begin_terminal`, independent wealth bridge decomposition)
- Create: `research/allocation/sso-allocation-review/code/tests/test_option_a_pilot.py`
- Update docs/reports:
  - `research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md` & `2026-12-04-etf-price-provider-follow-up.md` (record live Massive Basic probe + issuer cross-check results)
  - `research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md` (record pre-registration dry-run & cross-year funding verification)
  - `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`

- [x] **Step 1: Fix `run.py` tax-reserve & year-turn `close_and_fund` shortfall handling while keeping offline fixture identical** (Done 2026-12-09)
  - Keep `reserve = liability` active during rebalancing buys (`cash - reserve - CASH_BUFFER`).
  - Add a clean helper `_plan_funding_sales(lots, liability, cash, open_prices, cost_per_share, sale_date)` that emits `[]` when `cash >= liability`, and when `cash < liability` builds exact HIFO costed gain-only `sales` (selling profitable lots at `open_prices[symbol]`, failing closed with descriptive error if HIFO order lacks sufficient gain lots). Add a regression test in `test_option_a_pilot.py` (or `test_sso_allocation_review.py` + verify offline fixture JSON byte-for-byte!).

- [x] **Step 2: Build `research/allocation/sso-allocation-review/code/option_a_pilot.py`** (Done 2026-12-09)
  - CLI (`--mode {capture,dry-run,capture-and-dry-run}`, `--ledger-root`, `--start`, `--end`, `--out`, `--env-file`) guarded cleanly under `if __name__ == "__main__":`. Reads `MASSIVE_API_KEY` from env / `--env-file` ONLY when invoked live under `capture` / `capture-and-dry-run` (never in unit tests or module import).
  - Supports running all `6` fresh-cash arms (`spy`, `70_30`, `85_15`, `static_125`, `static_150`, `sso`) and `base`/`top_tax`/`paired_wash`/`double_cost` policies across ANY captured real Option A NYSE window using `resolve_c8_session_bundles` (single ledger scan!), emitting `split`, `entitle` (`ric` with `ric_facts` or `ric_in_year`), `receive`/`observe_ric`, `classify_ric`/`classify_in_year_ric`, `close_and_fund`, `fill`, `mark`, and `terminal_liquidate`/`begin_terminal` + `audit`.
  - Records verification checks + `ledger_pin` + per-arm returns/metrics/attribution WITHOUT writing raw vendor prices to tracked JSON (`data/c8_option_a/` holds the raw ledger `.gitignore`d).

- [x] **Step 3: Execute live authenticated Option A pilot (`data/c8_option_a/pilot-2024-12-09-2026-12-08`)** (Done 2026-12-09)
  - Capture the live 501-bar `2024-12-09`–`2026-12-08` Option A window (`SPY` + `SSO` + State Street workbook + ProShares 2024–2026 distributions + ProShares splits CSV), verifying `verify_ledger` and calendar completeness.
  - Run dry-run Option A pilot across a real multi-year window containing:
    - Year-turns (`2024->2025` & `2025->2026`),
    - The real `2025-11-20` `2:1` `SSO` forward split,
    - Cross-year `SPY` `ric` dividends (`Dec->Jan`) and in-year `SPY`/`SSO` `ric_in_year` dividends!
  - Save the non-vendor-raw verification summary & dry-run check status to `research/allocation/sso-allocation-review/_sso_allocation_option_a_pilot.json` (labeled clearly as **pre-registration Option A pipeline & accounting dry-run verification**, NOT prospective `2026-12..2027-09-30` scoring).

- [x] **Step 4: Independent two-vendor code/math/doc review, update docs, run `scripts/run_tests.sh --full`, verify `verify_pins.py` & `study.py check`, and merge `feat/c8-option-a-pilot` to `main`** (Done 2026-12-09)
