# Design: C8 and B5 Free ($0) Historical Backtests

**Date:** 2026-12-16  
**Status:** Proposed (awaiting owner approval before implementation)  
**Scope:** Run historical backtests for both registered allocation studies (`C8`: SPY + SSO leverage ladder, and `B5`: SPY + BIL volatility overlay) using only existing `$0` data sources, while leaving both live prospective studies and their daily collector timers running untouched in the background.

---

## 1. Intent and Decision Fed

Wait times until `2027-09-30` (scoring end) and `2028-06-30` (tax settlement) are 9.5 to 18.5 months away. The owner wants historical backtest numbers for **both `C8` and `B5` now** across all three `$0` datasets so he can inspect real-dollar, after-cost, after-tax performance and drawdown trade-offs without waiting, while letting the live `$0` forward collectors continue accumulating clean prospective data in the background.

**Decisions this informs (without setting rigid numerical pass/fail cutoffs):**
- **C8 (`SPY/SSO`):** Side-by-side historical behavior of `70/30` (`1.30x`) vs `85/15` (`1.15x`), `75/25`, `50/50`, `100% SSO`, and `100% SPY`, plus the realized tax bill of transitioning inherited `70/30` lots to `85/15` across real market regimes (`2008-09`, `2020`, `2022`).
- **B5 (`SPY/BIL`):** Side-by-side historical behavior of volatility-scaled `SPY + BIL` vs monthly `75/25 SPY/BIL` vs `SPY buy-and-hold` after retail costs, lot-level taxes, and the 5 percentage point SPY-exposure gap test.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Replay C8 (manifest `v25`, 6 fresh-cash arms + `70/30 -> 85/15` transition where supported) and B5 (manifest `v26`, 3 arms + 273-close `SPY` warm-up) across all three `$0` historical datasets:
   - **Dataset 1 - On-disk Massive Pilot (`Dec 2024 - Dec 2026`):** `data/c8_option_a/pilot-2024-12-09-2026-12-08` and `data/b5_option_a/pilot-2024-12-10-2026-12-09` (raw opens/closes, massive/issuer actions, ~2 years).
   - **Dataset 2 - Free Alpaca SIP + State Street/ProShares Actions (`Jan 2016 - Dec 2026`):** Raw (`adjustment=raw`) daily opens/closes from Alpaca (`data.alpaca.markets/v2/stocks/bars`) paired with issuer splits and payable-dated dividends (`BIL` 2017 1:2 reverse split; `SSO` 2020, 2022, 2025 2:1 splits), cross-checked against Massive on the `2024-12 - 2026-12` overlap (`<= $0.02` close check). Covers `2020` and `2022`.
   - **Dataset 3 - Saved `A23` Closes + Saved Dividends (`May 2007 - Oct 2026`):** `data/external/a23_inputs/{SPY,SSO,BIL}.csv` (re-verified SHA-256 against `MANIFEST.json`). Explicitly stamped `close_to_close_split_normalized` (`open = close`, issuer splits already baked into saved share basis) so `2008-09` is tested without pretending to have raw pre-2016 opens.
2. Provide a clean, untested interface slot for a future `$19.99` **EODHD All-World** (`2006 - 2026`) raw loader if the owner later decides to add raw pre-2016 opens and unadjusted splits.
3. Produce one plain-English consolidated report comparing all three datasets side-by-side (`after-tax CAGR`, `terminal wealth`, `max drawdown`, `Sharpe`, `taxes`, `costs`, `recovery days`), explicitly labeling each dataset's fill assumptions and seen-date limitation.

### Non-Goals and Anti-Goals
- **Zero edits to pinned files or live forward ledgers:** Never modify any file hashed in `_sso_allocation_prospective_registration.json` or `_b5_volatility_overlay_prospective_registration.json`, never disable or alter the `systemd --user` timers, and never write into `data/b5_option_a/prospective-*` or `data/c8_option_a/prospective-*`.
- **Never mislabel historical results as fresh forward proof:** All `2007-2026` and `2024-2026` windows were seen in prior scripts or literature (`A23/A24`, `B5` triage). Report every number as a historical diagnostic on seen dates, and report every arm that trails SPY or flags `descriptive_only = true` plainly at its measured magnitude.
- **No paid subscriptions or DB writes:** `$0` spend only; zero database writes; never print or pass API keys in agent prompts or tracked files.

---

## 3. Approaches Considered and Selected Design

### Approach 1 (Selected): Historical Capture Adapters Feeding Audited `v25`/`v26` Drivers
Build one isolated allocation study under `research/allocation/b5-c8-historical-backtests/` that creates verified, hash-chained historical ledgers under `git`-ignored `data/b5_c8_historical/` via `ggTrader.lab.etf_capture.capture_raw` (explicitly marked with synthetic historical observation clocks) and invokes the existing pinned CLI runners (`b5-volatility-overlay/code/run.py` for B5 and `sso-allocation-review/code/option_a_pilot.py` for C8) as subprocesses so zero study code is cross-imported and zero pinned files change.

**Why this wins over alternatives:**
- **Approach 2 (standalone pandas script with simplified annual tax drag)** was rejected because earlier checks (`A23`, `B5`, `B12`) showed aggregate annual tax drag misses `v25`/`v26` lot-level behavior (wash-sale deferrals, HIFO lot relief, payable-date cash lag, and `70/30 -> 85/15` tax timing). Reusing the audited `v25`/`v26` engines via historical ledger adapters keeps tax and lot accounting 100% consistent across historical and forward runs.

### Key Architecture Details
1. **Cross-study boundary rule:** Per `AGENTS.md`, `b5-c8-historical-backtests` must NOT import modules from `research/allocation/sso-allocation-review/code/` or `research/allocation/b5-volatility-overlay/code/`. Shared ledger helpers live in `b5-c8-historical-backtests/code/historical_ledger.py` calling only `ggTrader.lab` (`etf_capture`, `etf_provider_contract`, `massive_c8_client`) and standard libraries; the pinned C8 and B5 replay CLIs run strictly via `subprocess.run`.
2. **Conservative historical tax-character & receipt rule:** Because pre-2025 issuer tax-character workbooks are incomplete across 2007-2024, historical backtests must record an explicit, uniform settlement model (`modeled_receipt` on payable date when available or `ex_date + 7` calendar days for `a23_inputs` where no pay date exists; tax-character fallback explicitly tagged as an assumption, e.g., `SPY` qualified vs `BIL`/`SSO` ordinary, with sensitivity note) rather than inventing missing issuer files.
3. **273-close B5 warm-up slice per dataset:**
   - For Massive (`2024-12-10` to `2026-12-09`, 501 sessions): first 273 closes (`2024-12-10` to ~`2026-01-12`) calibrate `FrozenCalibrationPrefix`; scored trading runs from ~`2026-01-13` to `2026-12-09` (~11 months).
   - For Alpaca (`2016-01-04` to `2026-12-15`): first 273 closes (`~2016-01-04` to `~2017-02-02`) form the warm-up; scored trading runs ~`2017-02-03` to `2026-12-15` (~9.8 years, covering `2020` and `2022`).
   - For `A23` (`BIL` start `2007-05-30` to `2026-10-23`, using `SPY` from `2006-04-27` or `2007-05-30` for the 273-close warm-up): scored trading spans `~2008-06-27` to `2026-10-23` (or `2007-06-01` using pre-`BIL` `SPY` warm-up from `2006-04-27`, capturing all of `2008-09`). Using `SPY` 2006-04-27..2007-05-29 warm-up lets `B5` start trading right at `BIL`'s inception (`2007-05-30`) so `2008-09` is included cleanly.
4. **C8 inherited-lot transition arm check:** Note `option_a_pilot.py --mode dry-run --dry-run-with-conservative-settlements` evaluates all 6 fresh-cash arms (`spy`, `70_30`, `85_15`, `static_125`, `static_150`, `sso`) on historical ledgers. If the inherited `70/30 -> 85/15` transition comparison is also desired historically on Alpaca/`A23`, an unpinned historical caller wrapper using `src/ggTrader/lab/research_accounting_journal.py` (v25) can replay `existing_70_30` vs `existing_transition` without modifying `option_a_pilot.py` (scoped cleanly if needed in Task 2/4).

---

## 4. Verification and Integration Plan

- Builder uses TDD (`code/tests/test_*.py`, `pytestmark = pytest.mark.study`), targeted `scripts/run_tests.sh`, Ruff (`ruff check .`, `ruff format --check .`), and `scripts/study.py check`.
- At completion: one independent cross-vendor review, orchestrator recount of all JSON metrics, doc synchronization (`docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`, `research/RESEARCH_SNAPSHOT.md`), `tests/tiers.py` (`STUDIES_MIN_COLLECTED` bumped if tests added), `scripts/verify_pins.py --summary` (`FAIL=0`), and `scripts/run_tests.sh --full` before merging into `main`.
