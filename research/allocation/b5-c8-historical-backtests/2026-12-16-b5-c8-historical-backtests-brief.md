# Brief: B5 and C8 Free Historical Backtests

**Status:** Completed historical diagnostic audit (seen dates only; not a prospective forward registration).
**Study:** allocation/b5-c8-historical-backtests (kind: audit), written 2026-12-16.
**Decision fed:** Whether C8 (`SPY`/`SSO`) or B5 (`SPY`/`BIL`) warrants continuing live prospective observation or adjusting scope based on zero-dollar historical after-cost, after-tax replays. Owner (`Gary`) decides.

## 0. Registered parameters

These lines are checked by the study tool. Every cited figure in the report uses these pinned bounds or states the dataset-specific departure in Section 4.

- eval_start: 2006-06-22
- eval_end: 2026-12-15
- max_leverage: 1.0
- benchmark: SPY buy-and-hold, same window and same costs
- costs: $0.03 per share C8 / 5 bps per side B5 (matches pinned Option A and Option A-B5 accounting)
- family_size: 9
- seed: none (deterministic historical replay; no random sampling)

## 1. Question and fixed arms

How do C8 (`SPY` + `SSO` fractional leverage ladder) and B5 (`SPY` + `BIL` volatility-scaled overlay) perform after trading costs and modeled taxable-account taxes across all three free (`$0`) historical datasets (`Massive 2y`, `Alpaca 10y`, and saved `A23 20y`) compared with `SPY` on identical dates?

Fixed arms evaluated (`family_size = 9`):

- **C8 ladder (6 arms, `$10,000` opening cash):** `spy` (`1.00x`), `85_15` (`1.15x`), `static_125` (`1.25x`), `70_30` (`1.30x`), `static_150` (`1.50x`), and `sso` (`2.00x`).
- **B5 overlay (3 arms, `$1,000` primary opening wealth + `$10,000` sensitivity):** `overlay` (`SPY`/`BIL` inverse-variance target with `0.5%` cash reserve), `monthly_75_25` (`75% SPY / 25% BIL` month-end rebalance comparator), and `spy_buy_hold` (`SPY` sized to match `monthly_75_25` mean `SPY` exposure or 100% exposure depending on wealth/lot granularity).

## 2. Data and freeze before calculation

All inputs are zero-dollar (`$0`) read-only sources verified before simulation:

1. **Massive 2y (pinned prospective pilot capture):** On-disk hash-chained ledgers under `data/b5_option_a/pilot-2024-12-10-2026-12-09` and `data/c8_option_a/pilot-2024-12-09-2026-12-08`, replayed read-only into isolated scratch ledgers under `data/b5_c8_historical/`.
2. **Alpaca 10y + issuer actions (`2016-01-04` to `2026-12-15`):** Alpaca SIP raw unadjusted daily bars cached in `data/b5_c8_historical/alpaca-2016-2026/raw_cache`, paired with verified State Street `SPY`/`BIL` (`ssga-8a040bab43d2.xlsx`, raw nominal distributions) and ProShares `SSO` distributions/splits (`2-for-1` splits `2017-01-12`, `2021-01-14`, `2025-11-20`; `BIL 1-for-2` reverse split `2017-11-30`).
3. **A23 20y (`data/external/a23_inputs`):** SHA-256 manifest-verified `SPY.csv` (`1993-01-29`..`2026-10-23`), `SSO.csv` (`2006-06-21`..`2026-10-23`), and `BIL.csv` (`2007-05-30`..`2026-10-23`). Because A23 CSVs are split-normalized closes, A23 runs use explicit `close_to_close_split_normalized` convention with `splits_emitted = 0` and modeled `+7`-calendar-day payout lag, clearly labeled `seen_dates_diagnostic = true`.

## 3. Registered model

- **Lookahead guard:** Signals strictly read closes available on or before session `t - 1` and execute at session `t` open (Massive/Alpaca) or modeled `t` close-to-close price (A23).
- **C8 allocation rule:** Target `SPY`/`SSO` sleeve weights rebalanced on month-end drift bands (`8pp` or `20pp` depending on arm contract in `option_a_pilot.py`), `24%` short-term / `15%` long-term capital gains tax rates, `0.0005` fund expense accrual handled inside price ratios, `$0.03/share` execution fee (`CASH_BUFFER = 1e-8`).
- **B5 allocation rule:** Expanding median of rolling 21-session `SPY` variance divided by current 21-session variance (`273`-close warm-up minimum), capped at `1.0` (`100% SPY`), remainder `BIL` minus `0.5%` uninvested cash reserve; `37%` short-term / `20%` long-term tax rates and `(1 +/- 0.0005)^2` execution fee model.

## 4. Portfolio and accounting

Departures from Section 0 project defaults:

- **Evaluation windows (`eval_start` / `eval_end`):** Span each free dataset's full settleable history (`2024-12-10`..`2026-12-09` Massive 2y; `2016-01-05`..`2026-12-15` Alpaca C8 and `2019-01-04`..`2026-12-15` Alpaca post-split B5; `2006-06-22`..`2026-10-23` A23 C8 and `2007-05-31`..`2026-10-23` A23 B5) instead of the `2021-01-31`..`2026-04-30` equity-sleeve default. All three are historical seen-dates diagnostics.
- **Leverage ladder (`max_leverage`):** Production remains `1.0x`. C8 tests `1.15x` to `2.00x` research scenarios; `1.0x` `spy` serves as the direct comparator. B5 maintains `1.0x` max gross exposure.
- **Conservative `qdi=0.0` assumption on Alpaca post-split B5 & A23 20y:** High daily turnover triggers 60-day `RIC` QDI wash-sale/holding-period holds under `qdi=1.0`, so conservative `qdi=0.0` (all dividends taxed as ordinary income) is enforced and disclosed.
- **Engine execution:** Massive 2y uses pinned `v25`/`v26` subprocess CLIs. Alpaca 10y and A23 20y run the exact `ResearchAccounting` v26 engine in memory (`b5_c8_hist_fast_replay.py`) after proving `+0.000e+00` bit-level parity across all 9 Massive 2y arms (`v25` stops on pre-existing floating-point dust in `unpaid_tax` after multi-year turns and `DurableCaller` JSON parsing is `O(N^2)`).

## 5. Frozen output plan

- JSON artifacts: `_massive_2y_results.json`, `_alpaca_10y_results.json`, `_a23_20y_results.json`, consolidated into `_summary.json` via `code/run.py --summarize-existing`.
- Metrics reported identically against `SPY`: `net_return`, `cagr`, `terminal_cash`, `max_drawdown`, `sharpe` (252 trading days/yr), `taxes_paid`, `costs`, `excess_vs_spy`, plus `recovery_days` / `switches` (C8) and `turnover` / `mean_spy_exposure` / `exposure_mismatch_pp` / `descriptive_only` (B5).

## 6. Pre-registered decision rule

This is a historical diagnostic audit (`kind = audit`), not a gate to bypass registered prospective scoring or deploy capital. Every arm failing `SPY`, hitting an exposure-mismatch (`descriptive_only`) flag, or failing a holding-period/reverse-split check is reported plainly at its measured magnitude. Results inform whether continuing live `Option A` / `Option A-B5` capture remains worthwhile.

## 7. Calls for the owner to check and execution boundary

- **Execution boundary:** Strictly new study code under `research/allocation/b5-c8-historical-backtests/` and scratch data under `data/b5_c8_historical/`. Zero edits to `src/`, `data/b5_option_a/`, `data/c8_option_a/`, pinned prospective scripts, database tables, or live paper/cron jobs.
- **Owner check:** Confirm whether to keep both live `$0` collectors running, review whether B5's high turnover justifies keeping/tuning B5 vs focusing on C8, and decide whether an optional `$19.99/mo` EODHD check is desired after reviewing these `$0` results.
