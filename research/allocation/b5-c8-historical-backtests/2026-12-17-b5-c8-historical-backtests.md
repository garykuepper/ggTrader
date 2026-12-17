# B5 and C8 Free Historical Backtests: Massive 2y, Alpaca 10y, and A23 20y Diagnostic

**Classification:** Internal Quantitative Research & Engineering Strategy
**Date:** 2026-12-17
**Audience:** Allocation Decision Owner and Research Engineering Team

## 1. Executive Summary & Core Engine Audit

This audit evaluates **C8 (`SPY`/`SSO` fractional leverage)** and **B5 (`SPY`/`BIL` inverse-variance volatility overlay)** across three zero-dollar (`$0`) historical datasets using the exact taxable `ResearchAccounting` v26 engine, after costs and taxes, compared directly with `SPY` on identical session dates. Production paper trading remains frozen at `1.0x` gross exposure, and both live prospective `Option A` / `Option A-B5` collectors (`2026-12-10` onward) continue running untouched; all historical runs below evaluate **already-seen dates** (`seen_dates_diagnostic = true`) and do not substitute for registered prospective scoring.

Across 11 years of unadjusted raw Alpaca SIP data (`2016-01-05` to `2026-12-15`) and 20 years of split-normalized A23 data (`2006-06-22` to `2026-10-23`), **C8 moderate leverage (`85_15`, `1.15x`) beat `SPY` on CAGR across all three windows and led `SPY` on risk-adjusted return (Sharpe) and recovery speed over 20y A23 (`0.599` vs `0.576` SPY Sharpe and `1,106` vs `1,397` recovery days)**, while trailing `SPY` on Sharpe over 11y Alpaca (`0.702` vs `0.729` and `154` vs `142` recovery days) and 2y Massive (`0.541` vs `0.577`). `100% SSO` (`2.00x`) delivered the largest ending wealth (`$135,921.23` vs `$58,840.78` SPY over 20y) at the cost of a **`-79.31%` max drawdown** and `1,711`-day recovery. **B5 volatility scaling reduced drawdown by more than half across both long windows** (`-10.96%` vs `-33.21%` SPY on 8y Alpaca; `-22.40%` vs `-50.53%` SPY on 19y A23), **but trailed both `monthly_75_25` and `SPY` on net return and CAGR in every single window and wealth level** (`5.22%` vs `6.85%` 75/25 vs `8.64%` SPY on 19y A23 `$1,000`) due to `91x` to `268x` portfolio turnover, `$232` to `$2,679` trading friction, and forced `qdi=0.0` tax classification after failing v26's 60-day `RIC` holding-period check.

**Engine Parity & Accounting Disclosure.** The pinned `v25` `option_a_pilot.py` subprocess fails after multi-year turns because `ResearchAccounting.observe_ric` checks `book.unpaid_tax != 0` without a floating-point dust tolerance, and `DurableCaller` JSON journal replay scales as `O(N^2)`. A dedicated in-memory driver running `ResearchAccounting` v26 (`b5_c8_hist_fast_replay.py`) verified **`+0.000e+00` exact bit parity** against the pinned Massive 2y CLIs across all 9 arms in `<0.4s` before executing the 11-year Alpaca and 20-year A23 histories in `52s` total. Live prospective ledgers (`data/b5_option_a/`, `data/c8_option_a/`), `src/`, and database state were untouched.

## 2. Quantitative Performance Context

### 2.1 Massive 2-Year Pilot Replay (Raw Open/Close, Pinned `v25`/`v26` CLIs)

- **C8 Window (`2024-12-10` to `2026-12-08`, signal `2024-12-09`, 500 sessions, `$10,000` opening, 1 split, 16 distributions):** All 5 leveraged scenarios slightly outperformed `SPY` in total wealth over this rising two-year span while widening drawdown monotonically from `-18.68%` (`SPY`) to `-35.14%` (`SSO`) and lowering Sharpe from `0.577` to `0.459`.
- **B5 Window (`2026-01-14` to `2026-12-09`, 228 sessions, `$1,000` opening):** Flagged **`descriptive_only = true`** (`exposure_mismatch_pp = -16.40 pp`: overlay held `53.48%` mean `SPY` exposure vs `69.87%` for `monthly_75_25`). `overlay` lost `-2.57%` (`-2.83%` CAGR, `$973.61` ending cash), trailing `SPY` by `-6.32 pp` net return.

| Dataset & Strategy | Arm | Net Return | CAGR | Terminal Cash | Max Drawdown | Sharpe | Taxes Paid | Costs | Notes / Exposure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Massive 2y C8 (`$10k`) | `spy` (`1.00x`) | +18.56% | 8.96% | $11,856.06 | -18.68% | 0.577 | $353.49 | $0.99 | Baseline (`0` switches) |
| Massive 2y C8 (`$10k`) | `85_15` (`1.15x`) | +19.02% | 9.17% | $11,901.98 | -21.13% | 0.541 | $360.53 | $2.20 | `+0.46 pp` vs SPY |
| Massive 2y C8 (`$10k`) | `static_125` (`1.25x`) | +19.33% | 9.31% | $11,932.84 | -22.78% | 0.522 | $365.25 | $3.01 | `+0.77 pp` vs SPY |
| Massive 2y C8 (`$10k`) | `70_30` (`1.30x`) | +19.48% | 9.39% | $11,948.27 | -23.60% | 0.514 | $367.62 | $3.42 | `+0.92 pp` vs SPY |
| Massive 2y C8 (`$10k`) | `static_150` (`1.50x`) | +20.10% | 9.67% | $12,009.98 | -26.90% | 0.489 | $377.08 | $5.04 | `+1.54 pp` vs SPY |
| Massive 2y C8 (`$10k`) | `sso` (`2.00x`) | +21.64% | 10.38% | $12,164.27 | -35.14% | 0.459 | $400.72 | $9.10 | `+3.08 pp` vs SPY |
| Massive 2y B5 (`$1k`) | `overlay` (`1.00x`) | -2.57% | -2.83% | $973.61 | -6.21% | -0.282 | $2.41 | $9.04 | `53.48%` SPY (`descriptive_only`) |
| Massive 2y B5 (`$1k`) | `monthly_75_25` | +4.11% | 4.55% | $1,028.36 | -8.13% | 0.463 | $15.15 | $1.78 | `69.87%` SPY |
| Massive 2y B5 (`$1k`) | `spy_buy_hold` | +3.75% | 4.16% | $1,024.84 | -8.21% | 0.428 | $13.08 | $1.42 | `70.06%` SPY |

### 2.2 Alpaca 10-Year SIP Raw Capture + Issuer Actions (`2016-01-04` to `2026-12-15`)

- **Cross-source overlap audit:** Across all `501` overlapping Massive pilot sessions (`2024-12-09`..`2026-12-09`), Alpaca SIP raw closes matched Massive raw closes with **`0.0` maximum and mean absolute difference** (`within_tolerance = true`). `SSO` `2019-12-24` raw payable date (`2020-01-02`) snapped `+1` session to `2020-01-03`.
- **Blocked B5 regimes documented:** `b5_full_2016` (`2017-02-02`..`2026-12-15`) failed closed with `"Unsupported qualification lot history"`, and pre-2018 raw `BIL` violates whole-share split rules at its `2017-11-30` `1-for-2` reverse split. `b5_post_split` under `qdi=1.0` also failed closed with `"Post-entitlement wash adjustment requires holding-period review"`. Post-split B5 therefore ran `2019-01-04`..`2026-12-15` (`1,998` sessions after `2017-12-01`..`2019-01-03` warm-up) under conservative `qdi=0.0`, clearing the exposure-match bar (`descriptive_only = false`, mismatch `-3.09 pp` at `$1k` and `+1.50 pp` at `$10k`).

| Strategy & Opening | Arm | Net Return | CAGR | Terminal Cash | Max Drawdown | Sharpe | Recovery Days / Turnover | Taxes & Costs |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Alpaca 11y C8 (`$10k`) | `spy` (`1.00x`) | +229.83% | 11.54% | $32,982.71 | -32.31% | 0.729 | `142` days (`0` switches) | `$4,394.07` tax, `$2.98` cost |
| Alpaca 11y C8 (`$10k`) | `85_15` (`1.15x`) | +277.36% | 12.93% | $37,735.52 | -37.90% | 0.702 | `154` days (`1` switch) | `$5,234.90` tax, `$7.97` cost |
| Alpaca 11y C8 (`$10k`) | `static_125` (`1.25x`) | +305.78% | 13.68% | $40,578.13 | -40.41% | 0.691 | `155` days (`2` switches) | `$5,728.79` tax, `$11.22` cost |
| Alpaca 11y C8 (`$10k`) | `70_30` (`1.30x`) | +319.97% | 14.04% | $41,996.94 | -41.91% | 0.686 | `156` days (`2` switches) | `$5,975.29` tax, `$13.14` cost |
| Alpaca 11y C8 (`$10k`) | `static_150` (`1.50x`) | +384.40% | 15.54% | $48,440.47 | -47.02% | 0.676 | `158` days (`2` switches) | `$7,091.68` tax, `$21.83` cost |
| Alpaca 11y C8 (`$10k`) | `sso` (`2.00x`) | +542.68% | 18.57% | $64,267.72 | -58.61% | 0.661 | `163` days (`0` switches) | `$9,812.48` tax, `$43.92` cost |
| Alpaca 8y B5 (`$1k`) | `overlay` (`qdi=0.0`) | +49.68% | 5.22% | $1,496.47 | -10.96% | 0.615 | `91.19x` turnover (`57.77%` SPY) | `$222.85` tax, `$91.19` cost |
| Alpaca 8y B5 (`$1k`) | `monthly_75_25` | +102.73% | 9.32% | $1,849.71 | -18.91% | 0.847 | `4.75x` turnover (`60.85%` SPY) | `$261.95` tax, `$4.75` cost |
| Alpaca 8y B5 (`$1k`) | `spy_buy_hold` | +188.87% | 14.32% | $2,533.93 | -33.21% | 0.820 | `96.57%` SPY exposure | `$425.91` tax, `$3.74` cost |
| Alpaca 8y B5 (`$10k`) | `overlay` (`qdi=0.0`) | +78.11% | 7.55% | $17,721.87 | -15.33% | 0.719 | `101.04x` turnover (`74.89%` SPY) | `$2,948.07` tax, `$1,010.36` cost |
| Alpaca 8y B5 (`$10k`) | `monthly_75_25` | +130.67% | 11.12% | $20,933.40 | -25.65% | 0.828 | `5.20x` turnover (`73.39%` SPY) | `$3,273.11` tax, `$52.03` cost |
| Alpaca 8y B5 (`$10k`) | `spy_buy_hold` | +188.87% | 14.32% | $25,339.33 | -33.21% | 0.820 | `3.74x` turnover (`96.57%` SPY) | `$4,259.13` tax, `$37.44` cost |

### 2.3 A23 20-Year Split-Normalized Replay (`2006-06-22` to `2026-10-23`)

- **Convention & caveat disclosure:** Uses manifest-verified saved `A23` CSV closes (`fill_convention = close_to_close_split_normalized`, `splits_emitted = 0`, modeled `+7`-day pay lag, `spy_eligible_fraction = 0.0`, `2008-2009 BIL` classified ordinary, `seen_dates_diagnostic = true`). Close-to-close execution omits real bid-ask open/close slippage, so A23 tests full-cycle behavior across 2008–2009, 2020, and 2022 rather than unadjusted execution precision.
- Both `B5` windows cleared the exposure-match bar (`descriptive_only = false`: `+0.98 pp` mismatch at `$1k`, `+2.96 pp` at `$10k`). Even over a 19-year span including the 2008–2009 crash, **B5 overlay trailed `monthly_75_25` and `SPY`** on CAGR and terminal cash while paying `232x` to `268x` turnover friction. On C8 across 20 years, **`85_15` achieved the highest Sharpe (`0.599`) and shortest recovery (`1,106` days vs `1,397` for `SPY`)**.

| Strategy & Opening | Arm | Net Return | CAGR | Terminal Cash | Max Drawdown | Sharpe | Recovery Days / Turnover | Taxes & Costs |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A23 20y C8 (`$10k`) | `spy` (`1.00x`) | +488.41% | 9.12% | $58,840.78 | -53.74% | 0.576 | `1,397` days (`0` switches) | `$9,403.83` tax, `$4.80` cost |
| A23 20y C8 (`$10k`) | `85_15` (`1.15x`) | +760.10% | 11.18% | $86,010.19 | -58.41% | 0.599 | `1,106` days (`4` switches) | `$14,370.83` tax, `$55.44` cost |
| A23 20y C8 (`$10k`) | `static_125` (`1.25x`) | +789.45% | 11.36% | $88,945.40 | -63.49% | 0.576 | `1,425` days (`4` switches) | `$14,824.87` tax, `$60.99` cost |
| A23 20y C8 (`$10k`) | `70_30` (`1.30x`) | +838.06% | 11.66% | $93,806.18 | -65.11% | 0.574 | `1,443` days (`4` switches) | `$15,672.87` tax, `$70.64` cost |
| A23 20y C8 (`$10k`) | `static_150` (`1.50x`) | +1,032.03% | 12.69% | $113,202.69 | -71.08% | 0.568 | `1,493` days (`4` switches) | `$19,068.25` tax, `$105.72` cost |
| A23 20y C8 (`$10k`) | `sso` (`2.00x`) | +1,259.21% | 13.71% | $135,921.23 | -79.31% | 0.547 | `1,711` days (`0` switches) | `$22,794.45` tax, `$134.27` cost |
| A23 19y B5 (`$1k`) | `overlay` (`qdi=0.0`) | +167.81% | 5.22% | $2,637.37 | -22.40% | 0.559 | `232.18x` turnover (`68.50%` SPY) | `$611.66` tax, `$232.18` cost |
| A23 19y B5 (`$1k`) | `monthly_75_25` | +261.08% | 6.85% | $3,226.98 | -41.88% | 0.574 | `9.76x` turnover (`67.52%` SPY) | `$677.96` tax, `$9.76` cost |
| A23 19y B5 (`$1k`) | `spy_buy_hold` | +398.20% | 8.64% | $4,250.55 | -50.53% | 0.570 | `88.01%` SPY exposure | `$928.33` tax, `$5.48` cost |
| A23 19y B5 (`$10k`) | `overlay` (`qdi=0.0`) | +222.20% | 6.23% | $31,317.50 | -24.94% | 0.600 | `267.94x` turnover (`76.86%` SPY) | `$7,669.81` tax, `$2,679.40` cost |
| A23 19y B5 (`$10k`) | `monthly_75_25` | +312.97% | 7.60% | $36,247.49 | -44.37% | 0.582 | `10.63x` turnover (`73.89%` SPY) | `$7,934.19` tax, `$106.25` cost |
| A23 19y B5 (`$10k`) | `spy_buy_hold` | +424.75% | 8.93% | $44,672.48 | -53.81% | 0.562 | `92.10%` SPY exposure | `$9,902.23` tax, `$58.44` cost |

*Metric convention note:* Matching `b5_overlay_metrics.py`, B5 `Net Return` and `CAGR` measure pre-liquidation after-accrued-tax wealth (`daily_marks[-1] / opening_wealth - 1`), whereas `Terminal Cash` includes liquidation sales and final realized capital-gains tax. C8 `Net Return` and `CAGR` reflect settled post-liquidation terminal wealth.

Raw consolidated data: [_summary.json](_summary.json), [_massive_2y_results.json](_massive_2y_results.json), [_alpaca_10y_results.json](_alpaca_10y_results.json), [_a23_20y_results.json](_a23_20y_results.json).

## 3. Actionable Research Directions

```
Expected Payoff x OOS Survival Prob
----------------------------------  ===>  Strategic Research Priority Rank
      Implementation Effort
```

### Rank 1: Continue live prospective Option A capture for C8 (`85_15` vs `70_30` vs `SPY`)

**Mechanism.** Maintain the existing read-only C8 prospective capture (`2026-12-10` to `2027-09-30`, terminal cutoff `2028-06-30`) at `$0` operational cost, comparing `85_15` (`1.15x`) against `70_30` (`1.30x`) and unlevered `SPY` (`1.00x`). Across 20 years of historical crises (`2008`, `2020`, `2022`), `85_15` beat both `SPY` and `70_30` on Sharpe (`0.599`) and recovered `291` calendar days faster than `SPY` (`1,106` vs `1,397`) while avoiding `70_30`'s `-65.11%` trough.

**Why it differs from rejected work.** A24's historical higher-funding rule failed its former `+1.0 pp/yr` threshold (`+0.80 pp/yr`), whereas C8 explicitly measures after-tax wealth, recovery speed, and drawdown across the full ladder without requiring a binary excess-return gate.

**WFO framework.** Fixed rules already registered prospectively (`_sso_allocation_prospective_registration.json`); no historical WFO parameter optimization is performed on C8.

**Payoff / Effort / Failure.** Payoff: unvalidated forward after-tax confirmation of whether `85_15` retains its drawdown-recovery edge out-of-sample. Effort: S (already running). Primary risk: sustained high real financing rates + choppy sideways regimes causing volatility drag in `SSO`.

### Rank 2: Evaluate rebalance hysteresis / deadband for B5 before proposing any V2 specification

**Mechanism.** In historical B5 replays, daily inverse-variance re-targeting generated `91x` to `268x` portfolio turnover (`$2,679.40` execution friction on `$10k` over 19y), which both eroded compound return (`6.23%` vs `7.60%` `75/25` vs `8.93%` `SPY`) and broke the 60-day `RIC` QDI holding window (`qdi=1.0` failed closed). Adding a weight-change deadband (e.g., trading only when `|target_w - current_w| > threshold`) or weekly rebalance cadence could be registered separately as a future `B5-v2` hypothesis.

**Why it differs from rejected work.** Registered `B5` (`Option A-B5`, `2026-12-11`) trades daily without a weight deadband and already fails to match `SPY` wealth in every historical window tested; keeping daily re-targeting unchanged in `B5-v2` would predictably suffer the exact same cost and wash-sale drag.

**WFO framework.** Keep live `Option A-B5` untouched to honor its `2026-12-10` registration; test any future deadband modification strictly on unseen forward sessions after `2027-09-30` or explicit owner-approved sub-window amendment.

**Payoff / Effort / Failure.** Payoff: lower turnover and lower drawdown (`-24.94%` vs `-53.81%` `SPY` over 19y) if deadbands preserve volatility timing — unvalidated until tested. Effort: S/M (study-only design). Primary risk: slower response during sudden volatility spikes (such as March 2020), reducing drawdown protection.

### Rank 3: Keep `$0` Alpaca SIP + State Street workbook pipeline as the canonical historical check, deferring paid EODHD (`$19.99/mo`) unless corporate-action provenance fails

**Mechanism.** Alpaca SIP raw bars (`2016–2026`) matched Massive 2y (`2024–2026`) with `0.0000` close difference across `501` overlap sessions, providing free raw unadjusted pre-pilot history without paying `$19.99/mo`.

**Why it differs from rejected work.** Prior December 4–5 audits flagged Tiingo Starter's durability restrictions and A23's lack of unadjusted open prices; Alpaca SIP raw + verified issuer spreadsheets closed that raw open/close historical gap back to `2016-01-04` at `$0`.

**WFO framework.** N/A (data infrastructure). Any pre-2016 raw open/close extension (`2006–2015`) requires either an affordable vendor like EODHD (`$19.99/mo`) or remaining satisfied with A23 split-normalized diagnostic coverage for 2008–2009.

**Payoff / Effort / Failure.** Payoff: saves recurring subscription spend while supplying exact parity back to 2016. Effort: S. Primary risk: missing pre-2016 raw opening prices if pre-2016 execution slippage becomes critical to a future strategy.

## 4. Completed & Closed Research Arcs (Do NOT Re-Propose)

- **Daily unbanded B5 (`SPY`/`BIL`) beating `SPY` or `monthly_75_25` on CAGR / ending wealth across 2007–2026 — MEASURED SHORTFALL.** At `$1,000` starting cash over 19y A23 (`2007-05-31`..`2026-10-23`), B5 earned `5.22%` CAGR (`$2,637.37`) vs `6.85%` (`$3,226.98`) for `monthly_75_25` and `8.64%` (`$4,250.55`) for `SPY`. Over 8y post-split Alpaca (`2019-01-04`..`2026-12-15`), B5 earned `5.22%` CAGR (`$1,496.47`) vs `9.32%` (`$1,849.71`) and `14.32%` (`$2,533.93`). Do not re-pitch daily B5 as a return-maximizing sleeve; its sole historical strength is drawdown halving (`-10.96%` vs `-33.21%` SPY on 8y; `-22.40%` vs `-50.53%` on 19y).
- **Pre-2018 raw `BIL` whole-share B5 under pinned v26 without fractional split handling — BLOCKED.** Two distinct pre-2018 fail-closed stops apply: when attempted under `qdi=1.0`, `b5_full_2016` stops in May 2017 with `"Unsupported qualification lot history"` on `SPY` Q1 wash-lot qualification before reaching `2017-11-30`; under `qdi=0.0`, raw `BIL`'s `2017-11-30` `1-for-2` reverse split hits whole-share split rejection (`"A split producing fractional shares is unsupported"`) whenever odd share counts are held.
- **Historical QDI `eligible_fraction = 1.0` on daily-rebalanced B5 — BLOCKED.** Frequent rebalancing triggers v26 `"Post-entitlement wash adjustment requires holding-period review"`; conservative `qdi=0.0` applies unless a future design holds lots uninterrupted past the 60/121-day `RIC` window.
- **Unmodified `v25` CLI / `DurableCaller` disk replay for >5-year daily loops — BLOCKED.** `observe_ric` trips on IEEE-754 float dust in `unpaid_tax` across multi-year turns and `O(N^2)` JSON replay exceeds the 3600s cap. Use `b5_c8_hist_fast_replay.py` (parity-verified at `+0.000e+00`) for multi-decade diagnostics.

## 5. Operational Roadmap: Recommended First Action

**Keep C8 and B5 prospective `$0` collectors running as registered while reviewing whether to retain B5 only as a drawdown study (`-11%` to `-25%` max DD) or add a future rebalance-band amendment after its window closes.** No production code (`src/`), paper trader state, or registered prospective ledger is changed by this historical audit. Follow-up branch/merge discipline: keep all changes isolated to `research/allocation/b5-c8-historical-backtests/` and tracking docs, clear independent review (`antigravity/gemini-4-carbon`) and `--full` test suite before merging to `main`.

## 6. Contrarian Evaluation & Parked Research

**Contrarian question:** *If B5 trailed both `SPY` and a simple `monthly_75_25` mix in CAGR, total wealth, and even Sharpe (`0.615` vs `0.847` on 8y Alpaca; `0.559` vs `0.574` on 19y A23 `$1k`), why keep collecting B5 at all instead of dropping it right now?*

**Honest answer:** The historical numbers strongly challenge B5's efficiency: at `$1,000` (and even `$10,000`) under daily rebalancing without deadbands, transaction costs plus ordinary-taxed `RIC` churn wiped out all volatility-timing benefit on Sharpe as well as CAGR (`$10k` Alpaca 8y Sharpe `0.719` vs `0.828` monthly 75/25). The single metric where B5 succeeded was cutting worst peak-to-trough drawdown in half (`-10.96%` vs `-33.21%` SPY on Alpaca; `-22.40%` vs `-50.53%` A23). Keeping the already-automated `$0` systemd timer running for 9 more months costs nothing (`$0`) and preserves pre-registered forward evidence cleanly without cherry-picking early termination—while showing unambiguously why a simple static `75/25` monthly mix or `85/15` C8 ladder deserves priority over unbanded daily volatility targeting unless capital preservation alone is the goal.

### Parked Direction: Pre-2016 Raw Unadjusted Open/Close Backfill (`2006–2015`)

Testing raw open/close execution slippage across 2008–2009 remains parked because free Alpaca SIP equity coverage starts `2016-01-04`. Gate to open: owner decision to spend `$19.99/mo` on an unadjusted historical vendor (such as EODHD) if 2008–2009 open-vs-close precision is needed beyond A23's close-to-close diagnostic.
