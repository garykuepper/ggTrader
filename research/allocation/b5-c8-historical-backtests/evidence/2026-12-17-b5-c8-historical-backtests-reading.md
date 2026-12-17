# Plain-English Summary: B5 and C8 Free Historical Backtests

**Date:** 2026-12-17
**Record:** [Full technical report](../2026-12-17-b5-c8-historical-backtests.md) and [consolidated data](../_summary.json).

## What we tested

We ran historical simulations (replays of trading rules on past market dates) for two allocation rules using zero-dollar free data. All results deduct trading costs and taxable-account taxes, and compare every mix directly against buying and holding SPY (the S&P 500 fund) on identical dates.

Both rules test already-seen historical dates, so they check long-run behavior rather than serving as a fresh forward test. Meanwhile, the live paper trader stays stopped, and both `$0` daily prospective collectors keep running untouched.

The first rule, **C8**, mixes SPY with **SSO** (a fund targeting twice SPY's daily move) to test modest leverage from `1.15x` (`85_15`, 85 parts SPY and 15 parts SSO) up to `2.00x` (`100%` SSO). The second rule, **B5**, shifts money daily between SPY and **BIL** (a short-term US Treasury-bill fund) based on recent stock volatility (how sharply daily prices swing).

## Main findings in plain words

- **Modest C8 leverage (`85_15`, `1.15x`) gave the best risk-adjusted balance over 20 years.** Over `2006-06-22` to `2026-10-23`, `$10,000` grew to `$86,010.19` (`11.18%` yearly CAGR) with a `0.599` Sharpe ratio (return per unit of volatility) and `1,106` recovery days, beating SPY's `$58,840.78` (`9.12%` CAGR, `0.576` Sharpe, `1,397` recovery days).
- **Higher C8 leverage raised ending wealth but created painful crashes.** Putting everything into SSO (`2.00x`) reached `$135,921.23` over 20 years (`13.71%` CAGR), but fell `-79.31%` from peak to trough and took `1,711` days to recover.
- **B5 halved crash losses yet lagged SPY and a static mix in every period.** Over `2019-01-04` to `2026-12-15` (`$1,000` start), B5 limited its worst drop to `-10.96%` versus `-33.21%` for SPY, yet grew to only `$1,496.47` (`5.22%` CAGR) versus `$1,849.71` (`9.32%`) for monthly `75/25` and `$2,533.93` (`14.32%`) for SPY.
- **Why B5 fell behind.** Adjusting weights every single day generated `91.19x` to `267.94x` turnover (total dollars traded divided by starting wealth), costing `$232.18` on `$1,000` and `$2,679.40` on `$10,000` over 19 years while breaking 60-day holding windows required for lower qualified-dividend taxes.

## Headline scoreboard

| Strategy & Dataset | Arm | Yearly Growth (CAGR) | Worst Drop (DD) | Sharpe | Ending Cash |
|---|---|---:|---:|---:|---:|
| Massive 2y C8 (`$10k`) | `spy` (`1.00x`) | 8.96% | -18.68% | 0.577 | $11,856.06 |
| Massive 2y C8 (`$10k`) | `85_15` (`1.15x`) | 9.17% | -21.13% | 0.541 | $11,901.98 |
| Massive 2y C8 (`$10k`) | `70_30` (`1.30x`) | 9.39% | -23.60% | 0.514 | $11,948.27 |
| Massive 2y B5 (`$1k`) | `overlay` | -2.83% | -6.21% | -0.282 | $973.61 |
| Alpaca 11y C8 (`$10k`) | `spy` (`1.00x`) | 11.54% | -32.31% | 0.729 | $32,982.71 |
| Alpaca 11y C8 (`$10k`) | `85_15` (`1.15x`) | 12.93% | -37.90% | 0.702 | $37,735.52 |
| Alpaca 11y C8 (`$10k`) | `70_30` (`1.30x`) | 14.04% | -41.91% | 0.686 | $41,996.94 |
| Alpaca 8y B5 (`$1k`) | `overlay` | 5.22% | -10.96% | 0.615 | $1,496.47 |
| Alpaca 8y B5 (`$1k`) | `monthly_75_25` | 9.32% | -18.91% | 0.847 | $1,849.71 |
| Alpaca 8y B5 (`$1k`) | `spy_buy_hold` | 14.32% | -33.21% | 0.820 | $2,533.93 |
| A23 20y C8 (`$10k`) | `spy` (`1.00x`) | 9.12% | -53.74% | 0.576 | $58,840.78 |
| A23 20y C8 (`$10k`) | `85_15` (`1.15x`) | 11.18% | -58.41% | 0.599 | $86,010.19 |
| A23 20y C8 (`$10k`) | `70_30` (`1.30x`) | 11.66% | -65.11% | 0.574 | $93,806.18 |
| A23 19y B5 (`$1k`) | `overlay` | 5.22% | -22.40% | 0.559 | $2,637.37 |
| A23 19y B5 (`$1k`) | `monthly_75_25` | 6.85% | -41.88% | 0.574 | $3,226.98 |
| A23 19y B5 (`$1k`) | `spy_buy_hold` | 8.64% | -50.53% | 0.570 | $4,250.55 |

## Honest limits and blocked cases

Massive 2y B5 triggered a mismatch flag (`descriptive_only`) because the overlay held `53.48%` SPY versus `69.87%` in the `75/25` mix. Both Alpaca 8y and A23 19y cleared that exposure-matching check (`-3.09 pp` and `+0.98 pp` differences at `$1k`).

Pre-2018 Alpaca B5 failed an accounting safety check because BIL had a `1-for-2` reverse stock split in 2017 (`Unsupported qualification lot history`). Post-split B5 also failed when assuming qualified dividend tax rates due to frequent trading wash rules, so conservative ordinary income tax rates (`qdi=0.0`) apply.

On the 20-year A23 file, prices are split-adjusted daily closes (`close_to_close_split_normalized`), which omits real opening-bell trading spreads. On `2016-01-04` to `2026-12-15`, free Alpaca SIP prices matched Massive prices to `0.0` cents across all `501` shared days, so `$19.99` monthly vendor data is unnecessary unless pre-2016 open prices become critical.

## Practical takeaway

Keep both zero-dollar daily collectors running on schedule so prospective data stays unbroken. C8 (`85_15`) holds up well across 20 years on Sharpe and recovery time, whereas B5 only earns its keep if cutting crash depth in half matters more than compound growth or adding a future trading deadband.
