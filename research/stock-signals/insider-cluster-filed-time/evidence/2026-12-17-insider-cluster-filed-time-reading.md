# Plain-English Summary: Insider Cluster Buying Score

**Date:** 2026-12-17
**Word list:** [reference sheet](reference-sheet.md).
**Record:** [Full technical report](../2026-12-17-insider-cluster-filed-time.md), [raw score JSON](../_registered_score.json), and [reproducibility pin](../PIN.json).

## Bottom line

The registered insider cluster-buying rule did not beat SPY after costs and taxes, by 2.53 percentage points a year, on 2015-01-02 to 2024-12-31. SPY is the fund that tracks the S&P 500 stock index.

Starting with $100,000 in both taxable accounts, the insider rule finished at $212,907 (7.86% a year). Buying and holding SPY over the exact same dates finished at $268,298 (10.39% a year). The rule needed to beat SPY by at least +0.50 percentage points a year, so the hurdle was not met.

## What we tested

The rule watched SEC Form 4 filings (public reports of stock purchases by company officers, directors, and large owners). Whenever three distinct insiders bought an S&P 500 stock within 14 calendar days, the rule scheduled a buy at the first regular NYSE opening strictly after the third filing's SEC acceptance time.

Each position started at 10% of account value and was held for 126 trading sessions (roughly six months), with at most 10 insider stocks held at once and idle money kept in SPY. Both arms paid 0.05% fee plus 0.05% adverse slippage (the assumed trading spread cost) per trade side and taxable-account taxes (37% short-term, 20% long-term, and 20% on every cash dividend).

This single registered score ran once at clean commit `fe581f0b` with no tuning afterward. Because 2015-01-02 to 2024-12-31 overlaps the July 2026 study, this is a re-score on seen dates rather than fresh-date evidence. The July 2026 report and its numbers stay on record unchanged.

## Main numbers

| Basis | Portfolio | Yearly growth (CAGR) | Final value | Worst fall | Sharpe (return per unit of day-to-day swings, so higher is better) |
|---|---|---:|---:|---:|---:|
| After costs and taxes | Insider rule | 7.86% | $212,907.06 | -47.01% | 0.460 |
| After costs and taxes | SPY buy-and-hold | 10.39% | $268,297.63 | -31.86% | 0.666 |
| Before taxes | Insider rule | 9.97% | $258,184.95 | -43.74% | 0.585 |
| Before taxes | SPY buy-and-hold | 12.01% | $310,372.03 | -31.43% | 0.776 |
| Before costs and taxes | Insider rule | 10.25% | $264,846.03 | -42.81% | 0.607 |
| Before costs and taxes | SPY buy-and-hold | 12.03% | $310,755.58 | -31.42% | 0.777 |

- **Trailing even before costs and taxes:** The insider rule earned 10.25% a year before costs and taxes versus 12.03% for SPY, and dropped much harder (-47.0% versus -31.9% after tax).
- **Higher trading and tax bills:** The insider arm paid $6,661 in trading costs versus $384 for SPY, and $45,278 in taxes versus $42,074 for SPY.
- **Portfolio activity:** Out of 343 S&P 500 clusters, 146 qualified as possible entries, 120 had verified prices, and 118 were entered (URI and ED were skipped for insufficient funding).
- **Capital mix:** The insider portfolio averaged 5.86 insider positions, keeping 58.9% of invested capital in insider stocks and 41.1% in SPY.

## Honest limits

- **Coverage narrowing:** Of 343 clusters, 126 were blocked because the issuer was held, 54 by the 10-position cap, 2 because ARNC lacked an open, and 7 because holds ran past 2024-12-31.
- **Missing price history:** 8 clusters were blocked because BLL and CTL had no prices in the combined history. That is the CRSP plus Yahoo price record, which keeps stocks that later stopped trading. They were the 2 unloaded tickers of 124 requested.
- **Zero price margin:** Exactly 120 of 146 possible entries had verified opening and exit prices (the registered minimum). The other 26 were cancelled, including APD, CNX, and EQT because a second source could not confirm their historical share counts (uncorroborated share restatements).
- **Trading-plan flags and filing timing:** 295 of 343 clusters carried an unverifiable prearranged trading-plan flag. Three entered trades (SYF, RTX, and GE) arrived within 30 minutes of the opening bell, and SYF sat 119 seconds before the open without release-time proof.
- **Modeled spin-off cash:** One held GE position received 7 whole WAB shares in the 2019 spin-off (a parent distributing shares of another company). The leftover fraction was modeled as cash paid on 2019-03-01 at $72.77 per WAB share, an assumption rather than a reported figure.

## Practical takeaway

This study is closed and pinned, and the 2015-01-02 to 2024-12-31 window will not be rescored. The paper trader remains stopped, and no live or paper orders were sent. Any future insider idea would need cleaner post-2023 open-market filing data and fresh post-registration dates.
