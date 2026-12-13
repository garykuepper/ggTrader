# Insider cluster buying after Form 4 acceptance

**Classification** Internal quantitative research

**Date** 2026-12-13 UTC (2026-12-12 Pacific time)

**Audience** ggTrader research and project owner

## 1. Executive summary

The approved re-score on dates seen by the July 2026 study stopped before
calculating returns. It was pinned to 2015-01-02 through 2024-12-31, with
SPY on the same 2,516 trading sessions and the registered costs and taxes.
The combined tape provides prices already adjusted for distributions. The
required check could not establish prices suitable for measuring taxable gains
alongside a complete record of cash distributions. [Registered brief](2026-12-12-insider-cluster-filed-time-brief.md)
and [raw input checks](_score_preflight.json).

## 2. Quantitative performance context

| Measure requested for the registered dates | Insider rule | SPY |
|---|---|---|
| Compounded annual growth, worst peak-to-trough loss and Sharpe ratio (return relative to daily volatility), before and after costs and taxes | Unmeasured | Unmeasured |
| Account value at the last close after costs and taxes | Unmeasured | Unmeasured |
| Trades, average positions and average capital in insider stocks versus SPY | Unmeasured | Unmeasured |

The registered hurdle was 0.50 percentage points of annual growth above SPY
after costs and taxes. The comparison remains inconclusive because neither
arm was scored. The input check produced no portfolio returns or trading-halt
measurements. [Registered brief](2026-12-12-insider-cluster-filed-time-brief.md)
and [raw input checks](_score_preflight.json).

### Required input checks

- **Price basis failed.** All 302,151 Yahoo observations across 122 symbols
  contained adjusted opens and closes. The database view supplied zero raw
  opens and zero raw closes for those observations. All 2,516 SPY observations
  came from Yahoo. The release supplied another 630 CRSP observations, which
  provide no opening prices. The Yahoo loader requests prices adjusted for
  distributions. Adding those distributions again as cash would count them
  twice, and taxing the adjusted price change as a gain would change when and
  how the distributions were taxed. [Raw input checks](_score_preflight.json),
  [price-source runbook](../../../docs/kaggle_import_runbook.md#price-tables-side-by-side-and-their-edit-protection)
  and [combined reader](../../../sql/kaggle_schema.sql).
- **Cash distributions failed.** The measured price sources did not provide a
  verified price conversion and complete cash distributions for both arms.
  Verification needs dates, amounts and tax treatment in the same share units
  as the prices. The schema check found paper-state tables and a walk-forward
  results table by name. It supplied no historical distribution records for
  the comparison. [Raw input checks](_score_preflight.json).
- **Price coverage.** The earlier coverage check found 343 clusters, with 335
  price series and 333 exact opening prices. It found 146 possible entries
  before funding, with zero missing required exit closes and zero early
  ended-stock exits among those entries. The registered assumption for an
  ended series without a successor is sale on the last valid bar with zero
  recovery, a full loss of the remaining quoted value. [Coverage report](2026-12-12-insider-cluster-filed-time.md)
  and [raw input checks](_score_preflight.json).

### Filing cautions

Four of the 146 possible entries, or 2.74%, fell within 30 minutes of the
filing acceptance time. The count and share of actual simulated entries are
unmeasured because funding was never evaluated. An SEC acceptance clock
records when the agency accepted the filing. These four still need a release-time
check to establish when investors could see it. [Raw input checks](_score_preflight.json)
and [filing coverage report](2026-12-12-insider-cluster-filed-time.md#4-time-from-trade-to-first-eligible-open).

| Ticker | Possible entry date | Time from acceptance to open |
|---|---|---:|
| AES | 2017-11-14 | 21 min 32 sec |
| SYF | 2018-07-31 | 1 min 59 sec |
| GE | 2018-11-15 | 25 min 49 sec |
| RTX | 2020-10-30 | 14 min 03 sec |

Of 343 clusters, 295 relied on at least one filing with an unverifiable
trading-plan flag. The registered rule kept purchases except where the source
flagged a prearranged trading plan. Its purchase code P includes open-market
and private purchases, and the retained data identifies one reporting owner
per filing. [Registered brief](2026-12-12-insider-cluster-filed-time-brief.md)
and [filing coverage report](2026-12-12-insider-cluster-filed-time.md#3-purchase-flags-and-clock-exclusions).

## 3. Actionable research directions

The open requirement for this re-score is verified prices that exclude cash
distributions, together with matching distribution and tax records. The
portfolio implementation and synthetic checks are in the study folder.
[Scoring driver](code/score.py) and [synthetic checks](code/tests/test_insider_score.py).

## 4. Completed research

The July 2026 study remains the historical record. The owner-approved window
reuses dates that study saw, so the registered re-score would supply no
evidence on fresh dates. [July 2026 report](../insider-cluster/2026-07-19-insider-cluster-buy-nogo.md)
and [registered brief](2026-12-12-insider-cluster-filed-time-brief.md).

## 5. Operational status

The read-only input check used combined release 1 and membership vintage
`db:4`, the S&P 500 membership list in force on each acceptance date. The
price and membership fingerprints matched the coverage record. The driver
wrote the failure record before creating either tax book. No historical run
reached portfolio scoring. [Raw input checks](_score_preflight.json).

## 6. Evidence limits

Executable release times, the correct identity through ticker changes and
the distribution inputs remain unverified. The portfolio code was
self-reviewed and checked with synthetic data. Its real taxable comparison
remains unverified. [Coverage report](2026-12-12-insider-cluster-filed-time.md)
and [synthetic checks](code/tests/test_insider_score.py).
