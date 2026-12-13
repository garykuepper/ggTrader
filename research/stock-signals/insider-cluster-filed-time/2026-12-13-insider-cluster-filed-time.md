# Insider cluster buying after Form 4 acceptance

**Classification** Internal quantitative research

**Date** 2026-12-13 UTC

**Audience** ggTrader research and project owner

## 1. Executive summary

The re-score stopped before calculating returns. The single fresh retry on
December 13 returned HTTP 429 during Yahoo setup for AAP, before any stock
quotes or distributions arrived. Both prices were verified for **0 of 146**
possible entries, below the fixed minimum of **120**. SPY's rebuilt closes
passed the earlier input check. The pinned window, 2015-01-02 through
2024-12-31, reuses dates seen by the July 2026 study.
[Registered threshold](2026-12-12-insider-cluster-filed-time-brief.md#direct-yahoo-stock-input-check-2026-12-13),
[fresh retry evidence](_direct_yahoo_retry_input_check.json) and
[SPY price checks](_amended_score_preflight.json).

## 2. Quantitative performance context

| Measure requested for the registered dates | Insider rule | SPY |
|---|---|---|
| Compounded annual growth, largest peak-to-trough loss and Sharpe ratio (return relative to daily volatility), before and after costs and taxes | Unmeasured | Unmeasured |
| Final account value after costs and taxes | Unmeasured | Unmeasured |
| Trades, average positions, capital in insider stocks versus SPY, and trading skips by reason | Unmeasured | Unmeasured |

The registered hurdle is 0.50 percentage points of annual growth above SPY
after costs and taxes. The evidence leaves that comparison open.
[Registered brief](2026-12-12-insider-cluster-filed-time-brief.md)
and [raw amended input checks](_amended_score_preflight.json).

### Direct Yahoo stock check

The fresh capture was scoped to 92 symbols from 2014-12-01 through 2025-06-30.
Yahoo returned HTTP 429 at **21:02:40 UTC on 2026-12-13** during anonymous
setup for the first ticker, AAP. This left its two possible entries unverified.
The other 91 tickers, covering 144 possible entries, were unattempted. There
were zero stock rows and no partial capture to resume. The dated manifest
records the stopping time and its fingerprint is preserved. [Fresh retry evidence](_direct_yahoo_retry_input_check.json).

The earlier attempts had stopped during anonymous setup. The first met
HTTP 404 after a local cookie handling error. After correcting that error,
the next attempt met HTTP 429. Their manifests are preserved alongside the
new evidence. [Earlier direct Yahoo evidence](_direct_yahoo_input_check.json).

No Yahoo closes were available to compare with the 105 linked CRSP close
pairs. The numbers of pairs that match within 1% and pairs that disagree are
unmeasured. Dividend and split-adjustment checks had no Yahoo observations.
No entry reached a trading decision, so no cancellation can be classified as
a dead stock. The coverage record has one possible entry with an ended-series
marker, WBD, whose marker date follows its scheduled exit. Omitting firms
that later stopped trading could overstate returns if those firms performed
worse than the firms still covered. The capture supplies no measurement of
that bias. [Direct Yahoo evidence](_direct_yahoo_input_check.json) and
[frozen coverage](_event_coverage.json).

### Earlier combined stock price and distribution checks

| What could be verified | Possible entries |
|---|---:|
| Exact as-traded entry open | 0 of 146 |
| As-traded close in the combined output, at either the entry or exit date | 0 of 146 |
| Raw CRSP closing trades on both dates through the release's ticker-to-security links | 105 of 146 |
| Cash-distribution coverage from entry to exit | 0 of 146 |

All 146 opening and closing endpoint bars came from the adjusted Yahoo
segment. Of the 41 possible entries without a pair of raw CRSP closing trades,
39 had no eligible CRSP link and two had a link without a closing trade on
both dates. The retained CRSP extract supplies closing trades or bid-ask
midpoints, total returns and series ending dates. The raw-close check
excluded midpoints. The extract has no opening-price field, separate cash
distributions or realized delisting payouts. The full window ends at the
CRSP cutoff. The registered fallback for an ended stock without a successor
remains a last-valid-bar sale with zero recovery. [Raw amended input checks](_amended_score_preflight.json),
[price fields](../../../docs/kaggle_import_runbook.md#price-tables-side-by-side-and-their-edit-protection)
and [CRSP verification](../../audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#1-crsp-daily-prices).

### SPY price check

The State Street workbook supplied 40 payouts in the registered window.
The reconstruction used the saved A23 close on 2024-12-31 to set the price
scale, then reversed the payout adjustments on earlier bars. All 2,515 other
closes matched the separately retained A23 series within the pre-run tolerance
of $0.01. The median absolute difference was $0.000916 and the largest was
$0.004353 on 2021-11-24, when the reconstructed close was $469.44436 and A23
recorded $469.44000. Two published histories showed no SPY splits in the
window. The amendment assumes every cash distribution in both arms is a
qualified dividend taxed at 20%. The issuer classifications remain
unverified. [Raw amended input checks](_amended_score_preflight.json),
[A23 prices](../../../data/external/a23_inputs/SPY.csv),
[Finabase split history](https://finabase.io/symbol/spy/dividends) and
[Marilux split history](https://www.marilux.dev/en/data/SPY/).

### Filing cautions

Four of the 146 possible entries before funding, or 2.74%, fell within 30
minutes of acceptance. The actual trade count and share are unmeasured.
The SEC's acceptance clock shows when it received the filing. These possible
entries still need evidence of when investors could see it.
[Raw amended input checks](_amended_score_preflight.json)
and [timing coverage](2026-12-12-insider-cluster-filed-time.md#4-time-from-trade-to-first-eligible-open).

| Ticker | Possible entry date | Time from acceptance to open |
|---|---|---:|
| AES | 2017-11-14 | 21 min 32 sec |
| SYF | 2018-07-31 | 1 min 59 sec |
| GE | 2018-11-15 | 25 min 49 sec |
| RTX | 2020-10-30 | 14 min 03 sec |

Of 343 clusters, 295 relied on at least one filing with an unverifiable
trading-plan flag. The rule excludes purchases the source flags as part of
a prearranged trading plan. Purchase code P covers open-market and private
purchases, and the retained data identifies one reporting owner per filing.
[Registered brief](2026-12-12-insider-cluster-filed-time-brief.md)
and [purchase coverage](2026-12-12-insider-cluster-filed-time.md#3-purchase-flags-and-clock-exclusions).

## 3. Actionable research directions

The registered comparison still requires verified as-traded stock opens and
closes and complete stock cash-distribution records. The SPY reconstruction
check is available for reuse with the pinned inputs. [Scoring driver](code/insider_score.py),
[price input checks](code/insider_amended_inputs.py) and
[direct capture](code/capture_yahoo_stock_inputs.py).

## 4. Completed research

The July 2026 report remains the historical record. The original, amended
and direct Yahoo checks are preserved. None reached scoring.
[July 2026 report](../insider-cluster/2026-07-19-insider-cluster-buy-nogo.md),
[original input checks](_score_preflight.json),
[fresh retry evidence](_direct_yahoo_retry_input_check.json) and
[amended input checks](_amended_score_preflight.json).

## 5. Operational status

The capped amended check matched combined release 1 and membership vintage
`db:4`. The later capped capture stopped on the Yahoo access response before
creating either historical tax book. The single approved scoring run remains
unused. [Raw amended input checks](_amended_score_preflight.json) and
[direct Yahoo evidence](_direct_yahoo_input_check.json).

## 6. Evidence limits

The price reconciliation used an independently saved series whose source was
also Yahoo. The checked distribution amounts and closing prices establish
the SPY price basis for this window. Stock execution prices, cash
distributions, corporate actions and near-open filing visibility still need
evidence. The code was self-reviewed and verified with synthetic cases.
[Amended input tests](code/tests/test_amended_insider_inputs.py) and
[portfolio tests](code/tests/test_insider_score.py).
