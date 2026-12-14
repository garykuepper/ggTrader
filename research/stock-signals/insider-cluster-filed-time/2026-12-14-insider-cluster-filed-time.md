# Insider cluster buying after Form 4 acceptance

**Classification** Internal quantitative research

**Date** 2026-12-14 UTC

**Audience** ggTrader research and project owner

## 1. Executive summary

Yahoo returned HTTP 429 (rate limit) at **17:01:38.819773 UTC on 2026-12-14**
during setup for AAP, the first ticker. The one authorized capture stopped
with zero stock rows. **0 of 146** possible entries had both an opening price
and an exit closing price verified in the units actually traded. The
registered minimum was **120 of 146**, so the rule remains **unscored** for
2015-01-02 through 2024-12-31. [Registered input check](2026-12-12-insider-cluster-filed-time-brief.md#direct-yahoo-stock-input-check-2026-12-13)
and [raw retry evidence](_direct_yahoo_retry2_input_check.json).

## 2. Stock input check

| Check | Result |
|---|---:|
| Tickers reached | 1 of 92 |
| Possible entries for AAP, unverified | 2 of 146 |
| Possible entries for the other 91 tickers, unattempted | 144 of 146 |
| Verified opening prices | 0 of 146 |
| Verified Yahoo exit closes | 0 of 146 |
| Yahoo and CRSP closing-price pairs compared | 0 of 105 available from the earlier check |
| Pairs within 1% and pairs outside 1% | Unmeasured |
| Stock dividend and split checks | Unmeasured |

The capture was configured for quotes from 2014-12-01 through 2025-06-30.
It retained only the manifest, which records the stop. The
evidence JSON preserves its SHA-256 fingerprint. The two AAP entries were
scheduled for 2016-08-24 and 2017-06-01. Neither reached a trading decision.
[Raw retry evidence](_direct_yahoo_retry2_input_check.json) and
[earlier combined price check](_amended_score_preflight.json).

## 3. Performance comparison

The registered pass bar is 0.50 percentage points of annual growth above SPY
after costs and taxes. There is no return comparison. The earlier SPY check
passed, with 2,515 closes within one cent of the saved reference. The
approved accounting assumes a 20% tax on every dividend in both portfolios.
A score on these dates would be a re-score of dates the July 2026 study
already saw. The registered scoring run remains unused.
[Registered rule](2026-12-12-insider-cluster-filed-time-brief.md),
[SPY price check](_amended_score_preflight.json) and
[July 2026 report](../insider-cluster/2026-07-19-insider-cluster-buy-nogo.md).

## 4. Evidence limits and status

Of the 343 clusters, 295 depend on at least one filing whose prearranged
trading-plan flag could not be verified. Four possible entries came within
30 minutes of SEC acceptance: AES (21 min 32 sec), SYF (1 min 59 sec),
GE (25 min 49 sec) and RTX (14 min 03 sec). Acceptance records when the
SEC received a filing. The time investors could first see it remains
unverified for those entries. [Filing coverage](2026-12-12-insider-cluster-filed-time.md)
and [raw retry evidence](_direct_yahoo_retry2_input_check.json).

The authorized input check is complete and the study remains open and
unscored. Alpaca history begins in 2016, so using it would change the
registered window and require an owner decision. The earlier attempts and
their results are preserved. This report and its evidence were self-reviewed.
[2026-12-13 report](2026-12-13-insider-cluster-filed-time.md).
