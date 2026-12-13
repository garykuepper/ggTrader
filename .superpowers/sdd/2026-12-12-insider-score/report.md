# Registered insider cluster score implementation

BLOCKED

## Single owner-approved retry on 2026-12-13

The branch was fast-forwarded to `cb8146d0` before the retry. The existing
capture driver paced requests at two seconds and archived any dated chart
responses separately from anonymous setup responses. Yahoo returned HTTP
429 from `query1.finance.yahoo.com` while preparing AAP at 21:02:40.568613
UTC. This stopped the only fresh attempt. Zero chart responses or stock
action rows were saved, so there was no partial capture to resume.
[Retry record](../../../research/stock-signals/insider-cluster-filed-time/_direct_yahoo_retry_input_check.json)
and [capture code](../../../research/stock-signals/insider-cluster-filed-time/code/capture_yahoo_stock_inputs.py).

The failure affected two AAP possible entries. The other 91 tickers and
144 possible entries were unattempted. Verified paired entry and exit
prices were **0 of 146**, short of the required **120**. None of the 105
previously linked CRSP pairs could be compared against Yahoo. The prior
SPY check passed. The 2015-01-02 through 2024-12-31 re-score of dates used
in July 2026 did not run, so performance after costs and taxes is
unmeasured in both arms. [Retry record](../../../research/stock-signals/insider-cluster-filed-time/_direct_yahoo_retry_input_check.json).

All 43 targeted checks passed. The capture assertions were extended within
the existing cases. The inherited study test floor is 3,243.
[Capture tests](../../../research/stock-signals/insider-cluster-filed-time/code/tests/test_capture_yahoo_stock_inputs.py)
and [test floor](../../../tests/tiers.py#L31).

## Original direct Yahoo attempts

The 120-of-146 threshold for the direct Yahoo check was committed as
`fa5fda4c` before contacting Yahoo. The corrected capture stopped on HTTP
429 from `query1.finance.yahoo.com` during anonymous setup for AAP. The
first attempt had stopped on HTTP 404 during cookie setup. The local cache
had discarded the fresh anonymous cookie, so yfinance repeated that step.
The correction retained the cookie in memory. Both dated manifests are
preserved and no further provider call followed the 429.
[Direct Yahoo evidence](../../../research/stock-signals/insider-cluster-filed-time/_direct_yahoo_input_check.json)
and [capture implementation](../../../research/stock-signals/insider-cluster-filed-time/code/capture_yahoo_stock_inputs.py).

The batch requested 92 tickers. No stock quote or action rows were returned.
A setup attempt for AAP affected two possible entries and the other 91 tickers
were unattempted. Verified stock opens and direct exit closes were both **0 of
146**, leaving the combined entry-and-exit check **120 below the threshold**.
None of 105 linked CRSP close pairs could be compared. Price-ratio checks,
split applications, actual dead-stock cancellations and actual entry timing
remain unmeasured. There were zero score runs.
[Direct Yahoo evidence](../../../research/stock-signals/insider-cluster-filed-time/_direct_yahoo_input_check.json).

## Earlier amended input check

The December 13 owner-approved accounting amendment was committed as
`edc86955` before any scoring. The single capped invocation of the amended
driver used `--eval-start 2015-01-02 --eval-end 2024-12-31`, combined release
1, membership vintage `db:4` and `--dead-stock-loss 1.0`. It wrote the raw
input checks and exited 1 by design before creating either historical
portfolio. The authorized re-score of dates used in the July 2026 study
remains unused. There was no crash, rerun, or scoring variant.
[Study report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-13-insider-cluster-filed-time.md)
and [raw amended input checks](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json).

## Sources and measured checks

- **Stock inputs failed.** Exactly 0 of 146 possible entries before funding
  had a verified as-traded open, 0 had a direct combined as-traded close on
  either endpoint, 105 had both as-traded endpoint closes from linked raw CRSP
  trades and 0 had verified cash-distribution coverage. All 146 entry and exit
  bars came from the adjusted Yahoo segment. Of 41 without both linked CRSP
  closing trades, 39 had no eligible release link and two had a link without
  both closing trades. The retained CRSP schema has no explicit distribution
  or open field. Delisting payout data were also absent.
  [Raw stock checks](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json).
- **SPY reconstruction passed.** The workbook hash matched the B12 input
  record at `49968e3e`; its 62 payouts covered B12's longer window and 40
  fell in this window. The A23 raw close on 2024-12-31 set the price scale.
  All 2,515 remaining closes were within $0.01. The maximum difference was
  $0.004353 on 2021-11-24 and the median was $0.000916. Published split
  histories reported zero events in the window. The approved tax convention
  applies 20% to all distributions in both arms. Actual issuer classifications
  were unverified. [Raw SPY checks](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json),
  [Finabase](https://finabase.io/symbol/spy/dividends) and
  [Marilux](https://www.marilux.dev/en/data/SPY/).
- Four of 146 possible entries before funding were within 30 minutes of
  acceptance (2.74%). The actual entry share is unmeasured. The
  unverifiable-plan diagnostic was 295 of 343 clusters.
  [Filing records](../../../research/stock-signals/insider-cluster-filed-time/_event_coverage.json).
- The amended JSON binds the read to clean verification commit `381806c9`.
  The frozen event and combined price fingerprints and the membership
  fingerprint `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`
  matched. Both the original and amended input failures remain on record.
  [Original preflight](../../../research/stock-signals/insider-cluster-filed-time/_score_preflight.json)
  and [amended preflight](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json).

## Implementation and verification

- The benchmark check uses a single A23 level anchor. It reverses the
  issuer's cash adjustments on both the open and close, then compares each
  other close. The portfolio prototype retains the shared `TaxLotBook`,
  $100,000 illustrative balance and same-fill cost and tax add-backs. It
  models pending cash entitlements in terminal settlement. Actual tax books
  and their performance remain unverified. [Driver](../../../research/stock-signals/insider-cluster-filed-time/code/insider_score.py),
  [price inputs](../../../research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py)
  and [portfolio code](../../../research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py).
- The targeted wrapper passed 43 amended input and capture checks, including
  the five capture cases introduced before the owner retry. Ruff lint and
  formatting and the study layout check passed.
  This was self-review. There were no orders, database writes, paper-state
  changes, deployments, pushes or merges. [Input tests](../../../research/stock-signals/insider-cluster-filed-time/code/tests/test_amended_insider_inputs.py)
  and [collection floor](../../../tests/tiers.py#L31).

## Handoff for the project docs

- [Roadmap row](../../../docs/roadmap.md#source-fixes-and-first-registered-tests).
  Record the amendment, verified SPY prices and the direct Yahoo block.
  The stock comparison stays open.
- [Next steps](../../../docs/next_steps.md#running-phases). Record the owner's
  approval, successful SPY input check and the 0-of-146 verification
  against the 120 minimum after Yahoo returned HTTP 429.
- [Changelog](../../../docs/changelog.md). Record the amended input check.
  Add the stop on direct capture. Code P includes open-market and private purchases.
- [Test tier](../../../tests/tiers.py#L31). The retry adds no collected
  tests. There is no completion event for the history page.
