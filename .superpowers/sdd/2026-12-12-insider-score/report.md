# Registered insider cluster score implementation

BLOCKED

The single authorized historical re-score of dates used in the July 2026
study remains unused. The driver reached its required input check once for
`--eval-start 2015-01-02 --eval-end 2024-12-31` under
`scripts/run_capped.sh`, wrote the failure record and returned exit 1 by
design. It created no historical portfolio or tax book. There was no crash,
rerun, or scoring variant. [Study report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-13-insider-cluster-filed-time.md)
and [raw preflight JSON](../../../research/stock-signals/insider-cluster-filed-time/_score_preflight.json).

## Sources and measured checks

- The fixed run used combined release 1, membership vintage `db:4` and the
  registered membership fingerprint
  `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`.
  The combined tape fingerprint matched the registered coverage record. The
  raw JSON binds the read to clean scorer commit `2a8e9612`.
- The read-only price view had 302,151 adjusted Yahoo opens and closes across
  122 symbols and zero raw opens or closes. SPY had both adjusted fields on
  all 2,516 sessions. Combined release 1 also supplied 630 CRSP rows with no
  opens. The available data did not verify a price-to-cash-distribution bridge
  or a complete cash-distribution history for the two tax books. The database
  schema was inspected read-only, including table names only for paper
  distribution and split state.
- Four possible entries of 146 before funding were within 30 minutes of
  acceptance (2.74%). They were AES at 1,292 seconds, SYF at 119, GE at 1,549
  and RTX at 843. An actual entry count and its share are unmeasured. The
  registered flag diagnostic was 295 of 343 clusters. The possible entries
  included zero missing planned exits and zero early ended-series exits.
  [Raw source counts, dates and fingerprints](../../../research/stock-signals/insider-cluster-filed-time/_score_preflight.json)
  and [registered coverage evidence](../../../research/stock-signals/insider-cluster-filed-time/_event_coverage.json).

## Implementation and verification

- The driver binds the exact filing record and price tape, and checks the
  membership list and calendar. The synthetic replay uses the shared
  `TaxLotBook` for annual netting, deferred losses when a stock is repurchased,
  and year-end and terminal taxes. A 100,000-dollar starting balance gives
  the fractional-share model a dollar scale. It does not use private account
  records. The before-cost and before-tax curves add the charges back to
  the same fills as the costed account without reinvesting the add-backs.
  Pending cash distributions earned before liquidation appear at their
  after-tax settlement value in the terminal figure. The synthetic
  implementation consumes the supplied distribution classifications. It
  still needs verified evidence for those classifications in each arm.
  The drawdown check now includes starting cash as the first peak. The
  preflight was left as recorded. [Driver](../../../research/stock-signals/insider-cluster-filed-time/code/score.py),
  [account implementation](../../../research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py).
- The targeted wrapper run passed 31 tests, including 13 new synthetic tests
  and four script-help checks. The new study file adds 13 collected cases
  to the baseline floor of 3,206, giving 3,219 if the orchestrator updates
  the floor. No full suite was run. Ruff lint and formatting and the study
  layout check passed. [Synthetic tests](../../../research/stock-signals/insider-cluster-filed-time/code/tests/test_insider_score.py)
  and [collection floor](../../../tests/tiers.py).
- This was self-review. An independently checked historical price and
  distribution input, including tax classification and settlement dates,
  is still missing. The current evidence supplies no original cash basis
  for the simulation, no verified release time for the near-open filings,
  and no comparison against SPY. No orders, paper-state changes, database
  writes, deploys, pushes, or merges were performed.

## Handoff for the project docs

- [Roadmap row](../../../docs/roadmap.md#source-fixes-and-first-registered-tests).
  Keep the registered comparison open and record the required input check
  that blocked the authorized re-score.
- [Next steps](../../../docs/next_steps.md#running-phases).
  Replace the approval dependency with the verified price-basis and cash
  distribution dependency and record four possible near-open entries.
- [Changelog](../../../docs/changelog.md).
  Record the scorer and input check. Purchase code P covers open-market and
  private purchases.
- [Test tier](../../../tests/tiers.py).
  The targeted study file adds 13 tests. Baseline 3,206 plus 13 gives 3,219.
