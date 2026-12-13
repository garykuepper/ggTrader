# Insider cluster filed-time implementation handoff

Status **DONE_WITH_CONCERNS**

## Delivered

Backlog entry 1 has its own study in the stock-signals category, placement row
9. It contains a dated, registered rule, a read-only evidence driver, the input
coverage report and the machine-readable event ledger. The rule is **not
scored**. It fixes a 14-calendar-day purchase window, the first regular open
after SEC acceptance, a 126-session hold, ten positions at most, equal 10%
initial targets, unallocated capital in SPY, zero recovery at a recognized
ended-stock exit, fees and slippage of 0.05% each per side, illustrative 37% and
20% tax rates, and a 0.50-percentage-point after-tax annual growth margin over
SPY. The pinned window overlaps the old study. Its return record stays in its
historical study. [Registered rule](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md).

The driver reads the live Form 4 table through the server-enforced read-only
connection, the retained SEC bulk file, membership load `db:4` and both price
tapes through `load_bars()`. It reads Yahoo daily bars only and pins combined
release 1. Its result stores filing IDs and accepted times for all three
contributing owners, historical membership provenance, tape and clock hashes,
price presence and reasons a cluster could not enter. [Study and rerun command](../../../research/stock-signals/insider-cluster-filed-time/README.md).

## Exact measurements

With `--eval-start 2015-01-02 --eval-end 2024-12-31`, the query read 16,998
code-P rows, including recorded filing-date labels as late as January 3,
2025 so labels after year end did not conceal an acceptance in the window.
Fifty-nine failed the purchase or identity screen. Ten had conflicting
acceptance clocks, and 16,929 had one matching clock. Four of the screened
rows were flagged for 10b5-1, 16,935 had a stored false flag and zero had a
database null. Ten conflicting rows affected zero in-universe clusters in
the coverage comparison. The rule allows unknown plans, so zero clusters
were dropped for missing flags. Setting aside pre-checkbox false or
missing flags would remove 295 clusters and leave 48. The screen counted
13,795 such purchase rows. [Raw query, filter and membership measurements](../../../research/stock-signals/insider-cluster-filed-time/_event_coverage.json).

The acceptance-year counts from 2015 to 2024 were **35, 31, 31, 35, 44,
41, 30, 34, 40 and 22**, for 343 clusters. Both tapes mapped 335 clusters
to a price series and 333 to the scheduled open. No series was found for
five CTL and three BLL clusters. Two ARNC clusters had a series but lacked
the required open. Five clusters under ARNC, BHGE and WBD mapped to series
that later ended without a successor in the combined tape, with one
possible entry and zero early ended-stock exits. The ten-position cap
excluded 54 signals, existing issuer positions excluded 126 and the window
end excluded seven. The resulting 146 possible entries all had the scheduled
exit close. SPY had an open and a close on all 2,516 sessions in both tapes.
[Annual coverage and tape details](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time.md).

The third disclosed insider's trade to acceptance was 0/3/7/1,532 calendar
days (minimum, median, 90th percentile and maximum). The trade to scheduled
open was 1/5/8/1,533 days. Acceptance to the open was
0.0330556/16.8794444/64.9796667/93.5133333 hours. The current archive matched
four fresh original Form 4 header checks and 22 copied header readings within
the window, all to the second. The four direct downloads returned HTTP 200.
Two direct samples lacked a plan checkbox, one used `0` and one used
`false`. The longest lag's original filing confirmed the February 28, 2020
trade and May 9, 2024 Eastern acceptance. [Raw time distributions and source digests](../../../research/stock-signals/insider-cluster-filed-time/_event_coverage.json).

## Verification

- The canonical `scripts/run_capped.sh` invocation is in the study README.
  The local launcher used the host project's configured connection because the
  worktree lacks a local virtual environment and database configuration. The
  run exited 0 and its JSON identifies clean implementation commit
  `8a06530246cf5eb3c51d608b1124d30f7fc963ba`. JSON SHA-256
  `b55d151657d12ee13d0090b5c1fbc19fe9162f81030906b3e85a7bc655bff7af`.
  Bulk Parquet SHA-256
  `dc4eb056af830e65604dbc565c53bea668c974ae827b61e65e391f8a3185c30b`.
- The four raw checks and their download manifest are in the new dated folder
  `/media/thesix/ggTrader-data/insider-cluster-filing-spot-check-2026-12-12/`.
  The downloader used the existing SEC helper. Manifest SHA-256
  `05006ec1f74ecb2107974787fdc5cfc3630a1bd9cc14f79d4bcbf96582b3ae12`.
  The bulk source files were only read.
- `scripts/run_tests.sh <study>/code/tests <driver static help node> <driver guarded help node> --import-mode=importlib -q`
  passed **16 tests**. A separate targeted `--collect-only` run measured
  **14 new study tests**. The two driver checks are in
  `tests/scripts/test_scripts_have_help.py`. The current study-floor value is
  3,189, so its corresponding increment is 3,203. The whole tier was outside scope.
- `ruff check .`, `ruff format --check <study>/code`,
  `scripts/study.py check <study>` and `git diff --check` passed. A separate
  check reconciled every annual table row, validated all 343 event time
  sequences and purchase windows, and reread the original filings to verify
  four header digests and the longest-gap trade date.
- The first attempt to launch through the optional dotenv command-line
  interface failed because that interface is absent. The existing Python
  dotenv loader supplied the configured connection for the successful run.
  Tests ran through the repository runner with its dotenv stub.
- Builder self-review only. There was no database write, broker order or
  production service operation.

## Remaining evidence limits

Acceptance can precede public posting. One possible entry, SYF on July 31,
2018, was 119 seconds after acceptance. The first opening price fails the
publication check until an independent record shows the filing was public by
then. The stored inputs also cannot distinguish open-market from private
code-P purchases, all joint reporters, or true missing flags from stored false
values. The input coverage uses literal historical ticker symbols. Its later
ended-series markers establish series boundaries, and corporate identity,
execution price basis, distributions and tax accounting require additional
verification before interpreting a score. No returns were computed.

## Shared files for the lead

- Roadmap under Source fixes and first registered tests. Add a Done row for
  the input measurement and registration. Backlog entry 1, 343 S&P 500
  clusters, 333 usable opens on both tapes, rule not scored.
- Next steps under Work now. Replace the two-entry filing statement with
  entry 1 registered and not scored. Carry forward the one publication-time
  exception and flag and price identity limits. Entry 6 was outside this work.
- Task 3 (Insider and SEC filing timestamps) in the parallel-fixes plan. Link
  the new brief and coverage evidence as follow-up to the existing numbered
  steps. Preserve the old study verdict.
- Changelog. Add a dated entry for the read-only event and price check,
  mentioning the 343 clusters, 333 opening prices and unscored registration.
- History. Move any dated completion note when the lead closes the milestone.
  Keep the Done row visible on the roadmap.
- Tests. Increment `STUDIES_MIN_COLLECTED` by the 14 new tests when integrating
  this slice.
