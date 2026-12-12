# Task 2 (B2 central-bank event inputs and registered rule)

DONE

The input check found 94 verified statement clocks and five announcements with a passing
same-window price sample for at least one of the three country funds. Four of those dates
passed for all three funds and SPY, the fund that tracks the S&P 500. Neither entry had any
event with all the information needed for a trading test. The two entries remain unregistered.
No returns were scored. [Study brief](../../../research/stock-signals/fomc-country-etf-reaction/2026-12-11-fomc-country-etf-reaction-brief.md).

## What was built

- An event study in placement row 9, which includes studies of candidate data availability.
  The offline `event_table(workbook, calendar)` reads the named workbook sheet and joins the
  Board clocks on the event date. It checks the original Eastern clock, including daylight
  saving time. A row counts as covered only with a matching clock, the workbook surprise,
  the exact sampled window and a passing historical price check for that fund.
- A small addition to the existing spreadsheet reader to select a named sheet. This preserves
  the existing reader for callers that take the first sheet and avoids a new dependency.
- A saved evidence calendar, the 840-row country-fund event table and a per-minute timing
  record. The evidence calendar links each checked Board release and records the Alpaca
  request parameters and response fingerprints. A fingerprint is the SHA-256 of a saved file
  and can be used to check its bytes. [Study files](../../../research/stock-signals/fomc-country-etf-reaction/README.md).

## Measurements

All counts below were measured from the held workbook, saved releases or market-data responses.
The earlier audit supplied the five sample dates, and their release clocks were checked again.

| Input check | Measured result | Source |
| --- | --- | --- |
| Workbook, 1994-02-04 through 2026-10-28 | 280 distinct dates, 280 populated MP1 values and 840 date-and-fund rows | `sffed-usmpd-USMPD.xlsx`, sheet `Statements`; workbook fingerprint `2b91297c42cf692dd74f65eabf7ee97f81d452676e23fa02edb222bfa60f0d0a` |
| Release clocks against the same 280 workbook dates | 94 match, from 2008-10-08 through 2026-10-28 | Evidence calendar, `statement_inventory.checks` |
| Unverified release clocks | 155 dated pages without an explicit clock, 30 early dates without a linked statement, and the 2019-10-04 conference call without a same-day public statement | Evidence calendar and [Board minutes](https://www.federalreserve.gov/monetarypolicy/fomcminutes20191030.htm) |
| Board download attempts | 281 requests, 279 successful and two HTTP 404 responses. The 2007-06-28 release was found at a different linked address and had no explicit clock. The 2019-10-04 minutes identify the planned 2019-10-11 public announcement. | Three Board download manifests |
| Alpaca, 2022-03-16 through 2023-03-22 | 25 HTTP 200 responses, five for minute trade summaries and 20 for quote probes. All 60 country-fund quote probes and all 20 SPY probes returned a valid buy and sell quote. One quote response had a next page, which was unnecessary for checking quote presence. | Evidence calendar, `alpaca_sample.requests` and `windows` |
| One-minute bars in 32-minute windows | EWG 160/160, EWJ 160/160, EWU 158/160, SPY 160/160. Missing EWU bars at 14:05 and 14:06 Eastern on 2022-11-02. | Bar timing CSV and evidence calendar |
| Passing windows | 14/15 for country funds and 5/5 for SPY. Four dates passed for every sampled symbol. The full event table has 826 false coverage rows, including dates outside the price sample. | Event table and evidence calendar |
| Availability for the 638 historical bars | All have the minute end and a retrieval time between 2026-12-12 06:39:35.363678 and 06:39:57.773852 UTC. Zero have a verified original publication time. | Bar timing CSV |

MP1 is the unexpected change in the interest-rate target inferred from futures contracts, which
are agreements traded at a price today for settlement later. The workbook measures it using
prices through 20 minutes after the announcement. That makes it unavailable to the immediate
entry on all 280 dates. Its first historical publication time is also unknown.
[San Francisco Fed methods and workbook](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/).

For delayed entry, five dates with at least one passing fund window are five announcements.
Current coverage measures only the period around the statement. It does not establish a
matched SPY quote or a U.S. fill when the home market next opens. The Alpaca response records
when the trade minute started, and the provider's free history excludes the latest 15 minutes.
The response does not establish the time at which the original quote, completed bar or a
later correction was available. Zero events support the full delayed entry and exit as
proposed. [Alpaca market data](https://docs.alpaca.markets/us/docs/about-market-data-api),
[how Alpaca labels minutes](https://docs.alpaca.markets/us/docs/market-data-faq).

## Commands and checks

Commands ran in the worktree of `f81bf6ce` on `t3/a1965d28`. The interpreter and Ruff came
from the repo's installed environment at `/home/flynn/ggTrader/.venv`. The branch stays local.

- `scripts/study.py new stock-signals fomc-country-etf-reaction --kind event --placement 9 --date 2026-12-11`
  scaffolded the study.
- The download helper in the source audit wrote four new dated folders under
  `/media/thesix/ggTrader-data/`. The Board index and release pass ran through
  `/tmp/ggt_b2_board_20261211.py /tmp/ggt_b2_dates_20261211.txt`; two follow-up invocations
  used the older index paths and the corrected Board address. The fixed five-event Alpaca
  probe ran through `/tmp/ggt_b2_alpaca_20261211.py` using the repo's existing data
  credentials. No paid access was requested. These calls used the audit downloader, with the
  neutral user agent, and produced one manifest per folder. The offline evidence pass
  `/tmp/ggt_b2_measure_20261211.py` rehashed all saved download responses and measured the
  figures. The evidence calendar records the manifest names, fingerprint and counts.
- `scripts/run_tests.sh research/stock-signals/fomc-country-etf-reaction/code/tests/test_events.py -q`
  initially failed all four requested cases because the public function did not exist.
  With the implementation, the same path plus `tests/utils/test_xlsx_min.py` passed 25
  tests. The final run on those same paths with `--import-mode=importlib -q` also passed 25.
  The wrappers retained the memory cap and waited for the shared lock.
- `code/run.py --workbook <held workbook> --eval-start 1994-02-04 --eval-end 2026-10-28`
  rebuilt the table. A second output compared byte-for-byte equal. The output fingerprint
  is `919af39fceed62caa822ad1d410f3dbaed31b71133198fd0a72645420adcfcd3`.
- `scripts/study.py check research/stock-signals/fomc-country-etf-reaction`, `ruff check .`
  and `ruff format --check` on the five Python files passed. The CLI help ran successfully.

This work was self-reviewed. It has no independent review in this checkout. No database read or
write, order, paper-state change or strategy score was needed for this task. Coverage at each
home market's opening, exact original quote and bar publication times, actual trades, costs,
taxes and returns remain unverified.

## Shared changes for the orchestrator

- **Task 2 (B2 central-bank event inputs and registered rule) plan.** Mark steps 1–4 and 6 Done.
  Keep Step 5 unticked and record that neither entry met the Step 4 input check. Replace the
  Task 2 handoff for owner approval and one scored run with “Input check complete. Neither
  entry registered or eligible for scoring.”
- **Roadmap.** Add a visible Done row for “Build B2 event inputs and check entry feasibility.”
  Link the brief. The row can say “94 verified clocks and five sampled dates. Neither entry
  supported.”
- **Next steps.** Place the dated B2 completion note in history and keep the remaining gap in
  the appropriate later-work list. A release-time surprise independent of future prices and
  matched coverage through the home market opening are missing for the two respective entries.
  This input check does not clear Gate 2 (Held data known) for historical Alpaca publication times.
- **Changelog.** “Added the B2 event inventory and saved quote and bar coverage. 94 of 280
  workbook clocks matched the Board. Four of five announcement dates covered all three
  country funds and SPY during the statement window. Neither entry was registered or scored.”
- **Test count.** Add four study tests to the collection floor in `tests/tiers.py`. With just
  this lane, the floor moves from 3162 to 3166. Add the other lanes' study counts separately.
