# Parallel Source Fixes and First Registered Tests Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status** Done for the research milestones. Task 1 (B12 financial-conditions inputs and registered rule) is Done. The FRED API archive covers all 808 weekly decisions, and the owner approved the rule and a carry-forward for the four weeks with no new release. B12 did not beat SPY after costs and taxes on 2011-06-13 to 2026-12-04 (12.030% a year versus 12.227%). Task 2 (B2 central-bank event inputs) is Done as an input check. Neither entry rule is registered. Task 3 (insider and SEC filing timestamps) is Done. The loaded tables gave zero exact matches, and the SEC bulk file then matched 99.474% of live Form 4 rows. The separate stock input check ended on 2026-12-14 with 0 of 146 entries verified, below the minimum of 120. The insider rule remains unscored. Task 4 (small fixes) is Done.

**Goal:** Fix the data sources the [scoreboard](../../../research/audits/data-source-verification/verdicts.csv) marks "usable with a fix" in the order that unblocks a strategy test, while each test's rule is written down before any result is scored.

**Architecture:** Four independent lanes, each with its own branch and checkout, its own output folder and its own download folder. A lane that fixes a source ends by writing a registered rule (a plan that pins the dates, the rule and the pass bar before any scoring). No lane scores a strategy. Scoring happens once per registered rule, only after the owner approves the rule in plain words.

**Tech Stack:** Python 3, `pandas`, `ggTrader.data.bars.load_bars` and `connect_readonly` (read-only), stdlib `urllib` through `research/audits/data-source-verification/code/download.py`, `scripts/run_tests.sh`, `scripts/run_capped.sh`.

**Spec:** [Scoreboard](../../../research/audits/data-source-verification/2026-12-11-data-source-verification.md) sections 3, 5 and 6, and the [candidate backlog](../../../research/WEB_RESEARCH_CANDIDATES.md) entries B12, B2, 1 and 6.

## Global Constraints

- Free sources only. No purchase, login, payment card or CAPTCHA. HTTP 401, 403 or 429 is recorded and the lead moves on.
- Zero database writes. Reads go through `ggTrader.data.bars.connect_readonly`. Any load is a separate plan the owner approves, with the backup gate.
- New downloads go in a new dated folder under `/media/thesix/ggTrader-data/` with a SHA-256 and a `MANIFEST.json` row each. Never edit an existing file there.
- The SEC contact line from `~/.config/ggtrader/sec_contact` goes only in the request header to hosts ending `.sec.gov`. It never appears in prompts, code, logs, reports, manifests or commits. Other hosts get `ggTrader-data-audit/1.0`.
- The production paper trader stays stopped. No orders, no paper-state writes.
- Compare against SPY on identical dates, after costs and taxes. Pin both `--eval-start` and `--eval-end`. Use only data the rule could have seen on each date.
- A registered rule is written and committed before the first scored run. A window scored once is used. Report every result, including ones that do not beat SPY.
- No go or no-go labels. Plain words, each technical term defined where it first appears.
- One heavy job at a time through `scripts/run_capped.sh`. Targeted tests only through `scripts/run_tests.sh <paths>`. The orchestrator runs `--full` before merge.
- At most one independent reviewer per task, from a different vendor than the builder. No routine re-review. The orchestrator checks fixes itself and says so in the report.
- Docs move with the work: roadmap row, this plan's status, [next steps](../next_steps.md) and [changelog](../changelog.md) in the same commit that finishes a task. A plan step is ticked exactly when its status word is Done.

## Review Focus

- A source whose publication date is unknown must stay out of a rule that needs it, and the report must say so.
- Today's value of a revised series (the Chicago Fed index) must never stand in for what was known on the date.
- A rule must have a stated trim size, restore rule and trading cost before it is registered; B12's backlog entry gives none.
- A date join that matches a company by ticker alone can match the wrong company when tickers are reused.
- A lane that finds its source cannot support the test says so plainly and stops; it does not widen the question.

## Parallel execution

| Work | Starts when | Feeds |
|---|---|---|
| Task 1 · B12 inputs and registered rule | Now | Owner approval of the rule, then one scored run |
| Task 2 · B2 inputs and registered rule | Now | Owner approval of the rule, then one scored run |
| Task 3 · Insider and SEC filing timestamps | Now | Backlog entries 1 and 6, and the company-measure uses of entry 7 |
| Task 4 · Small fixes | Now | Scoreboard rows only |

Tasks 1–4 touch different files and share only the heavy-job lock. The orchestrator owns shared files (`run.py` dispatch in the audit study, roadmap, next steps, changelog, test-count floor).

### Task 1: B12 financial-conditions inputs and registered rule

**Files:**
- Create: `research/allocation/financial-conditions-scaler/` (scaffold with `scripts/study.py new allocation financial-conditions-scaler --kind <per the placement table in research/README.md>`), with `code/vintages.py`, `code/tests/test_vintages.py`, the brief, and `_nfci_vintage_table.csv`.

**Interfaces:**
- Produces: `weekly_vintage_table(archive_dir: Path) -> pandas.DataFrame` with columns `release_date`, `observation_week`, `nfci`, one row per archived release and week; `value_known_on(table: pandas.DataFrame, decision_date: pandas.Timestamp) -> float | None` returning the newest value released on or before the decision date and `None` before 2011-05-25.

- [x] **Step 1 (Done): Fetch every archived weekly release.** Download the Chicago Fed's archived NFCI releases from 2011-05-25 onward to a new dated folder, with hashes and a manifest. Record any release that cannot be fetched. The FRED API (owner's free key) returned 807 release dates and 333,178 readings.
- [x] **Step 2 (Done): Write the failing tests.** `test_value_known_on_ignores_later_releases`; `test_value_known_on_returns_none_before_first_release`; `test_revised_week_uses_release_in_force_on_decision_date`; `test_table_has_one_row_per_release_and_week`.
- [x] **Step 3 (Done): Build the vintage table** and run the tests. Built from the full archive; 21 targeted study tests pass.
- [x] **Step 4 (Done): Measure** how many weeks have more than one release and how large the revisions are, as a plain-words table. 817 of 818 weeks were revised; mean 0.154, max 0.537 index units (week ending 2020-03-06).
- [x] **Step 5 (Done): Write the registered rule** in the study brief: one weekly rule built on the vintage table, the trim size, the restore rule, cost assumptions, the SPY comparison, the pinned `--eval-start` and `--eval-end`, and what counts as a result against SPY after costs and taxes. State what is not tested (ANFCI, high-yield spreads). Commit before any scored run.
- [x] **Step 6 (Done): Report** to the owner in plain words: the measured revisions, the rule, and the window it would use up.
- [x] **Step 7 (Done): Owner approval and one scored run.** The owner approved the rule, the four-week carry-forward and an accounting amendment (as-traded prices, every SPY dividend taxed at 20% in both portfolios) on 2026-12-12. The one scored run is in the [result report](../../../research/allocation/financial-conditions-scaler/2026-12-13-financial-conditions-scaler.md).

### Task 2: B2 central-bank event inputs and registered rule

**Files:**
- Create: `research/stock-signals/fomc-country-etf-reaction/` (scaffold per the placement table) with `code/events.py`, `code/tests/test_events.py`, the brief, and `_event_table.csv`.

**Interfaces:**
- Produces: `event_table(workbook: Path, calendar: Path) -> pandas.DataFrame` with columns `event_date`, `statement_time_et`, `surprise`, `etf_symbol`, `quote_window_start`, `quote_window_end`, `coverage_ok`.

- [x] **Step 1 (Done): Write the failing tests.** `test_event_dates_match_statement_clock`; `test_surprise_joined_by_event_date_only`; `test_missing_quote_window_marks_coverage_not_ok`; `test_statement_time_is_eastern_with_dst`.
- [x] **Step 2 (Done): Build the event table** from the San Francisco Fed workbook (`sffed-usmpd`) and the five checked statement clocks, then widen to the full workbook range only where each statement time is verified against the Board's release.
- [x] **Step 3 (Done): Measure same-window ETF quote coverage** for the country ETFs the rule would use, using a small free Alpaca sample, and record when each sampled bar became available.
- [x] **Step 4 (Done): Decide plainly** whether the event count supports either entry rule. If it does not, stop and report the count.
- [ ] **Step 5 (Planned): Write the registered rule** for the two entries separately (immediate entry; entry after the first 15–30 minute reaction), with pinned dates, costs and the SPY comparison. Commit before any scored run. Not run: neither entry is testable, so no rule was registered.
- [x] **Step 6 (Done): Report** to the owner in plain words.

### Task 3: Insider and SEC filing timestamps

**Files:**
- Create: `research/audits/filing-timestamps/` (scaffold per the placement table) with `code/join_filings.py`, `code/tests/test_join_filings.py`, and a coverage report.

**Interfaces:**
- Produces: `public_time_for(form4_rows: pandas.DataFrame, submissions: pandas.DataFrame) -> pandas.DataFrame` adding `accepted_at_utc`, `match_method`, `matched: bool`, never matching on ticker alone.

- [x] **Step 1 (Done): Write the failing tests.** `test_match_uses_accession_not_ticker`; `test_unmatched_rows_stay_unmatched`; `test_acceptance_time_converted_from_eastern_to_utc`; `test_events_with_known_bad_dates_excluded`.
- [x] **Step 2 (Done): Join** the loaded `form4-transactions` and `insider-trades` rows to `sec-company-submissions` acceptance times, read-only.
- [x] **Step 3 (Done): Measure** match rate by year, the rows excluded for impossible dates, and the lag between transaction date and public time.
- [x] **Step 4 (Done): Report** whether backlog entries 1 (insider cluster buying) and 6 (Form 144 versus Form 4) can be tested, and what remains unverified. Use no strategy return.
- [x] **Step 5 (Done): Match by SEC bulk files.** Download the SEC bulk submissions or Form 3/4/5 files, join by accession number and report the match rate and the gap between trade and public time. Use no strategy return.
- [x] **Step 6 (Done): Check stock prices for the registered insider rule.** On 2026-12-14 the single authorized Yahoo attempt stopped at 17:01:38 UTC when Yahoo returned HTTP 429 (rate limit) during setup for AAP. Both the entry open and exit close were verified for 0 of 146 possible entries, below the required 120. There was no scoring on the registered 2015-01-02 through 2024-12-31 window. [Report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time.md).

### Task 4: Small fixes

- [x] **Step 1 (Done): Fingerprint** the held `meliodaz-crsp-68-24` CSV against the publisher's copy and record the result in the scoreboard row. Identical SHA-256, size and records.
- [x] **Step 2 (Done): Check** the Stooq instrument IDs and earliest observations named in its scoreboard row, and the `arandkei` exits against an independent history. Stooq and Arandkei questions stay open in the addendum.
- [x] **Step 3 (Done): Update** the three scoreboard rows with the measured result, keeping the original verdict text as history. Recorded in an addendum; the original `verdicts.csv` text stays as history.

### Orchestrator steps

- [x] **Step 1 (Done): Owner review.** Show each lane's registered rule in plain words with a recommendation. Score a rule only after the owner approves it. The owner approved merging the lanes on 2026-12-12; B12 and B2 have no rule to score yet.
- [ ] **Step 2 (Running): Integrate** each lane, run `scripts/run_tests.sh --full` once, and merge by SHA with the owner's OK. Merged locally; full suite and CI pending.
- [x] **Step 3 (Done): Docs.** Update the roadmap, next steps, changelog and history for each finished task.
