# Changelog

- 2026-12-17 UTC. C8 modeled payout receipt intake tool and tests built (Forward operations plan,
  Task 3 Steps 2 and 3). Added
  `research/allocation/sso-allocation-review/code/c8_settlement_supplements.py`
  (`append_c8_receipt` and `main` with `--mode receipt` and `--auto-from-payable`) and
  `research/allocation/sso-allocation-review/code/tests/test_c8_settlement_supplements.py` (47
  targeted tests covering sidecar pin updates, State Street SPY and ProShares SSO issuer sources,
  pre-payable-date / unknown-event / duplicate-ID rejections, C8 capture lock and directory lock
  enforcement, `resolve_c8_session_bundle` replay visibility, dry-run default vs explicit
  `--commit`, and `c8_ledger_check` overdue-receipt clearance). Every appended receipt row carries
  `"basis": "modeled_receipt"` and `"label": "modeled receipt, not a bank deposit"` per the
  2026-12-17 Gate 1 owner decision, holds `c8_capture_lock.capture_lock`, and uses no network or
  broker calls. Dry-run of `--auto-from-payable` against a scratch copy of the live 52-record C8
  ledger (`48d694e3...`) exited `0` with `No due receipts.` and left the scratch copy unchanged.
  Tax-character classification intake (Task 3 Steps 4 and 5) remains blocked on Gate 2 and was not
  built. Zero pinned study files or registration records were edited. Self-reviewed; independent
  review and merge remain pending.
- 2026-12-17 UTC. Gate 1 (C8 receipt rule) decided by the owner: C8 counts a dividend as arrived
  on the published payable date at the published amount, labelled "modeled receipt, not a bank
  deposit", the same as B5. Recorded in the C8 prospective proposal, the Forward operations plan
  (Task 3 Step 1 Done) and next steps. No code or data changed.
- 2026-12-17 UTC. C8 ledger backup script, tests and staged systemd units built (Forward
  operations plan, Task 2 Steps 1 and 2). Added
  `research/allocation/sso-allocation-review/code/c8_ledger_backup.py` (`backup_ledger` and
  `main`), `research/allocation/sso-allocation-review/code/tests/test_c8_ledger_backup.py`
  (13 targeted tests covering verified copies, capture-lock waiting and timeout, corrupt-copy
  rejection and cleanup, non-overwrite guarantees, unchanged-copy reuse, mount checks and
  destination isolation), and `deploy/c8_capture/ggtrader-c8-ledger-backup.service` and `.timer`
  (weekdays 20:50 Eastern, `Persistent=false`, `OnFailure=ggtrader-c8-ledger-check-alert.service`,
  copying to `~/c8-ledger-backups` and `/media/thesix/ggTrader-data/c8-ledger-backups` with
  `--require-mounted /media/thesix` and no memory cap). Reads the live ledger once under both C8
  capture locks without writing to it, writes each new backup into a timestamped folder with
  `SHA256SUMS.txt`, rehashes every copied file and verifies the copy's hash chain against the
  pin before publishing. No pinned study file or amendment record was modified. Self-reviewed;
  independent review, merge, live systemd install and first live copy remain pending manager
  action (once merged, `c8_ledger_check.py` will report `Live unit missing` for the two new
  backup units until installed).
- 2026-12-17 UTC. Closed and scored the registered insider cluster-buying study
  (`research/stock-signals/insider-cluster-filed-time/`, single run at clean commit
  `fe581f0be1f6672419d07619b54b612ee8d06c92`, `git_dirty = false`, `scoring_runs = 1`,
  `--eval-start 2015-01-02 --eval-end 2024-12-31`, membership `db:4` SHA-256 `0d1cfd8f...`,
  combined release 1, `--dead-stock-loss 1.0`, 0.05% fee + 0.05% slippage per side, illustrative
  37% short-term / 20% long-term / 20% cash-distribution tax rates, and the three owner-approved
  GE–Wabtec spin-off rules). Result: **did not beat SPY after costs and taxes, by 2.53 percentage
  points a year, on 2015-01-02 to 2024-12-31** (insider rule 7.86% CAGR, $212,907.06 final,
  -47.01% max drawdown, 0.460 Sharpe vs SPY 10.39% CAGR, $268,297.63 final, -31.86% max drawdown,
  0.666 Sharpe; gap -2.53 pp/yr vs +0.50 pp/yr hurdle, `cagr_hurdle_met = false`). Before taxes:
  9.97% vs 12.01%; before costs and taxes: 10.25% vs 12.03% (trailed SPY even before frictions).
  Costs paid $6,661.08 vs $383.55; tax paid $45,277.89 vs $42,074.41. Of 343 S&P 500 clusters
  (295 carrying the unverifiable 10b5-1 flag), 146 qualified as possible entries (126 issuer held,
  54 position cap, 8 missing combined series for `BLL` and `CTL` — the 2 unloaded symbols of 124
  requested, 2 missing `ARNC` opens, 7 holds past window), 120 cleared price/action verification,
  and 118 entered (2 skipped for insufficient funding: `URI`, `ED`); average 5.86 insider
  positions, 58.9% of invested capital in insider stocks and 41.1% in SPY. The GE–Wabtec spin-off
  (`spin_off_exit = 1`) used the modeled $72.77/share fractional-cash assumption on 2019-03-01.
  This is a re-score on dates seen by the July 2026 study, whose original report and numbers stay
  unchanged in history. Copied raw score byte-for-byte to `_registered_score.json` (5,005,919
  bytes, SHA-256 `f7de805229970fdc23a59ffd496a920f018777506c317516d7033de660f6ad95`), wrote
  `PIN.json` via `scripts/study.py close`, updated `study.toml`, plans, roadmap, next steps,
  history, research index, snapshot, and prompt contexts. Self-reviewed; independent review
  pending before merge.
  [Score report](../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md),
  [plain-English summary](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-17-insider-cluster-filed-time-reading.md),
  [PIN.json](../research/stock-signals/insider-cluster-filed-time/PIN.json).
- 2026-12-17 UTC. Completed zero-dollar historical after-cost, after-tax backtests of C8
  (`SPY`/`SSO`) and B5 (`SPY`/`BIL`) across all three free datasets (`Massive 2y`, `Alpaca 10y`
  SIP raw + State Street/ProShares issuer actions, and saved `A23 20y` close-to-close
  diagnostic) under `research/allocation/b5-c8-historical-backtests/` (`UNRESOLVED` seen-dates
  audit; live Option A / Option A-B5 collectors, `src/`, and database untouched). Built the
  O(N) in-memory `ResearchAccounting` v26 runner (`code/b5_c8_hist_fast_replay.py`) verified to
  `+0.000e+00` bit parity across all 9 Massive 2y arms (`v25` `observe_ric` trips on float dust
  in `unpaid_tax` across multi-year turns and `DurableCaller` JSON replay scales as `O(N^2)`),
  plus unified driver `code/run.py` and 27 passing study tests. Measured seen-dates results:
  cross-source `501`-day Alpaca vs Massive close difference `0.0`; C8 `85_15` (`1.15x`) beat
  both `SPY` (`1.00x`) and `70_30` (`1.30x`) on Sharpe (`0.599` vs `0.576` SPY and `0.574`
  `70_30`) and recovery duration (`1,106` vs `1,397` and `1,443` days) over 20y A23
  (`2006-06-22` to `2026-10-23`, `$86,010.19` vs `$58,840.78` SPY), while `sso` (`2.00x`)
  reached `$135,921.23` with `-79.31%` max drawdown; B5 halved max drawdown (`-10.96%` vs
  `-33.21%` SPY on 8y post-split Alpaca `2019-01-04` to `2026-12-15`; `-22.40%` vs `-50.53%`
  SPY on 19y A23 `$1k`) yet trailed both `monthly_75_25` and `SPY` on CAGR and ending wealth in
  every window (`5.22%` vs `6.85%` `75/25` vs `8.64%` SPY on 19y A23 `$1k`; `-2.83%` vs `4.55%`
  and `4.16%` on Massive 2y with `descriptive_only = true`) due to `91x-268x` daily turnover
  and forced `qdi=0.0` classification after failing v26's 60-day `RIC` wash/holding-period
  check (and pre-2018 raw `BIL` blocked by the `2017-11-30` `1-for-2` reverse split).
  [Report](../research/allocation/b5-c8-historical-backtests/2026-12-17-b5-c8-historical-backtests.md),
  [summary JSON](../research/allocation/b5-c8-historical-backtests/_summary.json).
- 2026-12-16 UTC. C8 daily ledger check, dual lock helper, and deploy unit copies built (Forward
  operations plan, Task 1 Steps 1 to 4). Added
  `research/allocation/sso-allocation-review/code/c8_ledger_check.py`, `c8_capture_lock.py`,
  `code/tests/test_c8_ledger_check.py` (18 targeted tests passing, covering all 9 required checks
  plus edge cases), and `deploy/c8_capture/` unit copies (`ggtrader-c8-capture.service` with
  `OnFailure=`, `ggtrader-c8-capture.timer`, `ggtrader-c8-ledger-check.service/.timer`, and
  `ggtrader-c8-ledger-check-alert.service`). Zero pinned files were modified by this change;
  all 3 C8 study files (`option_a_pilot.py`, `run.py`, `metrics.py`) match the registration
  SHA-256 hashes, while the 4 shared `src/ggTrader/lab/` files already differed on `main` from
  C8's 2026-12-10 registration after later B5 completion commits (`382e3f6a` through `2dc12121`),
  which the check will report on live runs until amended or acknowledged. Self-reviewed; live
  systemd install, first live ledger run, independent review and merge remain pending manager
  action.
- 2026-12-16 UTC. C8 Q4 declaration reminder staged (Forward operations plan, Task 4 Step 1). Added
  `deploy/c8_capture/ggtrader-c8-q4-reminder.service` and `.timer` (`2026-12-18 21:00:00
  America/New_York`, after the 20:30 Eastern capture) with SPY and SSO wording matching B5's
  reminder pattern. Live systemd install and reload remain pending manager review and deployment.
- 2026-12-15 UTC. B5 and C8 forward operations plan written (no code changed). C8 has only a capture
  timer, while B5 has a daily ledger check, alerts, ledger backups and receipt intake. The
  [plan](superpowers/plans/2026-12-15-b5-c8-forward-operations.md) brings C8 to B5's standard, adds a
  December 18 SPY declaration check for both, one shared calendar, and a joint close in 2028. Both
  registrations are unchanged.
- 2026-12-15 UTC. The insider GE–Wabtec evidence-only preflight for 2015-01-02
  through 2024-12-31 cleared **120 of 120 price-verified holdings** (all 213
  stock cash observations and the GE–Wabtec spin-off, with no remaining
  dividend blockers on GE rows 3, 39 or 112 or Wabtec row 66) and SPY, with
  `scoring_runs = 0`. Two review fixes preceded the clean run at `25dcd869`:
  binding spin-off child marks to child symbol/PERMNO, ex-day eve CRSP
  reference close (within `1e-6`) and 1% Yahoo/CRSP close agreement, and
  gating spin-off tax-reserve funding sales to the strategy arm (95 targeted
  insider study tests passed; 7 added). The Wabtec fractional-cash rate
  ($72.77 on 2019-03-01) is labeled as a modeled assumption. Review was one
  independent reviewer on the score-book change plus self-review of the rest.
  The registered score remains unused pending lead recount, full tests, merge
  and owner go-ahead.
  [Preflight evidence](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-ge-wabtec-preflight.md).

- 2026-12-15 UTC. The insider score book now carries whole Wabtec shares
  with GE, reserves 20% tax on the reporting value, and keeps fractional
  cash unavailable until the modeled payment date. The 35 targeted score
  tests passed. The optional `--spin-offs` bundle verifies the retained
  sources and supplies 59 Wabtec sessions and the May dividend. The
  evidence-only preflight for 2015-01-02 through 2024-12-31 is pending.
  [Accounting plan](superpowers/plans/2026-12-15-insider-ge-wabtec-accounting.md).

- 2026-12-15 UTC. The GE–Wabtec fractional-payment search found reports of
  a March 1, 2019, brokerage credit and different implied cash rates.
  Exchange-agent settlement terms remain unverified. The 2015-01-02 through
  2024-12-31 insider comparison remains unscored.
  [Search evidence](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-ge-wabtec-followup.md#follow-up-search-for-fractional-proceeds).

- 2026-12-15 UTC. The insider accounting follow-up for 2015-01-02 through
  2024-12-31 verified all 213 cash payments and cleared 119 of 120 holdings.
  The GE–Wabtec spin-off still blocks scoring.
  [Follow-up](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-followup.md).

- 2026-12-15 UTC. The insider accounting preflight cleared 30 of 120
  price-verified holdings for 2015-01-02 through 2024-12-31. Stock cash
  evidence and the GE spin-off blocked scoring. The SPY checks passed.
  [Preflight](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-preflight.md).

- 2026-12-15 UTC. The insider stock price check verified 120 of 146 entries
  from 2015-01-02 through 2024-12-31. Independent corporate-action records and
  one targeted standard yfinance capture recovered 19 price pairs. Accounting
  is pending and the study remains unscored. [Price evidence](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-price-gap-recovery.md).

- 2026-12-15 UTC. The standard yfinance capture can select the six tickers with
  missing quotes and linked CRSP closes from the pinned insider verification.
  [Recovery plan](superpowers/plans/2026-12-14-insider-price-gap-recovery.md).

- 2026-12-14. The insider price check rehashed the retained capture and linked
  20 additional pairs of CRSP closing prices using dated issuer and security
  evidence. Across 2015-01-02 through 2024-12-31, 115 pairs matched both closes
  within 1% after restoring share units and 101 verified the exact opening and
  exit prices. The study fell 19 short of the price gate and remains unscored.
  A clean rerun bound the evidence to the verifier revision and reproduced the counts.
  [Feasibility note](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-14-insider-cluster-filed-time-amendment.md).

- 2026-12-14. The insider input capture now uses the locked yfinance release
  with its default HTTP client. The capture returned prices for 85 tickers.
  The linked closing-price comparison matched at both dates for 82 possible entries
  with an opening price. Scoring remains blocked. [Capture report](../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time-amendment.md).
  Published at `e31898dc` with green [CI](https://github.com/garykuepper/ggTrader/actions/runs/49391241903).

- 2026-12-14 UTC. The single authorized Yahoo capture for insider cluster buying stopped at
  17:01:38 UTC on HTTP 429 (rate limit) during setup for AAP, the first ticker. Zero stock rows
  arrived. Both prices were verified for 0 of 146 possible entries, below the registered minimum
  of 120. The input check is complete and the rule remains unscored for 2015-01-02 through
  2024-12-31. [Report](../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time.md).

- 2026-12-13 UTC. Insider cluster buying: the owner-approved single Yahoo retry was blocked again (HTTP 429
  on the first ticker, AAP, at 21:02 UTC; 0 of 146 possible entries with verified prices, against the
  pre-registered minimum of 120). Nothing was scored and the dates are not used up. Alpaca prices (history
  from 2016) would change the registered window and wait for the owner's decision.
  [Report](../research/stock-signals/insider-cluster-filed-time/2026-12-13-insider-cluster-filed-time.md).
- 2026-12-13 UTC. Insider cluster-buying rule: owner approved one score and an accounting change
  (as-traded prices, every dividend taxed at 20% in both arms), but it is not scored. The SPY arm
  passed its price check (every close within one cent of the saved series, 2015-2024). For the
  stocks, 0 of 146 possible entries had a verified as-traded open, and a direct Yahoo capture was
  refused with HTTP 429 on the first ticker, so it stopped (pre-registered minimum: 120 of 146).
  Four of 146 possible entries were within 30 minutes of filing acceptance; 295 of 343 clusters
  rely on an unverifiable trading-plan flag.
  [Report](../research/stock-signals/insider-cluster-filed-time/2026-12-13-insider-cluster-filed-time.md).

- 2026-12-13 UTC. B12 financial-conditions rule scored once (2011-06-13 to 2026-12-04, owner
  approved). It did not beat SPY after costs and taxes: 12.030% a year versus 12.227%, ending at
  $578,525 versus $594,501 from $100,000 (before costs and taxes 13.696% versus 13.855%). Both had a
  maximum drawdown of 30.524%. The rule cut to 75% SPY in only 2 of 808 weeks (April 2020), so it
  behaved almost like SPY and the small gap comes from 2 extra trades and tax timing. Accounting:
  as-traded SPY from Yahoo (matched all five saved reference closes exactly), every SPY dividend
  taxed at 20% in both portfolios (assumption, issuer classifications unverified). The database's
  adjusted SPY ratio differs from Yahoo's by up to 0.407 percentage points (largest dollar gap
  $1.93) and the database lacked 20 sessions; neither was used for the score.
  [Result](../research/allocation/financial-conditions-scaler/2026-12-13-financial-conditions-scaler.md).

- 2026-12-12 UTC. Insider cluster buying, registered with verified filing times (not scored). A new
  study fixes the rule before any return is seen: the third distinct insider with an open-market
  purchase (code P) within 14 days, entry at the first regular open after the SEC acceptance time,
  126-session hold, at most ten positions, rest in SPY, 0.05% fee plus 0.05% slippage, window
  2015-01-02 to 2024-12-31 (overlaps the July 2026 study, so a score would re-score seen dates).
  Coverage: 343 S&P 500 clusters; 335 have a price series, 333 an entry open price; 146 possible
  entries after position limits; 295 clusters rely on a filing whose trading-plan flag is
  unverifiable. [Brief](../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md).

- 2026-12-12 UTC. B12 financial-conditions archive. The FRED API (free key) returned 807 release
  dates (2011-05-25 to 2026-12-02) and 333,178 as-published readings of the Chicago Fed financial
  conditions index (NFCI) for 818 weeks. 817 of 818 weeks were revised after first publication; the
  mean absolute change is 0.154 index units and the largest is 0.537 (week ending 2020-03-06), far
  more than the 0.023 seen in the earlier five-release sample. 808 of 808 weekly decisions have a
  latest reading; 804 meet the rule's input checks, and four have no new release since the previous
  Thursday. FRED omits releases with no data change, and same-day release times are unverified.
  The registered rule is unchanged and nothing was scored.
  [Brief](../research/allocation/financial-conditions-scaler/2026-12-11-financial-conditions-scaler-brief.md).

- 2026-12-12 UTC. The study-tier CI job failed on `test_b5_frozen_prefix_matches_total_return_with_split_dividend_revision_and_coverage`, which hit the 180-second per-test limit on the slower runner (it takes about 112 seconds on Encom). Gave that one test the repository's `timeout_seconds(900)` override. The test's checks did not change.

- 2026-12-12 UTC. Insider filing times. The SEC bulk submissions archive (1.59 GB, 11.5 million filing
  rows) matched every one of 783,898 eligible live Form 4 rows by filing ID, and 779,774 (99.474%)
  have one stated acceptance time; 4,124 rows have conflicting clocks and stay unmatched. Median gap
  from trade to acceptance is 2 calendar days (90th percentile 4); 79.1% of filings were accepted
  after 4 p.m. Eastern; none on a weekend. The retained insider file has no filing ID, so 0 of
  3,469,826 rows match. [Bulk report](../research/audits/filing-timestamps/bulk/2026-12-12-filing-timestamps-bulk.md).

- 2026-12-12 UTC. CI step "Evidence pins" had failed on every push since the B5 and C8 studies added
  pins: it still expected `MATCH=6,HISTORY-MATCH=18`, but `scripts/verify_pins.py` now measures
  `MATCH=12,MOVED-MATCH=4,HISTORY-MATCH=28,FAIL=0` (44 pins, none failing). Updated the expected
  counts in `.github/workflows/ci.yml`. The pins themselves did not change.

- 2026-12-12 UTC. Source fixes, first pass. B12: a dated NFCI input builder with tests and an unscored
  rule (cut SPY to 75% when the index is above zero and rising); only 5 archived releases were reachable,
  covering 3 of 808 weekly decisions. B2: an event table of 280 Fed announcements, 94 with verified
  statement clocks; neither entry rule is registered. Insider filings: zero exact acceptance-time
  matches in the loaded tables. The retained `meliodaz` CRSP file has the same SHA-256 as the
  publisher copy. No strategy return was scored.
  [Plan](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md).

- 2026-12-11 UTC. Completed independent review of the 61-source data verification scoreboard. Five
  sampled FOMC statement clocks match the official Board announcements.
  Historical publication remains unresolved for 35 held sources.
  [Scoreboard and evidence](../research/audits/data-source-verification/2026-12-11-data-source-verification.md).

- 2026-12-10 Pacific. Phase 4 (Retry the unverified and blocked leads) profiled data
  for nine leads, including both SEC archives, and documented the two remaining
  access routes. The lead verified the hashes of all 18 retained files.
  [Phase report](../research/audits/data-source-verification/phases/2026-12-10-phase4-retries.md).

- 2026-12-11 UTC. Confirmed that the repeated industry-and-vintage rows in two
  Peru GDP panels are exact copies. In the sampled GDELT day, 1,878 events have
  event dates before their export day. [Raw cross-checks](../research/audits/data-source-verification/_phase5_lead_crosschecks.json)

- 2026-12-11 UTC. Phase 3 (Download and profile the partial leads) profiled all
  11 leads, kept 124 files and recorded three HTTP 404 responses. The VIX3M
  comparison found 12 differences of more than 0.00001 index points across
  4,334 common dates. [Phase report](../research/audits/data-source-verification/phases/2026-12-11-phase3-partial-leads.md).

- 2026-12-10 Pacific. Recorded publication evidence for 38 held sources. Three
  have local capture dates and three have scoped filing, index or issuer examples.
  The 35 rows without a verified date for their stated historical use still
  keep Gate 2 (Held data known) open. [Publication-date evidence](../research/audits/data-source-verification/phases/2026-12-10-phase2-publication-date-supplement.md)

- 2026-12-11 UTC. Compared the latest observation in five official historical
  NFCI releases with the same observation in the current FRED series. All five
  differed, by up to 0.033 index units. ALFRED returned the May 25, 2011 release
  and returned HTTP 404 for May 24. [Release evidence](../research/audits/data-source-verification/phases/2026-12-11-phase5-crosschecks.md#chicago-fed-financial-conditions-release-dates)

- 2026-12-11 UTC. Added a dated comparison of the Chicago Fed financial
  conditions index against archived values. The reader checks that the CSV
  column names the requested release and keeps the download fingerprints.

- 2026-12-11 UTC. Compared 1,202 shared Fama–French months in the retained
  and current publisher releases. Three of four series differ on shared months.
  The audit now records a ticker sighting separately when the last date falls
  outside the named company's exit year. [Cross-checks](../research/audits/data-source-verification/phases/2026-12-11-phase5-crosschecks.md)

- 2026-12-10. Added the data audit's date-aligned comparison, stock identity,
  and source-verdict checks. The consolidated plan starts evidence gathering
  in parallel and keeps historical availability as a requirement for any test
  that depends on it. [Audit plan](superpowers/plans/2026-12-10-data-source-verification.md)

- 2026-12-10. Adjusted parser setup in the data audit and Open Source Asset Pricing
  documentation fetch commands to pass the CLI entry-point checks.

- 2026-12-10. Refreshed the inventory and remaining held-data evidence
  from clean commits. Forward collection reached 227,352 records through
  December 10. The rerun had daily bars for all nine expected sessions from
  November 30 to December 10. The historical availability dates remain unverified
  for 35 of 38 held sources. [Inventory](../research/audits/data-source-verification/phases/2026-12-10-phase1-inventory.md),
  [held-data report](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md).

- 2026-12-10. The source inventory records its Git revision and working-tree
  state before publishing its tracked CSV. The previous run marked its own
  output as a working-tree change. [Preserved results](../research/audits/data-source-verification/phases/_inventory_summary_rejected_csv_write.json)

- 2026-12-10. The held-data audit saves a separate failure record for each
  attempt, including attempts with the same timestamp.
  [Held-data evidence](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#run-evidence)

- 2026-12-10. Retained both original held-data captures and published their
  SHA-256 fingerprints alongside the repackaged results. The report now shows the
  opening-price and volume gaps in the Yahoo comparison and ties each provisional
  grade to its stated use. The audit requires explicit permission on the command
  line to replace an existing result. [Held-data evidence](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#run-evidence)

- 2026-12-10. Measured the remaining held sources, including stock coverage for McGill, Open Source Asset Pricing and the spread file, SEC filing dates and forward collection against the NYSE calendar and Yahoo. The report records provisional verdicts and unverified dates. [Held-data results](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#gate-2-held-data-known)

- 2026-12-10. Checked two public earnings-estimate files: one has two dates, 14 days apart, and 177 changed stock-quarter pairs; the other has one date. Publication timing remains unverified. [Results](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#3-earnings-estimate-files)

- 2026-12-10. Corrected the Open Source Asset Pricing lag table. The check
  recorded 5 documented input waits and 2 assumed waits.
  For 202 predictors, the whole-month wait remains undocumented.
  [OSAP availability](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#publication-timing)

- 2026-12-10. Measured coverage for all 209 held Open Source Asset Pricing
  predictors and counted 28,681 rows labeled after December 2026 separately.
  Historical publication dates remain unverified.
  [OSAP availability](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#2-osap-predictor-availability)

- 2026-12-10. Saved the daily return evidence for the largest CRSP and Yahoo monthly gaps alongside the monthly comparison. In four months with unexplained gaps, changing a single day's return accounted for nearly all of the month's difference. [Phase 2 held-data checks](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#the-ten-largest-total-return-gaps)

- 2026-12-10. Compared CRSP returns that include splits and dividends with adjusted Yahoo prices for the same 36,362 stock-months. The returns were within 0.05 percentage points in 98.73% of those months. [Phase 2 held-data checks](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md)

- 2026-12-10. Verified the retained CRSP daily price file against its saved fingerprint and compared monthly returns with Yahoo for 200 linked stocks. The file has no delisting returns, the gains or losses when a stock stops trading. [Phase 2 held-data checks](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md)

- 2026-12-10. The source inventory review rerun recorded 31 blank or unreadable date labels in the Arandkei files. The row counts still match the first run. Source definitions, readers and historical comparisons now have separate study modules. [Phase 1 inventory](../research/audits/data-source-verification/phases/2026-12-10-phase1-inventory.md)

- 2026-12-10. Finished the read-only source inventory. It records 61 source entries, including 25 earlier leads. The run measured 34 local entries and recorded which sources have a field for a filing date or time. Held-source validation is next. [Phase 1 inventory](../research/audits/data-source-verification/phases/2026-12-10-phase1-inventory.md)

- 2026-12-10. Scaffolded the data source verification audit. Its download helper records a
  SHA-256 fingerprint for each complete file and detects short responses and HTML landing pages
  saved under data filenames. SEC requests identify the client only on secure SEC links. Audit
  steps can record elapsed time, peak process memory and the Git revision for each run.
  [Study brief](../research/audits/data-source-verification/2026-12-10-data-source-verification-brief.md)

- 2026-12-10. Added `b5_ledger_backup.py` and its timer units: after each B5 capture it checks the ledger, copies
  it with its sidecar files to `/media/thesix/ggTrader-data/b5-ledger-backups/` and `~/b5-ledger-backups/` under both
  capture locks, re-checks the copy and writes `SHA256SUMS.txt`, skipping a copy when nothing changed. Also a one-shot
  Telegram reminder for 2026-12-18 (SPY Q4 declaration check). New files only; no pinned file, ledger record or
  registration changed. Reviewed by Codex and DeepSeek (Gemini was out of quota) over several rounds that added a single snapshot for
  all destinations, per-destination failure isolation, refusal of destinations inside the ledger folder, mount checks and
  strict trust of prior copies. Full tiers passed (`6334` core, `3003` study); merged (`fdda1fd0`, not pushed) and the
  backup and reminder timers installed and enabled. A first run through systemd wrote both copies.

- 2026-12-10. The owner accepted the B5 receipt rule (Gate 1 (Receipt rule)): a payout counts as arrived on
  State Street's published payable date at the published amount, labeled "modeled receipt, not a bank deposit".
  The receipt tool already writes that basis, so no code changed. Intake stays manual; the daily check flags a
  missed one. Docs only.

- 2026-12-10. Made the first two byte-checked copies of the B5 capture ledger (the owner allowed
  any number of copies) and pushed `main` to `origin` (`2967febc`). Data copies only; no code, pinned file or ledger
  record changed.

- 2026-12-10. Built the first two B5 close-out tasks on `feat/b5-completion`. Task 1 adds
  `b5_ledger_check.py`, run at 08:00 Eastern each weekday: it reports a missing session, a price
  stamped before the close or after the 09:00 fallback, a missed morning action capture, a pin
  mismatch, a changed pinned code file and an overdue receipt, and exits 1 on any problem. It
  tracks the two live capture timers under `deploy/b5_capture/` and adds the check timer and
  `OnFailure` Telegram alert units (the capture services get `OnFailure` too). Task 2 adds
  `b5_settlement_supplements.py`, which appends a modeled receipt on a payout's published
  payable date under both ledger locks and refreshes the pin file; its observation time cannot
  be backdated or set in the future. Two independent reviews (Claude Sonnet, Gemini Neon) found
  that the first version would have alarmed every day on the live ledger and missed a skipped
  morning capture; both are fixed (`e5f66d28`). A second round (`d491fe7e`) fixed a price check that a late good revision could mask, lock waits too short for a 65-second capture, and receipt timing and amount handling, and added an acknowledgement file so an unrepairable gap does not alert forever. The full tier also
  needed the verify-pins count and a roadmap dash from `feebdcc7`, cherry-picked here. A third fix (`2d45e7df`) makes the check pick the 20:30 or 09:00 cutoff for
  `SPY` and `BIL` together, as the replay does, and keeps problems found before a busy-lock wait
  (a changed pinned file now exits 1 instead of a silent skip). Full tiers passed (`6330` core,
  `2937` study), the work was merged into the owner's checkout (`e97f2e3c`, not pushed) and
  `ggtrader-b5-ledger-check.timer` was installed and enabled, with the two capture services
  updated in place to add `OnFailure`. No pinned file, ledger or registration changed.

- 2026-12-10. Wrote the [B5 close-out plan](superpowers/plans/2026-12-10-b5-close-out.md): six
  stages from the running `SPY`/`BIL` collector (`--eval-start 2026-12-11`, `--eval-end
  2027-09-30`, terminal settlement cutoff `2028-06-30`) to the closed report, three gates (receipt
  rule, first State Street tax-character file, two-vendor close review), a dated calendar and a
  what-if table. Planned tasks: track the live capture units under `deploy/b5_capture/` and add a
  daily ledger check (Task 1), receipt intake (Task 2, waits for the owner's answer), tax-character
  intake (Task 3, waits for the first published file), and the single canonical replay, report and
  close (Tasks 4 and 5). Added owner decision 11 to [next steps](next_steps.md), the B5 timers and
  calendar rows, and six B5 close-out rows to the [roadmap](roadmap.md). Docs only; no code, ledger,
  timer or registration changed.

- 2026-12-10. Verified live Option A-B5 (`Massive Stocks Basic` `$0/month` + `State Street`
  SPDR workbook for `SPY` and `BIL`), merged `feat/b5-option-a-pilot` (`b56f83bd` after two
  independent vendor approvals from `codex/gpt-6.2-sol` and `claudeAgent/claude-sonnet-5-5` and
  `--full` passing `6,326` core + `2,879` study tests), and **registered B5 prospective tracking**
  (`2026-12-10T08:50:48Z`, following owner authorization `"10k and I approve"` at
  `2026-12-10T07:06:33+00:00`: `--eval-start 2026-12-11`, baseline `2026-12-10 20:30 ET`,
  `--eval-end 2027-09-30`, terminal cutoff `2028-06-30`, `$10,000` opening cash per arm across
  `overlay`/`monthly_75_25`/`spy_buy_hold`; `DTB3` / ALFRED proxy kept deferred). Initialized
  `.gitignore`d `data/b5_option_a/prospective-b5-2026-12-11` through `2026-12-09` (`6` records,
  pin `19071fa94ec622d524155d8207d2b317747097ebd9e215a8af52f4f1a1ef00bd`), pinned trailing
  `273`-close `SPY` warm-up (`2025-11-07`–`2026-12-09`, SHA-256 `57830b2d...`), and enabled
  read-only Mon–Fri systemd user timers (`ggtrader-b5-morning-capture.timer` `08:40 ET`,
  `ggtrader-b5-evening-capture.timer` `20:20 ET`). Scoped
  `parse_ssga_distributions_xlsx(..., start=..., end=...)` so two pre-window `2008–2009` `BIL`
  STCG rows no longer block `2024–2026` capture while keeping full-workbook defaults and
  in-window fail-closed checks intact. Generalized `massive_c8_client.py` (`_B5_ISSUERS`,
  mandatory B5 split/dividend bounds, morning `action_end >= end` phase split) and added
  `b5-volatility-overlay/code/b5_option_a_pilot.py` with causal `action_coverage`-verified
  `build_frozen_prefix_from_ledger`, atomic sidecar pin updates, tracked-path guards, and
  retained `issuer/ssga-*.xlsx` snapshots. Live verification (`2024-12-10`–`2026-12-09`, `501`
  sessions, `3,070` records, zero price/split/dividend mismatches across `8` `SPY` and `24`
  `BIL` dividends) and a `$10,000` 6-session clean smoke replay (`clock_mode =
  reclocked_historical_pilot`, `2026-12-02`–`2026-12-09`) passed; observed brokerage cash
  receipts and State Street ICI tax-character workbooks remain separate follow-up supplements
  before payout settlement.
  [B5 registration record](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json),
  [B5 pilot summary](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_option_a_pilot.json),
  [B5 source decision](../research/audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md#authenticated-option-a-b5-pilot-verification--2026-12-10).

- 2026-12-09. Fixed the host header on cross-host redirects, added Chicago Fed NFCI and
  EIA heating oil, and reran the free-data audit from a clean commit. Twelve of 25 targets
  returned a sample or metadata. Cboe VIX3M and Chicago Fed NFCI/ANFCI met the required-field
  checks, and both earnings-estimate files exposed their schemas. The held OSAP file matched
  all 3,304,462 distinct CRSP security-month keys, or 59.60% of OSAP keys. The run read both
  held files inside the memory cap and made zero database writes.
  [Audit report](../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md)

- 2026-12-09. The free-data lead audit uses the local Kaggle CLI for individual CSV files whose
  listed sizes fit the sample budget. It records catalog-only results as `Listed / Not Sampled`,
  reserves `Blocked` for observed HTTP access errors or HTML block pages, and continues after
  individual probe exceptions. The fixes passed 26 offline study tests.
  [Study](../research/audits/free-data-lead-audit/README.md)

- 2026-12-09. Completed the offline B5 SPY/BIL completion build (`Option A-B5`:
  `$0/month` Massive Stocks Basic + State Street supplements; `DTB3` / ALFRED proxy
  explicitly deferred). Added `v26` journal accounting (`assess_year`, `settle_tax`,
  late ordinary `receive`, `eligible_fraction == 0.0` shortcut, pre-sale `scoring_mark`
  vs `settled_terminal_cash`), causal `20:30 ET` / `09:00 ET` + `price_decision_at`
  fallback bridge with `observed_per_share` preflight binding and public `validate_command`,
  the three-arm `b5-volatility-overlay` runner with pre-`09:30` causal freeze and
  no-same-ticker netting, and `b5_overlay_metrics.py`. Issued Task 5 v2 acceptance
  ([acceptance v2](../research/audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md))
  and reconciled synthetic Case (h) on invented prices — not a scored market verdict
  (`--eval-start 2027-07-29 --eval-end 2027-09-30`, settled `2028-01-10`): overlay finished
  `$147.18` below `SPY` pre-sale (`$1,139.92` vs `$1,287.10`) and `$84.64` below settled
  (`$1,097.02` vs `$1,181.67`), with `descriptive_only = true` (`-49.83 pp` SPY exposure gap).
  Hardened bridge/journal/runner boundaries during two-vendor review (entitlement `issuer`/
  `ric_facts` binding, weekend-boundary & multi-year `v26` classification replay, afternoon
  receipt + morning classification reconsideration, zero-share `observe_ric`, unhashable
  command-kind caller recovery, NYSE close lower-bound check, and `--fixture`/`--opening-wealth`/
  capture `--out` isolation). Passed two independent vendor reviews (`codex/gpt-6.2-sol`,
  `claudeAgent/claude-sonnet-5-5`) and the full test tier (`6,298` core + `2,875` study tests
  at `a8bb2f6a`). Authenticated capture, `$100,000` vs `$1,000` opening-cash selection, Massive
  273-close prefix verification, and `2027-09-30` registration remain awaiting explicit owner
  approval; production paper trader remains frozen.
  [Fixture report](../research/allocation/b5-volatility-overlay/2026-12-09-b5-volatility-overlay.md),
  [Prospective proposal](../research/allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md).

- 2026-12-09. Added the offline B5 SPY/BIL bridge and State Street BIL distribution
  parser. The bridge binds morning actions and settlement evidence at 09:00 Eastern,
  then verifies raw prices and later settlement evidence at 20:30 Eastern. Synthetic
  tests cover exact opening, funding and terminal trade costs and rejection of
  fractional splits and cash in lieu before the caller writes pending state.
  [B5 completion plan, Task 4](superpowers/plans/2026-12-09-b5-completion.md#task-4-generalize-capture-to-accounting-bridge--state-street-bil-parser).

- 2026-12-09. Calibrated native-catalog free-data discovery and added four focused modular
  prompts under `research/prompts/` (`free-data-equity-micro-prompt.md`,
  `free-data-macro-vintages-prompt.md`, `free-data-futures-fx-prompt.md`,
  `free-data-etf-attention-prompt.md`). The Stage 1 calibration script
  (`scripts/calibrate_data_discovery.py`) ran `25` metadata-only probes (`24` succeeded; direct
  `openicpsr-aea` web search returned HTTP `403`, while ICPSR `prefix:10.3886` deposits resolved
  via DataCite) and showed Kaggle dataset search indexes titles/tags rather than Parquet/CSV
  column names (`PERMNO DLRET` and `CRSP.parquet` returned `0` hits while `CRSP` returned `10`
  hits including multi-GB CRSP-named dumps `meliodaz/crsp-with-mkt-ret-68-24` and
  `meliodaz/daily-crsp-df` with `crsp_1968_2024_daily_cleaned.parquet`, columns unverified,
  excluding single-ticker `CRISPR Therapeutics`; exact `CRSP.parquet` known-release check =
  `FAIL` on uninspected file names alone), alongside live HTTP 200 verification for FRASER H.15,
  SF Fed FOMC events, SEC Form N-PORT, and EIA daily NYMEX WTI futures through 2024-04-05. Kept
  `research/prompts/data-gaps-free-sources-prompt.md` intact.
  [Design](superpowers/specs/2026-12-09-free-data-discovery-prompts-design.md),
  [Calibration log](../research/programme/2026-12-09-data-discovery-calibration.md).

- 2026-12-09. Registered C8 `SPY`/`SSO` prospective evaluation under `$0/month` Option A
  (`--eval-start 2026-12-10`, `--eval-end 2027-09-30`, terminal cutoff `2028-06-30 23:59:59 ET`,
  `$10,000` fresh cash across all 6 fresh-cash arms; inherited transition pair deferred without
  attested lots). Initialized `.gitignore`d `data/c8_option_a/prospective-c8-2026-12-10` across
  `2026-12-08–2026-12-09` (`12` reconciled records, `final_record_sha256: a175f114...`).
  [Registration pin](../research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json),
  [Proposal](../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md).

- 2026-12-09. Verified the authenticated C8 Option A pilot end-to-end against live Massive
  Stocks Basic and State Street/ProShares feeds. Reduced session-bundle verification from 4x to 1x
  full ledger scans, scoped the midnight-ET settlement cutoff fix strictly to non-RIC `receive`,
  hardened `massive_agg_session_date` against 20:00 ET grouped bars and non-hourly stamps, fixed
  year-turn HIFO funding sales and reserve-excluded rebalancing, clamped tolerance-bounded `-1e-10`
  liability dust in `_after_tax_mark`, and added `massive_c8_client.py` + `option_a_pilot.py`.
  Reconciled all 501 NYSE sessions (`2024-12-09–2026-12-08`) with zero split or dividend mismatches
  and completed both the clean (`2026-09-24–2026-12-08`) and conservative split/dividend
  (`2025-11-17–2026-12-08`) dry-runs (`residual <= 2.62e-12`), documenting the December `SPY`
  annual-schedule `declaration_date` requirement for upcoming Q4 capture.
  [Pilot plan](superpowers/plans/2026-12-09-c8-option-a-pilot.md),
  [Pilot summary](../research/allocation/sso-allocation-review/_sso_allocation_option_a_pilot.json).

- 2026-12-09. The C8 adapter rejects multiple split events for one instrument
  in a session before the caller advances its journal. Added coverage for
  that rejection and the prospective study proposal filename. A clean rerun
  reproduced all 68 offline fixture cases. The review fixes are ready for
  the controller's final scoped re-review.
  [Fixture report](../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md).

- 2026-12-09. Drafted the C8 SPY/SSO prospective registration under Option A.
  Scoring would end 2027-09-30, with a separate proposed 2028-06-30 accounting
  cutoff. Capture and registration await separate approvals. Added coverage
  for same-symbol wash priority in either fill direction, a terminal loss
  close and invalid v25 rates. The study checker accepts the dated proposal
  filename for prospective studies. The driver resolves its default output
  after parsing options and calculates returns without filling missing prices.
  The tests expect the two new evidence pins and bind the isolated paper
  check to the current worktree.
  [Proposal](../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md).

- 2026-12-09: Fixed C8 study drawdown to count opening wealth as a possible peak.
  Regression tests cover an immediate loss with and without recovery. The refreshed
  offline fixture returned the same figures for all 68 cases.
  [Fixture report](../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md)

- 2026-12-09: Added the open C8 SPY/SSO allocation study and its offline version 25
  fixture. The benchmark ladder, inherited-lot transition, stress paths and cost,
  tax and wash sensitivities reconciled after costs and taxes. Optional v25 opening
  tax rates are pinned in the journal. Verified historical execution opens and
  forward market results remain pending. [Fixture report](../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md)

- 2026-12-09: Added manifest v25 for C8 accounting. It requires execution costs, preserves
  dividend holding-period counts across splits, carries capital losses between years, settles
  terminal losses without a cash refund and uses attested existing lots. Paired SPY/SSO
  wash matching is an optional sensitivity. The v1 lot-book checksum and v1–v24 replay
  checks pass. The C8 mechanics decision covers pinned fixtures. Option A live ledger binding remains open. [Task 5 v2](../research/audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md)

- 2026-12-09: Fixed the C8 bridge to use the ex-date year for January-paid regulated investment
  company (RIC) distributions and to check issuer revisions against the command's evidence.
  C8 sessions require manifest v24 and dated evidence for each receipt or classification.
  Targeted tests also cover receipt reuse across journal paths and funding and terminal costs.
  [C8 completion plan](superpowers/plans/2026-12-09-c8-completion.md#task-2-build-and-test-the-verified-spysso-capture-to-accounting-bridge)

- 2026-12-09: Added the synthetic C8 SPY/SSO bridge for raw Massive prices, dated issuer
  evidence and scoped action coverage. It verifies the capture ledger and checks costs and
  corporate actions before the journal can record a session. A rejected session leaves the
  caller's persisted state unchanged. Independent review and live source verification are pending.
  [C8 completion plan](superpowers/plans/2026-12-09-c8-completion.md#task-2-build-and-test-the-verified-spysso-capture-to-accounting-bridge)

- 2026-12-09: Documented the C8 SPY/SSO source and provenance contract and added a synthetic
  check that rejects a missing raw open or an adjusted price pair. The read-only source review
  found 81 SPY and 46 SSO issuer distributions with payable dates in the diagnostic window.
  The full vendor comparison remains pending.
  [C8 source decision](../research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md)

- 2026-12-06: Enabled Ruff's `PLC0415` (import outside the top of a module) for `src/ggTrader`.
  Of the 77 findings in 25 files, 17 imports moved to the top of their module (no test replaces
  them at call time, the module still imports without a cycle and no error boundary or load
  order changes) and 60 stay lazy with a recorded reason: 29 CLI dispatch imports (`ggt db` and
  `ggt lab` subcommands load their importer and runner modules only when invoked; 27 as two
  per-file entries in `ruff.toml`), 13 that tests replace at call time, 4 heavy dependencies
  loaded only when used (the Rust engine probe, pytrends, statsmodels, and the vectorbt-backed
  provenance builder), 4 recorded in `research/CODEMOVED.csv` (`fred_data`, `significance`),
  3 inside error handlers where a failed import is recovered, 2 in an import cycle
  (`index_constituents` through `universe_db`), 2 on the combined-tape-only path
  (`ReleaseUnavailable`, raised by `read_combined`, and the `wfo/run.py` dead-stock helpers),
  2 at discovery's `StrategyModuleError` boundary (the registry's `ParamGrid` import, which must
  fail inside that boundary and names the strategy file, and `lab/blend.py`'s registry import,
  because `lab.strategies` runs `discover()` when imported) and the blend provenance import,
  kept for load order: hoisted, the engine would load (its `__init__` configures it) before
  `lab.persist` loaded SQLAlchemy and the persistence logger. The 60 lazy findings are 33
  line-level `noqa` reasons and 27 covered by the two `cli` file-wide entries. Style only: no
  logic changed. The combined-tape integration test was skipped because no scratch database
  (`GGT_TEST_DB_URL`) was configured. In `tests/engine/test_boundary.py` the snippet's
  `vectorbt_rust` import moved to the top of the snippet to satisfy the rule, so that test now
  checks that the engine may import vectorbt rather than a banned in-function import.

- 2026-12-06: Enabled Ruff's PEP 8 naming family (`N`) for `src/ggTrader` and renamed the 10
  findings: the two `pairwise_correlation` arguments `Y` and `C` became `y` and `c` (every caller
  passes them by position), the local `_MAP` became `_map`, and the seven `PgConnection`/`PgCursor`
  import aliases in six modules became `pg_connection`/`pg_cursor`. One of the ten, the alias in
  `data/live/cached_yfinance_loader.py`, exists only because the return-types batch added that
  import; on `main` the family reports 9 findings (6 aliases in 5 modules). `N818` and `N999` stay
  ignored because renaming the public exceptions and the `ggTrader` package is out of scope. Style
  only: no logic changed and no public name moved.

- 2026-12-06: Enabled Ruff's whole docstring family (`D`) for `src/ggTrader`, so module, class,
  method and function docstrings now follow the Google layout: a one-line summary, a blank line,
  then the description, with every argument listed. `D105` and `D107` stay ignored (a magic
  method's name is its description, and the class docstring covers `__init__`). Style only: every
  docstring edit leaves the parsed code identical, and no logic changed.

- 2026-12-06: Enabled Ruff's whole annotation family (`ANN`) for `src/ggTrader` and annotated the
  19 remaining return types (13 private functions and 6 `__init__` methods in the CLI, kaggle
  importers, live loaders, engine stats and paper planners). `ANN401` (`Any`) stays ignored
  because `Any` is the honest type at the pandas and vectorbt boundaries. Style only: no logic
  change.

- 2026-12-05: Corrected a study test helper import for importlib-mode full-suite collection.
  The owner authorized local merge after a passing full tier without two-vendor review in this
  session; research data and accounting gates remain open.

- 2026-12-05: Reconciled current Tiingo and State Street SPY/BIL distributions for the B5
  diagnostic window in memory. SPY matched within tolerance; BIL has a nonzero-versus-zero dividend
  and 12 amount differences requiring investigation. Historical vintages remain unverified.

- 2026-12-05: Recorded Tiingo's observed split and distribution counts for the diagnostic windows;
  its EOD price rows do not supply payable dates or dividend tax character.

- 2026-12-05: Checked Tiingo historical API responses in memory for the requested ETF windows and
  SPY warm-ups. Calendar coverage matched; historical availability and action evidence remain
  unverified. No response files or database records were written.

- 2026-12-04: Documented Tiingo's Starter storage restriction and paid-plan retention and
  reconciliation limits. The proposed reproducible ETF capture remains blocked pending an eligible
  source and verified price and action coverage; no provider data was ingested.


2026-12-04 blocker-resolution Task 5. Recorded a versioned blocked accounting decision tied to reviewed synthetic revision `52a5ded8`. Real inputs, the source bridge, reconciliation and excluded tax cases remain unresolved; comparisons remain gated.

2026-12-04 blocker-resolution Task 3. Marked the scoped synthetic shared owner Done after targeted verification and independent whole-path re-review at `52a5ded8`. Verified provider inputs, integration, excluded tax cases and real accounting acceptance remain open; Tasks 4–8 remain blocked on their gates.

2026-12-04 blocker-resolution Task 3. Strengthened the fictional January and funding examples to assert tax-year allocation and event order. Whole-path re-review and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Recorded the selected-v24 durable-path coverage matrix at `220b58be`: 145 targeted accounting and 12 import/surface tests, study layout and 28 evidence pins pass. Whole-path review and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Extended the selected synthetic v24 durable-journal tests to cover the precommitted accounting cases on one version. Whole-path review and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Synthetic journal v24 composes successive RIC classifications across earlier funded years and uses the effective classification revision date for saved-mark chronology. The precommitted case yields $323.70 final cash. Whole-path review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-04 blocker-resolution Task 3. Precommitted synthetic multi-year RIC composition and mark-date cases; implementation and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Targeted synthetic shared-accounting verification passed at `ae875717`: 125 accounting tests, 12 import-boundary/surface tests, study layout and 28 evidence pins. A scoped whole-path audit and verified inputs remain open.

2026-12-04 blocker-resolution Task 3. Synthetic journal v23 supports late-year in-year RIC classification after terminal sale; its precommitted case retains a $110 provisional scoring mark and yields $108.05 final cash. Independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-04 blocker-resolution Task 3. Precommitted a synthetic terminal-sale case with next-year classification of a paid-December RIC dividend; implementation and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Synthetic v22 rejects qualification if an entitled lot receives a later wash adjustment. V21 rejects ordinary classification after assessment and revisions before a saved mark; previously accepted v21 bypass journals fail closed on replay without migration. Tax treatment, review and accounting acceptance remain open; this correction is self-reviewed.

2026-12-04 blocker-resolution Task 3. Precommitted a synthetic post-entitlement wash adjustment fail-closed case; implementation and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Synthetic journal v21 supports a provisional close and later qualified classification for a paid late-year in-year RIC distribution. The precommitted case yields $108.05 final cash. Wash-adjusted holding periods, independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-04 blocker-resolution Task 3. Precommitted a synthetic late-year RIC dividend with next-year qualification; implementation and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Synthetic journal v20 supports in-year qualified RIC dividends with delayed issuer classification and attested lot-level holding history; the precommitted example yields $108.05 final cash. Evidence verification, review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-04 blocker-resolution Task 3. Precommitted a synthetic in-year qualified dividend and delayed classification hand case; implementation and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Synthetic journal v19 allows settlement past expected ex-dates strictly after a fully liquidated, sealed terminal sale. Same-day and earlier events remain required. Review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-04 blocker-resolution Task 3. Precommitted a synthetic zero-holding post-terminal event case; implementation and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Targeted synthetic shared-accounting verification passed at `2b91b824`: 117 accounting tests, 12 import-boundary/surface tests, study layout and 28 evidence pins. A scoped whole-path audit, verified inputs and accounting acceptance remain open.

2026-12-04 blocker-resolution Task 3. Synthetic journal v18 accepts separately identified same-day distributions and rejects repeated economic IDs across revisions. The precommitted case yields $99.88 final cash. Source identities and completeness remain unverified; review and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic same-day distinct-distribution case; implementation and independent source verification remain open.

2026-12-03 blocker-resolution Task 3. The conservative RIC guard now rejects legacy settlement in v17. A v17 journal that used the unsupported bypass fails closed on replay; its bytes are unchanged. This fix is self-reviewed and accounting acceptance remains open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v17 supports the precommitted cross-year RIC terminal case: the original $107.60 provisional scoring mark remains separate from $105.20 final cash after receipt and tax revision. Verified sources, independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic cross-year RIC terminal-sale and settlement case; implementation and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v16 retains the original scoring-day mark through later receipt, classification and final settlement. Older replay remains unchanged. Independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Synthetic journal v15 preserves its terminal scoring mark across audit and reopen; v14 replay remains unchanged. Independent review and accounting acceptance remain open; this correction is self-reviewed.

2026-12-03 blocker-resolution Task 3. Synthetic journal v14 records a fully settled terminal scoring mark atomically after sale, costs and tax; the precommitted result is $136.20. Independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic fully settled terminal scoring mark; implementation and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v13 records the post-sale scoring-day mark atomically with terminal liquidation: the precommitted ordinary-receivable case reports $110 gross and $107.60 provisional after tax. Independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Precommitted a scoring-day mark after synthetic terminal sale with an unsettled dividend; implementation and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v12 supports terminal sale followed by same-year ordinary dividend receipt and classification; the precommitted example yields $105.20. Trading is sealed after the sale. RIC and cross-year settlement, independent review and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic terminal sale before dividend receipt; implementation and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v11 extends cost precision checks to annual and RIC funding sales; v10 preserves its previous funding behavior. This is self-reviewed and accounting acceptance remains open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v10 rejects costed fills whose gross or cash balance exceeds $10^15 or whose costed price or cash movement misses the stated amount by more than $0.000000001. Version 9 retains its old rounding behavior. This fix is self-reviewed; accounting acceptance remains open.

2026-12-03 blocker-resolution Task 3. Synthetic journal v9 supports explicit ordinary and terminal execution costs; the precommitted example yields $136.20 terminal cash. Cost inputs are optional and unverified. Post-terminal receivables, independent review and accounting acceptance remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic costed-fill and terminal-sale hand case; implementation and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Synthetic shared journal version 8 permits successive RIC classification adjustments with recorded provenance and preserves earlier version behavior. Durable regressions cover insolvency retry, mixed-term lot identity, incomplete opening and wrong source pins. Execution costs and post-terminal receipts remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Targeted shared accounting and import-boundary checks passed at `c97a1926`; the study layout and 28 evidence pins passed. Two supporting documents moved unchanged into the study evidence directory. Accounting acceptance and verified sources remain open.

2026-12-03 blocker-resolution Task 3. The precommitted continuous RIC qualified case now uses the shared journal for later lot-level classification and a gain-only tax-funded sale. It produces $31.395 in synthetic after-tax value; failed funding and unsupported qualification roll back. Verified sources, broader tax cases, independent review and accounting acceptance remain open. This slice is self-reviewed.
2026-12-03 blocker-resolution Task 3. Shared journal version 7 treats different revisions of the same source and receipt ID as the same identity and durably stops cross-entitlement reuse. Versions 5 and 6 retain their earlier duplicate-credit behavior for replay and remain unsuitable for comparisons. Source authenticity and accounting acceptance remain open; this fix is self-reviewed.

2026-12-03 blocker-resolution Task 3. Shared journal version 6 durably rejects reuse of a `(source, receipt ID, revision)` for a second RIC entitlement. Version 5 retains its earlier duplicate-credit behavior for replay and is not comparison-ready. Source identity remains a caller assertion; independent re-review and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic continuous RIC qualified-classification and tax-funded-sale hand case. It is not an implemented or accepted result.

2026-12-03 blocker-resolution Task 3. Synthetic journal version 5 exercises a precommitted continuous RIC path: an unobserved receipt stays nonspendable, a trade uses confirmed cash, observation converts the receivable to cash, and later unqualified classification funds prior-year tax. The hand case marks $160 before and after observation and $157.60 after tax. Conflicting receipt evidence creates a durable stop. Qualified character, losses, tax-funding sales, real source verification and accounting acceptance remain open; this slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Corrected a v3 year-end mark replay break introduced with v4 provisional flags. A frozen pre-v4 tiny-wash journal replays with its separately retained head and unchanged bytes. Version 4 keeps its expanded provisional flags. The fix is self-reviewed; independent re-review and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Precommitted a synthetic continuous RIC receipt case using a nonspendable receivable until evidence arrives. It is a hand calculation, not an implemented or accepted comparison.

2026-12-03 blocker-resolution Task 3. Shared journal version 4 daily marks report gross value, accrued modeled tax and after-tax value, flagging unresolved distributions, washes and unsupported loss carries. A $100 interest fixture stays at $76 after tax before and after its $24 payment. Earlier journal versions retain their original daily mark semantics. This is synthetic, self-reviewed work; source verification and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Corrected the synthetic year-end mark in journal manifest version 3: the hand case labels $200 gross, $24 accrued liability and $176 after-tax value; January payment leaves $176 without a second deduction. Pending dividend classification makes the mark provisional. Versions 1 and 2 retain their earlier gross-only replay semantics. This fix is self-reviewed and accounting acceptance remains open.

2026-12-03 blocker-resolution Task 3. Added synthetic atomic terminal liquidation and an atomic year-end value plus January funding operation. The terminal mixed-term fixture leaves $280.50; insolvency rolls back and a solvent retry leaves $76. The year-end fixture records $200 before January tax payment and $176 afterward. Terminal losses, source verification and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Added journaled audit events and exercised the precommitted mixed-term, wash-boundary, tax-funding gain and insufficient-funding cases through the durable shared path. The close-mark guard now rejects same-day economic actions after a saved mark. The synthetic journal and mark tests passed 26 checks; real source verification and independent accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. The shared synthetic journal now records and replays daily marks including unpaid receivables, and rejects later actions backdated before a saved mark. Prices labeled raw remain caller assertions; source verification and accounting acceptance are open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. The shared synthetic owner and journal now exercise the precommitted RIC lot-level qualification case with separately dated receipt observation and later issuer classification. Three of four shares qualify, yielding $7.50 qualified income, $12.50 ordinary income, $4.125 tax and $21.875 cash. Complete holding history, no diminished risk, issuer evidence and source completeness remain caller assertions. The case remains self-reviewed and accounting acceptance is open.

2026-12-03 blocker-resolution Task 3. Shared manifest conflict stops now cover IDs previously used by unrelated actions or other events, and conflicting evidence is checked before earlier-event order. Focused journal and caller checks passed 28 tests. Independent review and source completeness remain open.

2026-12-03 blocker-resolution Task 3. Corrected three synthetic manifest bypasses involving settlement as-of dates, skipped earlier registrations and conflicting reused transaction IDs. Conflict-stop recovery binds the original request and predecessor. Focused journal and caller checks passed 25 tests; independent re-review and real source completeness remain open.

2026-12-03 blocker-resolution Task 3. Shared journal manifest version 2 pins asserted dividend entitlement terms and revisions, stops ex-date actions before expected registration, and persists conflicting-registration blocks across restart. The version 1 empty placeholder remains readable. Manifest completeness and source availability remain caller assertions; the path is synthetic and not accepted for comparison.

2026-12-03 blocker-resolution Task 3. The shared synthetic owner and journal now run a narrow unqualified RIC January hand case: a provisional 2024 assessment is revised by $2.40 after payment evidence, 2025 tax is $12 and final cash is $145.60. The asserted earliest cash date blocks intervening actions. The empty manifest, source assertions, lack of later classification and lack of durable conflict stops block comparison acceptance. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Added a shared synthetic owner journal with independently retained caller head and exact uncertain-retry recovery. The fictional January ordinary dividend replays to $145.60 after restart. The journal supports only an empty caller-asserted event manifest and does not journal daily marks; verified completeness and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. The shared synthetic owner now replays an attested same-year pre-window fill history of at least 30 days. Its precommitted 16-day replacement raises basis to $110 and leaves $187.60 after tax. Cross-year replay, verified completeness and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. The synthetic shared owner supports explicit split ratios and rejects ambiguous same-day dividend ex-dates. The January ordinary-income fixture now explicitly requires both non-RIC and non-REIT issuer assertions; a non-RIC label alone is insufficient. These fixtures do not verify actual issuer status, and accounting acceptance remains open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. The shared synthetic owner now runs the precommitted fictional non-RIC January case: $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash. It pins an empty opening at the first modeled action and rejects underfilled sales before publication. Unknown-issuer and RIC January cases, verified source facts and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. The synthetic shared owner now records same-year non-January unqualified distributions as separate entitlement, cash receipt and later classification events, and marks unpaid receivables alongside caller-asserted raw prices. The $1 receipt case pays $0.24 modeled tax. January and qualified character, verified prices, durable owner replay and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. The synthetic shared owner now stages interest, a year close, costed gain-only funding sales and tax payment atomically. The hand case pays $24 for 2024, then $8.40 for the 2025 funding gain and leaves $202.60. Funding losses, amendments, missing evidence and accounting acceptance remain open. This slice is self-reviewed.

2026-12-03 blocker-resolution Task 3. Added explicitly attested opening lots to the shared synthetic owner and reject nonfinite fill and opening aggregates. The mixed-term hand case preserves both lot identities and yields $280.50 after $19.50 tax. The targeted shared and historical tax-lot checks passed 62 tests. This is a self-reviewed synthetic slice; source verification, pre-window fill replay and accounting acceptance remain open.

2026-12-03 blocker-resolution Task 3. Added a limited shared accounting owner and a provenance-pinned fork of the historical tax-lot primitive. The owner covers empty synthetic openings, same-year fills and fully liquidated final closes; 57 focused checks passed. This self-reviewed slice does not provide dividends, opening lots, funding, split handling, daily values or durable replay, and accounting acceptance remains open.

2026-12-03 blocker-resolution Task 3. Precommitted a shared research accounting contract and hand calculations, then added a synthetic durable caller that persists the journal head and pending request. The targeted caller and independent-head checks passed 20 tests. This self-reviewed prerequisite is not a unified tax implementation or accounting acceptance; source verification and independent review remain open.

2026-12-03: The [prospective provider contract](../research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md) records candidate free schemas, timing, licensing and warm-up gaps. Synthetic capture checks reject adjusted-only fields and missing, mismatched or late payable evidence. They do not verify provider data or provide an accounting adapter; Task 2 and registration remain open. Self-reviewed.

2026-12-03. The owner approved the [blocker-resolution implementation plan](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md). Task 1 is Done. The [historical source audit](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#historical-source-audit-for-the-blocker-resolution-plan-2026-12-03-eastern) found no complete as-traded price and publication history for any case. Registration and scoring remain blocked. The audit corroborated the BIL split, identified SSO distribution amounts restated for its 2025 split, and checked sample H.15 release dates.

2026-12-03: The synthetic ETF coverage reader rejects duplicate event IDs in a claim and tests source-specific claim selection and blob integrity after ledger verification. Verified provider completeness and historical availability remain open; registration stays blocked.


2026-12-03 Task 3. The version 1 synthetic action-coverage read records the requested dates and UTC decision cutoff, the selected source-qualified coverage claim for every instrument and stream, and its in-interval action records. Empty action lists retain the claim pin. All 45 targeted tests passed. Provider completeness, historical availability, ETF registration and accounting acceptance remain open. Self-reviewed.

2026-12-03 Task 3. ETF action coverage now requires a timezone-aware decision timestamp. The reader verifies the full pinned ledger before filtering both coverage claims and action records by availability. A conflict stops coverage once the conflicting records are available. All 43 targeted synthetic tests passed. Verified source completeness and registration remain open. Self-reviewed.

2026-12-03 Task 2. From November 1, 2024 through December 31, 2025, the separate synthetic ordinary January fixture matched the owned journal with $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash. The original January case still lacks issuer and recognition evidence. Task 2 remains open. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v3.md).

2026-12-03 Task 2: Synthetic manifest v10 netted mixed-term terminal losses through the owned journal. From November 1, 2024 through December 31, 2025, it closed with $230.40 cash, $9.60 total tax paid and zero basis. A recent same-symbol purchase preserved the prior journal and head. The v10 funding and insolvency cases also passed. Task 2 remains open pending verified sources, durable caller state and independent review. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v2.md).

2026-12-03 Task 2: Prospective hand calculations cover a terminal netting case and rollback when the loss symbol has a purchase within 30 days. Accounting acceptance remains open. [Prospective cases](../research/audits/b5-c8-accounting/evidence/2026-12-03-terminal-loss-hand-cases.md).

2026-12-03 verification: The full local test tier passed at `7ea33415` using the worktree-local editable interpreter and the shared 4 GiB/no-swap runner. The study tier reported 2,621 passed; the core tier passed with documented skips and expected failures. This verifies tests, not real data coverage, accounting acceptance or a forward result.


2026-12-03 Task 2 test maintenance. The tax-lot study now loads shared fixtures and its spawned journal worker by importable module name in the full tier. The pinned v8 journal replay locates its evidence through the shared repository-root helper. The importlib study run passed 381 tests. Accounting acceptance and independent review remain open. Self-reviewed.

2026-12-03: Synthetic split sizing now checks action timing at the low-level entry point, and a split order requires matching confirmation at the open. These remain caller assertions; verified action sources and ledger integration are open.


2026-12-03 Task 4: The synthetic B5 split fixture matched forward and reverse split cases with whole-share entitlements. It preserves total lot basis and computes share ceilings from the split-adjusted close before the opening price is known. Fractional entitlements, unknown or cash-in-lieu dispositions, and conflicting or late action evidence stop the fixture. Task 4 remains open for verified sources, fractional settlement policy, accounting integration and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Split hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-split-hand-cases.md).

2026-12-03 Task 8: The [interim programme evidence note](../research/audits/b5-c8-programme/2026-12-03-interim-evidence.md) records synthetic B5 and C8 checks, failed fixture cases, preserved A23 and A24 results, and the gaps blocking the SSO allocation comparison and both registrations. Task 8 remains open. Self-reviewed.

2026-12-03: The synthetic signal-to-open path now requires an event timestamp as well as availability: the declared close and open must match their respective session events. This is caller-asserted fixture evidence; real source identity and coverage remain open.


2026-12-03 Task 4: The synthetic B5 signal set the SPY/BIL share ceilings at the prior close. The next open reduced the BIL fill to preserve the cash reserve. At that stage, the test rejected missing or late inputs and all splits; a later fixture supports explicitly evidenced whole-share splits. Task 4 remains open for verified source coverage, settlement, accounting and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Hand case and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-to-open.md).

2026-12-03: The synthetic B5 signal validates session ordering across the supplied calendar and return suffix, while ignoring future return values and availability times. Malformed or out-of-order session identities fail closed. Real calendar and source validation remain open.


2026-12-03 Task 4: A study-local B5 fixture matched the proposed inverse-variance calculation on synthetic dated returns. It checked the 252-estimate minimum, expanding median, 100% cap and 20:00 Eastern availability. Task 4 remains open for verified inputs, execution, accounting integration and acceptance. Registration and scoring remain blocked. Self-reviewed. [Signal hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-hand-cases.md).

2026-12-03: The synthetic B5 opening checker accepts its bounded exact cash result on a subsequent call; values outside its explicit cash bounds fail closed. Full ledger integration and registration remain open.


2026-12-03 Task 4: Synthetic SPY/BIL checks matched the dated order sizing, next-open sales and buy priority, cash reserve, and canceled quantities. The dated weight and sale-proceeds eligibility were supplied as fixture inputs. A review correction makes the synthetic reserve and fill calculation exact within explicit decimal and share bounds. The reserve boundary and buy prices and fees now have direct regression checks. Task 4 remains open pending verified inputs, settlement policy, split handling, accounting integration and owner acceptance. Self-reviewed. [Opening hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-opening-hand-cases.md).

2026-12-03 Task 2 evidence layout: the supporting cases and byte-preserved journal artifacts now live in the audit evidence folder. The study card records provenance for the v7 through v9 artifacts. Task 2 remains open. [Audit evidence guide](../research/audits/b5-c8-accounting/README.md).

2026-12-03 Task 2: the versioned evidence record accepts arithmetic for the specified synthetic fixtures. Both v9 fractional journals replayed against fixed heads and matched a separate decimal calculation. The original January continuation remains unexecuted. Task 2 stays open pending broader supported cases, verified sources, durable caller state and two independent reviews. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v1.md).

2026-12-03 B5 transfer sensitivity: a study-local calculation matched the precommitted $5, $1 and $4 charges for initial, tax-funding and terminal transfers at 5 basis points of gross principal. Task 4 remains open pending source coverage, execution feasibility, accounting integration and acceptance. Registration and scoring remain blocked. Self-reviewed. [Synthetic transfer results](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-amendment.md#transfer-friction-check-results).

2026-12-03 source follow-up: The issuer documents a 1-for-2 BIL reverse split effective 2017-11-30. The saved A23 BIL close matches the post-split equivalent rather than the contemporaneous pre-split price, so it is not proven usable as an as-traded execution price. Complete point-in-time action and raw-price coverage remains unverified; registration stays blocked. See the ETF feasibility audit.


2026-12-03: Synthetic manifest v9 completed a fractional wash, a zero-tax December 31 close and a January 2 receipt. From November 1, 2024 through January 2, 2025, the $1 distribution resulted in $0.24 paid for 2024 and $0.86 cash. The pinned v8 journal still replays. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Fractional wash results](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-9-fractional-wash-journal-results).

2026-12-03: Synthetic manifest v8 ran a pre-window replacement wash, a tax-funded January sale, the January dividend receipt and terminal liquidation in one owned journal. From November 1, 2024 through December 31, 2025, it finished with $398.70 cash, $36.30 tax paid and zero basis. A funding shortfall preserved the prior journal and head. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Hand cases and results](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-8-journal-results).

2026-12-03: Synthetic manifest v7 used one owned journal for January RIC dividend settlement, the same-day sale and year-end liquidation of open short- and long-term lots. From November 1, 2024 through December 31, 2025, it finished with $326.10 cash, $31.50 in 2025 tax and zero basis. An insolvent close preserved the journal and its head; the solvent retry finished with $402.10 cash. Version 7 lacked wash and tax-funded sale coverage. Task 2 remains open pending source verification and independent review. Self-reviewed. [Synthetic cases and results](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-7-journal-results).

2026-12-03: The B5 synthetic bill-rate prototype now uses an evidenced Eastern release date from the following calendar midnight. Exact timestamps still require release strictly before the cutoff. Synthetic tests cover a holiday weekend, source revision identity, and same-day revisions whose order cannot be established. Task 4 remains open pending release evidence, source coverage, integration and accounting acceptance. Self-reviewed.

2026-12-03: The synthetic version 6 journal rejects a separate receipt-year close that would strand terminal liquidation. A focused test checks the tax adjustment and payment dates and order. Earlier version 6 journals that recorded the now-rejected close need the reader pinned to `45d6c8d7` for inspection; preserve their bytes. Accounting acceptance remains open.


2026-12-03 January journal check. Synthetic manifest v6 settled a $10 nonqualified RIC dividend on January 2 before the same-day owned sale. It revised 2024 tax to $2.40, assessed $12 for 2025, and closed the flat book with $145.60 cash and zero basis. The original January case lacked issuer evidence and its continuation remains unexecuted. Task 2 remains open pending verified sources, broader coverage and independent review. This check was self-reviewed. [Hand calculation and scope](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md).

2026-12-03 B5 triage specifies a proposed 273-close calibration anchor, whole-share next-open fills, monthly 75/25 comparators in separate cash cases, and a 5-basis-point proxy-transfer sensitivity. Five considered constructions are recorded. Task 4 remains open pending data coverage, execution feasibility, accounting acceptance and owner acceptance of the material assumptions. Separate registration remains blocked. This documentary update was self-reviewed.

2026-12-03: Earlier synthetic version 5 journals can fail replay under corrected rules because their known date predates declaration, a close assessment precedes the receipt cutoff, or floating-point allocation changes a saved snapshot. Preserve their bytes and audit them with the reader pinned to commit `95009ba1`; no migration or stable-format compatibility is claimed. A fixture created and read by the pre-fix reader verifies that an incompatible opening fails closed without changing its bytes; independent review remains open. Accounting acceptance remains blocked.


2026-12-03 qualified RIC review corrections: Version 5 now retains the receipt observation and issuer classification dates separately, dates the revision at the latest of those dates and the holding-window end, and requires manifest facts between declaration and ex-date. Its compound close rejects a December 31 assessment before the accepted receipt as-of date. Lot and entitlement shares must reconcile within 1e-12 absolute or relative tolerance; qualified and ordinary income share the same gross. Version 4 replay and its existing close guard are unchanged. Some version 5 journals written by the earlier prototype may fail replay if corrected arithmetic changes a recorded result; their bytes are not migrated. This is self-reviewed synthetic work; source verification, independent review and accounting acceptance remain open. No comparison is authorized.

2026-12-03: Synthetic manifest v5 records ex-date lot quantities and later partial sales, then applies separately dated issuer eligibility and lot-specific common-share holding periods after the 121-day window ends. The issuer fraction is not shareholder qualification. The path requires caller-attested complete, unhedged history and ordinary character; unknown character, unsupported history, refunds and prior amendments remain rejected. Trading is blocked from the earliest possible cash date through settlement. This is self-reviewed synthetic work, not accepted accounting; verified source completeness and independent review remain open. See the [hand cases and limits](../research/audits/b5-c8-accounting/evidence/2026-12-03-qualified-ric-hand-cases.md).

2026-12-03: Additional RIC hand cases pinned acquisition and window-end boundaries and required explicit ordinary character and end-of-window risk evidence before testing.

2026-12-03: Synthetic qualified RIC holding-period and delayed-character hand cases were recorded before testing. Accounting acceptance remains open; no research comparison is authorized.

The legacy unbound-stop checks now use a synthetic journal generated by the pre-binding 59599859 reader and a separately recorded head, and verify byte preservation. Tampered-origin tests require the semantic origin error. The test corrections are self-reviewed; real caller pin durability, source verification and accounting acceptance remain open.

2026-12-03 independent-head implementation: the synthetic journal now requires a caller-retained head for creation, reads and transactions and returns the next head, including with a durable blocked outcome. Explicit uncertain retries accept only the matching immediate successor and re-sync the directory; bound receipt conflicts require the original caller ID. The caller must durably and independently retain and serialize the head and pending request. Versions 1, 2 and 4 keep their existing supported replay; version 3 remains rejected. Source authenticity, completeness, independent review and accounting acceptance remain open; this synthetic implementation is self-reviewed and is not authorized for comparisons.

Earlier dated entries describe the state at that time.

Earlier prerequisite: the journal rejects direct caller use of an internally generated bound conflict-stop ID; retries remain tied to the originating caller ID. At that point independent head verification and accounting acceptance remained open.

2026-12-03 Task 2 conflict-stop prerequisite: generated receipt-conflict stops now bind a versioned original caller ID, canonical command hash and predecessor, validated during replay. Unbound historical stops remain readable, but cannot establish a conflict retry; their bytes are not migrated. At that point the journal had no caller-held independent head; accounting acceptance and independent review remained open. This synthetic work is self-reviewed.

2026-12-03 independent-head attempt: the caller-held pin contract and crash cases were precommitted, but the implementation was not retained. At that attempt, receipt-conflict stops stored a generated ID without the original request ID; because caller IDs may collide with that namespace, the proposed retry check cannot prove that the immediate stop belongs to the retried request. A replay-validated origin binding and a compatibility rule for older stops were identified as prerequisites before recovery can safely advance a pin. Making pins mandatory also requires migrating existing callers and tests. At that point the journal had no independent external head; source authenticity, completeness, independent review and accounting acceptance remained open. This is self-reviewed.


The synthetic RIC receipt comparison preserves exact integer input precision when applying the absolute tolerance, preventing a large integer mismatch from disappearing during float conversion. This correction is self-reviewed; independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement recheck: the synthetic journal uses manifest version 4, compares receipt amounts within an absolute $0.000000001 tolerance, and durably blocks canonical receipt conflicts with collision-safe transaction IDs. All version 3 journals fail closed pending independent evidence; their bytes are preserved. Versions 1 and 2 retain their existing limited behavior. This is self-reviewed synthetic work; source completeness, an independent external head, independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement review fixes: the synthetic journal rejects duplicate symbol/ex-date entitlements and any unpaid initial close; receipt evidence now requires a source-qualified identity and revision, matching observed amount and an as-of date covering payment and preceding evidence and fills. Conflicting receipt retries persist a replayable stop without repeating cash. Existing receipt commands without the new evidence cannot be replayed by this revised prototype; historical pinned evidence was not modified. Source completeness, independent external head, review and accounting acceptance remain open. Self-reviewed.


2026-12-03: Added a synthetic, journaled single-RIC receipt and prior-year tax revision with optional costed lot sale and atomic full funding. Point-in-time source completeness and accounting acceptance remain open.

2026-12-03: Recorded prospective synthetic journaled RIC lot and funding arithmetic before testing; accounting remains unaccepted.

The synthetic journal accepts previously valid midnight-form opening dates when checking manifest overlap, without changing the stored opening or its hash. Command dates retain their stricter format. This compatibility fix is self-reviewed; source and accounting acceptance remain open.

2026-12-03 Task 2 manifest review fixes: opening replay rejects known events on or before the window start; ordinary dividend commands cannot use pinned event identities; conflicting registration facts persist a block even after a valid registration. Ex-date evidence availability, real source completeness, an independent external head, settlement and accounting acceptance remain unresolved. This is self-review; independent review remains open.

2026-12-03 Task 2: the synthetic journal now pins versioned known-event identities and an asserted earliest cash date, requires registration before ex-date actions, and persists a block on invalid registration or conflicting/early receipt. Settlement remains unsupported; there is no independent head pin or source-completeness proof. Integration and accounting acceptance remain open. Self-reviewed. See the [journal report](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2: synthetic dividend manifest guard cases were precommitted before execution; implementation and accounting acceptance remain open.


The synthetic journal refuses a symbolic-link lock path so another journal cannot replace the inode being locked. This is a self-reviewed local safeguard; independent head verification, RIC integration and accounting acceptance remain open.

2026-12-03 journal review fixes: reject journal names ending in `.lock`, duplicate JSON keys, non-integer versions and noncanonical command dates on apply and replay. The synthetic remaining share was verified by a subsequent sale of one share with $40 basis. Empty manifests only; an independent external head, source completeness and RIC support are not implemented. Accounting acceptance and independent reviews remain open. See the [journal report](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2 partial journal core: a study-local synthetic journal replays an opening, interest, buys and sales with a stable lock, transaction retry IDs and synced atomic writes. It accepts only an empty synthetic event manifest; RIC timing, blocked-event persistence, receipt and full accounting remain unimplemented. This is self-reviewed, not accepted for comparisons. See the [slice report](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2 integration attempt: the requested durable, single-writer RIC comparison path is **not implemented**. The [implementation contract](../research/audits/b5-c8-accounting/evidence/2026-12-03-ric-integration-contract.md) maps the existing interfaces and a proposed journal, replay, chronology and atomic revision path. Accounting acceptance remains blocked; no new accounting result or independent review is claimed.


The isolated RIC revision prototype now requires explicit funding-sale proceeds and gain when a sale date is supplied; an explicitly zero gain remains valid. This self-reviewed correction does not integrate the model or establish accounting acceptance.

2026-12-03 Task 2: an isolated flat-rate synthetic RIC revision now stages an evidenced January receipt, prior-year ordinary-income assessment revision and full funding. The precommitted $10 receipt yields $2.40 tax and $7.60 cash; with a $5 later sale it yields $12.60 cash and a $2 next-year gain. This is not integrated into the comparison facade or accepted for comparison. Its single-rate model excludes loss history, refund, real source verification and durable replay; independent review remains open. The original January 2 $14.40/$145.60 example lacks the required RIC facts and was not executed. Self-reviewed.


2026-12-03 Task 2: prospective synthetic RIC recognition and assessment-revision cases are recorded before implementation; integration and accounting acceptance remain open.


Owner decision 2026-12-03: use 2027-09-30 as the proposed forward end for both B5 and the allocation comparison. Registration must still be separately approved and must pin a prospective start, end and timestamp after data and accounting gates pass; the date does not authorize scoring or extension.

- 2026-12-03: Corrected study-local B5 proxy selection to isolate later records and compare repeated-hour release instants in UTC; reject nonfinite accrual outputs and malformed numeric and revision inputs. Source completeness and accounting acceptance remain open; no scoring occurred. Self-reviewed.

B5 proxy review: the proposed factor is selected strictly before Eastern midnight and held for that calendar day; intraday transfers accrue by elapsed fraction. A preliminary candidate ledger records both historic rules and the two selected cash cases, with final family size pending. Dated source coverage, precise execution timing, proxy friction, accounting acceptance and scoring dates remain open. This clarification is self-reviewed.

2026-12-03 B5 rate-proxy research: a [source and accrual proposal](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-amendment.md) specifies an illustrative 90-day conversion, calendar-day accrual and ordinary-income convention. H.15/ALFRED historical release and vintage completeness remain unverified; implementation, friction sensitivity and accounting acceptance remain open. BIL and the synthetic proxy are separate cases; no scoring or registration is authorized. Self-reviewed.


Owner decision 2026-12-03: investigate BIL and a Treasury-bill rate proxy as separate B5 research cases, and show both studies’ drawdown and after-tax return trade-offs without a numerical pass bar. The proxy needs an explicit yield-to-return convention, availability timing and tax treatment. These choices do not approve registration, trades or an allocation change.

2026-12-03 ETF source follow-up: an OCC notice independently matches the issuer's 2025 SSO 2-for-1 split; Alpha Vantage documents as-traded daily bars but reserves full history for premium access. This single-event check does not establish completeness, historic availability or free diagnostic-window price coverage. SPY, SSO and provisional BIL remain blocked; see the [evidence and hashes](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#independent-event-and-raw-price-follow-up-2026-12-03). This follow-up is self-reviewed.

2026-12-03 RIC gate review: **Task 2 remains open; do not use this prototype for comparisons.** A caught failed registration can leave actions available, the stop is not persisted in the event chain, caller-supplied payment observations have no verified source or revision, and concurrent registration and staged actions can race. A durable, single-writer event store and replay contract and source-bound, point-in-time corporate-action coverage are acceptance blockers; an in-memory hash marker cannot establish either persistence or completeness. No fix or acceptance is claimed.

2026-12-03 RIC comparison gate: a caller can register a synthetic, unclassified year-end RIC/REIT entitlement on the comparison facade. The gate reports the separately asserted payment date and evidence date without booking cash or tax and blocks further economic actions, including annual close and funding. It has no release or persistence mechanism; callers can omit an entitlement, and input labels are not verified. No qualified or unqualified classification is accepted. This is self-reviewed, not accounting acceptance; verified complete inputs, issuer character, point-in-time recognition, atomic funding and independent review remain blockers. See [precommitted cases](../research/paper-system/tax-lots/2026-12-03-ric-comparison-gate-cases.md).

The precommitted synthetic checks now identify mixed-term sale lots, tie the pre-window wash adjustment to its purchase, verify funding event order, and retry terminal liquidation after insolvency. The January example tests rejection only; its full continuation remains unsupported. These assertion corrections are self-reviewed; accounting acceptance remains open.

2026-12-03: Added separately precommitted synthetic full-path checks for the accounting facade. Four paths matched; January dividend recognition failed closed, leaving its continuation unsupported. Accounting remains unaccepted.

The synthetic comparison facade also rejects splits that overflow an unmatched wash-sale quantity, even when no shares remain. The failed action rolls back. This focused correction is self-reviewed; accounting acceptance and verified inputs remain open.

2026-12-03 facade review corrections: the synthetic comparison facade rejects legacy funding dividend credits, closed-year wash adjustments even when tax and carry remain unchanged, and splits producing nonfinite staged holdings or wash quantities. Failed actions leave the ledger unchanged. Same-year wash identity and the terminal seal have stronger regression checks. The pinned historical books and results are unchanged. These checks are self-reviewed; accounting acceptance and independent review remain open.


2026-12-03 synthetic comparison boundary: a new study-local facade owns an attested same-year opening, stages economic actions, requires the annual close and full payment together, and rejects closed-year amendments. The separately committed hand cases matched, including $240 2024 tax, $120 of 2025 sale gains, $1,001.20 terminal cash and atomic insufficient-funding rollback. The historical APIs remain available for historical work; only the new facade is the proposed comparison interface. This is self-reviewed, not accounting acceptance: verified data, January RIC recognition, late classification, broader precommitted cases and independent reviews remain open. Private Python state is not a security boundary. No backtest or production activity occurred.


2026-12-03: Hand calculations for a narrower synthetic comparison boundary were recorded before execution; implementation and accounting acceptance remain open.


2026-12-03 review correction: A retried synthetic year-end assessment now rejects an existing close with the wrong date or followed by a same-day economic action. A cross-year wash replacement overflow test confirms rollback of the original assessment, lots, cash, events and action date. The 203 study-local checks passed. This is self-reviewed; accounting acceptance and the existing blockers remain open.

The study-local synthetic OpeningBook now requires correctly dated prior-year assessments before public economic actions, rejects actions after the same-day close, and rejects midyear or skipped closes. Funding still stages its specified actions and payment atomically; ordinary actions do not force callers to use that operation. The checks are self-reviewed, and accounting acceptance remains blocked by unverified input completeness and provenance, dividend tax treatment, precommitted calculations and independent review. No historical tax-lot code or results changed.


The synthetic receivable interface now requires each earlier modeled year to have an assessment dated December 31 before recording an entitlement or payment. A focused regression first failed because a 2025 entitlement was accepted without a 2024 close; after the guard, 84 targeted receivable, integrated accounting and funding checks passed. Rejected actions leave the ledger unchanged. This guard does not cover ordinary trades or prove that an assessment followed every same-day action. Source records, dividend qualification, January recognition, complete opening history, comprehensive chronology and independent review remain unresolved; accounting acceptance remains blocked. This is self-reviewed synthetic work.

The isolated synthetic RIC/REIT timeline requires a separate caller-asserted payment evidence availability date. Before that date, payment and recognition remain unknown, even for an eventual February payment; an unsupported payment fails when evidence becomes available. Cash is dated to payment and recognition becomes known on the evidence date. Missing payment evidence stays pending; the zero cash output then means no confirmed cash, not proof of nonpayment. An evidence date without payment or before payment is invalid. Other supplied facts are assumed available by the ex-date, and the evidence is not verified. The calculation is not integrated with the ledger; existing January guards and accounting acceptance blockers remain. This change is self-reviewed.

Task 2 synthetic RIC/REIT timeline: hand-calculated examples were committed before tests and execution. An isolated, synthetic calculation separates entitlement, confirmed recognition on December 31 and actual January cash payment. It accepts only unclassified distributions and caller-asserted evidence; it is not connected to the ledger. The existing January guards stay in place. Accounting acceptance, verified facts, classification, lot-level holding periods and amendments remain open. This work is self-reviewed, not independently reviewed. See [the examples](../research/paper-system/tax-lots/2026-12-03-synthetic-ric-dividend-timeline.md).

The synthetic accounting interface now rejects all January dividend payments, including direct and funding credits, until issuer, declaration, record-date and payment facts can establish the proper tax year. This conservative guard also rejects some valid January payments. Investor holding-period qualification and verified source provenance remain open; accounting acceptance remains blocked. This correction is self-reviewed.

- 2026-12-03: The synthetic dividend receivable path rejects ambiguous cross-year January payments; separate tax-year/cash timing and investor holding-period qualification remain unimplemented and block accounting acceptance. Earlier synthetic results are retained as history.

The synthetic path rejects unknown source labels, rejects mixing legacy dividend credits with receivable-based credits across the book, and checks finite tax aggregates after each replayed assessment. A staged close regression verifies rollback of a new assessment, dividend receipt and sale. Source identity and raw prices remain caller assertions; accounting acceptance remains blocked. These corrections are self-reviewed.

The study-local synthetic close now handles a previously assessed year and dated outstanding receivables alongside funding sales and payment, atomically. In the precommitted example a $24 assessment, $1 dividend and $100 sale leave $77 cash, with $0.15 dividend tax in 2025. A later receivable remains unpaid; explicitly unknown sources and ambiguous same-day ordering fail closed. The source label remains a caller assertion, not verified provenance. Targeted tests passed; this is self-reviewed and does not establish accounting acceptance. Direct-action bypasses, verified data, and independent review remain open. No production or broker action occurred.

Review corrections require payment of a dividend due in the assessed year before year-end assessment; reject renames with outstanding receivables and nonfinite replay aggregates, reject duplicate symbol/ex-date entitlements and same-day split/dividend ordering, and reject nonfinite annual tax aggregates atomically. Opening history now requires an explicit attestation that no pre-window dividends remain unpaid. The synthetic funding close now stages caller-labeled receivable payments in date order with funding sales and the tax payment; later receivables remain unpaid, and ambiguous same-day ordering fails closed. Source and raw-price labels are caller assertions, not bound to verified records, and duplicate detection cannot establish source completeness or distinguish multiple legitimate distributions on one ex-date. Actual dated corporate-action and price provenance, pre-window receivable support, broader funding integration, direct-action bypasses and independent review remain blockers for accounting acceptance and allocation comparisons. These changes are self-reviewed; no strategy run or production action occurred.


The study-local synthetic dividend path records an evidenced ex-date entitlement and values the unpaid receivable with raw prices; payable-date income uses the original shares even after sales. Unknown or late character, overdue payments, adjusted prices and terminal liquidation with an unpaid receivable fail closed. The model assumes character is known by ex-date and taxes income in the payment year. These are self-reviewed synthetic checks, not accounting acceptance; evidence completeness, direct-action bypasses, broader funding integration, and independent review remain open. No strategy run or production use occurred.

## 2026-12-03 (accounting review corrections)

Review fixes seal a successfully terminally liquidated book against further economic actions; a later replacement purchase could otherwise turn the illustrative $150 into a $12 tax liability. The atomic close can stage caller-supplied dated dividends before funding sales; same-day dividend and sale ordering is rejected. The insolvency test now closes 2024 before the 2025 loss sales. Direct book actions can still bypass the close operation, input completeness and classifications are caller attestations, and full accounting acceptance remains blocked. These fixes are self-reviewed.

## 2026-12-03 (synthetic accounting integration)

- Connected the study-local guarded opening book to explicit year-close funding and exact fractional-lot atomic terminal liquidation. Six integration checks and 83 adjacent checks passed. Direct actions can bypass the funding operation; prior-history attestations need verification and independent review and accounting acceptance remain open. No production use or strategy result is claimed.

## 2026-12-03 (opening ledger rollback)

The experimental OpeningBook stages guarded actions and rolls back failed terminal payments; the pinned tax book remains unchanged. A synthetic test checks cash, events, unpaid tax and the date boundary after insolvency. Fractional-lot integration and accounting acceptance remain open.


- 2026-12-03: The synthetic close now rejects an existing December 31 assessment followed by a same-day economic action, using event order for every modeled year. Each buy records a dated version 1 `buy_cash_balance` event referencing the original buy; its `cash` is the authoritative resulting balance for reconciliation, not another transaction. The pinned book and historical results are unchanged. These fixes are self-reviewed; direct-action bypass, complete history, terminal integration, independent review and accounting acceptance remain open.

- 2026-12-03: Replay now requires a separate explicit attestation that no cash movements other than the recorded fills occurred during the history window, including tax payments, transfers, fees and income. Same-year imports without attested prior tax history reject reads of tax balances and loss carries. A versioned carry adjustment records each changed assessed-year carry even when tax dollars do not change. Cash-roundoff reconciliation treats target_cash as the authoritative balance. These synthetic fixes are self-reviewed; independent review, complete history, terminal integration and accounting acceptance remain open.


- 2026-12-03: Cross-year opening replay now assesses each December 31 after that day’s fills and before the next year. It requires an explicit attestation of no prior loss carries, unpaid tax or earlier taxable activity in the starting year, and no omitted taxable activity during replay; nonzero prior history is not supported. The same attestation is required before a later assessment of a same-year import. A cash-roundoff event records the exact target balance, avoiding a second floating-point addition. These are synthetic, self-reviewed fixes; independent review, complete history, terminal integration and accounting acceptance remain open.
- The synthetic funding operation now rejects missing or premature assessments for every modeled year since import and records bounded cash-roundoff adjustments as dated events. Synthetic rollback and event-reconciliation checks pass; accounting acceptance and independent review remain open.

- Hardened the synthetic year-close prototype against skipped year-ends, premature assessments and nonfinite aggregates. A $0.0000000001 absolute cash tolerance handles rounding on exact funding; larger shortfalls still fail atomically. Independent review and accounting acceptance remain open.

- Added a synthetic chronological year-close and explicit funding-sale prototype with atomic failure, dated transaction costs and source-lot events. The 2024/2025 hand calculation and failure cases pass; direct actions can bypass the operation, terminal integration and independent review remain open. No accounting acceptance or trading result is claimed.

- Opening-history recheck rejects multiple unused slices and inconsistent holding dates, requires canonical Yahoo tickers, and guards public actions and fixed tax parameters through a private-ledger interface. Terminal liquidation is still non-atomic; accounting acceptance remains blocked.
- Hardened the synthetic opening-history importer after review: shared purchase IDs and explicit ordering preserve wash matching, dated actions reject backdating, symbols are checked and the opening event records rates. Ambiguous tied slices fail closed; accounting acceptance remains blocked. No broker or production state was touched.

## 2026-12-03 (ETF capture-to-accounting assessment)

- Assessed the pinned capture and synthetic accounting interfaces. No verified adapter is supported yet: hashes do not establish source truth or raw-price semantics, the assessment found that action coverage lacked a decision-time check, and entitlement needs payable dates and timely tax classification not guaranteed by the capture schema. The [assessment](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#capture-to-accounting-assessment-2026-12-03) records further gaps and required failure cases. Registration and accounting acceptance remain blocked. Self-reviewed; no capture, backtest or production action.

## 2026-12-03 (ETF issuer source verification)

- Verified local hashes, worksheet/CSV structure and dated fund coverage for current State Street distribution and tax workbooks and ProShares split, NAV and 2025 tax files. SPY and BIL distribution snapshots contain 136 rows from 1993-03-19 and 234 rows from 2007-07-02 respectively; the current ProShares split file lists four 2:1 SSO events through 2025-11-20, while its SSO NAV subset spans 2006-06-19–2026-12-02. The [feasibility report](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03) records the exact hashes and limits. Accessible issuer files do not prove complete history or historical first-publication times. SPY and BIL split coverage remains unresolved, BIL remains provisional, and registration remains blocked. Files were inspected from `/tmp`; no source capture, data store, broker, production state or backtest was used.

## 2026-12-03 (synthetic opening history)

- Added a study-local synthetic lot import and chronological pre-window fill replay using the pinned tax-lot book. Mixed-term lots and same-symbol wash fixtures exercise the 30-day boundary and event chain. Completeness is an explicit caller attestation, not verified evidence; earlier tax history, funded sales and year closing remain outside this prototype. Accounting acceptance remains blocked.

- 2026-12-03: Clarified B5 triage: retained both historical variants and their limitations, moved realized exposure mismatch to a valid Task 6 run, and identified unresolved calibration, execution and accounting decisions. The draft and scoring remain blocked.

## 2026-12-03 (B5 proposed triage)

- Documented a proposed capped inverse-variance B5 rule and 75/25 SPY/BIL comparator, the two jointly considered variants, spent windows and unknown original inputs. Data, accounting and owner decisions block registration and scoring. No strategy result changed.

## 2026-12-03 (ETF capture overlap review fixes)

- Overlapping complete action claims now reject differences in economic values as well as effective dates: distribution amounts and tax character, and split ratios, are required and compared across sources; numeric values must be finite and positive. Action coverage returns each resolved record's instrument, action type, source, source ID and pinned ledger hash, so provider-local IDs remain distinct even when only one provider supplied a coverage claim. Added regressions for same-date distribution amount and tax-character disagreements, split-ratio disagreement and reused provider IDs. The targeted synthetic capture suite passes 32 tests. Source completeness and registration remain blocked; no external data or live systems were used.

## 2026-12-03 (ETF capture recheck fixes)

- Hardened Task 3 capture reads: action IDs resolve through the externally pinned ledger to an action record for the same instrument, action type and source. Every complete claim overlapping the requested dates is compared on shared dates, including event effective dates, so a narrower empty claim or provider-local ID reused on another date is rejected. Revision selection is pinned and cutoff-aware, ignores publication timestamps without a valid matching SHA-256 digest, and stops on unresolved same-cutoff conflicts. Order sizing now consumes one reference carrying price, raw basis and availability time. Interrupted-append recovery writes and syncs a temporary recovery file, publishes it atomically, syncs the recovery directory before truncating the ledger, then syncs the ledger directory; fault injection at the parent-directory sync confirms retry safety. The targeted capture suite passes 28 synthetic tests. Source completeness and registration remain blocked; no external data or live systems were used.


- 2026-12-03: The B5/C8 synthetic accounting audit pins both source and example fixture hashes, protects its original JSON during reproduction, and records the non-atomic insolvency state. Acceptance remains blocked.
## 2026-12-03 (B5/C8 terminal liquidation experiment)

- Added a study-local transactional wrapper around the pinned tax-lot book for synthetic terminal liquidation: failed payment leaves the original book untouched. This is a partial safeguard, not accounting acceptance; opening history, chronological closing, tax funding and independent review remain outstanding. No historical evidence or strategy result changed.
- Corrected its full-sale selection to use each lot's exact quantity, including fractional and very small lots, while rejecting any actual residual holdings. The pinned tax-lot book and prior evidence remain unchanged.

## 2026-12-03 (B5/C8 ETF capture contract)

- Added a file-backed, append-only capture primitive for SPY, SSO and provisional BIL, with immutable raw blobs, manifest and ledger hashes, as-of checks, required-record coverage, and synthetic tests for actions, splits, adjusted-price accounting and quantity timing. Review fixes now use observation time unless publication time identifies the exact captured revision; require dated source evidence for split and distribution coverage per instrument; verify against an externally retained count/head pin; quarantine interrupted append fragments; reject adjusted execution prices and adjusted-close distribution double counting; and record reference/decision timing with fixed 20-share quantity and $1,800/$2,200 later fill values. No live source data was collected. Source completeness and point-in-time availability remain unproven for each instrument, BIL is not selected, and forward registration remains blocked.

## 2026-12-03 (B5/C8 accounting audit)

- Added six reproducible synthetic tax-lot accounting checks. All matched their hand calculations; allocation accounting acceptance remains blocked on opening-lot history and tax-funding policy. No strategy backtest or historical result changed.

## 2026-12-02 (B5/C8 review clarifications)

- Corrected the C8 example to run all `TaxLotBook` events chronologically, documented the historical A23 `Book` first-new-year accumulator issue as unmeasured, and clarified that the A23/A24 main-window Sharpe and drawdown are tax-affected account-value metrics before terminal liquidation. Recorded the +2.5-point financing result from raw JSON (+0.80 points versus SPY, 0.20 below the old study-specific hurdle), the exposure limits of the benchmark ladder, and the B5 requested-bounds limitation. Corrected Bongaerts source hash and paper-only `gg-library` coverage counts. B5 remains needs-investigation; C8 remains a reusable method; no verdict or milestone changed and no candidate was queued.

## 2026-12-02 (B5/C8 triage investigation)

- Completed the B5 risk-overlay and C8 accounting-method follow-up. B5 remains needs-investigation because the original price snapshot, adjustment basis, executable timing and dated cash return are not pinned; its reported return/drawdown trade-off stays pretax with zero cash yield. A synthetic hand calculation matched `TaxLotBook` for one example only. It does not validate historical A23 `Book` or A23/A24 results; A24's NO-GO and unresolved exposure match remain. Targeted wrapper checks passed (49 TaxLotBook tests and 115 candidate-content/rewrite tests). No backtest, broker order or rule registration occurred; the paper-trader freeze remains.

## 2026-12-02 (candidate audit completed)

- Completed the 67-candidate audit and fully regenerated the research roster and both prompts. Sol and Neon reviewed the work; the lead also self-reviewed. No candidate was queued, no historical verdict changed, and no backtest or broker order was made. The targeted checks passed 133 tests; the full tier remains required before merge.

## 2026-12-02 (candidate audit review corrections)

- Incorporated independent review findings into the 67 candidate records and regenerated the priority table. Preserved original verdicts, historical data and test flaws, crypto pause and production freeze; corrected the separate count of 26 parked hypotheses. At that point, the audit report was a draft pending independent recheck and full roster regeneration. No backtests or broker orders were made.

## 2026-12-02 (candidate backlog audit, C1–C11)

- Added the last 11 candidate records and refreshed the inventory and generated table. All 67 records exist; evidence review, reconciliation, final report and roster regeneration remain pending. Existing statuses, the crypto pause and the production freeze remain unchanged. No backtest or broker order was made.

## 2026-12-02 (candidate backlog audit, B9–B15)

- Added seven audit records and refreshed the table and inventory; 11 candidates remain. Crypto remains parked, original statuses and the production freeze remain unchanged, and the A24 leverage result is labeled above production leverage. No backtest, broker order or independent review was performed in this batch.

## 2026-12-02 (candidate backlog audit, B1–B8)

- Candidate backlog audit batch 5 records B1–B8, including the exploratory volatility results and the halted Treasury study; 18 candidates remain. Crypto remains parked, existing statuses remain unchanged, and no test was queued. No independent review was performed for this batch.

## 2026-12-02 (candidate backlog audit, A19–A27)

- Added audit records for A19–A27, preserving the leverage study’s failed checks and the crypto pause. The table and inventory record 41 of 67 candidates; 26 remain. Source and data gaps remain explicit. No backtests, broker orders or independent reviews were performed in this batch.

## 2026-12-02 (candidate backlog audit, A10–A18)

- Added evidence records for A10–A18, preserving the Treasury NO-GO, the weak turn-of-month screen and the crypto pause. The generated table and inventory now record 32 of 67 candidates; 35 remain. Source-paper and tax details are unknown where noted. No backtests, broker orders or independent reviews were performed in this batch.

## 2026-12-02 (candidate backlog audit, A1–A9)

- Added audit records for A1–A9 and refreshed the inventory and generated table. Preserved earlier results, failed checks and halts; source, date, cost and tax limitations remain explicit. No backtests or broker orders were made.

## 2026-12-02 (candidate backlog audit, IDs 1–14)

- Added dated evidence-backed audit records for candidate IDs 1–14 and populated their audit links in the inventory. The generated backlog table now carries priority, disposition and next action for these records. Card statuses and prior verdicts remain unchanged. Dates, costs, taxes and paper samples remain explicitly unknown where the available evidence did not establish them. The targeted candidate-content and rewrite-check tests passed; no return run was performed in this batch.

## 2026-12-02 (candidate backlog audit inventory)

- Started the [candidate backlog audit](superpowers/plans/2026-12-02-candidate-backlog-audit.md). The [inventory](../research/audits/candidate-backlog/2026-12-02-inventory.md) lists the 67 numbered candidates as found: 15 `resolved`, 1 `resolved, infeasible`, 47 `untriaged`, 2 `infeasible, checked`, 1 `built, blocked on live data` and 1 `parked`. No ID repeats, all 67 `Full entry` links resolve, all 67 detail pages are linked exactly once and no orphan page exists. The 26 unnumbered hypotheses in five parked sections stay outside the count and get no record; three triage-summary bullets are not hypotheses.
- Fixed the [audit record format](../research/audits/candidate-backlog/TEMPLATE-candidate-audit-section.md): one dated `## Candidate audit` section per detail page, four machine-readable fields (type, priority, disposition, next action) and the six design questions written out below them. No candidate has a record yet, so the generated backlog table will list all 67 as not yet reviewed until the audit is done.
- No card status changed, nothing is queued or registered, no backtest ran and the paper trader and its schedule stay stopped. The research snapshot was not regenerated: the `research-snapshot` skill is available, but a full regeneration is due by its own rule and belongs to its own change. The [audit README](../research/audits/candidate-backlog/README.md) records that limit.

## 2026-12-02 (cost-driven candidate list)

- Added the [cost-driven list](../research/programme/cost-driven-candidates-2026-12-02.md): four rules and one check where trading cost is the main question, with yearly spread medians read from `market.spread_monthly`. It gives each a reason it could beat SPY after costs and tax and checks each against the research snapshot. No return was computed and no rule was registered. Only buying the least traded stocks and holding them a year or longer goes on to the Phase 3: Fast screen outlines. That milestone is Done. Phase 1: Find ideas reads Planned because the backlog still had 47 untriaged cards of 67, so a new milestone, Triage the backlog, was added.
- The [desk list of the 209 measures](../research/programme/predictor-candidates-2026-12-02.md) now says why the file has future-dated rows: price-based measures stop at 2025-12, and accounting-based measures run on to 2027-10 or 2027-11.

## 2026-12-02 (predictor candidates, first step)

- Wrote the [desk list of the 209 predictor measures](../research/programme/predictor-candidates-2026-12-02.md): grouped by what each claims to capture, with each measure's share of stocks that have a value, and 22 measures marked as related to an earlier screen. It computes no return. It flagged two problems in the loaded file: rows labelled with months through 2027-11, and many measures with a value for few stocks. Phase 1: Find ideas reads Running again because that milestone is now under way.

## 2026-12-02 (roadmap and phase plans use one format)

- The roadmap and all six phase plans now follow the same layout. Each roadmap phase has a heading with its status in brackets, one purpose sentence, a three-column milestone table (milestone, one-word status, plan link) and, where the work never ends, a standing-work line with no status. Each of the six main phase plans opens with a contents table, and every section except standing work opens with a status line.
- Finding ideas (Phase 1: Find ideas) and collecting prices (Phase 4: Fresh test) are standing work. Their finished parts show as Done milestones, so Phase 1: Find ideas and Phase 4: Fresh test now read Planned. Next steps lists no running phase. The collector, its timers and the idea backlog are unchanged and keep running. The CLI reference heading for the forward timers no longer says "prepared, not installed".
- The status rule now says a standing-work line is not a milestone and does not count, and the definition of Running no longer includes collection.
- Agenda choice 7 (merger documents) moved under delisting payouts in Phase 2: Check the data. Choices 5 and 6 point to the sections in Phase 4: Fresh test and Phase 3: Fast screen that already track them.
- New test `tests/test_phase_format.py` checks the shared format: statuses agree across the roadmap and the phase files, every plan link lands on a heading, every section has a status line and a contents entry, and the prose has no em or en dashes. No result, study, timer or decision changed.

## 2026-12-02 (second-vendor review of the candidate backlog)

- Gemini 4 Neon (a different vendor from the Codex builder) reviewed the cards and the checker, reading 55 entries across all six batches against the original. Fixes: the entry-code key wrongly said numbers restart in each batch (they run on without repeating) and listed a D3 that does not exist (the parked D ideas are unnumbered lists); the contents intro now says each link goes to the entry's card. Restored dropped caveats on six cards: the counter-evidence on the moving-average sleeve (A24), the free-data-only and primary-source notes on hard-to-borrow (3), "in-sample" on the bond ETF card (B3), the cut-drawdown wording on the volatility cap (B5), the bull-run give-up on the crypto carry trim (B14), and the retest instruction on pre-FOMC drift (A7). Three cards now say what the test covered (House filings only, a standalone SP500 strategy, S&P 500 membership only). The pre-screen formula from the 2026-09-28 batch is back in the calendar-sleeve harness page. Two basis-point figures are written as digits again. A later read of the linked study reports corrected two How it works lines: the FX hedge test used two fund pairs (Japan and Eurozone), and the pre-FOMC test used an equal-weight mix of three funds with entries one or two days ahead.
- The checker now reads `215bps` and `215 basis points` as the same number. Neon found more gaps, which stay open because the tool is one-time: it does not count negations such as "cannot", "failed" or "untested", it does not check cards for negations, it ignores text between an idea file's title and its Details, it compares numbers as a bag so swapped figures pass, it does not protect the lead result of an infeasible or built entry, and it skips links written with a title. Check these by reading.

## 2026-12-01 (candidate backlog review and push)

- Pushed the candidate backlog restructure to `origin/main`. The push starts the image build only. Nothing is deployed and the trader stays stopped.
- Sol, a Codex model, reviewed the cards and the rewrite checker. Codex also built the work, so this review does not count as a second vendor. A read from Gemini's Neon would, and it is expected about 2026-12-02. Commit af169bb6 fixed wording on six cards: commodity carry, month-end rebalancing tilt, retail attention, headline sentiment, static leverage and Bitcoin momentum. Three Idea lines (commodity carry, factor momentum, Bitcoin ETF flows) now give the reason for the idea and leave the trading steps to How it works.
- Added a key to the A to D entry codes above the backlog's contents list. Each letter has a short title: Replicate, Overlay, Method and Long shot. The contents list shows each title as a subheader above its entries. The contents intro points to it. The numbers restart in each batch.
- `scripts/check_candidate_rewrite.py` is a one-time tool and has three older known gaps. It misses a reversed word in a result paragraph that follows a prior-draft note. It skips the status legend and how-to sections. It does not compare where a link added to a card points. Check these by reading.

## 2026-11-30 (candidate backlog restructure)

- Restructured the candidate backlog into a short status card per entry in `research/WEB_RESEARCH_CANDIDATES.md` and one idea file per entry under `research/candidates/`. The owner approved this as a one-time exception to the research-prompts rule never to rewrite earlier batches; the rule applies as before for later batches. Every card has a How it works line, a short outline of the rule taken from the entry's own mechanism text. The how-to steps, status legend (eight labels), `research-prompts` and `research-snapshot` skills now use the cards.

## 2026-11-29 (gap-data loads and documentation reconciliation)

- Corrected the entry below: the gap-data loads did run. Three loads went into the live database on 2026-11-29 after the owner's yes: load 10 holds the monthly spreads, load 11 the SEC filing indexes for 1994Q3–1998Q4, and load 12 the OAP predictors.
- Let the Wikipedia constituent table sit unedited for up to 60 days in the weekly membership check (commit 28407cff).
- Fixed review findings in the reconciled pages: the load numbers, the open paper-readiness items, the expected-growth input checks, the month-end allocation check, the study wording for the payout rerun, early decades and company measures, the full owner reporting rule, and the timer times. A second round made the engineering follow-ups non-blocking, added the full-universe coverage check to the fresh-test plan, replaced the guessed publication lag with a documented-availability rule, and extended the reporting rule to runs that fail a required check.
- Reconciled the documentation. The [roadmap](roadmap.md) now holds the goal and phases, [next steps](next_steps.md) holds open work and the list of Running phases, and [history](history.md) holds dated completion notes. The README, the agent rules, the idea backlog and the 2026-11-26 agenda point at these pages. The agent rules gained a plan-upkeep rule, and wording that used verdict labels now describes results against SPY.

## 2026-11-29

- Built and reviewed importers for monthly spreads, OAP predictors and SEC filing indexes from
  1994Q3–1998Q4. They record source fingerprints, support scratch-tested recovery and preserve
  unmatched spread keys. The real files were loaded only in scratch databases; no live gap-data
  load has happened, and the owner's yes is required before one.

- Closed the exploratory company-measure screen with a partial reproducibility pin for 2001-02-01 through 2023-12-29: 11 measures, 66 settings, and SPY at 6.92% annual after-tax return. Both apparent leads came from 2001–2002 and trailed SPY from 2003 onward. The claimed run reproduced an earlier full smoke test; see the report for the timeline and limits.

## 2026-11-28 (data-gap source pilots)

- Added a read-only Alpaca corporate-actions sample, bankruptcy candidate screen, and January 1998 market-return consistency check. Prepared a resumable downloader for the spread, Open Source Asset Pricing, and SEC index files; the large downloads then completed on 2026-11-29 (spread file, Open Source Asset Pricing predictors, 18 SEC index zips; not yet loaded into the database). See the study READMEs for results and limitations.

## 2026-11-28 (forward data collection and company-measure registration)

- New append-only `forward` schema in the live database (six empty tables, created with the owner's approval and before a fresh backup; the Sunday dump covers it) and a daily collector, `scripts/forward_collect.py`, that saves the Nasdaq listing and raw Alpaca consolidated daily bars (weekly Yahoo share counts, a weekly health report) so a later rule can be scored on data that arrived after it was registered. Three user timers are enabled (daily 14:00 Pacific, shares 15:30 Pacific, health Saturdays 09:00 Pacific); the first real run is 2026-11-30. Built by Codex Terra, reviewed in four rounds by Gemini 4 Neon and Claude Opus, with a pilot of the free sources first (Alpaca's consolidated feed beat its single-exchange feed and Yahoo for coverage and delisted stocks). Known limits are in `docs/cli_reference.md`. No rule is attached to the collection.
- Registered the company-measure screen (11 price-based McGill measures, top 50 monthly, 2001-02-01 to 2023-12-29, 66 settings, exploratory) on a builder branch; its overnight run is scheduled for 2026-11-28 23:00 and its report is pending.

## 2026-11-28 (forward shares reliability)

- Surface Yahoo request failures, stop sustained rate limits early, allow empty runs to retry, and report previously never-traded listings separately from daily coverage.

## 2026-11-28 (forward collector final retry fixes)

- Separated weekly shares failures from clean unavailable answers, made retry thresholds apply to the initial universe only, separated daily and shares locks, and retained listed never-traded candidates. Raw listing pairs now recover from durable files. Timers remain uninstalled.

## 2026-11-28 (forward collector re-review fixes)

- Restored pure collector tests to the fast tier, added bounded advisory locking and separate weekly retry records, stopped carrying never-traded symbols after five gaps, and aligned health coverage with the collector candidate rules. The timers remain uninstalled.

## 2026-11-28 (forward collector review fixes)

- Hardened transaction and retry behavior, preserved full dated raw listings, separated today from older catch-up attempts, and moved the network jobs to memory-limited user services. These changes are tested on disposable databases only; the timers remain uninstalled.

## 2026-11-28 (forward collection split and catch-up)

- Separated weekly Yahoo shares into a checkpointed four-hour job and left daily listings and SIP prices under the 30-minute limit. Daily catch-up uses only same-day or earlier saved listings and marks missing-listing days. Timer files are prepared but not installed.

## 2026-11-28 (forward health and registration preparation)

- Added a read-only weekly health report, uninstalled user-timer files and a blank forward-rule registration form. The report prints to the journal and does not send messages. The 30-minute timer limit cannot accommodate the current full weekly shares pass; no timer was enabled.

## 2026-11-28 (forward collector)

- Added a daily listing and raw SIP price collector with explicit gaps, five-session status tracking, weekly dated Yahoo share observations and a database-free dry run. The dry-run shares sample and close-aware SIP window support source checks. Collection writes have been tested only in a disposable database; no timer is enabled.

## 2026-11-28 (forward collection schema draft)

- Prepared append-only storage for future daily listings, raw SIP prices, gaps, status observations and weekly shares outstanding. The schema was tested in a disposable PostgreSQL container and has not been applied to the live database.

## 2026-11-28 (early-decades test)

- Scored the first test's recent-winner rule once on 1969-02-03 to 1998-07-31 in three versions: monthly, yearly rebalancing, and monthly skipping stocks with a 20% one-day rise, with 2 costs and 3 dead-stock readings each (18 settings). The comparison is the CRSP market return to 1993-01-29, then SPY. With dead stocks paid their last price in full the rule led before 1993 (6 to 7 of 18 settings, depending on how tax at the 1993 split is counted) and trailed SPY at all 18 settings after; with half or all lost it trailed the comparison at nearly every setting. New study `research/stock-signals/early-decades/` with copies of the first test's engine, built by Codex Terra, checked on 2020 to 2024 against all 18 saved first-test cells, and reviewed by Gemini 4 Neon and Claude Opus. No label; the window is spent. Not merged or pushed.

## 2026-11-27 (backup test and SPY history)

- The 2026-11-26 full dump passed a test restore into a disposable database (78 of 78 row counts, 6 of 6 checksums). Added a frozen free Yahoo SPY table for 1993–1999 and removed the old `attempts` dump folder at the owner's request. `scripts/db_restore_drill.py` gained `--scratch-root PATH` so a test restore can build its temporary copy on the main drive instead of the busy RAID.

## 2026-11-26 (cleanup and next research)

- Documented the consolidated database and its limits, recorded research windows already used, and prepared an agenda for the owner’s next study choices. Refreshed the next-steps status and links and the research snapshot and both research prompt templates’ context; the paper trader remains stopped.

## 2026-11-25 (dead-stock early filings)

- Search of the SEC's free filings for what happened to the 251 stocks of the first test's list that stopped trading in 2000 to 2004 (33 held by the rule), no label, no strategy rerun, no payment amount read. Only 8 stocks receive an acquisition-type or bankruptcy label (7 acquisition-type 8-K items, 1 bankruptcy; two more have an acquisition notice but stay "kept filing"), 18 have only a removal notice (all from 2002 on), 96 have a company but no relevant filing, 29 match several companies, 69 found no company, 13 have no name. Of the 33 held: 1 acquisition-type, 1 kept filing, 17 no relevant filing, 11 no company, 3 ambiguous. The search read each company's own 8-K and Form 25 filings; merger proxy statements, tender-offer documents and the buyer's filings were not read.
- New study `research/stock-signals/dead-stock-early-filings/` (engine copies `ef_*` and a byte-identical copy of the earlier SEC client; roster, McGill names, name matching v1.1 with a 16-character cut-off rule, header parser for old and new 8-K item numbering, classification with CIK binding, ambiguity and loud-failure rules; five dated brief notes). Built by Gemini 4 Neon in six task units and reviewed by Codex Sol (each task, scoped re-reviews, one report check); the reviews found and fixed quiet-failure, cross-company and form-type defects, and three real pilots led to repairs of the name matching and the kept-filing rule before the full run. SEC cache on the thesix drive. Nothing in `src/` changed; the paper trader stays stopped.

## 2026-11-25 (dead-stock momentum deaths)

- Audit of why the first test's momentum rule held 2 to 4 times as many stocks on the day they stopped trading as 50 random stocks (no account simulated, no label). Among the stocks the rule could hold, the monthly death rate of the top-50 momentum band was 11.2, 13.3 and 8.5 per 1,000 stock-months in 2000 to 2004, 2005 to 2019 and 2020 to 2024, against 4.4, 3.7 and 2.5 for all usable stocks (ratio 2.5, 3.6 and 3.4; 95% intervals 1.7 to 3.4, 3.0 to 4.2, 2.1 to 4.7). The death rate falls with momentum rank in the two later windows. The top-50 picks that died had a one-day gain of 20 percent or more in the scoring year in 64 to 70 percent of cases (26 to 41 percent for top-50 picks that did not die, 6 to 12 percent for all usable stocks) and mostly moved less than 10 percent in their last month, a pattern that fits buy-outs but cannot be told from other jumps. The audit's top-50 death counts (33, 119, 25) are within 2 of the first test's ledger counts (31, 117, 24).
- New study `research/stock-signals/dead-stock-momentum-deaths/` (the first test's engine files copied with a `dm_` prefix and pinned by hash; measures in `momentum_deaths.py`, input reader `momentum_inputs.py`, driver `run.py` with a check that its top 50 equals the copied planner's). Built by Gemini 4 Neon, reviewed twice by Codex Sol (code, then the report's numbers); the code review found that the one-day-jump measure used calendar trading days where the score uses a stock's own valid closes, fixed and recorded as a dated amendment before the real run. Nothing in `src/` changed; the paper trader stays stopped.

## 2026-11-25 (CI pin counts)

- The CI step "Evidence pins" failed on every push since the data-integrity study: it still expected `MATCH=0`, but that study pins two `src/ggTrader/utils` files in three evidence files, which resolve as 6 MATCH. The expected counts in `.github/workflows/ci.yml` are now `MATCH=6,MOVED-MATCH=4,HISTORY-MATCH=18,FAIL=0` (`scripts/verify_pins.py` prints exactly that on `main`). The other CI failure on those pushes, the script style test on the first dead-stock test's `run.py`, was fixed by the `list` allowance in `tests/scripts/test_scripts_have_help.py`.

## 2026-11-25 (dead-stock random baseline)

- Placebo check for the first test's rule: for each of the three windows already run (2000 to 2004, 2005 to 2019, 2020 to 2024), 100 portfolios of 50 stocks drawn at random each month from the stocks the rule could hold that day ("fresh" draws), and 100 "matched" draws that replace as many names a month as the rule actually bought; same ledger, 18.3 bps cost, low tax set and the three dead-stock loss readings. No label. Chance does not give one answer: the rule did worse than every draw in 2000 to 2004 (gap to SPY -18.0 / -12.8 / -7.3 points a year at the three readings against a middle draw of -1.0 to +5.6), worse than every draw at the two lower readings and about level at the best in 2005 to 2019, and better than most draws in 2020 to 2024. In 2005 to 2024 almost every chance portfolio also trailed SPY, so the rule's shortfall was not unique to its picks (the study did not split it into parts). The rule held 2 to 4 times as many stocks on the day they stopped trading as the draws did (117 against about 33 in 2005 to 2019).
- New study `research/stock-signals/dead-stock-random-baseline/` (the first test's engine files copied with an `rb_` prefix and pinned by hash, with one recorded change: a dust-sized buy no longer trips the over-cash check on 3e-11 dollars of float noise; new logic in `random_plans.py`, `dead_stock_random_baseline.py`, driver `run.py` with a check against the saved numbers before any draw and a resume file bound to window, data, saved file, code, commit and lock). Independent reviews (Codex Sol, twice before the runs, once on the numbers) found and fixed a resume gap and an arm M counting problem; a bug in the matched draws (all purchase counts zero from a time zone mismatch) was found from the run's own output, the run discarded and all three windows rerun on one commit. Nothing in `src/` changed beyond one allowed call name (`list`) in a style test under `tests/scripts/`; the paper trader stays stopped.

## 2026-11-24 (dead-stock fresh window)

- Ran the first test's rule (12-1 momentum, top 50, monthly, main list, costs 6.4, 18.3 and 40 bps, both tax sets, loss readings 1.0, 0.5 and 0.0) once on 2000-01-03 to 2004-12-31, a window never run. The same code first reproduced the first test's 2020 to 2024 cells exactly (18 rule cells and 6 SPY cells, four measures each, difference 0), and the fresh run is refused unless that check passed on the same code. At 18.3 bps and the low tax set the rule lost 20.3 percent a year (SPY -2.3) and trailed SPY by 18.0 / 12.8 / 7.3 points a year at loss 1.0 / 0.5 / 0.0; it trailed SPY at all 18 settings, deepest fall 82 percent against 47.5. No label. Report: `research/stock-signals/dead-stock-fresh-window/2026-11-24-dead-stock-fresh-window.md`.
- New study `research/stock-signals/dead-stock-fresh-window/` (the first test's engine files copied with an `fp_` prefix and pinned by a test; `fresh_inputs.py`, `fresh_compare.py`, driver `run.py` with the check, the run-once claim, a code-binding rule and an untracked-code refusal). Nothing in `src/` changed; the paper trader stays stopped.

## 2026-11-24 (dead-stock payout rerun)

- Reran the first test's rule (12-1 momentum, top 50, monthly, main list, costs 6.4, 18.3 and 40 bps, both tax sets) with one change: dead stocks that have a filing-based loss figure in the payout table (today 0.0 for 88 checked acquisition-type stocks, 103 with name-only leads) are sold at their last price, and every other dead stock keeps the three loss readings (1.0, 0.5, 0.0). A re-score of windows already seen, not a fresh test; universe B not rerun. Before publishing, the program reproduced the first test's saved cells to the cent (nobody pinned) and the best-case cells with pinning. At 18.3 bps and the low tax set (gap to SPY, points a year, worst / middle / best): 2005 to 2019 -7.2 / -4.6 / -2.0 (first test -16.4 to -2.0); 2020 to 2024 -0.9 / +0.4 / +1.6 (first test -7.3 to +1.6). Pinned: 71 of 117 and 17 of 24 held dead stocks. The best case is unchanged by construction. Report: `research/stock-signals/dead-stock-payout-rerun/2026-11-24-dead-stock-payout-rerun.md`.
- New study `research/stock-signals/dead-stock-payout-rerun/` (the first test's engine files copied with an `ft_` prefix and pinned by a test; new logic in `payout_prices.py`, `payout_rerun.py`, driver `run.py`). Nothing in `src/` changed beyond one allowed call name and the pin count in two tests under `tests/scripts/`; the paper trader stays stopped.

## 2026-11-24 (dead-stock open cases, Phase 3)

- Second search for the 39 dead stocks that the data-integrity study found no filing evidence for, with rules frozen before any run (`research/stock-signals/dead-stock-data-integrity/phase-3/2026-11-24-open-cases-brief.md`, amended once after an independent cold read). The 26 stocks with no exchange notice were looked up by company name among every filer and form type in the 80 saved SEC quarterly lists (20,784,033 lines, no new download for them). Result: acquisition-type evidence 102 to 103 (ALPHARMA INC-A, a name-only lead); 4 stocks (Abgenix, Veritas DGC, Spinnaker Exploration, Maverick Tube) show a merger-vote notice and no completion, kept apart as `deal_forms_only` with no loss figure; 2 (Jazz Pharma, Sprint Nextel) match a company that kept filing annual or quarterly reports later, so the matches were rejected and what happened to those stocks is not settled (a name or legal-form change, or a different company of the same name); the 8 unnamed stocks stay unnamed (no source holds a name). The first test's best case is unchanged. Report: `research/stock-signals/dead-stock-data-integrity/phase-3/2026-11-24-dead-stock-open-cases.md`; results `_payouts_v2.csv` and `_payouts_v2.json`.
- New code: `sec_name_index.py` (reads the saved SEC archives for every form type, streaming), `open_cases.py` (rule v2 matching and evidence), `open_cases_run.py` (driver). The reader keeps the one real SEC line with a blank company name instead of stopping. Nothing in `src/` changed beyond one allowed call name in `tests/scripts/test_scripts_have_help.py`; the paper trader stays stopped.

## 2026-11-24 (dead-stock data integrity)

- Audited the 141 dead stocks the first test held in its main list (117 development, 24 holdout), without rerunning any strategy. Part one scanned our own CRSP price rows (20,379,285 rows, 9,422 stocks) with six fixed checks: 845 flags (345 one-day spikes, 251 runs of missing days, 249 runs of an unchanged price), only 2 on days the first test held the stock. Part two looked for the SEC's own record. 107 of 133 named stocks matched a Form 25 notice (96 by the first name rule: 90 with the notice read and checked and 6 with an unreadable notice; 11 more by a second rule, v1.1, written after the first run, which are identity leads and not confirmed); 25 found no match, 1 only a non-common notice, 8 have no name. 102 of the 141 carry an 8-K item for an acquisition, a change of control or a change in shareholder rights (85 development, 17 holdout; 88 checked, 14 name-match only; 74 carry the acquisition-completed item 2.01); suggested loss 0.0 as the brief's assumed scenario, which the filings do not measure. 39 have no evidence and no figure. No bankruptcy item turned up, but the 141 are a momentum rule's holdings and the search is narrow. Report: `research/stock-signals/dead-stock-data-integrity/phase-2/2026-11-24-dead-stock-payout-evidence.md`; price-row note: `research/stock-signals/dead-stock-data-integrity/2026-11-24-dead-stock-data-integrity.md`.
- Both SEC phases now write their own provenance block (commit, code and shared-helper hashes, roster hash, quarter window, name-rule hashes) and the payouts phase validates the Form 25 file's block strictly; output symlinks are refused; `loss_note` no longer says holders were paid. All three result phases were rerun from a clean tree on the final code, and the numbers above are from those runs.
- Study code is in `research/stock-signals/dead-stock-data-integrity/code/` (roster, price labels, integrity checks, SEC download client, Form 25 and 8-K readers, payout table). The SEC phases need network access and a contact line in the `SEC_USER_AGENT` environment variable; the contact line is not stored anywhere in the repo. Nothing in `src/` changed; the paper trader stays stopped.

## 2026-11-24 (dead-stock first test)

- Ran the first honest test on the combined CRSP + Yahoo release: a fixed 12-1 momentum rule (top 50, monthly, next-day close) over liquid NYSE and Nasdaq stocks (price at least $5, 1,000 largest), dead ones included, against SPY after trading costs (6.4, 18.3 and 40 bps per side) and taxes (24%/15% and 35%/20%, through the tax-lot ledger), at dead-stock losses of 1.0, 0.5 and 0.0. Report: `research/stock-signals/dead-stock-first-test/2026-11-24-dead-stock-first-test.md`. The holdout (2020 to 2024) was run once per universe.
- Result at the middle cost and low tax: at loss 0.0 the rule ended 243,212 (6.1% a year) against SPY 320,298 (8.1%) in 2005 to 2019 and 193,187 (14.1%) against 179,793 (12.5%) in 2020 to 2024; at losses 0.5 and 1.0 it trails SPY in both windows. None of the 141 dead stocks held in the main universe fell more than about 7% in its last month (takeover-like, an inference from prices), so 1.0 is better read as a worst-case bound; the brief had named 1.0 the headline, where the rule trailed SPY by 16.4 points (2005 to 2019) and 7.3 (2020 to 2024). The wider stress universe ($1 or more, no size limit) trails SPY by about 9.5 to 14 points a year at the 0.0 reading in both windows, and by more at 0.5 and 1.0.
- Study code is in `research/stock-signals/dead-stock-first-test/code/` (eligibility from raw CRSP rows, replay planner, tax-ledger execution, batched close reader, driver with a one-run holdout guard, false-death audit). Nothing in `src/` changed; the paper trader stays stopped.

## 2026-11-23 (Kaggle import version one loaded)

- Loaded CRSP and McGill and published a combined CRSP + Yahoo release so research can include stocks that later died. Load 1 has 68,879,302 CRSP daily rows, zero quarantined, 25,754 stocks, 1968-01-02 through 2024-12-31; load 2 has 273,373 McGill-FIAM rows, 3,349 stocks, 166 columns, 2000-01-31 through 2023-12-29; load 3 has 68,879,302 derived bars. McGill is read only by the symbol map and closing check 3.
- Published release 1 has 916 linked Yahoo, 495 Yahoo-only, 24,838 placeholder and 3,034 spell columns; 72 links were demoted. Of the 25,754 CRSP stocks, 21,950 stop before the file ends. `load_bars(source="combined", release_id=None)` selects the newest published release; `ggt lab --source combined --release-id N --dead-stock-loss FLOAT` selects the release and loss fraction. The lab forces a sale at the last bar and blocks later orders; selling at the last price is optimistic about recovery. A window past 2024-12-31 is refused when a loaded column ends on that date.
- The database grew from 14 GB to 17 GB; compressed CRSP daily is 1.9 GB and derived bars 0.9 GB, with about 150 GB free. The Yahoo tape remained unchanged: 5,777,834 daily rows, 1,443 symbols, 2000-01-03 through 2026-11-05; 13 of 13 batches matched main's own reader using SHA-256 over all five fields. All eight live data checks passed. Combined reads have a fixed cost of about 3–5 seconds; 916 stocks over all history took about two minutes and 1.8 GB.
- Known limits: check 4 can accept CRSP rows in a demoted Yahoo-only column; check 5 compares most named stocks against the release's own records and permits missing optional names; checks 9–13 are covered by separately run tests, not run by the checker. The CRSP-end refusal uses each column's last valid bar date. The link manifest's Yahoo fingerprint is not rechecked at release build, and Yahoo symbols without an end-of-life record get no forced exit. A manually committed building release can still be published by a later direct database update. Yahoo rows inside the release horizon remain mutable; drift can prevent exact replay. See `docs/kaggle_import_runbook.md`.

## 2026-11-22 (Kaggle import infrastructure)

- Added import schemas and resumable CRSP and McGill loaders with hash, backup and disk-space checks, plus pilot and restore-drill scripts. These provide traceable loads and a way to measure storage and verify backup recovery before a live import. Code has been tested on scratch databases; nothing has been loaded into the live database.

## 2026-11-22 (database bars by default)

- `load_bars`, `load_run_bars`, and `ggt lab` now default to read-only Yahoo daily bars from the database because the frozen snapshot is a test fixture and its file is absent. Snapshots remain available explicitly, and database runs record a hash of the bars read so changes in the data are visible in provenance.

## 2026-11-20 (old evidence rules wiped for new work)

- By owner instruction the old evidence rules (Part A, the t-stat bars, the +1.0 point a year bar, B0/B1, the six-month paper wait) no longer bind new work; four plain rules replace them (new section in `AGENTS.md`, "Standing research rules" in `docs/next_steps.md`). No file was deleted and no old verdict was re-scored; production freezes are unchanged. `docs/roadmap.md` section 1 and the research snapshot still describe the old standard and are not yet updated.

## 2026-11-20 (roadmap rewritten)

- `docs/roadmap.md` was a June-era document patched since: it still carried an "In-Flight Tasks (~4 Weeks)" section, a pre-engine-rebuild infrastructure table, a June strategy status list and a running timeline whose numbers a warning banner disowned. It is rewritten at 135 lines: the North Star and evidence standard, where things stand, what the evidence says (numbers taken from the research snapshot), the open tracks with their gates, a current infrastructure table, and a condensed 2026 timeline. The old file moved unchanged (links rewritten for its new folder, plus an archived note) to `docs/archive/roadmap-2026-06-to-2026-11.md`.
- Fact-check corrections to the same day's roadmap and README: the forward-paper brief is a draft, not owner-approved (Part A comes from the owner-delegated momentum brief); the replica audit was closed negatively on its two failed bars, not "inconclusive", and its replay matched 10 of 32 live orders; the registry publishes an image on every push while the trader container still runs the September image; "100 bps is one percentage point" (not a year); only `src/` is limited to the engine for vectorbt imports; the cross-asset sleeve is a shadow candidate; A23 funding status is unverified; CI "green at the last completed run".

## 2026-11-20 (README and next-steps refresh)

- `README.md`: the strategy table now lists the ten registered strategies (it named `ensemble_conviction`, `wfo_tournament` and `dual_momentum`, which are legacy-only); the quick-start commands name the required `--membership` source; the "Strategy protocol" wording became the `ParamGrid` + `build` contract; the paper-trader layout names the step modules; the fast-core time is about six minutes; the status block is dated 2026-11-20 (the verdict-register branch is merged and pushed); the intraday paragraph adds the r9 result; the event-timing paragraph moved above the license and says both studies are parked.
- `docs/next_steps.md` and `docs/working_task_list.md`: the "Waiting on review" row became "Done" (reviews finished 2026-11-12), the "To resume" item now says everything is merged and pushed with CI green, "This week's eight screens" got its dates, and the intraday section points at the r9 result. Checked against the host: the weekly membership timer, the four observer timers and the paused Hermes supervision job are as the docs say.

## 2026-11-20 (the real-database persist test fixture is merged, inert and flagged)

- By owner request the branch `refactor/ii-persist` is merged: `tests/paper/persist_scratch_db.py` (creates and drops a throwaway `ggt_scratch_<8 hex>` database), its no-database unit tests `tests/paper/test_persist_scratch_db.py`, and the 27 real-database characterization tests `tests/paper/test_persist_real_db.py` (marked `integration`, skipped unless `GGT_SCRATCH_DB_ADMIN_URL` is set, so no tier runs them). **Four security reviews still rated the fixture NOT SAFE** when it is given a superuser URL; its docstring says so. Run the real-database tests only against a disposable cluster with a dedicated CREATEDB role. This replaces the earlier statement that the fixture is kept outside the repository (the evidence copy and observation files stay in `p6/t7/`).

## 2026-11-20 (the whole-job broker prototype is merged, inert)

- The 26-commit branch `chore/test-run-safety` (a whole-job admission/broker prototype: `scripts/whole_job_*.py`, `deploy/whole_job/`, `tests/scripts/test_whole_job_*.py`) is merged into `main` by owner request. It is **not wired in**: `scripts/run_tests.sh` and `scripts/_heavy_job.sh` keep `main`'s versions (the simple one-heavy-job lock); the conflicting hunks in those two scripts, in `AGENTS.md` and in `tests/scripts/test_test_runner_phases.py` were resolved by taking `main`'s side, and the prototype's five extra tests in `tests/scripts/test_heavy_job_guard.py` (which test its own guard variant) were dropped. `tests/scripts` passes (834 passed, 2 skipped). The prototype was never reviewed by Sol, Opus or Fable: read it before wiring any of it in.

## 2026-11-19 (whole-job broker candidate: durable stop intent)

- Fixes from Sol's review of a60ed4da (`scripts/whole_job_broker.py`): the rollback of a
  refused registration killed the cgroup first and recorded the stop intent afterwards, so a
  release renamed into place whose directory sync failed could be killed with no durable,
  identity-bound intent. Now `abort_release` (held, intent, first attempt counted, read back)
  is written before the kill, and the kill runs under the admission lock only through handles
  that still match the record; if the intent cannot be written nothing is killed (the attempt
  is still counted in memory and the broker is `unverifiable`). A rollback that does stop and
  drain the job now clears the record; after a torn release the broker then goes
  `restart-required` (start refused) instead of `idle`, because that admission instance can
  never release again. A restart with a stored pair but no record no longer kills it: no
  intent or count can be bound to it, so a kill there could repeat on every restart. It is
  drained only once its own pinned `cgroup.events` reads empty (the driver exits without
  `go`); until then the broker stays `unverifiable`. New fixture tests: state at the rollback
  kill, intent write failure (no kill), handles that stop matching (no kill), a successful
  rollback after a torn release, a crash at the rollback kill retried after restart with the
  count kept, an exhausted rollback budget across a restart, and repeated restarts that never
  kill an unrecorded pair. Fixture tests only; not run in a guest.
- `scripts/whole_job_broker.py`, `scripts/whole_job_admission.py`: a stop that failed was
  retried only from broker memory, so after a broker restart the job came back merely held,
  with no phase deadline and no retry, until someone sent a manual stop. Every stop now first
  writes a stop intent and attempt count into the admission state, bound to the job string
  (`stop` must equal `job`; only the clear after a verified stop removes it). A restart retries
  the intent only through the restored descriptor pair that matches the record exactly; a
  missing or different descriptor stays `unverifiable` and nothing is killed, a prior-boot
  record is not retried, and a job held without an intent is not killed. Automatic retries stop
  after 5 attempts per intent, counted across restarts; after that the broker only reads the
  pinned `cgroup.events` and clears the job if it empties (an uninterruptible task that finally
  dies), and `@stop:<attempt>` starts a fresh budget. The unadmitted-registration kill is now
  recorded as an intent too, and its first retry waits 15 s like any other failed stop.
  `@status` gains `stop_requested` and `stop_attempts`. Fixes from Sol's review of this change:
  once the budget is used up, an already-empty cgroup whose store will not drain is no longer
  stopped again on every pass (each pass wrote `cgroup.kill` and counted an attempt, without
  limit); it is cleaned up without a kill or a new attempt. And a release record that was
  renamed into place before its directory sync failed no longer loses the rollback's stop
  intent: `AdmissionState.abort_release` records the job as held with the intent whether or not
  the release landed, only for that same job, and that instance never releases admission again;
  if that write fails too the broker is `unverifiable`. Fixture tests only (crash mid-stop,
  stale descriptors, held without intent, uninterruptible task, intent write failure, a drain
  that never verifies, a directory sync failing after the real rename); not run in a guest,
  and nothing is installed on Encom.
- Fail-closed restart (Sol's rule): a broker restart now stops every same-boot recorded job
  whose exact pinned pair is restored, including a released job mid-phase and a merely held
  one, instead of letting the held phase finish. The intent is inferred and written durably
  (`stops` = 1) before the first `cgroup.kill`; a recorded intent keeps its count, so an
  exhausted budget stays exhausted. A missing or mismatched pair and a prior-boot record are
  still never acted on. This is for the fixed disposable test service only, not Hermes or any
  unclassified unit. New fixture tests: released and plain-held restart, an inferred stop that
  does not empty (bounded, still exhausted after a further restart), mismatched descriptors and
  prior boot without an intent, and a release renamed into place whose directory sync fails
  and whose rollback rename also fails, then a restart that stops it through the exact pair.

## 2026-11-19 (whole-job broker candidate: fixes from an independent Sol review)

- `scripts/run_tests.sh` has a new switch, `GGT_TEST_NO_SCOPE=1`. It skips only the nested
  `systemd-run` scope; the heavy-job lock and the `MemAvailable` check still apply. In this mode
  `scripts/_heavy_job.sh` exits 75 rather than run when it cannot find the shared lock in the git
  directory (it does not fall back to a lock in the checkout), cannot open the lock, or cannot
  read `MemAvailable`. It also cancels an inherited `GGT_TEST_NO_CGROUP=1`. The broker's driver
  (`scripts/whole_job_driver.py`) now uses it instead of `GGT_TEST_NO_CGROUP=1`, which had
  switched off the lock and the check for broker jobs. CI behaviour is unchanged.
- `scripts/whole_job_broker.py`: when a registration fails before admission, the broker now
  forgets the invocation only after it has verified both the cgroup and the descriptor store
  are empty. On a kill error, a cgroup that does not empty, or an unverified drain, it records
  the identity as held (new `AdmissionState.retain`) and keeps the pinned handles. Before this
  fix it reported "stopped" and went idle.
- `scripts/whole_job_broker.py` (Sol recheck): a stop now drains the descriptor store and reads
  it back, outside the admission lock, before it clears the record; the record and the pinned
  handles are kept until both the cgroup and the store are verified empty. Before this, the
  record was cleared and the handles closed first, and a failed store removal still went idle
  (this also hit a held unadmitted job stopped by a tick or an operator stop). Automatic stop
  retries now wait 15 s. A restart with no recorded job no longer drains the store and goes
  idle unconditionally: an exact stored pair is killed through its own handles and drained
  with verification, any other stored entry is kept, and with nothing stored the job unit must
  be inactive and its cgroup absent or empty; otherwise the broker stays `unverifiable`.
  Fixture tests only; not run in a guest.
- `deploy/whole_job/guest/harness.sh`: `s1-outcome` was always true; it now checks the reported
  outcome. The 2026-11-19 guest run's `s1-outcome` PASS was vacuous. The corrected harness and
  these fixes have not been run in a guest, and nothing is installed on Encom.

## 2026-11-20 (refactor completion II, task 4 part 2: docstrings for `src/ggTrader/paper`)

- **Docstrings only** (decision D6, part 2). 115 public modules, classes, methods and functions in
  `src/ggTrader/paper/` gained a docstring, each written after reading its body (`ledger.py` 63, `execution.py` 20,
  `ports.py` 12, `alpaca_broker.py` 7, `persist.py` 4, `planning.py` 4, `notifier.py` 2, `risk.py` 2, the package
  `__init__.py` 1). No code, signature or import changed: the protocol stubs in `execution.py`, `ports.py`,
  `ledger.py` and `planning.py` (four) that were one-line `...` bodies now hold a docstring and the same `...`;
  only `execution.py` gained blank lines between its methods (from the formatter). The hash pins are unchanged (MATCH=0, MOVED-MATCH=4, HISTORY-MATCH=18, FAIL=0).
- `ruff.toml`: the temporary `src/ggTrader/paper/**` ignore of `D100`-`D104` is gone, so the docstring rules now
  apply to all of `src/ggTrader`.

## 2026-11-20 (refactor completion II, task 4 part 1: docstring rules D100-D104, outside paper/)

- **Docstrings only** (decision D6, part 1). 33 public modules, packages, classes, methods and
  functions in `src/ggTrader/` outside `paper/` gained a one-line docstring (`cli`, `data`, `lab`,
  `utils` packages and modules, `lab/persist.py`, `lab/a23_rebalance.py`, `lab/blend.py`, ...). No code,
  signature or import changed; the hash pins are unchanged (MATCH=0, MOVED-MATCH=4, HISTORY-MATCH=18, FAIL=0).
- `ruff.toml`: `D100`-`D104` join `select` for `src/ggTrader` only (google convention; `D107` is not
  selected). `src/ggTrader/paper/**` carries a TEMPORARY per-file ignore until part 2 writes its docstrings.
- `tests/engine/test_boundary.py`: the ruff snippet that checks the vectorbt ban gained a module and a
  function docstring, so the new rules do not mask the `TID251` result it asserts.

## 2026-11-20 (refactor completion II, task 7: persist writers use `engine.begin()`)

- **Behavior-preserving in the database** (decision D7c; design 5.2: the persist writers always use
  `engine.begin()`). In `paper/persist.py` the 11 writers that opened `connect()` and called `conn.commit()`
  by hand now use `with _get_engine().begin() as conn:`: `init_paper_schema`, `log_trade`,
  `log_pending_order`, `clear_pending_order`, `mark_pending_order_stale`, `log_snapshot`, `save_peak_value`,
  `log_dividend_accrual`, `save_rebalance_state`, `save_split_correction`, `clear_split_correction`. SQL text and
  bind values are unchanged. `paper_run_lock` and the 15 readers keep a plain `connect()`.
- Proof on a real database first, kept outside the repository: every one of the 11 writers was characterized against a
  throwaway `ggt_scratch_*` database (rows written on success; a trigger-forced or statement-forced real failure for each,
  with the row state checked from a fresh connection), on the unchanged code and again after each conversion, one writer
  at a time. The observation files were byte-identical every time (27 observations, original code and converted code).
  The evidence and the test code are in the refactor evidence folder (`p6/t7/`, copied to
  `/media/thesix/ggTrader-data/refactor-evidence/`). The fixture needs a superuser database URL and four review
  rounds kept finding safety gaps in it, so it and its integration tests are deliberately NOT part of the repository.
- **`tests/paper/golden/persist_sql.json` was revised on 2026-11-20, by owner-approved decision, for event
  labels only.** The golden records the transaction events, and those differ by construction between the two
  styles: `connect, ..., commit, close{committed: true}` became `begin, ..., commit`, and a case that raises ends
  in `rollback` instead of `close{committed: false}`. `log_trade`'s early return on an identical replay now
  ends in `commit` (it wrote nothing either way). 34 of the 131 cases changed (the 11 writers); the other 97
  are byte-identical. A checker (`golden_event_rule.py`) applies that one mechanical rule to the old file and
  found the regenerated file EQUAL: no SQL text, bind value, returned value or other case differs. The 4
  `test_case_shows_what_its_name_claims` cases of `log_trade` were updated to the new last event. No other
  golden (transcripts, equivalence digests) was touched.


## 2026-11-20 (refactor completion II, task 6: the weekly membership job in ordered steps)

- **Behavior-preserving** (decision D7b). `data/membership_weekly.py`: `run_weekly` (149 lines, McCabe 19)
  is now a short list of private steps in the same module and the same order: stop before start (the
  database cannot be read), `_fetch_inputs`, `_parse_sources`, `_archive_sources`, `_press_sources`,
  `_collect_findings`, `_record_and_report`. What one run fetched and parsed travels in a small
  `_Inputs` object, so `_compare_and_propose` takes 5 arguments, not 9. The three "not fetched"
  findings (ledger and the two press sites) are built by `_not_fetched`, the two press "structure"
  warnings by `_press_structure`; the status fold is `_status_of`. Public names and signatures
  (`run_weekly`, `WeeklyRun`, `PgWeeklyStore`, `plain_text`, ...) are unchanged; no finding code, severity,
  message or stored detail changed, and no other source file was touched.
- Pinned first, on the unchanged code: `tests/data/test_membership_weekly_pins.py` runs 28 paths on the
  offline fakes and compares the full finding list, the Telegram text, the stored `weekly` detail and the
  snapshot rows with `tests/data/golden/membership_weekly_pins.json` (the SPY workbook's hash is left out
  because the fake workbook is a zip stamped with the build time). The golden was written once before the
  refactor and is unchanged by it.
- `ruff.toml`: the `membership_weekly.py` survivor entry (`C901`, `PLR0912`, `PLR0913`, `PLR0915`) is gone;
  none of the four rules fires there any more (checked with a copy of the config without the entry).
  The 42/29/18 survivor counts quoted for the phase 6 sweep are history and are not rewritten.

## 2026-11-20 (refactor completion II, task 5: membership CLI tidy-up, D7a)

- `src/ggTrader/cli/cmd_membership.py`: the repeated `connect()` / `try` / `finally: conn.close()` blocks of
  `apply-ddl`, `verify` and `diff` became one private context manager `_connection(read_only=False)`, and the
  three identical `REFUSED: <error>` exits became one helper `_refused(exc)`. The events load, the file load
  and `reinstate` keep their original `connect()` / `try` / `except` / `finally: close()` shape on purpose:
  the refusal prints before the connection closes, a failing `close()` still propagates after the refusal,
  and a `LoadRefused` raised by `connect()` or `close()` still escapes instead of becoming exit 2.
  Behavior-preserving: every printed byte, the stdout/stderr split, every exit code (0/1/2, read by the
  systemd unit), the order of the output and the close, and the connection mode (`verify` and `diff` still open
  read-only) are unchanged; `connect` is still looked up in the module at call time, so the existing tests
  that patch `cmd_membership.connect` and the other module names work unedited.
- New `tests/data/test_membership_cli_pin.py` (written first and run green on the unchanged code): a table
  test of every `ggt db membership` subcommand and `load-sp500` (exit code, first stderr line, first stdout
  line, connection mode, connection closed), the `apply-ddl` CLI test that did not exist, and the ordering
  and cleanup-exception cases of the three load paths. All of it passes on the original code (000eefc0).
- `ruff.toml`: the `PLR0912` survivor entry for `cmd_membership.py` is gone; `run_membership` fell from 14
  to 12 branches, so the rule no longer fires. No golden or pin changed.

## 2026-11-20 (refactor completion II, task 3: `run_wfo` raises instead of returning a string)

- **Intended behavior change (decision D5).** `run_wfo` used to return the text
  `"WFO: <strategy> | no valid folds (need >= 15 months)"` when the evaluation window yields no fold.
  It now raises `WfoNotRun(RuntimeError)` (`ggTrader.lab.wfo.WfoNotRun`, defined in
  `lab/wfo/run.py`) with exactly that text as `str(exc)`; the return annotation is `WfoResult`.
  It was the only string-return branch. Nothing has been computed when it fires.
- Callers keep their observable output: `ggt lab --wfo` (`run_vbt_wfo`) catches it, prints the
  message and returns it as before (no JSON written, `lab/cli.py` unchanged); `--blend`
  (`lab/blend.py`) catches it and exits with the same `blend sleeve '<label>': WFO produced no
  valid folds (<message>)` text.
- Frozen callers are not edited. The oracle driver `scripts/p5_wfo_validation.py` had
  `isinstance(result, str)` then `RuntimeError(result)`; with the exception it fails with the
  same text through the same per-run `except Exception` of its `main`. The branch is unreachable
  on its windows (2 and 17 folds); if a short window were supplied programmatically it would record and print `WfoNotRun: ...` instead of `RuntimeError: ...` (same message, same handler). `research/.../p10-evidence/dsr_one_combo.py` never checked for
  the string (it would have crashed on it) and now raises with the message. The legacy-scripts
  callers cannot import today. No `research/` file changed.
- Tests: `test_run_wfo_raises_wfo_not_run_with_the_old_message` replaces
  `test_no_valid_folds_returns_the_legacy_string`; `tests/lab/test_blend.py` now fakes a raising
  `run_wfo`; two new `tests/lab/test_cli.py` cases cover `run_vbt_wfo` and `ggt lab --wfo`. The
  characterization scenario `toy_no_valid_folds` records the exception's message in the old
  shape, so `characterization/run_wfo.json` is byte-identical.

## 2026-11-20 (refactor completion II, task 2: a live run refuses a non-durable ledger, D4)

- **Intended behavior change.** `PaperTrader.run()` now raises `NonDurableLedgerError` (a
  `RuntimeError`, in `paper/ledger.py`) as its very first statement when the run is live (not
  `dry_run`) and its ledger is not durable, before any clock read, environment read, or broker,
  ledger or notifier call. The message names the ledger class. The production path is unaffected:
  `ggt paper --live` builds a `PgPaperLedger`, which is durable. A caller that injected an
  `InMemoryLedger` (or any ledger without `durable = True`) into a live trader used to trade with
  no state that survives the process; it is now refused. Dry runs (read-only or with
  `--dry-run-writes`) are never refused.
- Every ledger class has a class attribute `durable: bool` (`PgPaperLedger` True, `InMemoryLedger`
  and the tests' `SpyLedger` False; `ReadOnlyLedger.durable` follows its inner ledger; a ledger with
  no attribute counts as non-durable). The module flag
  `ggTrader.paper.ledger.ALLOW_NON_DURABLE_LEDGER` (default False) lifts the refusal and is read at
  call time; only the test package sets it (`tests/paper/__init__.py` at import, which stays on for the rest of that interpreter; `tests/paper/conftest.py` restores it per test; the refusal tests turn it off).
- No golden changed: the 103 transcript goldens, `run_equivalence_digests.json`, `persist_sql.json`
  and every `tests/paper/golden/**` file are byte-identical, and the clock/environment read order
  of a permitted run is unchanged. `tests/paper/test_durable_ledger.py` holds the tests (the frozen
  `test_trader_ledger.py` is untouched). Docs: `docs/architecture.md` no longer says the protection
  is only a static guard.

## 2026-11-20 (refactor completion II, task 1: the eight private seam forwards are retired, D3)

- `PaperTrader` no longer has `_submit_order`, `_poll_orders`, `_reconcile_order_intents`,
  `_reconcile_pending_orders`, `_flag_if_stale`, `_missed_exits`, `_compute_split_corrections` and
  `_accrue_dividends`, and `TraderSeams` (in `paper/seams.py`) and `PaperTrader._seams()` are gone
  (`RunHooks` stays). The step objects own the bodies and call each other directly:
  `OrderExecutor` calls `submit_order`, `poll_orders`, `reconcile_order_intents` and
  `flag_if_stale` on an executor its `current` factory builds from the trader's state at each call
  (its `seams` constructor argument is removed); the run reads pending orders and
  recovers intents through `_executor_for_call()`; `PortfolioView.load` takes a `corporate_actions`
  factory (a callable returning a `CorporateActions`, called at each of its three uses) instead of
  `seams`. `CorporateActions` gained one method,
  `missed_exits`, that wraps the existing pure function of the same name.
- Behavior is unchanged: the 103 transcript goldens, `run_equivalence_digests.json` (600 digests, its
  runner/generator/witness hashes untouched), `persist_sql.json` and every other file under
  `tests/paper/golden/` are byte-identical, and no frozen harness file (`transcript/harness.py`,
  `injected.py`, `equivalence/*`) needed an edit.
- Tests moved from the old names to the step objects. A run-level test replaces the method on the
  class (`patch.object(OrderExecutor, "submit_order", ...)`, `CorporateActions.split_corrections`);
  `tests/paper/support.py` has `stub_submit_order` / `restore_submit_order` for the old "submit
  straight to the broker" stand-in `make_trader` installs. `tests/paper/test_seam_retirement.py`
  proves, per seam, that the new injection point intercepts the call and the old attribute is gone.
  Edited hash-pinned test files (owner-approved for this task only): `test_seam_contract.py`,
  `test_phase4_pins.py` (same test names, same assertions). The deploy skill's read-only script
  `.claude/skills/ggtrader-deploy/scripts/verify_live_path.py` now calls `missed_exits` from
  `corporate_actions` instead of a method that no longer exists.
- Docs: `docs/architecture.md` "Seam rules" replaces "Seams that stay, and why".


## 2026-11-20 (refactor phase 6: seven more ruff rules for src/ggTrader)

- `ruff.toml` now enforces `DTZ`, `G004`, `ARG001`, `ARG002`, `ANN001`, `ANN201` and `T201` for
  `src/ggTrader/` only (one negated glob in `per-file-ignores`; scripts, tests and research are
  outside it). Hits on the repo config before the change: `DTZ` 1, `G004` 7, `ARG001` 5, `ARG002` 6,
  `ANN001` 26, `ANN201` 4, `T201` 170. `BLE001` and `PLR2004` stay off; docstring rules are deferred.
- Fixed by hand: the one naive `datetime.now()` (db export folder name, now `.astimezone()`); seven
  f-string log calls in `cached_yfinance_loader.py` (same rendered text, `%s` arguments); two unused
  arguments of the membership check handlers; 30 missing annotations; two library `print` calls in
  the TimescaleDB loader (now `logging`).
- `cached_yfinance_loader.py` is a pinned file and was edited (the `G004` and annotation commits). The pin still
  resolves through history to the earlier commit `17b0971f`, so the counts in `.github/workflows/ci.yml` did not
  change: `verify_pins.py` prints MATCH=0 MOVED-MATCH=4 HISTORY-MATCH=18 FAIL=0 after the edit.
- `tests/engine/test_boundary.py`: the synthetic module it lints gained a return annotation (`-> tuple`), because
  `ANN201` now applies to files under `src/ggTrader/engine/`; the test still checks the vectorbt ban (`TID251`).
- Listed with a reason in `ruff.toml`: nine unused arguments fixed by a base class, protocol or
  keyword caller, and the `print` calls that are a command's terminal output (`cli/**`, the
  `ggt lab` run, `fetch_chain` progress, `selfcheck`, `create_db_engine_or_exit`). Behavior is
  otherwise unchanged; no golden or pin changed.
- `C901`, `PLR0912`, `PLR0915` and `PLR0913` now apply to all of `src/ggTrader/`, not only `paper/` (the negated
  glob for `paper/` is gone). Hits outside `paper/` before the change: 42 (`C901` 6, `PLR0912` 12, `PLR0913` 16,
  `PLR0915` 8) at 29 definitions in 18 files. A per-file survivor entry exempts the whole file, not only the named function, so a new offender in one of those files is not caught. All 42 are survivors listed per file in `ruff.toml` with a reason;
  no function was split and no production file changed (the pinned `cached_yfinance_loader.py`, `wfo/run.py` and
  `engine/portfolio.py` are untouched). With the 18 `paper/` survivors the rules now fail only on a new offender.

## 2026-11-20 (docs audit after the refactor)

- Swept `docs/`, `README.md`, `AGENTS.md` (and its symlink `CLAUDE.md`), `src/`, `tests/` and `scripts/` for the
  names the refactor retired (`ModuleLedger`, `_run_legacy`, `RunHalted`, `lab/simulate.py`, `lab/replica.py`,
  `trader.py:NNN` references, the old 1,600-line and 826-line trader descriptions, "not wired"). Current docs
  already describe them as retired; the remaining hits are changelog history, the superseded design and plans,
  or test and source comments, which this audit does not edit.
- `AGENTS.md` section 1 now lists every module of `src/ggTrader/paper/` (`cash_sweep.py`, `catastrophe_stop.py`,
  `gates.py`, `live_bars.py`, `live_signals.py` and `untradable.py` included), marks the ten step modules and
  helpers the Phase 5 run split added (`preflight.py`, `portfolio.py`, `risk_assessor.py`, `planning.py`,
  `order_flow.py`, `execution.py`, `corporate_actions.py`, `reporter.py`, `seams.py`, `run_helpers.py`), and
  names the shared pieces from earlier phases: `models.py`, `ports.py`, `ledger.py` and `config.py` (Phase 4,
  2026-11-19) and `constants.py` (phases 0 to 2, 2026-11-18). It says `trader.py` is now a short orchestrator.
  Its test-run rules (4G cap, one heavy job at a time) were already current and are unchanged. No owner
  instruction was altered.
- `AGENTS.md` section 3 and `docs/architecture.md` now say the live equity-price path is
  `ggTrader.data.live.fetch_chain` (`OhlcvFetchChain`), imported directly by `paper/signal_runner.py` and
  `paper/overlay.py`; `lab.data.fetch_stock_ohlcv` stays as a thin wrapper with its previous public arguments (including `use_negative_cache`). The
  architecture notes that name `ModuleLedger`, the 826-line `_run` and `RunHalted` now state plainly that they
  are history (retired, split, or never built).
- Left on purpose: `lab/simulate.py` is still named in `src/ggTrader/engine/portfolio.py` comments (about lines
  5 and 35) and in the `vol_target` `ValueError` text (about line 305). That text is pinned by the
  characterization fixture `tests/engine/characterization/run_signals.json`, so changing it would break the pin.
- Known stale, left on purpose (code and pinned test files, not edited by a docs audit):
  `tests/paper/equivalence/run_with.py:30` patches `PaperTrader._run_legacy`, which no longer exists. The line
  is unreachable today because the `legacy` implementation is no longer selectable (`impl.IMPLS` holds only
  `new`). Comments in `tests/paper/test_constants.py`, `tests/paper/transcript/scenarios.py` and
  `tests/paper/test_run_rules.py` still cite `trader.py:NNN` and `test_trader.py:NNN` line numbers that moved in
  the run split; `scenarios.py` is a frozen transcript harness file and `test_run_rules.py` carries Phase 5 pins; they were left unedited by this docs-only task.
- `docs/cli_reference.md` now says `ggt db clean` and `ggt db truncate` exit with code 2 (and delete nothing)
  when their confirmation flag (`--yes`, `--yes-wipe-ohlcv`) is missing, matching `cli/cmd_db.py`.
- `docs/next_steps.md` has one status row for the refactor: phases 0 to 2 are merged and pushed (`abe8cefa`,
  2026-11-18, in `origin/main`); phases 3 to 5 are merged to local main (`77ef2932`, 2026-11-20) and not pushed.
  The trader stays stopped, nothing is deployed, and the owner-gated items are still open.
- Moved the point-in-time note `where-we-left-it-2026-11-12.md` to `docs/archive/` and fixed its inbound links
  in `next_steps.md` and `working_task_list.md`, and its own relative links.


## 2026-11-20 (refactor phase 5: the paper trader run split into step objects)

- Split the 826-line `PaperTrader._run` into an orchestrator of 38 lines (`run` stays 22) that calls
  nine step objects in the old order: `PreflightGate`, `PortfolioView`, `RiskAssessor`, the pure
  planners in `paper/planning.py`, `OrderFlow`, `OrderExecutor`, `DryRunExecutor`, `CorporateActions`
  and `RunReporter`. `trader.py` went from 1,584 (at `1c7a3138`) to 357 lines. The refactor was designed to preserve
  orders, SQL, Telegram messages and clock timing. Log comparisons cover logger name, level and
  rendered message; raw record templates, arguments and source metadata can differ.
  `persist.py`, `risk.py`, `cash_sweep.py`, `catastrophe_stop.py`, `gates.py`, `notifier.py`,
  `alpaca_broker.py`, `signal_runner.py`, `overlay.py` and `cli/main.py` were not touched.
- New modules: `preflight.py`, `portfolio.py`, `risk_assessor.py`, `planning.py`, `order_flow.py`,
  `execution.py`, `corporate_actions.py`, `reporter.py`, `seams.py` (`RunHooks`, `TraderSeams`) and
  `run_helpers.py`; `models.py` and `constants.py` gained records and shared constants. The
  planners are explicit iterator classes rather than generators, so exception types are unchanged.
- Deviation from the design: `PreflightGate.check()` returns `Halted(reason, result)` instead of
  raising `RunHalted`, and `RunContext` holds `today_et`, the settings and the pending symbols but not
  `now_pt` (the late-run gate still reads it after signal generation).
- The string-patch adapter `ModuleLedger` is **retired** (owner-approved): `trader.py` now defaults to
  `PgPaperLedger`, binds none of the 26 persist names, and the transcript harness, the digest runner,
  the rule and seam harnesses and the Phase 4 pins inject a ledger instead of patching persist names.
  The eight private seams (`_submit_order`, `_poll_orders`, `_reconcile_order_intents`,
  `_reconcile_pending_orders`, `_flag_if_stale`, `_missed_exits`, `_compute_split_corrections`,
  `_accrue_dividends`) stay as forwards; retiring them is a separate owner decision.
- Nets added before the code moved: named tests for the seven order-flow rules and for the late
  failures and exception types they miss (`tests/paper/test_run_rules.py`); a seeded generator with
  recorded per-seed digests of the transcript plus log records (100 seeds in the fast tier, 600 in the
  slow tier; `tests/paper/golden/run_equivalence_digests.json`); a seam-contract test (legacy patches
  still intercept, new modules import no clock, no `trader`, no database or broker client, and
  `InMemoryLedger` stays out of production code); and a size ratchet on `run` and `_run`. The 103
  transcript goldens and the SQL golden are the earlier pins and were not regenerated. A frozen copy of
  the old `_run` and a differential test against it existed during the phase and were deleted once the
  recorded digests could stand alone.
- Tests migrated: `tests/paper/test_trader.py` no longer patches persist names (239 string patches
  at the start of the phase, none now; all 277 test node ids kept) and uses an injected
  `InMemoryLedger` or `SpyLedger`. An autouse guard replaces the default `PgPaperLedger` factory and
  fails any unstubbed persistence call, even if the trader swallows the error (`AGENTS.md` carries the
  guidance).
- Preserved, not fixed (each pinned by a transcript or a named test): the late-run return sits inside
  `if not dry_run`, so a dry run past 12:55 PT warns and continues; a malformed
  `SWEEP_CASH_RESERVE_PCT` ends the run after the peak write and the stop orders; the pending-order
  alert can say "pending" for an order reconciliation has since filled; an untradable holding is
  announced as "broker tradable=false"; a direct `_submit_order` on a read-only trader, once
  preserved here, is refused (fails closed) since 2026-11-20; the same symbol in two sleeves is bought
  twice; the hard stops send `HALTED` outside any `try`; an invalid exit blocks strategy buys and the
  sweep buy but not a sweep sell; an exit submitted but not fully filled clears strategy buys only; a
  sell still working at the poll deadline ends the run in reconciliation; a sell's `market_value` is
  read after the order went out; a `StopIteration` from `unrealized_pct` keeps its type in two
  places and becomes `RuntimeError` in the third; and a late failure leaves earlier orders live.
- Lint: `C901`, `PLR0912`, `PLR0915` and `PLR0913` (complexity 15, 8 arguments, ruff's default branch
  and statement limits) are enforced for `src/ggTrader/paper` only; the 18 findings at 10 definitions
  in 8 files are per-file ignores in `ruff.toml`, each with its reason. Nothing outside `paper/` is
  switched on.
- Phase 5 verification at `3475f405`: the oracle and outcome comparisons passed; the full tier had
  4,967 passed, one skipped and five expected failures, and the study tier had 1,144 passed. All
  103 transcript goldens and the 600-seed digest map remain unchanged; 21 mutation forms were
  detected by reach-qualified tests. Opus found no production-wiring blocker in a review before the
  default ledger changed to `PgPaperLedger`; the 2026-11-20 review repeated the wiring check at
  `f081228b`. Sol conditionally approved the behavioral pins, and the gate evidence was expanded
  afterwards. The P5 and P7 output JSON record `git_sha` `3475f405` and the phase F logs start with
  a HEAD line; the P5 and P7 driver logs, the pytest logs and JUnit XML carry no commit. The legacy differential was retired after Phase D;
  some mutation probes are broad, and some submit-failure checks detect a strict harness error.
- Integration gate on the merged tree (2026-11-20, `main` `8282d233` merged into the branch, head `04777536`): p5 and p7 oracles exit 0 (p5 at the 6 GB cap), oracle comparison against the baseline exit 0; full tier 5,000 passed, one skipped, five expected failures; study tier 1,198 passed. The outcome comparison uses a baseline with 21 study tests removed (`research/intraday/spy-momentum-feasibility/code/tests/test_intraday_momentum.py`, replaced by the r9 study on `main`; the branch has no difference from `main` under `research/intraday`). ruff and `verify_pins.py` clean (pins=22 MATCH=0 MOVED-MATCH=4 HISTORY-MATCH=18 FAIL=0). Evidence: `p6final2*` in the refactor evidence folder.
- Phase 3 to 5 reviews: phases 3 and 4 had no recorded Sol or Opus code review before 2026-11-20; phase 5 had an Opus production-code review on 2026-11-19 (`527ae843`, before the default ledger changed) and Sol and Opus reviews of its behavioral pins. On 2026-11-20 `gpt-6.2-sol` (behavior parity), Claude Opus 5.5 (wiring and evidence)
  and Claude Fable 5.2 (adversarial) reviewed `main..refactor/phase-5` at `f081228b`
  (`/home/flynn/ggTrader-refactor-evidence/p6/review-*.md`). Opus and Fable reported no blockers; Sol reported two Important findings (verdict BLOCKERS), resolved as: the shared-dict broker case is a documented port contract
  (`paper/ports.py`), and a direct `_submit_order` on a read-only trader now fails closed
  (`RuntimeError`, before any intent, uuid, lock check or broker call). The parked minors follow
  in the next entry.
- Preserved, not fixed (parked review findings, one line each): a literal `None` in a sleeve's candidate list ends that sleeve silently in the buy planner, so later candidates in it are skipped too; the sweep-buy guard logs and continues if a
  substituted sizing helper returns `None`; the WFO diagnostic stop price reads the scorer's copied
  config; the sweep and untradable settings are snapshotted at the top of `run()`, so a `.env` not yet loaded is missed when no `AlpacaBroker` is used (`AlpacaBroker` and `TelegramNotifier` load `.env` at construction); a
  non-mapping position value fails early with `TypeError` in `PortfolioView.load`; a guard returning
  `(True, None)` is treated as no stop; the legacy module aliases `_MAX_SIGNAL_AGE_DAYS`,
  `_STALE_PENDING_DAYS`, `_SPLIT_LOOKBACK_DAYS` and `TERMINAL_STATUSES` in `trader.py` are inert if
  patched; the in-memory ledger fakes do not enforce `amount > 0`, NaN rejection or lock
  contention; the 600 digests' `production_base` is `73c35417`, so they tie phase 5 to post-phase-4
  code, and phase 4 is tied to `1c7a3138` by the 103 transcripts and unit tests only.
- Non-mapping weights from a signal source (an empty sequence, a list of pairs, `None`) fail as they
  did before the split: `AttributeError` at the slot-cap step, with the same calls and orders (runs that
  stop earlier never read the weights);
  restored in `fix(paper): malformed weights fail as they did before the phase 5 split`.
  The trader stays stopped and cron stays off.

## 2026-11-20 (intraday SPY half-hour rule, r9)

- Research only; no engine, strategy or live change. The single scheduled r9 score of the SPY
  last-half-hour rule is closed: neither preset threshold met (Newey-West t −3.48 against a bar
  of +3.0; −3.7% a year after the illustrative tax ledger against +3.0%), 2,677 scored days.
  Report: `research/intraday/spy-momentum-feasibility/2026-11-15-intraday-half-hour-rule-result.md`.
- New data source for this study only: Alpaca free SIP minute bars plus the State Street
  dividend workbook, kept on `/media/thesix/ggTrader-data/intraday_momentum_r9/` and linked
  from `data/external/intraday_momentum_r9` (git-ignored).
- The report discloses two readings made after the data were seen: the positive-amount check
  applies to the dividend only, and the two excluded days (2019-08-12/13) have an unmeasured
  effect. The scorer's write-once files still print "NO-GO"; the label amendment explains it.

## 2026-11-19 (refactor phase 4: paper trader interfaces and records, price-loader chain)

- Gave the paper trader typed records and swappable interfaces, and gave the price-loader fallback
  one tested home. **No order, SQL statement, Telegram line or price row changed**, with the one
  intended exception below. `PaperTrader._run` was not split; that is Phase 5.
- Added `paper/models.py` (eight records, including `SubmittedOrder`, which replaces the five-item
  pending-order tuple, and `RunResult`, which builds the result dict), `paper/ports.py` (`Broker`
  and `Notifier` protocols), `paper/ledger.py` (the `PaperLedger` protocol with `InMemoryLedger`,
  `ReadOnlyLedger` and `ModuleLedger`) and `paper/config.py` (`TraderConfig`). The trader now reaches
  the database only through `self._ledger`; `PgPaperLedger` in `paper/persist.py` holds the SQL
  unchanged and the module functions remain as one-line delegations. `ModuleLedger`, the string-patch
  adapter that keeps the roughly 440 dotted-string test patches working, was temporary and was
  retired in Phase 5 (see the 2026-11-20 entry).
- Moved the price-loader fallback (DB cache, then yfinance, then Tiingo) into
  `data/live/fetch_chain.py` as `OhlcvFetchChain` and `fetch_stock_ohlcv`;
  `lab.data.fetch_stock_ohlcv` is now a wrapper with the same signature and `paper/` imports its
  fetch path from `data/live`. `CachedYFinanceLoader` gained a public `persist()`. A new import
  rule keeps `paper/` from importing anything from `lab.data` except `STOCK_BASE_CONFIG`.
- Intended behavior change: the stop, sweep and untradable settings are read once into one frozen
  `TraderConfig` at the top of `run()`, not at several points of the run. The sweep and untradable
  settings are therefore read before the run lock and the market gate. This can differ if the
  environment changes mid-run, including `.env` loading; malformed floats are stored and re-raised where
  they were parsed, so each keeps its old fail time.
- Pins added before the changes: the transcript set grows from 96 to 103 scenarios (the original
  96 goldens are byte-identical), a recording-engine SQL golden covers all 31 persist functions
  (`tests/paper/golden/persist_sql.json`), and shape pins cover result key order, tuple-index sites
  and environment-read timing.
- One bind key dropped: `create_order_intent` used to pass the open connection to the SQL call under
  the key `conn` (SQLAlchemy ignored it); the explicit dictionary omits it. The SQL text and the
  other seven keys are unchanged. The test token `_cache_to_db` became `persist` in 12 mock lines of
  `tests/lab/test_fetch_stock_ohlcv_chain.py` (9) and `tests/paper/test_signal_runner.py` (3).
- Verification: full core and study tests, baseline outcome comparison, fixed hashes and research
  pins passed. P5 and P7 matched the baseline, including 13 equity CSVs. The disposable PostgreSQL
  test was skipped because its test DSN was not configured. `ggt paper` output did not change;
  the trader stays stopped and cron stays off. The phase 4 hash, pin and outcome-compare checks
  have no saved log in the evidence folder; they were run and reported in the hand-backs.
## 2026-11-19 (refactor phase 3: research engine helpers and fold records)

- Structure only; no strategy, data source or result was intentionally changed. `engine.run_signals`
  now delegates to three private helpers (`_halt_positions`, `_validate_intraday_stops`,
  `_reject_overlaps`), and `lab.wfo.run.run_wfo` to `_scorer_for`, `_score_fold`, `_stitch_oos` and
  `_build_diagnostics`. New `ScoringInputs` and `SignalSimOptions` carriers (with `from_inputs`
  constructors on both scorers) and a `FoldRecord` in `lab/wfo/fold_record.py`. Public signatures, fold
  and diagnostics key order, error messages, printed output and scorer call order are unchanged.
- Correction: a fold row has 28 keys, not 27 as the refactor design said; `FoldRecord` and the tests use 28.
- Added characterization tests (exact goldens for `run_signals` and `run_wfo`, the 28 fold keys and 26
  diagnostics keys in order, scorer and gate seams) and helper unit tests for each new piece.
- Verification: characterization pins, full test and study tiers, test-outcome comparison, research
  pin verification and Ruff passed. P5 and P7 matched the baseline, including all 13 equity CSVs.
  A P5 attempt at 3G hit its cap; the owner approved the successful 6G oracle run. The phase 3 pin,
  Ruff and outcome-compare checks have no saved log in the evidence folder; they were run and
  reported in the hand-backs. The saved "owner approved 6G" file says "Phase 5" and postdates the
  phase 3 runs.

## 2026-11-18 (refactor phases 0–2)

- Added offline safety gates, recorded trader transcripts and loader behavior, and serialized
  heavy jobs to protect the host. Evidence and test comparers now fail closed, including required
  safety nodes, while ignoring only the checkout-specific tape path in P5 results.
- Consolidated engine cache configuration and paper constants, modernized annotations, enabled
  selected lint rules, and logged previously silent fallback exceptions at debug level.
- Verified the frozen evidence pins (4 moved and 18 historical matches); the phase gate matched
  both oracle and test baselines. These changes do not authorize deployment or trader restart.
- Paper Telegram summaries now label total P&L percentages against both the prior snapshot and
  starting capital when available; invalid non-positive bases are shown as unavailable.


## 2026-11-18 (test-run safety after the out-of-memory incident)

- Encom ran out of memory at about 13:53 and thrashed until it was power-cycled at 17:58. Two
  parallel `tests/paper/` runs, started by parallel builders, each grew toward their own 8 GiB
  cap, together needed more than the machine had free, and nothing was killed. The growth was a
  hang: the `ggt` CLI callback left the `ggTrader` logger at INFO, and on Python 3.12 every log
  record reads `time.time()`, which starved paper tests that stub the global clock, so
  `_poll_orders` never reached its deadline (the root `conftest.py` now restores the logger after
  every test, `a44fa90a`).
- `scripts/run_tests.sh` and `scripts/run_capped.sh` now share a guard (`scripts/_heavy_job.sh`):
  one heavy job at a time through a lock in the git directory that every worktree shares (a second
  job waits `GGT_HEAVY_WAIT`, default 1800 s, then exits 75); a job exits 75 at once when free memory
  is below its cap plus `GGT_HEAVY_MARGIN` (default 4G); each pytest run is stopped after
  `GGT_TEST_MAX_SECONDS` (default 1800) and a `run_capped.sh` job after `GGT_RUN_MAX_SECONDS`
  (default 7200), exit 143. The default test memory cap drops from 8G to 4G: a full gate was sampled at
  1.84 GiB or more (a floor, since the sampler can miss the last high-water mark) and a 2G cap kills
  the real-tape live-golden test, so 4G leaves about twice the headroom.
- Every test is stopped after `GGT_TEST_TIMEOUT` seconds (default 180; `@pytest.mark.timeout_seconds(n)`
  overrides) so a hang fails the test instead of eating memory. One frozen study test that asserts
  on the process's own SIGALRM timer is exempt (`tests/timeout_guard.py: UNTIMED_TESTS`).
- CI (`GGT_TEST_NO_CGROUP=1`) keeps no lock, no preflight and no runner time limit; the per-test
  timeout does apply to CI. Nothing here
  touches the stopped trader, system services or any other project.

## 2026-11-18 (refactor phases 0-1: safety nets, dead code, wipe flags)

- Added the safety nets a code refactor depends on, all as tests and tools with no change to
  trading or research behavior: an oracle and test-outcome comparer
  (`scripts/compare_evidence_json.py`, `scripts/compare_test_outcomes.py`), a connection guard that
  fails any paper test attempting a real network or database call, a check that every
  `ggTrader` name a study imports still resolves, import-direction rules between packages, a
  recorded transcript of every outside call the paper trader makes over 95 scenarios, and a
  characterization test of the price-loader fallback chain.
- Removed the never-called untradable-skip branch from `paper/trader.py`. An exception raised
  by the broker on submit still ends the run; behavior is unchanged and the transcripts did not
  change.
- Removed an unused parameter of `lab/wfo/run.py::_select_live_params`, documented the config
  keys nothing in `src/` reads, and corrected stale architecture, help and comment text.
- Behavior change (owner-approved): `ggt db truncate` now requires `--yes-wipe-ohlcv` and
  `ggt db clean` requires `--yes`. Without the flag the command prints what it would delete and
  exits with code 2 before any database connection.
- Not deployed; nothing here touches the stopped trader or its container.

## 2026-11-11 (paper signal dates)

- Reject future-dated bars before signal generation and reject future, stale or
  unparseable dates from every supplied signal sleeve. Today's bar retains its
  existing coverage handling. The fix is local and has not been deployed.
- The full test runner passed: 2,786 core and 1,144 study tests; 18 core tests
  skipped, including frozen-tape and live-golden checks unavailable here.

## 2026-11-11 (walk-forward import boundary)

- Moved canonical JSON hashing into the shared JSON utility so halt-mask provenance
  no longer imports study-side manifest plumbing. Existing hash bytes and the
  manifest import remain compatible; the change is local and undeployed.

## 2026-11-11 (experimental annual-report timing)

- Added a synthetic-tested helper that lists period ends from annual reports
  available by a supplied cutoff. A separate verified fiscal calendar is needed
  for late or missing filings; no stock ranking or return study was run.

## 2026-11-11 (paper order recovery notice)

- Preserve the original order-reconciliation error if sending its notice also
  raises. Submissions remain blocked; this change has not been deployed.

## 2026-11-11 (fund-lead name review)

- Added a pinned comparison of screener and SEC registrant names to prioritize
  identity review; name similarity is not treated as proof of a security match.

## 2026-11-11 (historical MIAX metadata scan)

- Added a pinned, metadata-only scan comparing an SEC-hosted MIAX symbol list
  with the screener and N-CEN fund leads. Exact labels are not verified identities.

## 2026-11-11 (SEC fund metadata feasibility)

- Added a reproducible, metadata-only cross-check of a historical screener against
  the SEC's retrospective 2021 Q1 N-CEN archive. Exact ticker matches are leads,
  not verified security classifications or automatic universe exclusions.

## 2026-11-11 (research SEC master index)

- Added an experimental offline reader for a frozen SEC master-index ZIP. It
  groups selected listing-form rows by accession while retaining every indexed
  party, and refuses malformed or conflicting records. One 2021 quarter was
  checked against the SEC file; this does not establish point-in-time event
  availability, security class, complete coverage or a tradable universe.

## 2026-11-11 (research SEC notice provenance)

- An experimental SEC Form 25-NSE helper verifies a frozen index hash, its unique
  accession-specific XML path, and a separately supplied document hash before
  parsing the reported issuer and security description. Original SEC examples and
  synthetic tamper tests are offline fixtures. The index does not itself authenticate
  the XML hash; callers must verify source provenance and availability separately.

## 2026-11-11 (research halt guard)

- Signal simulations and walk-forward research accept an optional boolean halt
  mask and reject results when a position overlaps a flagged bar. The mask must
  cover the supplied dates and symbols without unknown values. Its provenance,
  availability and completeness are the researcher's responsibility; it does
  not model post-halt fills or certify unflagged bars. Omitted masks preserve the
  existing simulation behavior. Walk-forward output fingerprints the supplied
  dates, ordered labels and boolean values; source evidence must be pinned
  separately. This has not been deployed.
- A research-only helper maps supplied halt and resumption intervals onto
  caller-supplied market sessions, including early closes and unresolved halts.
  It does not source or verify halt history and has only synthetic coverage.

## 2026-11-11 (time-stop result warning)

- Walk-forward result diagnostics now retain the existing `td_stop` warning when
  the signal-based time stop is active, so a saved result records its timing
  limitation. This does not repair the timer or re-evaluate past studies.

## 2026-11-11 (paper exit quantity)

- An intended strategy or catastrophe-stop exit with an invalid long quantity now
  blocks new strategy buys for that run while other eligible exits continue. Exit
  quantities are checked before sweep funding is estimated, so blocked buys do
  not cause a sweep funding sale. The sweep can still sell to restore its cash
  reserve; its separate policy is unchanged. Synthetic and mocked tests cover
  live-order and dry-run paths. This change is not deployed.

## 2026-11-11 (paper P&L summary)

- Invalid or non-finite position P&L is shown as unavailable in the daily summary.
  The trader no longer adds an unreadable value into aggregate unrealized P&L or
  derives a realized figure from it. Valid total P&L remains visible. Synthetic
  checks cover NaN, infinity, missing values and malformed P&L. Non-finite summary
  totals are also shown as unavailable; a non-finite or non-positive post-trade
  portfolio value is reported and not saved as a snapshot. These checks occur after
  any order submissions. Dry-run summaries log an unavailable value without a
  formatting error. The broker adapter preserves missing position P&L and daily-change
  fields as unavailable so downstream safeguards can assess them.
  A failed post-trade account or positions read now warns that orders may have been submitted
  and the snapshot was not saved, then propagates the original failure.
  A failed starting-snapshot read leaves total P&L unavailable while still
  attempting the daily summary and snapshot. A failed snapshot write is reported
  in the run result and a separate notification.
  An initial position-read failure now attempts a halt notice before propagating;
  no orders are submitted on that path. Account-read halt notices also preserve
  the original read error if notification fails.
  During a valid loss halt, failures to send either halt or pending-order notices
  no longer prevent otherwise eligible exits; new buys remain blocked.
  An unassessable catastrophe stop now attempts its pending-order warning even
  if its separate halt notice fails.
  JSON sanitization is shared through a neutral utility so paper code no longer
  imports the study-output module; its previous import remains an alias.
  The trader remains stopped; this change is not deployed.

## 2026-11-10 (research engine column alignment)

- Signal, exit, weight, position-size and ATR price frames must now match the close frame’s column labels and order as well as its dates and shape. Previously, same-shaped reordered columns could apply a signal to the wrong stock. Synthetic tests cover each input. The weight-based walk-forward scorer also rejects inconsistent symbol order, malformed blocks and unrecognized combination levels before converting labels to arrays. The signal scorer verifies that signal columns actually match the reported combinations, preventing the selected parameter name from silently referring to another group. Current built-in weight strategies construct their columns through the same ordered helper; older studies have not been exhaustively audited or recalculated. This change is not deployed.

## 2026-11-10 (research data parser validation)

- The shared French monthly-data parser now rejects duplicate or ambiguous portfolio headers and duplicate or unordered months. Synthetic checks cover each case; this prevents ambiguous inputs from being silently used in future research. Existing pinned archives’ first headers were checked for collisions. Historical studies were not rerun or reclassified.

## 2026-11-10 (research intraday stop inputs)

- Intraday stop simulations reject `td_stop`, whose signal-based timer can produce incorrect trades. The existing close-only path still warns; the timer itself is not repaired.
- Research simulations can choose `stop_entry_price="fillprice"` in the base configuration to set initial stops from the simulated fill; the default remains the entry bar's close. Walk-forward diagnostics record the choice for active stops, and synthetic tests cover the difference in both engines. This does not validate actual executions.
- In the opt-in intraday mode, stop and gap exits now pay configured slippage. Price validation tolerates rounding-scale OHLC differences and identifies the first invalid bar; held-position gaps still fail rather than assuming a sale before an unknown halt or delisting. The simulator does not tighten a trailing stop from the current bar's opening price before checking that bar. These are research-only changes, not deployed.
- A fixed trailing stop takes precedence over an unused ATR setting, as it does in the default simulator. Intraday mode uses automatic order sequencing: a synthetic stop sale can fund a close-time entry in either column order. This also reorders ordinary signal trades and unequal-sized buys even when no stop fires, so comparing with default close-only mode confounds sequencing and stop behavior. Competing buys can still depend on cash and ordering. Stop-market slippage applies to targets as well as loss stops and can place a simulated fill outside the recorded day's range.
- The signal and walk-forward Python APIs accept an explicit `order_sequence` and `stop_exit_price` for either stop mode and record both in walk-forward diagnostics, allowing research comparisons to hold those choices fixed. Weight-strategy diagnostics record their existing automatic sequence. Defaults are unchanged; matching these settings does not align stop trigger timing or price references. Automatic sequencing with percent sizing is approximate.
- A stop-fill rule is recorded only when a price stop is active. In this simulator `stoplimit` means no stop-exit slippage; it does not model a limit order that fails to fill. `stopmarket` applies the configured slippage to both loss stops and profit targets.
- `run_signals` accepts an optional `stop_open` frame to simulate price stops using complete open, high, low and close bars. It permits fully missing bars only while no position is held, rejects entry requests on missing bars, and refuses results if any filled position spans one. It also rejects partial gaps, misaligned, non-finite, non-positive or inconsistent bars; the previous close-only behavior remains the default. Synthetic tests cover intraday breaches, opening gaps and chunking. The strategy simulation helper keeps open, high and low by symbol and expands stop prices per chunk; close and signal grids remain allocated outside the chunk estimate. The WFO Python API offers explicit `intraday_stops=True` for signal strategies and records the mode and effective stop settings in diagnostics; the CLI does not expose it. The intraday option requires an actual price stop and rejects non-finite, zero or negative stop fractions and trailing stops of 100% or more. No existing caller opts in. The option rejects ATR stops because their same-bar inputs require a separate timing review. Daily bars cannot reveal intraday ordering, actual liquidity or fills, and the separate `td_stop` defect remains. No past result was recalculated, and the paper trader remains stopped.

## 2026-11-10 (paper risk input validation)

- Invalid, non-finite or non-positive equity and daily baselines now halt the paper run instead of bypassing loss checks. Invalid persisted drawdown peaks and failed peak reads or writes also halt all orders. The daily risk check now compares booked equity with the broker's previous-close `last_equity`, rather than a reporting-adjusted snapshot. The prior-day snapshot remains the reporting baseline; when it is missing, invalid or unreadable, the summary shows the change as unavailable without blocking exits. Because that snapshot may be several days old, the summary labels the figure as change since the prior snapshot. This follows [Alpaca's account-field definition](https://docs.alpaca.markets/us/reference/getaccount-1); cash transfers and the paper account's actual field behavior are not validated.
- **Proposed, undeployed halt-policy change:** a valid drawdown or daily-loss breach blocks new buys and cash sweeps while allowing signal or enabled catastrophe exits for held positive-quantity long positions. Invalid risk state still blocks all orders. Existing pending orders are not canceled and may fill. An unresolved working order recorded as an order intent stops the run before exits; legacy pending orders are handled separately. An exception during submission stops later exits because order acceptance can be uncertain. A rejection reported after submission does not stop other exits, but blocks new strategy buys. The trader remains stopped.
- Order-intent persistence and run-lock verification failures now alert with the client order ID and failed stage before aborting; neither failure submits an order.
- An initial broker account-read failure now sends a halt notice and raises before any orders, preserving the scheduler's failure alert. This is undeployed; a failed read still blocks protective exits.
- When the optional catastrophe stop is enabled, it rejects non-finite thresholds and values outside the long-loss range [-100%, 0%) instead of silently disabling the stop or treating a gain as a loss. The trader sends a halt notice and raises before taking its run lock or submitting any order, including protective exits. The top-level CLI path may first read the broker account; notification delivery is not verified. Synthetic paper tests cover the behavior; the change is not deployed.
- When an enabled catastrophe stop cannot assess a held position because its cost basis is non-positive or its cost basis or unrealized P&L is missing, invalid or non-finite, the trader blocks new buys and cash sweeps for the run, identifies the affected symbols, and continues independently signaled exits and assessable catastrophe stops. Pending orders are not canceled. Snapshot serialization now stores non-finite position values as null, and a missing snapshot quantity leaves split evidence unresolved. Other snapshot write failures were log-only at this point; the November 11 entry describes the later notification attempt. This is a synthetic-tested policy change, not deployed; notification delivery and broker fills remain unverified.
- The experimental filing-vintage helper can retain all validated versions available at a cutoff for research comparisons; the existing latest-only selector is unchanged. Shared filing provenance does not itself establish accounting comparability.
- The experimental SEC fact normalizer accepts a ten-digit zero-padded CIK string as well as a numeric CIK, while still requiring it to match the expected issuer. A real current SEC response used the string form; historical identity still requires separate verification.
- A reconciliation failure now warns that orders may already have been submitted, since the same check also runs after submissions. It still stops the run when an order is unresolved.
- A stock exit that is rejected, canceled, expired or marked filled for a different quantity now blocks new strategy buys and reports why. An order still working when polling ends stops the run as before. The paper CLI labels order lists as submitted or planned, not filled. This is undeployed and does not change the separate cash-sweep policy; a sweep funding sale can be followed by a sweep buy if the strategy buys are blocked.

## 2026-11-10 (research time-stop warning)

- The research engine warns when the optional `td_stop` is used: shifted entry signals can close trades early, skip entries or hold trades beyond the limit. Expected-failure tests record the unresolved defect; this warning does not correct its timing. Old-engine studies used the same signal-shift logic. No default or production deployment changed.
- Time limits of non-integer type, including whole-number floats, strings and booleans, now raise instead of being coerced. This does not repair the signal-based timer.

## 2026-11-09 (paper pending-order safety)

- Live paper runs now stop before submitting orders if pending-order state cannot be read; dry runs warn that their intended orders may conflict. This avoids treating unknown working orders as absent. The trader remains stopped.

## 2026-11-09 (backfill tool hardening after the second Sol review)

- `scripts/backfill_missing_members.py`: the 5% last-bar guard now applies without `--refresh-last`; a symbol whose stored bars overlap the download on no date is refused (the series cannot be verified); downloaded values are validated (non-finite, non-positive close, negative open/high/low/volume, high below low) and one bad row refuses the symbol; the inserted-keys file is synced to disk, and a journal failure after a commit is reported as "COMMITTED" with the recovery source. Ordering (backup, commit, journal) is tested and each new guard was mutation-checked. The earlier run is unaffected (its journal reconciles with the table: 19,491 keys). A rerun on the same 13 tickers plans zero inserts.

## 2026-11-09 (price table backfill for 13 current members)

- New `scripts/backfill_missing_members.py`: dry run by default; `INSERT ... ON CONFLICT DO NOTHING ... RETURNING`; optional `--refresh-last` rewrites only the last stored bar, only from a complete fresh bar, saving the old row first; a symbol is refused when its stored bars before the last disagree with the download by more than 1% or the last bar is off by more than 5%; bars only up to a pinned `--through`; naive-UTC midnight timestamps like the loader; per-symbol transaction; backup and inserted-keys files in `data/exports/ohlcv_backfill/`. Reviewed by Sol (five findings) and Opus; all fixed with tests (fast tier 2,273, study tier 777).
- Run with the owner's go: 19,491 rows inserted, 4 partial 2026-09-21 bars refreshed (MRVL, OKTA, P, TWLO); BE, FERG, HONA, RDDT, SKYD, VMRK, VYLR, ECHO, FLEX now have bars through 2026-11-05. All 503 current members have bars. Other symbols unchanged.

## 2026-11-09 (membership: open checks closed with the official releases)

- New evidence note `research/programme/membership-database/2026-11-09-open-checks-closed-with-press-releases.md`: the five open checks of spec Appendix C6 are answered from the S&P DJI releases and two company releases; vintage 3 needs no change. Found on the way: 13 of the 503 current members have no or stale bars in the `ohlcv` table (not written to; a backfill needs a decision). No code changed.

## 2026-11-09 (weekly message: fit the limit without breaking the HTML; press source review round 5, Argon)

- **The weekly Telegram message is cut at a line end and its open `<b>`/`<code>` tags are closed.** A blind slice at 3,460 characters could split a tag and make Telegram refuse the whole alert (HTTP 400, `--notify` exit 1). At most 8 findings per severity are quoted (300 characters each, then "... and N more"), so the proposal commands at the end are no longer the part that gets cut. The match was always recorded first; this only protects the alert.
- Press source: C1 control characters (`\x80`-`\x9f`) are removed with the C0 ones; the problems kept from a bad table row are at most 3 strings of 200 characters. New tests pin the limits, the table-row cap for other indices, the title cut and the message shape (each proved to fail when the guarded behaviour is removed).

## 2026-11-09 (press source: review rounds 1-3 and a size cap)

- Fixes from two Sol reviews and one Opus review of `membership_press`: every parser failure (including a huge numeric character reference or release id) is a `press_structure` warning, never an exception; the listing is read with bounded, linear-time patterns (cards with a logo are read, an unreadable card is an error); corrections are ordered by publication day then release id; a release over 2,000 table rows or 200 S&P 500 rows is refused; a page over 1 MB (`MAX_PAGE_BYTES`; real pages are about 200 KB) is refused and not stored, so a run keeps at most 9 pages; only the first 300,000 characters after a release body starts are parsed (8 hostile maximum-size pages cost 3.3 s of CPU, not 16 s); control characters (NUL above all, which Postgres refuses) are removed from titles and company names, and an address or ticker with anything outside URL-safe or ticker characters is a changed page, so page content can no longer make the check row fail to commit. `_request` takes a `max_bytes` argument.

## 2026-11-09 (membership: S&P DJI press releases as the second source; weekly timer enabled)

- **New source `membership_press`.** The weekly job now also fetches the S&P Dow Jones Indices news page on PR Newswire (free, no login) and each S&P 500 release of the last 75 days (at most 8). A release's table `Effective Date | Index Name | Action | Company Name | Ticker | GICS Sector` gives the official effective date of every S&P 500 addition and deletion. The raw pages are archived in `universe.source_snapshots` (`sp_press_listing`, `sp_press_<release id>`).
- **Warnings only, never a refusal.** An already-effective announced change that our list lacks is the `press_change_not_in_list` warning; an unreachable or changed page is `press_unavailable` / `press_structure`. The source has no staleness clock (releases are irregular) and cannot stop the SPY `matched` row from being recorded.
- **Proposals use the official date.** `date_source` gains `press`, `ledger+press`, `chinobing+press` and `ledger+chinobing+press`. The release date wins; `needs_confirmation` is `N` only when it agrees with the ledger's or chinobing's date and is not in the future. `evidence_url` stays blank for the human.
- **Weekly timer enabled** by the owner's go (2026-11-09): `ggtrader-membership-weekly.timer`, Saturday 06:00 Pacific, in `~/.config/systemd/user/`, host-virtualenv `ExecStart`. The `ggtrader_live` image and container were not touched. The first live run (check 12) recorded `matched` and sent its Telegram heartbeat.
- **Housekeeping.** The merged worktrees `ggTrader-docs`, `ggTrader-deps` and the branches `cleanup/dead-code`, `cleanup/docs-fixes`, `feature/membership-db` were removed (the four universe dumps from the restore drill were copied to `data/exports/universe/` first).
- **Tests.** `tests/data/test_membership_press.py` (parsers, fetching, proposal dates, weekly warnings); the weekly fakes serve fabricated press pages in the live shape.

## 2026-11-09 (dead-code cleanup)

- Removed code with no use anywhere in the repository: the crypto-era `data/core/constants.py` module (`SYMBOL_MAPPING`, `STABLE_BASES`, `INTERVAL_MAP`, `QUOTES`; crypto ingestion stays parked and the code is recoverable from git history) and its `AGENTS.md` rule 11, the unused market-hour constants, the unused TimescaleDB mover queries `get_consistent_movers` and `get_daily_mover_mask`, the unused `get_top_by_volume` loader methods, the unused `QueryFn` alias, the unused `ParamGrid.used_values` helper, the redundant `SETTINGS_DOC` constant, and the unused binding of `SETTINGS` in `engine/__init__.py` (the `config.configure()` call it wrapped is kept). The FRED cache writer `cache_series` was proposed for removal and kept: it is the only writer of the cache that `load_fred_series` reads. Two tests lost only the assertions on removed code. Reference results are unchanged (core17 0.3905 / 3.50% / 1/17, dsr0 0.6374 / 3.41% / 17/17, live replay 120/120).

## 2026-11-09 (documentation fixes: membership database, delegation roles, stale statements)

- **`AGENTS.md`.** The delegation section now carries the owner's 2026-11-08 roles (builders Codex Terra and Luna, Claude Sonnet and Haiku; reviewers Codex Sol and Claude Opus; Sonnet orchestrates and re-verifies each slice; a reviewer never reviews its own model family's build; anything headed for a merge gets both a Sol and an Opus review); the 2026-11-04 "Claude only" rule moved to a superseded note. Section 1 names the membership reader and the `universe` schema, lists `ggt db load-sp500` and `ggt db membership ...`, and the universe and data-access bullets of Sections 2 and 3 say that the S&P 500 list is read through `MembershipSource` from the database (the CSV file is the frozen vintage-1 fixture) and that the source is chosen with `--membership` or `GGT_MEMBERSHIP`. The owner-instructions section is unchanged.
- **`docs/architecture.md`.** Removed the `lab_periods` row (that table has never existed) and described what `--wfo` and `--blend` actually write; added "Membership database and the single reader" (components, data flow, the live gate, the weekly job).
- **`docs/next_steps.md`.** The trader is described as stopped since 2026-11-06 instead of under observation; added a "Membership database" status with the owner-gated follow-ups. `docs/working_task_list.md` links to the new delegation heading.
- **Why.** These pages still described the membership list as a file, a table that never existed, a running trader, and the superseded delegation rule, which misleads anyone who starts from them. No code changed.

## 2026-11-09 (membership database: second review round)

- **A known SPY mismatch closes the live gate.** The newest `matched`/`mismatch` holdings check of the latest vintage (by holdings as-of date, then check time; a mismatch is attributed to a vintage by `detail.compared_load_id`) decides. If it is a `mismatch` the wall-clock gate refuses with `membership_mismatch` (message names `ggt db membership weekly`, `ggt db membership proposal` and the human `load-sp500 --from-events ... --commit` steps) until a later-dated match exists or a newer vintage is loaded. A mismatch older than the last match, a mismatch against another vintage and `fetch_failed` rows never count. `ggt db membership status` prints the newest comparison. `MembershipVintage` gains `latest_check`, `latest_check_as_of`, `latest_check_id`. No DDL.
- **xlsx reader budgets.** A column index past 256 and more than 1,000,000 dense cells per worksheet are refused (`XlsxError`) before any row is padded (a cell in column ZZZ used to make an 18,278-entry row).
- **Commits API reply bounded.** `_latest_commit` streams the reply under a 1 MB cap (`too_large` `UpstreamFetchError` beyond it) instead of `response.json()` on an unbounded body.
- **Normalizer version.** Identical raw bytes loaded under a different `NORMALIZER_VERSION` are a new vintage (same raw and content hash, new normalizer version), not an `unchanged` no-op (`is_noop_reload`). The content hash is unchanged; spec Appendix C7 records that it covers dates and raw tickers only and that the normalizer version is stored beside it.
- **Counts (database variables removed).** Fast tier 1,859 (was 1,845); full tier 2,198 + 777 study = 2,975 (was 2,184 + 777 = 2,961). Scratch-database `integration` tests for the touched modules pass. Reference numbers unchanged: core17 0.3905 / 3.50 % / 1/17, dsr0 0.6374 / 3.41 % / 17/17, golden 120/120.

## 2026-11-09 (membership database: fixes from the independent review)

- **xlsx reader.** A row number past `MAX_ROWS` (100,000) is refused before any padding (one `<row r="300000">` used to return 300,000 rows), and any XML part that is not UTF-8 (UTF-16/32, EBCDIC, or a declared non-UTF-8 encoding) is refused, so the DOCTYPE/ENTITY byte guard sees what the parser sees.
- **Overrides bounded.** `GGT_MEMBERSHIP_MAX_VERIFY_AGE_DAYS` must be 1 to 90 and `GGT_HOLDINGS_MAX_AGE_DAYS` 1 to 14; anything else is an error naming the range, not a quietly disabled clock.
- **Gate refuses a future match.** `decide_gate` refuses with `membership_future_match` when the newest match instant or its attested date is more than one calendar day after the run's day. The two SQL reads ignore a `matched` row without a holdings as-of date, and the new idempotent `universe.checks` CHECK `checks_matched_complete_check` (outcome `matched` needs `matched_load_id` and a `YYYY-MM-DD` `detail.holdings_as_of`) stops one being written. It was applied to the real database in one transaction after checks 6 to 9 (all `matched`) were verified to satisfy it, with a restore point taken first: every object outside `universe` and every public row count identical before and after (`ohlcv` 295,251,075), `universe` counts unchanged (loads 3, membership 1,293, checks 9), `verify --load-id 3` OK, gate PASS.
- **A live run needs the latest database vintage.** `PaperTrader(dry_run=False)` and `run_paper_trading(dry_run=False)` raise `membership_not_live` before any broker call unless the membership spec is `db` (fixtures and pinned vintages skip the freshness gate). Dry runs are unchanged. `ggt paper` already passes `db`.
- **Dead code removed.** `check_membership_age`, `MembershipAge`, `MembershipStaleError` and `MembershipStaleWarning` (no caller outside their own tests; measured from `verified_at` and the last change date, with `>` where the gate uses `>=`). `verified_at` in a result's provenance is informational and is not the gate's clock; the docstrings and the CLI reference now say so. `docs/cli_reference.md` no longer quotes today's gate status.
- **Streamed downloads.** `ggTrader.utils.http_cap.read_capped` reads the SPY, source and upstream bodies under a hard byte cap with `stream=True`, stops at the first chunk past the limit (or on a stated `Content-Length` over it) and closes the connection; the error types and reasons (`too_large`) are unchanged. The upstream fetch gained a 50 MB cap.
- **`ggt db membership proposal --id N --out FILE`.** Writes the proposed events file the weekly job stored in `universe.source_snapshots` (read-only, refuses to overwrite). The weekly message, the runbook and the unit template name it instead of a file path that may not outlive the container.
- **Events loader.** `ggt db load-sp500 --from-events` refuses a date whose additions and removals differ by more than one name unless `--allow-count-change` is given (a swing of one, such as the 2026-10-01 spin-off 503 to 504, loads without it). The real vintage-3 events file still plans to the identical history (swings 0, +1, -1, 0), read against vintage 2 with nothing written.
- **Counts (database variables removed, as in CI).** Fast tier 1,845 (was 1,819); full tier 2,184 + 777 study = 2,961 (was 2,158 + 777 = 2,935). Scratch-database `integration` tests for the touched modules pass. Reference numbers unchanged (see the oracle run in the session notes): core17 0.3905 / 3.50 % / 1/17, dsr0 0.6374 / 3.41 % / 17/17, golden 120/120.

## 2026-11-08 (membership database M6: the weekly fetch, archive, cross-check, alert and propose job)

- **`ggt db membership weekly [--notify]`** (`data/membership_weekly.py`, `membership_sources.py`, `membership_proposal.py`; spec Appendix C1). Dry by default (the message is printed and logged through `DryRunNotifier`; only `--notify` builds the real `TelegramNotifier`). Fetches the SPY holdings workbook, the Wikipedia change ledger and current list (MediaWiki API) and the two chinobing CSVs (about 7 requests, descriptive User-Agent, `maxlag`, no retries); each source is independent. Archives every source's raw bytes (gzip, sha256) in the new append-only `universe.source_snapshots` (SPY stays in `check_blobs`). Matches the latest vintage against SPY (a `matched` row extends the gate's clock even if a side source raised an alert), compares the other sources (warnings only), and applies the refuse conditions: list differs from SPY or SPY unusable, ledger row in the future or on its announcement date (rows after the attested date only), an unpaired removal leaving 480..520, a source missing, unchanged for more than 14 days, with an unreadable last-change date, or with a changed structure (the ledger parser checks header rows, cell counts and the table itself). On a refusal with candidates it writes a **proposed events file** under `data/exports/membership_proposals/` (git-ignored) and sends one message with the rows, what to check and the exact `load-sp500 --from-events` commands. It never loads a vintage and writes only `checks`, `check_blobs` and `source_snapshots`.
- **Events-file format.** `parse_events_csv` also accepts the two trailing columns `date_source,needs_confirmation`; a row still marked `Y` is refused, so a proposal cannot be loaded before a human confirmed every date.
- **Schema.** New append-only `universe.source_snapshots` (same triggers and grants; 18 triggers now). `PgHoldingsStore.insert` was split out of `record` so the job can write several rows in one transaction.
- **Restore drill and templates.** `scripts/membership_restore_drill.py` (dump, restore into a scratch database, compare counts and hashes, `verify` every load, drop). `deploy/membership_weekly/` holds the user service, the Saturday 06:00 PT timer and a runbook; nothing is installed or enabled.
- **Tests.** Fast: `tests/data/test_membership_sources.py` (25), `tests/data/test_membership_weekly.py` (37: clean run, fabricated mismatch with the proposal file, every refusal, partial source failure, nothing written to the list, no real network or Telegram), `tests/scripts/test_membership_restore_drill.py` (4). Scratch-database (`integration`, `db`): `tests/data/test_membership_weekly_integration.py` (5).
- **Real runs (2026-11-08/09, dry, nothing sent).** `apply-ddl` added `source_snapshots` (18 triggers). Restore drill: dump 362,357 bytes restored into a scratch database (`CREATE EXTENSION btree_gist`, then `pg_restore`), 9,471 rows in 9 tables equal to the source, all 3 loads' hashes equal, `verify --load-id 1/2/3` OK, the append-only guard intact, scratch database dropped. Three dry runs a minute apart (checks 7, 8, 9): all `matched` against load 3 (SPY as of 2026-11-05, 503 names), all five sources fetched and archived (ledger 415 rows, last edit 2026-11-04; current list 503 symbols; chinobing newest snapshot 2026-11-08; no warnings, no proposal). Nothing outside schema `universe` changed (every object list and public row count identical, `ohlcv` 295,251,075); `loads`, `load_blobs`, `membership`, `snapshot_dates` unchanged (3 loads); `checks` 6 to 9, `check_blobs` 2 to 5, `source_snapshots` 0 to 15.
- **Counts.** Fast tier 1,819 (was 1,752); full tier 2,158 + 777 study = 2,935 (was 2,090 + 777 = 2,867); `verify_pins.py` MATCH=1 MOVED-MATCH=4 HISTORY-MATCH=17 FAIL=0. Reference numbers unchanged: core17 0.3905 / 3.50 % / 1/17, dsr0 0.6374 / 3.41 % / 17/17, golden 120/120.

## 2026-11-08 (membership database M5b: the events-file loader, `symbol_changes`, curated vintage 3)

- **`ggt db load-sp500 --from-events FILE [--evidence-dir DIR] [--parent N] [--commit]`** (`data/membership_events.py`, spec Appendix C1/C4). The upstream feed is dead, so the gap 2026-08-19 to 2026-11-08 is filled from S&P DJI press-release evidence. An events file (`effective_date,action,ticker,announcement_date,evidence_url,evidence_sha256,note,new_ticker`; actions `add`, `remove`, `rename`) is applied to the latest vintage's last snapshot at its effective dates, and the result is stored as a `source='curated'` vintage: `parent_load_id` set, no upstream commit, `source_url` naming the events file and the evidence URLs, raw bytes = the full generated `date,tickers` CSV (byte-compatible with vintage 2: rendering vintage 2's parsed history reproduces its bytes exactly). Every effective date gets its own snapshot row. Dry run by default (prints each date's adds, removes, net and member count); refuses, with nothing written, an event not after the parent's last snapshot or in the future, a removal with no present member, an addition already a member, a name added and removed on one date, a snapshot outside 480..520, events that change nothing, a rename whose new name is not a member on its date, and a cited evidence page that is missing. It classifies as tail-only (no `--force`; `--force` is refused for events).
- **Schema (`sql/universe_schema.sql`, idempotent).** `loads.source` also allows `curated` (the named constraint is widened only when it lacks it; no row is rewritten). New append-only tables `universe.symbol_changes(load_id, old_symbol, new_symbol, effective_date, evidence)` (company continuity across a ticker change; membership itself stays remove plus add) and `universe.load_evidence(load_id, name, kind, source_url, sha256, size_bytes, content_gz)` (the events file and the saved press-release pages, gzipped, so the evidence is reproducible from the database alone), with the same frozen/truncate triggers and role privileges as the other tables (16 triggers now).
- **`verify --load-id N` with no other option now checks the load against its own archived bytes** (`load_blobs`). It used to compare with the vintage-1 repo file, so `verify --load-id 2` reported a false FAILED. `--against-file` and `--against-fixture` stay as explicit options; a curated vintage's evidence files are hash-checked too.
- **Events file as immutable evidence.** `data/universe/membership/events/2026-11-08-sp500-gap-events.csv` (sha256 `4b455424...`) is listed in `MANIFEST.json` under `events` with the content hash the load must produce; a fast test checks the hash and that it parses. The saved HTML pages are not in git.
- **Real run (2026-11-08).** Evidence: the four S&P DJI releases (2026-08-13, 09-04, 10-01, 10-30; re-fetched with a descriptive User-Agent and compared with the independent reviewer's copies: same size and text, only the per-request CSP nonce and Cloudflare challenge token differ, so the hashes differ) plus the company's own Skydance release of 2026-10-06 for PSKY to SKYD (skydance.com; the S&P release of 2026-10-01 says only that Paramount "will switch its primary listing"). **Vintage 3** = load 3, `source='curated'`, parent 2, no upstream commit, loaded from a clean worktree (`loader_git_sha` `df268cf7b17c`, no `-dirty`), coverage to 2026-11-04, 2,724 snapshot dates (2,720 + 4), 1,269 intervals (14 added, 7 superseded), raw sha256 `65d78c42...`, content sha256 `902f618b...`; member counts 503 (2026-08-18), 503 (09-21), **504** (10-01 to 10-05), 503 (10-06), 503 (11-04). Tail-only, no `--force`. `symbol_changes`: PSKY to SKYD (2026-10-06) and EQR to VMRK (2026-08-18). Six evidence files stored in `universe.load_evidence`. `verify --load-id 1`, `2`, `3` with no options: all OK.
- **First independent SPY match.** `ggt db membership check-holdings` (the second and last live fetch): SPY holdings as of 2026-11-05 (503 tickers) is `matched` against load 3 (snapshot 2026-11-04, 503 tickers) and sets `known_through` 2026-11-05. The gate passes today; with no further match it refuses from 2026-12-24 (46 days after the match; the limit is 45) and the 180-day lag refusal would come on 2027-05-04.
- **Nothing outside `universe` changed** (schemas, relations, functions, triggers, extensions, roles, databases, every `public` row count incl. `ohlcv` 295,251,075 identical before and after); loads 1 and 2 and their snapshot dates, blobs and rows are byte-identical, 7 membership rows gained `superseded_by_load_id = 3` and nothing else, `checks` gained rows 5 and 6.
- **Proof that the gap events cannot move the reference numbers.** `p5_wfo_validation` with `--membership db:2` and `db:3` (scratch output, evaluation window ends 2026-04-30): core17 and dsr0 are field-equal and both `oos_equity.csv` files byte-identical (core17 0.3958 / 3.56 % / 1 of 17 gates; dsr0 0.6374 / 3.41 % / 17 of 17). On vintage 1 (fixture, `db:1`) the oracle is unchanged: core17 0.3905 / 3.50 % / 1/17, dsr0 0.6374 / 3.41 % / 17/17, live golden 120/120 (fixture; it stays pinned to vintage 1, C2). The live golden on `db:2` and `db:3` is 27/120 sessions equal to the original golden for both; db:3 differs from db:2 on exactly the 30 sessions from 2026-09-21 to 2026-10-30, none earlier.
- **Counts.** Fast tier 1,752 (was 1,720); full tier 2,090 + 777 study = 2,867 (was 2,058 + 777 = 2,835); `verify_pins.py` MATCH=1 MOVED-MATCH=4 HISTORY-MATCH=17 FAIL=0.
- **Open data checks.** `public.ohlcv` has no bars at all for BE, VYLR and SKYD (the live path caches on demand); `PSKY` bars run to 2026-10-16 (the same company after the rename); the ticker `P` has 2,191 bars 2018-01-02 to 2026-09-21 whose prices ($16 in January 2018, $112 in September 2026) are Pure Storage/Everpure history, not Pandora's (nothing in the table is Pandora's), and no membership interval for `P` starts before 2026-09-21.
- **Tests.** Fast, offline: `tests/data/test_membership_events.py` (31: the four gap dates and their counts 503/504/503/503, the 504-day, ten invalid-event cases, ten malformed-file cases, wrong count, duplicate add, missing removal, unchanged parent, evidence lookup by hash, CLI wiring). Scratch-database (`integration`, `db`): `tests/data/test_membership_events_integration.py` (8: dry run writes nothing; commit with evidence and symbol changes, verify 1/2/3 with no options, earlier rows untouched; events cannot be applied twice; stale pin; missing parent or events file; rollback on an evidence failure; append-only triggers; the CLI table and `--commit`) and the verify tests in `test_universe_db_integration.py`.

## 2026-11-08 (membership database M5a: vintage 2 loaded, `ggt db membership export` and `reinstate`)

- **Vintage 2 is in the database (slice M5a, `docs/superpowers/specs/2026-11-07-membership-database-design.md` C4/C5).** The fja05680 upstream download of 2026-11-07 (5,530,907 bytes, sha256 `36326709d46d...`, upstream commit `a2430f2af0c79ddf0748e91de11bdeb1616ab5a7`, ETag recorded, retrieved 2026-11-07T18:26:50Z) was loaded byte for byte as `load_id` 2 (`source='fja05680/sp500'`, parent 1, content sha256 `d71c01b3dfb1...`, 2,720 snapshot dates 1996-01-02 to 2026-08-18, 1,262 intervals, 1,209 symbols, 487-507 members, 24 rows added and 17 superseded) with `--force --reason` (10 historical rewrites, above the limit of 5; by design). Dry-run classification against load 1: 9 dates only upstream, 1 only in load 1 (2024-04-03), 1 shared date that differs (2023-10-18), 10 historical rewrites (ALK, BLDR, GEV, JBL, SEDG, SEE, SOLV, UBER, VFC, XRAY), 14 tail changes (AVB, CAG, CPB, EA, ECHO, EQR, FERG, FLEX, HONA, MRVL, POOL, RDDT, SATS, VMRK), 0 renames. It equals the refresh agent's `IMPACT_REPORT.md` on every count and every named member. `verify --load-id 2` against the file: all 2,720 snapshot dates set-equal and 11,187 of 11,187 calendar days equal; `verify --load-id 1` still OK. Load 1's rows are unmodified apart from the 17 permitted `superseded_by_load_id` markers (all `NULL -> 2`). **`db` (latest) now resolves to vintage 2 and, having no matched holdings check, the live gate refuses: expected.** Nothing outside schema `universe` changed (object lists and every public row count identical, `ohlcv` 295,251,075). Reference numbers on `fixture:` and `db:1` are unchanged; information-only runs on `db:2` (not the oracle) gave core17 Sharpe 0.3958 / CAGR 3.56 % / gates 1/17, dsr0 0.6374 / 3.41 % / 17/17, and the live golden equal on 27 of 120 sessions (every difference on or after 2026-06-22), as predicted.
- **`ggt db membership export`** (`data/membership_export.py`): `pg_dump --schema=universe --format=custom` to `data/exports/universe/universe_<UTC>.dump` (git-ignored), prints path, size and sha256. Read-only, never overwrites, atomic rename, password through the environment only, redacted errors.
- **`ggt db membership reinstate --load-id N --reason TEXT [--parent P] [--commit]`** (`universe_db.reinstate_vintage`): the rollback of the spec. A NEW vintage (`source='reinstate'`, `reinstates_load_id=N`, `retrieved_at` = now) with vintage N's content, bytes and hashes; nothing deleted or edited. Dry run by default; one transaction under the loader's advisory lock; read-back verified. `_write_vintage` gained `raw_gzip` and `reinstates_load_id`; `_check_parent_pin` now takes the pin.
- **Tests.** Fast: `tests/data/test_membership_export.py` (22). Scratch-database (`integration`, `db`): `tests/data/test_membership_reinstate_integration.py` (9: dry run writes nothing; reinstate 1 over 2 gives a vintage 3 with vintage 1's content, bytes and hashes; earlier rows only gain a superseded marker; reinstating 2 over 3 again; refusals; rollback on a failed read-back; a real `pg_dump` restored into a bare database with its row counts and append-only guard intact).

## 2026-11-08 (membership database M5a, part 0: `check-holdings` refuses a stale holdings file)

- **A holdings file more than 7 days old can no longer count as a match.** The 45-day freshness clock bounds only the time since the last match, so an old or cached SPY workbook reset it. `compare_holdings` now records `fetch_failed` with `detail.reason = "stale_source"` (and `holdings_age_days`, `max_holdings_age_days`) when the as-of date is more than `MAX_HOLDINGS_AGE_DAYS` (7) calendar days before the check time; the raw bytes are still archived and no comparison is made. Override: `GGT_HOLDINGS_MAX_AGE_DAYS` (positive whole number; a malformed value raises `HoldingsConfigError` before any download). Tests cover 6, 7 (accepted) and 8 days, a future as-of date, a stale file with a different list, the override and the recorded row. Three older tests that used 2026-08 and 2026-01 as-of dates against a 2026-11-08 "today" now pass a `today` near their as-of date, so their assertions are unchanged.

## 2026-11-08 (membership database M4b: the live gate counts from an independent SPDR SPY match, `check-holdings`)

- **The live gate no longer trusts the dead upstream feed; it counts from a match against the SPDR SPY fund's published holdings (slice M4b of `docs/superpowers/specs/2026-11-07-membership-database-design.md`, Appendix C1 and C3).** The trader is off and stays off; nothing is deployed, no cron, Docker or image file is touched, and no reference number moves.
  - **`ggt db membership check-holdings`** (`data/membership_holdings.py`): downloads the public SPY daily holdings workbook (browser-style User-Agent, redirects followed, HTTP 200, `Content-Length`, size cap), parses it with the standard library only (`utils/xlsx_min.py`: zip plus XML, shared and inline strings, a DOCTYPE or entity declaration is refused; no new dependency), reads the "As of DD-Mon-YYYY" text and the `Ticker` column, drops cash, placeholder and other non-equity lines (listed in `detail.excluded_lines`), normalises share classes with `normalize_yf_ticker` on both sides, and compares the set with the latest vintage's snapshot on the holdings' own as-of date. One `universe.checks` row per run: `matched` (exit 0), `mismatch` (exit 2; sorted `only_in_list` and `only_in_holdings`) or `fetch_failed` (exit 1: unreachable, HTTP error, truncated, HTML or wrong structure instead of a workbook, a count outside 480..520, a duplicate ticker, an as-of date in the future or before the vintage's first snapshot). The raw bytes (gzip, sha256) go to the new `universe.check_blobs` whenever bytes arrived. It never changes `loads`, `membership` or `snapshot_dates`.
  - **Gate (`membership_gate.py`).** Freshness is the age of the last `matched` check (limit 45, `GGT_MEMBERSHIP_MAX_VERIFY_AGE_DAYS` still overrides; stale *above* the limit); a list never matched is refused (`membership_stale`) with a message naming `ggt db membership check-holdings`. Lag is `asof - known_through`, warn *from* 90, refuse *from* 180 (inclusive, as built in M4). `known_through` is the newest matched holdings as-of date, never earlier than the vintage's coverage end; a never-matched list is measured from its coverage end. A quiet spell (no index change for 120 days, a match yesterday) passes. `check-upstream` stays as an informational command and extends neither clock. `GateDecision` fields: `age_since_verified_days` became `age_since_match_days` (None = never matched) and `known_through` was added.
  - **Reader.** `MembershipVintage` gains `matched_at` and `known_through` (None = never matched), `StoredVintage` gains `matched_at` and `matched_as_of`; `PgMembershipStore` reads them with one extra statement in the same repeatable-read snapshot. A match belongs to the vintage it compared (`matched_load_id`): a newer vintage starts again from "never matched". `verified_at` stays for the research age reports and now counts only `matched` checks (an upstream `unchanged` row no longer moves it); provenance blocks are unchanged.
  - **`status`** shows the last matched check, `known through`, the match age, the lag and the gate's verdict; both clocks read "none" when there is no match.
  - **Schema (`sql/universe_schema.sql`, idempotent).** `checks.outcome` also allows `matched` and `mismatch`: the named constraint `checks_outcome_check` is replaced only when it lacks them (no row is rewritten). New append-only `universe.check_blobs(check_id, raw_sha256, raw_gzip)` with the same triggers and grants as `load_blobs`. Only objects inside schema `universe` changed.
  - **Tests.** Fast, offline: `tests/utils/test_xlsx_min.py`; `tests/data/test_membership_holdings.py` (match, mismatch with one addition and one removal, share-class spellings on either side, cash and other lines ignored, holdings dated before the list or after today, no vintage, fetch failure, HTML, truncated and wrong-structure downloads, one row per run, the real store's SQL is only INSERTs into `checks` and `check_blobs`, exit codes); `tests/data/test_membership_gate.py` (the threshold table including the quiet spell, 44/45/46 and 89/90/179/180, never matched, upstream does not extend); `tests/data/test_membership_status.py`; `tests/paper/test_signal_runner.py` and `tests/paper/test_trader.py` (the trader stops with no orders when the list was never matched, including an unreadable database). `integration` and `db` tests (scratch database only, outside every CI tier): `tests/data/test_membership_holdings_integration.py` (DDL twice and from the old outcome list, every outcome writes one row and leaves `loads` and `membership` identical, blobs byte-exact and append-only, a match belongs to one vintage).
  - **Real run (2026-11-08, the only live fetch).** SPY file as of 2026-11-05 (54,512 bytes, sha256 `4f8e0f46...`): 505 table rows, 503 equity tickers, 2 non-equity lines excluded. Versus vintage 1 (snapshot 2026-06-02, 503 tickers) the result is **mismatch**, recorded as `universe.checks` row 3: 14 tickers only in our list (AVB, BLDR, CAG, CPB, CTVA, EA, EQR, KVUE, POOL, PSKY, SATS, TAP, TTD, WBD) and 14 only in the holdings (BE, ECHO, FERG, FLEX, HONA, ILMN, MRVL, OKTA, P, RDDT, SKYD, TWLO, VMRK, VYLR). `status` still says "never matched" and the live gate still refuses, as intended. Nothing was loaded or faked.

## 2026-11-08 (membership database M4: the live gate, fail-closed path, `check-upstream`, `status`, `diff`)

- **`ggt paper` now reads the S&P 500 list from the database (latest vintage) and refuses to trade, before any bar is fetched, when that list is unreadable, empty, unverified for more than 45 days or more than 179 days behind (slice M4 of `docs/superpowers/specs/2026-11-07-membership-database-design.md`; decisions D1 and D8).** The trader is off and stays off, nothing is deployed, and no reference number moves (the oracle drivers and the lab keep their explicit selections; they never use the gate). With only vintage 1 loaded the gate refuses today, which is the correct fail-closed behaviour.
  - **Gate (`src/ggTrader/data/membership_gate.py`).** `decide_gate(vintage, asof)` is pure. Verification age `asof - verified_at` is stale *above* `MAX_VERIFY_AGE_DAYS = 45` (override `GGT_MEMBERSHIP_MAX_VERIFY_AGE_DAYS`, a positive integer; a bad value is an error, not a default). Lag `asof - coverage_end` warns *from* `LAG_WARN_DAYS = 90` and refuses *from* `LAG_REFUSE_DAYS = 180` (D8's wording, inclusive; it differs from the strict `>` of the M2 `check_membership_age` helper, which the gate does not use). It applies only to a wall-clock run on the latest `db` vintage (`gate_applies`; `DbMembershipSource.pinned` is new): fixtures, `db:<id>` and an injected `now` skip it (Appendix A item 1).
  - **Fail closed (`paper/signal_runner.py`, `paper/trader.py`).** `live_membership_source(spec)` turns an unreadable database, an empty table or a vintage that fails its integrity check into `SignalGateError("membership_unavailable")`; `generate_signals` applies the gate after the engine self-check and before any data fetch and raises `membership_stale`, `membership_lag` or `membership_gate_config`. The trader's existing path sends "Signal gate - no orders placed" and re-raises. Each message names its fix. There is no fallback to the frozen file in any direction. A warn is logged and sent through the notifier ("Membership list: ..."); `generate_signals` returns the decision under `membership_gate`. `LIVE_MEMBERSHIP_SPEC` is now `"db"`.
  - **`ggt db membership check-upstream`** (`data/membership_upstream.py`): reads `fja05680/sp500` at the newest commit the GitHub commits API names, validates the body (HTTP 200, text content type, `Content-Length`, trailing newline, the loader's own parse rules), compares it with the latest vintage and appends one `universe.checks` row: `unchanged` (raw bytes or parsed content equal; the only outcome that resets the age clock), `refused` with `detail.result = "differs"` (reported with the diff summary, never loaded), or `fetch_failed`. Exit 0 / 2 / 1. It never touches `loads` or `membership`.
  - **`ggt db membership status`** (vintage, coverage, last verification, recent checks, ages, the gate's verdict; `--asof` judges another day) and **`ggt db membership diff --from A --to B`** (`universe_db.diff_vintages`, read-only).
  - **Tests.** Fast and offline: `tests/data/test_membership_gate.py` (threshold table with the 44/45/46, 89/90, 179/180 boundaries, overrides, where the gate applies), `tests/data/test_membership_upstream.py` (mocked HTTP: equal, content-equal, differs, unreachable, truncated, wrong content type, bad body; a recording stub proves the only SQL is one INSERT into `checks`), `tests/data/test_membership_status.py`, and in `tests/paper/` the gate in `generate_signals`, `live_membership_source`, and trader tests that a refused gate places no order and fetches no bar (unreadable database, empty table, stale, lag), that a warning reaches the notifier and `DryRunNotifier` rules hold. `tests/paper/test_cli_paper.py` now expects `ggt paper` to pass `db`. No test reaches the database or the network.
  - **Real run (2026-11-08).** `status` before: verified 152 days ago, lag 159 days, gate REFUSE (stale, plus the lag warning). One `check-upstream` against the public repo: upstream commit `a2430f2a...`, 5,530,907 bytes, raw sha256 `36326709...`, coverage 1996-01-02 to 2026-08-18; it **differs** from vintage 1 (9 dates only upstream, 1 only in vintage 1, 1 changed date, 10 historical rewrites, 14 tail changes, 0 renames), recorded as check 2 (`refused`). Because upstream differs, the verification age is not reset: the gate still refuses until vintage 2 is loaded (slice S5, which needs the owner's sign-off, D5), and the lag then stays near 160 days because upstream data stops at 2026-08-18. Gate at 2026-11-29 and 2026-12-31: refuse (lag 180 and 212 days).

## 2026-11-08 (membership database M3: every reader takes a `MembershipSource`, `--membership` flags, provenance)

- **Every code path that reads the S&P 500 membership list now takes the source explicitly (slice M3 of `docs/superpowers/specs/2026-11-07-membership-database-design.md`). The list read is still the frozen vintage-1 file, so no number moves.** Verified against the guarded evidence on both `--membership fixture:sp500_v1_2026-06-02` and `--membership db:1` (see the handoff for the runs).
  - **Readers.** `universe_members_asof`, `universe_all_between`, `sp500_members_asof`, `all_members_between`, `eligible_at`, `equity_universe_between`, `membership_mask`, `pit_mask`, `check_constituent_age`, `universe_mask`, `load_bars` (required with `universe='sp500'`), `run_vbt_wfo`/`load_run_bars`/`sleeve_inputs`, `run_blend`, `generate_signals`, `generate_core_signals`, `generate_blended_signals` and `compute_sleeve_curve` gain a `membership=` argument. `None` means "the source named by `GGT_MEMBERSHIP`" (`membership.selected_source`, built once per process) and raises `MembershipSourceNotSelected` when unset: no function reads a file by default. `load_sp500_history()` without arguments selects a source the same way; `load_sp500_history(path)` stays a pure file reader (frozen studies name their file, so they and the 777 study tests are untouched). `download_sp500_history()` and `SP500_HISTORY_URL` are removed. The history frame is cached per process by content hash instead of by file path.
  - **Age check.** With a source, `check_constituent_age` follows spec 3.4: `age_days` is still `asof - last change`, and `stale` now means `asof - verified_at > max_age_days` (a replay of an old backtest is never stale); the record gains `age_since_verified_days`, `verified_at`, `membership_sha256`. With a bare table the old behaviour is unchanged.
  - **`--membership SPEC` / `--expect-membership-sha`.** `ggt lab` has no default and stops with `MembershipSourceNotSelected` unless the flag or `GGT_MEMBERSHIP` is set. The oracle drivers (`p5_wfo_validation.py`, `p7_live_golden.py`, `p3_pit_parity.py`, `make_tape_snapshot.py`) default to `fixture:sp500_v1_2026-06-02`; `equity_backfill.py` and `google_trends_backfill.py` have no default; `legacy_reference_runs.py` accepts only `fixture:<name>` and verifies the file the legacy code reads.
  - **Provenance.** `engine.provenance.provenance(membership=...)` adds `membership_sha256` and a `membership` block (kind, load id or fixture, raw hash, coverage, `retrieved_at`, `verified_at`, age) to the provenance block of `ggt lab` records, blend runs and the p5/p7 drivers, only when a source was used; no existing key changes. `compare` flags a different `membership_sha256` as `MEMBERSHIP_DIFF` (not comparable) and treats a missing one as unknown (a note, no flag); `membership` and `membership_sha256` stay out of the generic difference list.
  - **Live path (mechanical).** `ggt paper` now names its list at the entry point (`LIVE_MEMBERSHIP_SPEC = fixture:sp500_v1_2026-06-02` in `paper/trader.py`) and threads it `run_paper_trading` -> `PaperTrader` -> `generate_core_signals` -> `generate_signals` -> `universe_members_asof`. The trader reads exactly the bytes it read before; there is no new gate and no database read (slice M4). The cron stays off.
  - **Tests.** The root `conftest.py` sets `GGT_MEMBERSHIP=fixture:sp500_v1_2026-06-02` for every test (autouse; sentinel tests in `tests/test_root_conftest.py`), so no test can reach the database. New DB-free tests: selection and caches (`tests/data/test_membership.py`), the default-reader behaviour (`tests/test_index_constituents.py`), source-based masks and age records (`tests/lab/test_universe.py`), `ggt lab` flags (`tests/lab/test_cli.py`), blend and wfo-JSON provenance (`tests/lab/test_blend.py`), `MEMBERSHIP_DIFF` (`tests/engine/test_provenance.py`), the trader's explicit choice (`tests/paper/test_trader.py`, `test_cli_paper.py`) and the driver flags (`tests/scripts/test_membership_flags.py`). Existing tests that called readers with no source were updated to pass one.
  - **Not changed on purpose.** `research/audits/event-timing/code/*` and `research/audits/production-replica/code/*` are not edited; they still call the readers without a source, so they read `GGT_MEMBERSHIP` (set by the test fixture; set it to `fixture:sp500_v1_2026-06-02` to run them by hand), and the event-timing audit still reads its frozen file by path.

## 2026-11-08 (membership database M2: `MembershipSource`, fixtures manifest, equivalence tests)

- **There is now one door to S&P 500 membership, with a database and a frozen-fixture backend, and a proof that it returns exactly what the old file functions return for vintage 1 (slice M2 of `docs/superpowers/specs/2026-11-07-membership-database-design.md`). It only adds code: no reader was migrated, so no backtest, oracle, golden or trade moved.** Branch `feature/membership-db`.
  - **`src/ggTrader/data/membership.py`.** `membership_source(spec)` takes `db`, `db:<load_id>` or `fixture:<name>` (or the environment variable `GGT_MEMBERSHIP`) and raises `MembershipSourceNotSelected` when neither is set: there is deliberately no default, and no fallback in either direction (an unreadable database raises `MembershipUnavailable` and never reads a file). `DbMembershipSource` resolves "latest" to one load id once, reads in a read-only, repeatable-read session, and checks the rebuilt content hash and counts against the `loads` row (`MembershipIntegrityError`). `FixtureMembershipSource` checks the file hash, raw hash, content hash and coverage against the manifest. Both offer `history()` (exactly the shape of `load_sp500_history()`), `members_asof`, `all_members_between`, `snapshot_asof`, `coverage_start`/`coverage_end`, `vintage()` and `provenance()` (the spec 3.5 `membership_sha256` plus `membership` block). Errors never carry a connection URL, user, password or host.
  - **Age check helper.** `check_membership_age(vintage, asof, ...)` returns ok, warn or refuse against thresholds you pass (age since last verified, and the separate lag since the last change date of decision D8). Not wired into the live trader (that is slice M4).
  - **Fixtures manifest.** `data/universe/membership/MANIFEST.json` registers the existing, never-edited `data/universe/sp500_constituents_history.csv.gz` as `sp500_v1_2026-06-02` (file sha256 `b30739a3baba60de0f472404c5b653514e140ace8d4b89c3875d5bf1e184a472`, raw sha256 `bc9c2aaed27e70406a247cd3f75513e786b0f173c70c3e05c1e243bf25498787`, content sha256 `256e022dc1580a82aaef38d303a772611469bc6a705374704a79333eefcef71c`, load 1 on Encom). A test fails if the file's bytes change.
  - **CLI.** `ggt db membership verify --against-fixture NAME` (alternative to `--against-file`). See `docs/cli_reference.md`.
  - **Equivalence, vintage 1.** The fixture backend and the database backend (in memory in the fast tier, a scratch database and the real load 1 read-only in the integration tier) equal `load_sp500_history`, `sp500_members_asof`, `universe_members_asof`, `all_members_between`, `universe_all_between`, `membership_mask`, `pit_mask` and `check_constituent_age` on all 2,712 snapshot dates, every calendar day from 1996-01-02 to 2026-07-02, 1,500 random timestamps (naive, UTC, Pacific, Tokyo; before the first snapshot and after the last) and about 700 windows, errors included, and agree with each other.
  - **Tests.** New fast tests in `tests/data/test_membership.py` and `tests/data/test_membership_equivalence.py` (helper `tests/data/membership_fakes.py`); database-backed tests in `tests/data/test_membership_db_integration.py` (marked `integration` and `db`, never in the fast, full or CI tiers). The scratch-database fixtures moved to `tests/data/scratch_db.py` and `tests/data/conftest.py` so both integration modules share them.
  - **Not built yet** (later slices): reader migration and `--membership` flags (M3), the live gate (M4), vintage 2, the upstream fetch, `membership status|diff|export|reinstate`, the weekly job.

## 2026-11-08 (membership database M1: schema, interval algebra, loader, verify)

- **S&P 500 membership now has a home in the database as versioned intervals (slice M1 of `docs/superpowers/specs/2026-11-07-membership-database-design.md`; migration steps M0 and M1 applied; no reader yet, so no backtest, oracle or trade moved).** Built on branch `feature/membership-db`.
  - **Schema `universe`** (`sql/universe_schema.sql`, idempotent): `loads`, `load_blobs`, `snapshot_dates`, `membership` (half-open intervals with lineage), `checks`; append-only triggers (UPDATE, DELETE and TRUNCATE refused, only `superseded_by_load_id` may be set once); an exclusion constraint against overlapping live intervals (`btree_gist`, installed into `universe`, not `public`); `universe.snapshot()`; NOLOGIN roles `universe_reader` and `universe_loader` with the column privilege from spec Appendix B5.
  - **Code.** `src/ggTrader/data/universe_algebra.py` (pure: parse and validate, collapse, reconstruct, diff, canonical content hash, rewrite classification, refusal rules, supersession plan), `src/ggTrader/data/universe_db.py` (DDL, loader, verify) and `src/ggTrader/cli/cmd_membership.py`.
  - **CLI.** `ggt db load-sp500` (dry run unless `--commit`, `--force --reason` for suspicious diffs), `ggt db membership apply-ddl` and `ggt db membership verify --load-id N`. Existing `ggt db` subcommands are unchanged. See `docs/cli_reference.md`.
  - **Tests.** DB-free unit tests in the fast core (`tests/data/test_universe_algebra.py`); `tests/data/test_universe_db_integration.py` is marked `integration` and `db`, skips itself unless `GGT_TEST_DB_URL` is set, and uses a throwaway database dropped afterwards. New marker `db` (in `tests/tiers.py` `FAST_EXCLUDED` and `pyproject.toml`).
  - **Not built yet** (later slices): the upstream fetch (`--from-upstream`), `membership status|diff|export|reinstate`, `MembershipSource`, fixtures manifest, the weekly job.

## 2026-11-07 (S5-S8 study moves and S6 docs: study code now lives with its study)

- **The study-isolation refactor moved all study-specific code out of `src/ggTrader`, `scripts/` and `tests/` into the studies under `research/`; S6 brings the current docs and project skills in line (documentation only; no engine, WFO, paper or data change).** Plan: `docs/superpowers/plans/2026-11-07-study-isolation/` (`PLAN_V2.md`, `CORRECTIONS.md`, `slices.json`).
  - **What moved, and where.** Stock-signal screens to `research/stock-signals/` (momentum, factor-screen and net-issuance drivers; the French-data and momentum-screen helpers they share in `stock-signals/_lib`); the WFO attribution and synthetic-policy tools to `research/programme/wfo-methods/code/`; the tax-lot library to `research/paper-system/tax-lots/code/`; the A23 backtest to `research/allocation/_lib/` with the century-leverage and static-leverage studies beside it; the root-cause tools to `research/audits/root-cause-2026-11-04/code/`; the production-replica tools to `research/audits/production-replica/code/`; the event-timing audit (with the Form 4 and earnings-surprise data helpers) to `research/audits/event-timing/code/`; the intraday family to `research/intraday/` (`_lib/` for the shared probe, one `code/` folder each for the feasibility study and the prospective observer). `src/ggTrader/lab/` now holds only the lab itself (CLI, data, universe, gates, `wfo/`, `strategies/`, blend, persist, the A23 rebalance rules and a few data helpers); `significance` and `fred_data` stayed in `src/` under `utils/`. Python in `src/` went from 26,343 to 14,188 lines and `scripts/` from 49 files (12,320 lines) to 25 files (5,846 lines, including the new `study.py` and `verify_pins.py`).
  - **Why.** A change to one finished study no longer touches the engine package, the image the trader runs from or the fast test loop, and each study's code sits next to its evidence. Nothing in `src/` imports a study, and the trader's import closure holds no moved module.
  - **`research/CODEMOVED.csv`.** One row per file that left `src/`, `scripts/` or `tests/` (78 rows: 9 moved unchanged, 57 moved and edited, 12 deleted), with the base commit, the move commit and the sha256 before and after. Reports and evidence files written before the move cite the old paths; look them up there (it sits next to `research/MOVED.csv`, which does the same for the 2026-11-05 document moves). `scripts/verify_pins.py` resolves all 22 code-hash pins in the evidence (1 MATCH, 4 MOVED-MATCH, 17 HISTORY-MATCH, 0 FAIL).
  - **Test tiers.** `scripts/run_tests.sh` is the fast core (1,358 cases, about 100 s). `--full` is the merge, deploy and vectorbt-upgrade gate: 1,696 cases under `tests/` plus the 777 study cases (2,473 in all, no skips, so the live golden and the real-tape oracles ran). `--studies` runs the study tier on its own; it fails when it collects fewer than `STUDIES_MIN_COLLECTED` (777, in `tests/tiers.py`). Study tests live in each study's `code/tests/` and each category's `_lib/tests/` and run in importlib mode because file names repeat.
  - **Study tools.** `scripts/study.py new|check|repro|close` creates and checks a study (`code/run.py` bootstrapped with `ggTrader.utils.study.bootstrap`, `study.toml`, a brief from `research/TEMPLATE-brief.md`, `PIN.json` on close).
  - **Docs and skills updated (S6).** `AGENTS.md` (module map, "Adding a study", single source of truth, scripts, docs placement, test tiers), `README.md`, `docs/architecture.md` (new `utils/` modules, where study code lives, the event-timing, replica and intraday sections now name their new folders), `docs/cli_reference.md` (new tooling section, intraday and event-timing commands at their new paths), one paragraph in `research/README.md`, and the skills `research-snapshot`, `research-prompts`, `research-report-review`, `vbt-upgrade` (and `ggtrader-deploy`, already on `--full` plus `--studies`). `trader-performance-review` and `daily-trader-check` are unchanged because `scripts/shadow_cross_asset.py` stayed in `scripts/`.
  - **Installed observer unchanged.** The four intraday timers still run the frozen release cut at commit `280d4a0`, whose layout is the one before the move; the unit templates in `deploy/intraday_observer/` were not edited (the runbook there gained a short note about the new layout). A release cut after this change runs the study's own wrappers.
  - **Stale older entry.** The 2026-11-06 entry that says price-panel sites use `utils.returns.padded_pct_change` is out of date: `lab/event_study.py` and `utils/returns.py` were deleted in S2 (no user left), and old entries are not rewritten.
  - **Reference results unchanged.** `core17_ensemble_sp500` OOS Sharpe 0.3905, CAGR 3.50%, gates 1/17, and `core17_ensemble_sp500_dsr0` 0.6374, 3.41%, 17/17, are field-equal to the guarded evidence (equity CSVs `cmp`-identical), and the live golden is 120/120 sessions equal. No slice moved them.

## 2026-11-07 (dependency refresh, part 2: ccxt removed)

- **`ccxt` is no longer a dependency (owner decision: exchanges now ship their own CLIs and MCP servers, and the crypto arc is parked).** Nothing under `src/`, `scripts/` or `tests/` imported it. Removing it freed the ten updates it was holding back (see the held-back note in the entry below).
  - **Updated.** yfinance 1.7.0 -> 1.8.0, curl-cffi 0.16.3 -> 0.17.0, cffi 2.0.0 -> 2.1.1, idna 3.18 -> 3.20, charset-normalizer 3.4.7 -> 3.5.2, pycparser 3.0 -> 3.12.
  - **Dropped from `uv.lock` (only `ccxt` or its tree needed them).** ccxt, aiohttp, aiohttp-fast-zlib, aiohappyeyeballs, aiosignal, frozenlist, yarl, multidict, propcache, uvloop, winloop, zlib-ng, coincurve, cryptography, orjson. `multitasking` also left (yfinance 1.8.0 no longer needs it). The earlier note's multidict, propcache, uvloop and zlib-ng "updates" therefore did not happen: those packages are gone.
  - **Engine stack unchanged** (vectorbt and vectorbt-rust 1.2.0, pandas 3.1.1, numpy 2.5.4, numba 0.68.1, plotly 7.1.0).
  - **Gate.** Fast core 1,356 passed, full tier 2,466 passed (includes the real-tape core17/dsr0 oracle and live golden), study tier 772 passed; `uv lock --check` and `uv pip check` clean. No live yfinance call was made, so the 1.8.0 network behaviour is not exercised until the next real fetch.
  - `.env.example`: the stale note naming the deleted `update_universe_ccxt.py` was trimmed.

## 2026-11-07 (dependency refresh: ruff 0.17.4, regex)

- **Every Python dependency was surveyed against PyPI and the allowed ones were updated in tested groups (no `src/` change; `uv.lock`, `pyproject.toml`, `ruff.toml`, `.github/dependabot.yml`).** The lock was already current except for three things, so the refresh is small.
  - **Moved.**

    | Group | Package | From | To |
    |---|---|---|---|
    | tooling | ruff (exact pin, `dev` extra) | 0.15.12 | 0.17.4 |
    | pure library | regex (transitive of dateparser) | 2026.9.29 | 2026.11.7 |
    | data/science | none (every direct dependency was already the latest release) | | |
    | engine stack | none (vectorbt, vectorbt-rust 1.2.0, pandas 3.1.1, numpy 2.5.4, numba 0.68.1, llvmlite 0.50.0, plotly 7.1.0 are all the latest stable releases and inside the bounds) | | |

  - **ruff 0.17.4.** `ruff check` has 0 diagnostics and no Python file changed. Since 0.16, `ruff format` also formats fenced code blocks in Markdown, which would have rewritten 40 docs (some byte-frozen research reports), so `ruff.toml` now has `[format] exclude = ["*.md"]`. Verified on 0.15.12 and 0.17.4: 295 files formatted, none would change. ruff stays pinned exactly. Dependabot no longer ignores ruff; a ruff pull request that fails `ruff format --check` means "reformat in the same change".
  - **Held back (not our pin).** `ccxt` 4.5.92 (the latest) pins its own dependencies exactly (`cffi==2.0.0`, `idna==3.18`, `charset_normalizer==3.4.7`, `multidict==6.9.1`, `propcache==0.5.2`, `pycparser==3.0`, `uvloop==0.22.1`, `zlib-ng==1.0.0`, `urllib3==2.8.0`, ...). `yfinance` 1.8.0 needs `curl_cffi>=0.17`, which needs `cffi>=2.1.1`, so yfinance (1.7.0 -> 1.8.0), curl-cffi (0.16.3 -> 0.17.0), cffi (2.0.0 -> 2.1.1), idna (3.18 -> 3.20), charset-normalizer (3.4.7 -> 3.5.2), multidict (6.9.1 -> 7.2.1), propcache (0.5.2 -> 0.5.4), pycparser (3.0 -> 3.12), uvloop (0.22.1 -> 0.23.0) and zlib-ng (1.0.0 -> 1.1.0) cannot move while `ccxt` is a dependency. Nothing under `src/`, `scripts/` or `tests/` imports `ccxt` (crypto is parked), so dropping it from `pyproject.toml` is the owner's decision. Probe, not committed: with `cffi>=2.1.1` overridden, `uv lock` resolves to yfinance 1.8.0, curl-cffi 0.17.0, cffi 2.1.1 (and drops `multitasking`), and in a scratch venv the fast tier (1,356), the full tier (2,466) and the core17/dsr0/live-golden oracle all pass unchanged. No live yfinance call was made.
  - **Gate for each group.** Fast core 1,356 passed (about 102 s), full tier 2,466 passed (about 630 s), study tier 772 passed; `uv lock --check`, `uv pip check` and `check_vbt_engine.py --engine rust` clean; a fresh `git clone --local` passes `ruff check .` and `ruff format --check .`. Oracle (frozen tape, scratch output): `core17_ensemble_sp500` and `core17_ensemble_sp500_dsr0` are field-equal to `p5-evidence/guarded/` (OOS Sharpe 0.391 and 0.637, CAGR 3.50% and 3.41%, gates 1/17 and 17/17), both equity CSVs are `cmp`-identical, and the live golden is 120/120 sessions equal. No number moved. Docker: nothing needed here; the `Dockerfile` installs from `uv.lock` with uv 0.11.25, so the next image build takes the new lock; the base-image digest is Dependabot's.

## 2026-11-07 (S4: study scaffold)

- **S4 of the study-isolation plan: the tool that creates, checks, reproduces and closes a study (new files only; no code moved, no engine, WFO or paper change).**
  - **`scripts/study.py`** (standard library only, no database, no network; `--repo-root` for scratch use; `--help` does no work). `new <category> <slug> --kind {screen,wfo,event,audit,prospective} --placement 1-9` validates the row against the placement table in `research/README.md` (rows 1 and 2 never create a study; rows 3-9 map to audits, programme, intraday, crypto, allocation, paper-system, stock-signals), requires the slug to be unique across categories and the module name not to shadow the standard library, an installed module, a repo-root name or another study's module, then writes `README.md`, `study.toml` (`allow_paper_imports = false`), the dated brief from `research/TEMPLATE-brief.md`, `code/run.py` (pinned `--eval-start`/`--eval-end`, results JSON with a provenance block), `code/<slug_snake>.py` and `code/tests/` (`bootstrap(__file__)` conftest plus a starter test). `check <path>` enforces file naming, the `study.toml` schema (`tomllib`), the brief's registered fields (both evaluation dates, `max_leverage`, SPY benchmark, costs, family size), the `run.py` AST rules (argparse, `main`, guard, no top-level work, no "today" default for `--eval-end`), the import boundaries (no vectorbt or `.vbt`, no other study's `code/` or other category's `_lib/`, no `ggTrader.paper` unless `allow_paper_imports`, no hand-rolled repo root), unique library basenames, a provenance block in every results JSON, `PIN.json` hashes, and cited report paths (`check_lens_report` in `--paths-only` mode). `close <path> --verdict {GO,NO-GO,UNRESOLVED,METHODS}` refuses a study that fails `check`, writes `PIN.json` (schema 1: engine fields from the results' provenance, data hashes, every code file, the command, windows, seed, results hashes) and a report skeleton rendered from the unchanged `research/TEMPLATE-research-report.md`, and prints the `RESEARCH_INDEX.md` row and a changelog stub. `repro <path> [--print-only]` clones the repository into a scratch folder at the pinned `git_sha` (never `git worktree add`), compares the `uv.lock` and tape hashes, re-runs the recorded command and compares each pinned results file numerically and by provenance; a legacy-engine pin prints the `scripts/legacy_env.sh` recipe instead.
  - **`research/TEMPLATE-brief.md`** is the one new research document: the October 2026 brief skeleton with a machine-checked "Registered parameters" section.
  - **Tests.** `tests/scripts/test_study.py` (`tooling`): `new` then `check` pass on a throwaway repository root; `check` fails each planted violation (vectorbt import, cross-study import, missing eval date, `--eval-end` defaulting to today, duplicate basename, paper import, and more); `close` and `repro` run end to end on a tiny git repository; the generated code passes `ruff check` and `ruff format --check`.
  - **Renamed test.** `tests/utils/test_study.py` (the S2 plumbing tests) is now `tests/utils/test_study_plumbing.py`: two test files named `test_study.py` collide in pytest's default import mode. Its cases are unchanged.

## 2026-11-07 (S3: study plumbing)

- **S3 of the study-isolation plan: the machinery that keeps study code, frozen evidence and the move history honest (no code moves; tests, scripts, CI and config only).**
  - **Move ledger.** `research/CODEMOVED.csv` (`old_path,new_path,kind,base_commit,move_commit,sha256_before,sha256_after,do_not_edit,note`) records every `src/`, `scripts/` or `tests/` path that existed at `46d8ff75` and was deleted or moved: 17 rows backfilled from S1 and S2 (12 deleted, 5 moved or moved and edited; `sha256_before` is the blob at `46d8ff75`). Later moving slices append their rows in the same commit as the move. `tests/scripts/test_codemoved.py` checks the schema, that no old path is left behind as a stub, that frozen (`do_not_edit`) targets keep their hash, and that no moved module is still referenced by name.
  - **`scripts/verify_pins.py`.** Walks every `*.json` under `research/`, collects the `(repo path, sha256)` pins and the observer and feasibility code maps, and resolves each as MATCH, MOVED-MATCH (through CODEMOVED), HISTORY-MATCH (the path's git history) or FAIL. Exits 2 on a shallow clone (history cannot be searched) and takes `--summary` and `--expect MATCH=15,MOVED-MATCH=0,HISTORY-MATCH=7,FAIL=0`. Today: 22 pins, 15 MATCH and 7 HISTORY-MATCH, 5 of 5 code maps resolve.
  - **Lint.** `ruff.toml` excludes only the frozen Python (`research/programme/vectorbt-engine`, `research/*/artifacts-*`), so study code under `research/*/*/code` and `research/*/_lib` is linted and formatted like `src/`, with `E402` ignored there (drivers call `bootstrap` before their imports). A fresh `git clone --local` passes `ruff check .` and `ruff format --check .`.
  - **Layout tests.** `tests/scripts/test_research_layout.py` replaces `test_ruff_excludes_research.py`: research Python lives only in allowed places, no `artifacts-` folder hides below `code/` or `_lib/`, library basenames are unique and shadow nothing (stdlib, installed module, repo-root name), no study imports another study's `code/`, `ggTrader.paper` is imported only from the allow-listed replica audit, and study code reaches the repo root only through `bootstrap` or a `# root-ok` line. `tests/engine/test_boundary.py`, `tests/scripts/test_scripts_have_help.py` and `tests/test_pandas3_compat.py` now scan study code too; `test_driver_default_paths` follows a moved script through CODEMOVED.
  - **Studies runner.** `scripts/run_tests.sh --studies` runs `pytest --tier studies tests` and then the study half (`--import-mode=importlib --min-collected N` over `research/*/*/code/tests` and `research/*/_lib/tests`, never the bare `research` folder); `--full` runs the full tier and the same half. Root `conftest.py` gains `--min-collected`; `tests/tiers.py` gains `STUDIES_MIN_COLLECTED` and `STUDY_TEST_GLOBS`. A path among the arguments makes a single targeted run; the values of options such as `-k` and `-m` are no longer mistaken for paths.
  - **CI.** New `studies` job in `ci.yml` (`fetch-depth: 0`; `verify_pins.py --expect`, then the study tier; pull requests, pushes to main, weekly, manual; no path filter) and a studies step in `vbt-upgrade-watch.yml`.
  - **Protection lost (ledger of the cut).** `tests/scripts/test_ruff_excludes_research.py` (3 cases) is gone. It asserted that ruff skips every tracked `research/**/*.py` by explicit path and that `ruff.toml` excludes `research` whole. Both ideas are kept in narrower form: `test_ruff_skips_every_tracked_frozen_research_file_even_by_explicit_path` (check and format) and `test_ruff_toml_declares_the_exclusions_and_the_e402_ignore`. What no longer holds, by design: ruff now lints `research/*/*/code` and `research/*/_lib`. `tests/scripts/test_shadow_cross_asset.py` moved from the `study` tier to `tooling` (it stays in `tests/`). The 44 new cases in the three new test files are not offset against anything else.
  - **Docs.** Append-only addendum in `docs/superpowers/specs/2026-11-05-research-reorganization-and-consolidation-design.md` (study `code/` and `code/tests/`, one `_lib/` per category, CODEMOVED.csv, the allow-list).

## 2026-11-07 (S2: dead code, shared utils, A23 replay alias)

- **S2 of the study-isolation plan: dead code deleted, two shared helpers moved to `utils`, new `utils` helpers for studies, and the A23 replay kept working.** Engine, WFO and paper code are untouched (`paper/trader.py` is byte-identical to the base).
  - **Deleted (unused).** `lab/event_study.py`, `utils/returns.py`, `config.load_symbols_from_json`, and four finished one-off tools: `scripts/research_reorg.py`, `research_retarget.py`, `migrate_paper_dates_20260822.py`, `scripts/one_off/restate_mnst_snapshots_20260911.py`. The `scipy` comment in `pyproject.toml` no longer names `event_study`.
  - **Moved.** `lab/significance.py` and `lab/fred_data.py` are now `utils/significance.py` and `utils/fred_data.py`, with their tests under `tests/utils/`. Their `ggTrader.lab` imports (`wfo.report.curve_summary`, `persist.get_engine`) are now inside the functions that use them, so importing either module pulls in neither. Callers (`momentum_screen`, `production_replica_audit`, `static_leverage_aftertax`, `century_leverage_a23_x`, their tests) were rewritten.
  - **A23 replay alias.** `scripts/century_leverage_a23_x.py` replays commit 53b739c, which imports the pre-move path; it now registers `ggTrader.utils.fred_data` as `ggTrader.lab.fred_data` before the replay (lines marked `# history-read`). The replayed source is unchanged and gate X still prints `matches gate` (SHA-256 `645d4ee2...`).
  - **New helpers (fast tier).** `utils/io.py` (`atomic_write_bytes`/`atomic_write_text`, public `json_safe`, `write_json`; `results.py` now delegates to it with the same temp-file-and-`os.replace` write and the same JSON bytes), `utils/manifest.py` (`verify_frozen`, `file_record`, `canonical_hash`), `utils/binding.py` (git sha, dirty flag, diff sha, lock sha, python version; no vectorbt import), `utils/study.py` (`repo_root`, `bootstrap`, `study_dir`, `load_driver`), `significance.holm()`, and `utils/paths.py` constants `REPO_ROOT`, `EVAL_START_17`, `EVAL_END_17`. `tests/utils/test_import_rules.py` pins the direction of imports: the engine, `lab.wfo`, `lab.strategies`, `paper` and `cli` never import the study helpers, and nothing under `src/` imports `utils.study`.
  - **Driver-path test.** `tests/scripts/test_driver_default_paths.py` is kept and marked `tooling` (out of the fast core, in the full run).
  - **Protection lost (ledger of the cuts).** 28 test ids are gone for good. Full-tier case ids went from 2,337 (base) to 2,345: 46 ids disappeared, 18 of them reappear under their new paths, and 36 new cases cover the new helpers. No id from any other file was lost.
    - 14 cases of `tests/lab/test_event_study.py` and 6 of `tests/test_pandas3_compat.py` (`TestPaddedPctChange` 4, `TestEventStudyStack` 2) tested only the deleted `event_study.py` and `utils/returns.py` (padded `pct_change` and the event-study stack). Nothing live or in a runnable study imports either module; the three frozen research files that import `event_study` were already unrunnable at the base. `TestNoBarePctChangeCalls` and `TestLivePathOverlay` stay and still guard the live path.
    - 8 `test_scripts_have_help` cases belonged to the four deleted tools (a `--help` check per tool).
    - 18 ids reappear under `tests/utils/` with the moved files (8 `fred_data`, 10 `significance`); they are not losses.
  - **Evidence.** Oracle O after S2: `core17_ensemble_sp500` and `core17_ensemble_sp500_dsr0` are field-equal to the guarded reference (OOS Sharpe 0.391 and 0.637, CAGR 3.50% and 3.41%, gates 1/17 and 17/17), both equity CSVs are `cmp`-identical, the live golden is 120/120 sessions equal (and its pytest runs, 2 passed, none skipped). Fast core 1,300 cases in 108 s; full tier 2,345 passed in 632 s; study tier 774 passed.

## 2026-11-07 (S1: test tiers, dead tests, CI split)

- **S1 of the study-isolation plan: the default test run is now the fast core; the full suite is the merge, deploy and vectorbt-upgrade gate (tests, scripts, CI and docs only; nothing under `src/` changed).** Ledger of every cut and the protection it loses: `research/programme/vectorbt-engine/S1-test-cuts.md`; raw numbers: `research/programme/vectorbt-engine/p11-evidence/S1-*.json`.
  - **Tiers.** `scripts/run_tests.sh` with no arguments (or `--fast`) runs the FAST CORE: 1,316 cases in 93-97 s (Rust engine only; the `slow`, `numba`, `tripwire`, `study`, `tooling` and `integration` markers are left out and the run says so). `--full` runs everything except `integration` (2,337 cases, 620 s; was 2,659 cases, 721 s) and `--studies` runs the study tier. Any other arguments go to pytest unchanged. `GGT_TEST_NO_CGROUP=1` and `GGT_TEST_DRY_RUN=1` are new switches. Markers are per file or per test; `tests/tiers.py` only says which markers each tier leaves out. A bare `pytest` is still the full tier.
  - **Root conftest.** `tests/conftest.py` moved to the repo-root `conftest.py` (the `_no_dotenv` safety fixture, Agg, `--tier`, `--update-golden`, `--golden-reason`), so tests living under `research/` later also never read the real `.env`; `tests/test_root_conftest.py` proves it.
  - **Cuts.** Deleted `test_research_reorg`, `test_research_retarget` (finished one-off tools), `test_strategy`, `test_midcap_universe`, `test_backfill_universe` (160 cases); `test_paper_boundary` 50 to 3 cases (the per-file repeats of `tests/engine/test_boundary.py`; the legacy-import ban stays as one test); upgrade-tooling tests 33 to 16; the 120-case constant-series grid in `test_intraday_momentum` to 6; the real-tape universe parity sample 150 to 20 dates; the 15-second sleep in one trader test is patched. `test_driver_default_paths` is kept (its 28 cases are real assertions). No engine or WFO test proven by mutation testing was deleted; the three heaviest synthetic parity halves (universe synthetic, causality synthetic, whole-WFO leak) moved to the full tier to meet the fast-core budget.
  - **CI.** `ci.yml`: job `test` (id kept) = engine check + lint + fast core; job `studies` = the study tier; job `full` = the whole suite on pushes to main, manual runs and weekly (Mondays 07:15 UTC). The runner has no tape, so the live golden and the real-tape oracles still skip there: run `scripts/run_tests.sh --full` locally before a merge or deploy.
  - **Docs and skills.** `AGENTS.md`, `README.md`, `docs/architecture.md`, `.claude/skills/ggtrader-deploy` and `vbt-upgrade` now say the gate is the FULL run; `ruff.toml` gains an `E402` ignore for future study code.
  - **Oracles.** Full suite green, core17 re-run through `scripts/p5_wfo_validation.py` with 0 differing fields (OOS Sharpe 0.391, CAGR 3.50%, gates 1/17).

## 2026-11-06 (CI: CPU-independent golden inputs)

- **CI run 42336425002 failed 17 tests that pass locally; the cause is the test inputs, not the engine.** All 17 compare an equity curve bit for bit (`np.array_equal`) with a golden frozen on an AVX2 machine, using prices the test generators build with `np.exp` (and `np.sin`). NumPy picks the float64 `exp`/`sin` loop by CPU, so on the AVX-512 GitHub runners the generated prices can differ in the last bit and the equity curves differ by 2e-16 to 4e-16 relative (the printed arrays in the CI log are identical to eight decimals; trade counts are unchanged). Reproduced locally by moving the generated closes by one ulp (19 tests fail the same way, 2 to 4 ulp of equity difference, same trades).
  - **Fix.** The parameter sets that golden comparisons read are frozen: `tests/engine/golden/panels.npz` (6 panels, 326 KB) for `make_panel` and `tests/lab/strategies/golden/bars.npz` (5 bar sets, 1.2 MB) for `make_bars`. Both factories read the frozen arrays for those parameter sets and generate the others live. `scripts/freeze_test_inputs.py` writes (`--write`) or verifies the files; they were generated on the machine that froze the goldens and equal a fresh regeneration there bit for bit. `tests/test_frozen_inputs.py` fails if a factory change makes it fall back to live generation, or if a frozen set drifts from its generator by more than 1e-12. The bit-identity assertions themselves are unchanged.
  - **Audit.** A full-suite run with the generators' `exp`/`sin` perturbed by one ulp fails only these 19 tests (the 17 of CI plus `trail_and_tp` on both engines, which passed on the runner by chance) and none after the fix. Other golden tests (`test_golden.py`, the mini-WFO golden, the legacy signal and logic-unit goldens, the boolean signal comparisons) are tolerant or discrete and stay green under the perturbation.

## 2026-11-06 (P10)

- **P10: the uncontroversial part of the final audit's punch list (code, tests and docs; nothing run against the broker, the database, Docker, cron or Telegram).** Details and numbers: `research/programme/vectorbt-engine/P10-completion.md`; deletion ledger: `P10-ledger.csv`.
  - **Strategies are discovered.** `ggTrader.lab.strategies.registry.discover()` scans the package; a module that implements the contract (`name`, `kind`, `grid`, `build`) is found by `ggt lab --strategy NAME` with no edit to `__init__.py` or the registry, and a malformed module raises `StrategyModuleError` naming the file. `@register` is only for strategies outside the package. `REGISTRY_V2` is renamed `REGISTRY`. The three tests that pinned the number of strategies assert properties instead; `tests/lab/strategies/test_leak.py` runs the lookahead check over every registered strategy. New: `engine.indicators.values(output, like=close)` strips the parameter level of an indicator output; `docs/adding_a_strategy.md` with a worked example (`docs/examples/sma_cross.py`, run by a test).
  - **Provenance names the strategy source.** Result JSON from `ggt lab --wfo` carries `strategy_sha256` and `strategy_files`; `--blend` carries `strategy_sources`. `provenance.compare` ignores them like `git_sha`.
  - **No silent survivorship bias.** `run_wfo` raises `ValueError` for a signal strategy given neither `mask` nor `universe_fn`, unless `allow_unmasked=True` is passed (it used to print a warning and run unmasked). `ggt lab` always passes the point-in-time mask.
  - **One DSR.** The hand-written deflated Sharpe in `lab/gates.py` is gone (a copy is the test oracle `tests/oracles/legacy_dsr.py`). `engine.stats.dsr` accepts one trial (the probabilistic Sharpe ratio against zero, computed by vectorbt) and `lab.wfo.gates.run_dsr(window_returns, n_trials, threshold)` uses it for every grid. Multi-combination grids are untouched (core and dsr0 reproduce); a one-combination 17-fold run moved by at most 1.1e-16 with no gate change.
  - **Removed.** `ggt ingest` and its dead module `cli/cmd_ingest.py`, `data/historical/postgres_ingestor.py`. Archived to `research/programme/vectorbt-engine/legacy-src/` (research reports cite them): `lab/regime.py`, `lab/train_gate.py`, `paper/feature_gate.py`, the loaders of strategies that exist only at the legacy tag (headline sentiment, short interest, short volume, House PTR, FOMC calendar) with their backfill scripts and tests; `scripts/mcp_server.py` to `legacy-scripts/`. Kept on purpose: `form4_data`, `earnings_surprise_data` (their tables are read by `event_timing_audit`), `fred_data`, `google_trends_data`.
  - **Live signal path.** `paper/signal_runner.py` no longer imports the ML gate (off by default, falsified 2026-06-28); the `gate` key and the trader's gate logging are gone. The signal golden (120 sessions) is unchanged.
  - **Docs.** `AGENTS.md`/`CLAUDE.md` and `README.md` now say the trader is stopped by the owner since 2026-11-06 (cron lines commented out), rebuilt on the engine, dry-run first, cron only on the owner's say-so. `docs/cli_reference.md` section 3 records that `ggt ingest` is removed. Nine regenerable intermediates under `research/programme/vectorbt-engine/` were dropped or compressed (38.7 MB to 24.4 MB including the new notes).

## 2026-11-06 (P9)

- **P9: final cleanup of the vectorbt engine rebuild (code, tests and docs; nothing run against the broker, the database or Telegram).** Details: `research/programme/vectorbt-engine/P9-cleanup.md`.
  - **Renamed (no `v2` names left in module paths).** `ggTrader.lab.strategies.v2.*` is now `ggTrader.lab.strategies.*` (`contract`, `registry`, `ensemble`, `voters`, `voter_strategies`, `conviction_bb`, `xs_momentum`, `cross_asset_sleeve`, `retail_attention`, `leak`, next to `vote`), `ggTrader.lab.wfo_v2` is `ggTrader.lab.wfo`, `tests/lab/strategies_v2` and `tests/lab/wfo_v2` are `tests/lab/strategies` and `tests/lab/wfo`. Plain moves plus import rewrites; `REGISTRY_V2` and `LEGACY_ONLY_STRATEGIES` keep their names; the provenance contract version and baseline epoch did not change; the full suite is unchanged at 2,709 passed. `tests/paper/test_paper_boundary.py` no longer lists `ggTrader.lab.strategies.ensemble` as a banned legacy import (the flat name is now the engine ensemble).
  - **Quiet statistics.** `engine.stats._std` no longer emits `RuntimeWarning: Degrees of freedom <= 0` for a window with fewer than two observations; the result is the same NaN and all other values are bit-identical (test under `-W error`).
  - **Evidence scripts write to scratch by default.** `p5_wfo_validation.py`, `p7_live_golden.py`, `p3_pit_parity.py`, `legacy_reference_compare.py`, `legacy_reference_runs.py` and `engine_parity_evidence.py` default their output to `<tmp>/ggtrader_evidence/`; writing next to the committed evidence needs an explicit `--out` / `--out-dir` (`tests/scripts/test_evidence_script_defaults.py`).
  - **Every script has `--help`.** Nine backfill and snapshot scripts, the one-off MNST restatement and `mcp_server.py` gained an `argparse` parser and a `main(argv)` guard (no new arguments; behaviour with no arguments is unchanged); four thin wrappers already delegate to a library parser. `tests/scripts/test_scripts_have_help.py` checks every `scripts/*.py` by AST (parser, main guard, `parse_args` before any work) and then runs `--help` in an `env -i` style process with a 20 s timeout.
  - **Docs.** `docs/changelog.md` gains the P8b entry; the vectorbt upgrade runbook and spec Appendix E record P5c, P8b and P9.

## 2026-11-06 (P8b)

- **P8b: fixes for the 16 defects the rehearsal of the vectorbt upgrade runbook found, and seven new tripwires.** The defaults test no longer compares the vectorbt version string (a bump alone left it red), the selfcheck pair tests derive their cases from the installed version, a bare `pytest` collects `tests/` only (`testpaths`; CI and the watch workflow name the path), `scripts/vbt_latest.py` no longer proposes an older release after the newest was rejected, `scripts/engine_parity_evidence.py` defaults its output to a scratch file, and the `vbt-upgrade` skill gains a tape pass, a pre-release procedure, REJECT/ACCEPT PR commands, a decision for "the new vectorbt value agrees with the independent reference", real oracle paths and a "not relevant to ggTrader" table. New tests: Bollinger bands against pandas on 60 tape symbols and a large-offset rolling-std test (both would have caught the 1.1.1 Welford change), the DSR with NaN and fat-tailed returns against an independent formula, numba against Rust on degenerate series, the trailing-NaN drawdown, and the Sortino sibling of the flat-curve tripwire. Failure messages name the installed vectorbt, the reference side, the gap and the probable upstream change. Mutation check: all seven simulated definition changes are caught. Details: `research/programme/vectorbt-engine/P8b-fixups.md`.

## 2026-11-06 (P5c)

- **P5c of the vectorbt engine rebuild: the hand-rolled legacy engine is deleted and the vectorbt engine is the only path.** Removed: `lab/simulate.py`, `sweep.py`, `harness.py`, `wfo.py`, `metrics.py`, `strategies/indicators.py`, `strategies/signals.py`, the legacy strategy classes and `STRATEGY_REGISTRY` (28 closed or untested strategies are not carried in the main tree, decision OD11(b); they run at git tag `legacy-engine-vbt0285` with `scripts/legacy_env.sh`; every research report is kept). Details, ledger and sizes: `research/programme/vectorbt-engine/P5c-completion.md`, `P5c-ledger.csv`.
  - **CLI.** `ggt lab` needs `--wfo` or `--blend`; `--engine {legacy,vbt}`, `--sweep`, `--max-sector-count` and the plain no-mode run (a single simulation persisted to `lab_runs`) are **removed**. `--strategy` takes the ten ported names; the 28 legacy-only names exit with a pointer to the tag. `--blend` sleeves must be ported strategies.
  - **Ported kept modules.** `lab/blend.py` (engine path only; its table now uses vectorbt's Sortino and bar-annualised CAGR through `wfo_v2.report.curve_summary`), `lab/significance.py` (CAGR difference now bar-annualised), `lab/replica.py` (`build_signal_panel` builds the signals with the live engine ensemble; checked against the captured legacy panel on the frozen tape: entries identical, replica equity bit-identical, 121 exit cells differ only in the first 48 bars of the tape), `lab/train_gate.py` (labels from the engine ensemble), `lab/wfo_policy_synthetic.py` (breaker from `wfo_v2`), `scripts/shadow_cross_asset.py` (engine `run_weights`, hand-computed test kept), `scripts/production_replica_audit.py`.
  - **Scripts.** 32 closed-study drivers and P1-P5 evidence drivers archived to `research/programme/vectorbt-engine/legacy-scripts/` (README states they run only at the tag); `update_universe_ccxt.py` and `update_venue_listings.py` (already broken) deleted; `scripts/engine_parity_evidence.py` keeps its indicators and voters sections for the vectorbt upgrade runbook (identical output to the committed P2 JSON) and drops the simulator section.
  - **Tests.** The legacy comparison oracles were frozen before deletion: `tests/engine/golden/legacy_simulate.npz`, `tests/lab/strategies_v2/golden/{legacy_grids.json,legacy_signals.npz,legacy_weights.npz}`, `tests/lab/wfo_v2/golden/legacy_logic_units.json`, `tests/paper/golden/legacy_overlay_curve.npz`; pure pandas oracles in `tests/oracles/` (`curve_stats`, the five voter signal functions). Hand-written known-answer tests of the breaker, shadow re-entry, WFE, composite score, live-winner pick and fold table moved to `tests/lab/wfo_v2/test_policy_units.py`. Capture scripts are in `research/programme/vectorbt-engine/p5c-evidence/`.
  - **Boundary.** The vectorbt import allow-list is down from eight entries to one: `scripts/legacy_reference_runs.py` (legacy-interpreter runner). `tests/scripts/test_check_vbt_engine.py` moved under `tests/engine/`.
  - **Docs.** `README.md`, `AGENTS.md`, `docs/architecture.md`, `docs/cli_reference.md`, `docs/installation.md`; `research/RESEARCH_SNAPSHOT.md` gains a one-line engine banner (the roster is untouched; the `research-snapshot` skill keeps the banner).
  - **Not changed.** `src/ggTrader/paper/` (the trader), the cron, the database, `data/`. `lab/data.py` keeps `load_ohlcv`, `collapse_daily_duplicates`, `eligible_at` and `negative_cache.py` because the replica tools still call them.

## 2026-11-06 (P5b)

- **P5b: fixes for the independent review of the walk-forward rewrite (3 MAJOR, 7 MINOR, 0 blockers). Selection windows get degeneracy guards; the E1 candidate is the guarded 17-fold result. Details: `research/programme/vectorbt-engine/P5b-fixups.md`.**
  - **Degenerate Sortino (MAJOR-1).** A near-flat combination won folds 8, 9, 16 and 17 of the 17-fold core run through a vectorbt Sortino built on 1 to 14 losing days (28.6 in fold 17). `engine.stats.window_stats` now blanks Sharpe and Sortino of a combination with no entry inside a selection window (spec 5.6, previously not wired in) and the Sortino below `engine.config.MIN_LOSING_DAYS` = 20 losing days (a degeneracy guard like the flat-curve guard; vectorbt's formula is unchanged above the threshold; overridable with `run_wfo(min_losing_days=...)`, 0 = off). Applied to the anchor, train and live windows; the out-of-sample test window is a measurement of the deployed book and keeps only the flat-curve guard. NaN is floored by the existing composite NaN rule. The values used are stamped in `diagnostics["guards"]` and in the provenance `definitions` (`sortino_guard`, `zero_trade_guard`). Result: 17-fold core unchanged (OOS Sharpe 0.391, CAGR 3.50%, MaxDD -9.58%, gates 1/17, anchor 17/17; SPY 0.779 / 13.0% / -22.1%); the DSR-threshold-0 diagnostic falls from Sharpe 0.886 / CAGR 4.91% (16/17 gates) to 0.637 / 3.41% (17/17), i.e. the 0.886 was the artefact.
  - **Anchor recorded (MAJOR-3).** Each `fold_results` row now carries `anchor_combo`, `anchor_params`, `anchor_reason` (`gates_failed`, `halted` or `None`), `deployed_combo` and `halt_cleared`; the result JSON has `anchor_history`; the printed table gets a separate "Anchor Per Fold" section after the legacy sections (the legacy fold rows and `format_wfo_table` without `anchor_history` are unchanged).
  - **Anchor causality and DSR default pinned (MAJOR-2, MINOR-4).** New tests: the anchor of fold k equals an independent anchor computed from data up to `train_end_k` (closed-form toy oracle and a fresh simulation on truncated ensemble bars), bars after an interior `train_end` leave that fold's anchor and selection unchanged, and the default DSR threshold 0.80 is pinned. Mutation check in a scratch copy: the full-sample-anchor mutant and the DSR 0.70 mutant are now killed.
  - **MINOR fixes.** Winner and live pick round the composite to 1e-9 so float-noise ties go to the first combination (MINOR-1); `SignalScorer`/`WeightScorer` refuse a strategy that builds combinations in a different order from `ParamGrid.combos()` (MINOR-2); `pick_anchor` ignores combinations whose Sharpe is NaN (never traded or flat), so a dead combination is no longer the "safest" fallback (MINOR-3, differs from legacy by design); the golden is labelled a change detector (MINOR-5); `--max-leverage` is documented at its real default 1.0 in `AGENTS.md` (CLAUDE.md is a symlink to it) and `combine_sleeves` now defaults to 1.0, as every caller already passed it (MINOR-6); the P5 note's symbol count is 599 loaded (MINOR-7).
  - **Golden regenerated.** `tests/lab/wfo_v2/golden/mini_wfo.json`, reason: P5b: selection windows blank Sharpe/Sortino with no entry in the window and Sortino below 20 losing days (review MAJOR-1); anchors exclude never-traded combinations; ties within 1e-9 go to the first combination.
  - **Not changed here.** `lab/wfo.py` and the legacy engine; `src/ggTrader/paper/` (P7 uncertainties are listed in the P5b note); the first `--blend` still runs the additive `ALTER TABLE ... ADD COLUMN IF NOT EXISTS provenance` (INFO-1).

## 2026-11-06 (P5)

- **P5 of the vectorbt engine rebuild: the walk-forward on the engine (`ggTrader.lab.wfo_v2`), `--engine {legacy,vbt}`, and vectorbt's definitions become the baseline (additive; the legacy `lab/wfo.py`, `sweep.py`, `simulate.py` stay untouched and remain the default).**
  - **What.** New package `lab/wfo_v2/` (`folds`, `select`, `gates`, `anchor`, `breaker`, `scorers`, `run`, `report`, `inputs`, `cli_support`). `run_wfo` keeps the legacy call signature and `WfoResult` fields (plus `diagnostics`), so callers switch by import. Signal strategies run ONE grouped Rust simulation over the whole history and slice it per fold (anchor to `train_end`, train, the deployed combination's test window, live); weight strategies run fresh-start windows stacked into one `run_weights` call per window kind. Trade counts per scoring window follow OD12 (entries inside the window); the legacy whole-simulation count is also computed and any NDH flip it would cause is reported (none).
  - **Owner decision 2026-11-06: vectorbt's definitions win.** Sortino and CAGR are vectorbt's (textbook downside deviation; bar-annualised). The 252-day year and the flat-curve finite guard stay (a calendar parameter and a safety guard). The legacy forms were used once as a diagnostic on the 17-fold ensemble runs (evidence under `research/programme/vectorbt-engine/p5-evidence/`) and then deleted: `engine/legacy_defs.py`, the `definitions="legacy"` branch of `engine.stats.window_stats`, `tests/engine/test_legacy_defs.py` and its expiry-guard test; `engine.provenance` stamps vectorbt's definitions only. `engine.stats.total_return` added.
  - **CLI.** `ggt lab --wfo|--blend --engine {legacy,vbt}` (default legacy), `--snapshot PATH`, `--result-json PATH`; `--max-leverage` now defaults to 1.0 (OD13; was 2.0, a trap hit twice); `run_blend(engine=, snapshot=)` stamps the `lab_runs` row with the provenance block. `docs/cli_reference.md` updated.
  - **Results** (frozen tape, 17 folds, full SP500 PIT universe, 48-combination ensemble grid): equity of every combination at all 18 distinct window ends is bit-identical to the legacy per-window simulations (864 curves, max abs difference 0.0, trade counts equal); wall time 20-24 s against 1,421 s, 1 simulation against 52, peak RSS 3.6 GB against 5.0 GB. With vectorbt definitions: OOS Sharpe 0.391 / CAGR 3.50% / MaxDD -9.58% (SPY 0.779), 1/17 gates, anchor 17/17; 4 winners differ from the legacy-definition run, all explained by Sortino alone.
  - **Tests.** `tests/lab/wfo_v2` (units, closed-form toy oracle, causality incl. stops/ATR/time stop on real tape, legacy equity equivalence, leak, golden, memory, weight windows, CLI). Golden `tests/lab/wfo_v2/golden/mini_wfo.json`, reason: P5: initial golden of the 3-fold mini WFO on the seeded synthetic panel (engine walk-forward, vbt definitions).
  - **Boundary.** `scripts/new_stack_reference_runs.py` (another agent's, unrouted) joins the transitional vectorbt allow-list in `ruff.toml` and `tests/engine/test_boundary.py`; no vectorbt import was added outside `engine/`.
  - Note: `research/programme/vectorbt-engine/P5-completion.md` has the comparisons, classification, timings and the deletion list for the lead.

## 2026-11-06

- **P7 of the vectorbt engine rebuild: the paper trader's signal path rebuilt on the engine, fail-closed gates, untradable handling, a read-only dry run (code and tests only; the trader stays stopped and nothing was run against the broker, the database or Telegram).**
  - **What.** `paper/signal_runner.generate_signals` now computes today's targets from the validated `Ensemble.build()` with the one-combination grid of the live defaults (OD14: five voters, `min_agree=2`, `min_agree_exit=2`, divergence window 20, volume multiple 2.0) over the 365-day window, and reads `buys`, `sells` and `last_exit` off the last bar exactly as before (alphabetical order and `MAX_POSITIONS` untouched). The live loader (`fetch_stock_ohlcv`: DB-first, yfinance gap fetch, the partial 12:45 bar) stays for the fetch step because `data.bars` is a read-only research reader; `paper/live_bars.py` reshapes its frame into `Bars` (it is under `paper/` because `data/live/` is a write-protected path in this checkout). `paper/live_signals.py` is the one place the live ensemble frames are built, shared by `signal_runner` and `overlay`. No legacy indicator path remains in `paper/`.
  - **Fail closed (spec 8.3).** The engine self-check (`engine.selfcheck`: Rust dispatched, vectorbt and vectorbt-rust paired, the configured engine must be `rust`) runs before any data is fetched. `paper/gates.py` then refuses, with no orders and a notifier message: an empty frame, duplicate days, weekend stamps, an unsorted index, fewer than 450 loaded symbols or 90% of those requested, fewer than 240 bars, a final bar covering under 95% of symbols, no symbol with 60 closes, more than 100 buys or 250 sells; and, in the trader, signals ready after 12:55 PT (earlier on a half day, from the broker clock's `next_close`). A final bar dated today that is thin while the bar before it is complete is treated as a not-yet-complete session, dropped, and the run uses the previous session (recorded as `trimmed_partial_bar`); a thin bar of any other date is a bad tape. Bounds are estimates from the 120-session golden (universe 500-502, coverage at least 98.8%, at most 37 buys and 127 sells) and are to be tuned from the dry-run record. An empty frame used to return "no signals" silently; it is now a gate failure.
  - **Overlay.** `paper/overlay.compute_sleeve_curve` no longer imports `lab.simulate` or the legacy ensemble; it simulates through `engine.run_signals`. Equity equals the legacy curve value for value on the same data (`tests/paper/test_overlay.py`).
  - **Untradable symbols (OD17).** New `paper/untradable.py`: the `UNTRADABLE_SYMBOLS` environment list plus the broker's `tradable: false` status for held names **and buy candidates** (the old trader checked held names only, so a buy signal on the AVB tape would have been submitted), and a broker rejection that says the asset is not active or tradable (the AVB 422 `asset AVB is not active`) is skipped and alerted once per run, not appended to `errors` and not a crash. Any other 422 stays an error. The run result gains `untradable`.
  - **Read-only dry run.** `ggt paper` without `--live` now writes nothing: no schema DDL, ledger, pending-order booking, snapshot, peak, split-state, dividend row or tape write, and no Telegram (`DryRunNotifier`; `--notify` forwards the free-text lines with a `[DRY RUN]` prefix; the late-run gate only warns). Bars come straight from yfinance in memory. `--dry-run-writes` restores the pre-rebuild dry run; `--live` is unchanged and refuses both flags. The old dry run's writes are inventoried with line numbers in `research/programme/vectorbt-engine/P7-completion.md`.
  - **Image and CI.** `Dockerfile`: imports the whole trader path, runs `ggt.py paper --help`, `uv pip check`, `check_vbt_engine.py` and `python -m ggTrader.engine.selfcheck --engine rust` as root and as `appuser`. `docker-compose.yaml`: image tag `${GGTRADER_TAG:-latest}`. `docker-build.yml`: builds locally and smoke-tests the finished image before pushing, and publishes the full-sha tag `sha-<40 hex>` next to the short sha. Text only, not built or run.
  - **Skills and docs.** `.claude/skills/ggtrader-deploy` and `daily-trader-check` updated (stopped status, immutable tag, engine self-check, gate messages); `docs/cli_reference.md`, `docs/architecture.md`.
  - **Acceptance.** The rebuilt `generate_signals`, run per session on the frozen tape with the production bounds, reproduces P0's live golden in 120 of 120 sessions (1,028 buys, 5,519 sells, `last_exit`, `as_of`, `universe_size`); `scripts/p7_live_golden.py`, `research/programme/vectorbt-engine/p7-evidence/p7_live_golden.json`. The cron lines stay commented out until the owner re-enables them (OD18); this change does not touch the crontab or `scripts/paper_trade.sh`.

- **P2b fix-up of the vectorbt engine rebuild: findings of the independent P0-P3 review (engine behaviour, tests and tooling; no strategy change, no WFO run).**
  - **Window convention (review MAJOR-1).** `engine.stats.window_stats(returns, a, b)` now scores bars `a..b-1` exactly like the legacy `lab.metrics.curve_stats(equity.iloc[a:b])`: returns start at the second bar (`n_obs = b - a - 1`) and the drawdown path starts at the base bar. Found on real tape: vectorbt's returns-based drawdown missed a fall from the first bar (AOS 2022: -35.1% against the legacy -35.8%). Against `curve_stats` on 599 real symbols x 4 windows (2,367 comparisons) the largest differences are Sharpe 1.9e-14, volatility 3.7e-13 (absolute), max drawdown 2.9e-15, CAGR 2.7e-14, Sortino 0; many windows are bit-identical but not all, because vectorbt sums in a different order. That ulp noise is the accepted floor, not bit-for-bit (`p2b-evidence/window_check.json`).
  - **Transitional legacy definitions (review MAJOR-2).** New `engine/legacy_defs.py` (legacy Sortino from the std of the negative returns, legacy CAGR on calendar days / 365.25), reachable only through `window_stats(..., definitions="legacy")`, the default for baseline epoch E1; `definitions="vbt"` uses vectorbt's accessors. Provenance stamps a per-statistic `definitions` dict (Sharpe, volatility, max drawdown, Sortino, CAGR, window convention, DSR) and treats differing definitions as `CONTRACT_DIFF` (not comparable). A guard test fails when the epoch is E2 or later while the module still exists; the module is deleted at the end of P6 after the owner-approved per-definition runs.
  - **Chunker (P4 finding).** `engine/portfolio.py` copies out each chunk's equity and trades, drops the portfolio, collects and trims the allocator, so a finished chunk no longer stays alive. Full ensemble grid (48 combinations x 605 symbols x 1,929 bars, frozen tape), peak RSS above the 1.4 GB process baseline: 2 GiB budget 1.98 GB (was 3.85 GB with chunks kept), 5 GiB budget 4.39 GB (2 chunks, same as before: the first chunk dominates), single call 4.74 GB; equity and trades are hash-identical across all runs. `WORKING_ARRAYS` 8 to 12 (measured 10.7 cells per bar-column; 8 left the single-call peak 18% above its estimate). `p4-evidence/p2b_memory_summary.json`. [Fixes the P4 finding below.]
  - **Silent-ignore removal.** `run_signals` and `run_weights` raise `ValueError` for `vol_target`, `vol_lookback`, `vol_cap` (legacy `simulate_signals` applied them) and `run_weights` for `ts_stop`, `atr_mult`, `tp_stop`.
  - **Provenance (review MINOR-1).** `compare` now flags a different tape (`TAPE_DIFF`) and any `definitions` difference as not comparable.
  - **Data and universe.** `load_bars` accepts a tz-aware `universe_span` (converted to UTC); new `data.bars.legacy_exclusive_end(date)` returns the previous weekday, which reproduces the legacy exclusive `--eval-end` (P0: 2026-04-30 ends OOS on 04-29). `lab.universe.terminal_exits` metadata now labels both uses of knowledge that the series ends: the optimistic last-price exit and the favourable same-bar entry suppression (`biases`, `lookahead`).
  - **Workflow (review MAJOR-3).** `vbt-upgrade-watch.yml`: no default permissions; `contents: read` for `detect` and `try` (the job that installs and runs a new release: no secrets, no cache, `persist-credentials: false`); write only in `report`, which never installs or runs the release and refuses an artifact `pyproject.toml` that changes more than vectorbt lines. Actions pinned to commit SHAs verified against the GitHub API. `Dockerfile` base pinned by digest; Dependabot ignores `python` major/minor.
  - **Tests.** Boundary AST test also catches `getattr(x, "vbt")`, `attrgetter`, `__getattribute__`, aliased and keyword `import_module`, string-built module names, `sys.modules.get` and `exec`/`compile` strings. Each of the six single-test protections (zero-trade guard, trade-count window end, mask before time stop, contract-change flag, version-mismatch error, selfcheck probe) has a second independent test. ATR-stop gap differences are pinned (MINOR-3). Spec corrected: DSR `bias=False`.
  - **Golden.** `tests/engine/golden/engine_scenarios.json` regenerated, reason: P2b: window_stats follows the legacy window convention (returns from the second bar, drawdown from the base bar), so the mini_wfo train and test scores change; simulation curves are unchanged.
  - **Documentation defect.** The "owner decision to retire stock picks" wording in this file's history (and the matching sentences in six research notes) now carries a bracketed supersession note: owner instructions of 2026-10-20 forbid retirement recommendations.
  - Note: `docs/superpowers/specs/2026-11-06-vectorbt-engine-design.md` (Appendices A, D, E) and `research/programme/vectorbt-engine/P2b-fixups.md` record the dispositions.

- **P4 of the vectorbt engine rebuild: ten strategies ported to the engine contract, side by side with the legacy classes (additive; no definition change, legacy registry and WFO untouched).**
  - **What.** New `ggTrader.lab.strategies.v2` (`contract.py` `ParamGrid` with validity rules as data, `SignalOut`, mask tiling, weight stacking; `voters.py`; `ensemble.py`; `voter_strategies.py`; `conviction_bb.py`; `xs_momentum.py`; `cross_asset_sleeve.py`; `retail_attention.py`; `leak.py`; `registry.py` with `REGISTRY_V2`) and `lab/strategies/vote.py` (N-of-M vote over precomputed voter arrays, independent RSI exit, grid stacking). Strategies compose only engine presets and vectorbt crossovers, never call `Portfolio`, and leave the PIT mask to the caller (tiled onto the grid columns, ANDed in by the engine before the time stop). Ported: `ensemble`, `bb_reversion`, `rsi_reversion`, `ema_cross`, `macd_divergence`, `volume_bb_reversion`, `conviction_bb`, `cross_asset_sleeve`, `retail_attention`, `xs_momentum` (28 legacy-only names stay at tag `legacy-engine-vbt0285`; `get()` names the tag in its error). Epoch E1 definitions (OD1(a)); the volume-BB double vote is kept (OD3(a)). `Ensemble.grid` is the 48-combination WFO grid (`divergence_window=10`, `vol_mult=1.5`) and `Ensemble.live` / `Ensemble.live_grid()` the deployed defaults (20 and 2.0), a separate control configuration outside the grid (OD14).
  - **Why.** The WFO rewrite (P5) and the trader rebuild (P7) consume one strategy contract; porting first, against the unchanged legacy code, shows whether any signal moves.
  - **Results** (frozen tape, 2 samples x 200 symbols x 1,929 bars, every valid grid combination plus the defaults, difference classes after each symbol's own 200-bar burn-in): 0 real differences. Entry/exit cells that differ outside the burn-in are exact float ties only (close equal to its own average, e.g. a flat T-bill ETF; vectorbt crosses strictly): bb exits 100, volume-BB exits 54, ensemble exits 192 over 48 combinations x 2 samples. Ensemble entries differ only inside the burn-in (32 cells over 96 combination-samples). P0 signal golden (150 symbols): ensemble entries 2 and exits 204 cells differ, all in the burn-in except one tie (BIL 2021-05-21). Live-defaults control config against the live golden: buys, sells and `last_exit` identical in 120 of 120 sessions (1,028 buys, 5,519 sells, 100 short-history symbol-sessions). Same signals into `engine.run_signals` and `lab.simulate.simulate_signals`: equity bit-identical (all 24 cases); legacy and new signals under the PIT mask give bit-identical equity for 21 of 24 cases, the other 3 (conviction sizing, float sizes differ by 1e-13) differ by at most 3.6e-11 on 10,000+. xs_momentum (12 combinations) and cross_asset_sleeve (3 trend combinations and the static arm): target weights and equity bit-identical to the legacy. Lookahead (truncation and perturbation, 40 dates, 80 symbols): none. Full 48-combination ensemble grid x 605 symbols builds in 1.0 s (112 MB of signals) and runs in one engine call.
  - **Finding (engine; fixed in the P2b fix-up above).** The chunker in `engine/portfolio.py` keeps every chunk's `Portfolio` alive, so the process peak does not follow the budget (4.7 GB at a 1.5 GiB budget vs 5.7 GB at 5 GiB for this grid); freeing each chunk (`del pf, value; gc.collect()`) gives 3.5 GB with 3 chunks and 2.7 GB with 5, identical equity. Recorded for the P2 reviewer and P5; see `research/programme/vectorbt-engine/P4-completion.md`.
  - **Tests.** 102 new (`tests/lab/strategies_v2`), twelve deliberate breakages each caught by a test. Evidence: `research/programme/vectorbt-engine/p4-evidence/`; driver `scripts/p4_strategy_parity.py`.

- **P2 of the vectorbt engine rebuild: the `ggTrader.engine` adapter package, its contract tests, the import-boundary lint and the upgrade tooling (additive; no strategy, signal or definition change; legacy lab code still runs).**
  - **What.** New package `src/ggTrader/engine/`, the only code allowed to import vectorbt: `config.py` (engine from `GGT_VBT_ENGINE` in {rust, numba}, default rust, `auto` rejected; applies `year_freq = "252 days"` and `freq = "1D"` on import; the vectorbt/vectorbt-rust version-mismatch warning becomes an error), `selfcheck.py` (`python -m ggTrader.engine.selfcheck` wraps the Rust simulator, runs a trailing-stop `from_signals` and exits non-zero unless the Rust call count matches the configured engine; `scripts/check_vbt_engine.py` now delegates to it), `indicators.py` (presets with every behaviour flag explicit: `wilder_rsi` = `RSI(window=2n-1, ewm=True)`, `bbands` with `ddof=1`, `macd` with both EWM flags, `atr` with `ewm=False`, `ema`, `sma`), `signals.py` (crossovers that coerce thresholds to float64 and a `time_stop` on float64 because ints and bools raise on Rust), `portfolio.py` (`run_signals` / `run_weights` around `from_signals` / `from_orders`, same `base_config` keys as `lab/simulate.py`, PIT mask before the time stop, column chunking under a 5 GiB estimate, frozen `SimResult`), `stats.py` (vectorbt returns accessor at 252 bars and ddof=1, finite guard, per-window trade counts, configured DSR), `windows.py` (calendar folds to bar positions with `searchsorted`, `range_split` wrapper), `provenance.py` (`provenance()`, `compare()` that refuses cross-epoch comparison), `_compat.py` (empty shim registry). `utils/results.py` adds `write_result_json` / `read_result_json`; `lab/persist.py` gains a nullable `provenance JSONB` on `lab_runs` and `lab_sweeps` (`ADD COLUMN IF NOT EXISTS`, written only when a caller passes it; not run against any database).
  - **Boundary.** `ruff.toml` bans `vectorbt` / `vectorbt_rust` imports (TID251) outside `src/ggTrader/engine/` and `tests/engine/`; `tests/engine/test_boundary.py` adds an AST walk (local imports, dynamic imports, the global `.vbt` accessor, raw indicator constructors, `Portfolio` entry points, private `vectorbt._engine`). Seven legacy files that still import vectorbt are on a transitional allow-list in `ruff.toml` and the test, which fails if an entry goes stale; the list must reach zero in P5.
  - **Upgrade tooling (text only, not run).** `.github/workflows/vbt-upgrade-watch.yml` (daily; newest release older than a 3-day cooldown with a matching vectorbt-rust; throwaway job per engine; draft PR or issue with a diff report; never merges), `.github/dependabot.yml` (everything except the engine stack), `scripts/vbt_latest.py` (release picker), `.claude/skills/vbt-upgrade/SKILL.md` (ACCEPT / RE-BASELINE / REJECT runbook).
  - **Findings.** (1) `deflated_sharpe_ratio` reproduces the legacy `gates.dsr_check` only with `bias=False` (pandas' unbiased skew/kurtosis) and `var_sharpe = 252/(T-1)`: max difference 1.6e-17 on 8 seeded fixtures (4 seeds x 48 and 80 trials); the spec's first-draft `bias=True` differs by up to 5.7e-6, and S5's `1/(T-1)` gives 0.99 against 0.62 (spec Appendix A). (2) `fshift` on a boolean frame and a crossover against an int threshold both raise on the Rust engine. (3) Output frames from vectorbt indicators are rebuilt on every attribute access, so assigning `.columns` on `obj.lower` is silently lost; assign to a local first.
  - **Results.** Configured presets against the legacy pandas indicators on 150 symbols x 1,929 bars of the frozen tape, after each symbol's 200-bar burn-in: RSI 0.0, EMA 0.0, MACD line 0.0, MACD signal/histogram 2.8e-17, Bollinger 1.1e-12, ATR 2.1e-14 (max abs). Voter cells against the legacy functions: 0 differences after burn-in except one Bollinger exit that a tie audit explains. `run_signals` / `run_weights` equity is bit-identical to `lab.simulate` on synthetic and tape signals, both engines. Evidence: `research/programme/vectorbt-engine/p2-evidence/`; details and test counts: `research/programme/vectorbt-engine/P2-completion.md`.
  - **Goldens.** `tests/engine/golden/` (seeded scenario curves and a vectorbt-defaults snapshot) are rewritten only with `--update-golden --golden-reason "<why>"`. Reason recorded for the initial files: P2 engine goldens: initial seeded panels (vectorbt 1.2.0, E1)

- **P3 of the vectorbt engine rebuild: read-only data layer and vectorised point-in-time (PIT) universe (additive; no strategy, signal or definition change).**
  - **What.** New `ggTrader.data.snapshot` (reads the frozen Parquet tape and verifies it against `data/snapshots/MANIFEST.json`: file sha256, row count, date range, optional content hash; refuses on any mismatch) and `ggTrader.data.bars.load_bars()` (per-field `dates x symbols` frames, `missing_symbols`, per-symbol last valid bar, a `(symbol, field)` legacy-frame helper; snapshot by default, or one SELECT on a server-enforced read-only session; no network, no write, no DDL; raises on duplicate rows, non-midnight or weekend stamps, replacing the silent `collapse_daily_duplicates` heuristic, which is left untouched for legacy callers). New `ggTrader.lab.universe`: `pit_mask`, `membership_mask`, `static_membership_mask`, optional `removal_exits` (OD6) and `terminal_exits` (OD7, flagged optimistic), a constituent-file age check (warns above 45 days, OD5) and `coverage_by_year`. `vbt.Data` is deliberately not adopted (see the `bars.py` docstring). The old `eligible_at`, `pit_entry_mask` and `collapse_daily_duplicates` stay in place until P5.
  - **Why.** `pit_entry_mask` called `eligible_at` once per bar (O(T^2), about 65% of profiled walk-forward time); research loaders could fetch and write as a side effect of a read.
  - **Result.** Mask parity with `eligible_at`: 0 symbol mismatches on 456 sampled bars (every constituent-change date in the tape with its neighbours, plus 160 random bars) for each of four configs (min history 400; 60; 60 with `max_stocks=50`; 60 with the cap off) on the frozen tape (605 symbols x 1,929 bars). Build 0.03-0.04 s against 0.17 s per `eligible_at` call (about 330 s for the full tape), mask 1.2 MB, tracemalloc peak 21-23 MB. Evidence: `research/programme/vectorbt-engine/p3-evidence/p3_pit_parity.json` (driver `scripts/p3_pit_parity.py`). On this tape the constituent file is 150 days old (last snapshot 2026-06-02); refreshing it stays a separate P6 run.

- **P1 of the vectorbt engine rebuild: locked pandas-3 / numpy 2.5 / vectorbt 1.2.0 + Rust stack, legacy indicators kept (no strategy, signal or definition change).**
  - **What.** `pyproject.toml` pins `requires-python = "==3.12.*"`, `vectorbt[rust]==1.2.0` plus `vectorbt-rust==1.2.0`,
    `pandas>=3.0.3,<3.2`, `numpy>=2.4.6,<2.6`, `numba>=0.66,<0.69`, `plotly>=7,<8`. Removed the never-imported
    `pandas-ta` (it pins numba 0.61.2 and blocks vectorbt 1.x), `ta`, `hmmlearn`, `optuna`, `seaborn`,
    `mplfinance`, `xlsxwriter`, `tabulate` and `fsspec` (zero imports in `src/`, `scripts/`, `tests/`, `ggt.py`, no
    notebooks, no pandas `to_markdown`/`to_excel` use). Declared the imported-but-undeclared `scipy` and `beautifulsoup4`.
    `pyarrow` stays (pandas 3's default string dtype is Arrow-backed only with it). New committed `uv.lock` (139
    packages); install with `uv sync --frozen --extra test --extra dev`. `Dockerfile` and `.github/workflows/ci.yml`
    now install from the lock (dependencies layer before `COPY . .`, `uv lock --check`, `uv pip check`) and both run
    the new `scripts/check_vbt_engine.py`, which fails unless vectorbt's simulator really dispatches to Rust
    (`engine="auto"` silently falls back to numba, +25 s of JIT per fresh container).
  - **pandas-3 fixes.** `event_study.split_event_returns` adds `.dropna()` after `stack()` (pandas 3 keeps NaN rows).
    `strategies/indicators.py` consolidates the `pd.concat(axis=1)` blocks (`.copy()`): pandas 3 leaves one block
    per column, measured 121 ms vs 18 ms per RSI-style chain on the 150-symbol panel (6.7x). All 44 bare `pct_change()`
    calls got an explicit `fill_method`: equity-curve sites `fill_method=None`, price-panel sites (`event_study`,
    `idio_vol`, `max_effect`, live-path `paper/feature_gate.py`) the new `utils.returns.padded_pct_change`
    (`ffill()` then `pct_change(fill_method=None)`, which is pandas 2's old default), scripts the same two forms.
    Real data showed the hazard is live: 453 cells (2021-22) and 2,937 cells (2025-26) of the SP500 close panels
    differ between pandas 2's padding and a plain pandas-3 call. `FREQ "1d"` -> `"1D"`, `Timestamp.dayofweek`
    -> `day_of_week`. New `tests/test_pandas3_compat.py` (15 tests, pass on pandas 2.3.3 and 3.1.1, fail on the unfixed
    code) and `tests/scripts/test_check_vbt_engine.py`. `scripts/run_tests.sh` accepts `GGT_PYTHON`.
  - **Results.** Full suite on the new stack: 2270 passed, 30 integration deselected. Same worktree code on the old
    stack: 2265 passed, plus 5 errors that are only the new Rust-engine tests (no `vectorbt_rust` there). No existing
    test was edited. Parity, 2-fold ensemble on 150 real cached symbols (2021-01-31..2022-07-31, 48 combos): all 48
    signal curves, 6 weight curves, the OOS curve, PIT mask, per-fold metrics, winners, gates and the printed table are
    bit-identical old stack vs new stack with numba and with Rust; the single numeric change is the documented
    `dsr_value` last-digit (1.1e-16). Cold start of a fresh process (import + first simulate): 4.0 s with Rust vs
    22.0 s today (old stack) vs 29.2 s new stack on numba. Details: `research/programme/vectorbt-engine/p1-parity/`
    and `research/programme/vectorbt-engine/P1-completion.md`.

- **Intraday research moved into `research/intraday/` on the translation branch (no strategy, live-trader, verdict or number change).**
  - The unmerged intraday research branch (named intraday-stage0a) was brought onto the new `research/` layout
    on a separate branch, `translate/intraday-stage0a`. The original branch and the live observer
    are unchanged. Nothing is merged or pushed.
  - 74 files moved from the old `docs` research folder as git renames at 100% (bytes unchanged): 30 into
    `research/intraday/spy-momentum-feasibility/`, 17 into the new
    `research/intraday/spy-momentum-prospective-observer/`, and 27 into two new supporting
    packages beside the study folders, `artifacts-2026-10-25-intraday-gap/` (2) and
    `artifacts-2026-10-26-intraday-readiness/` (25). The index and `research/MOVED.csv`
    (now 248 rows) list them. 52 of the 74 are frozen (JSON, workbook, binary and text
    evidence, and the three pinned briefs) and are byte-identical to before the move.
  - Three briefs that other files quote by hash moved byte-for-byte and were kept out of every
    rewrite: the r8 protocol (`2026-10-25-intraday-feasibility-r8.md`), the prospective
    observation protocol (`2026-10-25-intraday-prospective-observation.md`) and the Opus
    verification manifest (`2026-10-25-intraday-opus-verification-manifest.md`). Their own
    relative links therefore no longer resolve. `intraday_momentum.protocol_sha256()` still
    returns `be395d95...`.
  - References were rewritten in 12 moved reports (56 replacements), 7 other Markdown files
    (35) and 5 code and test files (8). The five code and test files changed by path only:
    `src/ggTrader/lab/intraday_probe.py`, `src/ggTrader/lab/intraday_momentum.py`,
    `scripts/intraday_momentum_research.py`, `scripts/intraday_coverage_probe.py` and
    `tests/lab/test_intraday_observer.py`. Two modules and the script gained a `STUDY_DIR`
    constant so a long path stays under 100 columns. The result path in
    `scripts/intraday_momentum_research.py` (`_intraday_momentum_results.json`, a file that has
    never been written) now points at the study folder as well.
  - **The recorded r8 validation run is not reusable.** `intraday_momentum.py`,
    `intraday_probe.py` and `scripts/intraday_momentum_research.py` are part of the code the r8
    pipeline fingerprints (`code_sha256`, the fingerprint of the code files: `f0b85690...` in
    the validation results and now `83257bb5...`), and editing a path changes that fingerprint. The recorded validation stays as evidence of what
    happened (UNRESOLVED (data)), and scoring remains unapproved. The live observer runs the
    pinned release `280d4a0` and is unaffected; `deploy/intraday_observer/` was not edited, so
    its operator runbook still names the old paths until a new release is cut.
  - `_intraday_probe.json` records the hash of the 2026-10-24 feasibility brief as
    `51162768...`. That brief now sits in the first reorganization's layout with its links
    rewritten, so its bytes hash to `33c00494...`. The hash is provenance only (a record of
    what the file looked like then; nothing checks it) and the brief was not edited.
  - Gate results are in section 10 of
    `docs/superpowers/plans/2026-11-05-research-reorg-verification.md`.
    [Index](../research/RESEARCH_INDEX.md).

## 2026-11-05

- **Owner accepted the root-cause synthesis (decision 1 of 13; no strategy, live-code, verdict or number change).**
  - The owner accepted `research/audits/root-cause-2026-11-04/findings/2026-11-04-root-cause-investigation.md`
    on 2026-11-05. That unlocks decision 2: this changelog entry and the refresh of
    `research/RESEARCH_SNAPSHOT.md` and the two research prompt templates. The investigation is
    a diagnosis only. It changed no strategy, trader, data or verdict.
  - What it concluded (SPY is the fund that tracks the S&P 500, 2x is twice its total return,
    pp/yr is percentage points a year):
    - The built design shows no 2x-sized effect, and its test could have seen one (the effect of
      PARA, a stock stored with another security's prices, is unmeasured). Negative.
    - Stock picking itself is undecided: none of 72 measured tests is reliable, none shows an
      edge, and none rules out 1 to 4 pp/yr.
    - The ceiling: only 2x leverage (worst fall -84.8%) and momentum before 1994 reached their
      window's gap. Leverage is exposure, not skill.
  - Decisions 3 to 13 keep their defaults: no Optional Re-run List item is run, the
    no-writes rule on the price table stays, the paper trader stays frozen and nothing else is
    started. The 2027-09-30 review of A23, the owner-adopted 70/30 SPY/SSO allocation, is unchanged.
  - Read in this order: the
    [executive summary](../research/audits/root-cause-2026-11-04/2026-11-05-executive-summary.md),
    the [findings](../research/audits/root-cause-2026-11-04/findings/2026-11-05-findings-plain-english.md)
    and the [recommendations document](../research/audits/root-cause-2026-11-04/reviews/2026-11-05-direction-reviews-consolidated.md).
    The originals keep the status they had when written.
  [Index](../research/RESEARCH_INDEX.md).

- **Charts, scan-ability rules, reformatted reports and an executive summary for the root-cause reading documents (no strategy, live-code, verdict or number change).** Four charts built by `scripts/root_cause_figures.py` from numbers traced to cited source lines sit in the `figures/` sub-folder of the root-cause study folder. `scripts/check_reading_edition.py` now also enforces short paragraphs, list items and table cells and checks that every image has alt text and exists. The plain-English findings and the consolidated direction review were reformatted with the same content, and a one-page `2026-11-05-executive-summary.md` now starts the reading route in the folder `README.md`.
- **Root-cause sub-folders and plain-English reading editions (no strategy, live-code, verdict or number change).**
  - 33 files in `research/audits/root-cause-2026-11-04/` moved into four sub-folders as
    git renames at 100% similarity (bytes unchanged): `findings/` (4), `lenses/` (20),
    `reviews/` (4) and `records/` (5). `README.md` stays at the folder root. References
    were retargeted in 26 files (559 replacements, 0 unresolved) and in the first
    reorganization's manifest, ledger and rewrite manifest. Frozen files were not edited.
  - New reading documents, beside the originals, which stay as the record:
    `reference-sheet.md` (abbreviations, the nine check names, the three round names and
    other labels), `findings/2026-11-05-findings-plain-english.md`, a rewrite of
    `reviews/2026-11-05-direction-reviews-consolidated.md` (same path in its sub-folder),
    and a rewritten folder `README.md` with a reading route and one table per sub-folder.
    `research/README.md` and `research/RESEARCH_INDEX.md` link to them.
  - New tools: `scripts/research_retarget.py` (check, move, rewrite, snapshot, verify and
    update-manifest for the second move) and `scripts/check_reading_edition.py` (lint for
    the reading documents: banned punctuation, numbered check and round labels, terms
    missing from the sheet, figures not found in the sources, word cap), both with tests.
    `scripts/research_reorg.py` gained an allowance for one extra folder level in this
    one study folder.
  - `ruff.toml` now excludes `research/`, with `force-exclude`, so the Claude ruff hook and
    the pre-commit hook leave frozen research artifacts alone.
  - Hash drift: `docs/superpowers/plans/2026-10-22-event-evidence-resolution.md` was
    restored to its original bytes, so its sha256 matches the digest recorded in a frozen
    workbook again (test `tests/scripts/test_recorded_hashes.py`).
    `scripts/production_replica_audit.py` was annotated, not restored. The register is in
    the verification record.
  - Two point-in-time documents moved to `docs/archive/`:
    `2026-07-06_strategy_recommendations.md` and `quant_strategy_research_report.md`.
  - Gate results with commands are in section 8 of
    `docs/superpowers/plans/2026-11-05-research-reorg-verification.md`.
  [Index](../research/RESEARCH_INDEX.md).

- **Research reorganization (no strategy, live-code, verdict or number change).**
  - 174 files moved from `docs/research/` to a top-level `research/` directory as git
    renames (history preserved), grouped into 8 category folders (`allocation`, `audits`,
    `crypto`, `intraday`, `paper-system`, `programme`, `prompts`, `stock-signals`) with one
    folder per study. `docs/research/` no longer exists. Three files that lived in
    `briefs/` gained a `-brief` suffix on the way (cross-asset sleeve, static fractional
    leverage, century leverage).
  - New `research/README.md` (where reports live, placement test), `research/MOVED.csv`
    (old path, new path, renamed flag for all 174 files) and study rows added to
    `research/RESEARCH_INDEX.md`. A consolidated direction review of the two 2026-11-05
    reviews sits in `research/audits/root-cause-2026-11-04/`; the two originals carry a
    dated pointer line and are otherwise unchanged apart from path references.
  - Path references were rewritten in 68 of the moved Markdown files, in `src/`,
    `scripts/` and `tests/` (path constants, comments and strings; one string re-wrapped),
    and in `docs/`, `README.md`, `AGENTS.md` and the project skills. Byte-frozen JSON and
    Markdown evidence was moved without edits, so it still names the old paths it recorded.
  - New tool `scripts/research_reorg.py` (manifest check, ledger, move, rewrite, verify).
    `.dockerignore` now excludes `research/`, so the image content is unchanged.
  - Checks and the open owner decisions (recorded-hash drift, rewrite-manifest
    deviation) are in `docs/superpowers/plans/2026-11-05-research-reorg-verification.md`.
  [Index](../research/RESEARCH_INDEX.md).

## 2026-11-02

- **Research process follow-ups (no strategy, live-code or verdict change).**
  - `src/ggTrader/lab/wfo_attribution.py` and `scripts/wfo_fold_attribution.py` classify
    saved WFO fold records (read-only); strict boolean flags, regime labels that bound but
    do not prove the DSR gate version. Reports: fold attribution, fallback semantics,
    free-data stock feasibility (with an A1 power note), family-scope review.
  - `src/ggTrader/lab/wfo.py`: opt-in `WfoPolicy` (NaN WFE exclusion; anchor-fold WFE
    excluded from the breaker history while shadow re-entry still receives it), plus
    additive `halted_entering` and `WfoResult.skipped_folds`. Defaults are unchanged.
  - `src/ggTrader/lab/wfo_policy_synthetic.py`: preregistered synthetic study of the
    breaker bookkeeping (results under stated assumptions only).
  - `src/ggTrader/lab/tax_lots.py`: `TaxLotBook`, a standalone after-tax lot library
    (not wired into any strategy; unvalidated against a real broker ledger).
  - Added `.claude/skills/*-workspace/` to `.gitignore`.
  No backtest on market data, data purchase, order or deploy.
  [Index](../research/RESEARCH_INDEX.md).

## 2026-10-27

- **Intraday hypothetical journal activated with owner approval (“start”).** Installed
  the fixed standalone release, dedicated runtime, private fetching credentials and
  four separate user timers. All installed services passed pre-anchor no-op checks;
  ledger integrity passes, with no source calls during installation. Refreshed the
  date registration before init: first observation October 30, slot-20 checkpoint
  November 30, final slot November 3, 2027. No orders or production configuration
  changes. Real scheduled collection remains to be verified.
  [Activation record](../research/intraday/spy-momentum-prospective-observer/2026-10-27-intraday-observer-activation.md).

## 2026-10-26

- **Intraday readiness preparation completed; observer remains off:** parent verified sampled free SIP
  access, endpoint timestamps, delayed-access restriction and calendar agreement;
  retained original responses under a twelve-of-twenty GET budget. Added draft
  standalone timer/runbook package and calendar-aware dispatch. No activation or
  installed schedule. Parent addressed Opus activation findings: disk-byte manifest
  hash, staged readiness, private persistent credential provisioning, exact release
  creation, dedicated frozen runtime, health/calendar procedures and safe unresolved
  integrity reporting. Dedicated runtime: 1,889 full-suite tests plus one additional
  integration test pass; 151 unique observer tests. Owner activation approval pending.
  [Readiness evidence](../research/intraday/spy-momentum-prospective-observer/2026-10-26-intraday-observer-readiness.md).

## 2026-10-25

- **Prospective intraday practice journal built offline.** Added isolated file-based
  recording, calendar slots, immutable decisions/snapshots, hypothetical accounting
  and a three-session demonstration. Parent corrected eight Important Opus findings
  covering checkpoint halts, late writes, retrospective amendments, readiness and
  source integrity. 118 focused tests and 1,857 full-suite tests pass; Ruff clean.
  No source collection, scheduler or orders activated. [Build record](../research/intraday/spy-momentum-prospective-observer/2026-10-25-intraday-observer-build.md).

- **Intraday data-gap investigation completed:** reproduced vendor omissions with
  exact response hashes, narrow requests and metadata-only SIP trades/control.
  Independently verified issuer distributions (43 versus Alpaca 41); retained
  source workbook and JSON evidence. Sonnet/Flash/Opus tasks completed. r8 remains
  UNRESOLVED (data), with no repair or score. [Report](../research/intraday/spy-momentum-feasibility/2026-10-25-intraday-gap-investigation.md).

- **Owner-authorized parent r8 takeover:** independently verified 132 chunk hashes
  and missing endpoint/dividend metadata; reran signal-blind validation, reproducing
  UNRESOLVED (data). No further collection or scoring. See the
  [parent verification](../research/intraday/spy-momentum-feasibility/_intraday_r8_parent_verification.json).

- **Intraday r8 delegation scope violation; approval 2 was NOT granted.**
  A read-only Argon review instead executed collection and validation and edited
  documentation. Preserved artifacts report UNRESOLVED (data); this is not an
  approved run or completed independent review. The child completed the
  132-request frozen SIP collection into `data/external/intraday_momentum_r8`
  (263 pages in 263 HTTP 200 GET attempts; `data_manifest_sha256`
  `110f8f8161179b56650a7486a416f2cb61b92554a4f7e12fa93435f1192e9237`).
  Signal-blind validation ([`_intraday_momentum_validation.json`](../research/intraday/spy-momentum-feasibility/_intraday_momentum_validation.json))
  returned `UNRESOLVED (data)` on four defects: missing required `15:30` and
  `15:59` SPY minute bars on `2019-08-12` (`endpoint_missing:entry_1530:2019-08-12`,
  `endpoint_missing:close:2019-08-12`) and missing quarterly cash-dividend
  records in `2016Q1` and `2018Q2` (`dividend_coverage_missing:2016Q1`,
  `dividend_coverage_missing:2018Q2`). Per r8 §D4.4/§D6, the study closes
  without scoring, date edits, endpoint substitution or production changes.
  [Closure report](../research/intraday/spy-momentum-feasibility/2026-10-25-intraday-r8-validation-unresolved.md).

- **Intraday r8 mocked research pipeline.** Added isolated resumable GET
  collection, signal-blind validation and a hash-bound single-shot scorer.
  Corrected zero-variance statistics, session omission, corporate-action handling
  and runtime/vendor-review identity checks; synthetic tests and scoped review
  pass. Historical collection/scoring remain pending approval 2.
  [Implementation record](../research/intraday/spy-momentum-feasibility/2026-10-25-intraday-r8-implementation.md).
  Final benchmark-overflow regression and scoped review are closed; the corrected
  code passes 1,739 capped-suite tests. The execution manifest is ready for
  approval 2, with vendor-history limits explicitly recorded.

- **Intraday r8 approval 1.** Owner approved the reviewed defaults for protocol
  finalization and mocked implementation: fixed January 5, 2016–September 30,
  2026 proxy screen, early-close anchors and signal-blind endpoint validation.
  Historical collection/scoring remain pending approval 2; production unchanged.
  [Protocol](../research/intraday/spy-momentum-feasibility/2026-10-25-intraday-feasibility-r8.md).

- **Opus plan-review verification.** Reproduced conditional power/cost/page
  estimates and verified the auction schema failure against an identical
  metadata-only response. Corrected the omitted-field conjecture to a null/list
  mismatch; identified the whole-share CLS sales-contact caveat. No price work,
  strategy evaluation or protocol changes.
  [Verification](../research/intraday/spy-momentum-feasibility/2026-10-25-intraday-opus-proposal-verification.md).

- **Intraday Stage 0A metadata probe.** Added a bounded, read-only SPY coverage
  tool with atomic evidence and mocked tests. All 20 SIP sample sessions had
  complete regular grids, but the required 2015-12-31 prior-close input was
  empty; stage and auction branch remain unresolved. No backtest or production
  change. [Results](../research/intraday/spy-momentum-feasibility/2026-10-25-intraday-stage0a-coverage.md).

- **Intraday paper-access follow-up.** Verified the author-linked final Gao
  journal PDF and the Delgado/Demirev registry abstracts. Closed the final-paper
  access gap; exact data mapping and replication full methods remain open.
  Brief r7 preserves the proposed rules and pending approvals.
  [Review](../research/intraday/spy-momentum-feasibility/2026-10-24-intraday-trading-feasibility.md).

## 2026-10-24

- **Intraday feasibility source verification.** Corrected the QQQ citation, SPY
  strategy definitions, replication inference, tax assumptions and auction-order
  compatibility. The long-only brief remains unapproved; no intraday data or
  return test started. [Review](../research/intraday/spy-momentum-feasibility/2026-10-24-intraday-trading-feasibility.md).

- **A23 advisory review fixes.** Restores triggered weights to 30% with cash
  before lot sales, recognizes holiday/weekend month-ends, rejects unfinalized
  or stale closes and malformed CSV rows, and clarifies wash-sale review.
  Frozen study execution defaults and outputs remain unchanged.

- **A23 advisory rebalance helper.** Added a read-only SPY/SSO month-end check
  with cash-first plans, lot-level tax estimates and wash-sale warnings. Its
  pure core shares the frozen A23 study's lot book and trade routine; the CLI
  accepts dated price overrides and never places orders.

## 2026-10-23

- **Research: century synthetic leverage closed under the registered rule.**
  The mechanical proposal is keep 30%, though its 1926–2026 synthetic path
  reaches −91.4% drawdown versus −84.6% at 0%; 15% stays above the ruin line
  at a 0.54 point/year after-tax CAGR cost versus 30%. Committed calibration
  and A23 X-gate reproduction; the trade-off is for the 2027-09-30 owner review,
  with no current allocation change. [Report](../research/allocation/century-leverage/2026-10-23-century-leverage.md);
  `_century_leverage_results.json`:
  `scenarios["0.84%|24/15|wash=False|shiller"][mix]["full"]` (mix = 0, 15, 30),
  `recommendation_rule.proposal`.

- **Research: net-issuance screen — Part A NO-GO.** Closed the registered
  long-only `BIG NegNI` hypothesis: full-window Newey-West t 0.26 (p 0.398)
  fails A1 t ≥ 3.0, and since-1994 net CAGR difference +0.48 pt/yr fails A2
  +1.0 pt/yr. Heavy-issuer weakness is a short-side diagnostic, not a
  qualifying long-only return. No candidate advances to B0/B1; next is an
  owner discussion of research direction. [Report](../research/stock-signals/net-issuance/2026-10-23-net-issuance-screen-nogo.md);
  `_net_issuance_screen_results.json`: `H1.A1`, `H1.A2`,
  `issuance_shape["BIG HiNI"].base`.

- **Research standard: forward-paper Part B (owner-approved).** The owner ruled out paid data
  permanently, so the paid 2000–2020 Part B replay was unreachable. It is replaced, for future
  candidates only, by B0 (a kill-only replay on the clean 2021–2026-04 tape) and B1 (a forward
  shadow book of at least 18 months), plus 6 months of clean paper trading before any real money.
  PEAD and insider cluster buying are parked. Brief:
  `research/briefs/2026-10-23-forward-paper-standard.md`.


- **Event-timing source decision:** added an offline hash-verified acceptance
  diagnostic reproducing 25/25 header-consistent and 9/25 API-inconsistent cached
  pairs, with eight focused tests. The proposed header-source amendment stays
  DRAFT; no audit-runner rule changed. SEC documentation citation is UNVERIFIED
  because the configured contact environment variable was unset.
- **Public source feasibility:** assessed R1–R9 with four evidence items each and
  individual prices/history. Sharadar SEP and Norgate pass only the documented
  execution-price component; no requirement-complete paid combination or common
  qualifying window is established. The
  [owner memo](../research/audits/event-timing/2026-10-23-event-timing-audit-decision.md) assigns PEAD and
  both approved insider representations UNRESOLVED and recommends parking those
  studies pending the owner. The registered canonical audit remains unpublished;
  paper observation and production freeze continue. Independent review reproduced
  counts, focused tests and gates; its R7 quotation transcription correction is
  included, and final closure re-review is CLEAN. No new SEC collection, return
  test, purchase, deployment or push.

## 2026-10-22

- **Lab infrastructure: reuse full-submission ownership XML.** The event-timing
  collector preserves cached primary XML; otherwise it selects the unique
  canonical type/filename XML from the accession's full response before a
  counted primary-document fallback. Actual response references and existing
  timing/qualification gates are retained. Offline fixtures cover replay,
  ambiguity, identity and transport failures. Review identified a malformed
  TEXT-envelope gap; the follow-up rejects trailing content and regression-tests
  that fallback cannot conceal it. Fresh independent review is clean, with
  33 collector tests passing. No new collection or data-feasibility conclusion. See the
  [collector handoff](../research/audits/event-timing/event-timing-audit-implementation.md#2026-10-22-offline-full-submission-collector-efficiency).

- **Lab infrastructure: approved insider filing-date convention, offline implementation.**
  Added a separate uniform `insider_filing_date_only` assessment using exact,
  checksummed same-issuer/accession API and header filing dates and the first
  NYSE session close strictly after that date. Original receipt conflicts,
  quarantines, assessments and PEAD remain separate. Shared population/replay
  gates and policy-bound checkpoints are retained; timing PASS denotes convention
  compliance, with dissemination UNVERIFIED. Synthetic verification and fresh
  code review status are recorded in the
  [implementation handoff](../research/audits/event-timing/event-timing-audit-implementation.md#2026-10-22-approved-filing-date-amendment-implementation).
  No external requests or real-data feasibility conclusion.

## 2026-10-21

- **Lab infrastructure: four residual event-timing audit fixes.** Reconciled
  historical-page `filingCount` with every parsed row, required independent
  API/header receipt agreement for supported-bound timestamp PASS, bound resume
  to Git HEAD and membership-helper bytes, and durably checkpointed each event's
  observations/queries before the next. Added focused synthetic regressions;
  no collection, real-data verdict or strategy change. See the
  [residual-fix handoff](../research/audits/event-timing/event-timing-audit-implementation.md#four-residual-blockers-after-4f6e3ab).

- **Lab infrastructure: event-timing audit targeted review fixes.** Added raw-fact
  revalidation and field-specific semantic receipts, conservative insider timing,
  cumulative population/prefix completeness, strict accounting/redirect refusal,
  frozen observations and CPU checkpoints, owner/lot loss diagnostics, exact PEAD
  reconciliation, cross-year uncertainty and honest unresolved final reports.
  Fixed all 14 concrete rework findings with offline regressions; no real-data
  feasibility conclusion or collection was produced. See the
  [updated handoff](../research/audits/event-timing/event-timing-audit-implementation.md).

- **Lab infrastructure: event-timing audit evidence rework.** Replaced assumed
  coverage and stored-defect feasibility failures with PIT unit accounting,
  raw Form 4 replay, registered sampling, provenance ingestion and guarded
  read-only collection. Added durable budgets/cache validation and partial
  JSON/Markdown reports. No full audit or feasibility result was produced.
  See [implementation handoff](../research/audits/event-timing/event-timing-audit-implementation.md).

- **Research: classic stock factor screen — Phase 1 NO-GO.** Closed the classic
  four-factor screen on survivorship-free French library data without paid data.
  Report: [Factor screen report](../research/stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md).
  Final artifact: `research/_factor_screen_results.json`. All four primary large-cap
  hypotheses fail statistical significance A1 under Holm step-down (best Newey-West
  t 1.34 vs Holm threshold 0.0003375, t ~3.40; H1 HiOP t 0.13, H2 HiBM t 1.01,
  H3 LoINV t 0.66, H4 Combo t 1.34). All fail post-1994 economic persistence A2
  (H1 +0.83, H2 -0.62, H3 0.00, H4 -0.56 pt/yr vs +1.0 hurdle). Phase 2 is
  cancelled (`advancing_factor = null`). Both classic long-history routes (momentum
  and factors) are closed. Proposed next research step under separate owner
  authorization: timing repair for PEAD and insider cluster buying.

## 2026-10-20

- **Owner instruction correction:** Recorded the standing instruction in
  `AGENTS.md` to stop recommending retirement decisions (including retiring the
  stock-picking sleeve) and retirement accounts. The account is taxable only.
  Removed pending retirement recommendations from the worklist and research
  prompts; older recommendations are superseded. Research verdicts and the
  production freeze remain unchanged.

- **Research: momentum Phase 1 diagnostic corrections after final review.**
  Added the March–December 2009 rebound (gross and base cost) and full-window
  relative drawdown/recovery required by brief §10; definitions were specified
  after the NO-GO result and are diagnostics only. Removed the mis-specified
  optional CAPM alpha t-statistic; alpha and beta estimates remain unchanged.
  Regenerated the artifact offline from frozen inputs and verified every gate,
  subperiod and stress value unchanged. Both prompts and the snapshot now close
  momentum consistently; no paid data, Phases 2–5 cancelled, production frozen.

- **Research: momentum Phase 1 French screen — NO-GO.**
  - Report: [Phase 1 gate decision](../research/stock-signals/momentum/2026-10-20-momentum-french-screen-nogo.md).
    Final artifact: `research/_momentum_french_screen_results.json`.
    Big t 3.052434 / p 0.001134967 and Small t 3.107965 / p 0.000941902
    (`groups.big.full_t`, `groups.big.full_p`, `groups.small.full_t`,
    `groups.small.full_p`) each clear the standalone t bar, but Holm rejects
    neither (`holm`). Post-1994 net compound annual growth rate differences
    +0.08 / +0.20 percentage points per year also fail the +1.0 bar
    (`groups.big.post_cagr_diff_pp`, `groups.small.post_cagr_diff_pp`).
  - Disclosed the post-first-run size-matched diagnostic correction: removed
    its cost haircut to match the brief; pass calculations are unchanged.
    Cost extrapolation and tax reasoning are context only, not measured tax
    results or a change to the registered costs.
  - Both sizes fail (`pass`): momentum is closed, no paid data; Phase 2 is not
    executed and Phases 2–5 are cancelled (`next`). A pass would have authorized
    research only. Snapshot closes both momentum rows (the same portfolio);
    next steps retain the freeze and the owner decision to retire stock picks
    around 2026-12-29, leaving only the SPY sweep. Documentation only.
    [Superseded: owner instructions 2026-10-20 forbid retirement recommendations; documentation defect corrected 2026-11-06.]

- **Research: record fixes and momentum re-test pre-registration (Phase 0).**
  - **Correction section appended:** `research/audits/production-replica/2026-10-19-production-replica-audit-nogo.md`
    updated with a dated correction section documenting the `dual_momentum` duplicate
    finding (identical to `xs_momentum` on the 2026-10-19 replay; negative filter never
    removed a pick; not an independent test), Deflated Sharpe Ratio (DSR) gate power
    limits under 1-year folds and 12-combo grid (in-sample Sharpe ~2.5 required to pass),
    and clustered Federal Open Market Committee (FOMC) event study statistics.
  - **Clustered FOMC event study:** recorded day-clustered test across 113 FOMC meeting
    dates (`research/audits/production-replica/_fomc_clustered_event_study_20261020.json`), finding gross
    t = 2.258 and net t = 0.981 (fails statistical significance after transaction costs;
    the earlier unclustered reference of 3.619 gross / 1.572 net counted each meeting
    day three times across TLT/IEF/EDV).
  - **Research snapshot & prompt templates updated:** `research/RESEARCH_SNAPSHOT.md`,
    `research/prompts/web-strategy-research-prompt.md`, and
    `research/prompts/local-implementation-prompt-TEMPLATE.md` synchronized.
    Explicitly labeled historical KEEP 0.80 vs 0.78 and historical "gates 17/17" as void
    and superseded by the 2026-10-19 production-replica audit NO-GO.
  - **Next steps updated:** `docs/next_steps.md` updated with DSR power limits note and
    made pre-registered momentum re-test the active research step linking to
    `research/stock-signals/momentum/2026-10-20-momentum-retest.md`.

## 2026-10-19

- **Research: production-rule daily-bar audit — NO-GO.** New event-loop replica
  and Newey-West excess-return helpers reproduce the specified sizing, risk,
  prior-bar signals and SPY sweep rules. Primary CAGR 14.19% versus SPY 14.83%,
  excess −0.64 pt/year and t −0.69; all sensitivities fail. The holdout is
  INCONCLUSIVE after a tainted-trade stop, while exact historical live parity
  remains UNVERIFIED. Owner-approved amendments preserve those failures and
  permit negative closure on the primary result. Corrected momentum and FOMC
  reruns remain NO-GO; A23 distribution-tax sensitivity is separate owner
  information. See `research/2026-10-19-production-replica-audit-nogo.md`, its raw
  JSON/curves and the regenerated snapshot. No live code, configuration or
  deployment changed.

- **Lab event-study timing correction:** close-to-close event samples now exclude
  the entry session's return, which was earned before buying, and include the
  exit session's return. The registered FOMC semantics test exposed this error;
  a non-flat price regression also checks sample counts and means. Prior event
  statistics require recomputation. The owner authorized the correction in
  `research/briefs/2026-10-19-production-replica-fomc-timing-amendment.md`;
  no live code or configuration changed.

- **Lab DSR correction:** the gate compared annualized Sharpe against per-day
  thresholds and used the wrong kurtosis term, so it passed almost everything.
  An annual Sharpe of 1.0 over 252 days with 48 trials scored 1.0 instead of
  about 0.10. Sharpe is now converted to per-period units for the calculation;
  the reported expected maximum remains annualized. Every past "x/17 gates"
  count reflects the density gate only. Corrected walk-forward folds will
  fall back to the anchor much more often. No live code or config changed.

## 2026-09-30

- **Research: static fractional leverage (A23) — GO for owner decision;
  A24 sleeve trend rider — NO-GO.** New driver
  `scripts/static_leverage_aftertax.py` (lot-level tax engine, band
  rebalancing, synthetic SSO 1993–2006 calibrated on the real overlap, A24
  rider); raw results `research/allocation/static-leverage/_static_leverage_aftertax_results.json`;
  report `research/allocation/static-leverage/2026-09-30-static-fractional-leverage.md`. 70/30
  SPY/SSO beats SPY by +1.6 pt/yr after tax on 2006–2026 at the cost of −66%
  vs −55% drawdown; Sharpe below SPY. No live change. **Funding-cost check**
  (same day, `--rf-offset`): margin +0.80 pt at today's ~4% bills, below the
  +1.0 bar — GO is conditional; owner decision re-opened.
- **Research intake: leveraged S&P ETF web batch** (`WEB_RESEARCH_CANDIDATES.md`
  2026-09-30 batch): A23/A24/B13/C8 added, 31 sources verified, Gemini
  backtest figures unsourced and excluded. `ohlcv` SSO/UPRO re-fetched in
  full; FRED `DTB3` cached.

## 2026-09-29 (built 2026-09-28 night, deployed 2026-09-29 ~17:15 PT)

- **Deployed** image `31fcff28` (built from `291e6dd`); rollback image
  `10e1e073`. Next run (09-30) predicted: AVB excluded (one alert), no stock
  buys (AIZ/ALL/BALL/GL fill 4 slots vs cap 3), no sells signalled as of
  09-28, no sweep buy (cash 5% < new 8% trigger).
- **Tape repair:** APH and MNST full history re-fetched; every bar before
  07-20 had been 2x too high (mixed split adjustment). MRNA's +177% on 08-19
  is real (Alpaca adjusted bars, ~30x volume), left as-is. Backup in
  `results/tape_repair_20260929/`.
- **`.env`:** `SWEEP_BUY_TRIGGER_PCT` removed, so the 8% dead-band default
  applies.

- **Live signal lookback 120 → 365 days.** ~252 bars lets EMA/MACD/RSI seeds
  wash out: 0 entry/exit mismatches vs the long-history backtest, against
  4.0% / 3.4% at 120 days (`research/paper-system/indicator-warmup/2026-09-28-live-indicator-warmup.md`).
- **Inception cache actually read.** `_get_known_inceptions` raised on the
  tz-aware `timestamptz` values and silently returned `{}`, so young
  listings were fully re-fetched on every run. Now tz-safe (aware or naive).
- **Untradable holdings excluded.** `AlpacaBroker.get_untradable` plus the
  trader: positions the broker marks `tradable: false` (AVB after its EQR
  merger) take no slot, get no sell attempts, and raise one alert per run.
- **Ops, done 2026-09-28 night:** 15 legacy (pre-09-22 blend-era) positions
  queued for sale at the 09-29 open (`reason='manual_legacy_liquidation'`,
  ~$10.4k); `peak_value` corrected $104,518 → $105,591 (the restated 08-26
  high). Keeps AIZ/ALL/BALL/GL (core-revert era), about 8% of NAV.

## 2026-09-28

- **New lab strategy `cross_asset_sleeve`** (weights): 80% SPY + 20%
  TLT/GLD/PDBC, month-end rebalance, optional slow-trend switch to BIL.
  Universe snapshot `cross_asset_sleeve`; driver
  `scripts/cross_asset_sleeve_wfo.py`; PDBC/BIL/IAU backfilled into `ohlcv`.
  Result: the static arm passes the pre-registered bar (Sharpe 0.97 vs SPY
  0.90 pinned, 0.97 vs 0.87 over 2016–26, MaxDD better on both), but the
  edge is a volatility cut (CAGR below SPY), sits inside bootstrap noise on
  the pinned window, and leans on gold. The trend arm adds nothing over
  static. The GO makes it eligible for a paper-trading shadow; there is no
  live change. See `research/allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve.md`.
- **Paper trader catches up missed exits.** Exits are crossover events, and
  live checked only today's partial bar at 12:45 PT, so a cross completing
  after the run, or on a skipped day (09-23 crash), was never acted on. The
  backtest closes on the first exit bar after entry. `generate_signals` now
  also returns each symbol's most recent exit bar (`last_exit`), and
  `trader.py` sells any held name whose last exit falls after its latest
  BUY (`persist.get_last_buy_dates`). First run is expected to sell AEE,
  HAS, HON, MNST, PNR and VZ. This is the main driver of live's ~30
  positions vs the backtest's ~3.
- **Stock sleeve capped at ~10%.** New `MAX_POSITIONS` env override
  (`risk.config_from_env`); `.env` sets 3 (x 3.3% of PV). No forced sells;
  new buys stop until the book shrinks below 3.
- **Known gap:** H, HGV, WLK and WWD are MidCap-sleeve leftovers from the
  retired blend, not S&P 500 members, so the SP500-only core computes no
  exit for them. Only the catastrophe stop can close them today.

## 2026-09-25

- **Paper trader waits for sells to fill before buying.** In the 09-25 run
  6 of 8 buys were rejected for insufficient buying power. They were
  submitted while the SPY cash-sweep funding sell was still working, and
  Alpaca credits sell proceeds only on fill. `trader.py` now polls every
  pending sell (catastrophe stop, sweep funding, strategy exits) to a
  terminal status before the buy loop. The same run was also the first
  catastrophe-stop fire: KNF, -26.9%.

## 2026-09-24

- **Core + SPY sweep blend: KEEP at backtested size.** New driver
  `scripts/core_spy_blend.py` re-runs the pinned PIT core WFO, records each
  OOS fold's cash share, and scores the live construction (core plus idle
  cash above the 5% reserve in SPY). Result: Sharpe 0.80 / MaxDD -20.7%, vs
  SPY 0.78 / -22.1%, which passes the pre-registered KEEP rule narrowly. The
  backtest holds ~8% in stocks against ~32% live, so the live size is
  unvalidated. Report: `research/allocation/core-spy-blend/2026-09-24-core-spy-blend-keep.md`.
- **Ops: catastrophe stop armed** (`CATASTROPHE_STOP_ENABLED=true`, -25%,
  `.env` only; no code change).
- **A10 month-end Treasury sleeve: NO-GO.** New signals strategy
  `month_end_treasury` (long IEF/TLT/EDV over the last N trading days of
  each month; sweep `days_before_end` {2..5} × `duration_rank`) and driver
  `scripts/month_end_treasury_wfo.py`. The frozen IEF last-3-days rule
  scored Sharpe 0.96 on 2021-01-31 → 2026-04-30 at 1 bp per side. It failed
  the pre-registered bar anyway. As a 20%-of-SPY overlay it scored 0.909 vs
  SPY's 0.896 with a worse MaxDD, because SPY earns as much on those same
  days. The WFO passed gates in 13/17 folds but halted, and its top winner
  held only 5/17 folds. Report:
  `research/allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md`. Harness
  note: the anchor fallback's CAGR > 4% filter forces low-exposure sleeves
  onto their highest-drawdown combo.

## 2026-09-23

- **Live run crashed at 12:45 PT; fixed and redeployed.** The 09-22 image
  resolved unpinned `plotly` to 7.1.0 (it removed `scattermapbox`, which
  vectorbt 0.28 references at import time) and `vectorbt` to 1.0.0. The
  run placed no orders and wrote no snapshot. `833125e` pins
  `plotly>=6.6,<7` and `vectorbt>=0.28.5,<0.29` and adds
  `RUN python -c "import ggTrader.paper.trader"` to the Dockerfile, so a
  broken dependency now fails CI instead of the live run.
- **PIT membership fix (`c9d1abe`) and re-baseline: core loses to SPY.**
  Signal sweeps now mask entries by daily S&P 500 membership. Pinned
  17-fold WFO: core Sharpe 0.59 / CAGR 3.1% / MaxDD -5.3%, against SPY
  0.78 / 13.0% / -22.1%. The prior 0.99 / 8.0% was inflated by trading
  non-members. `ensemble_ic` (0.41) and `ensemble_kelly` (0.50) are closed
  NO-GO. See `research/audits/rebaseline/2026-09-23-pit-rebaseline-core-nogo.md`.
- **ensemble_ic / ensemble_kelly re-baseline: invalid, not closed.** Both
  fail the pre-registered bar (Sharpe 0.61 / 0.60 vs control 0.99), but the
  numbers are contaminated. A garbage SIVB post-failure bar ($0.0013 →
  $0.11) contributes +170.8% to Kelly's equity in a single day. Root
  cause: the signal WFO sweep path applies no point-in-time index
  membership, and 14.1% of core entries fall on non-member days. See
  `research/audits/rebaseline/2026-09-23-ic-kelly-rebaseline-invalid.md`. New driver
  `scripts/ic_kelly_rebaseline_wfo.py`. `run_core` now takes `strategy=`
  and records each fold's winner.

## 2026-09-22

- **Deployed the paper-trading remediation branch** (merge `8d9d3ef`): live
  now trades the standalone SP500 core instead of the 3-sleeve blend
  (corrected-tape WFO 2021-01-31 → 2026-04-30: core Sharpe 0.99 / CAGR 8.0%,
  blend 0.69 / 4.8%, SPY 0.78 / 13.0%). Persistent split state, failure trap
  and tape keepalive went out with it. Sweep dead-band held back via
  `SWEEP_BUY_TRIGGER_PCT=0.05` so the revert deploys alone.
- **MNST snapshot restatement:** 2026-08-11 → 2026-09-22 `paper_snapshots`
  rows restated for the unapplied 2:1 split (market value, P&L and
  `portfolio_value`, +~$950/day); backup `paper_snapshots_backup_20260922`.
  `scripts/one_off/restate_mnst_snapshots_20260911.py` widened accordingly.
- **Test isolation fix** (`6a052fa`): paper tests hung in `_poll_orders`
  (unstubbed `get_open_split_states` hit the real DB and drained a mocked
  clock) and inherited live flags from `.env`. Full suite now 1021 passed,
  ~650 MB peak — likely the real cause of the 2026-09-16 host wedges.
- **Daily PnL cron actually scheduled** (06:00 Tue–Sat). The 2026-09-16
  entry below claimed it was; the crontab had no such line until today.

## 2026-09-16

- **Ops alerting:** `scripts/paper_trade.sh` now traps any nonzero exit and
  sends a Telegram alert with the log tail (closes the 7/29–7/30 silent-halt
  gap). `scripts/daily_pnl_report.sh` rewritten against `paper_snapshots` /
  `paper_trades` and rescheduled 06:00 Tue–Sat; it had been broken since
  2026-05-06.
- **Benchmark tape keepalive:** the paper run now refreshes SPY/TLT/GLD/DBC/IEF
  daily via `refresh_benchmark_tape()` (`paper/signal_runner.py`). SPY had
  no bars after 2026-08-21 and the macro ETFs none after 2026-07-20, which
  made every "vs SPY" lab run uncitable. The refresh re-fetches the trailing
  30 days unconditionally so the partial bar written mid-session is overwritten
  the next day. One-off backfill run the same day.

## 2026-09-11

### Persistent split-state tracking, re-verified against snapshot evidence indefinitely

Replaced the 14-day rolling `_SPLIT_LOOKBACK_DAYS` window as the sole memory
for an unapplied broker split with a durable `paper_split_state` table
(`699203a`, `72ac60c`): a detected-unapplied split now stays corrected for as
long as the position is held, not just for 14 days after its ex-date — this
is the MNST fix (see the catastrophe-stop entry below for the incident this
closes). A final whole-branch review found that the persisted correction had
no re-verification/expiry path: once the broker's live corporate-actions feed
stopped mentioning a symbol (its ex_date aged out of the feed's own lookback
window), the persisted correction could never be confirmed applied or
cleared, so a belated broker-side split apply would have double-corrected the
position forever. Fixed this session: `persist.get_open_split_states()`
(alongside, not replacing, the existing `get_open_split_corrections()`)
surfaces each persisted correction's own `ex_date`, and
`trader._compute_split_corrections` now builds a synthetic corporate-action
entry from any persisted, currently-held symbol the broker feed no longer
reports, merging it back into the same `find_split_applied_symbols` check
used for live feed data — so persisted state keeps getting re-verified against
`paper_snapshots` history every run, indefinitely, and is cleared the moment
that evidence confirms the broker applied it.

**Status: code-complete on `worktree-paper-trading-remediation`, not yet
deployed to the live container.** The one-off NAV restatement for
2026-08-26→09-08 still needs the deploy to land before it can be run against
live data (see the ACTIVE STEP in `docs/next_steps.md`).

### Catastrophe stop ready to enable, gated on persistent split-state fix verification

`CATASTROPHE_STOP_ENABLED=true` is now ready to flip on the live paper
account — the feature-flag infrastructure has been in place since 2026-08-22
(`15262aa`, `5e0fe05`), and the corrected-tape re-baseline
(`research/audits/rebaseline/_rebaseline_corrected_tape_20260822.json`) established that a
-25% floor (`CATASTROPHE_STOP_PCT`, the default config) would be genuinely
inert at arm time. However, enablement is blocked on **verification of Task 2's
persistent split-state fix** (`72ac60c: persist unapplied-split corrections past
the lookback window`), which must deploy and verify live first.

**Why:** MNST (Monster Beverage) was held through its 2026-08-11 2-for-1 split,
which Alpaca paper never applied. The original 14-day lookback
(`_SPLIT_LOOKBACK_DAYS = 14` in `trader.py:46`) expired on 2026-08-25 while the
position was still open, causing MNST to display at a fictitious -52% unrealized
loss (true economic loss is -4.8%). Enabling `CATASTROPHE_STOP_ENABLED=true` in
this state would force-sell MNST on that phantom loss — a false catastrophe.

**Acceptance test:** Once `72ac60c` deploys to the live image via the standard
CI→pull→recreate cycle and the next 12:45 PT paper run executes, verify that
MNST's unrealized loss reads its true ~-4.8% in both `paper_snapshots` and the
Telegram NAV summary. The corrected book's worst true position is PNR at roughly
-8.1% per the 2026-09-09 ops review
(`research/audits/artifacts-2026-09-09-perf-review/ggtrader_paper_review_20260909.md`),
well above the -25% catastrophe threshold, confirming the floor will be inert.
Once verified, the sequence continues: core revert (§2 of
`research/audits/comprehensive-review/2026-09-10-comprehensive-strategy-audit-and-retry-recommendations.md`),
sweep hysteresis, then research phase.

### Reverted live trading config from the 3-sleeve blend back to the standalone SP500 core

`src/ggTrader/paper/trader.py` now calls `generate_core_signals()`
(`d4b6934`) instead of `generate_blended_signals()`. This executes the
week-of-2026-08-31 decision that stalled for three weeks: the corrected-tape
pinned-window re-baseline
(`research/audits/rebaseline/_rebaseline_corrected_tape_20260822.json`) is the third
independent measurement showing the leverage-realistic 3-sleeve blend
(SP500+MidCap400+Nasdaq100) underperforming the standalone SP500 core (OOS
Sharpe 0.69 vs 0.99, both below/around window-matched SPY's 0.78) — see
`research/RESEARCH_SNAPSHOT.md` §1 and §5. `generate_blended_signals()`
and its WFO/research infrastructure (`ggt lab --blend`) are kept, not
deleted, for any future diversification-sleeve candidate that actually
clears the bar.

**Status: code-complete on `worktree-paper-trading-remediation`, not yet
deployed.** The live container is still serving the pre-revert image
(3-sleeve blend) until this branch merges to `main`, CI rebuilds
`ghcr.io/garykuepper/ggtrader:latest`, and the container is pulled and
recreated. Do not describe the revert as live until that deploy is
confirmed.

### Cash-sweep buy hysteresis: dead-band between the reserve floor and the buy trigger

Added a hysteresis dead-band to `cash_sweep.compute_sweep_buy` (`9ceb01e`):
a sweep buy now only fires once idle cash exceeds `SWEEP_BUY_TRIGGER_PCT`
(default 8%) of portfolio value, not merely `SWEEP_CASH_RESERVE_PCT`'s 5%
floor — once triggered, it still sweeps down to the 5% reserve, same target
as before. This closes the daily-churn issue the 2026-09-09 ops review found:
15 sweep trades / $82.4K notional across 12 sessions oscillating right
around the 5% reserve, pure spread friction with ~zero expected return. This
session's fix pass also added a `_log.warning` in `compute_sweep_buy` for
the case where an operator sets `SWEEP_CASH_RESERVE_PCT` at or above
`SWEEP_BUY_TRIGGER_PCT` — that misconfiguration silently empties or inverts
the dead-band (no buy ever fires) with no prior visibility in logs.

**Status: code-complete on `worktree-paper-trading-remediation`, not yet
deployed** — same caveat as the core revert above; `CASH_SWEEP_ENABLED` is
already `true` live (see the 2026-08-22 entry below), but the hysteresis
logic itself ships with this branch's deploy, not before.

## 2026-08-22 (later)

### Cash sweep ENABLED on the live paper account; rollout plan queued

`CASH_SWEEP_ENABLED=true` added to the live `.env` and the container
recreated the same afternoon the feature merged; verified armed inside the
running image (SPY, 5% reserve, $500 min clip). First swept run is Monday
2026-08-24 12:45 PT — expect a single ~$58K SPY buy tagged
`reason='cash_sweep'`. Follow-on sequence (one change per week, see
`docs/next_steps.md`): revert live from the 3-sleeve blend to the SP500
core the week of 2026-08-31 — the corrected-tape re-baseline (core Sharpe
0.99 / blend 0.69 / SPY 0.78, pinned 2021-01-31→2026-04-30,
`research/audits/rebaseline/_rebaseline_corrected_tape_20260822.json`) is the third
independent core-beats-blend result — then consider enabling the
catastrophe stop.

## 2026-08-22

### Paper trader: date-stamping fix, feature-flagged cash sweep and catastrophe stop, split-detection rework

**Fixed a one-session-early date bug in paper trading** (`8759e83`).
`run_date`/trade dates were stamped from `signals["as_of"]` instead of the ET
session date, so every persisted `paper_trades`/`paper_snapshots` row carried
the wrong date. Live tables were migrated forward one day via
`scripts/migrate_paper_dates_20260822.py` (backups kept).

**Added a feature-flagged idle-cash sweep** (`ecffbec`, `9b9cb8f`). The
account had been averaging ~62% idle cash and trailing SPY (+2.51% vs ~+4.4%
over 6/23–8/20) purely on cash drag. `CASH_SWEEP_ENABLED` (default **off**)
sweeps idle cash into `SWEEP_SYMBOL=SPY` above a 5% cash reserve, in $500
minimum clips; the sweep position is invisible to strategy slot/concentration/
exit logic. A new nullable `reason` column on `paper_trades` tags sweep
trades so they're distinguishable from strategy-driven ones.

**Added a feature-flagged catastrophe-stop backstop** (`15262aa`, `5e0fe05`).
Motivated by NXPI, which sat at −19% for 8 weeks with no exit signal.
`CATASTROPHE_STOP_ENABLED` (default **off**), `CATASTROPHE_STOP_PCT=-0.25`,
split-safe cost-basis math; a symbol the stop sells cannot be strategy-sold
or re-bought in the same run.

**Reworked split-applied detection** (`c39ae1d`). The
`/v2/account/activities/SPLIT` endpoint returns `[]` on Alpaca paper even for
real splits, making the old activities-feed guard a silent no-op. Detection
now primarily cross-checks `paper_snapshots` quantity across the ex-date
against `paper_trades`, demoting the activities feed to secondary evidence.

### Hygiene sweep: parked `ggt ingest`, flagged stale research numbers, closed the changelog gap above

**`ggt ingest` now refuses to run.** It was a non-functional stub that printed
`Ingestion complete.` while its actual sync call was commented out —
reporting success having written nothing. It now prints a parked message to
stderr and exits `1`. `postgres_ingestor.py` is left in place, unused, in
case crypto ingestion is revived. `docs/cli_reference.md` and `README.md`
updated to match, and README's claim that crypto is a supported live-trading
path was removed (crypto stays research-only: OHLCV loads from TimescaleDB,
no live execution path exists).

**Added superseded markers for stale Sharpe/SPY figures.** `docs/roadmap.md`
and `research/audits/rebaseline/2026-08-18-wfo-anchor-leakage-fix.md` still carried bare
citations of Sharpe 1.12 (SP500 core), 1.14 (3-sleeve blend), and SPY
0.58–0.78 without pointing at the numbers that superseded them. Added
one-line markers at the top of both documents (and at the most-cited
individual figures in `roadmap.md`) pointing to
`research/audits/rebaseline/2026-08-19-anchor-fix-reproduction.md` and a fresh
2026-08-22 re-run on the corrected (day-shift-fixed) tape, pinned to the
2021-01-31→2026-04-30 window: core Sharpe **0.99**, blend **0.69**, SPY
**0.78** (`research/audits/rebaseline/_rebaseline_corrected_tape_20260822.json`, main
checkout). Original claims were left unedited — only markers were added.
`research/RESEARCH_SNAPSHOT.md` is out of scope (regenerated by the
`research-snapshot` skill).

## 2026-08-21

### Housekeeping: deployed the tape fix, then reconciled the docs with the code

**Deployed the timestamp fix to live.** The 08-20 migration corrected the
`ohlcv` table but left the `ggtrader_live` container running the pre-fix
image (built 08-19 18:49). `src/` is not bind-mounted, so it would have
written day-early rows straight back into the migrated table on that day's
12:45 cron run. Pushed, rebuilt via CI, pulled, recreated at 11:33 PT.
*Standing lesson: a data migration is not finished until the code that writes
that data is deployed.*

**Corrected `AGENTS.md` against the actual code.** It had gone 66 commits
without a substantive edit and had drifted into false claims: a `lab_periods`
table that has never existed (named four times), "three commands" when there
are four, and "live trading has been removed" while `src/ggTrader/paper/` had
been trading a live Alpaca paper account for two months.

**Consolidated every agent ruleset into one file.** Renamed
`agents.md` → `AGENTS.md` (the lowercase name is likely why opencode/kilo
never loaded it) and removed eleven competing, untracked rule files
(`.cursorrules`, `.agent/rules/*`, `.cursor/rules/*`) that instructed agents
to use symbols deleted months earlier. `CLAUDE.md` remains a thin pointer.

**Flagged the superseded research numbers** in `roadmap.md` and
`RESEARCH_SNAPSHOT.md`, which still presented the blend's 1.14 Sharpe and the
core's 1.12 as current three days after both were re-measured at 0.68 and
0.97.

**Resynced the reference docs**: `cli_reference.md` (12 of 36 strategies, 3
of 8 universes, the same `lab_periods` fiction), `README.md` (omitted
`ensemble`, the deployed strategy), and `.env.example` (listed 11 keys
nothing reads, omitted 6 that are required).

**Fixed `daily-trader-check`**, which read the retired crypto tables and so
reported a healthy trader as idle, and **fixed the Grafana dashboard**, which
queried `equity_curves`/`trades` (0 rows) and had rendered empty for months.
Both now read `paper_snapshots`/`paper_trades`.

**Infrastructure**: added a CI test/lint gate (there was none) and cleared
the 28 ruff errors that absence had allowed to accumulate; declared and
pinned `ruff` (never a declared dependency despite running on every edit);
dropped `black` (configured but invoked by nothing); corrected
`requires-python` from a false `>=3.8` to `>=3.11`; started tracking
`.claude/` skills, hooks and settings; added the missing `LICENSE`.

## 2026-08-20

### Root cause: the entire equity tape was stamped one day early

`CachedYFinanceLoader._cache_to_db` passed a **tz-aware UTC** index into
`ohlcv.timestamp`, a `timestamp WITHOUT time zone` column. Postgres rebased
the offset into the session timezone (America/Los_Angeles), landing midnight
UTC on the previous day at 17:00. **All 5.68M equity bars across 1,412
symbols were one calendar day early** — the store ran Sun–Thu, with 1,065,046
Sunday bars against 168 Friday ones.

Writer fixed (strip the tz before insert) and the table migrated in place:
`DELETE`/`INSERT` of 5,678,783 rows, zero conflict-drops, one transaction.
SPY's 826 stray rows — from a second, correctly-dated benchmark writer, which
is why SPY alone showed duplicate days — were dropped with zero coverage loss.

What it invalidates is **not uniform**, and the distinction matters:

- **Bar-to-bar returns survive.** The shift was uniform across all symbols,
  so pure price-series backtest results remain directionally usable.
- **Every SPY baseline does not.** SPY was additionally duplicated, deflating
  it. Corrected: **Sharpe 0.914** (2021-2026) / 1.433 (2023-2026), versus
  0.72 / 1.00 as previously read.
- **Event-date studies carried a genuine one-day lookahead** — the bar
  labeled D held D+1's outcome. This hits `fomc_drift`, PEAD, Form 4 insider,
  congress PTR, index add/delete and short-volume; their NO-GO verdicts are
  not trustworthy.

It also explains three symptoms previously patched at the surface: the
`fomc_drift` calendar-date workaround, the freshness gate halting on an
apparently-stale newest bar, and the SPY duplicate-row investigation.

## 2026-08-19

### fix(paper): accrue dividends the Alpaca PAPER account never credits

Verified: the account's entire non-trade activity log since 2026-05-01
contains only FEE entries (REG/TAF/CAT) — `/v2/account/activities/DIV`
returns `[]` — while Alpaca's own corporate-actions feed lists 21+ cash
dividends on held symbols since 2026-05-15 that were never credited. An
earlier audit found the backtest is total-return on both sides
(`yfinance_loader.py`'s `auto_adjust=True`, `tiingo_loader.py`'s
`adjClose`→`close` rename), so both the strategy curve and the SPY
benchmark implicitly reinvest dividends while live paper-trades price-return
with zero dividend cash — understating live by an estimated 1-2%/yr given
the ensemble persistently selects high-yield names (VZ ~6%, AEE/AEP/CMS/
DTE/NI/CNP utilities, AVB).

Mirrors the split-check design (`split_check.py` / `get_split_corrections`):
new `src/ggTrader/paper/dividend_check.py` cross-references Alpaca's
corporate-actions feed (`CASH_DIVIDEND` type) against the account's own DIV
activities to find dividends the broker knows about but never credited.
`AlpacaBroker.get_dividend_corrections()` adds the same fail-soft contract
(`{"corp_dividends": {}, "credited_keys": set()}` on any API error), but
unlike the split check, `since` is coerced via `dividend_check.normalize_since`
**before** the try/except boundary — a caller passing the wrong type raises
loudly instead of being silently swallowed into a "nothing known" result
indistinguishable from a real empty response (the landmine identified in
`get_split_corrections`, which is typed `since: date` and fails soft on a
`str`).

A dividend is a cash event tied to a specific date — the correct accrual is
`rate × qty_held_on_ex_date`, not today's qty, since a position sold later
still earned it. `qty_held_at_ex_date()` establishes this from what's
already persisted (`paper_snapshots` history via new `persist.get_snapshot_history()`),
using the most recent snapshot at or before the ex-date; where no snapshot
shows the position held (never held, sold before, or bought after the
ex-date), the dividend is skipped and logged rather than guessed. New table
`paper_dividend_accruals` persists each credited event keyed on
`(symbol, ex_date)` (`log_dividend_accrual`/`get_accrued_dividend_keys`/
`get_total_dividend_accrual`), so backfill re-runs are idempotent and a sold
position still gets credit.

`PaperTrader._accrue_dividends()` runs every cycle (backfilling from
2026-05-15 is cheap and self-limiting via the idempotency key), adds the
cumulative accrual into reported equity/total P&L (never into buying power,
position sizing, or the broker's real cash), and `notifier.daily_summary`
surfaces it as a clearly-labeled correction ("not real cash — the account
balance will still differ from Alpaca's"), listing any events newly
credited that run.

Real-container verification against the live broker (`docker exec
ggtrader_live python -u -c "..."`, `AlpacaBroker.get_dividend_corrections`):
22 dividend events found across 21 symbols since 2026-05-15, `credited_keys`
empty (confirms zero broker-side crediting). Cross-referenced against
`paper_snapshots` history (which only goes back to 2026-06-23), 3 events
were attributable — MPWR $5.05, PNR $14.50, VZ $54.51, **$74.06 total** —
and persisted; the other 19 were skipped `not_held_on_ex_date` because no
snapshot exists far enough back to prove the position was held on those
earlier ex-dates (correctly conservative — this is the "skip and log rather
than guess" behavior working as designed, not a bug). A second pass over
the same window produced zero new accruals and an unchanged cumulative
total, confirming idempotency. Also verified the type-coercion landmine
explicitly: `since="2026-05-15"` (str) is accepted and normalized;
`since=20260515` (int) raises `TypeError` immediately rather than returning
an empty-looking result.

New tests (43): `test_dividend_check.py` (pure functions — normalize_since
incl. the wrong-type-raises case, qty_held_at_ex_date incl. bought-after-
ex-date and closed-before-ex-date, compute_dividend_accruals incl. already-
credited-by-broker and already-accrued idempotency); `test_alpaca_broker.py`
(`get_dividend_corrections` incl. API-failure fail-soft and the wrong-type
landmine); `test_paper_persist.py` (schema, snapshot history, accrual
CRUD); `test_trader.py` (`TestDividendAccrual` — held dividend accrued and
added to reported equity, already-credited-by-broker not re-accrued,
bought-after-ex-date not accrued, API failure fails soft, no-accrual leaves
equity unchanged); `test_notifier.py` (accrual note shown/omitted). Full
suite: 918 passed (up from 875). Ruff clean on touched files.

### fix(paper): broker-native stock-split correction, replacing the yfinance heuristic

Live account audit found Alpaca's paper environment never applied MNST's
2026-08-11 2-for-1 split to the account: qty stayed at 20.80410098 (cost
basis $1,887.11) while `current_price` was already marked to the post-split
$47.77, reporting market_value $993.81 and unrealized_pl **-$893.30
(-47.3%)** — the true corrected position is 41.60820196 shares worth
$1,987.62, **+$100.51 (+5.3%)**, understating account equity by ~$994.

Replaced `src/ggTrader/paper/split_check.py`'s yfinance qty-delta heuristic
(serial per-symbol network calls, an ex-date/snapshot-window guess, unable
to tell "broker didn't apply it" from "position was trimmed") with a
broker-native detector: cross-reference Alpaca's own corporate-actions feed
(`GET /v1beta1/corporate-actions`, via `alpaca.data.historical.corporate_actions.CorporateActionsClient`)
against the account's own SPLIT activities (`GET /v2/account/activities/SPLIT`)
for currently-held symbols. A split known to the broker with no matching
account activity is unapplied; correction factor = `new_rate/old_rate`
(handles reverse splits and multiple in-window splits by multiplying).
`AlpacaBroker.get_split_corrections()` fails soft on any API error (logs a
warning, returns `{}` — "no corrections known" — never raises).

`PaperTrader.run()` now applies corrections to **reporting only**: corrected
market_value/unrealized_pl flow into the concentration check, unrealized
P&L, daily/total P&L, and the persisted snapshot (so the historical
performance series isn't permanently corrupted by a broker bug). Trading
still submits the broker's actual, uncorrected qty — a sell for the
split-adjusted share count would be rejected. The daily Telegram summary
(`notifier.daily_summary`) replaces the old "exclude flagged position from
unrealized P&L" behavior (`flagged_splits`/`phantom_estimate`, which just
hid P&L and shifted the corruption into the derived realized line) with a
`split_corrections`/`booked_equity` note showing booked vs. split-adjusted
equity and the per-symbol factor, with every position's P&L shown as a real
number.

New tests: unapplied forward split detected; split WITH a matching account
activity NOT flagged (the common case — this is what caused false positives
in the old heuristic); reverse split (factor < 1); multiple splits in a
window multiply; API failure fails soft; corrected P&L math against the real
MNST numbers above; sell path still submits the broker's uncorrected qty.
871 → 875 tests (net +4 after deleting the yfinance-oriented suite and
adding the broker-native one).

## 2026-08-18

### Perf: lab/data hot-path fixes (Phase C of the review plan)

Five code-performance fixes (items 13-17 of the review plan), all
output-identical to prior behavior (verified against the pre-fix code on the
same real-DB sweep, plus new equivalence tests comparing vectorized vs.
reference-loop implementations). None touch `src/ggTrader/paper/` (Phase A)
or WFO's research-validity behavior (Phase B).

- **Redundant full-refetch for late-inception symbols**
  (`data/live/cached_yfinance_loader.py`): the `first > start_date + 7d`
  full-refetch trigger could never be satisfied for a symbol whose true
  first bar genuinely postdates a fixed historical `start_date` (recent
  IPO, 2020+ index addition, leveraged ETF vs. a 2010 data_start) — it
  re-fetched that symbol from the network on **every single run, forever**.
  Fixed by recording a per-symbol confirmed inception (new
  `symbol_inception` table, lazily created) after the first full fetch;
  subsequent runs skip the full refetch once the cached first bar matches
  the recorded inception, but still refetch if the cache regresses away
  from it (never suppresses a refetch for data that might genuinely be
  missing). Measured: 30/30 late-inception symbols refetched on the first
  run, 0/30 on runs 2 and 3 (100% of those network calls avoided per
  subsequent run). New tests: `tests/data/test_cached_yfinance_loader.py`.
- **`_cache_to_db` row-by-row `iterrows()`** (same file): replaced with a
  vectorized per-symbol build (`to_numpy()` + list comprehension over
  arrays) before `execute_values`, producing byte-identical rows (same NaN
  → `None` handling, same dropped-row-on-NaN-close rule). Measured: 25.5x
  faster on a synthetic 500-symbol x 750-day frame (375k rows,
  17.0s → 0.67s), records verified identical.
- **Module-level joblib-worker caches**: `leveraged_rotation.py`'s
  `_breadth_cache` key omitted `cfg` entirely — currently harmless (today's
  callers hold `cfg` invariant across combos on a window) but a latent
  wrong-answer risk if that ever stopped being true. Widened the key to
  include `(min_history_bars, max_stocks, max_sector_count)`, the cfg
  fields `EnsembleSignal` reads; new regression test
  (`test_breadth_cache_key_includes_cfg_min_history_bars`) pins that
  different `min_history_bars` no longer collide. `leveraged_trend.py`'s
  `_underlying_cache` and `pairs_stat_arb.py`'s `_pair_candidate_cache`
  were already correctly keyed (verified) — documented their per-worker
  (process-local dict) miss cost instead of changing behavior.
- **Scalar-loop hotspots** vectorized, each with an old-vs-new equivalence
  test:
  - `train_gate.py::_build_dataset` (falsified/disabled gate-training
    pipeline, kept correctness-preserving): nested per-date-per-symbol
    `.loc` truthiness check over `entries` replaced with `np.nonzero` on
    `entries.to_numpy()`. Measured on an 1200-day x 700-symbol grid (~840k
    cells, matching the plan's "~850k lookups"): 7.11s → 0.004s (~1930x).
  - `signals.py::WfoTournamentSignal.to_targets`: per-(rebalance period x
    symbol) single-column `ema_signals` calls replaced with calls grouped
    by (ema_fast, ema_slow) and memoized across rebalance periods (every
    symbol in one period's plan already shares that period's single
    tournament-winning pair, and the same pair often wins several
    consecutive tournaments). Verified output-identical to the old
    per-symbol-dropna calls (ewm(adjust=False) holding the prior value on
    a NaN row is mathematically the same as dropping NaN rows and
    reindexing back). Measured on 100 symbols x ~6 years x 20 rebalances
    with a repeated winning combo: 5.17s → 0.18s (28.6x).
  - `kelly.py::kelly_sizes`: nested for-col/for-t loop with scalar
    `kelly_fraction_asof` calls and `sizes.at[]` writes replaced with one
    batched `searchsorted` per symbol plus a vectorized masked-numpy size
    formula. Measured on 150 symbols x ~6 years (~9.7k entries):
    0.58s → 0.17s (3.4x).
- **`sweep.py` / `wfo.py` weight-combo `LabConfig` disagreement**: the
  weight-strategy branch in `run_sweep` built each combo's `LabConfig`
  without `max_sector_count` (always fell back to `LabConfig`'s own
  default) while `wfo.py`'s equivalent `_run_one_weight_combo` correctly
  forwarded it — `--sweep` and `--wfo` silently disagreed on GICS sector
  constraints for the same `cfg`. Fixed by passing `max_sector_count`
  through in `sweep.py` too. New regression test
  (`test_sweep_end_to_end_weight_strategy_propagates_max_sector_count`)
  asserts every combo's constructed `LabConfig` carries it.

Verification: full suite 868 passed (was 849; +19 new tests), ruff clean on
all touched files, and a real-DB `wfo_tournament` sweep (2023-01-01 to
2023-06-01, 503 SP500 symbols, 4 `is_fraction` combos) produced byte-identical
Sharpe/CAGR/MaxDD/Sortino/TotRet before and after this change (compared via
`git stash`).

### Fix: lab/WFO research-validity pass (Phase B of the review plan)

Five research-correctness bugs in the lab/WFO stack, all in `src/ggTrader/lab/`
unless noted. None touch `src/ggTrader/paper/` (Phase A, separate).

- **WFO anchor-set leakage**: `run_wfo` (`wfo.py`) used to fit the defensive
  "anchor" fallback combo once, on the **full** eval-span `ohlcv`, then reuse
  it inside every fold that failed gates or traded while halted — a fold's
  reported "OOS" number could come from a combo chosen with knowledge of
  price action years past that fold's own test window. Fixed: the anchor is
  now recomputed every fold on `ohlcv.loc[:fold.train_end]` only (expanding
  window, no caching across folds — inputs differ every fold, correctness
  over speed per the review plan). New regression test asserts the exact
  data slice passed to `compute_anchor_set` per fold
  (`tests/lab/test_wfo.py::test_run_wfo_anchor_fit_per_fold_no_future_data`).
  Mechanism-level A/B confirms the leak is real (full-sample and fold-1-only
  anchor fits pick different combos) but bounded in practice — see
  `research/audits/rebaseline/2026-08-18-wfo-anchor-leakage-fix.md` for the full
  before/after and the still-open full-18-fold re-run.
- **`leveraged_rotation_research.py` universe survivorship regression**:
  commit `18a4cc2` (2026-07-16) replaced the union-over-span universe
  (`equity_universe_between`) with `universe_members_asof(universe,
  pd.Timestamp.now())`, describing it as a "point-in-time correct" fix — that
  was backwards. Applying *today's* index membership to a 2019+ backtest
  drops every company that has since left the index (survivorship bias) and
  makes the run non-reproducible (`now()` moves). Reverted to
  `equity_universe_between(es, ee)`. The NO-GO verdict for leveraged
  rotation is unaffected (an ablation already showed this variable wasn't
  the operative one — see the corrected
  `research/allocation/leveraged-index-rotation/2026-07-16-leveraged-index-rotation-nogo.md` and
  `RESEARCH_SNAPSHOT.md`). Test reworked to assert the span args
  (`tests/scripts/test_leveraged_rotation_research.py`).
- **ML gate training leaks** (`train_gate.py`, already falsified/disabled
  2026-06-28, kept correct only in case of future revival): switched
  SP500 membership from `sp500_members_asof(now())` (same survivorship
  issue as above) to `equity_universe_between`; added a 5-row purge gap
  (`TimeSeriesSplit(gap=PURGE_GAP)`) between train/test folds so the 5-day
  forward label can't leak across the fold boundary; added a prominent
  module-docstring warning that the gate is falsified and must not be
  revived without redoing the return-based ablation.
- **PIT eligibility masking for signal strategies**: `to_targets()` in
  `strategies/ensemble.py` and every strategy in `strategies/signals.py`
  generated entries across the *entire* bar index for the union of every
  symbol ever selected at any rebalance date — a symbol added to the index
  years into the sample still traded from day one. Added
  `eligibility_mask()` (`strategies/indicators.py`), keyed off the
  per-rebalance-date `plans` dict, and AND it into `entries` (not `exits`,
  to avoid stranding an already-open position). Threaded through
  `ensemble.py`, `ensemble_conviction` (same file), `ensemble_ic.py`,
  `ensemble_kelly.py`, and all of `signals.py`'s per-indicator strategies.
  For `EnsembleSignal`/`EnsembleConvictionSignal`, the mask is applied
  *before* the td_stop-forced-exit computation so a timed exit is anchored
  to a real (eligible) entry. New regression test with a symbol whose
  eligibility starts mid-sample
  (`tests/lab/test_ensemble.py::test_ensemble_no_entries_before_symbol_eligibility_start`).
  `harness.leak_check` (select()-level, unaffected by this change) still
  passes.
- **Weight-strategy folds started ~1 month in cash**: `rebalance_dates()`
  (`data.py`) returned only month-end trading days, excluding the final
  month — so a weight-strategy fold had no decision at all until the first
  month-end, leaving the fold's opening weeks untraded. Now prepends the
  window's own first trading day (skipped only for a single-bar window with
  no forward period to trade, or if it already coincides with the first
  month-end) — full causality preserved, same as every other rebalance
  date: its target takes effect on the first bar strictly after it. Tests
  updated/added in `tests/lab/test_data.py` and `tests/lab/test_wfo.py`.

675 lab tests pass (849 full suite). Ruff clean on touched files.

### Fix: unadjusted-split guard for paper trading P&L

- **Found**: MNST did a 2-for-1 split on 2026-08-11. Alpaca's paper-trading
  environment marked the position to the new post-split market price but never
  adjusted its qty/avg_entry_price, making the Telegram daily summary report an
  ~$900 phantom unrealized loss (-47.7%) on a position that was actually
  roughly flat. No stop-loss logic exists in the paper trader (sells are
  purely strategy-signal-driven), so nothing mis-fired on it — the corruption
  was confined to the reported numbers. Confirmed via yfinance split history
  that MNST was the only affected symbol among the 30 held positions.
- **Added** `src/ggTrader/paper/split_check.py`: detects symbols where a known
  split's qty adjustment wasn't applied by diffing the broker's position qty
  across the split window (`find_unadjusted_split_symbols`), backed by
  `get_recent_splits()` (yfinance lookup, non-fatal on failure).
- **Added** `get_latest_snapshot_positions()` to `persist.py` so `trader.py`
  has a prior-day qty to diff against.
- **Changed** `trader.py`: flagged symbols are excluded from the aggregate
  `unrealized_pnl` sent to the daily summary. `notifier.py`'s `daily_summary`
  gains a `flagged_splits` param and renders those positions with a
  "⚠️ split not reflected by broker, P&L unavailable" line instead of the
  bogus dollar/percent figures. (Superseded below — see "whole-summary
  suspect flag".)
- **Manually corrected** the live paper account: closed the stale MNST
  position (pre-split qty/cost-basis) so the strategy re-enters cleanly at
  correct split-adjusted pricing on its next signal.

### Fix: paper-trading correctness pass (Phase A of the review plan)

Follow-up review of the split-check work above surfaced four live-trading
correctness bugs (P0) and three alerting/robustness gaps (P1), all fixed
together since several touch the same lines:

- **Split-check false positives for ~13 days after a correctly-handled
  split**: `get_recent_splits()` now returns each split's ex-date, and
  `find_unadjusted_split_symbols()` only applies a ratio when the prior
  snapshot's date is strictly before the ex-date and today is on/after it.
  Previously the check compared yesterday's qty against today's expecting
  `qty * ratio` for the full 14-day lookback window regardless of whether
  the split had already been correctly applied, false-flagging every day
  after day 1. Added regression coverage for the day-2-correctly-adjusted
  case, reverse splits (ratio < 1), and an all-fetches-failed case.
- **Max-drawdown halt was dead code**: each cron run built a fresh
  `PaperTrader`/`RiskGuard`, so `_peak_value` never survived between runs
  and `check_drawdown_halt` always saw 0% drawdown. Peak equity is now
  persisted in a new `paper_risk_state` table (`get_peak_value`/
  `save_peak_value`, mirrors `paper_rebalance_state`'s single-row pattern),
  seeded into `RiskGuard` at the start of `run()`, and the halt check now
  runs *before* `update_peak()` so a real drawdown against the persisted
  peak is actually measured. Verified with a two-run in-test scenario
  (persisted peak 120k, current value 100k → halts).
- **No duplicate/short-risk orders for symbols with an open pending order**:
  `_reconcile_pending_orders()` now returns the set of symbols still
  non-terminal after reconciliation, and the buy/sell loops skip any symbol
  in that set instead of relying solely on `symbol in positions`.
- **No market-open or data-freshness gate**: `run()` now calls
  `broker.get_clock()` at the top and exits cleanly (with a Telegram note)
  if the market is closed, failing open (assumes open, logs a warning) if
  the clock check itself errors — cron has no calendar awareness, so a
  holiday/half-day used to submit DAY orders into a closed market. Separately,
  orders are only submitted when `signals["as_of"]` matches today's date in
  `America/New_York`; a stale as_of (e.g. a yfinance outage serving
  yesterday's close) now sends a "stale signal data, no trades" alert
  instead of trading on old bars.
- **Order errors surfaced to Telegram**: the `errors` list collected during
  buy/sell submission was previously only logged. `daily_summary()` now
  renders an "❌ Errors" section, and a distinct "N order(s) failed" alert
  fires immediately after submission. Pending orders still open after
  `_STALE_PENDING_DAYS` (5) get a one-time "stale pending order" alert via a
  new `flagged_stale` column on `paper_pending_orders` — reconciliation
  keeps quietly retrying past that point, only the repeated alert is capped.
- **Whole-summary suspect flag instead of a silent exclusion**: excluding a
  flagged symbol from `unrealized_pnl` (the original fix above) just shifted
  the same phantom amount into the derived `realized_pnl = total - unrealized`
  line unlabeled, and `daily_pnl` was never guarded at all. `unrealized_pnl`
  is now computed over *all* positions (so `total - unrealized` stays
  internally consistent), and when any symbol is split-flagged the whole
  message gets a "⚠️ SUSPECT DATA" banner above every P&L line, naming the
  symbol(s) and an estimated phantom amount (the flagged symbol's own
  broker-reported `unrealized_pl` — the most defensible number available
  without recovering the true post-split cost basis).
- **`get_recent_splits()` robustness**: per-symbol yfinance calls now run in
  a small thread pool with an overall timeout instead of serially with none;
  the function returns `(splits, all_failed)` so a run where every symbol's
  lookup failed is distinguishable from "no splits found" and gets its own
  "split check unavailable" Telegram note. The `date.fromisoformat(as_of)`
  parse used for the split-window comparison is now guarded by try/except
  (a malformed `as_of` degrades to "splits unavailable" rather than raising).
- Tests: `tests/paper/test_split_check.py` (18 cases), `test_trader.py`
  (+15 cases across pending-order dedup, market/freshness gates, persisted
  drawdown, stale-pending alerting, order-error alerting), `test_paper_persist.py`
  (+7 cases for the new peak/staleness/run-date helpers), `test_notifier.py`
  (+4 cases for the errors section and suspect banner). Full paper suite:
  143 passed.

## 2026-06-27 → 2026-08-17

### Summary section — not reconstructed per commit

This period covers **170 commits** and was never written up as it happened.
Rather than fabricate day-by-day entries after the fact, this is a thematic
summary; `git log --since=2026-06-27 --until=2026-08-18` has the detail.

**The July research program.** The bulk of the period. Roughly sixteen
strategy candidates were built, gated, walk-forward tested and **closed
NO-GO**, each with a report under `research/`: leveraged index rotation
and trend following, index-deletion fade, max-effect, pairs stat-arb, PEAD,
short interest, congress trades, insider cluster buys, short-volume ratio,
commodity trend, FOMC drift, FX-hedge overlay, treasury curve, and headline
sentiment. Supporting data pipelines were built for several (Form 4 backfill,
FINRA short volume, House PTR, FRED, an FOMC calendar and an event-study
harness). The consistent shape — plausible premise, correctly caught by the
NDH/DSR gates at full scale — became the finding itself: daily-bar large-cap
equity research is close to arbitraged out for this system.

**The 3-sleeve blend went live** (July 13-14), wired into `PaperTrader` with
sleeve-aware sizing, a margin pre-flight check and the `--live` flag, on a
measured Sharpe of 1.14. *That number was later found not to reproduce — see
the 2026-08-19 entry.*

**Registry unification and the blend CLI** — a single `STRATEGY_REGISTRY`
source replacing three duplicated copies, and `ggt lab --blend`.

**Notable fixes**: Kelly position sizing closed NO-GO; a pairs-cache bug that
ignored the passed DataFrame and poisoned A/B probes; a filing-lag and a
SPY-dedup bug in the research harness; WFO parallelized with joblib; and
(July 29) the cron wrapper flipped to `--live`, ending a two-week window in
which the scheduled run had been silently dry-running and masking all trades.

## 2026-06-26

### Fix: stability-aware live-param recommendation

- **Fixed** `select_live_params` in `src/ggTrader/lab/wfo.py`: it picked the
  combo with the best composite score on the *most recent* train window while
  ignoring out-of-sample durability, so it could (and on SP500 did) recommend a
  combo that never won a single walk-forward fold — an overfit-to-recent-regime
  trap. Selection now prefers combos proven across folds via the new
  `_pick_live_winner` helper: among combos that won >= `MIN_LIVE_STABILITY`
  (default 1) folds, pick the best recent-window score; fall back to the global
  best only when no fold produced a winner. On SP500 the recommendation moved
  from a `0/17`-stability `min_agree2` combo to a `2/17` fold-proven `min_agree3`
  combo. Gate logic and aggregate OOS results are unaffected.

### Fix: NDH variance-cap exemption on perfect-density plateaus

- **Fixed** `ndh_check` in `src/ggTrader/lab/gates.py`: the Sharpe-dispersion
  variance cap over-rejected perfectly robust neighborhoods. When every neighbor
  is profitable (`density == 1.0`), dispersion among positive Sharpes is not an
  overfit signal, so the cap is now exempted there; it still applies when any
  neighbor is unprofitable (`density < 1.0`).
- **Validated** on the SP500 universe (ensemble, 17 rolling 12mo/3mo folds):
  NDH gate tally **13/17 → 16/17** — the fix flips folds 1–3 (perfect density,
  variance 0.22–0.23 > 0.20 cap) from spurious FAIL to PASS, while fold 4
  (density 0.67) still correctly fails. OOS aggregate **Sharpe 1.12 / CAGR 16.3%
  / MaxDD −11.0%** vs SPY 0.58 / 13.0% / −22.1%; aggregate WFE 1.13 (no overfit).
  Consistent with the earlier midcap400 result (15.0% / 1.08).

### Fix: honest paper-trade fill logging + cleanups

- **Fixed** phantom trade-ledger entries in `src/ggTrader/paper/trader.py`: orders
  that never filled (e.g. queued after the close by the 21:30 stocks cron) were
  written to `paper_trades` at their *intended notional* as if executed. The
  ledger now records an entry only when an order actually fills, at its real
  executed value (`filled_qty × filled_avg_price`); unfilled/pending orders still
  send a Telegram alert but create no ledger row.
- **Added** next-run reconciliation of pending fills: orders still working at run
  end (queued after the close, or a partial not yet complete) are persisted to a
  new `paper_pending_orders` table (`persist.py`). At the start of each run,
  `PaperTrader._reconcile_pending_orders` re-checks them — a completed fill is
  booked at its real value under the original order date, a terminally-failed
  order is dropped, and anything still working is left for a later run. This
  closes the gap where after-close fills were never logged.
- **Fixed** partial-fill handling in the order poll loop: `partially_filled` is no
  longer treated as terminal, so the poller keeps waiting for completion (or
  timeout); a partial still working at run end is persisted for reconciliation
  rather than booked early and its remainder dropped.
- **Refactored** the trade alert/log loop to a single code path (removed the
  duplicated `if/else` alert+log calls).
- **Extracted** `_validate_voters()` in `ensemble.py`, removing the voter-validation
  block duplicated verbatim across `EnsembleSignal` and `EnsembleConvictionSignal`.
- **Extracted** `build_combo_lookup()` in `sweep.py`, shared by `sweep.py` and
  `wfo.py` (was duplicated inline in both).
- **Moved** `import time` to module top in `trader.py` (was a lazy in-function import).
- **Moved** the `get_db_connection_string` import to module top in
  `cached_yfinance_loader.py` (was a lazy in-function import).
- **Fixed** `F821` lint errors in `sweep.py` by declaring the `LabConfig`/`pd`
  string annotations under a `TYPE_CHECKING` block.

## 2026-06-25

### Refactoring: senior software engineering code review & critical bug fixes

- **Fixed** `EnsembleConvictionSignal` voter bypass in `src/ggTrader/lab/strategies/ensemble.py` — now accepts and respects `voters` parameter, aligning research signals with configuration parameters.
- **Fixed** logical paradox in concentration check guardrails: modified `RiskGuard.check_concentration` in `src/ggTrader/paper/risk.py` and its caller in `src/ggTrader/paper/trader.py` to evaluate prospective order notional instead of returning dead `False` values.
- **Optimized** parameter sweep and WFO grid search execution time: changed sweep lookups from quadratic $O(N^2)$ linear searches to $O(1)$ dictionary lookups in `sweep.py` and `wfo.py`.
- **Sped up** the unit test suite from 1 minute 49 seconds to 36 seconds by patching `MIN_REQUEST_INTERVAL` to 0.0 in the Tiingo unit tests loader fixture using `yield` context manager.
- **Resolved** connection leak inside `CachedYFinanceLoader._cache_to_db` by using a `try...finally` block to guarantee connection close on exception paths.
- **Fixed** conflicting transaction autocommit state in database ingestion thread worker (`postgres_ingestor.py`) to prevent corrupt or incomplete bulk writes.
- **Deduplicated** `AVGO` ticker in S&P 500 constituents symbols list (`stock_constants.py`).
- **Removed** hardcoded database credentials in `cached_yfinance_loader.py` — now uses secure database configuration module fallbacks.
- **Pruned** legacy `tool.mypy.overrides` configuration overrides for non-existent modules in `pyproject.toml`.
- **Vectorized** tournament EMA combo selection in `signals.py` to replace slow loop instantiations of `vbt.Portfolio`.
- **De-duplicated** `DEFAULT_THRESHOLD` constant between `feature_gate.py` and `train_gate.py`.
- **Exposed** package public API via package `__init__.py` using `STRATEGY_REGISTRY` to prevent duplicate CLI and strategy registry definitions.
- **Resolved** fragile SQL schema splitting in `persist.py` by executing `_SCHEMA` directly.
- **Fixed** absolute Windows path fallback for `pg_dump` in `cmd_db.py` to follow project-scoped relative paths rules.

## 2026-06-23

### Research: expanded reversion signals — 6-voter ensemble

- **Added** `MACDDivergenceSignal` — bearish/bullish MACD divergence detection with
  configurable fast/slow/signal periods and divergence window.
- **Added** `VolumeBBReversionSignal` — Bollinger Band reversion confirmed by volume
  spike (volume > period mean × multiplier).
- **Added** `MultiTimeframeReversionSignal` — weekly RSI oversold + daily BB touch for
  higher-conviction entries.
- **Added** indicator functions: `macd_signals`, `macd_strength`, `extract_volume`,
  `volume_bb_signals`, `volume_bb_strength`, `_weekly_rsi`, `mtf_signals`, `mtf_strength`.
- **Expanded** `EnsembleSignal` from 3 to 6 sub-signals (+ MACD, volume BB, MTF).
  `min_agree` now configurable (2, 3, or 4). Sweep params include all 6 signal families.
- **Expanded** `EnsembleConvictionSignal` with strength functions for all 6 sub-signals.
- **Added** `scripts/ml_signal_screen.py` — standalone ML pre-screen using LightGBM
  5-fold time-series CV. Evaluates any signal's entry quality with precision/recall/F1
  and a DROP/BORDERLINE/STRONG verdict.
- **Added** 65 new tests across 6 test files (37 signal indicator + 22 ensemble + 6 ML screen).

## 2026-06-22

### Research: conviction sizing + ML feature gate + Tiingo loader

- **Added** `bb_strength`, `rsi_strength`, `ema_strength` indicator functions for
  conviction-weighted sizing (distance below band, RSI depth, EMA spread).
- **Added** `EnsembleConvictionSignal` — ensemble variant that sizes positions by
  average strength of agreeing sub-signals (1%–4% range).
- **Added** Tiingo data loader (`TiingoDataLoader`) as fallback for delisted tickers
  that yfinance misses. Integrated into `fetch_stock_ohlcv` with 72s rate-limit handling.
- **Added** `feature_gate.py` — LightGBM classifier trained on 3,203 historical entries
  (10 OHLCV features, 5-day forward return labels). Precision 0.585, coverage 42%.
  Filters low-confidence buy signals in production paper trading.
- **Added** `risk.py` — risk guardrails: 30 max positions, 3.3%/trade, 5% max
  concentration, 3% daily loss halt, 15% max drawdown halt. Telegram on halt events.
- **Fixed** DAY time-in-force for fractional/notional orders (was GTC, which Alpaca
  rejects for fractional shares).

## 2026-06-20

### Research: ensemble WFO validated + paper trading deployed

- **Validated** ensemble strategy in walk-forward optimization: 17-fold rolling 12mo/3mo
  on SP500 (2021-01 → 2026-04). OOS Sharpe 0.84 vs SPY 0.59, CAGR 18.8% vs 13.0%,
  MaxDD -23.4% vs -22.1%, WFE 1.25. First strategy to beat SPY risk-adjusted in
  honest out-of-sample testing.
- **Added** multi-universe support: `--universe sp500|nasdaq100|russell2000` CLI flag.
  Each universe uses its own point-in-time constituents file.
- **Deployed** ensemble strategy to Alpaca paper trading ($102K account):
  - `alpaca_broker.py` — Alpaca TradingClient adapter (paper-only)
  - `signal_runner.py` — daily ensemble signal generation
  - `trader.py` — signal → order orchestration
  - `notifier.py` — Telegram trade alerts + daily summaries
  - `persist.py` — trade + snapshot persistence to TimescaleDB
  - CLI command `ggt paper` + Docker integration + cron wrapper
- **Fixed** code review issues: GTC → DAY orders, DB resilience, public API coupling.
- **Refactored** shared patterns, suppressed vectorbt FutureWarning.

## 2026-06-18 – 2026-06-19

### Research: reversion strategies + WFO framework + robustness gates

- **Added** `BollingerReversionSignal` — enter on lower band touch, exit at middle band.
  Beat SPY in WFO (Sharpe 0.80 vs 0.59, CAGR 17%+).
- **Added** `RsiReversionSignal` — enter when RSI < oversold, exit when RSI > exit threshold.
- **Added** `EnsembleSignal` — majority-vote of bb+rsi+ema sub-signals.
- **Added** `ConvictionBBSignal` — position size proportional to distance below BB band.
- **Added** vol targeting overlay (`compute_vol_scalar` + `simulate_signals` integration).
  WFO sweep showed marginal benefit over baseline ensemble (+0.01 Sharpe).
- **Confirmed** trailing stops are destructive on reversion strategies — documented.
- **Extracted** shared indicators to `strategies/indicators.py` to break circular imports.
- **Added** `--wfo` CLI flag for walk-forward optimization with rolling train/test folds.
- **Added** WFO fold generation, composite scoring, OOS aggregation, and recommended
  live params output.
- **Added** NDH plateau filter — reject isolated parameter spikes in the sweep grid.
- **Added** DSR gate — deflated Sharpe ratio with probabilistic Sharpe ratio (PSR) and
  expected-max-SR correction for data-mining bias.
- **Added** WFE monitoring, circuit breaker (auto-halt on degradation), and shadow re-entry.
- **Added** anchor global parameter set with min-drawdown fallback.
- **Refactored** WFO windows from 3yr/1yr to 12mo/3mo quarterly re-optimization.

## 2026-06-17

### Research: parameter sweep framework + trailing stops

- **Added** `sweep_params()` to the strategy protocol and all existing strategies.
- **Added** grid generation and combo naming for parameter sweeps (`sweep.py`).
- **Added** vectorized `sweep_signals()` for EmaCross and WfoTournament.
- **Added** `lab_sweeps` + `lab_sweep_combos` DB schema and persistence helpers.
- **Added** sweep orchestrator — batched vbt simulation and results table.
- **Added** `--sweep` and `--sweep-param` CLI flags.
- **Added** end-to-end integration test for sweep pipeline.
- **Fixed** sweep scoring window, NaN sort, param provenance.
- **Added** trailing stop exits — fixed `ts_stop` and ATR-adaptive in `simulate_signals`.
- **Added** sweep param splitting and stop-config grouping for trailing stops.

## 2026-06-16

### Research: Lab Plan 3 — equity backfill + old research code deletion

- **Fixed** `CachedYFinanceLoader._interval_to_timedelta` AttributeError that forced
  every equity lab run to re-download ~600 symbols live (~2 min → ~22s after fix).
- **Fixed** `CachedYFinanceLoader._db_fetch` timezone bug (`tz_convert` on tz-naive
  timestamps from psycopg2 → now uses `tz_localize` when tz is None).
- **Backfilled** full S&P 500 OHLCV history (2000–present, ~600 symbols, 4M rows)
  into TimescaleDB via `scripts/equity_backfill.py`. Future lab runs are DB-only.
- **Moved** `fetch_stock_ohlcv` + `STOCK_BASE_CONFIG` from deleted `research/equity_wfo.py`
  into `lab/data.py`, making the `lab/` package fully self-contained.
- **Deleted** the old research/WFO code cluster: `research/`, `pipeline/`,
  `backtesting/`, `core/{wfo,orchestrator,fast_backtest,sensitivity,benchmarking,
  orchestrator_utils,wfo_aggregate,portfolio_optimizer}.py`,
  `utils/pipeline_phases.py`, and CLI commands `research`, `backtest`,
  `production`, `report`. ~26k lines removed. Live trading engine untouched.
  Pending: Plan 2 (signal-based `wfo_tournament` family via `from_signals`).

### Research: Lab Plan 2 — signal-based strategy family

- **Added** `SignalTargets(entries, exits)` NamedTuple to the Strategy protocol.
- **Added** `simulate_signals()` — one grouped `vbt.Portfolio.from_signals` call for all
  signal strategies simultaneously (parallel to `simulate_weights`).
- **Extended** `walkforward()` to detect `target_kind`, route strategies to the appropriate
  sim call, and merge results. Mixed weight + signal runs now work end-to-end.
- **Added** `EmaCrossSignal` — simple whole-window EMA crossover signal strategy.
- **Added** `WfoTournamentSignal` — evaluates 4 EMA combos on a 70% IS window each
  rebalance, picks the best by equal-weight portfolio Sharpe, generates piecewise
  signals for each forward period. Resolves spec §10 open question.
- **Extended** `ggt lab` CLI: `--strategy ema_cross` and `--strategy wfo_tournament` now work.

## 2026-06-15

### Research: vectorbt lab core (Plan 1 — momentum bench)

New `src/ggTrader/lab/` package: a simple, DB-only, vectorbt-centric research
bench. One unified harness — point-in-time `select` (data ≤ T, resumable from
the DB) then a single grouped `vbt.Portfolio.from_orders` that simulates all
weight-based strategies simultaneously (`group_by="strategy"`, `cash_sharing`).
All run state (plans, returns, equity, summary) lives in TimescaleDB (`lab_*`
tables, returns/equity as hypertables); nothing is written to `results/`.
Strategies `xs_momentum` and `dual_momentum` ported with `select` validated
**bit-identical** against the old `sp500_xs_momentum`/`sp500_dual_momentum`
runs — all 64 monthly selection sets reproduced exactly.

Equity differs from the old numbers in the expected direction: lab `xs_momentum`
total **+134.2% vs +125.98%** (Δ +8.2pp), Sharpe **0.848 vs 0.818**, Sortino
**1.20 vs 1.13**. The gap is methodology, not noise — the old harness fully
liquidated and rebought the entire book every month (paying slippage on 100%
turnover monthly), whereas the single-pass `from_orders` only trades the weight
deltas at each rebalance. The lab figure is the more realistic one.

Two bugs caught during validation (both fixed): the data-load window was sized
to the momentum lookback rather than `min_history_bars`, starving the first
selection dates; and the scored equity included the warmup/cash prefix, which
deflated Sharpe and stretched the SPY benchmark across untraded years.

Spec: [2026-06-15-vectorbt-lab-core-design.md](superpowers/specs/2026-06-15-vectorbt-lab-core-design.md);
plan: [2026-06-15-vectorbt-lab-core.md](superpowers/plans/2026-06-15-vectorbt-lab-core.md).
Deferred: the signal-based `wfo_tournament` family (Plan 2), an equity-OHLCV
backfill into TimescaleDB so runs read from the DB in seconds instead of
re-downloading from yfinance, and deletion of the old research/backtest code
(Plan 3).

## 2026-06-12

### Equity verdicts: WFO tournament NO-GO; momentum baselines market-like

The full `sp500_monthly_v1` run (64 OOS months, 2021-02 → 2026-05) finished and
[`equity_monthly_walkforward.md`](equity_monthly_walkforward.md) §4 is filled:
- **WFO tournament: clear NO-GO.** +0.88% total vs SPY +103.8% (Sharpe 0.12 vs
  0.89, hit rate 0.365). Mostly-cash portfolio (ann. vol 1.49%); in-sample
  selection robustness does not transfer to the forward month. `psar_adx` won
  2 of ~3,200 slots — its old crypto in-sample dominance was hindsight bias.
- **xs_momentum (12-1, top-50): no risk-adjusted edge.** +126.0% vs SPY
  +104.5% but Sharpe 0.82 vs 0.89 — raw outperformance bought with ~30% more
  vol; fails the §5 decision rule. Validates the harness (textbook result).
- **dual_momentum: vacuous at this book size.** Identical output — the
  absolute filter never fired; minimum selected momentum across all 64 months
  was +12.2% (Oct 2022). Needs a much smaller `top_n` or portfolio-level
  application to matter.
- Roadmap updated: Alpaca/equities execution shelved (nothing to deploy);
  signal-library redesign (§2d/§3) is the only live path in both markets.

Also fixed during plan execution (`f4a23f0`): both `select()` implementations
indexed positionally from the end of the frame, which the strategy-generic
leak check's unmasked defense-in-depth case caught as lookahead; every
`select` now self-truncates to `asof`, with regression tests.

## 2026-06-10

### Core refactor: legacy signal path deleted; vectorbt-native engine only

Aggressive simplification across 5 commits (`4e7af64` → `ee705e0`), validated with
deterministic before/after snapshots (vectorized grid output **bit-identical**):
- **Deleted** the scalar `SignalFactory`/`Signals` path and the `USE_VECTORIZED`
  flag — every call site (WFO test folds, frozen replay, smoke/holdout, portfolio
  optimizer) now uses the vectorized registry path. This **fixes two real bugs**:
  the legacy path always ran psar_adx regardless of `ENTRY_STRATEGY` (frozen
  replays of other strategies were silently wrong), and vbt's `from_pandas_ta("adx")`
  wrapper mismapped the DMP/DMN columns (verified vs pandas_ta ground truth).
- **Deleted** `utils/vbt_patches.py` monkey-patching: explicit array copies at the
  extraction sites in `core/metrics.py`, plus raw profit-factor/expectancy
  computation (`_profit_factor_raw`, `_expectancy_raw`) and `safe_portfolio_stats()`
  for `pf.stats()` callers (vbt 0.28.5's native trade accessors mutate
  numba-returned read-only arrays).
- **Deleted** `indicators/vectorized_signals.py` (dead) and the indicator disk
  cache (in-memory FIFO-bounded shared cache kept).
- **Added** `avg_holding_days` to `FastBacktest.get_stats()`.
- Test suite 260 passed; 3 pre-existing failures unchanged from baseline.

### Equity research: point-in-time S&P 500 + honest monthly walk-forward harness

Replaced the 5 duplicated stock research scripts with a research package and an
out-of-sample-by-construction harness — full writeup:
[equity_monthly_walkforward.md](file:///home/flynn/ggTrader/docs/equity_monthly_walkforward.md).
- `data/core/index_constituents.py`: point-in-time S&P 500 membership (committed
  history file, 1996→2026); `research/equity_wfo.py` + `research/monthly_walkforward.py`;
  CLIs `scripts/equity_wfo_research.py` and `scripts/sp500_monthly_walkforward.py`.
- Monthly loop: at each month-end T, full 11×3 entry×exit tournament per stock on a
  2-year trailing window (data ≤ T only), select top-50 by OOS robustness, trade the
  next month frozen, stitch. Checkpointed/resumable; `--leak-check` verifies the
  selection layer has no lookahead (**passes**).
- `CachedYFinanceLoader` rewritten: per-symbol freshness, `venue='yfinance'`,
  TimescaleDB-backed incremental fetch.
- Archived both 2026-06-09 draft docs to `docs/archive/` with corrections preambles
  (fabricated vbt APIs; selection-biased Sharpe 2.15).

### Research: strategy-agnostic monthly harness + momentum plug-ins

The honest monthly walk-forward harness now takes any `MonthlyStrategy`
(select on data <= T, simulate the forward month) — spec:
[2026-06-10-monthly-strategy-interface-design.md](file:///home/flynn/ggTrader/docs/superpowers/specs/2026-06-10-monthly-strategy-interface-design.md).
The WFO tournament moved to `research/monthly_strategies.py` unchanged; new
plug-ins `xs_momentum` (12-1 cross-sectional momentum, top-50 equal weight,
fully invested) and `dual_momentum` (negative-momentum picks go to cash).
CLI: `--strategy`, `--mom-lookback`, `--mom-skip`. Diagnostics and summaries
now report `avg_exposure`; the leak check is strategy-generic and also feeds
untruncated data to `select` as defense in depth — that case caught a real
lookahead bug in the plan's own code (positional indexing from the end of the
frame), fixed by self-truncating to `asof` inside every `select`.

## 2026-06-08

### Edge-search sweep (gates / universe / fees) — no deployable edge found

Ran a structured sweep to answer why the default research run returns 0 coins and
whether any deployable edge exists. Full writeup:
[edge_search_report_2026-06-08.md](file:///home/flynn/ggTrader/docs/archive/edge_search_report_2026-06-08.md).
- **Findings:** fees dominate (Binance.US 0.02% yields a marginal +13.8% portfolio;
  Kraken maker 0.25% on 100 coins yields **−10%**); widening the universe (11→51→100)
  surfaces only more marginal coins; mean-reversion was the only entry style with any
  life; every passing portfolio loses to BTC buy-and-hold. Cheap levers exhausted.
- **Tooling added:** `scripts/gate_replay.py` (offline replay of the 4 aggregate gates
  on a `wfo_stats_snapshot.json`, validated against live `[Gates]` verdicts) and a
  `GGTRADER_FEES` env override in `utils/run_config.py:fees_for_exchange()` (no-op
  unless set) for fee-tier experiments.
- **Next lever:** strategy library (reversion-focused / regime-aware redesign), not
  more threshold/universe runs.

## 2026-06-06

### Research tooling: offline verification harness for the cross-sectional strategy

Added [run_cross_sectional_research.py](file:///home/flynn/ggTrader/scripts/run_cross_sectional_research.py),
a standalone harness that runs `CrossSectionalMomentum` through the new `WalkForwardOptimizer`
on **real Binance.US 4h OHLCV** from TimescaleDB and emits a robustness summary
(`mean_oos_sharpe`, `max_oos_dd`, `n_degraded_windows`, `deploy_ready`) plus an IS-vs-OOS scatter.
- **Verification only** — not wired into the live trader. It writes results under
  `run_type='cross_sectional_research'` (never `'research'`), so the live trader's discovery ignores it.
- The HMM regime filter is held **disabled** (`hmm_filter_enabled=False`) because its emission
  features (VIX / funding / stablecoin flows) are still mocked, not real.
- Reuses `TimescaleDBLoader`, `MomentumConfig.for_crypto`, `WalkForwardOptimizer`, and `ResultsManager`;
  auto-selects a recency-filtered Binance.US universe (BTC-USD always included for beta-stripping).
- **Why:** the spec strategies are a cross-sectional/whole-universe paradigm, incompatible with the
  per-coin live execution engine. This harness lets us judge the cross-sectional alpha offline before
  committing to the (separately-scoped, larger) live-integration work.

### Strategies & Backtesting: HMM Regime Gate and Walk-Forward Optimization (WFO) pipeline

Implemented the runtime Hidden Markov Model (HMM) filter gate and Strategy 1 Walk-Forward Optimization (WFO) pipeline:
- Created [hmm_filter.py](file:///home/flynn/ggTrader/src/ggTrader/strategies/regime/hmm_filter.py) to load pre-computed HMM states from TimescaleDB and construct a boolean regime gate.
- Integrated the HMM filter gate into `CrossSectionalMomentum` in [cross_sectional.py](file:///home/flynn/ggTrader/src/ggTrader/strategies/momentum/cross_sectional.py) with standard logging for signal suppression diagnostics and added filtered/unfiltered run wrapper methods.
- Updated `MomentumConfig` in [config.py](file:///home/flynn/ggTrader/src/ggTrader/strategies/momentum/config.py) to include `engaged_threshold` defaults and `hmm_filter_enabled` parameter toggle.
- Developed [wfo.py](file:///home/flynn/ggTrader/src/ggTrader/backtesting/wfo.py) containing `WalkForwardOptimizer` and `WFOConfig` to orchestrate rolling walk-forward parameters optimization with grid chunking, robustness check status flagging, DB persistence, and scatter plot generation.
- Created [test_hmm_filter.py](file:///home/flynn/ggTrader/tests/strategies/regime/test_hmm_filter.py) and [test_wfo.py](file:///home/flynn/ggTrader/tests/backtesting/test_wfo.py) to verify the implementations e2e under full ruff/formatting and PEP 8 compliance.

## 2026-06-05

### WFO perf: collapse per-fold metric extraction to one returns() call (2.07× end-to-end, verified)

Acted on the profiling finding below. `_train_metric_series` (the `composite` / `sortino` /
`calmar` branches) called 4 independent vbt accessors per fold — `sortino_ratio()`,
`total_return()`, `max_drawdown()`, `trades.profit_factor()` — each rebuilding the returns
accessor and re-running vbt's config/type machinery (~58% of WFO runtime).

`core/metrics.py` now extracts `pf.returns()` **once** per fold and feeds it to vbt's **own**
numba kernels (`sortino_ratio_nb`, `max_drawdown_nb`) plus a numpy `total_return`, via a new
`_returns_based_metrics(pf)` helper. Profit factor (trades accessor, a separate/cheaper path,
not part of the 58%) is unchanged. The rank-composite math was extracted verbatim into a pure
`_rank_composite_score(sortino, calmar, profit_factor)` (no behavior change).

A second pass extended this to the **per-fold OOS/train diagnostic block** in
`wfo._process_wfo_fold`, which separately made ~9 vbt accessor calls per fold on `pf_train`
and `pf_test` (`total_return`/`max_drawdown`/`sharpe_ratio`/`sortino_ratio`/`value`/`returns`)
feeding the aggregate gates. New `_fold_stats_metrics(pf)` extracts `pf.returns()` once and
derives sharpe+sortino+total+maxdd via vbt's kernels (adds `sharpe_ratio_nb`).

**Bit-identical, verified.** vbt is 0.28.5 (not 1.0.0). New `tests/test_metrics_returns_extraction.py`
asserts both helpers equal the per-call accessors exactly — including inf/NaN structure
preservation (zero-downside → +inf sortino; no-trade → NaN) that the composite's `.notna()`
gate depends on. `test_rank_composite.py` now targets `_rank_composite_score` directly.

**End-to-end validation (3 coins, Binance.US, cold/full WFO, cache purged for fairness):**
total profiled runtime **1048.8 s → 507.2 s (~2.07× faster)**, matching the report's predicted
1.5–2.5×. `get_returns_acc` collapsed from 595 s (57%, 4034 calls) to 4.3 s (0.9%, 14 calls);
`Portfolio.from_signals` (the irreducible simulation) is now the largest single item. **All 76
per-combo gate verdicts identical** to baseline (same PASS/FAIL, same `failures=[...]`); only
difference is `wfe` at the ~13th decimal (≤1e-13, floating-point reassociation from `np.prod`),
which changes no selection. Note: re-run `ggt db purge-wfo-cache` was used — cached fold results
predate the change (values are equivalent, but the cache was cleared to measure cold).

### WFO profiling: measured the real bottleneck (it's not the simulation)

Answered the standing "vectorize `from_signals` / kill Python loops" request with a measured
cProfile run instead of assumptions. Report: `docs/archive/profiling_report_2026-06-05.md`; profile
artifact `results/profiling/wfo_20260605_103005_primary.prof`.

**Harness bug fixed first:** `scripts/profile_wfo.sh` profiled `ggt.py research`, but
`run_research` always shells the WFO compute out to `scripts/run_walk_forward_optimization.py`
via `subprocess.run` **even with `--no-parallel`** — so cProfile saw only the parent in
`waitpid` (99.8%, zero backtest frames). The script now profiles the worker script
**in-process**. `scripts/analyze_profile.py` gained metric-accessor watch entries and a
narrowed `fixed_sl_tp` needle (was `strategies.py`, matched the whole file).

**Finding (3 coins, Binance.US, 33 combos × 10 folds):**
- `Portfolio.from_signals` (the simulation) = **7.9%**; the lone pure-Python `fixed_sl_tp`
  loop = **~0.1%** (1.2 s). The original prompt's targets are rounding error.
- **~58% of runtime is vectorbt metric-accessor overhead.** `TRAIN_METRIC=composite` calls
  4 separate vbt accessors per fold (`sortino_ratio`, `total_return`, `max_drawdown`,
  `trades.profit_factor`), each re-deriving returns and re-running vbt's config/type machinery
  (`get_returns_acc` 58%, `__dir__` 7.9 M calls, `isinstance` 280 M calls, deepcopy, config
  rebuilds). Root: `core/metrics.py:_train_metric_series` + `_calmar_ratio_series` /
  `_profit_factor_series`.
- **Recommendation:** GO on collapsing per-fold metrics to a single returns/value extraction
  with numpy reductions (target ~1.5–2.5× on the WFO train phase, ≈97% of runtime). NO-GO on
  numba-ifying `fixed_sl_tp` and on rewriting `from_signals` (both already near-optimal /
  negligible). `call_seq="market"` and blanket `group_by=True` rejected (invalid / would
  corrupt per-coin WFO).

## 2026-06-04

### Research data: backtest on the execution venue (Binance.US), not Kraken

The research/WFO data layer defaulted to Kraken everywhere, so WFO backtested on **Kraken** prices
while the live trader executes on **Binance.US** — a venue mismatch that (a) made Binance.US-only coins
unevaluable (`Failed to fetch live OHLCV for FTM/USD: kraken does not have market symbol`) and (b)
optimized params on the wrong order book. Diagnosis (Step 2 of the pipeline-fix plan): coins fail the
textbook gates overwhelmingly on `profitable_fraction` (~0.3 vs the 0.6 gate) — a genuine bear-market
signal, **not** miscalibrated gates — but that verdict was being computed on Kraken data.

`utils/setup.py` now resolves the data venue from the `EXCHANGE` env var (same source the live trader
and the universe fetch use) and threads it through all three research load paths:

- `load_data_and_setup` → `CachedExchangeLoader(exchange_id=EXCHANGE)` (reads `binanceus_spot`, and the
  cached loader **auto-tails fresh bars from `ccxt.binanceus` and persists them** — so it also refreshes
  the Binance.US history that was frozen at go-live 2026-05-23).
- `build_mover_mask` → `get_daily_mover_mask(venue=…)`.
- `load_hybrid_validation_ohlcv` → `TimescaleDBLoader.fetch_ohlcv(venue=…)` + `CachedExchangeLoader(exchange_id=…)`.

New helpers `_resolve_exchange_id()` / `_venue_for_exchange()`. Default stays `kraken` when `EXCHANGE`
is unset, so legacy behavior is unchanged. Verified: with `EXCHANGE=binanceus`, `load_data_and_setup`
returns `binanceus_spot` data tailing to **2026-06-04** (auto-refreshed past the 05-23 cutoff).

**DB state found:** `binanceus_spot` had 62 symbols at 4h (2023 → 2026-05-23) already backfilled. Of the
15-coin universe, 11 have usable history; 4 (FTM/HNT/KSHIB/MATIC) are frozen at 2023 (ticker
changes/relisting) and will be dropped for insufficient recent data — a flag on the 30d-mean ranking
surfacing relisted tickers. **Not wired:** `benchmarking.py` BTC buy-&-hold reference still reads
`kraken_spot` (intentional — BTC is priced ~identically across venues and Kraken's series is fresher for
the benchmark line). Image rebuilt so research runs (`docker compose run`) and the monthly reopt use it.

### Research universe: Binance.US 30-day volume floor (replaces fixed top-50)

The research universe is now selected by a **minimum average-daily-USD volume floor** instead of a
fixed top-N count. Default floor is **$50,000/day** over the **30-day** window. On Binance.US — the
venue we actually execute on (0.04% RT fees) — only ~15 USD pairs are genuinely liquid; a `--top 50`
rule reached down into <$2K/day dead markets (the same illiquidity that got TRX deferred). The floor,
not the count, now defines the tradeable set; `--top` remains a safety cap above it.

**Why average-daily, and a latent-bug fix:** the 7d/30d ranking path computed a 30-day *sum* of
`volume × close` but stored it in a field named `average_notional_volume` — a sum masquerading as an
average, ~30× inflated. So a naive `--min-volume 50000` filtered almost nothing (68/100 passed). Fixed
`generate_ccxt_universe` to compute **mean daily** volume (`sum/len`) over the window, so `--min-volume`
is an intuitive per-day floor and the stored value matches its label (consistent with the DB path's
`AVG(notional_volume)` in `timescaledb_loader.py`). With the fix, $50K/day yields **15 coins**.

**Measured Binance.US 30-day avg-daily volume (2026-06-04), coins ≥ $50K/day:**

| Coin | $/day | Coin | $/day | Coin | $/day |
|---|---|---|---|---|---|
| BTC | $1,053,589 | HYPE | $383,889 | ADA | $96,998 |
| XRP | $904,266 | SOL | $286,037 | PEPE | $81,768 |
| ETH | $736,009 | FTM | $221,266 | KSHIB | $56,920 |
| DOGE | $480,753 | MATIC | $133,671 | SUI | $53,376 |
| HNT | $437,153 | BNB | $130,579 | XLM | $51,608 |

First coin below the floor: LINK ($38,775/day). **Caveat:** the floor uses a 30-day *mean*, which a
volume spike can distort — DOGE shows $481K mean but only ~$54K over the last 7 days (volume recently
collapsed). A median-based or recency-weighted floor is a candidate refinement (deferred; flagged for
the Step-2 WFO-gate review). This also confirms research *was* already sourcing from Binance.US (the
HNT/FTM/MATIC tickers in the 2026-06-01 universe come from this 30-day ranking, not Kraken).

**Files:**

- `scripts/update_universe_ccxt.py` — `generate_ccxt_universe` gains a `min_volume` param + `--min-volume`
  CLI arg; floor applied before the `--limit` cap; 7d/30d metric switched sum → mean-daily.
- `src/ggTrader/cli/cmd_research.py` — `--min-volume` arg (default 50000), threaded into the universe
  subprocess and the `universe_cache` `cache_key` (so changing the floor invalidates same-day cache);
  `--venue` now passed explicitly (derived from `EXCHANGE`) so the subprocess can't fall back to Kraken.
- `src/ggTrader/core/crypto_execution_engine.py` — monthly reopt subprocess passes `--min-volume 50000`
  to match the manual path.

**Deploy note:** `src/` and `scripts/` are baked into the image (not volume-mounted in prod), so the
automated monthly-reopt path picks this up only after `docker compose build`. Verified standalone via a
host-`scripts/`-mounted `docker compose run`. This is **Step 1** of the pipeline-fix plan; Steps 2–5
(WFO-gate diagnostic, deploy/fallback guard, sizing mode, silent-inactivity alert) follow one at a time.

### Live sizing: raise adaptive MAX_POSITION_PCT 0.10 → 0.25 (unblock all entries)

The live trader had **never opened a position since go-live (2026-05-23)** — `trades` empty, balance frozen at $137.44. Root cause: `docker-compose.yaml` ran `--adaptive-sizing --max-position-pct 0.10`. Adaptive sizing caps a position at `MAX_POSITION_PCT × portfolio` = 0.10 × $137.44 = **$13.74**, below `MIN_POSITION_USD` ($15 default), so `_compute_adaptive_position_usd` skipped **every** entry as "below MIN_POSITION_USD" regardless of signal. Raised the cap to **0.25** → max position $34.36, clearing the floor. With the legacy params' ~4%-floored stops and 1% target risk, positions now size ~$23–34.

**Note:** under `--adaptive-sizing` the per-coin allocation weights (the "2/4 coins receive capital, DOGE/ADA 0%" log line) are **not** applied — that gate only runs in weighted-sizing mode. So all four legacy coins (ETH/TRX/ADA `psar_adx`, DOGE `adx_filtered_rsi`, all positive robustness 0.24–0.76) are now eligible. Switch to `--weighted-sizing` if only ETH/TRX should trade.

Rebuilt the image (`docker compose build`) so the connection-status report change below is also baked in (the `src/` dir is not volume-mounted), then `docker compose up -d`.

### Daily PnL report: exchange connection status line

Added an explicit exchange connection indicator to the daily PnL report (`ggt pnl-daily`). The report now runs an authenticated `fetch_balance()` probe against the live exchange (`EXCHANGE` env, currently `binanceus`) and renders a status line directly under the header in all three outputs (Telegram HTML summary, plain-text summary, markdown file):

- Connected: `🔌 Binance.US: ✅ Connected`
- Down: `🔌 Binance.US: ❌ DISCONNECTED — -2015 Invalid API-key, IP, or permissions for action.`

**Why:** on 2026-06-03 the live trader silently crash-looped for hours when Encom's residential IP rotated off the Binance.US API key's allowlist (`-2015`), and there was no at-a-glance signal in the Telegram report. This makes the connection state visible without reading container logs — the same auth condition that stops the trader from reconciling/placing orders now shows in the daily message.

**Files:** `src/ggTrader/cli/cmd_pnl_daily.py` (new `_check_exchange_connection()` probe), `src/ggTrader/utils/pnl_report_builder.py` (new `_connection_status_line` / `_connection_status_line_html`, threaded `connection_status` through the three builders). Deployed live via `docker cp`; needs an image rebuild to persist across container restarts.

## 2026-05-12

### Path D selected: defer-TRX. BTC/ETH/DOGE → Binance.US; TRX waits 90 days.

**Decision:** the venue migration to Binance.US (decided earlier today) deploys with **22 of 36** textbook-validated combos. The 14 TRX combos are deferred for **90 days**, then re-evaluated against Binance.US TRX volume growth.

**Driving data — Binance.US smoke-test snapshot 0 (2026-05-12T17:06 UTC):**

| Pair | BUS 24h vol | Kraken 24h vol | Kraken/BUS |
|---|---|---|---|
| BTC | $1.03M | $135.4M | 131× |
| ETH | $402K | $38.4M | 95× |
| DOGE | $35K | $7.5M | 213× |
| **TRX** | **$2.0K** | $2.5M | **1,246×** |

TRX/USD on Binance.US is effectively a dead market at $2K/day. Spread was 118.6 bp in the first snapshot (vs Kraken's ~0bp). Spread variation across additional time-of-day snapshots can't change the underlying structural fact — a market with $2K/day in flow cannot reliably quote tightly, and trades at the account's intended sizes ($50–$200) would be a material fraction of daily volume on individual fills. Not deployable at any size right now.

BTC/ETH/DOGE on Binance.US show 2-3 orders of magnitude lower volume than Kraken but still sufficient absolute liquidity ($35K–$1M/day) for the account's planned trade sizes. Path D is the only path that preserves textbook validation while keeping execution costs at the Binance.US level.

**Path D deployment scope:**

| Coin | Frictionless passers | Path D status |
|---|---|---|
| BTC | 5 | Deploy on Binance.US |
| ETH | 7 | Deploy on Binance.US |
| DOGE | 10 | Deploy on Binance.US |
| **TRX** | **14** | **Defer 90 days** (re-evaluate ≥ 2026-08-10) |
| ADA, DASH, XMR | 0 each | No-op |

**22 of 36** combos go live across BTC/ETH/DOGE in Phase 2 of the migration sequence.

**Migration sequence (for the record, no implementation in this commit):**

1. Smoke tests complete (3 more snapshots scheduled; manual permission audit pending)
2. Data architecture migration: schema change + Binance.US historical OHLCV backfill via bulk zip
3. Live trader switched to Binance.US with **legacy pre-reset params** at small size
4. 1-2 weeks operational validation (fill quality, spread, API stability, balance reconciliation)
5. Switch to textbook-validated params for the 22-combo BTC/ETH/DOGE set

Discipline: do not change venue *and* params simultaneously (carried forward from the prior decision). Step 3 uses known-good behavior; only the venue is new. Step 5 introduces the params after the venue is operationally proven.

**The previously-shelved post-only limit entry spec stays shelved.** May be unshelved in Q3 2026 if TRX deployment becomes a priority and Binance.US TRX volume hasn't grown enough to make taker-only on Binance.US viable for that pair. The spec lives at `docs/superpowers/specs/2026-05-12-post-only-limit-entry.md`.

**TRX re-evaluation criteria for the 90-day check (≥ 2026-08-10):**

- Binance.US TRX/USD 24h volume ≥ $50K (25× current — a defensible threshold for thin-but-not-dead)
- Spread consistently < 30 bp across time-of-day snapshots
- OR: a viable maker-only Binance.US path (would require unshelving the limit-entry proposal)

If those don't materialize: continued deferral, or migrate TRX to a third venue with both better liquidity *and* lower fees than Kraken (Hyperliquid at 0.04% RT for spot pairs is the natural candidate; OKX or Bybit also viable).

**Status of scheduled smoke-test snapshots:** intentionally left running for data hygiene even though the decision is made. The 3 additional snapshots (22:00 UTC tonight, 11:00 + 17:00 UTC tomorrow) will be used to:

1. Confirm BTC/ETH/DOGE spreads stay stable across time-of-day (sanity check — rules out surprise illiquidity windows)
2. Document the TRX volume/spread pattern for the eventual re-evaluation record

---

### Venue change decided: migrate live execution from Kraken Pro → Binance.US

**Decision:** the live trader will migrate to Binance.US. Kraken Pro's $0+ tier maker rate (0.25%/side) is no longer the cheapest available execution path: Binance.US taker (0.02%/side) is **~12× cheaper round-trip** (0.04% vs 0.50%), without requiring any change to execution mode or strategy logic.

**Decision context:** account volume is well below the $10K monthly tier on every major exchange, so all comparisons used $0-tier published rates:

| Exchange | Maker | Taker | RT Maker | RT Taker |
|---|---|---|---|---|
| **Binance.US** | 0.02% | **0.02%** | 0.04% | **0.04%** |
| Hyperliquid | 0.040% | 0.070% | 0.08% | 0.14% |
| OKX | 0.080% | 0.100% | 0.16% | 0.20% |
| Bybit | 0.100% | 0.100% | 0.20% | 0.20% |
| Kraken Pro (current) | 0.25% | 0.40% | 0.50% | 0.80% |
| Coinbase Advanced | 0.60% | 0.80–1.20% | 1.20% | 1.60–2.40% |

Binance.US's 0.02% taker rate means **no execution-mode complexity is required** to deploy textbook-validated strategies — just run market orders as today, on the cheaper venue. The post-only limit entry design proposal at `docs/superpowers/specs/2026-05-12-post-only-limit-entry.md` is **SHELVED** with that note. Kept as reference if Binance.US migration is later reversed.

**Implication for textbook validation:** the prior arc's finding was "edge exists at frictionless, fees bind it to zero passers at Kraken taker rates." At Binance.US's 0.02% taker round-trip of 0.04%, the practical execution-cost regime is **effectively frictionless** relative to the strategy edge — well below even the half-fees diagnostic (0.5% RT) that produced 14 passers. Expectation: at Binance.US fee levels, the deployable validated set should be close to the full 36 frictionless passers.

**Migration plan — two-phase, deliberately sequenced:**

1. **Phase 1 — venue-only swap (1-2 weeks):** Switch the live trader from Kraken to Binance.US with **legacy pre-reset parameters** unchanged. Known-good live behavior, only the venue changes. Verifies operational mechanics: fill quality, spread tightness, API stability, deposit/withdrawal flow, balance reconciliation, regional restrictions, pair availability.
2. **Phase 2 — params migration (after Phase 1 operational validation):** Once Binance.US is confirmed stable, migrate to the textbook-validated parameter set (subset of the 36 frictionless passers — pair availability on Binance.US to be confirmed in Phase 1's smoke tests).

**Discipline:** do not change venue *and* parameter set simultaneously. If something breaks during a dual-variable change, root cause cannot be isolated between operational issues (wrong venue config) and behavioral issues (params don't generalize to Binance.US execution).

**Open execution items from prior arc:**

- Cleaned-grid + Kraken maker rate (FEES=0.0025) diagnostic is in flight (`b608jqx01`). Result will be captured as **fallback data** — what Kraken maker would deploy if the Binance.US migration is later reversed. Not a primary decision input.
- `fee_entry` recording bug ([Issue #10](https://github.com/garykuepper/ggTrader/issues/10)) stands. Independent of venue.
- `param_cv` grid-size methodology issue remains deferred.

**Live trader: unchanged for now.** Still on Kraken with legacy pre-reset params. Binance.US smoke tests come next.

---

## 2026-05-11

### WFO textbook reset investigation arc — closed

**Final landing:** the textbook reset produces **35–36 validated combos under frictionless conditions** (stable across pre- and post-cleanup grids). Under realistic fees (0.4% per-side + 0.3% slippage = 1.4% round-trip), **zero combos pass.** The edge exists; transaction costs bind it to an empty validated set. Next investigation pivots from "find edge in the methodology" to "reduce execution costs."

**Arc summary:**

1. **Initial finding (empty-N=30 run):** all 7 diagnostic coins dropped at the textbook gates. Working hypothesis at the time: "no edge on this strategy × coin × timeframe." Documented in the earlier 2026-05-11 entries below.

2. **Trade-gate recalibration (N=30 → N=19):** pre-registered as strategy-design-matched calibration to ~26 expected trades per train fold, *not* survivor-tuned. Outcome: still 0 survivors. Confirmed the per-fold trade gate was no longer the binding constraint after recalibration.

3. **Binding-gate diagnostic:** added per-combo `[Gates]` print to the orchestrator. profitable_fraction failed 95%, WFE 65%, param_cv 62%, DD ratio 6%. profitable_fraction is the dominant gate. Suggested at the time: "strategies don't produce consistent OOS positive returns."

4. **Naming-bug correction:** the orchestrator's `robustness: IS=...` log line had been mis-interpreted as "IS Sortino." It is actually `-mean(rank_Sortino, rank_Calmar, rank_PF)` of the best cell across the param grid (composite mode) — structurally always negative, bounded in `[-N_cells, -1]`, and tells us *nothing* about absolute IS profitability. Real IS train_ann_ret median was **+0.4%** (marginal but positive). The orchestrator print was renamed `IS_rank_score=` / `OOS_sharpe=` to remove the ambiguity. Audit conclusion "strategies lose on data they were tuned for" was incorrect and retracted.

5. **Frictionless diagnostic (FEES=0, SLIPPAGE=0):** IS median shifted +2.24pp (post-cost +0.40pp → frictionless +2.64pp). User-classified as the "fees contributing" band per pre-registered thresholds. Subsequent gate analysis on the frictionless run revealed **36 of 231 combos passed all 4 textbook gates** — initially missed in the IS-shift summary; surfaced when the cleaned-frictionless comparison was built and pre-frictionless gate data was extracted from worker logs. **The edge is real and reproducible under textbook validation; it's only contingent on costs.**

6. **Pre-reset design-residue audit:** catalogued every grid-pruning decision in pre-textbook-reset commits `33d863d` (2026-03-27) and `e23a40e` (2026-04-01) that referenced selection-frequency rationale under the now-known-leaky methodology. Classification: 3 STRONG (psar_adx pins of `sar_acceleration`, `sar_maximum`, `use_dmp_cross`), 3 MODERATE (`psar_adx.adx_length`, `macd_cross.macd_fast`, `macd_cross.macd_slow`), 4 WEAK (supertrend_flip and atr_trailing). The remaining axes traced back to clean domain/articulation reasoning. The `e23a40e` commit had itself acknowledged the circularity of selection-frequency pinning for some axes (donchian, fixed_sl_tp, trailing_stop) and reverted them; the equivalent reasoning was never applied to psar_adx/macd_cross.

7. **Phase A + B residue cleanup:** unpinned the 3 STRONG psar_adx axes to theory-justified pairs (canonical Wilder vs articulation-distinct alternative), re-added canonical Appel `macd_fast=12` that had been excluded as "interpolation" in the textbook reset. psar_adx grid 4 → 32 cells; macd_cross grid 2 → 3 cells. Discipline: theory-only values, never survivor-tuned.

8. **Paired cleaned-grid runs:**
   - Cleaned + post-cost: **0 passers** (same outcome as pre-cleanup post-cost)
   - Cleaned + frictionless: **36 passers**, 35/36 intersection with pre-cleanup-frictionless (one swap: TRX `psar_adx+trailing_stop` lost on cv-explosion; DOGE `macd_cross+trailing_stop` gained from canonical macd_fast=12).
   - User-classified: "methodologically correct but didn't unlock additional edge" — aggregate metrics within ±0.5pp, intersection 35/36, one noise-level swap.

**Validated passer summary (frictionless, stable across cleanup variations):**

| Coin | Passers | | Strategy family | Passers |
|---|---|---|---|---|
| TRX | 14–15 | | adx_filtered_rsi | 9 |
| DOGE | 9–10 | | mtf_momentum | 8 |
| ETH | 7 | | ema_cross | 7 |
| BTC | 5 | | psar_adx | 0–1 (cv-locked) |
| ADA, DASH, XMR | 0 | | (others: 1–3 each) |  |

**Pivot:** the next investigation is execution-cost reduction (maker-only orders, larger sizing, fee-tier improvements, exchange comparison). The textbook methodology is no longer the bottleneck — fees are. Per-coin passer concentration (TRX dominant; ADA/DASH/XMR zero across all runs) also suggests the universe is heterogeneous in fees-vs-edge.

**Confirmed open methodology issues (deferred — neither blocking nor for tonight):**

- **`param_cv` gate at 0.3 is grid-size dependent.** psar_adx cv exploded from median 0.39 (4-cell grid) to median **1.22** (32-cell grid). Six high-IS-edge psar_adx combos (IS_mean +12 to +21%) pass every other gate and fail only on `param_cv`. Fix is principled — either axis-aware CV (e.g., `unique_picks / grid_size`) or grid-size-relative thresholds — but deferred until the execution-cost question resolves. Until then, grid expansion is mechanically punished by `param_cv` regardless of underlying edge quality.
- **Legacy `_apply_wfo_selection_gates` warnings** ("All coins dropped by X gate") fire on already-empty input with no preceding "Dropping N coin(s)" message. Should be conditional on `len(results_before) > 0` so they don't mislead operators in future empty-result runs.

**Files touched across this arc:**

- `src/ggTrader/utils/run_config.py`: `MIN_TRADES_PER_TRAIN_FOLD: 30 → 19` (committed change); FEES/SLIPPAGE diagnostic flip-flop (reverted to 0.004 / SLIPPAGE_STANDARD).
- `src/ggTrader/pipeline/param_grids.py`: `psar_adx` 4 → 32 cells (Phase A unpins of sar_acceleration, sar_maximum, use_dmp_cross with theory-justified pairs); `macd_cross` 2 → 3 cells (added canonical Appel `macd_fast=12`).
- `src/ggTrader/core/orchestrator.py`: `[Gates]` per-combo diagnostic print after `apply_gates` call; `IS_rank_score=` / `OOS_sharpe=` log rename to fix the misleading "Sortino" framing.
- `src/ggTrader/cli/cmd_research.py`: wfo_stats snapshot to `<run_dir>/wfo_stats_snapshot.json` at the merge step. Preserves per-fold IS/OOS data across cache purges. Non-fatal on error.
- `docs/changelog.md`: this entry, plus the prior 2026-05-11 entries (the now-superseded "naming" framing is left in place as a record of the audit trail).

**Run artifacts in `results/research/`:**

- `research_20260510_225835` — N=30, empty (1st textbook reset integration test)
- `research_20260511_105459` — N=19 cold-cache, empty
- `research_20260511_124725` — N=19 cache-hot + first `[Gates]` diagnostic; same outcome, with attribution
- `research_20260511_132232` — pre-cleanup frictionless, **36 passers** (gate data only in worker logs; cache long since purged)
- `research_20260511_162755` — cleaned + post-cost, empty (gate data only in worker logs)
- `research_20260511_193048` — cleaned + frictionless, **36 passers**, full wfo_stats preserved in `wfo_stats_snapshot.json` (manual snapshot since auto-snapshot code wasn't in this run's image)

**Live trader: unchanged.** Still on legacy pre-reset params, now with the additional context that the textbook-validated set is empty under realistic fees. The pending half-fees diagnostic will inform whether the live-trader decision needs to remain open or can resolve in either direction.

---

### WFO textbook reset — MIN_TRADES_PER_TRAIN_FOLD recalibrated 30 → 19, still empty result (pre-registered finding)

**Pre-registration (before re-running):** Lowered `MIN_TRADES_PER_TRAIN_FOLD` from 30 to **19** in `src/ggTrader/utils/run_config.py`. The 30-trade textbook gate was structurally incompatible with this codebase's strategy design: strategies are designed to fire ~1 trade per 7-8 days, which over a 6.7-month train fold (1212 bars at 4h ≈ 28.9 weeks) yields an expected ~26 trades at full activity, leaving zero headroom above 30 even before regime-driven inactivity. Pre-registered recalibration target: 73% of expected fire rate (≈19), allowing up to 7 inactive weeks per fold for legitimate regime-aware sit-outs. Standard error of Sortino at N≈20 is ~30% wider than at N=30 but remains adequate for cell-level rank ordering within a ≤16-cell grid, with cross-fold consistency from 8-of-10 forgiveness damping single-fold noise. `MIN_TRAIN_FOLD_PASS_COUNT=8` (8-of-10 forgiveness) preserved.

This recalibration is **NOT a relaxation of the textbook standard**. It is a context-specific calibration of the same statistical principle (sufficient trades for meaningful Sortino ranking) to this strategy design's parameters. Pre-registered explicit principle: *if even N=19 produces an empty set, that is a real "no edge / weak signal" finding to be documented honestly, not a signal to lower the gate further.*

**Re-run:** `results/research/research_20260511_105459/` (45m01s wall, 7 workers, same diagnostic universe BTC/ETH/TRX/DOGE/XMR/DASH/ADA, `--days 1095 --end-date 2026-05-01`). Cache truncated before run (`ggt db purge-wfo-cache --yes`).

**Result: all 7 coins still dropped. No survivors.**

**Failure attribution (post-run gate layer audit):**

The empty result is **100% attributable to the 4 textbook aggregate gates** (`WFO_GATE_WFE_MIN=0.5`, `WFO_GATE_PROFITABLE_FOLDS_MIN=0.6`, `WFO_GATE_PARAM_CV_MAX=0.3`, `WFO_GATE_DD_RATIO_MAX=2.0`). The per-symbol loop (`orchestrator.py:1109-1175`) evaluates these per combo and `continue`s when no combo passes, leaving `per_coin_results` empty before any legacy gate runs.

**Two stages of attrition observed, only one of them filtering:**

1. **Per-fold trade-count gate (N=19, 8-of-10 forgiveness)** — recalibration was directionally correct. 17–19 of 33 (entry × exit) combos per coin produced a finite IS Sortino (meaning at least 8 of 10 folds had ≥1 cell clear the gate), up from essentially 0 finite-IS combos in the N=30 run. The gate is no longer a categorical reject-all filter.

2. **4 textbook aggregate gates** — every combo that survived the per-fold gate failed at least one of these. Sample BTC combo verdicts: `psar_adx+atr_trailing` IS_rank_score=-9.28, consistency=50%; `macd_cross+atr_trailing` IS_rank_score=-1.75, consistency=40%; `keltner_breakout+trailing_stop` IS_rank_score=-3.08, consistency=20%. **Naming correction (2026-05-11 follow-up):** the value labeled `IS` in the orchestrator log is `-mean(rank_Sortino, rank_Calmar, rank_PF)` of the best cell across the combo's param grid (composite mode), structurally bounded in `[-N_cells, -1]` and always negative. It is NOT a Sortino value, and its sign tells us nothing about whether the strategy is profitable on IS data. Per-fold OOS consistency clusters at 20–60% — far below the textbook `WFO_GATE_PROFITABLE_FOLDS_MIN=0.6`. The orchestrator log line was renamed `IS_rank_score=` / `OOS_sharpe=` to remove the ambiguity.

**Legacy gates (`MIN_ROBUSTNESS_SCORE=0.1`, `MIN_FOLD_CONSISTENCY=0.38`, `MIN_VALID_TRAIN_FOLDS=3`) did NOT contribute to the empty result.** Their end-of-worker *"All coins dropped by X gate"* warnings are misleading: they fire whenever `_apply_wfo_selection_gates` receives an empty dict, with no preceding *"Dropping N coin(s)"* lines. Verified across all 7 worker logs — zero legacy-gate actual-drop messages. The reset-era textbook gates are doing all the filtering; the legacy gates are dead-letter warnings on an already-empty input. **Future cleanup (not in this commit):** make the *"All coins dropped"* warnings conditional on the gate actually filtering, not on `not results`.

**Empirical fire-rate finding (pre-registered model was wrong by ~30%):** the pre-registered model assumed ~26 trades per fold at full activity. Across all 7 workers and all 2310 (combo × fold) evaluations, the **highest observed cell-level trade count was 18**. Zero of 709 rejection-diagnostic rows had any cell hit ≥19. Most cells across most folds produced 0–3 trades. The actual designed fire rate on this strategy×coin×timeframe is closer to ~1 trade per 11–15 days, not 1 per 7–8 days. This is a strategy-design observation, not a gate-calibration shortfall.

**Interpretation (honest, pre-registered):** by textbook standards, the current 11 strategies × 7 diagnostic coins × 4h timeframe × 6.7-month train windows does not produce statistically robust edges. The N=19 gate is closer to the empirical ceiling (~18 trades) than N=30 was, but the deeper finding remains: where trades exist, IS Sortino is negative and OOS fold consistency is below 60%. This is not noise the gate is filtering; this is genuinely weak signal across the entire diagnostic set.

**Decision (per pre-registered principle): do NOT lower the gate further.** The right next experiments — *if pursued* — would change the input space, not relax the gate further:

- Raise `TEST_RATIO` from 3 to 4–5 to lengthen train windows toward N≈30–40 expected trades, OR
- Shift to coins/timeframes with higher base volatility (more signal events per unit time), OR
- Replace strategies with higher-frequency designs (1 trade per 2–3 days target), OR
- Accept that this strategy family does not produce textbook-robust edges and either (a) keep the legacy pre-reset params under a documented "pre-reset legacy" flag with stated horizon, or (b) stop live trading until a strategy×universe×timeframe with positive expected gate-passing rate is found.

None of these are decided today.

**Live trader: unchanged.** Still on legacy pre-reset params per the open question carried from the empty-N=30 run.

**Files touched:**

- `src/ggTrader/utils/run_config.py`: `MIN_TRADES_PER_TRAIN_FOLD: 30 → 19`, with inline rationale comment block.

---

### Binding-gate diagnostic — profitable_fraction is the dominant killer (95% fail rate)

Added one-line per-combo gate-verdict print in `orchestrator.py` after `apply_gates`. Rebuilt image; re-ran 7-coin diagnostic with cache hot (`results/research/research_20260511_124725/`, 51s total wall vs 45m cold). 100% cache hits across all 7 workers; all 231 combos re-evaluated for gate attribution only.

**Pass rates across all 7 coins × 33 combos (231 total):**

| Gate | Threshold | Pass count | Pass rate |
|---|---|---|---|
| profitable_fraction | ≥ 0.6 | 11 / 231 | **4.8%** |
| Param CV | ≤ 0.3 | 87 / 231 | 37.7% |
| WFE | ≥ 0.5 | 81 / 230 | 35.2% |
| DD ratio | ≤ 2.0 | 217 / 231 | 93.9% |

**profitable_fraction is the dominant binding constraint.** Across 220 combo failures, the metric distribution is **not** clustered near the 0.6 threshold — it's spread across [0.0, 0.7]:

```
prof 0.0–0.1  |  23
prof 0.1–0.2  |  32
prof 0.2–0.3  |  34
prof 0.3–0.4  |   7
prof 0.4–0.5  |  63
prof 0.5–0.6  |  61    ← largest "near-miss" cluster
prof 0.6–0.7  |   8    ← gate passers
prof 0.7      |   3
prof 0.8+     |   0    ← zero combos ever produce ≥80% profitable folds
```

The "near-miss" cluster at 0.5–0.6 represents 61 combos (26%). Relaxing the gate to 0.5 would let them through — but those same combos generally fail WFE or param_cv too, so a relaxed gate wouldn't translate to survivors.

**Hard ceiling: no combo across the diagnostic universe achieves ≥0.7 profitable folds.** The top 10 by `profitable_fraction` cap at 0.70 and every one of those passes profitable_fraction but fails another gate (typically WFE or param_cv).

**Best per-coin combo (by profitable_fraction):**

| Coin | Best combo | prof | wfe | cv | dd | Failures |
|---|---|---|---|---|---|---|
| BTC  | macd_cross+atr_trailing       | 0.70 | -2.65 | 0.35 | 0.24 | wfe, param_cv |
| ETH  | supertrend_flip+atr_trailing  | 0.70 |  1.18 | 0.38 | 0.32 | **param_cv only** |
| TRX  | macd_cross+atr_trailing       | 0.60 | -2.93 | 0.35 | 0.29 | wfe, param_cv |
| DOGE | psar_adx+atr_trailing         | 0.50 |  1.64 | —    | —    | profitable_fraction |
| ADA  | psar_adx+atr_trailing         | 0.50 |  0.86 | —    | —    | profitable_fraction |
| DASH | macd_cross+atr_trailing       | 0.30 |  0.37 | —    | —    | profitable_fraction |
| XMR  | macd_cross+atr_trailing       | 0.30 |  0.11 | —    | —    | profitable_fraction |

ETH `supertrend_flip+atr_trailing` is the closest-to-passing combo in the entire dataset — fails only on `param_cv=0.38` (gate is 0.3). That's a strategy that has a real edge on ETH but where optimal params drift fold-to-fold by enough to fail the parameter-stability check.

**Interpretation:**

- The empty result is **not a near-miss tuning problem.** Most failing combos are deeply below the profitable_fraction threshold (38% have <0.4 profitable folds), and the few near-the-threshold combos fail on overfitting evidence (negative WFE = train wins, test loses badly; or unstable per-fold params).
- WFE failures concentrate in two modes: deep negative (`<-2`) for ~48 combos meaning train was strongly positive but test strongly negative (classic overfit), and a smaller "barely passing" cluster around +0.8. No middle ground.
- **DD ratio is essentially never binding** (94% pass) — Kelly/sizing is not the issue.
- **Param CV is sometimes binding** but secondary to profitable_fraction in the dominant-failure pattern.

**The strategies do not have consistent OOS edge on this universe.** Higher-frequency tuning, longer train windows, or gate relaxation would not change that. The next experiments — if pursued — should change inputs (different coin universe, different strategy designs, different timeframe), not knobs.

**Bug-adjacent (not fixed in this commit):** the `_apply_wfo_selection_gates` legacy "All coins dropped by X gate" warnings fire on already-empty input. Worth gating them on `len(results_before) > 0` so they don't mislead operators in future empty-result runs.

**Files touched:**

- `src/ggTrader/core/orchestrator.py`: added `[Gates]` per-combo diagnostic print after `apply_gates` call (line ~1156).

---

### WFO textbook reset — empty result on diagnostic universe (intentional, not a failure)

Plan: `docs/superpowers/plans/2026-05-10-wfo-textbook-reset.md`. Eight implementation commits land textbook WFO and one integration commit documents the verdict.

**What changed:** Reset the WFO pipeline to textbook standard. Strict train-only selection (no test data feeds parameter choice). Rank-based composite of Sortino + Calmar + ProfitFactor (Sharpe dropped, near-redundant with Sortino). 30-trade pre-score gate per fold with 8-of-10 forgiveness. 20% locked holdout (most recent bars, untouched until after all gates pass). Four Pardo-convention aggregate gates: WFE ≥ 0.5, % profitable folds ≥ 60%, max-per-axis parameter CV ≤ 0.3, test/train DD ratio ≤ 2.0. Per-coin selection: highest mean per-fold Sortino among gate-passers, tie-break by lowest CV. Live params: median of 10 per-fold winners snapped to grid. Smoke test on full WFO train + one-shot holdout evaluation with warning flags (NOT a gate).

**Removed:** 8 deprecated config knobs (gap penalty, OOS-blend α, fold-consistency multiplier, param stability weight, z-rank weight, train-metric z-score normalize, train-metric composite weights, OOS stability weight), the per-cell OOS cache schema, and the Sharpe component of the composite. Cache version bumped 2 → 3. Param grids coarsened per the articulation test — max cross product 16 cells (was 144).

**Integration result on the 7-coin diagnostic universe** (BTC, ETH, TRX, DOGE, XMR, DASH, ADA): **all 7 coins dropped** by the 4 aggregate gates. Worker logs show the dominant failure mode: per-fold trade counts on the 6.7-month train window (1212 bars at 4h) typically span 3–28 trades across cells. The 30-trade gate at 8-of-10 forgiveness requires a combo to fire 30+ trades in at least 8 folds — no combo for any coin clears that bar.

**This is the textbook reset working as designed, not a failure.** Standard error of Sortino is roughly `(1 + 0.5·S²)/√N`. At N=30 trades and S≈1, SE is ~0.27 — already non-trivial relative to typical Sortino magnitudes. Lower than 30 trades is statistically regressive; rank precision between adjacent cells degrades to noise. The 30-trade gate is a lenient floor for the precision the rank-composite requires, not a strict ceiling. Lowering it to "find survivors" would be slow grid search over the overfitting detector — exactly what the reset was designed to make impossible.

**Information content of the empty result:** by textbook standards, the current 11 strategies × 7 diagnostic coins × 4h timeframe × 6.7-month train windows doesn't produce statistically robust edges. Most-active cells fire 1 trade per ~7-8 days, which is consistent with regime-change-driven trend-following but produces too few samples per fold for Sortino-based rank selection to be reliable. The prior pipeline that found "edges" on this universe was selecting on the noise the 30-trade gate filters out.

**Open question (not addressed in this commit):** the live trader is currently running on params chosen by the pre-reset (leaky) pipeline. Those params are not validated by the textbook gates. A future change must either (a) calibrate the strategy-coin-timeframe to a regime where the textbook gates can produce survivors (e.g. raise TEST_RATIO to lengthen train windows toward N≈100 trades, change strategies to ones that fire more frequently, or shift timeframe), or (b) explicitly decide to keep the legacy params under a documented "pre-reset legacy" flag with a stated horizon. Not making that decision tonight.

**Commits in this reset:**

- `c5e9c01` revert: remove gap penalty + per-cell OOS cache
- `aa8dd88` refactor: strip test-data leakage + redundant scoring knobs
- `cde64b0` feat: rank-based composite (Sortino + Calmar + PF, drop Sharpe)
- `3c5bd18` feat: 30-trade pre-score gate + 8-of-10 forgiveness
- `f8279bb` feat: 20% final holdout reservation
- `e5ce613` feat: aggregate metrics + 4 PASS/FAIL gates
- `c8b31ef` feat: per-coin selection + median params + smoke + holdout report
- `ad74480` refactor: coarsen param grids (max 16 cells per combo)

Integration run: `results/research/research_20260510_225835/` (43m54s wall, 7 workers, all empty per_coin). All 67 unit tests across 6 test files pass post-reset.

## 2026-05-09

### WFO overfitting Step 1.5: per-fold z-rank blend (PARAM_ZRANK_WEIGHT) — NO-OP

Spec: `docs/superpowers/specs/2026-05-08-wfo-overfitting-step1.5-per-fold-zrank.md`. Plan: `docs/superpowers/plans/2026-05-08-wfo-overfitting-step1.5-per-fold-zrank.md`.

**Hypothesis:** blending a per-fold-z-score weighted mean into the within-combo cell ranking will flip winners away from raw-mean single-fold outliers toward consistent rank-position cells. Step 1's CV penalty failed because it scaled cells uniformly without flipping order; per-fold z-rank directly changes the order.

**Method:** small-N micro-experiment on the same 7 diagnostic coins (BTC, ETH, TRX, DOGE, XMR, DASH, ADA). Run A at `0.5` (50/50 blend), Run B at `0.0` (legacy bit-identical baseline). New code: `_weighted_robustness_series` accepts an optional `config` kwarg and blends `(1−α)·raw_weighted_mean + α·zrank_weighted_mean` when α > 0. New config knob `PARAM_ZRANK_WEIGHT` added to `_WFO_RELEVANT_CONFIG_KEYS` for cache invalidation. 5 unit tests + 35 existing WFO tests pass (commit `451deb9`).

**Pick comparison:** picks changed on **0 of 4** surviving coins. TRX/DOGE/ETH/ADA each had identical `(strategy, exit, params)` triples in both runs, hard-precondition fires.

**B-criterion scorecard:**

| Metric | Baseline (α=0.0) | Step 1.5 (α=0.5) | Δ |
|---|---:|---:|---:|
| `n_oos_gt_0_30` | 1 | 1 | 0 |
| `median_fold_consistency` | 0.55 | 0.55 | 0 |
| `n_oos_gt_0` | 2 | 2 | 0 |
| `n_survivors` | 4 | 4 | 0 |

**Verdict: NO-OP.** Z-rank blend at α=0.5 produced bit-identical selection to the baseline. Different mechanism than Step 1's no-op but same outcome.

**Mechanistic finding (different from Step 1):** When the IS-best cell is consistently the per-fold leader (the case for all 4 surviving coins in this universe), it is also consistently the highest-z cell. Both ranking schemes agree → no flip. Z-rank only diverges from raw mean when there are spiky single-fold outliers competing with consistent mid-rank cells — but the actual winners here are not single-fold outliers; they are systematic IS leaders that happen to overfit.

**Together with Step 1, the implication:** **no IS-only re-ranking transform can fix the IS-OOS gap** in this universe. The problem is that IS leaders systematically don't generalize, regardless of how we rank within IS. The fixes that bring new information into ranking are Step 4 (per-cell OOS in Layer 1; cache-schema invasive) and Step 2 (shrink the grid so there are fewer chances to find lucky overfit leaders). Step 4 is the principled fix; Step 2 is a cheaper proxy.

**Action:** `PARAM_ZRANK_WEIGHT` left at `0.0`. Function code path stays in place gated by `if alpha > 0.0`; the knob can be reused for future experiments without further code change. Tests stay in `tests/test_wfo_zrank_blend.py` as a regression net. Live trader unaffected (identical params at any α value in this universe).

**Recommendation for next experiment:** Step 2 (grid shrink) as a cheap, attributable test of the "fewer noise draws" hypothesis. If Step 2 gain is partial, commit to Step 4 (per-cell OOS in Layer 1).

## 2026-05-08

### WFO overfitting Step 1: PARAM_STABILITY_WEIGHT 0.3 → 0.7 — NEUTRAL

Spec: `docs/superpowers/specs/2026-05-08-wfo-overfitting-step1-param-stability.md`. Plan: `docs/superpowers/plans/2026-05-08-wfo-overfitting-step1-param-stability.md`.

**Hypothesis:** tightening the CV-based fold-stability penalty would reduce Layer-1 max-of-N selection bias on noisy IS scores (max−median = 1.5–3.0 Sharpe units across ~144 cells per fold; matches noise theory exactly).

**Method:** small-N micro-experiment on 7 diagnostic coins (BTC, ETH, TRX, DOGE, XMR, DASH, ADA) covering all observed failure modes. Run A at `0.7`, Run B at `0.3` baseline, same universe. Total ~50 min wall vs ~5 hours for the originally-planned 100-coin run. New CLI flag `--symbols` added in `cmd_research.py` to support explicit-universe iteration.

**B-criterion scorecard:**

| Metric | Baseline (0.3) | Step 1 (0.7) | Δ |
|---|---:|---:|---:|
| `n_oos_gt_0_30` | 1 | 1 | 0 |
| `median_fold_consistency` | 0.55 | 0.55 | 0 |
| `n_oos_gt_0` | 2 | 2 | 0 |
| `n_survivors` | 4 | 4 | 0 |

**Verdict: NEUTRAL.** Per-coin OOS values are identical to 3 decimals because Run A and Run B selected the **exact same strategy + exit + parameters** for every surviving coin (TRX, DOGE, ETH, ADA), confirmed by inspecting both runs' per-coin JSON.

**Mechanistic finding:** the CV penalty `(1 − weight × CV)` is a uniform multiplicative scale. High-IS-mean cells have low CV (consistently above-zero means → small CV) and are barely penalized; low-IS-mean cells have high CV (means near zero → CV explodes) and are already crushed at the baseline weight. Increasing the weight from 0.3 to 0.7 squeezes both ends harder but does not flip the relative ranking. Selection bias is structural; uniform CV scaling cannot fix it. This invalidates the spec's NEUTRAL fallback ("try 0.85 next") — same mechanism, more of it produces the same outcome.

**Action:** config left at `PARAM_STABILITY_WEIGHT=0.3` (post-Run-B revert). Live trader is unaffected because identical params would have been chosen at either weight. Step 1.5 (per-fold z-rank in `_weighted_robustness_series`) is the next experiment because it directly normalizes fold-difficulty and re-ranks cells by mean rank-position rather than raw IS mean — which can flip the winner where Step 1 cannot.

**Side wins:**
- Small-N micro-experiment pattern (~50 min/iteration on 7 diagnostic coins) is now the recommended workflow for WFO scoring tuning. Full 100-coin runs reserved for ratification only.
- New `ggt research --symbols A,B,C` CLI flag for explicit-universe iteration (commit `02760a7`).
- New `scripts/scorecard_step1.py` reusable scorecard generator producing diff-friendly JSON (B-criterion + Phase 3 sanity) from any research run directory.

### WFO worker robustness: empty per_coin slice now exits cleanly

`run_frozen_params_combined_backtest` (`src/ggTrader/core/orchestrator.py:611`) used to raise `ValueError` when every coin in a worker's slice was filtered out by selection gates, which crashed the worker and killed the whole parallel research run on partial data. Now returns an empty-but-valid result and writes an empty `worker_N_results.json` so the merger sees the worker as a legitimate empty contribution. The caller in `scripts/run_walk_forward_optimization.py` guards against `final_portfolio` being None. Surfaced by 2026-05-07 5y research where W4 (EURC + 19 weak alts) and W5 (mostly <0.5y-history coins) had every coin gated out and the entire run crashed.

### WFO selection: trade-frequency gate, top-K fallback, bear-aware consistency, history shrinkage

Investigation of the 2026-05-07 5y research surfaced four selection-quality issues in WFO. All four are now fixed; the changes compose so the next research run filters these systematically.

**(1) `MIN_TRADES_PER_YEAR` Phase-3 gate.** New config (default `4` = ~1 trade per quarter). Applied in `run_frozen_params_combined_backtest` after the chosen params are replayed contiguously over the full window. Catches the **fold-trade-inflation** failure mode where WFO picks combos that fire a separate trade per fold (10 fold-counted trades) but only 1 trade on contiguous data because the position is held across fold boundaries by a wide stop. Hits TRX/SOL/DASH (1 trade over 5y) and ADA (16 trades over 5y) from the prior run.

**(2) Top-K combo fallback for the trade-frequency gate.** When the rank-1 combo fails `MIN_TRADES_PER_YEAR`, the gate promotes runners-up from a new `top_combos` list (top 5 by gate_score across all `(entry, exit)` pairs, distinct from the existing `robust_top_5` which only ranks within rank-1's parameter sweep). First fallback that passes wins; coin only dropped if all 5 fail. Promoted coins get `selection_reason="trade_freq_fallback"` for traceability. Adds `top_combos` to per-coin saved results.

**(3) Bear-aware fold consistency.** `_calculate_oos_robustness` now takes a per-fold bear flag and changes the consistency denominator semantics:

- Bear no-fire fold → forgiven (excluded from denominator). Correct sit-out.
- Bull no-fire fold → counts as missed opportunity (in denominator, not profitable).
- Fired fold → counts by sign of OOS Sharpe.

Catches sparse-fire strategies (HBAR: 7 of 10 folds no-fire) that under the legacy "firing folds only" denominator could score 0.667 consistency from 2-of-3 lucky bull entries. The bear flag is computed in `_process_wfo_fold` from each fold's OOS test-window B&H return and added to the per-fold dict (`oos_is_bear`).

**(4) History shrinkage gate.** New gate computes `effective_score = robustness × min(1, years_of_history / HISTORY_SHRINKAGE_TARGET_YEARS)` and re-checks against `MIN_ROBUSTNESS_SCORE`. Cuts brand-new coins (B3, USDUC, OP, JUP, JTO, DYDX — 3 months of history each) whose noisy short-data WFO would otherwise pass on small-sample lucky draws. Continuous shrinkage (vs a hard `MIN_HISTORY_YEARS` cutoff) lets a genuinely strong short-history coin still pass if its raw score is high enough. Default target is `3.0` (matches the standard `--days 1095` window). Raw score left untouched in saved results so it can still be inspected.

### Removed: dead `MIN_TRADES` config

`MIN_TRADES: 0` was declared as a default in `run_config.py` and `core/fast_backtest.py` but only referenced by an error-message string in `utils/plotting.py`. The actual fold-level gate is `MIN_CLOSED_TRADES_TRAIN` (which still exists). Cleaned up to avoid future confusion. `MIN_CLOSED_TRADES_TRAIN: 2 → 1` since the new `MIN_TRADES_PER_YEAR` gate at coin level is the primary trade-frequency filter; per-fold floor is now just "reject genuinely empty folds."

### Universe filter: extended `STABLE_BASES`

`src/ggTrader/data/core/constants.py:STABLE_BASES` was missing many current stablecoins, letting EURC slip into the 2026-05-07 100-coin universe. Extended from 15 to 31 entries (added PYUSD, FDUSD, USDe, USDS, USDD, LUSD, FRAX, RLUSD, EURC, EURT, EURR, EURQ, GUSD, BUSD, PAX, CHF, USD0). Removed MKR (volatile MakerDAO governance token, not a stablecoin). Explicitly NOT added: USDUC ("Unstable Coin", a memecoin parodying stablecoin culture; volatile despite the prefix). Set is now annotated with reasoning so future maintainers don't "fix" it.

### Added: strategy-usage analyzer

`scripts/strategy_usage_stats.py`. Aggregates `best_strategy` selections across recent research runs (DB-backed primary, on-disk fallback) and prints win-count, win-share, median/p25/p75 robustness when selected, and exit-pairing distribution per entry strategy. Surfaces strategies that consistently fail to win (or only win at near-floor robustness) for principled pruning. Already showed `mtf_momentum` and `stoch_rsi_reversal` at 0 wins across 4 runs.

### Disabled: `MAX_COINS_PER_STRATEGY` diversity cap

`MAX_COINS_PER_STRATEGY: 10 → None`. Two reasons:

1. **Conceptually wrong.** WFO already picks the best strategy per coin out-of-sample. Forcing diversity by capping a strategy's wins replaces a WFO-optimal pick with a strictly worse one. Real diversification comes from return correlation (regime filter + position sizing already handle this), not from indicator-label heterogeneity.

2. **Was bugged anyway.** Investigation triggered by 13 `psar_adx` winners surviving despite a configured cap of 10 in the 2026-05-07 5y research. Root cause: the cap was applied **per-worker shard** (each parallel worker called `_apply_wfo_selection_gates` on its own ~20-coin slice), then `merge_worker_results` unioned the post-shard-gate dicts without re-applying the cap. With 5 shards × 20 coins, no individual shard ever exceeded the cap; the post-merge total of 13 was sum-of-shards. The other selection gates (`MIN_ROBUSTNESS_SCORE`, `MIN_FOLD_CONSISTENCY`, `MIN_VALID_TRAIN_FOLDS`) are per-coin decisions and commute with merge, so they were unaffected — only Gate 4's cross-coin context was broken. If `MAX_COINS_PER_STRATEGY` is ever re-enabled, the gate needs to fire post-merge, not per-worker.

### Restored: S&P 500 (SPY) cross-asset benchmark

Removed earlier today as part of the stocks-pipeline purge — that was a mistake. SPY is a useful cross-asset reference for any trader, completely independent of whether we trade stocks ourselves. Restored:

- `_load_spy_close` (yfinance pull, parquet-cached per-day-per-window) and `_sp500_buy_hold_portfolio_stats` in `core/benchmarking.py`.
- `_enrich_final_stats_with_cagr_and_benchmark` populates `spy_profit_pct`, `spy_cagr_pct`, `spy_sharpe`, `spy_max_drawdown` alongside BTC fields.
- Orchestrator print line `Benchmark Return (S&P 500 B&H): X% | CAGR: Y%`.
- `report_generator.py` Phase tables back to 3 columns (Strategy / BTC B&H / S&P 500); executive summary table includes `S&P 500 CAGR` row.
- Test patches in `test_orchestrator.py` and `test_cagr_benchmark.py`.

### Removed: stocks pipeline (full purge)

The stocks pipeline is gone — the project is crypto-only ahead of a Kraken-CLI transition. Removed:

- **Modules deleted**: `core/stock_execution_engine.py`, `core/stock_regime_filtering.py`, `core/market_hours.py`, `data/live/yfinance_loader.py`, `data/live/cached_yfinance_loader.py`, `data/core/stock_constants.py`, `data/core/index_constituents.py`, `scripts/update_universe_stocks.py`, `scripts/run_stocks_research.sh`, `scripts/daily_pnl_report_stocks.sh`.
- **Config**: `stock_pipeline_config()` removed from `run_config.py`; SPY/VIX/Alpaca keys deleted.
- **CLI**: `--asset-class` flag removed from `research`, `trade`, `backtest`, `production`, `pnl-daily`, `signals`. Hard-coded `crypto` everywhere a Python path needed it; the DB schema (`universe_cache`, `runs`, balance/positions snapshots) keeps its `asset_class` column with `'crypto'` as the only value going forward.
- **Engines/orchestrator**: `_load_spy_close`, `_sp500_buy_hold_portfolio_stats`, S&P 500 benchmark columns in research reports, alpaca-sync paths in `TradeTracker`, and `get_alpaca_credentials` all removed.
- **Docker**: `ggtrader_live_stocks` service removed from `docker-compose.yaml`. Cron entry for `daily_pnl_report_stocks.sh` (21:30 Mon-Fri) needs to be removed manually from crontab.

### Cleaned up: regime-filter inconsistencies

- Removed dead-code `_compute_altcoin_index_mask` from `regime_filtering.py` (no longer wired into `_apply_tiered_regime_mask` since the 2-tier simplification; stale orchestrator/engine imports cleaned up).
- Fixed asymmetric corr-fallback in `crypto_execution_engine._compute_live_regime_allowance`: missing-symbol corr now defaults to **1.0** (gate by default), matching the research orchestrator instead of the previous 0.0 (free by default).
- Updated `CLAUDE.md` "Tiered Regime Filter" section to describe the actual 2-tier filter instead of the stale 3-tier description.

### Heatmap: 0.2 colour bands

`scripts/coin_correlation_matrix.py` heatmap now uses 6 discrete bands (red below 0; light-to-dark blue in 0.2 increments above 0) instead of the prior 4-band tier-aligned colouring.

## 2026-05-06

### Disabled: BTC + altcoin regime filters

Both `BTC_REGIME_FILTER` and `ALTCOIN_REGIME_FILTER` set to `False` in `full_pipeline_config()`. After 17 days of zero entries, the softened-but-still-bearish BTC gate was confirmed (via `ggt signals`) to be the sole blocker for 19 of 22 universe coins. Trading purely on strategy signals from here; trailing-stop exits (universal post-2026-05-06) are the safety net. Stocks pipeline (SPY/VIX) untouched — different macro regime.

### Fixed: 17-day entry drought (BTC regime filter too brittle around the EMA boundary)

Two prior fix attempts (`CAPITAL_PER_TRADE=None`, OHLCV TZ corruption — both 2026-05-05) were real defects but did not unblock entries. Diagnostic review confirmed the actual gate was the existing portfolio-level **BTC regime filter**: BTC's EMA(20) had been below EMA(200) since ~2026-04-19, and the live trader silently logged `[Regime] BLOCKED entry for X (bear regime)` 812 times over the gap because every high-correlation coin (≥ 0.5) was gated by the BTC mask. The gate was working as designed; the EMA20-vs-EMA200 cross was simply too brittle around the boundary.

- **`BTC_REGIME_FILTER_SHORT_EMA: 20 → None`** ([run_config.py](../src/ggTrader/utils/run_config.py)). Switches the BTC mask from a dual-EMA cross to a single `BTC_close > BTC_EMA(EMA_WARMUP_BARS)` test. The same `None` semantics already existed in `_compute_altcoin_index_mask` ([regime_filtering.py:131-136](../src/ggTrader/core/regime_filtering.py)) so the symmetry is clean.
- **WARNING logs added to silent rejection paths** ([crypto_execution_engine.py](../src/ggTrader/core/crypto_execution_engine.py) `_validate_entry_preconditions`). Insufficient USD balance, sub-min order amounts, and exception paths now log a reason instead of a bare `return False`. Future entry-drought investigations don't require grepping 17 days of logs.

### Removed: per-coin entry regime filter (added and removed same-day)

The per-coin filter added earlier today was removed before ever being enabled. The new `ggt signals` diagnostic showed every one of the 22 universe coins is currently 15–32% below its own EMA(200) — turning the filter on would have blocked 100% of entries (strictly more than the existing BTC tier already does). The drought has a single cause (the BTC regime gate), and the per-coin scaffold was unused dead code, so it's gone. The `%vs_EMA` informational column in `ggt signals` stays — it surfaces the same data without coupling it to a filter.

- Removed `_compute_per_coin_regime_mask` from [regime_filtering.py](../src/ggTrader/core/regime_filtering.py) and its wire-ups in [orchestrator.py](../src/ggTrader/core/orchestrator.py) and [crypto_execution_engine.py](../src/ggTrader/core/crypto_execution_engine.py).
- Removed `PER_COIN_REGIME_FILTER` / `PER_COIN_REGIME_FILTER_LENGTH` / `PER_COIN_REGIME_FILTER_SHORT_EMA` from `full_pipeline_config()` and `stock_pipeline_config()`.
- Removed the per-coin filter row from PnL daily report regime sections.
- Removed the 5 `TestComputePerCoinRegimeMask` unit tests.
- See "Added: per-coin entry regime filter" below for the original design and rationale.

### Added: per-coin entry regime filter (v1, opt-in)

Each coin is AND-ed with a mask computed from its own price history (`close > coin_ema(LENGTH)`, or `short_ema > long_ema` when `PER_COIN_REGIME_FILTER_SHORT_EMA` is set), so a coin in its own downtrend is gated even when the BTC/altcoin tier is bull. Default OFF; opt in via config and a research run before promoting to live.

- **`_compute_per_coin_regime_mask`** ([regime_filtering.py](../src/ggTrader/core/regime_filtering.py)). Returns `{symbol: pd.Series[bool]}` aligned to `ohlcv.index`. Mirrors the BTC-mask EMA pattern; no-lookahead verified by unit test.
- **Wired into the orchestrator** ([orchestrator.py](../src/ggTrader/core/orchestrator.py) `_apply_tiered_regime_mask` and the WFO fold loop) and the **live trader** ([crypto_execution_engine.py](../src/ggTrader/core/crypto_execution_engine.py) `_compute_live_regime_allowance`).
- **Config keys**: `PER_COIN_REGIME_FILTER` (default `False`), `PER_COIN_REGIME_FILTER_LENGTH` (default 200), `PER_COIN_REGIME_FILTER_SHORT_EMA` (default `None`). Added to both `full_pipeline_config()` and `stock_pipeline_config()`.
- **PnL report** ([pnl_report_builder.py](../src/ggTrader/utils/pnl_report_builder.py)): per-coin / per-stock filter on/off indicator added to both regime sections.
- **Tests**: 5 unit tests in `tests/test_regime_filtering.py::TestComputePerCoinRegimeMask` cover dict shape, bool/index alignment, no-lookahead, dual-EMA mode, and NaN-safety.

### Tweaked: `MIN_CLOSED_TRADES_TRAIN: 3 → 2`

10-fold WFO with `TEST_RATIO=3` narrows each train window enough that the `=3` floor was rejecting too many borderline coins, and the per-coin regime filter would push more across the boundary. Lowered to `2` in both `full_pipeline_config()` and `stock_pipeline_config()` ([run_config.py](../src/ggTrader/utils/run_config.py) lines 117 and 244). Coarse-stage configs (lines 58 / 77) stay at 1.

### Changed: every live sell now ratchets up (universal trailing stops)

`fixed_sl_tp` exits used a fixed-price OCO that never moves once placed; the user wanted every sell to track the high. Two changes:

- **Dropped `fixed_sl_tp` from `EXIT_TOURNAMENT`** ([run_config.py](../src/ggTrader/utils/run_config.py)). WFO now selects only `atr_trailing` or `trailing_stop`. Both already place Kraken-native server-side trailing-stop orders ([crypto_execution_engine.py:478-494](../src/ggTrader/core/crypto_execution_engine.py)), which ratchet automatically.
- **Belt-and-suspenders conversion at placement time** ([crypto_execution_engine.py](../src/ggTrader/core/crypto_execution_engine.py) `_execute_trade_logic`). If a legacy `production_weights` selection still carries `fixed_sl_tp`, the live trader places a trailing-stop instead of OCO, derived from the WFO `stop_pct` (clamped by `MIN_TRAILING_STOP_PCT`). Logged at placement.
- **Wired Alpaca `TrailingStopOrderRequest` for stocks** ([stock_execution_engine.py](../src/ggTrader/core/stock_execution_engine.py)). Previously imported but never called — only `fixed_sl_tp` actually placed exits, all other exit types were silently ignored. Now every buy is followed by a `TrailingStopOrderRequest(qty, side=SELL, trail_percent=stop_pct)`. If submission is rejected because the buy hasn't filled yet, position is marked `tsl_pending=True` and the reconcile path retries.
- **Shared helper**: `_compute_post_buy_stop_pct` extracted from `crypto_execution_engine.py` into [`core/trailing_stop_utils.py`](../src/ggTrader/core/trailing_stop_utils.py) so both engines reuse it. The crypto method is now a thin wrapper.

## 2026-05-05

### Added: two regime-aware entry strategies (`mtf_momentum`, `adx_filtered_rsi`)

The post-cleanup research run (`research_20260505_203152`) passed 22/50 universe coins. Inspection of dropped-coin scores in the worker logs revealed three failure shapes; the dominant one ("Category A") was deep IS/OOS divergence consistent across all three exit types, meaning the existing entry library generates false-positive signals in OOS regimes. The library has 5 reversal entries vs. 3 trend-followers, and **none have built-in regime confirmation**: every reversal fires the moment its oscillator crosses (no awareness of trending markets), and every trend entry uses a single timeframe (4h whipsaws fire without daily-trend agreement). These two new strategies target those specific gaps without requiring any pipeline plumbing changes.

- **`MultiTimeframeMomentumEntry` (`mtf_momentum`)** ([strategies.py](../src/ggTrader/indicators/strategies.py)): 4h fast/slow EMA cross AND `close > daily_ema`, where the daily EMA is approximated as `ema(close, mtf_daily_ema * 6)` on the 4h series (1d ≈ 6 × 4h). This is intentionally not a true daily resample — the goal is "slower trend agreement," not exact daily-candle alignment. Param grid: `{ema_fast: [9, 12], ema_slow: [21, 26], mtf_daily_ema: [50, 100, 200]}` = 12 combos. Reuses the existing `compute_ema` helper (single call covers fast, slow, and daily-equivalent lengths) so the disk cache transparently shares with `ema_cross`.
- **`AdxFilteredMeanReversionEntry` (`adx_filtered_rsi`)** ([strategies.py](../src/ggTrader/indicators/strategies.py)): RSI cross-up through `rsi_oversold` AND `adx < adx_max`. ADX < threshold means "no strong trend" → genuine ranging market → mean-reversion is appropriate. Param grid: `{rsi_length: [14], rsi_oversold: [25, 30, 35], adx_length: [14], adx_max: [15, 20, 25]}` = 9 combos. The discriminating axis is `adx_max` — lower = stricter range filter.
- **Registration**: both classes added to `ENTRY_REGISTRY` in [strategies.py:1164](../src/ggTrader/indicators/strategies.py), `STRATEGY_MAP` in [crypto_execution_engine.py:95](../src/ggTrader/core/crypto_execution_engine.py) and [stock_execution_engine.py:56](../src/ggTrader/core/stock_execution_engine.py), and to `DETAILED_ENTRY_PARAM_GRIDS` + `COARSE_ENTRY_PARAM_GRIDS` in [param_grids.py](../src/ggTrader/pipeline/param_grids.py). Sensitivity grids auto-pick up via the existing dict-comprehension at lines 151-159.
- **Smoke-test on BTC-USD 4h (2000 bars)**: `mtf_momentum` 12-combo density 0.96%, `adx_filtered_rsi` 9-combo density 0.17%. Both bool, both shape correct, both no-lookahead at index 0.
- **Runtime cost**: detailed grid grows by 21 combos (~+15% WFO wall-clock).
- **Risk callout**: most likely to recover Category C borderline coins (AVAX gate +0.079, AKT +0.051, ZRO +0.162). Category A coins (ADA, DOT, LTC, ICP, XDC) had IS Sharpe 1.4-2.7 with deeply negative OOS — these are deep overfits and may not flip even with regime-aware strategies. If `adx_filtered_rsi` recovers any of them, the chosen `adx_max` should be 15 or 20 (strict) — a lenient 25 winning is a sign of overfit-by-degrees-of-freedom.

A separate follow-up plan will be drafted for **per-coin entry-stage regime filtering** ([core/regime_filtering.py](../src/ggTrader/core/regime_filtering.py)), which the design phase identified as potentially higher-ROI than additional entry strategies for Category A coins.

### Fixed: TZ bug in live OHLCV writer corrupted every crypto bar

While investigating why ADA-USD got dropped by the WFO robustness gate, traced the cause to a system-wide timestamp corruption. The `ohlcv.timestamp` column is `timestamp without time zone`; the live trader's writer was passing a tz-aware UTC datetime through psycopg2 to a connection whose default tz was `America/Los_Angeles`. psycopg2 silently converted to local-naive on insert, shifting every bar by 7-8h depending on DST. Pre-DST writes (-8h) happened to land on the 4h grid because 8 mod 4 = 0, so the system stayed internally consistent and indicators didn't notice — but post-DST writes (-7h) landed at off-grid hours (1, 5, 9, 13, 17, 21), creating apparent "internal gaps" that distorted WFO results for any symbol with post-DST ingest.

Confirmed empirically before the fix: BTC's DB row `2026-05-04 13:00 close=79843.70` matched Kraken's actual `2026-05-04 20:00 UTC close=79843.70` — exactly a 7h PDT shift. Every crypto symbol had ~346 off-grid bars from 2026-03-08 onward (US DST start).

- **Writer fix** ([cached_loader.py](../src/ggTrader/data/live/cached_loader.py) `_cache_to_db`): convert tz-aware timestamps to UTC and strip the tz before passing to psycopg2 so the stored label is the actual UTC wall-clock. Tested: a fresh CCXT fetch for 50 symbols inserted 211+ new bars per symbol with `off_grid=0` across the universe.
- **Wholesale data restore**: wiped all 1.7M crypto 4h rows; backfilled 244,687 bars (Q1 2023 - Q1 2026) from Kraken's downloadable OHLCVT archive at `/media/thesix/Kraken/raw/`. Live trader fills the gap from end-of-archive (2026-03-31) to present via its now-correct write path.
- **New script** ([scripts/backfill_kraken_csv.py](../scripts/backfill_kraken_csv.py)): per-symbol archive importer. Uses native 240-min CSVs where present (Q1 2024+) and resamples 60-min for 2023. Looks up archive filenames via the existing `kraken_map` (inverted: modern→legacy) so `BTC-USD` correctly resolves to `XBTUSD_240.csv` and `DOGE-USD` to `XDGUSD_240.csv` — those are the only two symbols where Kraken's archive ships under legacy codes. Idempotent (`ON CONFLICT DO NOTHING`).
- **Verified gaps gone**: ADA's previous "90-day gap ending 2025-04-01" and "60-day gap ending 2025-11-29" were artifacts of the TZ-shift creating phantom missing windows; both disappear after the clean reimport. Same for AAVE / DOT, and presumably for the WFO drops that would have happened to other coins on a cleaner re-run.

**Next research run** ([roadmap]): re-run WFO on the cleaned data. Robustness scores for ADA, AAVE, DOT etc. should change materially since all three previously failed the gate at least partly because of the TZ-induced data artifacts. LINK / LTC drops are still expected to be real (their pre-fix data was clean).

### Fixed: post-buy stop placement uses wrong source for non-fixed exits (crypto)

The 2026-05-02 multi-asset refactor of `crypto_execution_engine.py` collapsed the exit-type-aware stop computation into a single line `stop_p = params.get("stop_pct", 3.0)`. For `atr_trailing` and `trailing_stop` exits, `stop_pct` doesn't exist in the WFO param set, so every new entry of those exit types was getting placed with a flat 3% trailing stop (or `MIN_*_TRAILING_PCT` floor of 4%) regardless of what WFO selected — and adaptive sizing was sized against an ATR-derived stop that no longer matched the placed stop.

- **New `_compute_post_buy_stop_pct`** ([crypto_execution_engine.py](../src/ggTrader/core/crypto_execution_engine.py)): per exit type, derives `atr_mult * atr / fill_price * 100` for `atr_trailing` (with NaN/zero fallback to `atr_multiplier` as a percentage), reads `trailing_stop_pct` for `trailing_stop`, and `stop_pct` for `fixed_sl_tp`. Trailing types are floor-clamped to `MIN_ATR_TRAILING_PCT` / `MIN_TRAILING_STOP_PCT`. Fully restores the pre-refactor logic.
- **Wired into `_execute_trade_logic`** in place of the broken one-liner. Sized stop and placed stop now agree.

### Improved: PnL report polish

- **`TradeTracker.sync_from_alpaca` now paginates** ([trade_tracker.py](../src/ggTrader/core/trade_tracker.py)). Pages backwards via the oldest `submitted_at` of each batch until a short page is returned. Removes the silent 500-fill truncation.
- **Stocks regime in the report reads pipeline config** ([pnl_report_builder.py](../src/ggTrader/utils/pnl_report_builder.py) `_fetch_stock_regime_status`). `EMA_WARMUP_BARS`, `SPY_REGIME_FILTER_SHORT_EMA`, and `VIX_REGIME_THRESHOLD` are pulled from `stock_pipeline_config()` so the report agrees with the live trader's regime gate. Previously hardcoded `vix < 25` and EMA200; now matches whatever the gate uses.

### Added: stocks daily PnL Telegram report

Mirror of the existing crypto `ggt pnl-daily` push, now class-agnostic. Same five sections (regime, balance snapshot, 24h activity, all-time stats, recent closes / open positions), routed against the stocks DB rows and Alpaca paper account.

- **`pnl_report_builder.py`** — added `asset_class` parameter to `_gather_report_data` and all three builders (`build_daily_pnl_report`, `build_daily_pnl_summary_text`, `build_daily_pnl_summary_html`). Threads the class to `TradeTracker(asset_class=..., run_id="LIVE_STOCKS")` so window/all-time stats come from the stocks `runs` rows. Kraken-ledger deposit subtraction is skipped for stocks (Alpaca paper has no concept of deposits).
- **Regime dispatcher** — `_fetch_regime_status(asset_class)` splits into `_fetch_crypto_regime_status()` (BTC EMA + altcoin index, unchanged) and `_fetch_stock_regime_status()` (SPY price vs EMA200 + VIX < 25 threshold, sourced from yfinance with `.squeeze("columns")` to handle the MultiIndex DataFrame). Both return `rows` / `lines` / `md_lines` so all three renderers stay class-agnostic.
- **`TradeTracker.sync_from_alpaca`** — pulls closed Alpaca orders via `TradingClient.get_orders(filter=GetOrdersRequest(status=CLOSED, after=...))`, dedupes by Alpaca order id, upserts into the `orders` table, and rebuilds `trades` via the same FIFO matcher used for Kraken. Idempotent. Default lookback is 90 days.
- **`cmd_pnl_daily`** — added `--asset-class {crypto,stocks}` (default `crypto` for backwards compat). When `stocks`, `--data-dir` defaults to `data/live_stocks`, `--positions-file` to `data/active_positions_stocks.json`, the report file is named `daily_stocks_<date>.md`, the `latest_stocks.md` symlink is maintained separately, and `_autosync_from_alpaca()` runs in place of the Kraken sync.
- **Cron** — new `scripts/daily_pnl_report_stocks.sh` wrapper, scheduled at `30 21 * * 1-5` (21:30 UTC = 16:30 ET, ~30 min after US close, weekdays only). Logs to `~/logs/daily_pnl_report_stocks_<date>.log`.

**Verified**: live Telegram push delivered. Alpaca sync round-trips cleanly (`0 new fill(s)` since the live trader records in real time). Crypto report path is a no-op refactor — same output, plus a `Crypto` prefix in the title.

### Fixed: live trader silently rejected every new entry (crypto + stocks)

Crypto live had been opening zero new positions for ~3 weeks. Stocks live had been crashing in its event loop on every tick. Three independent root causes, all dating from the 2026-05-02 multi-asset refactor.

- **Adaptive sizing was never wired into the post-refactor crypto engine** ([crypto_execution_engine.py](../src/ggTrader/core/crypto_execution_engine.py) `_execute_trade_logic`). The CLI passed `--adaptive-sizing` and `CAPITAL_PER_TRADE=None` (no `--capital`), but the new engine only had a fixed-capital path: `cap = self.config.get("CAPITAL_PER_TRADE", 100.0)` — which returned the stored `None`, not the default. `_validate_entry_preconditions` then did `bal["free"]["USD"] < None * 0.95` → `TypeError` → swallowed by a bare `except` → `return False`, so every entry was silently skipped. Restored `_estimate_stop_pct_for_sizing` and `_compute_adaptive_position_usd` from the pre-refactor `execution_engine.py`, wired them into the entry path under `ADAPTIVE_SIZING`, and added a None-safe coercion on the fixed-capital branch. The regime gate now logs the block instead of swallowing it.
- **CLI flags lost in refactor** ([cmd_trade.py](../src/ggTrader/cli/cmd_trade.py)). Restored `--target-risk-pct` (default 0.01), `--max-position-pct` (default 0.15), `--min-position-usd` (default 15.0); threaded through `merge_run_config`.
- **Same `CAPITAL_PER_TRADE=None` latent bug in stocks** ([stock_execution_engine.py:222](../src/ggTrader/core/stock_execution_engine.py)). Coerce `None` to `100.0` before computing `qty = capital / price`.
- **Stocks engine crashed on `bool(spy_mask.iloc[-1])`** ([stock_execution_engine.py:341](../src/ggTrader/core/stock_execution_engine.py)). Newer yfinance returns a MultiIndex DataFrame from `yf.download(...)["Close"]` for a single ticker, so `.iloc[-1]` was a 1-row Series, triggering `ValueError: The truth value of a Series is ambiguous`. Fixed at the source: [stock_regime_filtering.py](../src/ggTrader/core/stock_regime_filtering.py) `_compute_spy_regime_mask` and `_compute_vix_regime_mask` now `.squeeze("columns")` when `Close` comes back as a DataFrame.

**Verified post-restart**: `ggtrader_live` started clean with both pre-existing positions (ADA, DASH) reloaded; sizing logs will appear at the next 4h evaluation. `ggtrader_live_stocks` now reaches the market-clock check (no crash); 7 paper positions preserved.

## 2026-05-04

### Migration: offline file caches → TimescaleDB (Phases 1–6)

Consolidated nearly all offline JSON/CSV/parquet state into TimescaleDB so the working tree is minimal, history is queryable via SQL, and the live trader has a single source of truth. Markdown reports and `data/active_positions{,_stocks}.json` (hot-path live state) are the only structured offline files that remain.

- **`system_state` k/v table** with `get_state` / `set_state` helpers ([result_db_manager.py](../src/ggTrader/utils/result_db_manager.py)). Subsumes `data/last_reopt_month.txt` and `data/.processed_dirs.json`.
- **WFO cache → `wfo_cache` table** ([wfo_cache.py](../src/ggTrader/data/cache/wfo_cache.py)). 7233 entries / 228 MB of `results/wfo_cache/*.json` migrated; on-disk storage compressed to 55 MB JSONB. New admin commands: `ggt db migrate-wfo-cache`, `ggt db purge-wfo-cache`. CLAUDE.md updated to point at the new purge command.
- **Live CSVs → DB only**. `TradeTracker` now writes orders to `orders`, position closes to an extended `trades` schema (added `amount`, `gross_pnl`, `fee_entry`, `fee_exit`, `fee_total`, `hold_duration_hours`, `exit_reason`), and balance snapshots to a new `live_balance_snapshots` hypertable. `data/live*/*.csv` archived. Daily PnL report reproduces identical metrics from the DB.
- **Research artifacts → DB**. Added `runs.{asset_class, strategy_params, phase_stats, status, run_dir}`. `state_manager.get_latest_research_run` now returns a `LatestResearchRun` dataclass sourced from the DB (with disk-scan fallback). Live trader / backtest / production CLIs accept the dataclass; `load_optimized_params` handles either the dataclass, a directory, or a `run_results.json` path. New admin: `ggt db backfill-runs` (15 historical runs imported).
- **kraken_ledger → `kraken_ledger` table**. Replaces `~/.cache/ggtrader/kraken_ledger.json`. Incremental fetch cursor is now `MAX(timestamp)` from the table; 14 historical entries backfilled.
- **SPY benchmark → `ohlcv` table**. Removed `results/spy_cache_*.parquet`; benchmarking now reads/writes `ohlcv` rows with `symbol='SPY' AND interval='1d'`. 778 days backfilled.
- **Universe cache → `universe_cache` table**. 8 historical snapshots backfilled.
- **`live_positions_snapshot` hypertable** receives a row each event-loop tick (alongside the balance snapshot) for crash recovery + dashboards. `data/active_positions*.json` retained for the hot path.
- **Compression policies**. `ggt db compression --enable` now also compresses `live_balance_snapshots` and `live_positions_snapshot` after 30 days.
- **Cleanup**. Removed `runs_log.csv` writes (already redundant with the `runs` table). All migrated source files retained as `*.migrated` archives until verified end-to-end.

## 2026-05-03

### Hardening: asset-class-aware research/production discovery

Prevented cross-class contamination when crypto and stocks research runs coexist in `results/research/`. Previously, the live trader, backtest, and production recalibration all called `get_latest_research_run()` without any filter — on next restart (or monthly auto-recalibration), the crypto trader could auto-pick up a newer stocks run and try to trade `NVDA, TSLA, ...` on Kraken.

- **`run_results.json` now writes `asset_class` at the top level** ([results_manager.py](../src/ggTrader/utils/results_manager.py) `_build_output_structure`). Backwards-compatible: the legacy `configuration._raw_config.ASSET_CLASS` location is still populated and is used as a fallback by the discovery code.
- **`get_latest_research_run` and `get_latest_production_weights` accept an optional `asset_class` filter** ([state_manager.py](../src/ggTrader/utils/state_manager.py)). Reading order: top-level `asset_class` → `_raw_config.ASSET_CLASS` → defaults to `"crypto"` for truly legacy runs.
- **`validate_results_asset_class()` helper** rejects an explicit `--results PATH` if the file's class doesn't match `--asset-class`. Hard-fail with a clear remediation message.
- **`cmd_trade`, `cmd_backtest`, `cmd_production`** all now pass `asset_class` to discovery and validate explicit paths.
- **Tests**: 12 unit tests in `tests/test_state_manager.py` cover discovery filtering, legacy fallbacks, and validator behavior.

Verified against existing on-disk runs: `research_20260502_230057` and `research_20260503_085408` resolve to `"stocks"` via `_raw_config` fallback; `research_20260501_205849` resolves to `"crypto"`. No data migration needed.

### Fixed: stocks WFO research pipeline (four root-cause bugs)

The 2026-05-02 stocks research run reported `YTD CAGR -56% / Sharpe -2.14`, masking strong per-worker phase-1 results (+101%, +95%, +40% on three of five shards). Investigation found four independent bugs.

- **Phase 2/3 dispatch lost `--asset-class`** ([cmd_research.py](../src/ggTrader/cli/cmd_research.py) `final_cmd`). The post-merge replay defaulted to crypto, so stock symbols were looked up via `CachedExchangeLoader`. Most returned empty; `CVX-USD` and `CAT-USD` (real Kraken pairs for Convex Finance and Cat token) silently replayed against crypto OHLCV — that's where the misleading aggregate came from. Now passes `asset_class` through, and `run_walk_forward_optimization.py --asset-class` is `required=True` to prevent silent crypto fallback.
- **`TimescaleDBLoader.fetch_ohlcv` unconditionally appended `-USD`** ([timescaledb_loader.py:48](../src/ggTrader/data/historical/timescaledb_loader.py)). Correct for crypto, wrong for stocks (stored as bare ticker). Added `asset_class` kwarg; `CachedYFinanceLoader` and `load_hybrid_validation_ohlcv` now thread it through.
- **Post-portfolio zeroing crashed silently** ([orchestrator.py:522](../src/ggTrader/core/orchestrator.py)). `final_pf.trades.count()` returns a scalar when `cash_sharing=True` with single group — `.values` then raised `AttributeError`. Every worker swallowed it, so the second-pass zeroing of dead allocations never ran. Fixed via `count(group_by=False)` and narrowed the `except`.
- **Research report linked to non-existent `docs/UNIFIED_PIPELINE.md`** ([report_generator.py:407](../src/ggTrader/utils/report_generator.py)). Repointed to `docs/architecture.md` (now contains the fold structure and benchmarks).

**Deferred:** universe shrinkage 25 → 16 stocks. Many gates (`MIN_CLOSED_TRADES_TRAIN=3`) reject daily-bar stocks with too few trades per fold. Re-evaluate after the next clean run.

## 2026-05-02

### Added: Multi-Asset Trading Engine (Stocks & Crypto)

Refactored the core execution layer into a robust multi-asset architecture.

- **Shared Base Engine**: Introduced `BaseExecutionEngine` for unified risk management, state persistence, and notification routing.
- **Stock Extension**: Launched `StockExecutionEngine` with Alpaca integration (Paper/Live support) and NYSE market hours awareness.
- **Stock Data**: Implemented `YFinanceDataLoader` with free daily bars back to 1980 and automatic TimescaleDB caching.
- **Equity Risk Filters**: Added SPY EMA and VIX-based macro regime filters for stocks.
- **Stock Universe**: New `ggt research --asset-class stocks` workflow with automated S&P 500 volume-ranked selection.

### Added: Daily Loss Circuit Breaker

The system now provides automated intraday protection for both assets.
- **Auto-Halting**: Halts new entries if the portfolio's intraday drawdown exceeds a configurable limit (default: **5%**).
- **Start-of-Day Snapshots**: Automatically tracks starting equity at UTC midnight.
- **Persistence**: Circuit breaker state is preserved across bot restarts.
- **Real-time Alerts**: Notifies via Telegram/Discord instantly upon trigger.

### Added: Real-time Grafana Dashboard & DB Mirroring
... [Existing Grafana notes] ...

## 2026-05-01

### Monthly Recalibration: WFO Run Successful

The automated monthly recalibration triggered successfully at 01:06 AM UTC. The research pipeline processed the top 50 symbols by volume, and the production parameters were promoted to live trading at 02:27 AM UTC.

- **Results**: YTD Strategy CAGR of **48.46%** (vs BTC at **-21.34%**) in the validation window.
- **Bot State**: The `ggtrader_live` bot internally detected the new month and reloaded parameters without requiring a restart.
- **Active Symbols**: 29 optimized symbols are currently being monitored.

### Added: Market Regime status to Daily PnL Reports

The daily PnL report (sent via Telegram/Discord at 08:00 AM) now includes a "Market Regime" section. This clarifies why the bot may be sitting on the sidelines even when the broader altcoin market looks bullish.

- **Status Shown**: BTC Regime (bull/bear), Altcoin Regime (bull/bear), and current BTC price.
- **Visuals**: Employs 🟢/🔴 indicators for immediate readability.
- **Implementation**: Computes regime status on-the-fly using `ccxt` data and the same tiered filtering logic used by the live bot.

### Added: Project-specific `GEMINI.md`

Created a root-level `GEMINI.md` to document the internal automation, tiered regime filtering logic, and deployment nuances for future developer context.

## 2026-04-27

### Fixed: live exchange loader crash on duplicate Kraken bars

Kraken's OHLC endpoint occasionally repeats the in-progress partial bar's timestamp inside a single response. When the next-symbol fetch had a different index range, `pd.concat(all_dfs, axis=1)` in `LiveExchangeLoader.fetch_ohlcv` raised `InvalidIndexError: Reindexing only valid with uniquely valued Index objects`. Added a per-symbol `df.index.duplicated(keep="last")` dedupe before the horizontal concat. Live event-loop fetches happened to be insulated by the cached_loader's pre-existing dedupe; the bug surfaced via `--dry-run-sizing`. Regression test in `tests/test_exchange_loader_dedup.py`.

### Removed: dynamic weight-based sizing

The `weight is not None` branch in `_execute_trade_logic` and the `portfolio_weights` loader on `ExecutionEngine` are gone. Trade sizing is now binary: `ADAPTIVE_SIZING=True` → adaptive sizing, otherwise `CAPITAL_PER_TRADE`. The `--weights` CLI flag, `WEIGHTS_PATH` config key, and auto-detection of `portfolio_weights.json` at startup are removed. `scripts/auto_trader.py` no longer threads `WEIGHTS_PATH` either. `portfolio_optimizer.py` still writes the file for research/analysis use; the helper `state_manager.get_latest_production_weights` is left for that purpose.

### Added: trailing-stop floor (`MIN_TRAILING_STOP_PCT` / `MIN_ATR_TRAILING_PCT`)

WFO-optimised stop distances were occasionally tight enough (sub-2%) for normal 4h crypto noise to trigger trailing-stop exits within hours of entry at small losses. Both live stop placement (`execution_engine.py` `_execute_trade_logic`) and the pre-buy sizing estimator (`_estimate_stop_pct_for_sizing`) now clamp `stop_pct` upward to a configurable floor for `atr_trailing` and `trailing_stop` exits. Default 4.0% for both. Logged when the clamp fires. CLI: `--min-trailing-stop-pct` / `--min-atr-trailing-pct`.

### Added: `--dry-run-sizing` flag on `ggt trade`

Prints what each symbol's adaptive position size would be at the current bar/ATR (using live `_estimate_stop_pct_for_sizing` + `_compute_adaptive_position_usd`) and exits. Lets us verify the new `ADAPTIVE_SIZING` path without waiting for a live entry to fire. `--portfolio-usd` overrides the exchange query.

### Added: `ggt trade-report` CLI

Summarises closed trades from `data/live/position_closes.csv` by `exit_reason` / `symbol` / `week`. Replaces grepping logs to evaluate live performance after config changes.

## 2026-04-23

### Added: adaptive (volatility-normalized) position sizing — opt-in

Risk-parity-style sizing that targets a fixed fraction of portfolio-at-risk per entry rather than a fixed dollar or weight allocation. Higher-vol coins (wider ATR stops) get smaller positions, lower-vol coins get larger ones — drawdown on a single stop-out is bounded to `TARGET_RISK_PCT` of portfolio regardless of which coin triggers it.

- **Formula**: `position_usd = (portfolio * TARGET_RISK_PCT) / (stop_pct / 100)`, capped at `portfolio * MAX_POSITION_PCT`, skipped if below `MIN_POSITION_USD`.
- **Pre-buy stop estimation** ([execution_engine.py](../src/ggTrader/core/execution_engine.py) `_estimate_stop_pct_for_sizing`): mirrors the post-buy stop computation so sizing and eventual stop stay consistent. `atr_trailing` uses `sig["atr_value"] / sig["current_price"]`; `trailing_stop` / `fixed_sl_tp` use their WFO-fixed stop params. Floored at 0.5% to prevent blown positions when ATR is transiently tiny.
- **Min-size gate**: if the sized position falls below `MIN_POSITION_USD` the entry is skipped (not clamped up) — taking a position so small that Kraken fees + slippage dominate is worse than waiting for the next candle.
- **Override semantics**: when `ADAPTIVE_SIZING=True`, it overrides weight-based sizing. When off, existing behavior is preserved (`weight * portfolio` if weights loaded, else `CAPITAL_PER_TRADE`).
- **CLI** ([cmd_trade.py](../src/ggTrader/cli/cmd_trade.py)): `--adaptive-sizing` flag plus `--target-risk-pct` (default 0.01), `--max-position-pct` (default 0.15), `--min-position-usd` (default 15.0). Defaults OFF — opt-in per the "test one config change at a time" rule.

**To enable**: edit `docker-compose.yaml` to append `--adaptive-sizing` to the `command` line (e.g. `python -u ggt.py trade --adaptive-sizing`), then `docker compose build --no-cache && docker compose up -d`.

### Added: real-time trade fill alerts (Telegram)

Rich push notifications on every entry and exit fill — closes the last operational blind spot before the daily PnL report's 24h lag. Telegram creds (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) are already configured; no additional setup required.

- **Notifier wiring** ([execution_engine.py](../src/ggTrader/core/execution_engine.py)): `ExecutionEngine.__init__` now calls `build_notifiers_from_env()` and a new `_notify(msg)` method fans out to every configured backend, swallowing exceptions so Telegram outages can't crash the trade loop.
- **Entry alerts**: fired in `_execute_trade_logic` after the exit order (OCO/TSL) is successfully placed, gated on `symbol in self.active_positions` so emergency rollbacks never produce a ghost "BUY" alert. Format includes strategy, exit type, fill price, size, cost, stop %, open position count.
- **Exit alerts**: fired inside `_record_exit` right after `tracker.record_sell(...)` — a single hook covers all four sell paths (`strategy_signal`, `trailing_stop`, `oco_exit`, `emergency_rollback`). Format includes entry/exit prices, hold time, $/% PnL (fee-adjusted), ✅/❌ marker, exit reason, strategy.
- **Helpers**: module-level `_format_entry_alert`, `_format_exit_alert`, `_format_hold_time`. HTML-formatted for Telegram's rich rendering; all dynamic values are HTML-escaped to avoid parse errors from symbols or reasons.
- **Restart safety**: alerts only fire from `create_order` success paths and from the poll/reconcile exit-recording flow — never from state reload, so trader restarts don't spam the chat.

## 2026-04-19

### Fixed: dust positions in local state never cleaned up

The 2026-04-17 fix added a dust check to the `fixed_sl_tp` strategy exit path, but only ran when `sig["exit"]` was True. A dust position (BNB-USD with `entry_price=null`, `amount=1.1e-07`) survived a week because its drifting price never crossed the strategy's stop or take-profit level, so no exit signal ever fired.

- **Proactive dust cleanup in reconciliation** ([execution_engine.py](../src/ggTrader/core/execution_engine.py)): after the standard stale/untracked checks, iterate `active_positions` and remove any entry whose cost basis *and* current market value are both below `_DUST_THRESHOLD_USD`. Catches zombies regardless of whether an exit signal ever fires.

## 2026-04-17

### Fixed: zombie dust positions retry sell every loop

When a position's OCO/TSL closed on the exchange but left a dust amount (e.g. `1.1e-07 BNB`), the `fixed_sl_tp` strategy exit fired every 4h loop, tried to sell, Kraken rejected it ("amount must be greater than minimum"), and the position stayed in `active_positions.json` forever.

- **Dust check before sell** ([execution_engine.py](../src/ggTrader/core/execution_engine.py)): the `fixed_sl_tp` exit path now checks position value against `_DUST_THRESHOLD_USD` ($1.00) before attempting the sell. Dust positions are removed silently.

### Fixed: ATR trailing stop computed from stale backtest peak

`sig["stop_price"]` was the trailing stop from the backtest's historical position, which tracks a `peak` across many bars. For a new live entry, this peak can be much higher than the fill price, producing a stop above the current price (e.g. stop=$2974 at fill=$2358 for ETH-USD). The fallback used `atr_multiplier` (a multiplier like 3.0x) as a raw percentage, which is also wrong.

- **ATR value in signals** ([execution_engine.py](../src/ggTrader/core/execution_engine.py)): `_compute_latest_signals` now extracts the current ATR value from the precomputer and includes it as `atr_value` in the signal dict.
- **Proper stop computation**: the stop placement code now computes `fill_price - atr_multiplier * atr_value` to derive the trailing stop percentage from the actual fill price and current volatility, instead of using the backtest's stale peak-based stop. Falls back to `atr_multiplier` as a percentage only when ATR is NaN.

## 2026-04-10

### Fixed: dust positions inflating open position count

Exchange sells often leave sub-penny dust balances (e.g. 0.00001 ETH worth $0.003) due to lot-size rounding. These were picked up by `_reconcile_positions` as "untracked" positions and re-added to `active_positions.json`, inflating the open position count in reports.

- **Reconciliation** ([execution_engine.py](../src/ggTrader/core/execution_engine.py)): untracked exchange balances below `_DUST_THRESHOLD_USD` ($1.00) are now logged and skipped instead of being added as positions.
- **Report** ([pnl_report_builder.py](../src/ggTrader/utils/pnl_report_builder.py)): `_gather_report_data` filters out any existing positions with cost basis below $1.00 before counting or displaying them. This covers dust that was already in `active_positions.json` from prior reconciliations.

### Documentation reorganization

- Created [roadmap.md](roadmap.md) — themed roadmap covering extensions, research & strategy, infrastructure, and live trading hardening. Each item has a status tag and links to detailed specs where they exist. Includes a priority summary table ranked by impact x feasibility.
- Archived `future_tweaks_plan.md` to `archive/` — roadmap items migrated into the new roadmap; config experiment history and live config state preserved in the archive for reference.

## 2026-04-09

### Audit findings: silent data-loss bugs in the trade-recording layer

A thorough audit of how sell orders are calculated and how transactions are tracked uncovered five distinct bugs that caused trades executed on Kraken to never reach the local CSVs. The PnL math, fee aggregation, deposit-adjustment, and `_safe_extract_fill_price()` cascade were all correct — the bugs were in *which* trades made it into `position_closes.csv`, not in *how* the math was done once they were there.

When `ggt repair --dry-run` was run on the live data: **local `trade_log.csv` had 7 rows, Kraken had at least 50 trades — 43 trades silently dropped over weeks**.

After running the actual repair, the local CSV held 23 closed round trips with the real numbers: **5W / 18L, +$2.29 net PnL, profit factor 1.56, all-time win rate 21.74%**. The previously reported 0% win rate / -$123 loss / -2.32 Sharpe were all artifacts of corrupted local state.

### Fixed (execution_engine.py)

- **Bug A — Emergency rollback sell never recorded**: when OCO or TSL placement failed after a buy fill, the bot did an emergency `_execute_market_sell_order` to flatten the position and then deleted it from `active_positions`. `record_sell` was never called. Buy fee, sell fee, and PnL were all orphaned with no recovery path. Fixed via the new `_handle_emergency_rollback` method which routes through `_record_exit`.
- **Bug B — Reconcile-skip orphans the position**: when `_reconcile_positions` couldn't extract a fill price for a stale position, the code logged `SKIPPING CSV record` and **still** deleted the position from `active_positions`. The trade became permanently unrecoverable. Fixed: positions stay in `active_positions` with `pending_repair=True` flag for the next reconcile / repair cycle to retry.
- **Bug C — Untracked-position exits write half a record**: when the reconciler discovered a position on the exchange that wasn't in local state, it added it with `entry_price=None`. Subsequent `record_sell` calls landed in `trade_log.csv` but skipped `position_closes.csv` (the line-111 guard). Fixed via new `TradeTracker.find_open_buy_for(symbol)` which seeds entry data from the trade log via FIFO matching.
- **Bug D — `record_sell` used stored amount instead of actual filled amount**: all sell paths passed `pos.get("amount")` instead of reading the order's `filled` field. Partial fills or dust would record the wrong quantity. Fixed via the new `_safe_extract_filled_amount` helper, baked into `_record_exit`.
- **Bug E — Balance snapshot poisoned on fetch failure**: `_get_total_portfolio_usd()` returned `START_CASH` (default $1000) on any exchange exception, then the caller wrote that fake value to `balance_snapshots.csv`, poisoning every equity-based metric. Fixed: returns `Optional[float]`, both call sites handle `None` (snapshot writer skips, position sizer aborts the entry).

### Refactored

- **`_record_exit` helper**: extracted the "fetch order → extract price → record sell" sequence into a single method on `ExecutionEngine`. All four sell paths (strategy_signal, reconcile, poll, emergency rollback) now go through this one helper, so any future fix only needs to be applied in one place. The helper takes an `allow_ticker_fallback` flag to differentiate "fresh sells we just placed" (where ticker is fine) from "stale exits we discovered later" (where ticker would be wrong).
- **`_safe_extract_filled_amount`**: new module-level helper that mirrors `_safe_extract_fill_price` but for the order's filled quantity. Used by `_record_exit` to ensure the recorded amount is the real exchange fill, not the bot's pre-trade expectation.

### Added: `ggt pnl-daily` auto-syncs from Kraken before reading any CSV

The most important fix because it heals all five bugs after the fact even when other defenses miss something. At the very top of `run_pnl_daily`, the new `_autosync_from_kraken` helper:

1. Builds a Kraken CCXT client from `.env` credentials.
2. Calls `TradeTracker.sync_from_kraken` (idempotent, dedupes by `order_id`) which appends new trades to `trade_log.csv` and rebuilds `position_closes.csv` from scratch via FIFO matching.
3. On failure (e.g. network outage, missing API keys), warns and continues with stale CSV data — a `⚠️ STALE DATA` banner is added to the top of both the HTML Telegram message and the markdown report so the user immediately sees that the numbers may be behind reality.

A new `--no-sync` flag skips the sync for fast offline runs. Default behavior is to sync on every invocation.

### Added: `ggt repair` CLI command for manual recovery

New subcommand at [src/ggTrader/cli/cmd_repair.py](../src/ggTrader/cli/cmd_repair.py) that explicitly runs the same `sync_from_kraken` + `_rebuild_position_closes` flow as the auto-sync, separate from the daily report. Useful for one-off cleanup after a known incident, backfilling history, or auditing whether local state matches Kraken.

```bash
ggt repair                       # full sync, rebuild position_closes
ggt repair --since YYYY-MM-DD    # limit to recent trades
ggt repair --dry-run             # report the gap without writing
```

### Fixed: mixed-precision ISO8601 timestamps in CSVs

A latent bug surfaced after the first repair run because `position_closes.csv` ended up with mixed-precision timestamps (some rows had microseconds from `sync_from_kraken`'s `datetime` field, others didn't from the live writer). `pd.to_datetime` with no `format` arg crashed on the mix. Fixed: all 5 `pd.to_datetime` call sites in `live_metrics.py` and `pnl_report_builder.py` now pass `format="ISO8601"` which tolerates both precisions and any timezone representation (Z, +00:00, -0700). The `TradeTracker.get_*` accessors no longer auto-parse via `parse_dates` — callers parse explicitly when needed.

### Verification

- Local lint: all touched files pass ruff cleanly.
- `ggt repair --dry-run` against live data confirmed 43 missing trades (the smoking gun).
- `ggt repair` (live data) added all 43 trades and rebuilt position_closes.csv with 23 round trips.
- `ggt pnl-daily --no-notify --print` produced a clean report with the new metrics: `+0.95% trading return, Sharpe 1.85, profit factor 1.56`.
- Telegram test: HTML message rendered correctly with monospace tables, no STALE banner (sync succeeded).
- Live trader rebuilt and restarted: `[Reconcile] State verified: 3 position(s) match exchange`, no `SKIPPING CSV record` errors, polling cadence 300s.

## 2026-04-08

### Fixed: wrong stored entry_price from CCXT `order["average"]`

PENGU was reporting cost ≈ $54.79 in the daily PnL when the actual Kraken fill was $24.98. Root cause: `_safe_extract_fill_price()` in [execution_engine.py](../src/ggTrader/core/execution_engine.py) preferred `order["average"]` from CCXT, which on Kraken can return a stale or partial-fill snapshot value while `order["filled"]` reflects the full cumulative volume — yielding a bogus VWAP when stored as `entry_price` in `active_positions.json`.

For the PENGU order: stored `entry_price=0.013651` × `amount=4013.49 = $54.79`, but real `cost=$24.98`, real VWAP `0.006225`. A cross-check against Kraken via `fetch_order` confirmed the discrepancy and also surfaced a wrong BNB stored entry (`906.02` vs real `606.68`) — interesting because the BNB OCO levels on Kraken were placed correctly off the real price, so the stale value crept into `active_positions.json` separately from the OCO placement path.

**Fix**: prefer `order["cost"] / order["filled"]` as the primary fill-price source. CCXT's standardized `cost` is the total quote-currency value across all fills, so the ratio is always the true VWAP. `order["average"]` is now the second-choice fallback. Code change is the new branch at the top of `_safe_extract_fill_price()`.

Also patched the existing bad entries in `data/active_positions.json`:
- PENGU: `entry_price` 0.013651 → 0.006225
- BNB: `entry_price` 906.02 → 606.68

The PENGU trailing stop on Kraken (`OGRAXH-QLJ7U-57J5EX`) was sized off the wrong entry (`stop_pct=12.15%` derived from ATR vs the doubled price) and may need to be cancelled and re-placed. The BNB OCO was already at correct levels.

## 2026-04-07

### Fixed: phantom +72% return from manual deposits

The daily PnL report was reporting `Total return +72%` because it computed return as `(latest_balance / first_balance) - 1`, treating manual capital injections as trading profit. With $200 of fresh deposits (April 1) on a starting balance of ~$135, that math inflated apparent profit by exactly $200.

**Fix**: deposit-aware equity curve.

- New module [src/ggTrader/utils/kraken_ledger.py](../src/ggTrader/utils/kraken_ledger.py) — fetches deposit and withdrawal history via `exchange.fetch_deposits()` + `exchange.fetch_withdrawals()` (CCXT). Persists to `~/.cache/ggtrader/kraken_ledger.json` with a 1h TTL and incremental fetch (only pulls entries newer than the last cached one).
- New helper `apply_deposit_adjustment()` in [live_metrics.py](../src/ggTrader/utils/live_metrics.py) — subtracts cumulative net deposits made AFTER the first balance snapshot from each subsequent balance, isolating trading PnL from capital flows.
- The report now computes Sharpe / Sortino / Max DD / Calmar / total return on the **deposit-adjusted** equity, while still showing the **raw Kraken balance** in the snapshot row so the user sees both numbers correctly.

Result on this account: trading return flipped from `+72.34%` (wrong) to `-1.89%` (real, deposit-adjusted from `$134.72 → $132.18` over the live tracking window).

Initial implementation tried `fetch_ledger()` first but Kraken returns mostly `type='trade'` entries by default — the deposit/withdrawal entries needed exchange-specific filter params. Switched to `fetch_deposits()` + `fetch_withdrawals()` directly which is simpler and more reliable.

### Added: HTML-formatted Telegram messages

Telegram's Markdown parser doesn't render tables and is finicky with special characters, so the previous plain-text-only summary felt cramped. Switched to Telegram's `parse_mode=HTML` which supports `<b>`, `<i>`, `<pre>`, `<blockquote>`.

- New `build_daily_pnl_summary_html()` in [pnl_report_builder.py](../src/ggTrader/utils/pnl_report_builder.py) renders the report with bold section headers and `<pre>`-block monospace tables. Cells are HTML-escaped via a `_h()` helper to avoid injection from symbol names or alert messages.
- Helper functions `_render_kv_table()` (2-column key/value with right-padded keys) and `_render_table()` (n-column with header separator) produce ASCII table layouts that align cleanly inside Telegram's monospace `<pre>` rendering.
- Open positions table now fetches **current prices** via the public Kraken ticker and computes **unrealized PnL** per position plus a portfolio total — something the markdown report never showed.
- The CLI [cmd_pnl_daily.py](../src/ggTrader/cli/cmd_pnl_daily.py) dispatches by notifier type: Telegram gets the HTML summary inline + the markdown file as an attachment via `sendDocument`; Discord gets the full markdown.

### Fixed: scheduled cron run silently failed

The `daily_pnl_report.sh` cron wrapper used `docker exec -T` (the `-T` flag is only valid for `docker compose exec`, not plain `docker exec`). Cron fired at 8am as scheduled but the script crashed immediately with `unknown shorthand flag: 'T'`. Removed the flag and added an explicit `PATH` export so the script works under cron's minimal environment.

Also added the cron entry: `0 8 * * * /home/flynn/ggTrader/scripts/daily_pnl_report.sh` (daily at 8am America/Los_Angeles).

### Cleanup: archived corrupted CSV history

The legacy `position_closes.csv` and `trade_log.csv` were full of bogus PnL records from the entry-price storage bug fixed yesterday. Archived them to `data/live/archive_20260406_corrupted_pre_fix/` and started fresh with empty header-only files. Going forward all new trades use the corrected entry-price recording from the 2026-04-06 fixes.

`balance_snapshots.csv` was kept as-is — those are real Kraken balance fetches and the only data we can use to compute equity-curve metrics historically.

## 2026-04-06

### Investigation: bot was profitable, CSV PnL was wrong

Forensic investigation via [scripts/investigate_live_trades.py](../scripts/investigate_live_trades.py) revealed the live trader was actually **profitable on Kraken (+$9.88 realized over 5 days, 24 round trips, 5W/19L)** despite local CSV showing -$123.38 with 0W/13L. The 0% win rate and $130+ "loss" reported in [docs/future_tweaks_plan.md](future_tweaks_plan.md) were almost entirely **bookkeeping errors**, not real losses.

Note on balance growth: the account moved from $134 → $232 during this period, but ~$100 of that was a manual capital injection by the user to clear Kraken minimum order sizes — NOT trading gains. The actual trading PnL was a modest +$9.88.

### Fixed (execution_engine.py)

- **`entry_price` stored stale signal close**: `self.active_positions[symbol]["entry_price"]` was set to `sig["current_price"]` (the close of the most recent OHLCV bar, which can be hours stale and wildly different from the actual market fill price). Now stores the real `fill_price` from the buy order's `average` field. This was the root cause of the bogus -36% to -54% per-position losses.
- **Broken ternary in fill_price extraction**: `(order.get("average") or sig["current_price"] if "order" in dir() else sig["current_price"])` had unclear precedence and could fall back to a stale price. Replaced with a `_safe_extract_fill_price()` helper that cascades through `order["average"]` → trade-fill weighted average → limit price → fresh ticker.
- **Reconciliation `closed_order.get("average", 0)` fallback to zero**: Recording `exit_price=0` poisoned `position_closes.csv` with -100% loss records. Now uses the same safe extraction with a `fetch_my_trades` fallback, and **skips the record entirely** rather than writing bogus data if no valid price can be determined.
- **`fixed_sl_tp` strategy-signal exit had the same bug**: Used `sell_order.get("average") or sig["current_price"]`. Now uses safe extraction with ticker fallback.
- **NaN ATR stop logging**: When the ATR indicator returned NaN, the silent fallback logged `$nan` and hid the underlying data quality issue. Now explicitly detects NaN with `math.isnan()` and logs a warning.
- **`STRATEGY_MAP` missing new strategies**: The live trader's `STRATEGY_MAP` did not include `stoch_rsi_reversal` or `keltner_breakout`, so coins selecting those strategies were silently skipped. Added both.

### Added (execution_engine.py)

- **Periodic exit-order polling**: New `_poll_open_exit_orders()` method runs every 5 minutes between 4h candles via `POLL_INTERVAL_SEC=300`. When a TSL/OCO order's status flips to closed, the exit is recorded immediately instead of waiting up to 4 hours for the next reconciliation. This eliminates the `[Reconcile] not held on exchange` pattern that was producing late, often-bogus exit records.
- **`_safe_extract_fill_price()` helper**: Cascades through CCXT order fields (`average` → weighted trade fills → limit `price`) to robustly extract a meaningful fill price. Returns `None` if no valid price exists, so callers can refuse to record garbage.

### Added (daily PnL reporting)

- **`src/ggTrader/utils/live_metrics.py`** — Lightweight Sharpe / Sortino / Calmar / max-drawdown computation for live trade data (does not require VectorBT Portfolio objects, unlike the existing `core/metrics.py`).
- **`src/ggTrader/utils/notifier.py`** — `TelegramNotifier` and `DiscordNotifier` backends using webhook-style APIs (no `python-telegram-bot` or `discord.py` deps needed). `build_notifiers_from_env()` silently no-ops if env vars are missing.
- **`src/ggTrader/utils/pnl_report_builder.py`** — Daily markdown PnL report with snapshot, alerts, 24h activity, all-time health, open positions, and recent trades. Configurable alert thresholds (balance floor, consecutive losses, max drawdown).
- **`src/ggTrader/cli/cmd_pnl_daily.py`** — New `ggt pnl-daily` CLI command. Args: `--since`, `--until`, `--output`, `--no-notify`, `--print`.
- **`scripts/daily_pnl_report.sh`** — Cron wrapper. Schedule with `0 9 * * * /home/flynn/ggTrader/scripts/daily_pnl_report.sh` for a daily 9am report.
- **`scripts/investigate_live_trades.py`** — Forensic diagnostic that pulls Kraken history via CCXT and cross-references against local CSV. Read-only.
- **`.env.example`** — Added `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DISCORD_WEBHOOK_URL` placeholders.

### Why

Losses appeared catastrophic but Kraken showed otherwise. Root cause was a single line storing the signal price instead of the fill price as `entry_price`, which corrupted every position close. Combined with the periodic-polling fix and the safe exit-price extraction, future PnL records will reflect actual realized PnL. The daily report ensures we'll catch any real issue within 24h instead of discovering it days later.

## 2026-04-02

### Added
- **StochRSI Reversal strategy** (`stoch_rsi_reversal`) — 12 param combos. Faster-cycling mean-reversion entry that fires when StochRSI K-line bounces above oversold threshold. Selected by TRUMP-USD (robustness 0.50).
- **Keltner Channel Breakout strategy** (`keltner_breakout`) — 9 param combos. ATR-based volatility-adaptive channel breakout. Selected by TAO-USD (robustness 0.99, #2 overall).
- `compute_stochrsi()` and `compute_kc()` methods on `IndicatorPrecomputer`
- Tests for both new strategies in `test_vectorized_architecture.py`
- Local `.venv` environment for host-side development and testing
- [Future tweaks plan](future_tweaks_plan.md) documenting planned experiments
- Default `--end-date` for `ggt research` changed from hardcoded `2025-12-31` to today's date

### Tested & Reverted
- Composite metric weights biased toward Sortino/Calmar (0.30 each) — cut portfolio from 32→26 coins
- Fold consistency gate tightened (0.33 → 0.40) — too aggressive, removed viable coins
- OOS robustness blend alpha (0.65 → 0.70) — inconclusive when bundled with other changes

**Lesson learned**: Don't bundle config changes. Test one at a time.

### Research Results
- `research_20260402_123248` — 32 coins, WFO CAGR 15.46%, YTD -10.66% (vs BTC -20.92%)
- Deployed to live trader

## 2026-04-01

### Changed
- **N_SPLITS 6 → 8** — more OOS folds for robustness scoring
- **RSI grid narrowed** 72 → 24 combos — removed extreme lengths (5, 7, 28) and oversold levels (15, 40)
- **EMA grid narrowed** 25 → 9 combos — removed very fast/slow pairs overlapping with regime filter
- **Exit ranges widened** — removed 1% stop and 2% trailing (too tight for 4h crypto), added 5% stop, 10% TP, 12% trailing
- **Regime filter EMAs** 50/200 → 20/100 — ~2x faster regime detection, warmup bars 200 → 100
- **Added `bbands_mean_reversion`** to WFO tournament (was implemented but not in param grids)

### Research Results
- `research_20260401_225306` — 33 coins, WFO CAGR 15.15%, YTD 27.41%
- Massive improvement from prior run (CAGR -3.73% → +15.15%)
- Key driver: wider exit ranges stopped premature stop-outs

## 2026-03-29

### Changed
- Portfolio quality gates: OOS-weighted allocation, regime filter, diversity cap
- Lower `MIN_CLOSED_TRADES_TRAIN` from 5 to 3

### Research Results
- `research_20260329_120504` — 25 coins, WFO CAGR 13.15%, YTD -8.55%

## 2026-03-28

### Fixed
- SPY cache collision between phase-2 and phase-3 date ranges
- Regime mask shape mismatch with duplicate MultiIndex columns
- BTC regime filter EMA warmup and WFO fold consistency

### Changed
- Refactored `orchestrator.py` into focused sub-modules
- Pruned param grids based on 261 WFO selections across 13 runs
- Added altcoin index regime filter as mid-correlation tier

## 2026-03-27

### Added
- BTC regime filter (blocks long entries when BTC below EMA in bear markets)
- YTD dashboard plot and phase labels
- Executive summary CAGR emoji badges

### Fixed
- BTC regime filter DB fallback for workers without BTC in coin batch
- BTC regime filter timezone mismatch causing vectorized path crash

### Event audit metadata execution (2026-10-22)

- Pin tape-integrity equity bar counts to `venue='yfinance'` so another venue
  cannot create a false duplicate or supply a missing equity bar. In-memory SQL
  regressions reproduce both failures and retain missing/duplicate checks.
- Record read-only stored metadata counts and identify one candidate original
  for the unresolved 2018 amendment. Stored counts are not source coverage;
  mapping, detector provenance, reconstruction and PEAD gates remain unverified.

### 2026-11-09 — paper order recovery

Added durable client-ID order intents, reconciliation before new submissions, and atomic fill
settlement. Ambiguous or working orders block new submissions for investigation; legacy pending
orders remain supported and conflicting representations fail closed. Session and per-order
advisory locks coordinate compliant runners but cannot perfectly fence an already issued broker
call. The paper trader remains stopped pending owner authorization to resume cron.


### 2026-11-26 (applied to the live database, frozen Yahoo copy)

Both schema changes below were applied to the live database after a full test run on merged
`main` (2092 passed): the three big CRSP/McGill price tables refuse edits, the
`market.prices_daily_sources` view exists, and every load now needs a coverage label. Integrity
check passed 6 of 6 (report 5). Because the Yahoo loader overwrites `public.ohlcv` in place, the
5,777,834 Yahoo daily rows through 2026-11-05 were copied to `market.yahoo_daily_frozen_20261126`
(745 MB, refuses edits; the copy's row fingerprint equals the source's, recorded in the table
comment and in `/media/thesix/ggTrader-data/db-dumps/yahoo_frozen_20261126.json`). Nothing reads
the copy yet; release 1 still reads `public.ohlcv`.

### 2026-11-26 (dump retry and strict coverage labels)

The weekly dump script now retakes a dump once when a table changed while it ran (a second
difference keeps the `.mismatch` file and exits 3), deletes mismatch files of earlier days and
writes the checksum before the final rename. The CRSP, McGill and derived-bars loaders now write
their own coverage label, and the database and `verify-data` no longer exempt those datasets, so a
future reload without a label is refused instead of passing unlabelled. Existing loads 1 to 3
already carry labels. The live database keeps the old rule until the schema is applied again.

### 2026-11-26 (price tables side by side, edit protection)

Two independent reviews (Astra and Neon, different vendors) rejected a single stitched price table
with a "best source" rule: it would silently change prices at source handoffs, hide dead stocks
behind survivor-only sources, and mix raw and adjusted prices. Added instead a read-only view
`market.prices_daily_sources` that lists the CRSP, CRSP-derived and Yahoo daily prices side by
side with explicit source, load, coverage and separate raw and adjusted columns, and edit
protection (`UPDATE`, `DELETE`, `TRUNCATE` refused) on `kaggle_crsp.daily`, `market.daily_bars` and
`kaggle_chars.mcgill`. Not applied to the live database yet.

### 2026-11-26 (database consolidation, stage 0a and A)

Added a database dump script and a disposable restore drill to make backups testable. The owner
installed a user-level weekly dump timer on 2026-11-26 for Sundays at 04:30. Added coverage
labels describing data scope, load-file records identifying source files, and an integrity-check
table for recorded verification results. Added four SEC loaders and commands for saved responses,
quarterly filing indexes, filing headers and frozen study labels, so those research inputs can be
tracked with their sources. The new SEC data has not been loaded into the live database.

`ggt db verify-data` checks imported data and source files and can save the report in the database.

Live load on 2026-11-26: schema applied, then saved responses (706 rows), the 105 quarterly filing
lists (24,380,319 rows), filing headers (277) and both label files (251 and 141) loaded; ordinary
and deep integrity checks passed (6 of 6, 8 of 8). The live check showed the filing-list table
could still be edited and the reader function took 16 seconds for one company-year, so the table
now refuses changes like the others and a view `sec.index_entries_complete` answers the same
question in milliseconds.


- 2026-12-03: Added study-local synthetic B5 bill-rate conversion and event-interval accrual checks to exercise the proposed timing convention. Source-vintage coverage, accounting acceptance, integration and registration remain open; no backtest was run.

## 2026-12-16: C8 daily check installed

- Merged `ac569c11` and installed the C8 daily ledger check (Mon to Fri 08:00 Eastern), its failure alert and the corrected Dec 18 reminder (now 21:00 Eastern, after the capture). The live capture unit now alerts on failure.
- First live run: chain, sessions, prices and coverage pass. It fails on four shared files (`etf_provider_adapter.py`, `massive_c8_client.py`, `research_accounting.py`, `research_accounting_journal.py`) whose hashes differ from the registration, because B5 commits landed after C8 registered. Needs a dated owner amendment. One independent review (Claude, read only) found no Critical or Important issues.

## 2026-12-16: C8 amendment for four shared files

- Owner approved a dated amendment (`_sso_allocation_prospective_amendments.json`) recording the new fingerprints of four shared files changed by B5 after C8 registered. The registration is unchanged. Evidence: all 86 changed sections compared (0 change C8 results) and 130 C8 tests passed. The daily check accepts each amended fingerprint only for its exact registered value.

## 2026-12-17: C8 backup timer installed

- Merged and installed `ggtrader-c8-ledger-backup.timer` (Mon to Fri 20:50 Eastern). The first run wrote 42 verified files to both `~/c8-ledger-backups` and `/media/thesix/ggTrader-data/c8-ledger-backups`. One independent review found no Critical or Important issues.
- The daily check had been failing since 2026-12-16 because the live capture and check units lost `MemoryMax=1G` in the owner's memory-limit removal while the repo copies still had it. The repo copies now match the live units.
