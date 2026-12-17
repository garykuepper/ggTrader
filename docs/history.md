# History since the freeze

This page tells, in short paragraphs, what happened from 2026-11-06 on, after one short look back at the audit of 2026-11-04 to 2026-11-05 that came just before the freeze. It links to the report or changelog entry that holds the detail. It is not a second changelog. For what is open now, read [next steps](next_steps.md). For the plan, read the [roadmap](roadmap.md).

SPY is the fund that tracks the S&P 500. A dead stock is a stock that later stopped trading, for example after a takeover or a bankruptcy. A holdout is a stretch of dates set aside until one final scoring.

## 2026-12-17: Insider cluster buying scored

The single registered comparison for buying S&P 500 stocks after three company insiders file purchases (SEC Form 4 acceptance timing) ran once on clean commit `fe581f0b` for 2015-01-02 through 2024-12-31. The insider rule did not beat SPY after costs and taxes, by 2.53 percentage points a year, on 2015-01-02 to 2024-12-31. Starting with $100,000, the insider rule returned 7.86% a year to finish at $212,907 (-47.0% worst fall, 0.460 Sharpe) versus SPY's 10.39% a year to finish at $268,298 (-31.9% worst fall, 0.666 Sharpe), missing the +0.50 percentage-point hurdle. It trailed SPY even before costs and taxes (10.25% versus 12.03%). Out of 343 clusters, 146 qualified as possible entries, 120 cleared price and corporate-action checks, and 118 were entered (2 skipped for insufficient funding); 295 of 343 clusters carried an unverifiable prearranged trading-plan flag, and the GE–Wabtec fractional-cash rate ($72.77 on 2019-03-01) is a modeled assumption. Because these dates overlap the July 2026 study, this is a re-score on seen dates and preserves the earlier report unchanged. The study is closed and pinned, with the paper trader still stopped. [Score report](../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md), [plain-English summary](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-17-insider-cluster-filed-time-reading.md).

## 2026-12-15 — Insider cash evidence reconciled

All 213 stock cash payments and 13 holdings with no payments were verified.
The follow-up preflight cleared 119 of 120 holdings. The unresolved GE–Wabtec
holding kept the comparison unscored. [Follow-up](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-followup.md).

## 2026-12-15: Insider stock accounting preflight

The accounting preflight cleared 30 of 120 price-verified holdings. Stock
corporate-action evidence blocked the registered comparison. [Preflight](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-preflight.md).

## 2026-12-15: Insider stock price gate passed

The insider study reached 120 verified price pairs after recovering 19. The
comparison remains unscored while the accounting checks are pending.
[Price evidence](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-price-gap-recovery.md).

## 2026-12-14: Insider stock input check with standard yfinance

The standard client returned prices for 85 tickers before HTTP 400 on WBD.
That stock input check fell below the 120-entry threshold. No strategy
return was scored. [Capture report](../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time-amendment.md).

## 2026-11-04 to 2026-11-05: where did we go wrong (just before the freeze)

An audit asked why the research had not come close to twice SPY's total return. Its [executive summary](../research/audits/root-cause-2026-11-04/2026-11-05-executive-summary.md) ranked six causes by judgment, without measuring each one's share:

1. The target is large next to every measured stock-picking effect.
2. The book was about 85% SPY and 9% stocks, so it could not stray far from SPY.
3. Early beat-SPY results came from leaks, which are information a test should not have had.
4. The tests could not tell a small stock-picking edge from zero.
5. The paper shortfall came mostly from idle cash and broker quirks.
6. The search stayed narrow: large companies, long positions only, mostly one signal family.

Missing dead stocks did not come first in that ranking. The owner reads the later dead-stock and data-gap work, described below, as showing that data mattered most. Both statements are recorded here. The audit did not measure it, and the later work did not rank the causes.

## 2026-11-06: the freeze

The owner stopped the paper trader on 2026-11-06, and it has stayed stopped. Paper trading means placing pretend orders against real prices. The code on `main` has not been deployed to the trader since. The [archived roadmap](archive/roadmap-2026-11-20.md) records the stop, and the first changelog entries of that day are under [the engine rebuild's final audit fixes](changelog.md#2026-11-06-p10).

## 2026-11-06 to 2026-11-09: the engine rebuild

The backtests moved to vectorbt 1.2.0, an open-source library that replays a rule on past prices, with a Rust core that makes it much faster. The [design](superpowers/specs/2026-11-06-vectorbt-engine-design.md) and the saved evidence for each step are in the [engine rebuild folder](../research/programme/vectorbt-engine/README.md). Study code then moved out of `src/` into each study's own folder, so the engine holds only engine code ([changelog, 2026-11-07](changelog.md#2026-11-07-s5-s8-study-moves-and-s6-docs-study-code-now-lives-with-its-study)).

The same days built a database of S&P 500 membership, which stores which stocks belonged to the index on each date, with every refresh kept as a new version. The steps are in the changelog under [the membership schema and loader](changelog.md#2026-11-08-membership-database-m1-schema-interval-algebra-loader-verify) to [the weekly fetch, alert and propose job](changelog.md#2026-11-08-membership-database-m6-the-weekly-fetch-archive-cross-check-alert-and-propose-job), and a second source was added on [2026-11-09](changelog.md#2026-11-09-membership-sp-dji-press-releases-as-the-second-source-weekly-timer-enabled).

## 2026-11-12 to 2026-11-15: the reading library and the intraday rule

A [reading library](../research/programme/reference-library/README.md) of trading books, papers and lecture notes was gathered for research background. It gives methods and context. It does not show that any rule works.

The intraday observer is a hypothetical journal that follows one SPY rule forward in time. It was switched on earlier, on 2026-10-27. Its [activation record](../research/intraday/spy-momentum-prospective-observer/2026-10-27-intraday-observer-activation.md) says what it touches and what it does not. The [result report](../research/intraday/spy-momentum-feasibility/2026-11-15-intraday-half-hour-rule-result.md) scored the SPY last-half-hour rule once on 2,677 days of free minute prices, from 2016-01-05 to 2026-09-30. The rule lost 3.7% a year after tax, and neither preset threshold was met. The [changelog entry](changelog.md#2026-11-20-intraday-spy-half-hour-rule-r9) gives the source of the minute prices.

## 2026-11-18 to 2026-11-20: the refactor

The code was reorganized in phases: safety nets and dead-code removal first, then the research helpers, the paper trader's interfaces and a step-by-step paper-trader run. See [the first refactor steps: safety nets and dead-code removal](changelog.md#2026-11-18-refactor-phases-02) and the later entries of 2026-11-19 and 2026-11-20. A test run that ran the machine out of memory led to the capped test runner ([changelog](changelog.md#2026-11-18-test-run-safety-after-the-out-of-memory-incident)). On 2026-11-20 the owner retired the old evidence rules for new work ([changelog](changelog.md#2026-11-20-old-evidence-rules-wiped-for-new-work)). Those rules were Part A, the Holm and Newey-West statistical bars, the historical excess-return threshold and the six-month clean paper-trading wait. The B0/B1 shadow-stage proposal was only ever a draft and never took effect. Old reports keep their original wording as history.

## 2026-11-22 to 2026-11-29: the data additions

- **Stock prices with dead stocks.** The CRSP university database and the McGill company measures were loaded, and a combined CRSP and Yahoo price release was published ([changelog](changelog.md#2026-11-23-kaggle-import-version-one-loaded), [import runbook](kaggle_import_runbook.md)).
- **SEC filings.** Filings and filing lists from the SEC (the US Securities and Exchange Commission) are described in the [database inventory](database-inventory-2026-11-26.md).
- **A longer SPY history.** A frozen free SPY table covers 1993 to 1999, and a tested backup came with it ([changelog](changelog.md#2026-11-27-backup-test-and-spy-history)).
- **Forward collection.** A daily collector and a new `forward` schema save listings and raw prices as they arrive ([changelog](changelog.md#2026-11-28-forward-data-collection-and-company-measure-registration)).
- **Gap data.** The [free-data review](../research/programme/data-gaps-free-sources-2026-11-28.md) named six gaps. Monthly effective-spread estimates, company predictors and SEC filing lists for 1994 to 1998 were loaded after the owner agreed ([changelog](changelog.md#2026-11-29-gap-data-loads-and-documentation-reconciliation)).

## 2026-11-24 to 2026-11-29: the studies

Each study below was reported against a comparison (SPY, except where noted) after costs and taxes. Most fixed their plan before scoring. The company-measures screen was exploratory, and the [window-use ledger](../research/programme/window-use-ledger.md) says where earlier looks existed. The ledger also lists every stretch of dates already spent. Results were mixed, and none established a rule that beats SPY.

- [First test](../research/stock-signals/dead-stock-first-test/2026-11-24-dead-stock-first-test.md): buying recent winners each month, dead stocks included. The windows were 2005-01-03 to 2019-12-31 and 2020-01-02 to 2024-12-31. The registered headline setting was a cost of 0.183% per purchase or sale, tax of 24% on gains held a year or less and 15% on longer-held gains, and dead stocks paying back nothing. There the rule trailed SPY by 16.4 and 7.3 points a year in the two windows. If dead stocks paid back their last price in full, it trailed by 2.0 points in 2005 to 2019 and led by 1.6 points in 2020 to 2024, at the same cost and tax.
- [Payout rerun](../research/stock-signals/dead-stock-payout-rerun/2026-11-24-dead-stock-payout-rerun.md): the same rule, with dead stocks whose filings show an acquisition-type event sold at their last price. The filings gave a label, not the amount holders received, so this is an assumption, not a measured payout. It reran both of the first test's windows, 2005-01-03 to 2019-12-31 (development) and 2020-01-02 to 2024-12-31 (holdout). The range of results narrowed because of that assumption. In the development window the rule still trailed SPY at every reading.
- [Fresh window](../research/stock-signals/dead-stock-fresh-window/2026-11-24-dead-stock-fresh-window.md): the same rule on 2000-01-03 to 2004-12-31, a stretch it had not seen. It trailed SPY at all 18 settings.
- [Data integrity](../research/stock-signals/dead-stock-data-integrity/2026-11-24-dead-stock-data-integrity.md): a check of price gaps and of what the filings say about the dead stocks the rule held. No score.
- [Random baseline](../research/stock-signals/dead-stock-random-baseline/2026-11-25-dead-stock-random-baseline.md): random picks against the rule over the same three windows (2000-01-03 to 2004-12-31, 2005-01-03 to 2019-12-31 and 2020-01-02 to 2024-12-31). The rule did worse than chance in the first, mixed in the second and better in the third.
- [Momentum deaths](../research/stock-signals/dead-stock-momentum-deaths/2026-11-25-dead-stock-momentum-deaths.md): the top momentum picks stopped trading two to four times as often as the stocks overall, in the same three windows.
- [Early filings](../research/stock-signals/dead-stock-early-filings/2026-11-25-dead-stock-early-filings.md): filings for stocks that died in 2000 to 2004 gave thin evidence.
- [Early decades](../research/stock-signals/early-decades/2026-11-28-early-decades.md): 1969-02-03 to 1998-07-31. The comparison was the CRSP value-weighted market return (all stocks weighted by company size, not something one could buy) through 1993-01-29, and SPY from 1993-02-01. Through 1993-01-29 the rule led at 7 of 18 settings, including all six where dead stocks were paid in full. From 1993-02-01 it trailed SPY at all 18 as registered. That split depends on how tax is counted at the 1993 line. Counted as one continuous account, it is 6 ahead before 1993 and 2 ahead after.
- [Company measures](../research/stock-signals/company-measures/2026-11-29-company-measures.md): an exploratory screen of 11 measures, among them company size and beta (how much a stock moves with the market), at 66 settings over 2001-02-01 to 2023-12-29. Two weak leads appeared, both from 2001 and 2002, and both trailed SPY from 2003. All 66 results already existed from a full test run before the official run, which reproduced them exactly.

Earlier screens and audits from before the freeze are listed in the [research snapshot](../research/RESEARCH_SNAPSHOT.md) and the ledger. They include reruns and checks that produced no return score, so this page gives no count of studies.

## Decisions along the way

- **2026-11-12:** the owner approved the exits-only halt policy for the paper trader, and the order-recovery and halt changes were reviewed with no open findings. They are on `main` and not deployed ([design note](../research/paper-system/observation-readiness/2026-11-11-unresolved-order-exit-design.md)).
- **2026-11-28:** the owner ruled that the earlier factor screens closed only the versions they tested. Variants not yet defined or tested stay open. The request for permission to use a listing data source was parked and will not be sent, because the collector now reads the Nasdaq symbol files directly.
- **2026-12-02:** a second vendor (Gemini 4 Neon) reviewed the candidate backlog, and its fixes were applied. The owner then chose to treat finding ideas and collecting prices as standing work, so Phase 1: Find ideas and Phase 4: Fresh test show only their finite milestones ([design](superpowers/specs/2026-12-02-phase1-standing-work-design.md)).
- **2026-12-02:** the B5 and C8 investigations ran in parallel after shared setup; the lead wrote the reconciled shared report and tracking updates sequentially after both lanes returned. The review correction records B5's dates as requested bounds rather than pinned scoring dates; corrects C8's chronological `TaxLotBook` example; notes an unmeasured first-new-year tax-bucket issue in A23's separate `Book`; and clarifies that the reported A23/A24 main-window drawdown and Sharpe are tax-affected account-value metrics before terminal liquidation. The historical verdicts and milestone remain unchanged; nothing is queued. See the [plan](superpowers/plans/2026-12-02-b5-c8-triage-investigation.md), [report](../research/audits/b5-c8-triage/2026-12-02-b5-c8-investigation.md), and [changelog](changelog.md#2026-12-02-b5c8-review-clarifications).

## 2026-12-09: C8 allocation fixture

The SPY/SSO benchmark and inherited-lot transition reconciled through the
version 25 journal on fictional prices. The study remains open for
prospective registration and verified Option A capture.
[Fixture report](../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md).

## 2026-12-09: C8 prospective registration proposal

The SPY/SSO proposal pins the Option A data and accounting requirements.
It specifies a 2027-09-30 scoring end and a separate 2028-06-30 terminal
accounting cutoff. Owner approval and verified capture are open.
[Proposal](../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md).

## 2026-12-09: free-data lead audit

The clean audit probed 25 targets. Two met required-field checks, ten returned partial
evidence, two were listed without a sample, two returned access blocks, and nine were
unverified. The held Open Source Asset Pricing file matched all 3,304,462 security-month
keys in the held CRSP file. Predictor availability on the labeled dates still needs
verification. [Audit report](../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md).

## 2026-12-10: data source verification inventory

The source inventory counted local files and tables and recorded which entries give a date for public availability. The held-data checks follow. [Inventory report](../research/audits/data-source-verification/phases/2026-12-10-phase1-inventory.md).

## 2026-12-10: held-data measurements

The audit profiled McGill, the spread file, loaded SEC records, retained files and forward collection. It recorded provisional verdicts with the evidence. [Held-data report](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#gate-2-held-data-known)

## 2026-12-12 UTC: first source fixes

Four lanes ran in parallel from the scoreboard. The financial-conditions index (B12) had a written rule; the first fetch got too little archived data because FRED's website did not answer, and the FRED API (free key) later supplied all 808 weekly decisions. On 2026-12-13 the one registered score did not beat SPY after costs and taxes (12.030% a year versus 12.227%). The country-ETF idea (B2) has no testable entry: its surprise measure uses 20 minutes of later prices, and no delayed-entry events are verified. Insider filings could not be matched to SEC acceptance times in the loaded tables; the SEC bulk archive then supplied a stated acceptance time for 99.474% of live Form 4 rows. The retained CRSP file matches the publisher copy. [Plan](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md).

## 2026-12-11 UTC: data-source scoreboard

Phase 6 (Verdicts and unblock list) completed the 61-source scoreboard and
Gate 6 (Scoreboard reviewed). One independent reviewer checked the raw
evidence. Historical availability gaps remain under Gate 2 (Held data known).
[Scoreboard](../research/audits/data-source-verification/2026-12-11-data-source-verification.md).

## 2026-12-11 UTC: data-source comparisons

Phase 5 (Cross-checks) recorded value, release-clock and stock-exit samples
with their scope and remaining identity and timing gaps.
[Comparison report](../research/audits/data-source-verification/phases/2026-12-11-phase5-crosschecks.md).

## 2026-12-10 Pacific: data-source retries

Phase 4 (Retry the unverified and blocked leads) retrieved data for nine of 11 leads in
20 attempts. FRASER points to individual releases and separate Board and FRED data.
FINRA offers its pilot files by email request. Gate 4 (No unexplained failures) passed.
[Phase report](../research/audits/data-source-verification/phases/2026-12-10-phase4-retries.md).

## 2026-12-11 UTC: partial data-source leads

Phase 3 (Download and profile the partial leads) accounted for all 11 leads,
saved 124 files and recorded three missing endpoints. Gate 3 (Partial leads profiled)
passed. [Phase report](../research/audits/data-source-verification/phases/2026-12-11-phase3-partial-leads.md).

## 2026-12-10: data source verification reruns

The inventory and remaining held-data checks reran from clean commits and
recorded the same inventory fingerprint. Historical availability remained
unverified for 35 of 38 held sources.
[Task 6b](superpowers/plans/2026-12-10-data-source-verification.md#task-6b-pre-merge-rerun).

The follow-up published a publication-date register for 38 held sources. Three
rows have local capture dates, three have scoped examples and 32 have no
matched example. None establishes a first public date across the whole source.
[Timing supplement](../research/audits/data-source-verification/phases/2026-12-10-phase2-publication-date-supplement.md).

## 2026-12-14 UTC: insider stock input check

The last authorized Yahoo capture stopped at 17:01:38 UTC with HTTP 429
(rate limit) during setup for AAP. Both required prices were verified for
0 of 146 possible entries, below the minimum of 120. This ended the stock
input check and completed the source fixes and first registered tests
milestones. The insider rule remains unscored for 2015-01-02 through
2024-12-31. [Report](../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time.md).
