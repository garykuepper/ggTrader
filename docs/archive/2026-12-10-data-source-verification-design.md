# Data Source Verification Programme — Design

**Date:** 2026-12-10
**Status** Archived. The [consolidated execution plan](../superpowers/plans/2026-12-10-data-source-verification.md) supersedes the schedule below.
**Size:** Programme of six phases. Phases 1 to 5 read and download only, with zero database writes. Phase 6 produces a report. Any database load is a separate plan the owner approves.

---

## 1. Why

The 2026-12-09 [free-data lead audit](../../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md) tested whether 25 free sources can be downloaded. It sampled at most 1 MiB per source. It did not prove that any source is correct, complete or usable in a historical test.

Open questions from that audit:

- Held predictors (OSAP, 209 company measures per stock-month): the file matches every CRSP stock-month, but the date each value became public is unknown, and its month labels run to 2027-11.
- Two earnings-estimate Parquet files: column names are known, but no row was read.
- Ten partial leads and nine unverified leads: some were a wrong URL, not a dead source.
- Held data we never rechecked end to end: the CRSP copy has no delisting returns, the forward collector has run since 2026-11-30, and several downloaded files were never loaded.

The owner wants every data source, held and candidate, verified. The result is one verdict per source that says what we may build on.

## 2. Goals, non-goals, anti-goals

### Goals

- One inventory of every source we hold or are considering, with fields, date span, stock identifier and the date each value became public.
- A verdict per source, in plain words: **usable now**, **usable with a fix** (name the fix), or **dead** (name the evidence).
- For each source, the list of blocked candidates in [WEB_RESEARCH_CANDIDATES.md](../../research/WEB_RESEARCH_CANDIDATES.md) it unblocks.

### Non-goals

- No strategy backtests and no verdicts on whether a rule beats SPY.
- No database writes, no loads and no migrations. A load needs its own approved plan with the backup gate from the [Kaggle import runbook](../kaggle_import_runbook.md).
- No paid data. The owner refuses data purchases and subscriptions.
- No terms-of-use or license audit. The owner dropped that gate on 2026-12-09.

### Anti-goals

- Passing a source because its landing page describes useful fields. A source passes on rows we read.
- Treating a wrong URL or a timeout as a dead source. Each such lead gets a bounded retry first.
- Editing any file under `/media/thesix/ggTrader-data/`. Scores are bound to those files' SHA-256 fingerprints.

## 3. Rules every phase follows

1. **Study home.** One study at `research/audits/data-source-verification/`, scaffolded with `scripts/study.py new`. Dated intermediate phase reports use `phases/` and the [report template](../../research/TEMPLATE-research-report.md). The raw results and final scoreboard stay in the study root.
2. **Where downloads go.** New files go to a new dated folder under `/media/thesix/ggTrader-data/`, never into the repo. Each file gets a SHA-256 and a `MANIFEST.json` row. Check free space first; `/media/thesix` had 4.0 TB free on 2026-12-10, and the owner set no download cap.
3. **Blocks stay blocks.** A login, payment card, CAPTCHA, HTTP 403 or 429 is recorded and the lead moves on. The one exception is SEC EDGAR, which asks every client to identify itself in the request header. Use the existing SEC fetch helper that reads the owner's `~/.config/ggtrader/sec_contact` and sends it only to sec.gov. Never paste that contact into prompts, code, logs, reports or commits, and never send it to another service.
4. **Kaggle first.** Search the `kaggle` CLI before any other route for a data task. Never print `~/.kaggle/access_token`.
5. **Heavy jobs.** One heavy job at a time through `scripts/run_capped.sh`. A full-file read of CRSP or OSAP counts as heavy. Record elapsed time and peak memory in the report's JSON, not only in terminal output.
6. **Dates and counts are measured.** Remeasure every row count and date range from the live file or table. Do not copy numbers from the README or the inventory. State any copied number as copied.
7. **Plain results.** Reports say what was read, what was found and what remains unverified. They use no go or no-go labels. They define each technical term in the sentence that uses it.
8. **Docs move with the work.** Whoever finishes a step updates the roadmap row, this phase's status, [next steps](../next_steps.md) and the [changelog](../changelog.md) in the same commit.

## 4. Phases

Each phase ends on a gate. The gate states what must be true before the next phase starts.

### Phase 1 (Source inventory)

Build one table of every source. It is a CSV plus a short report.

Columns: source id, family, status (`held-loaded`, `held-not-loaded`, `candidate`), location (table, file path or URL), fields, stock identifier (PERMNO, ticker, CUSIP or none), date span, rows, **public-date column** (the column that says when a value became public, or `none`), and the candidates it could unblock.

Sources to list:

- **Held and loaded:** CRSP daily (`kaggle_crsp.daily`, load 1), McGill measures (load 2), Yahoo daily stocks, frozen Yahoo copy, SPY 1993-99, SEC loads 4 to 9 and 11, spread (load 10), OSAP predictors (load 12), S&P 500 membership (three vintages), the forward-collection schema.
- **Held, not loaded:** the files in the [inventory's "Downloaded but not loaded" table](../database-inventory-2026-11-26.md): Gu-Kelly-Xiu characteristics, insider trades, SEC company facts, SPY holdings, S&P 500 membership features, Quandl WIKI, Stooq, Arandkei and Finzdata samples, Fama-French, Shiller.
- **Held, other:** Alpaca SPY minute bars 2016-2026, Alpaca SIP and its documentation (the Alpaca MCP's doc search lists what Alpaca offers), Massive Stocks Basic, State Street and ProShares workbooks.
- **Candidates:** the 25 leads in the audit's [scoreboard](../../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md).

**Gate 1 (Inventory complete):** every source above has a row, every count was remeasured today, and every `public-date column` cell is filled in or says `none`.

### Phase 2 (Held data checks)

Read-only checks on what we already hold, ordered by how many candidates depend on each source. One report section per source.

1. **CRSP daily.** Compare the file's SHA-256 with the manifest. Remeasure rows, PERMNOs and the date range. Check duplicates, date gaps, negative prices (CRSP's bid-ask midpoint marker), share-code mix and the absence of delisting returns. Compare returns for a random sample of 200 stocks against Yahoo over 2000-2024 and report the spread of differences.
2. **OSAP predictors (candidate 7).**
   - Per predictor: first month with data, share of non-empty values by year, and the last populated month.
   - Explain the 2027-11 month labels: carried-forward rows or a label scheme.
   - Find the documented publication lag for each predictor in the OSAP paper and signal documentation. Search the `gg-library` MCP first and cite locators.
   - Compare size and book-to-market against McGill (load 2) over 2000-2023.
   - Write the earliest date a test may use each predictor value.
3. **Two Hugging Face earnings-estimate files** (`jwigginton-sp500-eps`, `chuyin-eps`). Download them whole. Both files are small (74,376 and 123,905 bytes). Report row count, symbols, the `date` span, and whether `date` is a snapshot date or an earnings date. Count revisions: the same symbol and period with different estimates on different dates. Compare a sample of symbols with the `yfinance` estimate fields. Say plainly whether the files are a point-in-time history.
4. **McGill, spread and SEC tables.** Re-check the coverage labels (`large_stocks_only`, `unaudited_sample`) by measuring what they cover. Report the spread file's first year, which the load notes record as unstated.
5. **Held but not loaded files.** Open each read-only. Record schema, rows, date span, duplicates and any impossible date (the insider-trade file's dates need filtering, per project rules).
6. **Forward collection.** Count runs and days collected since 2026-11-30. List missed days and compare Alpaca bars with Yahoo for the same days.

**Gate 2 (Held data known):** every held source has a verdict and a stated earliest-usable date. The OSAP section answers whether candidate 7's blocker is removed, with evidence.

### Phase 3 (Download and profile the partial leads)

For each lead the audit marked downloadable or listed-not-sampled, fetch the whole file when it is within budget, hash it, and profile it. The profile reports columns, rows, date span, symbol coverage, duplicates and gaps.

| Lead | What to fetch | What the profile must answer |
|---|---|---|
| `cboe-vix3m` | full CSV | Gaps, and agreement with Yahoo `^VIX3M` on shared days |
| `chicagofed-nfci` | full CSV | Weeks after 2026-04-24, and whether history is revised (compare with a FRED copy; check ALFRED vintages for pre-2011 weeks) |
| `wikimedia-pageviews` | three hourly files from different months | Delivery lag, redirects, whether bot traffic is split out |
| `equitai-pit-scores` | the 2.5 MB sample CSV | Fields, period 2018-2023, whether scores are dated by release |
| `finzdata-2008-delisted` | all three files | Last-trade dates, price coverage for the 2008-2009 dead stocks |
| `meliodaz-daily-crsp` | companion Parquet files, if they add fields CRSP lacks | Volume, delisting returns, names. Skip the 5.3 GB CSV, which is a held filename |
| `dolthub-options`, `options-dataset-hist` | table list, then one table sample each | Option quote fields, date span, symbols |
| `gdelt-v2` | one daily event file | Fields, size per day, whether a historical backfill is reachable |
| `brauer-fx-etf-pdf` | the full PDF | The paper's forecast direction (candidate A6). Read it in full; the audit read only a prefix |
| `peru-gdp-zenodo` | the dataset files named in the search result | Release dates and vintages |

**Gate 3 (Partial leads profiled):** each lead has a downloaded file with a hash or a written reason it was not downloaded, and a profile.

### Phase 4 (Retry the unverified and blocked leads)

The audit's nine unverified leads and two blocked leads get at most two bounded attempts each. The aim is to find the real data file behind a landing page.

- `eia-natgas`, `eia-heating-oil`: the audit received HTML pages. Look for the Excel or CSV links on each page. The heating-oil page tested was `pet_pri_fut_s1_d.htm`; find the matching data file for it and for natural gas.
- `bis-cbpol`: the tested URL returned 404. Find the current BIS data-portal download for central-bank policy rates.
- `fraser-h15`: retry the timed-out request with a longer read limit.
- `marketparquet`, `finra-reg-sho`, `osbap-bond-panel`, `sffed-usmpd`, `turtletrader-futures`: follow each landing page to a downloadable file. Record what is behind each page.
- `sec-edgar-logs`, `sec-nport`: retry through the SEC route in rule 3 only. If still blocked, record it.

**Gate 4 (No unexplained failures):** each lead now has retrieved data or a recorded reason.

### Phase 5 (Cross-checks)

Phases 2 and 3 show that a file holds values. This phase checks that the values are right and were public on the dates they claim.

- **Against an independent source.** Where one exists, compare on the same dates: VIX3M against Yahoo, NFCI against FRED, the Fama-French factors against Ken French's library, OSAP size against CRSP price times shares.
- **Point-in-time test.** For each source that will feed a historical test, pick five dated events. Show that the value in our file on each date matches what was publicly known that day, using a dated filing, a press release or an archived page. State the earliest-usable date.
- **Dead-stock check.** For each source that claims dead-stock coverage, list the 11 dead stocks the [data README](/media/thesix/ggTrader-data/market-data/README.md) used as probes (Lehman, Enron, Bear Stearns, Wyeth, WorldCom, Merrill, Washington Mutual, RadioShack, Bed Bath & Beyond, SVB, First Republic) and mark each present or absent. Dead stocks are a bonus when a source has them. A source without them is not rejected.

**Gate 5 (Values trusted):** every source that will feed a test has at least one independent cross-check or a written statement that none exists.

### Phase 6 (Verdicts and unblock list)

One scoreboard, one row per source:

- Verdict: usable now, usable with a fix, or dead.
- The fix, if any, in one sentence, and its size (hours or days).
- The earliest-usable date.
- The blocked candidates it unblocks, linked to their files.
- The proposed load order, listing each source that needs a database load. Each load is its own plan; this phase starts none.

Update the roadmap, next steps, the candidate backlog's `Next` lines and the changelog. Then run the `research-snapshot` skill so the verdict roster reflects the new blockers.

**Gate 6 (Scoreboard reviewed):** one independent reviewer reads the scoreboard against the raw JSON. The lead rechecks each reported figure and records that as self-verification.

## 5. Execution and review

- **Builders and reviewers.** Route per `~/docs/MODEL_STRATEGY.md`. Use at most one independent reviewer per phase, from a different vendor than the builder. The lead verifies fixes directly. A builder that fails twice stops and asks the owner.
- **Targeted tests only.** Builders run only the targeted paths through `scripts/run_tests.sh`. The orchestrator runs `--full` before merge. Include this rule and the heavy-job rule in every brief.
- **Phase order.** Phases 1 and 2 are sequential. Phase 3 and Phase 4 may run in parallel after Gate 2, but only one heavy job runs at a time. Phase 5 follows Gate 3 and Gate 4.
- **Phase merges.** Merge Phase 1 and Phase 2 evidence together after the reruns and full tests, with Gate 2 still open. Later phases land separately.
- **Study checks.** `scripts/study.py check research/audits/data-source-verification` and `ruff check .` pass at every gate.

## 6. Owner decisions

1. **Download budget (decided 2026-12-10).** No cap. `/media/thesix` has plenty of space. Each builder still checks free space before a download and records sizes in the manifest.
2. **Held-not-loaded files (decided 2026-12-10).** Yes. Phase 2 reads Gu-Kelly-Xiu, insider trades, SEC company facts and the other held files read-only.
3. **SEC route (decided 2026-12-10).** SEC requires a contact in the request header, and the audit's generic probes likely drew the two HTTP 403 answers for lacking one. Phase 4 retries those two sources through the existing SEC fetch helper, which reads the owner's declared contact from a local file at run time and sends it only to sec.gov. No agent prompt, brief, report, log or commit carries that value, and no other outside service receives it. The owner can revoke this by saying so.

## 7. What is left to the builder

After approval: write the implementation plan with `writing-plans`, one task per phase, then execute with subagents as in the last audit. The plan fixes the code layout, the unit tests and the exact commands.
