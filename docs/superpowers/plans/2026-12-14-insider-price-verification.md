# Insider Price Verification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkboxes and a status word.

**Status** Done. The single registered comparison ran once on clean commit `fe581f0b` (`git_dirty = false`, `scoring_runs = 1`) for `2015-01-02` through `2024-12-31`. The insider rule did not beat SPY after costs and taxes, by 2.53 percentage points a year, on 2015-01-02 to 2024-12-31 (7.86% versus 10.39% a year; hurdle +0.50 points not met). Study closed and pinned.

**Goal** Publish the reviewed Yahoo capture and establish whether the registered insider rule has enough verified data for its one approved historical score.

**Approach** The Git publish step can run alongside the read-only price checks. Price coverage decides whether to proceed to accounting and scoring. The study remains open until the checks establish a score or document why it is blocked.

**Tools** Python, pandas, `load_bars(source="combined", release_id=1)`, the retained Yahoo captures, `scripts/run_capped.sh`, and `scripts/run_tests.sh`.

**Specification** The [registered rule and owner-approved amendments](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md), the [standard Yahoo capture report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time-amendment.md), and its [entry-level evidence](../../../research/stock-signals/insider-cluster-filed-time/_standard_yahoo_input_check.json).

## Starting point

Local `main` at `e31898dc` includes the two reviewed commits for the standard Yahoo client and capture report. The full suite passed on that revision before merge. At plan creation, `origin/main` is at `777e9447`.

The capture report records 146 possible entries. Yahoo supplied the required opening and exit prices for 134. Of those, 96 have both linked CRSP closing prices, and 38 lack at least one linked closing price. Of the 96 comparable entries, 82 matched within 1% using Yahoo's closes as supplied. A preliminary check of the retained files multiplied each dated Yahoo close by its later recorded share-adjustment ratios. All 96 then matched at both dates. Reproduce that calculation and corroborate the events before accepting their effect on share units and holdings.

If all 96 remain acceptable, at least 24 more entries must pass the closing-price checks. Only 105 of the 146 possible entries have both closes in the existing CRSP links, so downloading the five unattempted tickers alone cannot reach 120 under those links. The 120-entry gate requires verified execution prices, with a separate accounting check for stock splits and distributions.

## Fixed scope

- Keep `--eval-start 2015-01-02`, `--eval-end 2024-12-31`, membership `db:4` with the registered fingerprint, combined release 1, and `--dead-stock-loss 1.0`. Use the pinned 146-entry population. Keep the filing rule, exact market open, holding period, costs and position limits in the brief.
- Use read-only sources. Inspect the live schema before a new database query. Keep retained inputs intact and put any authorized new free-source capture in a dated directory on `/media/thesix` with file fingerprints. Record an access refusal and stop that capture. Any source substitution that changes the registered input policy, paid data, or shorter window requires an owner decision before scoring.
- Retain the existing SPY verification and the approved assumption of 20% tax on each verified cash distribution in both portfolios. Record the actual ex-date and payable date where a distribution is used.
- Keep the production paper trader and its cron stopped. The work uses research files and read-only data.
- Use one capped heavy job at a time. Run the full suite and obtain the independent reviews required by [AGENTS.md](../../../AGENTS.md) before merging new code. When a step closes, update this plan, the [roadmap](../../roadmap.md), [next steps](../../next_steps.md) and the [changelog](../../changelog.md) where the entry applies.

### Task 1 — Publish the reviewed capture

- [x] **Step 1 (Done) — Check the push range.** Confirmed that `origin/main` at `777e9447` could fast-forward through the two reviewed commits.
- [x] **Step 2 (Done) — Publish and check CI.** With owner authorization, pushed `e31898dc` to `origin/main` and verified the remote SHA. [CI](https://github.com/garykuepper/ggTrader/actions/runs/49391241903) and the [image build](https://github.com/garykuepper/ggTrader/actions/runs/49391241830) passed.

### Task 2 — Verify the stock price coverage

Extend [`insider_amended_inputs.py`](../../../research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py) for the price checks. Keep `_standard_yahoo_input_check.json` as the record of the original capture. Save the follow-up as `_stock_price_verification.json` alongside it.

- [x] **Step 1 (Done) — Pin the inputs and reproduce the counts.** Verify the saved coverage and capture fingerprints. Emit one row per possible entry keyed by issuer, filing accession and entry session. Include the exact opening and exit dates, each endpoint value and source, the share-adjustment factor, and the reason for any exclusion. Reproduce 82 unadjusted matches and test whether the 96 comparable entries match both closes within 1% after correcting share units. A later share adjustment may change a stored price's units, while the signal and order dates come from the registered evidence.
- [x] **Step 2 (Done) — Check the missing links.** Start with the 38 entries that already have Yahoo opens and exit closes. Look for the missing exact-date close using the retained CRSP data and dated security identifiers. Accept a match only when the issuer, share class and historical identifier agree. Reused tickers, midpoint prices and different trading dates remain unresolved. If these checks still leave insufficient coverage, inventory held independent sources such as Quandl WIKI, Finzdata and Stooq for exact dates, security identity, permitted use and price basis. Document the matches each source could supply and any registered source change needed before counting them.
- [x] **Step 3 (Done) — Report the ceiling and stop if it falls short.** Report the number with both linked closing prices, the number within the 1% tolerance and the number with a verified opening and exit price. Preserve one specific reason per unresolved entry and its provider evidence. If fewer than 120 can pass the execution-price check or the source-policy decision remains open, record the counts and leave the study unscored. Verify the missing-ticker dates only when they can affect that conclusion.

**Result (2026-12-14)** 101 of 146 entries passed the execution price check, 19
below the minimum. The exact CRSP pairs rose from 105 to 125 after the dated
identity check. Of the entries with retained Yahoo prices, 115 matched both
closes within 1% after correcting share units. The registered comparison
remains unscored for 2015-01-02 through 2024-12-31. The clean rerun at `50d73360` reproduced the
price counts and recorded its code and input fingerprints.
[Feasibility note](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-14-insider-cluster-filed-time-amendment.md).

### Task 3 — Verify actions and the scoring gate

The [price recovery check](2026-12-14-insider-price-gap-recovery.md) reached 120 of
146 entries. Use its newly pinned prices as the input to this phase.

Use [`insider_amended_inputs.py`](../../../research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py) for the verified input bundle and [`insider_score.py`](../../../research/stock-signals/insider-cluster-filed-time/code/insider_score.py) for the scorer entry point. Extend the study-local [score book](../../../research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py) only where the verified data require an action it cannot yet apply.

- [x] **Step 1 (Done) — Verify stock splits and cash distributions.** For the issuers and sessions used by the rule, confirm effective dates, share ratios and cash distributions against issuer or exchange records or another documented independent source. Separate actual share splits from spin-offs and other actions. Reconcile the adjusted-to-unadjusted price ratios. Verify the as-traded opening and closing units, and apply share splits to holdings on their effective dates. Use the existing tax-lot split method where it fits. Record unsupported actions and stop if they prevent faithful accounting. Retain the earlier SPY reconciliation and confirm its pinned inputs before reuse.
- [x] **Step 2 (Done) — Enforce verification before scoring.** Add an evidence-only invocation, `--preflight-only`, to the scoring driver. Validate the bundle's input fingerprints, identity/date joins, execution prices and cash actions before calling the score book. The existing coverage routine records zero verified opens for the original combined tape. Keep that diagnostic and check the new verified inputs separately. Require at least 120 verified entries out of the original 146 and a passing SPY and action check. Apply the brief's missing-open cancellation and ended-stock rules. An absent planned close with no valid ended-stock evidence blocks a clean score.
- [x] **Step 3 (Done) — Test the failure boundaries.** In the study tests, cover reused tickers, a split that changes share count while preserving total cost basis, duplicate or unverified distributions, a missing exact open, and an unresolved exit. Use synthetic data to prove that 119 verified entries and a failed action check each leave the score function uncalled. Verify that a passing 120-entry fixture can reach scoring only outside the evidence-only invocation. Run the targeted study checks, Ruff and `scripts/study.py check` before the real input preflight.
- [x] **Step 4 (Done) — Run the real input preflight.** Run the scorer entry point through `scripts/run_capped.sh` with `--preflight-only --eval-start 2015-01-02 --eval-end 2024-12-31`, the registered membership and release, the pinned State Street workbook at `--spy-distributions`, the verified stock bundle at `--cash-distribution-evidence` and a fresh `--out`. Verify the output's coverage, checks and file fingerprints. If any check fails, publish the failed checks and measured coverage. Advance only when the preflight passes.

**Initial result (2026-12-15)** The evidence-only run cleared 30 of the 120 price-verified
holdings and blocked scoring on the other 90. SPY passed its reconstruction.
The cash evidence is incomplete, and the GE holding requires Wabtec share and
fractional cash accounting. [Accounting preflight](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-preflight.md).

#### Task 3 follow-up — Close the remaining accounting checks

- [x] **Step 1 (Done) — Corroborate remaining cash distributions and absence of payouts.** Preserve the prior preflight and action bundle. Use independent records for the exact security, ex-date, amount and payable date. Leave conflicts unresolved and rerun the evidence-only gate on the new bundle.
- [x] **Step 2 (Done) — Establish GE–Wabtec holding treatment.** The owner approved holding whole Wabtec shares with GE, taxing the $78.06 reporting value at 20%, and modeling March 1 fractional cash at $72.77 per Wabtec share. The score book, sourced spin-off bundle and review fixes passed 95 targeted study tests, and the clean evidence-only preflight at `25dcd869` cleared 120 of 120 holdings and SPY with `scoring_runs = 0`.

**Preflight result (2026-12-15)** The clean rerun with `evidence/stock_spin_offs.json` cleared all 120 of 120 price-verified holdings (including GE rows 3, 39, 57 and 112 and Wabtec row 66) and SPY for `2015-01-02` through `2024-12-31`, with `failed_checks = []` and `scoring_runs = 0`. The Wabtec fractional-cash rate is labeled as a modeled assumption. Review was one independent reviewer on the score-book change plus self-review of the rest.
[GE–Wabtec preflight evidence](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-ge-wabtec-preflight.md).

**Follow-up result (2026-12-15)** The rerun corroborated all 213 stock cash
observations and the 13 holdings with no payouts. It cleared 119 of 120
price-verified holdings. The GE spin-off still blocks scoring. The sources
establish the Wabtec entitlement, basis and prices. The holding rule, tax
treatment for the shares and fractional cash settlement require resolution.
Shareholder reports give a March 1, 2019, credit for some accounts with
different implied cash rates. The exchange agent's actual terms remain
unverified.
[Follow-up evidence](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-followup.md).

### Task 4 — Run the registered comparison once

- [x] **Step 1 (Done) — Bind the run to the passing evidence.** Bound to clean commit `fe581f0be1f6672419d07619b54b612ee8d06c92` (`git_dirty = false`), membership `db:4` (`0d1cfd8f...`), combined release 1, `--dead-stock-loss 1.0`, State Street SPY workbook, verified stock cash-action bundle, and `evidence/stock_spin_offs.json`, with the registered run still unused (`scoring_runs = 0` beforehand).
- [x] **Step 2 (Done) — Score the rule and SPY on the same dates.** Ran the capped scoring driver once with `--eval-start 2015-01-02 --eval-end 2024-12-31` (`scoring_runs = 1`, `checked_utc = 2026-12-17T16:39:30.916663+00:00`). Saved raw JSON at `/media/thesix/ggTrader-data/insider-registered-score-2026-12-17/stock_registered_score.json` and copied byte-for-byte to [`_registered_score.json`](../../../research/stock-signals/insider-cluster-filed-time/_registered_score.json) (5,005,919 bytes, SHA-256 `f7de805229970fdc23a59ffd496a920f018777506c317516d7033de660f6ad95`).
- [x] **Step 3 (Done) — Report and update the roster.** Published [the dated score report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md) and [plain-English reading summary](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-17-insider-cluster-filed-time-reading.md), closed and pinned `study.toml` and `PIN.json`, preserved the July 2026 study unchanged, and updated the roadmap, next steps, changelog, history, research index, research snapshot, and prompt context files.

**Result (2026-12-17)** The registered insider cluster-buying rule did not beat SPY after costs and taxes, by 2.53 percentage points a year, on `2015-01-02` to `2024-12-31` (7.86% a year, $212,907 final, -47.0% worst fall, 0.460 Sharpe versus SPY 10.39% a year, $268,298 final, -31.9% worst fall, 0.666 Sharpe; hurdle +0.50 points not met). Before costs and taxes it trailed SPY 10.25% versus 12.03%. This is a re-score on seen dates; 118 of 120 verified entries were entered (2 skipped for insufficient funding), 295 of 343 clusters carried the unverifiable trading-plan flag, and the GE–Wabtec fractional-cash rate ($72.77 on 2019-03-01) is a modeled assumption. [Score report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md).
