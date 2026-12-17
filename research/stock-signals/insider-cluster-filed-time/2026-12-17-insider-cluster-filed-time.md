# Insider Cluster Buying After Form 4 Acceptance: Registered Score Result

**Classification:** Internal Quantitative Research
**Date:** 2026-12-17
**Audience:** Project owner and quantitative research collaborators
**Study:** `stock-signals/insider-cluster-filed-time`. **Status:** Closed and scored (re-score on seen dates). **Pinned run:** [PIN.json](PIN.json).

## 1. Executive Summary & Core Engine Audit

The registered insider cluster-buying rule **did not beat SPY after costs and taxes, by 2.53 percentage points a year, on 2015-01-02 to 2024-12-31**. SPY is the exchange-traded fund that tracks the S&P 500 stock index. Starting with $100,000 in both taxable accounts on the exact same 2,516 New York Stock Exchange (NYSE) trading sessions, the insider rule earned 7.86% a year in compounded annual growth rate (CAGR, the equivalent steady yearly percentage return) to finish at $212,907 ($212,907.06), with a maximum drawdown (the largest peak-to-trough percentage drop) of -47.0% (-47.01%) and a Sharpe ratio (annualized return divided by annualized daily return swings, with a zero cash rate) of 0.460. Over the same dates, holding SPY earned 10.39% a year to finish at $268,298 ($268,297.63), with a maximum drawdown of -31.9% (-31.86%) and a Sharpe ratio of 0.666. The after-cost, after-tax gap was -2.53 percentage points a year (-2.5273 points, or $55,390.57 less final wealth), against the registered hurdle of +0.50 percentage points a year. The registered hurdle was not met (`cagr_hurdle_met = false`).

Trading frictions and taxes widened the shortfall, but they did not create it. Before taxes, the insider rule returned 9.97% a year ($258,184.95 final) versus 12.01% ($310,372.03) for SPY. Even before both trading costs and taxes, the insider rule returned 10.25% a year ($264,846.03) versus 12.03% ($310,755.58) for SPY, trailing by 1.78 percentage points a year (-1.7794 points) while suffering a deeper worst drop (-42.81% versus -31.42%). The insider portfolio paid $6,661 ($6,661.08) in trading costs versus $384 ($383.55) for SPY, and $45,278 ($45,277.89) in taxes versus $42,074 ($42,074.41) for SPY.

This rule buys an S&P 500 stock at the first regular NYSE opening strictly after the third distinct company insider's purchase filing becomes public through Form 4 (the US Securities and Exchange Commission, or SEC, report for insider stock trades), when all three purchases fall within 14 calendar days. Each position targets 10% of account value at entry, holds up to 10 insider stocks at once (at most one per issuer) for 126 trading sessions (roughly six months), and keeps remaining investable capital in SPY with maximum leverage of 1.0 (no borrowing). The single registered comparison ran once on clean commit `fe581f0be1f6672419d07619b54b612ee8d06c92` (`git_dirty = false`, `scoring_runs = 1`) with pinned point-in-time membership `db:4` (SHA-256, a cryptographic file fingerprint, `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`), combined CRSP (Center for Research in Security Prices, a university database that keeps stocks that later stopped trading) plus Yahoo release 1, `--dead-stock-loss 1.0` (an assumed 100% loss on an ended stock with no successor), 0.05% fee plus 0.05% adverse slippage (the price penalty assumed when crossing the bid-ask spread) on each buy and sell, illustrative taxable-account rates of 37% short-term capital gains, 20% long-term capital gains (held more than one year), and 20% on every cash distribution (assuming qualified-dividend treatment), plus the three owner-approved General Electric (GE) to Wabtec (WAB) spin-off accounting rules. Nothing was tuned afterward.

This run is a **re-score on dates already seen** by the July 2026 study ([2026-07-19-insider-cluster-buy-nogo.md](../insider-cluster/2026-07-19-insider-cluster-buy-nogo.md)), whose windows covered 2015-06 through 2026-07 and 2021-01 through 2026-04. It supplies no fresh-date evidence. The July 2026 study's recorded verdict and numbers remain in the historical record and are not replaced or rescored. The raw score output is copied byte-for-byte at [`_registered_score.json`](_registered_score.json) (5,005,919 bytes, SHA-256 `f7de805229970fdc23a59ffd496a920f018777506c317516d7033de660f6ad95`), and the plain-words summary lives at [`evidence/2026-12-17-insider-cluster-filed-time-reading.md`](evidence/2026-12-17-insider-cluster-filed-time-reading.md).

## 2. Quantitative Performance Context

All figures below are verified directly against [`_registered_score.json`](_registered_score.json) (`performance.*` and `input_checks.*`) for `--eval-start 2015-01-02 --eval-end 2024-12-31`, starting with $100,000 in each arm and liquidating all holdings at the final session close with remaining taxes deducted.

### Portfolio performance: insider rule versus SPY

| Accounting basis | Portfolio | CAGR | Final value | Max drawdown | Sharpe | Costs paid | Tax paid |
|---|---|---:|---:|---:|---:|---:|---:|
| After costs and taxes | Insider rule | 7.86% | $212,907.06 | -47.01% | 0.460 | $6,661.08 | $45,277.89 |
| After costs and taxes | SPY buy-and-hold | 10.39% | $268,297.63 | -31.86% | 0.666 | $383.55 | $42,074.41 |
| Before taxes | Insider rule | 9.97% | $258,184.95 | -43.74% | 0.585 | $6,661.08 | $0.00 |
| Before taxes | SPY buy-and-hold | 12.01% | $310,372.03 | -31.43% | 0.776 | $383.55 | $0.00 |
| Before costs and taxes | Insider rule | 10.25% | $264,846.03 | -42.81% | 0.607 | $0.00 | $0.00 |
| Before costs and taxes | SPY buy-and-hold | 12.03% | $310,755.58 | -31.42% | 0.777 | $0.00 | $0.00 |

- **After-cost, after-tax CAGR gap:** -2.53 percentage points a year (`-0.02527349`), versus the registered +0.50 percentage-point hurdle (`required_cagr_gap = 0.005`, `cagr_hurdle_met = false`).
- **Rounded headline summary:** Insider rule 7.86% a year, $212,907 final, -47.0% worst fall, 0.460 Sharpe versus SPY 10.39% a year, $268,298 final, -31.9% worst fall, 0.666 Sharpe; costs $6,661 versus $384; taxes $45,278 versus $42,074.
- **Capital mix and positions:** Over the 2,516 trading sessions, the insider portfolio held an average of 5.86 insider positions (5.8625) alongside SPY, placing 58.9% (58.91%) of invested capital in insider stocks and 41.1% (41.09%) in SPY (idle money sits in SPY). Measured against total account capital including cash and tax reserves, the insider arm averaged 57.96% in insider stocks and 40.48% in SPY, while the SPY benchmark arm averaged 100.0% of invested capital and 94.84% of total account capital in SPY.

### Event funnel, price verification, and execution counts

| Stage in funnel | Count | Details from `_registered_score.json` |
|---|---:|---|
| S&P 500 three-insider clusters in window | 343 | 295 of 343 (86.0%) carry the unverifiable 10b5-1 trading-plan flag |
| Excluded: issuer already held | 126 | Repeat cluster while an existing position in that issuer was still open |
| Excluded: 10-position cap | 54 | All 10 insider slots were already occupied at the scheduled open |
| Excluded: no combined price series | 8 | 5 `CTL` clusters and 3 `BLL` clusters (2 of 124 requested symbols) |
| Excluded: no entry opening price | 2 | 2 `ARNC` clusters with closes in the window but no exact entry open |
| Excluded: hold beyond evaluation end | 7 | Scheduled 126-session exit fell after 2024-12-31 |
| **Possible entries before price verification** | **146** | Across 92 symbols; 0 missing exit closes, 0 early ended-stock exits |
| Cancelled opens: unverified price pair | 26 | 12 no CRSP dated issuer/share-class match, 7 no exact CRSP close, 4 no Yahoo open, 3 uncorroborated restatements (`APD`, `CNX`, `EQT`) |
| **Price- and action-verified decisions** | **120** | Exactly the registered minimum of 120; 0 unresolved exits |
| Skipped for insufficient funding | 2 | `URI` on 2018-10-29 and `ED` on 2023-05-05 (idle SPY and cash short after costs and tax reserves) |
| **Entered insider positions** | **118** | 680 total insider-arm fills (`323` idle-cash SPY buys, `118` SPY entry-funding sales, `118` insider entries, `118` scheduled exits, `1` tax-funding sale, `1` spin-off exit, `1` terminal sale) versus 2 SPY-arm fills |

### Input checks, symbol reconciliation, and GE–Wabtec spin-off accounting

- **124 requested versus 122 loaded price symbols:** `code/insider_score.py` requests `SPY` plus every distinct filing ticker across the 343 S&P 500 clusters (124 symbols total). Combined release 1 loaded 122 symbols. Checking [`_event_coverage.json`](_event_coverage.json) directly confirms that the exact 2 unloaded symbols are **`BLL`** (3 clusters) and **`CTL`** (5 clusters), which account for all 8 `no_combined_series` exclusions in `input_checks.coverage_dispositions`.
- **SPY price reconstruction:** All 2,516 regular sessions were covered with 0 missing opens or closes. Rebuilt as-traded closes reconciled across all 2,515 independent sessions (excluding the 2024-12-31 anchor) within the $0.01 tolerance: median absolute difference $0.0009 ($0.000916), maximum $0.0044 ($0.004353 on 2021-11-24), with 40 State Street cash distributions and 0 splits.
- **GE–Wabtec spin-off execution (`spin_off_exit = 1`):** A spin-off is a corporate action in which a parent company distributes shares of a subsidiary or merged business to its shareholders. The GE insider entry on 2018-11-15 bought 1,425.8952 shares at $8.24 and held them through the 2019-02-26 NYSE ex-date (ratio 0.005371 WAB shares per GE share). Under the three owner-approved rules ([brief](2026-12-12-insider-cluster-filed-time-brief.md#owner-approved-gewabtec-accounting-amendment-2026-12-15)), the account received 7 whole Wabtec (`WAB`) shares (taxed at $78.06 per share = $546.42 in-kind dividend income at 20%, starting tax basis $78.06) and cash in lieu (cash paid instead of a fractional share) for the leftover 0.6585 share on 2019-03-01 at **$72.77 per Wabtec share** ($47.92; the 0.6585 fraction had also been recognized as $51.40 of in-kind dividend income and basis at $78.06 per share on 2019-02-26, so the $47.92 cash left a -$3.48 short-term loss). **The $72.77 fractional-cash rate and 2019-03-01 credit date are a modeled assumption taken from a public brokerage statement report, not a primary exchange-agent disbursement notice.** On 2019-05-20, the 7 whole WAB shares exited alongside GE (`spin_off_exit = 1`) at $64.38 ($450.21 net proceeds versus $546.42 basis, a -$96.21 short-term loss). When the independent WAB insider cluster entered eight days later on 2019-05-28 (189.3584 shares), the tax ledger applied a wash sale (a tax rule that defers a capital loss when the same security is bought back within 30 calendar days), adding the $96.21 disallowed loss to 7 shares of the new WAB lot.

## 3. Actionable Research Directions

No parameter sweep, rescue variant, or re-score of the 2015-01-02 to 2024-12-31 window is proposed. That window is spent, the single registered run is used, and nothing was tuned after seeing returns.

For a separate, newly registered insider-trading study to plausibly produce a different answer (unvalidated; nothing below is queued or authorized without an owner decision), all of the following would have to be true:

1. **Cleaner purchase classification and trading-plan filtering.** Code P mixes open-market and private purchases, and 295 of 343 clusters (86.0%) had unverifiable 10b5-1 trading-plan flags (a 10b5-1 plan is a prearranged schedule that carries less fresh information than discretionary buying). A future test would need filings strictly after the April 2023 mandatory checkbox compliance date (or parsed raw XML footnotes separating open-market from private transactions and routine from opportunistic insiders, as in Cohen, Malloy, and Pomorski, 2012) and resolved multi-owner reporting entities.
2. **A less picked-over stock universe with verifiable execution prices and corporate actions.** Large S&P 500 companies are heavily followed, and the insider rule trailed SPY by 1.78 percentage points a year even before costs and taxes while holding 58.9% of invested capital in those stocks. Any edge would likely need smaller, less covered issuers, which simultaneously raises trading-cost, liquidity, and delisted-payout measurement requirements.
3. **Fresh post-registration dates and verified release timing.** Because 2015-01-02 through 2024-12-31 has now been seen in both July 2026 and December 2026, any distinct insider hypothesis would have to be tested on genuinely unseen post-registration sessions with verified public dissemination clocks for filings near the market open.

## 4. Completed & Closed Research Arcs (Do NOT Re-Propose)

- **Historical July 2026 insider cluster-buying study (preserved as history).** Tested legacy `insider_cluster_buy` over 2015-06 to 2026-07 (Sharpe 0.76 versus SPY 0.77, CAGR 13.7%) and 2021-01 to 2026-04 (Sharpe 0.39 versus SPY 0.58, CAGR 7.6% versus 13.0%), plus a 4-sleeve blend (Sharpe 1.14 to 1.12). Later audits flagged transaction-date timing, duplicate SPY rows, and missing raw artifacts. Its original verdict and numbers remain unchanged in [2026-07-19-insider-cluster-buy-nogo.md](../insider-cluster/2026-07-19-insider-cluster-buy-nogo.md) and the [verdict register](../../VERDICT_REGISTER.md#study-stocks-insider-cluster-buy); they are not replaced by this study.
- **2026-12-17 filed-time S&P 500 code-P three-insider cluster rule (closed, scored once).** Registered on 2026-12-12 with owner-approved price/accounting amendments (2026-12-13, 2026-12-15), cleared 120 of 146 entries and all 213 cash payouts plus the GE–Wabtec spin-off in preflight (`scoring_runs = 0`), then ran once at `fe581f0b` (`scoring_runs = 1`). Result: **did not beat SPY after costs and taxes, by 2.53 percentage points a year, on 2015-01-02 to 2024-12-31** (7.86% versus 10.39% CAGR; -47.0% versus -31.9% worst fall; 0.460 versus 0.666 Sharpe; hurdle +0.50 points not met). Do not re-score this window or tune hold length, cap, or cluster count on these dates.

## 5. Operational Roadmap: Recommended First Action

**Close and archive `stock-signals/insider-cluster-filed-time` with no production or paper-trading change.**

The production paper trader and its cron remain stopped; no live or paper orders were sent, no database writes occurred, and the taxable-only account policy is unchanged. Prior code and input checks are recorded in [`_event_coverage.json`](_event_coverage.json), [`_stock_price_gap_recovery.json`](_stock_price_gap_recovery.json), [`evidence/stock_spin_offs.json`](evidence/stock_spin_offs.json), and [`evidence/2026-12-15-insider-ge-wabtec-preflight.md`](evidence/2026-12-15-insider-ge-wabtec-preflight.md).

### Provenance and pinned artifact fingerprints

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| [`_registered_score.json`](_registered_score.json) (copied byte-for-byte from `/media/thesix/ggTrader-data/insider-registered-score-2026-12-17/stock_registered_score.json`) | 5,005,919 | `f7de805229970fdc23a59ffd496a920f018777506c317516d7033de660f6ad95` |
| [`_event_coverage.json`](_event_coverage.json) | 511,437 | `b55d151657d12ee13d0090b5c1fbc19fe9162f81030906b3e85a7bc655bff7af` |
| [`_stock_price_gap_recovery.json`](_stock_price_gap_recovery.json) | 722,136 | `96b92c886dc361224257f1eec69d0c2c780bb5c83b32c1088798e3b74ce7cc77` |
| [`evidence/stock_spin_offs.json`](evidence/stock_spin_offs.json) | 2,949 | `1fcb11d88f1dcec269929f5ec9cef2077f0cc161ad14bb3aae6f32f3df2ee0b6` |
| `data/external/a23_inputs/SPY.csv` | 247,717 | `83c63d73d2d2e5b17bd4a2d484248175ff71a282c501a6eef6ead72b9bd6264d` |
| `/home/flynn/ggTrader/data/b5_option_a/prospective-b5-2026-12-11/issuer/ssga-8a040bab43d2.xlsx` | 588,252 | `8a040bab43d28f3207ef5d9d9af67483909800e17766201f548e9f9aa8e571c6` |
| `/media/thesix/ggTrader-data/insider-cash-accounting-followup-2026-12-15/stock_accounting_actions_followup.json` | 129,278 | `4f641a4720fd30eda93f56f3379d1a2f1d195b44fccfa1331181076e67e2a390` |

**Review disclosure:** The scorer ran on clean commit `fe581f0be1f6672419d07619b54b612ee8d06c92` (`checked_utc = 2026-12-17T16:39:30.916663+00:00`, `uv.lock` SHA-256 `ccc50b23c38e97ef46b31a6ada23de5c0d054cea58e2ce0173a09c1be8409753`, Python `3.12.13`). Earlier score-book spin-off code had one independent review before merge; all figure checks, reports, reading edition, and documentation updates in this closure are **self-review** and require independent review before merge to `main`.

## 6. Contrarian Evaluation & Parked Research

### Key limitations of this evidence

1. **Coverage narrowing (146 of 343 clusters; 120 of 146 verified prices; 118 entered).** Only 146 of 343 S&P 500 clusters were eligible before price verification (126 issuer repeats, 54 position-cap blocks, 8 missing combined series for `BLL` and `CTL`, 2 missing `ARNC` opens, 7 holds extending past 2024-12-31). Price verification cleared exactly 120 of 146 — zero margin above the 120-entry minimum — cancelling 26 opens whose as-traded prices or historical share adjustments could not be independently verified. Two more verified entries (`URI` and `ED`) were skipped for insufficient funding, leaving 118 realized trades.
2. **Unverifiable trading-plan flags.** 295 of 343 clusters (86.0%) relied on at least one filing with a null or pre-April-2023 false 10b5-1 flag, because the historical loader stored absent checkboxes as false before the April 1, 2023 SEC checkbox requirement.
3. **Filing acceptance is a proxy for public release.** SEC publication commonly follows acceptance by one to three minutes without a guaranteed bound. Four of 146 possible entries (2.74%) and 3 of 118 entered trades (2.54%: `SYF` 119 seconds, `RTX` 843 seconds, and `GE` 1,549 seconds before the opening bell) fell within 30 minutes of the open without event-level dissemination proof.
4. **Code-P mixture and single reporting owner.** Form 4 code P combines open-market and private purchases, and the database retains only the first reporting owner per filing without resolving related entities (such as trusts or partnerships controlled by one person).
5. **Modeled Wabtec fractional-cash assumption.** The GE spin-off row (`spin_off_exit = 1`) used $72.77 per WAB share paid on 2019-03-01 for the 0.6585 fractional share ($47.92 cash), which is a modeled assumption rather than an exchange-agent notice. Because the total fractional cash is under $50 on a $100,000-starting portfolio, this assumption cannot explain the $55,390.57 ending-wealth shortfall.
6. **Illustrative tax assumptions.** Every cash distribution in both arms was taxed at a flat 20% qualified-dividend rate without verifying issuer-level tax classifications, and capital gains used illustrative 37% short-term and 20% long-term brackets.
7. **Seen dates and single scored run.** All dates overlap the July 2026 study; this score does not provide fresh-date confirmation, and the single registered run is now consumed with zero post-run tuning.

### Strongest contrarian question

*Could the 26 price-cancelled entries or the 180 cap-and-repeat exclusions have hidden a real edge that would have turned a -2.53 percentage-point annual shortfall into a +0.50-point lead?*

Honest assessment: the excluded entries are a genuine bound on certainty, especially where missing CRSP issuer links or uncorroborated corporate-action restatements (3 names) remove real historical trades. However, the 118 entered positions averaged 58.9% of invested capital across ten years, trailed SPY by 1.78 percentage points a year even before trading costs and taxes, and experienced a drawdown 15.15 percentage points deeper than SPY (-47.01% versus -31.86%). Turning a -2.53 percentage-point annual deficit and $55,390.57 wealth shortfall into a +0.50-point win would require the 26 cancelled entries to have outperformed the 118 realized entries by an implausibly large margin. The data limits are preserved honestly without rescored rescues, and this study is closed.

### Parked Direction: Post-2023 Opportunistic Insider Open-Market Filings

Any future revisit stays parked until a separate hypothesis specifies raw XML parsing of open-market versus private code-P trades, post-April-2023 mandatory 10b5-1 checkbox filtering, resolved reporting-owner entities, verified opening-bell release times, and genuinely unseen post-registration dates under an explicit owner decision.
