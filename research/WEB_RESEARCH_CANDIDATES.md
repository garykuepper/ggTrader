# Web-Sourced Strategy Candidates (Backlog)

This file accumulates. Unlike `RESEARCH_SNAPSHOT.md` and the prompt files, which are regenerated on each run, it is a running backlog of externally sourced ideas that haven't been triaged or tested yet. Nothing gets deleted on a "regenerate" pass. Each numbered entry has a heading and a short status card here. The rest of the entry sits in its own idea file under `research/candidates/`, and the card links to it. A resolved entry stays as history, with its status on the card (see the status legend below).

**Entry codes.** Headings from the later batches start with a letter and a number, such as A1 or B10. The letter is the group. The number keeps counting through all batches, so each code names one entry and none repeats. Each letter has a short title:

- A, Replicate: a strategy from a paper or the web that we might copy and test.
- B, Overlay: a risk or exposure idea. Most are rules that change how much we hold, or when, on top of a base holding such as SPY.
- C, Method: a way to build or test a portfolio, including data pipelines and screening tools. It is not a single signal.
- D, Long shot: ideas we parked. They are cheap to disprove and not a priority. They sit in unnumbered lists at the end of each batch and are not in the contents list.

The first batch (2026-07-16) has no letters, only the numbers 1 to 14.

## Candidates at a glance

Candidates are ordered by audit priority, then ID. Each link opens its card and full entry. Run `python scripts/candidate_contents.py --write` after changes.

**67 candidates:** 16 resolved, 46 untriaged, 2 infeasible, 2 built, 1 parked.

| Candidate | Current status | Type | Priority | Audit disposition | Next action |
| --- | --- | --- | --- | --- | --- |
| [B5. Volatility-managed SPY holding](#b5-volatility-managed-spy-holding-inverse-realized-variance-capped-10x) | untriaged | overlay | high | blocked | Verify the 273-close SPY calibration inputs, dated SPY/BIL prices and actions, and the bill proxy release manifest before accepting execution and accounting and seeking separate registration. |
| [C8. Realistic LETF simulation and after-tax accounting standard](#c8-realistic-letf-simulation-and-after-tax-accounting-standard-method) | built, blocked on live data | method | high | method to apply elsewhere | Before a selected A23/A24/B13 brief uses an accounting engine, identify that engine and independently audit its year-level tax/payment event order; specify feasible fill timing and an exposure-matched benchmark. |
| [2. Analyst estimate-revision momentum](#2-analyst-estimate-revision-momentum-sue--earnings-revision-breadth) | untriaged | strategy | medium | needs investigation | Check whether a free dated-snapshot source records actual availability and coverage before specifying a prospective study. |
| [7. Anomaly-Driven Demand](#7-anomaly-driven-demand-add--factor-crowding-rebalancing-pressure--infeasible-checked-2026-07-18) | infeasible, checked 2026-07-18 | strategy | medium | needs investigation | Measure predictor-to-release PERMNO and date coverage and determine whether direct PERMNO historical research is viable. |
| [8. Retail-attention-conditioned factor anomalies](#8-retail-attention-conditioned-factor-anomalies--built-blocked-on-live-data-2026-07-19) | built, blocked on live data | strategy | medium | blocked | Investigate permitted, reproducible point-in-time attention data and whether the documented Google Trends access block has cleared without circumventing it. |
| [9. Congressional trade disclosures](#9-congressional-stock-act-trade-disclosures--resolved-no-go-2026-07-19) | resolved 2026-07-19 | strategy | medium | needs investigation | Investigate dated committee-leadership and sector mappings for a distinct, pre-specified subgroup without reusing the full-feed verdict as its evidence. |
| [A2. Commodity carry](#a2-commodity-carry-standalone) | untriaged | strategy | medium | needs investigation | Inventory free dated adjacent-contract histories and ETF proxy tracking before choosing a carry rule. |
| [A6. ETF-implied FX expectations](#a6-etf-implied-fx-expectations-hedgeunhedged-flow-signal) | untriaged | overlay | medium | needs investigation | Read Bräuer's original results and sample sections to resolve the disputed direction of forecasting. |
| [A7. Pre-FOMC long-Treasury drift](#a7-pre-fomc-long-treasury-drift--resolved-no-go-2026-07-20) | resolved 2026-07-20 | strategy | medium | needs investigation | Reconcile the corrected event-day timing, cost assumptions and exact provenance before proposing any new event window. |
| [A8. Headline/LLM sentiment on small/mid-cap equities](#a8-headlinellm-sentiment-on-smallmid-cap-equities--resolved-no-go-2026-07-24) | resolved 2026-07-24 | strategy | medium | needs investigation | Assess point-in-time headline coverage and model contamination for a representative historical universe before proposing a new pilot. |
| [A11. Pre-Treasury-Refunding-Announcement long TLT](#a11-pre-treasury-refunding-announcement-long-tlt) | untriaged | strategy | medium | needs investigation | Build and verify a dated announcement calendar and establish a realistic funding benchmark before proposing a study. |
| [A12. Month-end equity-vs-bond rebalancing-flow tilt](#a12-month-end-equity-vs-bond-rebalancing-flow-tilt-spy--ief) | untriaged | strategy | medium | needs investigation | Specify the distinct two-way calendar and averaged-threshold rules and reconcile them with A10 before considering a test. |
| [A13. Factor momentum across smart-beta ETFs](#a13-factor-momentum-across-smart-beta-etfs) | untriaged | strategy | medium | needs investigation | Inventory point-in-time fund histories and specify a fixed ranking rule and passive-factor benchmarks. |
| [A18. Commodity hedging-pressure rotation](#a18-commodity-hedging-pressure-rotation-cftc-commitments-of-traders) | untriaged | strategy | medium | needs investigation | Map Friday-release CFTC histories to a point-in-time, survivorship-aware ETF universe and document contract mismatches. |
| [A21. Dollar carry timing via UUP/UDN](#a21-dollar-carry-timing-via-uupudn) | untriaged | strategy | medium | needs investigation | Audit available historical rate vintages and tradable fund data for the USDU-or-bills variant. |
| [A23. Static fractional leverage: SPY + SSO at ~1.3–1.5x with band rebalancing](#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing) | resolved 2026-09-30 | strategy | medium | retain existing conclusion | Carry the funding and century-stress trade-off between 30% and 15% SSO to the owner’s 2027-09-30 allocation review. |
| [A24. Core-satellite slow trend on the leverage sleeve only](#a24-core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state--spy-not-cash) | resolved 2026-09-30 | overlay | medium | retain existing conclusion | Preserve the return-improvement NO-GO and document any future drawdown study against exposure-matched static holdings. |
| [B1. Stablecoin stress signal](#b1-stablecoin-stress-signal) | untriaged | overlay | medium | blocked | Revisit historical depeg coverage and a fixed risk rule only if the owner reopens parked crypto research. |
| [B7. Excess Bond Premium intermediary-risk overlay](#b7-excess-bond-premium-ebp-intermediary-risk-overlay) | untriaged | overlay | medium | blocked | Locate free dated historical EBP vintages and their publication times; current revised history alone cannot establish point-in-time signals. |
| [B8. Stock–bond correlation-regime duration overlay](#b8-stockbond-correlation-regime-duration-overlay) | untriaged | overlay | medium | needs investigation | Document historical fund coverage and define a fixed correlation rule against the selected future 80/20 parity book. |
| [B12. Credit/financial-conditions exposure scaler](#b12-creditfinancial-conditions-exposure-scaler-anfci-or-hy-oas) | untriaged | overlay | medium | needs investigation | Verify dated ANFCI vintages and release timing, then specify an incremental comparison with B5 on common dates. |
| [B14. Crypto-carry crash-risk trim (crypto)](#b14-crypto-carry-futures-basis-crash-risk-trim-crypto) | untriaged | overlay | medium | blocked | If crypto is reopened, verify contract-level futures and spot timestamps and research-download terms before designing a frozen trim. |
| [C4. Post-publication, exposure-adjusted harness for calendar sleeves](#c4-post-publication-exposure-adjusted-harness-for-calendar-sleeves) | untriaged | method | medium | method to apply elsewhere | Add exposure-matched, after-tax and post-publication comparisons to any A10–A12 or A14 study brief. |
| [C5. Simple-first correlation-forecast benchmark](#c5-simple-first-correlation-forecast-benchmark) | untriaged | method | medium | method to apply elsewhere | Specify a rolling or exponentially weighted baseline in a B8 forecast evaluation brief. |
| [C7. Slow-signal, large-tick prior for any trend or timing idea](#c7-slow-signal-large-tick-prior-for-any-trend-or-timing-idea) | untriaged | method | medium | method to apply elsewhere | Include the futures-to-ETF transfer limitation and slow-signal baseline in any cross-asset trend brief. |
| [1. Insider cluster-buying signal](#1-insider-cluster-buying-signal-sec-form-4--resolved-no-go-2026-07-19) | resolved 2026-07-19 | strategy | low | retain existing conclusion | Keep this study parked under the owner direction; any later separately specified variant needs verified dates, costs, taxes and filing availability. |
| [3. Hard-to-borrow / short-interest signal](#3-hard-to-borrow--short-interest-signal--resolved-no-go-2026-07-17-free-data-cut) | resolved 2026-07-17 | strategy | low | retain existing conclusion | Preserve the free-proxy verdict and check free, point-in-time borrow-fee availability before proposing a distinct version. |
| [4. Crypto perpetual-futures funding-rate carry](#4-crypto-perpetual-futures-funding-rate-carry-delta-neutral--infeasible-for-honest-wfo-checked-2026-07-20) | infeasible, checked 2026-07-20 | strategy | low | blocked | Keep crypto parked; if the owner reopens crypto research, check sufficiently deep funding and execution history for an accessible U.S. venue before proposing a carry test. |
| [5. Informed liquidity-supplying short sellers](#5-informed-liquidity-supplying-short-sellers-stealthy-shorts--resolved-no-go-2026-07-19) | resolved 2026-07-19 | strategy | low | retain existing conclusion | Keep the failed aggregate-volume proxy separate from the paper's trade-classified signal and investigate free classified data only if a credible source appears. |
| [6. Form 144 vs. Form 4 "reporting inversion"](#6-form-144-vs-form-4-reporting-inversion-insider-non-execution--low-priority) | untriaged | strategy | low | needs investigation | Check for an independent replication reporting a tradeable effect before building an event dataset. |
| [10. DeFi/tokenized-equity 24/7 arbitrage](#10-defitokenized-equity-247-arbitrage--unverified-most-speculative-no-source-located) | untriaged | strategy | low | needs investigation | Find a credible primary source and an accessible instrument with independently verifiable prices before considering a test. |
| [11. MAX effect / lottery-demand anomaly](#11-max-effect--lottery-demand-anomaly-avoid-or-fade-high-max-stocks--resolved-no-go-2026-07-17) | resolved 2026-07-17 | strategy | low | retain existing conclusion | Preserve the standalone and correlation findings, and retrieve original data if assessing a specifically different filter. |
| [12. Post-earnings-announcement drift, lower-coverage names only](#12-post-earnings-announcement-drift-pead-lower-coverage-names-only--resolved-no-go-2026-07-17) | resolved 2026-07-17 | strategy | low | retain existing conclusion | Keep this study parked under the owner direction; any later distinct hypothesis needs verified point-in-time surprise and analyst-coverage data. |
| [13. S&P 500 index-reconstitution deletion overshoot](#13-sp-500-index-reconstitution-deletion-overshoot-fade-the-deletion--resolved-no-go-2026-07-17) | resolved 2026-07-17 | strategy | low | retain existing conclusion | Preserve both the severe drawdown and gross event-study result, and verify end dates and loss assumptions in source artifacts. |
| [14. Option-implied volatility skew as a return predictor](#14-option-implied-volatility-skew-as-a-return-predictor--resolved-infeasible-2026-07-19) | resolved, infeasible 2026-07-19 | strategy | low | blocked | Check for a free dated historical chain and contract-listing source before any implementation effort. |
| [A1. Dynamic FX hedge overlay](#a1-dynamic-fx-hedge-overlay-carry--value--trend--resolved-no-go-2026-07-20) | resolved 2026-07-20 | overlay | low | retain existing conclusion | Document point-in-time vintage and after-tax limits before reconsidering the ETF hedge approximation. |
| [A3. Commodity medium-term trend](#a3-commodity-medium-term-trend--resolved-no-go-2026-07-20) | resolved 2026-07-20 | strategy | low | retain existing conclusion | Preserve the 14-fund result and check closed-fund coverage before any materially different commodity trend proposal. |
| [A4. Short-term futures-basis reversal](#a4-short-term-futures-basis-reversal) | untriaged | strategy | low | blocked | Identify free point-in-time adjacent-contract histories and executable futures access before designing a reversal test. |
| [A5. Treasury term-structure factors](#a5-treasury-term-structure-factors--resolved-no-go-2026-07-20) | resolved 2026-07-20 | strategy | low | retain existing conclusion | Retain the three-ETF approximation verdict and inventory free instrument data before considering the distinct four-factor model. |
| [A9. Direct CIP/cross-currency basis trading](#a9-direct-cipcross-currency-basis-trading) | untriaged | strategy | low | blocked | Document available forwards, funding, collateral and free historical basis data before assessing direct implementation. |
| [A10. Month-end Treasury duration sleeve](#a10-month-end-treasury-duration-sleeve-ieftlt-last-3-trading-days) | resolved 2026-09-24 | strategy | low | retain existing conclusion | Preserve the NO-GO and document any proposed cash-funded construction as a separate allocation question. |
| [A14. Turn-of-month equity/T-bill rotation](#a14-turn-of-month-equityt-bill-rotation-institutional-rebalancing) | untriaged | strategy | low | retain existing conclusion | Preserve the weak screen and investigate a materially different, independently specified construction only if new evidence justifies it. |
| [A15. Bitcoin upside-vs-downside semivolatility timing](#a15-bitcoin-upside-vs-downside-semivolatility-timing-crypto--see-scope-note) | untriaged | overlay | low | blocked | Keep crypto parked and verify the paper's capped specification and statistics if the owner reopens crypto research. |
| [A16. Bitcoin time-series momentum](#a16-bitcoin-time-series-momentum-crypto--see-scope-note) | untriaged | strategy | low | blocked | Keep crypto parked and inventory existing BTC evidence and source samples if the owner reopens crypto research. |
| [A17. ENSO-conditioned soft-commodity allocation](#a17-enso-conditioned-soft-commodity-allocation) | untriaged | strategy | low | needs investigation | Map point-in-time NOAA vintages and available retail instruments to the paper's contracts before proposing any replication. |
| [A19. Emerging-market country equity-premium forecast combination](#a19-emerging-market-country-equity-premium-forecast-combination) | untriaged | strategy | low | needs investigation | Inventory free vintage-dated predictors and country ETF histories before defining a rule. |
| [A20. Commodity basis-momentum rotation](#a20-commodity-basis-momentum-rotation) | untriaged | strategy | low | blocked | Identify a free, dated, contract-level settlement archive covering both maturities and roll rules before proposing a test. |
| [A22. Cross-sectional crypto momentum](#a22-cross-sectional-crypto-momentum-crypto--see-scope-note) | untriaged | strategy | low | blocked | Keep the owner-parked crypto work blocked and document a survivorship-aware coin universe if that scope changes. |
| [A25. Investor-attention shock timing (crypto)](#a25-investor-attention-shock-timing-btc-longflat-weekly-crypto) | untriaged | strategy | low | blocked | Keep crypto parked and, if reopened, check a timestamped attention series against BTC momentum before specifying a trade. |
| [A26. Crypto value tilt: active addresses to market cap (crypto)](#a26-crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto) | untriaged | strategy | low | blocked | Keep crypto parked and assess dated multi-chain snapshots and delisted-coin coverage if that scope changes. |
| [A27. Lagged spot-ETF flow persistence (crypto)](#a27-lagged-spot-etf-flow-persistence-crypto) | parked | overlay | low | blocked | Keep crypto parked and investigate a timestamped flow archive only if the owner reopens the scope. |
| [B2. FOMC country-ETF price discovery](#b2-fomc-country-etf-price-discovery) | untriaged | strategy | low | needs investigation | Establish free historical surprise timestamps and intraday ETF coverage before framing two separate entry hypotheses. |
| [B3. Bond ETF stale-NAV/fair-value dislocations](#b3-bond-etf-stale-navfair-value-dislocations) | untriaged | strategy | low | needs investigation | Identify a free point-in-time source for historical bond trades and independent fund fair values. |
| [B4. Crypto volatility-premium regime indicator](#b4-crypto-volatility-premium-regime-indicator) | untriaged | overlay | low | blocked | Investigate option history and venue access only if the owner reopens parked crypto research. |
| [B6. VIX/VIX3M term-structure sizing of the index holding](#b6-vixvix3m-term-structure-sizing-of-the-index-holding) | untriaged | overlay | low | needs investigation | Check free historical VIX3M publication timing and examine whether a distinct risk hypothesis remains after B5. |
| [B9. Bitcoin/equity shared-risk budget](#b9-bitcoinequity-shared-risk-budget-crypto--see-scope-note) | untriaged | overlay | low | blocked | If the owner reopens crypto and a Bitcoin sleeve exists, specify the shared-risk budget and verify matched daily data and timestamps. |
| [B10. Extreme-greed Bitcoin de-risking](#b10-extreme-greed-bitcoin-de-risking-crypto--see-scope-note) | untriaged | overlay | low | blocked | If crypto is reopened, verify the index's point-in-time history and original paper's sample and exit rule before defining a trim. |
| [B11. Stablecoin-liquidity crypto risk scaler](#b11-stablecoin-liquidity-crypto-risk-scaler-crypto--see-scope-note) | untriaged | overlay | low | blocked | If crypto is reopened, verify source data vintages and reproduce the paper's exact sample and benchmark definitions before specifying the capped rule. |
| [B13. Drawdown-controlled de-leveraging of the leverage sleeve](#b13-drawdown-controlled-de-leveraging-grossmanzhou--cppi-style-of-the-leverage-sleeve) | untriaged | overlay | low | needs investigation | Define a floor, execution and same-average-exposure comparator under C8 before considering an A23-dependent study. |
| [B15. Stablecoin net-issuance regime / contraction de-risk flag (crypto)](#b15-stablecoin-net-issuance-regime--contraction-de-risk-flag-crypto) | untriaged | overlay | low | blocked | If crypto is reopened, inventory point-in-time USDT/USDC chain coverage and verify the competing issuance studies before designing the flag. |
| [C1. Investment Base Pairs](#c1-investment-base-pairs) | untriaged | method | low | needs investigation | Inspect the source sample, portfolio and selection rules and identify a feasible ETF adaptation before designing a test. |
| [C2. QuantEvolve-style automated strategy discovery](#c2-quantevolve-style-automated-strategy-discovery) | untriaged | method | low | needs investigation | Review the source and estimate a capped, logged search protocol before any infrastructure is proposed. |
| [C3. Hierarchical Risk Parity allocation across sleeves](#c3-hierarchical-risk-parity-hrp-allocation-across-sleeves) | untriaged | method | low | method to apply elsewhere | Revisit a simple equal-weight and inverse-volatility comparison if multiple distinct non-equity sleeves become available. |
| [C6. Treasury complexity-factor diagnostic](#c6-treasury-complexity-factor-diagnostic) | untriaged | method | low | method to apply elsewhere | Establish free point-in-time Treasury cross-section coverage if a duration sleeve is proposed. |
| [C9. Spot-coin tax-loss harvesting without wash-sale disallowance (crypto)](#c9-spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics) | untriaged | method | low | blocked | If a BTC allocation is considered, obtain current tax-adviser guidance on same-day spot repurchases and economic substance before proposing real use. |
| [C10. Wide-band rebalanced BTC sleeve against SPY (crypto)](#c10-wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto) | untriaged | strategy | low | blocked | Keep crypto parked; if the owner reopens crypto research, define an exploratory comparison against unrebalanced BTC/SPY and SPY after costs and taxes. |
| [C11. Point-in-time on-chain series from a local full node (crypto)](#c11-point-in-time-on-chain-series-from-a-local-full-node-method-crypto) | untriaged | method | low | blocked | Keep crypto parked; if the owner reopens crypto research, inspect the Zenodo archive and documentation for as-of timestamps, revisions and coverage before considering a node build. |

## How this file gets updated

1. Run `research/prompts/web-strategy-research-prompt.md` with the Encom `research` command, or paste it into an outside web-research tool such as Google Gemini.
2. Paste the results into a session with the repo.
3. Ask to "merge these into the web research candidates". The `research-prompts` skill compares each pasted idea with the existing entries by mechanism (the way the signal earns money), not by name, and reads each entry's status from its card. It skips ideas that duplicate an existing entry.
4. Check the merge. Each new idea appears in the newest batch section as a heading and a card, and as a new idea file under `research/candidates/`. The skill names the file with `idea_file_name` from `scripts/candidate_contents.py`, and the card's `Full entry` line links to it. The card's lines run in this order: the status line, `Idea`, `How it works`, `Evidence`, `Data`, `Next`, `Full entry`.
5. Refresh the contents list at the top with `python scripts/candidate_contents.py --write`. A test fails if the list is stale.
6. Pick a candidate to build. The `research-prompts` skill scaffolds the study and writes its brief from the card, the Details section of the idea file and its Original status section, if present. The template `research/prompts/local-implementation-prompt-TEMPLATE.md` stays untouched. Add one concrete research step to `docs/next_steps.md` and to the plan in `docs/phases/find-ideas.md`. Then set the first line of the card to `- [ ] Status: queued; <note>`, with a link to the brief in the note. After every change to a card's first line, run `python scripts/candidate_contents.py --write`.
7. Start the walk-forward run. Set the first line of the card to `- [ ] Status: testing`, then run `python scripts/candidate_contents.py --write`.
8. Finish the test on held-out data. Set the first line of the card to `- [x] Status: resolved YYYY-MM-DD`, with the box ticked. Run `python scripts/candidate_contents.py --write`. Write the outcome in plain words in the idea file, for example "did not beat SPY after costs and taxes, by this much, on these dates", with a link to the report at `research/<category>/<study>/<YYYY-MM-DD>-<slug>.md`. The next `research-snapshot` skill run picks the result up into the roster in `RESEARCH_SNAPSHOT.md`. Keep the resolved entry in this file as history.
9. Verify the result. Run `python scripts/candidate_contents.py --check` and confirm that it exits with code 0. Run `scripts/run_tests.sh tests/test_candidate_contents.py -q` and confirm that it passes. The script `scripts/check_candidate_rewrite.py` was a one-time check for the 2026-11-30 restructure. It compares the file with the pre-restructure commit, so skip it for new entries and results.

## Status legend

The first line of each card holds one of these labels. Spell them exactly as written:

- `untriaged`: found, not yet evaluated.
- `queued`: picked, with the implementation scheduled.
- `testing`: the walk-forward test (a test on rolling held-out periods) is running.
- `resolved`: the result landed and is stated in plain words, with a link to the report. The entry stays as history.
- `resolved, infeasible`: closed because the test cannot be run honestly. The reason is stated.
- `infeasible, checked`: checked on the date given and found impossible to test with the data available. The entry stays open for a later look.
- `built, blocked on live data`: the code exists, and the test waits for data that is still accumulating or cannot yet be retrieved.
- `parked`: set aside on purpose, with the reason on the card.

A ticked box means `resolved` or `resolved, infeasible`. Every other label has an empty box.

---

## 2026-07-16 batch — Novel Strategy Candidates (non-technical signal categories)

Source: web-research pass scoped to signals/market-structures genuinely
different from price-action/technical timing of large-cap U.S. equities
(the technical-signal category was already exhausted, see project memory
`project_edge_search_2026-06-08`). Full report: 14 candidates, ranked
roughly by promise × retail feasibility. Went through two verification
rounds (an initial primary-source check, then an independent LLM fact-check
that was itself spot-checked against primary sources). Net effect of the
verification chain: two stats in the original submission were corrected
(a momentum-alpha figure and a crypto-carry yield figure, both inflated),
one paper's scope was narrowed (Asquith-Pathak-Ritter does not directly
study borrow fees/utilization), and one candidate (#6) was downgraded after
pulling its actual results table showed a statistically-significant but
economically-zero effect (mean 0.00%). One candidate (#10) has no located
source at all and is a placeholder only. Take verification status per
entry as current best-effort, not a guarantee; the report itself flags
that fact-check chains can compound errors as easily as catch them.

Status: `untriaged` for all 14. Recommended triage order per the
report's own priority tiers (see table below): first wave #1, #2, #7 (and
the free-data-only version of #3); second wave #4, #5, #11; third wave #8,
#9, #12, #13, #14; do-not-build-yet #10 (no source located).

Cross-reference note: 3 of these 14 overlap in mechanism with
`RESEARCH_SNAPSHOT.md` §6's internally-derived candidates, #4 (crypto
carry) ↔ internal Rank 4, #12 (PEAD) ↔ internal Rank 2, #14 (options IV
skew) ↔ internal Rank 3. Each overlapping entry below is annotated inline;
treat this file's version as the more detailed one (real citations,
verified/corrected effect sizes, decay warnings) when starting work; don't
restart from the thinner internal write-up. §6's Rank 1 (market-neutral
pairs/stat-arb) has no counterpart in this batch and is already
mid-investigation outside either list (untracked `pairs_stat_arb.py` +
`pairs_stat_arb_research.py`, per project memory: signals long-only, shorts
unverified, pairwise-correlation missing).

### 1. Insider cluster-buying signal (SEC Form 4) — RESOLVED, NO-GO (2026-07-19)
- [x] Status: resolved 2026-07-19
- Idea: A cluster of insider purchases may signal shared confidence in a company's prospects.
- How it works: Use Form 4 to find stocks where 3+ distinct insiders report open-market purchases under code P within about 2 weeks. Exclude 10b5-1 transactions, option exercises and grants. Buy those stocks as a basket and hold for 6 months to a year.
- Evidence: Our result: the long-window Sharpe, return relative to volatility, was 0.76, near SPY, and correlation with the deployed core was 0.382. On the deployed blend's 2021-2026 dates, the standalone Sharpe was 0.39 versus SPY at 0.58. With the candidate, the blend's Sharpe fell from 1.14 to 1.12 and its maximum drawdown widened from -5.39% to -5.45%. Paper (Cohen, Malloy and Pomorski, 2012): excess return was concentrated in opportunistic insider trades.
- Data: Free SEC EDGAR Form 4 XML. The rate-limited backfill yielded 833,158 transaction rows for 764 SP500 symbols since 2015.
- Next: Reuse the Form 4 pipeline and backfill for future insider-transaction work, such as the parked candidate #6.
- Full entry: [research/candidates/insider-cluster-buying-signal-sec-form-4.md](candidates/insider-cluster-buying-signal-sec-form-4.md)

### 2. Analyst estimate-revision momentum (SUE / earnings-revision breadth)
- [ ] Status: untriaged
- Idea: Stocks whose earnings forecasts are being raised may keep outperforming.
- How it works: Each month, rank stocks by the direction of revisions to forecasts of earnings per share and how widespread those revisions were over the past one to three months. Buy the highest tenth and short or avoid the lowest tenth.
- Evidence: Our result: the checks covered data availability, archive metadata and code. No study was started, and no estimate values or returns were examined. Paper (Givoly and Lakonishok, 1979 and Stickel, 1991): none stated.
- Data: Free sources can support a test as new estimates arrive. An extensive historical test would need paid consensus estimates.
- Next: Retain dated snapshots before a forward study. The two audited EPS files have only one or two observation dates and no verified release times.
- Full entry: [research/candidates/analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md](candidates/analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md)

### 3. Hard-to-borrow / short-interest signal — RESOLVED, NO-GO (2026-07-17, free-data cut)
- [x] Status: resolved 2026-07-17
- Idea: A stock may underperform when borrowing its shares gets harder and more expensive.
- How it works: Watch for stocks that become hard to borrow as fees rise. Underweight, avoid or short those stocks. The free-data version uses FINRA short-interest reports twice a month.
- Evidence: Our result: out-of-sample Sharpe, return relative to volatility, was 0.27 versus SPY at 0.61. Walk-forward efficiency, how much of the tuning result survives on held-out data, was 0.11, below the 0.50 floor. The regime halt, a switch to defensive settings, applied in 16/20 folds, or rounds of tuning and testing. The result indicated noise and overfitting, a fit to historical patterns that failed to hold up on fresh data. Only the free twice-monthly short-interest version was tested. The paid borrow-fee and utilization version remains untested. Paper (Asquith, Pathak and Ritter, JFE 2005): underperformance was 215 basis points per month with equal weights. The value-weighted result of 39 basis points per month was statistically insignificant. The paper uses short interest and institutional ownership, not borrowing fees or utilization directly. Verdad Capital's "Costly Shorts" (2024) is the primary source for the idea. The effect was concentrated in small and illiquid stocks, which limits what the result says about large and midsize companies.
- Data: The Financial Industry Regulatory Authority (FINRA) reports free short interest, the number of shares sold short and still outstanding, twice a month. The first feasible version uses those data. Real-time borrow fees and utilization require paid data.
- Next: Use `discover_settlement_dates()` in future FINRA short-interest work. Check paid-data feasibility before engineering the paid version.
- Full entry: [research/candidates/hard-to-borrow-short-interest-signal.md](candidates/hard-to-borrow-short-interest-signal.md)

### 4. Crypto perpetual-futures funding-rate carry (delta-neutral) — INFEASIBLE for honest WFO (checked 2026-07-20)
- [ ] Status: infeasible, checked 2026-07-20
- Idea: Opposite positions can earn funding without a bet on crypto price direction.
- How it works: Wait for elevated funding over several periods. Do not enter on a single reading. Buy spot crypto and short a perpetual futures contract, or reverse the positions.
- Evidence: Our result: the 2026-07-20 check found no Binance.US perpetual futures and about 1 year of Kraken funding history, too short for any meaningful walk-forward optimization. The 2026-10-25 check found Binance.com funding history from 2020-01 for signal use. Paper (Schmeling, Schrimpf and Todorov, BIS WP 1087): annualized carry reached 40–60% and varied widely. The 2025 follow-up (arXiv 2510.14435) found annualized Sharpe fell from 6.45 over 2020–2025 to 4.06 from 2024 and turned negative in 2025.
- Data: Free Kraken history yielded 8,912 hourly records. Free Binance.com dumps have older records, with trading unavailable to U.S. persons. CoinAPI charges and reaches back only to about 2021.
- Next: Wait for much longer free data or a paid-data decision for the trade. The Binance.com history can support funding as a signal.
- Full entry: [research/candidates/crypto-perpetual-futures-funding-rate-carry-delta-neutral.md](candidates/crypto-perpetual-futures-funding-rate-carry-delta-neutral.md)

### 5. Informed liquidity-supplying short sellers ("stealthy shorts") — RESOLVED, NO-GO (2026-07-19)
- [x] Status: resolved 2026-07-19
- Idea: How short sellers execute orders may reveal which stocks informed traders expect to fall.
- How it works: Separate daily short sales that supply liquidity from those that demand it. Rank stocks by the volume of short sales that supply liquidity. Short the highest fifth and buy the lowest fifth for about a month.
- Evidence: Our result: the free-data test used total short volume. Out-of-sample Sharpe, return relative to volatility on held-out data, was 0.21 versus SPY at 0.72. The gate passed in 16/27 folds (59%), and the regime halt applied in 20/27 (74%). The portfolio used offsetting positions and had shallow drawdown and near-zero return. Paper (Goyal, Reed, Smajlbegovic and Soebhag, 2025): informed shorts supply liquidity in the paper's trade-level data. The cited 38 basis points over 21 days could not be independently verified, and the free data do not replicate the paper's trade classification.
- Data: Free daily FINRA aggregates begin 2018-08-01. Separating trades by how they use liquidity requires the kind of trade-level data the paper used from Cboe, Nasdaq and NYSE.
- Next: No matched-window retest was needed. Reuse the daily short-volume pipeline and backfill for future research.
- Full entry: [research/candidates/informed-liquidity-supplying-short-sellers-stealthy-shorts.md](candidates/informed-liquidity-supplying-short-sellers-stealthy-shorts.md)

### 6. Form 144 vs. Form 4 "reporting inversion" (insider non-execution) — low priority
- [ ] Status: untriaged; low priority
- Idea: An insider's planned sale that never happens may remove a source of selling pressure.
- How it works: Match Form 144 sale notices with sales reported on Form 4. If a notice expires at the end of its 90-day window without a sale, take it as a signal to buy the stock.
- Evidence: Our result: the paper's results table was checked directly, and no strategy test is stated. Paper (Neupane, 2026): the mean price reaction was 0.00%. The reaction was statistically significant and economically worthless, almost certainly smaller than realistic trading costs. The single-author preprint has no peer review or independent replication.
- Data: Free SEC EDGAR Form 144 notices and Form 4 executions.
- Next: Revisit only if a replication with a larger or different sample finds a price effect large enough to trade.
- Full entry: [research/candidates/form-144-vs-form-4-reporting-inversion-insider-non-execution.md](candidates/form-144-vs-form-4-reporting-inversion-insider-non-execution.md)

### 7. Anomaly-Driven Demand (ADD) — factor-crowding rebalancing pressure — INFEASIBLE (checked 2026-07-18)
- [ ] Status: infeasible, checked 2026-07-18
- Idea: When investors who follow different signals buy at the same time, they may push a stock's price up.
- How it works: Each month, score stocks by the net change in their membership in buy and short groups across published signals such as value and asset growth. Buy the largest net shifts toward the buy side and short or avoid the reverse.
- Evidence: Our result: the verified open data use CRSP security identifiers and months, with no tickers or free historical ticker mapping. A name-matching shortcut was rejected because tickers can be reused. Paper (Posselt and Kjær, 2026): a conference version was verified. The evidence on decay is newer and less extensively documented than for the index-reconstitution effect.
- Data: The predictor files are free. Linking them to a ticker-based universe requires the historical mapping in the proprietary CRSP stock file. The signal also needs monthly company fundamentals and returns.
- Next: Keep the timing-dependent test blocked. Require historical security identities and as-published values for the selected predictors. The recent EquitAI sample gives rebalance labels alone.
- Full entry: [research/candidates/anomaly-driven-demand-add.md](candidates/anomaly-driven-demand-add.md)

### 8. Retail-attention-conditioned factor anomalies — BUILT, BLOCKED ON LIVE DATA (2026-07-19)
- [ ] Status: built, blocked on live data
- Idea: Use value, momentum or another standard factor only among stocks with unusually high retail attention compared with peers that trade at similar volumes. The implementation tests only whether search spikes predict short-term buying pressure.
- How it works: Compare spikes in searches or web clicks for stocks that trade at similar volumes. Apply a factor rule such as value or momentum only to stocks with unusually high retail attention.
- Evidence: Our result: 19 tests of the search-spike signal, not the factor overlay, passed against substitutes for live data. The spot-check succeeded on 39/40 rapid queries. The roughly 750-symbol backfill hit a 429 lockout that persisted on retry and looked like an IP-level cooldown. Paper (Da, Engelberg and Gao, 2011): Google search volume proxies for retail attention. The cited Alpha Architect and ExtractAlpha attribution and 9.8% to 19.2% value-spread figures remain unverified.
- Data: Google Trends is free. Commercial clickstream data are optional for the core idea. The Trends backfill is paused.
- Next: Establish a dated article-to-stock map and exact release times before using Wikimedia pageviews. The SEC archive sample covers one request day and cannot establish historical retail attention.
- Full entry: [research/candidates/retail-attention-conditioned-factor-anomalies.md](candidates/retail-attention-conditioned-factor-anomalies.md)

### 9. Congressional (STOCK Act) trade disclosures — RESOLVED, NO-GO (2026-07-19)
- [x] Status: resolved 2026-07-19
- Idea: Members of Congress may have an informational advantage when they buy stocks in sectors tied to their committee work.
- How it works: Track members' trade disclosures under the STOCK Act's 45-day reporting window. Copy their disclosed purchases. Optionally give more weight to purchases in sectors tied to the member's committee assignments. The test covered House filings only.
- Evidence: Our result: long-window out-of-sample Sharpe, return relative to volatility on held-out data, was 0.89 versus SPY at 0.77, with gate pass 34/40 (85%) and stability 13/40 (33%). On matching dates, standalone Sharpe fell to 0.36 versus SPY at 0.58, and blend Sharpe fell from 1.14 to 1.04. Paper (Ziobrowski et al., 2004/2011, and later studies): early studies found large outperformance. Later findings include no significant effect, a loss of the informational edge and slight underperformance before costs. Some later studies report about 5% abnormal returns concentrated among committee leaders who trade in sectors tied to their power.
- Data: Free feeds include Quiver Quantitative and Capitol Trades. The House-only build covered 41,443 rows from 7,578 filings in 2015-2026. Senate access was not attempted.
- Next: Reuse the House pipeline and backfill for future disclosure research. Restrict any new test to trades tied to committee assignments or leadership. Exclude the full feed.
- Full entry: [research/candidates/congressional-stock-act-trade-disclosures.md](candidates/congressional-stock-act-trade-disclosures.md)

### 10. DeFi/tokenized-equity 24/7 arbitrage — unverified, most speculative, no source located
- [ ] Status: untriaged; unverified, most speculative, no source located
- Idea: Prices of 24/7 synthetic assets may drift away from their reference prices when the underlying markets are closed.
- How it works: Compare prices of tokenized or synthetic equities and commodities that trade 24/7 with prices for the underlying assets. Trade the gaps, especially on weekends and holidays when the underlying market is closed.
- Evidence: Our result: no academic paper or credible practitioner source could be located or verified for this exact strategy. Paper: none stated.
- Data: The idea requires price feeds from DeFi or tokenization platforms. These newer feeds are less standardized, so data feasibility is uncertain.
- Next: Do not build before a dedicated source check. Watch and revisit only.
- Full entry: [research/candidates/defi-tokenized-equity-24-7-arbitrage.md](candidates/defi-tokenized-equity-24-7-arbitrage.md)

### 11. MAX effect / lottery-demand anomaly (avoid or fade high-MAX stocks) — RESOLVED, NO-GO (2026-07-17)
- [x] Status: resolved 2026-07-17
- Idea: Stocks with an unusually large one-day gain may underperform afterward.
- How it works: At each monthly rebalance, rank stocks by their highest single-day return in the past month. Give the highest tenth less weight or leave them out of the existing portfolio. Optionally give the lowest tenth more weight or buy them. The test ran it as a standalone SP500 strategy, plus a correlation check against the deployed core.
- Evidence: Our result: out-of-sample Sharpe, return relative to volatility on held-out data, was 0.39-0.45 versus SPY at 0.76-0.88, with walk-forward efficiency of 0.84-0.97 and gate pass 31/42. Correlation with the deployed core was 0.692, above the already-insufficient 0.447 from `idio_vol`, and it was rejected as a blend candidate. Paper (Bali, Cakici and Whitelaw, 2011): high-MAX stocks significantly underperformed. Later work attributes part of the effect to equity issuance or interprets it as a reversal linked to stock-specific return skewness.
- Data: Free. The signal uses existing daily open, high, low, close and volume data (OHLCV), with no new vendor.
- Next: Remove from the active backlog. The standalone and diversification tests are closed.
- Full entry: [research/candidates/max-effect-lottery-demand-anomaly-avoid-or-fade-high-max-stocks.md](candidates/max-effect-lottery-demand-anomaly-avoid-or-fade-high-max-stocks.md)

### 12. Post-earnings-announcement drift (PEAD), lower-coverage names only — RESOLVED, NO-GO (2026-07-17)
- [x] Status: resolved 2026-07-17
- Idea: When few analysts follow a stock, its price may continue reacting to an earnings surprise after the announcement.
- How it works: After earnings are released, rank smaller and midsize stocks with less analyst coverage by how far actual earnings per share came in above or below the consensus estimate. Buy strong positive surprises, avoid or short strong negative ones, and hold positions for several weeks.
- Evidence: Our result: the 2015-2026 SP500 test had Sharpe, return relative to volatility, of 0.93 versus SPY at 0.76-0.90, walk-forward efficiency 1.01, regime halt 20% and core correlation 0.422. On matching 2021-2026 dates, standalone Sharpe tied SPY at 0.58. Adding the sleeve lowered blend Sharpe from 1.14 to 1.06 and widened maximum drawdown from -5.39% to -6.51%. Russell 2000 also tied SPY, with regime halt 60%. Paper (Martineau, 2022, and Subrahmanyam, 2025): Martineau argues the effect vanished in non-microcap U.S. stocks by 2006. Subrahmanyam's replication found the effect much weaker or absent without microcaps. Other work links stronger drift to retail trading or reports refined measures mainly for China.
- Data: The build used the yfinance earnings-surprise feed, with 62,552 rows for 949 symbols. Financial Modeling Prep and the Zacks free tier are free or cheap alternatives.
- Next: Use the deployed blend's exact evaluation dates for any matched retest. The original proposal called for skepticism and favored smaller companies with less analyst coverage.
- Full entry: [research/candidates/post-earnings-announcement-drift-pead-lower-coverage-names-only.md](candidates/post-earnings-announcement-drift-pead-lower-coverage-names-only.md)

### 13. S&P 500 index-reconstitution deletion overshoot (fade the deletion) — RESOLVED, NO-GO (2026-07-17)
- [x] Status: resolved 2026-07-17
- Idea: Forced sales around an index removal may push a stock's price down only temporarily.
- How it works: Track announced S&P 500 and Russell index removals. Buy the removed stock shortly after the removal takes effect. The test used S&P 500 membership history only.
- Evidence: Our result: out-of-sample Sharpe, return relative to volatility on held-out data, was 0.30 versus SPY at 0.76. Maximum drawdown was -68.7%, the worst among candidates closed in the session and nearly double SPY's. The gate passed in 17/42 folds (40%), and regime halt applied in 32/42 (76%). Paper (On the Hidden Costs of Passive Investing, 2025): for 1990 to 2002, deletions had a partly reversing price move opposite to additions. Greenwood and Sammon document that the effect has weakened and is less reliable in the S&P 500.
- Data: Free public reconstitution announcements and standard daily price and volume data. The test used existing point-in-time S&P 500 membership.
- Next: none stated
- Full entry: [research/candidates/s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md](candidates/s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md)

### 14. Option-implied volatility skew as a return predictor — RESOLVED, INFEASIBLE (2026-07-19)
- [x] Status: resolved, infeasible 2026-07-19
- Idea: Rank stocks by differences in the volatility implied by option prices. The original idea expects weaker returns after unusually high put-implied volatility.
- How it works: A stock-ranking signal. Subtract at-the-money call implied volatility from out-of-the-money put implied volatility, or use call implied volatility minus put implied volatility. Compare stocks to flag steep negative skew or high put-implied volatility as signs of weaker subsequent returns.
- Evidence: Our result: yfinance's chain is a current snapshot. An Alpaca contract query returned zero bars for 2022-01 and 2024-01. Neither source supports a historically accurate test. Paper (Xing, Zhang and Zhao, 2010, and Cremers and Weinbaum, 2010): steep negative skew or high put-implied volatility historically preceded weaker returns. A 2025 paper found that most predictive power disappeared after accounting for option-implied borrowing fees.
- Data: Free or cheap current chains are available. Long historical chains with reliable bid and ask prices across strike prices generally require a paid vendor such as OptionMetrics IvyDB.
- Next: Hold engineering until the cost of the data is resolved. Give the idea lower priority than the borrow-cost signal in #3 because the two may overlap.
- Full entry: [research/candidates/option-implied-volatility-skew-as-a-return-predictor.md](candidates/option-implied-volatility-skew-as-a-return-predictor.md)

### Summary triage table (14 candidates)

| # | Candidate | Signal category | Data cost | Verification status | Distinctness |
|---|---|---|---|---|---|
| 1 | Insider cluster buying (Form 4) | Corporate-insider intent | Free | Well-established | High |
| 2 | Analyst revision momentum | Fundamentals/expectations | Free–low | Well-established | High |
| 3 | Short interest / cost-to-borrow | Securities-lending microstructure | Mixed (real-time paid) | Well-established, but core cite weaker than summarized (insignificant value-weighted result) | High |
| 4 | Crypto funding-rate carry | Derivatives market-neutral carry | Free | Verified, but recent decay confirmed — Sharpe negative in 2025 | High (non-directional) |
| 5 | Stealthy shorts | Order-flow microstructure | Mixed (retail proxy noisier) | Paper verified real; exact bps figure unconfirmed | High |
| 6 | Form 144/Form 4 non-execution | Corporate-insider intent | Free | Real preprint; directly-verified result is economically negligible (μ=0.00%) | Lowest priority |
| 7 | Anomaly-Driven Demand | Mechanical rebalancing flow | Free–low | Paper verified real (2026) | High |
| 8 | Retail-attention-conditioned factors | Behavioral/alt-data | Free (Google Trends) | Concept verified; cited stats unconfirmed | High |
| 9 | Congressional (STOCK Act) trades | Regulatory/informational access | Free | Verified, but post-Act evidence genuinely mixed/contested | Medium — restrict to committee-tied trades |
| 10 | DeFi synthetic-equity tracking error | Cross-market structural gap | Feasibility risk | Unverified — no source located | High, but most speculative overall |
| 11 | MAX effect | Behavioral/skewness | Free | Well-established original; newer work contests mechanism | High, but contested in recent lit |
| 12 | PEAD (lower-coverage names) | Earnings-surprise drift | Free–low | Well-established, but debated for large-caps specifically | Medium (large-cap decay evidence) |
| 13 | Index-deletion overshoot fade | Forced-flow mean reversion | Free | Well-established, but effect documented as decaying | Medium (decaying effect) |
| 14 | Options IV skew | Derivatives-market information | Paid for real backtest | Well-established, but may be redundant with #3 | Low-medium (possible duplicate of #3) |

First wave (free/cheap data, distinct mechanism, least-contested
evidence): #1, #2, #7, plus the free-data-only (bi-monthly short
interest) version of #3.
Second wave (worth testing, real caveats already built in): #4 (test
with the 2025 decay finding in mind), #5 (retail proxy noisier than the
paper's institutional data), #11 (contested mechanism in recent lit).
Third wave (lower confidence / smaller allocation / pending
verification): #9 (contested post-Act evidence), #8 (concept solid,
stats unconfirmed), #12–#13 (documented decay in the exact universe
already traded), #14 (paid-data feasibility risk, possible redundancy
with #3).
Do not build without further source-checking: #10 (no source located
at all, placeholder only).

---

## 2026-07-19 batch — Master Strategy Candidate Register (evidence-screened, corrected 2026-07-19)

This replaces the earlier tiered draft of the same batch entirely. An
independent review of that draft made a key methodological point: source
validation, mechanism validation, and tradable-strategy validation are
three different things, and a single "Confidence" score collapsed them
into one. This version separates them into four independent ratings (see
below), corrects several citation errors the review caught (including one
case where a real paper had wrongly been called "fabricated", see item
18 below), and reorganizes by strategy type, active trades, risk
overlays, portfolio-construction methods, parked hypotheses, rather than
by paper prestige. No return, alpha, Sharpe, drawdown, or correlation
figure in any source document has been independently reproduced; this
register validates literature mapping and mechanism logic, not
backtests.

### How to read this batch

Each candidate carries four independent ratings instead of one:

| Field | Values | Answers |
|---|---|---|
| **Evidence status** | Peer-reviewed / Accepted / Working paper / Practitioner / Unsupported | How mature and credible is the source? |
| **Rule correspondence** | Direct / Close adaptation / Mechanism only / Unrelated | Did the source test *this exact* tradable rule, or just the underlying mechanism? |
| **Implementation class** | Retail / Professional / Institutional | Can the proposed instruments actually reproduce the studied effect? |
| **Validation stage** | Literature only / Replicated / Walk-forward OOS / Shadow live / Capital live | What has been independently established, as opposed to asserted? |

Every candidate here is at Validation stage: Literature only unless
noted, that's true across the board and is the main thing this register
is not yet claiming. This maps onto this lab's own methodology as the
first of many required gates: literature review is not a substitute for
this project's own honest walk-forward/NDH/DSR gate framework
(`src/ggTrader/lab/wfo.py`), a candidate reaching "high confidence" here
still starts at zero WFO evidence.

Numbering: items keep the register's own letter+number IDs (A1-A9,
B1-B4, C1-C2, plus lettered sub-splits like 18A/18B in the parked-
hypotheses section) rather than being renumbered into this file's running
1-25 sequence, since several items were split or merged from the prior
draft and a flat renumbering would obscure the mapping. A crosswalk to
the prior draft's numbering is noted per item below.

One item from the prior draft (old item 13, cross-asset carry rotation,
same AQR "Carry" citation as A2/old item 2) was not addressed by this
independent review, carried forward unchanged from the prior draft
rather than dropped; treat it as `untriaged`, same evidentiary base as A2.

Relation to this lab's existing roster (unchanged from before): A9
(direct CIP basis harvesting) and the parked spot-perp/calendar-basis
hypothesis are adjacent to, but distinct from, this lab's already-
infeasible candidate #4 (perpetual-futures funding-rate carry). The A8
LLM/headline-sentiment candidate is adjacent to, but distinct from, the
paused candidate #8 (Google Trends retail-attention).

---

# A. Active strategy replication queue

Candidates with a plausible path to a specific tradable rule, roughly
ordered by how directly the cited evidence maps to the proposed trade.

### A1. Dynamic FX hedge overlay (carry + value + trend) — RESOLVED, NO-GO (2026-07-20)
- [x] Status: resolved 2026-07-20
- Idea: A changing currency hedge may outperform a fixed hedge because currency moves are partly predictable.
- How it works: In the tested retail version, combine short-term rate differences, exchange rates adjusted for consumer prices and the trend in unhedged fund prices relative to hedged ones. Each month, for each of two fund pairs (Japan, EWJ and DXJ; Eurozone, EZU and HEZU), use the score to shift between the unhedged and hedged fund.
- Evidence: Our result: out-of-sample Sharpe, return relative to volatility on data reserved for testing, was 0.41 for the dynamic hedge, 0.66 for the static 50/50 hedge and 0.73 for the static 100% hedge. The strategy lagged every static hedge tested on the same instruments. Walk-forward efficiency was healthy at 1.10. The decisive benchmark was static hedging on the same instruments. Paper (Castro, Hamill, Harber, Harvey and Van Hemert, 2025): the claim is that dynamic hedging beats static hedging on the same instruments.
- Data: Free or cheap spot exchange rates, interest-rate differences and consumer price data. Hedged and unhedged exchange-traded fund (ETF) pairs only approximate the paper's currency forwards.
- Next: none stated
- Full entry: [research/candidates/dynamic-fx-hedge-overlay-carry-value-trend.md](candidates/dynamic-fx-hedge-overlay-carry-value-trend.md)

---

### A2. Commodity carry (standalone)
- [ ] Status: untriaged
- Idea: Commodity futures whose near-term price sits above later contracts may keep earning a return for holders. This is the carry premium.
- How it works: Compare near-term futures prices with later contract prices. Buy commodity futures or use a fund proxy when near-term prices are higher. Short the exposure or stay out when later contracts cost more.
- Evidence: Our result: none stated. Paper (Koijen, Moskowitz, Pedersen and Vrugt, 2018): covers carry in commodities and other asset classes. Gorton, Hayashi and Rouwenhorst (2013) link backwardation to low inventories. Basu and Miffre (2013) address hedging pressure. No paper return figures are stated.
- Data: The EIA natural-gas and heating-oil workbooks supplied four nearby contracts through 2024-04-05. Other commodity histories and the delivery-month mapping remain open.
- Next: Map the sampled futures to delivery months and establish settlement availability. Keep the carry test separate and use USCI as a benchmark if the required series are verified.
- Full entry: [research/candidates/commodity-carry-standalone.md](candidates/commodity-carry-standalone.md)

---

### A3. Commodity medium-term trend — RESOLVED, NO-GO (2026-07-20)
- [x] Status: resolved 2026-07-20
- Idea: Commodity price trends may persist because prices adjust slowly to shocks in supply or demand.
- How it works: In the tested version, rank single-commodity funds monthly by 12-1 month momentum, which skips the most recent month. Split the investment equally among the highest-ranked funds. Hold cash when commodity volatility is unusually high.
- Evidence: Our result: in 50 walk-forward folds, or rounds of tuning and testing, out-of-sample Sharpe was 0.13 versus 0.74 for SPY. Sharpe is return relative to volatility. Maximum drawdown, the largest peak-to-trough loss, was -37.0% versus -33.7% for SPY. Gate pass was 54%, aggregate walk-forward efficiency was undefined and the regime halt was active despite 82% fold stability for the recommended settings. The volatility filter did not prevent the deeper drawdown. Paper (Bloomberg Professional Services, 2026): product commentary for the BERY index with no independent research result stated.
- Data: Broad commodity exchange-traded funds (ETFs) can approximate directional trend. The test used 14 single-commodity ETFs across metals, energy and agriculture.
- Next: none stated
- Full entry: [research/candidates/commodity-medium-term-trend.md](candidates/commodity-medium-term-trend.md)

---

### A4. Short-term futures-basis reversal
- [ ] Status: untriaged
- Idea: Trade weekly reversals in the price difference between the nearest and second-month futures contracts. Compare contracts across markets or track each market on its own.
- How it works: Each week, subtract the second-month futures price from the nearest contract's price. Trade for the previous week's change in that gap to reverse, either across markets or within each market.
- Evidence: Our result: none stated. Paper (Rossi, Zhang and Zhu, 2025): the difference between the nearest and second-month contract prices tended to reverse from week to week in commodity, equity-index and bond futures. Reported Sharpe, return relative to volatility, was above 1 before costs. Practitioner checks corroborate the working paper.
- Data: Requires continuous price series for the nearest and second-month futures contracts. Broad commodity exchange-traded funds (ETFs) generally cannot reproduce the signal.
- Next: Reconcile EIA heating-oil settlements with the corresponding TurtleTrader delivery contracts before building a continuous nearby series.
- Full entry: [research/candidates/short-term-futures-basis-reversal.md](candidates/short-term-futures-basis-reversal.md)

---

### A5. Treasury term-structure factors — RESOLVED, NO-GO (2026-07-20)
- [x] Status: resolved 2026-07-20
- Idea: Changes in the Treasury yield curve may reveal opportunities across maturities because they reflect shifts in policy expectations, inflation risk and demand for duration.
- How it works: The paper's rule trades four Treasury yield-curve factors and is untested here. In the tested approximation, compare the gap between long and short yields with its history. Hold TLT when unusually steep, SHY when unusually flat or inverted, and IEF otherwise.
- Evidence: Our result: holding 100% SHY beat the dynamic fund rule on every metric. Static versus dynamic Sharpe, return relative to volatility, was 0.90 versus 0.19. Annualized compound return was 1.5% versus 0.8%. Maximum drawdown, the largest peak-to-trough loss, was -5.7% versus -8.2%. Paper (Filipović, Pelger and Ye, 2024): finds four investable Treasury factors, including a complexity factor tied to recessions. SHY, IEF and TLT cover only three broad ranges of interest-rate sensitivity. The full model is untested here.
- Data: Price data for the three-fund approximation are free. A closer replication needs cash Treasuries, STRIPS, Treasury futures or a substantially wider set of instruments.
- Next: none stated
- Full entry: [research/candidates/treasury-term-structure-factors.md](candidates/treasury-term-structure-factors.md)

---

### A6. ETF-implied FX expectations (hedge/unhedged flow signal)
- [ ] Status: untriaged; reread the paper's results before building
- Idea: Investors' hedge choices may reveal their currency expectations because they put money at risk.
- How it works: Compare investor allocations and flows between the hedged and unhedged shares of the same fund. Use the implied outlook to trade currencies or set hedge sizes. The paper's direction is disputed. Reread it before use.
- Evidence: Our result: none stated. Paper (Bräuer, 2025): the independent review says fund-implied expectations forecast later exchange rates more accurately than surveys, macroeconomic models and standard currency-pricing factors. The prior draft says survey expectations explain fund allocations and questions the claimed forecasting result. The paper's own results have yet to be reread directly to settle the dispute.
- Data: Matched fund pairs and consistent histories of assets, flows and holdings available at the time. The data assembly is feasible but difficult because it must account for closed funds and stale records.
- Next: Reread the paper's results directly before building or relying on either interpretation. Keep the idea untriaged until that check.
- Full entry: [research/candidates/etf-implied-fx-expectations-hedge-unhedged-flow-signal.md](candidates/etf-implied-fx-expectations-hedge-unhedged-flow-signal.md)

---

### A7. Pre-FOMC long-Treasury drift — RESOLVED, NO-GO (2026-07-20)
- [x] Status: resolved 2026-07-20
- Idea: Long-term Treasuries may gain ahead of scheduled Federal Open Market Committee (FOMC) announcements as uncertainty eases.
- How it works: Use the Federal Reserve's calendar to find scheduled meetings. Buy TLT, IEF or EDV the day before and sell at or around the announcement. The test held an equal-weight mix of the three and tried entries one or two days ahead with holds of zero to two days. Set the exact entry and exit times before any new test.
- Evidence: Our result: the 54-round walk-forward test returned 0.45% out of sample over 13.5 years, with Sharpe 0.10 and walk-forward efficiency 0.44 below the 0.50 floor. The regime halt was active. The winning settings were chosen in only 14/54 rounds. The original report ruled out evaluation-period and data-quality artifacts. A later note says the run missed the intended day and used 3% of cash per entry, which mostly explains the flat total return. The corrected day -1 check was still weak. TLT Sharpe was 0.18 over 2021-02 to 2026-04 and 0.39 over 2011-03 to 2026-04. IEF had -0.08 and 0.25. The corrected check was preliminary. Sharpe is return relative to volatility. Paper (Pan and Peng, June 2026 draft): positive, statistically significant Treasury returns on the day before scheduled announcements, concentrated at longer maturities. The draft reports a 0.79 bp drop in the 10-year yield, t = -2.39. The February 2025 draft reports 0.68–0.71 bp. A bp is a basis point, one hundredth of a percentage point.
- Data: Free daily prices for TLT, IEF and EDV and a calendar of scheduled meetings.
- Next: Retest with the position size set to 1.0. The retest is likely to confirm the earlier result.
- Full entry: [research/candidates/pre-fomc-long-treasury-drift.md](candidates/pre-fomc-long-treasury-drift.md)

---

### A8. Headline/LLM sentiment on small/mid-cap equities — RESOLVED, NO-GO (2026-07-24)
- [x] Status: resolved 2026-07-24
- Idea: Use a large language model (LLM) to classify headlines. Each day, buy, stay out of or short smaller stocks to trade their delayed response to news.
- How it works: Score published headlines and average recent scores for each stock. The pilot splits the investment equally among the highest-ranked stocks. The proposed daily signal can also say to sell short or stay out.
- Evidence: Our result: out-of-sample Sharpe, return relative to volatility, was 0.25 versus 1.14 for SPY on a 50-symbol, 2-year midcap400 pilot. Aggregate walk-forward efficiency was 0.02 versus a target of at least 0.50. The edge seen during tuning did not survive on held-out data. The second fold looked strong but failed the parameter-stability check, and the third fold's held-out Sharpe was negative. Paper (Lopez-Lira and Tang, 2025): the reported drift was stronger in smaller stocks and after negative news. The authors report that returns fell as LLM use spread. The available records confirm the working paper, with journal acceptance unconfirmed.
- Data: The pilot confirmed that Alpaca's `/news` feed supports point-in-time testing with a 0-day publish lag by design.
- Next: none stated
- Full entry: [research/candidates/headline-llm-sentiment-on-small-mid-cap-equities.md](candidates/headline-llm-sentiment-on-small-mid-cap-equities.md)

---

### A9. Direct CIP/cross-currency basis trading
- [ ] Status: untriaged; lower priority for a retail ETF workflow
- Idea: Trade the gap between the cost of borrowing directly in one currency and borrowing in another with the exchange rate locked in. Use currency forwards or swaps.
- How it works: Use the cross-currency swap spread as the signal. Trade spot currencies alongside currency forwards or swaps to capture the spread. The trade requires funding, collateral and institutional balance-sheet capacity.
- Evidence: Our result: none stated. Paper (Du, Tepper and Verdelhan, 2018, and Dao, Gourinchas and Itskhoki, 2025): the papers support the cross-currency basis deviation and its regulatory and balance-sheet causes. A tilt in retail currency funds based on the spread remains untested.
- Data: Free FRED basis series for monitoring. Capturing the spread requires spot currency trades, forwards or swaps, funding, collateral and balance-sheet capacity.
- Next: Separate institutional basis arbitrage from the unvalidated retail currency carry tilt. Give direct arbitrage lower priority for the project's retail workflow.
- Full entry: [research/candidates/direct-cip-cross-currency-basis-trading.md](candidates/direct-cip-cross-currency-basis-trading.md)

---

# B. Risk and exposure overlays

Candidates better used as risk-management triggers than as standalone
directional trades.

### B1. Stablecoin stress signal
- [ ] Status: untriaged; scope as a risk overlay with conditional shorts only
- Idea: Use a stablecoin's break from its target exchange rate as a signal to reduce crypto risk.
- How it works: When a stablecoin breaks its peg, cut crypto leverage or position size, tighten risk limits or buy options where they trade readily. Short only if an independently tested price signal points down.
- Evidence: Our result: none stated. Paper (Perez Riaza and Gnabo, 2025): A break in Tether's peg raises the chance of a jump in Bitcoin's dollar price nearly fivefold within 5 minutes. Jumps can be larger and can go either way. Paper (Ma, Zeng and Zhang, 2025): Concentrated arbitrage helps explain why stablecoin pegs are fragile.
- Data: Recent minute bars are free through exchange APIs or tools such as CCXT. Data quality across exchanges is the main risk, especially around delistings.
- Next: Scope it as a trigger to reduce leverage or position size, tighten risk limits or buy options where they trade readily. A short requires an independently validated signal for price direction.
- Full entry: [research/candidates/stablecoin-stress-signal.md](candidates/stablecoin-stress-signal.md)

---

### B2. FOMC country-ETF price discovery
- [ ] Status: untriaged; test the two proposed entry rules separately
- Idea: Test whether a country ETF has further returns after its initial response to a U.S. monetary-policy surprise.
- How it works: Test two entries in a U.S.-listed country ETF. Enter immediately on a separately measured rate surprise, or enter after the ETF's first 15–30 minute reaction and hold for the local market's opening gap. Measure the second trade's return from entry to exit.
- Evidence: Our result: none stated. Paper (Kansoy): A one-standard-deviation surprise reprices non-U.S. equities by about $150–300 billion. U.S.-listed country ETFs quickly reflect the news while local markets are closed. The effects do not fully reverse. The paper does not show that entering after the ETF has reacted earns abnormal returns.
- Data: FOMC calendar and intraday country-ETF data are free or cheap.
- Next: Use the five checked Fed statement clocks as a calendar sample. Verify surprise values and same-window ETF quotes before briefing the two entry rules.
- Full entry: [research/candidates/fomc-country-etf-price-discovery.md](candidates/fomc-country-etf-price-discovery.md)

---

### B3. Bond ETF stale-NAV/fair-value dislocations
- [ ] Status: untriaged; build the rule that uses independently estimated fair value
- Idea: Trade the gap between a bond ETF's price and an independent estimate of what its holdings are worth at the same time.
- How it works: Estimate a bond ETF's fair value from recent bond trades, Treasury and credit-index moves, and what the ETF price already reflects. Trade gaps against that estimate. Test how much each gap closes through changes in the ETF price or reported fund value.
- Evidence: Our result: none stated. Paper (Fulkerson, Jordan and Riley, 2013): A portfolio that buys and shorts had about 0.96% per month of alpha in-sample. Paper (Karmaziene and Terrada, 2026): Rising yields widen discounts mainly in high-yield ETFs. The register notes that a discount can disappear because the fund's reported value falls. A disappearing discount does not show that buying it pays.
- Data: Issuers and ETF portals often give live premiums and discounts for free. A clean historical series is harder to assemble. Fair-value estimates also need bond trades, Treasury moves and credit-index moves.
- Next: Estimate fair value independently. Measure subsequent ETF-price and reported-value changes separately, how much each contributes to closing the gap, the spread between bid and ask, and shorting costs.
- Full entry: [research/candidates/bond-etf-stale-nav-fair-value-dislocations.md](candidates/bond-etf-stale-nav-fair-value-dislocations.md)

---

### B4. Crypto volatility-premium regime indicator
- [ ] Status: untriaged; no longer deprioritized and still needs a complete trading rule
- Idea: The premium for protection against Bitcoin price swings may signal how much risk options traders are willing to take.
- How it works: The indicator compares Deribit's DVOL with volatility measured from Bitcoin prices. An earlier proposal would sell weekly straddles when DVOL exceeds trailing realized volatility. Strike selection and hedge timing remain open.
- Evidence: Our result: none stated. Paper (Risk Premia in the Bitcoin Market): Bitcoin's variance risk premium, the insurance premium for volatility, is larger than the S&P 500's and varies across levels of volatility. The paper does not validate the proposed options rule.
- Data: Deribit public API, CoinGlass and CoinGecko are free sources.
- Next: Specify expirations, strikes, hedging frequency, the volatility estimate, exposures, costs, settlement, margin, collateral, liquidation, venue risk and limits on extreme losses.
- Full entry: [research/candidates/crypto-volatility-premium-regime-indicator.md](candidates/crypto-volatility-premium-regime-indicator.md)

---

# C. Portfolio-construction and research methods

These are not standalone alpha sources; they're methods for improving an
existing strategy set, and should be evaluated by whether they add value
out-of-sample to what you already have, not as independent trades.

### C1. Investment Base Pairs
- [ ] Status: untriaged
- Idea: Break cross-asset signals into pair portfolios to build better portfolios.
- How it works: Use a portfolio construction method that turns signals that compare assets into portfolios of asset pairs. Keep only pairs with strong explanatory power for their own assets and for other assets. Test the ETF adaptation on data reserved from selection.
- Evidence: Our result: none stated. Paper (Goulding and Harvey, 2025): The method was studied on futures. The proposed ETF adaptation is a separate, untested application.
- Data: The academic search covered 1,710 pairs and relied heavily on futures and forwards.
- Next: For the ETF version, select pairs inside training samples, reserve untouched data for the final check and account for the number of tests.
- Full entry: [research/candidates/investment-base-pairs.md](candidates/investment-base-pairs.md)

---

### C2. QuantEvolve-style automated strategy discovery
- [ ] Status: untriaged; lowest build priority given the effort to stand up an evolutionary search pipeline
- Idea: Use a constrained evolutionary search with multiple agents to find interpretable rules across assets.
- How it works: In this research method, multiple agents propose and refine trading rules across assets within a capped search budget. Record every attempt, test rules on later data and adjust results for the number tried. Keep the final test set untouched.
- Evidence: Our result: none stated. Paper (Yun, Lee and Jeon, 2025): workshop-accepted literature on a discovery method with no corresponding trading rule.
- Data: Broad data across assets and a strict process for checking the rules.
- Next: Cap the search budget, keep the final test set unchanged, record every attempted rule and report results adjusted for the number of tests if the project uses the method.
- Full entry: [research/candidates/quantevolve-style-automated-strategy-discovery.md](candidates/quantevolve-style-automated-strategy-discovery.md)

---

# D. Parked hypotheses — cheap falsification only, not research priorities

Each of these has a plausible mechanism but thin, unverified, or off-topic
sourcing. Budget a fast, cheap, frozen-rule test for each rather than
committing real research time; do not iterate specifications after seeing
results. All marked `deprioritized` in the sense used throughout this
file, not tested, not worth committing real research time to without a
stronger source or a tightly-scoped falsification test.

- Crypto session directionality *(prior draft: item 10, Tier 3, "High"
  confidence, downgraded here).* Wątorek, Skupień, Kwapień & Drożdż
  (*Chaos*, 2023; arXiv:2306.17095, verified real) documents recurring
  crypto *activity* patterns (volume, volatility, session concentration,
  macro-announcement bursts); it does not establish that expected
  returns during these windows have a stable sign, or that a session-
  specific mean-reversion or trend rule is profitable after costs. ⚠
  Downgrade from the prior draft's "single best citation-to-claim match"
  framing, the citation is genuinely strong for *activity patterns*, but
  that's a different claim than *return predictability*. Rename:
  "Session-conditioned crypto return predictability, hypothesis
  motivated by recurring activity patterns." Pre-register exact sessions
  and whether the test is trend, reversal, breakout, or vol-timing before
  running it. Status: deprioritized (downgraded from active queue).
  *Additional source (batch 2026-10-25):* Mazur & Polyzos, *JAI* 27(4),
  2025 (verified) report that most BTC price appreciation happens outside
  ETF trading hours, a return claim rather than an activity claim. Sanity
  check, not WFO (`research/crypto/artifacts-2026-10-25-crypto-web-batch/ibit_overnight_split.py`):
  on IBIT from 2024-01-11 to 2026-10-23, close-to-open returned +186% and
  open-to-close −43%. The overnight gain is not a weekend artifact:
  weeknights alone returned +111% (t 1.65) and weekends +35% (t 0.71).
  But since NGHT (the dedicated close-to-open ETF) launched on
  2026-04-08, the pattern reversed: overnight returned −9% and intraday
  +23%. NGHT itself returned −16.8% vs IBIT +13.7% over the same window.
  Nothing is significant, and the obvious reading is decay after
  publicity. Status: closed in practice, do not build.
- G10 currency three-factor core *(prior draft: item 18, Tier 4,
  deprioritized as "fabricated citation"; that verdict was itself
  wrong; see the major correction below).* Major correction: the
  prior draft stated this citation was fabricated. That was wrong. A real
  paper exists: Sining Liu (Soochow University), Yan Wang (City
  University of Macau) & Lingxiao Zhao (Peking University), *"Survival of
  the Fittest: A Three-Factor Model in the Currency Market,"* Working
  Paper 20260104 (January 2026), verified real, scheduled for
  presentation at AsianFA 2026 (July 2026). However, the title was
  slightly misquoted ("Core" vs. "Model") and, more importantly, the
  paper does not support a carry-momentum-value model at all. Using a
  Bayesian model-comparison framework, it finds a parsimonious dollar
  (DOL) + carry (CAR) + business-cycle/output-gap (GAP) three-factor
  model dominates the currency-factor model space, a completely
  different factor structure. Split into two separate candidates:
  18A, a DOL-CAR-GAP model (now genuinely supported by this paper,
  status: `untriaged`, promoted out of deprioritized), and 18B, a
  carry-momentum-value FX portfolio (which needs a different citation,
  e.g., Menkhoff, Sarno, Schmeling & Schrimpf on currency momentum, or
  the AQR "Value and Momentum Everywhere" dataset, neither independently
  re-verified here; status: `deprioritized`, still needs a real
  citation). Do not use the new paper as evidence for momentum or value
  specifically. Keep the HMM regime filter as a separate, untested
  hypothesis regardless of which factor model is used.
- Ex-US country/factor/hedge rotation *(prior draft: item 19, Tier 4,
  deprioritized).* Decompose into three separate layers (country
  momentum, within-country factor rotation, FX hedging) and test each
  independently before stacking. The Bräuer paper (A6 above) is evidence
  for inferred FX expectations specifically, not for country momentum or
  factor rotation. Status: deprioritized; same underlying-citation
  caution as A6, but here it's load-bearing for the whole idea rather
  than one input among several.
- Treasury HMM regime rotation *(prior draft: item 20, Tier 4,
  deprioritized, unchanged, additional methodology requirements
  spelled out).* Needs real-time macro vintages (ALFRED-style, not final
  revised data), expanding-window estimation, no full-sample scaling,
  stable state-label rules, and explicit handling of state-probability
  uncertainty before it's a fair test. Currently rests on a GitHub repo
  and unverified arXiv/SSRN IDs. Status: deprioritized; A5 is the
  better-sourced static alternative.
- Commodity seasonality (harvest/planting cycles) *(prior draft: item
  21, Tier 4, deprioritized, off-topic citation confirmed, unchanged).*
  The previously cited paper (PMC11305200) is confirmed off-topic; it
  studies commodity/policy-uncertainty co-movement, not planting/harvest
  cycles. Remove until a genuine, contract-specific agricultural-
  seasonality paper is sourced; note ETF proxies may blur contract-month
  and harvest-cycle effects even once sourced. Status: deprioritized.
- ETH/BTC ratio mean reversion *(prior draft: item 22, Tier 4,
  deprioritized, unchanged, methodology requirements spelled out).*
  Test stationarity, cointegration stability, half-life stability, and
  structural breaks *before* adding DXY/VIX/liquidity filters, each
  added filter is another researcher degree of freedom on an
  all-practitioner-blog evidence base. Status: deprioritized.
- Energy pre-holiday seasonal sleeve *(prior draft: item 23, Tier 4,
  deprioritized, unchanged).* Few independent holidays in any sample,
  overlapping seasonal effects, high specification flexibility. Run one
  frozen falsification test; do not iterate windows after seeing results.
  Self-flagged by its own original source as non-academic. Status:
  deprioritized.
- Stablecoin credit, liquidity, and technology carry *(prior draft:
  item 15, "stablecoin yield arbitrage," Tier 3, deprioritized, renamed
  to reflect real risk).* Renamed from "stablecoin yield spreads"; it
  is not riskless arbitrage and is not near-zero-risk merely because USD
  price exposure is matched. Include depeg, protocol, bridge, oracle,
  governance, liquidation, withdrawal, and reward-token risk explicitly.
  Status: deprioritized.
- Spot-perpetual/calendar basis *(prior draft: item 16, Tier 3,
  deprioritized, split into two).* Split into two distinct strategies:
  spot-vs-dated-futures cash-and-carry, and perpetual-vs-dated-futures
  relative value. Funding-rate paths, margin currency, venue default
  risk, collateral haircuts, and liquidation mechanics differ materially
  between the two. Status: deprioritized (both halves). See relation
  note above re: infeasible lab candidate #4.
- Token unlock shorts *(prior draft: item 17, Tier 3, deprioritized,
  unchanged, more nuance added).* Scheduled unlock amount is not the same
  as immediately sellable float, record recipient type, vesting
  structure, circulating-supply effect, exchange inflows, borrow
  availability, funding rate, and prior announcement date before treating
  this as more than a cheap event study. Status: deprioritized.
- Concentrated-liquidity LP + funding harvest *(prior draft: item 24,
  Tier 4, "Medium" confidence, kept active, reclassified here as an
  engineering experiment, not a strategy).* Not fully delta-neutral in
  practice (nonlinear inventory from concentrated ranges, gamma/
  impermanent-loss, adverse selection, rebalancing, MEV, gas, oracle, and
  smart-contract exposure all remain). Status: untriaged as an
  engineering experiment, not scored on the same axis as a strategy
  candidate.

---

## Where to spend research time first (per the independent review)

For a home-lab / mostly-ETF workflow, this project's own default:
1. ~~Dynamic FX hedge overlay (A1)~~, built and tested, REJECTED
   2026-07-20: underperforms every static hedge baseline on the same
   instruments (the paper's actual claim). See
   `research/allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md`.
2. ~~Pre-FOMC Treasury drift replication (A7)~~, built and tested,
   REJECTED 2026-07-20: OOS total return 0.45% over 13.5 years
   (essentially flat), WFE below the overfitting floor, regime halt
   active. See `research/allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md`.
3. ~~Commodity trend (A3)~~, built and tested, REJECTED 2026-07-20:
   OOS Sharpe 0.13 vs SPY 0.74, MaxDD -37.0% (worse than SPY), regime halt
   active. See `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.
4. ~~Simplified Treasury curve relative value (A5)~~, built and
   tested, REJECTED 2026-07-20: dynamic curve-regime timing loses to
   static 100% SHY on every metric (Sharpe 0.90 vs 0.19). See
   `research/allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md`.
5. LLM headline drift (A8), only with credible point-in-time data,
   now next up.
6. Stablecoin stress as a risk overlay (B1)
7. FOMC country-ETF residual-continuation test (B2)

*CIP should not rank first here: FX ETFs do not directly implement the
documented arbitrage (see A9). This reverses the prior draft's #1
ranking.*

For a professional futures/forwards/options workflow (not this
project's current setup, noted for completeness):
1. Dynamic FX hedging (A1)
2. Commodity carry and trend as separate sleeves (A2, A3)
3. Treasury term-structure factors, full model (A5)
4. Short-term basis reversal replication (A4)
5. ETF-implied FX expectations (A6)
6. Pre-FOMC Treasury drift (A7)
7. Bitcoin options variance-risk-premium research (B4)
8. Investment Base Pairs as an overlay to established signals (C1)

For an institutional FX/rates desk (not applicable here): cross-
currency basis (A9) can rank near the top, since the desk plausibly has
the forwards, swaps, funding, collateral, and balance-sheet access to
actually express the anomaly directly, but even there, keep harvesting-
the-basis-itself distinct from using-the-basis-to-tilt-a-carry-portfolio.

## Minimum validation standard before committing capital to any candidate

Applies on top of, not instead of, this lab's own WFO/NDH/DSR gate
framework:

1. Freeze the rule before testing: instruments, timestamps, signal
   lags, rebalance rules, missing-data handling, leverage, entry/exit
   rules, risk limits, all specified in advance.
2. Use point-in-time data: futures rolls, ETF holdings, NAVs, macro
   releases, security universes, and event calendars must reflect what
   was actually observable at each historical decision point.
3. Model the full implementation cost: spreads, commissions, market
   impact, rolls, financing, borrow, margin, collateral yield, funding
   rates, gas/on-chain costs where applicable, forced-liquidation
   behavior.
4. Use nested out-of-sample testing: parameter selection inside
   training windows only; keep a genuinely untouched final holdout,
   especially for Base Pairs, LLM news drift, token unlocks, ETH/BTC mean
   reversion, pre-holiday effects, and any HMM regime model.
5. Correct for multiple testing: 25+ candidates across this batch
   alone, many with alternative windows/filters/thresholds, create real
   false-discovery risk. Report deflated Sharpe ratios, a probability-of-
   backtest-overfitting diagnostic, the number of specifications actually
   attempted, and the frozen rule's performance in an untouched sample.
6. Measure stress behavior, not just full-sample correlation: equity
   beta, duration beta, dollar beta, liquidity beta, crisis-period
   correlation, tail dependence, max drawdown, and drawdown overlap with
   the existing portfolio. A strategy can look diversified in calm
   conditions and become sharply equity-sensitive during funding stress,
   which is exactly why "low equity correlation" has been removed from
   this register's language until stress-period analysis actually
   demonstrates it.
7. Run a shadow portfolio: a sustained paper or low-capital live test
   surfaces timestamp errors, stale NAVs, unavailable borrow, venue
   outages, funding surprises, real slippage, execution delays, data
   revisions, and other operational failure modes no backtest catches.

## Bottom line

This batch is a strong research-candidate list, not yet a list of
validated strategies. Nothing here should be read as "verified" beyond
the specific, narrow claim that a cited paper exists and says
approximately what's attributed to it, exact-rule evidence, cost-aware
backtesting, and live validation are separate, mostly unstarted stages.
The defensible path:

> paper → mechanism → exact rule → replication → shadow portfolio → capital

not collapsing those stages into a single word like "validated."

---

## 2026-09-23 batch — Treasury calendar flows, SPY sizing overlays, crypto exposure control

Source: three web-research reports run from the prompt synced 2026-09-23
(first run after the PIT re-baseline, where the bar became *beat SPY, or
improve SPY + sleeve*). Report 1 is a Gemini "Cross-Asset Market Anomalies"
scout (8 candidates). Report 2 is "Treasury Calendar Flows, Rebalancing
Front-Running, Crypto Trend, and Risk Overlays" (11). Report 3 is
"External Research Only" (9). A fourth attachment was a byte-identical
copy of report 1. 28 candidates were pasted. After merging duplicates
across reports, 22 are added below; 3 were folded into existing work and
2 were rejected on intake.

Citation checks. All 30 cited primary sources were searched, and every
one exists; none is fabricated. Numbers verified against the authors'
PDFs: Hartley & Schwarz, Wang & Zhao, Pan & Peng, Harvey–Mazzoleni–Melone,
Cederburg et al., Kurov et al., Liu & Tsyvinski, Apte, Onishchenko, Krohn &
Vala, and Parfenovich. Corrections applied inline: the Pan & Peng SSRN id,
Stamos's pages and a claim that goes beyond his abstract, and the
Parfenovich SSRN ids. Not verified, because SSRN and ScienceDirect
blocked the full text: the Batista da Silva & Fernandes Sharpe/Sortino
figures (A15), and Kayacetin's 0.45%/month US alpha (A14; the 8-day window
definition was confirmed).

Quick sanity checks, not WFO results. Simple timing rules on one
instrument were checked with plain pandas on adjusted daily closes, cash
earning 0 and 1 bp per side. Script and output:
`research/allocation/artifacts-2026-09-23-web-batch/`. These Sharpes use raw
daily returns without a risk-free rate, which puts SPY at 0.91 on the
pinned window. Compare them with each other, not with the snapshot's
0.78.

| Rule | Pinned 2021-02 → 2026-04 | Long 2011-03 → 2026-04 |
|---|---|---|
| SPY buy-and-hold | Sharpe 0.91, CAGR 15.1%, MaxDD -24.5% | 0.84, 13.8%, -33.7% |
| IEF buy-and-hold | -0.17, -1.6%, -21.4% | 0.38, 2.3%, -23.9% |
| A10 IEF last 3 days of month only (14% invested) | **0.96, +2.6%, -2.2%** | **1.08, +2.5%, -2.6%** |
| A10 TLT last 3 days of month only | 0.62, +3.3%, -4.7% | 0.81, +4.1%, -7.8% |
| A12 rebalancing tilt (SPY → IEF in last 4 days after an equity-led month) | 0.97, 15.8%, -21.8% | 0.91, 14.7%, -33.7% |
| A14 SPY turn-of-month 8-day window, else cash | 0.26, 2.1%, -20.7% (in-window days *worse*: 3.0 vs 8.1 bp/day) | 0.70, 6.9%, -20.7% |
| B5 SPY scaled by inverse 21-day variance, capped 1.0x | **1.02, 10.2%, -10.1%** (72% avg exposure) | **0.94, 9.3%, -13.8%** |
| A7 (existing) TLT on the day before FOMC | 0.18 (41 events) | 0.39 (120 events) |

Folded into existing work (no new entry):
- *Commodity roll-yield carry*, proposed by two reports → A2. The new
  sources were added there, and USCI was noted as the benchmark.
- *Pre-FOMC long Treasury* → A7. The Hillenbrand (RFS 2025) source and
  the day -1 sanity check were added there.
- *Global Equities Dual Momentum (SPY/VEU/AGG/BIL), Antonacci 2014*: same
  mechanism as `dual_momentum`, which is already queued as
  `RESEARCH_SNAPSHOT.md` §6 Tier 1 #2. Use Antonacci's exact decision tree
  as that retest's frozen reference rule. It is supported by Moskowitz,
  Ooi & Pedersen (JFE 2012), verified.

Rejected on intake:
- *Sovereign duration timing via term spread and real yields* (Ilmanen, JF
  1995, a real paper). Same mechanism as A5 Treasury term-structure
  factors, closed NO-GO: static SHY beat the curve-slope rotation, 0.90 vs
  0.19 Sharpe (`research/allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md`). A
  stronger citation doesn't change a measured result.
- *Equity pre-FOMC drift / FOMC even-week cycle* (Cieslak, Morse &
  Vissing-Jorgensen, JF 74(5), 2201–2248, 2019). Refuted out of sample by
  the report's own sources: Kurov, Wolfe & Gilbert, FRL 40 (2021), 101781,
  where the drift "essentially disappeared after 2015", and Uppal, where it
  was gone by 2004. The report listed it only to prevent re-proposal.

Scope note on the four crypto entries (A15, A16, B9, B10). Crypto
trading is parked by the owner's choice. These only matter if a spot-BTC
sleeve is opened on Alpaca. They are kept as `untriaged` and are not queued.

# A. Active strategy replication queue

### A10. Month-end Treasury duration sleeve (IEF/TLT, last 3 trading days)
- [x] Status: resolved 2026-09-24
- Idea: Treasury prices may rise near month-end as bond indexes extend their interest-rate exposure and funds buy Treasuries to match.
- How it works: Use the trading calendar to find the last trading day of the month. Buy IEF or TLT at the close about 4 trading days before month-end. Sell at the last trading day's close and hold cash otherwise.
- Evidence: Our result: the standalone premium held out of sample. The frozen IEF rule had a Sharpe of 0.96 at 1 basis point. Sharpe is return relative to volatility. The SPY-funded overlay added nothing. The overlay's Sharpe was 0.909 versus 0.896 for SPY. The overlay had a worse maximum drawdown, the largest peak-to-trough loss. The walk-forward run halted with winner stability 5/17, which means the most common winning setting was selected in 5/17 rounds of tuning and testing. Paper (Hartley and Schwarz, 2019): Sharpe was around 1 and excess return about 20 basis points per month at the 10-year maturity.
- Data: Free adjusted closes for IEF and TLT are in `ohlcv` from 2010. A trading calendar is the only other input.
- Next: none stated
- Full entry: [research/candidates/month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md](candidates/month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md)

### A11. Pre-Treasury-Refunding-Announcement long TLT
- [ ] Status: untriaged
- Idea: Investors may earn a premium for bearing interest-rate risk while future Treasury supply is uncertain.
- How it works: Get the Quarterly Refunding Announcement dates from the Treasury website. Buy TLT at the close two trading days before each announcement. Sell at the close the day before the announcement and hold cash otherwise.
- Evidence: Our result: none stated. Paper (Wang and Zhao, 2025 draft): across 129 announcements from 1991 to 2023, 30-year bonds earned 24.3 basis points on pre-announcement days versus 1.9 on other days, and 10-year bonds earned 12.6 versus 1.8. The reported annualized Sharpe, return relative to volatility, exceeds four and comes from about 4 invested days a year. It is therefore unsuitable for comparison with always-invested strategies.
- Data: Treasury's website is free. Build the date list by hand, with about 130 events overall and about 20 in the pinned test window. The small sample is the main statistical risk.
- Next: Build the announcement date list and test with A10 as a Treasury event calendar sleeve funded from idle cash.
- Full entry: [research/candidates/pre-treasury-refunding-announcement-long-tlt.md](candidates/pre-treasury-refunding-announcement-long-tlt.md)

### A12. Month-end equity-vs-bond rebalancing-flow tilt (SPY ↔ IEF)
- [ ] Status: untriaged
- Idea: Funds that restore their 60/40 mix may create predictable demand for stocks or bonds near month-end.
- How it works: Compare stock and bond returns so far that month. In the final days, the proposed fund switch favors IEF after stocks outperform bonds and SPY after equity losses. The paper tested a long-short futures trade. Our check was one-sided: it held IEF in the last four days after an equity-led month and otherwise held SPY.
- Evidence: Our result: the month-end check showed a mild improvement over SPY, with drawdown unchanged. Sharpe, return relative to volatility, was 0.97 versus 0.91 on the pinned window and 0.91 versus 0.84 on the long window. A single-band daily threshold check gave 0.94 versus 0.91 on the pinned window and 0.89 versus 0.84 on the long window. The signal fired on only about 1% of days, so the effect is too small to judge without the paper's averaged signal. Paper (Harvey, Mazzoleni and Melone, 2025, revised 2026): the long-short futures rule earned 10.20% annual excess return at 9.17% volatility, with Sharpe 1.11 from Sept 1997 to Mar 2023. The payoff was strongest when expected stock-market volatility was high. The two-way long-only switch between SPY and IEF is an untested adaptation of that rule; only the one-sided check above was run.
- Data: Free SPY and IEF closing prices are in `ohlcv`.
- Next: Test the month-end tilt with A10. The daily threshold result needs the averaged signal to judge.
- Full entry: [research/candidates/month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md](candidates/month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md)

### A13. Factor momentum across smart-beta ETFs
- [ ] Status: untriaged
- Idea: Factor returns persist, so the equity factors that did best recently may keep leading. Factor funds (exchange-traded funds that target a factor) can capture this.
- How it works: At each monthly rebalance, rank QUAL, VLUE, MTUM, USMV and SIZE by trailing 1–12-month return. Hold the fund that ranks first and repeat the ranking next month.
- Evidence: Our result: none stated. Paper (Ehsani and Linnainmaa, 2022): factor momentum explains all forms of individual stock momentum in the authors' study. They test stock-level factors with long and short positions. The long-only funds retain market exposure, and the proposed portfolio will remain highly correlated with SPY.
- Data: Free fund data, absent from the database. The funds start in 2011–2013, early enough for the pinned window.
- Next: none stated
- Full entry: [research/candidates/factor-momentum-across-smart-beta-etfs.md](candidates/factor-momentum-across-smart-beta-etfs.md)

### A14. Turn-of-month equity/T-bill rotation (institutional rebalancing)
- [ ] Status: untriaged; recommend not queuing; the pinned window failed
- Idea: Equity returns may be stronger around month boundaries, when payroll, pension and retirement flows cluster.
- How it works: Hold SPY for the last 4 trading days of the month and the first 4 of the next. Switch to Treasury bills after that window and hold them until the next month-end window.
- Evidence: Our result: the pinned check failed. SPY averaged 3.0 basis points per day inside the window versus 8.1 outside. The check was positive only on the long window. Its Sharpe was 0.70, still below SPY's 0.84. Sharpe is return relative to volatility. Paper (Kayacetin, 2026): about 10 basis points a day inside the window versus about 0 outside, across 30 countries from 1994 to 2023. The effect disappeared for about a decade after publication and later returned. The report's claim of 0.45% U.S. excess return per month is unverified.
- Data: Free.
- Next: Keep out of the queue because the pinned window failed.
- Full entry: [research/candidates/turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md](candidates/turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md)

### A15. Bitcoin upside-vs-downside semivolatility timing *(crypto — see scope note)*
- [ ] Status: untriaged
- Idea: Reduce spot Bitcoin exposure when the sum of squared downside returns rises. Allow large upside moves without the same reduction.
- How it works: Sum squared gains and squared losses separately. Reduce the spot Bitcoin position when downside volatility rises. Large upside moves alone do not trigger a cut.
- Evidence: Our result: none stated. Paper (Batista da Silva and Fernandes, 2026): the abstract claims substantially stronger risk-adjusted performance. Sharpe is return relative to volatility. The reported Sharpe change from 0.740 to 0.811, Sortino change from 1.256 to 1.704 and the 100%-cap specification are unverified.
- Data: Free daily Bitcoin data are already in the database.
- Next: Get the paper and verify the numbers and the claimed 1.0x cap before building.
- Full entry: [research/candidates/bitcoin-upside-vs-downside-semivolatility-timing-crypto.md](candidates/bitcoin-upside-vs-downside-semivolatility-timing-crypto.md)

### A16. Bitcoin time-series momentum *(crypto — see scope note)*
- [ ] Status: untriaged
- Idea: Bitcoin's recent gains may persist as news about adoption spreads slowly and traders follow one another.
- How it works: Choose one fixed 1–4-week window to measure Bitcoin's return. Hold spot Bitcoin while that return is positive and hold cash otherwise.
- Evidence: Our result: none stated. Paper (Liu and Tsyvinski, 2021): the 1–4-week finding applies to Bitcoin. Ethereum was significant only at 1 day, and Ripple only at 1–5 days. Paper (Han, Kang and Ryu, 2023): for long-only market-level trend rules, the best grid setting, a 28-day lookback and 5-day hold, had Sharpe 1.51 versus 0.84 for the market after realistic costs. Sharpe is return relative to volatility. Momentum across coins was almost nonexistent. The claim that the short side loses money is unverified because the full text was blocked. Paper (Grobys et al., 2025): volatility management reduced crashes for momentum across coins. Applying it to Bitcoin's own trend is an extrapolation.
- Data: Free Bitcoin data are already in the database.
- Next: Choose a single fixed measurement window without searching for the best one. For the Han, Kang and Ryu lead, freeze a local range and discount the best grid result.
- Full entry: [research/candidates/bitcoin-time-series-momentum-crypto.md](candidates/bitcoin-time-series-momentum-crypto.md)

### A17. ENSO-conditioned soft-commodity allocation
- [ ] Status: untriaged; low; the ETF proxies don't cover most of the studied contracts
- Idea: Use the El Niño–Southern Oscillation (ENSO) state and price measures to forecast soft-commodity futures.
- How it works: Combine the Niño 3.4 climate measure with price measures in a ridge model. The model forecasts coffee, cocoa, sugar, cotton and orange-juice futures. The entry leaves trade timing and position sizes open.
- Evidence: Our result: none stated. Paper (Apte, 2026): cost-adjusted out-of-sample Sharpe, return relative to volatility on data reserved for testing, was 1.05. ENSO adds about 0.10 to the Sharpe of a model that uses only prices. Climate alone adds negligible predictive value. Price measures account for most of the reported gain.
- Data: The paper used ICE futures from Datastream and WRDS. Most exchange-traded notes for coffee, cocoa and cotton were delisted, which limits feasibility. CANE (sugar), CORN, SOYB and WEAT remain and are already in `ohlcv`.
- Next: none stated
- Full entry: [research/candidates/enso-conditioned-soft-commodity-allocation.md](candidates/enso-conditioned-soft-commodity-allocation.md)

# B. Risk and exposure overlays

### B5. Volatility-managed SPY holding (inverse realized variance, capped 1.0x)
- [ ] Status: untriaged; shortlist
- Idea: Reduce the SPY weight as recent return variance rises, cap the weight at 1.0x and keep the remainder in Treasury bills.
- How it works: Set the sizing constant in advance and measure return variance over the previous 21–63 days. Divide the constant by that variance to set the SPY weight, up to 1.0x. Hold the rest in Treasury bills.
- Evidence: Our result: with the constant set from the median of past variance to avoid using future data, the pinned check raised Sharpe, return relative to volatility, to 1.02 versus 0.91 and reduced maximum drawdown, the largest peak-to-trough loss, to -10.1% versus -24.5%. Compound annual growth fell to 10.2% versus 15.1%. The long window moved in the same directions. Paper (Moreira and Muir, 2017): the original rule can add leverage. Paper (Cederburg et al., 2020): real-time versions of 103 strategies generally had lower Sharpe and certainty-equivalent returns, with the market factor an exception in related work. Paper (Harvey et al., 2018): Sharpe gains were limited to risk assets such as stocks and credit, though extreme outcomes shrank across asset classes. Paper (Alankar et al., 2026): volatility-managed SPX Sharpe was 0.407 versus 0.335 over 2000–Jan 2026, mostly during the 2000-2004 decline. From 2003 the gap fell to 0.017 (0.488 versus 0.471). Expect the capped version to cut drawdown, not raise Sharpe. **2026-12-02 clarification:** The printed dates are requested bounds, not verified matched scoring dates; the input rows and calibration endpoints were not saved. See the [follow-up](candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md#follow-up-2026-12-02).
- Data: Free SPY prices are the only input.
- Next: Shortlist for the open decision on how much to hold in SPY.
- Full entry: [research/candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md](candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md)

### B6. VIX/VIX3M term-structure sizing of the index holding
- [ ] Status: untriaged; low; B5 covers the same need with better evidence
- Idea: An inverted VIX curve can signal pressure on investors to cut leveraged positions.
- How it works: Divide VIX by VIX3M. When the ratio rises above about 0.95, trim the SPY position and keep some exposure. Restore the SPY weight quickly when the ratio returns to normal. The entry gives no trim size.
- Evidence: Our result: none stated. Paper (Simon and Campasano, 2014): the VIX futures basis reflects a futures risk premium. The paper does not support SPY timing. Practitioner evidence (Macrosynergy, 2018): inversion has predicted positive subsequent S&P returns, which argues against reducing exposure on inversion. The thresholds come from Six Figure Investing.
- Data: Free daily ^VIX and ^VIX3M data. VXV history starts in 2007-12.
- Next: Verify VIX3M availability by the intended decision cutoff and resolve the 12 Cboe–Yahoo discrepancies before evaluating a distinct sizing hypothesis.
- Full entry: [research/candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md](candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md)

### B7. Excess Bond Premium (EBP) intermediary-risk overlay
- [ ] Status: untriaged; blocked on point-in-time data
- Idea: Reduce SPY when the excess bond premium widens sharply. The premium is the credit spread after expected default, and a rise can signal strain on dealers' balance sheets.
- How it works: Track the excess bond premium, the credit spread after allowance for expected default. Trim the SPY holding when the premium widens sharply. The entry gives no threshold or rule for restoring the weight.
- Evidence: Our result: none stated. Paper (Gilchrist and Zakrajšek, 2012): evidence for the credit-market mechanism. No result is stated for the SPY sizing rule.
- Data: Today's Federal Reserve monthly CSV can revise the entire history. A version known on each date is needed for a clean test, and archived monthly copies are not known to be public.
- Next: Seek archived monthly versions. If testing with a lag instead, state the remaining data caveat explicitly.
- Full entry: [research/candidates/excess-bond-premium-ebp-intermediary-risk-overlay.md](candidates/excess-bond-premium-ebp-intermediary-risk-overlay.md)

### B8. Stock–bond correlation-regime duration overlay
- [ ] Status: untriaged
- Idea: When stocks and Treasuries have positive correlation, move the defensive sleeve to Treasury bills. Allow bonds with interest-rate exposure when correlation is clearly negative.
- How it works: Check whether stocks and Treasuries tend to move together. If so, move the defensive sleeve from IEF or TLT to Treasury bills. Allow IEF or TLT again when stock and Treasury returns clearly move in opposite directions.
- Evidence: Our result: none stated. Paper (Laipply and Madhavan, 2026; McMillan, 2026): the sources study stock–bond correlation. Neither tests the exact switching rule.
- Data: Free data for SPY, IEF or TLT, and SHY or BIL.
- Next: Revisit once a Treasury duration sleeve exists.
- Full entry: [research/candidates/stock-bond-correlation-regime-duration-overlay.md](candidates/stock-bond-correlation-regime-duration-overlay.md)

### B9. Bitcoin/equity shared-risk budget *(crypto — see scope note)*
- [ ] Status: untriaged; only relevant if a BTC sleeve exists
- Idea: Bitcoin and SPY may offer little diversification when Bitcoin is highly sensitive to stock returns.
- How it works: Track how sensitive Bitcoin has been to stock returns over a recent window. If that sensitivity is high, count Bitcoin and SPY together when judging portfolio risk. In that case the pair gets no diversification credit.
- Evidence: Our result: none stated. Paper (Drexler, Guettler and Sun, 2026): Bitcoin's sensitivity to equity returns rose and became statistically significant around 2020. The proposal controls risk.
- Data: Free.
- Next: Revisit only if a Bitcoin sleeve exists.
- Full entry: [research/candidates/bitcoin-equity-shared-risk-budget-crypto.md](candidates/bitcoin-equity-shared-risk-budget-crypto.md)

### B10. Extreme-greed Bitcoin de-risking *(crypto — see scope note)*
- [ ] Status: untriaged; low
- Idea: Extreme readings of the Fear & Greed index may flag a poor time to hold a full Bitcoin position.
- How it works: Watch the alternative.me Fear & Greed index. When it reaches "Extreme Greed", trim the existing long Bitcoin position. The entry gives no cut size or rule for restoring the position.
- Evidence: Our result: none stated. Paper (Onishchenko, 2026): a short sale of spot Bitcoin funds earned 0.24% abnormal return over 5 days, or 12.10% annualized before borrow costs. The sample is short because the funds launched in Jan 2024. Cutting a long position is untested, and the report cites contradictory 2026 evidence.
- Data: The alternative.me Fear & Greed index is free.
- Next: none stated
- Full entry: [research/candidates/extreme-greed-bitcoin-de-risking-crypto.md](candidates/extreme-greed-bitcoin-de-risking-crypto.md)

# C. Portfolio-construction and research methods

### C3. Hierarchical Risk Parity (HRP) allocation across sleeves
- [ ] Status: untriaged; method; defer until there is more than one non-equity sleeve
- Idea: Group sleeves by distances derived from correlation, then repeatedly split groups and allocate by their variance. The method uses no matrix inversion or return forecasts.
- How it works: The method sets weights for existing sleeves. Group sleeves by how closely their returns move together. Split the groups repeatedly and allocate by how much their returns vary.
- Evidence: Our result: none stated. Paper (López de Prado, 2016): source for the allocation method. No tested result is stated here.
- Data: none stated
- Next: Defer until there is more than one non-equity sleeve.
- Full entry: [research/candidates/hierarchical-risk-parity-hrp-allocation-across-sleeves.md](candidates/hierarchical-risk-parity-hrp-allocation-across-sleeves.md)

### C4. Post-publication, exposure-adjusted harness for calendar sleeves
- [ ] Status: untriaged
- Idea: Published calendar effects can fade, so judge a sleeve on what it adds to the whole account after the paper's sample ends.
- How it works: A method for judging calendar and event rules, not a trading rule: freeze the rule before you review data after the paper's sample ends. Compare account Sharpe and drawdown over the same dates, with and without the sleeve. Report return per day invested.
- Evidence: Our result: none stated. Paper: none stated. The method is motivated by documented decay of published effects.
- Data: Data reserved for testing after each paper's sample end. Use the same dates for account comparisons.
- Next: Use as the success criteria in any A10–A12 brief. Before walk-forward optimization, check whether the sleeve's Sharpe exceeds its correlation with SPY times SPY's Sharpe.
- Full entry: [research/candidates/post-publication-exposure-adjusted-harness-for-calendar-sleeves.md](candidates/post-publication-exposure-adjusted-harness-for-calendar-sleeves.md)

### C5. Simple-first correlation-forecast benchmark
- [ ] Status: untriaged; method; apply to B8
- Idea: A simple correlation forecast is the baseline for judging whether a more complex model adds value.
- How it works: A method for judging other models, not a trading rule: use a rolling or exponentially weighted correlation forecast as the benchmark. Require the proposed model to beat it on data reserved for testing. The benchmark applies to the Stock-bond correlation-regime duration overlay.
- Evidence: Our result: none stated. Paper (Stamos, 2025): the abstract proposes a simple forecast of correlation. The report's stronger claim, that simple forecasts perform best, is unverified.
- Data: none stated
- Next: Apply the benchmark to B8 and to any proposed regime or correlation model, including the parked Treasury model.
- Full entry: [research/candidates/simple-first-correlation-forecast-benchmark.md](candidates/simple-first-correlation-forecast-benchmark.md)

# D. Parked hypotheses — cheap falsification only

- Weekend crypto returns → Monday equity return. Mourey, Shahrour &
  Șoiman, *Finance Research Letters* 86, 108661 (2025), verified. The
  effect is asymmetric: only negative weekend returns predict Monday
  declines, and it strengthened after the May 2022 LUNA collapse. The
  information is absorbed at Monday's open, which this account's
  pre-close daily decision cannot capture. Parked.
- Treasury auction-cycle timing. Lou, Yan & Zhang, *RFS* 26(8),
  1891–1912 (2013), verified. The tested trade is a duration-hedged short
  2-year before auctions, which is not reproducible long-only and
  unlevered. Parked. *Decay evidence (batch 2026-09-28), verified:* Fleming,
  Liu & Nguyen, NY Fed Staff Report 1188 (Mar 2026, rev. Jul 2026), Online
  Appendix Table A2. The LYZ-style effect over 2015–2024 is insignificant
  at 2y/3y/7y/10y/30y (2y 1.525 bp, 10y 1.174 bp) and significant only at
  5y (2.621 bp). "Auction-driven price pressure has moderated
  substantially in the post-2014 period," as dealer share fell from ~70% to
  ~17%. This strengthens the park.
- Dash-for-cash turn-of-month in international ETFs (EFA/VEA). Etula,
  Rinne, Suominen & Vaittinen, *RFS* 33(1), 75–111 (2020), verified. It
  supports the mechanism only, and it overlaps A14, which failed its
  sanity check. Parked.
- Auction-conditioned macro-announcement FX premium. Krohn & Vala, SSRN
  5207418 (2025), verified: about 8 bp FX appreciation vs USD when a macro
  release follows a Treasury auction. It needs spot FX and intraday
  timing, and this account has neither. Parked, effectively
  infeasible.
- GDELT Bitcoin media-pressure allocation (BMPI). Parfenovich, SSRN
  6652421 (strategy) / 6626064 / 6542901, verified: Sharpe 2.27 vs 1.38 and
  MaxDD -16.6% vs -32.6% OOS over Dec 2022–Jan 2026. It is single-author,
  its strategy label ("V9") suggests many specifications were tried, the
  permutation test gives p = 0.029, and it layers regime, vol and drawdown
  controls, the complexity pattern §4 warns against. Parked.

---

## 2026-09-28 batch — Commodity positioning, the dollar factor, credit-stress sizing, crypto trend

Source: three web-research reports run from the prompt synced 2026-09-25,
two days after the live-exit-parity finding. None was steered by a focus
section. Report 1 is ChatGPT deep research (8 candidates). Report 2 is a
Gemini "Quantitative Strategy Research Scout" (8). Report 3 is a literature
scan titled "New Trading-Strategy Candidates for a Retail Lab That Can't
Yet Beat SPY" (13, including 3 method notes). 29 were pasted. 9 are added
as full entries and 5 as parked bullets. 11 were folded or merged into
existing, internal or new entries, and 4 were rejected on intake.

Citation checks. 23 new sources and data claims were checked, and
every cited paper exists; none is fabricated. Sources verified in
earlier batches were not re-run. Not re-checked this batch:
Hurst–Ooi–Pedersen, Gertler–Lown and Irwin–Sanders–Yan. Numbers confirmed
against full text or abstracts:
- Harvey–Mazzoleni–Melone (threshold signal)
- Kurth et al. (Table 1)
- Jones–Matsui–Knottenbelt (Table VI)
- Alankar et al.
- Fleming–Liu–Nguyen (Appendix A2)
- Lustig–Roussanov–Verdelhan
- Hollstein et al.
- Saunders et al.
- Filipović–Pelger–Ye
- Gomez Cram–Kung–Lustig
- Albuquerque et al.
- Rapach–Strauss–Zhou
- Boons–Porras Prado
- Harvey et al. 2018
- Grobys et al.
- Liu–Tsyvinski–Wu
- the CFTC COT history

Corrections:
- Three data claims are false.
  - CME and CFTC do *not* publish free historical futures settlements. CME sells them through DataMine, so basis-momentum hits a data wall.
  - FRED truncated the ICE BofA high-yield OAS to 3 years in April 2026, and ALFRED vintages were truncated too. Nothing is cached in `fred_series`.
  - ANFCI is revised back to 1971 every week. Point-in-time vintages exist only from 2011-05-25.
- Wrong counts: the Halloween-paper counts (63/65 positive, 36 significant) match no version of the paper.
- Selective quote: the arXiv vol-managed SPX figure omits that the gain is 0.017 Sharpe after 2003.
- Signal mis-specified: the rebalancing report describes a single 2 pp trigger, but the paper averages bands from 0% to 2.5%.

Unverified: Han–Kang–Ryu's claim that the short side loses money (full text blocked), and the Bitcoin MVRV sources (parked, not checked).

Quick sanity checks, not WFO results. Script and output are in
`research/allocation/artifacts-2026-09-28-web-batch/`. They use yfinance adjusted
closes, 1 bp per side, cash at 0, and raw daily Sharpe (SPY scores 0.91 on
the pinned window), so compare rows with each other only.

| Rule | Pinned 2021-02 → 2026-04 | Long 2011-03 → 2026-04 | 2022 |
|---|---|---|---|
| SPY buy-and-hold | Sharpe 0.91, MaxDD -24.5% | 0.84, -33.7% | -0.71, -24.5% |
| TLT/GLD/DBC 12-month long/flat trend sleeve, standalone | 0.84, -16.9% | 0.51, -18.0% | -0.01, -13.3% |
| **80% SPY + 20% trend sleeve** | **1.00, -19.8%** | **0.90, -27.0%** | -0.70, -19.8% |
| **80% SPY + 20% TLT/GLD/DBC buy-and-hold** | **1.01, -21.1%** | **0.89, -28.5%** | -0.73, -21.1% |
| Rebalancing threshold tilt (A12 variant) | 0.94, -23.0% | 0.89, -33.7% | -0.58, -23.0% |
| UUP / UDN buy-and-hold (dollar context) | 0.73 / -0.02 | 0.40 / -0.19 | 1.03 / -0.80 |

The trend sleeve row is the main result of this batch. A 20%
TLT/GLD/DBC sleeve funded from SPY lifts book Sharpe (1.00 vs 0.91 pinned,
0.90 vs 0.84 long) and cuts drawdown. However, holding the same three ETFs
statically does just as well (1.01 / 0.89). On this evidence the gain comes
from diversification (correlation to SPY is 0.15 pinned, -0.05 long), not
from trend timing. Timing only helped drawdown modestly. This reshapes
`RESEARCH_SNAPSHOT.md` §6 Tier 1 #1: the brief must use static 80/20 as its
benchmark, not just SPY.

Alpaca tradability (checked 2026-09-28 via the Alpaca asset API). Any
build must trade through the live Alpaca path, which buys by dollar
notional, so every leg has to be tradable and fractionable.
- Tradable and fractionable: TLT, IEF, GLD, IAU, DBC, PDBC, UUP, UDN,
  USDU, SGOV, BIL.
- DBC, UUP and UDN carry Alpaca's `ptp_with_exception` flag. They are
  publicly traded partnerships that issue K-1s. UDN is also hard to borrow,
  which doesn't matter for a long position.
- Use the no-K-1 equivalents for anything headed to real money:
  - PDBC for DBC. It gave identical sanity-check results, Sharpe 1.01 static
    / 1.00 trend pinned, and 0.96 / 0.93 over 2016–2026.
  - USDU for UUP. It is long-dollar only; there is no no-K-1 short-dollar
    fund, so A21 on Alpaca becomes "USDU or T-bills".
  - SGOV or BIL for the T-bill leg.
- Gold ETFs (GLD, IAU) are taxed as collectibles (up to 28% on long-term
  gains) in a taxable account.
- The live trader has no rebalance-to-target-weights path for a standing
  sleeve. It does signal buys plus the SPY cash sweep. The blend-era
  rebalance state (`save_rebalance_state`) is the nearest existing code.

Folded into existing work (no new entry):
- *Institutional rebalancing front-run* (report 1's top pick) → A12, with the verified daily-threshold signal added there.
- *Commodity roll-yield timing* → A2.
- *Crypto TSMOM long/flat* and *crypto sleeve volatility cap* → A16.
- *Vol-scaled SPY holding* (two reports) → B5, with the corrected arXiv figure.
- *Treasury auction cycle* → the parked auction-cycle bullet, plus the NY Fed decay evidence.
- *Correlation-adjusted incremental-Sharpe hurdle* → C4.
- *High-yield credit-spread gating* (report 2) → merged into new B12
  with report 1's ANFCI scaler.
- *Slow multi-asset trend on Treasury/commodity/gold ETFs* → `RESEARCH_SNAPSHOT.md` §6 Tier 1 #1 (internal). Its sources are recorded here because §6 is regenerated by the `research-snapshot` skill:
  - Hurst, Ooi & Pedersen, *"A Century of Evidence on Trend-Following Investing,"* *JPM* 44(1), 15–29 (2017), SSRN 2993026.
  - Kurth, Eisler, Rej & Bouchaud, arXiv 2607.01550 (Jul 2026), verified against Table 1. Fast trend (EWM-5-20) fell from Sharpe 0.84 to 0.12 after 2009; slow trend (EWM-50-200) went from 0.70 to 0.40, both ±~0.25. "Trend has effectively vanished for IDX and FXR, while YLD and CMD show no appreciable degradation."
  - Use a single pre-registered slow lookback, and see the sanity check above.
  - Status: tested 2026-09-28, static arm GO (shadow only), trend arm adds nothing → `research/allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve.md`. Move to the snapshot roster on the next `research-snapshot` run.
- *Global Equity Dual Momentum (SPY/VEU/AGG/BIL)* → §6 Tier 1 #2, already folded on 2026-09-23. Nothing new.

Rejected on intake:
- *FOMC even-week equity cycle*: already rejected 2026-09-23 (decayed after 2004/2016; Kurov et al. 2021).
- *FOMC-window Treasury duration* (Hillenbrand, RFS 2025): same mechanism as A7 pre-FOMC Treasury drift, whose retest is `RESEARCH_SNAPSHOT.md` §6 Tier 2 #3. Hillenbrand was folded into A7 on 2026-09-23. Use the report's ±1-day window as A7's variant.
- *Hierarchical Risk Parity*: duplicate of C3; deferred until there are several non-equity sleeves.
- *Deflated Sharpe Ratio*: already in the lab's gate stack (snapshot §3, "NDH/DSR/gate discipline"). The useful residue is to count trials across the whole research program, not just within a sweep. Record that when the snapshot's methods section is next regenerated.

Scope note on crypto entries (A22, B11, parked MVRV). Same as
2026-09-23: crypto is parked by the owner. These matter only if a spot-BTC
sleeve is opened.

# A. Active strategy replication queue

### A18. Commodity hedging-pressure rotation (CFTC Commitments of Traders)
- [ ] Status: untriaged; shortlist
- Idea: Commodity producers may pay a premium to investors who take on the price risk they want to hedge.
- How it works: Each week, use Friday's Commitments of Traders release to rank commodities with liquid, unlevered US funds by how far producers' and merchants' short positions exceed their long positions. Move part of the SPY holding into the top-ranked funds and keep the rest in SPY.
- Evidence: Our result: none stated. Paper (Basu and Miffre, 2013): tests a futures factor with both long and short positions. The proposed version approximates it with funds held long only. Conference slides (Dossani, Kang and Pan, 2025) describe their finding as "more robust after 2009". Their main test requires variance inferred from options prices.
- Data: The free CFTC Disaggregated Commitments of Traders history starts 2006-06-13 in the combined file. The funds need price backfill. Their futures replacement schedules and contract maturities differ from the paper's.
- Next: Benchmark against A3's result, USCI and buy-and-hold DBC.
- Full entry: [research/candidates/commodity-hedging-pressure-rotation-cftc-commitments-of-traders.md](candidates/commodity-hedging-pressure-rotation-cftc-commitments-of-traders.md)

### A19. Emerging-market country equity-premium forecast combination
- [ ] Status: untriaged; low; the sample ends before the regime that matters
- Idea: Combining simple forecasts could identify emerging-market country funds with better return prospects than SPY.
- How it works: Each month, use a fixed set of liquid single-country emerging-market funds. Average the forecasts of several simple predictors for each fund, with no fitted weights. Hold funds whose excess-return forecast exceeds SPY's.
- Evidence: Our result: none stated. Paper (Hollstein et al., 2025): forecast combinations performed very well out of sample, on data reserved for testing, with greater predictability in emerging and frontier markets. The 81-country sample spans up to 145 years and ends around 2015. The paper estimates excess returns for market indexes in their local currencies. US-listed fund returns are untested here.
- Data: Fund prices are free. The macroeconomic inputs need data versions available on each decision date. Later revisions leak information.
- Next: Use only predictors whose release timing can be reconstructed cheaply.
- Full entry: [research/candidates/emerging-market-country-equity-premium-forecast-combination.md](candidates/emerging-market-country-equity-premium-forecast-combination.md)

### A20. Commodity basis-momentum rotation
- [ ] Status: untriaged; blocked on paid futures-curve history
- Idea: Speculators can take on only so much risk across contracts that expire at different times, so differences in futures returns may help predict commodity premiums.
- How it works: For each commodity, subtract the next-nearest futures contract's trailing 12-month return from the nearest contract's trailing 12-month return. Rank commodities by that difference and hold the top-ranked exchange-traded funds.
- Evidence: Our result: none stated. Paper (Boons and Porras Prado, 2019): the signal strongly outperforms benchmark characteristics at predicting commodity spot and term premiums. The abstract rejects hedging pressure as the explanation.
- Data: Historical settlement prices for the nearest and next-nearest contracts are required. CME charges for them, CFTC publishes positions and yfinance has live contracts only. ETF prices alone cannot produce the signal.
- Next: none stated
- Full entry: [research/candidates/commodity-basis-momentum-rotation.md](candidates/commodity-basis-momentum-rotation.md)

### A21. Dollar carry timing via UUP/UDN
- [ ] Status: untriaged; shortlist
- Idea: Use the monthly short-rate gap between dollar-index currencies and the US to choose a dollar position. The Alpaca variant holds USDU when US rates are higher and Treasury bills otherwise.
- How it works: Each month, compare the dollar-index currencies' average short-term rate with the US rate. Hold UDN, which bets against the dollar, if the average is higher. Otherwise hold UUP, which bets on the dollar, or cash in the conservative version.
- Evidence: Our result: in the sanity check, UUP had a Sharpe of 1.03 in 2022, when SPY lost 18%. Sharpe is return relative to volatility. The hedge still needs a test. Paper (Lustig, Roussanov and Verdelhan, 2014): dollar carry delivered large excess returns uncorrelated with known carry strategies. Average forward discount and US industrial production growth forecast up to 25% of dollar-return variation at the one-year horizon. The paper uses developed-currency forwards. USDX is euro-heavy and covers six currencies.
- Data: The database already holds euro-area, Japan and US short rates. The other short rates and UUP and UDN prices are missing. The fund history covers only about two long rate regimes. UUP and UDN issue K-1 tax forms.
- Next: Check central-bank release and effective dates for the selected BIS country-rate series before matching them to the fund and bill histories.
- Full entry: [research/candidates/dollar-carry-timing-via-uup-udn.md](candidates/dollar-carry-timing-via-uup-udn.md)

### A22. Cross-sectional crypto momentum *(crypto — see scope note)*
- [ ] Status: untriaged; low; A16 dominates it on the same evidence
- Idea: Recent winners among the most liquid coins could keep winning while Bitcoin is in an uptrend.
- How it works: Rank the 20 most liquid spot coins by 1–4-week return. Hold the top 3–5 only when Bitcoin is above its 50-day average.
- Evidence: Our result: earlier technical tests on individual coins found no usable edge after fees. Paper (Liu, Tsyvinski and Wu, 2022): market, size and momentum factors explain differences across coins. Han, Kang and Ryu found that momentum ranked across coins was almost absent after realistic costs, while momentum based on each coin's own past returns fared better.
- Data: Free data need a list of liquid coins as it existed on each trading date, including coins that later dropped out. Alpaca's list is narrow.
- Next: none stated
- Full entry: [research/candidates/cross-sectional-crypto-momentum-crypto.md](candidates/cross-sectional-crypto-momentum-crypto.md)

# B. Risk and exposure overlays

### B11. Stablecoin-liquidity crypto risk scaler *(crypto — see scope note)*
- [ ] Status: untriaged; low; one OOS year
- Idea: Stablecoin trading patterns may help predict volatility in Bitcoin and Ether.
- How it works: Use stablecoin volume and upside volatility to forecast the next period's volatility for Bitcoin and Ether. Adjust spot exposure within 0–1× as the forecast changes. The paper's version uses up to 2× leverage. The capped rule is untested.
- Evidence: Our result: none stated. Paper (Jones, Matsui and Knottenbelt, 2026): stablecoin upside volatility cut mean squared prediction error by 9.48%. At a 20% volatility target, return was 46.6%, Sortino 2.77 and maximum drawdown -12.9%, versus 40.8%, 1.96 and -15.8% for the benchmark. Maximum drawdown is the largest peak-to-trough loss. Buy-and-hold returned 89%. The sample covers 4 coins and 3 stablecoins from 2020 to 2024, with only the bullish 2024 held out for testing. The downside-volatility relationship did not hold up out of sample. The paper used up to 2× leverage. The proposed cap is untested.
- Data: Daily open, high, low, close and volume data are free. Reported stablecoin volume differs by venue.
- Next: Freeze one source for stablecoin volume.
- Full entry: [research/candidates/stablecoin-liquidity-crypto-risk-scaler-crypto.md](candidates/stablecoin-liquidity-crypto-risk-scaler-crypto.md)

### B12. Credit/financial-conditions exposure scaler (ANFCI or HY OAS)
- [ ] Status: untriaged
- Idea: Credit stress could help decide when to reduce SPY exposure.
- How it works: Each week, use the Chicago Fed's adjusted financial conditions index or compare the ICE BofA high-yield spread with its moving average. Gradually trim SPY when conditions are tight and getting tighter. Restore exposure as conditions ease.
- Evidence: Our result: none stated. Paper (Saunders et al., 2025): corporate loan spreads from 1999 to 2023 "significantly enhance the prediction of macroeconomic outcomes", with the gains traced to frictions in the supply of credit. The research supports the mechanism only.
- Data: Weekly versions of the Chicago Fed's ANFCI from 2011-05-25 allow a test with data available on each date. Earlier versions are unavailable. FRED has only 3 years of history for the ICE BofA high-yield spread series. ALFRED's historical versions are also truncated. The full history requires ICE directly.
- Next: Check whether the specification can use NFCI vintages from 2011-05-25 onward. If it requires ANFCI or high-yield spreads, verify their own release histories before comparing with B5 on common dates.
- Full entry: [research/candidates/credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md](candidates/credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md)

# C. Portfolio-construction and research methods

### C6. Treasury complexity-factor diagnostic
- [ ] Status: untriaged; method; relevant only once a duration sleeve is being built
- Idea: Identifying the source of a Treasury sleeve's diversification helps judge whether it could pay off in a recession.
- How it works: A method for checking a Treasury sleeve, not a trading rule: when it appears to diversify SPY, check whether the benefit comes from the yield curve's level or slope, or from the paper's fourth factor, which pays off in recessions.
- Evidence: Our result: none stated. Paper (Filipović, Pelger and Ye, online 2026-08-21): the fourth factor substantially reduced pricing errors and paid off in recessions.
- Data: Faithful replication needs the full set of Treasury observations across maturities.
- Next: Use the diagnostic once work on a Treasury duration sleeve starts.
- Full entry: [research/candidates/treasury-complexity-factor-diagnostic.md](candidates/treasury-complexity-factor-diagnostic.md)

### C7. Slow-signal, large-tick prior for any trend or timing idea
- [ ] Status: untriaged; method; apply in the brief for §6 Tier 1 #1
- Idea: After 2008, trend profits held up on contracts with large minimum price increments and collapsed on those with small increments, and fast signals were hit hardest.
- How it works: A method for screening other rules, not a trading rule: for equity indices and currencies, prefer slow signals and reject trend or timing signals that span days to weeks unless the evidence is exceptional.
- Evidence: Our result: none stated for the screen. The difference across contracts and signal horizons is a structural explanation for the failures of earlier strategies built from fast technical signals. Paper (Kurth et al., 2026): after 2008, trend profits collapsed across all signal horizons on contracts with small minimum price increments and held up on large-increment contracts. Fast signals suffered most.
- Data: none stated
- Next: Apply the screen in the brief for §6 Tier 1 #1.
- Full entry: [research/candidates/slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md](candidates/slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md)

# D. Parked hypotheses — cheap falsification only

- CBO deficit-score duration shock. Gomez Cram, Kung & Lustig, *"Can
  Treasury Markets Add and Subtract?"*, NBER WP 33604 (2025), verified:
  yields rise on deficit-increasing bills. A 1 pp deficit/GDP shock is 0.75
  bp one-time, or 6.75 bp if persistent. The effect is small, and most of it
  likely prices intraday, before this account's pre-close decision.
  Building the event database is labour-intensive. Parked.
- Sovereign-auction dealer-capacity reversal. Albuquerque,
  Cardoso-Costa & Faias, *RFS* 37(10), 3149–3187 (2024), verified. The
  signal is primary-dealer *bid-level* elasticity, which isn't public, and
  the sample is Portuguese auctions (per the verifier's background
  knowledge; not in the abstract). Combined with the decay evidence on the
  auction-cycle bullet above, parked, effectively infeasible.
- Sell-in-May / Halloween rotation. Zhang & Jacobsen, *JIMF* 110,
  102268 (2021), verified exists: winter returns about 4% higher across
  62,962 observations. The report's market counts (63 of 65 positive, 36
  significant) match no version of the paper. The SSRN version reports
  58 of 65 positive and 34 significant. The pinned window holds about five
  summers, so it can't adjudicate. Parked.
- Lagged US return → developed-international ETF tilt. Rapach, Strauss
  & Zhou, *JF* 68(4), 1633–1662 (2013), verified: lagged US returns predict
  non-US index returns. US-listed ETFs already absorb same-day US news, and
  the monthly version risks collapsing into plain momentum. Levy &
  Lieberman (ResearchGate only) is unverified. Parked.
- Bitcoin MVRV valuation timing *(crypto)*. Proposed by report 2 as
  parked itself. Its sources were not checked (Mahmudova et al.,
  *Information* 2022; arXiv 2512.07886; arXiv 2607.26188). The report's own
  evidence is that static thresholds decayed across halving epochs.
  Parked.

## 2026-09-30 batch — Leveraged S&P 500 ETF rules (SSO/UPRO) for a taxable account

Source: three web-research reports run from the prompt synced 2026-09-25
with a `## Focus for this run` section restricting scope to rules for
holding, sizing or timing SSO/UPRO in a taxable account
(`/media/thesix/documents/ggTrader/research-prompts/2026-09-30-leveraged-spy-research-prompt.md`).
Report 1 (ChatGPT deep research) treated the prompt as the document under
review and returned a methodological critique plus 8 candidates. Report 2
(Claude) returned 9 candidates and the best-structured evidence. Report 3
(Gemini) returned 8 candidates with precise backtest statistics that have
no locatable source (see citation checks). 25 candidates pasted; after
merging duplicates across reports, 4 new entries added, 2 appended to
existing entries (B5, B6), 1 parked bullet, and 6 rejected on intake.

All three reports agree on the headline, and it is the honest one: no
published timing rule for SSO/UPRO has evidence that it beats buy-and-hold
SPY after tax, and none has shown it beats *static* fractional leverage
(SPY+SSO at ~1.3–1.5x) in the real-ETF era. Static fractional leverage is
the after-tax benchmark any leveraged rule must clear, and it is a bet on
the equity premium, not an edge. It will not beat SPY on Sharpe.

Citation checks. 31 primary sources across the three reports were
searched (three parallel verifiers); every one exists; none is
fabricated. Verified to the digit against the authors' PDFs: Gayed &
Bilello Tables 7/8/9 (CMT Dow Award PDF), Cederburg et al. (53/50 and
0.42/0.46), Bianchi & Goldberg (SSO −11.09% / UPRO −28.24% over 2022–23,
covariance term −2.24/−5.64 pts/yr), Bongaerts–Kang–van Dijk FAJ 76(4),
Brown's 0.0658/0.0125 condition, Ayres & Nalebuff 90%/19%, SetupAlpha's
SPY/TQQQ figures, Arthur Hill's 200-day cross counts, ProShares inception
dates, expense ratios and the SSO 497K after-tax table (19.75% / 17.04% /
index 13.09%, 10y to 2024-12-31). Corrections applied inline: (1) the
"above the 200-day: +14.1% at 14.7% vol; below: −2.3% at 26.5% vol" line
quoted by two reports is misattributed: the volatilities are the paper's
Russell 2000 figures and the S&P return split is not in its text; (2)
van Staden–Forsyth–Li "Smart leverage?" is an arXiv preprint (2412.05431),
not a Feb-2026 *Quantitative Finance* article, and the "de-risk after gains"
finding belongs to arXiv 2506.19200; (3) Simon & Campasano (2014) is a
VIX-*futures* carry paper and does not support a VIX/VIX3M equity-timing
gate; (4) Barroso & Detzel is *JFE* 140(3), 744–767 (2021); the
"doubles / halves Sharpe by sentiment" magnitudes are unverified
(abstract confirms direction only); (5) Harvey et al. cover 60 assets,
pp. 14–33; (6) Smirnov's 1.17x is Thorp's 1926–84 estimate as quoted,
2.40x (1996–2024) is Smirnov's own. Unsourced and treated as invented:
report 3's performance profiles ("1970–2025 CAGR 14.8%, Sharpe 0.81, 2.8
round trips"; "post-1950 Sharpe 0.72, 4.4 switches, 57-day hold";
"2006–2025 VIX/VIX3M CAGR 16.2%") appear nowhere, including QuantConnect,
CXO, quant-investing or proactiveadvisor, and the VIX/VIX3M "2006" start
predates any free VIX3M history. Its stress-panel drawdowns carry no
source either. Nothing from report 3's numbers is carried into an entry.

Data checks. SSO real history from 2006-06-19, UPRO from 2009-06-23
(both verified; `ohlcv` has SSO from 2008-07 and UPRO from 2009-06, both
stale at 2026-07-16; refresh before use). Free VIX3M history: FRED
`VXVCLS` from 2007-12-04; Cboe's own CSV only from 2009-09-18. Anything
before 2006 (2000–02 in particular) is synthetic and must be labelled
so, with financing (T-bill + spread) and the expense ratio declared.
Expense ratios SSO 0.87% net / UPRO 0.89%, fee waiver expired
2026-09-30; recheck. SSO distributes capital gains "at least annually"
(497K), so even buy-and-hold is not fully deferred.

Alpaca tradability (checked 2026-09-30). SSO, UPRO, BIL, SGOV: all
`tradable: true`, `fractionable: true`, no `ptp_*` (K-1) attribute. The
1.0x-margin account is fine; leverage comes from the ETF.

Tax framing (from the reports, verified where marked). Long-term is
*more than* one year, not "12 months" (IRS Pub 550, verified). Whether
SPY/SSO/UPRO are "substantially identical" for wash-sale purposes is
unsettled; model both ways, don't hard-code. Report 2's break-even:
a rule that realizes all gains short-term needs about +2 pts (24%/15%
brackets) to +4.4 pts (top bracket) of pre-tax CAGR over SPY just to tie
SPY after tax, and ~+10 pts to tie static SSO. Illustrative, but it sets
the scale. SPY buy-and-hold is itself taxed on dividends (~1.5%/yr at
qualified rates); the benchmark must be an *after-tax* SPY wealth path.

Quick sanity check, not a WFO result.
`research/allocation/artifacts-2026-09-30-web-batch/leveraged_spy_sanity.py`
(output `.json` beside it): real SSO, dividend-adjusted, 2006-07-01 →
2026-09-29, signal on close t, trade at close t+1, pre-tax, static mixes
daily-rebalanced (idealized):

| Arm | CAGR | Sharpe | MaxDD | Switches/yr |
|---|---|---|---|---|
| SPY | 11.3% | 0.65 | −55.2% | — |
| Static 70/30 SPY/SSO (~1.3x) | 13.0% | 0.62 | −66.9% | 0 |
| Static 50/50 SPY/SSO (~1.5x) | 14.0% | 0.60 | −73.2% | 0 |
| Static SSO (2x) | 15.6% | 0.57 | −84.7% | 0 |
| 200d SMA daily, whole book SSO/BIL | 13.9% | 0.68 | −39.0% | 5.6 |
| 200d SMA daily, sleeve only: 50 SPY + 50 (SSO↔SPY) | 14.1% | 0.68 | −59.5% | 5.6 |
| 10-mo SMA ±2% month-end, sleeve only: 60 SPY + 40 (SSO↔SPY) | 13.5% | 0.65 | −57.9% | 0.9 |

By era (CAGR): 2006-07..2012 SPY 3.9% vs static 50/50 2.2%, 200d
sleeve 3.6%, 10m sleeve 4.8%; 2013..2019 14.6% vs 20.6% / 19.6% / 18.0%;
2020..2026-09 15.4% vs 19.4% / 19.1% / 17.8%. Read: pre-tax, leverage
adds 2–3 pts CAGR over SPY in bull eras and *loses* to SPY across the
2006–2012 stretch; the daily 200-day rules tie static 1.5x on return with
lower drawdown but switch 5.6×/yr, so essentially all of their gain is
short-term and the +2.6 pt pre-tax margin over SPY sits inside the
after-tax break-even band. Only the ~1-switch/yr monthly sleeve and the
static mixes keep deferral. None of this is a verdict; it says the static
and slow-sleeve arms are the only ones worth a brief.

Rejected on intake:
- Whole-book 200-day LRS (SSO ↔ T-bills, daily): the exact
  mechanism of the closed `leveraged_trend_*` arc
  (`research/allocation/leveraged-trend/2026-07-16-leveraged-trend-following-nogo.md`: SMA gate
  to cash + vol overlay on 2x/3x, lost to own buy-and-hold and SPY on
  2019–2026). Report 2 itself labels it "not new." Its verified evidence
  table is kept under A24 as the literature anchor.
- "Dual trend + realized-vol filter" (report 3 #3): SMA gate plus a
  realized-vol step-down is literally the closed arc's design; the only
  change (step to SPY before cash) is A24's off-state. Folded into A24.
- Continuous inverse-variance leverage (report 3 #4): same mechanism
  as B5; folded there.
- RSI(2) / short-hold reversion on UPRO: 30–60 trades/yr, every gain
  short-term, wash sales routine; report 2 calls it an after-tax NO-GO by
  construction, and C7's slow-signal prior applies. Sourcing is a trading
  book only.
- VIX-futures roll-yield harvesting via VXX/SVIX (report 3 #8): out
  of this run's focus, ETN/ETP tail risk (Feb 2018), and the report's own
  data flag (needs futures term-structure history).
- Holding-period-aware exit delay (report 2 D3): a tax-lot policy,
  not a strategy; folded into C8.

### A23. Static fractional leverage: SPY + SSO at ~1.3–1.5x with band rebalancing
- [x] Status: resolved 2026-09-30
- Idea: Modest leverage may raise long-run returns while most taxes on gains remain deferred until the holdings are sold.
- How it works: Hold SPY and SSO in a fixed mix. Rebalance only when SSO goes outside its target band, such as 40–60% for a 50/50 mix. Use new cash first, then sell long-term lots with the highest cost basis if needed.
- Evidence: Our result: The 70/30 mix compounded at 12.00% a year after tax versus SPY's 10.40% on real SSO data for 2006–2026. The lead was +1.6 percentage points at the 24/15 tax rates and +1.55 at 40.8/23.8. The lead was +0.6 points on the synthetic 1993–2006 holdout, the period reserved for testing. The bar set before the run was a lead of at least 1 percentage point a year. The linked study report's funding-cost check, run the same day, found the lead fell below that bar at the Treasury bill rates of that date. Before tax, maximum drawdown, the largest peak-to-trough loss, was −66% versus −55%. Pre-tax Sharpe, return relative to volatility, was 0.61 versus 0.64. The mix trailed SPY before tax in 24% of rolling ten-year windows. In the pre-tax check at 1.5x, the annual return gap against SPY was −1.7 points across 2006–2012, with maximum drawdown −73% versus −55%. It is an allocation, not an edge. Paper (Brown, 2024): 2x beats the index in the long run if annual log return is at least 0.0658 and the daily log-return standard deviation is at most 0.0125. S&P history sits at that boundary. No source tested this SPY and SSO mix after US tax.
- Data: Free. Use real SSO from 2006-06 and label earlier prices as synthetic with financing and fees. Refresh SSO and UPRO in `ohlcv`.
- Next: The owner decides how much drawdown to accept.
- Full entry: [research/candidates/static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md](candidates/static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md)

### A24. Core-satellite slow trend on the leverage sleeve only (off-state = SPY, not cash)
- [x] Status: resolved 2026-09-30
- Idea: Lower leverage during volatile periods may limit losses while the portfolio stays invested in stocks.
- How it works: In the example, keep 60% in SPY as the core. At month-end, put the 40% sleeve in SSO if SPY closes at least 2% above its 10-month simple moving average, or in SPY if at least 2% below. Hold the current position in between.
- Evidence: Our result: The sleeve returned 11.73% a year after tax versus 12.00% for static 1.3x on real SSO data for 2006–2026, or 10.80% versus 11.33% at the top bracket. The sleeve realized $87k in short-term gains versus <$1k and took 195 versus 110 trading days to recover in 2020. Its only gain was a smaller drawdown, −58% versus −66%. The pre-tax sanity check had 0.94 switches a year and gave up 0.5 percentage points of annual return versus static 50/50 for a 15-point shallower drawdown. A static mix with the same average exposure is needed to judge timing skill. Paper (Gayed and Bilello, 2016): At 1.25x the whole-portfolio rule returned 12.5% a year with a −59.0% maximum drawdown versus 9.1% and −86.2% for the S&P. The test used synthetic data from Oct 1928 to Oct 2015, a 1% leverage fee and no switching costs. CXO Advisory (2016) noted that the 1% fee and zero switching friction overstate results and that a sample starting just before 1929 flatters moving-average rules. Zakamulin (2018): without look-ahead, moving-average timing is at best only marginally better than buy-and-hold and statistically indistinguishable. SetupAlpha (2026): a 200-day filter with costs cut TQQQ's drawdown from −81.6% to −57.2% but ending wealth fell from $3.96M to $1.12M. No source tested this SSO sleeve rule.
- Data: Free. Use the same prices, financing and fees as A23 and the tax-lot engine that tracks each purchase for tax purposes.
- Next: Any new sleeve-timing proposal must beat the static 1.3x after-tax result. If briefed, freeze the 10-month rule and ±2% buffer, use 2007–2012 as the test period and compare against static exposure matched to the rule's average.
- Full entry: [research/candidates/core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md](candidates/core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md)

### B13. Drawdown-controlled de-leveraging (Grossman–Zhou / CPPI-style) of the leverage sleeve
- [ ] Status: untriaged; low; cheap frozen-rule test only, after A23
- Idea: Size the SSO sleeve in proportion to how far the portfolio sits above a floor tied to its peak value. Leverage falls as losses deepen and returns with new highs.
- How it works: Set a floor about 20% below the portfolio's highest value to date. Size the SSO position in proportion to the amount above that floor. Cut exposure as losses deepen and add it back when the portfolio makes new highs.
- Evidence: Our result: none stated. Paper (Grossman and Zhou, 1993): In the model, the optimal risky allocation is proportional to portfolio value above the floor. The paper supports the mechanism only.
- Data: Free. Portfolio value is the only input.
- Next: Run only a cheap test of the fixed rule after A23.
- Full entry: [research/candidates/drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md](candidates/drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md)

### C8. Realistic LETF simulation and after-tax accounting standard (method)
- [ ] Status: built, blocked on live data; SPY/SSO fixtures only; Option A capture and registration await separate approval
- Idea: Set a common simulation and tax standard for leveraged exchange-traded fund tests, with signals that use only data available when each order is decided and a static benchmark at the same average exposure.
- How it works: To test a rule, use the prior day's signal for a closing trade or a documented snapshot from about 15:50 Eastern Time with matching prices. Track taxes by purchase lot. Compare after-tax wealth with SPY and a static portfolio at the rule's average exposure.
- Evidence: Our result: the [SPY/SSO offline fixture](allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md) reconciles costs, taxes and terminal cash. The [prospective proposal](allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md) awaits authorized, verified capture and registration. Paper (Sialm and Zhang, 2015, and Avellaneda and Zhang, 2010): none stated.
- Data: Use real SSO from 2006-06 and UPRO from 2009-06. Label earlier prices as synthetic and include financing, fund expenses and daily reset. The tax calculation needs acquisition dates, cost bases and distributions.
- Next: Verify the Option A ledger and forward runner before registering SPY/SSO. Keep A24’s historical NO-GO. Any future A24 or B13 brief needs its own evidence and approval.
- Full entry: [research/candidates/realistic-letf-simulation-and-after-tax-accounting-standard-method.md](candidates/realistic-letf-simulation-and-after-tax-accounting-standard-method.md)

#### Appended to existing entries this batch

B5 (vol-managed SPY): additional sources (batch 2026-09-30). Proposed
again by all three reports, now framed as *conditional* de-leveraging of
the SSO sleeve (1.5x → 1.0x) rather than SPY → cash. Bongaerts, Kang & van
Dijk, *"Conditional Volatility Targeting,"* *Financial Analysts Journal*
76(4), 54–71 (2020), DOI 10.1080/0015198X.2020.1790853, verified:
conventional vol targeting "fails to consistently improve performance in
global equity markets and can lead to markedly greater drawdowns," while
adjusting "only in the extremes" gives higher Sharpe, lower drawdown, low
turnover. Barroso & Detzel, *JFE* 140(3), 744–767 (2021), verified
(abstract): the managed *market* portfolio is the one factor whose gains
survive transaction costs, but "only … when sentiment is high"; the
"doubles / halves" magnitudes quoted by report 1 are unverified.
Bessembinder, *"Returns to Constant Leverage Strategies: General
Principles and Application to Levered Single-Stock ETFs,"* SSRN 5369417
(2025, rev. 2026), verified: constant-leverage underperformance in high
vol is "not due to volatility per se, but because high volatility periods
are characterized by both lower average stock returns and return
reversals." DeMiguel, Martín-Utrera & Uppal, *JF* 79(6) (2024), verified:
the strong modern result is *multifactor*, not single-market. Harvey et
al. cover 60 assets (not ">60"). A sleeve version of B5 would be an
overlay on A23 and must beat A23 static; expect drawdown reduction, not
Sharpe gain (see the 2026-09-28 Alankar et al. note above).

B6 (VIX/VIX3M): additional notes (batch 2026-09-30). Proposed again by
two reports as a full SSO ↔ BIL gate. Do not upgrade. Simon &
Campasano (2014) is a VIX-futures carry paper and does not support an
equity gate (re-verified). Report 3's "2006–2025, CAGR 16.2%, Sharpe 0.72,
9.6 round trips" is unsourced and the window predates free VIX3M data
(FRED `VXVCLS` starts 2007-12-04). Reports 2 and 3 agree on the failure
mode: 2022's grind barely inverted the curve, so the gate stayed levered
through a −50%+ SSO drawdown, while 2020's fast inversion whipsawed it.
~10 switches/yr makes it the worst tax profile of the batch. Only a cheap
frozen-rule test (ratio >1.0 → sleeve to SPY; <0.95 → back) on 2009–2026
against A23, then drop it.

#### Parked this batch — cheap falsification only

- Autocorrelation / variance-ratio leverage regime. Hsieh, Chang &
  Chen, *"Compounding Effects in Leveraged ETFs: Beyond the Volatility
  Drag Paradigm,"* arXiv 2504.20116 (2025), verified: LETF compounding
  beats the target multiple under positive autocorrelation and lags under
  mean reversion; Bessembinder (above) ties rebalancing cost to variance
  ratios. It targets the right quantity (serial dependence) rather than a
  price-vs-SMA proxy, but variance-ratio estimates are noisy and no rule is
  tested. One frozen lookback (1-month/1-week VR over 126 days), monthly,
  vs A23. Parked.

Triage. Against today's bar (*beat SPY, or improve SPY + sleeve*, after
tax): (1) A23 is the only item likely to clear after-tax wealth vs SPY,
and it does so by taking more equity risk, not by skill. The lab cannot
"validate" it, the owner has to decide the drawdown appetite. (2) A24
is the one timing idea worth a brief, and only bolted onto A23's, with the
static same-exposure comparator pre-registered; the internal
`leveraged_trend_*` NO-GO and Zakamulin are the priors against it. (3)
B5-sleeve / B13 are cheap overlays to try on top of A23 after it exists.
Everything else in this batch is closed or parked. C8 is required before
any of it runs.

## 2026-10-25 batch — Crypto only: crash-risk overlays, attention, crypto value, after-tax sleeve mechanics

Source: one web-research report ("Crypto Strategy Scout — Spot-Only
Candidates"), run from the prompt synced 2026-10-20, with a temporary
`## Focus for this run: crypto only` section (spot coins or US spot crypto
ETFs, long/flat, one fixed-time daily decision, 0.25–0.40% per side,
taxable account, free point-in-time data). 18 candidates pasted; 8 new
entries added (A25–A27, B14–B15, C9–C11), 1 appended to an existing entry,
1 data correction appended to #4, 4 parked bullets, 2 rejected on
intake. The report's A4 and B2 (the same stablecoin-supply signal as an
entry rule and as an overlay) are merged into B14 here.

Citation checks (done this session, single pass):
- Verified: Liu & Tsyvinski attention result (NBER w24877 / *RFS*
  2021). Corrected: the report says a "1–2 week" horizon; the authors'
  column gives a one-week effect, +1.84% next-week BTC return per
  one-standard-deviation rise in Google searches. No two-week figure was
  found.
- Verified: Schmeling, Schrimpf & Todorov, BIS WP 1087. The BIS page
  states "a high crypto carry predicts future price crashes" and "up to
  60% p.a."; the CEPR DP20719 version says "sometimes exceeding 40% per
  annum". Not confirmed: the claimed 2026 *Management Science*
  publication (INFORMS returned 403 to fetches, and search didn't surface
  it). Cite the BIS version.
- Verified: Cong, Karolyi, Tang & Zhao, *Management Science*, DOI
  10.1287/mnsc.2024.05875, with a value effect on
  active-addresses-to-market-cap. Search summaries confirm the abstract
  wording; the full text wasn't opened. Disclosures: Cong advises
  Chainlink Labs, Karolyi consults for Avantis. Additional source
  found: Liebi, "Is there a value premium in cryptoasset markets?"
  (Univ. St. Gallen, 652 assets): high active-address-to-network-value
  coins earned about 2.1 pp/week more than low-ratio peers of the same
  size.
- Verified: Mazur & Polyzos, *Journal of Alternative Investments*
  27(4), 110–123 (2025). The abstract confirms R² of 95% on price
  levels, flows several times mining output, and most price moves
  outside ETF hours. Not found: Boon Chuan Lim's "Price Impact of
  Spot Bitcoin ETF Flows". The report itself flags that two summaries
  conflict (+0.20% vs +53 bp per $100M). Treat the next-day predictability
  claim as unverified.
- Verified: Kristoufek, *FRL* 43, 101991 (2021): no support for
  stablecoins pushing up crypto prices.
- Verified: Kumar, *Managerial Finance* 48(5), 821–829 (2022):
  August 2015 to August 2021, +21.77%/yr over BTC buy-and-hold.
- Verified: Dambra, Glover, Lee & Quinn, "Exchange-Traded Funds and
  the Wash Sale Loophole," *Management Science* (online 2026-04-03).
- Verified: Llanos, arXiv 2607.03124 (Open Bitcoin Metrics, Zenodo
  archive).
- Wash-sale status checked, secondary sources only: direct crypto is
  still outside §1091 and spot ETFs are inside it. Extension drafts (for
  example a December 2025 "PARITY Act" discussion draft) are not enacted.
  The IRS site and bill status were not checked directly.
- Not checked: Griffin & Shams (*JF* 2020; known real), Ante et al.,
  Saggu, Bianchi et al., Palazzi et al., Borri et al. *ARFE* 2026,
  Willenbrock (known real), Cong–Landsman–Maydew–Rabetti (known real),
  Memon et al. (*AIJMR*), Vojtko & Dujava, Lim's halving paper, and Chi,
  Chu & Hao.

Data claims checked against live sources (2026-10-25):
- Yahoo `BTC=F` CME continuous runs from 2017-12-18, `BTC-USD` from
  2014-09-17, `IBIT` from 2024-01-11 and `NGHT` from 2026-04-08.
- Binance `data.binance.vision` monthly BTCUSDT perpetual funding files
  run from 2020-01 to 2026-09 (81 files).
- Wikipedia daily pageviews for "Bitcoin" are available via the Wikimedia
  REST API from 2015-07-01.
- Our own `ohlcv` crypto history starts 2023-01-01, with daily bars ending
  2026-06-07. It is too short for any of these tests, so use free Yahoo or
  exchange dumps.

Alpaca tradability (`get_asset`, 2026-10-25): `BTC/USD` (crypto
class: tradable, fractionable, not shortable, not marginable), `IBIT` and
`FBTC` (tradable, fractionable, options listed, no `ptp_with_exception`,
so no K-1). Tax traps: spot ETFs are securities, so the wash-sale rule
applies to them. Staking rewards are ordinary income on receipt (Rev.
Rul. 2023-14).

Rejected on intake:
- CME futures-expiration window: the report's own source documents a
  sign flip after BITO launched (2017–2021 pattern reversed). A sign flip
  on a short sample is the overfit signature.
- Halving issuance shock: four events in total, so there is no
  statistical power. The supporting SSRN paper is unverified.

#### Appended to existing entries this batch

- Crypto session directionality (2026-07-19 batch, deprioritized
  bullet): new return-based source (Mazur & Polyzos, above). See the
  dated note appended there, with this session's IBIT sanity check
  (`research/crypto/artifacts-2026-10-25-crypto-web-batch/`).
- #4 crypto funding-rate carry: data note appended. Binance public
  dumps hold funding from 2020-01, which matters for B14 (signal use
  only).

# A. Active strategy replication queue

### A25. Investor-attention shock timing (BTC long/flat, weekly) *(crypto)*
- [ ] Status: untriaged
- Idea: A surge in retail interest may foreshadow higher Bitcoin returns the following week.
- How it works: Measure weekly attention to Bitcoin on a standard scale relative to its prior four-week average. At each weekly decision, hold Bitcoin if the score exceeds a fixed threshold. Hold Treasury bills otherwise.
- Evidence: Our result: none stated. Paper (Liu and Tsyvinski, 2021): The estimated change in Bitcoin return one week ahead was +1.84% per standard deviation in Google searches. The same paper reports a larger coefficient for momentum. The paper did not test the proposed switch between Bitcoin and cash against simply holding Bitcoin after costs.
- Data: Free Google Trends values change with the download window. Verified Wikipedia pageviews start on 2015-07-01 and do not get revised. Pageviews are an unvalidated substitute for the paper's measure.
- Next: Require an improvement over A16's 1 to 4 week Bitcoin momentum on the same days. An estimated 10 to 25 switches a year would cost about 0.6% per round trip. Nearly all gains would be short-term. Those costs and taxes could rule out the idea.
- Full entry: [research/candidates/investor-attention-shock-timing-btc-long-flat-weekly-crypto.md](candidates/investor-attention-shock-timing-btc-long-flat-weekly-crypto.md)

### A26. Crypto value tilt: active addresses to market cap (long-only, large coins) *(crypto)*
- [ ] Status: untriaged; low; data revisions, survivorship and a smaller premium in the long-only version
- Idea: Coins with more on-chain activity relative to their market value may earn higher returns.
- How it works: Each month, rank the 10–20 most liquid coins by active addresses divided by market cap. Hold the top third until the next monthly ranking.
- Evidence: Our result: none stated for this rule. An earlier technical study found borderline coins as the universe widened and never found a strong one. Paper (Cong, Karolyi, Tang and Zhao, 2026; Liebi, year not stated): The former studies a factor that buys one group and shorts another across more than 4,000 assets. Liebi reports a premium of about 2.1 percentage points per week for the same ratio across 652 assets. The proposed monthly version buys only large coins and is untested.
- Data: Coin Metrics community series can be revised. C11 addresses revisions for Bitcoin only. The list of liquid coins must reflect what was known on each date, and Alpaca supports few coins.
- Next: Save snapshots now and treat backfilled data as unavailable at the time. Compare with a static holding of the same universe and with Bitcoin alone.
- Full entry: [research/candidates/crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto.md](candidates/crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto.md)

### A27. Lagged spot-ETF flow persistence *(crypto)*
- [ ] Status: parked; infeasible for walk-forward until about 4+ years of self-archived point-in-time flows exist
- Idea: Money flowing into US spot Bitcoin exchange-traded funds (ETFs) may predict the next day's Bitcoin return.
- How it works: Each day, total net flows into US spot Bitcoin ETFs over the 5 days through yesterday. Use the full Bitcoin weight for a positive total and a reduced weight otherwise. Keep the current weight within the rule's no-change range.
- Evidence: Our result: none stated. Paper (Mazur and Polyzos, 2025): The verified result links flows to price levels at the same time. Next-day prediction rests on a paper that was not found, and two summaries disagree about the size of the effect.
- Data: Free Farside flows start on 2024-01-11, under 3 years and too short for a test across multiple periods. Some issuers report late, so past totals do not show what was available at decision time.
- Next: If the owner wants the option, start a low-cost archive of the flows available at each decision. Require an improvement over A16 on the same days.
- Full entry: [research/candidates/lagged-spot-etf-flow-persistence-crypto.md](candidates/lagged-spot-etf-flow-persistence-crypto.md)

# B. Risk and exposure overlays

### B14. Crypto-carry (futures basis) crash-risk trim *(crypto)*
- [ ] Status: untriaged
- Idea: An unusually wide gap between Bitcoin futures and spot prices may signal a higher risk of a crash.
- How it works: Daily, annualize the gap between front-month CME Bitcoin futures and spot, then cross-check with perpetual futures funding. Trim Bitcoin when the gap is in the highest tenth of its recent values, for example to 60–70% of target. Restore the target when the gap normalizes.
- Evidence: Our result: none stated. Paper (Schmeling, Schrimpf and Todorov, 2023): High carry predicts crashes, and the paper reports carry up to 60% per year. The paper does not establish negative expected returns or test the proposed trim rule. Bull-run give-up is material, because high carry persists through manias.
- Data: Free Yahoo CME futures history starts on 2017-12-18 and Binance funding history on 2020-01. The continuous futures series needs to account for switches between contracts. Futures settle at a different time from spot. Liquidation history requires paid data.
- Next: Record the benchmarks in advance: static Bitcoin and random trims that spend the same amount of time at reduced weight. Check Binance's terms for research downloads.
- Full entry: [research/candidates/crypto-carry-futures-basis-crash-risk-trim-crypto.md](candidates/crypto-carry-futures-basis-crash-risk-trim-crypto.md)

### B15. Stablecoin net-issuance regime / contraction de-risk flag *(crypto)*
- [ ] Status: untriaged; low
- Idea: A shrinking stablecoin supply may signal that less dollar capital is available to buy crypto.
- How it works: Use mint and burn records to measure the combined supply change for USDT and USDC over the prior 7–28 days. Cut Bitcoin weight when the decline passes a threshold. Never add exposure based on this signal.
- Evidence: Our result: none stated. Paper (Griffin and Shams, 2020; Ante, Fiedler and Strehle, 2021; Saggu, 2022; Kristoufek, 2021): The evidence covers intraday or event-based effects and disputes which way causality runs. Kristoufek was verified and found no support for issuance lifting prices. The daily rule is a proposed mechanism only.
- Data: Rebuild supply from on-chain issuance and redemption events from about 2019. The chain records do not change. Aggregator histories may be revised.
- Next: Require an improvement over A16. Consider a single overlay study for B1, B11 and B14, with one pre-registered winner.
- Full entry: [research/candidates/stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md](candidates/stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md)

# C. Portfolio construction and methods

### C9. Spot-coin tax-loss harvesting without wash-sale disallowance *(crypto, tax mechanics)*
- [ ] Status: untriaged; applies only if a BTC sleeve is opened; affects the choice between coins and an ETF
- Idea: Hold Bitcoin directly. In the proposed rule, sell and immediately rebuy a lot once its loss passes the 15 to 20% threshold to record the loss and keep the exposure.
- How it works: A tax method for a direct Bitcoin holding. The proposal sells and immediately rebuys a lot once it is more than 15–20% below cost to realize the loss and keep Bitcoin exposure.
- Evidence: Our result: none stated. Paper (Cong, Landsman, Maydew and Rabetti, 2023; Dambra et al., 2026): The former concerns harvesting behavior and was not re-checked. The latter was verified and concerns ETF swaps. A swap between IBIT and FBTC remains a gray area.
- Data: The idea needs tax lots only. The entry flags a cost of 0.25% per side for spot coins versus a commission-free ETF.
- Next: If a Bitcoin allocation is opened, the idea needs a tax adviser's sign-off before any real use. The lab does not validate this construction decision. The law may change, and same-day rebuys are untested under the economic-substance doctrine.
- Full entry: [research/candidates/spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md](candidates/spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md)

### C10. Wide-band rebalanced BTC sleeve against SPY (diversification return) *(crypto)*
- [ ] Status: untriaged
- Idea: Rebalancing may add more to performance when the gap between Bitcoin and SPY returns varies widely.
- How it works: Set a 5–10% Bitcoin target alongside SPY. Buy or sell Bitcoin to restore the target only when its weight leaves a wide band, for example ±50% of target.
- Evidence: Our result: none stated. Paper (Willenbrock, 2011; Borri et al., 2026): The first addresses diversification return and was not re-checked. The second, unchecked, says small allocations capture most of the diversification gain. The report's unchecked table shows a Bitcoin and SPY correlation of about 0.33 to 0.39 outside crises and 0.56 to 0.60 in the 2020 and 2022 drawdowns.
- Data: Free Yahoo daily Bitcoin data from 2014 were verified.
- Next: Compare with the same initial weight left alone and with SPY alone. Trims realize gains, so pair the rule with C9 and long-term lots.
- Full entry: [research/candidates/wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md](candidates/wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md)

### C11. Point-in-time on-chain series from a local full node (method) *(crypto)*
- [ ] Status: untriaged; method; prerequisite for any Bitcoin on-chain candidate
- Idea: Derive historical Bitcoin metrics from raw chain records so the inputs for each date can be reconstructed.
- How it works: A data method for Bitcoin rules. Use a local full node to build daily measures such as fees and issuance from raw blockchain records. Measures that identify exchanges still need vendor labels.
- Evidence: Our result: none stated. Paper (Llanos, 2026): The verified method supplies daily Bitcoin metrics from a full node. Metrics that identify entities, such as exchange flows, still rely on vendor labels.
- Data: Code is on GitHub and data are on Zenodo. A local node needs about 1 TB and an initial sync.
- Next: The Zenodo archive may be enough for a first pass. The method is a prerequisite for any Bitcoin on-chain candidate.
- Full entry: [research/candidates/point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md](candidates/point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md)

# D. Parked hypotheses — cheap falsification only

- BTC turn-of-month. Kumar, *Managerial Finance* 48(5), 2022,
  verified (2015-08 → 2021-08, +21.77%/yr over buy-and-hold, an
  implausibly large figure). Pre-ETF, single paper, about 12 round trips a
  year, all short-term gains. The SPY turn-of-month A14 and month-end
  Treasury NO-GOs are the priors: check whether it is just SPY beta on
  those days. Frozen rule, post-2021 data only, net of 0.6% round trips,
  vs static BTC. Parked.
- Extreme negative funding as a buy-scheduling filter. Memon,
  Anklesaria-Dalal & Mishra, *AIJMR* 2026 (low-visibility venue,
  unchecked): bottom-decile Binance funding → +0.506% next-24h BTC.
  That is about one round trip of cost, so it is useful only for
  *scheduling* C10 rebalance buys, which adds no turnover. Parked.
- On-chain exchange net inflows. Chi, Chu & Hao, arXiv 2411.06327
  (unchecked): significant only at 1–2 hours, nothing at daily horizon.
  Vendor-labelled and revisable. Parked, nothing at this account's
  cadence.
- Staked ETH exposure. An implementation note rather than alpha. Staking
  rewards are ordinary income on receipt (Rev. Rul. 2023-14), so the
  after-tax yield is about 1.6–1.7%. Relevant only if the book ever holds
  ETH. Parked.

Triage. Today's bar for this batch is *beat BTC buy-and-hold
risk-adjusted after costs and tax, or improve SPY + a small crypto
sleeve over the same weight in plain BTC*.
- (1) A16 (BTC time-series momentum, 2026-09-23 batch) is still the
  anchor. Three of this batch's ideas (A25, A27, B15) are only worth
  anything if they beat it on the same days, so it has to be measured
  first.
- (2) B14 (carry crash trim) is the best new idea. It has a
  structural mechanism, a verified peer-reviewed crash-prediction
  finding, and free unrevised data from 2017 (CME) and 2020 (Binance).
- (3) C10 + C9 decide *how* a BTC sleeve would be held (band
  rebalancing, spot coins for harvesting). They concern construction rather than
  signals, and can't overfit. C9 needs a tax adviser, not the lab.

The session-directionality item is now effectively closed (see its
appended note): the overnight effect reversed after its own ETF
launched.
