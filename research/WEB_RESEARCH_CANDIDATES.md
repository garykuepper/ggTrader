# Web-Sourced Strategy Candidates (Backlog)

This file accumulates. Unlike `RESEARCH_SNAPSHOT.md` and the prompt
files (which are fully regenerated/overwritten each run), this is a running
backlog of externally-sourced ideas that haven't been triaged or tested yet.
Nothing here gets deleted on a "regenerate" pass. A resolved entry stays in
this file as history, marked with its status (see Status below).

## Candidates at a glance

Every candidate with a heading in this backlog, grouped by the batch it arrived in. The status comes first, then the candidate. A ticked box means the candidate is resolved: tested and written up, or closed. A note in parentheses adds a qualifier from the entry. The result is in the entry, not here. After merging a new entry, run `python scripts/candidate_contents.py --write` to refresh this list and the counts.

**67 candidates:** 16 resolved, 47 untriaged, 2 infeasible, 1 built, 1 parked.

**[2026-07-16 batch: Novel Strategy Candidates (non-technical signal categories)](#2026-07-16-batch--novel-strategy-candidates-non-technical-signal-categories)**

- [x] Resolved 2026-07-19: [1. Insider cluster-buying signal (SEC Form 4)](#1-insider-cluster-buying-signal-sec-form-4--resolved-no-go-2026-07-19)
- [ ] Untriaged: [2. Analyst estimate-revision momentum (SUE / earnings-revision breadth)](#2-analyst-estimate-revision-momentum-sue--earnings-revision-breadth)
- [x] Resolved 2026-07-17: [3. Hard-to-borrow / short-interest signal](#3-hard-to-borrow--short-interest-signal--resolved-no-go-2026-07-17-free-data-cut)
- [ ] Infeasible, checked 2026-07-20: [4. Crypto perpetual-futures funding-rate carry (delta-neutral)](#4-crypto-perpetual-futures-funding-rate-carry-delta-neutral--infeasible-for-honest-wfo-checked-2026-07-20)
- [x] Resolved 2026-07-19: [5. Informed liquidity-supplying short sellers ("stealthy shorts")](#5-informed-liquidity-supplying-short-sellers-stealthy-shorts--resolved-no-go-2026-07-19)
- [ ] Untriaged: [6. Form 144 vs. Form 4 "reporting inversion" (insider non-execution)](#6-form-144-vs-form-4-reporting-inversion-insider-non-execution--low-priority) (low priority)
- [ ] Infeasible, checked 2026-07-18: [7. Anomaly-Driven Demand (ADD)](#7-anomaly-driven-demand-add--factor-crowding-rebalancing-pressure--infeasible-checked-2026-07-18)
- [ ] Built, blocked on live data: [8. Retail-attention-conditioned factor anomalies](#8-retail-attention-conditioned-factor-anomalies--built-blocked-on-live-data-2026-07-19)
- [x] Resolved 2026-07-19: [9. Congressional (STOCK Act) trade disclosures](#9-congressional-stock-act-trade-disclosures--resolved-no-go-2026-07-19)
- [ ] Untriaged: [10. DeFi/tokenized-equity 24/7 arbitrage](#10-defitokenized-equity-247-arbitrage--unverified-most-speculative-no-source-located) (unverified, most speculative, no source located)
- [x] Resolved 2026-07-17: [11. MAX effect / lottery-demand anomaly (avoid or fade high-MAX stocks)](#11-max-effect--lottery-demand-anomaly-avoid-or-fade-high-max-stocks--resolved-no-go-2026-07-17)
- [x] Resolved 2026-07-17: [12. Post-earnings-announcement drift (PEAD), lower-coverage names only](#12-post-earnings-announcement-drift-pead-lower-coverage-names-only--resolved-no-go-2026-07-17)
- [x] Resolved 2026-07-17: [13. S&P 500 index-reconstitution deletion overshoot (fade the deletion)](#13-sp-500-index-reconstitution-deletion-overshoot-fade-the-deletion--resolved-no-go-2026-07-17)
- [x] Resolved, infeasible 2026-07-19: [14. Option-implied volatility skew as a return predictor](#14-option-implied-volatility-skew-as-a-return-predictor--resolved-infeasible-2026-07-19)

**[2026-07-19 batch: Master Strategy Candidate Register (evidence-screened, corrected 2026-07-19)](#2026-07-19-batch--master-strategy-candidate-register-evidence-screened-corrected-2026-07-19)**

- [x] Resolved 2026-07-20: [A1. Dynamic FX hedge overlay (carry + value + trend)](#a1-dynamic-fx-hedge-overlay-carry--value--trend--resolved-no-go-2026-07-20)
- [ ] Untriaged: [A2. Commodity carry (standalone)](#a2-commodity-carry-standalone)
- [x] Resolved 2026-07-20: [A3. Commodity medium-term trend](#a3-commodity-medium-term-trend--resolved-no-go-2026-07-20)
- [ ] Untriaged: [A4. Short-term futures-basis reversal](#a4-short-term-futures-basis-reversal)
- [x] Resolved 2026-07-20: [A5. Treasury term-structure factors](#a5-treasury-term-structure-factors--resolved-no-go-2026-07-20)
- [ ] Untriaged: [A6. ETF-implied FX expectations (hedge/unhedged flow signal)](#a6-etf-implied-fx-expectations-hedgeunhedged-flow-signal)
- [x] Resolved 2026-07-20: [A7. Pre-FOMC long-Treasury drift](#a7-pre-fomc-long-treasury-drift--resolved-no-go-2026-07-20)
- [x] Resolved 2026-07-24: [A8. Headline/LLM sentiment on small/mid-cap equities](#a8-headlinellm-sentiment-on-smallmid-cap-equities--resolved-no-go-2026-07-24)
- [ ] Untriaged: [A9. Direct CIP/cross-currency basis trading](#a9-direct-cipcross-currency-basis-trading)
- [ ] Untriaged: [B1. Stablecoin stress signal](#b1-stablecoin-stress-signal) (scope as a risk overlay, not a standalone)
- [ ] Untriaged: [B2. FOMC country-ETF price discovery](#b2-fomc-country-etf-price-discovery)
- [ ] Untriaged: [B3. Bond ETF stale-NAV/fair-value dislocations](#b3-bond-etf-stale-navfair-value-dislocations)
- [ ] Untriaged: [B4. Crypto volatility-premium regime indicator](#b4-crypto-volatility-premium-regime-indicator)
- [ ] Untriaged: [C1. Investment Base Pairs](#c1-investment-base-pairs)
- [ ] Untriaged: [C2. QuantEvolve-style automated strategy discovery](#c2-quantevolve-style-automated-strategy-discovery)

**[2026-09-23 batch: Treasury calendar flows, SPY sizing overlays, crypto exposure control](#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control)**

- [x] Resolved 2026-09-24: [A10. Month-end Treasury duration sleeve (IEF/TLT, last 3 trading days)](#a10-month-end-treasury-duration-sleeve-ieftlt-last-3-trading-days)
- [ ] Untriaged: [A11. Pre-Treasury-Refunding-Announcement long TLT](#a11-pre-treasury-refunding-announcement-long-tlt)
- [ ] Untriaged: [A12. Month-end equity-vs-bond rebalancing-flow tilt (SPY ↔ IEF)](#a12-month-end-equity-vs-bond-rebalancing-flow-tilt-spy--ief)
- [ ] Untriaged: [A13. Factor momentum across smart-beta ETFs](#a13-factor-momentum-across-smart-beta-etfs)
- [ ] Untriaged: [A14. Turn-of-month equity/T-bill rotation (institutional rebalancing)](#a14-turn-of-month-equityt-bill-rotation-institutional-rebalancing) (recommend not queuing)
- [ ] Untriaged: [A15. Bitcoin upside-vs-downside semivolatility timing (crypto)](#a15-bitcoin-upside-vs-downside-semivolatility-timing-crypto--see-scope-note)
- [ ] Untriaged: [A16. Bitcoin time-series momentum (crypto)](#a16-bitcoin-time-series-momentum-crypto--see-scope-note)
- [ ] Untriaged: [A17. ENSO-conditioned soft-commodity allocation](#a17-enso-conditioned-soft-commodity-allocation) (low)
- [ ] Untriaged: [B5. Volatility-managed SPY holding (inverse realized variance, capped 1.0x)](#b5-volatility-managed-spy-holding-inverse-realized-variance-capped-10x) (shortlist)
- [ ] Untriaged: [B6. VIX/VIX3M term-structure sizing of the index holding](#b6-vixvix3m-term-structure-sizing-of-the-index-holding) (low)
- [ ] Untriaged: [B7. Excess Bond Premium (EBP) intermediary-risk overlay](#b7-excess-bond-premium-ebp-intermediary-risk-overlay) (blocked on point-in-time data)
- [ ] Untriaged: [B8. Stock–bond correlation-regime duration overlay](#b8-stockbond-correlation-regime-duration-overlay)
- [ ] Untriaged: [B9. Bitcoin/equity shared-risk budget (crypto)](#b9-bitcoinequity-shared-risk-budget-crypto--see-scope-note) (only relevant if a BTC sleeve exists)
- [ ] Untriaged: [B10. Extreme-greed Bitcoin de-risking (crypto)](#b10-extreme-greed-bitcoin-de-risking-crypto--see-scope-note) (low)
- [ ] Untriaged: [C3. Hierarchical Risk Parity (HRP) allocation across sleeves](#c3-hierarchical-risk-parity-hrp-allocation-across-sleeves) (method)
- [ ] Untriaged: [C4. Post-publication, exposure-adjusted harness for calendar sleeves](#c4-post-publication-exposure-adjusted-harness-for-calendar-sleeves) (adopt as the success criteria in any)
- [ ] Untriaged: [C5. Simple-first correlation-forecast benchmark](#c5-simple-first-correlation-forecast-benchmark) (method)

**[2026-09-28 batch: Commodity positioning, the dollar factor, credit-stress sizing, crypto trend](#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend)**

- [ ] Untriaged: [A18. Commodity hedging-pressure rotation (CFTC Commitments of Traders)](#a18-commodity-hedging-pressure-rotation-cftc-commitments-of-traders) (shortlist)
- [ ] Untriaged: [A19. Emerging-market country equity-premium forecast combination](#a19-emerging-market-country-equity-premium-forecast-combination) (low)
- [ ] Untriaged: [A20. Commodity basis-momentum rotation](#a20-commodity-basis-momentum-rotation) (blocked on paid futures-curve history)
- [ ] Untriaged: [A21. Dollar carry timing via UUP/UDN](#a21-dollar-carry-timing-via-uupudn) (shortlist)
- [ ] Untriaged: [A22. Cross-sectional crypto momentum (crypto)](#a22-cross-sectional-crypto-momentum-crypto--see-scope-note) (low)
- [ ] Untriaged: [B11. Stablecoin-liquidity crypto risk scaler (crypto)](#b11-stablecoin-liquidity-crypto-risk-scaler-crypto--see-scope-note) (low)
- [ ] Untriaged: [B12. Credit/financial-conditions exposure scaler (ANFCI or HY OAS)](#b12-creditfinancial-conditions-exposure-scaler-anfci-or-hy-oas)
- [ ] Untriaged: [C6. Treasury complexity-factor diagnostic](#c6-treasury-complexity-factor-diagnostic) (method)
- [ ] Untriaged: [C7. Slow-signal, large-tick prior for any trend or timing idea](#c7-slow-signal-large-tick-prior-for-any-trend-or-timing-idea) (method)

**[2026-09-30 batch: Leveraged S&P 500 ETF rules (SSO/UPRO) for a taxable account](#2026-09-30-batch--leveraged-sp-500-etf-rules-ssoupro-for-a-taxable-account)**

- [x] Resolved 2026-09-30: [A23. Static fractional leverage: SPY + SSO at ~1.3–1.5x with band rebalancing](#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing)
- [x] Resolved 2026-09-30: [A24. Core-satellite slow trend on the leverage sleeve only (off-state = SPY, not cash)](#a24-core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state--spy-not-cash)
- [ ] Untriaged: [B13. Drawdown-controlled de-leveraging (Grossman–Zhou / CPPI-style) of the leverage sleeve](#b13-drawdown-controlled-de-leveraging-grossmanzhou--cppi-style-of-the-leverage-sleeve) (low)
- [ ] Untriaged: [C8. Realistic LETF simulation and after-tax accounting standard (method)](#c8-realistic-letf-simulation-and-after-tax-accounting-standard-method) (method)

**[2026-10-25 batch: Crypto only: crash-risk overlays, attention, crypto value, after-tax sleeve mechanics](#2026-10-25-batch--crypto-only-crash-risk-overlays-attention-crypto-value-after-tax-sleeve-mechanics)**

- [ ] Untriaged: [A25. Investor-attention shock timing (BTC long/flat, weekly) (crypto)](#a25-investor-attention-shock-timing-btc-longflat-weekly-crypto)
- [ ] Untriaged: [A26. Crypto value tilt: active addresses to market cap (long-only, large coins) (crypto)](#a26-crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto) (low)
- [ ] Parked: [A27. Lagged spot-ETF flow persistence (crypto)](#a27-lagged-spot-etf-flow-persistence-crypto)
- [ ] Untriaged: [B14. Crypto-carry (futures basis) crash-risk trim (crypto)](#b14-crypto-carry-futures-basis-crash-risk-trim-crypto)
- [ ] Untriaged: [B15. Stablecoin net-issuance regime / contraction de-risk flag (crypto)](#b15-stablecoin-net-issuance-regime--contraction-de-risk-flag-crypto) (low)
- [ ] Untriaged: [C9. Spot-coin tax-loss harvesting without wash-sale disallowance (crypto, tax mechanics)](#c9-spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics) (applies only if a BTC sleeve is opened)
- [ ] Untriaged: [C10. Wide-band rebalanced BTC sleeve against SPY (diversification return) (crypto)](#c10-wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto)
- [ ] Untriaged: [C11. Point-in-time on-chain series from a local full node (method) (crypto)](#c11-point-in-time-on-chain-series-from-a-local-full-node-method-crypto) (method)



## How this file gets updated

1. Run `research/prompts/web-strategy-research-prompt.md` in a
   web-research tool (Google Gemini or Claude's web-UI research feature).
2. Paste the results back into this session.
3. Ask to "merge these into the web research candidates" (the
   `research-prompts` skill runs this step); I'll dedupe
   against existing entries (by mechanism, not just name) and append
   genuinely new ones below, each with a status.
4. Refresh the contents list at the top with `python scripts/candidate_contents.py --write`. A test fails if the list is stale.
5. When a candidate is picked to actually build, copy its entry into
   `research/prompts/local-implementation-prompt-TEMPLATE.md`'s
   "Candidate Strategy" section, add a concrete step to
   the plan in `docs/phases/find-ideas.md` (the Find ideas phase; the
   [roadmap](../docs/roadmap.md) and [next steps](../docs/next_steps.md) point to it), and update this entry's status to `queued`.
6. Once implemented and tested on held-out data, mark the entry `resolved`
   and state the outcome in plain words (for example, did not beat SPY after
   costs and taxes, by this much, on these dates), with a link to its
   `research/<category>/<study>/<YYYY-MM-DD>-<slug>.md` report. The next
   `research-snapshot` skill run will pick it up into `RESEARCH_SNAPSHOT.md`'s
   roster. Leave the resolved entry in this file as history.

## Status legend

`untriaged` (found, not yet evaluated) · `queued` (picked, implementation
scheduled) · `testing` (WFO run in progress) · `resolved` (result landed and
stated in plain words, see linked report; the entry stays as history)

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
`research/stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md`. The highest-effort
candidate built this session, full SEC EDGAR Form 4 pipeline
(`form4_data.py`), 833,158 transaction rows across 764 SP500 symbols since
2015, ~24-hour rate-limited backfill. Initial long-window SP500 test
looked distinctive (Sharpe 0.76 near-tied SPY, shallowest drawdown and
lowest core-correlation of any candidate this session at 0.382), but
following the process lesson from PEAD's closure, a matched-window retest
against the deployed blend's own 2021-2026 validation window showed real
underperformance (Sharpe 0.39 vs SPY 0.58), and a 4-sleeve blend test
confirmed no improvement (Sharpe 1.14→1.12, MaxDD -5.39%→-5.45%). Third
diversification-sleeve candidate rejected this way this session (after
`idio_vol` and `pead`), moderate-to-low core-correlation alone hasn't
been sufficient in any case tested so far. `form4_data.py` and the
833,158-row backfill remain reusable for any future insider-transaction
work (e.g. parked candidate #6).

3+ distinct insiders (officers/directors/10%+ holders) making open-market
purchases (code "P") within ~2 weeks, excluding 10b5-1/option-exercise/grant
transactions; long the basket, 6–12mo hold. Key modern reference: Cohen,
Malloy & Pomorski, "Decoding Inside Information" (JF 2012), split
"routine" vs. "opportunistic" trades, alpha concentrated in opportunistic.
Data: free (EDGAR Form 4 XML since ~2003; OpenInsider/secform4.com for
prototyping). Differs from prior work: corporate-insider-intent signal, not
price/volume, independent sleeve for the existing ensemble framework.

### 2. Analyst estimate-revision momentum (SUE / earnings-revision breadth)
Rank by direction/breadth of trailing 1–3mo forward-EPS revisions; long top
decile, short/avoid bottom decile, monthly rebalance. Sources: Givoly &
Lakonishok (1979), Stickel (1991), Guerard's CTEF/BARRA earnings-momentum
work. Data: free-tier feasible for a forward-testing version (Zacks Rank,
Seeking Alpha, Financial Modeling Prep forecast endpoints); deep historical
backtest would want paid I/B/E/S-style consensus data. Differs from prior
work: fundamentals-expectations signal, orthogonal to the
Bollinger/RSI/EMA/MACD ensemble and to the already-rejected price-momentum
test.

2026-11-11 data lead, not a test: [Alpha Vantage](https://www.alphavantage.co/documentation/)
describes an earnings-estimates endpoint with revision history. Its public IBM demo
returned 42 rows with fiscal-period date labels from 2017 to 2027 and fields for
trailing revision counts and prior estimates. The [metadata check](stock-signals/feasibility/_alpha_analyst_estimates_metadata_20261111.json)
found no field named as an as-of or revision timestamp. The dates' meaning, vintage
history, historical availability, wider coverage, access on the owner's key and
usage rights remain unverified. Period labels do not establish what an investor
could have known at that time; retain dated snapshots before considering a forward
study. No estimate values or returns were examined, and no study was started.
For the 38 demo rows with period labels before November 11, 2026, a later
[presence check](stock-signals/feasibility/_alpha_analyst_presence_20261111.json)
found the 30-day prior-estimate and upward-revision fields nonempty in all 38,
but the downward-revision field in only 21. Zero counted as present. This is
one current response, not evidence of historical availability or data validity;
missing is not evidence of zero revisions.

Published-portfolio lead, metadata only: The already frozen Open Source Asset
Pricing portfolio archive contains an `AnalystRevision` long leg (`05`) for each
month from March 1976 through December 2025. Its long–short record has the same
long and short stock counts as portfolios `05` and `01`, respectively. The provider's
[signal documentation](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/SignalDoc.csv)
describes equal weighting and monthly rebalancing; its separately inspected
[signal code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/AnalystRevision.py)
uses the ratio of current to prior one-year-ahead mean EPS estimates from I/B/E/S.
That is a possible portfolio-level historical proxy, not a free source of the
underlying point-in-time analyst inputs or current stock picks. The downloaded
release has not been tied independently to the inspected code revision.

The ratio needs particular care: with a negative prior EPS estimate, a larger ratio
can reflect a worsening rather than an improvement, and a zero denominator can
produce infinity. The archive's `signallag` field is positive infinity in 465 of
the 598 long-leg months. That metadata does not reveal how many stocks had infinite
scores or whether the portfolio returns are valid. The [metadata record](stock-signals/feasibility/_analyst_revision_metadata_20261111.json)
pins the file and checks; no return values were read. Equal weighting, provider
history and revisions, costs, taxes, implementation and data rights remain unverified.
Any historical return calculation requires a separate dated specification and owner
approval.

The separately inspected [portfolio-construction code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Portfolios/Code/01_PortfolioFunction.R)
calculates `signallag` as a weighted mean and excludes rows with missing returns
before averaging the remaining stocks. This explains the field's intended meaning
in that code, but does not establish how many observations were omitted, whether
missing delisting returns affected results, or that the downloaded release used
this exact revision. A positive-infinite mean also does not by itself determine
the number of affected stocks. These limits apply before interpreting any screen.

A further [metadata-only breakdown](stock-signals/feasibility/_analyst_revision_nonfinite_bins_20261111.json)
finds negative-infinite `signallag` in 479 of 598 months in the low-ranked
portfolio `01`. Positive infinity in the high-ranked portfolio `05` appears in
each decade from the 1970s through the 2020s, so it is not confined to one era.
These are portfolio-level aggregates, not counts of affected stocks or evidence
of a return effect; the inspected code has not been tied to the frozen release.

Alternative with a different limitation: The same archive contains
`ChForecastAccrual`. In the separately inspected [provider code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/ChForecastAccrual.py),
the forecast change is a direct comparison, but the signal also targets the upper
half of the accrual distribution. A synthetic reproduction shows that a row with
missing accrual classification and a valid forecast increase remains in the signal:
the code removes the lower bucket but does not remove missing buckets. This is not
evidence of how many such rows occur in the release, nor that the release used this
code revision. It also overlaps the project's earlier accrual research, so it is
not a clean standalone analyst-revision substitute. No portfolio returns were read.

The published firm-level schema lacks the underlying accounting inputs needed to
reconstruct that classification. Its separate [Accruals predictor](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/Accruals.py)
is not an equivalent proxy: it subtracts depreciation and fills missing taxes
payable with zero, unlike the accrual calculation above. Its missing values cannot
establish how often the classification issue occurs in the released signal.

Recommendation-change lead, metadata only: A different analyst signal in the
same frozen portfolio archive, `ChangeInRecommendation`, has 385 consecutive monthly
records in each extreme portfolio from December 1993 through December 2025; their
aggregate signal fields are finite. The [metadata record](stock-signals/feasibility/_recommendation_change_metadata_20261111.json)
pins the source and counts. The provider labels the signal `4_lack_data`, uses
equal weighting and describes a one-month holding period; the portfolio is not a
source of current stock picks. No portfolio returns were read or calculated.

The separately inspected [provider code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/ChangeInRecommendation.py)
groups recommendations by analyst, firm and month and takes the last input row
without first sorting by announcement date. The input's preexisting order is not
verified, so that operation alone does not establish that the latest recommendation
was chosen. Its `shift(1)` uses the previous observed firm-month, which need not be
the immediately preceding calendar month if there are gaps. The released archive
has no independently verified per-signal build binding, and finite aggregate scores do not
validate individual observations. I/B/E/S access, data vintage and timing,
identity, data rights, costs and a SPY comparison remain open. Any new return
study needs its own registered brief and owner approval.

Release-binding check: The provider's [2026.10 release notes](https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/dd1054254c4501776432caa6d7ce5ecd9586f6a9/Release%20Notes%202026.10.md)
state that it used code version 2.1.0. The relevant recommendation predictor,
download script and portfolio-construction function have identical hashes in the
inspected version tag and a repository snapshot dated before the initial release;
the [metadata record](stock-signals/feasibility/_recommendation_change_metadata_20261111.json)
lists the hashes. This makes the code review more relevant than an arbitrary
revision, but the observed tag commit is dated after the initial release, and the
publisher statement is not an independently reproduced build or per-signal
manifest. The exact build inputs and whether the ordering issue affected results
remain unverified.

The corresponding [download/preparation code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/DataDownloads/IBESRecommendations.py)
strengthens those concerns: its SQL has no `ORDER BY`, and the subsequent
preparation does not sort the saved recommendations by announcement date before
the predictor takes the last row in each group. An observed database or file
order could happen to be chronological; the code does not guarantee it. The
preparation maps an announcement date to the start of its calendar month and
saves the vendor activation date, but the predictor reads no activation date.
That month label is not a precise dissemination timestamp; whether later
portfolio construction applies a sufficient lag must be established separately.
These are properties of the inspected revision, not proof that the frozen
release used that revision or that any specific portfolio return is affected.

An invented one-analyst example confirms the ordering risk in the inspected
grouping operation: a January recommendation of 3 followed by February
recommendations of 5 on February 2 and 1 on February 25 produces a +2 change when
the February rows are chronological, but a −2 change when those two input rows
are reversed. No actual I/B/E/S records were examined, and this does not establish
whether the released file contains any such out-of-order group or affected returns.

The [firm-level predictors file](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/dd1054254c4501776432caa6d7ce5ecd9586f6a9/Firm%20Level%20Characteristics/Predictors.parquet)
has a `ChangeInRecommendation` column, but its previously captured 211-column
schema contains no plainly named analyst-level recommendations, announcement
dates or activation dates. Column names alone cannot rule out an indirect source,
but this released monthly signal is not enough to reconstruct the row ordering
or measure the defect. That requires suitably licensed underlying event records
with their original ordering, dates and build provenance; none was inspected here.

The inspected [portfolio-construction function](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Portfolios/Code/01_PortfolioFunction.R)
does shift the signal's month label forward one calendar month before joining
returns. That limits the concern about using a late-month announcement in the
*same* month's return, but it does not establish that a recommendation was
available in time for an executable prior-close fill, or resolve a vendor
activation date after month-end. Exact per-signal build inputs remain unverified.
This is a code-path observation, not a return validation.

### 3. Hard-to-borrow / short-interest signal — RESOLVED, NO-GO (2026-07-17, free-data cut)
`research/stock-signals/short-interest/2026-07-17-short-interest-nogo.md`. Built as `short_interest`
strategy on a new FINRA consolidated-short-interest data pipeline
(`src/ggTrader/lab/short_interest_data.py`, 86,793-row backfill, 150
settlement dates 2020-04 through present). WFO (SP500, 20 folds): OOS
Sharpe 0.27 vs SPY 0.61, WFE 0.11 (below the 0.50 floor), regime-halt 16/20
folds, a noise/overfitting rejection, consistent with the
value-weighted-insignificance caveat already flagged below. The paid
cost-to-borrow/utilization version remains untested (feasibility risk, not
attempted). Notable reusable infrastructure: `discover_settlement_dates()`
corrects a real bug where guessing FINRA's settlement-date calendar (15th/
month-end) silently missed 47% of real cycles (dates shift to the nearest
business day around weekends/holidays), use it for any future FINRA
short-interest work rather than re-deriving dates from a calendar rule.

Underweight/avoid/short names transitioning from easy- to hard-to-borrow
with rising fees. Verdad Capital "Costly Shorts" (2024) is the primary
source; Asquith-Pathak-Ritter (JFE 2005) is real but narrower than often
summarized, uses short interest + institutional ownership, not
fees/utilization directly, and its headline underperformance (215bps/mo) is
equal-weighted only, the value-weighted result (39bps/mo) is
insignificant, meaning the effect concentrates in small/illiquid names, a
real caveat for a large/mid-cap application. Data: FINRA short-interest is
free but bi-monthly/low-frequency; real-time borrow-fee/utilization data
(Ortex, IHS Markit) is paid, flag as feasibility risk before committing
engineering time; a free-data-only (bi-monthly short interest) version is
the first-wave-feasible fallback.

### 4. Crypto perpetual-futures funding-rate carry (delta-neutral) — INFEASIBLE for honest WFO (checked 2026-07-20)
Checked before building anything. Two corrections to the original framing:
(1) Binance.US does not offer perpetual futures at all (`ccxt.binanceus()`
reports `has['future']=False`, `has['swap']=False`, spot only, consistent
with US regulatory restrictions on retail crypto derivatives), so "Kraken
Futures/Binance US" was never really a two-venue choice: Kraken Futures is
the only option. (2) Kraken's historical-funding-rates data, verified via
both `ccxt`'s `fetchFundingRateHistory` (pagination stalls, no further
progress) and Kraken's own native API
(`futures.kraken.com/derivatives/api/v3/historical-funding-rates`
directly), only retains a rolling ~1 year of hourly records (earliest
available: 2025-07-13, as of this check on 2026-07-20; 8,912 hourly rows ≈
372 days). This project's WFO methodology needs 12-month train + 3-month
test *per fold*, with many folds for a credible result (every other
candidate this session got double-digit folds), 1 year of total history
supports essentially zero valid folds. Free third-party aggregators
(Coinalyze, CF Benchmarks' KFRI) don't offer bulk historical download;
paid ones (CoinAPI, back to ~2021) would still fall short of this
project's usual 2015-2020-era eval-window convention and require a paid
subscription regardless. Deprioritized pending either a much longer
free-data source or a paid-data decision, same class of blocker as
candidates #2 and #7 (infeasible for the required methodology, not an
engineering-effort problem).

*Data note (batch 2026-10-25):* the ~1-year limit above is Kraken's API.
Binance's public `data.binance.vision` dumps hold BTCUSDT perpetual
funding monthly from 2020-01 (verified 2026-10-25). Binance.com doesn't
serve US persons for trading, so this doesn't revive the harvest itself,
but it does make funding usable as a signal (see B14).

*Overlaps with `RESEARCH_SNAPSHOT.md` §6 internal Rank 4 (revisit parked
crypto-carry); this entry is the more detailed, citation-backed version;
check here before restarting that internal item.*

Spot long + perp short (or inverse) to collect funding while staying
price-neutral; enter on persistently elevated funding (multi-period, not a
single reading) on Kraken Futures/Binance US (already-integrated venues).
Correction applied: the academic reference (Schmeling, Schrimpf &
Todorov, "Crypto Carry", BIS WP 1087/Management Science) documents carry
reaching 40–60% annualized and highly volatile, not a stable "8–10% mean"
as originally submitted. A 2025 follow-up (arXiv 2510.14435) found the
strategy's annualized Sharpe fell from 6.45 (2020–2025 full sample) to 4.06
from 2024, turning negative in 2025, the easy/crowded version of this
trade is being arbitraged away; test with the decay in mind, don't assume
the historical average carry holds. Data: free/cheap via exchange APIs
already integrated. Differs from prior work: market-neutral carry, not
directional timing, first candidate with no price-direction bet at all.

### 5. Informed liquidity-supplying short sellers ("stealthy shorts") — RESOLVED, NO-GO (2026-07-19)
`research/stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md`. Built as
`short_volume_ratio`, the free-data-only cut (plain trailing short-volume
ratio, no liquidity-demand/supply decomposition; that needs
transaction-level tick data this project doesn't have). New FINRA daily
short-volume pipeline (`short_volume_data.py`, different dataset than
short_interest_data.py's bi-monthly one; verified CDN retention starts
2018-08-01). 1,189,652 rows backfilled. WFO (SP500, 27 folds): OOS Sharpe
0.21 vs SPY 0.72, gate pass 16/27 (59%), regime halt 20/27 (74%,
persistent), a market-neutral book with shallow drawdown but near-zero
return, consistent with the construction working mechanically but not
capturing a differentiating signal at this fidelity. No matched-window
follow-up needed (never showed standalone promise). `short_volume_data.py`
and the backfill remain reusable for future daily-short-volume research.

Decompose daily short-sale volume into liquidity-demanding vs.
liquidity-supplying components (standard trade-classification on FINRA
short-sale volume); short highest-quintile passive-short-volume names, long
lowest quintile, ~1mo hold. Source: Goyal, Reed, Smajlbegovic & Soebhag,
"Stealthy Shorts: Informed Liquidity Supply" (JFE Vol. 172, Oct 2025),
verified real/recent; central finding (informed shorts are liquidity
*suppliers*, not demanders) confirmed against the publisher abstract, but
the specific "38bps over 21 days" figure from the original submission
could not be independently verified, treat as unconfirmed. Data:
FINRA daily aggregate short volume is free; the paper's clean
liquidity-demand/supply decomposition used institutional-grade
transaction-level data (Cboe/Nasdaq/NYSE) a retail setup won't have, a
noisier proxy (short volume vs. intraday range/VWAP deviation) is buildable
on free data but flag the fidelity gap. Differs from #3: stock-loan market
data (cost/scarcity to borrow) vs. this one's order-flow execution style
within the short-sale itself.

### 6. Form 144 vs. Form 4 "reporting inversion" (insider non-execution) — low priority
Track Form 144 sale notices (90-day execution window) against matching
Form 4 executions; when a 144 expires unexecuted, treat as a bullish
"overhang removed" signal. Source: Neupane (arXiv 2602.17890, Feb 2026),
real, currently-posted, but a single-author, non-peer-reviewed preprint
with no independent replication. Downgraded on direct verification of
the paper's own results table: the reported post-non-execution price
reaction is statistically significant but at mean magnitude 0.00%,
real in a statistical sense, economically worthless, almost certainly
smaller than realistic trading costs. The mechanism/rationale is sound but
currently unsupported by a tradeable effect size. Data: free (EDGAR Form
144 + Form 4). Worth revisiting only if a larger/different-sample
replication shows an economically meaningful effect, not worth research
time as currently evidenced.

### 7. Anomaly-Driven Demand (ADD) — factor-crowding rebalancing pressure — INFEASIBLE (checked 2026-07-18)
Verified against the actual Chen & Zimmermann dataset (via the
`openassetpricing` Python package's source, `_dl_signal`/`_dl_individual_signal`
in `openap_download.py`): the firm-level characteristics data is keyed
purely by CRSP `permno` + `yyyymm`, no ticker column at all, and the
package's own pipeline calls `wrds.Connection()` directly for some signals
(Price/Size/STreversal). No free permno-to-ticker crosswalk exists;
complete ticker-history identity mapping is part of CRSP's proprietary
NYSE/AMEX/NASDAQ monthly stock file (a WRDS subscription product),
confirmed via search, no institution-free alternative found. Same class of
blocker as candidate #2 (analyst estimate-revision momentum): the
"free" framing in the original write-up describes the predictor CSVs
themselves, not what's needed to actually join them to a ticker-based
universe. Building a name-matching heuristic crosswalk was considered and
rejected, ticker reuse over the dataset's multi-decade span makes this a
real silent-data-corruption risk, not proportionate to a "moderate effort"
candidate. Deprioritized pending a WRDS-access decision; skip past it in
the effort ordering.

Replicate a broad cross-section of published return anomalies (value,
asset growth, accruals, share issuance, etc.); score each stock monthly by
net change in long-leg vs. short-leg anomaly membership; long biggest
net-increase (anticipated synchronized anomaly-following buy pressure),
short/avoid the mirror case. Source: Posselt & Kjær, "Anomaly-Driven
Demand" (2026), confirmed real (conference version on conftool.org,
discussed by AlphaArchitect/IBKR Quant in 2026 summaries); builds on Chen &
Zimmermann's "Open Source Cross-Sectional Asset Pricing" (Critical Finance
Review, 2022), a real open anomaly-definitions dataset. Conceptually
similar to the S&P 500 index-reconstitution effect (#13) but generalized
across the whole universe of published factor anomalies rather than one
index, newer, less publicly-documented decay evidence than #13's
well-studied effect. Data: free/cheap (Chen & Zimmermann's open dataset +
standard monthly fundamentals/returns). Differs from prior work: not a bet
on any one anomaly (unlike the already-rejected cross-sectional momentum
test), a meta-signal about mechanical flows *around* anomalies.

### 8. Retail-attention-conditioned factor anomalies — BUILT, BLOCKED ON LIVE DATA (2026-07-19)
Implemented as `retail_attention` strategy testing Da/Engelberg/Gao's
actual validated core finding (search-volume spikes → short-term buying
pressure) rather than the vaguer, unconfirmed "condition an unspecified
factor" framing below, `src/ggTrader/lab/google_trends_data.py`
(pytrends), full test coverage (19 tests, all passing against injected
fakes, the parsing/strategy logic is proven correct). Not resolved
yet: a small feasibility spot-check (39/40 rapid queries succeeded)
under-sampled Google's actual rate limiting; starting the real ~750-symbol
backfill immediately after triggered a 429 lockout that didn't clear on
retry (unlike a simple per-request rate limit, this looks like an IP-level
cooldown of unknown duration). Paused, not closed. Retry the backfill
(`scripts/google_trends_backfill.py`) in a later session once the block has
likely cleared, with more conservative pacing than the 2s/request already
used. Do not attempt IP rotation or other circumvention.

Apply standard factor signals (value, momentum, etc.) only to the subset of
stocks with unusually high retail attention (search-volume/clickstream
spikes vs. volume-matched peers), on the theory anomalies are less
efficiently arbitraged where retail behavioral bias dominates price
formation. Underlying attention-proxy concept is solid (Da, Engelberg &
Gao, "In Search of Attention," JF 2011, validated Google search volume as
a retail-attention proxy), but the original submission's specific
"Alpha Architect/ExtractAlpha" attribution and "9.8%→19.2%" value-spread
figures could not be independently verified, treat as unconfirmed.
Data: free (Google Trends); commercial clickstream data would be a
nice-to-have, not required to test the core idea. Differs from prior work:
a conditioning overlay on top of a factor signal, not a standalone
technical rule, independent of the rejected ML-gating experiment (that
gate used price/volume features; this one is an alternative-data signal
about who's trading).

### 9. Congressional (STOCK Act) trade disclosures — RESOLVED, NO-GO (2026-07-19)
`research/stock-signals/congress-trades/2026-07-19-congress-trades-nogo.md`. Built House-only
(Senate's efdsearch.senate.gov needs a stateful CSRF session, not
attempted), `house_ptr_data.py`, 41,443 rows across 7,578 PTR filings
2015-2026. This was the strongest long-window standalone result of the
entire session (OOS Sharpe 0.89 vs SPY 0.77, gate pass 34/40 = 85%,
stability 13/40 = 33%, all highest seen), but per the discipline
established by `pead` and confirmed by `insider_cluster_buy`, a
matched-window retest and blend test both overturned it: standalone
Sharpe fell to 0.36 vs SPY 0.58, and the 4-sleeve blend showed the worst
degradation of any diversification candidate this session (Sharpe
1.14→1.04). Third consecutive candidate to fail this exact way; the
eval-window-drift pattern is now a standing expectation, not a caveat.
`house_ptr_data.py` and the backfill remain reusable for any future
congressional-disclosure research (including a Senate extension).

Track members-of-Congress stock trade disclosures (45-day disclosure
window under the 2012 STOCK Act) and mirror buy-side trades, optionally
weighted toward committee assignments relevant to the traded sector.
Post-Act evidence is genuinely mixed, weaker than a "blanket mirror
all trades" framing suggests: pre-Act studies (Ziobrowski et al. 2004/2011)
found large outperformance, but Eggers & Hainmueller (2013, portfolio-level
returns) found no significant effect, Huang & Xuan found the informational
edge essentially disappeared post-Act, and a ScienceDirect study found
members slightly *underperforming* a comparable index before costs. Some
post-Act studies (Hanousek et al. 2023, a 2025 CEPR-summarized study) still
find ~5% abnormal returns concentrated among committee leaders trading in
sectors tied to their power, i.e., any edge is plausibly concentrated in
specific informed subgroups, not present across the full disclosure feed.
Data: free (Quiver Quantitative, Capitol Trades). If tested, restrict to
committee-relevant/leadership-tied trades rather than the full feed.

### 10. DeFi/tokenized-equity 24/7 arbitrage — unverified, most speculative, no source located
Trade tracking-error gaps between tokenized/synthetic equities/commodities
(traded 24/7 on DeFi rails) and their underlying reference asset's actual
price, particularly on weekends/holidays when the underlying market is
closed but the synthetic keeps trading. No academic paper or credible
practitioner source could be located or verified for this exact
strategy, carried over from the original submission unconfirmed. The
general phenomenon (wider tracking error/off-hours volatility for
synthetic-asset platforms) is directionally plausible mechanically, but
this is the least-verified candidate on the list. Data: likely feasibility
risk, would need feeds from DeFi/tokenization platforms, a newer and less
standardized data landscape. Do not build; watch-and-revisit only
until a dedicated source-check is done.

### 11. MAX effect / lottery-demand anomaly (avoid or fade high-MAX stocks) — RESOLVED, NO-GO (2026-07-17)
`research/stock-signals/max-effect/2026-07-17-max-effect-nogo.md`. Built as `max_effect`
strategy (`src/ggTrader/lab/strategies/max_effect.py`), 6-combo WFO, SP500,
2015-present: OOS Sharpe 0.39-0.45 vs SPY 0.76-0.88 (healthy WFE 0.84-0.97,
gate pass 31/42, not an overfitting rejection, a genuine "too weak to
beat SPY" result). Diversification follow-up (same methodology as
`idio_vol`'s 2026-07-07 check): OOS correlation to the deployed core =
0.692, higher than `idio_vol`'s already-insufficient 0.447, rejected as a
blend candidate too. Closed both standalone and diversification angles;
remove from active backlog.

Compute MAX (highest single daily return over the trailing month) per
stock; underweight/avoid the highest-MAX decile (optionally
overweight/long the lowest-MAX decile), monthly rebalance, as a
portfolio-construction filter layered on top of the existing ensemble
signal (not a replacement). Source: Bali, Cakici & Whitelaw, "Maxing Out:
Stocks as Lotteries..." (JFE 2011), foundational, finds high-MAX stocks
significantly underperform going forward. Follow-up work is more contested:
a 2026 "MAXβ" beta-neutralized refinement argues part of the original
effect is equity-issuance-driven; other work (Gorman et al.) reframes it as
an overreaction/reversal effect tied to idiosyncratic skewness rather than
pure lottery demand. Data: free (computable directly from existing daily
OHLCV, no new vendor). Differs from prior work: cross-sectional
skewness/behavioral-demand filter, mechanically unrelated to momentum
ranking or the VIX-regime filter already tested, but note the effect has
degraded/been re-explained in newer literature; treat as a portfolio tilt
to test cautiously, not a standalone strategy.

### 12. Post-earnings-announcement drift (PEAD), lower-coverage names only — RESOLVED, NO-GO (2026-07-17)
`research/stock-signals/pead/2026-07-17-pead-nogo.md`. Built as `pead` strategy on a new
yfinance earnings-surprise pipeline (`earnings_surprise_data.py`, 62,552
rows, 949 symbols). Important methodological result, not just a
rejection: an initial long-window (2015-2026) SP500 test looked
genuinely promising, beat SPY (Sharpe 0.93 vs 0.76-0.90), healthy WFE
(1.01), low regime-halt (20%), moderate 0.422 correlation to the deployed
core. A matched-window retest (2021-2026, the deployed blend's own
validation window) and 4-sleeve blend test overturned it: standalone edge
evaporates (Sharpe 0.58, tied with SPY) and adding it to the deployed
blend makes it worse (Sharpe 1.14→1.06, MaxDD -5.39%→-6.51%). Russell 2000
(the "lower-coverage" test the candidate itself calls for) also only tied
SPY with a much higher regime-halt rate (60%), contrary to the
literature's expectation. Confirms: never trust a standalone "beats SPY"
result without a matched-window retest against the deployed blend's exact
eval window.

*Overlaps with `RESEARCH_SNAPSHOT.md` §6 internal Rank 2 (PEAD); this
entry is the more detailed, citation-backed version, including the 2022/2025
large-cap-decay findings the internal entry doesn't have; check here first.*

After an earnings release, rank surprise magnitude (actual vs. consensus
EPS); long strong positive surprises, avoid/short strong negative
surprises, hold several weeks, restricted to lower-coverage,
smaller/mid-cap names rather than the liquid large caps already traded.
Recent research disagrees sharply on whether PEAD still exists in large,
liquid U.S. stocks: Martineau's "Rest in Peace PEAD" (2022) argues the
effect vanished in non-microcap U.S. stocks by 2006 (decimalization +
faster electronic arbitrage); a 2025 replication (Subrahmanyam,
2001–2024 data, via UCLA Anderson Review) found the effect is highly
sensitive to microcap inclusion, much weaker/absent once excluded. Some
counter-evidence exists (a 2024 NBER paper ties PEAD strength to retail
contrarian-trading intensity; Lan/Xie/Mi/Zhang 2023–24 propose refined
surprise measures with continued profitability, though China-market-
focused). Data: free/cheap (Financial Modeling Prep, Zacks free tier).
Ranked mid-list specifically because the strongest evidence says PEAD may
no longer work in the exact universe (liquid large/mid-cap U.S. equities)
already traded here, worth testing with real skepticism, probably only
worthwhile extended into smaller-cap/lower-coverage names.

### 13. S&P 500 index-reconstitution deletion overshoot (fade the deletion) — RESOLVED, NO-GO (2026-07-17)
`research/stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md`. Zero new data
infrastructure needed, built directly on the already-maintained
point-in-time SP500 membership history
(`ggTrader.data.core.index_constituents`). WFO (SP500, 42 folds): OOS
Sharpe 0.30 vs SPY 0.76, MaxDD -68.7% (worst of any candidate closed
this session, nearly double SPY's own drawdown), gate pass 17/42 (40%),
regime halt 32/42 folds (76%). Likely explanation: many real S&P 500
deletions reflect genuine fundamental deterioration (bankruptcy risk,
earnings collapse), not just mechanical index-committee timing, "buy the
deletion and wait for reversion" buys falling knives as often as
oversold-but-fine names. Also found and fixed a real infrastructure bug
along the way: `simulate_weights` crashed on an all-empty-combo fold
(a scenario only a sparse-event strategy like this one triggers),
fixed with a flat-equity short-circuit, benefits any future sparse-event
strategy in this lab.

On announcement of an S&P 500/Russell deletion, go long the deleted stock
shortly after the effective reconstitution date, betting on mean-reversion
of mechanical forced-selling pressure from index/benchmark-tracking funds.
A 2025 arXiv paper ("On the Hidden Costs of Passive Investing") finds
1990–2002 additions saw ~8.8% abnormal returns around reconstitution
(~4% reversing over the following month) with deletions showing the
mirror-image pattern that also partially reverses. Important caution:
Greenwood & Sammon's "The Disappearing Index Effect" (HBS working paper)
documents this price effect has been shrinking over decades and is less
reliable in the S&P 500 specifically as more additions arrive via
"migration" from related indices (telegraphed further in advance, arbitraged
away faster). Data: free (public reconstitution announcements + standard
OHLCV). Flagged as more speculative than the other "structural" candidates
given credible evidence the effect has been decaying toward zero in the
exact index already traded here.

### 14. Option-implied volatility skew as a return predictor — RESOLVED, INFEASIBLE (2026-07-19)
Checked and confirmed infeasible for an honest historical WFO, same
class of blocker as #2 (analyst revisions) and #7 (Anomaly-Driven Demand):
no free or already-integrated source has the historical depth this
project's WFO methodology needs (many folds, each 12mo train + 3mo test,
spanning back to ~2015-2018 across other strategies in this lab).
Concretely checked two sources: (1) `yfinance`'s `option_chain()`; its
signature (`date=None, tz=None`) takes only a *future* expiry selector, no
historical/as-of parameter; it is current-snapshot-only, identical to the
`eps_trend`/`eps_revisions` problem found for #2. (2) Alpaca's option-bars
API (already integrated in this project for equities/paper trading),
queried a real contract (`AAPL260116C00200000`) for both 2022-01 and
2024-01 date ranges and got zero bars both times; Alpaca's options market
data only started in 2024, and even then a historical panel needs to know
*which contracts were listed* on each past date, which Alpaca's contract
endpoints don't expose historically either. Deep historical options-chain
data with clean bid/ask across strikes remains a paid-vendor problem
(OptionMetrics IvyDB is the academic standard) exactly as the original
candidate write-up flagged. Combined with the pre-existing note that this
signal may just be re-deriving #3's already-NO-GO'd borrow-cost signal
through a noisier instrument, this is not worth pursuing further without a
paid-data decision. Deprioritized alongside #2/#7/#4, no code built.

*Overlaps with `RESEARCH_SNAPSHOT.md` §6 internal Rank 3 (options-derived
conditioning/covered-call overlay); this entry is the more detailed,
citation-backed version, including the likely redundancy with #3's
borrow-cost signal that the internal entry doesn't flag; check here first.*

Compute IV skew (OTM put IV minus ATM call IV) or vol spread (call IV minus
put IV) per name; use cross-sectionally, steep negative skew/high
put-implied IV historically precedes weaker subsequent returns. Sources:
Xing, Zhang & Zhao (2010) and Cremers & Weinbaum (2010) are the foundational
papers. Important caveat from a 2025 ScienceDirect paper: once the
option-implied *borrowing fee* is properly accounted for, most of the
skew's/spread's predictive power disappears, i.e., this signal may largely
just be re-deriving the stock-borrow-cost signal (#3) through a noisier
instrument, not adding independent information. Data: clearest feasibility
risk on the list, deep historical options-chain data with clean
bid/ask across strikes typically requires a paid vendor (OptionMetrics
IvyDB is the academic standard); free/cheap current-day chains exist but
historical depth for a proper backtest is genuinely costly. Do not commit
engineering time until the data-cost question is resolved; lower priority
than #3 given the likely redundancy.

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

*(Prior draft: item 4, Tier 1, "High" confidence.)*

Built and tested, clean NO-GO. Retail-proxy implementation (EWJ/DXJ +
EZU/HEZU hedged/unhedged pairs, carry via FRED short rates, PPP-value via
FRED CPI+spot, trend via price-ratio momentum). SPY is not the right
benchmark for this candidate, the decisive test compares the dynamic
strategy against static hedge-ratio baselines on the same instruments
(the paper's actual claim): dynamic OOS Sharpe 0.41 vs static 50/50's
0.66 and static 100%-hedged's 0.73; the dynamic strategy underperforms
every static alternative tested, not an eval-window or overfitting
rejection (WFE 1.10, healthy). Full report:
`research/allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md`.

Mechanism. Vary the hedge ratio on international equity/bond exposure
using carry, PPP-value, and trend signals instead of a static
hedged/unhedged policy.

Source(s). Castro, Hamill, Harber, Harvey & Van Hemert, *"The Best
Strategies for FX Hedging,"* *Journal of Portfolio Management* 51(9)
(2025), verified, published, high-pedigree.

Why it's plausible. Currency exposure isn't random noise: carry
monetizes rate differentials, value exploits PPP mean reversion, trend
captures macro repricing.

Data requirements. Free/cheap: spot FX, rate differentials, CPI data.
Specify home currency, exposed-asset set, continuous vs. binary hedge
ratio, rebalance frequency, forward-roll treatment, and costs, hedged/
unhedged ETF switching is only an approximation of the paper's forward-
based implementation.

How it differs from what's already been tried. A separate currency/
hedging sleeve, not another equity-entry refinement.

Evidence status: Peer-reviewed/published. Rule correspondence:
Direct to close. Implementation class: Professional natively; retail
proxy available via hedged/unhedged ETF pairs. Validation stage:
Walk-forward OOS (rejected). Had the cleanest source-to-rule
correspondence in the whole register, and was tested first for that
reason, the citation/mechanism strength did not translate into a viable
rule once actually built and tested against the paper's own benchmark
(static hedging), which is exactly the kind of gap this register's
"Rule correspondence" rating exists to flag as a risk, not a guarantee.

Status: resolved, NO-GO. See `research/allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md`.

---

### A2. Commodity carry (standalone)

*(Prior draft: part of item 2, Tier 1, split here into three
independently-evidenced sub-signals; do not assume they combine as a
single strategy without testing each separately.)*

Mechanism. Long commodity futures/ETFs in backwardation, short/flat
those in contango.

Source(s). Koijen, Moskowitz, Pedersen & Vrugt, *"Carry,"* *Journal of
Financial Economics* 127 (2018), verified, foundational, covers
commodities among other asset classes.

Why it's plausible. Compensation for hedging pressure and convenience-
yield effects.

Data requirements. ETF proxies (PDBC, GCC, DBC) are a feasible but
approximate substitute for true futures-curve carry.

How it differs from what's already been tried. Different asset class,
structural (not price-action) driver.

Evidence status: Peer-reviewed. Rule correspondence: Direct for
futures; close adaptation for ETF proxies. Implementation class:
Professional (futures) / Retail (ETF approximation). Validation stage:
Literature only.

Additional sources (batch 2026-09-23). Two independent reports in the
2026-09-23 batch re-proposed this mechanism. They add Gorton, Hayashi &
Rouwenhorst, *"The Fundamentals of Commodity Futures Returns,"* *Review of
Finance* 17(1), 35–105 (2013), which links backwardation to low inventories
(Theory of Storage), and Basu & Miffre, *"Capturing the Risk Premium of
Commodity Futures: The Role of Hedging Pressure,"* *Journal of Banking &
Finance* 37(7), 2652–2664 (2013). Both are verified real, with correct
metadata. One report proposed simply holding a curve-optimized fund
(USCI/PDBC). That is buying a product, not a rule, so use USCI as the
benchmark any carry rule has to beat. The paper's carry signal needs
second-month futures prices, which have no free history (yfinance serves
only live contracts), so an ETF build has to use a trailing roll-yield
proxy (ETF return minus front-month `=F` return).

Additional source (batch 2026-09-28). Re-proposed as "dynamic
commodity roll-yield timing" (Gemini scout, parked by the report itself).
It adds Irwin, Sanders & Yan, *"The Cost of Rolling Commodity Index
Futures,"* *Applied Economic Perspectives and Policy* 44(2), 856–878 (2022),
on ETF roll drag (not re-verified this batch). Nothing changes the data
constraint above.

Status: untriaged.

---

### A3. Commodity medium-term trend — RESOLVED, NO-GO (2026-07-20)

*(Prior draft: part of item 2/3, Tier 1, split, see A2.)*

Built and tested, clean NO-GO. 14-ETF single-commodity universe
(metals/energy/ags), 12-1 cross-sectional momentum + market-wide vol-
regime filter. 50-fold WFO: OOS Sharpe 0.13 vs SPY 0.74, MaxDD -37.0%
(worse than SPY's -33.7%), gate pass 54%, aggregate WFE undefined, regime
halt active despite 82% fold-stability for the recommended combo, the
vol-regime filter did not prevent a deeper-than-equity drawdown. Full
report: `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.

Mechanism. Cross-sectional 12-1 month momentum across a liquid
commodity ETF/futures universe, with a volatility-regime filter to avoid
crash periods.

Source(s). Bloomberg Professional Services, *"Capturing curve, carry
and trend premia in commodity markets"* (Feb 2026), verified real,
practitioner-grade (product commentary for Bloomberg's BERY index, not
independent research).

Why it's plausible. Slow price adjustment to supply/demand shocks.

Data requirements. Broad commodity ETFs can approximate directional
trend reasonably well.

How it differs from what's already been tried. Same as A2.

Evidence status: Practitioner. Rule correspondence: Close
adaptation. Implementation class: Retail-feasible via ETFs.
Validation stage: Walk-forward OOS (rejected).

Status: resolved, NO-GO. See `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.

---

### A4. Short-term futures-basis reversal

*(Prior draft: part of item 2, Tier 1, split, see A2. Data-feasibility
downgraded, see below.)*

Mechanism. Weekly mean-reversion in the front-minus-second-month
futures basis, traded cross-sectionally or in time series.

Source(s). Alberto Rossi, Yingguang Zhang & Yandi Zhu, *"Short-Term
Basis Reversal,"* SSRN 5250499 (May 2025), verified, and unusually
well-corroborated by independent practitioner replication (Quantitativo,
QuantSeeker, CXO Advisory all discuss/replicate it). Weekly negative
autocorrelation in the front/second-month basis, pre-cost Sharpe >1,
present in commodities, equity index futures, and bonds.

Why it's plausible. Differential price sensitivity to news across the
futures curve.

Data requirements. Important limitation the prior draft glossed
over: broad commodity ETFs generally cannot reproduce this signal; it
requires actual adjacent-contract futures data (continuous front/second-
month series), not an ETF proxy. This is the least retail-friendly of the
three commodity sub-signals.

How it differs from what's already been tried. A genuinely new
anomaly (2025), not a repackaging of carry or trend.

Evidence status: Working paper, but unusually well externally
corroborated for one this new. Rule correspondence: Direct.
Implementation class: Professional (needs futures access), not a
clean retail ETF strategy despite being cheap in data terms. Validation
stage: Literature only.

Status: untriaged.

---

### A5. Treasury term-structure factors — RESOLVED, NO-GO (2026-07-20)

*(Prior draft: item 6, Tier 1. Citation status upgraded; important
implementation caveat added.)*

Built and tested (ETF-approximation version), clean NO-GO. Curve
steepener/flattener regime signal (FRED 10y-2y slope z-score) rotating
one-hot across SHY/IEF/TLT. Standalone WFO Sharpe 0.19 looked routinely
weak, but the decisive test (per A1's lesson) compared it against static
duration baselines: static 100% SHY beats the dynamic strategy on every
metric (Sharpe 0.90 vs 0.19, CAGR 1.5% vs 0.8%, MaxDD -5.7% vs -8.2%),
the same "dynamic loses to static" pattern as A1. Full report:
`research/allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md`.

Mechanism. Curve-factor positioning (steepener/flattener, relative
value across duration buckets, roll-down) using investable, non-
parametric term-structure factors.

Source(s). Filipović, Pelger & Ye, *"Shrinking the Term Structure,"*
NBER WP 32472 (2024), verified, high-pedigree (EPFL, Stanford). ⚠
Update: per Markus Pelger's own faculty page, this paper is now listed
as accepted at the Review of Finance, stronger than "NBER working
paper" status. Important implementation caveat the prior draft
missed: the paper identifies four investable factors from a rich
cross-section of Treasury cash flows, including a fourth "complexity"
factor tied to recession performance. A simple SHY/IEF/TLT three-ETF
implementation provides only three broad duration buckets and cannot be
presumed to reproduce the fourth factor. A closer replication needs cash
Treasuries, STRIPS, Treasury futures, or a substantially richer
instrument set.

Why it's plausible. The term structure is driven by monetary-policy
expectations, inflation risk, and duration-risk appetite.

Data requirements. Free for the three-ETF approximation; richer
instruments needed for a fuller replication.

How it differs from what's already been tried. Curve/term-structure
signals, not price-only timing.

Evidence status: Peer-reviewed, now accepted at a strong journal.
Rule correspondence: Direct for the full model; mechanism only
for a 3-ETF approximation. Implementation class: Professional for the
full model; Retail for the explicitly-labeled approximation. Validation
stage: Walk-forward OOS (approximation rejected; full model untested).

Status: resolved, NO-GO (approximation only). See
`research/allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md`.

---

### A6. ETF-implied FX expectations (hedge/unhedged flow signal)

*(Prior draft: item 9, Tier 2. Its own deprioritized-caution status is
now itself contested, see below; keep as untriaged pending a direct
re-read, do not deprioritize.)*

Mechanism. Extract currency-return expectations from investors'
revealed choices between matched hedged and unhedged share classes of the
same underlying international ETF; use the inferred expectations to trade
FX or set hedge ratios.

Source(s). Leonie Bräuer, *"Exchange Rate Expectations and Currency
Demand"* (working paper, 2025 drafts).

Correction to a correction: the prior draft warned that this
paper's finding might be reversed; that survey expectations explain ETF
allocations, rather than ETF-implied expectations outperforming surveys
at forecasting FX returns. An independent review disputes that reading,
stating the paper reports portfolio-implied expectations do forecast
subsequent exchange rates more accurately than survey expectations, macro
models, and conventional currency-pricing factors, and that there are
two distinct questions in the paper (whether hedge choices relate to
expected returns, and whether expectations inferred from those choices
predict subsequent FX rates), both of which the paper is said to support.
This reversal has not been independently re-confirmed by directly
re-reading the paper's own claims section a third time, given that
this citation has now been characterized two different ways by two
different passes, the responsible position is to flag it as contested
pending a direct re-read, not to simply flip the verdict a second time.
Read the paper's results section yourself before relying on either
characterization.

Why it's plausible. Extracting beliefs from capital-backed choices
(hedge ratio selection) is conceptually more grounded than survey-based
sentiment, since it reflects money actually at risk.

Data requirements. Feasible but tedious, matched ETF pairs,
consistent AUM history, clean same-exposure/different-hedge-status
mapping. The operational difficulty (assembling point-in-time AUM, flow,
and holdings data without survivorship or staleness problems) is real
regardless of which reading of the finding is correct.

How it differs from what's already been tried. A revealed-preference
FX signal from investor hedging choices, not another U.S. equity
characteristic sort.

Evidence status: Working paper (real, exists). Rule
correspondence: Contested, Direct per the review's reading, Mechanism-
only-with-reversed-sign per the prior reading. Implementation class:
Professional/complex data assembly. Validation stage: Literature
only, and specifically flagged as needing direct primary-source
confirmation before use either way.

Status: untriaged; do not build without first directly re-reading the
paper's results section to resolve which characterization is correct.

---

### A7. Pre-FOMC long-Treasury drift — RESOLVED, NO-GO (2026-07-20)

*(Prior draft: item 11, Tier 3, "Medium" confidence, sourced to an
unverified "AEA 2026 draft." Citation now replaced with a verified,
current, directly-on-point paper, upgraded from parked/Tier-3 status.)*

Built and tested, clean NO-GO. New `fomc_calendar.py` (free Fed
calendar scraper, 122 scheduled meeting dates 2011-2026) + `fomc_drift`
strategy (long TLT/IEF/EDV the day before, exit at/after). Full 54-fold
WFO: OOS total return 0.45% over 13.5 years (essentially flat),
Sharpe 0.10, WFE 0.44 (below this project's 0.50 overfitting floor),
regime halt active (winning combo unstable, selected in only 14/54
folds). Not an eval-window or data-quality artifact, a genuine "no
exploitable drift in this implementation" result. Full report:
`research/allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md`.

Mechanism. Long TLT/IEF/EDV on the day before scheduled FOMC meetings,
exit at or around the announcement.

Source(s). Replaces the previously-cited unverified "AEA 2026
draft." Jun Pan & Qing Peng, *"The Pre-FOMC Drift in Long-Term Treasury
Bonds"* (current draft June 2, 2026; also circulated as *"The Pre-FOMC
Drift and the Secular Decline in Long-Term Interest Rates,"* AEA 2026
conference program), verified real. Documents positive,
statistically significant long-Treasury returns specifically on the day
*before* scheduled FOMC announcements (earlier than the equity pre-FOMC
drift), concentrated at longer maturities, driven primarily by the
term-premium component and uncertainty resolution (captured by a
pre-FOMC drop in the MOVE index). Explicitly contrasts with Lucca &
Moench (2015)'s original 24-hour-window equity framing. Neuhierl &
Weber's "Monetary Momentum" (NBER WP 24748, verified separately) remains a
valid *related* FOMC-drift reference but should not be the principal
citation for this specific Treasury-timing rule.

Why it's plausible. An uncertainty premium: elevated labor-market
uncertainty predicts and strengthens the drift; the pre-FOMC MOVE-index
decline captures uncertainty resolution.

Data requirements. Free: TLT/IEF/EDV daily prices, FOMC calendar.
Define the event window precisely (previous close → announcement open, or
another interval) before testing.

How it differs from what's already been tried. A pure event-driven
calendar anomaly with a direct, current (2026) academic citation.

Evidence status: Working paper (current, June 2026, from a credible
institution, SAIF/Shanghai Jiao Tong). Rule correspondence: Direct.
Implementation class: Retail/Professional. Validation stage:
Literature only, recent result, not yet broadly independently replicated
outside its own paper. Treat as a replication candidate, not an
established production anomaly.

Additional source (batch 2026-09-23). Re-proposed with Sebastian
Hillenbrand, *"The Fed and the Secular Decline in Interest Rates,"* *Review
of Financial Studies* 38(4), 981–1013 (2025), verified. It shows the
three-day FOMC window captures the secular decline in Treasury yields,
which is peer-reviewed support for the mechanism. Pan & Peng metadata
correction: SSRN 4764451. The day-before 10-year yield drop is 0.79 bp
(t = -2.39) in the June 2026 draft, but 0.68–0.71 bp in the February 2025
draft, so cite the draft date alongside the number. Quick sanity check,
not a WFO result (`artifacts-2026-09-23-web-batch/`): holding TLT only
on the trading day before each scheduled FOMC announcement gave Sharpe
0.18 over 2021-02 → 2026-04 (41 events) and 0.39 over 2011-03 → 2026-04
(120 events). IEF came out at -0.08 and 0.25. This is the corrected day
-1 that the 2026-07-20 run missed, and it is still weak. The queued
`fomc_drift` retest is likely to confirm the NO-GO rather than overturn
it. Sizing caveat on the original report: the signals path sized each
entry at `SIGNAL_POSITION_SIZE` = 3% of cash, so its "0.45% total return,
essentially flat" is mostly a sizing artifact. Its Sharpe (0.10) is the
number to compare. Set the size to 1.0 in the retest.

Status: resolved, NO-GO. See `research/allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md`.

---

### A8. Headline/LLM sentiment on small/mid-cap equities — RESOLVED, NO-GO (2026-07-24)

*(Prior draft: item 12, Tier 3, "High" confidence. Publication claim
corrected; author-acknowledged decay risk added.)*

Mechanism. LLM/NLP classifier on news headlines generates a daily
long/flat/short signal; trade the delayed post-publication response in
smaller names.

Source(s). Lopez-Lira & Tang, *"Can ChatGPT Forecast Stock Price
Movements?,"* SSRN/arXiv, latest public revision October 28, 2025. ⚠
Remove the "forthcoming Journal of Financial Economics" claim, the
public SSRN/arXiv records confirm the paper and its latest working-paper
revision but do not independently confirm JFE acceptance; state it as
"working paper, publication status not independently confirmed." The
latest abstract adds two points worth including: the drift is stronger in
smaller stocks and after negative news (as previously noted), and
strategy returns decline as LLM use becomes more widespread, an explicit
crowding/decay warning from the authors themselves. Saqur, Kato, Vinden &
Rudzicz, *"NIFTY Financial News Headlines Dataset,"* arXiv:2405.09747,
verified real; use as a data resource, not as independent replication
of the alpha result.

Data requirements. Point-in-time headline feed, immutable model/
version specification, latency assumptions, delisted-firm handling,
execution-cost threshold.

How it differs from what's already been tried. Not another equity
price-action/fundamental sort. See relation note above re: paused
candidate #8 (Google Trends), different mechanism, no redundancy.

Evidence status: Working paper (real, actively revised). Rule
correspondence: Direct, with an author-acknowledged decay risk.
Implementation class: Professional (point-in-time data is the hard
part). Validation stage: Literature only.

Status: RESOLVED, NO-GO. Built and tested, genuine point-in-time
data confirmed feasible (Alpaca `/news`, 0-day publish lag by design), a
50-symbol/2-year midcap400 pilot backfilled and scored (7,975 headlines,
real score variance), but WFO OOS Sharpe 0.25 vs SPY 1.14, aggregate WFE
0.02 (target ≥ 0.50), the in-sample edge does not survive out of sample.
Full report: `research/stock-signals/headline-sentiment/2026-07-24-headline-sentiment-nogo.md`.

---

### A9. Direct CIP/cross-currency basis trading

*(Prior draft: item 1, Tier 1, "High" confidence, ranked #1 overall.
Materially reframed and downgraded for a retail/ETF workflow, read this
one carefully before treating it as the automatic top pick.)*

Mechanism. Harvest the covered-interest-parity deviation itself (the
cross-currency basis swap spread) directly, via forwards/swaps, not
as a tilt on an ETF-based carry portfolio.

Source(s). Wenxin Du, Alexander Tepper & Adrien Verdelhan, *"Deviations
from Covered Interest Rate Parity,"* *Journal of Finance* 73 (2018),
verified, foundational. Mai Dao, Pierre-Olivier Gourinchas & Oleg
Itskhoki, *"Breaking Parity,"* NBER WP 34443 (2025), verified,
high-pedigree, independently confirms the balance-sheet-constraint
mechanism.

Important reframing: the literature strongly validates the *CIP
deviation and its regulatory/balance-sheet cause*; it does not
validate "tilt a G10 carry ETF portfolio using the basis as a signal,"
which is a separate, untested predictive hypothesis layered on top.
Direct CIP arbitrage requires spot, forwards/swaps, funding,
collateral, and balance-sheet capacity that FX ETFs do not provide. Split
this into two distinct candidates: (a) direct basis arbitrage
(institutional-only), and (b) a basis-conditioned carry tilt on retail
FX ETFs (an unvalidated extension).

Data requirements. Free FRED basis series for monitoring; actual
harvesting requires institutional derivatives access.

How it differs from what's already been tried. Balance-sheet/
regulatory-constraint anomaly, not price prediction.

Evidence status: Peer-reviewed (both papers). Rule correspondence:
Direct mechanism for (a); mechanism-only for (b). Implementation
class: Institutional for (a); Retail proxy (unvalidated) for (b).
Validation stage: Literature only.

Status: untriaged; but demoted from the previous draft's #1 ranking,
do not rank this first for a retail/ETF-based workflow, this project's
default. FX ETFs do not directly implement the documented arbitrage. It
belongs near the top only for a desk with actual forwards/swaps/funding
access, which this project does not have.

---

# B. Risk and exposure overlays

Candidates better used as risk-management triggers than as standalone
directional trades.

### B1. Stablecoin stress signal

*(Prior draft: item 8, Tier 2, "High" confidence. Venue and directionality
corrected.)*

Mechanism. Use stablecoin depeg/stress events as a crypto plumbing
signal.

Source(s). Perez Riaza & Gnabo, *"From depegs to jumps,"* *Journal of
International Money and Finance* 155 (2025), verified; a Tether depeg
raises BTC/USD jump probability nearly fivefold within 5 minutes. Ma, Zeng
& Zhang, *"Stablecoin Runs and the Centralization of Arbitrage,"* NBER WP
33882 (2025), verified.

Venue correction: this paper is accepted at the Review of
Financial Studies, not the *Journal of Finance* as the prior draft
stated, confirmed directly via the lead author's own faculty page
(yimingma.com), which lists it explicitly as "Review of Financial
Studies, Accepted," also noting IMF Global Financial Stability Report and
Financial Times/Forbes/NPR coverage.

Mechanism correction: the depeg paper documents a sharp increase in
the *probability and magnitude* of BTC price jumps; it does not
establish that the expected jump is reliably negative. Depegs raise *jump
risk* (two-sided), not a guaranteed short opportunity. The runs/
arbitrage-concentration paper explains why pegs are structurally fragile;
it doesn't make every depeg an automatic short signal either.

Recommended use: a leverage-reduction trigger, a position-size/risk-
limit overlay, a convexity-purchase trigger where options are liquid, or
a directional short only when an independently validated price-direction
signal agrees, not an unconditional short.

Data requirements. Free: recent exchange-level minute bars via free
exchange APIs or CCXT-style pulls; cross-venue data quality (especially
around delistings) is the main practical risk.

How it differs from what's already been tried. A crypto-specific
collateral/settlement stress signal tied to market structure.

Evidence status: Peer-reviewed (both, one now at a top-tier venue).
Rule correspondence: Mechanism only for direction (jump risk is
two-sided). Implementation class: Professional. Validation stage:
Literature only.

Status: untriaged; scope as a risk overlay, not a standalone
directional strategy, per the correction above.

---

### B2. FOMC country-ETF price discovery

*(Prior draft: item 3, Tier 1, "High" confidence, framed as a standalone
spillover trade. Magnitude corrected; the trading-rule claim itself is
now unproven and needs its own test.)*

Mechanism. Originally proposed as a spillover *trade*: enter on the
ETF's early reaction, hold for the local market's opening gap.

Source(s). Fatih Kansoy (Oxford), *"The Immediate Global Impact of US
Monetary Policy"* (SSRN 5871422), verified, real, current. Magnitude
correction: the current draft reports approximately $150–300
billion in non-U.S. equity repricing for a one-standard-deviation shock
(a range), not a single fixed "$280 billion" figure as previously stated.
An earlier abstract/version may have used a different point estimate;
use the range from the current draft. The paper also notes announcement
effects do not fully reverse.

Important reframing: this is strong evidence of *price discovery*;
that U.S.-listed country ETFs rapidly and accurately incorporate FOMC
shocks while local markets are closed. It does not by itself
demonstrate that a trader can (1) observe the ETF's first 15–30 minute
reaction, (2) enter *after* that reaction, and (3) earn abnormal returns
waiting for the local market to reopen. By the time you observe and act
on the ETF's reaction, the ETF has already done the price discovery, the
later local-market gap is not automatically additional *ETF* profit; it's
evidence the ETF was right, not evidence there's a second bite of the
apple. Rename this candidate "FOMC country-ETF price discovery and
residual continuation test," and separate two distinct proposed trades:
trading immediately from an independently measured rate surprise, versus
trading after observing the ETF's own reaction (the latter needs a direct
entry-to-exit return test before being called a strategy).

Data requirements. Free/cheap: FOMC calendar, intraday country-ETF
data.

How it differs from what's already been tried. An ex-U.S. price-
discovery effect created by asynchronous market hours around scheduled
macro events.

Evidence status: Peer-reviewed-quality working paper (Oxford). Rule
correspondence: High for the price-discovery mechanism; Low-Medium
for the specific retail trading rule as originally proposed; this
needs its own direct test. Implementation class: Retail/Professional.
Validation stage: Literature only for the mechanism; no test yet for
the actual proposed rule.

Status: untriaged; rename applied, treat the two entry variants (trade
the surprise directly vs. trade after the ETF's reaction) as two separate
hypotheses to test.

---

### B3. Bond ETF stale-NAV/fair-value dislocations

*(Prior draft: item 7, Tier 2, "High" confidence, framed as a raw-
discount-buying rule. Logical gap identified, the raw rule is downgraded;
a redesigned version is proposed.)*

Mechanism. Originally proposed as: buy raw NAV discounts, especially
in high-yield ETFs.

Source(s). Fulkerson, Jordan & Riley, *"Predictability in Bond ETF
Returns,"* *Journal of Fixed Income* 23(3) (2013), published in the
Winter 2014 issue (the DOI and working-paper date are 2013, but the
print issue is Winter 2014, a minor but real correction); confirms large
historical return differences, ~0.96%/month long-short alpha in-sample.
Karmaziene & Terrada, *"Fast ETFs, Slow Bonds,"* *Finance Research
Letters* 90 (2026), verified; rising yields widen discounts primarily in
high-yield ETFs; ETF prices react quickly while NAVs lag because
underlying bonds trade infrequently; discounts subsequently disappear.

Important logical gap the prior draft missed: "the discount
disappears" does not necessarily mean the ETF price rises to close
the gap. It may instead disappear because the *stale NAV* falls toward an
already-informed ETF price, i.e., the ETF may have been right all along
and the NAV is the one catching down, not up. A raw discount strategy
that assumes the ETF price will rise is not directly supported by this
mechanism as described.

Recommended rewrite of the strategy: estimate an independent fair-
value NAV using recent bond trades, Treasury moves, credit-index moves,
and ETF price discovery. Trade the residual deviation between ETF price
and estimated *contemporaneous* fair value, not the raw reported
premium/discount against a potentially stale official NAV. Before relying
on this, separately measure: subsequent ETF-price return, subsequent
reported-NAV change, the portion of convergence attributable to each, and
bid-ask/shorting costs.

Data requirements. Live premium/discount data is often free from
issuers and ETF portals; building a long, clean historical series is the
main friction; the fair-value redesign needs bond-trade/Treasury/credit-
index data too.

How it differs from what's already been tried. Fixed-income ETF
market microstructure.

Evidence status: Peer-reviewed (both). Rule correspondence:
Mechanism only, pending the fair-value-residual redesign, the raw-
discount rule as originally stated is downgraded. Implementation
class: Professional (fair-value estimation is nontrivial). Validation
stage: Literature only.

Status: untriaged; build the fair-value-residual version, not the raw
discount rule.

---

### B4. Crypto volatility-premium regime indicator

*(Prior draft: item 14, Tier 3, "Medium/Low" confidence, deprioritized.
New academic support found, promoted out of deprioritized status, but
still an indicator, not a complete strategy.)*

Mechanism. Compare Deribit DVOL to realized vol as an indicator of
options-market risk appetite; originally proposed as a complete tradable
rule ("short weekly straddles whenever DVOL exceeds trailing realized
vol").

Source(s). Deribit DVOL methodology (practitioner). New academic
support found: *"Risk Premia in the Bitcoin Market,"* arXiv:2410.15195
reports Bitcoin has a larger variance risk premium than the S&P 500,
with risk premia varying across volatility regimes. This supports the
broad insurance-premium mechanism but does not validate the specific
proposed DVOL-minus-realized-vol trading rule as written. The strategy
still needs to define: option tenor and strike selection, delta-hedging
frequency, whether realized vol is backward-looking or forecast,
skew/jump exposure, bid-ask spreads and settlement assumptions,
margin/collateral/liquidation/venue risk, and tail-loss limits.

Data requirements. Free: Deribit public API, CoinGlass/CoinGecko.

How it differs from what's already been tried. Delta-neutral, weekly
options-expiry horizon.

Evidence status: Academic mechanism now supported (Medium-High);
specific DVOL rule unsupported as a complete strategy (Medium-Low). Rule
correspondence: Mechanism only. Implementation class: Professional
(real options mechanics). Validation stage: Literature only. Treat
DVOL-minus-realized as an indicator, not a complete tradable return
definition.

Status: untriaged; no longer deprioritized given the new citation, but
still needs full rule specification before this is buildable.

---

# C. Portfolio-construction and research methods

These are not standalone alpha sources; they're methods for improving an
existing strategy set, and should be evaluated by whether they add value
out-of-sample to what you already have, not as independent trades.

### C1. Investment Base Pairs

*(Prior draft: item 5, Tier 1, "High" confidence, largely unchanged,
with an explicit note that the ETF adaptation is a new application, not
a replication.)*

Mechanism. Decompose cross-sectional signals into asset-pair
portfolios; keep only pairs with strong own- and cross-asset explanatory
power.

Source(s). Christian Goulding & Campbell Harvey, *"Investment Base
Pairs,"* SSRN 5193565 (2025), verified, high-pedigree.

Why it matters here. A genuine methodology critique of conventional
quantile/linear-weighting portfolio construction, not a fragile anomaly
claim.

Data requirements. The 1,710-pair academic search is futures/
forwards-heavy; an ETF adaptation is materially different from the
original study and needs its own nested selection, untouched holdout, and
multiple-testing controls; it is not a direct replication.

How it differs from what's already been tried. Not "more momentum" or
"another stock ranking", a multi-asset portfolio-construction hypothesis.

Evidence status: Peer-reviewed, high-pedigree. Rule
correspondence: Direct for the futures study; the ETF adaptation is a
new, separately-untested application. Implementation class:
Professional (full model) / Retail (approximate ETF version). Validation
stage: Literature only.

Status: untriaged.

---

### C2. QuantEvolve-style automated strategy discovery

*(Prior draft: item 25, Tier 4, "High" confidence on citation. Reclassified
as a method, not a strategy, matches its own original framing.)*

Mechanism. Constrained evolutionary/multi-agent search for
interpretable rules across a multi-asset panel, gated by walk-forward and
deflated-Sharpe validation.

Source(s). Yun, Lee & Jeon, *"QuantEvolve,"* arXiv:2510.18569 (2025),
verified, Qraft Technologies, accepted at an ACM ICAIF-affiliated
workshop.

Why it matters here. A hypothesis-generation framework, not a
strategy, treat it as research infrastructure. Cap the search budget,
maintain an immutable final holdout, record every attempted rule, and
report multiple-testing-adjusted results if used.

Data requirements. Broad multi-asset data plus a strict validation
pipeline.

How it differs from what's already been tried. A discovery framework,
not a single hand-built signal.

Evidence status: Peer-reviewed-quality (workshop-accepted). Rule
correspondence: N/A; this is a method, not a rule. Implementation
class: Research infrastructure. Validation stage: Literature only.

Status: untriaged; lowest build priority given the effort to stand up
an evolutionary search pipeline; a method to keep in mind, not a queued
candidate.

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

Mechanism. Buy IEF (or TLT) at the close about 4 trading days before
month-end and sell at the close on the last trading day. Hold cash
otherwise. The source tested this timing on cash Treasuries financed at
repo, so the ETF version is a close adaptation.
Source(s). Jonathan Hartley & Krista Schwarz, *"Predictable End-of-Month
Treasury Returns,"* SSRN 3440417 (Nov 2019), sample 1990–2018. Verified:
Sharpe "around 1"; about 20 bp/month excess at the 10-year maturity; 0.25%
per month over the last 3 days. Practitioner corroboration: Allocate
Smartly (Oct 2019), which found the TLT effect had moved one day earlier
after 2014 (unaudited). NY Fed Liberty Street (Sept 2024) documents
month-end Treasury volume about 46% higher since 2020, which supports the
flow story but is not a return test.
Why it's plausible. Bond indexes extend their duration at month-end,
so index-tracking insurers and funds, and balanced funds rebalancing, buy
duration on predictable dates. Return skew is slightly positive, which
argues against a crash-premium explanation.
Data requirements. Free. IEF/TLT adjusted closes are already in `ohlcv`
from 2010, and a trading calendar is all else it needs. Enter and exit at
the close, which fits the 12:45 PT pre-close run.
How it differs from what's already been tried. Calendar-flow timing of
duration differs from slope/regime timing (A5, closed) and an equity signal. The
nearest closed arc is A7 (pre-FOMC Treasury, weak even on the right day).
Evidence status: Working paper. Rule correspondence: Close
adaptation (cash Treasuries → ETFs; the paper finds the best risk/reward at
2–5 years, so IEF is probably a better proxy than TLT). Implementation
class: Retail. Validation stage: Literature only; the quick sanity
check was positive on both windows (see the table above).

Status: CLOSED NO-GO (2026-09-24), `research/allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md`. Standalone premium held OOS (frozen IEF rule Sharpe 0.96 at 1 bp), but the SPY-funded overlay added nothing (0.909 vs 0.896, worse MaxDD) and the WFO halted with winner stability 5/17.

### A11. Pre-Treasury-Refunding-Announcement long TLT

Mechanism. Four times a year, hold TLT from the close two trading days
before the Quarterly Refunding Announcement (TRA) to the close of the day
before it. Hold cash otherwise.
Source(s). Chen Wang & Kevin Zhao, *"Pre-Refunding Announcement Gains in
U.S. Treasurys,"* SSRN 4764295 (first posted Mar 2024; draft Jul 2025), 129
TRAs from 1991 to 2023. Verified: 30-year bonds earn 24.3 bp on pre-TRA
days vs 1.9 bp on other days; 10-year 12.6 bp vs 1.8 bp; "annualized Sharpe
ratio exceeding four". That Sharpe comes from about 4 days a year in the
market, so it is not comparable with always-invested strategies. Won the
Quantpedia Awards 2024 (1st place).
Why it's plausible. A premium for holding duration into the
resolution of supply uncertainty; Treasury implied volatility falls on
pre-TRA days. The effect is reported to have grown as debt/GDP rose.
Data requirements. Free: but the historical TRA dates have to be
hand-built from Treasury's website (about 130 events, about 20 in the
pinned window). The small sample is the main statistical risk.
How it differs from what's already been tried. A fiscal-event duration
trade. The nearest closed arc is A7 (FOMC); the paper reports the two
interact (pre-TRA gains are stronger right after an FOMC meeting).
Evidence status: Working paper. Rule correspondence: Direct (ETF
substitution only). Implementation class: Retail. Validation
stage: Literature only (not sanity-checked; needs the date list).

Status: untriaged. Test it together with A10 as one "Treasury event
calendar" sleeve funded from idle cash.

### A12. Month-end equity-vs-bond rebalancing-flow tilt (SPY ↔ IEF)

Mechanism. If stocks have outperformed bonds month-to-date, 60/40
rebalancers must sell equities and buy bonds near month-end, and the
reverse after equity losses. Tilt toward the asset the rebalancers will buy
in the last days of the month. The paper's tested rule is a long-short
futures trade; a long-only SPY↔IEF switch is an untested close
adaptation.
Source(s). Campbell R. Harvey, Michele G. Mazzoleni & Alessandro Melone,
*"The Unintended Consequences of Rebalancing,"* NBER WP 33554 (Mar 2025,
revised Jan 2026) / SSRN 5122748. Revise-and-resubmit at the *Journal of
Finance*, confirmed on Melone's faculty page. Verified, Table 6: 10.20% a
year excess return, 9.17% volatility, Sharpe 1.11 (Sept 1997–Mar 2023),
paying off most in high-VIX periods.
Why it's plausible. Trillions in calendar-driven rebalancing with
limited arbitrage capital; the payoff is largest in stress, which is when
an equity-heavy book needs it.
Data requirements. Free: SPY and IEF closes, both in `ohlcv`.
How it differs from what's already been tried. A cross-asset flow
imbalance differs from a stock-level signal. It overlaps A10 mechanically
(both buy bonds at month-end after equity rallies), so test them together.
Evidence status: Working paper (R&R). Rule correspondence: Close
adaptation. Implementation class: Retail approximation. Validation
stage: Literature only. The sanity check showed a mild improvement over
SPY (0.97 vs 0.91 pinned, 0.91 vs 0.84 long) with drawdown unchanged.

Additional source (batch 2026-09-28). Re-proposed by the ChatGPT
report as its top pick. It adds the paper's daily Threshold signal,
which is a different rule from the month-end tilt above. Verified against
the NBER PDF (w33554): "a one-standard-deviation increase in the Threshold
(Calendar) signal leads to a decrease in equity returns of approximately
16 bps (17 bps) and an increase in bond returns of about 4 bps (2 bps)
over the next trading day," reverting "almost entirely within two weeks."
Correction to the report: the tested signal averages Threshold signals
over bands δ = 0%–2.5% in 0.1% steps (eq. 2), not a single 2 pp trigger.
Predictive power peaks near 2 pp. Sanity check (a single 2 pp band,
hold IEF instead of SPY the next day; `artifacts-2026-09-28-web-batch/`):
Sharpe 0.94 vs SPY 0.91 on the pinned window and 0.89 vs 0.84 on the long
one. It fires on only ~1% of days, so the effect is too small to judge
without the averaged signal.

Status: untriaged.

### A13. Factor momentum across smart-beta ETFs

Mechanism. Rotate monthly among factor ETFs (QUAL, VLUE, MTUM, USMV,
SIZE), holding the top-ranked by trailing 1–12-month return.
Source(s). Sina Ehsani & Juhani Linnainmaa, *"Factor Momentum and the
Momentum Factor,"* *Journal of Finance* 77(3), 1877–1919 (2022), verified:
"factor momentum explains all forms of individual stock momentum." The
paper uses long-short stock-level factors; long-only factor ETFs carry
the market beta as well.
Why it's plausible. Factor returns are autocorrelated because they
track persistent macro and institutional rotation states.
Data requirements. Free: but not in the DB yet. The ETFs start
2011–2013, which is enough for the pinned window.
How it differs from what's already been tried. Ranks factor portfolios rather
than stocks, so it is not the `xs_momentum` single-stock sort. It stays
100% U.S. large-cap equity, though, so it will correlate heavily with SPY,
which is the §4 correlation-cap failure pattern.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged.

### A14. Turn-of-month equity/T-bill rotation (institutional rebalancing)

Mechanism. Hold SPY during the paper's 8-trading-day turn-of-month
window (last 4 + first 4) and T-bills otherwise.
Source(s). Nuri Volkan Kayacetin, *"Infrequent Rebalancing, Risk Deferral,
and Equity Returns at the Turn of the Month,"* *Journal of International
Financial Markets, Institutions & Money* 109, 102309 (June 2026); SSRN
7201062. Verified: 30 countries from 1994 to 2023, about 10 bp a day
in-window vs about 0 otherwise. The paper also finds the effect was
arbitraged away for about a decade after publication before returning.
Not verified: the report's "0.45%/month US alpha". Mechanism antecedent:
Etula et al., "Dash for Cash," RFS 33(1) 2020 (see parked D).
Why it's plausible. Payroll, pension and retirement flows cluster at
month boundaries.
Data requirements. Free.
How it differs from what's already been tried. An index-level calendar
rule rather than a stock signal. It is related to the Lakonishok–Smidt
turn-of-month effect.
Evidence status: Peer-reviewed. Rule correspondence: Direct.
Implementation class: Retail. Validation stage: Literature only.
The sanity check failed on the pinned window: in-window SPY days
averaged 3.0 bp against 8.1 bp outside. It was positive only on the long
window (0.70 Sharpe, still below SPY's 0.84).

Status: untriaged; recommend not queuing; it fails the window that
matters.

### A15. Bitcoin upside-vs-downside semivolatility timing *(crypto — see scope note)*

Mechanism. Scale spot-BTC exposure using separate upside and downside
realized semivariance (the sum of squared returns on one side of zero: only
the up moves for upside, only the down moves for downside), cutting on downside volatility but not on explosive upside volatility.
A 1.0x-capped version is claimed to be in the paper.
Source(s). Daniel Batista da Silva & Marcelo Fernandes, *"Upside Risk and
Return Timing in Bitcoin,"* SSRN 7226305 (Aug 2026); R&R at *Economics
Letters* per the author page. Exists. The report's figures (Sharpe
0.740 → 0.811, Sortino 1.256 → 1.704, 100%-cap spec) are unverified. The
abstract says only "substantially stronger risk-adjusted performance".
Why it's plausible. Crypto's positive jumps carry favorable information,
so symmetric vol targeting de-risks too much.
Data requirements. Free daily BTC; crypto OHLCV is already in the DB.
How it differs from what's already been tried. Asymmetric exposure
sizing in a different asset class; it is not an entry gate.
Evidence status: Working paper (R&R). Rule correspondence: Direct
(if the capped spec is confirmed). Implementation class: Retail.
Validation stage: Literature only.

Status: untriaged. Pull the PDF to confirm the numbers before any build.

### A16. Bitcoin time-series momentum *(crypto — see scope note)*

Mechanism. Hold spot BTC when its trailing 1–4-week return is positive,
cash otherwise. Freeze a single lookback; don't sweep it.
Source(s). Yukun Liu & Aleh Tsyvinski, *"Risks and Returns of
Cryptocurrency,"* *Review of Financial Studies* 34(6), 2689–2727 (2021),
verified against NBER WP 24877. Correction to the report: the 1–4-week
momentum result holds for Bitcoin. For Ethereum it is significant only at 1
day, and for Ripple only at 1–5 days, so treat it as a BTC-only rule.
Practitioner: Grayscale's 50-day MA study (an issuer with a commercial
interest).
Why it's plausible. No cash-flow anchor, slow diffusion of adoption news
and herding. The main value is sidestepping 80–90% drawdowns.
Data requirements. Free: already in the DB.
How it differs from what's already been tried. Time-series trend in a
different asset class. The nearest closed arcs are `leveraged_trend_*`
(which failed on leveraged-ETF decay, not the trend logic) and the equity
momentum sorts.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail. Validation stage:
Literature only.

Additional sources (batch 2026-09-28). Re-proposed as "crypto TSMOM
long/flat". Han, Kang & Ryu, SSRN 4675565 (Dec 2023, since retitled
*"Momentum in the Cryptocurrency Market: A Comprehensive Analysis under
Realistic Assumptions"*). The abstract is verified: long-only market
TSMOM with a 28-day lookback and 5-day hold gives Sharpe 1.51 vs 0.84 for
the market, net of realistic costs. Cross-sectional momentum is "almost
non-existent." The report's quote on the short side losing money is
unverified (full text blocked). The 28/5 cell is the best of a grid,
so freeze a neighbourhood and deflate. A companion sizing source: Grobys,
Kolari, Sandretto, Shahzad & Äijö, *"Cryptocurrency momentum has (not) its
moments,"* *Financial Markets and Portfolio Management* 39(4), 443–476
(2025), verified: volatility management mitigates crypto momentum crashes.
The paper is about cross-sectional momentum, so applying it to this rule
is an extrapolation.

Status: untriaged.

### A17. ENSO-conditioned soft-commodity allocation

Mechanism. Use NOAA ENSO (Niño 3.4) state together with price features
to forecast coffee, cocoa, sugar, cotton and orange-juice futures, via a
ridge model.
Source(s). Mohit Apte, *"ENSO Signals and Out-of-Sample Predictability in
Soft Commodity Futures,"* SSRN 6789516 (2026). Verified: cost-adjusted OOS
Sharpe 1.05; ENSO adds about 0.10 Sharpe to a price-only model; climate
alone is negligible; includes a frozen 2023–2026 holdout. Mechanism
support: Ubilava (AJAE) on ENSO and wheat prices.
Why it's plausible. ENSO is an exogenous, slowly evolving, public
physical driver of crop supply.
Data requirements. Feasibility risk. The paper used ICE futures from
Datastream/WRDS. The retail ETN proxies for coffee, cocoa and cotton were
largely delisted, leaving CANE (sugar), CORN, SOYB and WEAT, all already in
`ohlcv`. Most of the reported edge comes from price features, not climate.
How it differs from what's already been tried. It is not the parked
harvest/planting seasonality idea (off-topic citation). The predictor is a
measured climate state.
Evidence status: Working paper. Rule correspondence: Close
adaptation. Implementation class: Professional (retail only as an
approximation). Validation stage: Literature only.

Status: untriaged; low; the ETF proxies don't cover most of the studied
contracts.

# B. Risk and exposure overlays

### B5. Volatility-managed SPY holding (inverse realized variance, capped 1.0x)

Mechanism. Scale the SPY holding by min(1, c / σ²), where σ² is trailing
21–63-day realized variance and c is fixed in advance. The remainder sits in
T-bills. This sizes the index core itself; it is not an entry gate.
Source(s). Alan Moreira & Tyler Muir, *"Volatility-Managed Portfolios,"*
*Journal of Finance* 72(4), 1611–1644 (2017), verified. Counter-evidence
(verified): Cederburg, O'Doherty, Wang & Yan, *"On the Performance of
Volatility-Managed Portfolios,"* *JFE* 138(1), 95–117 (2020): across 103
strategies, real-time versions "generally earn lower certainty equivalent
returns and Sharpe ratios" than unmanaged portfolios. The market factor is
the exception that tends to survive (Barroso & Detzel, as summarized by
DeMiguel et al.). Proposed by two reports (merged here).
Why it's plausible. Volatility clusters but expected returns don't rise
in proportion, so risk-adjusted return is worst right after volatility
spikes.
Data requirements. Free: SPY only.
How it differs from what's already been tried. The VIX *level* entry
gate was rejected; vol-aware *sizing* was the part that worked. This
applies sizing to the SPY core, which is now the benchmark. The 1.0x cap
removes the paper's upside-leverage half.
Evidence status: Peer-reviewed (mixed). Rule correspondence: Close
adaptation (capped). Implementation class: Retail. Validation
stage: Literature only. Sanity check, with c set to the expanding
median of past variance (no lookahead): Sharpe 1.02 vs 0.91 and MaxDD
-10.1% vs -24.5% on the pinned window, at the cost of CAGR (10.2% vs 15.1%).
The long window moved the same way. This is directly relevant to the
owner's open "how much in SPY" decision.

Additional sources (batch 2026-09-28). Proposed again by two
reports. Harvey, Hoyle, Korgaonkar, Rattray, Sargaison & Van Hemert, *"The
Impact of Volatility Targeting,"* *Journal of Portfolio Management* 45(1),
14–33 (2018), verified: Sharpe gains "only for 'risk assets', such as
equity and credit," while tail reduction holds across all asset classes.
Alankar, Maymin, Maymin, Scholes & Zhang, arXiv 2603.03213 (2026),
verified. The report quoted this one selectively. Vol-managed SPX
Sharpe is 0.407 vs 0.335 over 2000–Jan 2026, "most of it in the 2000-2004
dot-com decline." From 2003 onward the gain compresses to 0.017 (0.488
vs 0.471). That fits the Cederburg result. Expect the capped version to
cut drawdown, not raise Sharpe.

Status: untriaged; shortlist.

### B6. VIX/VIX3M term-structure sizing of the index holding

Mechanism. Reduce SPY size when the VIX curve inverts (VIX/VIX3M above
about 0.95) and restore it quickly when it normalizes. Per the report's own
evidence, do not use it as an exit or short signal: backwardation has
predicted *positive* subsequent S&P returns (a contrarian result, per
Macrosynergy's 2018 summary).
Source(s). David P. Simon & Jim Campasano, *"The VIX Futures Basis:
Evidence and Trading Strategies,"* *Journal of Derivatives* 21(3), 54–69
(2014), verified. It supports the basis as a VIX-futures risk premium, not
SPY timing. The thresholds are practitioner-sourced (Six Figure Investing).
Why it's plausible. Curve inversion marks forced deleveraging.
Data requirements. Free: ^VIX and ^VIX3M daily (VXV history starts
2007-12).
How it differs from what's already been tried. It sizes on the curve
*slope*; the rejected gate blocked on the VIX *level*. It is still close to
that rejected family, and the literature's direction argues against
cutting risk on inversion.
Evidence status: Peer-reviewed (mechanism) / Practitioner (rule).
Rule correspondence: Mechanism only. Implementation class: Retail.
Validation stage: Literature only.

Status: untriaged; low; B5 covers the same need with better evidence.

### B7. Excess Bond Premium (EBP) intermediary-risk overlay

Mechanism. Cut SPY exposure when the EBP (the credit spread net of
expected default) widens sharply, a sign of dealer balance-sheet strain.
Source(s). Simon Gilchrist & Egon Zakrajšek, *"Credit Spreads and
Business Cycle Fluctuations,"* *AER* 102(4), 1692–1720 (2012), verified;
Favara et al., FEDS Notes (2016).
Why it's plausible. Credit-supply shocks lead downturns and forced
deleveraging.
Data requirements. Data wall: not point-in-time. The Fed publishes a
monthly CSV and states "the entire history of the EBP may revise each
month." A backtest on today's file has lookahead. An honest test needs
archived monthly vintages, which are not known to exist publicly, or at
least a lag plus an explicit caveat.
How it differs from what's already been tried. A credit-market driver
entirely outside equity prices.
Evidence status: Peer-reviewed. Rule correspondence: Mechanism
only. Implementation class: Retail. Validation stage: Literature
only.

Status: untriaged; blocked on point-in-time data.

### B8. Stock–bond correlation-regime duration overlay

Mechanism. When the stock/Treasury correlation is positive (as in 2022),
move the defensive sleeve from duration to T-bills; allow duration ballast
when the correlation is clearly negative.
Source(s). Steve Laipply & Ananth Madhavan, *"Can Bonds Still Diversify
Multi-Asset Portfolios? Income versus Duration in Distinct Correlation
Regimes,"* *Journal of Portfolio Management* 52(5), 77–95 (2026), verified
(DOI 10.3905/jpm.2026.1.813). Also McMillan (2026) on G7 stock–bond
correlation. Neither tests this exact switching rule.
Why it's plausible. Long bonds hedge growth shocks but not inflation or
rate shocks.
Data requirements. Free: SPY, IEF/TLT, SHY/BIL.
How it differs from what's already been tried. It conditions on
*correlation*, not curve slope (A5, closed) or an HMM (parked). It only
matters once a duration sleeve exists (A10/A11, or snapshot Tier 1 #1).
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged.

### B9. Bitcoin/equity shared-risk budget *(crypto — see scope note)*

Mechanism. When BTC's rolling equity beta is high, treat BTC and SPY as
one risk bucket instead of giving diversification credit.
Source(s). Alejandro H. Drexler, Andre Guettler & Angela Sun, *"Crypto Is
Coming of Age: The Case of Bitcoin's Rising Beta,"* Chicago Fed WP 2026-16
(Aug 2026), verified. Equity beta rises and becomes significant around
2020.
Why it's plausible / How it differs. It addresses false
diversification directly. It is a risk control rather than alpha.
Data requirements. Free.
Evidence status: Working paper. Rule correspondence: Mechanism
only. Implementation class: Retail. Validation stage: Literature
only.

Status: untriaged; only relevant if a BTC sleeve exists.

### B10. Extreme-greed Bitcoin de-risking *(crypto — see scope note)*

Mechanism. Reduce an existing BTC long after the Fear & Greed index hits
"Extreme Greed". The paper studies *shorting* spot-BTC ETFs; long
reduction is an untested adaptation.
Source(s). Olena Onishchenko, *"Betting Against Bitcoin: Evidence from
Spot Bitcoin ETFs,"* *Journal of Behavioral and Experimental Finance* 50,
101191 (2026), verified: 0.24% 5-day abnormal return (12.10% annualized,
gross, before borrow costs). Short sample, since spot ETFs only launched
in Jan 2024. The report cites contradicting 2026 Fear & Greed
evidence.
Data requirements. Free (alternative.me index).
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged; low.

# C. Portfolio-construction and research methods

### C3. Hierarchical Risk Parity (HRP) allocation across sleeves

López de Prado, *"Building Diversified Portfolios that Outperform Out of
Sample,"* *Journal of Portfolio Management* 42(4), 59–69 (2016), verified.
Correlation-distance clustering, then recursive bisection by cluster
variance, with no matrix inversion. It forecasts no returns, so it only
becomes useful once there are several genuinely different sleeves. It
would sit alongside the lab's existing inverse-vol blend overlay
(`lab/blend.py`), not replace a signal. Status: untriaged; method; defer
until there is more than one non-equity sleeve.

### C4. Post-publication, exposure-adjusted harness for calendar sleeves

A method: judge calendar/event sleeves (A10–A12, A14) on their contribution
to total-account Sharpe and drawdown, and on performance after each
paper's sample end. Freeze the rule before looking at the holdout, and
report return per day invested. Motivated by verified decay evidence
(Kurov et al. 2021; Uppal; Cederburg et al. 2020; the Allocate Smartly
month-end shift). This turns the lab's "matched window" lesson into a
standing gate. Status: untriaged; adopt as the success criteria in any
A10–A12 brief. *Addition (batch 2026-09-28):* a cheap pre-screen
before any WFO. A small SPY-funded sleeve raises book Sharpe only if its
Sharpe exceeds ρ(sleeve, SPY) × SPY's Sharpe. This is the standard
mean-variance condition; the report cited no source.

### C5. Simple-first correlation-forecast benchmark

Michael Stamos, *"Forecasting Stock–Bond Correlation,"* *Journal of Portfolio
Management* 51(5), 134–142 (2025), verified (DOI 10.3905/jpm.2025.1.677).
Correction: the abstract offers "a parsimonious way" to forecast
correlation. The report's stronger claim, that parsimonious forecasts
perform *best*, is unverified. Rule: any regime or correlation model (e.g.
B8, or the parked Treasury HMM) must beat a rolling/EWMA correlation
forecast out of sample. This is consistent with §4's "complexity loses".
Status: untriaged; method; apply to B8.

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

Mechanism. Once a week, rank commodities with a liquid, unlevered US
ETF proxy by producer/merchant net-short hedging pressure. Use the CFTC
Disaggregated COT report and timestamp it by its Friday release, not the
Tuesday position date. Hold the top cohort as a sleeve funded from SPY,
with the rest in SPY. The paper tests a long-short futures factor, so a
long-only ETF selection is a close adaptation.
Source(s). Basu & Miffre, *"Capturing the Risk Premium of Commodity
Futures: The Role of Hedging Pressure,"* *Journal of Banking & Finance*
37(7), 2652–2664 (2013), verified (also cited under A2 as mechanism support).
Recent corroboration: Dossani, Kang & Pan, *"Hedging Pressure, Variance
Risk Premia, and Expected Futures Returns in the Commodity Market."* This
is conference slides only (J.P. Morgan Center for Commodities
symposium, Aug 2025, data Jan 1992–Apr 2024; "more robust after 2009"), and
its main specification needs options-implied variance, so don't cite it as
a publication or import that half.
Why it's plausible. Producers pay speculators to take price risk, an
insurance premium that doesn't depend on equity-market inefficiency.
Data requirements. Free and verified. The CFTC Disaggregated COT history
starts 2006-06-13, but only in the combined 2006–2016 zip; per-year files
begin 2010. ETF prices are also needed: DBC is in `ohlcv` only from
2026-05, so the single-commodity ETFs need a backfill. Main risk: ETF
roll schedules and tenors differ from the futures in the paper.
How it differs from what's already been tried. It uses positioning
data instead of price. The nearest closed arc is `commodity_trend` (A3, NO-GO:
12-1 price momentum on the same kind of ETF universe). It is distinct from
A2 carry, though both rest on the same hedging-pressure economics.
Benchmark against A3's result, USCI, and static DBC.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail (approximate ETF proxy).
Validation stage: Literature only.

Status: untriaged; shortlist.

### A19. Emerging-market country equity-premium forecast combination

Mechanism. Monthly, forecast the excess return of a fixed set of
liquid single-country EM ETFs by averaging simple predictor forecasts, with
no optimized weights. Hold those whose forecast clears SPY's forecast.
Source(s). Hollstein, Prokopczuk, Tharann & Wese Simen, *"Predicting the
Equity Premium around the Globe: Comprehensive Evidence from a Large
Sample,"* *International Journal of Forecasting* 41(1), 2025, verified
(SSRN 3567622; pages 208–228 not confirmed). "81 countries over a period of
up to 145 years … more predictable in emerging and frontier markets …
forecast combinations perform very well out of sample." The sample ends
around 2015, and the paper predicts local-currency index premia, not
US-listed ETF returns.
Why it's plausible. Predictability rises as market efficiency falls,
which is the opposite regime to the S&P 500, where every selection idea
failed.
Data requirements. ETF prices are free. The feasibility risk is
point-in-time macro vintages for the predictors. Use only predictors whose
release timing can be reconstructed cheaply; revised data leaks.
How it differs from what's already been tried. It is a different
geography at the country level. The nearest closed arc is the
international-rotation idea dropped from §6 on 2026-09-23.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged; low; the sample ends before the regime that matters.

### A20. Commodity basis-momentum rotation

Mechanism. Rank commodities by basis-momentum, the trailing 12-month
return of the first-nearby contract minus that of the second-nearby, and
hold the top-ranked ETFs.
Source(s). Boons & Porras Prado, *"Basis-Momentum,"* *Journal of Finance*
74(1), 239–279 (2019), verified. It "strongly outperforms benchmark
characteristics in predicting commodity spot and term premiums." The
abstract explicitly rejects a hedging-pressure explanation, so don't
bundle this with A18.
Why it's plausible. Constrained speculative capacity along the curve.
Data requirements. Data wall, verified. The report said front- and
second-month settlements are free from CME and CFTC. They are not. CME's
FAQ says historical end-of-day data "can be purchased from the CME DataMine
page," and the CFTC publishes positions, not prices. A2 found the same
wall: yfinance serves live contracts only. An ETF-only version can't
compute the signal.
How it differs from what's already been tried. It is curve-dynamics
momentum, distinct from A2 carry, A4 basis reversal (which hits the same
wall), and A3 price trend.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Professional (data).
Validation stage: Literature only.

Status: untriaged; blocked on paid futures-curve history.

### A21. Dollar carry timing via UUP/UDN

*Dedupe correction (2026-09-28, found by the skill test round):* this is the
same mechanism family as the parked 18A DOL-CAR-GAP item (2026-07-19
batch, "G10 currency three-factor core" bullet). 18A had the factor model
but no trading rule; A21 supplies the concrete time-series dollar-factor rule
from its originating paper. Treat 18A and A21 as one candidate; A21 is
the build spec.

Mechanism. Monthly, compute the average short-rate differential of the
USDX currencies over the US, a covered-interest-parity proxy for the
average forward discount. If it is positive, hold UDN (short USD);
otherwise hold UUP (long USD), or cash as the conservative variant.
Source(s). Lustig, Roussanov & Verdelhan, *"Countercyclical Currency Risk
Premia,"* *JFE* 111(3), 527–553 (2014), verified. The dollar carry trade
"delivers large excess returns, uncorrelated with the returns on well-known
carry trade strategies"; the average forward discount and US industrial
production growth "forecast up to 25% of the dollar return variation at the
one-year horizon." The paper uses forwards on a developed basket. USDX is
euro-heavy, with six currencies.
Why it's plausible. It compensates for shorting the dollar in bad times.
The long-USD state could hedge an equity book: UUP made Sharpe 1.03 in
2022, when SPY lost 18% (sanity table). That hedge must be measured, not
assumed. On Alpaca (see batch note): UDN is a K-1 partnership and hard to
borrow, and the no-K-1 USDU is long-dollar only. The deployable form is
therefore "USDU when US rates are higher, else T-bills (SGOV/BIL)". That
keeps the hedge state and drops the short-dollar leg.
Data requirements. Mostly free. `fred_series` already holds euro-area
and Japan short rates (`IRSTCI01EZM156N`, `IRSTCI01JPM156N`) and `TB3MS`;
GBP/CAD/SEK/CHF rates still need adding. UUP/UDN prices start in 2007 and
are not in `ohlcv`. Risks:
- UDN is small and shrinking (report cites $113M AUM, Jun 2026, unverified).
- Both are commodity pools that issue K-1 tax forms, which matters for a real-money account.
- The ETF history covers only about two long rate regimes.
How it differs from what's already been tried. It is a single
time-series dollar bet. The nearest closed arc is `fx_hedge_overlay` (A1,
NO-GO: dynamic carry+value+trend hedge ratio on EWJ/EZU), which was a
hedge-ratio rule, not a dollar-factor position.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation. Implementation class: Retail (ETF proxy). Validation
stage: Literature only.

Status: untriaged; shortlist.

### A22. Cross-sectional crypto momentum *(crypto — see scope note)*

Mechanism. Hold the top 3–5 of the 20 most liquid spot coins by 1–4-week
return, gated by BTC above its 50-day average.
Source(s). Liu, Tsyvinski & Wu, *"Common Risk Factors in
Cryptocurrency,"* *JF* 77(2), 1133–1177 (2022), verified: market, size and
momentum factors price the crypto cross-section. Counter-evidence,
verified: Han, Kang & Ryu (see A16) find cross-sectional crypto momentum
"almost non-existent" under realistic costs, unlike time-series momentum.
Data requirements. Free: but survivorship-prone. Coin lists need
point-in-time liquidity membership, and Alpaca's crypto list is narrow.
How it differs from what's already been tried. It is a cross-sectional
sort in a new asset class. The pre-lab crypto per-coin technical work
(2026-05/06) found no deployable edge after fees.
Evidence status: Peer-reviewed (factor); contradicted under costs.
Rule correspondence: Close adaptation. Implementation class:
Retail. Validation stage: Literature only.

Status: untriaged; low; A16 dominates it on the same evidence.

# B. Risk and exposure overlays

### B11. Stablecoin-liquidity crypto risk scaler *(crypto — see scope note)*

Mechanism. Forecast next-period BTC/ETH volatility from stablecoin
volume and upside volatility, and map it monotonically into 0–1× spot
exposure. The paper's version leverages up to 2× (exposure × (1 +
tanh z)); the capped rule is untested.
Source(s). Jones, Matsui & Knottenbelt, *"Stablecoins as Dry Powder: A
Copula-Based Risk Analysis of Cryptocurrency Markets,"* arXiv 2603.23480
(Mar 2026), also an IEEE conference paper, verified. Stablecoin upside
volatility gives a 9.48% MSE reduction. At a 20% vol target the strategy
returned 46.6% with Sortino 2.77 and MaxDD -12.9%, vs 40.8% / 1.96 /
-15.8% for the benchmark. Caveats the report omitted:
- Universe: 4 coins + 3 stablecoins.
- Data 2020–2024, with a single out-of-sample year (2024, bullish).
- Buy-and-hold made 89%.
- The downside-volatility causality "failed to generalise out-of-sample".
Data requirements. Free daily OHLCV, but stablecoin "volume" differs
by venue, so freeze one source.
How it differs from what's already been tried. B1 uses depeg *events*;
this uses stablecoin *volume* as a volatility forecaster.
Evidence status: Working paper / conference. Rule correspondence:
Close adaptation. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged; low; one OOS year.

### B12. Credit/financial-conditions exposure scaler (ANFCI or HY OAS)

Mechanism. Weekly, reduce SPY exposure gradually, not binary, when
financial conditions are both tight and tightening, and restore it as they
ease. Two reports proposed this with different indicators, merged here:
the Chicago Fed ANFCI (report 1), or the ICE BofA high-yield OAS
against its moving average (report 2). Both are mechanism-only rules.
Source(s). Verified:
- Saunders, Spina, Steffen & Streitz, *"Corporate Loan Spreads and Economic Activity,"* *RFS* 38(2), 507–546 (2025): loan spreads over 1999–2023 "significantly enhance the prediction of macroeconomic outcomes," driven by supply-side frictions.
- Gilchrist & Zakrajšek, *AER* (2012), already under B7.
- Gertler & Lown, *JME* 46(2) (2000), cited by report 2, not re-verified.
Why it's plausible. Credit and intermediary stress is closer to the
mechanism of crashes than the VIX level (the rejected gate).
Data requirements. This is the crux; both routes were checked.
- HY OAS: data wall. FRED truncated `BAMLH0A0HYM2` to 3 years in April 2026 ("will only include 3 years of observations"; data now starts 2023-09-29). ALFRED vintages are truncated too, and nothing is cached locally. Full history now means ICE directly.
- ANFCI: feasible, from 2011 only. It is revised back to 1971 every week (e.g. the 2008-10-03 value was 4.63 in the 2011 vintage and 3.11 today). ALFRED keeps weekly vintages from 2011-05-25, so a true point-in-time test is possible from mid-2011. Earlier history leaks hindsight, which is the same wall that blocked B7's EBP.
How it differs from what's already been tried. B7's mechanism with an
indicator that has a point-in-time route. It sizes continuously instead of
gating. It overlaps B5, so test it as an increment over B5, not over raw
SPY.
Evidence status: Peer-reviewed (mechanism). Rule correspondence:
Mechanism only. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged.

# C. Portfolio-construction and research methods

### C6. Treasury complexity-factor diagnostic

Filipović, Pelger & Ye, *"Shrinking the Term Structure,"* *Review of
Finance*, online 2026-08-21 (doi 10.1093/rof/rfag033), verified: "The
fourth factor … substantially reduces pricing errors and pays off during
recessions." As a method: when a Treasury sleeve appears to diversify SPY,
check whether the benefit is plain level/slope exposure or this
recession-paying fourth factor. Faithful factor replication needs the full
Treasury cross-section. Status: untriaged; method; relevant only once a
duration sleeve is being built.

### C7. Slow-signal, large-tick prior for any trend or timing idea

Kurth, Eisler, Rej & Bouchaud, arXiv 2607.01550 (2026), verified. After
2008, trend P&L "collapsed on small-tick contracts across all signal
horizons" and stayed intact on large-tick ones; fast signals were hit
hardest. As a screening rule: reject fast (days-to-weeks) trend or timing
signals on equity indices and currencies unless the evidence is
exceptional, and prefer slow signals. This is a structural explanation for
§4's fast-technical-ensemble failures. Status: untriaged; method; apply
in the brief for §6 Tier 1 #1.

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

Mechanism. Hold SPY and SSO in a fixed ratio (70/30 ≈ 1.3x, 50/50 ≈
1.5x daily exposure) with no timing. Rebalance only when SSO's weight
leaves a wide band (e.g. 40–60% for the 50/50 book), restoring with new
cash first and otherwise selling the highest-basis, long-term lots. The
"trim after gains" rule of Forsyth–van Staden–Li is the same policy read
from the other side: de-risk the leveraged leg once it has run. This allocation is not an alpha source, and every report ranks it #1 for a
taxable account precisely because it keeps SPY's deferral.
Source(s). Hayden Brown, *"Long-Term Returns Estimation of Leveraged
Indexes and ETFs,"* arXiv 2301.03186, published *Financial Markets and
Portfolio Management* 38(2) (2024), verified: 2x beats the index long-run
if annual log-return ≥ 0.0658 and daily log-return s.d. ≤ 0.0125; S&P
history sits right at that edge. Murray & Sammon, *"The Costs and Benefits
of Leveraged ETFs,"* SSRN 7133021 (Aug 2026), verified via abstract: long
broad-index LETFs generated >$100B investor gains, >$40B relative to the
underlying, "due to modest structural headwinds and rising markets."
Forsyth, van Staden & Li, arXiv 2506.19200 (2025), verified: LETFs are
"a valuable tool for investors employing dynamic strategies" that
"systematically de-risk the portfolio once gains are observed," while
"confirming their well-documented unsuitability for passive or static
approaches." The tension: the paper supports the *band/trim* rule,
not un-managed buy-and-hold. Ayres & Nalebuff, NBER WP 14094 (2008; JPM
2013 as "Diversification Across Time"), verified: 2:1 when young → 90%
higher expected retirement wealth than life-cycle funds, 19% over 100%
stocks. Tal Miller, arXiv 2103.10157 (2021), verified: tax-aware LETF
simulation where a 10% band "does not trigger a rebalance for years"
(Israeli tax regime, not US). Cooper, SSRN 1664823 (2010), verified.
Bianchi & Goldberg, arXiv 2604.27287 (2026), verified. The
counter-evidence: over 2022–23 the S&P was flat (+0.076%) while SSO lost
11.09% and UPRO 28.24%; two-thirds is variance drag, one-third a negative
covariance between realized-leverage deviations and index returns that a
"multiply the index by 2" simulation misses (−2.24 pts/yr SSO, −5.64
UPRO). Kelly context: Smirnov & Dapporto, SSRN 5341539 / 5288640
(2025), verified: Thorp's 1926–84 optimum 1.17x vs their 1996–2024
estimate 2.40x; longer rebalance intervals and fat tails lower it. The
house 1.5–1.7x prior is therefore a *hypothesis*, not a constant.
Why it's plausible. Captures most of the leverage premium, stays below
the drag-dominated zone, and realizes almost nothing until liquidation.
Sanity check above: +2.7 pts CAGR over SPY pre-tax at 1.5x on 2006–2026,
but −1.7 pts across 2006–2012 and MaxDD −73% vs −55%.
Data requirements. Free. Real SSO from 2006-06; synthetic before,
labelled, with financing and fees. `ohlcv` SSO/UPRO need a refresh.
How it differs from what's already been tried. Every closed
leveraged-ETF arc *timed* leverage (breadth rotation, SMA gate). This
holds it. The lab has never run a static leveraged benchmark, which is
why the closed arcs could only compare against "own buy-and-hold" of the
2x/3x ETF, never against a fractional mix.
Evidence status: Peer-reviewed (Brown FMPM; Ayres–Nalebuff JPM) /
Working paper. Rule correspondence: Direct for the leverage math and
band rule; no source tests *this* SPY/SSO mix after US tax.
Implementation class: Retail (Alpaca: SSO tradable, fractionable).
Validation stage: Literature only + sanity check.
Pass bar to pre-register (from the reports, adopted): after-tax
terminal wealth above after-tax SPY by ≥1 pt/yr with the lot-level engine
of C8; MaxDD acknowledged as ≥1.3× SPY's; Sharpe will be *below* SPY.
This candidate is an owner risk-appetite decision; the lab does not determine the verdict.

Status: RESOLVED 2026-09-30, GO for owner decision (`research/allocation/static-leverage/2026-09-30-static-fractional-leverage.md`): 70/30 SPY/SSO after-tax CAGR 12.00% vs SPY 10.40% (+1.6 pt, 24/15; +1.55 at 40.8/23.8) on real SSO 2006–2026, +0.6 pt on the synthetic 1993–2006 holdout; MaxDD −66% vs −55%; Sharpe 0.61 < 0.64; behind SPY in 24% of rolling 10y windows. An allocation, not an edge.

### A24. Core-satellite slow trend on the leverage sleeve only (off-state = SPY, not cash)

Mechanism. Permanent SPY core (e.g. 60%) never sold. A leverage
sleeve (40%) is in SSO when SPY's month-end close is ≥2% above its
10-month SMA and back in SPY (not T-bills) when ≥2% below; hold state
in between. On-state exposure ≈1.4x, off-state 1.0x. A false exit costs
only the leverage premium, not the equity premium; the buffer and monthly
cadence cut switches to ~1/yr (sanity check: 0.94). Optional C8 tax-lot
delay. No source tests this sleeve rule on SSO; it is an adaptation.
Source(s). Gayed & Bilello, *"Leverage for the Long Run,"* SSRN
2741701, 2016 CMT Charles H. Dow Award (practitioner, not
peer-reviewed). Table 8 (Oct 1928–Oct 2015, synthetic, 1% leverage
fee, ~5 trades/yr) verified: S&P 9.1% / −86.2%; LRS 1.25x 12.5% /
−59.0%; 2x 19.1% / −78.7%; 3x 26.8% / −92.2%; constant 2x 13.7% / −98.8%.
Table 9 bear markets verified: 2000–02 −18.4/−31.0/−45.8%, 2007–09
−13.4/−21.3/−31.1% (1.25x/2x/3x LRS); synthetic, not ETF history. CXO
Advisory (2016-04-01), verified: 1% leverage cost and zero switching
friction overstate results; sample start just before 1929 flatters SMA
rules. Zakamulin, SSRN 2743119, *Int. Review of Finance* 18(2) (2018),
verified: without look-ahead, MA timing is "at best … only marginally
better" than buy-and-hold and statistically indistinguishable. Faber,
*J. Wealth Management* (2007), 10-month SMA month-end rule, verified
venue. SetupAlpha (2026-05-31), verified: a 200-day filter with costs cut
TQQQ's drawdown −81.6% → −57.2% but ending wealth $3.96M → $1.12M; "sells
after the decline, buys back after the strongest part of the recovery."
Arthur Hill (StockCharts 2022-08-19), verified: SPY crossed its 200-day
ten times Jan–Apr 2022, >150 times since 2000.
Why it's plausible. Volatility clusters and is roughly double below
the long SMA; drag scales with L(L−1)σ²; a slow gate keeps leverage out
of the worst-vol states while the core stays invested. C7's slow-signal
prior favours the monthly form over the daily one.
Data requirements. Free; same as A23 plus the tax-lot engine.
How it differs from what's already been tried. The closed
`leveraged_trend_*` arc gated the *whole* book to cash on a daily SMA
with a vol overlay and lost to own buy-and-hold on 2019–2026. This times
only the *leverage increment* (1.4x → 1.0x), monthly, buffered, and its
bar is static A23 of the same instruments, not SPY. The 2026-09-28
result (a 200-day switch added nothing over the static 80/20 cross-asset
book) is the direct warning: on the sanity check the monthly sleeve gave
up 0.5 pt CAGR to static 50/50 for a 15-pt shallower drawdown. That is
"held less leverage," not timing skill, until a same-average-exposure
static comparator says otherwise.
Evidence status: Practitioner (rule) / Peer-reviewed counter-evidence
(Zakamulin). Rule correspondence: Close adaptation. Implementation
class: Retail. Validation stage: Literature only + sanity check.
Pre-registered comparators if briefed: A23 at the same *average*
exposure; static 60/40 SPY/SSO; SPY de-risked to the same average equity
share with BIL; after-tax SPY. Freeze the 10-month/±2% parameters before
touching data; test 2007–2012 as the holdout; report switches/yr and the
share of gains realized short-term.

Status: RESOLVED 2026-09-30, NO-GO as a return improvement (same report): after tax 11.73% vs static 1.3x 12.00% on real SSO 2006–2026 (10.80% vs 11.33% top bracket), $87k ST gains realized vs <$1k, 2020 recovery 195 vs 110 days; drawdown −58% vs −66% is the only gain. Any sleeve-timing re-proposal must beat the static 1.3x after-tax numbers.

### B13. Drawdown-controlled de-leveraging (Grossman–Zhou / CPPI-style) of the leverage sleeve

Mechanism. Scale the SSO sleeve to a cushion above a floor set at
(1−α) of the book's high-water mark (α ≈ 20%), so leverage falls
mechanically as drawdown deepens and returns as new highs are made. It
conditions on the *portfolio's own* path, not a market indicator.
Source(s). Grossman & Zhou, *"Optimal Investment Strategies for
Controlling Drawdowns,"* *Mathematical Finance* 3(3), 241–276 (1993),
verified: optimal risky allocation proportional to surplus over the
floor. Chekhlov, Uryasev & Zabarankin, *IJTAF* 8(1) (2005), exists.
Why it's plausible. It is the only overlay here with a survival
guarantee rather than a forecast, and Forsyth et al. (A23) find the
winning LETF strategies are exactly the ones that de-risk after gains.
Data requirements. Free; portfolio equity only.
How it differs from what's already been tried. Nothing closed
conditions on own-drawdown; the live trader's 15% drawdown *halt* is a
stop, not a sizing rule. Known failure: "cash lock" after a fast crash
(2020): the cushion is gone at the bottom, so the sleeve misses the
V-recovery, and every de-lever step is a short-term realization.
Evidence status: Peer-reviewed (mechanism). Rule correspondence:
Mechanism only. Implementation class: Retail. Validation stage:
Literature only.

Status: untriaged; low; cheap frozen-rule test only, after A23.

### C8. Realistic LETF simulation and after-tax accounting standard (method)

Adopted from report 1's "simulation contract" and report 2's C2; applies
to any brief from this batch.
- No same-close look-ahead. A decision "just before the close" cannot
  use that day's completed close for the SMA/vol/VIX signal *and* execute
  at it. Signals from t−1 with MOC at t, or a documented ~15:50 ET
  snapshot with matching prices. (The live trader's 12:45 PT run already
  uses an intraday last bar; say so in any report.)
- Real ETF vs synthetic. SSO from 2006-06, UPRO from 2009-06; before
  that a labelled synthetic series with financing at T-bill + 0.5–1.0%,
  the expense ratio, and daily reset. Report the Bianchi–Goldberg
  covariance gap between synthetic and real ETF over the overlap.
- Benchmark ladder before any timing test: after-tax SPY; static
  1.25x / 1.5x (A23); static SSO; SPY de-risked with BIL to the same
  average equity share. A timing rule's bar is the static book with the
  same average exposure.
- Tax-lot engine: per lot acquisition date, basis, ST/LT (more than
  one year = LT), distributions (SSO pays capital gains at least annually,
  verified 497K), wash-sale as a *sensitivity* (SPY/SSO/UPRO
  "substantially identical" is unsettled), tax paid on schedule, terminal
  liquidation at LT rates; report terminal after-tax wealth *and*
  after-tax Sharpe. Rates as parameters (report 2 used 37%+3.8% ST /
  20%+3.8% LT).
- Decomposition per rule: net = gross timing benefit − fund/financing
  differential − trading cost − incremental tax drag − off-state
  opportunity cost.
- Stress panel, not one statistic: 2000–02 (synthetic), 2008 (real
  SSO), 2011, 2015–16, 2020, 2022: drawdown, switches, realized ST gains,
  time to recover, static-comparator outcome in each.
- Freeze parameters from the literature before opening data; test
  the neighbourhood (150/200/250-day, ±1/2/3% buffer) for plateau vs
  spike, never to pick the best.
Sources: Sialm & Zhang, NBER WP 21060 (2015), verified; IRS Pub 550
(verified: one year or less = short-term); Avellaneda & Zhang, *SIAM J.
Fin. Math* 1(1) (2010), verified, for the path-dependence identity; FINRA
Regulatory Notice 09-31 (2009), verified.

Status: untriaged; method; required for any brief from A23/A24/B13.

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

Mechanism. Standardize weekly "Bitcoin" attention against its prior
four-week average. Hold BTC when the deviation is above a frozen
threshold and cash (T-bills) otherwise; decide weekly. The paper tests
the predictor. It does not test this long/flat rule against static BTC after
costs.
Source(s). Yukun Liu & Aleh Tsyvinski, "Risks and Returns of
Cryptocurrency," *RFS* 34(6), 2021 (NBER w24877), verified. Corrected:
the effect is one week ahead (+1.84% per SD of searches), not 1–2 weeks.
Same paper as A16: its time-series momentum coefficient (+3.16% per SD of
the current week's return) is *larger* than the attention one. Decay
context, unchecked: Bianchi, Guidolin & Pedio (*EJF* 2022), and a 2026
SSRN paper on predictability shifting to macro drivers after 2019.
Why it's plausible. Retail-heavy marginal buyer with no cash flows.
Weaker after 2024, when ETF and advisor flows dilute retail attention.
Data requirements. Google Trends is free but not point-in-time:
values re-normalize per download window. This repo already hit that wall
on the equity `retail_attention` arc (#8, blocked on Trends data).
Wikipedia "Bitcoin" pageviews from 2015-07-01 are a stable, non-revised
substitute (verified), but an unvalidated proxy for the paper's measure.
How it differs from what's already been tried. It is not a price signal, but it co-moves with recent returns. It must show incremental
value over A16 (1–4 week BTC momentum) on the same days, or it is a
momentum variant and gets dropped.
Evidence status: Peer-reviewed (predictor). Rule correspondence:
Close adaptation. Implementation class: Retail. Validation stage:
Literature only. Kill risk: 10–25 switches a year at about 0.6% per round
trip, with nearly all gains short-term.

Status: untriaged.

### A26. Crypto value tilt: active addresses to market cap (long-only, large coins) *(crypto)*

Mechanism. Each month, rank the 10–20 most liquid coins by active
addresses ÷ market cap and hold the top third. Compare with the same
universe held statically and with BTC alone. The source is a long-short
factor on more than 4,000 assets. A long-only, large-coin, monthly
version is untested.
Source(s). Cong, Karolyi, Tang & Zhao, "Crypto Value, Factor Pricing,
and Market Segmentation," *Management Science* (2026), verified (abstract
via search). Additional source: Liebi (St. Gallen), with a value premium
on the same ratio, about 2.1 pp/week across 652 assets. Context, unchecked:
Borri, Liu, Tsyvinski & Wu, *ARFE* 2026, on liquidity, costs and
survivorship.
Why it's plausible. On-chain usage is the nearest thing to a
fundamental. The authors frame the premium as compensation for activity
risk.
Data requirements. Coin Metrics community active addresses are
revisable, and community history was cut back in late 2025 (report
claim, unchecked). Snapshot now, and treat backfill as non-point-in-time.
C11 fixes this for BTC only, not cross-chain. Coin lists need
point-in-time liquidity membership (survivorship). Alpaca's tradable coin
list is narrow, which shrinks the universe further.
How it differs from what's already been tried. A cross-sectional
fundamental sort inside crypto. The nearest arcs are the 2026-06 per-coin
technical WFO (wider universes surfaced more borderline coins, never a
strong one) and A22. The equity factor-screen NO-GO (2026-10-21) is the
prior that long-only versions of long-short factors lose most of the
premium.
Evidence status: Peer-reviewed. Rule correspondence: Close
adaptation (long-short broad universe → long-only top coins).
Implementation class: Retail. Validation stage: Literature only.

Status: untriaged; low; data revision plus survivorship plus the
long-only haircut.

### A27. Lagged spot-ETF flow persistence *(crypto)*

Mechanism. At day t, hold full BTC weight if the trailing 5-day
aggregate US spot-BTC ETF net flow through t−1 is positive, otherwise a
reduced weight, with a dead band.
Source(s). Mazur & Polyzos, *JAI* 27(4), 2025, verified. It documents
a contemporaneous flow–price link on levels, not next-day
predictability. The next-day claim rests on an SSRN paper by Boon Chuan
Lim that was not found, with conflicting effect sizes in two
summaries.
Why it's plausible. Creations force authorized participants to buy
spot BTC. If advisor and model-portfolio flows are autocorrelated,
yesterday's flow forecasts today's demand.
Data requirements. Farside free daily flows run from 2024-01-11, which
is under 3 years, too short for a multi-fold walk-forward test.
Late-reporting issuers make day t−1 totals incomplete at decision time,
so the only honest point-in-time series is one we archive ourselves from
now on.
How it differs from what's already been tried. A flow mechanism, but
flows chase returns, so it must beat A16 on the same days.
Evidence status: Peer-reviewed (contemporaneous); next-day claim
unverified. Rule correspondence: Close adaptation.
Implementation class: Retail. Validation stage: Literature only.

Status: parked; infeasible for walk-forward until about 4+ years of
self-archived point-in-time flows exist. Starting an archive is cheap if
the owner wants the option.

# B. Risk and exposure overlays

### B14. Crypto-carry (futures basis) crash-risk trim *(crypto)*

Mechanism. Compute the annualized BTC futures basis daily (CME front
month vs spot; perpetual funding as a cross-check). When it is in the top
decile of its trailing distribution, trim BTC weight (for example to
60–70% of target) and restore it when the basis normalizes. The source
supports "high carry → crash risk". It does not support "high carry →
negative expected return", so the rule trims exposure rather than exiting.
Source(s). Schmeling, Schrimpf & Todorov, "Crypto Carry," BIS WP 1087
(2023) / CEPR DP20719, verified: "a high crypto carry predicts future
price crashes" (BIS findings), carry up to 60% p.a., driven by
trend-chasing small investors and scarce arbitrage capital. The *MS* 2026
publication is not confirmed. Data precedent: Borri et al. (arXiv
2510.14435) built carry from free Binance funding, 2020-08 to 2025-05.
Why it's plausible. A high basis means crowded leveraged longs, so a
drop triggers margin calls and liquidations. The mechanism is structural: leverage
plus constrained arbitrage, rather than a price pattern.
Data requirements. Free: and the best data in this batch.
- Yahoo `BTC=F` CME continuous runs from 2017-12-18 (verified). CME
  settlements aren't revised, but the continuous series needs roll
  handling, and CME settlement timing differs from 00:00 UTC spot.
- Binance perpetual funding dumps run from 2020-01 (verified).
  Binance.com doesn't serve US persons for trading; check the terms for
  research downloads.
- Liquidation history, the ideal companion, is paid-vendor only.

How it differs from what's already been tried. #4 tried to *harvest*
carry (delta-neutral) and was infeasible. This only *reads* carry as a
risk signal for a spot holding. It is distinct from the equity VIX
gating arcs because it is crypto-native leverage. It is also a different
input from B10 (sentiment index) and B1 (depeg events). Benchmarks to
pre-register: static BTC, and a random trim with the same time-in-trim.
Evidence status: Peer-reviewed (crash predictability). Rule
correspondence: Close adaptation (the trim rule is untested).
Implementation class: Retail (signal from futures, trade spot or
ETF). Validation stage: Literature only. Bull-run give-up is
material, because high carry persists through manias.

Status: untriaged.

### B15. Stablecoin net-issuance regime / contraction de-risk flag *(crypto)*

Mechanism. Take the trailing 7–28-day net change in aggregate
USDT+USDC supply. As an overlay (the report's B2, the better-supported
framing): cut BTC weight when supply contracts past a threshold, and
never add exposure. The report's A4 entry version (full weight on
expansion) is weaker, because the evidence disputes the direction of
causality.
Source(s).
- Griffin & Shams, *JF* 75(4), 2020 (hourly 2017–18; not re-checked).
- Ante, Fiedler & Strehle, *FRL* 41, 2021 (issuance events; unchecked).
- Saggu, *FRL* 49, 2022 (minutes after mints; unchecked).
- Counter: Kristoufek, *FRL* 43, 2021, verified: no support for
  stablecoins boosting prices; issuance reacts to prices.

All of the published evidence is intraday or event-based. A daily regime
rule is mechanism only.
Why it's plausible. Stablecoins are the cash leg of offshore crypto
trading, so net issuance proxies new dollar capital. If Kristoufek is
right, the signal is lagged momentum. That is the null: it must beat A16.
Data requirements. Mint and burn events are on-chain, immutable and
point-in-time (rebuild from chain data; aggregator series may be revised).
Usable from about 2019.
How it differs from what's already been tried. B1 uses depeg
*events*, B11 uses stablecoin *volume* as a volatility forecaster, and
this uses *supply growth* as a flow proxy. Same family, different input.
Consider testing B1, B11 and B14 together as one overlay family, with one
pre-registered winner, rather than three separate studies.
Evidence status: Peer-reviewed (intraday); direction disputed.
Rule correspondence: Mechanism only. Implementation class:
Retail. Validation stage: Literature only.

Status: untriaged; low.

# C. Portfolio construction and methods

### C9. Spot-coin tax-loss harvesting without wash-sale disallowance *(crypto, tax mechanics)*

Mechanism. Hold any BTC sleeve as directly owned coins rather than
ETF shares. When a lot is more than 15–20% below cost, sell it and rebuy
immediately. This realizes the loss without leaving the position. It is
a tax mechanism (deferral plus rate arbitrage) rather than a return anomaly.
Source(s). IRS Notice 2014-21 (property treatment) and §1091 ("stock
or securities"). Secondary sources checked this session agree that direct
crypto is outside wash-sale rules, ETFs are inside them, and extension
drafts are not enacted. Cong, Landsman, Maydew & Rabetti, *JAE* 76(2–3),
2023 (harvesting behaviour; not re-checked). Dambra et al., *MS* 2026,
verified (the ETF-swap loophole, a gray area for IBIT↔FBTC).
Why it's plausible. At BTC's roughly 50–60% annualized volatility,
harvestable drawdowns are frequent. Report example: a $10k lot at −35%
harvests about $3.5k of losses for about $39 in round-trip cost.
Data requirements. Tax lots only; no signal, so nothing can overfit.
Risks:
- The law can change prospectively. Wash-sale extension is repeatedly
  drafted.
- The economic-substance doctrine is untested for same-day rebuys.
- Custody risk on spot coins, and 0.25% per side vs a commission-free
  ETF.
- Needs a tax adviser's sign-off before any real use. This is an
  after-tax construction note, not something the lab validates.

How it differs from what's already been tried. It is the first
after-tax construction item in crypto. Its nearest analogue is the C8
after-tax accounting standard.
Evidence status: Primary legal sources plus peer-reviewed behaviour.
Rule correspondence: Mechanism only. Implementation class:
Retail. Validation stage: Literature only.

Status: untriaged; applies only if a BTC sleeve is opened; the
choice between spot coins and ETF follows from it.

### C10. Wide-band rebalanced BTC sleeve against SPY (diversification return) *(crypto)*

Mechanism. Hold a 5–10% BTC target and rebalance only when the
weight drifts outside a wide band (for example ±50% of target). Compare
with the same initial weight never rebalanced, and with SPY alone.
Source(s). Willenbrock, *FAJ* 67(4), 2011 (diversification return;
known real, not re-checked). Borri et al. *ARFE* 2026 (small allocations
capture most of the diversification gain; unchecked).
Why it's plausible. Rebalancing return scales with the variance of
the return gap. BTC's volatility is extreme, and its correlation with SPY
is about 0.33–0.39 outside crises (report's computed table; not
re-checked). It rises to 0.56–0.60 in the 2020 and 2022 drawdowns.
Data requirements. Free daily data from 2014 (Yahoo `BTC-USD`,
verified).
How it differs from what's already been tried. The same band-rebalance
mechanics as A23 (SPY/SSO, owner-adopted), applied to a different
volatile asset. B9 (shared risk budget) is the sizing counterpart. It
answers the brief's sleeve bar directly.
Evidence status: Peer-reviewed (mechanism). Rule
correspondence: Mechanism only. Implementation class: Retail.
Validation stage: Literature only. Trims realize gains, so pair with
C9 and long-term lots.

Status: untriaged.

### C11. Point-in-time on-chain series from a local full node (method) *(crypto)*

Llanos, "Open Bitcoin Metrics: Verifiable Full-Node-Derived Bitcoin Time
Series for Economic Research," arXiv 2607.03124 (July 2026), verified. It
provides daily hashrate, fees, issuance, Bitcoin Days Destroyed,
dormancy, liveliness and UTXO-age series, with code on GitHub and data on
Zenodo. It removes the revision problem for BTC metrics defined from raw
chain data. Entity-labelled metrics (exchange flows) still depend on
vendor labels. It needs about 1 TB and an initial sync on the home-lab
server; the Zenodo archive may make the node unnecessary for a first
pass. Status: untriaged; method; prerequisite for any BTC on-chain
candidate.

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
