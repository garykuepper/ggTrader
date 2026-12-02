# Candidate backlog inventory, 2026-12-02

**Status:** Task 1 inventory is complete; audit batches 1–7 cover all 67 numbered candidates. Evidence review, the final report and roster regeneration remain pending. **Scope and limits:**
[README](README.md). **Plan:**
[Candidate backlog audit plan](../../../docs/superpowers/plans/2026-12-02-candidate-backlog-audit.md).

This is the list the audit works through. It was read from
[research/WEB_RESEARCH_CANDIDATES.md](../../WEB_RESEARCH_CANDIDATES.md) on 2026-12-02, before any
audit record existed, and holds one row per numbered entry as found. A later batch changes the
`Audit record` column only; the `Card status` column stays as it is, because the audit changes no
status.

## How this list was produced

Each `###` entry heading in the backlog was read together with its card, using the same helpers the
generator uses (`idea_file_name`, `classify` and `clean_title` in
`scripts/candidate_contents.py`), and each `Full entry` link was resolved and checked against the
file it names. Nothing was typed from memory or from the earlier reports. The result was compared
with the generator's own summary line and with the check in
`tests/test_candidate_contents.py::test_candidate_file_links_vacuous_for_current_backlog`, which
returns no problems for this backlog.

No script is committed for this one read. Task 2 adds the parser that reconciles this inventory with
the detail pages and the generated table on every later run.

## Observed count and starting state

**67 numbered candidates.** The generator's summary line reads
`67 candidates: 16 resolved, 47 untriaged, 2 infeasible, 1 built, 1 parked.`

| Card label, as written on the card | Count |
|---|---|
| `resolved` | 15 |
| `resolved, infeasible` | 1 |
| `untriaged` | 47 |
| `infeasible, checked` | 2 |
| `built, blocked on live data` | 1 |
| `parked` | 1 |
| **Total** | **67** |

The generator's summary counts `resolved, infeasible` inside its 16 resolved, so both readings
describe the same 67 cards.

| Batch | Entries | Groups |
|---|---|---|
| 2026-07-16 | 14 | unnumbered (1 to 14) |
| 2026-07-19 | 15 | A 9, B 4, C 2 |
| 2026-09-23 | 17 | A 8, B 6, C 3 |
| 2026-09-28 | 9 | A 5, B 2, C 2 |
| 2026-09-30 | 4 | A 2, B 1, C 1 |
| 2026-10-25 | 8 | A 3, B 2, C 3 |
| **Total** | **67** | A 27, B 15, C 11, unnumbered 14 |

## Checks made before auditing

| Check | Result |
|---|---|
| Numbered entry headings | 67 |
| Unique candidate IDs | 67, no duplicate or repeated ID |
| Cards matching the status grammar | 67; a broken or near-miss card makes the generator raise, and it did not |
| `Full entry` links | 67, one per card |
| Links that resolve to an existing file | 67 of 67 |
| Links naming the file `idea_file_name` derives from the heading | 67 of 67 |
| Detail pages under `research/candidates/` | 67, each linked exactly once, no orphan file |
| Existing `## Candidate audit` sections | 0 |

Broken links: none. Duplicate IDs: none. There was nothing to resolve before auditing.

## Out of scope, recorded rather than dropped

Five parked sections hold 26 unnumbered hypotheses; three triage-summary bullets are not hypotheses. They have no ID, no card and no
detail page, the backlog deliberately keeps them out of its contents list, and each is marked not a
research priority. They are not counted among the 67 and receive no audit record. The
[README](README.md) states the same limit.

## The 67 candidates

`Audit record` links the dated sections for all 67 candidates; reconciliation and evidence review remain pending. Detail and audit links are relative to this file.

| ID | Candidate | Batch | Group | Card status | Detail page | Audit record |
|---|---|---|---|---|---|---|
| 1 | Insider cluster-buying signal | 2026-07-16 | n/a | resolved 2026-07-19 | [insider-cluster-buying-signal-sec-form-4.md](../../candidates/insider-cluster-buying-signal-sec-form-4.md) | [2026-12-02](../../candidates/insider-cluster-buying-signal-sec-form-4.md#candidate-audit-2026-12-02) |
| 2 | Analyst estimate-revision momentum | 2026-07-16 | n/a | untriaged | [analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md](../../candidates/analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md) | [2026-12-02](../../candidates/analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md#candidate-audit-2026-12-02) |
| 3 | Hard-to-borrow / short-interest signal | 2026-07-16 | n/a | resolved 2026-07-17 | [hard-to-borrow-short-interest-signal.md](../../candidates/hard-to-borrow-short-interest-signal.md) | [2026-12-02](../../candidates/hard-to-borrow-short-interest-signal.md#candidate-audit-2026-12-02) |
| 4 | Crypto perpetual-futures funding-rate carry | 2026-07-16 | n/a | infeasible, checked 2026-07-20 | [crypto-perpetual-futures-funding-rate-carry-delta-neutral.md](../../candidates/crypto-perpetual-futures-funding-rate-carry-delta-neutral.md) | [2026-12-02](../../candidates/crypto-perpetual-futures-funding-rate-carry-delta-neutral.md#candidate-audit-2026-12-02) |
| 5 | Informed liquidity-supplying short sellers | 2026-07-16 | n/a | resolved 2026-07-19 | [informed-liquidity-supplying-short-sellers-stealthy-shorts.md](../../candidates/informed-liquidity-supplying-short-sellers-stealthy-shorts.md) | [2026-12-02](../../candidates/informed-liquidity-supplying-short-sellers-stealthy-shorts.md#candidate-audit-2026-12-02) |
| 6 | Form 144 vs. Form 4 "reporting inversion" (low priority) | 2026-07-16 | n/a | untriaged | [form-144-vs-form-4-reporting-inversion-insider-non-execution.md](../../candidates/form-144-vs-form-4-reporting-inversion-insider-non-execution.md) | [2026-12-02](../../candidates/form-144-vs-form-4-reporting-inversion-insider-non-execution.md#candidate-audit-2026-12-02) |
| 7 | Anomaly-Driven Demand | 2026-07-16 | n/a | infeasible, checked 2026-07-18 | [anomaly-driven-demand-add.md](../../candidates/anomaly-driven-demand-add.md) | [2026-12-02](../../candidates/anomaly-driven-demand-add.md#candidate-audit-2026-12-02) |
| 8 | Retail-attention-conditioned factor anomalies | 2026-07-16 | n/a | built, blocked on live data | [retail-attention-conditioned-factor-anomalies.md](../../candidates/retail-attention-conditioned-factor-anomalies.md) | [2026-12-02](../../candidates/retail-attention-conditioned-factor-anomalies.md#candidate-audit-2026-12-02) |
| 9 | Congressional trade disclosures | 2026-07-16 | n/a | resolved 2026-07-19 | [congressional-stock-act-trade-disclosures.md](../../candidates/congressional-stock-act-trade-disclosures.md) | [2026-12-02](../../candidates/congressional-stock-act-trade-disclosures.md#candidate-audit-2026-12-02) |
| 10 | DeFi/tokenized-equity 24/7 arbitrage (unverified, most speculative, no source located) | 2026-07-16 | n/a | untriaged | [defi-tokenized-equity-24-7-arbitrage.md](../../candidates/defi-tokenized-equity-24-7-arbitrage.md) | [2026-12-02](../../candidates/defi-tokenized-equity-24-7-arbitrage.md#candidate-audit-2026-12-02) |
| 11 | MAX effect / lottery-demand anomaly | 2026-07-16 | n/a | resolved 2026-07-17 | [max-effect-lottery-demand-anomaly-avoid-or-fade-high-max-stocks.md](../../candidates/max-effect-lottery-demand-anomaly-avoid-or-fade-high-max-stocks.md) | [2026-12-02](../../candidates/max-effect-lottery-demand-anomaly-avoid-or-fade-high-max-stocks.md#candidate-audit-2026-12-02) |
| 12 | Post-earnings-announcement drift, lower-coverage names only | 2026-07-16 | n/a | resolved 2026-07-17 | [post-earnings-announcement-drift-pead-lower-coverage-names-only.md](../../candidates/post-earnings-announcement-drift-pead-lower-coverage-names-only.md) | [2026-12-02](../../candidates/post-earnings-announcement-drift-pead-lower-coverage-names-only.md#candidate-audit-2026-12-02) |
| 13 | S&P 500 index-reconstitution deletion overshoot | 2026-07-16 | n/a | resolved 2026-07-17 | [s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md](../../candidates/s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md) | [2026-12-02](../../candidates/s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md#candidate-audit-2026-12-02) |
| 14 | Option-implied volatility skew as a return predictor | 2026-07-16 | n/a | resolved, infeasible 2026-07-19 | [option-implied-volatility-skew-as-a-return-predictor.md](../../candidates/option-implied-volatility-skew-as-a-return-predictor.md) | [2026-12-02](../../candidates/option-implied-volatility-skew-as-a-return-predictor.md#candidate-audit-2026-12-02) |
| A1 | Dynamic FX hedge overlay | 2026-07-19 | A | resolved 2026-07-20 | [dynamic-fx-hedge-overlay-carry-value-trend.md](../../candidates/dynamic-fx-hedge-overlay-carry-value-trend.md) | [2026-12-02](../../candidates/dynamic-fx-hedge-overlay-carry-value-trend.md#candidate-audit-2026-12-02) |
| A2 | Commodity carry | 2026-07-19 | A | untriaged | [commodity-carry-standalone.md](../../candidates/commodity-carry-standalone.md) | [2026-12-02](../../candidates/commodity-carry-standalone.md#candidate-audit-2026-12-02) |
| A3 | Commodity medium-term trend | 2026-07-19 | A | resolved 2026-07-20 | [commodity-medium-term-trend.md](../../candidates/commodity-medium-term-trend.md) | [2026-12-02](../../candidates/commodity-medium-term-trend.md#candidate-audit-2026-12-02) |
| A4 | Short-term futures-basis reversal | 2026-07-19 | A | untriaged | [short-term-futures-basis-reversal.md](../../candidates/short-term-futures-basis-reversal.md) | [2026-12-02](../../candidates/short-term-futures-basis-reversal.md#candidate-audit-2026-12-02) |
| A5 | Treasury term-structure factors | 2026-07-19 | A | resolved 2026-07-20 | [treasury-term-structure-factors.md](../../candidates/treasury-term-structure-factors.md) | [2026-12-02](../../candidates/treasury-term-structure-factors.md#candidate-audit-2026-12-02) |
| A6 | ETF-implied FX expectations | 2026-07-19 | A | untriaged | [etf-implied-fx-expectations-hedge-unhedged-flow-signal.md](../../candidates/etf-implied-fx-expectations-hedge-unhedged-flow-signal.md) | [2026-12-02](../../candidates/etf-implied-fx-expectations-hedge-unhedged-flow-signal.md#candidate-audit-2026-12-02) |
| A7 | Pre-FOMC long-Treasury drift | 2026-07-19 | A | resolved 2026-07-20 | [pre-fomc-long-treasury-drift.md](../../candidates/pre-fomc-long-treasury-drift.md) | [2026-12-02](../../candidates/pre-fomc-long-treasury-drift.md#candidate-audit-2026-12-02) |
| A8 | Headline/LLM sentiment on small/mid-cap equities | 2026-07-19 | A | resolved 2026-07-24 | [headline-llm-sentiment-on-small-mid-cap-equities.md](../../candidates/headline-llm-sentiment-on-small-mid-cap-equities.md) | [2026-12-02](../../candidates/headline-llm-sentiment-on-small-mid-cap-equities.md#candidate-audit-2026-12-02) |
| A9 | Direct CIP/cross-currency basis trading | 2026-07-19 | A | untriaged | [direct-cip-cross-currency-basis-trading.md](../../candidates/direct-cip-cross-currency-basis-trading.md) | [2026-12-02](../../candidates/direct-cip-cross-currency-basis-trading.md#candidate-audit-2026-12-02) |
| B1 | Stablecoin stress signal | 2026-07-19 | B | untriaged | [stablecoin-stress-signal.md](../../candidates/stablecoin-stress-signal.md) | [2026-12-02](../../candidates/stablecoin-stress-signal.md#candidate-audit-2026-12-02) |
| B2 | FOMC country-ETF price discovery | 2026-07-19 | B | untriaged | [fomc-country-etf-price-discovery.md](../../candidates/fomc-country-etf-price-discovery.md) | [2026-12-02](../../candidates/fomc-country-etf-price-discovery.md#candidate-audit-2026-12-02) |
| B3 | Bond ETF stale-NAV/fair-value dislocations | 2026-07-19 | B | untriaged | [bond-etf-stale-nav-fair-value-dislocations.md](../../candidates/bond-etf-stale-nav-fair-value-dislocations.md) | [2026-12-02](../../candidates/bond-etf-stale-nav-fair-value-dislocations.md#candidate-audit-2026-12-02) |
| B4 | Crypto volatility-premium regime indicator | 2026-07-19 | B | untriaged | [crypto-volatility-premium-regime-indicator.md](../../candidates/crypto-volatility-premium-regime-indicator.md) | [2026-12-02](../../candidates/crypto-volatility-premium-regime-indicator.md#candidate-audit-2026-12-02) |
| C1 | Investment Base Pairs | 2026-07-19 | C | untriaged | [investment-base-pairs.md](../../candidates/investment-base-pairs.md) | [2026-12-02](../../candidates/investment-base-pairs.md#candidate-audit-2026-12-02) |
| C2 | QuantEvolve-style automated strategy discovery | 2026-07-19 | C | untriaged | [quantevolve-style-automated-strategy-discovery.md](../../candidates/quantevolve-style-automated-strategy-discovery.md) | [2026-12-02](../../candidates/quantevolve-style-automated-strategy-discovery.md#candidate-audit-2026-12-02) |
| A10 | Month-end Treasury duration sleeve | 2026-09-23 | A | resolved 2026-09-24 | [month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md](../../candidates/month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md) | [2026-12-02](../../candidates/month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md#candidate-audit-2026-12-02) |
| A11 | Pre-Treasury-Refunding-Announcement long TLT | 2026-09-23 | A | untriaged | [pre-treasury-refunding-announcement-long-tlt.md](../../candidates/pre-treasury-refunding-announcement-long-tlt.md) | [2026-12-02](../../candidates/pre-treasury-refunding-announcement-long-tlt.md#candidate-audit-2026-12-02) |
| A12 | Month-end equity-vs-bond rebalancing-flow tilt | 2026-09-23 | A | untriaged | [month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md](../../candidates/month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md) | [2026-12-02](../../candidates/month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md#candidate-audit-2026-12-02) |
| A13 | Factor momentum across smart-beta ETFs | 2026-09-23 | A | untriaged | [factor-momentum-across-smart-beta-etfs.md](../../candidates/factor-momentum-across-smart-beta-etfs.md) | [2026-12-02](../../candidates/factor-momentum-across-smart-beta-etfs.md#candidate-audit-2026-12-02) |
| A14 | Turn-of-month equity/T-bill rotation (recommend not queuing) | 2026-09-23 | A | untriaged | [turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md](../../candidates/turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md) | [2026-12-02](../../candidates/turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md#candidate-audit-2026-12-02) |
| A15 | Bitcoin upside-vs-downside semivolatility timing | 2026-09-23 | A | untriaged | [bitcoin-upside-vs-downside-semivolatility-timing-crypto.md](../../candidates/bitcoin-upside-vs-downside-semivolatility-timing-crypto.md) | [2026-12-02](../../candidates/bitcoin-upside-vs-downside-semivolatility-timing-crypto.md#candidate-audit-2026-12-02) |
| A16 | Bitcoin time-series momentum | 2026-09-23 | A | untriaged | [bitcoin-time-series-momentum-crypto.md](../../candidates/bitcoin-time-series-momentum-crypto.md) | [2026-12-02](../../candidates/bitcoin-time-series-momentum-crypto.md#candidate-audit-2026-12-02) |
| A17 | ENSO-conditioned soft-commodity allocation (low) | 2026-09-23 | A | untriaged | [enso-conditioned-soft-commodity-allocation.md](../../candidates/enso-conditioned-soft-commodity-allocation.md) | [2026-12-02](../../candidates/enso-conditioned-soft-commodity-allocation.md#candidate-audit-2026-12-02) |
| B5 | Volatility-managed SPY holding (shortlist) | 2026-09-23 | B | untriaged | [volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md](../../candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md) | [2026-12-02](../../candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md#candidate-audit-2026-12-02) |
| B6 | VIX/VIX3M term-structure sizing of the index holding (low) | 2026-09-23 | B | untriaged | [vix-vix3m-term-structure-sizing-of-the-index-holding.md](../../candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md) | [2026-12-02](../../candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md#candidate-audit-2026-12-02) |
| B7 | Excess Bond Premium intermediary-risk overlay (blocked on point-in-time data) | 2026-09-23 | B | untriaged | [excess-bond-premium-ebp-intermediary-risk-overlay.md](../../candidates/excess-bond-premium-ebp-intermediary-risk-overlay.md) | [2026-12-02](../../candidates/excess-bond-premium-ebp-intermediary-risk-overlay.md#candidate-audit-2026-12-02) |
| B8 | Stock–bond correlation-regime duration overlay | 2026-09-23 | B | untriaged | [stock-bond-correlation-regime-duration-overlay.md](../../candidates/stock-bond-correlation-regime-duration-overlay.md) | [2026-12-02](../../candidates/stock-bond-correlation-regime-duration-overlay.md#candidate-audit-2026-12-02) |
| B9 | Bitcoin/equity shared-risk budget | 2026-09-23 | B | untriaged | [bitcoin-equity-shared-risk-budget-crypto.md](../../candidates/bitcoin-equity-shared-risk-budget-crypto.md) | [2026-12-02](../../candidates/bitcoin-equity-shared-risk-budget-crypto.md#candidate-audit-2026-12-02) |
| B10 | Extreme-greed Bitcoin de-risking (low) | 2026-09-23 | B | untriaged | [extreme-greed-bitcoin-de-risking-crypto.md](../../candidates/extreme-greed-bitcoin-de-risking-crypto.md) | [2026-12-02](../../candidates/extreme-greed-bitcoin-de-risking-crypto.md#candidate-audit-2026-12-02) |
| C3 | Hierarchical Risk Parity allocation across sleeves (method) | 2026-09-23 | C | untriaged | [hierarchical-risk-parity-hrp-allocation-across-sleeves.md](../../candidates/hierarchical-risk-parity-hrp-allocation-across-sleeves.md) | [2026-12-02](../../candidates/hierarchical-risk-parity-hrp-allocation-across-sleeves.md#candidate-audit-2026-12-02) |
| C4 | Post-publication, exposure-adjusted harness for calendar sleeves | 2026-09-23 | C | untriaged | [post-publication-exposure-adjusted-harness-for-calendar-sleeves.md](../../candidates/post-publication-exposure-adjusted-harness-for-calendar-sleeves.md) | [2026-12-02](../../candidates/post-publication-exposure-adjusted-harness-for-calendar-sleeves.md#candidate-audit-2026-12-02) |
| C5 | Simple-first correlation-forecast benchmark (method) | 2026-09-23 | C | untriaged | [simple-first-correlation-forecast-benchmark.md](../../candidates/simple-first-correlation-forecast-benchmark.md) | [2026-12-02](../../candidates/simple-first-correlation-forecast-benchmark.md#candidate-audit-2026-12-02) |
| A18 | Commodity hedging-pressure rotation (shortlist) | 2026-09-28 | A | untriaged | [commodity-hedging-pressure-rotation-cftc-commitments-of-traders.md](../../candidates/commodity-hedging-pressure-rotation-cftc-commitments-of-traders.md) | [2026-12-02](../../candidates/commodity-hedging-pressure-rotation-cftc-commitments-of-traders.md#candidate-audit-2026-12-02) |
| A19 | Emerging-market country equity-premium forecast combination (low) | 2026-09-28 | A | untriaged | [emerging-market-country-equity-premium-forecast-combination.md](../../candidates/emerging-market-country-equity-premium-forecast-combination.md) | [2026-12-02](../../candidates/emerging-market-country-equity-premium-forecast-combination.md#candidate-audit-2026-12-02) |
| A20 | Commodity basis-momentum rotation | 2026-09-28 | A | untriaged | [commodity-basis-momentum-rotation.md](../../candidates/commodity-basis-momentum-rotation.md) | [2026-12-02](../../candidates/commodity-basis-momentum-rotation.md#candidate-audit-2026-12-02) |
| A21 | Dollar carry timing via UUP/UDN (shortlist) | 2026-09-28 | A | untriaged | [dollar-carry-timing-via-uup-udn.md](../../candidates/dollar-carry-timing-via-uup-udn.md) | [2026-12-02](../../candidates/dollar-carry-timing-via-uup-udn.md#candidate-audit-2026-12-02) |
| A22 | Cross-sectional crypto momentum (low) | 2026-09-28 | A | untriaged | [cross-sectional-crypto-momentum-crypto.md](../../candidates/cross-sectional-crypto-momentum-crypto.md) | [2026-12-02](../../candidates/cross-sectional-crypto-momentum-crypto.md#candidate-audit-2026-12-02) |
| B11 | Stablecoin-liquidity crypto risk scaler (low) | 2026-09-28 | B | untriaged | [stablecoin-liquidity-crypto-risk-scaler-crypto.md](../../candidates/stablecoin-liquidity-crypto-risk-scaler-crypto.md) | [2026-12-02](../../candidates/stablecoin-liquidity-crypto-risk-scaler-crypto.md#candidate-audit-2026-12-02) |
| B12 | Credit/financial-conditions exposure scaler | 2026-09-28 | B | untriaged | [credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md](../../candidates/credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md) | [2026-12-02](../../candidates/credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md#candidate-audit-2026-12-02) |
| C6 | Treasury complexity-factor diagnostic (method) | 2026-09-28 | C | untriaged | [treasury-complexity-factor-diagnostic.md](../../candidates/treasury-complexity-factor-diagnostic.md) | [2026-12-02](../../candidates/treasury-complexity-factor-diagnostic.md#candidate-audit-2026-12-02) |
| C7 | Slow-signal, large-tick prior for any trend or timing idea (method) | 2026-09-28 | C | untriaged | [slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md](../../candidates/slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md) | [2026-12-02](../../candidates/slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md#candidate-audit-2026-12-02) |
| A23 | Static fractional leverage: SPY + SSO at ~1.3–1.5x with band rebalancing | 2026-09-30 | A | resolved 2026-09-30 | [static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md](../../candidates/static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md) | [2026-12-02](../../candidates/static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md#candidate-audit-2026-12-02) |
| A24 | Core-satellite slow trend on the leverage sleeve only | 2026-09-30 | A | resolved 2026-09-30 | [core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md](../../candidates/core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md) | [2026-12-02](../../candidates/core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md#candidate-audit-2026-12-02) |
| B13 | Drawdown-controlled de-leveraging of the leverage sleeve (low) | 2026-09-30 | B | untriaged | [drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md](../../candidates/drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md) | [2026-12-02](../../candidates/drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md#candidate-audit-2026-12-02) |
| C8 | Realistic LETF simulation and after-tax accounting standard (method) | 2026-09-30 | C | untriaged | [realistic-letf-simulation-and-after-tax-accounting-standard-method.md](../../candidates/realistic-letf-simulation-and-after-tax-accounting-standard-method.md) | [2026-12-02](../../candidates/realistic-letf-simulation-and-after-tax-accounting-standard-method.md#candidate-audit-2026-12-02) |
| A25 | Investor-attention shock timing (crypto) | 2026-10-25 | A | untriaged | [investor-attention-shock-timing-btc-long-flat-weekly-crypto.md](../../candidates/investor-attention-shock-timing-btc-long-flat-weekly-crypto.md) | [2026-12-02](../../candidates/investor-attention-shock-timing-btc-long-flat-weekly-crypto.md#candidate-audit-2026-12-02) |
| A26 | Crypto value tilt: active addresses to market cap (crypto) (low) | 2026-10-25 | A | untriaged | [crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto.md](../../candidates/crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto.md) | [2026-12-02](../../candidates/crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto.md#candidate-audit-2026-12-02) |
| A27 | Lagged spot-ETF flow persistence (crypto) | 2026-10-25 | A | parked | [lagged-spot-etf-flow-persistence-crypto.md](../../candidates/lagged-spot-etf-flow-persistence-crypto.md) | [2026-12-02](../../candidates/lagged-spot-etf-flow-persistence-crypto.md#candidate-audit-2026-12-02) |
| B14 | Crypto-carry crash-risk trim (crypto) | 2026-10-25 | B | untriaged | [crypto-carry-futures-basis-crash-risk-trim-crypto.md](../../candidates/crypto-carry-futures-basis-crash-risk-trim-crypto.md) | [2026-12-02](../../candidates/crypto-carry-futures-basis-crash-risk-trim-crypto.md#candidate-audit-2026-12-02) |
| B15 | Stablecoin net-issuance regime / contraction de-risk flag (crypto) (low) | 2026-10-25 | B | untriaged | [stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md](../../candidates/stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md) | [2026-12-02](../../candidates/stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md#candidate-audit-2026-12-02) |
| C9 | Spot-coin tax-loss harvesting without wash-sale disallowance (crypto) | 2026-10-25 | C | untriaged | [spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md](../../candidates/spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md) | [2026-12-02](../../candidates/spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md#candidate-audit-2026-12-02) |
| C10 | Wide-band rebalanced BTC sleeve against SPY (crypto) | 2026-10-25 | C | untriaged | [wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md](../../candidates/wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md) | [2026-12-02](../../candidates/wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md#candidate-audit-2026-12-02) |
| C11 | Point-in-time on-chain series from a local full node (crypto) (method) | 2026-10-25 | C | untriaged | [point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md](../../candidates/point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md) | [2026-12-02](../../candidates/point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md#candidate-audit-2026-12-02) |
