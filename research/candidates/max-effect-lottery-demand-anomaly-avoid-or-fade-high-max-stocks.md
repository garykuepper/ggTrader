# 11. MAX effect / lottery-demand anomaly (avoid or fade high-MAX stocks) — RESOLVED, NO-GO (2026-07-17)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#11-max-effect--lottery-demand-anomaly-avoid-or-fade-high-max-stocks--resolved-no-go-2026-07-17).

## Details

- Result as recorded: `research/stock-signals/max-effect/2026-07-17-max-effect-nogo.md`. Built as `max_effect`
strategy (`src/ggTrader/lab/strategies/max_effect.py`), 6-combo WFO, SP500,
2015-present: OOS Sharpe 0.39-0.45 vs SPY 0.76-0.88 (healthy WFE 0.84-0.97,
gate pass 31/42, not an overfitting rejection, a genuine "too weak to
beat SPY" result). Diversification follow-up (same methodology as
`idio_vol`'s 2026-07-07 check): OOS correlation to the deployed core =
0.692, higher than `idio_vol`'s already-insufficient 0.447, rejected as a
blend candidate too. Closed both standalone and diversification angles;
remove from active backlog.
- Terms: WFO is walk-forward optimization. OOS is out of sample. Sharpe is return relative to volatility. WFE is walk-forward efficiency.
- Mechanism: MAX is a stock's highest single daily return in the past month. Underweight or avoid the highest tenth by MAX. Optionally overweight or buy the lowest tenth.
  - Rebalance monthly. Apply the filter to the existing ensemble signal. The filter does not replace it.
- Sources: Bali, Cakici and Whitelaw, "Maxing Out: Stocks as Lotteries..." (JFE 2011), found that high-MAX stocks significantly underperformed afterward.
  - Follow-up work contests the explanation for the original effect. A 2026 "MAXβ" refinement that neutralizes beta attributes part of the effect to equity issuance.
  - Gorman et al. interpret the effect as a reversal after overreaction, tied to skewness in stock-specific returns. Their explanation differs from pure lottery demand.
- Data requirements: Free, with no new vendor. Calculate MAX directly from daily open, high, low, close and volume (OHLCV) already available.
- How it differs from what's already been tried: The filter compares stocks by skewness or demand for lottery-like payoffs. Its mechanism is unrelated to momentum ranking and the tested VIX-regime filter.
  - Newer literature finds a weaker effect or gives it a different explanation. The original proposal called for a cautious test as a change in portfolio weights. It did not propose a standalone strategy.
- Study report: [MAX effect test](../stock-signals/max-effect/2026-07-17-max-effect-nogo.md).

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Preserve the standalone and correlation findings, and retrieve original data if assessing a specifically different filter.

**Priority rationale.** The tested portfolio underperformed SPY substantially and no direct blend improvement was demonstrated.

**1. What it is and what it is for.** Avoid stocks with unusually high maximum daily return; [study](../stock-signals/max-effect/2026-07-17-max-effect-nogo.md#2-quantitative-performance-context) tested a standalone bottom-MAX portfolio from 2015-01-01 to an unknown end. Reported Sharpe 0.39–0.45 vs 0.76–0.88 SPY, CAGR 5.0–5.1% vs 15.2%, drawdown −36.5% vs −33.7%, 31/42 gates. Correlation 0.692 to core was used to reject diversification, but that is an inference, not an actual MAX blend test. Report notes unpinned moving end and variation between runs; costs/taxes unverified.

**2. Original claim and local evidence.** Bali, Cakici and Whitelaw's paper reports that stocks with a high maximum daily return subsequently underperform. Locally, the standalone bottom-MAX portfolio from 2015-01-01 to an unknown end reported Sharpe 0.39–0.45 vs SPY 0.76–0.88, CAGR 5.0–5.1% vs 15.2%, drawdown −36.5% vs −33.7%, and 31/42 gates passed. The 0.692 correlation to the core was only a diversification diagnostic, not a MAX blend test; its exact dates are unknown. The ledger labels the comparison 2015–2026, without day-level endpoints. Costs and taxes are unverified. [Study](../stock-signals/max-effect/2026-07-17-max-effect-nogo.md#2-quantitative-performance-context); [window ledger](../programme/window-use-ledger.md).

**3. What has changed.** New literature offers alternative explanations, not proof this version warrants retest. **4. Test and use feasibility.** Daily prices are accessible, but time-valid universe, dead stocks, missing payouts and after-tax turnover need explicit treatment. **5. Windows and prior attempts.** Exact end and paper sample unknown; retrieve raw provenance and paper. The ledger separately describes the correlation check only as 2015–2026, distinct from the standalone start; its exact endpoints are unknown. Dates read are exploratory for future variants; prospective sessions begin after registration. **6. Open questions.** Distinguish overlay applied to existing weights from previously tested standalone portfolio; identify exact endpoints and tax/costs before any comparison.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-stocks-max-effect) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register records code as unverifiable and no raw artifact for recomputation or a power calculation. The correlation is not a tested blend.

**Evidence.**

- [study](../stock-signals/max-effect/2026-07-17-max-effect-nogo.md#2-quantitative-performance-context)
- [window ledger](../programme/window-use-ledger.md)
- [verdict register](../VERDICT_REGISTER.md#study-stocks-max-effect)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
