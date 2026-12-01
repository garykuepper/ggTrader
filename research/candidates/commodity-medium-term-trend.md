# A3. Commodity medium-term trend — RESOLVED, NO-GO (2026-07-20)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a3-commodity-medium-term-trend--resolved-no-go-2026-07-20).

## Details

- Result as recorded: *(Prior draft: part of item 2/3, Tier 1, split, see A2.)*
- Terms: A2 is the Commodity carry (standalone) entry, see [its page](commodity-carry-standalone.md).
- Result as recorded: Built and tested, clean NO-GO. 14-ETF single-commodity universe
(metals/energy/ags), 12-1 cross-sectional momentum + market-wide vol-
regime filter. 50-fold WFO: OOS Sharpe 0.13 vs SPY 0.74, MaxDD -37.0%
(worse than SPY's -33.7%), gate pass 54%, aggregate WFE undefined, regime
halt active despite 82% fold-stability for the recommended combo, the
vol-regime filter did not prevent a deeper-than-equity drawdown. Full
report: `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.
- Terms: WFO is walk-forward optimization. OOS is out of sample. Sharpe is return relative to volatility. MaxDD is maximum drawdown, the largest peak-to-trough loss. WFE is walk-forward efficiency, how much of the tuning result survives on held-out data. The regime halt overrides the recommended settings with a fallback. See the [study report](../allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md).
- Mechanism: Rank liquid commodity futures or exchange-traded funds (ETFs) by 12-1 month momentum, which skips the most recent month. Use a rule based on the market's level of volatility to try to avoid crashes.
- Sources: Bloomberg Professional Services, *"Capturing curve, carry and trend premia in commodity markets"* (Feb 2026). The review verified that it exists. It is practitioner commentary on Bloomberg's BERY index and is not independent research.
- Why it's plausible: Prices can adjust slowly to shocks in supply or demand.
- Data requirements: Broad commodity ETFs can approximate directional trend reasonably well.
- How it differs from what's already been tried: The register gives the same comparison as [A2, Commodity carry](../WEB_RESEARCH_CANDIDATES.md#a2-commodity-carry-standalone).
- Evidence status: Practitioner.
- Rule correspondence: Close adaptation.
- Implementation class: Retail with ETFs.
- Validation stage: Walk-forward OOS, rejected.

## Original status

Status: resolved, NO-GO. See `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.
