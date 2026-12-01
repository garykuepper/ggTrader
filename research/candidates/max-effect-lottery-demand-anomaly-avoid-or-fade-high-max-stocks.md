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
