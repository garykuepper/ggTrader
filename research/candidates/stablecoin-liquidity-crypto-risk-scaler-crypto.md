# B11. Stablecoin-liquidity crypto risk scaler *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b11-stablecoin-liquidity-crypto-risk-scaler-crypto--see-scope-note).

## Details

- Mechanism: Use stablecoin volume and upside volatility to forecast volatility for Bitcoin (BTC) and Ether (ETH) in the next period. Map the forecast to 0 to 1× spot exposure without reversing the direction of the adjustment.
  - The paper uses up to 2× leverage, with exposure × (1 + tanh z). The capped rule is untested.
- Scope: The [batch scope note](../WEB_RESEARCH_CANDIDATES.md#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend) says crypto remains parked by the owner. The proposal matters only if the owner opens a spot Bitcoin sleeve.
- Sources: Jones, Matsui & Knottenbelt, *"Stablecoins as Dry Powder: A Copula-Based Risk Analysis of Cryptocurrency Markets,"* arXiv 2603.23480 (Mar 2026). The source was verified and is also an IEEE conference paper.
- Result as recorded: Stablecoin upside
volatility gives a 9.48% MSE reduction. At a 20% vol target the strategy
returned 46.6% with Sortino 2.77 and MaxDD -12.9%, vs 40.8% / 1.96 /
-15.8% for the benchmark. Caveats the report omitted:
  - Universe: 4 coins + 3 stablecoins.
  - Data 2020–2024, with a single out-of-sample year (2024, bullish).
  - Buy-and-hold made 89%.
  - The downside-volatility causality "failed to generalise out-of-sample".
- Terms: MSE is mean squared error in the volatility forecast. MaxDD is maximum drawdown, the largest peak-to-trough loss. Out of sample means the year was reserved for testing.
- Data requirements: Daily open, high, low, close and volume (OHLCV) data are free.
  - Reported stablecoin volume differs by venue. Freeze one source.
- How it differs from what's already been tried: B1 reacts when a stablecoin moves away from its target price, or peg. B11 uses stablecoin volume to forecast volatility.
- Evidence status: Working paper and conference paper.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; one OOS year.
