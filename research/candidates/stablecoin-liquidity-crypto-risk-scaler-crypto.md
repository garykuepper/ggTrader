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

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: If crypto is reopened, verify source data vintages and reproduce the paper's exact sample and benchmark definitions before specifying the capped rule.

**Priority rationale.** One bullish held-out year and a failed out-of-sample relationship limit confidence; the proposed 0–1× rule differs materially from the paper's up-to-2× strategy.

**1. What it is and what it is for.** Use stablecoin trading volume and upside volatility to forecast BTC/ETH volatility, then scale long spot exposure; B1 monitors peg stress and B15 supply contraction.
**2. Original claim and local evidence.** Card records Jones, Matsui and Knottenbelt (2026): 9.48% forecast mean-squared-error reduction; at 20% target volatility, return 46.6%, Sortino 2.77, maximum drawdown −12.9%, versus benchmark 40.8%, 1.96, −15.8%; buy-and-hold returned 89%. Four coins and three stablecoins, 2020–2024, only 2024 held out; downside-volatility causality failed to generalize out of sample. Paper allowed up to 2×, unlike production's 1.0 leverage and proposed capped rule. Exact dates, benchmark construction, costs and tax treatment are unknown; no local same-date after-tax SPY result or local failed checks/halts are stated.
**3. What has changed.** Paper's forecast finding suggests investigation, not proof that capped trading earns or preserves more after tax; the failed relationship and leverage limit must remain visible.
**4. Test and use feasibility.** Free daily prices and volumes are asserted; volumes vary by venue. Verify historical coverage, revisions, publication times, venue identity, BTC/ETH instrument tradability and execution costs; compare after-tax return and drawdown with static BTC and SPY on identical dates. No stock-selection dead-stock universe is involved.
**5. Windows and prior attempts.** Source data 2020–2024 and 2024 test year are already used; exact endpoints and local related attempts require source and artifact review. Do not call an overlapping interval fresh; only post-registration sessions count prospectively.
**6. Open questions.** Fix venue, forecast horizon, scaling function, costs and tax assumptions; retrieve source and raw data to verify endpoints and benchmark.
**Evidence.** [stablecoin-liquidity-crypto-risk-scaler-crypto.md](stablecoin-liquidity-crypto-risk-scaler-crypto.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), B11 and 2026-09-28 scope note; [next_steps.md](../../docs/next_steps.md), owner decisions.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.
