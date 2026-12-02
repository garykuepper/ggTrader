# B4. Crypto volatility-premium regime indicator

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b4-crypto-volatility-premium-regime-indicator).

## Details

- Prior draft: Item 14, Tier 3, "Medium/Low" confidence. The idea was deprioritized.
  - With new academic support, the indicator is no longer deprioritized. It still lacks a complete trading rule.
- Mechanism: Compare Deribit's DVOL to realized volatility, the price swings actually observed, to gauge risk appetite in the options market.
  - The original proposal treated the indicator as a complete rule: "short weekly straddles whenever DVOL exceeds trailing realized vol".
- Sources: Deribit DVOL methodology, a practitioner source. The new academic source is "Risk Premia in the Bitcoin Market," arXiv:2410.15195.
- Result as recorded: Bitcoin has a larger variance risk premium than the S&P 500,
  with risk premia varying across volatility regimes.
- Terms: The variance risk premium is the insurance premium tied to volatility.
- Scope of the paper: The research supports the broad insurance-premium mechanism. It does not validate the proposed trading rule based on the difference between DVOL and realized volatility.
- Rule still to specify: Option expiration and strike selection, how often to hedge the position's sensitivity to Bitcoin's price, and whether to use past or forecast volatility.
  - Specify exposure to skew and price jumps.
  - Specify bid-ask spreads and settlement assumptions.
  - Specify margin, collateral, forced-liquidation risk and venue risk.
  - Set limits on extreme losses.
- Data requirements: Deribit public API, CoinGlass and CoinGecko are free sources.
- How it differs from what's already been tried: The options expire weekly and the proposed position is delta-neutral, meaning it aims to offset sensitivity to small changes in Bitcoin's price.
- Evidence status: Academic literature now supports the broad mechanism (Medium-High). It does not support the specific DVOL rule as a complete strategy (Medium-Low).
- Rule correspondence: Mechanism only.
- Implementation class: Professional. The rule requires actual options trading and settlement.
- Validation stage: Literature only.
  - Use the difference between DVOL and realized volatility as an indicator. The indicator does not specify a complete tradable return.

## Original status

Status: untriaged; no longer deprioritized given the new citation, but
still needs full rule specification before this is buildable.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: Investigate option history and venue access only if the owner reopens parked crypto research.

**Priority rationale.** Crypto is parked by the owner ([next steps](../../docs/next_steps.md)); broad premium evidence does not validate weekly option selling, whose data, tail losses and venue risks make it costly to assess.

**1. Purpose (fact):** Compare Deribit DVOL with observed BTC volatility as a risk indicator; an earlier proposed weekly straddle is a separate incomplete strategy. [B4 detail, Mechanism](../candidates/crypto-volatility-premium-regime-indicator.md#details).

**2. Evidence (recorded claim):** Risk Premia in the Bitcoin Market reports a varying BTC variance premium larger than the S&P 500's; it does not establish this DVOL rule. Card calls this literature-only. Locate any independent local attempt. [B4 detail, Scope of paper](../candidates/crypto-volatility-premium-regime-indicator.md#details).

**3. Change (fact/inference):** The card reports added academic mechanism support; it does not show an executable edge or overturn past evidence.

**4. Feasibility (unknown):** Free historical option bid/ask, strikes, expiries, execution, settlement, collateral, forced liquidation, exchange and counterparty risk, taxes and matched SPY comparison remain unverified. Inspect venue archives and actual instrument access; account for venue closures and delisted contracts.

**5. Windows (unknown):** Source paper, DVOL history and prior local windows need dated source and ledger review. Later data used for selection are not independent held-out evidence.

**6. Open:** Specify strikes, expiry, delta hedging, volatility estimator, jump exposure, loss cap and restoration. Investigate feasibility before proposing a test.
