# C10. Wide-band rebalanced BTC sleeve against SPY (diversification return) *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c10-wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto).

## Details

- Mechanism: Target a 5 to 10% BTC weight and rebalance only when the weight leaves a wide band, for example ±50% of target.
  - Compare with the same initial weight never rebalanced and with SPY alone.
- Sources: Willenbrock, *FAJ* 67(4), 2011, discusses diversification return. The paper was known to be real and was not re-checked.
  - Borri et al., *ARFE*, 2026, report that small allocations capture most of the diversification gain. The source was unchecked.
- Why it's plausible: The return from rebalancing scales with how much the difference in the two assets' returns varies.
- Result as recorded: BTC's volatility is extreme, and its correlation with SPY
  is about 0.33–0.39 outside crises (report's computed table; not
  re-checked). It rises to 0.56–0.60 in the 2020 and 2022 drawdowns.
- Terms: Correlation measures how closely returns move together. A drawdown is a decline from a peak.
- Data requirements: Free daily Yahoo `BTC-USD` data from 2014 were verified.
- How it differs from what's already been tried: The rule uses the same rebalancing bands as A23, the SPY and SSO rule the owner adopted, with a different volatile asset.
  - B9's shared risk budget is the counterpart for position size.
  - The rule directly addresses the brief's requirement for the portfolio's crypto allocation.
- Evidence status: Peer reviewed for the mechanism.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.
- Tax consequence: Trims realize gains. Pair with C9 and long-term lots.

## Original status

Status: untriaged.
