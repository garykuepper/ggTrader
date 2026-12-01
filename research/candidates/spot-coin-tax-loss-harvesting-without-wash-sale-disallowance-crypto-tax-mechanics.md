# C9. Spot-coin tax-loss harvesting without wash-sale disallowance *(crypto, tax mechanics)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c9-spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics).

## Details

- Mechanism: Hold the BTC portion of the portfolio as directly owned coins. When a lot, coins bought together at one cost, is more than 15 to 20% below cost, sell it and rebuy immediately.
  - The sale realizes the loss without leaving the position.
  - The purpose is to defer tax and use differences in tax rates. The idea does not rely on a return anomaly.
- Sources: IRS Notice 2014-21 covers property treatment, and §1091 says “stock or securities.”
  - Secondary sources checked in that session agreed that the wash-sale rule applies to ETFs and does not apply to direct crypto. The proposed extensions had not been enacted.
  - Cong, Landsman, Maydew and Rabetti, *JAE* 76(2 to 3), 2023, studied harvesting behavior. The citation was not re-checked.
  - Dambra et al., *MS*, 2026, was verified. The paper studies the ETF-swap loophole. Swapping IBIT for FBTC or vice versa is a gray area.
- Why it's plausible: At BTC's roughly 50 to 60% annualized volatility, losses large enough to harvest occur often.
- Result as recorded: Report example: a $10k lot at −35%
  harvests about $3.5k of losses for about $39 in round-trip cost.
- Data requirements: Tax lots only. The method has no signal, so nothing can overfit.
- Risks: The law can change for future trades. Proposals to extend the wash-sale rule are repeatedly drafted.
  - The economic-substance doctrine is untested for same-day rebuys.
  - Spot coins carry custody risk and cost 0.25% per side, versus a commission-free ETF.
  - Any real use needs a tax adviser's sign-off. The note concerns after-tax construction, and the lab does not validate it.
- How it differs from what's already been tried: The first after-tax construction item in crypto. The nearest prior work is C8's after-tax accounting standard.
- Evidence status: Primary legal sources and peer-reviewed behavior.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; applies only if a BTC sleeve is opened; the
choice between spot coins and ETF follows from it.
