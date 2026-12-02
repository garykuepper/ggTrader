# C9. Spot-coin tax-loss harvesting without wash-sale disallowance *(crypto, tax mechanics)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c9-spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics).

## Details

- Mechanism: Hold the BTC portion of the portfolio as directly owned coins. When a lot, coins bought together at one cost, is more than 15 to 20% below cost, sell it and rebuy immediately.
  - The sale realizes the loss without leaving the position.
  - The purpose is to defer tax and use differences in tax rates. The idea does not rely on a return anomaly.
- Sources: IRS Notice 2014-21 covers property treatment, and §1091 says "stock or securities."
  - Secondary sources checked in that session agreed that the wash-sale rule applies to ETFs and does not apply to direct crypto. The proposed extensions had not been enacted.
  - Cong, Landsman, Maydew and Rabetti, *JAE* 76(2–3), 2023, studied harvesting behavior. The citation was not re-checked.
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

## Candidate audit 2026-12-02

- Type: method
- Priority: low
- Disposition: blocked
- Next action: If a BTC allocation is considered, obtain current tax-adviser guidance on same-day spot repurchases and economic substance before proposing real use.

**Priority rationale.** Low priority because conditional on an unapproved BTC sleeve and unresolved legal treatment.

**1. What it is and what it is for.** Tax method, connected to [C10](wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md) and [C8](realistic-letf-simulation-and-after-tax-accounting-standard-method.md); not a return signal. [spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md](spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md), Details.

**2. Original claim and local evidence.** Fact: local notes cite IRS Notice 2014-21, §1091 and Dambra et al.; the Cong et al. citation was not rechecked, and same-day economic substance is untested in the note. No local performance result. Historical treatment is not current legal advice; ETF swaps and spot repurchases must not be assumed equivalent.

**3. What has changed.** Law and facts may change; neither historical treatment nor a hypothetical tax saving establishes present legality or suitability. Crypto remains parked.

**4. Test and use feasibility.** Feasibility: custody, broker availability, precise lot basis, acquisition dates, fees, realistic fills and tax situation need verification. No lab result can settle tax/legal treatment; the explicit adviser requirement blocks real use. If researched, compare after-tax same-date SPY and relevant ETF alternative with all costs.

**5. Windows and prior attempts.** Source sample dates and local prior attempts unknown; inspect cited primary and legal sources and relevant study records. A hypothetical example is not a backtest. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: current law, adviser conclusion, spreads, custody and applicable tax basis; obtain professional advice and actual cost documentation only if allocation is considered. Low priority because conditional on an unapproved BTC sleeve and unresolved legal treatment.

**Evidence.** The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
