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
  - The rule answers the brief's sleeve bar directly.
- Evidence status: Peer reviewed for the mechanism.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.
- Tax consequence: Trims realize gains. Pair with C9 and long-term lots.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: needs investigation
- Next action: Define an exploratory comparison against unrebalanced BTC/SPY and SPY after costs and taxes, subject to the parked crypto decision.

**Priority rationale.** Low priority because data and mechanism evidence are unverified and crypto is parked.

**1. What it is and what it is for.** Portfolio allocation/rebalance strategy; linked to C9 tax mechanics, B9 shared risk budget and A23 band concept. [wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md](wide-band-rebalanced-btc-sleeve-against-spy-diversification-return-crypto.md), Details.

**2. Original claim and local evidence.** Fact: card proposes 5–10% BTC and bands, but states no local result; Willenbrock was not rechecked and Borri et al. was unchecked. Crisis/non-crisis correlations in the card are unchecked; do not repeat as verified. A23’s different asset does not validate BTC.

**3. What has changed.** Inference: rebalancing could change risk, realized gains and turnover; its presence does not guarantee a return benefit. Existing crypto park remains in force.

**4. Test and use feasibility.** Feasibility: card says Yahoo daily BTC-USD from 2014, but actual coverage, data provenance and action-time availability require checking; specify custody or ETF exposure, spreads, fees, tax lots, distributions and 24/7 vs equity-session timing. Compare initial weights, unrebalanced portfolio and SPY on exact same dates after costs and tax. Avoid assuming direct-coin tax handling.

**5. Windows and prior attempts.** Paper samples and previously read BTC windows unknown; inspect primary sources and relevant study records. Data from 2014 are not automatically untouched. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: target, bands, lot selection, current costs, stress behavior and available fresh dates; preregister a narrow design after source review if owner moves crypto from parked. Low priority because data and mechanism evidence are unverified and crypto is parked.

**Evidence.** Related candidates: [B9](bitcoin-equity-shared-risk-budget-crypto.md), [A23](static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md), [C9](spot-coin-tax-loss-harvesting-without-wash-sale-disallowance-crypto-tax-mechanics.md). The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
