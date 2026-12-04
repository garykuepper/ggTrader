# B5 synthetic next-open split hand cases

The synthetic decision is January 15, 2025 at 20:00 Eastern. The fill is January 16,
2025 at 09:30 Eastern. The existing pulse signal gives a 25% SPY weight.
Close equity is $1,000, the reserve is $5, and the pre-split raw closes are $100
SPY and $50 BIL. Only one symbol splits in a fixture. The split ratio is new
shares per old share. The synthetic assertion identifies the affected symbol,
effective opening instant, evidence availability and whether any fractional
entitlement settlement applies. The split must be known at the decision.
Opening evidence must affirm the same action and supply as-traded opening prices.

- **Forward split.** SPY splits 2-for-1. Three existing shares with $210 total
  basis become six shares with $210 total basis, or $35 per share. The adjusted
  close reference is $50. The SPY target is floor($248.75 / $50) = 4, so sell
  two shares. Flooring in old units and then doubling the order is incorrect
  in general even if it coincides here. With no BIL holdings, the BIL ceiling
  is 14. At raw opens $55 and $50, with $700 settled cash and eligible sale
  proceeds, the SPY sale brings in $109.8900275 after slippage and fees. Fourteen
  BIL cost $700.700175 and cash ends at $109.1898525.
- **Rounding discriminator.** SPY splits 3-for-1. Three shares become nine
  shares, with $210 total basis and exactly $100/3 as the reference. Floor
  ($248.75 × 3 / $100) = 7, so sell two shares. Rounding the old target first
  would instead sell three. Two different opening prints must leave the
  submitted ceiling unchanged.
- **Reverse split.** BIL splits 1-for-2. Four shares with $160 total basis
  become two shares with $160 total basis, or $80 per share. The adjusted
  close reference is $100. Floor($746.25 / $100) = 7, so buy five BIL.
  With no SPY holdings the SPY ceiling is two. Three old BIL shares entitle
  the account to 1.5 new shares. The whole-share fixture stops before sizing.
  The brief leaves the fractional disposition, tax basis allocation, amount
  and timing of a cash-in-lieu payment open. A cash-in-lieu assertion or an
  unknown disposition also stops this fixture.
- Missing, conflicting or late split evidence, a different effective
  session, and opening evidence that conflicts with the submitted action
  stop the fixture. The pre-split input is one synthetic lot for the affected
  symbol. No lot aggregation or cash-in-lieu convention is assumed.

These are hand calculations for isolated fixtures. They use no market data.

## Fixture results

Hand cases were committed in `071c6a3a` before the fixture was implemented.
The failing-first test stopped at collection because the action model was absent.
All 108 B5 study tests then passed through the shared test wrapper with a 4G
memory cap. The 2-for-1 case filled the sale of two SPY and the purchase of
14 BIL, leaving $109.1898525 cash. The 3-for-1 case retained the exact $100/3
reference and sold two SPY shares. The 1-for-2 case prepared a ceiling of five
BIL buys with two pre-trade BIL shares and $160 total lot basis. The 1.5-share
reverse-split entitlement, malformed or late action, invalid basis, unknown
or explicit cash-in-lieu disposition, and inconsistent opening action all stopped.

The action and the pre-split and post-split price units are asserted by the
fixture caller. There is one affected lot, no ledger or realized-gain
calculation, and no real source verification. The opening action assertion
confirms the locked order's action and the raw opens only affect execution.
Fractional settlement still needs a predeclared method to obtain issuer
disposition, entitled shares, cash amount, payment date and allocated basis.
Task 4 remains open. This was a self-review.
