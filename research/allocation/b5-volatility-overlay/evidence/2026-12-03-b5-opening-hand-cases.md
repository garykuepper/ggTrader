# B5 synthetic opening hand cases

These invented cases check the proposed SPY/BIL execution arithmetic. The fixture
calendar supplies Friday, January 3, 2025 as the decision session and Monday,
January 6, 2025 as its next regular session. Use the January 3 signal of 75% SPY
and 25% BIL. The January 6 open can affect affordability only. Use 5 basis points
of slippage on raw price and 5 basis points of fees on the price after slippage.
Carry sub-cent values through the calculation. Settlement eligibility is an
explicit fixture input.

1. Mark close equity at $1,000, including any receivables. On decision closes of
   $100 SPY and $50 BIL, investable equity is $995 and the reserve is $5. Target
   shares are floor($746.25/$100) = 7 SPY and floor($248.75/$50) = 4 BIL.
   With 15 BIL and no SPY, the order sells 11 BIL and submits a ceiling of
   7 SPY. At a $50 BIL open the sale proceeds are 11 × $50 × 0.9995² =
   $549.4501375. Start the open with $20 of spendable cash. If the proceeds are
   available, buy 5 SPY at the $110 open for 5 × $110 × 1.0005² =
   $550.5501375, cancel 2 SPY, and retain $18.90 spendable cash. If the proceeds
   are unavailable, buy zero SPY, cancel 7, and retain $20 spendable cash and
   $549.4501375 unsettled proceeds.
2. Start instead with no holdings and $1,000 spendable at the open. The same
   close prices, equity and weights submit buy ceilings of 7 SPY and 4 BIL.
   Opening at $130 SPY and $50 BIL, buy 7 SPY for $910.9102275, then 1 BIL
   for $50.0500125 and cancel 3 BIL. Spendable cash is $39.03976.
   With both opens at $1, fill exactly 7 SPY and 4 BIL, leaving $988.98899725,
   even though more shares could be afforded.
3. Reject a January 6 signal used for the January 3 decision and an opening
   snapshot taken on January 3, on January 7 or at 09:31 Eastern on January 6.
   Reject absent or nonpositive prints, unknown sale-proceeds eligibility,
   non-whole holdings and any asserted split between decision and fill. The
   arithmetic slice supports unchanged share units only.

This checks synthetic dated weight handoff and order arithmetic. The caller
supplies the fixture calendar, whole-share holdings, marked close equity and
settled opening cash. The fixture does not establish input availability,
calculate the variance signal, cover split execution, choose a settlement
policy or exercise accounting integration.

## Result

Fourteen targeted cases passed on the study-local execution functions. Eligible
sale proceeds funded five SPY shares and left $18.90. With the same opening
prints and proceeds unavailable, the model canceled all seven SPY shares and
kept $20 spendable and $549.4501375 unsettled. Separate purchase cases checked
SPY priority and the original order ceilings at lower opening prices.

The implementation uses a dated weight supplied by the caller and demands an
explicit settlement eligibility input and split-free opening. Rounding to cash
settlement units, split handling, verifying consecutive regular sessions and
availability, variance calculation, proxy event ordering, and the ledger
integration still need validation for the comparison. Self-reviewed.

## Reserve and decimal boundary review

Use the same January 3 close and January 6 open, no holdings and signed order
ceilings of 7 SPY and 4 BIL. At raw open prices of $100 and $50, one share costs
$100.100025 for SPY or $50.0500125 for BIL after slippage and fees.

| Settled opening cash | Reserve | Buy | Adjusted price | Fee | Ending settled cash |
|---:|---:|:---|---:|---:|---:|
| $105.100024999999999999999999999 | $5 | 1 BIL | $50.025 | $0.0250125 | $55.050012499999999999999999999 |
| $105.100025 | $5 | 1 SPY | $100.05 | $0.050025 | $5 |
| $100.100025 | $5 | 1 BIL | $50.025 | $0.0250125 | $50.0500125 |
| $100.100025 | $0 | 1 SPY | $100.05 | $0.050025 | $0 |

At cash one decimal unit below the first SPY threshold, the old arithmetic
rounded spendable cash up and filled one SPY share, breaching the reserve. The
corrected path buys one BIL share and cancels seven SPY and three BIL. With the
same cash in the last two rows, only the reserve changes. Exact arithmetic
also preserves the fees and cash debit for a synthetic $0.000000000000000000000000000001
SPY print alongside an ordinary BIL print. The larger price ratio used to raise
a decimal division error. Malformed submitted reserves and share counts are
rejected. Self-reviewed synthetic checks passed. Accounting acceptance remains open.
