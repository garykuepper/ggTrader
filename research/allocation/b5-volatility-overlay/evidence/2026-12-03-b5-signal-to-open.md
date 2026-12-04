# B5 synthetic signal-to-open hand case

Use invented Monday–Friday sessions from January 1, 2024 through January 16,
2025. This calendar and the prices are synthetic. Start with one close and
supply 272 close-to-close returns as of each synthetic 16:00 Eastern close.
The zero-based return indices 19, 40, …, 250 are 1/8. Index 271 is 1/4. All
others through index 270 are zero. Each 21-return window contains one pulse.
The 251 earlier estimates are 252 × (1/8)² / 21 = 3/16. The final window
covers indices 251 through 271 and excludes index 250. Its estimate is
252 × (1/4)² / 21 = 3/4. The median of 252 estimates is 3/16 and the SPY
weight is 1/4. January 14 has 251 estimates and must fail.

At 20:00 Eastern on January 15 the synthetic account holds $1,000 settled
cash and no shares. The raw closing references are $100 SPY and $50 BIL.
With the $5 reserve, floor $995 × 1/4 / $100 and $995 × 3/4 / $50 to order
2 SPY and 14 BIL. The order is fixed at the decision, before opening
evidence exists. Both stages require timely price and split-status evidence,
including an explicit unchanged-share-unit assertion.

At 09:30 Eastern on January 16 use $125 SPY and $75 BIL. At five basis
points of slippage and another five basis points of fees, the SPY fill is
2 at $125.0625 with a $0.12506250 fee. The $749.74993750 left after SPY
affords 9 BIL above the $5 reserve, at $75.0375 with a $0.33766875 fee.
Cancel 0 SPY and 5 BIL. Cash ends at $74.07476875. At alternate opens of
$80 and $40 the same submitted order fills in full. The alternate open
changes affordability without changing the decision weight, share ceilings or
reserve. Missing or late trade inputs and a split stop the fixture.

To isolate the reserve, hold the SPY open at $125 and use $74.50 for BIL.
Ten BIL would leave $4.0047512500 cash, below the reserve. Nine BIL at
$74.537250 with a $0.3354176250 fee leave $78.5792698750 cash and cancel
five, with the same 14-share ceiling.

## Synthetic check results

The fixture matched the hand calculation at the January 15 decision and
January 16 fill, including the reserve-binding and cheaper opens. The order
stage accepts no opening prices. The fill stage only uses its immutable
share ceilings. January 14 failed with 251 estimates. Missing or late
returns, missing or mistimed price evidence and missing or affirmative split
flags stopped the relevant stage. The tests declare source dates and share
units, supply close equity and cash directly, and provide sale-proceeds
eligibility as an input. They do not verify a real calendar or price source,
establish any settlement policy, or integrate tax and dividends. The
float-based signal is passed to the decimal share sizer as its string
representation. The case uses a 25% target away from an integer-share
rounding boundary.

The test-first run failed at collection because the integration module
was absent. The full B5 study directory then passed 92 tests with
`scripts/run_tests.sh` under the shared 4 GB cap with swap disabled.
The combined B5 and phase-document run passed 106 tests.
This check was self-reviewed. Task 4 remains open, and registration and
scoring remain blocked.
