# B8. Stock–bond correlation-regime duration overlay

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b8-stockbond-correlation-regime-duration-overlay).

## Details

- Mechanism: Move the defensive allocation from longer-duration bonds to Treasury bills when stocks and Treasuries move together, as in 2022.
  - When stocks and Treasuries clearly move in opposite directions, allow bonds with duration, or sensitivity to interest-rate changes, to cushion the portfolio.
- Sources: Steve Laipply and Ananth Madhavan, "Can Bonds Still Diversify Multi-Asset Portfolios? Income versus Duration in Distinct Correlation Regimes," Journal of Portfolio Management 52(5), 77–95 (2026), verified (DOI 10.3905/jpm.2026.1.813).
  - McMillan (2026) studies stock–bond correlation in the G7.
  - Neither source tests the exact switching rule.
- Why it's plausible: Long bonds can offset losses from shocks to growth. They do not hedge inflation or interest-rate shocks.
- Data requirements: Free. Use SPY, IEF or TLT, and SHY or BIL.
- How it differs from what's already been tried: The rule uses correlation. It does not use the yield-curve slope from the closed A5 study or the parked hidden Markov model (HMM).
  - The rule applies only after a duration sleeve exists, as proposed in A10 or A11 or in the verdict snapshot at Tier 1 #1.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged.
