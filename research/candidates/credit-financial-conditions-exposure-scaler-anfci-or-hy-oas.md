# B12. Credit/financial-conditions exposure scaler (ANFCI or HY OAS)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b12-creditfinancial-conditions-exposure-scaler-anfci-or-hy-oas).

## Details

- Mechanism: Each week, reduce SPY exposure gradually when financial conditions are tight and getting tighter. Restore exposure as conditions ease. There is no full on-or-off switch.
  - The combined proposal uses either the Chicago Fed ANFCI from report 1 or the ICE BofA high-yield OAS measured against its moving average from report 2.
  - Both rules correspond to the papers' mechanism only.
- Sources: The Saunders et al. and Gilchrist and Zakrajšek citations were verified.
  - Result as recorded: Saunders, Spina, Steffen & Streitz, *"Corporate Loan Spreads and Economic Activity,"* *RFS* 38(2), 507–546 (2025): loan spreads over 1999–2023 "significantly enhance the prediction of macroeconomic outcomes," driven by supply-side frictions.
  - Gilchrist & Zakrajšek, *AER* (2012), already cited under B7.
  - Gertler & Lown, *JME* 46(2) (2000). Report 2 cited it. The citation was not re-verified.
- Why it's plausible: Credit and financial-intermediary stress have a closer link to how crashes start than the VIX level, which was rejected as a gate.
- Data requirements: Both indicator routes were checked.
  - Result as recorded: HY OAS: data wall. FRED truncated `BAMLH0A0HYM2` to 3 years in April 2026 ("will only include 3 years of observations"; data now starts 2023-09-29). ALFRED vintages are truncated too, and nothing is cached locally. Full history now means ICE directly.
  - Result as recorded: ANFCI: feasible, from 2011 only. It is revised back to 1971 every week (e.g. the 2008-10-03 value was 4.63 in the 2011 vintage and 3.11 today). ALFRED keeps weekly vintages from 2011-05-25, so a true point-in-time test is possible from mid-2011. Earlier history leaks hindsight, which is the same wall that blocked B7's EBP.
  - Terms: A point-in-time test uses only the version published by each decision date.
- How it differs from what's already been tried: The proposal uses B7's mechanism with an indicator available in versions dated to the time of a decision.
  - Use gradual position sizes rather than a gate. The rule overlaps B5, so test its contribution over B5. Do not measure the increment against raw SPY.
- Evidence status: Peer-reviewed mechanism.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged.
