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

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: needs investigation
- Next action: Verify dated ANFCI vintages and release timing, then specify an incremental comparison with B5 on common dates.

**Priority rationale.** Potential drawdown control for the existing SPY context, with a plausible point-in-time data route, but the exact rule and after-tax trade-off remain untested in the card.

**1. What it is and what it is for.** Gradually reduce SPY when conditions tighten, using ANFCI or a high-yield spread; B7 shares credit-stress reasoning, B5 is the relevant volatility overlay comparator.
**2. Original claim and local evidence.** Card records Saunders et al. (2025) finding loan spreads predict macro outcomes in 1999–2023, not a SPY trading test. Local B12 matched SPY after-cost/after-tax returns and drawdowns and failed checks/halts are not stated. Related B5 exploratory inverse-variance sizing, not B12, returned 10.2% annually versus SPY 15.1% on 2021-02-01–2026-04-30, with maximum drawdown −10.1% versus −24.5%; on 2011-03-01–2026-04-30 it returned 9.3% versus 13.8%, with drawdown −13.8% versus −33.7%. The non-walk-forward check used 1 basis point per unit of exposure turnover and zero cash yield; tax was excluded. No gate or halt is stated. See the [raw output](../allocation/artifacts-2026-09-23-web-batch/sanity_checks_output.txt) and [calculation](../allocation/artifacts-2026-09-23-web-batch/sanity_checks.py). Exact source endpoints and the Gilchrist–Zakrajšek claim need paper verification.
**3. What has changed.** Card reports ALFRED weekly ANFCI vintages from 2011-05-25, unlike pre-2011 revised history; it also records FRED/ALFRED high-yield spread history truncation. Those data constraints motivate feasibility investigation, not a new verdict.
**4. Test and use feasibility.** Confirm the 2011 vintage start, publication lag and permitted archive use directly; obtain real-time values and align decisions after release. Card reports the spread route needs ICE for full history. Determine SPY fill timing, costs and taxable sales, and compare after-tax return and drawdown against SPY and B5 on identical dates. A single SPY instrument does not require a dead-stock selection universe.
**5. Windows and prior attempts.** Loan-spread source 1999–2023; ANFCI point-in-time route reportedly begins 2011-05-25, not a verified evaluation start. B5 used 2011-03-01–2026-04-30 and 2021-02-01–2026-04-30 in the related exploratory check above; B7 windows and exact paper endpoints need raw-result review; identify any fresh dates only afterward. Prospective scoring requires post-registration sessions.
**6. Open questions.** Define stress level, worsening criterion, scaling and restoration in a brief; verify data coverage and B5's actual comparable result and dates.
**Evidence.** [credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md](credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), B12 card.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.
