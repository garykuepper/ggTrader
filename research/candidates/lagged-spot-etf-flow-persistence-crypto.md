# A27. Lagged spot-ETF flow persistence *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a27-lagged-spot-etf-flow-persistence-crypto).

## Details

- Mechanism: On day t, hold full BTC weight if total US spot-BTC ETF net flow over the last 5 days through t−1, the previous day, is positive. Use a reduced weight otherwise, with a dead band, a range in which exposure stays unchanged.
- Sources: Mazur and Polyzos, *JAI* 27(4), 2025. The citation was verified.
- Result as recorded: It documents
  a contemporaneous flow–price link on levels, not next-day
  predictability. The next-day claim rests on an SSRN paper by Boon Chuan
  Lim that was not found, with conflicting effect sizes in two
  summaries.
- Why it's plausible: New ETF shares force authorized participants to buy spot BTC.
  - Yesterday's flow forecasts today's demand if advisor and model-portfolio flows tend to persist across days.
- Data requirements: Farside provides free daily flows from 2024-01-11.
  - The history is under 3 years and is too short for walk-forward testing, where successive time periods are reserved for testing.
  - Some issuers report late, so day t−1 totals are incomplete at decision time.
  - The only way to get a series that reflects what was available on each date is to archive the flows ourselves from now on.
- How it differs from what's already been tried: The signal uses flows. Flows chase returns, so the rule must beat A16 on the same days.
- Evidence status: The same-time link is peer reviewed. The next-day claim is unverified.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: parked; infeasible for walk-forward until about 4+ years of
self-archived point-in-time flows exist. Starting an archive is cheap if
the owner wants the option.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: Keep crypto parked and investigate a timestamped flow archive only if the owner reopens the scope.

**Priority rationale.** The predictive claim is unverified and a short, potentially revised and late-reported history cannot establish decision-time flow availability.

**1. What it is and what it is for.** Use five-day net ETF flows through yesterday to choose full or reduced BTC weight, with a no-change band; compare A16. [Detail](#details).
**2. Original claim and local evidence.** The page records Mazur and Polyzos (2025) documenting contemporaneous flow/price levels, not next-day prediction; the purported predictive source by Boon Chuan Lim was not found and summaries conflict. No local run, cost-and-tax-adjusted SPY comparison or registered gate is stated. Recover the purported paper and verify its sample before crediting the forecast.
**3. What has changed.** Farside starts 2024-01-11 per detail, and some issuers publish late; historic final numbers need not be known at trade time. An archive could improve future evidence but does not establish predictive power. The page's four-plus-year period is a historical feasibility estimate, not a universal mandatory waiting rule.
**4. Test and use feasibility.** Need dated issuer observations and publication timestamps, revision records, consistent units and calendar, fund creation/redemption identifiers, BTC price and venue timing, costs and taxes; fund and venue closures also matter. Known actual archive coverage is unknown: inspect archive and provider methodology before claiming a gap is solved. BTC-only means no cross-sectional dead-stock screen.
**5. Windows and prior attempts.** Flow history starts 2024-01-11 as recorded; source and local study exact endpoints are unknown and require paper and raw-file checks. No untouched history is established. Only sessions beginning after prospective registration count as forward scoring.
**6. Open questions.** Fix signal availability cutoff, missing-issuer policy, reduced weight, dead band, execution and rebalancing. Compare same-date after-tax return and drawdown to static BTC, A16 and SPY after reopening the owner-parked scope.

**Evidence and unknowns.** [Owner crypto pause](../../docs/next_steps.md#later). The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
