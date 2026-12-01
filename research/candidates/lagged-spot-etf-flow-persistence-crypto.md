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
