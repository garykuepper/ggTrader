# A14. Turn-of-month equity/T-bill rotation (institutional rebalancing)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a14-turn-of-month-equityt-bill-rotation-institutional-rebalancing).

## Details

- Mechanism: Hold SPY during the paper's 8-trading-day turn-of-month window, the last 4 days of the previous month and the first 4 of the next. Hold Treasury bills otherwise.
- Sources: Nuri Volkan Kayacetin, "Infrequent Rebalancing, Risk Deferral, and Equity Returns at the Turn of the Month," Journal of International Financial Markets, Institutions & Money 109, 102309 (June 2026). SSRN 7201062.
- Result as recorded: Verified: 30 countries from 1994 to 2023, about 10 bp a day
  in-window vs about 0 otherwise. The paper also finds the effect was
  arbitraged away for about a decade after publication before returning.
  Not verified: the report's "0.45%/month US alpha".
- Terms: A bp is a basis point, one hundredth of a percentage point. Alpha is return above a benchmark.
- Mechanism antecedent: Etula et al., "Dash for Cash," RFS 33(1), 2020. See the [parked hypothesis](../WEB_RESEARCH_CANDIDATES.md#d-parked-hypotheses--cheap-falsification-only).
- Why it's plausible: Payroll, pension and retirement flows cluster around the switch from one calendar month to the next.
- Data requirements: Free.
- How it differs from what's already been tried: The rule uses the calendar to time the index. It does not use a stock signal.
  - The calendar rule is related to the turn-of-month effect described by Lakonishok and Smidt.
- Evidence status: Peer-reviewed.
- Rule correspondence: Direct.
- Implementation class: Retail.
- Validation stage: Literature only.
- Result as recorded: The sanity check failed on the pinned window: in-window SPY days
  averaged 3.0 bp against 8.1 bp outside. It was positive only on the long
  window (0.70 Sharpe, still below SPY's 0.84).
- Terms: Sharpe is return relative to volatility. See the [batch table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control) for the pinned and long windows.

## Original status

Status: untriaged; recommend not queuing; it fails the window that
matters.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Preserve the weak screen and investigate a materially different, independently specified construction only if new evidence justifies it.

**Priority rationale.** Exploratory check failed on the more recent window and lagged SPY on the long window; taxes and yield remain unmodeled.

**1. What it is and what it is for.** Hold SPY last four and first four sessions of each month, bills otherwise; related calendar candidates A10 and A12. Paper covers 30 countries, 1994–2023, with roughly 10 bp/day inside versus about zero outside; claimed 0.45% monthly US alpha unverified (detail §Details).

**2. Original claim and local evidence.** Preliminary 1 bp/side, cash 0, tax unreported: 2021-02-01–2026-04-30 strategy Sharpe 0.26, CAGR 2.1%, drawdown −20.7% versus SPY 0.91, 15.1%, −24.5%; inside days 3.0 bp/day vs 8.1 outside. 2011-03-01–2026-04-30 strategy 0.70, 6.9%, −20.7% vs SPY 0.84, 13.8%, −33.7%. This is a screen, not a required-check or registered-test failure.

**3. What has changed.** No identified new evidence overturns this weak screen; allowing bills to earn interest could change the comparison but does not erase it.

**4. Test and use feasibility.** Need point-in-time trading calendar, realistic bill return, fund distributions, close fills, transaction costs and taxable turnover. Broad ETF continuity rather than dead-stock selection dominates.

**5. Windows and prior attempts.** Original and local windows above have been used. Any new historical analysis is exploratory on those dates; prospective sessions start after registration.

**6. Open questions.** Unknown bill-return series and taxes; inspect source artifacts and construct matched after-tax benchmark if renewed investigation is justified.

**Evidence.** [detail](../candidates/turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md); [batch table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control).

Screen evidence: [September 23 output](../allocation/artifacts-2026-09-23-web-batch/sanity_checks_output.txt) and [driver](../allocation/artifacts-2026-09-23-web-batch/sanity_checks.py); [September 28 output](../allocation/artifacts-2026-09-28-web-batch/sanity_checks_output.txt) and [driver](../allocation/artifacts-2026-09-28-web-batch/sanity_checks.py).

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
