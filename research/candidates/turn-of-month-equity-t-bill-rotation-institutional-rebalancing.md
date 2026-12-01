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
