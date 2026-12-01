# 1. Insider cluster-buying signal (SEC Form 4) — RESOLVED, NO-GO (2026-07-19)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#1-insider-cluster-buying-signal-sec-form-4--resolved-no-go-2026-07-19).

## Details

- Result as recorded: `research/stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md`. The highest-effort
candidate built this session, full SEC EDGAR Form 4 pipeline
(`form4_data.py`), 833,158 transaction rows across 764 SP500 symbols since
2015, ~24-hour rate-limited backfill. Initial long-window SP500 test
looked distinctive (Sharpe 0.76 near-tied SPY, shallowest drawdown and
lowest core-correlation of any candidate this session at 0.382), but
following the process lesson from PEAD's closure, a matched-window retest
against the deployed blend's own 2021-2026 validation window showed real
underperformance (Sharpe 0.39 vs SPY 0.58), and a 4-sleeve blend test
confirmed no improvement (Sharpe 1.14→1.12, MaxDD -5.39%→-5.45%). Third
diversification-sleeve candidate rejected this way this session (after
`idio_vol` and `pead`), moderate-to-low core-correlation alone hasn't
been sufficient in any case tested so far. `form4_data.py` and the
833,158-row backfill remain reusable for any future insider-transaction
work (e.g. parked candidate #6).
- Terms: Sharpe is return relative to volatility. MaxDD is maximum drawdown, the largest peak-to-trough loss.
- Mechanism: Buy a basket when 3+ distinct insiders make open-market purchases, reported under code "P", within about 2 weeks. Eligible insiders are officers, directors and holders of 10%+.
  - Exclude 10b5-1 transactions, option exercises and grants.
  - Hold the basket for 6 months to a year.
- Sources: Cohen, Malloy and Pomorski, "Decoding Inside Information" (JF 2012). The authors distinguish routine and opportunistic trades. The excess return is concentrated in opportunistic trades.
- Data requirements: Free EDGAR Form 4 XML is available since about 2003. OpenInsider or secform4.com can support prototyping.
- How it differs from what's already been tried: The signal tracks corporate-insider intent. It does not use stock prices or volume and would be an independent component of the existing ensemble.
- Study report: [Insider cluster-buying test](../stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md).
