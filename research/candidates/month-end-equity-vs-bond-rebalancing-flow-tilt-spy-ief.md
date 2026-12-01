# A12. Month-end equity-vs-bond rebalancing-flow tilt (SPY ↔ IEF)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a12-month-end-equity-vs-bond-rebalancing-flow-tilt-spy--ief).

## Details

- Mechanism: When equities have outperformed bonds so far in the month, funds restoring a 60/40 portfolio must sell equities and buy bonds near month-end. The reverse applies after equity losses.
  - Tilt toward the asset those funds will buy in the last trading days of the month.
  - The paper tests a futures trade with long and short positions. A switch between long positions in SPY and IEF is a close adaptation that the paper did not test.
- Sources: Campbell R. Harvey, Michele G. Mazzoleni and Alessandro Melone, “The Unintended Consequences of Rebalancing,” NBER WP 33554 (March 2025, revised January 2026) and SSRN 5122748.
  - Melone's faculty page confirms that the Journal of Finance requested revisions and resubmission.
- Result as recorded: Verified, Table 6: 10.20% a
  year excess return, 9.17% volatility, Sharpe 1.11 (Sept 1997–Mar 2023),
  paying off most in high-VIX periods.
- Terms: Sharpe is return relative to volatility. VIX measures expected stock-market volatility.
- Why it's plausible: Trillions are subject to calendar-driven rebalancing, and there is limited capital available to trade against the flows.
  - The payoff is largest in periods of stress, when an equity-heavy portfolio needs it.
- Data requirements: Free. Both SPY and IEF closes are in `ohlcv`.
- How it differs from what's already been tried: The rule tracks flows between stocks and bonds. It does not use a stock-level signal.
  - Test it with A10 because both rules buy bonds at month-end after equity rallies.
- Evidence status: Working paper under revision and resubmission (R&R).
- Rule correspondence: Close adaptation.
- Implementation class: Retail approximation.
- Validation stage: Literature only.
- Result as recorded: The sanity check showed a mild improvement over
  SPY (0.97 vs 0.91 pinned, 0.91 vs 0.84 long) with drawdown unchanged.
- Terms: Drawdown is the decline from a previous peak. The pinned and long windows are in the [batch table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control).
- Additional source (batch 2026-09-28): The ChatGPT report proposed the paper again as its top pick and added the daily Threshold signal. The daily signal is a distinct rule from the [month-end tilt](../WEB_RESEARCH_CANDIDATES.md#a12-month-end-equity-vs-bond-rebalancing-flow-tilt-spy--ief).
  - Result as recorded: Verified against
    the NBER PDF (w33554): "a one-standard-deviation increase in the Threshold
    (Calendar) signal leads to a decrease in equity returns of approximately
    16 bps (17 bps) and an increase in bond returns of about 4 bps (2 bps)
    over the next trading day," reverting "almost entirely within two weeks."
  - Correction to the report: Equation 2 averages Threshold signals across bands of δ from 0% to 2.5% in 0.1% steps. The rule does not use a single 2 pp trigger.
  - The signal has its strongest predictive power near 2 pp.
  - Terms: The bands are threshold settings. A pp is a percentage point. A bp is a basis point, one hundredth of a percentage point.
  - Result as recorded: Sanity check (a single 2 pp band,
    hold IEF instead of SPY the next day; `artifacts-2026-09-28-web-batch/`):
    Sharpe 0.94 vs SPY 0.91 on the pinned window and 0.89 vs 0.84 on the long
    one. It fires on only ~1% of days, so the effect is too small to judge
    without the averaged signal.

## Original status

Status: untriaged.
