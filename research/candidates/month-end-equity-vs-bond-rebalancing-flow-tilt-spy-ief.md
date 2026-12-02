# A12. Month-end equity-vs-bond rebalancing-flow tilt (SPY ↔ IEF)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a12-month-end-equity-vs-bond-rebalancing-flow-tilt-spy--ief).

## Details

- Mechanism: When equities have outperformed bonds so far in the month, funds restoring a 60/40 portfolio must sell equities and buy bonds near month-end. The reverse applies after equity losses.
  - Tilt toward the asset those funds will buy in the last trading days of the month.
  - The paper tests a futures trade with long and short positions. A switch between long positions in SPY and IEF is a close adaptation that the paper did not test.
- Sources: Campbell R. Harvey, Michele G. Mazzoleni and Alessandro Melone, "The Unintended Consequences of Rebalancing," NBER WP 33554 (March 2025, revised January 2026) and SSRN 5122748.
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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Specify the distinct two-way calendar and averaged-threshold rules and reconcile them with A10 before considering a test.

**Priority rationale.** Plausible diversified flow mechanism and positive exploratory screens, but overlapping A10 and no demonstrated after-tax benefit.

**1. What it is and what it is for.** Switch SPY and IEF around rebalancing flows; paper uses long-short futures, while long-only ETF rotation is an adaptation. Related A10, A11, C4 (detail §Details).

**2. Original claim and local evidence.** Paper Sept 1997–Mar 2023 reported 10.20% annual excess return, 9.17% volatility, Sharpe 1.11; this is not ETF after-tax performance. 2026-09-23 local preliminary 1 bp/side, cash 0: 2021-02-01–2026-04-30 Sharpe 0.97, CAGR 15.8%, max drawdown −21.8% vs SPY 0.91, 15.1%, −24.5%; 2011-03-01–2026-04-30 0.91, 14.7%, −33.7% vs 0.84, 13.8%, −33.7%. Tax not reported. The September 23 screen is one-sided: move SPY to IEF for the last four days when SPY beat IEF month-to-date. The September 28 single-band daily screen is also one-sided: move SPY to IEF the day after the synthetic 60/40 equity weight crosses 62%; it is not the calendar screen. On 2021-02-01–2026-04-30 it produced Sharpe 0.94 versus 0.91, CAGR 15.6% versus 15.1%, drawdown −23.0% versus −24.5%, and 0.8% of days in IEF. On 2011-03-01–2026-04-30 it produced Sharpe 0.89 versus 0.84, CAGR 14.7% versus 13.8%, drawdown −33.7% for both, and 1.0% of days in IEF; it is not the paper's averaged thresholds. Neither screen tests the proposed two-way switch. Screens are exploratory, not WFO. A10 report found its different unconditional overlay failed its drawdown criterion; don't conflate constructions.

**3. What has changed.** Corrected paper rule averages 0%–2.5% bands in 0.1% increments; new knowledge supports specification work, not rescoring A10.

**4. Test and use feasibility.** Check adjusted SPY/IEF prices, close timing and actual fill, distributions, taxable switching and costs; compare same-date SPY and static mix. Fund-history continuity matters. Dead-stock selection is not the core issue for this ETF pair.

**5. Windows and prior attempts.** Paper and both local windows above are used; fresh forward sessions begin only after registration.

**6. Open questions.** Unknown: two-way rule and timing, precise averaged signal and paper reproduction, tax assumptions; resolve from source paper and local driver before specifying any test.

**Evidence.** [detail](../candidates/month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md); [batch](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control); [A10 report](../allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md) §5.

Screen evidence: [September 23 output](../allocation/artifacts-2026-09-23-web-batch/sanity_checks_output.txt) and [driver](../allocation/artifacts-2026-09-23-web-batch/sanity_checks.py); [September 28 output](../allocation/artifacts-2026-09-28-web-batch/sanity_checks_output.txt) and [driver](../allocation/artifacts-2026-09-28-web-batch/sanity_checks.py).

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
