# 3. Hard-to-borrow / short-interest signal — RESOLVED, NO-GO (2026-07-17, free-data cut)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#3-hard-to-borrow--short-interest-signal--resolved-no-go-2026-07-17-free-data-cut).

## Details

- Result as recorded: `research/stock-signals/short-interest/2026-07-17-short-interest-nogo.md`. Built as `short_interest`
strategy on a new FINRA consolidated-short-interest data pipeline
(`src/ggTrader/lab/short_interest_data.py`, 86,793-row backfill, 150
settlement dates 2020-04 through present). WFO (SP500, 20 folds): OOS
Sharpe 0.27 vs SPY 0.61, WFE 0.11 (below the 0.50 floor), regime-halt 16/20
folds, a noise/overfitting rejection, consistent with the
value-weighted-insignificance caveat already flagged below. The paid
cost-to-borrow/utilization version remains untested (feasibility risk, not
attempted). Notable reusable infrastructure: `discover_settlement_dates()`
corrects a real bug where guessing FINRA's settlement-date calendar (15th/
month-end) silently missed 47% of real cycles (dates shift to the nearest
business day around weekends/holidays), use it for any future FINRA
short-interest work rather than re-deriving dates from a calendar rule.
- Terms: WFO is walk-forward optimization. OOS is out of sample. Sharpe is return relative to volatility. WFE is walk-forward efficiency, how much of the tuning-period result survives on held-out data.
- Mechanism: Underweight, avoid or short stocks as they become hard to borrow and their borrowing fees rise. To short a stock is to sell borrowed shares.
- Sources: Verdad Capital's "Costly Shorts" (2024) is the primary source. The study by Asquith, Pathak and Ritter (JFE 2005) is real but narrower than often summarized. The authors use short interest and institutional ownership. Their test does not directly use borrow fees or utilization, the share of available stock already on loan. Only the equal-weighted result shows the headline underperformance of 215 basis points per month. The value-weighted underperformance of 39 basis points per month is statistically insignificant. The effect is concentrated in small and illiquid stocks, which limits what the paper says about large and midsize companies.
- Terms: Short interest is the number of shares sold short and still outstanding. Equal weighting counts each stock the same. Value weighting gives larger companies more weight.
- Data: The Financial Industry Regulatory Authority (FINRA) supplies free short-interest data twice a month. The low-frequency data are the feasible first version. Real-time borrow fees and utilization require paid feeds such as Ortex or IHS Markit. Check the feasibility of the paid feed before any engineering work on that version.
- Study report: [Free-data short-interest test](../stock-signals/short-interest/2026-07-17-short-interest-nogo.md).
## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Preserve the free-proxy verdict and check free, point-in-time borrow-fee availability before proposing a distinct version.

**Priority rationale.** The tested free proxy failed heavily; the true fee signal remains untested and availability uncertain.

**1. What it is and what it is for.** Avoid or short hard-to-borrow stocks; free FINRA days-to-cover proxy differs from the actual fee and utilization hypothesis and from #5 execution flow. [Study sections 1–2](../stock-signals/short-interest/2026-07-17-short-interest-nogo.md#2-quantitative-performance-context) reports 2020-07-01 to an unestablished end: Sharpe 0.27 vs SPY 0.61, CAGR 3.8% vs 13.0%, drawdown −27.1% vs −24.5%; 15/20 gate passes, efficiency 0.11 and halt 16/20. End date, costs and taxes need original records.

**2. Original claim and local evidence.** Asquith, Pathak and Ritter compare stocks jointly in the highest 1% of short-interest ratios and lowest third of institutional ownership, with 1988–2002 data; they report 215 basis points per month of equal-weighted underperformance, while the 39-basis-point value-weighted result is statistically insignificant. This is not a direct test of borrow fees. The separate local FINRA days-to-cover proxy test underperformed SPY: from 2020-07-01 to an unestablished end, Sharpe was 0.27 vs 0.61, CAGR 3.8% vs 13.0%, and drawdown −27.1% vs −24.5%; 15/20 gates passed, walk-forward efficiency was 0.11 and 16/20 folds halted. Exact end date, costs and taxes remain unknown. [Original paper abstract](https://site.warrington.ufl.edu/ritter/files/2015/04/Short-interest-institutional-ownership-and-stock-returns-2005-08.pdf#page=1); [local study](../stock-signals/short-interest/2026-07-17-short-interest-nogo.md#2-quantitative-performance-context).

**3. What has changed.** This failure does not test actual borrow fees. **4. Test and use feasibility.** FINRA backfill starts 2020-04-15; the tested bottom-quintile days-to-cover trend was long/avoidance, not shorting. Discovery corrected a calendar shortcut that missed 71 of 151 settlement dates. The study assumed a conservative 15-day publication lag; verify actual timestamps, identity, delisted coverage, execution, shorts/borrow fees and taxes. **5. Windows and prior attempts.** The local window starts 2020-07-01; its exact end is unknown. The paper sample spans July 1988–December 2002 ([Table 5](https://site.warrington.ufl.edu/ritter/files/2015/04/Short-interest-institutional-ownership-and-stock-returns-2005-08.pdf#page=21)); new historical cuts are exploratory. **6. Open questions.** Determine free timestamped fee coverage and borrowability; specify avoidance vs shorting and trading implementation before any new test.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-stocks-short-interest) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register additionally flags a day shift of unknown impact and partial code verification; formal power is unknown.

**Evidence.**

- [Study sections 1–2](../stock-signals/short-interest/2026-07-17-short-interest-nogo.md#2-quantitative-performance-context)
- [Original paper abstract](https://site.warrington.ufl.edu/ritter/files/2015/04/Short-interest-institutional-ownership-and-stock-returns-2005-08.pdf#page=1)
- [Table 5](https://site.warrington.ufl.edu/ritter/files/2015/04/Short-interest-institutional-ownership-and-stock-returns-2005-08.pdf#page=21)
- [verdict register](../VERDICT_REGISTER.md#study-stocks-short-interest)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
