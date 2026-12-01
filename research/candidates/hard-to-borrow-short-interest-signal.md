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
- Sources: Verdad Capital's "Costly Shorts" (2024) is the primary source. The study by Asquith, Pathak and Ritter (JFE 2005) is real but narrower than often summarized. The authors use short interest and institutional ownership. Their test does not directly use borrow fees or utilization, the share of available stock already on loan. Only the equal-weighted result shows the headline underperformance of two hundred fifteen basis points per month. The value-weighted underperformance of thirty-nine basis points per month is statistically insignificant. The effect is concentrated in small and illiquid stocks, which limits what the paper says about large and midsize companies.
- Terms: Short interest is the number of shares sold short and still outstanding. Equal weighting counts each stock the same. Value weighting gives larger companies more weight.
- Data: The Financial Industry Regulatory Authority (FINRA) supplies free short-interest data twice a month. The low-frequency data are the feasible first version. Real-time borrow fees and utilization require paid feeds such as Ortex or IHS Markit. Check the feasibility of the paid feed before any engineering work on that version.
- Study report: [Free-data short-interest test](../stock-signals/short-interest/2026-07-17-short-interest-nogo.md).
