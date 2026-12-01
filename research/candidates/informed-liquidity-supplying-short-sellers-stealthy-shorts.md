# 5. Informed liquidity-supplying short sellers ("stealthy shorts") — RESOLVED, NO-GO (2026-07-19)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#5-informed-liquidity-supplying-short-sellers-stealthy-shorts--resolved-no-go-2026-07-19).

## Details

- Result as recorded: `research/stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md`. Built as
`short_volume_ratio`, the free-data-only cut (plain trailing short-volume
ratio, no liquidity-demand/supply decomposition; that needs
transaction-level tick data this project doesn't have). New FINRA daily
short-volume pipeline (`short_volume_data.py`, different dataset than
short_interest_data.py's bi-monthly one; verified CDN retention starts
2018-08-01). 1,189,652 rows backfilled. WFO (SP500, 27 folds): OOS Sharpe
0.21 vs SPY 0.72, gate pass 16/27 (59%), regime halt 20/27 (74%,
persistent), a market-neutral book with shallow drawdown but near-zero
return, consistent with the construction working mechanically but not
capturing a differentiating signal at this fidelity. No matched-window
follow-up needed (never showed standalone promise). `short_volume_data.py`
and the backfill remain reusable for future daily-short-volume research.
- Terms: WFO is walk-forward optimization. OOS is out of sample. Sharpe is return relative to volatility.
- Mechanism: Use standard trade classification to separate short sales that demand liquidity from short sales that supply it.
  - Short the fifth of stocks with the highest passive short volume and buy the fifth with the lowest. Hold for about a month.
- Sources: Goyal, Reed, Smajlbegovic and Soebhag, "Stealthy Shorts: Informed Liquidity Supply" (JFE Vol. 172, October 2025). The paper was verified as real and recent.
  - The publisher abstract confirms that informed shorts supply liquidity. The paper's finding does not classify them as liquidity demanders.
  - The original submission's "38bps over 21 days" figure could not be independently verified and remains unconfirmed.
- Data requirements: FINRA daily aggregate short volume is free. To distinguish trades that demand liquidity from those that supply it, the paper uses institutional trade-level data from Cboe, Nasdaq and NYSE. Those data are unavailable in a retail setup.
  - A free approximation compares short volume with a stock's intraday range or its deviation from the volume-weighted average price (VWAP). The approximation is noisier than the paper's trade-level measure.
- How it differs from what's already been tried: [Candidate #3](../WEB_RESEARCH_CANDIDATES.md#3-hard-to-borrow--short-interest-signal--resolved-no-go-2026-07-17-free-data-cut) uses the cost and scarcity of borrowed stock in the stock-loan market. This candidate uses how each short sale is executed.
- Study report: [Free-data short-volume ratio test](../stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md).
