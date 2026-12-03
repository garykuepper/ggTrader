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
  - A free approximation compares short volume with a stock's intraday range or its deviation from VWAP. The approximation is noisier than the paper's trade-level measure.
- How it differs from what's already been tried: [Candidate #3](../WEB_RESEARCH_CANDIDATES.md#3-hard-to-borrow--short-interest-signal--resolved-no-go-2026-07-17-free-data-cut) uses the cost and scarcity of borrowed stock in the stock-loan market. This candidate uses how each short sale is executed.
- Study report: [Free-data short-volume ratio test](../stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md).
## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Keep the failed aggregate-volume proxy separate from the paper's trade-classified signal and investigate free classified data only if a credible source appears.

**Priority rationale.** The local proxy failed and the actual execution classification is difficult to obtain.

**1. What it is and what it is for.** The paper ranks liquidity-supplying shorts, distinct from #3 short interest. Local test lacked this classification and used FINRA total short volume, long the low ratio and short the high ratio. [Study](../stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md#2-quantitative-performance-context) reports 2018-09-01 to unestablished end, CAGR 1.1% vs SPY 17.0%, Sharpe 0.21 vs 0.72, drawdown −9.2% vs −33.7%, gate 16/27, halt 20/27, walk-forward efficiency 0.50 and winning parameters selected 15/27 times. Exact end, costs and taxes unknown; inspect run artifacts.

**2. Original claim and local evidence.** Goyal et al.'s August 2024 draft reports a −0.38% six-factor alpha for liquidity-supplying-short quintile 5 minus quintile 1 over 21 trading days in a 2014–2018 sample; this is a risk-adjusted portfolio spread. The earlier source note above records the then-unconfirmed original submission figure; the later independent check of the August draft supports the specific six-factor alpha and horizon described here. The local test used aggregate FINRA short volume as a proxy, not trade-level liquidity classification, and did not beat SPY: from 2018-09-01 to an unestablished end, CAGR was 1.1% vs 17.0%, Sharpe 0.21 vs 0.72, and drawdown −9.2% vs −33.7%; 16/27 gates passed, 20/27 folds halted and walk-forward efficiency was 0.50. Exact local end, costs and taxes remain unknown. [Goyal et al. §3.1, Table 2 Panel B](https://fraconference.com/wp-content/uploads/ninja-forms/2/goyal_2024-08-30_edlwq.pdf#page=14); [local study](../stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md#2-quantitative-performance-context).

**3. What has changed.** Failure is evidence against proxy, not the paper's actual signal. **4. Test and use feasibility.** The necessary trade-level classifications, publication timing, identities, dead-stock coverage, short availability, borrow, spreads and taxable execution remain unverified; FINRA aggregate availability begins 2018-08-01 per [detail](informed-liquidity-supplying-short-sellers-stealthy-shorts.md#details). **5. Windows and prior attempts.** The above historical window is used; [August 2024 conference draft](https://fraconference.com/wp-content/uploads/ninja-forms/2/goyal_2024-08-30_edlwq.pdf#page=14), §3.1 and Table 2 Panel B, reports the 2014–2018 sample and 21-day portfolio spread. The [authors’ replication archive](https://data.mendeley.com/datasets/xg42x53kf6/2) exists; confirm whether restricted underlying trade records are included before asserting they are withheld. Only sessions after registration count prospectively. **6. Open questions.** Determine a valid liquidity classification and data rights; define holding and realistic execution before a separate study.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-short-volume-ratio) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register additionally flags a day shift of unknown impact and partial code verification. Anchor leakage favored the strategy, while the overall contamination has mixed or unknown direction. Its prose-only record does not establish a valid performance inference for the proxy.

**Evidence.**

- [Study](../stock-signals/short-volume/2026-07-19-short-volume-ratio-nogo.md#2-quantitative-performance-context)
- [detail](informed-liquidity-supplying-short-sellers-stealthy-shorts.md#details)
- [August 2024 conference draft, §3.1, Table 2 Panel B](https://fraconference.com/wp-content/uploads/ninja-forms/2/goyal_2024-08-30_edlwq.pdf#page=14)
- [authors’ replication archive](https://data.mendeley.com/datasets/xg42x53kf6/2)
- [verdict register](../VERDICT_REGISTER.md#study-short-volume-ratio)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
