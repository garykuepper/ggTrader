# 9. Congressional (STOCK Act) trade disclosures — RESOLVED, NO-GO (2026-07-19)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#9-congressional-stock-act-trade-disclosures--resolved-no-go-2026-07-19).

## Details

- Result as recorded: `research/stock-signals/congress-trades/2026-07-19-congress-trades-nogo.md`. Built House-only
(Senate's efdsearch.senate.gov needs a stateful CSRF session, not
attempted), `house_ptr_data.py`, 41,443 rows across 7,578 PTR filings
2015-2026. This was the strongest long-window standalone result of the
entire session (OOS Sharpe 0.89 vs SPY 0.77, gate pass 34/40 = 85%,
stability 13/40 = 33%, all highest seen), but per the discipline
established by `pead` and confirmed by `insider_cluster_buy`, a
matched-window retest and blend test both overturned it: standalone
Sharpe fell to 0.36 vs SPY 0.58, and the 4-sleeve blend showed the worst
degradation of any diversification candidate this session (Sharpe
1.14→1.04). Third consecutive candidate to fail this exact way; the
eval-window-drift pattern is now a standing expectation, not a caveat.
`house_ptr_data.py` and the backfill remain reusable for any future
congressional-disclosure research (including a Senate extension).
- Terms: OOS is out of sample. Sharpe is return relative to volatility.
- Mechanism: Track disclosures under the 2012 STOCK Act, which has a 45-day disclosure window. Mirror members' purchases. An optional weight favors trades in sectors relevant to a member's committee assignments.
- Sources: Evidence is mixed after the Act. The evidence is weaker for copying all trades than the original framing suggests.
  - Pre-Act studies (Ziobrowski et al. 2004/2011) found large outperformance. Eggers and Hainmueller (2013) found no significant effect in portfolio-level returns.
  - Huang and Xuan found that the informational edge essentially disappeared after the Act.
  - A ScienceDirect study found slight underperformance against a comparable index before trading costs.
  - Some post-Act studies (Hanousek et al. 2023 and a 2025 study summarized by CEPR) still find about 5% abnormal returns. The returns are concentrated among committee leaders who trade in sectors tied to their power. The evidence suggests any edge is concentrated in specific informed subgroups and does not extend across the full disclosure feed.
- Data requirements: Free sources include Quiver Quantitative and Capitol Trades.
- Next: If tested again, use trades tied to committee assignments or leadership. Do not use the full feed.
- Study report: [Congressional trade disclosures test](../stock-signals/congress-trades/2026-07-19-congress-trades-nogo.md).

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Investigate dated committee-leadership and sector mappings for a distinct, pre-specified subgroup without reusing the full-feed verdict as its evidence.

**Priority rationale.** Subgroup disclosures may be informative, but the broad tested feed failed on matched dates and the subgroup requires new data.

**1. What it is and what it is for.** Copy disclosed House purchases, with possible committee-sector relevance; #1 similarly uses public filings. [Study sections 1–2](../stock-signals/congress-trades/2026-07-19-congress-trades-nogo.md#2-quantitative-performance-context) reports 2015-06–2026-07 Sharpe 0.89 vs SPY 0.77, gate 34/40, stability 13/40; matched 2021-01–2026-04 Sharpe 0.36 vs 0.58, CAGR 6.1% vs 13.0%, drawdown −20.0% vs −22.1%, stability 1/17. Blend at maximum leverage 1.0 Sharpe fell 1.14 to 1.04, CAGR 9.92% to 9.03%, and drawdown −5.39% to −5.43%. Exact day endpoints, costs and taxes unknown; find run files.

**2. Original claim and local evidence.** The House-only local strategy's long-window Sharpe was 0.89, CAGR 12.7% and maximum drawdown −23.6% for 2015-06–2026-07; the matching long-window SPY CAGR and drawdown were not reported in the reviewed result. On 2021-01–2026-04 it had Sharpe 0.36 vs SPY 0.58, CAGR 6.1% vs 13.0%, drawdown −20.0% vs −22.1%; matched walk-forward efficiency was 0.93. The 1.0-leverage blend Sharpe fell from 1.14 to 1.04. These are reported month windows, not exact day endpoints; costs and taxes are unverified. [Study §§1–2](../stock-signals/congress-trades/2026-07-19-congress-trades-nogo.md#2-quantitative-performance-context).

**3. What has changed.** Literature suggests a narrower subgroup, an inference requiring distinct evidence; failure of the broad House rule remains. **4. Test and use feasibility.** House data cover filings 2015–2026; Senate was not attempted. Verify disclosure time (not transaction time), identity, committees as of date, surviving and dead stocks, execution, costs and taxes. **5. Windows and prior attempts.** Both reported windows used; paper sample dates unknown, inspect primary studies. A historical subgroup screen is exploratory; forward sessions start after registration. **6. Open questions.** Define leadership, sector link, disclosure lag and matching rules; investigate data coverage before test specification.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-stocks-congress-trades) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register additionally flags a day shift of unknown impact. The [dated database inventory](../../docs/archive/database-inventory-2026-11-23.md) records an impossible year 3031 in the House table. Filter impossible dates before calculating date minima or maxima; do not assume disclosure was available on the transaction date. The register leaves statistical power unknown.

**Evidence.**

- [Study sections 1–2](../stock-signals/congress-trades/2026-07-19-congress-trades-nogo.md#2-quantitative-performance-context)
- [verdict register](../VERDICT_REGISTER.md#study-stocks-congress-trades)
- [dated database inventory](../../docs/archive/database-inventory-2026-11-23.md)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
