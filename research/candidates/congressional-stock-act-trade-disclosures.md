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
