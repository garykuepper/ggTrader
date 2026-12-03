# 12. Post-earnings-announcement drift (PEAD), lower-coverage names only — RESOLVED, NO-GO (2026-07-17)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#12-post-earnings-announcement-drift-pead-lower-coverage-names-only--resolved-no-go-2026-07-17).

## Details

- Result as recorded: `research/stock-signals/pead/2026-07-17-pead-nogo.md`. Built as `pead` strategy on a new
yfinance earnings-surprise pipeline (`earnings_surprise_data.py`, 62,552
rows, 949 symbols). Important methodological result, not just a
rejection: an initial long-window (2015-2026) SP500 test looked
genuinely promising, beat SPY (Sharpe 0.93 vs 0.76-0.90), healthy WFE
(1.01), low regime-halt (20%), moderate 0.422 correlation to the deployed
core. A matched-window retest (2021-2026, the deployed blend's own
validation window) and 4-sleeve blend test overturned it: standalone edge
evaporates (Sharpe 0.58, tied with SPY) and adding it to the deployed
blend makes it worse (Sharpe 1.14→1.06, MaxDD -5.39%→-6.51%). Russell 2000
(the "lower-coverage" test the candidate itself calls for) also only tied
SPY with a much higher regime-halt rate (60%), contrary to the
literature's expectation. Confirms: never trust a standalone "beats SPY"
result without a matched-window retest against the deployed blend's exact
eval window.
- Terms: Sharpe is return relative to volatility. WFE is walk-forward efficiency. MaxDD is maximum drawdown, the largest peak-to-trough loss.
- Overlap: Post-earnings-announcement drift (PEAD) is internal Rank 2 in [`RESEARCH_SNAPSHOT.md` §6](../RESEARCH_SNAPSHOT.md#6-internally-derived-candidate-ideas). This entry includes more detail and citations. The internal item does not include the 2022/2025 evidence on fading large-cap returns. Check this version first.
- Mechanism: After the earnings release, rank surprises by the difference between actual earnings per share (EPS) and the consensus estimate.
  - Buy strong positive surprises and avoid or short strong negative ones. Hold for several weeks.
  - Restrict the rule to smaller and midsize companies with lower analyst coverage. The proposed universe excludes already-traded liquid large caps.
- Sources: Recent studies strongly disagree on whether the effect persists in large, liquid U.S. stocks.
  - Martineau's "Rest in Peace PEAD" (2022) argues the effect vanished in non-microcap U.S. stocks by 2006. The proposed explanations are decimalization and faster electronic arbitrage.
  - A 2025 replication by Subrahmanyam, covered by UCLA Anderson Review, uses data from 2001 to 2024. Results depend strongly on whether microcaps are included. The effect is much weaker or absent without them.
  - A 2024 NBER paper links the strength of PEAD to retail contrarian-trading intensity.
  - Lan, Xie, Mi and Zhang (2023–24) propose refined surprise measures with continued profitability. Their research focuses on China.
- Data requirements: Free or cheap data are available from Financial Modeling Prep and the Zacks free tier.
- Priority: The idea ranked mid-list because the strongest evidence says the effect may have vanished in the liquid large and midsize U.S. stocks already traded here.
  - The original proposal called for a skeptical test, probably worthwhile only with smaller companies or companies with lower coverage.
- Study report: [Post-earnings-announcement drift test](../stock-signals/pead/2026-07-17-pead-nogo.md).

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Keep this study parked under the owner direction; any later distinct hypothesis needs verified point-in-time surprise and analyst-coverage data.

**Priority rationale.** The matched-date result tied SPY on Sharpe and the blend risk worsened, despite a stronger long-window result.

**1. What it is and what it is for.** Buy positive earnings surprises for weeks, especially low-coverage names; related to #2 revisions. [Study](../stock-signals/pead/2026-07-17-pead-nogo.md#2-quantitative-performance-context) reports start 2015-06-01 with end reported only as 2026-07: SP500 Sharpe 0.93 vs SPY 0.76–0.90, gate 31/40, halt 20%; Russell 2000 Sharpe 0.77, tied SPY 0.77, gate 26/40 with halt 60%. On 2021-01-31–2026-04-30 SP500 Sharpe 0.58 tied SPY, CAGR 12.3% vs 13.0%, drawdown −21.7% vs −22.1%, gate 11/17; at 1.0 leverage blend Sharpe 1.14 to 1.06, CAGR 9.92% to 10.18%, drawdown −5.39% to −6.51%. Long-run exact end, costs and taxes unknown. Russell index membership is not proof of low analyst coverage.

**2. Original claim and local evidence.** The cited literature proposes drift after earnings surprises, especially among lower-coverage stocks, but the local test did not apply a low-coverage filter. The long S&P 500 run reported CAGR 16.4% and drawdown −27.8% (Sharpe 0.93); the partial roughly 200-name Russell subset reported CAGR 15.5%, drawdown −32.7% (Sharpe 0.77) and a regime halt in 60% of folds. On matched S&P dates, Sharpe was 0.58 vs SPY 0.58, CAGR 12.3% vs 13.0%, drawdown −21.7% vs −22.1%, and the blend worsened at 1.0 leverage. Reported long window is 2015-06–2026-07; exact day endpoints and costs/taxes are unknown. The Russell result does not establish a low-coverage effect. [Study §§1–2](../stock-signals/pead/2026-07-17-pead-nogo.md#2-quantitative-performance-context).

**3. What has changed.** Later combined prices may address some survivorship concerns but not vintage earnings or coverage; it does not overturn the verdict. **4. Test and use feasibility.** Verify release time and surprise vintage, historical analyst coverage, identity, dead stocks and payouts, executions and after-tax costs. **5. Windows and prior attempts.** Long and matched windows used; source replication 2001–2024 per [detail](post-earnings-announcement-drift-pead-lower-coverage-names-only.md#details), exact endpoints unknown. New scoring requires post-registration sessions. **6. Open questions.** Define surprise and low-coverage threshold; investigate dated availability and raw provenance first.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-stocks-pead) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register additionally flags a day shift of unknown impact. The [event-timing audit](../audits/event-timing/2026-10-21-event-timing-audit.md#post-earnings-announcement-drift-pead) documents date-only earnings records and unverified surprise provenance. Its [decision](../audits/event-timing/2026-10-23-event-timing-audit-decision.md) leaves feasibility unresolved; the related insider [timestamp amendment](../audits/event-timing/2026-10-23-insider-acceptance-time-amendment.md) remains draft. The owner has parked both studies in [next steps](../../docs/next_steps.md#later).

**Evidence.**

- [Study](../stock-signals/pead/2026-07-17-pead-nogo.md#2-quantitative-performance-context)
- [detail](post-earnings-announcement-drift-pead-lower-coverage-names-only.md#details)
- [verdict register](../VERDICT_REGISTER.md#study-stocks-pead)
- [event-timing audit](../audits/event-timing/2026-10-21-event-timing-audit.md#post-earnings-announcement-drift-pead)
- [decision](../audits/event-timing/2026-10-23-event-timing-audit-decision.md)
- [timestamp amendment](../audits/event-timing/2026-10-23-insider-acceptance-time-amendment.md)
- [next steps](../../docs/next_steps.md#later)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
