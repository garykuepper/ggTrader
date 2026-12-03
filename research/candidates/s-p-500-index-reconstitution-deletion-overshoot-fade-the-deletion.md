# 13. S&P 500 index-reconstitution deletion overshoot (fade the deletion) — RESOLVED, NO-GO (2026-07-17)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#13-sp-500-index-reconstitution-deletion-overshoot-fade-the-deletion--resolved-no-go-2026-07-17).

## Details

- Result as recorded: `research/stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md`. Zero new data
infrastructure needed, built directly on the already-maintained
point-in-time SP500 membership history
(`ggTrader.data.core.index_constituents`). WFO (SP500, 42 folds): OOS
Sharpe 0.30 vs SPY 0.76, MaxDD -68.7% (worst of any candidate closed
this session, nearly double SPY's own drawdown), gate pass 17/42 (40%),
regime halt 32/42 folds (76%). Likely explanation: many real S&P 500
deletions reflect genuine fundamental deterioration (bankruptcy risk,
earnings collapse), not just mechanical index-committee timing, "buy the
deletion and wait for reversion" buys falling knives as often as
oversold-but-fine names. Also found and fixed a real infrastructure bug
along the way: `simulate_weights` crashed on an all-empty-combo fold
(a scenario only a sparse-event strategy like this one triggers),
fixed with a flat-equity short-circuit, benefits any future sparse-event
strategy in this lab.
- Terms: WFO is walk-forward optimization. OOS is out of sample. Sharpe is return relative to volatility. MaxDD is maximum drawdown, the largest peak-to-trough loss.
- Mechanism: After an S&P 500 or Russell index removal is announced, buy the removed stock shortly after the effective date.
  - The idea assumes that forced sales by index-tracking funds temporarily depress the price and that the price later recovers.
- Sources: A 2025 arXiv paper, "On the Hidden Costs of Passive Investing," reports about 8.8% abnormal returns around index reconstitution for additions from 1990 to 2002. About 4% reversed over the following month.
  - The paper finds the opposite price move for removals. That move also partly reverses.
  - Greenwood and Sammon's HBS working paper, "The Disappearing Index Effect," documents that the effect has weakened over decades and is less reliable in the S&P 500.
  - More S&P 500 additions now come from related indexes. These moves are signaled earlier and their price effects disappear faster.
- Data requirements: Free public reconstitution announcements and standard open, high, low, close and volume (OHLCV) data.
- Priority: Index-deletion fade was more speculative than the other structural ideas because credible studies find that the effect has been shrinking toward zero in the same index already traded here.
- Study report: [Index-deletion overshoot test](../stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md).

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Preserve both the severe drawdown and gross event-study result, and verify end dates and loss assumptions in source artifacts.

**Priority rationale.** The reported losses and unpromising event comparison make repetition low value absent a distinct, supported hypothesis.

**1. What it is and what it is for.** Buy deleted S&P 500 stocks expecting forced-sale reversal, related to #7's demand pressure. [Study](../stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md#2-quantitative-performance-context) reports 2015-01-01 to unknown end: CAGR 6.0% vs SPY 15.2%, Sharpe 0.30 vs 0.76, maximum drawdown −68.7% vs −33.7%, gate 17/42, halt 32/42 and efficiency undefined. The 2026-07-20 addendum reports gross event days 0.084% vs ordinary 0.069%, p=0.72, 6,468 vs 511,897 observations; event-study dates are unknown; it is gross, before trading costs, and tax treatment is unestablished. The distress explanation is plausible, not established causation.

**2. Original claim and local evidence.** The source paper reports a reversal after index removals, but other cited work says index effects have weakened. The local strategy from 2015-01-01 to an unknown end reported CAGR 6.0% vs SPY 15.2%, Sharpe 0.30 vs 0.76, drawdown −68.7% vs −33.7%, 17/42 gates passed and 32/42 folds halted; costs and taxes are unknown. The separate event-study addendum found mean event-day return 0.084% vs 0.069% on ordinary days, a difference of 0.015 percentage points; p=0.72 makes this inconclusive. It is gross, before costs and taxes, and its exact dates are unknown. [Study §§1–2 and Addendum](../stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md#addendum-2026-07-20-event-study-confirms-a-genuine-null-not-a-gate-artifact).

**3. What has changed.** Combined data improves potential dead-stock coverage, but missing delisting payouts and legacy flaws do not automatically reverse this severe finding. **4. Test and use feasibility.** Verify announcement/effective dates, issuer identities, exited/delisted stocks and payouts, realistic execution, costs and taxes; reason-based filters require a dated event source. **5. Windows and prior attempts.** Used test start known, end unknown; paper's addition sample 1990–2002 per [detail](s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md#details); exact endpoints unknown. Future scoring starts after registration. **6. Open questions.** Retrieve provenance, distinguish announcement from effective-date rule and verify payout treatment before deciding whether a different hypothesis merits separate work.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-stocks-index-deletion-fade) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register additionally flags a day shift of unknown impact and partial code verification. The post-hoc gross event comparison is held versus ordinary stock-days, not SPY; its nonsignificant result does not establish a null.

**Evidence.**

- [Study](../stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md#2-quantitative-performance-context)
- [detail](s-p-500-index-reconstitution-deletion-overshoot-fade-the-deletion.md#details)
- [Study §§1–2 and Addendum](../stock-signals/index-deletion/2026-07-17-index-deletion-fade-nogo.md#addendum-2026-07-20-event-study-confirms-a-genuine-null-not-a-gate-artifact)
- [verdict register](../VERDICT_REGISTER.md#study-stocks-index-deletion-fade)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
