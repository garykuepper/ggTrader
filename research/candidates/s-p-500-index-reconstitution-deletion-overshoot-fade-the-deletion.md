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
