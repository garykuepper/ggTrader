# C7. Slow-signal, large-tick prior for any trend or timing idea

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c7-slow-signal-large-tick-prior-for-any-trend-or-timing-idea).

## Details

- Mechanism: Prefer slow signals. Reject fast trend or timing signals on equity indices and currencies unless the evidence is exceptional. Fast means days to weeks.
- Sources: Kurth, Eisler, Rej & Bouchaud, arXiv 2607.01550 (2026). The citation was verified.
- Result as recorded: After
2008, trend P&L "collapsed on small-tick contracts across all signal
horizons" and stayed intact on large-tick ones; fast signals were hit
hardest.
- Terms: P&L is profit and loss. Tick size is the minimum allowed price increment for a contract.
- Why it's plausible: The difference across contracts and signal horizons offers a structural explanation for the failures of strategies built from groups of fast technical signals in §4.

## Original status

Status: untriaged; method; apply
in the brief for §6 Tier 1 #1.

## Candidate audit 2026-12-02

- Type: method
- Priority: medium
- Disposition: method to apply elsewhere
- Next action: Include the futures-to-ETF transfer limitation and slow-signal baseline in any cross-asset trend brief.

**Priority rationale.** Medium priority because this inexpensive prior can inform multiple briefs.

**1. What it is and what it is for.** Method: a research prior for trend/timing, linked to the cross-asset sleeve. [slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md](slow-signal-large-tick-prior-for-any-trend-or-timing-idea.md), Details.

**2. Original claim and local evidence.** Fact: Kurth et al. (2026) is cited for post-2008 small-tick futures trend deterioration, fast signals worst. Local cross-asset brief calls this long/short futures evidence, while the proposed ETF rule is long/flat; it reports exploratory static and trend comparisons, not a held-out verdict. Source: [2026-09-28-cross-asset-sleeve-brief.md](../allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve-brief.md), Source/rationale and Known feasibility notes. Generalizing that result to every ETF or rejecting fast rules categorically is inference, not established fact.

**3. What has changed.** Inference: use slow horizons as a comparator and caution, not a universal prohibition or explanation proven for all local failures.

**4. Test and use feasibility.** Feasibility: check ETF price history and availability, timing, transaction costs, fund distributions and taxes. Signal at close must execute later unless a matching intraday snapshot is available; account for fund closures if relevant.

**5. Windows and prior attempts.** The closed cross-asset report scored the 1x trend arm from 2021-02-01 through 2026-04-30 at 1 bp/side, pre-tax: 13.5% CAGR versus SPY 14.7%, Sharpe 0.980 versus 0.896, drawdown −19.6% versus −24.5%. Its WFO at 1 bp per side and zero fees from 2022-01-31 through 2026-04-30 returned 13.3% versus 13.2%, Sharpe 0.94 versus 0.79 and drawdown −18.5% versus −22.1%; the run passed 14/17 gates, with the most common winner selected in 8/17 folds, but halted in folds 2–8. Historical T-a failed: its static comparison improved Sharpe by 0.007 and drawdown by 1.6 percentage points, below the respective 0.05 or 3-point thresholds; the drawdown alternative also required no Sharpe loss. T-c failed because it required no halt. Tax is not modeled. Source: [2026-09-28-cross-asset-sleeve.md](../allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve.md), §§1–2, and [_cross_asset_sleeve_results.json](../allocation/cross-asset-sleeve/_cross_asset_sleeve_results.json), meta, primary:pinned, wfo and verdict. The frozen trend arm also failed its static comparison; no prior conclusion changes. Paper sample dates and genuinely fresh windows remain unknown; inspect paper and relevant study records. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: applicability to US ETF tick sizes and signal horizon, and exact source samples; read paper and define precommitted tests. Medium priority because this inexpensive prior can inform multiple briefs.

**Evidence.** The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
