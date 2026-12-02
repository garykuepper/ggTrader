# C4. Post-publication, exposure-adjusted harness for calendar sleeves

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c4-post-publication-exposure-adjusted-harness-for-calendar-sleeves).

## Details

- Mechanism: Judge calendar and event sleeves (A10–A12, A14) by their contribution to total-account Sharpe and drawdown, and by performance after each paper's sample end.
  - Terms: Sharpe is return relative to volatility. Drawdown is the drop from a previous peak.
  - Freeze the rule before reviewing the holdout, the data reserved for testing. Report return per day invested.
- Sources: Verified evidence of effects weakening comes from Kurov et al. (2021), Uppal, Cederburg et al. (2020) and the month-end shift from Allocate Smartly.
- How it differs from what's already been tried: The method makes the lab's lesson about comparisons on the same dates a standing requirement.
- Addition (batch 2026-09-28): a cheap pre-screen before any walk-forward run. A small SPY-funded sleeve raises book Sharpe only if its Sharpe exceeds the correlation of the sleeve with SPY times SPY's Sharpe. This is the standard mean-variance condition, and the report cited no source.

## Original status

Status: untriaged; adopt as the success criteria in any
A10–A12 brief. *Addition (batch 2026-09-28):* a cheap pre-screen
before any WFO. A small SPY-funded sleeve raises book Sharpe only if its
Sharpe exceeds ρ(sleeve, SPY) × SPY's Sharpe. This is the standard
mean-variance condition; the report cited no source.

## Candidate audit 2026-12-02

- Type: method
- Priority: medium
- Disposition: method to apply elsewhere
- Next action: Add exposure-matched, after-tax and post-publication comparisons to any A10–A12 or A14 study brief.

**Priority rationale.** Medium priority because it is a reusable, low-build evaluation discipline.

**1. What it is and what it is for.** Method: evaluate calendar/event sleeves by incremental whole-account value, exposure and post-publication data; linked A10–A12 and A14. [post-publication-exposure-adjusted-harness-for-calendar-sleeves.md](post-publication-exposure-adjusted-harness-for-calendar-sleeves.md), Details.

**2. Original claim and local evidence.** Fact: local card cites Kurov et al. (2021), Uppal/Cederburg et al. (2020) and Allocate Smartly for weakening effects, but supplies no own method result or source samples. Its correlation-times-Sharpe screening formula lacks an attributed source; treat it as a conditional diagnostic, not a universal pass/fail rule. Inspect cited papers for assumptions.

**3. What has changed.** Inference: same-date account comparisons and a reserved later period improve interpretation; this does not erase previous verdicts.

**4. Test and use feasibility.** Feasibility: establish publication date separately from paper sample end, and exact event availability, execution time, invested exposure, costs and taxes. Include SPY and cash or funding comparator with matching dates, and dead securities if stock selection enters. Verify accessible histories.

**5. Windows and prior attempts.** A10 configured 2021-01-31–2026-04-30; scored 2021-02-01–2026-04-30. Its 80/20 SPY/IEF overlay at 1 bp per side returned 14.6% CAGR versus SPY 14.7%, with drawdown −24.9% versus −24.5%. The overlay Sharpe was 0.909 versus 0.896; its drawdown was worse, failing the historical overlay check. At 3 bp per side, the standalone sleeve passed with Sharpe 0.78, while the overlay returned 14.4% CAGR, Sharpe 0.898 and drawdown −25.0%, failing the drawdown condition of the historical robustness check. Its WFO scored 2022-01-31–2026-04-30, 5 bp/side slippage and zero fees: 3.1% versus 13.2% CAGR, Sharpe 0.61 versus 0.79, and drawdown −7.4% versus −22.1%. It passed 13/17 gates but the most frequent winner appeared only 5/17 folds; it halted in folds 8–12 and failed historical criteria 3, 4 and 5. The WFO failed the historical stability and no-halt check: the winner appeared in only 5 of 17 folds, below the required 8 of 17 and the circuit breaker halted folds 8–12. The source reconstruction scored 2011-01-03–2018-12-31 (paper in-sample); the report calls 2019-01-02–2021-01-29 post-publication, but it is post-sample and straddles the first public posting: [Hartley and Schwarz on SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3440417) lists 2019-08-22 as the posting date and 2019-11-22 as the manuscript date. Tax treatment is unknown, so these are not after-tax comparisons. Sources: [2026-09-24-month-end-treasury-sleeve-nogo.md](../allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md), §§1–2 and [_month_end_treasury_results.json](../allocation/month-end-treasury/_month_end_treasury_results.json), meta, primary, portfolio, wfo and verdict. Verify the remaining source papers’ samples and publication dates; later data is not automatically untouched. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: cash yield, exposure-matching, exact publication dates, covariance assumption and account constraints; resolve in each candidate brief. Medium priority because it is a reusable, low-build evaluation discipline.

**Evidence.** Related candidates: [A10](month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md), [A11](pre-treasury-refunding-announcement-long-tlt.md), [A12](month-end-equity-vs-bond-rebalancing-flow-tilt-spy-ief.md), [A14](turn-of-month-equity-t-bill-rotation-institutional-rebalancing.md). The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
