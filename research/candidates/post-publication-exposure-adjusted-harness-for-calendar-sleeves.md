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
