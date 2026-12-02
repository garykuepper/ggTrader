# B9. Bitcoin/equity shared-risk budget *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b9-bitcoinequity-shared-risk-budget-crypto--see-scope-note).

## Details

- Mechanism: If Bitcoin's rolling equity beta is high, treat BTC and SPY as a single source of risk. Rolling equity beta is sensitivity to stock returns measured over a recent window.
  - Do not give the pair credit for diversification in that case.
- Sources: Alejandro H. Drexler, Andre Guettler and Angela Sun, "Crypto Is Coming of Age: The Case of Bitcoin's Rising Beta," Chicago Fed WP 2026-16 (August 2026).
- Result as recorded: verified. Equity beta rises and becomes significant around
  2020.
- Why it's plausible: The rule addresses the risk of assuming diversification when the two holdings have a shared source of risk.
- How it differs from what's already been tried: The rule controls risk and does not aim to earn excess return.
- Data requirements: Free.
- Evidence status: Working paper.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; only relevant if a BTC sleeve exists.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: If the owner reopens crypto and a Bitcoin sleeve exists, specify the shared-risk budget and verify matched daily data and timestamps.

**Priority rationale.** Potentially useful portfolio risk control, but no sleeve exists in the scope and a usable rule is unspecified.

**1. What it is and what it is for.** Treat BTC and SPY as one risk source when rolling BTC sensitivity to equity is high; related to C10's BTC/SPY allocation and A16 BTC momentum.
**2. Original claim and local evidence.** The card records Drexler, Guettler and Sun, Chicago Fed WP 2026-16, as finding rising, significant equity beta around 2020; that is a mechanism, not a test of this overlay. Local result, same-date SPY comparison, costs, taxes, drawdown, failed checks and halts are not stated.
**3. What has changed.** The claimed rising beta informs a possible risk constraint; it does not overturn any historic verdict or establish an allocation improvement.
**4. Test and use feasibility.** Free data are asserted; exact availability, date alignment of 24-hour BTC and SPY, decision/execution timing, exposures, costs, taxes and matching SPY return/drawdown are unverified. Obtain timestamped bars and define fill and tax assumptions before an authorized study. Dead-stock coverage is not relevant to a BTC/SPY-only allocation.
**5. Windows and prior attempts.** Paper's exact sample and any local related evaluation windows are unknown; read paper and related raw artifacts. Fresh dates cannot be identified without that inventory. Only sessions after registration count prospectively.
**6. Open questions.** Choose beta lookback, threshold, risk budget, rebalance cadence and allocation response in a proposed brief; verify source sample and data timestamps before identifying a holdout.
**Evidence.** [bitcoin-equity-shared-risk-budget-crypto.md](bitcoin-equity-shared-risk-budget-crypto.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), B9 and C10 cards; [next_steps.md](../../docs/next_steps.md), owner decisions.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.
