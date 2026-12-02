# B10. Extreme-greed Bitcoin de-risking *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b10-extreme-greed-bitcoin-de-risking-crypto--see-scope-note).

## Details

- Mechanism: Reduce an existing long Bitcoin (BTC) holding after the Fear & Greed index reaches "Extreme Greed."
  - The paper tests short sales of spot-Bitcoin exchange-traded funds. Reducing a long position is an untested adaptation.
- Sources: Olena Onishchenko, "Betting Against Bitcoin: Evidence from Spot Bitcoin ETFs," Journal of Behavioral and Experimental Finance 50, 101191 (2026).
- Result as recorded: verified: 0.24% 5-day abnormal return (12.10% annualized,
  gross, before borrow costs). Short sample, since spot ETFs only launched
  in Jan 2024.
- Terms: Abnormal return is return above the expected return used for comparison. Annualized means expressed on a yearly basis.
- The report cites contradictory Fear & Greed evidence from 2026.
- Data requirements: Free data from the alternative.me index.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: If crypto is reopened, verify the index's point-in-time history and original paper's sample and exit rule before defining a trim.

**Priority rationale.** Short and contradictory evidence and an incomplete adaptation make this less promising than a well-specified risk question.

**1. What it is and what it is for.** Cut a long BTC allocation when alternative.me indicates extreme greed; related to B14's carry and B15's stablecoin trim.
**2. Original claim and local evidence.** The card records Onishchenko (2026): five-day abnormal return 0.24%, annualized 12.10%, gross before borrow costs, for short spot BTC ETFs, not the proposed long-position trim. It notes contradictory evidence and sample beginning no earlier than January 2024. Actual endpoints and direction/context of abnormal return need primary-paper verification. Local matching after-tax SPY returns, drawdown, checks and halts are not stated.
**3. What has changed.** The short-sale result is a hypothesis generator only; it does not validate the proposed long trim or overturn a prior conclusion.
**4. Test and use feasibility.** Free index availability is asserted, but historical vintages, publication time, revisions and trading execution are unknown; inspect the provider and archive. Estimate spot or ETF spreads and taxes; compare return and drawdown with static BTC and SPY on identical dates. No stock-selection dead-stock universe is involved.
**5. Windows and prior attempts.** Spot ETF history begins January 2024; the exact source sample and prior local windows need retrieval. Fresh history cannot yet be named; prospective scoring begins only after registration.
**6. Open questions.** Establish numeric threshold, cut size, exit and cooldown in a brief, then verify index availability and source endpoints.
**Evidence.** [extreme-greed-bitcoin-de-risking-crypto.md](extreme-greed-bitcoin-de-risking-crypto.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), B10 card; [next_steps.md](../../docs/next_steps.md), owner decisions.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.
