# C11. Point-in-time on-chain series from a local full node (method) *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c11-point-in-time-on-chain-series-from-a-local-full-node-method-crypto).

## Details

- Mechanism: Derive point-in-time Bitcoin metrics from raw chain records. A local full node provides those records.
- Sources: Llanos, "Open Bitcoin Metrics: Verifiable Full-Node-Derived Bitcoin Time Series for Economic Research," arXiv 2607.03124 (July 2026). The citation was verified.
- Data: Daily series cover hashrate, fees, issuance, Bitcoin Days Destroyed, dormancy, liveliness and UTXO age.
  - The code is on GitHub and the data are on Zenodo.
  - Metrics defined from the raw BTC chain avoid the revision problem.
  - Metrics that identify entities, such as exchange flows, still depend on vendor labels.
- Data requirements: A local node needs about 1 TB and an initial sync on the home-lab server.
  - The Zenodo archive may make a node unnecessary for a first pass.

## Original status

Status: untriaged; method; prerequisite for any BTC on-chain
candidate.

## Candidate audit 2026-12-02

- Type: method
- Priority: low
- Disposition: needs investigation
- Next action: Inspect the Zenodo archive and documentation for as-of timestamps, revisions and coverage before considering a node build.

**Priority rationale.** Low priority because crypto remains parked and no particular on-chain test is selected.

**1. What it is and what it is for.** Data method for BTC on-chain candidates; potentially related to A26 where the exact BTC metric is supported; BTC-only node data cannot supply A25 attention or A27 ETF flows, nor establish the multi-coin coverage A26 needs. [point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md](point-in-time-on-chain-series-from-a-local-full-node-method-crypto.md), Details.

**2. Original claim and local evidence.** Fact: local card cites Llanos arXiv 2607.03124 (July 2026), daily series and roughly 1 TB for a node; exchange labels still need vendors. No local validation or performance result. Raw chain provenance alone does not prove historical as-of availability, stable definitions or absence of reorganization effects.

**3. What has changed.** Inference: a public archive may be cheaper than node synchronization, but only an availability and version audit can establish fitness. No prior strategy verdict changes.

**4. Test and use feasibility.** Feasibility: verify archive licenses, timestamps, time zones, confirmation/reorganization policy, revisions and vendor-label history; estimate disk and operational costs. If paired with a strategy, use information available at decision time and compare costs/taxes against SPY over same dates. Dead-stock concern only if a broader stock selection is added.

**5. Windows and prior attempts.** Source series coverage dates and previous BTC signal windows are unknown; inspect source/archive and relevant study records before asserting a held-out period. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: which series and vintages cover a specified candidate, historical data availability and node resource use; inspect archive documentation and test a small read-only sample. Low priority because crypto remains parked and no particular on-chain test is selected.

**Evidence.** Related candidates: [A25](investor-attention-shock-timing-btc-long-flat-weekly-crypto.md), [A26](crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto.md), [A27](lagged-spot-etf-flow-persistence-crypto.md). The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
