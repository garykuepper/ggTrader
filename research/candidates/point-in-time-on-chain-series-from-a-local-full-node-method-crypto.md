# C11. Point-in-time on-chain series from a local full node (method) *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c11-point-in-time-on-chain-series-from-a-local-full-node-method-crypto).

## Details

- Mechanism: Derive point-in-time Bitcoin metrics from raw chain records. A local full node provides those records.
- Sources: Llanos, “Open Bitcoin Metrics: Verifiable Full-Node-Derived Bitcoin Time Series for Economic Research,” arXiv 2607.03124 (July 2026). The citation was verified.
- Data: Daily series cover hashrate, fees, issuance, Bitcoin Days Destroyed, dormancy, liveliness and UTXO age.
  - The code is on GitHub and the data are on Zenodo.
  - Metrics defined from the raw BTC chain avoid the revision problem.
  - Metrics that identify entities, such as exchange flows, still depend on vendor labels.
- Data requirements: A local node needs about 1 TB and an initial sync on the home-lab server.
  - The Zenodo archive may make a node unnecessary for a first pass.

## Original status

Status: untriaged; method; prerequisite for any BTC on-chain
candidate.
