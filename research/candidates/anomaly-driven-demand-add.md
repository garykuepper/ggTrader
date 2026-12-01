# 7. Anomaly-Driven Demand (ADD) — factor-crowding rebalancing pressure — INFEASIBLE (checked 2026-07-18)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#7-anomaly-driven-demand-add--factor-crowding-rebalancing-pressure--infeasible-checked-2026-07-18).

## Details

- Result as recorded: Verified against the actual Chen & Zimmermann dataset (via the
`openassetpricing` Python package's source, `_dl_signal`/`_dl_individual_signal`
in `openap_download.py`): the firm-level characteristics data is keyed
purely by CRSP `permno` + `yyyymm`, no ticker column at all, and the
package's own pipeline calls `wrds.Connection()` directly for some signals
(Price/Size/STreversal). No free permno-to-ticker crosswalk exists;
complete ticker-history identity mapping is part of CRSP's proprietary
NYSE/AMEX/NASDAQ monthly stock file (a WRDS subscription product),
confirmed via search, no institution-free alternative found. Same class of
blocker as candidate #2 (analyst estimate-revision momentum): the
"free" framing in the original write-up describes the predictor CSVs
themselves, not what's needed to actually join them to a ticker-based
universe. Building a name-matching heuristic crosswalk was considered and
rejected, ticker reuse over the dataset's multi-decade span makes this a
real silent-data-corruption risk, not proportionate to a "moderate effort"
candidate. Deprioritized pending a WRDS-access decision; skip past it in
the effort ordering.
- Terms: The check uses CRSP's `permno`, a security identifier, and `yyyymm`, a year-and-month field. A crosswalk maps the identifier to a ticker.
- Mechanism: Reproduce a broad set of published stock-return anomalies, such as value, asset growth, accruals and share issuance.
  - Score each stock monthly by its net change in membership on the buy and short sides of the anomalies. Buy the stocks with the largest net increases and short or avoid the reverse.
  - The idea expects buy pressure when investors who follow several anomalies rebalance at the same time.
- Sources: Posselt and Kjær, "Anomaly-Driven Demand" (2026), was verified as real. The conference paper is on conftool.org. AlphaArchitect and IBKR Quant discussed it in 2026 summaries.
  - The paper builds on Chen and Zimmermann's "Open Source Cross-Sectional Asset Pricing" (Critical Finance Review, 2022), a verified open dataset of anomaly definitions.
- Related evidence: The mechanism resembles the S&P 500 index-reconstitution effect in [candidate #13](../WEB_RESEARCH_CANDIDATES.md#13-sp-500-index-reconstitution-deletion-overshoot-fade-the-deletion--resolved-no-go-2026-07-17). The idea covers the full set of published factor anomalies across the universe. Evidence on whether the signal has weakened over time is newer and less publicly documented than for #13's well-studied index effect.
- Data requirements: The original proposal identified free or cheap inputs, Chen and Zimmermann's open dataset plus standard monthly company fundamentals and returns. The free predictor files do not include what is needed to match them to a historical ticker universe.
- How it differs from what's already been tried: The score measures buying and selling around multiple anomalies and does not bet on any one anomaly. Cross-sectional momentum has already been rejected.
