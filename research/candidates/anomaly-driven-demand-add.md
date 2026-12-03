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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Measure predictor-to-release PERMNO and date coverage and determine whether direct PERMNO historical research is viable.

**Priority rationale.** The mechanism and newly available identifier data merit investigation, though coverage and implementation are uncertain.

**1. What it is and what it is for.** Rank net changes in buy and sell memberships across many anomalies as a crowding-pressure signal; related to #13's rebalancing pressure. [Detail](anomaly-driven-demand-add.md#details) records 2026-07-18 predictor files keyed by PERMNO and month, with no historical ticker mapping found at that time; no local strategy test.

**2. Original claim and local evidence.** Posselt and Kjær propose that concurrent changes in anomaly-portfolio membership create buying or selling pressure; the cited conference paper is verified, but the local review records no independently verified performance figure and no local return test. The 2026-07-18 feasibility check found predictor files keyed by PERMNO and month with no historical ticker map then identified. This is an identity-coverage limitation of that check, not evidence that the return claim is false. [Detail](anomaly-driven-demand-add.md#details); [conference draft](https://www.conftool.org/cavalcade-asia-pacific-2025/index.php/Posselt-Anomaly-driven_demand-212.pdf?filename=Posselt-Anomaly-driven_demand-212.pdf&form_id=212&form_version=final&page=downloadPaper#page=39).

**3. What has changed.** The subsequently published CRSP+Yahoo tape is a material lead. [Release design](../../docs/superpowers/specs/2026-11-22-kaggle-import-design.md) describes market.stock_spans with dated PERMNO spells and ref.symbol_map with validity dates and source; the latter is partial, and retrospective links must not determine historical eligibility. Direct PERMNO research may avoid requiring a complete ticker crosswalk. Actual predictor overlap, release completeness and identity coverage are not established; investigate rather than assert a blocker. **4. Test and use feasibility.** Need date-valid identity, anomaly availability lags and vintage, dead-stock returns and payouts, free access rights, trading costs/taxes and short feasibility. **5. Windows and prior attempts.** [Later conference draft tables 2 and 6](https://www.conftool.org/cavalcade-asia-pacific-2025/index.php/Posselt-Anomaly-driven_demand-212.pdf?filename=Posselt-Anomaly-driven_demand-212.pdf&form_id=212&form_version=final&page=downloadPaper#page=39) use January 1990–December 2023, with a later start for one panel; [earlier draft](https://www.conftool.net/sgf2025/index.php/Kj%C3%A6r-Kj%C3%A6r_Anomaly-driven_demand_256.pdf?filename=Kj%C3%A6r-Kj%C3%A6r_Anomaly-driven_demand_256.pdf&form_id=256&form_version=final&page=downloadPaper) uses January 1990–December 2021. No local return dates identified; prior anomaly research can contaminate screens, so check [window ledger](../programme/window-use-ledger.md). Only post-registration trading sessions are prospective. **6. Open questions.** Resolve mapping and point-in-time coverage, then specify anomaly set, missing-data policy and execution; no build authorized.

**Available predictor load.** [The 2026-12-02 predictor inventory](../programme/predictor-candidates-2026-12-02.md) records Open Source Asset Pricing load 12 with 209 predictors and month labels through 2027-11. Accounting values carry into future-labelled months; the inventory treats all months after 2025-12 as unusable until their meaning is documented. In June 2015 only 88 of 209 measures had values for at least half the stocks in the file. This is file-wide coverage, not evidence that the predictors join successfully to the release or cover the eligible universe point in time.

**Evidence.**

- [Detail](anomaly-driven-demand-add.md#details)
- [Release design](../../docs/superpowers/specs/2026-11-22-kaggle-import-design.md)
- [Later conference draft tables 2 and 6](https://www.conftool.org/cavalcade-asia-pacific-2025/index.php/Posselt-Anomaly-driven_demand-212.pdf?filename=Posselt-Anomaly-driven_demand-212.pdf&form_id=212&form_version=final&page=downloadPaper#page=39)
- [earlier draft](https://www.conftool.net/sgf2025/index.php/Kj%C3%A6r-Kj%C3%A6r_Anomaly-driven_demand_256.pdf?filename=Kj%C3%A6r-Kj%C3%A6r_Anomaly-driven_demand_256.pdf&form_id=256&form_version=final&page=downloadPaper)
- [window ledger](../programme/window-use-ledger.md)
- [The 2026-12-02 predictor inventory](../programme/predictor-candidates-2026-12-02.md)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
