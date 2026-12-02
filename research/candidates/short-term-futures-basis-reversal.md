# A4. Short-term futures-basis reversal

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a4-short-term-futures-basis-reversal).

## Details

- Prior draft: Part of item 2, Tier 1, split from [A2](../WEB_RESEARCH_CANDIDATES.md#a2-commodity-carry-standalone). The review downgraded data feasibility.
- Mechanism: Trade weekly mean reversion in the basis, the front-month futures price minus the second-month price. Compare contracts across markets or track the price difference within each market over time.
- Sources: Alberto Rossi, Yingguang Zhang & Yandi Zhu, *"Short-Term Basis Reversal,"* SSRN 5250499 (May 2025). The review verified the paper and noted unusually strong corroboration from independent practitioners. Quantitativo, QuantSeeker and CXO Advisory discuss or replicate the work.
- Result as recorded: Weekly negative autocorrelation in the front/second-month basis, pre-cost Sharpe >1,
present in commodities, equity index futures, and bonds.
- Terms: Negative autocorrelation means a move tends to reverse in the next period. Sharpe is return relative to volatility.
- Why it's plausible: Prices for different contract months may respond differently to the same news.
- Data requirements: The prior draft gave too little weight to a data limitation.
  - Broad commodity ETFs generally cannot reproduce the signal. The strategy requires actual futures prices for adjacent contracts, with continuous series for the nearest and second-month contracts. ETF proxies do not supply those prices.
  - Of the three commodity signals, this one is the hardest to implement with retail instruments.
- How it differs from what's already been tried: A newly documented anomaly (2025). The signal does not recycle carry or trend.
- Evidence status: Working paper with unusually strong external corroboration for a paper this recent.
- Rule correspondence: Direct.
- Implementation class: Professional because it needs futures access. The data are cheap, but retail ETFs do not offer a close implementation.
- Validation stage: Literature only.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Identify free point-in-time adjacent-contract histories and executable futures access before designing a reversal test.

**Priority rationale.** Low priority because contract data and executable access remain unresolved despite the claimed effect.

**1–3. Original claim, local evidence and changes.** Weekly reversal of the front-minus-second futures basis is distinct from A2's carry and A3's trend. Rossi, Zhang and Zhu (2025) reported pre-cost Sharpe above 1, according to [detail](../candidates/short-term-futures-basis-reversal.md#details); no local implementation or backtest is identified. Practitioner corroboration is not local after-tax performance. No newer local evidence found changes the data constraint.

**4. Test and use feasibility.** The [July implementation audit §3](../audits/implementation/2026-07-25-strategy-implementation-audit.md) found no continuous futures symbols in the then-current database. Actual dated front and second contract prices, expiry mappings, rollover mechanics and weekly execution are required; broad ETFs cannot reproduce the basis. Futures access, collateral, margin, spread, commissions and tax treatment are unresolved; adjacent history costs and availability also require verification. Missing or delisted contracts and point-in-time contract selection need explicit handling. Compare after-tax results with SPY for identical dates and relevant passive futures exposures.

**5–6. Windows, prior attempts and open questions.** Source sample and local windows unknown; inspect paper and inventory. Define cross-sectional versus time-series rule, contract roll, scaling and execution before a registered test; prior source windows would be exploratory.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
