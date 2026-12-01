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
