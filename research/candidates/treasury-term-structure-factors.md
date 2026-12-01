# A5. Treasury term-structure factors — RESOLVED, NO-GO (2026-07-20)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a5-treasury-term-structure-factors--resolved-no-go-2026-07-20).

## Details

- *(Prior draft: item 6, Tier 1. Citation status upgraded; important
implementation caveat added.)*
- Result as recorded: Built and tested (ETF-approximation version), clean NO-GO. Curve
steepener/flattener regime signal (FRED 10y-2y slope z-score) rotating
one-hot across SHY/IEF/TLT. Standalone WFO Sharpe 0.19 looked routinely
weak, but the decisive test (per A1's lesson) compared it against static
duration baselines: static 100% SHY beats the dynamic strategy on every
metric (Sharpe 0.90 vs 0.19, CAGR 1.5% vs 0.8%, MaxDD -5.7% vs -8.2%),
the same "dynamic loses to static" pattern as A1. Full report:
`research/allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md`.
- Terms: WFO is walk-forward optimization, which tunes and tests settings in successive periods. Sharpe is return relative to volatility. CAGR is compound annual growth rate. MaxDD is maximum drawdown, the largest peak-to-trough loss. The test used the difference between long and short Treasury yields relative to its own history, then held one fund at a time. See the [study report](../allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md) and [A1, Dynamic FX hedge overlay](../WEB_RESEARCH_CANDIDATES.md#a1-dynamic-fx-hedge-overlay-carry--value--trend--resolved-no-go-2026-07-20).
- Mechanism: Use investable, nonparametric term-structure factors to take positions on whether the Treasury yield curve steepens or flattens, on relative value across duration buckets and on roll-down. The term structure describes yields at different maturities. Duration measures sensitivity to interest rates.
- Sources: Filipović, Pelger & Ye, *"Shrinking the Term Structure,"* NBER WP 32472 (2024). The review verified the paper, rated the source highly and noted the authors' EPFL and Stanford affiliations.
  - Markus Pelger's faculty page listed the paper as accepted at the Review of Finance, beyond its earlier working-paper status.
  - The paper identifies four investable factors from a wide range of Treasury cash flows. The fourth is a "complexity" factor tied to performance in recessions.
  - The prior draft missed an implementation limit. SHY, IEF and TLT provide only three broad duration buckets, which cannot be assumed to reproduce the fourth factor.
  - A closer replication needs cash Treasuries, STRIPS, Treasury futures or a substantially richer instrument set.
- Why it's plausible: Monetary-policy expectations, inflation risk and investors' appetite for duration risk affect the yield curve.
- Data requirements: The three-ETF approximation uses free data. A fuller replication needs richer instruments.
- How it differs from what's already been tried: The signal uses the Treasury yield curve and goes beyond timing based solely on prices.
- Evidence status: Peer-reviewed and accepted at a strong journal, as recorded in the register.
- Rule correspondence: Direct for the full model. Mechanism only for the 3-ETF approximation.
- Implementation class: Professional for the full model. Retail for the explicitly labeled approximation.
- Validation stage: Walk-forward OOS, or out of sample. The approximation was rejected. The full model remains untested.

## Original status

Status: resolved, NO-GO (approximation only). See
`research/allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md`.
