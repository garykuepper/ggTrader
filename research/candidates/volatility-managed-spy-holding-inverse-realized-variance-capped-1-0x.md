# B5. Volatility-managed SPY holding (inverse realized variance, capped 1.0x)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b5-volatility-managed-spy-holding-inverse-realized-variance-capped-10x).

## Details

- Mechanism: Set the SPY weight to min(1, c / σ²). Here σ² is realized variance, a measure of how widely prior returns varied over the last 21–63 days. Set c in advance and hold the remainder in Treasury bills.
  - The rule sizes the core index holding. It does not control entry.
- Sources: Alan Moreira and Tyler Muir, "Volatility-Managed Portfolios," Journal of Finance 72(4), 1611–1644 (2017), verified.
- Counter-evidence (verified): Cederburg, O'Doherty, Wang and Yan, "On the Performance of Volatility-Managed Portfolios," JFE 138(1), 95–117 (2020).
  - Result as recorded: across 103
    strategies, real-time versions "generally earn lower certainty equivalent
    returns and Sharpe ratios" than unmanaged portfolios. The market factor is
    the exception that tends to survive (Barroso & Detzel, as summarized by
    DeMiguel et al.).
  - Terms: Sharpe is return relative to volatility.
- Two reports proposed the rule. Their proposals are combined in this entry.
- Why it's plausible: High-volatility periods tend to persist. Expected returns do not rise in proportion, so risk-adjusted returns are lowest just after volatility spikes.
- Data requirements: Free. SPY is the only input.
- How it differs from what's already been tried: The VIX level gate for entry was rejected. Exposure sizing based on volatility was the part that worked.
  - The rule sizes the SPY core holding, now the benchmark.
  - The 1.0x cap removes the part of the paper's rule that can increase exposure above the unleveraged holding.
- Evidence status: Peer-reviewed, with mixed evidence.
- Rule correspondence: Close adaptation with a cap.
- Implementation class: Retail.
- Validation stage: Literature only.
- Result as recorded: Sanity check, with c set to the expanding
  median of past variance (no lookahead): Sharpe 1.02 vs 0.91 and MaxDD
  -10.1% vs -24.5% on the pinned window, at the cost of CAGR (10.2% vs 15.1%).
  The long window moved the same way.
- Terms: MaxDD is maximum drawdown, the largest peak-to-trough loss. CAGR is compound annual growth rate. The expanding median uses past variance observations as they accumulate. Lookahead is the use of information that was unavailable on the decision date. See the [batch table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control) for the two windows.
- The check bears directly on the owner's open decision about how much to hold in SPY.
- Additional sources (batch 2026-09-28): Two reports proposed the rule again.
  - Harvey, Hoyle, Korgaonkar, Rattray, Sargaison and Van Hemert, "The Impact of Volatility Targeting," Journal of Portfolio Management 45(1), 14–33 (2018).
  - Result as recorded: verified: Sharpe gains "only for 'risk assets', such as
    equity and credit," while tail reduction holds across all asset classes.
  - Terms: Tail reduction means a reduction in extreme outcomes.
  - Alankar, Maymin, Maymin, Scholes and Zhang, arXiv 2603.03213 (2026), verified. The report quoted the paper selectively.
  - Result as recorded: Vol-managed SPX
    Sharpe is 0.407 vs 0.335 over 2000–Jan 2026, "most of it in the 2000-2004
    dot-com decline." From 2003 onward the gain compresses to 0.017 (0.488
    vs 0.471). That fits the Cederburg result.
  - Expect the capped version to reduce drawdown. Do not count on improved Sharpe.

## Original status

Status: untriaged; shortlist.
