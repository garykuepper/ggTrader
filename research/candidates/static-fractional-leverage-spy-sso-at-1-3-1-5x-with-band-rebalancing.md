# A23. Static fractional leverage: SPY + SSO at ~1.3–1.5x with band rebalancing

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing).

## Details

- Mechanism: Hold SPY and SSO in a fixed ratio (70/30 ≈ 1.3x, 50/50 ≈
  1.5x daily exposure) with no timing. Rebalance only when SSO's weight
  leaves a wide band (e.g. 40–60% for the 50/50 book), restoring with new
  cash first and otherwise selling the highest-basis, long-term lots. The
  "trim after gains" rule of Forsyth–van Staden–Li is the same policy read
  from the other side: de-risk the leveraged leg once it has run. This allocation is not an alpha source, and every report ranks it #1 for a
  taxable account precisely because it keeps SPY's deferral.
- Terms: A band is the allowed range for SSO's share of the portfolio before a rebalance. A tax lot is a group of shares acquired together. Its basis is the amount used to calculate taxable gain or loss. Alpha is return attributable to an edge beyond the equity exposure.
- Sources: Hayden Brown, *"Long-Term Returns Estimation of Leveraged Indexes and ETFs,"* arXiv 2301.03186, published in *Financial Markets and Portfolio Management* 38(2) (2024).
  - Result as recorded: verified: 2x beats the index long-run
    if annual log-return ≥ 0.0658 and daily log-return s.d. ≤ 0.0125; S&P
    history sits right at that edge.
  - Terms: s.d. is standard deviation, a measure of how much returns vary.
- Sources: Murray and Sammon, *"The Costs and Benefits of Leveraged ETFs,"* SSRN 7133021 (Aug 2026).
  - Result as recorded: verified via abstract: long
    broad-index LETFs generated >$100B investor gains, >$40B relative to the
    underlying, "due to modest structural headwinds and rising markets."
  - Terms: LETFs are leveraged exchange-traded funds.
- Sources: Forsyth, van Staden and Li, arXiv 2506.19200 (2025).
  - Result as recorded: verified: LETFs are
    "a valuable tool for investors employing dynamic strategies" that
    "systematically de-risk the portfolio once gains are observed," while
    "confirming their well-documented unsuitability for passive or static
    approaches."
  - The paper supports the rule that trims exposure after gains when it moves outside the band. The paper does not support unmanaged buy-and-hold.
- Sources: Ayres and Nalebuff, NBER WP 14094 (2008; JPM 2013 as "Diversification Across Time").
  - Result as recorded: verified: 2:1 when young → 90%
    higher expected retirement wealth than life-cycle funds, 19% over 100%
    stocks.
- Sources: Tal Miller, arXiv 2103.10157 (2021).
  - Result as recorded: verified: tax-aware LETF
    simulation where a 10% band "does not trigger a rebalance for years"
    (Israeli tax regime, not US).
- Sources: Cooper, SSRN 1664823 (2010), verified.
- Sources: Bianchi and Goldberg, arXiv 2604.27287 (2026), verified.
  - Result as recorded: The
    counter-evidence: over 2022–23 the S&P was flat (+0.076%) while SSO lost
    11.09% and UPRO 28.24%; two-thirds is variance drag, one-third a negative
    covariance between realized-leverage deviations and index returns that a
    "multiply the index by 2" simulation misses (−2.24 pts/yr SSO, −5.64
    UPRO).
  - Terms: Variance drag is the reduction in compounded return due to price swings. Negative covariance here means that actual leverage tended to deviate from its target in the opposite direction from index returns.
- Kelly context: Smirnov and Dapporto, SSRN 5341539 and 5288640 (2025).
  - Result as recorded: verified: Thorp's 1926–84 optimum 1.17x vs their 1996–2024
    estimate 2.40x; longer rebalance intervals and fat tails lower it.
  - Terms: The Kelly optimum is the leverage that maximizes long-run compound growth. Fat tails mean extreme returns are more common than under a normal distribution.
  - The project's 1.5–1.7x prior is a hypothesis. There is no fixed optimum across those assumptions.
- Why it's plausible: The mix captures most of the leverage premium, stays below the range where variance drag dominates and realizes almost nothing until liquidation.
- Result as recorded: Sanity check above: +2.7 pts CAGR over SPY pre-tax at 1.5x on 2006–2026,
  but −1.7 pts across 2006–2012 and MaxDD −73% vs −55%.
- Terms: CAGR is compound annual growth rate. MaxDD is maximum drawdown, the largest peak-to-trough loss. See the [batch sanity check and table](../WEB_RESEARCH_CANDIDATES.md#2026-09-30-batch--leveraged-sp-500-etf-rules-ssoupro-for-a-taxable-account).
- Data requirements: Free. Real SSO is available from 2006-06. Label the earlier series as synthetic and include financing and fees. Refresh SSO and UPRO in `ohlcv`.
- How it differs from what's already been tried: Every closed leveraged-ETF study timed leverage with rules such as breadth rotation or a simple moving average gate. The fractional mix holds leverage.
  - The lab has never run a static leveraged benchmark. The closed studies could compare with the 2x and 3x ETF's "own buy-and-hold" and never with a fractional mix.
- Evidence status: Peer-reviewed (Brown in FMPM and Ayres and Nalebuff in JPM) and working papers.
- Rule correspondence: Direct for the leverage math and the band rule. No source tests this mix of SPY and SSO after US tax.
- Implementation class: Retail. Alpaca lists SSO as tradable in fractional shares.
- Validation stage: Literature and a sanity check only.
- Pass bar to pre-register (adopted from the reports): Use the tax-lot engine in [C8](../WEB_RESEARCH_CANDIDATES.md#c8-realistic-letf-simulation-and-after-tax-accounting-standard-method). After-tax terminal wealth must exceed after-tax SPY by ≥1 percentage point per year.
  - Acknowledge maximum drawdown of ≥1.3× SPY's.
  - Sharpe will be below SPY's.
  - The owner decides how much risk to accept. The lab does not determine the verdict.
- Terms: Sharpe is return relative to volatility. The 24/15 and 40.8/23.8 scenarios give the short-term and long-term tax rates, respectively, in each pair. A holdout is a period reserved for testing. The drawdown and Sharpe comparisons are pre-tax, and so is the rolling-window comparison. [Study report](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md)

## Original status

Status: RESOLVED 2026-09-30, GO for owner decision (`research/allocation/static-leverage/2026-09-30-static-fractional-leverage.md`): 70/30 SPY/SSO after-tax CAGR 12.00% vs SPY 10.40% (+1.6 pt, 24/15; +1.55 at 40.8/23.8) on real SSO 2006–2026, +0.6 pt on the synthetic 1993–2006 holdout; MaxDD −66% vs −55%; Sharpe 0.61 < 0.64; behind SPY in 24% of rolling 10y windows. An allocation, not an edge.
