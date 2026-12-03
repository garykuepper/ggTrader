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
  - The project's 1.5–1.7x prior is a hypothesis. It is not a constant.
- Why it's plausible: The mix captures most of the leverage premium, stays below the range where variance drag dominates and realizes almost nothing until liquidation.
- Result as recorded: Sanity check above: +2.7 pts CAGR over SPY pre-tax at 1.5x on 2006–2026,
  but −1.7 pts across 2006–2012 and MaxDD −73% vs −55%.
- Terms: CAGR is compound annual growth rate. MaxDD is maximum drawdown, the largest peak-to-trough loss. See the [batch sanity check and table](../WEB_RESEARCH_CANDIDATES.md#2026-09-30-batch--leveraged-sp-500-etf-rules-ssoupro-for-a-taxable-account).
- Data requirements: Free. Real SSO is available from 2006-06. Label the earlier series as synthetic and include financing and fees. Refresh SSO and UPRO in `ohlcv`.
- How it differs from what's already been tried: Every closed leveraged-ETF study timed leverage with rules such as breadth rotation or a simple moving average gate. The fractional mix holds leverage.
  - The lab has never run a static leveraged benchmark. For that reason the closed studies could compare only with the 2x and 3x ETFs' "own buy-and-hold" and never with a fractional mix.
- Evidence status: Peer-reviewed (Brown in FMPM and Ayres and Nalebuff in JPM) and working papers.
- Rule correspondence: Direct for the leverage math and the band rule. No source tests this mix of SPY and SSO after US tax.
- Implementation class: Retail. Alpaca lists SSO as tradable in fractional shares.
- Validation stage: Literature and a sanity check only.
- Pass bar to pre-register (adopted from the reports): Use the tax-lot engine in [C8](../WEB_RESEARCH_CANDIDATES.md#c8-realistic-letf-simulation-and-after-tax-accounting-standard-method). After-tax terminal wealth must exceed after-tax SPY by ≥1 percentage point per year.
  - Acknowledge maximum drawdown of ≥1.3× SPY's.
  - Sharpe will be below SPY's.
  - The owner decides how much risk to accept. The lab does not determine the verdict.
- Terms: Sharpe is return relative to volatility. The 24/15 and 40.8/23.8 scenarios give the short-term and long-term tax rates, respectively, in each pair. A holdout is a period reserved for testing. In the real, synthetic and stress windows, drawdown and Sharpe are based on account value after annual portfolio-funded taxes and before terminal liquidation. The rolling-window comparison uses the same account values after annual tax payments and before terminal liquidation. [Study report](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md)

## Original status

Status: RESOLVED 2026-09-30, GO for owner decision (`research/allocation/static-leverage/2026-09-30-static-fractional-leverage.md`): 70/30 SPY/SSO after-tax CAGR 12.00% vs SPY 10.40% (+1.6 pt, 24/15; +1.55 at 40.8/23.8) on real SSO 2006–2026, +0.6 pt on the synthetic 1993–2006 holdout; MaxDD −66% vs −55%; Sharpe 0.61 < 0.64; behind SPY in 24% of rolling 10y windows. An allocation, not an edge.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: retain existing conclusion
- Next action: Carry the funding and century-stress trade-off between 30% and 15% SSO to the owner’s 2027-09-30 allocation review.

**Priority rationale.** This is an owner-adopted higher-risk allocation plan; whether it was actually funded is unverified. It has material documented funding and drawdown risks; further review is useful, but is not authority for a change.

**1. What it is and what it is for.** A fixed 70/30 SPY/SSO mix targets approximately 1.3× daily exposure with a 22–38% SSO band checked monthly, not a selection signal. It exceeds production leverage 1.0× and is not deployed performance. Compare [A24](core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md#candidate-audit-2026-12-02) and [C8](realistic-letf-simulation-and-after-tax-accounting-standard-method.md); see [detail](#details).
**2. Original claim and local evidence.** [Primary report §2 and §6](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md#2-quantitative-performance-context), [raw JSON](../allocation/static-leverage/_static_leverage_aftertax_results.json): 2006-06-21–2026-09-29, real SSO, 1 bp per side and federal short-/long-term capital gains rates of 24%/15% with terminal liquidation: 12.00% annualized after tax vs SPY 10.40%, +1.60 points/year. Maximum drawdown −66.4% vs −55.3% and Sharpe 0.61 vs 0.64 are account-value metrics after annual portfolio-funded taxes and before terminal liquidation, not pretax; the report records the Sharpe comparison as inapplicable, with no registered Sharpe gate. Synthetic holdout 1993-02-01–2006-06-20: 9.53% vs 8.89%, +0.64 points/year, with synthetic distribution and calibration limitations; its drawdown and Sharpe are calculated on the same tax-affected account-value basis. The [raw +2.5-point funding sensitivity](../allocation/static-leverage/_static_leverage_aftertax_rf_plus0.025.json) on the main dates yields 11.20% vs 10.40%, +0.80 points, 0.20 points below the study's original +1-point margin; under the same +2.5-point funding sensitivity, the ordinary-distribution tax bound gives +0.77 points ([§7](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md#7-addendum-distribution-tax-bounds-2026-10-19), [raw](../allocation/static-leverage/_static_leverage_aftertax_dist_bounds.json)). That historic study bar is not a new general requirement.
**3. What has changed.** [Century report §§1–2,4](../allocation/century-leverage/2026-10-23-century-leverage.md#1-executive-summary--core-engine-audit), [raw](../allocation/century-leverage/_century_leverage_results.json): 1926-07-01–2026-06-30, synthetic all-US market proxy and 2× fund, 24/15 federal tax, modeled fees and financing: 30% sleeve 10.71% vs unlevered proxy 9.47% after tax, but −91.4% vs −84.6% drawdown; 30% triggers the registered −90% ruin flag, which did not halt the simulation. In the 1926-07-01–1945-12-31 subwindow, 30% returned 5.78% after tax versus 5.31% for the unlevered proxy, with drawdowns of −91.4% versus −84.6%. In that subwindow the 15% arm returned 5.81% after tax with −87.9% drawdown; over the full 1926-07-01–2026-06-30 window it returned 10.18% with −87.9% drawdown. For 1973-01-02–1981-12-31, the 30% arm returned 4.08% versus 5.01% unlevered after modeled costs and taxes. The rule mechanically retained 30% because no alternative met all conditions: both 0% and 15% failed the required 0.5-point CAGR advantage over 30%; 45% also failed the high-rate and no-ruin tests, while 60% failed the high-rate and no-ruin tests. This is a rule limitation, not proof of safety. This does not overturn the owner's decision or validate an investable historical fund.
**4. Test and use feasibility.** Real SSO begins 2006; earlier fund and century market are synthetic. Historical taxable distributions, federal-only taxes, approximate wash sales, fund closure and financing modeling limit inference. Confirm real fund coverage and execution before any future use. No stock-level dead-stock universe is needed for these index funds; fund closure remains relevant.
**5. Windows and prior attempts.** Both specified study windows are already read. Exact Brown paper sample dates are unknown; inspect its paper. No untouched holdout is identified. Only post-registration sessions are prospective.
**6. Open questions.** Current realized fund distribution character and future financing are unknown; verify issuer tax records and current data at the scheduled review. Retain freeze; no paper or real-money action follows.

**Evidence and unknowns.** The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
