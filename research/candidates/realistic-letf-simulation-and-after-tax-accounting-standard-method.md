# C8. Realistic LETF simulation and after-tax accounting standard (method)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c8-realistic-letf-simulation-and-after-tax-accounting-standard-method).

## Details

- Mechanism: Apply a common simulation and after-tax accounting standard to every brief from this batch. The standard comes from report 1's "simulation contract" and report 2's C2.
- No same-close look-ahead: A decision "just before the close" cannot use that day's completed close for the simple moving average (SMA), volatility or VIX signal and also trade at that close. Such a test would use information unavailable when the order was decided.
  - Use the prior trading day's signal (t−1) for a market-on-close order at t, or document a ~15:50 ET snapshot with matching trade prices.
  - The live trader's 12:45 PT run already uses an intraday last bar. Record that in any report.
- Real ETF and synthetic data: Use real SSO from 2006-06 and UPRO from 2009-06.
  - Before each start date, label the series as synthetic. Include financing at the T-bill rate plus 0.5–1.0%, the expense ratio and a daily reset of leverage.
  - Report the Bianchi–Goldberg covariance gap between the synthetic series and the actual fund over their overlap. See [A23](../WEB_RESEARCH_CANDIDATES.md#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing) for the covariance between deviations from target leverage and index returns.
- Benchmark ladder: Before any timing test, compare with after-tax SPY, static 1.25x and 1.5x ([A23](../WEB_RESEARCH_CANDIDATES.md#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing)), static SSO, and SPY mixed with BIL to the same average equity share as the timing rule.
  - The timing rule must clear the static portfolio with the same average exposure.
- Tax-lot engine: Track each purchase's acquisition date and basis, the amount used to calculate taxable gain or loss. Track short-term and long-term status per lot.
  - A holding period of more than one year is long-term. One year or less is short-term.
  - Account for distributions. The verified SSO 497K says the fund pays capital gains at least annually.
  - Test wash-sale treatment as a sensitivity because whether SPY, SSO and UPRO are "substantially identical" is unsettled.
  - Pay taxes on schedule and use long-term rates at terminal liquidation.
  - Report terminal after-tax wealth and after-tax Sharpe, return relative to volatility.
  - Make rates configurable. Report 2 used 37%+3.8% for short-term gains and 20%+3.8% for long-term gains.
- Decomposition per rule: Start with the gross timing benefit. Subtract the differences in fund costs and financing, trading costs, additional taxes, and the return the rule gives up when leverage is off.
- Stress panel: Report results for 2000–02 (synthetic), 2008 (real SSO), 2011, 2015–16, 2020 and 2022 separately. No single statistic can cover the stress periods.
  - In each period record drawdown, switches, realized short-term gains, time to recover and the result against the static comparator.
- Parameter freeze: Set parameters from the literature before opening data.
  - Test nearby moving-average windows (150/200/250-day) and buffers above and below the threshold (±1/2/3%).
  - Check whether results hold across nearby settings or peak at just one. Never use the check to pick the best setting.
- Sources: Sialm and Zhang, NBER WP 21060 (2015), verified.
- Sources: IRS Pub 550 confirms that one year or less is short-term.
- Sources: Avellaneda and Zhang, *SIAM J. Fin. Math* 1(1) (2010), verified, for the identity that explains why compounded leveraged returns depend on the sequence of returns.
- Sources: FINRA Regulatory Notice 09-31 (2009), verified.

## Original status

Status: untriaged; method; required for any brief from A23/A24/B13.
