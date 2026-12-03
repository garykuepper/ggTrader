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
  - A SPY/BIL mix cannot represent average equity exposure above 1.0x. For a higher exposure, use an explicit leveraged static comparator such as fractional SPY/SSO and label it above production's 1.0x.
  - Use the prior trading day's signal for a next-close fill, or document an intraday snapshot and matching prices; do not size from the same close used as the fill without evidence that the information was available in time.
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

## Candidate audit 2026-12-02

- Type: method
- Priority: high
- Disposition: method to apply elsewhere
- Next action: Before a selected A23/A24/B13 brief uses an accounting engine, identify that engine and independently audit its year-level tax/payment event order; specify feasible fill timing and an exposure-matched benchmark.

**Priority rationale.** High priority because this standard directly affects multiple leveraged studies and current taxable-account interpretation.

**1. What it is and what it is for.** Method: execution and tax accounting standard for leveraged ETF studies, linked A23/A24/B13. [realistic-letf-simulation-and-after-tax-accounting-standard-method.md](realistic-letf-simulation-and-after-tax-accounting-standard-method.md), Details.

**2. Original claim and local evidence.** Fact: card specifies prior-day signals for closing orders or matched intraday snapshots; real SSO from 2006-06 and UPRO from 2009-06, earlier synthetic series labeled with financing and daily reset, tax lots and distributions; compare static portfolios and SPY. These are proposals or cited source statements, not an independently validated engine result. [next_steps.md](../../docs/next_steps.md), Later, explicitly calls for a hand-checked year before a rule uses lot code.

**3. What has changed.** Inference: accounting errors could materially alter leveraged results; existing lot-code validation remains open and does not overturn prior historical results.

**4. Test and use feasibility.** Feasibility: check actual and synthetic data coverage, point-in-time decisions, leverage, fills, distributions, configurable taxes and lot tracking; quantify costs and tax on same dates. SPY and exposure-matched static allocation both needed; no assumed legal interpretation of wash sales.

**5. Windows and prior attempts.** The A23/A24 report and [_static_leverage_aftertax_results.json](../allocation/static-leverage/_static_leverage_aftertax_results.json), `windows`, record the real-SSO window 2006-06-21–2026-09-29, 1 bp/side and modeled federal 24%/15% rates: A23 after-tax CAGR 12.00% versus SPY 10.40%; its −66.4% versus −55.3% drawdown and 0.61 versus 0.64 Sharpe are account-value metrics after annual portfolio-funded taxes and before terminal liquidation, not pretax. At the +2.5 percentage-point financing sensitivity, the raw JSON reports A23 at 11.20% versus SPY 10.40%, a +0.80-point difference, 0.20 points below that study’s historical 1-point hurdle; this is not a current requirement or a current-rate measurement. A24 returned 11.73% versus A23 12.00% (10.80% versus 11.33% at the modeled top bracket), with drawdown −58.0% versus −66.4% on the same tax-affected account-value basis; the report retains NO-GO as a return improvement. The 1993-02-01–2006-06-20 synthetic window, using modeled federal short- and long-term rates of 24% and 15%, respectively, modeled A23 9.53%, A24 10.70% and SPY 8.89%; synthetic SSO was calibrated against later real SSO and assumed zero distributions, limiting independence and giving tax deferral an advantage. Source: [2026-09-30-static-fractional-leverage.md](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md), §§1–2, 6–7 and [funding sensitivity JSON](../allocation/static-leverage/_static_leverage_aftertax_rf_plus0.025.json). A23 uses approximately 1.30x leverage; A24 uses approximately 1.40x when its sleeve holds SSO and 1.0x when the sleeve holds SPY. The higher exposures are above the production 1.0x setting. Paper samples and B13 windows remain unknown; inspect their own sources and study records. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: tax-engine accuracy, instrument coverage, same-close feasibility, cash yield and synthetic-to-real gap; check lot engine and source artifacts.

**Evidence.** Related candidates: [A23](static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md), [A24](core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state-spy-not-cash.md), [B13](drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md). The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.

### Follow-up 2026-12-02

The method disposition remains **method to apply elsewhere**; this does not mean any A23/A24/B13
strategy is ready to test. An isolated synthetic TaxLotBook example matched the hand calculation:
$201 tax on a $800 short-term gain and $60 qualified dividend, then $90 tax on $600 long-term
gain, leaving $11,169 from $10,000. This checks one example only. The A23 historical `Book` is a
different implementation and was not validated by it. A24 remains **NO-GO as a return improvement**
against the report's static comparator; exact exposure matching remains unresolved. Before a
future strategy brief uses either engine, name the engine and verify year-end assessment/payment
event ordering, distributions, fill timing, costs, tax assumptions, and an achievable exposure
matched benchmark. The proposed ladder is after-tax SPY, static 1.25x and 1.5x, static SSO, and a
SPY/BIL mix at the rule's average equity share; a SPY/BIL mix cannot match exposure above 1.0x.
Wash-sale treatment is an uncertain modeling sensitivity, not a legal conclusion. See the
[investigation](../audits/b5-c8-triage/2026-12-02-b5-c8-investigation.md)
and [C8 evidence](../audits/b5-c8-triage/2026-12-02-c8-evidence.md).

### Accounting clarification 2026-12-02

The proposed blanket long-term rate on terminal liquidation is a policy assumption. Both examined
books instead classify each sold lot by its actual holding period. Their capital-loss carryforwards,
income netting, wash approximations and tax-payment funding differ; their effects on saved results
are unmeasured. Real UPRO coverage and the synthetic-versus-real covariance gap remain unchecked.
See the [detailed evidence](../audits/b5-c8-triage/2026-12-02-c8-evidence.md#additional-accounting-and-source-clarification-2026-12-02).
