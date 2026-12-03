# A24. Core-satellite slow trend on the leverage sleeve only (off-state = SPY, not cash)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a24-core-satellite-slow-trend-on-the-leverage-sleeve-only-off-state--spy-not-cash).

## Details

- Mechanism: Permanent SPY core (e.g. 60%) never sold. A leverage
  sleeve (40%) is in SSO when SPY's month-end close is ≥2% above its
  10-month SMA and back in SPY (not T-bills) when ≥2% below; hold state
  in between. On-state exposure ≈1.4x, off-state 1.0x. A false exit costs
  only the leverage premium, not the equity premium; the buffer and monthly
  cadence cut switches to ~1/yr (sanity check: 0.94). Optional C8 tax-lot
  delay. No source tests this sleeve rule on SSO; it is an adaptation.
- Terms: SMA is simple moving average, the average of past closing prices over the specified window. The sleeve is the part of the portfolio whose holdings can switch. A tax lot is a group of shares acquired together. See [C8](../WEB_RESEARCH_CANDIDATES.md#c8-realistic-letf-simulation-and-after-tax-accounting-standard-method) for the tax-lot policy.
- Sources: Gayed and Bilello, *"Leverage for the Long Run,"* SSRN 2741701, 2016 CMT Charles H. Dow Award. The work is practitioner research and was not peer reviewed.
  - Result as recorded: Table 8 (Oct 1928–Oct 2015, synthetic, 1% leverage
    fee, ~5 trades/yr) verified: S&P 9.1% / −86.2%; LRS 1.25x 12.5% /
    −59.0%; 2x 19.1% / −78.7%; 3x 26.8% / −92.2%; constant 2x 13.7% / −98.8%.
  - Terms: LRS refers to the paper's rule that rotates the whole portfolio between leveraged equities and Treasury bills. The pairs give compound annual growth rate and maximum drawdown, the largest peak-to-trough loss.
  - Result as recorded: Table 9 bear markets verified: 2000–02 −18.4/−31.0/−45.8%, 2007–09
    −13.4/−21.3/−31.1% (1.25x/2x/3x LRS); synthetic, not ETF history.
- Sources: CXO Advisory (2016-04-01).
  - Result as recorded: verified: 1% leverage cost and zero switching
    friction overstate results; sample start just before 1929 flatters SMA
    rules.
- Sources: Zakamulin, SSRN 2743119, *Int. Review of Finance* 18(2) (2018).
  - Result as recorded: verified: without look-ahead, MA timing is "at best … only marginally
    better" than buy-and-hold and statistically indistinguishable.
  - Terms: Look-ahead means using information unavailable when the trade would have been placed. MA is moving average.
- Sources: Faber's 10-month SMA month-end rule appeared in *J. Wealth Management* (2007). The publication venue was verified.
- Sources: SetupAlpha (2026-05-31).
  - Result as recorded: verified: a 200-day filter with costs cut
    TQQQ's drawdown −81.6% → −57.2% but ending wealth $3.96M → $1.12M; "sells
    after the decline, buys back after the strongest part of the recovery."
- Sources: Arthur Hill (StockCharts 2022-08-19).
  - Result as recorded: verified: SPY crossed its 200-day
    ten times Jan–Apr 2022, >150 times since 2000.
- Why it's plausible: High-volatility periods tend to cluster. Volatility is roughly double when price is below the long SMA.
  - Drag scales with L(L−1)σ², where L is leverage and σ² is return variance.
  - A slower rule takes leverage out in the highest-volatility periods while the SPY core stays invested.
  - The [C7 slow-signal prior](../WEB_RESEARCH_CANDIDATES.md#c7-slow-signal-large-tick-prior-for-any-trend-or-timing-idea) favors the monthly rule over the daily rule.
- Data requirements: Free. Use the same inputs as [A23](../WEB_RESEARCH_CANDIDATES.md#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing) and add the tax-lot engine.
- How it differs from what's already been tried: Earlier leveraged-ETF timing tests changed exposure across the whole portfolio.
  - Result as recorded: The closed
    `leveraged_trend_*` arc gated the *whole* book to cash on a daily SMA
    with a vol overlay and lost to own buy-and-hold on 2019–2026.
  - The monthly rule changes only the added leverage, from 1.4x to 1.0x, and uses a buffer around the moving average. Compare it against static A23 with the same instruments. SPY alone does not meet the comparison requirement.
- Result as recorded: The 2026-09-28
  result (a 200-day switch added nothing over the static 80/20 cross-asset
  book) is the direct warning: on the sanity check the monthly sleeve gave
  up 0.5 pt CAGR to static 50/50 for a 15-pt shallower drawdown. That is
  "held less leverage," not timing skill, until a same-average-exposure
  static comparator says otherwise.
- Terms: CAGR is compound annual growth rate. See the [2026-09-28 batch](../WEB_RESEARCH_CANDIDATES.md#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend) for the cross-asset result and the [batch sanity check and table](../WEB_RESEARCH_CANDIDATES.md#2026-09-30-batch--leveraged-sp-500-etf-rules-ssoupro-for-a-taxable-account) for the pre-tax check.
- Evidence status: Practitioner research for the rule and peer-reviewed counter-evidence from Zakamulin.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature and a sanity check only.
- Pre-registered comparators if briefed: Static A23 at the rule's average exposure, static 60/40 SPY and SSO, SPY and BIL at the same average equity share, and after-tax SPY.
  - Freeze the 10-month average and ±2% buffer before opening the data.
  - Reserve 2007–2012 for the holdout test.
  - Report annual switches and the share of gains realized short-term.
- Terms: ST is short-term. The sleeve and static 1.3x results share the [A23 study report](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md).

## Original status

Status: RESOLVED 2026-09-30, NO-GO as a return improvement (same report): after tax 11.73% vs static 1.3x 12.00% on real SSO 2006–2026 (10.80% vs 11.33% top bracket), $87k ST gains realized vs <$1k, 2020 recovery 195 vs 110 days; drawdown −58% vs −66% is the only gain. Any sleeve-timing re-proposal must beat the static 1.3x after-tax numbers.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: retain existing conclusion
- Next action: Preserve the return-improvement NO-GO and document any future drawdown study against exposure-matched static holdings.

**Priority rationale.** The measured drawdown reduction has portfolio value even though the historical rider lost to the static leveraged comparison after taxes; exposure matching is unresolved.

**1. What it is and what it is for.** Keep a 60% SPY core while switching the 40% sleeve between SSO and SPY based on month-end 10-month average and ±2% buffer; it ranges from about 1.0× to 1.4×, above production leverage in its on state. See [detail](#details), [A23](static-fractional-leverage-spy-sso-at-1-3-1-5x-with-band-rebalancing.md#candidate-audit-2026-12-02) and [C8](realistic-letf-simulation-and-after-tax-accounting-standard-method.md).
**2. Original claim and local evidence.** [Primary report §2](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md#2-quantitative-performance-context), [raw](../allocation/static-leverage/_static_leverage_aftertax_results.json): 2006-06-21–2026-09-29, 1 bp/side, federal short-/long-term capital gains rates of 24%/15%, after-tax CAGR 11.73% vs static 1.3× 12.00% and SPY 10.40%; max drawdown on account values after annual tax payments and before terminal liquidation −58.0% vs −66.4% vs SPY −55.3%. At federal short-/long-term rates of 40.8%/23.8% it returned 10.80% versus 11.33% static. With $100k initial capital, it realized $87.2k short-term gains vs $0.9k static and needed 195 vs 110 sessions to recover in 2020. It failed the historical return-improvement comparator, while still beating SPY in this modeled period. The smaller drawdown is a potential benefit against the static leveraged comparison, but SPY's drawdown was smaller still and average exposure was not matched; the reduction does not establish timing skill.
**3. What has changed.** The need for a same-average-exposure static comparison was already identified; it limits the interpretation and does not erase the NO-GO. Funding, distribution and tax-model caveats in A23 apply.
**4. Test and use feasibility.** Same SSO/SPY input, availability, tax-lot, funding and instrument constraints as A23. Signal must be calculated at month-end and traded subsequently. Compare drawdown and after-tax return against same-date SPY and static matched exposure; that matched result is unknown and needs a separately authorized study.
**5. Windows and prior attempts.** Main 2006-06-21–2026-09-29 and synthetic 1993-02-01–2006-06-20 were used; latter gives 10.70% after tax vs SPY 8.89% and static 9.53%, subject to synthetic caveats. The original source paper used October 1928–October 2015 synthetic data per detail; exact endpoints need source verification. Previously proposed 2007–2012 is already inside the main window, not a fresh holdout. Only post-registration sessions count prospectively.
**6. Open questions.** Unknown matched-exposure results, actual historical distributions and future execution impact require separate specification and data verification. Do not treat return improvement as the sole possible objective of a risk overlay.

**Evidence and unknowns.** The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
