# A10. Month-end Treasury duration sleeve (IEF/TLT, last 3 trading days)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a10-month-end-treasury-duration-sleeve-ieftlt-last-3-trading-days).

## Details

- Mechanism: Buy IEF (or TLT) at the close about 4 trading days before month-end and sell at the close on the last trading day.
- Hold cash otherwise.
- The paper tested Treasury bonds financed through repo, a short-term loan arranged through a sale and repurchase. Treasury exchange-traded funds (ETFs) are a close adaptation.
- Sources: Jonathan Hartley & Krista Schwarz, *"Predictable End-of-Month Treasury Returns,"* SSRN 3440417 (Nov 2019), sample 1990–2018.
- Verified: Sharpe around 1, about 20 bp of excess return per month at the 10-year maturity and 0.25% per month over the last 3 days.
- Terms: Sharpe is return relative to volatility. A bp is a basis point, one hundredth of a percentage point.
- Practitioner corroboration: Allocate Smartly (Oct 2019), which found the TLT effect had moved one day earlier after 2014 (unaudited).
- Federal Reserve Bank of New York's Liberty Street Economics (Sept 2024) documents month-end Treasury volume about 46% higher since 2020. The volume supports the explanation based on trading demand. The study did not test returns.
- Why it's plausible: Bond indexes extend their duration, a measure of sensitivity to interest rates, at month-end. Insurers and funds that track the indexes buy duration on predictable dates, as do balanced funds when they rebalance.
- Return skew is slightly positive, which means the larger extremes tend to be gains. The positive skew argues against the idea that the premium compensates investors for crash risk.
- Data requirements: Free.
- Adjusted closing prices for IEF and TLT are already in `ohlcv` from 2010. A trading calendar is the only other input.
- Enter and exit at the close, which fits the 12:45 PT pre-close run.
- How it differs from what's already been tried: The rule uses calendar-driven demand for Treasuries. The closed A5 study timed duration with the yield-curve slope and market conditions. The rule also differs from an equity signal.
- The closest closed study is A7. It tested Treasury returns before Federal Open Market Committee (FOMC) events. The result was weak even on the specified day.
- Evidence status: Working paper.
- Rule correspondence: Close adaptation from cash Treasuries to ETFs. The paper finds the best balance of risk and return at maturities of 2 to 5 years, so IEF is probably a better proxy than TLT.
- Implementation class: Retail.
- Validation stage: Literature only. The preliminary check was positive in both windows (see the [batch table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control)).
- Study report: [Month-end Treasury test](../allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md) (2026-09-24).
- Terms: OOS is out of sample. MaxDD is maximum drawdown, the largest peak-to-trough loss. WFO is walk-forward optimization. Winner stability of 5/17 means the most common winning setting was selected in 5/17 folds, or rounds of tuning and testing.

## Original status

Status: CLOSED NO-GO (2026-09-24), `research/allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md`. Standalone premium held OOS (frozen IEF rule Sharpe 0.96 at 1 bp), but the SPY-funded overlay added nothing (0.909 vs 0.896, worse MaxDD) and the WFO halted with winner stability 5/17.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Preserve the NO-GO and document any proposed cash-funded construction as a separate allocation question.

**Priority rationale.** Measured standalone effect but the actual SPY-funded construction failed its registered drawdown criterion and WFO halted; changing the funding is a different question.

**1. What it is and what it is for.** IEF/TLT long at month-end, cash otherwise; related to A7, A11, A12 and evaluation method C4. The original paper used repo-financed Treasury bonds, so ETFs are an adaptation (candidate detail §Details).

**2. Original claim and local evidence.** Fact: original 1990–2018 sample; local report 2026-09-24 §§1–2 gives configured evaluation 2021-01-31–2026-04-30, with actual frozen observations 2021-02-01–2026-04-30: 80/20 SPY/IEF overlay Sharpe 0.909 vs SPY 0.896, CAGR 14.6% vs 14.7%, max drawdown −24.9% vs −24.5%, at 1 bp per side; tax accounting is not reported. Standalone IEF Sharpe 0.96, CAGR 2.6%, drawdown −2.2%, cash at zero. WFO out-of-sample fold bounds 2022-01-31–2026-04-30 returned Sharpe 0.61 vs SPY 0.79, CAGR 3.1% vs 13.2%, drawdown −7.4% vs −22.1%, 13/17 gates, halt marked in fold 8, the second consecutive negative OOS Sharpe, and continuing through fold 12, winner 5/17 against the historical registered threshold of 8/17; 5 bp per side slippage, zero fees, taxes unreported. Criterion 3 failed on halt and winner stability, criterion 4 on overlay drawdown, and criterion 5 on the 3 bp robustness test. At 3 bp per side the overlay Sharpe was 0.898 versus SPY 0.896, CAGR 14.4% versus 14.7%, and drawdown −25.0% versus −24.5% over 2021-01-31–2026-04-30. The standalone test passed its criterion with Sharpe 0.78, CAGR 2.1% and drawdown −2.3%; the overlay drawdown caused the robustness failure. Taxes were unreported. TLT fallback reached −11.2% drawdown and is miscalibrated for low exposure (§4); it does not remove halt or instability.

**3. What has changed.** Fact: fallback flaw identified, but alone does not overturn the verdict. Inference: cash-funded research requires a different counterfactual and does not erase the SPY-funded failure.

**4. Test and use feasibility.** ETFs and calendar are plausible free inputs; adjusted-price availability, executable close fills, tax lots and costs need verification. Cash earned zero; actual T-bill yield was not modeled. Equity dead-stock issue is not the principal selection issue for these ETFs; fund continuity and distributions still matter.

**5. Windows and prior attempts.** Raw frozen-rule observations cover 2011-01-03–2018-12-31, 2019-01-02–2021-01-29 and 2021-02-01–2026-04-30; configured start is 2021-01-31, and WFO fold bounds are 2022-01-31–2026-04-30. Historical intervals are used; only sessions after a future registration could be prospective.

**6. Open questions.** Unknown: tax and cash yield; inspect raw JSON, driver and tax ledger before a new design.

**Evidence.** [detail](../candidates/month-end-treasury-duration-sleeve-ief-tlt-last-3-trading-days.md); [report](../allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md); [raw results](../allocation/month-end-treasury/_month_end_treasury_results.json); [archived driver](../programme/vectorbt-engine/legacy-scripts/month_end_treasury_wfo.py).

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
