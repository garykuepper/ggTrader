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
