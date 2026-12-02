# B14. Crypto-carry (futures basis) crash-risk trim *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b14-crypto-carry-futures-basis-crash-risk-trim-crypto).

## Details

- Mechanism: Calculate the BTC futures basis daily as the annualized gap between the nearest CME futures contract and spot BTC. Use perpetual futures funding as a cross-check.
  - Trim BTC weight when the basis is in the top decile, the highest tenth of its recent values. For example, cut to 60 to 70% of target.
  - Restore the weight when the basis normalizes.
- The source supports a link between high carry and crash risk. The evidence does not support a negative expected return, so the rule cuts exposure and keeps some BTC.
- Sources: Schmeling, Schrimpf and Todorov, "Crypto Carry," BIS WP 1087 (2023) and CEPR DP20719. The source was verified.
- Result as recorded: "a high crypto carry predicts future
  price crashes" (BIS findings), carry up to 60% p.a., driven by
  trend-chasing small investors and scarce arbitrage capital.
- Publication check: The *MS* 2026 publication was not confirmed.
- Data precedent: Borri et al. (arXiv 2510.14435) built carry from free Binance funding from 2020-08 to 2025-05.
- Why it's plausible: A high basis means many investors hold leveraged long positions. A drop can trigger margin calls and forced sales.
  - Leverage and limited arbitrage explain the mechanism independently of past price patterns.
- Data requirements: The core data are free. The batch identified these as its best available data.
  - Yahoo's continuous CME series, `BTC=F`, starts on 2017-12-18 (verified).
  - CME settlement prices aren't revised. The continuous series needs to account for switches from one contract to the next, and CME settles at a different time from 00:00 UTC spot prices.
  - Verified Binance perpetual funding files start in 2020-01.
  - Binance.com doesn't serve US persons for trading. Check the terms for research downloads.
  - Liquidation history is the preferred companion data, and only paid vendors offer it.
- How it differs from what's already been tried: #4 tried to earn carry in a position designed to offset directional price exposure. That was infeasible. The trim rule uses carry as a risk signal for a spot holding.
  - The signal measures leverage within crypto markets. The prior equity rules used VIX to control exposure.
  - The input also differs from the Extreme-greed Bitcoin de-risking entry, which uses a sentiment index, and from the Stablecoin stress signal entry, which uses events when a stablecoin moves away from its target price.
- Benchmarks to record in advance: Static BTC and a random trim with the same amount of time at reduced exposure.
- Evidence status: Crash predictability is peer reviewed.
- Rule correspondence: Close adaptation. The trim rule is untested.
- Implementation class: Retail. Take the signal from futures and trade spot BTC or an ETF.
- Validation stage: Literature only.
- Risk: High carry can persist through speculative booms, so a trim can give up substantial gains in a bull market.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: blocked
- Next action: If crypto is reopened, verify contract-level futures and spot timestamps and research-download terms before designing a frozen trim.

**Priority rationale.** Mechanistic crash-risk evidence and possible free inputs merit investigation, but the owner park and unverified implementation are decisive blockers.

**1. What it is and what it is for.** Trim an existing BTC allocation when annualized near-contract futures basis reaches its recent top tenth, cross-checking perpetual funding; related to #4 carry trading, B10 sentiment, B1 depeg and B15 issuance, but trades spot rather than the carry position.
**2. Original claim and local evidence.** The card records BIS WP 1087 (2023): high crypto carry predicts future crashes and carry reached up to 60% annualized. The proposed trim and negative expected returns are not established. The claimed 2026 journal publication was not confirmed. Local after-cost and after-tax returns/drawdowns against BTC and SPY, failed checks and halts are not stated.
**3. What has changed.** Available reported carry data and crash association support future investigation, not a reversal of #4's infeasible carry-trading conclusion. High carry can persist through rallies and a trim can sacrifice gains.
**4. Test and use feasibility.** Card reports Yahoo continuous BTC=F from 2017-12-18 and Binance funding from 2020-01; these are coverage claims, not evaluation endpoints. Continuous roll construction, actual expiry, settlement-vs-spot timing, venue integrity, publication availability and download terms need verification; liquidation history is reportedly paid. Model spot/ETF execution and taxes. Compare drawdown and after-tax return against static BTC, same-time-in-market random trims and SPY on identical dates. No dead-stock equity selection is involved.
**5. Windows and prior attempts.** The related Binance funding study covered 2020-08-01 through 2025-05-31 ([candidate #4, audit](crypto-perpetual-futures-funding-rate-carry-delta-neutral.md#candidate-audit-2026-12-02)); that study is not a test of B14. The BIS paper's exact sample and local related study windows are unknown; retrieve the paper and raw artifacts. Do not label a date interval fresh until checked; only post-registration sessions count prospectively.
**6. Open questions.** Specify basis lookback, decile calculation, trim magnitude, return threshold, execution and funding cross-check; verify sources and permissions before a study.
**Evidence.** [crypto-carry-futures-basis-crash-risk-trim-crypto.md](crypto-carry-futures-basis-crash-risk-trim-crypto.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), 2026-10-25 citation/data checks and B14 card; [next_steps.md](../../docs/next_steps.md#later), Later.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.
