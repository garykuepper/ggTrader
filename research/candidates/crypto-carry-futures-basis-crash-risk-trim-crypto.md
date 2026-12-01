# B14. Crypto-carry (futures basis) crash-risk trim *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b14-crypto-carry-futures-basis-crash-risk-trim-crypto).

## Details

- Mechanism: Calculate the BTC futures basis daily as the annualized gap between the nearest CME futures contract and spot BTC. Use perpetual futures funding as a cross-check.
  - Trim BTC weight when the basis is in the top decile, the highest tenth of its recent values. For example, cut to 60 to 70% of target.
  - Restore the weight when the basis normalizes.
- The source supports a link between high carry and crash risk. The evidence does not support a negative expected return, so the rule cuts exposure and keeps some BTC.
- Sources: Schmeling, Schrimpf and Todorov, “Crypto Carry,” BIS WP 1087 (2023) and CEPR DP20719. The source was verified.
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
