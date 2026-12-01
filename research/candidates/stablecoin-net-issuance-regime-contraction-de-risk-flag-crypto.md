# B15. Stablecoin net-issuance regime / contraction de-risk flag *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b15-stablecoin-net-issuance-regime--contraction-de-risk-flag-crypto).

## Details

- Mechanism: Measure the net change in combined USDT and USDC supply over the prior 7 to 28 days.
  - In the exposure rule, the report's better-supported B2, cut BTC weight when supply contracts past a threshold. Never increase exposure.
  - The report's A4 entry rule sets full weight on expansion. The case for A4 is weaker because the evidence disputes the direction of causality.
- Sources: Griffin and Shams, *JF* 75(4), 2020, used hourly data from 2017–18. The source was not re-checked.
  - Ante, Fiedler and Strehle, *FRL* 41, 2021, studied issuance events. The source was unchecked.
  - Saggu, *FRL* 49, 2022, studied the minutes after mints. The source was unchecked.
  - Counterevidence: Kristoufek, *FRL* 43, 2021, was verified. The study found no support for stablecoins boosting prices. Issuance reacts to prices.
  - All of the published evidence is intraday or event-based. The daily rule has a proposed mechanism only.
- Why it's plausible: Stablecoins provide the cash side of offshore crypto trades. Net issuance can stand in for new dollar capital.
  - If Kristoufek is right, the signal reflects earlier price momentum. The rule must beat A16 to rule out that explanation.
- Data requirements: The chain records mint and burn events, when coins are created and removed. The records are available from the time of each event and do not change.
  - Rebuild supply from the chain from about 2019. Aggregator series may be revised.
- How it differs from what's already been tried: The prior ideas also use stablecoins. B1 uses events when a stablecoin moves away from its target price. B11 uses stablecoin trading volume to forecast volatility. The new input is supply growth as an estimate of flows.
  - Consider testing B1, B11 and B14 together as one overlay family with one pre-registered winner in place of three separate studies.
- Evidence status: Peer reviewed for intraday effects. Direction disputed.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low.
