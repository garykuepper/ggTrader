# A2. Commodity carry (standalone)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a2-commodity-carry-standalone).

## Details

- Prior draft: Part of item 2, Tier 1.
  - The register split the prior draft's idea into three signals with separate evidence. Do not assume they work as a single strategy without testing each separately.
- Mechanism: Go long commodity futures or ETFs in backwardation, when near-term futures cost more than later ones. In contango, when later futures cost more than near-term ones, sell short or stay out of the trade.
- Sources: Koijen, Moskowitz, Pedersen & Vrugt, *"Carry,"* *Journal of Financial Economics* 127 (2018). The review verified the paper and treated it as foundational. The paper covers commodities among other asset classes.
- Why it's plausible: The theory links carry to compensation for hedging pressure and to convenience yield, the value of having the physical commodity available.
- Data requirements: PDBC, GCC and DBC are feasible ETF proxies. They approximate the return linked to the shape of the futures curve.
- How it differs from what's already been tried: The rule uses a different asset class. Its structural driver does not depend on price action.
- Evidence status: Peer-reviewed.
- Rule correspondence: Direct for futures. Close adaptation for ETF proxies.
- Implementation class: Professional with futures. Retail with an ETF approximation.
- Validation stage: Literature only.
- Additional sources (batch 2026-09-23): Two independent reports in the 2026-09-23 batch proposed the mechanism again.
  - Gorton, Hayashi & Rouwenhorst, *"The Fundamentals of Commodity Futures Returns,"* *Review of Finance* 17(1), 35–105 (2013), links backwardation to low inventories under the Theory of Storage.
  - The second source is Basu & Miffre, *"Capturing the Risk Premium of Commodity Futures: The Role of Hedging Pressure,"* *Journal of Banking & Finance* 37(7), 2652–2664 (2013).
  - The review verified both papers and their bibliographic details.
  - One report proposed holding a fund designed to choose contracts along the futures curve, USCI or PDBC. Holding the product does not specify when a carry rule would trade. Use USCI as the benchmark that any carry rule has to beat.
  - The paper's carry signal needs second-month futures prices. Those prices have no free history because yfinance serves only live contracts.
  - A build with ETFs must approximate past roll yield with the ETF return minus the front-month `=F` return. Roll yield refers to the effect of replacing an expiring contract with a later one.
- Additional source (batch 2026-09-28): The Gemini scout proposed "dynamic commodity roll-yield timing" again. The report itself parked the idea.
  - The report adds Irwin, Sanders & Yan, *"The Cost of Rolling Commodity Index Futures,"* *Applied Economic Perspectives and Policy* 44(2), 856–878 (2022), on the cost rolls can impose on ETFs. The batch did not re-verify the paper.
  - The source does not change the limit on free second-month price history.

## Original status

Status: untriaged.
