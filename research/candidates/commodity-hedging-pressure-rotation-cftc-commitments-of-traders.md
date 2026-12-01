# A18. Commodity hedging-pressure rotation (CFTC Commitments of Traders)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a18-commodity-hedging-pressure-rotation-cftc-commitments-of-traders).

## Details

- Mechanism: Once a week, rank commodities that have a liquid, unlevered US exchange-traded fund (ETF) as a proxy. The rank measures how far the short positions of producers and merchants exceed their long positions.
- Use the Commodity Futures Trading Commission's (CFTC) Disaggregated Commitments of Traders (COT) report. Date the observations by their Friday release. Do not use the Tuesday position date.
- Use SPY to fund a separate allocation to the top-ranked commodities. Keep the rest in SPY.
- The paper tests a futures factor with long and short positions. The proposed long-only selection of funds is a close adaptation.
- Sources: Basu & Miffre, *"Capturing the Risk Premium of Commodity Futures: The Role of Hedging Pressure,"* *Journal of Banking & Finance* 37(7), 2652–2664 (2013). The citation was verified and also supports the mechanism in A2.
- Recent corroboration: Dossani, Kang & Pan, *"Hedging Pressure, Variance Risk Premia, and Expected Futures Returns in the Commodity Market."*
  - The source is conference slides only, from the J.P. Morgan Center for Commodities symposium, Aug 2025. The data run from Jan 1992–Apr 2024, and the slides say "more robust after 2009".
  - The main specification needs options-implied variance, the price variability inferred from options prices. Do not cite the slides as a publication or import that part of the specification.
- Why it's plausible: Producers compensate speculators for taking price risk. The insurance premium does not depend on inefficiency in equity markets.
- Data requirements: The CFTC Disaggregated COT history is free and verified. The 2006-06-13 start is available only in the combined 2006–2016 zip archive. Annual files start in 2010.
  - The study also needs ETF prices. DBC is in `ohlcv` only from 2026-05. The single-commodity funds need historical prices added.
  - The main risk is that the funds replace expiring futures on different schedules and use different contract maturities from those in the paper.
- How it differs from what's already been tried: The signal uses positions rather than prices. The nearest closed study is `commodity_trend` (A3), which found no basis to proceed with 12-1 price momentum on a similar set of ETFs.
  - A18 differs from A2 carry. Both rely on the same explanation about hedging pressure.
  - Benchmark against A3's result, USCI and buy-and-hold DBC.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail. The funds approximate the paper's contracts.
- Validation stage: Literature only.

## Original status

Status: untriaged; shortlist.
