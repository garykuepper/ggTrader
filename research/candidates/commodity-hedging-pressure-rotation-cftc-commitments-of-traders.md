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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Map Friday-release CFTC histories to a point-in-time, survivorship-aware ETF universe and document contract mismatches.

**Priority rationale.** Position-based signal differs from failed commodity trend and public CFTC data exist, but ETF proxy and timing issues are substantial.

**1. What it is and what it is for.** Rank commodity ETFs by producer/merchant net short exposure at weekly CFTC release, fund a long-only sleeve from SPY; related A2 carry, A3 trend and A20 basis momentum. Original study is long-short futures, so ETF long-only is an adaptation.

**2. Original claim and local evidence.** Basu–Miffre 2013 supports mechanism, and 2025 conference slides cover 1992-01–2024-04 but are not a publication; their main specification requires options-implied variance. No local test of A18 or its after-tax matched SPY result established. Related A3, configured from 2013-01-01 to an unreported end, returned out-of-sample Sharpe 0.13 versus SPY 0.74, CAGR 1.0% versus 13.8%, and drawdown −37.0% versus −33.7%, with 27/50 gates passing; costs and taxes are unknown. The regime halt overrode the winner selected in 41/50 folds with the anchor; fold Sharpe ranged from −3.57 to 4.69 and aggregate WFE was undefined. Its end date and cost and tax provenance must be recovered before treating this as a fully pinned comparison. That failure is for a different signal and does not dispose of A18.

**3. What has changed.** CFTC archive availability makes a feasibility inventory possible; it does not validate a strategy or reverse A3.

**4. Test and use feasibility.** 2006-06-13 history reportedly in 2006–2016 archive; release-date Friday rather than Tuesday positions, with holiday schedules and release time checked individually. A September 2026 check reported DBC history only from 2026-05; a read-only check on 2026-12-02 found 119 Yahoo daily DBC rows from 2026-05-19 through 2026-11-05. Other ETF historical availability, fund closures, contract rolls, asset mapping, spreads, tax lots and costs remain unverified. Compare matched SPY, DBC and USCI, including realistic taxable fund treatment; dead-fund bias matters.

**5. Windows and prior attempts.** Slides window above used; original paper sample and local A3 exact end unknown, inspect sources/raw data. Historical overlap remains exploratory; forward scoring starts after registration.

**6. Open questions.** Unknown complete free ETF histories, report release timestamps, commodity matching and tax treatment; reconcile CFTC archives and fund prospectuses with local price data.

**Evidence.** [detail](../candidates/commodity-hedging-pressure-rotation-cftc-commitments-of-traders.md); [A3 report](../allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md) §§1–2; [snapshot](../RESEARCH_SNAPSHOT.md) §4; [historical DBC coverage check](../allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve-brief.md) “Candidate Strategy,” data requirements; current DBC coverage was checked read-only in `ohlcv`, filtered to `venue=yfinance` and `interval=1d`.

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
