# A17. ENSO-conditioned soft-commodity allocation

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a17-enso-conditioned-soft-commodity-allocation).

## Details

- Mechanism: Use the state of El Niño–Southern Oscillation (ENSO) and price measures to forecast coffee, cocoa, sugar, cotton and orange-juice futures. Use the National Oceanic and Atmospheric Administration's Niño 3.4 measure of ENSO and a ridge model, a regression that limits coefficient size.
- Sources: Mohit Apte, *"ENSO Signals and Out-of-Sample Predictability in Soft Commodity Futures,"* SSRN 6789516 (2026).
- Verified: Cost-adjusted OOS Sharpe was 1.05. ENSO adds about 0.10 to the Sharpe of a model that uses only prices. Climate alone adds negligible predictive value. The study includes a fixed holdout from 2023 to 2026.
- Terms: OOS is out of sample, meaning the model did not train on those data. Sharpe is return relative to volatility. A holdout is a set of data reserved for testing.
- Mechanism support: Ubilava's work in the American Journal of Agricultural Economics (AJAE) on ENSO and wheat prices.
- Why it's plausible: ENSO changes slowly and affects crop supply independently of the market. Its measurements are public.
- Data requirements: Feasibility risk.
- The paper used Intercontinental Exchange (ICE) futures from Datastream and Wharton Research Data Services (WRDS).
- The retail ETN (exchange-traded note) proxies for coffee, cocoa and cotton were mostly delisted. The remaining products are CANE (sugar), CORN, SOYB and WEAT, all already in `ohlcv`.
- Price measures account for most of the reported predictive gain.
- How it differs from what's already been tried: The predictor is a measured climate state. The model does not use harvest or planting seasonality as its predictor. The parked idea about that seasonality had an off-topic citation.
- Evidence status: Working paper.
- Rule correspondence: Close adaptation.
- Implementation class: Professional. Retail products can only approximate the rule.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; the ETF proxies don't cover most of the studied
contracts.
