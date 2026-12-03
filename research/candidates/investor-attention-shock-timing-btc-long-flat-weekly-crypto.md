# A25. Investor-attention shock timing (BTC long/flat, weekly) *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a25-investor-attention-shock-timing-btc-longflat-weekly-crypto).

## Details

- Mechanism: Measure weekly attention to "Bitcoin" relative to the prior four-week average on a standardized scale. Decide weekly. Hold BTC (Bitcoin) above a fixed threshold and cash in Treasury bills otherwise.
  - The paper tests the predictor. The paper does not test the proposed switch between Bitcoin and cash against a static BTC holding after costs.
- Sources: Yukun Liu and Aleh Tsyvinski, "Risks and Returns of Cryptocurrency," *RFS* 34(6), 2021 (NBER w24877). The citation was verified.
- Result as recorded: Corrected:
  the effect is one week ahead (+1.84% per SD of searches), not 1–2 weeks.
  Same paper as A16: its time-series momentum coefficient (+3.16% per SD of
  the current week's return) is *larger* than the attention one.
- Terms: SD is standard deviation. Time-series momentum in A16 uses BTC's own recent returns.
- Decay context: Neither Bianchi, Guidolin and Pedio (*EJF*, 2022) nor a 2026 SSRN paper on the shift in predictability to macro drivers after 2019 was checked.
- Why it's plausible: Retail investors often drive the next change in price, and BTC has no cash flows.
  - The rationale is weaker after 2024 because ETF (exchange-traded fund) and advisor flows dilute retail attention.
- Data requirements: Google Trends is free. The values do not reflect what was available on each date because the download window changes their scale.
  - The repo's equity `retail_attention` work (#8) was already blocked by this limitation of Trends data.
  - Wikipedia "Bitcoin" pageviews are available from 2015-07-01. The verified pageview series is stable and does not get revised.
  - Wikipedia pageviews are an unvalidated substitute for the paper's measure.
- How it differs from what's already been tried: Attention is not a price signal and tends to move with recent returns.
  - Drop the idea as a momentum variant unless it adds value over A16 (1 to 4 week BTC momentum) on the same days.
- Evidence status: The predictor is peer reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.
- Kill risk: 10 to 25 switches per year could cost about 0.6% per round trip. Nearly all gains would be short-term.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Keep crypto parked and, if reopened, check a timestamped attention series against BTC momentum before specifying a trade.

**Priority rationale.** Peer-reviewed predictor evidence does not establish the proposed after-cost switch and its attention proxy is unvalidated.

**1. What it is and what it is for.** Weekly standardized Bitcoin attention relative to the previous four weeks determines BTC versus Treasury bills; A16 is the same-period momentum comparator. [Detail](#details).
**2. Original claim and local evidence.** The page reports Liu and Tsyvinski's one-week-ahead search coefficient +1.84% per standard deviation and momentum coefficient +3.16%; it does not establish an investable rule or compare it after costs and taxes to BTC or SPY. Source sample dates and exact regression context are unknown; inspect paper and tables. No local BTC attention run is stated. The related [candidate 8 equity attention attempt](retail-attention-conditioned-factor-anomalies.md#candidate-audit-2026-12-02) used fake data in 19 tests; its roughly 750-symbol Google Trends backfill encountered a persistent HTTP 429 access block. Neither result tests this BTC rule.
**3. What has changed.** The owner has paused crypto research ([next steps](../../docs/next_steps.md#later)). Wikipedia pageviews from 2015-07-01 are recorded as stable, but their equivalence to Google Trends is unverified. A substitute does not prove the paper's result applies.
**4. Test and use feasibility.** Verify point-in-time publication and time-zone cutoff, Google Trends normalization and any revisions, pageview reliability, BTC venue, fees and slippage, Treasury-bill access and taxable short-term turnover. Page estimates 10–25 switches/year and 0.6% round-trip, not measured results. Dead coin selection is inapplicable to BTC-only, though venue failures matter.
**5. Windows and prior attempts.** Source sample endpoints and local prior attention study endpoints are unknown; retrieve source and prior study. BTC/pageview dates since 2015 may already have been examined; establish unused dates rather than assert them. Only post-registration sessions are forward scoring.
**6. Open questions.** Fix normalization, threshold, weekly decision and execution time, source and benchmark; validate source timing and compare BTC momentum, BTC buy-and-hold and SPY on identical dates after costs and taxes if owner reopens crypto.

**Evidence and unknowns.** [Owner crypto pause](../../docs/next_steps.md#later). The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
