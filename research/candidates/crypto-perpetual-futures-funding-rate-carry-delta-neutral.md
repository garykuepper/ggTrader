# 4. Crypto perpetual-futures funding-rate carry (delta-neutral) — INFEASIBLE for honest WFO (checked 2026-07-20)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#4-crypto-perpetual-futures-funding-rate-carry-delta-neutral--infeasible-for-honest-wfo-checked-2026-07-20).

## Details

- Result as recorded: Checked before building anything. Two corrections to the original framing:
(1) Binance.US does not offer perpetual futures at all (`ccxt.binanceus()`
reports `has['future']=False`, `has['swap']=False`, spot only, consistent
with US regulatory restrictions on retail crypto derivatives), so "Kraken
Futures/Binance US" was never really a two-venue choice: Kraken Futures is
the only option. (2) Kraken's historical-funding-rates data, verified via
both `ccxt`'s `fetchFundingRateHistory` (pagination stalls, no further
progress) and Kraken's own native API
(`futures.kraken.com/derivatives/api/v3/historical-funding-rates`
directly), only retains a rolling ~1 year of hourly records (earliest
available: 2025-07-13, as of this check on 2026-07-20; 8,912 hourly rows ≈
372 days). This project's WFO methodology needs 12-month train + 3-month
test *per fold*, with many folds for a credible result (every other
candidate this session got double-digit folds), 1 year of total history
supports essentially zero valid folds. Free third-party aggregators
(Coinalyze, CF Benchmarks' KFRI) don't offer bulk historical download;
paid ones (CoinAPI, back to ~2021) would still fall short of this
project's usual 2015-2020-era eval-window convention and require a paid
subscription regardless. Deprioritized pending either a much longer
free-data source or a paid-data decision, same class of blocker as
candidates #2 and #7 (infeasible for the required methodology, not an
engineering-effort problem).
- Terms: WFO is walk-forward optimization, repeated rounds of training and testing on later data.
- Data note from batch 2026-10-25: Kraken's API has the roughly 1-year limit.
  - The public Binance dumps at `data.binance.vision` have monthly BTCUSDT perpetual funding from 2020-01. The data were verified on 2026-10-25.
  - Binance.com does not serve U.S. persons for trading. The dumps do not revive the trade itself. They do make funding usable as a signal. See [B14](../WEB_RESEARCH_CANDIDATES.md#b14-crypto-carry-futures-basis-crash-risk-trim-crypto).
- Overlap: The parked crypto-carry idea is internal Rank 4 in [`RESEARCH_SNAPSHOT.md` §6](../RESEARCH_SNAPSHOT.md#6-internally-derived-candidate-ideas). This entry has more detail and citations. Check it before restarting the internal item.
- Mechanism: Buy spot and short a perpetual futures contract, or reverse the legs, to collect funding with offsetting price exposure.
  - Elevated funding has to persist over several periods. Do not enter on a single reading.
  - The original proposed venues were Kraken Futures and Binance US, both already integrated. Kraken Futures is the only option.
- Sources: Schmeling, Schrimpf and Todorov, "Crypto Carry," BIS WP 1087 and Management Science. Annualized carry reaches 40–60% and varies widely. The paper does not support the original submission's stable "8–10% mean".
- Follow-up: The 2025 study (arXiv 2510.14435) reports an annualized Sharpe of 6.45 over the full 2020–2025 sample, 4.06 from 2024 and a negative Sharpe in 2025. Sharpe is return relative to volatility.
  - Traders are arbitraging away the easy, crowded version of the trade. Any test should account for that decay. Do not assume the historical average holds.
- Data requirements: The original write-up proposed free or cheap data from the exchange APIs already integrated. The depth and venue checks limit what those APIs can support.
- How it differs from what's already been tried: The return comes from carry with offsetting positions. The strategy does not time price moves and was the first candidate without a bet on price direction.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Keep crypto parked; if the owner reopens crypto research, check sufficiently deep funding and execution history for an accessible U.S. venue before proposing a carry test.

**Priority rationale.** The owner has paused crypto research ([next steps](../../docs/next_steps.md#later)); potential diversification is also offset by limited accessible execution history and instrument complexity.

**1. What it is and what it is for.** Offset spot and perpetual futures exposures to collect funding; related to B14's use of funding as a risk indicator. [Phase 4](../../docs/archive/phase4_funding_carry.md) records a local trading test. On 2026-07-20 Kraken returned about one year, 8,912 hourly rows from 2025-07-13, and Binance.US did not offer perpetuals. Paper claims are venue/sample-dependent; reported later weakening is not a local result.

**2. Original claim and local evidence.** The original submission described a stable 8–10% mean annualized carry. The BIS paper's futures/spot carry measure is a different quantity from funding payments and varies widely. The 2025 follow-up's §3.9, Figure 2 reports Binance BTC data from 2020-08-01–2025-05-31, annualized Sharpe 6.45 over the full sample, 4.06 from 2024 and negative Sharpe in 2025; mean funding return was about 8% with 0.8% volatility. This observed sample mean does not establish stable future funding. The local Phase 4 real-funding run reported +0.45% return after trade fees, Sharpe 4.44, −0.05% drawdown, $111.88 in fees and eight trades on 2025-05-15–2026-05-15; it simulated hourly funding with daily bars. The [verdict register](../VERDICT_REGISTER.md#study-crypto-funding-carry) classifies the evidence and protocol as unresolved: no raw result artifact or registered brief was found, and Sharpe annualization is unknown. The separate basis proxy is not quotable and shared no trade events with the real-funding run; its smooth accrual can inflate Sharpe. The local check found about one year of Kraken funding history and no Binance.US perpetuals; venue-level tradeability remains unresolved. [2025 paper §3.9, Figure 2](https://arxiv.org/html/2510.14435v1); [detail](crypto-perpetual-futures-funding-rate-carry-delta-neutral.md#details).

**3. What has changed.** Binance.com funding dumps from 2020-01 were checked 2026-10-25, useful as a signal, but not proof of an accessible trade. **4. Test and use feasibility.** Verify current lawful venue eligibility, both legs, margin/liquidation, funding timestamps, stablecoin/counterparty exposure, fees, slippage and taxable treatment; 2026 checks are historical, not a current assertion. **5. Windows and prior attempts.** Paper follow-up reports the exact sample 2020-08-01–2025-05-31, with Sharpe 6.45 over the full sample, 4.06 from 2024 and negative in 2025. The local real-funding evaluation was 2025-05-15–2026-05-15; historical data is exploratory and post-registration sessions prospective. **6. Open questions.** Specify persistence threshold, direction, hedge frequency and risk limits after resolving data and execution constraint.

**Evidence.**

- [2025 paper §3.9, Figure 2](https://arxiv.org/html/2510.14435v1)
- [Detail](crypto-perpetual-futures-funding-rate-carry-delta-neutral.md#details)
- [Phase 4 report](../../docs/archive/phase4_funding_carry.md)
- [Funding carry verdict](../VERDICT_REGISTER.md#study-crypto-funding-carry)
- [Owner crypto pause](../../docs/next_steps.md#later)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
