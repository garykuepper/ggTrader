# A16. Bitcoin time-series momentum *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a16-bitcoin-time-series-momentum-crypto--see-scope-note).

## Details

- Mechanism: Hold spot Bitcoin (BTC) when its trailing 1–4-week return is positive and hold cash otherwise.
  - Freeze a single lookback, the period over which past returns are measured. Do not test a series of lookbacks to pick a winner.
- Sources: Yukun Liu and Aleh Tsyvinski, "Risks and Returns of Cryptocurrency," Review of Financial Studies 34(6), 2689–2727 (2021). Checked against NBER WP 24877.
- Result as recorded: Correction to the report: the 1–4-week
  momentum result holds for Bitcoin. For Ethereum it is significant only at 1
  day, and for Ripple only at 1–5 days, so treat it as a BTC-only rule.
- Practitioner source: Grayscale's 50-day moving average (MA) study. Grayscale is an issuer with a commercial interest.
- Why it's plausible: Bitcoin has no cash flows to anchor valuation. Adoption news spreads slowly, and traders can follow each other's moves.
  - The main potential benefit is avoiding drawdowns of 80–90%. A drawdown is a drop from an earlier peak.
- Data requirements: Free. The database already has the data.
- How it differs from what's already been tried: Time-series momentum follows the asset's own trend. This rule applies it to a different asset class.
  - The nearest closed studies are the `leveraged_trend_*` tests and equity momentum sorts. The leveraged tests failed because of leveraged-fund decay. They did not fail on the trend logic.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.
- Additional sources (batch 2026-09-28): The reports proposed the rule again as "crypto TSMOM long/flat," or time-series momentum with a long position or cash.
  - Han, Kang and Ryu, SSRN 4675565 (December 2023), since retitled "Momentum in the Cryptocurrency Market: A Comprehensive Analysis under Realistic Assumptions."
  - Result as recorded: The abstract is verified: long-only market
    TSMOM with a 28-day lookback and 5-day hold gives Sharpe 1.51 vs 0.84 for
    the market, net of realistic costs. Cross-sectional momentum is "almost
    non-existent." The report's quote on the short side losing money is
    unverified (full text blocked).
  - Terms: Sharpe is return relative to volatility. Cross-sectional momentum compares assets with one another.
  - The 28/5 setting is the best of a grid of settings. Freeze a range near that setting and discount the best result for the search.
  - Companion sizing source: Grobys, Kolari, Sandretto, Shahzad and Äijö, "Cryptocurrency momentum has (not) its moments," Financial Markets and Portfolio Management 39(4), 443–476 (2025).
  - Result as recorded: verified: volatility management mitigates crypto momentum crashes.
    The paper is about cross-sectional momentum, so applying it to this rule
    is an extrapolation.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Keep crypto parked and inventory existing BTC evidence and source samples if the owner reopens crypto research.

**Priority rationale.** Simple transparent rule and published evidence, but current owner direction blocks crypto and data and costs remain unverified.

**1. What it is and what it is for.** Hold BTC if its own trailing 1–4 week return is positive, otherwise cash; choose one lookback before study. Related A15, A22 and crypto overlays B9/B14.

**2. Original claim and local evidence.** Liu–Tsyvinski source records BTC momentum at 1–4 weeks; do not extend claim to ETH or XRP. Han et al. abstract reports 28-day lookback, five-day hold Sharpe 1.51 vs market 0.84 net costs, but chosen as best of a grid, not an untouched result; taxes and source sample endpoints unknown. No local after-tax same-date SPY result established. Cross-sectional vol-management finding extrapolates to this rule.

**3. What has changed.** The corroboration changes research interest, not permission to proceed or historical validity.

**4. Test and use feasibility.** Check venue-specific BTC coverage and continuous 24-hour decision/execution timing, spreads, taxes and cash yield. Single BTC is not a stock-selection universe; account for venue history and asset continuity. Compare after-tax BTC and SPY on identical dates.

**5. Windows and prior attempts.** The source paper sample remains unknown. The [verdict register](../VERDICT_REGISTER.md#study-crypto-pipeline) records a BTC-only pipeline run reporting 1.37% CAGR versus roughly 74% annualized buy-and-hold, with unpinned dates and missing run folders; the specific 1–4-week rule is not established by that run. The [archived roadmap](../../docs/archive/roadmap-pre-lab.md) also reports a BTC trend filter underperforming unfiltered trading; its evaluation dates and evidence provenance require reconstruction. Neither establishes an after-tax SPY comparison. Obtain primary texts and inspect original run evidence. Fix a single lookback without claiming reused history is fresh; only post-registration sessions count prospectively.

**6. Open questions.** Unknown exact implementation, trade time, source dates, tax and market data availability; inspect source, reports and venue bars once owner reopens.

**Evidence.** [detail](../candidates/bitcoin-time-series-momentum-crypto.md); [next steps](../../docs/next_steps.md) owner decisions.

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
