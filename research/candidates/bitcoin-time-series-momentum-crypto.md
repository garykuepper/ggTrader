# A16. Bitcoin time-series momentum *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a16-bitcoin-time-series-momentum-crypto--see-scope-note).

## Details

- Mechanism: Hold spot Bitcoin (BTC) when its trailing 1–4-week return is positive and hold cash otherwise.
  - Freeze a single lookback, the period over which past returns are measured. Do not test a series of lookbacks to pick a winner.
- Sources: Yukun Liu and Aleh Tsyvinski, “Risks and Returns of Cryptocurrency,” Review of Financial Studies 34(6), 2689–2727 (2021). Checked against NBER WP 24877.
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
- Additional sources (batch 2026-09-28): The reports proposed the rule again as “crypto TSMOM long/flat,” or time-series momentum with a long position or cash.
  - Han, Kang and Ryu, SSRN 4675565 (December 2023), since retitled “Momentum in the Cryptocurrency Market: A Comprehensive Analysis under Realistic Assumptions.”
  - Result as recorded: The abstract is verified: long-only market
    TSMOM with a 28-day lookback and 5-day hold gives Sharpe 1.51 vs 0.84 for
    the market, net of realistic costs. Cross-sectional momentum is "almost
    non-existent." The report's quote on the short side losing money is
    unverified (full text blocked).
  - Terms: Sharpe is return relative to volatility. Cross-sectional momentum compares assets with one another.
  - The 28/5 setting is the best of a grid of settings. Freeze a range near that setting and discount the best result for the search.
  - Companion sizing source: Grobys, Kolari, Sandretto, Shahzad and Äijö, “Cryptocurrency momentum has (not) its moments,” Financial Markets and Portfolio Management 39(4), 443–476 (2025).
  - Result as recorded: verified: volatility management mitigates crypto momentum crashes.
    The paper is about cross-sectional momentum, so applying it to this rule
    is an extrapolation.

## Original status

Status: untriaged.
