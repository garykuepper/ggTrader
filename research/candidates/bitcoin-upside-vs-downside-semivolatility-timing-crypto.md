# A15. Bitcoin upside-vs-downside semivolatility timing *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a15-bitcoin-upside-vs-downside-semivolatility-timing-crypto--see-scope-note).

## Details

- Mechanism: Size exposure to spot Bitcoin (BTC) using realized semivariance, the sum of squared returns on one side of zero. Compute upside semivariance from price gains and downside semivariance from price declines.
  - Cut exposure when downside volatility rises. Do not cut it for explosive upside volatility.
  - The paper reportedly includes a version capped at 1.0x.
- Sources: Daniel Batista da Silva and Marcelo Fernandes, "Upside Risk and Return Timing in Bitcoin," SSRN 7226305 (August 2026).
  - The paper exists. The author's page records a request for revisions and resubmission at Economics Letters.
- Result as recorded: The report's figures (Sharpe
  0.740 → 0.811, Sortino 1.256 → 1.704, 100%-cap spec) are unverified. The
  abstract says only "substantially stronger risk-adjusted performance".
- Terms: Sharpe is return relative to volatility.
- Why it's plausible: Positive jumps in crypto prices carry favorable information. A rule that treats up and down moves alike may cut exposure too much.
- Data requirements: Free daily BTC data. The database already has crypto OHLCV, or open, high, low, close and volume.
- How it differs from what's already been tried: The rule sizes exposure asymmetrically in a different asset class. The rule does not determine whether to allow entry.
- Evidence status: Working paper under revision and resubmission (R&R).
- Rule correspondence: Direct if the capped specification is confirmed.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged. Pull the PDF to confirm the numbers before any build.
