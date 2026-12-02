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

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: Keep crypto parked and verify the paper's capped specification and statistics if the owner reopens crypto research.

**Priority rationale.** Potential downside-risk application but unverified source figures and explicit owner crypto pause.

**1. What it is and what it is for.** Scale spot BTC using separate upside/downside realized semivariance; related A16 and B9. Risk overlay aims at drawdown as well as return.

**2. Original claim and local evidence.** 2026 working paper abstract claims improved risk-adjusted performance; reported Sharpe 0.740→0.811 and Sortino 1.256→1.704 and 1.0 cap are unverified, so do not treat them as established. No local after-tax BTC or SPY comparison found; original sample unknown.

**3. What has changed.** No data discovery overrides the crypto pause or validates those figures.

**4. Test and use feasibility.** Daily BTC data claimed available, but venue, coverage, UTC timestamp, spot trading hours, execution, spread, tax lots and suitability of 1.0 cap require checks. Single BTC has no stock dead-stock universe; venue and asset continuity still matter. Any later study must show return and drawdown versus matched SPY and BTC after costs and taxes.

**5. Windows and prior attempts.** Paper sample and related local BTC testing windows unknown; obtain full paper and inventory attempts before any new analysis; only post-registration sessions are forward-scored.

**6. Open questions.** Unknown exact signal, cap, figures, sample and current venue data; resolve with primary PDF and read-only data inventory if owner reopens crypto.

**Evidence.** [detail](../candidates/bitcoin-upside-vs-downside-semivolatility-timing-crypto.md); [next steps](../../docs/next_steps.md) owner decisions.

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
