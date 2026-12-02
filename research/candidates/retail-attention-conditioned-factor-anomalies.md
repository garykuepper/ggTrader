# 8. Retail-attention-conditioned factor anomalies — BUILT, BLOCKED ON LIVE DATA (2026-07-19)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#8-retail-attention-conditioned-factor-anomalies--built-blocked-on-live-data-2026-07-19).

## Details

- Result as recorded: Implemented as `retail_attention` strategy testing Da/Engelberg/Gao's
actual validated core finding (search-volume spikes → short-term buying
pressure) rather than the vaguer, unconfirmed "condition an unspecified
factor" framing below, `src/ggTrader/lab/google_trends_data.py`
(pytrends), full test coverage (19 tests, all passing against injected
fakes, the parsing/strategy logic is proven correct). Not resolved
yet: a small feasibility spot-check (39/40 rapid queries succeeded)
under-sampled Google's actual rate limiting; starting the real ~750-symbol
backfill immediately after triggered a 429 lockout that didn't clear on
retry (unlike a simple per-request rate limit, this looks like an IP-level
cooldown of unknown duration). Paused, not closed. Retry the backfill
(`scripts/google_trends_backfill.py`) in a later session once the block has
likely cleared, with more conservative pacing than the 2s/request already
used. Do not attempt IP rotation or other circumvention.
- Mechanism: Apply factors such as value or momentum only to stocks with unusually high retail attention.
  - Compare spikes in searches or web clicks with those for stocks that trade at similar volumes.
  - The theory is that traders do less to price away return differences where retail behavior dominates price formation.
- Sources: Da, Engelberg and Gao, "In Search of Attention" (JF 2011), validated Google search volume as a measure of retail attention.
  - The original submission's specific "Alpha Architect/ExtractAlpha" attribution and "9.8%→19.2%" value-spread figures could not be independently verified. Both remain unconfirmed.
- Data requirements: Google Trends is free. Commercial clickstream data are optional. The core idea does not require them.
- How it differs from what's already been tried: The attention measure decides where an existing factor applies. It is not a standalone technical rule. The rejected machine-learning gate used price and volume. This candidate uses an outside measure of who is trading.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: blocked
- Next action: Investigate permitted, reproducible point-in-time attention data and whether the documented Google Trends access block has cleared without circumventing it.

**Priority rationale.** An outside attention signal could add information, but data reproducibility and access constrain it.

**1. What it is and what it is for.** Original idea conditions a factor on retail attention; local implementation instead tests search spikes alone, so it is a related but different hypothesis. [Detail](retail-attention-conditioned-factor-anomalies.md#details) records 19 fake-data tests and 39/40 spot requests, followed by persistent HTTP 429 during an approximately 750-symbol backfill; neither validates returns. Source's alleged 9.8% to 19.2% spread is unverified.

**2. Original claim and local evidence.** Da, Engelberg and Gao's paper validates Google search volume as a measure of retail attention; that supports the attention measure, not the claimed 9.8% to 19.2% factor spread, which is unverified locally. The local implementation tested search spikes alone rather than conditioning a factor and obtained no valid return evidence: 19 tests used fake data, 39/40 spot requests succeeded, then a roughly 750-symbol backfill encountered persistent HTTP 429 responses. [Detail](retail-attention-conditioned-factor-anomalies.md#details).

**3. What has changed.** Existing code does not establish data usability. **4. Test and use feasibility.** Trend sampling, revisions, scaling and publication time, search-term identity, dead stocks and historic coverage are unknown; requests must respect service limits, with no IP rotation. Stock trading costs, taxes and execution need specification. **5. Windows and prior attempts.** No local backtest dates; source paper sample unknown, check paper. Any historical screen is exploratory and prospective sessions follow registration. **6. Open questions.** Specify attention measure, peer group, factor and freshness, and verify data and access before any separately approved backfill/test.

**Evidence.**

- [Detail](retail-attention-conditioned-factor-anomalies.md#details)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
