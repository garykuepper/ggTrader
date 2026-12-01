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
