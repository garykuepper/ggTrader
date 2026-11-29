# Bankruptcy candidate screen

Identify possible matches by normalized company name and filing year. Match filing year
to the year of an ended stock's last bar, then check candidates against the actual plan later.
Use release 1 and names from McGill load 2, because CRSP and stock spans have no company names.
No strategy returns or trades are evaluated; the accounting fields below are checker placeholders.

2026-11-28 amendment: Also match the first six CUSIP characters when filing year is within one
year of the last stock date. Both routes produce unverified candidates, not loss assignments.

- eval_start: 2000-01-01
- eval_end: 2022-12-31
- max_leverage: 1.0
- benchmark: SPY (not applicable)
- costs: 0 bps per side (not applicable)
- family_size: 1
