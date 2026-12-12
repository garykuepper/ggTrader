# B2 country ETF event inputs

This study checks whether dated Federal Reserve statements and U.S.-listed country fund prices
can support two proposed entry rules. The [brief](2026-12-11-fomc-country-etf-reaction-brief.md)
records why both remain unregistered.

- [Event table](_event_table.csv) with one row per workbook date and country fund
- [Statement clocks and market-data requests](_event_calendar.json), with source links and
  fingerprints
- [Bar timing evidence](_sampled_bar_availability.csv), with the end of each bar and the time this
  check retrieved it

## Rebuild the event table

Run from the repository root using the held workbook and the checked-in evidence calendar.

```bash
.venv/bin/python research/stock-signals/fomc-country-etf-reaction/code/run.py \
  --workbook /media/thesix/ggTrader-data/data-source-verification-phase4-2026-12-10/sffed-usmpd-USMPD.xlsx \
  --eval-start 1994-02-04 --eval-end 2026-10-28
```

The workbook SHA-256, its file fingerprint, is
`2b91297c42cf692dd74f65eabf7ee97f81d452676e23fa02edb222bfa60f0d0a`.
The raw source responses stay outside the repository. The evidence calendar names their dated
download folders and the fingerprint of each manifest, which lists every request in that folder.
