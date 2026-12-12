# Filing timestamps

Can the held insider-trade rows be given an SEC acceptance clock by their filing ID?

- [Audit brief](2026-12-11-filing-timestamps-brief.md)
- [Coverage report](2026-12-11-filing-timestamps.md)
- [Raw coverage counts](_filing_coverage.json)
- [Read-only driver](code/run.py)

From the repository root, with the database connection configured for the host:

```bash
scripts/run_capped.sh .venv/bin/python research/audits/filing-timestamps/code/run.py \
  --eval-start 1900-01-01 --eval-end 2026-12-11
```

The driver reads the current transaction table and the retained files. The raw
coverage JSON records which files were read and when the database was queried.

## SEC bulk submissions follow-up

- [Bulk coverage report](bulk/2026-12-12-filing-timestamps-bulk.md)
- [Raw bulk coverage and fingerprints](_bulk_form4.json)
- [Extractor and read-only coverage driver](code/bulk_form4.py)

The build record and compact Parquet table are in
`/media/thesix/ggTrader-data/filing-timestamps-sec-bulk-2026-12-12/`.
The extracted timestamps record the clocks stated in SEC submissions. The
report records the index checks and unresolved availability evidence.
