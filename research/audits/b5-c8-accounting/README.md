# B5/C8 accounting audit

**Question:** Can the existing accounting path support an allocation comparison?

**Kind:** audit. **Status:** open; accounting acceptance blocked. **Category:** audits (placement row 3).

The [brief](2026-12-03-b5-c8-accounting-brief.md) describes six synthetic examples;
the [audit and acceptance record](2026-12-03-b5-c8-accounting.md) records their results and blockers.
The [raw JSON](_b5_c8_accounting_results.json) identifies the examined source and execution.

Reproduce from the repository root with the editable host environment:

    .venv/bin/python research/audits/b5-c8-accounting/code/run.py --eval-start 2023-01-01 --eval-end 2025-12-31 --out /tmp/b5-c8-accounting-reproduction.json

Compare `result.cases`, `result.tax_lots_sha256`, and `result.examples_sha256` in the scratch
JSON with the original raw JSON; provenance can differ. Never use the original evidence path as
`--out`.

The driver invokes examples beside the original tax-lot source in its own study, rather than
importing that study's private code into this audit. Both the source and example fixture SHA-256 hashes are checked before execution.
This remains an open audit; no study closure pin or strategy registration is claimed.
