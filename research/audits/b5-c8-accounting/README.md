# B5/C8 accounting audit

**Question:** Can the existing accounting path support an allocation comparison?

**Kind:** audit. **Status:** open. **Category:** audits (placement row 3).

The [brief](2026-12-03-b5-c8-accounting-brief.md) describes six synthetic examples;
the [audit and acceptance record](2026-12-03-b5-c8-accounting.md) records their results and blockers.
[Task 5 v2](evidence/2026-12-09-c8-task-5-acceptance-v2.md) accepts C8 accounting mechanics on pinned fixtures. Authenticated Option A capture and B5 accounting acceptance remain open.
The [raw JSON](_b5_c8_accounting_results.json) identifies the examined source and execution.

Reproduce from the repository root with the editable host environment:

    .venv/bin/python research/audits/b5-c8-accounting/code/run.py --eval-start 2023-01-01 --eval-end 2025-12-31 --out /tmp/b5-c8-accounting-reproduction.json

Compare `result.cases`, `result.tax_lots_sha256`, and `result.examples_sha256` in the scratch
JSON with the original raw JSON; provenance can differ. Never use the original evidence path as
`--out`.

The driver invokes examples beside the original tax-lot source in its own study, rather than
importing that study's private code into this audit. Both the source and example fixture SHA-256 hashes are checked before execution.
This remains an open audit; no study closure pin or strategy registration is claimed.

The [synthetic acceptance record](evidence/2026-12-03-synthetic-accounting-acceptance-v1.md)
links to the supporting cases and raw v7 through v9 evidence. The four provenance records
listed in [study.toml](study.toml) give the artifact SHA-256, the code at its recording commit,
known inputs and the modeled date range. They refer to the original JSON bytes in the
evidence folder, including the rejected insolvency attempt. The exact capture invocations
and timestamps were not recorded. The sidecars identify historical evidence and cannot
serve as an executable reproduction pin.

The [v10 evidence record](evidence/2026-12-03-synthetic-accounting-acceptance-v2.md)
adds terminal loss netting and rollback cases through the same owned journal.
