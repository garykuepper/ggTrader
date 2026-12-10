# free-data-lead-audit

**Question:** Which free data leads return usable files or schema evidence in a bounded probe?

**Kind:** audit. **Status:** open. **Category:** audits (placement row 3).

## Where things are

- Brief (registered plan): [2026-12-09-free-data-lead-audit-brief.md](2026-12-09-free-data-lead-audit-brief.md)
- Study card: [study.toml](study.toml)
- Code: [code/](code/) (driver [code/run.py](code/run.py), module [code/free_data_lead_audit.py](code/free_data_lead_audit.py))

The [remote probe](code/probe_leads.py) covers 23 lead targets. Its results record HTTP
or tool status, fields and dates visible in the sample, and any limits on that evidence.
A landing page or catalog listing can identify a source without establishing its data schema.

## How to reproduce

Run the driver from the repository root:

    .venv/bin/python research/audits/free-data-lead-audit/code/run.py --help

When the study closes, `PIN.json` records the commit, lock hash, data hashes and the exact
command, and the study tool re-runs it in a scratch clone (the repro subcommand).
