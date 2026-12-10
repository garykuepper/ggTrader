# Free-data lead audit

Which free data leads return usable files or schema evidence in a bounded probe?

- [Audit report](2026-12-09-free-data-lead-audit.md)
- [Raw results](_summary.json)
- [Approved brief](2026-12-09-free-data-lead-audit-brief.md)
- [Approved design](../../../docs/superpowers/specs/2026-12-09-free-data-lead-validation-design.md)
- [Study card](study.toml)

The [remote probe](code/probe_leads.py) covers 25 lead targets. It records HTTP or tool
status, fields and dates visible in the sample, and any limits on that evidence. The
[local key comparison](code/osap_overlap.py) measures the overlap between the held OSAP
and CRSP Parquet files by security and calendar month.

## Run the audit

From the repository root, with the project environment on your PATH, use:

    GGT_RUN_MEM_MAX=6G scripts/run_capped.sh python research/audits/free-data-lead-audit/code/run.py

Use `--out-dir` to save a later run separately and `--help` for input paths and skip flags.
Use a clean checkout to record reproducible code provenance. Remote outcomes depend on when
and where the probes run.
