# company-measures

**Question:** Does any of 11 price-based measures beat SPY after costs and taxes?

**Kind:** screen. **Status:** closed; reproducibility is partial, as recorded in `PIN.json`. Reviewed by Gemini and Claude Opus. **Category:** stock-signals (placement row 9).

## Where things are

- Brief (registered plan): [2026-11-28-company-measures-brief.md](2026-11-28-company-measures-brief.md)
- Report: [2026-11-29-company-measures.md](2026-11-29-company-measures.md); the raw result files (`_screen.json`, the per-measure detail files, `_regression.json`, `_screen.claim`) were git-ignored and were deleted by mistake on 2026-11-29 when the working copy was removed after the merge. The saved smoke output `/home/flynn/logs/cm_failed_attempt_1/smoke_runs/cm-smoke-45lj4ehp.json` matched the scored file's cells, comparison and coverage before the deletion and is the surviving raw record. The hashes in `PIN.json` therefore no longer match any local file.
- Study card: [study.toml](study.toml)
- Code: [code/](code/) (driver [code/cm_run.py](code/cm_run.py))

## How to reproduce

Run the driver from the repository root:

    .venv/bin/python research/stock-signals/company-measures/code/cm_run.py --help

`PIN.json` records the available run provenance and hashes. The data and ignored results are
needed for a reproduction; the recorded claim blocks another scoring run in this checkout.
