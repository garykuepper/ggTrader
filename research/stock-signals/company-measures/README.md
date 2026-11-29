# company-measures

**Question:** Does any of 11 price-based measures beat SPY after costs and taxes?

**Kind:** screen. **Status:** closed; reproducibility is partial, as recorded in `PIN.json`. Reviewed by Gemini and Claude Opus. **Category:** stock-signals (placement row 9).

## Where things are

- Brief (registered plan): [2026-11-28-company-measures-brief.md](2026-11-28-company-measures-brief.md)
- Report: [2026-11-29-company-measures.md](2026-11-29-company-measures.md); raw results are git-ignored and kept locally.
- Study card: [study.toml](study.toml)
- Code: [code/](code/) (driver [code/cm_run.py](code/cm_run.py))

## How to reproduce

Run the driver from the repository root:

    .venv/bin/python research/stock-signals/company-measures/code/cm_run.py --help

`PIN.json` records the available run provenance and hashes. The data and ignored results are
needed for a reproduction; the recorded claim blocks another scoring run in this checkout.
