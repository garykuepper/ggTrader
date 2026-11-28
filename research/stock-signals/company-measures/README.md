# company-measures

**Question:** Does any of 11 price-based measures beat SPY after costs and taxes?

**Kind:** screen. **Status:** open. **Category:** stock-signals (placement row 9).

## Where things are

- Brief (registered plan): [2026-11-28-company-measures-brief.md](2026-11-28-company-measures-brief.md)
- Study card: [study.toml](study.toml)
- Code: [code/](code/) (driver [code/run.py](code/run.py), module [code/company_measures.py](code/company_measures.py))

## How to reproduce

Run the driver from the repository root:

    .venv/bin/python research/stock-signals/company-measures/code/run.py --help

When the study closes, `PIN.json` records the commit, lock hash, data hashes and the exact
command, and the study tool re-runs it in a scratch clone (the repro subcommand).
