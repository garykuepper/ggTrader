# b5-c8-historical-backtests

**Question:** How do C8 (SPY + SSO) and B5 (SPY + BIL) perform after costs and taxes across all three free ($0) historical datasets (Massive 2y, Alpaca 10y, and saved A23 20y) compared with SPY?

**Kind:** audit. **Status:** open. **Category:** allocation (placement row 7).

## Where things are

- Brief (registered plan): [2026-12-16-b5-c8-historical-backtests-brief.md](2026-12-16-b5-c8-historical-backtests-brief.md)
- Study card: [study.toml](study.toml)
- Code: [code/](code/) (driver [code/run.py](code/run.py), ledger builder [code/b5_c8_hist_ledger.py](code/b5_c8_hist_ledger.py))

## How to reproduce

Run the driver from the repository root:

    .venv/bin/python research/allocation/b5-c8-historical-backtests/code/run.py --help

When the study closes, `PIN.json` records the commit, lock hash, data hashes and the exact
command, and the study tool re-runs it in a scratch clone (the repro subcommand).
