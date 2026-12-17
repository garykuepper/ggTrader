# b5-c8-historical-backtests

**Question:** How do C8 (SPY + SSO) and B5 (SPY + BIL) perform after costs and taxes across all three free ($0) historical datasets (Massive 2y, Alpaca 10y, and saved A23 20y) compared with SPY?

**Kind:** audit. **Status:** closed. **Category:** allocation (placement row 7).

## Where things are

- Brief: [2026-12-16-b5-c8-historical-backtests-brief.md](2026-12-16-b5-c8-historical-backtests-brief.md)
- Main report: [2026-12-17-b5-c8-historical-backtests.md](2026-12-17-b5-c8-historical-backtests.md)
- Plain-English reading summary: [evidence/2026-12-17-b5-c8-historical-backtests-reading.md](evidence/2026-12-17-b5-c8-historical-backtests-reading.md) ([reference sheet](evidence/reference-sheet.md))
- Consolidated JSON: [_summary.json](_summary.json) (and dataset JSONs [_massive_2y_results.json](_massive_2y_results.json), [_alpaca_10y_results.json](_alpaca_10y_results.json), [_a23_20y_results.json](_a23_20y_results.json))
- Study card: [study.toml](study.toml)
- Code: [code/](code/) (`run.py`, `b5_c8_hist_ledger.py`, `b5_c8_hist_massive.py`, `b5_c8_hist_alpaca.py`, `b5_c8_hist_a23.py`, `b5_c8_hist_fast_replay.py`)

## How to reproduce

Rebuild the consolidated summary from saved JSONs:

    PYTHONPATH=src .venv/bin/python research/allocation/b5-c8-historical-backtests/code/run.py --summarize-existing

Or re-run all three adapters from scratch using the fast parity-verified engine:

    PYTHONPATH=src .venv/bin/python research/allocation/b5-c8-historical-backtests/code/run.py --dataset all --engine fast
