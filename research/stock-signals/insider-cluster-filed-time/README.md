# Insider cluster buying after Form 4 acceptance

Does a cluster of three insider purchases identify stocks worth buying after the
third insider's filing becomes public?

The study is **closed and scored** (one registered run on clean commit
`fe581f0b`, `scoring_runs = 1`, `git_dirty = false`) for `2015-01-02` through
`2024-12-31`. The registered rule **did not beat SPY after costs and taxes, by
2.53 percentage points a year, on 2015-01-02 to 2024-12-31** (7.86% a year,
$212,907 final, -47.0% worst fall, 0.460 Sharpe versus SPY 10.39% a year,
$268,298 final, -31.9% worst fall, 0.666 Sharpe; registered hurdle +0.50
percentage points not met). It trailed SPY even before costs and taxes (10.25%
versus 12.03%). This is a re-score on dates already seen by the July 2026
study, whose original report and numbers stay in the record unchanged. The
Wabtec fractional-cash rate ($72.77 on 2019-03-01) is a modeled assumption.

This study covers individual stock selection (placement row 9). The July 2026
analysis remains in its original study.

- [Registered score report (2026-12-17)](2026-12-17-insider-cluster-filed-time.md)
- [Plain-English reading summary](evidence/2026-12-17-insider-cluster-filed-time-reading.md) and [reference sheet](evidence/reference-sheet.md)
- [Raw registered score JSON](_registered_score.json) and [reproducibility pin](PIN.json)
- [Registered rule](2026-12-12-insider-cluster-filed-time-brief.md)
- [Filing and price coverage](2026-12-12-insider-cluster-filed-time.md)
- [GE–Wabtec preflight (120 of 120 cleared)](evidence/2026-12-15-insider-ge-wabtec-preflight.md) and [sourced GE–Wabtec bundle](evidence/stock_spin_offs.json)
- [Accounting follow-up](evidence/2026-12-15-insider-accounting-followup.md)
- [Initial accounting preflight](evidence/2026-12-15-insider-accounting-preflight.md) and [raw evidence](_stock_accounting_preflight.json)
- [Price recovery and gate decision](evidence/2026-12-15-insider-price-gap-recovery.md) and [entry-level evidence](_stock_price_gap_recovery.json)
- [Prior stock price verification](evidence/2026-12-14-insider-cluster-filed-time-amendment.md) and [baseline entry-level evidence](_stock_price_verification.json)
- [Standard yfinance capture](2026-12-14-insider-cluster-filed-time-amendment.md) and [its raw evidence](_standard_yahoo_input_check.json)
- [2026-12-14 Yahoo retry report](2026-12-14-insider-cluster-filed-time.md)
- [2026-12-14 raw retry evidence](_direct_yahoo_retry2_input_check.json)
- [Re-score input-check report](2026-12-13-insider-cluster-filed-time.md)
- [Fresh Yahoo retry record](_direct_yahoo_retry_input_check.json)
- [Raw direct Yahoo check](_direct_yahoo_input_check.json)
- [Raw amended input checks](_amended_score_preflight.json)
- [Raw original input checks](_score_preflight.json)
- [Raw coverage and event records](_event_coverage.json)
- [Study card](study.toml)
- [Read-only measurement driver](code/run.py)
- [Retained stock price verification driver](code/insider_amended_inputs.py)
- [Scoring driver](code/insider_score.py)
- [Direct Yahoo capture driver](code/capture_yahoo_stock_inputs.py)

Run the driver from the repository root with the configured read-only data
connection and the retained SEC downloads:

```sh
PYTHONPATH=src scripts/run_capped.sh .venv/bin/python \
  research/stock-signals/insider-cluster-filed-time/code/run.py \
  --eval-start 2015-01-02 --eval-end 2024-12-31 \
  --bulk-parquet /media/thesix/ggTrader-data/filing-timestamps-sec-bulk-2026-12-12/form-filings.parquet \
  --header-manifest /media/thesix/ggTrader-data/insider-cluster-filing-spot-check-2026-12-12/MANIFEST.json \
  --membership db:4 \
  --expect-membership-sha 0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5 \
  --release-id 1
```

Use `--out` to keep a rerun beside the saved evidence. The driver checks dates,
filings, membership and price presence and emits JSON with the input
fingerprints. It does not value positions or calculate returns.
