# Financial conditions scaler

Does one weekly rule for reducing SPY exposure as financial conditions tighten improve return after trading costs and taxes?

The [study brief](2026-12-11-financial-conditions-scaler-brief.md) records the rule, dates and conditions for scoring. The [input table](_nfci_vintage_table.csv) contains the FRED vintage snapshots through 2026-12-02. The owner approved carrying forward the prior target on the four Thursdays without a new release and authorized one score once the remaining checks pass.

## Scored result

The [result report](2026-12-13-financial-conditions-scaler.md) records the only score, from 2011-06-13 through 2026-12-04. B12 did not beat SPY after costs and taxes. The [raw score JSON](_b12_score_20110613_20261204.json) includes the dated inputs, price comparisons, and fills from [the scoring driver](code/b12_score.py).

The pinned Yahoo capture is held under `/media/thesix/ggTrader-data/b12-spy-as-traded-2026-12-13/`. The capture was requested via `Ticker.history` with `auto_adjust=False`, regular daily bars from 2011-06-01 through 2026-12-04, and the `Ticker.dividends` and `Ticker.splits` series. The `MANIFEST.json` stores each input hash. The score joined the pinned State Street workbook for payable dates only.

## Earlier reconstruction check

The [input check report](2026-12-12-financial-conditions-scaler.md) records the missing database sessions and the four close checks that failed after reversing dividend adjustments. From a host virtual environment with the research database connection configured, reproduce only that input check with the local source files listed below.

```sh
scripts/run_capped.sh .venv/bin/python \
  research/allocation/financial-conditions-scaler/code/check_price_reconstruction.py \
  --eval-start 2011-06-13 --eval-end 2026-12-04 \
  --issuer-distributions /media/thesix/ggTrader-data/b5-ledger-backups/20261212T015009Z/prospective-b5-2026-12-11/issuer/ssga-8a040bab43d2.xlsx \
  --reference-prices /home/flynn/ggTrader/data/external/a23_inputs/SPY.csv \
  --out /tmp/b12-price-reconstruction-check.json
```

The driver exits 2 when any saved close misses the $0.02 tolerance. The [saved reconstruction check](_b12_price_reconstruction_check.json) identifies the source files by hash. The [initial input check](_b12_score_input_check.json) records the missing sessions and the dated NFCI coverage.

## Rebuild the input table

From the saved FRED API responses:

```sh
PYTHONPATH=src python research/allocation/financial-conditions-scaler/code/run.py \
  --observations /media/thesix/ggTrader-data/fred-nfci-observations-2026-12-12/observations.json \
  --vintage-dates /media/thesix/ggTrader-data/fred-nfci-api-2026-12-12/vintage_dates.json
```

Rebuild the coverage and revision measurements with:

```sh
PYTHONPATH=src scripts/run_capped.sh python research/allocation/financial-conditions-scaler/code/audit.py \
  --table research/allocation/financial-conditions-scaler/_nfci_vintage_table.csv \
  --observations /media/thesix/ggTrader-data/fred-nfci-observations-2026-12-12/observations.json \
  --vintage-dates /media/thesix/ggTrader-data/fred-nfci-api-2026-12-12/vintage_dates.json \
  --out research/allocation/financial-conditions-scaler/_nfci_input_audit.json
```

The original five-release sample can also be rebuilt as follows. This replaces the full table, so specify a separate `--out` path to keep it.

## Rebuild the input sample

From the repository root, use the release CSVs retained by the [source audit](../../audits/data-source-verification/_phase5_nfci_vintages.json). Each input file is named `alfred-nfci-YYYY-MM-DD.csv`, where the date is the ALFRED release date.

```sh
.venv/bin/python research/allocation/financial-conditions-scaler/code/run.py \
  --archive-dir /media/thesix/ggTrader-data/data-source-nfci-053952-2026-12-11 \
  --out /tmp/nfci-sample.csv
```

The [input builder](code/run.py) writes [`_nfci_vintage_table.csv`](_nfci_vintage_table.csv) in date order. The [study card](study.toml) places this single comparison in allocation under placement row 7.
