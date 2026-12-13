# Financial conditions scaler

Does one weekly rule for reducing SPY exposure as financial conditions tighten improve return after trading costs and taxes?

The [study brief](2026-12-11-financial-conditions-scaler-brief.md) records the rule, dates and conditions for scoring. The [input table](_nfci_vintage_table.csv) contains the FRED vintage snapshots through 2026-12-02. The owner approved carrying forward the prior target on the four Thursdays without a new release and authorized one score once the remaining checks pass.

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
