# Financial conditions scaler

Does one weekly rule for reducing SPY exposure as financial conditions tighten improve return after trading costs and taxes?

The [study brief](2026-12-11-financial-conditions-scaler-brief.md) records the rule, dates and conditions for scoring. The [input table](_nfci_vintage_table.csv) contains five archived releases. Full archive coverage is still required for the planned test.

## Rebuild the input sample

From the repository root, use the release CSVs retained by the [source audit](../../audits/data-source-verification/_phase5_nfci_vintages.json). Each input file is named `alfred-nfci-YYYY-MM-DD.csv`, where the date is the ALFRED release date.

```sh
.venv/bin/python research/allocation/financial-conditions-scaler/code/run.py \
  --archive-dir /media/thesix/ggTrader-data/data-source-nfci-053952-2026-12-11
```

The [input builder](code/run.py) writes [`_nfci_vintage_table.csv`](_nfci_vintage_table.csv) in date order. The [study card](study.toml) places this single comparison in allocation under placement row 7.
