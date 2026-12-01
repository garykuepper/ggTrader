# Phase 3: Fast screen

Purpose: fix the rule, dates, costs and tax first, then run a quick backtest against SPY on identical dates.

Phase status: Planned

SPY is the fund that tracks the S&P 500. Every screen compares against it over the same dates, after costs and taxes. Each screen reports every version it tried.

## engine-and-earlier-screens

**The engine and the earlier screens**

Status: Done

The backtest engine in `src/ggTrader/engine/` has no tax ledger. A tax ledger is a record of each purchase and sale, used to work out the tax. The before-tax `ggt lab` is therefore not the tool for an after-tax screen. Each recent after-tax screen ran on its own code in its study's `code/` folder, with the `TaxLotBook` tax-ledger class. The study's pin file (`PIN.json`, the saved record of the code, inputs and command) names what it used. The list below comes from those pin files and the imports in each study's code folder.

1. [x] Done: the engine in `src/ggTrader/engine/` runs the rebuilt vectorbt backtests. The [architecture guide](../architecture.md) and the [CLI reference](../cli_reference.md) describe it. The study code reads prices through `ggTrader.data.bars.load_bars`.
2. [x] Done, 2026-11-24: the [dead-stock first test](../../research/stock-signals/dead-stock-first-test/2026-11-24-dead-stock-first-test.md) used the monthly recent-winner rule (`xs_momentum`), the dead-stock exit helpers in `ggTrader.lab.dead_stocks`, the engine's grouped portfolio simulation in one test file, and `TaxLotBook`, loaded from `research/paper-system/tax-lots/code` by file path. [Pin file](../../research/stock-signals/dead-stock-first-test/PIN.json).
3. [x] Done, 2026-11-24: the [fresh-window run](../../research/stock-signals/dead-stock-fresh-window/2026-11-24-dead-stock-fresh-window.md) (2000 to 2004) used frozen copies of the first test's code files and `TaxLotBook`. [Pin file](../../research/stock-signals/dead-stock-fresh-window/PIN.json).
4. [x] Done, 2026-11-24: the [payout rerun](../../research/stock-signals/dead-stock-payout-rerun/2026-11-24-dead-stock-payout-rerun.md) used the same tools with one changed assumption. Stocks whose filings show an acquisition-type event were sold at their last price (no loss). The filings gave a label, not the amount holders received, so these sale prices are an assumption, not measured payouts. Every other dead stock kept the three registered loss readings. [Pin file](../../research/stock-signals/dead-stock-payout-rerun/PIN.json).
5. [x] Done, 2026-11-25: the [random baseline](../../research/stock-signals/dead-stock-random-baseline/2026-11-25-dead-stock-random-baseline.md) used the same frozen copies and `TaxLotBook`. The [momentum-deaths report](../../research/stock-signals/dead-stock-momentum-deaths/2026-11-25-dead-stock-momentum-deaths.md) counted deaths among ranked stocks and simulated no account. Its code folder carries frozen copies of the first test's files, but it scored no return. Pin files: [random baseline](../../research/stock-signals/dead-stock-random-baseline/PIN.json), [momentum deaths](../../research/stock-signals/dead-stock-momentum-deaths/PIN.json).
6. [x] Done, 2026-11-24 and 2026-11-25: the [data check](../../research/stock-signals/dead-stock-data-integrity/2026-11-24-dead-stock-data-integrity.md) and the [early-filings search](../../research/stock-signals/dead-stock-early-filings/2026-11-25-dead-stock-early-filings.md) read data and filings from the SEC (the US Securities and Exchange Commission). They scored no return. The early-filings code also carries frozen copies of the first test's replay files. Pin files: [data check](../../research/stock-signals/dead-stock-data-integrity/PIN.json), [early filings](../../research/stock-signals/dead-stock-early-filings/PIN.json).
7. [x] Done, 2026-11-28: the [early-decades test](../../research/stock-signals/early-decades/2026-11-28-early-decades.md) ran three arms (monthly, yearly, and skipping 20% one-day jumpers) on 1969-02-03 to 1998-07-31. Its comparison was the CRSP market return (all stocks weighted by company size, not something one could buy) up to 1993-01-29 and SPY from February 1993. It used `load_bars`, the engine's `stats` module, `TaxLotBook` and frozen copies of the first test's files. [Pin file](../../research/stock-signals/early-decades/PIN.json).
8. [x] Done, 2026-11-29: the [company-measures screen](../../research/stock-signals/company-measures/2026-11-29-company-measures.md) tried 11 measures at 66 settings from 2001-02-01 to 2023-12-29. It was an exploratory screen. A full test run had already produced all 66 results before the official claimed run, and the claimed run reproduced them exactly (see the ledger). It used the McGill table, the engine's `stats` module and its own copy of the tax-ledger class (`cm_tax_lots.py`). [Pin file](../../research/stock-signals/company-measures/PIN.json).
9. [x] Done: the [window-use ledger](../../research/programme/window-use-ledger.md) lists every window already read, including reruns and investigations that produced no return score. This page gives no count of studies for that reason.

## spread-cost-test

**Test with costs that match each stock**

Status: Planned

Outline, not a registered test. Nothing here is scored, and this outline registers no rule. The source files are loaded (see [loaded-in-november](check-the-data.md#loaded-in-november)).

Question: would costs that match each stock, rather than one flat guess, change the result for a promising rule?

Before any run, these must be fixed and written down:

1. [ ] Planned: the rule. A cost test needs a rule worth costing, so it cannot start until one is chosen and fixed.
2. [ ] Planned: the evaluation dates. Pin both `--eval-start` and `--eval-end`. The [window-use ledger](../../research/programme/window-use-ledger.md) says which dates are already used.
3. [ ] Planned: the cost model. Say whether a trade pays the full spread or half of it, how negative and filled-in estimates are treated, and which earlier month's value is known on the trade date. A spread estimate alone does not measure all trading costs. The flat reading used so far is 0.183% per purchase or sale, with 0.5% as a harsher case.
4. [ ] Planned: the tax treatment, 24% on gains held a year or less and 15% on longer-held gains, through `TaxLotBook`.
5. [ ] Planned: the comparison, SPY over the same dates, after costs and taxes.
6. [ ] Planned: the dead-stock loss assumption (0%, 50% and 100% of the last price lost), reported at each reading.

## predictors-screen

**Screen of the 209 company measures**

Status: Planned

Outline, not a registered test. Nothing here is scored, and this outline registers no rule.

Question: do any of the 209 loaded predictor measures rank next-month stock returns after costs and taxes?

Before any run, these must be fixed and written down:

1. [ ] Planned: which measures to try and how many. List the names first. Every extra try raises the chance of a lucky result, so report every version.
2. [ ] Planned: when each measure became public. The files do not say when a value was first knowable, so no lag is guessed. Before scoring, document for each measure that its value was available at each decision time, with the evidence. Leave out any measure without that evidence.
3. [ ] Planned: the evaluation dates, with both `--eval-start` and `--eval-end` pinned. The ledger records the McGill years 2000 to 2023 as largely read already, and the [company-measures screen](../../research/stock-signals/company-measures/2026-11-29-company-measures.md) used those years.
4. [ ] Planned: the cost model, tax treatment, dead-stock loss readings and SPY comparison, set the same way as in the spread-cost test.
5. [ ] Planned: the stock list, built from information known on each date and including stocks that later died.
