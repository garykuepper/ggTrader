# Phase 2: Check the data

Purpose: confirm that free data exists for an idea and is correct for each date, including stocks that later stopped trading.

Phase status: Planned

This file lists what is loaded, what is still missing and what is next. For the dated database facts, see the [database inventory](../database-inventory-2026-11-26.md). The [import runbook](../kaggle_import_runbook.md) covers how each load was made.

## Contents

| Section | Status | What it covers |
|---|---|---|
| [Stock histories](#stock-histories) | Done | Price and membership histories, the dump and test restore, and the dead-stock data check |
| [Loaded in November](#loaded-in-november) | Done | Monthly spreads, SEC filing lists and company measures loaded on 2026-11-29 |
| [Gaps still open](#gaps-still-open) | Planned | Recent prices, delisting payouts, corporate actions, volume and early accounting numbers |

## stock-histories

**Price and membership histories**

Status: Done

Tests read these price and membership histories.

1. [x] Done, 2026-11-23: CRSP stock histories are loaded and the combined price history is published
   - CRSP (a university stock-price database) is loaded with stocks that later stopped trading, the "dead stocks".
   - It holds daily prices from 1968-01-02 to 2024-12-31.
   - It has no volume column and no final return after a stock leaves the market, so what holders received at the end is unknown.
   - Release 1 of the combined tape (CRSP plus Yahoo) is published.
   - See the [runbook](../kaggle_import_runbook.md) and the [inventory](../database-inventory-2026-11-26.md#in-the-database).
2. [x] Done, 2026-11-23: McGill company measures are loaded for large stocks
   - McGill company measures are loaded for large stocks only, from 2000-01-31 to 2023-12-29.
3. [x] Done: Yahoo daily stock prices run to 2026-11-05, with one frozen copy and a separate frozen SPY table
   - The Yahoo daily stock prices run from 2000-01-03 to 2026-11-05.
   - They cover survivors well and dead stocks only in part.
   - A frozen copy (`market.yahoo_daily_frozen_20261126`) keeps a fixed version for later tests.
   - Free Yahoo prices for SPY (the fund that tracks the S&P 500) from 1993-01-29 to 1999-12-31 sit in their own frozen table.
4. [x] Done: S&P 500 membership history has three dated versions
   - The S&P 500 membership history is stored as three dated versions in the database, from 1996-01-02 to 2026-11-04.
   - A weekly job proposes updates but never writes one.
   - See the [membership evidence notes](../../research/programme/membership-database/2026-11-09-open-checks-closed-with-press-releases.md).
5. [x] Done: the database dump and test restore passed
   - A database dump and a test restore of it passed on 2026-11-27.
   - See the [inventory](../database-inventory-2026-11-26.md).
6. [x] Done: the dead-stock data check scanned CRSP for faults and read SEC filings
   - The [dead-stock data check](../../research/stock-signals/dead-stock-data-integrity/2026-11-24-dead-stock-data-integrity.md) scanned CRSP for faults and read filings from the SEC (the US Securities and Exchange Commission) for the 141 held dead stocks.

## loaded-in-november

**Files loaded on 2026-11-29**

Status: Done

Three downloaded files went into the live database on 2026-11-29: load 10 holds the monthly spreads, load 11 the SEC filing lists for 1994 to 1998 and load 12 the predictors. Each row of each table carries its load number, so a test can pin one load. The files are in `/media/thesix/ggTrader-data`, which the repo links but does not track. The date ranges below come from the sources' own descriptions. The loaded row ranges were not remeasured for this page.

1. [x] Done, 2026-11-29 (load 10): monthly effective-spread estimates are loaded
   - Monthly estimates of the effective spread, table `market.spread_monthly`.
   - The effective spread is the cost of trading across the gap between the quoted buy and sell prices.
   - These are estimates, not observed quotes.
   - The source covers each CRSP stock-month up to December 2021.
   - Its first year is not stated.
   - A spread key with no matching CRSP stock stays in the table with an empty stock number and is counted.
   - The coverage label is `unaudited_sample`, meaning its stock coverage has not been checked.
2. [x] Done, 2026-11-29 (load 11): SEC filing lists for 1994 to 1998 are loaded
   - SEC filing lists for 1994 Q3 to 1998 Q4, 18 quarters, in `sec.index_entries` under dataset `sec-index-1994-98`.
   - These lists name filings; they hold no prices.
3. [x] Done, 2026-11-29 (load 12): company measures from Open Source Asset Pricing are loaded
   - 209 company measures per stock-month from Open Source Asset Pricing (a free academic collection), the "predictors", table `kaggle_chars.oap_predictors`.
   - Most measures run to December 2025.
   - Their first years were not checked.
   - The coverage label is `unaudited_sample`.
4. [x] Done: earlier SEC loads contain filing lists, headers and study labels
   - Earlier SEC loads (loads 4 to 9) hold the filing list from 1999-01-04 to 2025-03-31, filing headers from 2000-02-08 to 2004-11-19 and study labels from 2000-02-01 to 2024-07-05.
   - The cached material is partial, so the SEC tables are not a stock source.
5. [x] Done, 2026-11-29: the data checks passed and the row counts matched the scratch trials
   - The data checks passed and the row counts matched the scratch trials.
   - See the [runbook section on gap data](../kaggle_import_runbook.md#downloaded-gap-data-prepared-loaders).
   - That section still says no live load has happened, and the [changelog](../changelog.md) has a correction entry.

Nothing yet tests whether the spread or predictor files are usable for a rule. Phase 3: Fast screen has outlines for both: the [spread-cost test](fast-screen.md#spread-cost-test) and the [predictors screen](fast-screen.md#predictors-screen).

## gaps-still-open

**Data gaps still open**

Status: Planned

The [free-sources review](../../research/programme/data-gaps-free-sources-2026-11-28.md) names six gaps. Its [claims table](../../research/programme/data-gaps-free-sources-2026-11-28-claims.md) says how each claim was checked. No owner decision is pending on these gaps.

1. [ ] Planned: prices from 2025 to today, including stocks that died, still need a coverage test
   - The gap covers prices from 2025 to today, including stocks that died.
   - The held Yahoo rows stop on 2026-11-05.
   - Alpaca's daily bars (free, from 2016) look promising.
   - A pilot looked up 20 chosen symbols, 10 on 2017-06-01 and 10 on 2022-06-01, and bars came back for all 20.
   - One of the 20 was a rename, and none was a 2025 or 2026 death.
   - On one 2026 day (2026-11-25), 6,974 of 7,440 listed symbols came back.
   - The decisive test is not run: build an independent list of 2025 and 2026 listings and exits, then count how many have prices through their last day.
   - The forward collector covers new days only (see [collector](forward-collection.md#collector)).
2. [ ] Planned: delisting payouts still need a reliable source
   - The delisting payout is what holders received when a stock stopped trading.
   - CRSP lacks it.
   - Alpaca's corporate-action records gave final terms for 8 of 20 chosen stocks, and none of the sampled mergers before 2020 had a record.
   - The sample is too small to measure Alpaca's overall coverage.
   - SEC filings show an acquisition-type item for 103 of the 141 held dead stocks, but a label is not proof of what holders were paid.
   - See the [open-cases report](../../research/stock-signals/dead-stock-data-integrity/phase-3/2026-11-24-dead-stock-open-cases.md) and the [early-filings report](../../research/stock-signals/dead-stock-early-filings/2026-11-25-dead-stock-early-filings.md).
   - For the 251 deaths of 2000 to 2004, only 8 get an acquisition-type or bankruptcy label.
   - Merger documents could be a further source of payouts. Two kinds are the merger vote notice (filing type DEFM14A) and the target company's reply to a tender offer (filing type SC 14D9). This search ranks last, and the early-filings report above found little in those years.
3. [ ] Planned: corporate actions for dead stocks, no collector exists yet
   - Corporate actions include splits, spin-offs and mergers.
   - Alpaca publishes them from 2016.
   - No collector exists yet.
   - The [pilot report](../../research/stock-signals/alpaca-corporate-actions/README.md) records what was read.
4. [ ] Planned: daily trading volume still has gaps
   - CRSP has none, and Yahoo has it only from 2000-01-03.
   - The monthly spread and volume columns in the loaded files are the only free substitute so far.
5. [ ] Parked, 2026-11-28: the request to a listing-data provider will not be sent
   - The collector now reads Nasdaq's official symbol files instead.
6. [ ] Planned: first-published accounting numbers before 2009
   - The review found no structured free source.
