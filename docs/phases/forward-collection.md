# Forward collection of new prices

This is a milestone file of [Phase 4: Fresh test](fresh-test.md). The phase status is kept in that main file.

Purpose: save free daily stock prices and listings as they appear, so a rule registered later can be scored on data that arrived after registration.

## Collector

**Set up forward collection**

Status: Done

Collecting prices is not testing a rule. The collector only keeps data. For whether a rule is registered, the timer schedule and the first run date, read [next steps](../next_steps.md). They are not repeated here. The collector runs on timers that never finish, so its upkeep is standing work (see the end of this page).

1. [x] Done: create tables for forward data in the live database
   - The tables in the `forward` part of the live database refuse updates and deletes, so a stock that stops trading stays in the record.
   - Schema: [forward_schema.sql](../../sql/forward_schema.sql). Changelog: [forward data collection](../changelog.md#2026-11-28-forward-data-collection-and-company-measure-registration).
2. [x] Done: write the daily collector and install its timer
   - The daily collector is [forward_collect.py](../../scripts/forward_collect.py).
   - It saves the Nasdaq listing of stocks and the raw daily prices from Alpaca's consolidated feed (all exchanges combined).
   - It records every gap and never deletes a stock that disappears.
   - If a day was missed, it catches up on older missing trading days and marks the days it could not match to an original listing.
3. [x] Done: write the weekly share-count job and install its timer
   - The weekly shares job uses the same script with `--shares-only`.
   - It saves each stock's share count from Yahoo on the day it observes it. It never back-fills an earlier day.
4. [x] Done: write the weekly health report and install its timer
   - [forward_health.py](../../scripts/forward_health.py) prints price coverage, gaps and newly ended stocks to the system journal.
   - It sends no message.

The counting rule that decides which collected sessions count is in [Phase 4: Fresh test](fresh-test.md#forward-scoring-counting-rule). Comparing collected sessions with it happens when a rule is registered.

Limits and operating details are in the [CLI reference](../cli_reference.md#known-limits). A data provider may correct a daily price after collection, and the first saved version is not revised.

Code and review history: the [collection plan](../superpowers/plans/2026-11-28-forward-collection.md) and the changelog entries dated 2026-11-28.

## Standing work

- Three user timers keep running: `ggtrader-forward-collect.timer` (daily prices and listings), `ggtrader-forward-shares.timer` (share counts, which wakes on weekdays and retries until the week's work is complete) and `ggtrader-forward-health.timer` (Saturday health report). Schedules are in [next steps](../next_steps.md#timers-that-run-on-their-own).
- The health report sends no alert. Check for failures in the system journal, using the `journalctl` command in the [CLI reference](../cli_reference.md#forward-collection-user-timers).
