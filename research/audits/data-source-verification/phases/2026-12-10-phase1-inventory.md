# Data source verification phase 1 inventory

**Classification** Internal quantitative research

**Date** 2026-12-10 UTC

**Audience** ggTrader research

## 1. Executive summary

The inventory lists 61 sources or source groups. It covers 19 entries in the
database, 17 entries for files and provider material outside the database, and
25 candidate leads from the earlier audit. The run counted 34 entries by reading
local files or database tables. The candidate entries preserve the earlier observations and
leave full counts blank. [Inventory CSV](../inventory.csv), [run summary](../_inventory_summary.json).

A public-date column records when an observation became public. Five entries have a
filing date or acceptance time that can be checked for that purpose. They are the SEC
filing indexes from loads 6 and 11, the SEC filing headers from load 7, the Form 4
transactions table, and the SEC company submissions file. Each other entry says `none`.
Market dates label prices, membership changes or company measures. Their first usable
dates in a historical test still need verification. [Inventory CSV](../inventory.csv).

The run started at 23:26:42 UTC from clean commit `873e0dd5`, took 1,712.76 seconds
and used up to 263,848 KiB of process memory. The database connection enforced read-only
access. The run read held files and earlier audit evidence without contacting data providers.
[Run summary](../_inventory_summary.json).

## 2. Measured coverage

| Source | Rows | Observed date span |
|---|---:|---|
| CRSP, the university stock-price database | 68,879,302 | 1968-01-02 to 2024-12-31 |
| Yahoo daily prices | 5,777,834 | 2000-01-03 to 2026-11-05 |
| Open Source Asset Pricing company measures | 5,544,521 | 1925-12-31 to 2026-11-30 |
| Estimated gaps between buy and sell prices | 4,770,785 | 1926-01-31 to 2021-12-31 |
| Forward collection, data saved as it arrives | 227,352 | 2026-11-30 to 2026-12-10 |
| Stooq daily market records | 46,717,991 | 1900-01-01 to 2026-11-30 |
| Alpaca minute prices for SPY, the S&P 500 fund | 2,155,686 | 2016-01-04 to 2026-09-30 |
| Massive daily prices saved by the fund research pilots | 2,004 | 2024-12-09 to 2026-12-09 |
| State Street fund payout workbook | 13,501 | 1993-03-19 to 2026-12-09 |

The ranges exclude dates before 1900-01-01 or after 2026-12-11, one day after the run date.
The database counts include rows stored in compressed groups, with each group covering a period.
Empty Stooq files contributed zero rows. Yahoo counts use daily rows from Yahoo only. The timestamp in that
table stores UTC without a time zone label. A bar is a record of prices during a fixed interval.
[Inventory CSV](../inventory.csv), [run summary](../_inventory_summary.json).

- Open Source Asset Pricing has 33,784 rows with month labels after the audit’s date limit.
  The rows remain in the total.
- The downloaded insider-trade file has 20 dates outside the audit’s range.
- The Shiller workbook has 348 dates before the audit’s lower limit. Those dates are legitimate
  early observations for that workbook.

Rows with a blank or unreadable date remain in the row totals. The date spans omit those rows.
The inventory notes flag any file with data rows and no readable dates. [Inventory CSV](../inventory.csv).

| Source | Rows with blank or unreadable dates |
|---|---:|
| Arandkei delisted-stock price files | 31 |

### Changes from the dated inventory

The SEC, the U.S. Securities and Exchange Commission, collects company filings. Form 4 reports
transactions by company insiders.

| Comparison | Previous inventory | Measured now |
|---|---:|---:|
| Saved versions of S&P 500 membership | 3 | 4 |
| Membership periods in the newest saved version | 1,269 | 1,271 |
| Forward-collection records across its tables | 0 | 227,352 |
| Newest membership version’s coverage end | 2026-11-04 | 2026-12-04 |

The newest S&P 500 membership version is load 4 and covers
1996-01-02 to 2026-12-04. Each membership period records when a stock belonged to
the index. [Run summary](../_inventory_summary.json), [dated inventory](../../../../docs/database-inventory-2026-11-26.md).

Counts matched for the CRSP price tables, McGill and Gu, Kelly and Xiu company measures, live
and frozen Yahoo prices, frozen early SPY prices, SEC loads 4 through 9, saved SEC responses,
Form 4 trades and the yearly SPY holdings files. The dated inventory gave approximate counts
for two downloaded files. The insider-trade file has 3,469,846 rows versus about
3,470,000 previously reported. The SEC company-facts file has 82,208,106 rows versus
about 82,000,000 previously reported. Those earlier rounded figures cannot establish
exact changes. [Run summary](../_inventory_summary.json).

## 3. Next research checks

The held-data checks measured CRSP, company measures and other retained sources.
The inventory locates files and fields for the remaining publication-date checks.
[Phase 2 held-data checks](2026-12-10-phase2-held-data.md).

## 4. Completed inventory work

Every source named in the design has an inventory row with a public-date cell. The source list
also records the CRSP-derived prices and SEC Form 4 trades needed for the comparison to the
dated inventory.
[Inventory CSV](../inventory.csv), [design](../../../../docs/superpowers/plans/2026-12-10-data-source-verification.md#task-2-phase-1-source-inventory).

## 5. Operational roadmap

Verify when the held sources could first supply values to a historical test.
[Roadmap](../../../../docs/roadmap.md#data-source-verification).

## 6. Open evidence gaps

The Alpaca SIP catalog describes the feed that combines quotations and trades across U.S.
exchanges. Its local minute bars and forward price records have separate counts. Earlier checks
inspected ProShares files, but the local inventory found no retained source workbook to count.
The ProShares and Alpaca catalog rows therefore have blank counts. The State Street count covers
the saved distribution workbook, and the Massive count covers saved pilot price records. The
recorded counts apply to those copies. [Inventory CSV](../inventory.csv).

The previous inventory counted 203,280 forward records through 2026-12-09. The corrected run counted 227,352 over 2026-11-30 to 2026-12-10. The earlier CSV and run summary remain available.
[Earlier inventory](inventory_dirty_run.csv), [earlier run summary](_inventory_summary_dirty_run.json).
