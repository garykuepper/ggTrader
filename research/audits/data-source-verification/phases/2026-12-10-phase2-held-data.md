# Data source verification phase 2 held data

**Classification** Internal quantitative research

**Date** 2026-12-10 UTC

**Audience** ggTrader research

## 1. CRSP daily prices

The retained stock-price file from the Center for Research in Security Prices (CRSP)
matched its saved SHA-256 fingerprint, a digest of the file's bytes. It contained
68,879,302 daily records for 25,754 distinct PERMNOs, the stock identifiers used by CRSP,
and zero repeated stock-date pairs. The dates ran from 1968-01-02 through 2024-12-31.
[Run results](../_crsp_check.json).

### File coverage

- Only 1968 fell below 240 distinct dates, with 226. The remaining years had 248 to 254
  dates each. These are dates with a record for at least one stock. The counts leave
  gaps within individual stocks' histories unverified.
- All rows had a recorded price and an ordinary return. CRSP uses a negative price to
  mark the midpoint between the best bid and offer, so the comparison used its
  absolute value. The file held 13,713,008 such prices, or 19.91% of rows.
- Share codes describe the kind of security. All rows had codes for common shares.
  Code 10 accounted for 12,319,884 rows and code 11 for 56,559,418 rows.
- The file contains no delisting returns, the gains or losses realized when a stock
  stops trading. The ordinary returns on the last recorded trading dates leave that
  gain or loss unmeasured.

[Run results](../_crsp_check.json).

### Comparison with Yahoo

The run compared monthly returns from 2000-01-01 through 2024-12-31. It drew 200
distinct stocks from 916 published links using seed 42, the starting number for a
repeatable random draw. Each monthly return was the percentage change between
prices at the ends of consecutive months. A pair counted only when both sources had
their last valid close on the same day at each end. The price read included December
1999 so January 2000 could be compared if both sources had December closes. All
200 stocks contributed at least one matched month. [Run results](../_crsp_check.json).

| Measure | Result |
|---|---:|
| Matched stock-months | 36,362 |
| Median absolute difference, percentage points | 0.0000116 |
| 95th percentile absolute difference, percentage points | 0.802 |
| Largest absolute difference, percentage points | 863.388 |
| Share within 0.05 percentage points | 79.18% |

A percentage point is the difference between two percentages. Half of the absolute
differences were at or below the median, and 95% were at or below the 95th percentile.
The largest gap was for SANM from 2009-07-31 to 2009-08-31. Its raw CRSP price rose
936.066% and Yahoo's adjusted close rose 72.678%. An adjusted close rescales earlier
prices to account for events such as stock splits or cash dividends. This comparison
leaves the specific cause of the SANM gap unverified.
[Run results](../_crsp_check.json),
[price field definitions](../../../../docs/kaggle_import_runbook.md#price-tables-side-by-side-and-their-edit-protection).

The database was inspected through a read-only connection before the run. The
stock-link table behind `market.stock_spans` was `ref.splice_links`. The comparison
used its `release_id`, `permno`, `symbol` and `first_yf_date` columns. It selected
release 1 through `ref.releases.release_id` and `status`, then used each link on or
after its recorded first Yahoo date. It read stored Yahoo daily closes through the
default bar reader. The published links were built using agreement between the
sources, so these results describe already linked stocks. Coverage and accuracy
for unlinked stocks, including stocks that stopped trading, remain unverified by this
comparison. [Link schema](../../../../sql/kaggle_schema.sql), [bar reader](../../../../src/ggTrader/data/bars.py),
[publication procedure](../../../../docs/kaggle_import_runbook.md), [run results](../_crsp_check.json).

### Earliest use and limits

The first observed daily price is dated 1968-01-02. A historical test could first
use that closing observation after trading ended on that date. The file has no
publication timestamp, so the audit cannot establish when this exact retained
value first became available. For tests that include stocks that stopped trading,
the file is usable with a fix. Those tests need a separate assumption or source
for the final gain or loss.
[Run results](../_crsp_check.json), [combined tape limits](../../../../docs/kaggle_import_runbook.md).

The run used only local read-only inputs. It took 12.52 seconds and peaked at
1,078,864 KiB of process memory. The result records the exact code revision,
the retained CRSP fingerprint and a fingerprint of the Yahoo bars read.
[Run results](../_crsp_check.json).
