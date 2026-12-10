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
- All rows had a recorded price and a daily return. CRSP uses a negative price to
  mark the midpoint between the best bid and offer, so the price-only calculation
  used its absolute value. The file held 13,713,008 such prices, or 19.91% of rows.
- Share codes describe the kind of security. All rows had codes for common shares.
  Code 10 accounted for 12,319,884 rows and code 11 for 56,559,418 rows.
- The file contains no delisting returns, the gains or losses realized when a stock
  stops trading. The ordinary returns on the last recorded trading dates leave that
  gain or loss unmeasured.

[Run results](../_crsp_check.json).

### Comparison with Yahoo

The run compared monthly returns from 2000-01-01 through 2024-12-31. It drew 200
distinct stocks from 916 published links using seed 42, the starting number for a
repeatable random draw. Both comparisons used the same months. Each pair required
the sources' final valid prices to fall on the same dates in both consecutive
months and all recorded CRSP returns between those closes to be valid. The price
read included December 1999 for the first comparison. All 200 stocks contributed.
[Run results](../_crsp_check.json).

The total-return comparison tests agreement with Yahoo. It combines CRSP's
daily returns, which account for splits and dividends, by multiplying each day's
growth factor and subtracting one. Yahoo's adjusted close rescales earlier prices
to account for those events. The price-only comparison uses CRSP's raw closing
prices. It breaks across stock splits, which change the number of shares held
and the price per share, and leaves dividends out of the return.
[Run results](../_crsp_check.json),
[price field definitions](../../../../docs/kaggle_import_runbook.md#price-tables-side-by-side-and-their-edit-protection).

A percentage point is the difference between two percentages. Half of the absolute
differences were at or below the median, and 95% were at or below the 95th percentile.

| Measure | CRSP total return vs Yahoo | CRSP price-only change vs Yahoo |
|---|---:|---:|
| Matched stock-months | 36,362 | 36,362 |
| Median absolute difference, percentage points | 0.0001208 | 0.0000116 |
| 95th percentile absolute difference, percentage points | 0.0115 | 0.802 |
| Largest absolute difference, percentage points | 7.890 | 863.388 |
| Share within 0.05 percentage points | 98.73% | 79.18% |

Sanmina's August 2009 reverse split combined six old shares into one new share.
The raw-price formula gave a 936.066% change across the split. CRSP's total
return and Yahoo both gave 72.678%, within 0.00009 percentage points.
[Sanmina filing (cited, not re-verified by reviewer)](https://www.sec.gov/Archives/edgar/data/897723/000110465909044306/a09-19351_1ex99d1.htm),
[run results](../_crsp_check.json).

### The ten largest total-return gaps

Three of ten gaps (30%) were tied to documented spin-offs, in which an existing
company distributes shares of a newly separate company to its shareholders.
For each of those three months, substituting Yahoo's return for CRSP's on the
single affected trading day brought the monthly gap below 0.001 percentage
points. This identifies the trading day that accounts for the gap. Which provider
valued each distribution correctly remains unverified. The independent reviewer
received HTTP 403, an access refusal, when opening the cited filings.
[Daily gap evidence](../_crsp_gap_diagnostics.json).

- ABT, May 2004. The 7.890-point gap, the largest for total returns, came
  from the 2004-05-03 trading day. Abbott had distributed Hospira shares on
  2004-04-30, and Hospira began regular trading on 2004-05-03. For the full
  month, CRSP returned -0.402% and Yahoo returned +7.488%.
  [Hospira annual report (cited, not re-verified by reviewer)](https://www.sec.gov/Archives/edgar/data/1274057/000104746905007312/a2153002z10-k.htm).
- EBS, August 2016. The gap came from 2016-08-01, the day Emergent distributed Aptevo
  shares. That day Yahoo's adjusted return matched CRSP's raw-price change
  to within 0.001 percentage points.
  [Emergent quarterly filing (cited, not re-verified by reviewer)](https://www.sec.gov/Archives/edgar/data/1367644/000136764416000074/R17.htm).
- YUM, November 2016. The gap came from 2016-11-01, the first trading day
  after Yum Brands distributed shares of Yum China on 2016-10-31.
  [Yum Brands filing (cited, not re-verified by reviewer)](https://www.sec.gov/Archives/edgar/data/1041061/000104106116000097/form8k11316.htm).

Seven of ten gaps (70%) remain unexplained. The read-only daily check used the
same file rows and stored Yahoo prices as the monthly comparison. Both sources
had the same recorded dates in all ten months. In four other months, replacing
one daily return with Yahoo's left the differences shown below. These are
observed gaps with no verified cause. Each remaining gap is the recomputed CRSP
monthly return minus Yahoo's monthly return, in percentage points.
[Daily gap evidence](../_crsp_gap_diagnostics.json).

| Stock | Trading date | Daily gap, points | Remaining monthly gap, points |
|---|---|---:|---:|
| SANM | 2009-04-01 | +1.7451 | +0.0000544 |
| WMB | 2000-02-01 | -2.3999 | -0.0001216 |
| WU | 2013-12-03 | +3.1713 | +0.0122330 |
| WU | 2015-06-23 | +3.4243 | +0.0069498 |

The database was inspected through a read-only connection before the run. The
stock-link table behind `market.stock_spans` was `ref.splice_links`. The comparison
used its `release_id`, `permno`, `symbol` and `first_yf_date` columns. It selected
release 1 through `ref.releases.release_id` and `status`, then used each link on or
after its recorded first Yahoo date. The default bar reader read stored Yahoo
daily closes on a separate read-only database connection from the link lookup.
The stored Yahoo bars come from the yfinance loader, which requests adjusted
prices using `auto_adjust=True`.
[Link schema](../../../../sql/kaggle_schema.sql),
[database bar reader](../../../../src/ggTrader/data/bars.py#L208),
[Yahoo loader](../../../../src/ggTrader/data/live/yfinance_loader.py#L69).

Only 916 of the file's 25,754 PERMNOs (3.6%) have a published link. Those
links were built using agreement between the sources. The sample reflects
those linked stocks. The comparison leaves coverage and accuracy for
unlinked stocks unverified, including stocks that stopped trading.
[Publication procedure](../../../../docs/kaggle_import_runbook.md),
[run results](../_crsp_check.json).

### Earliest use and limits

The first observed daily price is dated 1968-01-02. A historical test could first
use that closing observation after trading ended on that date. The file has no
publication timestamp, so the audit cannot establish when this exact retained
value first became available. Tests that include stocks that stopped trading
need a separate source or an explicit assumption for the final gain or loss.
[Run results](../_crsp_check.json), [combined tape limits](../../../../docs/kaggle_import_runbook.md).

The calculation used local read-only inputs. It took 17.80 seconds and peaked at
1,247,236 KiB of process memory. Both result files record the exact code revision,
the retained CRSP fingerprint and a fingerprint of the Yahoo bars read.
[Run results](../_crsp_check.json), [daily gap evidence](../_crsp_gap_diagnostics.json).
