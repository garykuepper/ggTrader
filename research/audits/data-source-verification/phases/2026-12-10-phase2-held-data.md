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

## 2. OSAP predictor availability

Candidate 7's blocker remains. The held Open Source Asset Pricing (OSAP) predictor
file contains the company measures. Their historical public dates remain
unverified. The file also contains values labeled beyond the audit month.
[Run results](../_osap_check.json), [candidate 7](../../../WEB_RESEARCH_CANDIDATES.md).

### File coverage

The file's SHA-256 fingerprint, a digest of its bytes, matched the saved
fingerprint for revision `ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40`. It contains
5,544,521 rows with positive stock identifiers and well-formed month labels
from December 1925 through November 2027. The database copy, OSAP load 12, matched the row count and all
209 predictor names after ignoring capitalization. The database check covered
row counts and column names. [Run results](../_osap_check.json).

Coverage through December 2026 used 5,515,840 rows. All 209 predictors had at
least one filled value in those rows. The two coverage files record each
predictor's first and last filled month and the share of the file's eligible
rows with a value, overall and by year. The denominator is the set of
stock-months in the file for the period measured.
[Coverage by predictor](../osap_coverage_by_predictor.csv),
[coverage by year](../osap_coverage_by_year.csv).

### Future month labels

The audit excluded 28,681 rows labeled January through November 2027 from
historical coverage. Those rows held 942,036 filled values across 50 predictors.
Of those values, 910,868 (96.69%) exactly matched the same stock and predictor
in December 2026. Another 31,006 differed and 162 had no filled December value
to compare. Twenty-eight rows carry the last label, November 2027.
[Run results](../_osap_check.json).

Chen and Zimmermann describe carrying the last observation forward for data
that update less often than monthly. The repeats are consistent with that
practice. The release notes describe source coverage through December 2025,
with exceptions. The audit cites those notes by link only. The audit could not trace the differing values or the
November 2027 cutoff to individual source records or a specific build step.
[Working paper, p. 8](https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm),
[release notes](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/Release%20Notes%202026.10.md).

### Publication timing

Chen and Zimmermann's 2021 working paper describes a standard publication
lag, the wait from the end of an input's reporting period, of six months
for most annual accounting inputs and one quarter for most quarterly inputs.
Some signals instead use an earnings report date. The authors assume that
analyst estimates are available by the date of the estimate summary.
The paper says the accounting lag is applied when preparing the source data.
These general rules provide context. The audit assigns an input wait only
where the documentation identifies it for the individual predictor.
[Working paper, §2.2, printed p. 8, PDF p. 10 of 66, footnote 13, library ID `3a22b98783`](https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm).

The publisher treats the month label as the month-end when a value can be
used to predict later returns. The table gives the first month-end under
that convention. The held file has no source publication dates, so the audit
could not verify an earliest usable date for any class. The documented waits
apply to underlying inputs or to their construction. Adding them to the
published month labels would count the wait again.
[Dataset card, Data Format](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40/README.md#data-format),
[lag table](../osap_lag_table.csv), [run results](../_osap_check.json).

| Lag class | Predictors | Recorded input wait | First labeled month-end | Earliest verified use |
|---|---:|---|---|---|
| Documented | 5 | 6 months | 1926-06 | Unknown |
| Assumed | 2 | 60 months | 1986-01 | Unknown |
| Undocumented | 202 | Unknown in whole months | 1925-12 | Unknown |

The documented six-month waits cover four measures based on residual
institutional ownership, ownership adjusted for company size, and
`fgr5yrLag`, a long-term earnings forecast. The two assumed waits apply
to Bureau of Economic Analysis industry tables used in customer and
supplier momentum. The audit found 202 predictors without a documented
whole-month lag. `BMdec` is in that group. Its definition specifies
December market equity and gives no publication wait.
[SignalDoc definitions, release ref](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/SignalDoc.csv),
[lag table](../osap_lag_table.csv).

The signal documentation describes a four-day reporting wait for
`ShortInterest`, the number of shares sold short relative to shares outstanding.
It uses the mid-month observation. The lag table leaves its whole-month field
blank. The public main-revision listing recorded 62 files and byte sizes.
The 183,100-byte `SignalDoc.csv` at the `Data-Release-2026.10` release ref
(`dd105425`) is byte-for-byte identical to the copy at main revision
`ad1dfba5`. Both have SHA-256
`0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178`.
The two copies have separate dated folders and manifests.
[Main revision SignalDoc](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40/SignalDoc.csv),
[Data-Release-2026.10 SignalDoc](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/SignalDoc.csv),
[main listing and download](../_osap_source_docs.json),
[release listing and download](../_osap_release_source_docs.json).

### Comparison with McGill

The comparison matched each stock and calendar month from 2000-01-01 through
2023-12-31 against McGill load 2. Both OSAP book-to-market measures, which compare
accounting equity with market value, were paired with McGill's `be_me`.
The other pair came from the column names before checking any values. The rule
lowercased the names, removed underscores and selected the first shared name
alphabetically. The only match was `OScore` and `o_score`, measures of bankruptcy risk.
[Run results](../_osap_check.json), [signal definitions](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/SignalDoc.csv).

| OSAP | McGill | Shared stock-months with finite values | Pearson correlation, how closely values move together |
|---|---|---:|---:|
| `BM` | `be_me` | 206,304 | 0.484 |
| `BMdec` | `be_me` | 258,142 | 0.709 |
| `OScore` | `o_score` | 128,949 | 0.418 |

OSAP's `BM` takes the logarithm of book-to-market, which compresses
differences at the high end. McGill's `be_me` appears to use the ratio
directly. That difference in scale may understate agreement in the Pearson
correlation. The audit set no agreement threshold in advance.
[SignalDoc definitions, release ref](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/SignalDoc.csv),
[run results](../_osap_check.json).

The public preview shows a `Size` field. The publisher's main-revision README
says the downloadable predictor file deliberately omits `Price`, `Size`,
and `STreversal`, a short-term reversal measure. Accessing those signals
requires an account with Wharton Research Data Services (WRDS). The held
file lacks a size field to compare.
[Public preview](https://huggingface.co/datasets/OpenSourceAP/CrossSection),
[README, main revision ad1dfba5](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40/README.md).

All 273,373 McGill stock-months in the window matched OSAP keys, covering
12.06% of the 2,265,974 OSAP stock-months in that window. Each correlation
used only matched rows with finite values on both sides, meaning the values
were present and neither was infinite. Publication timing and agreement
outside the overlap remain unverified. [Run results](../_osap_check.json).

### Tests, deviations and limits

The audit skipped computing an earliest usable date for each class. Adding
an input wait to a published month-end label would count that wait again.
The tested `earliest_usable_yyyymm` helper adds a wait to an unadjusted input
month when that date is available.

The read-only scan took 49.15 seconds and peaked at 1,279,068 KiB of process memory.
[Run results](../_osap_check.json).

## 3. Earnings-estimate files

The audit downloaded both complete Parquet files (tables stored in a compressed column format)
from their public repositories on 2026-12-10. The recorded repository revisions, file hashes,
file paths, listings and measurements are in [the run results](../_eps_check.json); the
[download manifest](/media/thesix/ggTrader-data/eps-estimates-retry2-2026-12-10/MANIFEST.json)
records each finished download. The first attempt could list the files but the tree response did
not provide the required repository revision. Its [results](../_eps_first_attempt.json) and its
empty manifest in `/media/thesix/ggTrader-data/eps-estimates-2026-12-10/` are retained. The
[first retry](../_eps_check_retry1.json) downloaded both files, but stopped its second Yahoo
sample after one error and included negative denominators in its spread. This rerun uses a new
folder, continues after ordinary errors, and excludes negative and near-zero denominators and
sign flips from the spread. Both download sizes matched the earlier audit's listed sizes.

| File | Rows | Distinct symbols | Dates | Duplicate symbol-date rows | Changed pairs / pairs with multiple dates |
|---|---:|---:|---|---:|---:|
| jwigginton S&P 500 | 997 | 499 | 2024-02-26, 2024-03-11 | 0 | 177 / 450 |
| chuyin stocks | 1,356 | 1,356 | 2023-09-07 | 0 | 0 / 0 |

A symbol-quarter pair is one stock and the quarter named in `current_qtr`; a change means its
average current-quarter estimate differs across observed dates. Jwigginton has exactly two
dates, 14 days apart: 498 symbols appear on both and one appears on one date. Of the 498,
48 have a different `current_qtr` label on the two dates. Each such stock contributes two
symbol-quarter pairs that each occur on one date, while the single-date stock contributes
one. Thus 97 of its 547 symbol-quarter pairs occur on one date, and 450 appear on both.
The median gap between repeated dates for a symbol was 14 days. The chuyin file has one date
and no repeated symbol dates.

The repeated dates and single-day span suggest collection dates, but the audit did not verify
the publisher's definition of `date` or when these values became public. The code's
`event_dates` pattern label for the first file is only a frequency-threshold label; it does not
establish that these are event dates. Neither file establishes a complete point-in-time history,
a record of what was available on each past decision date: one has only two dates, the other
only one, and release timing, coverage and later changes are unverified. These limits matter for
[candidate 2, analyst estimate-revision momentum](../../../../research/candidates/analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md).

As a plausibility check, the audit divided the file's latest-date estimate by the live Yahoo
current-quarter estimate for the first 20 symbols alphabetically. The estimates concern
different quarters years apart, so this is a comparison against a live number, not a
point-in-time check or an accuracy test. For jwigginton all 20 comparisons returned values;
19 were included in the spread, from 0.274 to 1.587, and one was excluded. For chuyin 17
comparisons returned values; 15 were included in the spread, from 0.476 to 2.565, and two were
excluded. Three other symbols produced `KeyError` and were recorded individually. The spread
excludes nonpositive or near-zero Yahoo estimates and sign flips; the raw comparisons retain
them. The alphabetical selection is not representative. Historical Yahoo estimates and matching
quarter definitions were not verified. [Raw comparisons](../_eps_check.json).

The clean-tree retry took 5.16 seconds and peaked at 195,188 KiB of process memory. This fix
is self-reviewed; independent review of the fix remains outstanding.

## 4. McGill, spread and loaded SEC data

The read-only audit measured stock and date coverage for the three monthly datasets.
A stock-month is one numeric stock ID, called a PERMNO, observed in one calendar month.
The comparison group was CRSP load 1 ordinary common shares on the NYSE, American
Stock Exchange and Nasdaq (share codes 10 and 11, exchange codes 1 to 3).
A stock counts if CRSP records it on at least one day in the month. This includes
stocks leaving the market before month-end. For each year, the numerator counts
stock-months present in both sources and the denominator counts CRSP stock-months.
The table sums both counts across years with a CRSP comparison. Months outside
the CRSP window have no measured comparison. [Annual results](../_held_other_check.json).

A stock-month key in both datasets verifies identifier overlap. Measure-by-measure
completeness, publication timing and independent agreement are separate checks.
[Monthly coverage and field totals](../_held_other_check.json).

| Source | CRSP overlap years | Matched stock-months / CRSP stock-months | First year | Last year |
|---|---|---:|---:|---:|
| McGill | 2000–2023 | 273,373 / 1,255,604 (21.77%) | 18.13% | 24.54% |
| Spread estimates | 1968–2021 | 3,153,856 / 3,153,856 (100.00%) | 100.00% | 100.00% |
| Open Source Asset Pricing | 1968–2024 | 3,304,462 / 3,304,462 (100.00%) | 100.00% | 100.00% |

The completed McGill load 2 reader returned 273,373 rows and
3,349 stock IDs from 2000-01-31 to 2023-12-29.
Its import label is `large_stocks_only`. The recorded size category is `B` for
all 273,373 rows. The independent size check ranks common stocks by absolute
price times shares outstanding on the final CRSP session in each sampled month.
A quartile is one of four groups with roughly equal numbers of stocks. The match
counts show how strongly this sample favors larger companies. [Size checks](../_held_other_check.json).

| Session | Largest quarter | Second quarter | Third quarter | Smallest quarter |
|---|---:|---:|---:|---:|
| 2000-01-31 | 1,228 / 1,653 (74.29%) | 13 / 1,653 (0.79%) | 0 / 1,652 (0.00%) | 0 / 1,652 (0.00%) |
| 2011-12-30 | 875 / 946 (92.49%) | 2 / 946 (0.21%) | 0 / 946 (0.00%) | 0 / 945 (0.00%) |
| 2023-12-29 | 970 / 1,006 (96.42%) | 28 / 1,005 (2.79%) | 0 / 1,005 (0.00%) | 0 / 1,005 (0.00%) |

The held spread file starts in **1926**. It contains 4,770,785 rows in
575,232,124 bytes, with valid month labels from 1926-01-01 to 2021-12-01.
The span uses the first day to represent each CSV month. Completed load 10 has
4,770,785 rows and labels the same months by month-end, from
1926-01-31 to 2021-12-31. It is tagged `unaudited_sample`,
meaning stock coverage was unaudited at import. It has 36,146
distinct source keys. 3,621,277 rows (75.91%)
map to 25,308 CRSP stock IDs. 1,149,508
rows have no mapped ID, and 79,127 rows have a
blank value in the SPREAD field. The spread estimates the gap between buy and sell quotes.
The file carries sample estimates and gives no publication timestamps.
[Spread file and load measurements](../_held_other_check.json).

The completed Open Source Asset Pricing load 12 also has the
`unaudited_sample` label. Its 5,544,521 rows
cover 40,518 stock IDs from
1925-12-31 to 2027-11-30. The annual coverage counts
exclude 33,784 rows whose month-end labels
fall after the audit day. This includes later days in the audit month. The earlier
predictor check used a calendar-month cutoff. Presence in a month gives no
publication timestamp for a predictor. [Annual stock coverage](../_held_other_check.json),
[predictor availability](#2-osap-predictor-availability).

### Loaded filings and transaction dates

The SEC, the U.S. Securities and Exchange Commission, collects company filings.
The audit counted completed imports. It reports when cached responses were fetched,
when indexes or headers say filings were filed, and when retrospective stock exit
labels say a stock last traded. These date fields describe different events.
The Form 4 table contains reports of company insiders' transactions. Its row count
appears twice because the same records were measured using two date fields. A
supplemental check used the same date rule on House trade disclosures. The date range
uses only dates within the audit bounds.
[Loaded-source profiles](../_held_other_check.json).

| Source | Rows | Date field | Valid date span | Out of range | Blank or unreadable |
|---|---:|---|---|---:|---:|
| SEC load 4 | 403 | fetched_at | 2026-11-24 to 2026-11-24 | 0 | 0 |
| SEC load 5 | 303 | fetched_at | 2026-11-25 to 2026-11-25 | 0 | 0 |
| SEC load 6 | 24,380,319 | date_filed | 1999-01-04 to 2025-03-31 | 0 | 0 |
| SEC load 7 | 277 | filed_date | 2000-02-08 to 2004-11-19 | 0 | 0 |
| SEC load 8 | 251 | last_date | 2000-02-01 to 2004-12-14 | 0 | 0 |
| SEC load 9 | 141 | last_date | 2005-06-24 to 2024-07-05 | 0 | 0 |
| SEC load 11 | 937,777 | date_filed | 1994-07-01 to 1998-12-31 | 0 | 0 |
| Form 4 transactions | 783,982 | transaction_date | 1993-12-10 to 2026-07-17 | 10 | 0 |
| Form 4 filings, same rows | 783,982 | filing_date | 2015-01-02 to 2026-07-17 | 0 | 0 |
| House trade disclosures | 39,486 | transaction_date | 2013-01-24 to 2026-07-08 | 4 | 0 |

## 5. Downloaded files and provider entries

The inventory names 17 sources outside the database. The audit measured retained
files for 15 of those sources. Two entries point to provider catalogs
with no separate file to measure. The Gu–Kelly–Xiu file was read as a stream under the
6 GiB memory cap. The audit counted 4,117,300
rows from 3,836,202,174 bytes. A file's schema, meaning its
column names, and the duplicate-check fields are in the JSON.
[File profiles](../_held_other_check.json), [inventory](../inventory.csv).

| Source or input | Files | Rows | Observed valid span | Repeated keys or rows | Outside date rule | Blank or unreadable dates |
|---|---:|---:|---|---:|---:|---:|
| gu-kelly-xiu | 1 | 4,117,300 | 1957-01-31 to 2021-12-31 | 0 | 0 | 0 |
| insider-trades | 1 | 3,469,846 | 1983-07-29 to 2026-05-06 | 143,658 | 20 | 0 |
| sec-company-facts | 1 | 82,208,106 | 1932-08-04 to 2026-11-30 | 41,494 | 861 | 0 |
| sec-company-submissions | 1 | 289,381 | 2009-04-15 to 2026-11-19 | 12 | 0 | 0 |
| spy-holdings | 26 | 13,046 | 2000 to 2025 | 1,460 | 0 | 0 |
| sp500-membership-features | 3 | 3,633,154 | 2015-01-01 to 2025-12-31 | 0 | 0 | 0 |
| quandl-wiki | 1 | 15,389,314 | 1962-01-02 to 2018-03-27 | 0 | 0 | 0 |
| stooq | 16,826 | 46,717,991 | 1900-01-01 to 2026-11-30 | 0 | 2,760 | 0 |
| arandkei | 20 | 67,645 | 1987-06-12 to 2026-03-03 | 44 | 0 | 31 |
| finzdata / prices_2008_2009.csv | 1 | 47,703 | 2008-01-02 to 2009-12-31 | 0 | 0 | 0 |
| finzdata / companies.csv | 1 | 100 | 2008-07-28 to 2026-11-05 | 0 | 0 | 0 |
| finzdata / survivorship_case_results.csv | 1 | 3 | unmeasured | 0 | 0 | 0 |
| fama-french | 8 | 67,218 | 1926-07-01 to 2026-08-31 | 0 | 0 | 0 |
| shiller | 1 | 1,870 | 1900-01-01 to 2026-10-01 | 0 | 348 | 0 |
| alpaca-spy-minute-bars | 129 | 2,155,686 | 2016-01-04 to 2026-09-30 | 0 | 0 | 0 |
| alpaca-sip | — | — | no retained file | — | — | — |
| massive / B5 pilot | 2,100 | 1,002 | 2024-12-10 to 2026-12-09 | 0 | 0 | 0 |
| massive / C8 pilot | 2,054 | 1,002 | 2024-12-09 to 2026-12-08 | 0 | 0 | 0 |
| state-street | 1 | 13,501 | 1993-03-19 to 2026-12-09 | 0 | 0 | 0 |
| ProShares issuer data downloads | — | — | no retained file | — | — | — |
| ProShares tax supplements | — | — | no retained file | — | — | — |

A repeated record means an extra occurrence of the measured key. Price files use
the date and stock symbol within each file where supplied. The S&P 500
membership files use a stock-date key for prices and an event key with the dates
and identity fields supplied by each event file. The SEC facts count matches
across two compact numerical fingerprints of the full row, the result of
summarizing the observed values into two integers. The downloaded insider file
counts identical exported trade fields. A match does not establish that two
source filings describe the same trade. Fama–French files count repeated dates
within each return table. The study sums within-file counts except where the
JSON says that identical price records were compared across a pilot's files.
Duplicate counts apply to each named source and its stated scope.
[Keys and duplicate scope](../_held_other_check.json).

The Massive file counts include every inspected pilot blob, and the row counts
include only saved daily price observations.

The common date rule excludes dates before 1900-01-01 and after one day past the
audit date. For the Shiller workbook, the early dates excluded by that common
rule are legitimate older observations. The Finzdata price and company lists use
different date fields and are displayed separately. Filing acceptance times in
the submissions file and date labels in the stock files still require historical
availability checks before use in a test that imitates past decisions.
[Input profiles](../_held_other_check.json), [earlier date-rule evidence](../phases/2026-12-10-phase1-inventory.md#2-measured-coverage).

## 6. Forward collection

From 2026-11-30 through 2026-12-09, the calendar shows 8 expected
New York Stock Exchange trading sessions. The audit found 8
days with a daily collection run and 8 days with bars.
The missed-session list and the earlier-listing catch-up list are both empty. There were 12 total recorded runs
(nasdaq+alpaca-sip 8, yahoo-shares 4). Share-count runs are separate from daily price and listing
capture. A bar records prices over an interval. [Session results](../_held_other_check.json).

The cutoff is 2026-12-10T21:43:26.874802+00:00. The audit counts sessions after
14:31 Pacific and at least 15
minutes after each exchange close. The service starts at 14:00 Pacific, with
a one-minute scheduling precision and a 30-minute run limit. The study uses the
same exchange calendar as the collector for holidays and early closes.
[Timer](../../../../scripts/systemd/ggtrader-forward-collect.timer),
[service](../../../../scripts/systemd/ggtrader-forward-collect.service).

The plan incorrectly pointed to `src/ggTrader/data/forward.py` for table names.
The audit used the collector and its schema definition. It checked names,
column types and physical sizes of time-partitioned tables in PostgreSQL's
read-only schema views. Exact row counts use the parent relations so they cover
compressed and uncompressed parts. The forward queries use these columns.

- `loads` uses `load_id`, `day`, `source` and `created_at`.
- `listing_snapshots` uses `day`.
- `daily_bars` uses `day`, `load_id`, `symbol`, `feed`, `open`, `high`, `low`,
  `close` and `volume`.
- `gaps` and `shares_outstanding` use `day`.
- `symbol_status` uses `last_seen`.

[Schema](../../../../sql/forward_schema.sql), [collector](../../../../scripts/forward_collect.py),
[observed column types and measurements](../_held_other_check.json).

| Session | All runs | Listing rows | Price bars | Gap rows | Status rows by last-seen date | Share-count rows |
|---|---:|---:|---:|---:|---:|---:|
| 2026-11-30 | 3 | 13,307 | 5,292 | 179 | 5,302 | 5,407 |
| 2026-12-01 | 1 | 13,303 | 5,284 | 155 | 5,292 | 1 |
| 2026-12-02 | 1 | 13,307 | 5,299 | 143 | 5,306 | 0 |
| 2026-12-03 | 1 | 13,319 | 5,312 | 133 | 5,312 | 0 |
| 2026-12-04 | 1 | 13,315 | 5,285 | 162 | 5,285 | 0 |
| 2026-12-07 | 3 | 13,307 | 5,307 | 157 | 5,307 | 5,400 |
| 2026-12-08 | 1 | 13,312 | 5,307 | 128 | 5,307 | 1 |
| 2026-12-09 | 1 | 13,314 | 5,285 | 151 | 5,285 | 0 |

The Yahoo sample used 2026-12-07, 2026-12-08, 2026-12-09. The rule took up to
5 stock symbols per day ranked by forward volume times
closing price and chose the latest saved bar for each symbol and day. Alpaca's
SIP is a consolidated U.S. exchange feed. Yahoo daily open, high, low, close
and volume came from yfinance with automatic dividend adjustments turned off.
Yahoo's own handling of splits and the vendors' session boundaries can still
affect comparisons. Of 15 selected stock-days, 15 returned comparable bars. 3 closing prices agreed within one millionth of a percent. The median absolute close gap was 0.000003% and the maximum was 0.000006%.
Failures by symbol were none.
Yahoo returned no rate-limit error.
The highest-volume-dollar sample covers a small, selected set of stocks.
[Raw price observations](../_held_other_check.json).

### Run evidence

The clean first run at `f273a352` kept an error for the S&P 500 event file:
a stock-date key assumed a single ticker column. It also measured repeated
SEC facts within batches. The retry used the event fields where appropriate
and counted matching SEC fact fingerprints across the whole file.
The retry reused 8 file-source profiles from the clean first run after checking path, file size, modification time and the profile rules. The JSON records each reused profile and its original code revision.
The retry at `842dcb8f` ran in 292.98 seconds with peak process
memory of 2,876,312 KiB under the 6 GiB cap.
Both JSON files place the Git binding recorded during their live runs in the
study's provenance block. [First run](../_held_other_first_attempt.json), [retry evidence](../_held_other_check.json).

## Gate 2 (Held data known)

Phase 2 (Held data checks) measured the sources listed here and recorded a provisional
verdict and an evidence-backed availability status for each. The written gate
requires a stated earliest usable date for every held source. It remains open
because historical availability is unverified for some sources. Candidate 7
still lacks evidence that its Open Source Asset Pricing predictors were public
on the historical decision dates. The table covers the original held inventory
and the two earnings-estimate files acquired earlier in Phase 2 (Held data checks).
Each verdict applies to the use described in that row.
[Phase 2 (Held data checks) design](../../../../docs/superpowers/specs/2026-12-10-data-source-verification-design.md#phase-2-held-data-checks),
[candidate 7 evidence](#2-osap-predictor-availability).

| Source | What was measured | Main limit found | Earliest usable date verified | provisional; final verdicts are written in Task 10 (Phase 6 (Verdicts and unblock list)) |
|---|---|---|---|---|
| CRSP daily stock prices | [Price and return comparison](#1-crsp-daily-prices) | Final gains and losses after delisting are missing. Add one delisting-return series for stocks that stopped trading. | not verified — the 1968-01-02 close has no retained publication timestamp. | usable with a fix |
| CRSP-derived daily prices | [Inventory and coverage notes](../inventory.csv) | Carries the same missing final returns. Apply one delisting-return series at the last trade. | not verified — the underlying price history has no publication timestamps. | usable with a fix |
| McGill stock measures | [Stock and size coverage](#4-mcgill-spread-and-loaded-sec-data) | Coverage favors larger stocks. Add one independently timed small-stock panel for an all-stock test. | not verified — the dates label observations and do not establish when each input became public. | usable with a fix |
| Yahoo daily stock prices | [Daily Yahoo rows](../inventory.csv) | Includes gaps and lacks a complete history of stocks that stopped trading. Use for overlapping-price checks. | not verified — this rolling copy gives observation dates and has no saved historical versions. | usable now |
| Frozen Yahoo daily copy | [Frozen copy](../inventory.csv) | One retained snapshot of an incomplete universe. Use as a pinned comparison tape. | not verified — snapshot dates do not establish historical publication times. | usable now |
| Yahoo SPY 1993–99 | [SPY rows](../inventory.csv) | Covers one fund using the adjustments available at the time of the snapshot. Use as a benchmark comparison. | not verified — historical adjustment release times are absent. | usable now |
| SEC load 4, saved responses | [Counts and fetch dates](#loaded-filings-and-transaction-dates) | Partial cache. Use to inspect the saved responses. | 2026-11-24 — first recorded local fetch date. | usable now |
| SEC load 5, saved responses | [Counts and fetch dates](#loaded-filings-and-transaction-dates) | Second partial cache. Use to inspect the saved responses. | 2026-11-25 — first recorded local fetch date. | usable now |
| SEC load 6, filings index | [Counts and filing dates](#loaded-filings-and-transaction-dates) | Filing list with calendar dates and no intraday timestamps. Use for finding filings. | not verified — the index gives the filing date, without public arrival time. | usable now |
| SEC load 7, filing headers | [Counts and header dates](#loaded-filings-and-transaction-dates) | Selected filings. Use to cross-check the sampled filing IDs. | not verified — the header date omits the time of publication. | usable now |
| SEC load 8, stock exit labels | [Counts and exit dates](#loaded-filings-and-transaction-dates) | Selected stock exits. Use as outcomes to check after the event. | not verified — last-trade dates precede the audit's retrospective labels. | usable now |
| SEC load 9, stock exit labels | [Counts and exit dates](#loaded-filings-and-transaction-dates) | Selected stock exits from later years. Use as outcomes to check after the event. | not verified — last-trade dates precede the audit's retrospective labels. | usable now |
| SEC load 11, gap filings index | [Counts and filing dates](#loaded-filings-and-transaction-dates) | Calendar dates without intraday timestamps. Use for finding filings in the gap years. | not verified — the index gives the filing date, without public arrival time. | usable now |
| Estimated gaps between buy and sell quotes | [Raw CSV and stock coverage](#4-mcgill-spread-and-loaded-sec-data) | Some stock keys have no verified match. Resolve the unmatched stock keys before using them and pin one month-to-availability rule. | not verified — month labels give neither a publication date nor a time. | usable with a fix |
| Open Source Asset Pricing predictors | [Release timing](#publication-timing) and [stock coverage](#4-mcgill-spread-and-loaded-sec-data) | Candidate 7 remains blocked. Verify predictor input dates for the intended signal set and match its stock keys to the intended price release. | not verified — source publication dates are absent. | usable with a fix |
| S&P 500 membership periods | [Latest version and period count](../phases/2026-12-10-phase1-inventory.md#changes-from-the-dated-inventory) | Effective dates need announcement dates for a test that trades announcements. Add one announcement-date field for the intended events. | not verified — the period start gives effective membership. | usable with a fix |
| Saved S&P 500 membership versions | [Versions and latest coverage](../_inventory_summary.json) | Each saved version has a coverage window. Use it as a reproducible snapshot. | not verified — the coverage-end field gives the dates covered by the version. | usable now |
| Forward collection | [Runs, NYSE sessions and Yahoo spot check](#6-forward-collection) | Short observation history and a limited price comparison. Use the dated captured bars and account for listed gaps. | 2026-11-30 — first recorded local daily capture with bars. | usable now |
| Loaded Form 4 transactions | [Trade-date and filing-date checks](#loaded-filings-and-transaction-dates) | Has impossible dates. Reject those records and verify one filing source and timestamp per event used. | not verified — date fields alone do not establish intraday availability. | usable with a fix |
| Gu–Kelly–Xiu stock measures | [File profile](#5-downloaded-files-and-provider-entries) | The dates label a monthly stock panel. Validate one forecasting cutoff rule for the intended measure set. | not verified — this scan measured month labels and keys. | usable with a fix |
| Downloaded insider transactions | [File profile](#5-downloaded-files-and-provider-entries) | Contains out-of-range dates. Exclude them and join used events to SEC filing timestamps. | not verified — the file's date meaning and filing-time link are unverified. | usable with a fix |
| SEC company facts | [File profile](#5-downloaded-files-and-provider-entries) | Period-end dates describe the business report. Join facts to the corresponding submissions by filing ID and verify units. | not verified — the facts file gives no availability time. | usable with a fix |
| SEC company submissions | [Acceptance-date profile](#5-downloaded-files-and-provider-entries) | The accepted field supplies a filing-time candidate. Validate its timezone and match it to the filing IDs used. | not verified — the profile checked date ranges, without validating time of day or timezone. | usable with a fix |
| SPY holdings files | [File profile](#5-downloaded-files-and-provider-entries) | The files label a year. Recover a dated snapshot for each intended index cross-check. | not verified — a year in a filename does not date a holdings observation. | usable with a fix |
| S&P 500 membership and daily features | [File profile](#5-downloaded-files-and-provider-entries) | Dates label rows and event coverage differs by stock. Match each index event used to a dated announcement. | not verified — no announcement timing was checked. | usable with a fix |
| Quandl WIKI prices | [File profile](#5-downloaded-files-and-provider-entries) | The held copy misses earlier stocks that stopped trading. Verify the copy's origin and terms and add one independent delisted-stock price source for full-market tests. | not verified — the audit measured price dates only. | usable with a fix |
| Stooq daily data | [File profile](#5-downloaded-files-and-provider-entries) | Mixes markets and includes early date labels needing checks. Validate the instrument and adjustment history for the subset used. | not verified — date labels carry no publication or revision history. | usable with a fix |
| Arandkei delisted stocks | [File profile](#5-downloaded-files-and-provider-entries) | Selected exits and some unreadable dates. Repair or exclude affected rows and cross-check the exits used against one independent history. | not verified — the file has price dates without a verified historical vintage. | usable with a fix |
| Finzdata sample | [Separate input profiles](#5-downloaded-files-and-provider-entries) | Price, company-list and strategy-result files have different coverage. Use independently as a narrow research comparison. | not verified — the price window and company last-trade dates label different events. | usable now |
| Fama–French series | [Archive profile](#5-downloaded-files-and-provider-entries) | Multiple portfolios and periods. Use the cited series for retrospective comparisons. | not verified — monthly and annual observation labels give no release dates. | usable now |
| Shiller series | [Workbook profile](#5-downloaded-files-and-provider-entries) | The common date cutoff excludes legitimate early records. Use the workbook for retrospective context within the checked range. | not verified — this workbook gives observation months with no historical release dates. | usable now |
| Alpaca SPY minute bars | [Bar-chunk profile](#5-downloaded-files-and-provider-entries) | Covers one fund. Use for retained price-history comparisons. | not verified — bars give trade times and no historical publication log. | usable now |
| Alpaca SIP provider entry | [Catalog-only evidence](#5-downloaded-files-and-provider-entries) | This inventory entry has no separate held copy. The minute and forward datasets have their own rows. | not verified — no file to date. | [dead](#5-downloaded-files-and-provider-entries) |
| Massive pilot prices | [Saved pilot bar profiles](#5-downloaded-files-and-provider-entries) | A short saved fund sample. Use for replay of the indicated research pilots. | not verified — retained files label the session and the profile did not establish historical availability. | usable now |
| State Street distribution workbook | [Workbook profile](#5-downloaded-files-and-provider-entries) | Ex-dates give the first trading day without the payout. Match one dated issuer declaration for each payout used in a test. | not verified — ex-dates give no declaration time. | usable with a fix |
| ProShares provider entry | [Catalog-only evidence](#5-downloaded-files-and-provider-entries) | No issuer workbook retained. Retain one SSO distribution workbook with dated issuer declarations for the window used. | not verified — no held file to date. | usable with a fix |
| jwigginton earnings estimates | [Estimate-file observations](#3-earnings-estimate-files) | Two observation days leave almost all historical changes unobserved. | not verified — the date definition and release timing were not verified. | [dead](#3-earnings-estimate-files) |
| chuyin earnings estimates | [Estimate-file observations](#3-earnings-estimate-files) | One date and no history of changes. | not verified — release timing and the date definition are unverified. | [dead](#3-earnings-estimate-files) |
