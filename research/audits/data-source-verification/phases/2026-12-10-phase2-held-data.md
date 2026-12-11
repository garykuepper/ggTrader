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

| Source or input | Files | Rows | Span within date rule | Repeated keys or rows | Outside date rule | Blank or unreadable dates |
|---|---:|---:|---|---:|---:|---:|
| gu-kelly-xiu | 1 | 4,117,300 | 1957-01-31 to 2021-12-31 | 0 | 0 | 0 |
| insider-trades | 1 | 3,469,846 | 1983-07-29 to 2026-05-06 | 143,658 | 20 | 0 |
| sec-company-facts | 1 | 82,208,106 | 1932-08-04 to 2026-12-12 | 41,494 | 860 | 0 |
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
current UTC date. The rerun crossed midnight UTC before scanning the SEC facts file.
The upper limit moved from 2026-12-11 to 2026-12-12, so one more date label fell
within the range. This label does not establish when the fact became public.
[Earlier profile](_held_other_check_before_clean_rerun.json), [rerun profile](../_held_other_check.json).

The first run logged nine empty Stooq files. The earliest accepted
Stooq date, 1900-01-01, equals the lower cutoff and is probably a placeholder.
The audit did not inspect those records further. [Empty-file log](2026-12-10-stooq-empty-file-log.txt).

For the Shiller workbook, the early dates excluded by that common
rule are legitimate older observations. The Finzdata price and company lists use
different date fields and are displayed separately. Filing acceptance times in
the submissions file and date labels in the stock files still require historical
availability checks before use in a test that imitates past decisions.
[Input profiles](../_held_other_check.json), [earlier date-rule evidence](../phases/2026-12-10-phase1-inventory.md#2-measured-coverage).

## 6. Forward collection

From 2026-11-30 through 2026-12-10, the calendar shows 9 expected
New York Stock Exchange trading sessions. The audit found 9
days with a daily collection run and 9 days with bars.
All sessions had a same-day capture. The audit counted 13 runs
(nasdaq+alpaca-sip 9, yahoo-shares 4). Share-count runs are separate from daily price and listing
capture. A bar records prices over an interval. The rerun adds the December 10 session
and counts 11 more status rows with December 3 as their last-seen date. [Session results](../_held_other_check.json).

The cutoff is 2026-12-10T23:58:05.602090+00:00. The audit counts sessions after
14:31 Pacific and at least 15
minutes after each exchange close. The service starts at 14:00 Pacific, with
a one-minute scheduling precision and a 30-minute run limit. The study uses the
same exchange calendar as the collector for holidays and early closes.
[Timer](../../../../scripts/systemd/ggtrader-forward-collect.timer),
[service](../../../../scripts/systemd/ggtrader-forward-collect.service).

The plan incorrectly pointed to `src/ggTrader/data/forward.py` for table names.
The audit used the collector and its schema definition. Read-only PostgreSQL
views confirmed the table names and column types. All six forward tables are
ordinary tables. The only hypertable among the inspected relations was
`kaggle_crsp.daily`. A hypertable stores rows in time-based parts. The forward
queries use these columns.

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
| 2026-12-03 | 1 | 13,319 | 5,312 | 133 | 5,323 | 0 |
| 2026-12-04 | 1 | 13,315 | 5,285 | 162 | 5,285 | 0 |
| 2026-12-07 | 3 | 13,307 | 5,307 | 157 | 5,307 | 5,400 |
| 2026-12-08 | 1 | 13,312 | 5,307 | 128 | 5,307 | 1 |
| 2026-12-09 | 1 | 13,314 | 5,285 | 151 | 5,285 | 0 |
| 2026-12-10 | 1 | 13,322 | 5,300 | 138 | 5,300 | 0 |

The collector stores the full listing and requests price bars for a narrower
set of common-stock candidates and previously tracked symbols, with gaps
recorded for missing bars. The share-count table had one row each on
2026-12-01 and 2026-12-08.
[Collector selection](../../../../scripts/forward_collect.py#L509),
[daily counts](../_held_other_check.json).

The Yahoo sample used 2026-12-08, 2026-12-09, 2026-12-10. The rule took up to
5 stock symbols per day ranked by forward volume times
closing price and chose the latest saved bar for each symbol and day. Alpaca's
SIP is a consolidated U.S. exchange feed. Yahoo daily open, high, low, close
and volume came from yfinance with automatic dividend adjustments turned off.
The sample returned comparable bars for 15 of 15 selected stock-days across seven symbols. Three
closing prices agreed within one millionth of a percent. The median absolute close gap
was 0.000003%, and the maximum was 0.000006%. SIP volume was below Yahoo in 14 of 15
pairs with nonzero Yahoo volume. Across those pairs, the signed volume differences
ranged from 5.86% below to 0.09% above Yahoo volume. The opening prices differed by at least a
tenth of a cent in 8 pairs across AVGO, MSFT, MU, NVDA, SPCX, TSLA. The largest absolute
opening-price gap was $1.10 for MU on December 10. The causes of the gaps are unverified. The spot check
covers the selected stock-days. Feed accuracy and the broader symbol set need separate
validation.
[Raw price observations](../_held_other_check.json).

### Run evidence

The clean first run at `f273a352` kept an error for the S&P 500 event file:
a stock-date key assumed a single ticker column. It also measured repeated
SEC facts within batches. The retry used the event fields where appropriate
and counted matching SEC fact fingerprints across the whole file.
The retry reused eight file-source profiles. Reuse across commits required two
clean commits, matching inventory hashes and audit dates, matching file paths,
sizes and modification times, and a matching manual `FILE_PROFILE_VERSION`
for each source. That version is maintained when profile rules change. The
retry JSON records each reused profile's original Git revision.
The retry at `842dcb8f` ran in 292.98 seconds with peak process
memory of 2,876,312 KiB under the 6 GiB cap.
The results were repackaged after capture to put the original Git binding in
the study's provenance block. The original flat captures are committed beside
this report. The table gives the full SHA-256 fingerprints before and after
repackaging. SHA-256 is a fingerprint of the file's bytes.
The replacement guard changes only when the writer may save a result. The review
fix used the same measurements and required no new live run.
[Repackaging invocation](../README.md#repackage-the-held-data-captures).

| Run | Original capture | Original SHA-256 | Repackaged result | Repackaged SHA-256 |
|---|---|---|---|---|
| First run | [Original](_held_other_first_capture_flat.json) | `a8d97c26cd3d549ed11ee618aa5dafe2389f12a8ecfd77acf06fa48911ee654e` | [Repackaged result](../_held_other_first_attempt.json) | `ddc3d31f7ab46f032fa558bbb46bc9bf148a1b51f705091e1ecda72a212e940c` |
| Retry | [Original](_held_other_retry_capture_flat.json) | `50109e14cfae83493974f725dc83b62a390f3bd783e5ee667e489b3f82423098` | [Repackaged result](_held_other_check_before_clean_rerun.json) | `23b6307b4befc345ab228d08f93e412187c429d374699ddddc966c57d5bd1602` |

The latest run at clean commit `45f89b00` took 2,374.44 seconds and used up to
3,921,068 KiB of process memory. It scanned the files afresh and wrote its Git
revision directly to the result. Its inventory fingerprint matches the Phase 1
summary. [Latest held-data run](../_held_other_check.json), [inventory summary](../_inventory_summary.json).

## Gate 2 (Held data known)

Gate 2 (Held data known) remains open. It requires the earliest usable date for
every held source, and many of those dates remain unverified. Candidate 7 still
needs evidence that the Open Source Asset Pricing predictors were public on the
historical decision dates. The table covers the original held inventory and the
two earnings-estimate files acquired earlier in Phase 2 (Held data checks). The
[publication-date supplement](2026-12-10-phase2-publication-date-supplement.md)
adds examples for three sources and records the scope and gaps for all 38.
[Phase 2 (Held data checks) design](../../../../docs/superpowers/plans/2026-12-10-data-source-verification.md#task-6c-phase-2-held-data-checks-publication-dates),
[candidate 7 evidence](#2-osap-predictor-availability).

**Usable now** means usable today, without further work, for the stated use.
A use marked **Calendar dates only** is retrospective and relies on the
source's own date labels. A **Point-in-time** use requires evidence that the
information was available by the decision date. A point-in-time use with
unverified availability needs a fix. The effort estimates assume one scoped
sample or research window, existing project tools and access to the named
records. They exclude waiting for access or publisher responses.

| Source | What was measured | Stated use | Main limit and any fix | Earliest usable date verified | Provisional verdict |
|---|---|---|---|---|---|
| CRSP daily stock prices | [Price and return comparison](#1-crsp-daily-prices) | Calendar dates only. Check historical common-stock total returns through delisting. | Final gains and losses after delisting are missing. Match and test a delisting-return series for the study universe (estimated 2–4 days). | not verified — the 1968-01-02 close has no retained publication timestamp. | usable with a fix |
| CRSP-derived daily prices | [Inventory and coverage notes](../inventory.csv). Measured in Phase 1 only (inventory), not re-measured in Phase 2. | Calendar dates only. Compare derived returns through stocks' final exits. | The inventory identifies CRSP daily as the source. Check the derived rows for missing exit returns and attach a delisting-return series for the study universe (estimated 2–4 days). | not verified — the underlying price history has no publication timestamps. | usable with a fix |
| McGill stock measures | [Stock and size coverage](#4-mcgill-spread-and-loaded-sec-data) | Point-in-time. Test company measures across stock sizes as they were known on decision dates. | Coverage favors larger stocks. Add a small-stock sample and verify publication dates for the measures used in both samples (estimated 3–5 days). | not verified — the dates label observations and do not establish when each input became public. | usable with a fix |
| Yahoo daily stock prices | [Daily Yahoo rows](../inventory.csv). Measured in Phase 1 only (inventory), not re-measured in Phase 2. | Calendar dates only. Check overlapping daily prices on shared calendar dates. | The inventory records dated prices for use where the series overlap. | not verified — the inventory records observation dates, with no public-date field verified. | usable now |
| Frozen Yahoo daily copy | [Frozen copy](../inventory.csv). Measured in Phase 1 only (inventory), not re-measured in Phase 2. | Calendar dates only. Use the retained copy for repeatable overlapping-price comparisons. | The inventory records a retained copy with dated price rows. | not verified — the inventory records observation dates, with no public-date field verified. | usable now |
| Yahoo SPY 1993–99 | [SPY rows](../inventory.csv). Measured in Phase 1 only (inventory), not re-measured in Phase 2. | Calendar dates only. Compare SPY benchmark prices over the covered dates. | The inventory lists prices for one fund over a fixed window. | not verified — the inventory did not verify a public-date field. | usable now |
| SEC load 4, saved responses | [Counts and fetch dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Inspect the retained responses by fetch date. | The partial cache has recorded local fetch dates for the responses it contains. | 2026-11-24 — first recorded local fetch date. | usable now |
| SEC load 5, saved responses | [Counts and fetch dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Inspect the second cache by fetch date. | The second partial cache has recorded local fetch dates for the responses it contains. | 2026-11-25 — first recorded local fetch date. | usable now |
| SEC load 6, filings index | [Counts and filing dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Find filings by their recorded filing dates. | The index contains calendar dates sufficient for a lookup. | not verified — the index gives the filing date, without public arrival time. | usable now |
| SEC load 7, filing headers | [Counts and header dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Cross-check filing IDs in the sampled headers. | The retained headers cover selected filings and contain the IDs used in the check. | not verified — the header date omits the time of publication. | usable now |
| SEC load 8, stock exit labels | [Counts and exit dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Check selected stock exits as outcomes after the event. | The recorded last-trade dates support an outcome comparison for the selected stocks. | not verified — last-trade dates precede the audit's retrospective labels. | usable now |
| SEC load 9, stock exit labels | [Counts and exit dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Check selected later stock exits as outcomes after the event. | The recorded last-trade dates support an outcome comparison for the later sample. | not verified — last-trade dates precede the audit's retrospective labels. | usable now |
| SEC load 11, gap filings index | [Counts and filing dates](#loaded-filings-and-transaction-dates) | Calendar dates only. Find filings by calendar date in the gap years. | The index contains calendar dates sufficient for a lookup. | not verified — the index gives the filing date, without public arrival time. | usable now |
| Estimated gaps between buy and sell quotes | [Raw CSV and stock coverage](#4-mcgill-spread-and-loaded-sec-data) | Point-in-time. Use monthly spread estimates known on each test date. | Some stock keys remain unmatched. Resolve the stock keys used in the study and verify when the monthly values were published (estimated 2–4 days). | not verified — month labels give neither a publication date nor a time. | usable with a fix |
| Open Source Asset Pricing predictors | [Release timing](#publication-timing) and [stock coverage](#4-mcgill-spread-and-loaded-sec-data) | Point-in-time. Test candidate 7 using predictors available on each decision date. | Candidate 7 remains blocked on predictor timing. Verify publication dates for the chosen predictors and match their stock IDs to the study's price release (estimated 3–5 days). | not verified — source publication dates are absent. | usable with a fix |
| S&P 500 membership periods | [Latest version and period count](../phases/2026-12-10-phase1-inventory.md#changes-from-the-dated-inventory). Measured in Phase 1 only (inventory), not re-measured in Phase 2. | Point-in-time. Trade index announcements using the information then available. | The inventory records effective dates. Verify and record the publication dates of the announcements used in the test (estimated 1–3 days). | not verified — the period start gives effective membership. | usable with a fix |
| Saved S&P 500 membership versions | [Versions and latest coverage](../_inventory_summary.json). Measured in Phase 1 only (inventory), not re-measured in Phase 2. | Calendar dates only. Compare past effective membership across saved versions. | The inventory records versions and their coverage windows for retrospective comparison. | not verified — the coverage-end field gives the dates covered by the version. | usable now |
| Forward collection | [Runs, NYSE sessions and Yahoo spot check](#6-forward-collection) | Point-in-time. Replay decisions only after the recorded local capture time. | The collector records local capture times and gaps for the short period covered. | 2026-11-30 — first recorded local daily capture with bars. | usable now |
| Loaded Form 4 transactions | [Trade-date and filing-date checks](#loaded-filings-and-transaction-dates) | Point-in-time. Test signals based on filings as they became public. | Some dates are out of range. Exclude those events and verify the public filing timestamp for each event in the sample (estimated 1–3 days). | not verified — date fields alone do not establish intraday availability. | usable with a fix |
| Gu–Kelly–Xiu stock measures | [File profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Test a subset of measures available at each monthly forecast cutoff. | The file labels stock-months. Verify publication dates for the selected measures against one forecast cutoff rule (estimated 2–4 days). | not verified — this scan measured month labels and keys. | usable with a fix |
| Downloaded insider transactions | [File profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Test signals using transactions after their filings became public. | Some dates are out of range. Exclude those events and join the sample to verified SEC publication timestamps (estimated 2–4 days). | not verified — the file's date meaning and filing-time link are unverified. | usable with a fix |
| SEC company facts | [File profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Test financial measures available by each historical decision date. | The facts carry period dates. Join the sample to the filings, verify their public acceptance timestamps and check the units (estimated 2–4 days). | not verified — the facts file gives no availability time. | usable with a fix |
| SEC company submissions | [Acceptance-date profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Date when sampled filings were available for decisions. | The acceptance field needs checking. Match the filing IDs and verify public acceptance times and their time zone (estimated 1–2 days). | not verified — the profile checked date ranges, without validating time of day or timezone. | usable with a fix |
| SPY holdings files | [File profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Use only holdings disclosed by each index cross-check date. | The filenames specify a year. Recover and verify a publication date for each holdings snapshot used (estimated 2–3 days). | not verified — a year in a filename does not date a holdings observation. | usable with a fix |
| S&P 500 membership and daily features | [File profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Use index changes after their announcements were public. | The files label dates and events. Match each sampled event to a verified publication date for its announcement (estimated 2–3 days). | not verified — no announcement timing was checked. | usable with a fix |
| Quandl WIKI prices | [File profile](#5-downloaded-files-and-provider-entries) | Calendar dates only. Compare full-market price histories, including stocks that stopped trading. | Earlier exits are missing from the held copy. Verify permitted use and supplement earlier delisted-stock prices within the comparison window (estimated 3–5 days). | not verified — the audit measured price dates only. | usable with a fix |
| Stooq daily data | [File profile](#5-downloaded-files-and-provider-entries) | Calendar dates only. Compare retrospective prices for a selected set of instruments. | The files mix markets and the first accepted date may be a placeholder. Check the instrument IDs, earliest observations and historical price adjustments in the subset (estimated 1–2 days). | not verified — date labels carry no publication or revision history. | usable with a fix |
| Arandkei delisted stocks | [File profile](#5-downloaded-files-and-provider-entries) | Calendar dates only. Cross-check selected stocks' retrospective price histories through delisting. | The sample has unreadable dates. Correct or exclude those records and compare the selected exits against an independent history (estimated 1–2 days). | not verified — the file has price dates without a verified historical vintage. | usable with a fix |
| Finzdata sample | [Separate input profiles](#5-downloaded-files-and-provider-entries) | Calendar dates only. Compare the supplied prices and company records within their respective date windows. | Separate measured spans let the price file and company list be compared within their own coverage. | not verified — the price window and company last-trade dates label different events. | usable now |
| Fama–French series | [Archive profile](#5-downloaded-files-and-provider-entries) | Calendar dates only. Compare past returns against the published portfolio series by period. | The archive supplies separate portfolio and period labels for retrospective matching. | not verified — monthly and annual observation labels give no release dates. | usable now |
| Shiller series | [Workbook profile](#5-downloaded-files-and-provider-entries) | Calendar dates only. Use the workbook for retrospective context within the checked range. | The workbook supplies observation months within that range. The common cutoff excludes some legitimate early records. | not verified — this workbook gives observation months with no historical release dates. | usable now |
| Alpaca SPY minute bars | [Bar-chunk profile](#5-downloaded-files-and-provider-entries) | Calendar dates only. Compare retained SPY minute price histories. | The saved chunks provide timed bars for the one fund covered. | not verified — bars give trade times and no historical publication log. | usable now |
| Alpaca SIP provider entry | [Catalog-only evidence](#5-downloaded-files-and-provider-entries) | Point-in-time. Use a separate SIP history for dates or symbols outside the retained captures. | This entry is a provider catalog. The held SIP bars are recorded under forward collection. Obtain a separate sample and verify when its bars were available (estimated 1–2 days). | not verified — the catalog entry has no separate retained dataset. | usable with a fix |
| Massive pilot prices | [Saved pilot bar profiles](#5-downloaded-files-and-provider-entries) | Point-in-time. Replay the fund research pilots with prices available by each decision time. | The retained files label sessions. Verify when the sampled bars were available using the pilot records and provider timestamps (estimated 1–2 days). | not verified — retained files label the session and the profile did not establish historical availability. | usable with a fix |
| State Street distribution workbook | [Workbook profile](#5-downloaded-files-and-provider-entries) | Point-in-time. Use payout announcements only after issue by the fund. | The ex-date is the first trading day without the payout. Verify the public declaration date for every payout used in the window (estimated 1–2 days). | not verified — ex-dates give no declaration time. | usable with a fix |
| ProShares provider entry | [Catalog-only evidence](#5-downloaded-files-and-provider-entries) | Point-in-time. Use SSO payout information known on each decision date. | This entry is a provider catalog. Retain an issuer workbook and verify the publication dates of its payout declarations for the window (estimated 1–2 days). | not verified — no held file to date. | usable with a fix |
| jwigginton earnings estimates | [Estimate-file observations](#3-earnings-estimate-files) | Calendar dates only. Reconstruct a sustained retrospective series of earnings-estimate revisions. | The held file has two observation days, so it cannot reconstruct the revision history. | not verified — the date definition and release timing were not verified. | [dead](#3-earnings-estimate-files) |
| chuyin earnings estimates | [Estimate-file observations](#3-earnings-estimate-files) | Calendar dates only. Reconstruct a sustained retrospective series of earnings-estimate revisions. | The held file has one observation day and no history of changes. | not verified — release timing and the date definition are unverified. | [dead](#3-earnings-estimate-files) |

Final verdicts are written in Task 10 (Phase 6 (Verdicts and unblock list)).
