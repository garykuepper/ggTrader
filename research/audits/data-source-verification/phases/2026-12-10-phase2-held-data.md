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
