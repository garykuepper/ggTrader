# Phase 3 (Download and profile the partial leads)

**Classification** Internal quantitative research

**Date** 2026-12-11 UTC

**Audience** ggTrader research

## 1. Summary

Gate 3 (Partial leads profiled) passed. All 11 leads have a measured profile and either
a complete file with its SHA-256 fingerprint or a reason the file was left out. The run
kept 124 files totaling 180,030,761 bytes and recorded three HTTP 404 responses.
The held `crsp_data_dump_daily.csv` has a separate skip record.
[Raw results](../_phase3_leads.json).

The run started at 05:41:37 UTC from clean commit `8f622fb5`, took 90.78 seconds, and used
up to 1,503,460 KiB of process memory. The file manifest gives each complete file's source
URL, byte count and SHA-256 fingerprint. The first capture is also retained. Yahoo returned
monthly values to its `range=max` request, so the daily comparison uses an explicit date
range and checks Yahoo's returned frequency.
[Raw results](../_phase3_leads.json).

## 2. Measured coverage

Dates in a price, index, or event file label the observations. The sections below say
when the files also carry dates that can establish availability for historical research.

| Lead | What the files showed | What remains uncertain |
|---|---|---|
| `cboe-vix3m` | The Cboe three-month volatility index file has 4,334 close dates from 2009-09-18 to 2026-12-10, with no duplicate dates or gaps against the Cboe index-option calendar. Yahoo `^VIX3M` provided the same 4,334 daily dates. Twelve closes differed by more than 0.00001 index points, with a maximum difference of 1.05 points. | The source of the differences is unknown. Use the Cboe file as the publisher copy for a later investigation. [Cboe CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv). |
| `chicagofed-nfci` | The Chicago Fed file has 2,886 consecutive Friday observations from 1971-01-08 to 2026-04-24, with zero later weeks and no duplicate dates. FRED has 32 additional weeks through 2026-12-04. Both Chicago series match the 2026-04-29 ALFRED versions and differ from the current FRED copy. | The earliest ALFRED version located is 2011-05-25. It contains earlier observations seen as of that release, so it cannot establish the values seen during those earlier weeks. [ALFRED release history](https://alfred.stlouisfed.org/release?ob=pv&od=desc&rid=221&soid=54&t=financial). |
| `wikimedia-pageviews` | Three hourly files contain 6,473,491, 5,674,813 and 5,415,709 rows for the hours ending at 12:00 UTC on September 2, October 2 and November 2, 2026. Each passed the four-field check and had no repeated project-and-title keys or HTTP redirects during download. | The files lack agent type and article redirect targets. The server showed file modification times 65.73 days, 41.37 days and 2 hours 58 minutes after the labeled hours. These timestamps give no first-publication times. [Wikimedia hourly file documentation](https://wikitech.wikimedia.org/wiki/Analytics/Data_Lake/Traffic/Pageviews). |
| `equitai-pit-scores` | The sample contains 68,420 rows for 1,234 symbols and all 72 monthly rebalance dates, 2018-01-01 through 2023-12-01, with no duplicate symbol-and-date pairs. It has five factor score fields and two composite score fields. | The CSV gives a rebalance date and no filing acceptance or score release date. The publisher describes the construction as point in time, meaning it uses only information then available. That claim needs a separate check against dated filings. The Kaggle catalog lists CC BY 4.0. [EquitAI dataset](https://www.kaggle.com/datasets/equitai/point-in-time-us-equity-fundamental-scores). |
| `finzdata-2008-delisted` | The three files match the held copies byte for byte. They contain 100 company records, 47,703 price records across 100 symbols from 2008-01-02 to 2009-12-31, and three publisher results. Price records have no duplicate symbol-and-date pairs. All 14 stocks with listed last trades in 2008–2009 have a closing price on that day and no later bars in the sample. | Last reported closes establish price coverage and leave any final proceeds from delisting unmeasured. The catalog lists a noncommercial share-alike license, CC BY-NC-SA 4.0. [FinzData dataset](https://www.kaggle.com/datasets/finzdata/us-stocks-2008-2009-with-delisted-companies). |
| `meliodaz-daily-crsp` | The run read the Parquet footers, which store column names and row counts, for 11 unheld candidates. None lists share trading volume, delisting returns or security names. Several include `vol_1y`, a field for variability in returns, so those files did not meet the full-download criterion. | The footers establish the field lists. They do not measure any companion's row-level values. Kaggle lists MIT for the package. The audit did not establish redistribution rights for data derived from CRSP. [Meliodaz dataset](https://www.kaggle.com/datasets/meliodaz/daily-crsp-df), [held CRSP measurement](../_crsp_check.json). |
| `dolthub-options` | The listing contains `option_chain` and `volatility_history`. A 100-row `option_chain` sample returned A and AAL quotes dated 2019-02-09, with bid and ask, strike, expiry, call or put, implied volatility and sensitivity measures known as Greeks. No contract-day key repeated in the sample. | The date label falls on a Saturday. Confirm what the provider's date denotes before choosing trade times. The sample gives no overall coverage dates or symbol counts. [DoltHub repository](https://www.dolthub.com/repositories/post-no-preference/options). |
| `options-dataset-hist` | The listing has IWM, QQQ and SPY directories. The pinned SPY 2008 Parquet file has 515,605 rows from 2008-01-02 to 2008-12-31 and 21 fields, including bid and ask sizes, volume, number of open contracts, implied volatility and Greeks. No contract-day key repeated in the file. | The measurement covers one underlying and one year. Data origin, quote timing and coverage across the other files still need independent checks. [Pinned GitHub repository](https://github.com/anahatsingh-ui/options-dataset-hist/tree/37f6c456fe1a4775c875673fb8ef907d5cd2fd66). |
| `gdelt-v2` | The daily-name GDELT 2.0 export returned HTTP 404. All 96 files for the 15-minute exports of 2026-11-02 were reachable and contained 103,574 event records, each with 61 fields, in 6,630,254 compressed bytes. A 2015-02-18 export also returned a valid 61-field table with 2,271 records. | The early-file check establishes that historical files are reachable. Archive-wide completeness remains open. Some event dates precede their export date. A historical test would need the date GDELT first recorded the event. [GDELT data documentation](https://gdeltproject.org/data.html), [event fields](https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf#page=2). |
| `brauer-fx-etf-pdf` | All 69 PDF pages were retained and read, including the appendix. Survey expectations explain how allocations vary across currency areas. Expectations inferred from the funds' allocations predicted subsequent one-month currency returns better than surveys, macroeconomic models and currency-pricing factors in the paper's statistical tests. | The forecast comparison uses the paper's research sample. The audit has no replication of the holdings and currency inputs. [Paper, abstract and §6](https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf#page=24). |
| `peru-gdp-zenodo` | The dataset deposit is version 1.0.0, released 2025-12-30. Its three archives contain 420 raw, 696 intermediate and 16 result CSVs. The two base result files carry 384 and 348 monthly vintage labels, which identify the saved versions and end in December 2025. All four named deposit files matched Zenodo's published file sizes and MD5 fingerprints. | Monthly vintage labels alone give no release day or time. Both output files repeat industry-and-vintage keys, so a historical reader needs the rule for repeated rows. The related pipeline record is a separate deposit. [Zenodo dataset](https://zenodo.org/records/18099975). |

## 3. Availability and revision checks

- **Volatility closes.** The largest Cboe–Yahoo difference occurred on 2014-10-15. Cboe
  recorded 23.82, and Yahoo recorded 22.77. Both label the value as that day's close.
  [Raw results](../_phase3_leads.json).
- **Financial conditions.** The NFCI and ANFCI measure U.S. financial conditions. Of the 2,886
  dates shared by the Chicago download and the current FRED copy, 2,808 NFCI values
  and 2,783 ANFCI values differ by more than 0.00001. The maximum changes are 0.034
  and 0.075 index points. Both 2011-01-01 ALFRED requests returned HTTP 404. Each
  2011-05-25 file contains 2,003 observations from 1973-01-05 to 2011-05-20, including
  1,983 pre-2011 weeks. Against the Chicago copy, 1,994 NFCI and 2,000 ANFCI values
  differ, by up to 0.881 and 3.960 points. [Raw results](../_phase3_leads.json),
  [Chicago Fed revision guidance](https://www.chicagofed.org/-/media/publications/nfci/nfci-faqs-pdf.pdf#page=3).
- **Wikimedia.** A redirect is an alternate article title that forwards the reader to another
  title. Wikimedia records views of a redirect under the redirect title, and the hourly
  file has no field linking it to the destination. Wikimedia's API identifies self-reported
  bots as spiders and detects some other automated requests. The hourly files have no
  such field. [Redirect Views FAQ](https://pageviews.wmcloud.org/redirectviews/faq),
  [Wikimedia API definitions](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/concepts/page-views.html).
- **Peru GDP.** A vintage is a saved version of estimates then available. The monthly
  output has 6,424 rows, 384 vintage labels from January 1994 through December 2025
  and 3,131 rows beyond the first occurrence of each industry-and-vintage key.
  The quarterly output has 5,932 rows, 348 vintage labels from January 1997 through
  December 2025 and 2,885 rows beyond the first occurrence of each key.
  [Raw results](../_phase3_leads.json), [Zenodo deposit and README](https://zenodo.org/records/18099975).

## 4. Candidate A6 forecast direction

In the October 2025 working paper, Bräuer derives expectations from relative positions in funds
that hold the same investments and differ in whether they protect against currency movements.
The sample contains 350 matched fund pairs across six currency areas from January 2014 to
June 2025. Surveys best explain how allocations differ across currency areas. The forecast
regression addresses a separate question. The expectations inferred from the allocations have
a positive coefficient of 1.12 for the following month's dollar excess return, the gain from
buying dollars at the earlier forward rate and later selling at the spot rate. The survey,
macroeconomic and pricing-factor estimates fail the paper's test for predicting that return
over its sample. Section 6 describes the regressions as tests fitted on the same sample.
[Bräuer, §4, printed pp. 12–17](https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf#page=13),
[§5 and Table 2, printed p. 37](https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf#page=38),
[§6 and Table 3, printed pp. 23–26 and 38](https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf#page=39),
[conclusion, printed p. 30](https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf#page=31).

The exact conference PDF is held in the external download directory. A read-only gg-library
catalog check found no matching title or file fingerprint. The library declined
the local file without a version-specific identifier and classified the conference
URL as an untrusted intake source. The SSRN posting is a distinct, 73-page version.
The raw result preserves the fingerprint for the exact 69-page conference copy.
[SSRN posting](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6447259).
[Raw results](../_phase3_leads.json).

## 5. Gate 3 (Partial leads profiled)

The captured files, HTTP errors and CRSP footer evidence account for all 11 leads. The
implementer rehashed all 124 files and remeasured report figures directly from the source
files. The GDELT day had zero repeated event IDs across the 96 exports. The held dataset
and the downloads from the first capture remain available. This is self-review.
[Raw results](../_phase3_leads.json).

## 6. Evidence limits

The audit measured coverage and source behavior. Publication timestamps for EquitAI and the
Wikimedia samples, the summary across dates and contracts in the two options collections, and
the rule for repeated Peru GDP keys require separate evidence before use. The publisher example
in the FinzData archive was retained as supplied and was outside the scope of the measurements.

Phase 5 (Cross-checks) later found that the repeated Peru GDP rows in the two
sampled panels are exact copies. It also checked the GDELT event and export
dates. [Cross-check results](2026-12-11-phase5-crosschecks.md#peru-gdp-duplicate-rows-and-gdelt-export-timestamps).
