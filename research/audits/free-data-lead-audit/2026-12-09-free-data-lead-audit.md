# Free-data lead audit

**Classification** Internal quantitative research

**Date** 2026-12-09 Pacific time

**Audience** ggTrader research

## 1. Executive summary

Twelve of 25 remote targets returned inspectable samples or metadata. Two met the probe's
required-field checks, Cboe VIX3M and Chicago Fed NFCI/ANFCI. Ten were downloadable with
partial evidence. Of the 13 remaining targets, two were listed without a sample, two were
blocked by HTTP 403, and nine were unverified. The nine unverified targets returned seven
HTML pages, one read timeout and one HTTP 404. [Raw results](_summary.json).

Seven targets exposed column names and five yielded rows the probe inspected. The two
Hugging Face earnings-estimate files supplied Parquet schemas. Wikimedia supplied pageview
fields from one hourly file. The two Kaggle samples contained survivorship comparison
results and factor returns. The samples left their stock-level fields unverified.
[Raw results](_summary.json).

The held Open Source Asset Pricing (OSAP) file matched all 3,304,462 security-month keys in
the held CRSP file. A security-month pairs one CRSP security identifier (PERMNO) with one
calendar month. The matches cover 59.60% of OSAP's distinct keys. When each predictor value
became available remains unverified. [Raw results](_summary.json).

The audit started at 23:40:49 Pacific time on December 9 (07:40:49 UTC on December 10) on
clean commit `7591c9584fa05b70314cdac55ae23b20a0a44a05`. It used a 1 MiB remote sample budget
per lead and read key columns from two held Parquet files. It made zero database writes
and left the held files untouched. GNU `time` measured 41.43 seconds elapsed and peak
resident memory of 2,204,732 KiB (2.10 GiB) under a 6 GiB cap. Those measurements came from
terminal output and are absent from `_summary.json`. Strategy evaluation dates and SPY
comparisons are inapplicable to this data audit. [Driver](code/run.py), [raw results](_summary.json).

## 2. Quantitative evidence

### Remote scoreboard

Downloadable means the probe retrieved an inspectable response, which can include metadata
or a companion file. The verdicts come directly from the JSON. A dash marks a field for
which the probe recorded no evidence. The date for Wikimedia comes from the filename.
Month-only labels in the Fama–French factor CSV display as the first day of the month.
[Raw results](_summary.json), [configured endpoints](code/probe_leads.py).

| Lead | Downloadable | HTTP or tool status | Observed columns | Rows inspected | Sample date span | Bytes sampled | Verdict and evidence |
|---|---|---|---|---:|---|---|---|
| `marketparquet` | No | HTTP 200 | — | 0 | — | 22,225 bytes sampled | Unverified / Missing Needed Fields. HTML guide. Stock exit coverage is unverified. |
| `jwigginton-sp500-eps` | Yes | HTTP 206 | 26 Parquet fields listed below | 0 | — | 74,376 bytes sampled of 74,376 bytes | Downloadable / Partial. Complete 74,376-byte listed Parquet file. Footer schema inspected. |
| `chuyin-eps` | Yes | HTTP 206 | 26 Parquet fields listed below | 0 | — | 123,905 bytes sampled of 123,905 bytes | Downloadable / Partial. Complete 123,905-byte listed Parquet file. Footer schema inspected. |
| `equitai-pit-scores` | No | Listed, not sampled | — | 0 | — | — | Listed / Not Sampled. Listed sample_2018_2023_scores.csv (2,496,323 bytes) exceeded the cap. |
| `finzdata-2008-delisted` | Yes | Kaggle CSV sampled | `strategy`, `rebalance`, `start`, `end`, `cagr_point_in_time`, `cagr_survivors_only`, `final_equity_point_in_time`, `final_equity_survivors_only`, `sharpe_point_in_time`, `sharpe_survivors_only`, `stocks_dropped`, `run_id` | 3 | — | 529 bytes sampled | Downloadable / Partial. Sampled survivorship_case_results.csv (529 bytes). Listed companies.csv (1,909 bytes) and prices_2008_2009.csv (2,645,852 bytes). |
| `meliodaz-daily-crsp` | Yes | Kaggle CSV sampled | `date`, `Mkt-RF`, `SMB`, `HML`, `RF` | 1,185 | 1926-07-01 to 2025-03-01 | 34,101 bytes sampled | Downloadable / Partial. Sampled F-F_Research_Data_Factors.csv (34,101 bytes). Two held Parquet filenames listed. Stock-level volume, delisting returns and security-name history are unverified. |
| `meliodaz-crsp-68-24` | No | Listed, not sampled | — | 0 | — | — | Listed / Not Sampled. Listed crsp_data_dump_daily.csv (5,263,006,843 bytes) under a filename already held. |
| `options-dataset-hist` | Yes | HTTP 206 | — | 0 | — | 8,488 bytes sampled of 8,488 bytes | Downloadable / Partial. GitHub repository listing JSON. Options schema is unverified. |
| `dolthub-options` | Yes | HTTP 200 | — | 0 | — | 340 bytes sampled of 340 bytes | Downloadable / Partial. Table-list JSON. Option quote fields are unverified. |
| `finra-reg-sho` | No | HTTP 200 | — | 0 | — | 75,098 bytes sampled | Unverified / Missing Needed Fields. HTML page at the tested URL. |
| `osbap-bond-panel` | No | HTTP 200 | — | 0 | — | 111,782 bytes sampled | Unverified / Missing Needed Fields. HTML page at the tested URL. |
| `wikimedia-pageviews` | Yes | HTTP 206 | `project`, `page_title`, `views`, `response_bytes` | 27,959 | 2026-11-02 | 262,144 bytes sampled of 47,958,472 bytes (bounded prefix) | Downloadable / Partial. Gzip prefix from one hourly file. The fields support an attention-data check. |
| `sec-edgar-logs` | No | HTTP 403 | — | 0 | — | — | Blocked / Missing Needed Fields. Forbidden at the tested URL. |
| `gdelt-v2` | Yes | HTTP 206 | — | 0 | — | 319 bytes sampled of 319 bytes | Downloadable / Partial. Latest-file manifest. Event fields are unverified. |
| `sec-nport` | No | HTTP 403 | — | 0 | — | — | Blocked / Missing Needed Fields. Forbidden at the tested URL. |
| `brauer-fx-etf-pdf` | Yes | HTTP 206 | — | 0 | — | 262,144 bytes sampled of 1,393,894 bytes (bounded prefix) | Downloadable / Partial. PDF prefix. The forecast direction requires the full text. |
| `peru-gdp-zenodo` | Yes | HTTP 200 | — | 0 | — | 186,553 bytes sampled of 186,553 bytes | Downloadable / Partial. Search results JSON. GDP release and vintage fields are unverified. |
| `sffed-usmpd` | No | HTTP 200 | — | 0 | — | 119,059 bytes sampled | Unverified / Missing Needed Fields. HTML page at the tested URL. |
| `cboe-vix3m` | Yes | HTTP 200 | `DATE`, `OPEN`, `HIGH`, `LOW`, `CLOSE` | 4,333 | 2009-09-18 to 2026-12-09 | 221,008 bytes sampled | Downloadable + Has Needed Fields. CSV with the required date and closing index value. |
| `fraser-h15` | No | HTTP request failed | — | 0 | — | — | Unverified / Missing Needed Fields. Read timed out. |
| `chicagofed-nfci` | Yes | HTTP 200 | `Friday_of_Week`, `NFCI`, `ANFCI`, `Risk`, `Credit`, `Leverage`, `Nonfinancial_Leverage` | 2,886 | 1971-01-08 to 2026-04-24 | 147,619 bytes sampled | Downloadable + Has Needed Fields. CSV with the required week label and both financial conditions series. |
| `bis-cbpol` | No | HTTP 404 | — | 0 | — | — | Unverified / Missing Needed Fields. The queried policy-rate endpoint returned 404. |
| `eia-natgas` | No | HTTP 206 | — | 0 | — | 11,758 bytes sampled of 11,758 bytes | Unverified / Missing Needed Fields. HTML response. No futures file retrieved. |
| `eia-heating-oil` | No | HTTP 206 | — | 0 | — | 23,697 bytes sampled of 23,697 bytes | Unverified / Missing Needed Fields. HTML response. No crude oil or heating oil futures file retrieved. |
| `turtletrader-futures` | No | HTTP 200 | — | 0 | — | 55,023 bytes sampled | Unverified / Missing Needed Fields. HTML page at the tested URL. |

Both Hugging Face footers expose the same 26 fields. They are `symbol`, `date`, `current_qtr`,
`no_of_analysts_current_qtr`, `next_qtr`, `no_of_analysts_next_qtr`, `current_year`,
`no_of_analysts_current_year`, `next_year`, `no_of_analysts_next_year`,
`avg_estimate_current_qtr`, `avg_estimate_next_qtr`, `avg_estimate_current_year`,
`avg_estimate_next_year`, `low_estimate_current_qtr`, `low_estimate_next_qtr`,
`low_estimate_current_year`, `low_estimate_next_year`, `high_estimate_current_qtr`,
`high_estimate_next_qtr`, `high_estimate_current_year`, `high_estimate_next_year`,
`year_ago_eps_current_qtr`, `year_ago_eps_next_qtr`, `year_ago_eps_current_year`,
`year_ago_eps_next_year`. No row values or date spans were inspected. [Raw
results](_summary.json).

### Held OSAP and CRSP overlap

| Measure | CRSP cleaned daily file | OSAP Predictors.parquet | Matched |
|---|---:|---:|---:|
| File size in bytes | 575,866,343 | 1,934,347,395 | — |
| Source rows | 68,879,302 | 5,544,521 | — |
| Distinct valid PERMNOs | 25,754 | 40,518 | 25,754 |
| Distinct valid security-months | 3,304,462 | 5,544,521 | 3,304,462 |
| Share of each source's distinct security-months matched | 100.00% | 59.60% | — |

The held CRSP file has daily dates from 1968-01-02 through 2024-12-31. OSAP file metadata
reports month labels from December 1925 through November 2027. The OSAP key scan found
218,913 rows after December 2024 and 91,119 rows after December 2025. Both tail counts are
counts of rows before deduplication, restricted to positive, non-null PERMNOs with a valid
numeric year and month (yyyymm). The latest valid key month was November 2027, later than the
audit date. These counts do not establish which predictor values are filled or when they
became available. [Raw results](_summary.json), [overlap code](code/osap_overlap.py).

The OSAP schema has 209 predictor columns after excluding the two keys. Its first 12 names
are permno, yyyymm, AM, AOP, AbnormalAccruals, Accruals, AccrualsBM, Activism1, Activism2,
AdExp, AgeIPO, and AnalystRevision. The scan used the two keys and the schema. It did not
inspect predictor values. [Raw results](_summary.json).

## 3. Actionable research directions

For candidate 7, check when OSAP predictor values became available and which are populated.
Then verify the local key match against the specific published CRSP release before freezing
a study tape. [Candidate 7](../../candidates/anomaly-driven-demand-add.md),
[overlap evidence](_summary.json).

For the attention lead, check Wikimedia delivery time, redirects, and the treatment of
automated traffic across a small set of hourly files. The audit observed 27,959 rows in
one hourly prefix. [Raw results](_summary.json).

## 4. Completed checks and unverified leads

The earnings-estimate schemas contain symbols, dates, analyst counts, and estimate fields.
Their historical date coverage, publication timing, and revision history remain unverified.
The Cboe sample spans September 18, 2009 through December 9, 2026. The Chicago Fed sample
spans January 8, 1971 through April 24, 2026, leaving later weeks unverified at the tested
URL. [Raw results](_summary.json).

The Kaggle comparison CSV had three rows and left coverage of delisted stocks unverified.
The company file was listed without inspection. The other sampled CSV held factor returns
and left the missing stock-level CRSP fields unverified. Three CRSP filenames across two
listings matched held files. [Raw results](_summary.json).

## 5. First operational action

**Verify OSAP predictor availability over the intended CRSP join window before using it
in a historical test.** The November 2027 month label makes it important to distinguish
the month on a row from the date its values became available. [Raw results](_summary.json).

## 6. Next actions and parked checks

- Inspect row-level date coverage and seek release or revision evidence for the two
  retrieved earnings-estimate files. Check that any required Chicago Fed weeks beyond
  April 24, 2026 are available from a dated source. [Raw results](_summary.json).
- Identify direct public EIA natural gas and heating oil futures files, and check the
  published BIS central bank policy rate endpoint. The EIA probes returned HTML and the
  BIS request returned 404. The FRASER read timed out and can be checked in a bounded retry.
  [Raw results](_summary.json).
- MarketParquet exit coverage awaits a stock-price sample and a dated exchange or SEC exit
  list. The Bräuer forecast direction awaits the paper's full text. The SEC EDGAR logs and
  N-PORT endpoints returned HTTP 403. [Raw results](_summary.json).
