# Free-data lead audit

**Classification** Internal quantitative research

**Date** 2026-12-09 Pacific time

**Audience** ggTrader research

## 1. Executive summary

Eight of 23 remote probes returned a sample or a metadata response. Three exposed fields in
sample data. Wikimedia supplied the intended fields for measuring attention. The two Kaggle
samples contained survivorship comparison results and factor returns, respectively. Neither
sample supplied the missing stock-level fields for its lead. The other 15 probes returned
HTML pages, access denials, listings without a sample, or unverified responses. [Raw results](_summary.json).

The held Open Source Asset Pricing (OSAP) predictor file matched all 3,304,462 security-month
keys in the held CRSP daily file. A security-month is one CRSP security identifier (PERMNO)
paired with a calendar month. The matches cover 59.60% of OSAP's distinct keys. That establishes
a historical join for those keys. The availability of each predictor on its labeled month
still needs verification. [Raw results](_summary.json).

The run started December 9 at 23:01 Pacific time, or December 10 at 07:01 UTC. It probed
23 configured endpoints with a 1 MiB sample budget per lead and read key columns from two
local Parquet files. It made zero database writes. The run took 54.14 seconds and the peak
resident memory, meaning physical memory used by the process at its highest point, was
2,122,188 KiB (2.02 GiB) under a 6 GiB cap. This was a data audit without a strategy return
window, portfolio results, or SPY comparison. [Probe code](code/probe_leads.py),
[overlap code](code/osap_overlap.py), [raw results](_summary.json).

## 2. Quantitative evidence

### Remote scoreboard

**Downloadable** reports whether the probe retrieved a response it could inspect. A Yes can
mean a catalog response, file prefix, or companion file. The last column states what that
response established about the needed fields. Sizes distinguish sampled bytes from catalog
sizes. The Wikimedia date comes from the hourly dump's filename. A dash means the probe
established no value. The raw results preserve the full Kaggle listings. [Raw results](_summary.json),
[configured endpoints](code/probe_leads.py).

| Lead | Downloadable | HTTP or tool status | Observed sample fields | Sample date span | Bytes sampled or listed | Needed fields established |
|---|---|---|---|---|---|---|
| `marketparquet` | No | HTTP 200 | — | — | 22,225 bytes sampled | No. The tested guide returned HTML. Exit coverage is unverified. |
| `jwigginton-sp500-eps` | No | HTTP 404 | — | — | data/train-00000-of-00001.parquet (74,376 bytes listed) | No. The listed earnings-estimate file returned 404. |
| `chuyin-eps` | No | HTTP 404 | — | — | data/train-00000-of-00001-105ea20aab97957b.parquet (123,905 bytes listed) | No. The listed earnings-estimate file returned 404. |
| `equitai-pit-scores` | No | Listed, not sampled | — | — | sample_2018_2023_scores.csv (2,496,323 bytes) | No. The listed scores CSV exceeded the sample budget. |
| `finzdata-2008-delisted` | Yes | Kaggle CSV sampled | `strategy`, `rebalance`, `start`, `end`, `cagr_point_in_time`, `cagr_survivors_only`, `final_equity_point_in_time`, `final_equity_survivors_only`, `sharpe_point_in_time`, `sharpe_survivors_only`, `stocks_dropped`, `run_id` | — | 529 sampled. Price file 2,645,852 listed. | No. Three comparison-result rows. The price CSV exceeded the budget. |
| `meliodaz-daily-crsp` | Yes | Kaggle CSV sampled | `date`, `Mkt-RF`, `SMB`, `HML`, `RF` | — | 34,101 sampled. Two already-held Parquet files listed at 575,866,343 and 693,078,454. | No. The factor CSV supplied factor returns. No volume, DLRET (delisting return), or DSENAMES (the CRSP security-name history file) was established. |
| `meliodaz-crsp-68-24` | No | Listed, not sampled | — | — | 5,263,006,843 listed for the already-held CSV. | No. The listing matched a filename already held. |
| `options-dataset-hist` | Yes | HTTP 206 | — | — | 8,488 bytes sampled of 8,488 bytes | No. GitHub repository listing JSON only. |
| `dolthub-options` | Yes | HTTP 200 | — | — | 340 bytes sampled of 340 bytes | No. A table-list response only. Option quote fields are unverified. |
| `finra-reg-sho` | No | HTTP 200 | — | — | 75,098 bytes sampled | No. The tested URL returned HTML. |
| `osbap-bond-panel` | No | HTTP 200 | — | — | 111,782 bytes sampled | No. The tested URL returned HTML. |
| `wikimedia-pageviews` | Yes | HTTP 206 | `project`, `page_title`, `views`, `response_bytes` | 2026-11-02 | 262,144 bytes sampled of 47,958,472 bytes | Yes. 27,959 pageview rows from one hourly file. Delivery lag, redirects and bot handling remain unverified. |
| `sec-edgar-logs` | No | HTTP 403 | — | — | — | No. Access denied at the tested URL. |
| `gdelt-v2` | Yes | HTTP 206 | — | — | 319 bytes sampled of 319 bytes | No. Latest-file manifest only. Event fields are unverified. |
| `sec-nport` | No | HTTP 403 | — | — | — | No. Access denied at the tested URL. |
| `brauer-fx-etf-pdf` | Yes | HTTP 206 | — | — | 262,144 bytes sampled of 1,393,894 bytes | No. The prefix confirmed a PDF signature. The forecast direction remains unverified. |
| `peru-gdp-zenodo` | Yes | HTTP 200 | — | — | 186,553 bytes sampled of 186,553 bytes | No. Search results only. GDP release and vintage fields are unverified. |
| `sffed-usmpd` | No | HTTP 200 | — | — | 119,059 bytes sampled | No. The tested URL returned HTML. |
| `cboe-vix3m` | No | HTTP 307 after redirect attempts | — | — | — | No. The tested URL returned a temporary redirect. |
| `fraser-h15` | No | HTTP request failed | — | — | — | No. The read timed out. |
| `bis-cbpol` | No | HTTP 404 | — | — | — | No. The queried endpoint returned 404. |
| `eia-natgas` | No | HTTP 206 | — | — | 11,758 bytes sampled of 11,758 bytes | No. The partial response contained HTML. |
| `turtletrader-futures` | No | HTTP 200 | — | — | 55,023 bytes sampled | No. The tested URL returned HTML. |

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

For candidate 7, the local match supports joining OSAP predictors to held CRSP history by
security and month. Check when the predictors were available and which values are populated,
then verify the match against the specific published release before freezing a study tape.
[Candidate 7](../../candidates/anomaly-driven-demand-add.md), [overlap evidence](_summary.json).

For the attention lead, the single Wikimedia sample supports a follow-up check of delivery
time, handling of renamed pages, and treatment of automated traffic. This run cannot establish
historical consistency from one file. [Raw results](_summary.json).

## 4. Completed checks and unverified leads

All 23 configured remote endpoints were probed. The cleaned CRSP file and two other CRSP
files appeared in the Kaggle listings under filenames already held. The companion sample
did not establish volume, delisting returns, or security-name histories. Full listings and
probe errors are recorded in the JSON. [Raw results](_summary.json).

Five leads remain unverified. For `jwigginton-sp500-eps` and `chuyin-eps`, verify the
Hugging Face resolve URLs, which returned HTTP 404 despite the files appearing in the
repository trees. The `cboe-vix3m` probe returned HTTP 307 after redirect attempts.
Check the CBOE data URL before retrying. Retry `fraser-h15` after the read timeout.
Check the `bis-cbpol` endpoint, which returned HTTP 404, and record any timeout or
access block on retry.
[Raw results](_summary.json).

## 5. First operational action

**Verify OSAP predictor availability over the intended CRSP join window before using it
in a historical test.** The key match resolves the identifier question on the held files.
The November 2027 label makes the distinction between a row's month and the date its values
were available material. [Raw results](_summary.json).

## 6. Next actions and parked checks

- Re-probe the verified Hugging Face resolve URLs for `jwigginton-sp500-eps` and
  `chuyin-eps` and check the earnings-estimate fields in any returned sample.
- Verify the CBOE data endpoint for `cboe-vix3m` before re-probing it.
- Retry the timed-out `fraser-h15` read. Check the `bis-cbpol` endpoint and distinguish
  another HTTP 404 from a timeout or access block on retry.

MarketParquet exit coverage remains unverified because the tested guide returned HTML.
An actual price file is needed before comparing coverage against a dated exchange or SEC
exit list. Bräuer's forecasting result remains unresolved because the bounded response
contained only the start of the PDF. The full probe record distinguishes these outcomes from
the HTTP 403 responses for SEC EDGAR logs and N-PORT. [Raw results](_summary.json).
